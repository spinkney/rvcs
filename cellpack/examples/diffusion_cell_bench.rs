use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use cellpack::bounds::{
    tier1_conjunction_interval, tier1_target_conjunction_interval, tier2_pair_interval,
};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
use cellpack::diffusion_cell::{
    DiffusionLatentCellTable, DiffusionLatentConfig, DiffusionLatentModel,
};
use cellpack::gp_cell::{InducingGpCellTable, InducingGpConfig, LatentGaussianCellTable};
use cellpack::partition::{
    DoobTreeConfig, OtAvgConfig, WorkloadQConfig, partition_doob_tree, partition_ot_avg,
    partition_workload_q,
};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;

enum EvalEngine {
    Tier1(CellTable),
    Tier2(CellTable),
    Tier3A(LatentGaussianCellTable),
    Tier3B(InducingGpCellTable),
    Tier4(DiffusionLatentCellTable),
}

impl EvalEngine {
    fn eval(&self, q: &QuerySpec) -> f64 {
        match self {
            EvalEngine::Tier1(ct) => match q.target_idx {
                Some(t) => tier1_target_conjunction_interval(ct, t, &q.predicates).estimate,
                None => tier1_conjunction_interval(ct, &q.predicates).estimate,
            },
            EvalEngine::Tier2(ct) => match q.target_idx {
                Some(t) => tier1_target_conjunction_interval(ct, t, &q.predicates).estimate,
                None if q.predicates.len() == 2 => {
                    tier2_pair_interval(ct, q.predicates[0], q.predicates[1]).estimate
                }
                None => tier1_conjunction_interval(ct, &q.predicates).estimate,
            },
            EvalEngine::Tier3A(gp) => gp.evaluate_query(&q.predicates, q.target_idx),
            EvalEngine::Tier3B(igp) => igp.evaluate_query(&q.predicates, q.target_idx),
            EvalEngine::Tier4(diff) => diff.evaluate_query(&q.predicates, q.target_idx),
        }
    }
}

fn eval_batch(engine: &EvalEngine, queries: &[QuerySpec], exact: &[f64], n: f64) -> (f64, f64, f64) {
    // Evaluate all queries in parallel across cores for fast benchmarking,
    // and measure exact single-threaded latency on the first 24 queries for apples-to-apples µs/q.
    let ests: Vec<f64> = queries.par_iter().map(|q| engine.eval(q) * n).collect();
    let probe = queries.len().min(24);
    let t0 = Instant::now();
    for q in &queries[..probe] {
        std::hint::black_box(engine.eval(q));
    }
    let us_per_q = t0.elapsed().as_secs_f64() * 1e6 / (probe.max(1) as f64);

    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    for (i, &est) in ests.iter().enumerate() {
        let truth = exact[i] * n;
        let err = (est - truth).abs();
        abs_sum += err;
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
    }
    (
        abs_sum / (queries.len().max(1) as f64),
        rel_sum / (rel_cnt.max(1) as f64),
        us_per_q,
    )
}

fn extract_cols(table: &BitTable, cols_w: &[(usize, f64)]) -> (Vec<Vec<u8>>, Vec<f64>) {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let bitvecs: Vec<Vec<u8>> = cols_w
        .par_iter()
        .map(|&(col, _)| {
            let wi = col >> 6;
            let mask = 1u64 << (col & 63);
            let mut out = vec![0u8; n];
            for r in 0..n {
                if (table.words[r * wpr + wi] & mask) != 0 {
                    out[r] = 1;
                }
            }
            out
        })
        .collect();
    let weights: Vec<f64> = cols_w.iter().map(|&(_, w)| w).collect();
    (bitvecs, weights)
}

fn main() -> Result<(), String> {
    let path = Path::new("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let table = BitTable::load(path)?;
    let n = table.num_rows as f64;
    let col_map: HashMap<&str, usize> = table
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.id))
        .collect();
    let get = |name: &str| -> usize { *col_map.get(name).unwrap() };

    let veh2 = get("VEH_2");
    let elep200 = get("ELEP_ge_200");
    let mar1 = get("MAR_1");
    let hht1 = get("HHT_1");
    let ten1 = get("TEN_1");
    let hfl3 = get("HFL_3");
    let hincp100k = get("HINCP_ge_100000");
    let st_ca = get("STATE_06");
    let st_tx = get("STATE_48");
    let st_fl = get("STATE_12");
    let st_ny = get("STATE_36");
    let means = table.col_means();

    // Identical query suite & seed (202612) to gp_cell_bench.rs for exact apples-to-apples comparison!
    let named = vec![
        QuerySpec { id: 0, name: "2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`)".into(), group: "named".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`)".into(), group: "named".into(), predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`)".into(), group: "named".into(), predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 3, name: "Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(ten1, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 4, name: "Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(hfl3, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 5, name: "HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(hincp100k, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 6, name: "SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "sum_elep".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(2), weight: 1.0 },
        QuerySpec { id: 7, name: "SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "sum_hincp".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(1), weight: 1.0 },
    ];

    let mut rng = ChaCha8Rng::seed_from_u64(202612);
    let active_cols: Vec<usize> = means
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (0.05..=0.90).contains(&p))
        .map(|(c, _)| c)
        .collect();
    let core_q_cols = [veh2, elep200, mar1, hht1, ten1, hfl3, hincp100k];
    let top_states = [st_ca, st_tx, st_fl, st_ny];

    let mut q_2way = Vec::with_capacity(120);
    let mut q_3way = Vec::with_capacity(120);
    let mut q_4way = Vec::with_capacity(80);
    let mut q_sum = Vec::with_capacity(60);

    for i in 0..120 {
        let mut c2 = Vec::new();
        while c2.len() < 2 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) { c2.push(x); }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });

        let mut c3 = Vec::new();
        if i < 40 {
            let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == a { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            let st = top_states[rng.gen_range(0..top_states.len())];
            c3 = vec![st, a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) { c3.push(x); }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..80 {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) { c4.push(x); }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..60 {
        let mut c2 = Vec::new();
        if i < 30 {
            c2.push(elep200);
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == elep200 { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            c2.push(b);
        } else {
            while c2.len() < 2 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) { c2.push(x); }
            }
        }
        q_sum.push(QuerySpec { id: i, name: format!("qs_{i}"), group: "sum".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: Some(2), weight: 1.0 });
    }

    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    eprintln!("[diff-bench] training Tier 4 Attribute-Parallel Masked-Diffusion model (d=40, h=48, 800 steps)...");
    let diff_cfg = DiffusionLatentConfig {
        latent_dim: 40,
        hidden_dim: 48,
        target_hidden_dim: 24,
        cov_rank: 6,
        quad_pairs: 12,
        train_steps: 800,
        batch_size: 256,
        learning_rate: 5e-3,
        latent_noise_std: 0.15,
        target_loss_weight: 20.0,
        override_eps: Some(0.05),
        seed: 202612,
    };
    let diff_model = DiffusionLatentModel::train(&table, &diff_cfg);
    let t_enc = Instant::now();
    let diff_sketch = diff_model.encode_table(&table);
    let enc_s = t_enc.elapsed().as_secs_f64();
    eprintln!(
        "[diff-bench] trained in {:.1}s (masked_bce={:.4}, tgt_mse={:.5}, decoder={:.2} MB), encoded 1.34M rows in {:.2}s",
        diff_model.train_seconds,
        diff_model.final_masked_bce,
        diff_model.final_target_mse,
        diff_model.decoder_compressed_bytes() as f64 / (1024.0 * 1024.0),
        enc_s
    );

    eprintln!("[diff-bench] computing rank-48 PCA sketch for baseline partitions...");
    let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let (core3_resp, core3_w) = extract_cols(&table, &[(veh2, 1.0), (elep200, 1.0), (mar1, 1.0)]);
    let qmode = QuantMode::DyadicBits(8);

    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Tier 4 Attribute-Parallel Masked-Diffusion Latent Cell Benchmark (`1.34M × 1,351` ACS PUMS Households)\n"
    );
    let _ = writeln!(
        md,
        "Raw individual dataset: **{} unique occupied U.S. households × {} attributes** (**245.92 MB** bit-packed, **1,750.9 MB** 1-byte table).",
        table.num_rows, table.num_cols
    );
    let _ = writeln!(
        md,
        "Tier 4 model: `d=40` latent dim, `h=48` 1-step nonlinear denoiser, `th=24` softplus target heads, trained in **{:.1}s** (masked BCE `{:.4}`, target MSE `{:.5}`, shared quantized decoder `{:.2} MB`), encoded 1.34M households in **{:.2}s**.\n",
        diff_model.train_seconds,
        diff_model.final_masked_bce,
        diff_model.final_target_mse,
        diff_model.decoder_compressed_bytes() as f64 / (1024.0 * 1024.0),
        enc_s
    );

    for k_min in [500usize, 100usize] {
        eprintln!("[diff-bench] building partitions at k_min={k_min}...");
        let p_dt = partition_doob_tree(&pca_sketch, DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None });
        let p_base = if k_min == 500 {
            partition_ot_avg(&pca_sketch, OtAvgConfig { k_min, max_cells: Some(p_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 })
        } else {
            p_dt.clone()
        };
        // Partition directly in the trained diffusion latent space Z!
        let p_diff_dt = partition_doob_tree(&diff_sketch, DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None });
        let p_diff = if k_min == 500 {
            partition_ot_avg(&diff_sketch, OtAvgConfig { k_min, max_cells: Some(p_diff_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 })
        } else {
            p_diff_dt.clone()
        };
        let p_c3 = partition_workload_q(
            &diff_sketch,
            &core3_resp,
            &core3_w,
            WorkloadQConfig { k_min, max_cells: None, gamma: 1.0, stratified: true, ot_refine_iters: 0, seed: 42 },
        );

        let base_lbl = if k_min == 500 { "General ot-avg" } else { "General doob-tree" };
        eprintln!("[diff-bench] building Tier 1, 2, 3A, 3B, and Tier 4 variants at k_min={k_min}...");

        let ct1 = CellTable::build_from_partition(&table, "t1", k_min, &p_base.cells, qmode, Tier2Config::default())?;
        let ct1_mb = ct1.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);

        let ct2 = CellTable::build_from_partition(&table, "t2", k_min, &p_base.cells, qmode, Tier2Config { max_rank: 4, spectral_trigger: 0.0 })?;
        let ct2_mb = ct2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);

        let t3a = LatentGaussianCellTable::build_from_partition(&table, "t3a", k_min, &p_base.cells, qmode, 4, 16)?;
        let t3a_mb = t3a.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let t3b_ov = InducingGpCellTable::from_latent_gp(
            &t3a,
            InducingGpConfig { num_inducing_means: 96, num_inducing_cov: 64, gp_ridge: 1e-4, override_eps: Some(0.05) },
        );
        let t3b_ov_mb = t3b_ov.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        // Tier 4 variants on the exact same base partition (S=16 whitened antithetic sigma points):
        let t4_mean = DiffusionLatentCellTable::build_from_encoded(
            &table, diff_model.clone(), &diff_sketch, "t4-mean-only", k_min, &p_base.cells, 0, 8, None,
        )?;
        let t4_mean_mb = t4_mean.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let t_b4 = Instant::now();
        let t4_pure = DiffusionLatentCellTable::build_from_encoded(
            &table, diff_model.clone(), &diff_sketch, "t4-pure", k_min, &p_base.cells, 6, 8, None,
        )?;
        let t4_build_s = t_b4.elapsed().as_secs_f64();
        let t4_pure_mb = t4_pure.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let t4_ov = DiffusionLatentCellTable::build_from_encoded(
            &table, diff_model.clone(), &diff_sketch, "t4-ov05", k_min, &p_base.cells, 6, 8, Some(0.05),
        )?;
        let t4_ov_mb = t4_ov.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        // Tier 4 partitioned directly in diffusion latent space Z:
        let t4_zpart = DiffusionLatentCellTable::build_from_encoded(
            &table, diff_model.clone(), &diff_sketch, "t4-zpart", k_min, &p_diff.cells, 6, 8, Some(0.05),
        )?;
        let t4_zpart_mb = t4_zpart.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        // Stratified-core3 in diffusion latent space + Tier 4 (ov<=0.05):
        let t4_c3 = DiffusionLatentCellTable::build_from_encoded(
            &table, diff_model.clone(), &diff_sketch, "t4-core3", k_min, &p_c3.cells, 6, 8, Some(0.05),
        )?;
        let t4_c3_mb = t4_c3.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let engines: Vec<(String, f64, String, EvalEngine)> = vec![
            (format!("{base_lbl} Tier 1"), ct1_mb, format!("{:.1}x", 245.92 / ct1_mb), EvalEngine::Tier1(ct1)),
            (format!("{base_lbl} Tier 2 (r=4)"), ct2_mb, format!("{:.1}x", 245.92 / ct2_mb), EvalEngine::Tier2(ct2)),
            (format!("{base_lbl} Tier 3A Latent-GP (r=4)"), t3a_mb, format!("{:.1}x", 245.92 / t3a_mb), EvalEngine::Tier3A(t3a)),
            (format!("{base_lbl} Tier 3B Inducing-GP (ov≤0.05)"), t3b_ov_mb, format!("{:.1}x (ov {:.1}%)", 245.92 / t3b_ov_mb, t3b_ov.override_fraction * 100.0), EvalEngine::Tier3B(t3b_ov)),
            (format!("**{base_lbl} Tier 4 Diffusion (mean-only `D(z̄)`)**"), t4_mean_mb, format!("{:.1}x (RMSE {:.4})", 245.92 / t4_mean_mb, t4_mean.mean_recon_rmse), EvalEngine::Tier4(t4_mean)),
            (format!("**{base_lbl} Tier 4 Diffusion (r=6, pure)**"), t4_pure_mb, format!("{:.1}x (agg {:.2}s, var {:.0}%)", 245.92 / t4_pure_mb, t4_build_s, t4_pure.mean_latent_var_captured * 100.0), EvalEngine::Tier4(t4_pure)),
            (format!("**{base_lbl} Tier 4 Diffusion (r=6, ov≤0.05)**"), t4_ov_mb, format!("{:.1}x (ov {:.1}%)", 245.92 / t4_ov_mb, t4_ov.override_fraction * 100.0), EvalEngine::Tier4(t4_ov)),
            (format!("**Diff-Latent Partition + Tier 4 (r=6, ov≤0.05)**"), t4_zpart_mb, format!("{:.1}x (ov {:.1}%)", 245.92 / t4_zpart_mb, t4_zpart.override_fraction * 100.0), EvalEngine::Tier4(t4_zpart)),
            (format!("**stratified-core3 + Tier 4 (r=6, ov≤0.05)**"), t4_c3_mb, format!("{:.1}x (ov {:.1}%)", 245.92 / t4_c3_mb, t4_c3.override_fraction * 100.0), EvalEngine::Tier4(t4_c3)),
        ];

        let _ = writeln!(md, "## Results at `k_min = {k_min}` ({} cells)\n", p_base.cells.len());
        let _ = writeln!(md, "### Batch Accuracy (2-way, 3-way, 4-way, and `SUM(ELEP)`) & Compression vs. Raw 245.9 MB\n");
        let _ = writeln!(
            md,
            "| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |"
        );
        let _ = writeln!(md, "|---|---:|---|---:|---:|---:|---:|---:|");

        for (lbl, mb, note, eng) in &engines {
            let (e2, r2, _) = eval_batch(eng, &q_2way, &ex_2, n);
            let (e3, r3, lat3) = eval_batch(eng, &q_3way, &ex_3, n);
            let (e4, r4, _) = eval_batch(eng, &q_4way, &ex_4, n);
            let (_, rs, _) = eval_batch(eng, &q_sum, &ex_s, n * 600.0);
            eprintln!("[diff-bench] k={k_min} done: {lbl} ({mb:.2} MB, 3w={r3:.2}%, sum={rs:.2}%, lat={lat3:.0}us)");
            let _ = writeln!(
                md,
                "| {lbl} | {mb:.2} | {note} | {e2:.1} ({r2:.2}%) | {e3:.1} ({r3:.2}%) | {e4:.1} ({r4:.2}%) | {rs:.2}% | {lat3:.1} |"
            );
        }

        let _ = writeln!(md, "\n### Named Household Queries (`k_min = {k_min}`)\n");
        let _ = writeln!(
            md,
            "| Query | True (Raw 1.34M) | Tier 3A GP | Tier 3B ov≤0.05 | **T4 mean-only `D(z̄)`** | **T4 pure (r=6)** | **T4 ov≤0.05 (r=6)** | **Diff-Part + T4** | **Core3 + T4** |"
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for (qi, q) in named.iter().enumerate() {
            let scale = match q.target_idx {
                Some(2) => n * 600.0,
                Some(1) => n * 350_000.0,
                _ => n,
            };
            let truth = ex_named[qi] * scale;
            let fmt = |idx: usize| -> String {
                let est = engines[idx].3.eval(q) * scale;
                let rel = if truth > 0.0 { 100.0 * (est - truth).abs() / truth } else { 0.0 };
                match q.target_idx {
                    Some(2) => format!("${:.2}M ({:.2}%)", est / 1e6, rel),
                    Some(1) => format!("${:.2}B ({:.2}%)", est / 1e9, rel),
                    _ => format!("{:.0} ({:.2}%)", est, rel),
                }
            };
            let t_str = match q.target_idx {
                Some(2) => format!("${:.2}M", truth / 1e6),
                Some(1) => format!("${:.2}B", truth / 1e9),
                _ => format!("{:.0}", truth),
            };
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                q.name,
                t_str,
                fmt(2),
                fmt(3),
                fmt(4),
                fmt(5),
                fmt(6),
                fmt(7),
                fmt(8),
            );
        }
        let _ = writeln!(md, "");
    }

    let out_path = Path::new("/Users/sean/code/rvcs/cellpack/out/diffusion_cell_bench.md");
    std::fs::write(out_path, &md).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!("{md}");
    Ok(())
}
