use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bounds::{
    tier1_conjunction_interval, tier1_target_conjunction_interval, tier2_pair_interval,
};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dae_cell::DiffusionEncoderCellTable;
use cellpack::dae_global::{GlobalAggConfig, GlobalDiffusionLatent};
use cellpack::dae_model::{LoadedDaeModel, PosteriorLatentDraws};
use cellpack::dataset::BitTable;
use cellpack::gp_cell::{InducingGpCellTable, InducingGpConfig, LatentGaussianCellTable};
use cellpack::native_schema::{NativePerson, NativeSchema};
use cellpack::partition::{DoobTreeConfig, OtAvgConfig, partition_doob_tree, partition_ot_avg};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::tensor_t6::StanTensorTable;

enum EvalEngine<'a> {
    Tier1(&'a CellTable),
    Tier2(&'a CellTable),
    Tier3A(&'a LatentGaussianCellTable),
    Tier3B(&'a InducingGpCellTable),
    Tier5AGlobal(&'a GlobalDiffusionLatent),
    Tier5BCell(&'a DiffusionEncoderCellTable),
    Tier6(&'a StanTensorTable),
}

impl<'a> EvalEngine<'a> {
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
            EvalEngine::Tier5AGlobal(g) => g.evaluate_query(&q.predicates, q.target_idx),
            EvalEngine::Tier5BCell(c) => c.evaluate_query(&q.predicates, q.target_idx),
            EvalEngine::Tier6(t6) => t6.evaluate_query(&q.predicates, q.target_idx),
        }
    }
}

fn eval_batch(
    engine: &EvalEngine<'_>,
    queries: &[QuerySpec],
    exact: &[f64],
    scale: f64,
) -> (f64, f64, f64) {
    if let Some(q0) = queries.first() {
        let _ = engine.eval(q0);
    }
    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let t0 = Instant::now();
    for (i, q) in queries.iter().enumerate() {
        let est = engine.eval(q) * scale;
        let truth = exact[i] * scale;
        let err = (est - truth).abs();
        abs_sum += err;
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
    }
    let us_per_q = t0.elapsed().as_secs_f64() * 1e6 / (queries.len().max(1) as f64);
    (
        abs_sum / (queries.len().max(1) as f64),
        rel_sum / (rel_cnt.max(1) as f64),
        us_per_q,
    )
}

fn generative_fidelity_metrics(
    table: &BitTable,
    schema: &NativeSchema,
    samples: &[NativePerson],
    active_cols: &[usize],
) -> (f64, f64, f64, Vec<f64>) {
    let ns = samples.len();
    let c = table.num_cols;
    let valid_cnt = samples
        .iter()
        .filter(|p| p.verify_encoding_invariants(schema))
        .count();
    let valid_pct = 100.0 * (valid_cnt as f64) / (ns.max(1) as f64);

    let true_means = table.col_means();
    let mut samp_counts = vec![0usize; c];
    let mut bit_rows: Vec<Vec<u64>> = Vec::with_capacity(ns);
    for p in samples {
        let words = p.to_bit_words(schema);
        for col in 0..c {
            if ((words[col >> 6] >> (col & 63)) & 1) != 0 {
                samp_counts[col] += 1;
            }
        }
        bit_rows.push(words);
    }
    let inv_ns = 1.0 / (ns.max(1) as f64);
    let mean_1way_abs_err: f64 = (0..c)
        .map(|col| ((samp_counts[col] as f64) * inv_ns - true_means[col]).abs())
        .sum::<f64>()
        / (c as f64);

    let k_sub = active_cols.len().min(32);
    let sub = &active_cols[..k_sub];
    let n_raw = table.num_rows;
    let stride = (n_raw / 50_000).max(1);
    let mut raw_c1 = vec![0.0f64; k_sub];
    let mut raw_c2 = vec![0.0f64; k_sub * k_sub];
    let mut raw_cnt = 0usize;
    for r in (0..n_raw).step_by(stride) {
        let mut bits = [0.0f64; 32];
        for i in 0..k_sub {
            if table.get_bit(r, sub[i]) {
                bits[i] = 1.0;
                raw_c1[i] += 1.0;
            }
        }
        for i in 0..k_sub {
            if bits[i] > 0.0 {
                for j in i + 1..k_sub {
                    raw_c2[i * k_sub + j] += bits[j];
                }
            }
        }
        raw_cnt += 1;
    }
    let mut sam_c1 = vec![0.0f64; k_sub];
    let mut sam_c2 = vec![0.0f64; k_sub * k_sub];
    for words in &bit_rows {
        let mut bits = [0.0f64; 32];
        for i in 0..k_sub {
            let col = sub[i];
            if ((words[col >> 6] >> (col & 63)) & 1) != 0 {
                bits[i] = 1.0;
                sam_c1[i] += 1.0;
            }
        }
        for i in 0..k_sub {
            if bits[i] > 0.0 {
                for j in i + 1..k_sub {
                    sam_c2[i * k_sub + j] += bits[j];
                }
            }
        }
    }
    let mut pair_sq = 0.0;
    let mut pair_n = 0usize;
    for i in 0..k_sub {
        for j in i + 1..k_sub {
            let r_cov = raw_c2[i * k_sub + j] / (raw_cnt as f64)
                - (raw_c1[i] / (raw_cnt as f64)) * (raw_c1[j] / (raw_cnt as f64));
            let s_cov =
                sam_c2[i * k_sub + j] * inv_ns - (sam_c1[i] * inv_ns) * (sam_c1[j] * inv_ns);
            pair_sq += (r_cov - s_cov).powi(2);
            pair_n += 1;
        }
    }
    let pair_cov_rmse = (pair_sq / (pair_n.max(1) as f64)).sqrt();

    let mut w1_targets = vec![0.0f64; schema.num_targets];
    for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        let t_idx = schema.attributes[ai].target_idx.unwrap();
        let max_v = schema.attributes[ai].max_val;
        let mut raw_vals: Vec<f64> = (0..n_raw)
            .step_by(stride)
            .map(|r| (table.targets[t_idx][r] as f64) * max_v)
            .collect();
        let mut sam_vals: Vec<f64> = samples.iter().map(|p| p.cont_values_native[cpos]).collect();
        raw_vals.sort_by(|a, b| a.total_cmp(b));
        sam_vals.sort_by(|a, b| a.total_cmp(b));
        let q_n = 200usize;
        let mut w1 = 0.0;
        for q in 0..q_n {
            let frac = (q as f64 + 0.5) / (q_n as f64);
            let ri = ((frac * (raw_vals.len() as f64)) as usize).min(raw_vals.len() - 1);
            let si = ((frac * (sam_vals.len() as f64)) as usize).min(sam_vals.len() - 1);
            w1 += (raw_vals[ri] - sam_vals[si]).abs();
        }
        w1_targets[t_idx] = w1 / (q_n as f64);
    }

    (valid_pct, mean_1way_abs_err, pair_cov_rmse, w1_targets)
}

fn main() -> Result<(), String> {
    let diag_mode = std::env::args().any(|a| a == "--diag");
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_bench.md");

    eprintln!("[tier6-bench] loading BitTable from {}...", data_path.display());
    let table = BitTable::load(&data_path)?;
    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);

    // Load all 3 Tier 6 models
    let t0_d = Instant::now();
    let t6_direct = StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048/model.cpkt6"),
        0,
    )?;
    let load_d_ms = t0_d.elapsed().as_secs_f64() * 1e3;

    let t0_dk = Instant::now();
    let t6_k500 = StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048_k500/model.cpkt6"),
        0,
    )?;
    let load_dk_ms = t0_dk.elapsed().as_secs_f64() * 1e3;

    let t0_fl = Instant::now();
    let t6_flow = StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_flow/model.cpkt6"),
        4096,
    )?;
    let load_fl_ms = t0_fl.elapsed().as_secs_f64() * 1e3;
    if diag_mode {
        let means = table.col_means();
        let mut rng = ChaCha8Rng::seed_from_u64(202612);
        let active_cols: Vec<usize> = means.iter().enumerate().filter(|&(_, &p)| (0.05..=0.90).contains(&p)).map(|(c, _)| c).collect();
        let mut q_2way = Vec::new();
        for i in 0..120 {
            let mut c2 = Vec::new();
            while c2.len() < 2 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) { c2.push(x); }
            }
            q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
        }
        let mut col_kind = vec![String::new(); table.num_cols];
        for attr in &t6_direct.schema.attributes {
            for &cid in &attr.col_ids {
                if cid < col_kind.len() { col_kind[cid] = attr.kind.clone(); }
            }
        }
        let ex_2 = evaluate_exact_batch(&table, &q_2way);
        let mut rows_d = Vec::new();
        let (mut cc_s, mut cc_n, mut cont_s, mut cont_n, mut ref_s, mut ref_n) = (0.0, 0usize, 0.0, 0usize, 0.0, 0usize);
        for (i, q) in q_2way.iter().enumerate() {
            let truth = ex_2[i] * n;
            if truth < 100.0 { continue; }
            let est = t6_direct.evaluate_query(&q.predicates, None) * n;
            let rel = 100.0 * (est - truth).abs() / truth;
            let c0 = q.predicates[0].0;
            let c1 = q.predicates[1].0;
            let k0 = &col_kind[c0];
            let k1 = &col_kind[c1];
            if k0 == "continuous_target" || k1 == "continuous_target" { cont_s += rel; cont_n += 1; }
            else if k0 == "refined_interval" || k1 == "refined_interval" { ref_s += rel; ref_n += 1; }
            else { cc_s += rel; cc_n += 1; }
            rows_d.push((rel, table.columns[c0].name.clone(), k0.clone(), table.columns[c1].name.clone(), k1.clone(), truth, est));
        }
        rows_d.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("Breakdown: cat-cat ({cc_n})={:.2}% | has-refined ({ref_n})={:.2}% | has-cont ({cont_n})={:.2}%",
            cc_s / cc_n.max(1) as f64, ref_s / ref_n.max(1) as f64, cont_s / cont_n.max(1) as f64);
        println!("Top 20 worst 2-way queries:");
        for (rel, n0, k0, n1, k1, tr, es) in rows_d.iter().take(20) {
            println!("  {rel:6.2}% | {n0} ({k0}) & {n1} ({k1}) | true={tr:.0} est={es:.0}");
        }
        return Ok(());
    }
    eprintln!(
        "[tier6-bench] loaded Tier 6 models: direct={:.2} MB ({load_d_ms:.1} ms), direct_k500={:.2} MB ({load_dk_ms:.1} ms), flow={:.2} MB ({load_fl_ms:.1} ms for 4k QMC bank)",
        t6_direct.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
        t6_k500.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
        t6_flow.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
    );

    // Load Tier 5-Unified + build Tiers 1, 2, 3A, 3B, 5B-Unified at k_min=500 for exact side-by-side comparison
    eprintln!("[tier6-bench] loading Tier 5-Unified & building k_min=500 baseline tiers...");
    let t5_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier5_unified");
    let loaded_t5 = LoadedDaeModel::load(&t5_dir.join("model.cpkdae"))?;
    let posteriors_t5 = PosteriorLatentDraws::load(&t5_dir.join("posteriors.cpklat"))?;
    let t5a = GlobalDiffusionLatent::new(loaded_t5.clone(), GlobalAggConfig::default());

    let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let qmode = QuantMode::DyadicBits(8);
    let k_min = 500usize;
    let p_dt = partition_doob_tree(&pca_sketch, DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None });
    let p_base = partition_ot_avg(
        &pca_sketch,
        OtAvgConfig { k_min, max_cells: Some(p_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 },
    );

    let ct1 = CellTable::build_from_partition(&table, "t1", k_min, &p_base.cells, qmode, Tier2Config::default())?;
    let ct2 = CellTable::build_from_partition(&table, "t2", k_min, &p_base.cells, qmode, Tier2Config { max_rank: 4, spectral_trigger: 0.0 })?;
    let t3a = LatentGaussianCellTable::build_from_partition(&table, "t3a", k_min, &p_base.cells, qmode, 4, 16)?;
    let t3b = InducingGpCellTable::from_latent_gp(
        &t3a,
        InducingGpConfig { num_inducing_means: 96, num_inducing_cov: 64, gp_ridge: 1e-4, override_eps: Some(0.05) },
    );
    let t5b = DiffusionEncoderCellTable::build_from_posteriors_v2(
        &table,
        loaded_t5.schema.clone(),
        loaded_t5.decoder.clone(),
        &posteriors_t5,
        "t5u-r12-rel",
        k_min,
        &p_base.cells,
        12,
        16,
        Some(0.04),
        Some(0.25),
        true,
    )?;

    // Build IDENTICAL Seed 202612 query suite as dae_bench.rs & tier5_unified_bench.rs!
    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let get = |name: &str| -> usize { *col_map.get(name).unwrap_or_else(|| panic!("missing {name}")) };
    let veh2 = get("VEH_2");
    let veh3 = get("VEH_3");
    let veh4 = get("VEH_4");
    let elep200 = get("ELEP_ge_200");
    let elep400 = get("ELEP_ge_400");
    let mar1 = get("MAR_1");
    let hht1 = get("HHT_1");
    let ten1 = get("TEN_1");
    let hfl3 = get("HFL_3");
    let hincp100k = get("HINCP_ge_100000");
    let hincp200k = get("HINCP_ge_200000");
    let valp1m = get("VALP_ge_1000000");
    let st_ca = get("STATE_06");
    let st_tx = get("STATE_48");
    let st_fl = get("STATE_12");
    let st_ny = get("STATE_36");
    let st_hi = get("STATE_15");
    let st_ak = get("STATE_02");
    let puma_00700 = get("PUMA_00700");
    let puma_00100 = get("PUMA_00100");
    let means = table.col_means();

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

    let (n_2w, n_3w, n_4w, n_sum) = (120usize, 120usize, 80usize, 60usize);
    let mut q_2way = Vec::with_capacity(n_2w);
    let mut q_3way = Vec::with_capacity(n_3w);
    let mut q_4way = Vec::with_capacity(n_4w);
    let mut q_sum = Vec::with_capacity(n_sum);

    for i in 0..n_2w {
        let mut c2 = Vec::new();
        while c2.len() < 2 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) { c2.push(x); }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_3w {
        let mut c3 = Vec::new();
        if i < n_3w / 3 {
            let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == a { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            c3 = vec![top_states[rng.gen_range(0..top_states.len())], a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) { c3.push(x); }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_4w {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) { c4.push(x); }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_sum {
        let mut c2 = Vec::new();
        if i < n_sum / 2 {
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

    eprintln!("[tier6-bench] computing exact ground truth on 1.34M rows...");
    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    let mb_ct1 = ct1.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let mb_ct2 = ct2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let mb_t3a = t3a.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t3b = t3b.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t5a = t5a.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t5b = t5b.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t6d = t6_direct.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t6k = t6_k500.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_t6f = t6_flow.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

    let min_k500_hhs = t6_k500.weights_f64.iter().copied().fold(f64::INFINITY, f64::min) * n;

    let mut md = String::new();
    let _ = writeln!(md, "# Tier 6 Benchmark: Stan Sum-to-Zero Multi-Way Tensor & Continuous Neural Diffusion-Flow (`1,343,045 × 1,351` ACS PUMS)\n");
    let _ = writeln!(md, "- Raw bit-packed table: **{raw_mb:.2} MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` -> **145 native attributes**).");
    let _ = writeln!(md, "- **Tier 6A (`Direct R=2048`):** `{mb_t6d:.2} MB` (`{:.1}x` compression, 0 cells, loaded in `{load_d_ms:.1} ms`), train `{:.1}s`.", raw_mb / mb_t6d, t6_direct.metrics["train_seconds"].as_f64().unwrap_or(0.0));
    let _ = writeln!(md, "- **Tier 6A-k500 (`Direct R=2048, w_r*N >= 500`):** `{mb_t6k:.2} MB` (`{:.1}x` compression, min component mass `{min_k500_hhs:.1} HHs`, loaded in `{load_dk_ms:.1} ms`), train `{:.1}s`.", raw_mb / mb_t6k, t6_k500.metrics["train_seconds"].as_f64().unwrap_or(0.0));
    let _ = writeln!(md, "- **Tier 6B (`Neural Flow 4-step, 4k QMC cache`):** `{mb_t6f:.2} MB` (`{:.1}x` compression, 0 cells, 4,096 QMC bank materialized in `{load_fl_ms:.1} ms` via NEON `dot4_f32`), train `{:.1}s`.\n", raw_mb / mb_t6f, t6_flow.metrics["train_seconds"].as_f64().unwrap_or(0.0));

    let rows: Vec<(String, f64, String, EvalEngine<'_>)> = vec![
        ("Tier 1 (Cell Marginals, k=500)".into(), mb_ct1, format!("{:.1}x", raw_mb / mb_ct1), EvalEngine::Tier1(&ct1)),
        ("Tier 2 (r=4 Cov, k=500)".into(), mb_ct2, format!("{:.1}x", raw_mb / mb_ct2), EvalEngine::Tier2(&ct2)),
        ("Tier 3A Latent-GP (r=4, k=500)".into(), mb_t3a, format!("{:.1}x", raw_mb / mb_t3a), EvalEngine::Tier3A(&t3a)),
        ("Tier 3B Inducing-GP (ov≤0.05, k=500)".into(), mb_t3b, format!("{:.1}x", raw_mb / mb_t3b), EvalEngine::Tier3B(&t3b)),
        ("Tier 5A-Unified (0 cells, 16k QMC)".into(), mb_t5a, format!("{:.1}x (0 cells)", raw_mb / mb_t5a), EvalEngine::Tier5AGlobal(&t5a)),
        ("Tier 5B-Unified (k=500, r=12 rel-ov)".into(), mb_t5b, format!("{:.1}x", raw_mb / mb_t5b), EvalEngine::Tier5BCell(&t5b)),
        ("**Tier 6A: Direct Stan Tensor (`R=2048`, 0 cells)**".into(), mb_t6d, format!("{:.1}x (0 cells)", raw_mb / mb_t6d), EvalEngine::Tier6(&t6_direct)),
        ("**Tier 6A-k500: Direct Stan Tensor (`w_r*N≥500`)**".into(), mb_t6k, format!("{:.1}x (min {min_k500_hhs:.0}HH)", raw_mb / mb_t6k), EvalEngine::Tier6(&t6_k500)),
        ("**Tier 6B: Neural Flow Stan Tensor (`0 cells`)**".into(), mb_t6f, format!("{:.1}x (0 cells, 4k)", raw_mb / mb_t6f), EvalEngine::Tier6(&t6_flow)),
    ];

    eprintln!("[tier6-bench] evaluating batch query suites (2-way, 3-way, 4-way, SUM(ELEP))...");
    let _ = writeln!(md, "## Full 145-Attribute Batch Query Benchmark (Exact Seed `202612` Suite)\n");
    let _ = writeln!(md, "| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |");
    let _ = writeln!(md, "|---|---:|---|---:|---:|---:|---:|---:|");
    for (lbl, mb, note, eng) in &rows {
        let (e2, r2, _) = eval_batch(eng, &q_2way, &ex_2, n);
        let (e3, r3, lat3) = eval_batch(eng, &q_3way, &ex_3, n);
        let (e4, r4, _) = eval_batch(eng, &q_4way, &ex_4, n);
        let (_, rs, _) = eval_batch(eng, &q_sum, &ex_s, n * 600.0);
        let _ = writeln!(md, "| {lbl} | {mb:.2} | {note} | {e2:.1} ({r2:.2}%) | {e3:.1} ({r3:.2}%) | {e4:.1} ({r4:.2}%) | {rs:.2}% | {lat3:.1} |");
    }

    // Named household queries
    let _ = writeln!(md, "\n## Named Household Queries (8 Core ACS PUMS Queries)\n");
    let _ = writeln!(md, "| Query | True | Tier 3A GP | Tier 5B-Unified | **Tier 6A (`R=2048`)** | **Tier 6A-k500** | **Tier 6B (`Flow`)** |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    for (qi, q) in named.iter().enumerate() {
        let scale = match q.target_idx {
            Some(2) => n * 600.0,
            Some(1) => n * 350_000.0,
            _ => n,
        };
        let truth = ex_named[qi] * scale;
        let fmt_val = |val: f64| -> String {
            let rel = if truth > 0.0 { 100.0 * (val - truth).abs() / truth } else { 0.0 };
            match q.target_idx {
                Some(2) => format!("${:.2}M ({:.2}%)", val / 1e6, rel),
                Some(1) => format!("${:.2}B ({:.2}%)", val / 1e9, rel),
                _ => format!("{:.0} ({:.2}%)", val, rel),
            }
        };
        let t_str = match q.target_idx {
            Some(2) => format!("${:.2}M", truth / 1e6),
            Some(1) => format!("${:.2}B", truth / 1e9),
            _ => format!("{:.0}", truth),
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} |",
            q.name,
            t_str,
            fmt_val(rows[2].3.eval(q) * scale),
            fmt_val(rows[5].3.eval(q) * scale),
            fmt_val(rows[6].3.eval(q) * scale),
            fmt_val(rows[7].3.eval(q) * scale),
            fmt_val(rows[8].3.eval(q) * scale),
        );
    }

    // GROUP BY STATE
    let state_pos = t6_direct.schema.find_cat_attr_pos("STATE").unwrap();
    let state_attr = &t6_direct.schema.attributes[t6_direct.schema.cat_attr_indices[state_pos]];
    let g_preds = [(veh2, false), (elep200, false), (mar1, false)];
    let state_queries: Vec<QuerySpec> = state_attr
        .col_ids
        .iter()
        .enumerate()
        .map(|(s, &cid)| QuerySpec {
            id: s,
            name: format!("st_{s}"),
            group: "gb".into(),
            predicates: vec![(cid, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        })
        .collect();
    let ex_st = evaluate_exact_batch(&table, &state_queries);
    let eval_gb = |t6: &StanTensorTable| -> (f64, f64, f64) {
        let t0 = Instant::now();
        let (tot, grp) = t6.evaluate_group_by(&g_preds, None, state_pos);
        let us = t0.elapsed().as_secs_f64() * 1e6;
        let gap = (tot - grp.iter().sum::<f64>()).abs();
        let mae: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);
        (mae, us, gap)
    };
    let (mae_6d, us_6d, gap_6d) = eval_gb(&t6_direct);
    let (mae_6k, us_6k, gap_6k) = eval_gb(&t6_k500);
    let (mae_6f, us_6f, gap_6f) = eval_gb(&t6_flow);
    let _ = writeln!(
        md,
        "\n**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** Tier 6A MAE = `{mae_6d:.1} HHs` ({us_6d:.1} µs, gap `{gap_6d:.2e}`) | Tier 6A-k500 MAE = `{mae_6k:.1} HHs` ({us_6k:.1} µs, gap `{gap_6k:.2e}`) | Tier 6B Flow MAE = `{mae_6f:.1} HHs` ({us_6f:.1} µs, gap `{gap_6f:.2e}`).\n"
    );

    // Rare-query stress tests
    let rare_specs: Vec<(&str, Vec<(usize, bool)>)> = vec![
        ("CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1", vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)]),
        ("HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)]),
        ("AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)]),
    ];
    let rare_qs: Vec<QuerySpec> = rare_specs.iter().enumerate().map(|(idx, (nm, p))| QuerySpec {
        id: idx, name: (*nm).into(), group: "rare".into(), predicates: p.clone(), target_idx: None, weight: 1.0,
    }).collect();
    let ex_rare = evaluate_exact_batch(&table, &rare_qs);
    let _ = writeln!(md, "## Rare 5-Way / 6-Way Query Stress Test\n");
    let _ = writeln!(md, "| Rare Query | True | Tier 5B-Unified (`k=500`) | **Tier 6A (`R=2048`)** | **Tier 6A-k500** | **Tier 6B (`Flow`)** |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|");
    for (qi, (nm, preds)) in rare_specs.iter().enumerate() {
        let truth = ex_rare[qi] * n;
        let fmt = |v: f64| -> String {
            let rel = if truth > 0.0 { 100.0 * (v - truth).abs() / truth } else { 0.0 };
            format!("{v:.1} ({rel:.1}%)")
        };
        let _ = writeln!(
            md,
            "| {nm} | {truth:.0} | {} | {} | {} | {} |",
            fmt(t5b.evaluate_query(preds, None) * n),
            fmt(t6_direct.evaluate_query(preds, None) * n),
            fmt(t6_k500.evaluate_query(preds, None) * n),
            fmt(t6_flow.evaluate_query(preds, None) * n),
        );
    }

    // Generative fidelity audit (20,000 unconditional + 500 conditional CA)
    eprintln!("[tier6-bench] running generative fidelity audit (20,000 unconditional + 500 conditional CA)...");
    let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
    let s_6d: Vec<NativePerson> = (0..20_000).map(|_| t6_direct.sample_unconditional(&mut gen_rng)).collect();
    let s_6k: Vec<NativePerson> = (0..20_000).map(|_| t6_k500.sample_unconditional(&mut gen_rng)).collect();
    let s_6f: Vec<NativePerson> = (0..20_000).map(|_| t6_flow.sample_unconditional(&mut gen_rng)).collect();
    let flow_gen = t6_flow.flow_generator.as_ref().unwrap();
    let s_6fc: Vec<NativePerson> = (0..20_000).map(|_| flow_gen.sample_person_continuous(&t6_flow.schema, &mut gen_rng)).collect();

    let _ = writeln!(md, "\n## Generative Fidelity Audit (20,000 Unconditional Native-Encoding Samples)\n");
    let _ = writeln!(md, "| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for (lbl, sam) in [
        ("**Tier 6A: Direct Stan Tensor (`R=2048`)**", &s_6d),
        ("**Tier 6A-k500: Direct Stan Tensor (`w_r*N≥500`)**", &s_6k),
        ("**Tier 6B: Neural Flow (`4k cached bank`)**", &s_6f),
        ("**Tier 6B: Neural Flow (`fresh continuous z0`)**", &s_6fc),
    ] {
        let (v, e1, pc, w1) = generative_fidelity_metrics(&table, &t6_direct.schema, sam, &active_cols);
        let _ = writeln!(md, "| {lbl} | {v:.2}% | {e1:.5} | {pc:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1[0], w1[1], w1[2], w1[3]);
    }

    // 500 Conditional CA Synthetic Households
    let ca_preds = [(st_ca, false), (veh2, false), (elep200, false), (mar1, false)];
    let mut true_hincp = Vec::new();
    let mut true_elep = Vec::new();
    let mut true_valp = Vec::new();
    for r in 0..table.num_rows {
        if table.get_bit(r, st_ca) && table.get_bit(r, veh2) && table.get_bit(r, elep200) && table.get_bit(r, mar1) {
            true_hincp.push((table.targets[1][r] as f64) * 350_000.0);
            true_elep.push((table.targets[2][r] as f64) * 600.0);
            true_valp.push((table.targets[3][r] as f64) * 1_500_000.0);
        }
    }
    let cpos_h = t6_direct.schema.target_to_cont_pos[1].unwrap();
    let cpos_e = t6_direct.schema.target_to_cont_pos[2].unwrap();
    let cpos_v = t6_direct.schema.target_to_cont_pos[3].unwrap();
    let stats_of = |vals: &[f64], cap: f64| -> (f64, f64, f64) {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let mean = s.iter().sum::<f64>() / (s.len().max(1) as f64);
        let med = s[s.len() / 2];
        let cap_pct = 100.0 * s.iter().filter(|&&v| v >= cap - 1.0).count() as f64 / (s.len().max(1) as f64);
        (mean, med, cap_pct)
    };
    let c_6d = t6_direct.sample_conditional(&ca_preds, 500, &mut gen_rng);
    let c_6f = t6_flow.sample_conditional(&ca_preds, 500, &mut gen_rng);
    let check_cond = |samples: &[NativePerson]| -> (usize, usize, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut valid, mut sat) = (0usize, 0usize);
        let (mut hi, mut el, mut va) = (Vec::new(), Vec::new(), Vec::new());
        for p in samples {
            if p.verify_encoding_invariants(&t6_direct.schema) { valid += 1; }
            let w = p.to_bit_words(&t6_direct.schema);
            let bit = |c: usize| ((w[c >> 6] >> (c & 63)) & 1) != 0;
            if bit(st_ca) && bit(veh2) && bit(elep200) && bit(mar1) { sat += 1; }
            hi.push(p.cont_values_native[cpos_h]);
            el.push(p.cont_values_native[cpos_e]);
            va.push(p.cont_values_native[cpos_v]);
        }
        (valid, sat, hi, el, va)
    };
    let (vd, sd, hi_d, el_d, va_d) = check_cond(&c_6d);
    let (vf, sf, hi_f, el_f, va_f) = check_cond(&c_6f);
    let (th_m, th_med, th_cap) = stats_of(&true_hincp, 350_000.0);
    let (te_m, te_med, te_cap) = stats_of(&true_elep, 600.0);
    let (tv_m, tv_med, tv_cap) = stats_of(&true_valp, 1_500_000.0);
    let (dh_m, dh_med, dh_cap) = stats_of(&hi_d, 350_000.0);
    let (de_m, de_med, de_cap) = stats_of(&el_d, 600.0);
    let (dv_m, dv_med, dv_cap) = stats_of(&va_d, 1_500_000.0);
    let (fh_m, fh_med, fh_cap) = stats_of(&hi_f, 350_000.0);
    let (fe_m, fe_med, fe_cap) = stats_of(&el_f, 600.0);
    let (fv_m, fv_med, fv_cap) = stats_of(&va_f, 1_500_000.0);

    let _ = writeln!(md, "\n## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs {} True HHs)\n", true_hincp.len());
    let _ = writeln!(md, "- Tier 6A Direct (`R=2048`): **{vd}/500** valid, **{sd}/500** predicate-matching | Tier 6B Flow: **{vf}/500** valid, **{sf}/500** predicate-matching.\n");
    let _ = writeln!(md, "| Continuous Target | Ground-Truth Mean / Med (Cap%) | Tier 6A Direct Mean / Med (Cap%) | Tier 6B Flow Mean / Med (Cap%) |");
    let _ = writeln!(md, "|---|---:|---:|---:|");
    let _ = writeln!(md, "| `HINCP` ($/yr, cap $350k) | ${th_m:.0} / ${th_med:.0} ({th_cap:.1}%) | ${dh_m:.0} / ${dh_med:.0} ({dh_cap:.1}%) | ${fh_m:.0} / ${fh_med:.0} ({fh_cap:.1}%) |");
    let _ = writeln!(md, "| `ELEP` ($/mo, cap $600) | ${te_m:.1} / ${te_med:.1} ({te_cap:.1}%) | ${de_m:.1} / ${de_med:.1} ({de_cap:.1}%) | ${fe_m:.1} / ${fe_med:.1} ({fe_cap:.1}%) |");
    let _ = writeln!(md, "| `VALP` ($, cap $1.5M) | ${tv_m:.0} / ${tv_med:.0} ({tv_cap:.1}%) | ${dv_m:.0} / ${dv_med:.0} ({dv_cap:.1}%) | ${fv_m:.0} / ${fv_med:.0} ({fv_cap:.1}%) |");

    let show_attrs = ["STATE", "VEH", "MAR", "TEN", "HFL", "AGEP", "ELEP", "HINCP", "VALP"];
    let _ = writeln!(md, "\n### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)\n");
    for (idx, p) in c_6d.iter().take(3).enumerate() {
        let _ = writeln!(md, "- **Tier 6A Direct #{idx}:** {}", p.describe(&t6_direct.schema, &show_attrs));
    }
    for (idx, p) in c_6f.iter().take(3).enumerate() {
        let _ = writeln!(md, "- **Tier 6B Flow #{idx}:** {}", p.describe(&t6_flow.schema, &show_attrs));
    }

    if let Some(parent) = out_md_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    println!("{md}");
    Ok(())
}
