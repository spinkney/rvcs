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
use cellpack::dae_model::{LoadedDaeModel, PosteriorLatentDraws};
use cellpack::dataset::BitTable;
use cellpack::gp_cell::{InducingGpCellTable, InducingGpConfig, LatentGaussianCellTable};
use cellpack::native_schema::{NativePerson, NativeSchema};
use cellpack::partition::{DoobTreeConfig, OtAvgConfig, partition_doob_tree, partition_ot_avg};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;

enum EvalEngine<'a> {
    Tier1(&'a CellTable),
    Tier2(&'a CellTable),
    Tier3A(&'a LatentGaussianCellTable),
    Tier3B(&'a InducingGpCellTable),
    Tier5BCell(&'a DiffusionEncoderCellTable),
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
            EvalEngine::Tier5BCell(c) => c.evaluate_query(&q.predicates, q.target_idx),
        }
    }
}

fn eval_batch(
    engine: &EvalEngine<'_>,
    queries: &[QuerySpec],
    exact: &[f64],
    scale: f64,
) -> (f64, f64, f64) {
    // Warm up 1 query for Rayon thread pool steadiness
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

    let mut w1_targets = Vec::with_capacity(schema.cont_attr_indices.len());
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
        w1_targets.push(w1 / (q_n as f64));
    }

    (valid_pct, mean_1way_abs_err, pair_cov_rmse, w1_targets)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/arm2_fast64");
    let mut out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/arm2_cell_bench.md");
    let mut smoke = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" if i + 1 < args.len() => {
                model_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_md_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--smoke" => {
                smoke = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    eprintln!("[arm2-eval] loading BitTable from {}...", data_path.display());
    let mut table = BitTable::load(&data_path)?;
    let loaded = LoadedDaeModel::load(&model_dir.join("model.cpkdae"))?;
    let posteriors = PosteriorLatentDraws::load(&model_dir.join("posteriors.cpklat"))?;

    if loaded.schema.num_rows < table.num_rows {
        let keep = loaded.schema.num_rows;
        table.num_rows = keep;
        table.words.truncate(keep * table.words_per_row);
        for t in &mut table.targets {
            t.truncate(keep);
        }
        eprintln!("[arm2-eval] sliced BitTable to match model rows={keep}");
    }

    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);
    let dec_mb = loaded.decoder.compressed_bytes() as f64 / (1024.0 * 1024.0);
    let enc_mb = loaded.encoder.compressed_bytes() as f64 / (1024.0 * 1024.0);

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

    // Identical query suite & seed (202612) to dae_bench.rs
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

    let n_2w = if smoke { 40 } else { 120 };
    let n_3w = if smoke { 40 } else { 120 };
    let n_4w = if smoke { 30 } else { 80 };
    let n_sum = if smoke { 30 } else { 60 };

    let mut q_2way = Vec::with_capacity(n_2w);
    let mut q_3way = Vec::with_capacity(n_3w);
    let mut q_4way = Vec::with_capacity(n_4w);
    let mut q_sum = Vec::with_capacity(n_sum);

    for i in 0..n_2w {
        let mut c2 = Vec::new();
        while c2.len() < 2 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) {
                c2.push(x);
            }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_3w {
        let mut c3 = Vec::new();
        if i < n_3w / 3 {
            let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == a {
                b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            }
            let st = top_states[rng.gen_range(0..top_states.len())];
            c3 = vec![st, a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) {
                    c3.push(x);
                }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_4w {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) {
                c4.push(x);
            }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_sum {
        let mut c2 = Vec::new();
        if i < n_sum / 2 {
            c2.push(elep200);
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == elep200 {
                b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            }
            c2.push(b);
        } else {
            while c2.len() < 2 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) {
                    c2.push(x);
                }
            }
        }
        q_sum.push(QuerySpec { id: i, name: format!("qs_{i}"), group: "sum".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: Some(2), weight: 1.0 });
    }

    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let dae_sketch = posteriors.row_mean_sketch();
    let qmode = QuantMode::DyadicBits(8);

    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Arm 2 (Tier 5B-v2): Fast SIMD 1-Layer Trunk + `D_Z={}`, `gamma={}`, `r=12` + Relative-Aware Overrides (`{} × {}` ACS PUMS)\n",
        loaded.config.latent_dim,
        loaded.config.gamma,
        table.num_rows,
        table.num_cols,
    );
    let _ = writeln!(
        md,
        "- Raw bit-packed table: **{:.2} MB** (`{} rows × {} binary cols + {} continuous targets` -> **{} native attributes**).",
        raw_mb,
        table.num_rows,
        table.num_cols,
        table.targets.len(),
        loaded.schema.attributes.len(),
    );
    let _ = writeln!(
        md,
        "- Arm 2 model (`{}`): `trunk_kind={}`, `D_Z={}`, `dec_hidden={}` (`feat_dim={}`), `enc_width={}`, `gamma={}`, decoder **{:.2} MB**, encoder **{:.2} MB**.",
        model_dir.display(),
        loaded.trunk_kind(),
        loaded.config.latent_dim,
        loaded.config.dec_hidden,
        loaded.decoder.hidden_dim,
        loaded.config.enc_width,
        loaded.config.gamma,
        dec_mb,
        enc_mb,
    );
    let _ = writeln!(md, "- Training diagnostics: `{}`.\n", loaded.metrics);

    let k_mins: &[usize] = if smoke { &[500] } else { &[500, 100] };
    let mut best_t5b_for_gen_pca: Option<DiffusionEncoderCellTable> = None;
    let mut best_t5b_for_gen_dae: Option<DiffusionEncoderCellTable> = None;

    for &k_min in k_mins {
        eprintln!("[arm2-eval] building partitions & Tiers 1, 2, 3A, 3B, 5B-v2 at k_min={k_min}...");
        let p_dt = partition_doob_tree(&pca_sketch, DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None });
        let p_base = if k_min >= 250 {
            partition_ot_avg(&pca_sketch, OtAvgConfig { k_min, max_cells: Some(p_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 })
        } else {
            p_dt.clone()
        };
        let p_dae_dt = partition_doob_tree(&dae_sketch, DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None });
        let p_dae = if k_min >= 250 {
            partition_ot_avg(&dae_sketch, OtAvgConfig { k_min, max_cells: Some(p_dae_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 })
        } else {
            p_dae_dt.clone()
        };

        let ct1 = CellTable::build_from_partition(&table, "t1", k_min, &p_base.cells, qmode, Tier2Config::default())?;
        let ct1_mb = ct1.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);

        let ct2 = CellTable::build_from_partition(&table, "t2", k_min, &p_base.cells, qmode, Tier2Config { max_rank: 4, spectral_trigger: 0.0 })?;
        let ct2_mb = ct2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);

        let t3a = LatentGaussianCellTable::build_from_partition(&table, "t3a", k_min, &p_base.cells, qmode, 4, 16)?;
        let t3a_mb = t3a.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let t3b = InducingGpCellTable::from_latent_gp(
            &t3a,
            InducingGpConfig { num_inducing_means: 96, num_inducing_cov: 64, gp_ridge: 1e-4, override_eps: Some(0.05) },
        );
        let t3b_mb = t3b.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        // Tier 5B-v2 ablation matrix: r=6 vs r=12, pure vs abs-only ov<=0.04 vs rel-aware ov (0.04 / 25%), PCA vs dAE partition
        let t0_r6 = Instant::now();
        let t5b_r6_pure = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-r6-pure", k_min, &p_base.cells, 6, 12, None, None, true,
        )?;
        let build_r6_s = t0_r6.elapsed().as_secs_f64();

        let t5b_r6_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-r6-rel", k_min, &p_base.cells, 6, 12, Some(0.04), Some(0.25), true,
        )?;

        let t0_r12 = Instant::now();
        let t5b_r12_pure = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-r12-pure", k_min, &p_base.cells, 12, 16, None, None, true,
        )?;
        let build_r12_s = t0_r12.elapsed().as_secs_f64();

        let t5b_r12_ov04 = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-r12-ov04", k_min, &p_base.cells, 12, 16, Some(0.04), None, true,
        )?;

        let t5b_r12_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-r12-rel", k_min, &p_base.cells, 12, 16, Some(0.04), Some(0.25), true,
        )?;

        let t5b_dae_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5b2-dae-r12-rel", k_min, &p_dae.cells, 12, 16, Some(0.04), Some(0.25), true,
        )?;

        let mb_of = |t: &DiffusionEncoderCellTable| t.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

        let _ = writeln!(md, "## Results at `k_min = {k_min}` ({} PCA cells / {} dAE cells)\n", p_base.cells.len(), p_dae.cells.len());
        let _ = writeln!(
            md,
            "| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |"
        );
        let _ = writeln!(md, "|---|---:|---|---:|---:|---:|---:|---:|");

        let rows: Vec<(String, f64, String, EvalEngine<'_>)> = vec![
            ("Tier 1 (Cell Marginals)".into(), ct1_mb, format!("{:.1}x", raw_mb / ct1_mb), EvalEngine::Tier1(&ct1)),
            ("Tier 2 (r=4 Cov)".into(), ct2_mb, format!("{:.1}x", raw_mb / ct2_mb), EvalEngine::Tier2(&ct2)),
            ("Tier 3A Latent-GP (r=4)".into(), t3a_mb, format!("{:.1}x", raw_mb / t3a_mb), EvalEngine::Tier3A(&t3a)),
            ("Tier 3B Inducing-GP (ov≤0.05)".into(), t3b_mb, format!("{:.1}x (ov {:.1}%)", raw_mb / t3b_mb, t3b.override_fraction * 100.0), EvalEngine::Tier3B(&t3b)),
            ("Tier 5B-v2 (r=6, pure)".into(), mb_of(&t5b_r6_pure), format!("{:.1}x (agg {:.1}s, var {:.0}%)", raw_mb / mb_of(&t5b_r6_pure), build_r6_s, t5b_r6_pure.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r6_pure)),
            ("Tier 5B-v2 (r=6, rel-ov 0.04/25%)".into(), mb_of(&t5b_r6_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_r6_rel), t5b_r6_rel.override_fraction * 100.0, t5b_r6_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r6_rel)),
            ("Tier 5B-v2 (r=12, pure)".into(), mb_of(&t5b_r12_pure), format!("{:.1}x (agg {:.1}s, var {:.0}%)", raw_mb / mb_of(&t5b_r12_pure), build_r12_s, t5b_r12_pure.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r12_pure)),
            ("Tier 5B-v2 (r=12, ov≤0.04)".into(), mb_of(&t5b_r12_ov04), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_r12_ov04), t5b_r12_ov04.override_fraction * 100.0, t5b_r12_ov04.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r12_ov04)),
            ("**Tier 5B-v2 (r=12, rel-ov 0.04/25%)**".into(), mb_of(&t5b_r12_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_r12_rel), t5b_r12_rel.override_fraction * 100.0, t5b_r12_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r12_rel)),
            ("**Tier 5B-v2 dAE-Part (r=12, rel-ov 0.04/25%)**".into(), mb_of(&t5b_dae_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_dae_rel), t5b_dae_rel.override_fraction * 100.0, t5b_dae_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_dae_rel)),
        ];

        for (lbl, mb, note, eng) in &rows {
            let (e2, r2, _) = eval_batch(eng, &q_2way, &ex_2, n);
            let (e3, r3, lat3) = eval_batch(eng, &q_3way, &ex_3, n);
            let (e4, r4, _) = eval_batch(eng, &q_4way, &ex_4, n);
            let (_, rs, _) = eval_batch(eng, &q_sum, &ex_s, n * 600.0);
            let _ = writeln!(
                md,
                "| {lbl} | {mb:.2} | {note} | {e2:.1} ({r2:.2}%) | {e3:.1} ({r3:.2}%) | {e4:.1} ({r4:.2}%) | {rs:.2}% | {lat3:.1} |"
            );
            eprintln!("[k_min={k_min}] {lbl}: 2w={r2:.2}% 3w={r3:.2}% 4w={r4:.2}% sum={rs:.2}% lat3={lat3:.1}us");
        }

        let _ = writeln!(md, "\n### Named Household Queries (`k_min = {k_min}`)\n");
        let _ = writeln!(
            md,
            "| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | T5B-v2 r=12 pure | T5B-v2 r=12 ov≤0.04 | **T5B-v2 r=12 rel-ov** | **T5B-v2 dAE-Part rel-ov** |"
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
        for (qi, q) in named.iter().enumerate() {
            let scale = match q.target_idx {
                Some(2) => n * 600.0,
                Some(1) => n * 350_000.0,
                _ => n,
            };
            let truth = ex_named[qi] * scale;
            let fmt_val = |val: f64| -> String {
                let rel = if truth > 0.0 {
                    100.0 * (val - truth).abs() / truth
                } else {
                    0.0
                };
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
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                q.name,
                t_str,
                fmt_val(rows[2].3.eval(q) * scale),
                fmt_val(rows[3].3.eval(q) * scale),
                fmt_val(rows[6].3.eval(q) * scale),
                fmt_val(rows[7].3.eval(q) * scale),
                fmt_val(rows[8].3.eval(q) * scale),
                fmt_val(rows[9].3.eval(q) * scale),
            );
        }

        // GROUP BY STATE check on `VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`
        let state_pos = loaded.schema.find_cat_attr_pos("STATE").unwrap();
        let state_attr = &loaded.schema.attributes[loaded.schema.cat_attr_indices[state_pos]];
        let g_preds = [(veh2, false), (elep200, false), (mar1, false)];
        let t_gb0 = Instant::now();
        let (tot_pca, grp_pca) = t5b_r12_rel.evaluate_group_by(&g_preds, None, state_pos);
        let gb_pca_ms = t_gb0.elapsed().as_secs_f64() * 1e3;
        let t_gb1 = Instant::now();
        let (tot_dae, grp_dae) = t5b_dae_rel.evaluate_group_by(&g_preds, None, state_pos);
        let gb_dae_ms = t_gb1.elapsed().as_secs_f64() * 1e3;

        let sum_gap_pca = (tot_pca - grp_pca.iter().sum::<f64>()).abs();
        let sum_gap_dae = (tot_dae - grp_dae.iter().sum::<f64>()).abs();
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
        let mae_pca: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_pca[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);
        let mae_dae: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_dae[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);
        let _ = writeln!(
            md,
            "\n**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5B-v2 PCA-Part MAE = `{mae_pca:.1} HHs` ({gb_pca_ms:.1} ms, gap `{sum_gap_pca:.2e}`), T5B-v2 dAE-Part MAE = `{mae_dae:.1} HHs` ({gb_dae_ms:.1} ms, gap `{sum_gap_dae:.2e}`).\n"
        );

        if best_t5b_for_gen_pca.is_none() {
            best_t5b_for_gen_pca = Some(t5b_r12_rel);
            best_t5b_for_gen_dae = Some(t5b_dae_rel);
        }
    }

    // Generative Fidelity Audit (20,000 samples)
    let n_gen = if smoke { 4_000 } else { 20_000 };
    eprintln!("[arm2-eval] running generative fidelity audit ({n_gen} unconditional samples)...");
    let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
    let pca_ref = best_t5b_for_gen_pca.as_ref().unwrap();
    let dae_ref = best_t5b_for_gen_dae.as_ref().unwrap();
    let pca_samples: Vec<NativePerson> = (0..n_gen).map(|_| pca_ref.sample_unconditional(&mut gen_rng)).collect();
    let dae_samples: Vec<NativePerson> = (0..n_gen).map(|_| dae_ref.sample_unconditional(&mut gen_rng)).collect();

    let (vp, e1p, pcp, w1p) = generative_fidelity_metrics(&table, &loaded.schema, &pca_samples, &active_cols);
    let (vd, e1d, pcd, w1d) = generative_fidelity_metrics(&table, &loaded.schema, &dae_samples, &active_cols);

    let _ = writeln!(md, "## Generative Fidelity Audit ({n_gen} Unconditional Native-Encoding Samples)\n");
    let _ = writeln!(
        md,
        "| Model | Encoding Validity | Mean 1-way Marginal Abs Err (all 1,351 cols) | Pairwise Cov RMSE (32 active cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| **Tier 5B-v2 PCA-Part (`k_min=500, r=12`)** | {vp:.2}% | {e1p:.5} | {pcp:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |",
        w1p[0], w1p[1], w1p[2], w1p[3]
    );
    let _ = writeln!(
        md,
        "| **Tier 5B-v2 dAE-Part (`k_min=500, r=12`)** | {vd:.2}% | {e1d:.5} | {pcd:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |",
        w1d[0], w1d[1], w1d[2], w1d[3]
    );

    let show_attrs = ["STATE", "VEH", "MAR", "TEN", "HFL", "AGEP", "ELEP", "HINCP", "VALP"];
    let cond_samples = pca_ref.sample_conditional(&[(st_ca, false), (veh2, false), (elep200, false), (mar1, false)], 3, &mut gen_rng);
    let _ = writeln!(md, "\n### Sample Conditional Synthetic Households (`STATE=CA ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)\n");
    for (idx, p) in cond_samples.iter().enumerate() {
        let _ = writeln!(md, "- **Tier 5B-v2 #{idx}:** {}", p.describe(&loaded.schema, &show_attrs));
    }

    if let Some(parent) = out_md_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    println!("{md}");
    Ok(())
}
