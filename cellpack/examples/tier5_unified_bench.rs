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

enum EvalEngine<'a> {
    Tier1(&'a CellTable),
    Tier2(&'a CellTable),
    Tier3A(&'a LatentGaussianCellTable),
    Tier3B(&'a InducingGpCellTable),
    Tier5AGlobal(&'a GlobalDiffusionLatent),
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
            EvalEngine::Tier5AGlobal(g) => g.evaluate_query(&q.predicates, q.target_idx),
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

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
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
    let mut model_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier5_unified");
    let mut out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier5_unified_bench.md");
    let mut smoke = false;
    let mut audit_only = false;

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
            "--audit-only" => {
                audit_only = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    eprintln!("[unified-bench] loading BitTable from {}...", data_path.display());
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

    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    // 1. Tier 5A-Unified (Zero Cells, NEON FastNullEncoderF32 + 16k QMC + 5.3KB Global 1-way Anchor)
    eprintln!("[unified-bench] initializing Tier 5A-Unified (16,384 QMC bank via NEON FastNullEncoderF32)...");
    let t0_5a = Instant::now();
    let t5a_cal = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 16_384,
            smc_particles: 64,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 32,
            pf_ode_steps: loaded.config.pf_ode_steps,
            seed: 202612,
        },
    );
    let t5a_init_s = t0_5a.elapsed().as_secs_f64();
    let t5a_uncal = t5a_cal.clone_with_anchor(false);
    let t5a_cal_mb = t5a_cal.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let t5a_uncal_mb = t5a_uncal.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!("[unified-bench] Tier 5A-Unified ready in {t5a_init_s:.2}s ({t5a_cal_mb:.2} MB, 0 cells)");

    let cpos_pincp = loaded.schema.target_to_cont_pos[0].unwrap();
    let cpos_hincp = loaded.schema.target_to_cont_pos[1].unwrap();
    let cpos_elep = loaded.schema.target_to_cont_pos[2].unwrap();
    let cpos_valp = loaded.schema.target_to_cont_pos[3].unwrap();

    if audit_only {
        let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
        let dae_sketch = posteriors.row_mean_sketch();
        let p_dt = partition_doob_tree(&pca_sketch, DoobTreeConfig { k_min: 500, max_cells: None, target_sketch_mse: None });
        let p_base = partition_ot_avg(&pca_sketch, OtAvgConfig { k_min: 500, max_cells: Some(p_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 });
        let p_dae_dt = partition_doob_tree(&dae_sketch, DoobTreeConfig { k_min: 500, max_cells: None, target_sketch_mse: None });
        let p_dae = partition_ot_avg(&dae_sketch, OtAvgConfig { k_min: 500, max_cells: Some(p_dae_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 });
        let t5b_pca_ref = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-r12-rel", 500, &p_base.cells, 12, 16, Some(0.04), Some(0.25), true,
        )?;
        let t5b_dae_ref = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-dae-r12-rel", 500, &p_dae.cells, 12, 16, Some(0.04), Some(0.25), true,
        )?;
        let n_gen = 20_000usize;
        let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
        let t5a_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5a_cal.sample_unconditional(&mut gen_rng)).collect();
        let t5b_pca_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5b_pca_ref.sample_unconditional(&mut gen_rng)).collect();
        let t5b_dae_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5b_dae_ref.sample_unconditional(&mut gen_rng)).collect();
        let (v5a, e1_5a, pc_5a, w1_5a) = generative_fidelity_metrics(&table, &loaded.schema, &t5a_samples, &active_cols);
        let (v5b, e1_5b, pc_5b, w1_5b) = generative_fidelity_metrics(&table, &loaded.schema, &t5b_pca_samples, &active_cols);
        let (v5d, e1_5d, pc_5d, w1_5d) = generative_fidelity_metrics(&table, &loaded.schema, &t5b_dae_samples, &active_cols);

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
        let stats_of = |vals: &[f64], cap: f64| -> (f64, f64, f64) {
            if vals.is_empty() { return (0.0, 0.0, 0.0); }
            let mut s = vals.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            let mean = s.iter().sum::<f64>() / (s.len() as f64);
            let med = s[s.len() / 2];
            let cap_pct = 100.0 * s.iter().filter(|&&v| v >= cap - 1.0).count() as f64 / (s.len() as f64);
            (mean, med, cap_pct)
        };
        let cond_5a = t5a_cal.sample_conditional(&ca_preds, 500, &mut gen_rng);
        let cond_5b = t5b_pca_ref.sample_conditional(&ca_preds, 500, &mut gen_rng);
        let check_cond = |samples: &[NativePerson]| -> (usize, usize, Vec<f64>, Vec<f64>, Vec<f64>) {
            let (mut valid, mut sat) = (0usize, 0usize);
            let (mut hi, mut el, mut va) = (Vec::new(), Vec::new(), Vec::new());
            for p in samples {
                if p.verify_encoding_invariants(&loaded.schema) { valid += 1; }
                let w = p.to_bit_words(&loaded.schema);
                let bit = |c: usize| ((w[c >> 6] >> (c & 63)) & 1) != 0;
                if bit(st_ca) && bit(veh2) && bit(elep200) && bit(mar1) { sat += 1; }
                hi.push(p.cont_values_native[cpos_hincp]);
                el.push(p.cont_values_native[cpos_elep]);
                va.push(p.cont_values_native[cpos_valp]);
            }
            (valid, sat, hi, el, va)
        };
        let (v_ca_a, s_ca_a, hi_a, el_a, va_a) = check_cond(&cond_5a);
        let (v_ca_b, s_ca_b, hi_b, el_b, va_b) = check_cond(&cond_5b);
        let (th_m, th_med, th_cap) = stats_of(&true_hincp, 350_000.0);
        let (te_m, te_med, te_cap) = stats_of(&true_elep, 600.0);
        let (tv_m, tv_med, tv_cap) = stats_of(&true_valp, 1_500_000.0);
        let (ah_m, ah_med, ah_cap) = stats_of(&hi_a, 350_000.0);
        let (ae_m, ae_med, ae_cap) = stats_of(&el_a, 600.0);
        let (av_m, av_med, av_cap) = stats_of(&va_a, 1_500_000.0);
        let (bh_m, bh_med, bh_cap) = stats_of(&hi_b, 350_000.0);
        let (be_m, be_med, be_cap) = stats_of(&el_b, 600.0);
        let (bv_m, bv_med, bv_cap) = stats_of(&va_b, 1_500_000.0);
        println!("cpos mapping: PINCP={cpos_pincp}, HINCP={cpos_hincp}, ELEP={cpos_elep}, VALP={cpos_valp}");
        println!("| **Tier 5A-Unified (0 cells, PF-ODE `q(z\\|∅)`)** | {v5a:.2}% | {e1_5a:.5} | {pc_5a:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5a[cpos_pincp], w1_5a[cpos_hincp], w1_5a[cpos_elep], w1_5a[cpos_valp]);
        println!("| **Tier 5B-Unified PCA-Part (`k_min=500, r=12`)** | {v5b:.2}% | {e1_5b:.5} | {pc_5b:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5b[cpos_pincp], w1_5b[cpos_hincp], w1_5b[cpos_elep], w1_5b[cpos_valp]);
        println!("| **Tier 5B-Unified dAE-Part (`k_min=500, r=12`)** | {v5d:.2}% | {e1_5d:.5} | {pc_5d:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5d[cpos_pincp], w1_5d[cpos_hincp], w1_5d[cpos_elep], w1_5d[cpos_valp]);
        println!("cond valid/sat: T5A {v_ca_a}/{s_ca_a} | T5B {v_ca_b}/{s_ca_b}");
        println!("| `HINCP` ($/yr, cap $350k) | ${th_m:.0} / ${th_med:.0} ({th_cap:.1}%) | ${ah_m:.0} / ${ah_med:.0} ({ah_cap:.1}%) | ${bh_m:.0} / ${bh_med:.0} ({bh_cap:.1}%) |");
        println!("| `ELEP` ($/mo, cap $600) | ${te_m:.1} / ${te_med:.1} ({te_cap:.1}%) | ${ae_m:.1} / ${ae_med:.1} ({ae_cap:.1}%) | ${be_m:.1} / ${be_med:.1} ({be_cap:.1}%) |");
        println!("| `VALP` ($, cap $1.5M) | ${tv_m:.0} / ${tv_med:.0} ({tv_cap:.1}%) | ${av_m:.0} / ${av_med:.0} ({av_cap:.1}%) | ${bv_m:.0} / ${bv_med:.0} ({bv_cap:.1}%) |");
        return Ok(());
    }

    let t5a_u_eng = EvalEngine::Tier5AGlobal(&t5a_uncal);
    let t5a_c_eng = EvalEngine::Tier5AGlobal(&t5a_cal);
    let (u_e2, u_r2, _) = eval_batch(&t5a_u_eng, &q_2way, &ex_2, n);
    let (u_e3, u_r3, u_l3) = eval_batch(&t5a_u_eng, &q_3way, &ex_3, n);
    let (u_e4, u_r4, _) = eval_batch(&t5a_u_eng, &q_4way, &ex_4, n);
    let (_, u_rs, _) = eval_batch(&t5a_u_eng, &q_sum, &ex_s, n * 600.0);

    let (c_e2, c_r2, _) = eval_batch(&t5a_c_eng, &q_2way, &ex_2, n);
    let (c_e3, c_r3, c_l3) = eval_batch(&t5a_c_eng, &q_3way, &ex_3, n);
    let (c_e4, c_r4, _) = eval_batch(&t5a_c_eng, &q_4way, &ex_4, n);
    let (_, c_rs, _) = eval_batch(&t5a_c_eng, &q_sum, &ex_s, n * 600.0);

    // Track 3-way ESS & routing for Tier 5A-Unified Cal
    let mut t5a_3w_direct = 0usize;
    let mut t5a_3w_rare = 0usize;
    let mut t5a_3w_ess_sum = 0.0f64;
    let mut t5a_3w_direct_us = Vec::new();
    for q in &q_3way {
        let cond = loaded.schema.compile_query(&q.predicates, q.target_idx);
        if cond.is_impossible { continue; }
        let d = t5a_cal.evaluate_prior_bank_direct(&q.predicates, q.target_idx);
        t5a_3w_ess_sum += d.ess;
        if d.ess >= t5a_cal.ess_rejuv_threshold {
            t5a_3w_direct += 1;
            let t0 = Instant::now();
            let _ = t5a_cal.evaluate_query(&q.predicates, q.target_idx);
            t5a_3w_direct_us.push(t0.elapsed().as_secs_f64() * 1e6);
        } else {
            t5a_3w_rare += 1;
        }
    }
    let t5a_3w_mean_ess = t5a_3w_ess_sum / ((t5a_3w_direct + t5a_3w_rare).max(1) as f64);
    let t5a_3w_direct_med = median_f64(&mut t5a_3w_direct_us);

    let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let dae_sketch = posteriors.row_mean_sketch();
    let qmode = QuantMode::DyadicBits(8);

    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Tier 5-Unified Benchmark: Arm 1 (Zero-Cell Global Diffusion) + Arm 2 (Fast SIMD `k_min`-Cell Mixture) on One Shared Model (`{} × {}` ACS PUMS)\n",
        table.num_rows, table.num_cols
    );
    let _ = writeln!(
        md,
        "- Raw bit-packed table: **{:.2} MB** (`{} rows × {} binary cols + {} continuous targets` -> **{} native attributes**).",
        raw_mb, table.num_rows, table.num_cols, table.targets.len(), loaded.schema.attributes.len()
    );
    let _ = writeln!(
        md,
        "- Single shared checkpoint (`{}`): `trunk_kind={}`, `D_Z={}`, `dec_hidden={}` (`feat_dim={}`), `enc_width={}`, `gamma={}`, decoder **{:.2} MB**, encoder **{:.2} MB**.",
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
    let _ = writeln!(
        md,
        "- Tier 5A-Unified startup (16,384 QMC prior bank via NEON `FastNullEncoderF32` + 1,312-col Newton calibration): **{:.2}s** (`0` cells, 3-way mean ESS `{:.1}`, direct median `{:.0} µs/q`, rare FB-DMH triggers `{}/{}`).",
        t5a_init_s,
        t5a_3w_mean_ess,
        t5a_3w_direct_med,
        t5a_3w_rare,
        t5a_3w_direct + t5a_3w_rare,
    );
    let _ = writeln!(md, "- Training diagnostics: `{}`.\n", loaded.metrics);

    let state_pos = loaded.schema.find_cat_attr_pos("STATE").unwrap();
    let state_attr = &loaded.schema.attributes[loaded.schema.cat_attr_indices[state_pos]];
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

    let t_gb5a = Instant::now();
    let (tot_5a, grp_5a) = t5a_cal.evaluate_group_by_smc(&g_preds, None, state_pos, 777);
    let gb_5a_ms = t_gb5a.elapsed().as_secs_f64() * 1e3;
    let gap_5a = (tot_5a - grp_5a.iter().sum::<f64>()).abs();
    let mae_5a_st: f64 = ex_st
        .iter()
        .enumerate()
        .map(|(s, &e)| ((grp_5a[s] - e) * n).abs())
        .sum::<f64>()
        / (ex_st.len() as f64);

    let k_mins: &[usize] = if smoke { &[500] } else { &[500, 100] };
    let mut best_t5b_pca_gen: Option<DiffusionEncoderCellTable> = None;
    let mut best_t5b_dae_gen: Option<DiffusionEncoderCellTable> = None;

    for &k_min in k_mins {
        eprintln!("[unified-bench] evaluating Tiers 1, 2, 3A, 3B, 5B-Unified at k_min={k_min}...");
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

        let t5b_r6_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-r6-rel", k_min, &p_base.cells, 6, 12, Some(0.04), Some(0.25), true,
        )?;
        let t0_r12 = Instant::now();
        let t5b_r12_pure = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-r12-pure", k_min, &p_base.cells, 12, 16, None, None, true,
        )?;
        let build_r12_s = t0_r12.elapsed().as_secs_f64();
        let t5b_r12_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-r12-rel", k_min, &p_base.cells, 12, 16, Some(0.04), Some(0.25), true,
        )?;
        let t5b_dae_rel = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table, loaded.schema.clone(), loaded.decoder.clone(), &posteriors, "t5u-dae-r12-rel", k_min, &p_dae.cells, 12, 16, Some(0.04), Some(0.25), true,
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
            ("Tier 5B-Unified (r=6, rel-ov 0.04/25%)".into(), mb_of(&t5b_r6_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_r6_rel), t5b_r6_rel.override_fraction * 100.0, t5b_r6_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r6_rel)),
            ("Tier 5B-Unified (r=12, pure)".into(), mb_of(&t5b_r12_pure), format!("{:.1}x (agg {:.1}s, var {:.0}%)", raw_mb / mb_of(&t5b_r12_pure), build_r12_s, t5b_r12_pure.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r12_pure)),
            ("**Tier 5B-Unified (r=12, rel-ov 0.04/25%)**".into(), mb_of(&t5b_r12_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_r12_rel), t5b_r12_rel.override_fraction * 100.0, t5b_r12_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_r12_rel)),
            ("**Tier 5B-Unified dAE-Part (r=12, rel-ov 0.04/25%)**".into(), mb_of(&t5b_dae_rel), format!("{:.1}x (ov {:.1}%, var {:.0}%)", raw_mb / mb_of(&t5b_dae_rel), t5b_dae_rel.override_fraction * 100.0, t5b_dae_rel.mean_latent_var_captured * 100.0), EvalEngine::Tier5BCell(&t5b_dae_rel)),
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
        }
        let _ = writeln!(
            md,
            "| Tier 5A-Unified Uncal (0 cells, 16k QMC) | {t5a_uncal_mb:.2} | {:.1}x (0 cells) | {u_e2:.1} ({u_r2:.2}%) | {u_e3:.1} ({u_r3:.2}%) | {u_e4:.1} ({u_r4:.2}%) | {u_rs:.2}% | {u_l3:.1} |",
            raw_mb / t5a_uncal_mb
        );
        let _ = writeln!(
            md,
            "| **Tier 5A-Unified Cal (+5.3 KB, 0 cells)** | {t5a_cal_mb:.2} | {:.1}x (0 cells, direct med {t5a_3w_direct_med:.0}µs) | {c_e2:.1} ({c_r2:.2}%) | {c_e3:.1} ({c_r3:.2}%) | {c_e4:.1} ({c_r4:.2}%) | {c_rs:.2}% | {c_l3:.1} |",
            raw_mb / t5a_cal_mb
        );

        let _ = writeln!(md, "\n### Named Household Queries (`k_min = {k_min}`)\n");
        let _ = writeln!(
            md,
            "| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | **T5A-Unified Cal (0 cells)** | T5B-Unified pure | **T5B-Unified r=12 rel-ov** | **T5B-Unified dAE-Part** |"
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
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                q.name,
                t_str,
                fmt_val(rows[2].3.eval(q) * scale),
                fmt_val(rows[3].3.eval(q) * scale),
                fmt_val(t5a_c_eng.eval(q) * scale),
                fmt_val(rows[5].3.eval(q) * scale),
                fmt_val(rows[6].3.eval(q) * scale),
                fmt_val(rows[7].3.eval(q) * scale),
            );
        }

        let t_gb_pca = Instant::now();
        let (tot_pca, grp_pca) = t5b_r12_rel.evaluate_group_by(&g_preds, None, state_pos);
        let gb_pca_ms = t_gb_pca.elapsed().as_secs_f64() * 1e3;
        let gap_pca = (tot_pca - grp_pca.iter().sum::<f64>()).abs();
        let mae_pca: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_pca[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);

        let t_gb_dae = Instant::now();
        let (tot_dae, grp_dae) = t5b_dae_rel.evaluate_group_by(&g_preds, None, state_pos);
        let gb_dae_ms = t_gb_dae.elapsed().as_secs_f64() * 1e3;
        let gap_dae = (tot_dae - grp_dae.iter().sum::<f64>()).abs();
        let mae_dae: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_dae[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);

        let _ = writeln!(
            md,
            "\n**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5A-Unified (0 cells) MAE = `{mae_5a_st:.1} HHs` ({gb_5a_ms:.1} ms, gap `{gap_5a:.2e}`) | T5B-Unified PCA-Part MAE = `{mae_pca:.1} HHs` ({gb_pca_ms:.1} ms, gap `{gap_pca:.2e}`) | T5B-Unified dAE-Part MAE = `{mae_dae:.1} HHs` ({gb_dae_ms:.1} ms, gap `{gap_dae:.2e}`).\n"
        );

        if best_t5b_pca_gen.is_none() {
            best_t5b_pca_gen = Some(t5b_r12_rel);
            best_t5b_dae_gen = Some(t5b_dae_rel);
        }
    }

    // 2. Rare-Query Stress Tests (Tier 5A-Unified Zero-Cell vs Tier 5B-Unified k_min=500)
    eprintln!("[unified-bench] running rare-query stress tests...");
    let rare_specs: Vec<(&str, Vec<(usize, bool)>, Option<usize>, f64)> = vec![
        ("CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)], None, n),
        ("TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)], None, n),
        ("CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1", vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)], None, n),
        ("HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)], None, n),
        ("AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)], None, n),
    ];
    let rare_qs: Vec<QuerySpec> = rare_specs.iter().enumerate().map(|(idx, (nm, p, t, _))| QuerySpec {
        id: idx, name: (*nm).into(), group: "rare".into(), predicates: p.clone(), target_idx: *t, weight: 1.0,
    }).collect();
    let ex_rare = evaluate_exact_batch(&table, &rare_qs);
    let t5b_pca_ref = best_t5b_pca_gen.as_ref().unwrap();
    let t5a_forced_fb = t5a_cal.clone().with_ess_rejuv_threshold(1e9);

    let _ = writeln!(md, "## Rare-Query Stress Test (`Tier 5A-Unified` Direct/FB-DMH vs `Tier 5B-Unified k_min=500`)\n");
    let _ = writeln!(md, "| Rare Query | True | T5A Direct 16k [ESS] | T5A FB-DMH (3-seed mean ± std) | T5A FB-DMH (ms) | T5B-Unified (`k_min=500`) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|");
    for (qi, (nm, preds, target, scale)) in rare_specs.iter().enumerate() {
        let truth = ex_rare[qi] * scale;
        let dir = t5a_cal.evaluate_prior_bank_direct(preds, *target);
        let d_val = dir.estimate * scale;
        let mut fb_vals = Vec::with_capacity(3);
        let t_fb = Instant::now();
        for sd in 0..3u64 {
            let r = t5a_forced_fb.evaluate_query_smc(preds, *target, 9100 + qi as u64 * 17 + sd);
            fb_vals.push(r.estimate * scale);
        }
        let fb_ms = t_fb.elapsed().as_secs_f64() * 1e3 / 3.0;
        let fb_mean = fb_vals.iter().sum::<f64>() / 3.0;
        let fb_std = (fb_vals.iter().map(|v| (v - fb_mean).powi(2)).sum::<f64>() / 3.0).sqrt();
        let b_val = t5b_pca_ref.evaluate_query(preds, *target) * scale;
        let rel = |v: f64| if truth > 0.0 { 100.0 * (v - truth).abs() / truth } else { 0.0 };
        let _ = writeln!(
            md,
            "| {nm} | {truth:.0} | {d_val:.1} ({:.1}%) [{:.1}] | {fb_mean:.1} ({:.1}%) (±{fb_std:.1}) | {fb_ms:.1} | {b_val:.1} ({:.1}%) |",
            rel(d_val), dir.ess, rel(fb_mean), rel(b_val)
        );
    }

    // 3. Generative Fidelity Audit (Unconditional + Conditional CA)
    let n_gen = if smoke { 4_000 } else { 20_000 };
    eprintln!("[unified-bench] running generative fidelity audit ({n_gen} unconditional samples)...");
    let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
    let t5a_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5a_cal.sample_unconditional(&mut gen_rng)).collect();
    let t5b_pca_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5b_pca_ref.sample_unconditional(&mut gen_rng)).collect();
    let t5b_dae_ref = best_t5b_dae_gen.as_ref().unwrap();
    let t5b_dae_samples: Vec<NativePerson> = (0..n_gen).map(|_| t5b_dae_ref.sample_unconditional(&mut gen_rng)).collect();

    let (v5a, e1_5a, pc_5a, w1_5a) = generative_fidelity_metrics(&table, &loaded.schema, &t5a_samples, &active_cols);
    let (v5b, e1_5b, pc_5b, w1_5b) = generative_fidelity_metrics(&table, &loaded.schema, &t5b_pca_samples, &active_cols);
    let (v5d, e1_5d, pc_5d, w1_5d) = generative_fidelity_metrics(&table, &loaded.schema, &t5b_dae_samples, &active_cols);

    let _ = writeln!(md, "\n## Generative Fidelity Audit ({n_gen} Unconditional Native-Encoding Samples)\n");
    let _ = writeln!(md, "| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(md, "| **Tier 5A-Unified (0 cells, PF-ODE `q(z\\|∅)`)** | {v5a:.2}% | {e1_5a:.5} | {pc_5a:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5a[cpos_pincp], w1_5a[cpos_hincp], w1_5a[cpos_elep], w1_5a[cpos_valp]);
    let _ = writeln!(md, "| **Tier 5B-Unified PCA-Part (`k_min=500, r=12`)** | {v5b:.2}% | {e1_5b:.5} | {pc_5b:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5b[cpos_pincp], w1_5b[cpos_hincp], w1_5b[cpos_elep], w1_5b[cpos_valp]);
    let _ = writeln!(md, "| **Tier 5B-Unified dAE-Part (`k_min=500, r=12`)** | {v5d:.2}% | {e1_5d:.5} | {pc_5d:.5} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |", w1_5d[cpos_pincp], w1_5d[cpos_hincp], w1_5d[cpos_elep], w1_5d[cpos_valp]);

    // Conditional CA audit (500 samples for Tier 5A-Unified & Tier 5B-Unified)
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
    let stats_of = |vals: &[f64], cap: f64| -> (f64, f64, f64) {
        if vals.is_empty() { return (0.0, 0.0, 0.0); }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let mean = s.iter().sum::<f64>() / (s.len() as f64);
        let med = s[s.len() / 2];
        let cap_pct = 100.0 * s.iter().filter(|&&v| v >= cap - 1e-6).count() as f64 / (s.len() as f64);
        (mean, med, cap_pct)
    };
    let cond_5a = t5a_cal.sample_conditional(&ca_preds, 500, &mut gen_rng);
    let cond_5b = t5b_pca_ref.sample_conditional(&ca_preds, 500, &mut gen_rng);
    let check_cond = |samples: &[NativePerson]| -> (usize, usize, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut valid = 0usize;
        let mut sat = 0usize;
        let (mut hi, mut el, mut va) = (Vec::new(), Vec::new(), Vec::new());
        for p in samples {
            if p.verify_encoding_invariants(&loaded.schema) { valid += 1; }
            let w = p.to_bit_words(&loaded.schema);
            let bit = |c: usize| ((w[c >> 6] >> (c & 63)) & 1) != 0;
            if bit(st_ca) && bit(veh2) && bit(elep200) && bit(mar1) { sat += 1; }
            hi.push(p.cont_values_native[cpos_hincp]);
            el.push(p.cont_values_native[cpos_elep]);
            va.push(p.cont_values_native[cpos_valp]);
        }
        (valid, sat, hi, el, va)
    };
    let (v_ca_a, s_ca_a, hi_a, el_a, va_a) = check_cond(&cond_5a);
    let (v_ca_b, s_ca_b, hi_b, el_b, va_b) = check_cond(&cond_5b);

    let (th_m, th_med, th_cap) = stats_of(&true_hincp, 350_000.0);
    let (te_m, te_med, te_cap) = stats_of(&true_elep, 600.0);
    let (tv_m, tv_med, tv_cap) = stats_of(&true_valp, 1_500_000.0);
    let (ah_m, ah_med, ah_cap) = stats_of(&hi_a, 350_000.0);
    let (ae_m, ae_med, ae_cap) = stats_of(&el_a, 600.0);
    let (av_m, av_med, av_cap) = stats_of(&va_a, 1_500_000.0);
    let (bh_m, bh_med, bh_cap) = stats_of(&hi_b, 350_000.0);
    let (be_m, be_med, be_cap) = stats_of(&el_b, 600.0);
    let (bv_m, bv_med, bv_cap) = stats_of(&va_b, 1_500_000.0);

    let _ = writeln!(md, "\n## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs {} True HHs)\n", true_hincp.len());
    let _ = writeln!(md, "- Tier 5A-Unified (0 cells): **{v_ca_a}/500** valid, **{s_ca_a}/500** predicate-matching | Tier 5B-Unified (`k_min=500`): **{v_ca_b}/500** valid, **{s_ca_b}/500** predicate-matching.\n");
    let _ = writeln!(md, "| Continuous Target | Ground-Truth Mean / Med (Cap%) | T5A-Unified Mean / Med (Cap%) | T5B-Unified Mean / Med (Cap%) |");
    let _ = writeln!(md, "|---|---:|---:|---:|");
    let _ = writeln!(md, "| `HINCP` ($/yr, cap $350k) | ${th_m:.0} / ${th_med:.0} ({th_cap:.1}%) | ${ah_m:.0} / ${ah_med:.0} ({ah_cap:.1}%) | ${bh_m:.0} / ${bh_med:.0} ({bh_cap:.1}%) |");
    let _ = writeln!(md, "| `ELEP` ($/mo, cap $600) | ${te_m:.1} / ${te_med:.1} ({te_cap:.1}%) | ${ae_m:.1} / ${ae_med:.1} ({ae_cap:.1}%) | ${be_m:.1} / ${be_med:.1} ({be_cap:.1}%) |");
    let _ = writeln!(md, "| `VALP` ($, cap $1.5M) | ${tv_m:.0} / ${tv_med:.0} ({tv_cap:.1}%) | ${av_m:.0} / ${av_med:.0} ({av_cap:.1}%) | ${bv_m:.0} / ${bv_med:.0} ({bv_cap:.1}%) |");

    let show_attrs = ["STATE", "VEH", "MAR", "TEN", "HFL", "AGEP", "ELEP", "HINCP", "VALP"];
    let _ = writeln!(md, "\n### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)\n");
    for (idx, p) in cond_5a.iter().take(3).enumerate() {
        let _ = writeln!(md, "- **Tier 5A-Unified #{idx}:** {}", p.describe(&loaded.schema, &show_attrs));
    }
    for (idx, p) in cond_5b.iter().take(3).enumerate() {
        let _ = writeln!(md, "- **Tier 5B-Unified #{idx}:** {}", p.describe(&loaded.schema, &show_attrs));
    }

    if let Some(parent) = out_md_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    println!("{md}");
    Ok(())
}
