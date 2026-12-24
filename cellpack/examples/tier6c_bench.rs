use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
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
use cellpack::flow_superres::TiledFlowBank;
use cellpack::gp_cell::{InducingGpCellTable, InducingGpConfig, LatentGaussianCellTable};
use cellpack::native_schema::{NativePerson, NativeSchema};
use cellpack::partition::{DoobTreeConfig, OtAvgConfig, partition_doob_tree, partition_ot_avg};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::tensor_t6::StanTensorTable;
use cellpack::tensor_t6_cell::{StanResidualCellConfig, StanResidualCellTable};

enum EvalEngine<'a> {
    Tier1(&'a CellTable),
    Tier2(&'a CellTable),
    Tier3A(&'a LatentGaussianCellTable),
    Tier3B(&'a InducingGpCellTable),
    Tier5AGlobal(&'a GlobalDiffusionLatent),
    Tier5BCell(&'a DiffusionEncoderCellTable),
    Tier6(&'a StanTensorTable),
    Tier6CvFlow(&'a TiledFlowBank),
    Tier6C(&'a StanResidualCellTable),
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
            EvalEngine::Tier6CvFlow(b) => {
                b.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.45, 1.0, 24, None).0
            }
            EvalEngine::Tier6C(t6c) => t6c.evaluate_query(&q.predicates, q.target_idx),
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
    let ablate_only = std::env::args().any(|a| a == "--ablate");
    let diag_rare = std::env::args().any(|a| a == "--diag-rare");
    let diag_geo = std::env::args().any(|a| a == "--diag-geo");
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6c_bench.md");

    eprintln!("[tier6c-bench] loading BitTable...");
    let table = BitTable::load(&data_path)?;
    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);

    // Load global Tier 6 base tensors
    let t6_direct = Arc::new(StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048/model.cpkt6"),
        0,
    )?);
    let t6_k500 = Arc::new(StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048_k500/model.cpkt6"),
        0,
    )?);
    let t6_flow = Arc::new(StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_flow/model.cpkt6"),
        4096,
    )?);
    let mut t6_cvflow_bank = TiledFlowBank::load_ctf_flow(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6"),
        64,
        0.002,
    )?;
    t6_cvflow_bank.attach_structural_rules(&table, 500);
    // Compact R=8,256 stratified bank from the same 1-step CV flow for fast V_stan extraction in Tier 6C-CVFlow
    let t6_cvflow_base = Arc::new(
        TiledFlowBank::load_ctf_flow(
            &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6"),
            16,
            0.002,
        )?
        .table,
    );

    // Load or compute exact same k_min = 500 PCA-48 OT-Avg partition used across all previous benchmarks!
    let k_min = 500usize;
    let part_cache_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/cache_part_pca48_k500.bin");
    let p_base = if part_cache_path.exists() {
        eprintln!("[tier6c-bench] loading cached PCA-48 OT-Avg k_min=500 partition...");
        let raw = std::fs::read(&part_cache_path).map_err(|e| format!("read cache: {e}"))?;
        let n_cells = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let mut cells = vec![Vec::new(); n_cells];
        for (row, ch) in raw[4..].chunks_exact(2).enumerate() {
            let cid = u16::from_le_bytes([ch[0], ch[1]]) as usize;
            cells[cid].push(row);
        }
        cellpack::partition::PartitionResult {
            diagnostics: cellpack::partition::PartitionDiagnostics {
                method: "ot_avg_cached".into(),
                num_cells: cells.len(),
                min_cell_size: cells.iter().map(|c| c.len()).min().unwrap_or(0),
                max_cell_size: cells.iter().map(|c| c.len()).max().unwrap_or(0),
                sketch_primal_sse: 0.0,
                sketch_dual_lb: None,
                duality_gap_abs: None,
                duality_gap_rel: None,
                max_cell_radius: 0.0,
                mwu_rounds_max_bound: vec![],
            },
            cells,
        }
    } else {
        eprintln!("[tier6c-bench] computing PCA-48 sketch + OT-Avg k_min=500 partition...");
        let pca_sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
        let p_dt = partition_doob_tree(
            &pca_sketch,
            DoobTreeConfig { k_min, max_cells: None, target_sketch_mse: None },
        );
        let p = partition_ot_avg(
            &pca_sketch,
            OtAvgConfig { k_min, max_cells: Some(p_dt.cells.len()), lloyd_iters: 3, dual_iters: 12, seed: 42 },
        );
        let mut buf = Vec::with_capacity(4 + table.num_rows * 2);
        buf.extend_from_slice(&(p.cells.len() as u32).to_le_bytes());
        let mut row_to_cell = vec![0u16; table.num_rows];
        for (cid, rows) in p.cells.iter().enumerate() {
            for &r in rows {
                row_to_cell[r] = cid as u16;
            }
        }
        for cid in row_to_cell {
            buf.extend_from_slice(&cid.to_le_bytes());
        }
        let _ = std::fs::write(&part_cache_path, &buf);
        p
    };

    // Build IDENTICAL Seed 202612 query suite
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

    eprintln!("[tier6c-bench] computing exact ground truth...");
    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    let cfg_k64_r6_orth2 = StanResidualCellConfig {
        top_l_atoms: 0,
        cell_em_iters: 0,
        stan_subspace_dim: 64,
        glob_res_rank: 6,
        orth_res_rank: 2,
        orth_res_max_cols: 32,
        res_quad_pairs: 8,
        cont_ll_temp: 0.5,
        subspace_temp_alpha: 0.15,
        loading_ov_max_cols: 0,
        enable_laplace_tilt: true,
        enable_bym2_geo: true,
        geo_max_cell_states: 10,
        geo_bym2_lambda: 2.0,
        geo_puma_prof_beta: 0.15,
        geo_puma_gamma: 1.0,
        latent_t_df: 0.0,
        enable_geo_residual_logits: true,
        geo_puma_logit_rank: 24,
    };
    let cfg_k80_r8_orth2 = StanResidualCellConfig {
        stan_subspace_dim: 80,
        glob_res_rank: 8,
        orth_res_rank: 2,
        orth_res_max_cols: 32,
        res_quad_pairs: 8,
        geo_max_cell_states: 12,
        ..cfg_k64_r6_orth2
    };
    let cfg_k96_r8_orth0 = StanResidualCellConfig {
        stan_subspace_dim: 96,
        glob_res_rank: 8,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        res_quad_pairs: 8,
        subspace_temp_alpha: 0.15,
        loading_ov_max_cols: 0,
        geo_max_cell_states: 12,
        ..cfg_k64_r6_orth2
    };
    let cfg_k128_r8_orth0 = StanResidualCellConfig {
        stan_subspace_dim: 128,
        glob_res_rank: 8,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        res_quad_pairs: 8,
        subspace_temp_alpha: 0.12,
        loading_ov_max_cols: 16,
        geo_max_cell_states: 12,
        ..cfg_k64_r6_orth2
    };

    if diag_geo {
        let qmode = QuantMode::DyadicBits(8);
        let t3a = LatentGaussianCellTable::build_from_partition(&table, "t3a", k_min, &p_base.cells, qmode, 4, 16)?;
        // 1. Inspect why T3A got 67.5 on HI 5-way while T1 got 37.0!
        let hi_preds = vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)];
        let mut hi_true_tot = 0usize;
        let mut hi_t3a_tot = 0.0f64;
        let mut hi_ind_tot = 0.0f64;
        let mut cell_hi = Vec::new();
        for (m, rows_m) in p_base.cells.iter().enumerate() {
            let mut tr = 0usize;
            for &r in rows_m {
                if hi_preds.iter().all(|&(c, _)| table.get_bit(r, c)) { tr += 1; }
            }
            let e3 = t3a.cells[m].eval_query(table.num_cols, &hi_preds, None, &t3a.quad) * (rows_m.len() as f64);
            let mut pi = 1.0f64;
            for &(c, _) in &hi_preds { pi *= t3a.cells[m].means[c] as f64; }
            let ei = pi * (rows_m.len() as f64);
            hi_true_tot += tr;
            hi_t3a_tot += e3;
            hi_ind_tot += ei;
            if tr > 0 || e3 > 0.5 {
                let mut u_hi = 0.0f64;
                for f in 0..4 {
                    let v = t3a.cells[m].u_dense[f * table.num_cols + st_hi] as f64;
                    u_hi += v * v;
                }
                let p_hi = t3a.cells[m].means[st_hi] as f64;
                let r2_hi = u_hi / (p_hi * (1.0 - p_hi)).max(1e-9);
                cell_hi.push((e3, tr, m, rows_m.len(), ei, p_hi, r2_hi));
            }
        }
        cell_hi.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("HI 5-way: true={hi_true_tot} ind={hi_ind_tot:.1} T3A={hi_t3a_tot:.1}");
        for &(e3, tr, m, sz, ei, p_hi, r2_hi) in cell_hi.iter().take(12) {
            eprintln!("  cell {m:4} (N={sz:4}): true={tr:2} ind={ei:5.2} T3A={e3:5.2} | p_HI={p_hi:.4} T3A_r2_HI={r2_hi:.4}");
        }

        // 2. Inspect STATE (51) x PUMA (89) sparsity & within-cell (STATE, PUMA) coupling!
        let state_cols: Vec<usize> = (0..51).collect();
        let puma_cols: Vec<usize> = (64..64+89).collect();
        let mut sp_global = vec![0usize; 51 * 89];
        let mut s_global = vec![0usize; 51];
        let mut p_global = vec![0usize; 89];
        for r in 0..table.num_rows {
            let mut s_hit = None;
            for (si, &sc) in state_cols.iter().enumerate() {
                if table.get_bit(r, sc) { s_hit = Some(si); s_global[si] += 1; break; }
            }
            let mut p_hit = None;
            for (pi, &pc) in puma_cols.iter().enumerate() {
                if table.get_bit(r, pc) { p_hit = Some(pi); p_global[pi] += 1; break; }
            }
            if let (Some(si), Some(pi)) = (s_hit, p_hit) {
                sp_global[si * 89 + pi] += 1;
            }
        }
        let nnz_sp = sp_global.iter().filter(|&&v| v > 0).count();
        let ge500_sp = sp_global.iter().filter(|&&v| v >= 500).count();
        eprintln!("\nGlobal STATE(51) x PUMA(89): nonzero pairs = {nnz_sp} / {} ({:.1}%), >=500: {ge500_sp}", 51*89, 100.0 * nnz_sp as f64 / (51.0*89.0));
        eprintln!("  N(CA, PUMA_00700) = {}, N(TX, PUMA_00100) = {}, min_state_N = {}",
            sp_global[st_ca * 89 + (puma_00700 - 64)],
            sp_global[st_tx * 89 + (puma_00100 - 64)],
            s_global.iter().copied().min().unwrap_or(0));

        // Check actual empirical r2 of STATE_15 onto Tier 6C's r_glob=8 axes (without JS threshold!)
        let t6c_probe = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), StanResidualCellConfig {
            stan_subspace_dim: 128, glob_res_rank: 8, orth_res_rank: 0, orth_res_max_cols: 0,
            subspace_temp_alpha: 0.15, loading_ov_max_cols: 16, enable_laplace_tilt: true,
            enable_bym2_geo: true, geo_max_cell_states: 12, geo_bym2_lambda: 4.0,
            geo_puma_prof_beta: 0.20, geo_puma_gamma: 1.0, ..cfg_k64_r6_orth2
        })?;
        // Quick cell-by-cell audit of HI 5-way & CA PUMA_00700 under BYM2!
        let cap_preds = vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)];
        let geo = t6c_probe.geo.as_ref().unwrap();
        let si_ca = geo.col_to_state[st_ca] as usize;
        let pi_007 = geo.col_to_puma[puma_00700] as usize;
        let mut sum_psp = 0.0f64;
        let mut sum_ex_sp = 0.0f64;
        let mut sum_psp_rest = 0.0f64;
        let mut sum_ex_sp_rest = 0.0f64;
        let mut n_ca_pure1 = 0usize;
        let mut n_ca_mixed = 0usize;
        for (m, rows_m) in p_base.cells.iter().enumerate() {
            let cell = &t6c_probe.cells[m];
            let ps = cell.col_means[st_ca] as f64;
            let pp = cell.col_means[puma_00700] as f64;
            if ps <= 0.0 || pp <= 0.0 { continue; }
            let nm_f = rows_m.len() as f64;
            let mut c_sp = 0usize;
            let mut c_rest = 0usize;
            let mut c_tr = 0usize;
            for &r in rows_m {
                let bsp = table.get_bit(r, st_ca) && table.get_bit(r, puma_00700);
                let br = table.get_bit(r, veh2) && table.get_bit(r, elep200) && table.get_bit(r, mar1);
                if bsp { c_sp += 1; }
                if br { c_rest += 1; }
                if bsp && br { c_tr += 1; }
            }
            let p_sp_est = if cell.pure_state(st_ca) == 1 {
                n_ca_pure1 += 1;
                pp
            } else {
                n_ca_mixed += 1;
                let mut u_tmp = [0.0f32; 16];
                cell.geo_state.eval_state_puma_joint(geo, &cell.col_means, si_ca, pi_007, ps, pp, 0.20, 1.0, &mut u_tmp).map_or(ps * pp, |x| x.0)
            };
            sum_psp += p_sp_est * nm_f;
            sum_ex_sp += c_sp as f64;
            sum_psp_rest += p_sp_est * (c_rest as f64);
            sum_ex_sp_rest += (c_sp as f64 / nm_f) * (c_rest as f64);
            if c_tr >= 3 {
                let mut u_tmp = [0.0f32; 16];
                let p_sp_b0 = cell.geo_state.eval_state_puma_joint(geo, &cell.col_means, si_ca, pi_007, ps, pp, 0.0, 1.0, &mut u_tmp).map_or(ps*pp, |x| x.0);
                eprintln!("  CAp cell {m:4} (N={:4}): true={c_tr} ex_sp={c_sp:2} est_sp(b=.2)={:.2} est_sp(b=0)={:.2} naive_sp={:.2} | p_CA={ps:.3} p_007={pp:.4}",
                    rows_m.len(), p_sp_est * nm_f, p_sp_b0 * nm_f, ps * pp * nm_f);
            }
        }
        eprintln!("CA PUMA_00700 totals: pure1_cells={n_ca_pure1} mixed_cells={n_ca_mixed} | sum_est_sp={sum_psp:.1} vs true_sp={sum_ex_sp:.1} | sum_est_sp*rest={sum_psp_rest:.1} vs exact_sp*rest={sum_ex_sp_rest:.1} | T6C_full={:.1}",
            t6c_probe.evaluate_query(&cap_preds, None) * n);
        eprintln!("HI 5-way T6C_full={:.1} (HI in geo_state.states across cells: {})",
            t6c_probe.evaluate_query(&hi_preds, None) * n,
            t6c_probe.cells.iter().filter(|cl| ((cl.geo_state.state_bitmap >> (geo.col_to_state[st_hi] as usize)) & 1) != 0).count());
        let k_s = t6c_probe.stan_k;
        let mut g_state = vec![0.0f64; 51 * k_s];
        let mut g_all = vec![0.0f64; k_s];
        for col in 0..table.num_cols {
            let pm = means[col];
            for k in 0..k_s {
                g_all[k] += pm * (t6c_probe.v_stan[col * k_s + k] as f64);
            }
        }
        let wpr = table.words_per_row;
        for r in 0..table.num_rows {
            let words = &table.words[r * wpr..(r + 1) * wpr];
            let st_bits = words[0] & ((1u64 << 51) - 1);
            if st_bits == 0 { continue; }
            let st_idx = st_bits.trailing_zeros() as usize;
            let dst = &mut g_state[st_idx * k_s..(st_idx + 1) * k_s];
            for (wi, &word) in words.iter().enumerate() {
                let mut w = word;
                let bc = wi << 6;
                while w != 0 {
                    let col = bc + w.trailing_zeros() as usize;
                    if col < table.num_cols {
                        let vr = &t6c_probe.v_stan[col * k_s..(col + 1) * k_s];
                        for k in 0..k_s { dst[k] += vr[k] as f64; }
                    }
                    w &= w - 1;
                }
            }
        }
        for si in 0..51 {
            let inv = 1.0 / s_global[si].max(1) as f64;
            for k in 0..k_s {
                g_state[si * k_s + k] = g_state[si * k_s + k] * inv - g_all[k];
            }
        }
        eprintln!("\n--- HI (STATE_15) empirical vs global-state-prior alignment inside top HI cells ---");
        for &m in &[1574usize, 1443, 302, 1518, 158, 715] {
            let cell = &t6c_probe.cells[m];
            let rows_m = &p_base.cells[m];
            let nm_f = rows_m.len() as f64;
            let r_g = cell.glob_rank;
            let mut b_norm = vec![0.0f64; r_g];
            for f in 0..r_g {
                let br = cell.glob_b_f32_slice(f, k_s);
                let n2: f64 = br.iter().map(|&v| (v as f64) * (v as f64)).sum();
                b_norm[f] = n2.sqrt().max(1e-8);
            }
            let mut v_cell = vec![0.0f64; k_s];
            let mut v_hi = vec![0.0f64; k_s];
            let mut n_hi = 0usize;
            for &r in rows_m {
                let is_hi = table.get_bit(r, st_hi);
                if is_hi { n_hi += 1; }
                let words = &table.words[r * wpr..(r + 1) * wpr];
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    let bc = wi << 6;
                    while w != 0 {
                        let col = bc + w.trailing_zeros() as usize;
                        if col < table.num_cols {
                            let vr = &t6c_probe.v_stan[col * k_s..(col + 1) * k_s];
                            for k in 0..k_s {
                                let vv = vr[k] as f64;
                                v_cell[k] += vv;
                                if is_hi { v_hi[k] += vv; }
                            }
                        }
                        w &= w - 1;
                    }
                }
            }
            for k in 0..k_s {
                v_cell[k] = v_cell[k] / nm_f - g_all[k];
                if n_hi > 0 { v_hi[k] = v_hi[k] / (n_hi as f64) - g_all[k]; }
            }
            let p_hi = n_hi as f64 / nm_f;
            let v_emp = (p_hi * (1.0 - p_hi)).max(1e-9);
            let mut g_bar_m = vec![0.0f64; k_s];
            for si in 0..51 {
                let psi = cell.col_means[si] as f64;
                if psi > 0.0 {
                    for k in 0..k_s { g_bar_m[k] += psi * g_state[si * k_s + k]; }
                }
            }
            let mut r2_emp = 0.0f64;
            let mut r2_prior = 0.0f64;
            let mut dot_ep = 0.0f64;
            for f in 0..r_g {
                let br = cell.glob_b_f32_slice(f, k_s);
                let mut d_emp = 0.0;
                let mut d_pri = 0.0;
                for k in 0..k_s {
                    let ek = (br[k] as f64) / b_norm[f];
                    d_emp += (v_hi[k] - v_cell[k]) * ek;
                    d_pri += (g_state[st_hi * k_s + k] - g_bar_m[k]) * ek;
                }
                let u_e = p_hi * (d_emp / b_norm[f]);
                let u_p = p_hi * (d_pri / b_norm[f]);
                r2_emp += u_e * u_e;
                r2_prior += u_p * u_p;
                dot_ep += u_e * u_p;
            }
            let cos = dot_ep / (r2_emp * r2_prior).sqrt().max(1e-12);
            eprintln!("  cell {m:4} (n_HI={n_hi:2}, p={p_hi:.4}): r2_emp_on_r8={:.4} | r2_prior={:.4} | cos(emp,prior)={cos:+.3}",
                r2_emp / v_emp, r2_prior / v_emp);
        }

        // Test global Bayes conditional adjustment P(PUMA=p | STATE=s, cell=m) vs naive P(PUMA=p | cell=m)!
        for &(nm, st_col, puma_col) in &[("CA PUMA_00700", st_ca, puma_00700), ("TX PUMA_00100", st_tx, puma_00100)] {
            let si = st_col;
            let pi = puma_col - 64;
            let p_puma_given_st_glob = sp_global[si * 89 + pi] as f64 / s_global[si].max(1) as f64;
            let p_st_given_puma_glob = sp_global[si * 89 + pi] as f64 / p_global[pi].max(1) as f64;
            let _preds = vec![(st_col, false), (puma_col, false), (veh2, false), (elep200, false), (mar1, false)];
            let mut tr_tot = 0usize;
            let mut naive_tot = 0.0f64;
            let mut bayes_glob_tot = 0.0f64;
            let mut exact_sp_cell_tot = 0.0f64;
            for rows_m in &p_base.cells {
                let nm_f = rows_m.len() as f64;
                let (mut c_tr, mut c_s, mut c_p, mut c_sp, mut c_rest) = (0usize, 0usize, 0usize, 0usize, 0usize);
                let mut c_s_rest = 0usize;
                for &r in rows_m {
                    let bs = table.get_bit(r, st_col);
                    let bp = table.get_bit(r, puma_col);
                    let br = table.get_bit(r, veh2) && table.get_bit(r, elep200) && table.get_bit(r, mar1);
                    if bs { c_s += 1; }
                    if bp { c_p += 1; }
                    if bs && bp { c_sp += 1; }
                    if br { c_rest += 1; }
                    if bs && br { c_s_rest += 1; }
                    if bs && bp && br { c_tr += 1; }
                }
                tr_tot += c_tr;
                naive_tot += (c_s as f64 / nm_f) * (c_p as f64 / nm_f) * (c_rest as f64);
                // If we know global P(PUMA=p | STATE=s) and cell state mix:
                // Exact IPF / Bayes inside cell: P_m(S=s, P=p) proportional to P_m(S=s) * P_glob(P=p | S=s),
                // normalized so sum_{s'} P_m(S=s') * P_glob(P=p | S=s') matches P_m(P=p)!
                let mut denom_p = 0.0f64;
                for sj in 0..51 {
                    let mut c_sj = 0usize;
                    for &r in rows_m { if table.get_bit(r, sj) { c_sj += 1; } }
                    if c_sj > 0 {
                        denom_p += (c_sj as f64 / nm_f) * (sp_global[sj * 89 + pi] as f64 / s_global[sj].max(1) as f64);
                    }
                }
                let p_sp_bayes = if denom_p > 1e-12 && c_p > 0 {
                    let frac_s = ((c_s as f64 / nm_f) * p_puma_given_st_glob) / denom_p;
                    (c_p as f64 / nm_f) * frac_s
                } else {
                    0.0
                };
                bayes_glob_tot += p_sp_bayes * (c_rest as f64);
                exact_sp_cell_tot += (c_sp as f64 / nm_f) * (c_rest as f64);
                let _ = c_s_rest;
            }
            eprintln!("{nm}: true={tr_tot} | naive={naive_tot:.1} | Bayes_global_SP={bayes_glob_tot:.1} | exact_cell_SP={exact_sp_cell_tot:.1} | P_glob(P|S)={p_puma_given_st_glob:.4} P_glob(S|P)={p_st_given_puma_glob:.4}");
        }

        // 3. Measure spatial autocorrelation (Moran's I / neighbor correlation) across the 51 US states
        //    for key socio-economic outcomes (VALP>=1M, ELEP>=400, ELEP>=200, HINCP>=200k, HFL_3)!
        for &(cname, col) in &[("VALP>=1M", valp1m), ("ELEP>=400", elep400), ("ELEP>=200", elep200), ("HINCP>=200k", hincp200k), ("HFL_3", hfl3)] {
            let mut sc = vec![0usize; 51];
            for r in 0..table.num_rows {
                if table.get_bit(r, col) {
                    for si in 0..51 {
                        if table.get_bit(r, si) { sc[si] += 1; break; }
                    }
                }
            }
            let p_hi = sc[st_hi] as f64 / s_global[st_hi].max(1) as f64;
            let p_ca = sc[st_ca] as f64 / s_global[st_ca].max(1) as f64;
            let p_tx = sc[st_tx] as f64 / s_global[st_tx].max(1) as f64;
            let p_ak = sc[st_ak] as f64 / s_global[st_ak].max(1) as f64;
            let p_us = sc.iter().sum::<usize>() as f64 / n;
            eprintln!("State rates for {cname:12}: US={p_us:.4} | HI={p_hi:.4} | CA={p_ca:.4} | TX={p_tx:.4} | AK={p_ak:.4}");
        }
        return Ok(());
    }

    if diag_rare {
        let rare_list: Vec<(&str, Vec<(usize, bool)>)> = vec![
            ("HI 5-way", vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)]),
            ("CA 6-way mill", vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)]),
            ("CA PUMA_00700", vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)]),
            ("TX PUMA_00100", vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)]),
            ("AK 5-way", vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)]),
        ];
        let rare_qs: Vec<QuerySpec> = rare_list.iter().enumerate().map(|(id, (nm, p))| QuerySpec {
            id, name: (*nm).into(), group: "rare".into(), predicates: p.clone(), target_idx: None, weight: 1.0,
        }).collect();
        let ex_rare_diag = evaluate_exact_batch(&table, &rare_qs);

        let base_old = StanResidualCellConfig {
            subspace_temp_alpha: 0.0,
            loading_ov_max_cols: 0,
            enable_laplace_tilt: false,
            enable_bym2_geo: false,
            geo_max_cell_states: 0,
            ..cfg_k128_r8_orth0
        };
        let sweep: Vec<(&str, StanResidualCellConfig)> = vec![
            ("K128 old (no geo/ov/lap)", base_old),
            ("K128 +BYM2 (st=10 lam=2.5 a=0)", StanResidualCellConfig { enable_bym2_geo: true, geo_max_cell_states: 10, geo_bym2_lambda: 2.5, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.0, enable_laplace_tilt: true, ..base_old }),
            ("K128 +BYM2 (st=12 lam=2 a=.12)", StanResidualCellConfig { subspace_temp_alpha: 0.12, loading_ov_max_cols: 16, enable_bym2_geo: true, geo_max_cell_states: 12, geo_bym2_lambda: 2.0, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.0, enable_laplace_tilt: true, ..base_old }),
            ("K128 +BYM2 (st=12 lam=2 a=.18)", StanResidualCellConfig { subspace_temp_alpha: 0.18, loading_ov_max_cols: 16, enable_bym2_geo: true, geo_max_cell_states: 12, geo_bym2_lambda: 2.0, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.0, enable_laplace_tilt: true, ..base_old }),
            ("K128 +BYM2 (st=14 lam=1.5 a=.2)", StanResidualCellConfig { subspace_temp_alpha: 0.20, loading_ov_max_cols: 0, enable_bym2_geo: true, geo_max_cell_states: 14, geo_bym2_lambda: 1.5, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.2, enable_laplace_tilt: true, ..base_old }),
            ("K96  +BYM2 (st=12 lam=2 a=.15)", StanResidualCellConfig { stan_subspace_dim: 96, subspace_temp_alpha: 0.15, loading_ov_max_cols: 0, enable_bym2_geo: true, geo_max_cell_states: 12, geo_bym2_lambda: 2.0, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.0, enable_laplace_tilt: true, ..base_old }),
            ("K64  r=6+2 +BYM2 (st=10 a=.15)", StanResidualCellConfig { subspace_temp_alpha: 0.15, loading_ov_max_cols: 0, geo_max_cell_states: 10, geo_bym2_lambda: 2.0, geo_puma_prof_beta: 0.15, geo_puma_gamma: 1.0, ..cfg_k64_r6_orth2 }),
        ];

        // Precompute exact 51-state GROUP BY ground truth for evaluating BYM2 spatial accuracy on GROUP BY STATE!
        let st_pos_d = t6_direct.schema.find_cat_attr_pos("STATE").unwrap();
        let st_attr_d = &t6_direct.schema.attributes[t6_direct.schema.cat_attr_indices[st_pos_d]];
        let gb_preds_d = [(veh2, false), (elep200, false), (mar1, false)];
        let st_qs_d: Vec<QuerySpec> = st_attr_d.col_ids.iter().enumerate().map(|(s, &cid)| QuerySpec {
            id: s, name: format!("st_{s}"), group: "gb".into(),
            predicates: vec![(cid, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None, weight: 1.0,
        }).collect();
        let ex_st_d = evaluate_exact_batch(&table, &st_qs_d);

        eprintln!("=== Stan BYM2/ICAR Geography + Rare 5/6-way Ablation (True: HI={:.0}, CAmill={:.0}, CApuma={:.0}, TXpuma={:.0}, AK={:.0}) ===",
            ex_rare_diag[0]*n, ex_rare_diag[1]*n, ex_rare_diag[2]*n, ex_rare_diag[3]*n, ex_rare_diag[4]*n);
        for (lbl, cfg) in sweep {
            let t0 = Instant::now();
            let t6c = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg)?;
            let bsec = t0.elapsed().as_secs_f64();
            let mb = t6c.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
            let eng = EvalEngine::Tier6C(&t6c);
            let (e2, r2, _) = eval_batch(&eng, &q_2way, &ex_2, n);
            let (e3, r3, lat3) = eval_batch(&eng, &q_3way, &ex_3, n);
            let (e4, r4, lat4) = eval_batch(&eng, &q_4way, &ex_4, n);
            let (_, rs, _) = eval_batch(&eng, &q_sum, &ex_s, n * 600.0);
            let (_, grp_st) = t6c.evaluate_group_by(&gb_preds_d, None, st_pos_d);
            let gb_mae: f64 = ex_st_d.iter().enumerate().map(|(s, &e)| ((grp_st[s] - e) * n).abs()).sum::<f64>() / (ex_st_d.len() as f64);
            let rho_mean = t6c.geo.as_ref().map_or(0.0, |g| g.mean_fitted_rho);
            let mut rstrs = Vec::new();
            for (qi, (_, preds)) in rare_list.iter().enumerate() {
                let est = t6c.evaluate_query(preds, None) * n;
                let tr = ex_rare_diag[qi] * n;
                let rel = 100.0 * (est - tr).abs() / tr;
                rstrs.push(format!("{est:5.1}({rel:4.1}%)"));
            }
            eprintln!(
                "{lbl:31} | {mb:4.2}MB ({bsec:4.1}s, rho={rho_mean:.2}, gst={:4.1}) | 2w={r2:4.2}%({e2:5.1}) 3w={r3:4.2}%({e3:5.1}) 4w={r4:4.2}%({e4:5.1}) S={rs:4.2}% GB={gb_mae:5.1} lat={lat3:3.0}/{lat4:3.0}µs | HI={} CAm={} CAp={} TXp={} AK={}",
                t6c.avg_geo_states_per_cell(),
                rstrs[0], rstrs[1], rstrs[2], rstrs[3], rstrs[4],
            );
        }

        // Cell-level effective r2 diagnostics on HI & CA mill for K128 +BYM2!
        let t6c = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), StanResidualCellConfig {
            subspace_temp_alpha: 0.10, loading_ov_max_cols: 16, enable_bym2_geo: true,
            geo_max_cell_states: 10, geo_bym2_lambda: 6.0, enable_laplace_tilt: true, ..base_old
        })?;
        for &(qi, nm) in &[(0usize, "HI 5-way"), (1usize, "CA 6-way mill"), (2usize, "CA PUMA_00700")] {
            let preds = &rare_list[qi].1;
            let mut cell_diag = Vec::new();
            for (m, rows_m) in p_base.cells.iter().enumerate() {
                let mut tr_m = 0usize;
                for &r in rows_m {
                    if preds.iter().all(|&(c, neg)| table.get_bit(r, c) != neg) {
                        tr_m += 1;
                    }
                }
                if tr_m > 0 {
                    let cell = &t6c.cells[m];
                    let mut r2s = Vec::new();
                    for &(c, _) in preds {
                        let (r2, is_ov) = t6c.cell_col_glob_r2(cell, c);
                        let tag = if is_ov { "*" } else { "" };
                        r2s.push(format!("{}:{:.3}{tag}(p={:.3})", table.columns[c].name, r2, cell.col_means[c]));
                    }
                    cell_diag.push((tr_m, m, rows_m.len(), r2s.join(" ")));
                }
            }
            cell_diag.sort_by(|a, b| b.0.cmp(&a.0));
            eprintln!("\n--- Cell effective r2 (* = loading_ov) for {nm} ---");
            for (tr_m, m, sz, rs) in cell_diag.iter().take(4) {
                eprintln!("  cell {m:4} (N={sz:4}): true={tr_m:3} | {rs}");
            }
        }
        return Ok(());
    }

    if ablate_only {
        eprintln!("=== Tier 6C Final Pareto Check (k_min=500, M={}) ===", p_base.cells.len());
        let configs: Vec<(&str, Arc<StanTensorTable>, StanResidualCellConfig)> = vec![
            ("6C-Compact  (k500 K=64 r=6+2 B=32)", t6_k500.clone(), cfg_k64_r6_orth2),
            ("6C-Balanced (k500 K=96 r=8+0)", t6_k500.clone(), cfg_k96_r8_orth0),
            ("6C-High     (k500 K=128 r=8+0)", t6_k500.clone(), cfg_k128_r8_orth0),
            ("6C-Flow     (Flow K=80 r=8+2 B=32)", t6_flow.clone(), cfg_k80_r8_orth2),
        ];
        for (lbl, base, cfg) in configs {
            let t0 = Instant::now();
            let t6c = StanResidualCellTable::build(&table, &p_base, base, cfg)?;
            let bsec = t0.elapsed().as_secs_f64();
            let mb = t6c.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
            let (mb_b, mb_m, mb_s, mb_o) = t6c.byte_breakdown_mb();
            let eng = EvalEngine::Tier6C(&t6c);
            let (e2, r2, lat2) = eval_batch(&eng, &q_2way, &ex_2, n);
            let (e3, r3, lat3) = eval_batch(&eng, &q_3way, &ex_3, n);
            let (e4, r4, lat4) = eval_batch(&eng, &q_4way, &ex_4, n);
            let (_, rs, lats) = eval_batch(&eng, &q_sum, &ex_s, n * 600.0);
            let c3 = 100.0 * (eng.eval(&named[0]) - ex_named[0]).abs() / ex_named[0];
            let ca = 100.0 * (eng.eval(&named[1]) - ex_named[1]).abs() / ex_named[1];
            let se = 100.0 * (eng.eval(&named[6]) - ex_named[6]).abs() / ex_named[6];
            let sh = 100.0 * (eng.eval(&named[7]) - ex_named[7]).abs() / ex_named[7];
            eprintln!(
                "{lbl:34} | {mb:4.2} MB ({mb_b:.2}+{mb_m:.2}+{mb_s:.2}+{mb_o:.2}, {bsec:4.1}s, mix={:5.1}) | 2w={r2:5.2}% ({e2:5.1}) | 3w={r3:5.2}% ({e3:5.1}) | 4w={r4:5.2}% ({e4:5.1}) | SUM={rs:5.2}% | lat={lat2:4.0}/{lat3:4.0}/{lat4:4.0}/{lats:4.0} µs | C3={c3:.2}% CA={ca:.2}% sE={se:.2}% sH={sh:.2}%",
                t6c.avg_mixed_cols_per_cell(),
            );
        }
        return Ok(());
    }

    // Full head-to-head benchmark across ALL tiers
    eprintln!("[tier6c-bench] building Tier 6C Pareto models (k_min=500)...");
    let t0_cmp = Instant::now();
    let t6c_compact = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_k64_r6_orth2)?;
    let b_cmp = t0_cmp.elapsed().as_secs_f64();

    let t0_bal = Instant::now();
    let t6c_balanced = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_k96_r8_orth0)?;
    let b_bal = t0_bal.elapsed().as_secs_f64();

    let t0_hi = Instant::now();
    let t6c_high = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_k128_r8_orth0)?;
    let b_hi = t0_hi.elapsed().as_secs_f64();

    let t0_fl = Instant::now();
    let t6c_flow = StanResidualCellTable::build(&table, &p_base, t6_flow.clone(), cfg_k80_r8_orth2)?;
    let b_flow = t0_fl.elapsed().as_secs_f64();

    let t0_cvfl_bal = Instant::now();
    let t6c_cvflow_bal = StanResidualCellTable::build(&table, &p_base, t6_cvflow_base.clone(), cfg_k96_r8_orth0)?;
    let b_cvfl_bal = t0_cvfl_bal.elapsed().as_secs_f64();

    let t0_cvfl_hi = Instant::now();
    let t6c_cvflow_hi = StanResidualCellTable::build(&table, &p_base, t6_cvflow_base.clone(), cfg_k128_r8_orth0)?;
    let b_cvfl_hi = t0_cvfl_hi.elapsed().as_secs_f64();

    eprintln!("[tier6c-bench] loading Tier 5-Unified & building k_min=500 baseline tiers...");
    let t5_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier5_unified");
    let loaded_t5 = LoadedDaeModel::load(&t5_dir.join("model.cpkdae"))?;
    let posteriors_t5 = PosteriorLatentDraws::load(&t5_dir.join("posteriors.cpklat"))?;
    let t5a = GlobalDiffusionLatent::new(loaded_t5.clone(), GlobalAggConfig::default());

    let qmode = QuantMode::DyadicBits(8);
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

    let mb_of = |bytes: usize| -> f64 { bytes as f64 / (1024.0 * 1024.0) };
    let mb_ct1 = mb_of(ct1.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes);
    let mb_ct2 = mb_of(ct2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes);
    let mb_t3a = mb_of(t3a.total_compressed_bytes());
    let mb_t3b = mb_of(t3b.total_compressed_bytes());
    let mb_t5a = mb_of(t5a.total_compressed_bytes());
    let mb_t5b = mb_of(t5b.total_compressed_bytes());
    let mb_t6a = mb_of(t6_direct.total_compressed_bytes());
    let mb_t6k = mb_of(t6_k500.total_compressed_bytes());
    let mb_t6f = mb_of(t6_flow.total_compressed_bytes());
    let mb_t6cv = mb_of(t6_cvflow_bank.total_compressed_bytes());

    let mb_cmp = mb_of(t6c_compact.total_compressed_bytes());
    let mb_bal = mb_of(t6c_balanced.total_compressed_bytes());
    let mb_hi = mb_of(t6c_high.total_compressed_bytes());
    let mb_fl = mb_of(t6c_flow.total_compressed_bytes());
    let mb_cvfl_bal = mb_of(t6c_cvflow_bal.total_compressed_bytes());
    let mb_cvfl_hi = mb_of(t6c_cvflow_hi.total_compressed_bytes());
    let rho_geo = t6c_high.geo.as_ref().map_or(0.0, |g| g.mean_fitted_rho);

    let mut md = String::new();
    let _ = writeln!(md, "# Tier 6C Benchmark: Stan Sum-to-Zero Subspace + Stan ICAR/BYM2 Spatial Geography (`1,343,045 × 1,351` ACS PUMS)\n");
    let _ = writeln!(md, "- Raw bit-packed table: **{raw_mb:.2} MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` -> **145 native attributes**).");
    let _ = writeln!(md, "- Partition (`k_min = 500`): `M = {}` cells (PCA-48 OT-Avg, identical to Tier 1/2/3/5B benchmarks).", p_base.cells.len());
    let _ = writeln!(md, "- Stan BYM2 / ICAR Spatial Geography Layer: 48 contiguous states + DC (`109` Queen edges, Riebler `s_ICAR = 0.5250`, Empirical Bayes mean spatial mixing `rho = {rho_geo:.2}`) + disconnected island singletons (`AK`, `HI`) + `654` strictly `k_min`-compliant `(STATE, PUMA)` Sinkhorn-IPF pairs.");
    let _ = writeln!(md, "- Pure-Rust NEON+Rayon build times: `6C-Compact ({mb_cmp:.2} MB)` = `{b_cmp:.1}s`, `6C-Balanced ({mb_bal:.2} MB)` = `{b_bal:.1}s`, `6C-High ({mb_hi:.2} MB)` = `{b_hi:.1}s`, `6C-Flow ({mb_fl:.2} MB)` = `{b_flow:.1}s`, `6C-CVFlow-Bal ({mb_cvfl_bal:.2} MB)` = `{b_cvfl_bal:.1}s`, `6C-CVFlow-High ({mb_cvfl_hi:.2} MB)` = `{b_cvfl_hi:.1}s`.\n");

    let rows: Vec<(String, f64, String, EvalEngine<'_>)> = vec![
        ("Tier 1 (Cell Marginals, k=500)".into(), mb_ct1, format!("{:.1}x", raw_mb / mb_ct1), EvalEngine::Tier1(&ct1)),
        ("Tier 2 (r=4 Cov, k=500)".into(), mb_ct2, format!("{:.1}x", raw_mb / mb_ct2), EvalEngine::Tier2(&ct2)),
        ("Tier 3A Latent-GP (r=4, k=500)".into(), mb_t3a, format!("{:.1}x", raw_mb / mb_t3a), EvalEngine::Tier3A(&t3a)),
        ("Tier 3B Inducing-GP (ov≤0.05, k=500)".into(), mb_t3b, format!("{:.1}x", raw_mb / mb_t3b), EvalEngine::Tier3B(&t3b)),
        ("Tier 5A-Unified (0 cells, 16k QMC)".into(), mb_t5a, format!("{:.1}x (0 cells)", raw_mb / mb_t5a), EvalEngine::Tier5AGlobal(&t5a)),
        ("Tier 5B-Unified (k=500, r=12 rel-ov)".into(), mb_t5b, format!("{:.1}x", raw_mb / mb_t5b), EvalEngine::Tier5BCell(&t5b)),
        ("Tier 6A: Direct Stan (`R=2048`, 0 cells)".into(), mb_t6a, format!("{:.1}x (0 cells)", raw_mb / mb_t6a), EvalEngine::Tier6(&t6_direct)),
        ("Tier 6A-k500: Direct Stan (`w_r*N≥500`)".into(), mb_t6k, format!("{:.1}x (min 500HH)", raw_mb / mb_t6k), EvalEngine::Tier6(&t6_k500)),
        ("Tier 6B: Legacy Neural Flow (`0 cells, 4k`)".into(), mb_t6f, format!("{:.1}x (0 cells)", raw_mb / mb_t6f), EvalEngine::Tier6(&t6_flow)),
        ("**Tier 6B-CV: 1-Step CTF Flow (`0 cells, 33k LOD`)**".into(), mb_t6cv, format!("{:.1}x (min 570HH)", raw_mb / mb_t6cv), EvalEngine::Tier6CvFlow(&t6_cvflow_bank)),
        ("**Tier 6C-Compact (`K=64 r=6+2 +BYM2`, k500)**".into(), mb_cmp, format!("{:.1}x (strict k500)", raw_mb / mb_cmp), EvalEngine::Tier6C(&t6c_compact)),
        ("**Tier 6C-Balanced (`K=96 r=8 +BYM2`, k500)**".into(), mb_bal, format!("{:.1}x (strict k500)", raw_mb / mb_bal), EvalEngine::Tier6C(&t6c_balanced)),
        ("**Tier 6C-High (`K=128 r=8 +BYM2+ov`, k500)**".into(), mb_hi, format!("{:.1}x (strict k500)", raw_mb / mb_hi), EvalEngine::Tier6C(&t6c_high)),
        ("**Tier 6C-Flow (`Legacy Flow K=80 r=8+2 +BYM2`)**".into(), mb_fl, format!("{:.1}x", raw_mb / mb_fl), EvalEngine::Tier6C(&t6c_flow)),
        ("**Tier 6C-CVFlow-Bal (`CV-Flow K=96 r=8 +BYM2`)**".into(), mb_cvfl_bal, format!("{:.1}x (strict k500)", raw_mb / mb_cvfl_bal), EvalEngine::Tier6C(&t6c_cvflow_bal)),
        ("**Tier 6C-CVFlow-High (`CV-Flow K=128 r=8 +BYM2+ov`)**".into(), mb_cvfl_hi, format!("{:.1}x (strict k500)", raw_mb / mb_cvfl_hi), EvalEngine::Tier6C(&t6c_cvflow_hi)),
    ];

    eprintln!("[tier6c-bench] evaluating batch query suites...");
    let _ = writeln!(md, "## Full 145-Attribute Batch Query Benchmark (Exact Seed `202612` Suite, `k_min = 500`)\n");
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
    let _ = writeln!(md, "| Query | True | Tier 3A GP | Tier 5B-Unified | **6C-Compact (`{mb_cmp:.2}MB`)** | **6C-Balanced (`{mb_bal:.2}MB`)** | **6C-High (`{mb_hi:.2}MB`)** |");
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
            fmt_val(rows[10].3.eval(q) * scale),
            fmt_val(rows[11].3.eval(q) * scale),
            fmt_val(rows[12].3.eval(q) * scale),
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
    let eval_gb_c = |t6c: &StanResidualCellTable| -> (f64, f64, f64) {
        let _ = t6c.evaluate_group_by(&g_preds, None, state_pos);
        let t0 = Instant::now();
        let (tot, grp) = t6c.evaluate_group_by(&g_preds, None, state_pos);
        let us = t0.elapsed().as_secs_f64() * 1e6;
        let gap = (tot - grp.iter().sum::<f64>()).abs();
        let mae: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp[s] - e) * n).abs()).sum::<f64>() / (ex_st.len() as f64);
        (mae, us, gap)
    };
    let (mae_cmp, us_cmp, gap_cmp) = eval_gb_c(&t6c_compact);
    let (mae_bal, us_bal, gap_bal) = eval_gb_c(&t6c_balanced);
    let (mae_hi, us_hi, gap_hi) = eval_gb_c(&t6c_high);
    let (mae_fl, us_fl, gap_fl) = eval_gb_c(&t6c_flow);
    let (mae_cvb, us_cvb, gap_cvb) = eval_gb_c(&t6c_cvflow_bal);
    let (mae_cvh, us_cvh, gap_cvh) = eval_gb_c(&t6c_cvflow_hi);
    let _ = writeln!(
        md,
        "\n**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** 6C-Compact MAE = `{mae_cmp:.1} HHs` ({us_cmp:.1} µs, gap `{gap_cmp:.2e}`) | 6C-Balanced MAE = `{mae_bal:.1} HHs` ({us_bal:.1} µs, gap `{gap_bal:.2e}`) | 6C-High MAE = `{mae_hi:.1} HHs` ({us_hi:.1} µs, gap `{gap_hi:.2e}`) | 6C-Flow MAE = `{mae_fl:.1} HHs` ({us_fl:.1} µs, gap `{gap_fl:.2e}`) | 6C-CVFlow-Bal MAE = `{mae_cvb:.1} HHs` ({us_cvb:.1} µs, gap `{gap_cvb:.2e}`) | 6C-CVFlow-High MAE = `{mae_cvh:.1} HHs` ({us_cvh:.1} µs, gap `{gap_cvh:.2e}`).\n"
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
    let _ = writeln!(md, "| Rare Query | True | Tier 3A GP (`9.94MB`) | Tier 5B-Unified (`4.33MB`) | **6C-Compact (`{mb_cmp:.2}MB`)** | **6C-Balanced (`{mb_bal:.2}MB`)** | **6C-High (`{mb_hi:.2}MB`)** | **6C-CVFlow-High (`{mb_cvfl_hi:.2}MB`)** |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for (qi, (nm, preds)) in rare_specs.iter().enumerate() {
        let truth = ex_rare[qi] * n;
        let fmt = |v: f64| -> String {
            let rel = if truth > 0.0 { 100.0 * (v - truth).abs() / truth } else { 0.0 };
            format!("{v:.1} ({rel:.1}%)")
        };
        let _ = writeln!(
            md,
            "| {nm} | {truth:.0} | {} | {} | {} | {} | {} | {} |",
            fmt(t3a.evaluate_query(preds, None) * n),
            fmt(t5b.evaluate_query(preds, None) * n),
            fmt(t6c_compact.evaluate_query(preds, None) * n),
            fmt(t6c_balanced.evaluate_query(preds, None) * n),
            fmt(t6c_high.evaluate_query(preds, None) * n),
            fmt(t6c_cvflow_hi.evaluate_query(preds, None) * n),
        );
    }

    // Generative fidelity audit (20,000 unconditional + 500 conditional CA)
    eprintln!("[tier6c-bench] running generative fidelity audit...");
    let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
    let s_cmp: Vec<NativePerson> = (0..20_000).map(|_| t6c_compact.sample_unconditional(&mut gen_rng)).collect();
    let s_bal: Vec<NativePerson> = (0..20_000).map(|_| t6c_balanced.sample_unconditional(&mut gen_rng)).collect();
    let s_hi: Vec<NativePerson> = (0..20_000).map(|_| t6c_high.sample_unconditional(&mut gen_rng)).collect();
    let s_fl: Vec<NativePerson> = (0..20_000).map(|_| t6c_flow.sample_unconditional(&mut gen_rng)).collect();
    let s_cvb: Vec<NativePerson> = (0..20_000).map(|_| t6c_cvflow_bal.sample_unconditional(&mut gen_rng)).collect();
    let s_cvh: Vec<NativePerson> = (0..20_000).map(|_| t6c_cvflow_hi.sample_unconditional(&mut gen_rng)).collect();

    let _ = writeln!(md, "\n## Generative Fidelity Audit (20,000 Unconditional Native-Encoding Samples)\n");
    let _ = writeln!(md, "| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for (lbl, sam) in [
        (format!("**Tier 6C-Compact (`K=64 r=6+2 +BYM2`, {mb_cmp:.2}MB)**"), &s_cmp),
        (format!("**Tier 6C-Balanced (`K=96 r=8 +BYM2`, {mb_bal:.2}MB)**"), &s_bal),
        (format!("**Tier 6C-High (`K=128 r=8 +BYM2+ov`, {mb_hi:.2}MB)**"), &s_hi),
        (format!("**Tier 6C-Flow (`Legacy Flow K=80 r=8+2 +BYM2`, {mb_fl:.2}MB)**"), &s_fl),
        (format!("**Tier 6C-CVFlow-Bal (`CV-Flow K=96 r=8 +BYM2`, {mb_cvfl_bal:.2}MB)**"), &s_cvb),
        (format!("**Tier 6C-CVFlow-High (`CV-Flow K=128 r=8 +BYM2+ov`, {mb_cvfl_hi:.2}MB)**"), &s_cvh),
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
    let c_6c = t6c_balanced.sample_conditional(&ca_preds, 500, &mut gen_rng);
    let c_6ck = t6c_high.sample_conditional(&ca_preds, 500, &mut gen_rng);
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
    let (vc, sc, hi_c, el_c, va_c) = check_cond(&c_6c);
    let (vk, sk, hi_k, el_k, va_k) = check_cond(&c_6ck);
    let (th_m, th_med, th_cap) = stats_of(&true_hincp, 350_000.0);
    let (te_m, te_med, te_cap) = stats_of(&true_elep, 600.0);
    let (tv_m, tv_med, tv_cap) = stats_of(&true_valp, 1_500_000.0);
    let (ch_m, ch_med, ch_cap) = stats_of(&hi_c, 350_000.0);
    let (ce_m, ce_med, ce_cap) = stats_of(&el_c, 600.0);
    let (cv_m, cv_med, cv_cap) = stats_of(&va_c, 1_500_000.0);
    let (kh_m, kh_med, kh_cap) = stats_of(&hi_k, 350_000.0);
    let (ke_m, ke_med, ke_cap) = stats_of(&el_k, 600.0);
    let (kv_m, kv_med, kv_cap) = stats_of(&va_k, 1_500_000.0);

    let _ = writeln!(md, "\n## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs {} True HHs)\n", true_hincp.len());
    let _ = writeln!(md, "- Tier 6C-Balanced (`K=96 r=8 +BYM2`, {mb_bal:.2}MB): **{vc}/500** valid, **{sc}/500** predicate-matching | Tier 6C-High (`K=128 r=8 +BYM2+ov`, {mb_hi:.2}MB): **{vk}/500** valid, **{sk}/500** predicate-matching.\n");
    let _ = writeln!(md, "| Continuous Target | Ground-Truth Mean / Med (Cap%) | Tier 6C-Balanced Mean / Med (Cap%) | Tier 6C-High Mean / Med (Cap%) |");
    let _ = writeln!(md, "|---|---:|---:|---:|");
    let _ = writeln!(md, "| `HINCP` ($/yr, cap $350k) | ${th_m:.0} / ${th_med:.0} ({th_cap:.1}%) | ${ch_m:.0} / ${ch_med:.0} ({ch_cap:.1}%) | ${kh_m:.0} / ${kh_med:.0} ({kh_cap:.1}%) |");
    let _ = writeln!(md, "| `ELEP` ($/mo, cap $600) | ${te_m:.1} / ${te_med:.1} ({te_cap:.1}%) | ${ce_m:.1} / ${ce_med:.1} ({ce_cap:.1}%) | ${ke_m:.1} / ${ke_med:.1} ({ke_cap:.1}%) |");
    let _ = writeln!(md, "| `VALP` ($, cap $1.5M) | ${tv_m:.0} / ${tv_med:.0} ({tv_cap:.1}%) | ${cv_m:.0} / ${cv_med:.0} ({cv_cap:.1}%) | ${kv_m:.0} / ${kv_med:.0} ({kv_cap:.1}%) |");

    if let Some(parent) = out_md_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    println!("{md}");
    Ok(())
}
