use std::collections::HashMap;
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
use cellpack::pareto_q::{
    SufficientStatQConfig, evaluate_q_alignment_info, extract_col_tuple_states,
    partition_sufficient_stat_q,
};
use cellpack::partition::{WorkloadQConfig, partition_workload_q};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;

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

fn eval_group(
    ct: &CellTable,
    queries: &[QuerySpec],
    exact: &[f64],
    n: f64,
    use_t2: bool,
) -> (f64, f64) {
    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    for (i, q) in queries.iter().enumerate() {
        let iv = if use_t2 && q.predicates.len() == 2 {
            tier2_pair_interval(ct, q.predicates[0], q.predicates[1])
        } else {
            tier1_conjunction_interval(ct, &q.predicates)
        };
        let truth = exact[i] * n;
        let err = (iv.estimate * n - truth).abs();
        abs_sum += err;
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
    }
    (
        abs_sum / (queries.len().max(1) as f64),
        rel_sum / (rel_cnt.max(1) as f64),
    )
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
    let state_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| c.name.starts_with("STATE_"))
        .map(|c| c.id)
        .collect();
    let means = table.col_means();

    // Same Q / QxUnseen / Q_other split as household_pareto.rs
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let core_q_cols = [veh2, elep200, mar1, hht1, ten1, hfl3, hincp100k];
    let top_states = [st_ca, st_tx, st_fl, st_ny];
    let mut q_freq = vec![
        QuerySpec { id: 0, name: "core".into(), group: "Q".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "ca".into(), group: "Q".into(), predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "tx".into(), group: "Q".into(), predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 3, name: "fl".into(), group: "Q".into(), predicates: vec![(st_fl, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
    ];
    for idx in 4..80 {
        let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
        let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
        while b == a { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
        let preds = if idx % 2 == 0 {
            vec![(top_states[rng.gen_range(0..top_states.len())], false), (a, false), (b, false)]
        } else {
            let mut c = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while c == a || c == b { c = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            vec![(a, false), (b, false), (c, false)]
        };
        q_freq.push(QuerySpec { id: idx, name: format!("q_{idx}"), group: "Q".into(), predicates: preds, target_idx: None, weight: 1.0 });
    }

    let unseen_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| matches!(c.subset_id, 2 | 3 | 5 | 6) && (0.04..=0.90).contains(&means[c.id]))
        .map(|c| c.id)
        .collect();
    let mut q_x_unseen = Vec::with_capacity(60);
    for i in 0..60 {
        let p_new = unseen_cols[rng.gen_range(0..unseen_cols.len())];
        q_x_unseen.push(QuerySpec { id: i, name: format!("qxu_{i}"), group: "QxU".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false), (p_new, false)], target_idx: None, weight: 1.0 });
    }
    let mut q_other_2way = Vec::with_capacity(125);
    let mut q_other_all = Vec::with_capacity(250);
    for i in 0..250 {
        let k = if i % 2 == 0 { 2 } else { 3 };
        let mut cols = Vec::with_capacity(k);
        while cols.len() < k {
            let c = unseen_cols[rng.gen_range(0..unseen_cols.len())];
            if !cols.contains(&c) { cols.push(c); }
        }
        let qs = QuerySpec { id: i, name: format!("o_{i}"), group: "other".into(), predicates: cols.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 };
        if k == 2 { q_other_2way.push(qs.clone()); }
        q_other_all.push(qs);
    }
    let q_sum_elep = QuerySpec { id: 0, name: "SUM(ELEP)".into(), group: "sum".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(2), weight: 1.0 };

    let exact_q = evaluate_exact_batch(&table, &q_freq);
    let exact_qxu = evaluate_exact_batch(&table, &q_x_unseen);
    let exact_other_2 = evaluate_exact_batch(&table, &q_other_2way);
    let exact_other_all = evaluate_exact_batch(&table, &q_other_all);
    let exact_sum_elep = evaluate_exact_batch(&table, &[q_sum_elep.clone()])[0] * n * 600.0;

    // Exact information-theoretic states for Theorem 3.1/3.2:
    // Y_Q = (VEH_2, ELEP_ge_200, MAR_1, TEN_1, HFL_3, HINCP_ge_100000) (6 core binary cols -> up to 64 states)
    // X_B = top 8 informative unseen columns from education/occupation/health/commuting
    let yq_cols = [veh2, elep200, mar1, ten1, hfl3, hincp100k];
    let (yq_states, d_q) = extract_col_tuple_states(&table, &yq_cols);
    let mut block_b_cols = unseen_cols.clone();
    block_b_cols.sort_by(|&a, &b| {
        let va = means[a] * (1.0 - means[a]);
        let vb = means[b] * (1.0 - means[b]);
        vb.total_cmp(&va)
    });
    let block_b8 = &block_b_cols[..8];
    let (sbar_states, d_sbar) = extract_col_tuple_states(&table, &block_b_cols[..12]);

    let mut full_q_cols: Vec<(usize, f64)> = vec![
        (veh2, 4.0), (elep200, 4.0), (mar1, 4.0), (hht1, 2.5), (ten1, 2.0), (hfl3, 2.0), (hincp100k, 2.0),
    ];
    for &st in &state_cols { full_q_cols.push((st, 1.5)); }
    let full_q_ids: Vec<usize> = full_q_cols.iter().map(|x| x.0).collect();
    let (full_resp, full_w) = extract_cols(&table, &full_q_cols);
    let (core3_resp, core3_w) = extract_cols(&table, &[(veh2, 1.0), (elep200, 1.0), (mar1, 1.0)]);

    let sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let k_min = 500usize;
    let qmode = QuantMode::DyadicBits(8);

    // 1. General (gamma=0)
    let p_gen = partition_workload_q(&sketch, &full_resp, &full_w, WorkloadQConfig { k_min, max_cells: None, gamma: 0.0, stratified: false, ot_refine_iters: 0, seed: 42 });
    // 2. sufficient-stat-q (gamma=0.50 & gamma=0.90) — Theorem 3.2(1)
    let p_suff50 = partition_sufficient_stat_q(&table, &full_q_ids, &full_resp, &full_w, SufficientStatQConfig { k_min, max_cells: None, gamma: 0.50, stratified_suff: false, sketch_dim: 48, ot_refine_iters: 0, seed: 42 });
    let p_suff90 = partition_sufficient_stat_q(&table, &full_q_ids, &full_resp, &full_w, SufficientStatQConfig { k_min, max_cells: None, gamma: 0.90, stratified_suff: false, sketch_dim: 48, ot_refine_iters: 0, seed: 42 });
    // 3. stratified-core3 (Tier 1 & Tier 2 r=4 pure-aware sparse!)
    let p_c3 = partition_workload_q(&sketch, &core3_resp, &core3_w, WorkloadQConfig { k_min, max_cells: None, gamma: 1.0, stratified: true, ot_refine_iters: 0, seed: 42 });
    // 4. stratified-full-Q (Tier 1 & Tier 2 r=4 pure-aware sparse!)
    let p_sf = partition_workload_q(&sketch, &full_resp, &full_w, WorkloadQConfig { k_min, max_cells: None, gamma: 1.0, stratified: true, ot_refine_iters: 0, seed: 42 });

    let t0 = Instant::now();
    let runs: Vec<(&str, &Vec<Vec<usize>>, usize)> = vec![
        ("general (gamma=0.00) T1", &p_gen.cells, 0),
        ("sufficient-stat-q (gamma=0.50) T1", &p_suff50.cells, 0),
        ("sufficient-stat-q (gamma=0.90) T1", &p_suff90.cells, 0),
        ("stratified-core3 T1", &p_c3.cells, 0),
        ("stratified-core3 + Sparse T2 (r=4)", &p_c3.cells, 4),
        ("stratified-full-Q T1", &p_sf.cells, 0),
        ("stratified-full-Q + Sparse T2 (r=4)", &p_sf.cells, 4),
    ];

    println!("| Method (k_min={k_min}) | Size (MB) | Core 3-way Err | SUM(ELEP) Rel% | Q Mean (Rel%) | QxU Mean (Rel%) | Other All (Rel%) | Other 2-way (Rel%) | delta_Q TV | H(X_B|G) | H(Y_Q) / I(Y_Q;X_sbar) / H(Y_Q|X_sbar) |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
    for (lbl, cells, r) in runs {
        let ct = CellTable::build_from_partition(
            &table,
            lbl,
            k_min,
            cells,
            qmode,
            Tier2Config { max_rank: r, spectral_trigger: 0.0 },
        )?;
        let acct = ct.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
        let mb = acct.total_compressed_bytes as f64 / (1024.0 * 1024.0);
        let core_err = (tier1_conjunction_interval(&ct, &q_freq[0].predicates).estimate * n - exact_q[0] * n).abs();
        let sum_est = tier1_target_conjunction_interval(&ct, 2, &q_sum_elep.predicates).estimate * n * 600.0;
        let sum_rel = 100.0 * (sum_est - exact_sum_elep).abs() / exact_sum_elep;
        let (qm, qr) = eval_group(&ct, &q_freq, &exact_q, n, false);
        let (qum, qur) = eval_group(&ct, &q_x_unseen, &exact_qxu, n, false);
        let (om, or) = eval_group(&ct, &q_other_all, &exact_other_all, n, r > 0);
        let (o2m, o2r) = eval_group(&ct, &q_other_2way, &exact_other_2, n, r > 0);
        let info = evaluate_q_alignment_info(&table, cells, k_min, &yq_states, d_q, &sbar_states, d_sbar, block_b8);
        println!(
            "| {lbl} | {mb:.2} | {core_err:.0} | {sum_rel:.2}% | {qm:.1} ({qr:.2}%) | {qum:.1} ({qur:.2}%) | {om:.1} ({or:.2}%) | {o2m:.1} ({o2r:.2}%) | {:.4} | {:.3} | {:.2} / {:.2} / {:.2} bits |",
            info.delta_q_tv, info.h_xb_given_g_bits, info.h_yq_bits, info.i_yq_sbar_bits, info.h_yq_given_sbar_bits
        );
    }
    eprintln!("done in {:.2}s", t0.elapsed().as_secs_f64());
    Ok(())
}
