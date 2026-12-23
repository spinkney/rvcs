use cellpack::bounds::compute_global_certificate;
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta};
use cellpack::partition::{
    DoobTreeConfig, MinimaxConfig, WorkloadQConfig, partition_doob_tree, partition_minimax_mwu,
    partition_workload_q,
};
use cellpack::query::{
    build_workload_q_experiment, evaluate_exact_batch, evaluate_queries_against_cells,
    extract_workload_atomic_columns, summarize_by_group,
};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[test]
fn minimax_mwu_reduces_worst_column_variance_on_imbalanced_blocks() {
    // Construct a table with 28 tightly correlated columns (driven by factor A)
    // and 4 separate orthogonal columns (driven by factor B).
    // Standard unweighted PCA/doob-tree spends almost all splits on factor A, leaving factor B
    // with high worst-case residual variance; minimax-mwu upweights factor B and cuts max_col_var!
    let n = 2_400usize;
    let c = 32usize;
    let subsets = vec![
        SubsetMeta {
            id: 0,
            name: "dominant_block".to_string(),
            description: "28 copies of factor A".to_string(),
            col_start: 0,
            col_end: 28,
        },
        SubsetMeta {
            id: 1,
            name: "minority_block".to_string(),
            description: "4 copies of independent factor B".to_string(),
            col_start: 28,
            col_end: 32,
        },
    ];
    let columns: Vec<ColumnMeta> = (0..c)
        .map(|j| ColumnMeta {
            id: j,
            name: format!("col_{j}"),
            subset_id: if j < 28 { 0 } else { 1 },
            raw_attribute: "f".to_string(),
            raw_value: format!("{j}"),
        })
        .collect();
    let mut table = BitTable::new("imbalanced", n, columns, subsets, vec![], vec![]);
    let mut rng = ChaCha8Rng::seed_from_u64(31415);
    for r in 0..n {
        let fa = rng.gen_range(0..4usize);
        let fb = rng.gen_range(0..4usize);
        for j in 0..28 {
            let want = ((fa >> (j % 2)) & 1) == 1;
            if want ^ rng.gen_bool(0.05) {
                table.set_bit(r, j);
            }
        }
        for j in 28..32 {
            let want = ((fb >> ((j - 28) % 2)) & 1) == 1;
            if want ^ rng.gen_bool(0.05) {
                table.set_bit(r, j);
            }
        }
    }

    let sk = compute_weighted_pca_sketch(&table, 16, None, 2, 1);
    let dt = partition_doob_tree(
        &sk,
        DoobTreeConfig {
            k_min: 150,
            max_cells: Some(6),
            target_sketch_mse: None,
        },
    );
    let ct_dt = CellTable::build_from_partition(
        &table,
        "dt",
        150,
        &dt.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let cert_dt = compute_global_certificate(&ct_dt);

    let mwu = partition_minimax_mwu(
        &table,
        MinimaxConfig {
            k_min: 150,
            max_cells: Some(6),
            mwu_rounds: 6,
            eta: 2.5,
            sketch_dim: 16,
            ot_refine_iters: 0,
            seed: 1,
        },
    );
    let ct_mwu = CellTable::build_from_partition(
        &table,
        "mwu",
        150,
        &mwu.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let cert_mwu = compute_global_certificate(&ct_mwu);

    assert!(
        cert_mwu.tier1_universal_2way_bound < cert_dt.tier1_universal_2way_bound,
        "minimax-mwu worst-case bound ({:.4}) should beat unweighted doob-tree ({:.4})",
        cert_mwu.tier1_universal_2way_bound,
        cert_dt.tier1_universal_2way_bound
    );
}

#[test]
fn workload_q_prioritization_cuts_q_and_compositional_error() {
    let table = generate_population(&SynthConfig {
        num_rows: 4_000,
        num_cols: 96,
        seed: 2026,
        latent_rank: 8,
        noise_scale: 0.45,
        atg_triple_states: 8,
        high_rank_noise_cols: 12,
    });
    let sketch = compute_weighted_pca_sketch(&table, 32, None, 2, 5);
    let (q_freq, q_x_unseen, q_other) = build_workload_q_experiment(&table, 30, 80, 99);
    let (q_resp, q_w) = extract_workload_atomic_columns(&table, &q_freq);

    let mut all_q = Vec::new();
    all_q.extend(q_freq.clone());
    all_q.extend(q_x_unseen.clone());
    all_q.extend(q_other.clone());
    let exact = evaluate_exact_batch(&table, &all_q);

    let run_mode = |gamma: f64, stratified: bool| -> (f64, f64, f64, f64) {
        let part = partition_workload_q(
            &sketch,
            &q_resp,
            &q_w,
            WorkloadQConfig {
                k_min: 100,
                max_cells: None,
                gamma,
                stratified,
                ot_refine_iters: 0,
                seed: 5,
            },
        );
        let ct = CellTable::build_from_partition(
            &table,
            "wq",
            100,
            &part.cells,
            QuantMode::ExactF32,
            Tier2Config::default(),
        )
        .unwrap();
        let res = evaluate_queries_against_cells(&table, &ct, &all_q, Some(&exact));
        for r in &res {
            assert!(r.tier1_interval_sound, "interval violation on {}", r.name);
        }
        let sums = summarize_by_group(&res);
        let gq = sums.iter().find(|s| s.group == "frequent_Q").unwrap();
        let gqu = sums.iter().find(|s| s.group == "Q_x_unseen").unwrap();
        let go = sums.iter().find(|s| s.group == "held_out_other").unwrap();
        eprintln!(
            "gamma={gamma:.2} strat={stratified:<5} | Q err={:.5} cert={:.5} | QxU err={:.5} | Other err={:.5}",
            gq.tier1_mean_err, gq.tier1_mean_cert, gqu.tier1_mean_err, go.tier1_mean_err
        );
        (gq.tier1_mean_err, gq.tier1_mean_cert, gqu.tier1_mean_err, go.tier1_mean_err)
    };

    let (q0, c0, qu0, o0) = run_mode(0.0, false);
    let (q50, c50, qu50, o50) = run_mode(0.5, false);
    let (q95, c95, _qu95, o95) = run_mode(0.95, false);
    let (_qstrat, cstrat, _qustrat, ostrat) = run_mode(1.0, true);

    assert!(
        q50 < q0 && c50 < c0 && qu50 < qu0,
        "gamma=0.50 should reduce Q err ({q50:.5} vs {q0:.5}), cert ({c50:.5} vs {c0:.5}), and QxU ({qu50:.5} vs {qu0:.5})"
    );
    assert!(
        q95 < q0 && c95 < c0,
        "gamma=0.95 should reduce Q err ({q95:.5} vs {q0:.5}) and cert ({c95:.5} vs {c0:.5})"
    );
    assert!(
        cstrat < 0.5 * c0,
        "stratified-Q should cut deterministic Q certificate by >50% ({cstrat:.5} vs {c0:.5})"
    );
    assert!(
        ostrat > o50 && o95 > o0,
        "prioritizing Q trades higher held-out other error ({o0:.5} -> {o50:.5} -> {o95:.5} -> {ostrat:.5})"
    );

    // When cell capacity covers the atomic columns of Q (e.g., 4 hot columns <= log2(M) splits),
    // stratified-Q drives empirical Q error, deterministic Q cert, and compositional Q^P_new error near zero.
    let small_q = q_freq[..4].to_vec();
    let small_qu = q_x_unseen[..4].to_vec();
    let (sq_resp, sq_w) = extract_workload_atomic_columns(&table, &small_q);
    let mut small_eval = small_q;
    small_eval.extend(small_qu);
    let exact_small = evaluate_exact_batch(&table, &small_eval);

    let p_base = partition_workload_q(
        &sketch,
        &sq_resp,
        &sq_w,
        WorkloadQConfig {
            k_min: 100,
            max_cells: None,
            gamma: 0.0,
            stratified: false,
            ot_refine_iters: 0,
            seed: 5,
        },
    );
    let p_strat = partition_workload_q(
        &sketch,
        &sq_resp,
        &sq_w,
        WorkloadQConfig {
            k_min: 100,
            max_cells: None,
            gamma: 1.0,
            stratified: true,
            ot_refine_iters: 0,
            seed: 5,
        },
    );
    let ct_base = CellTable::build_from_partition(
        &table,
        "base",
        100,
        &p_base.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let ct_strat = CellTable::build_from_partition(
        &table,
        "strat",
        100,
        &p_strat.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let s_base = summarize_by_group(&evaluate_queries_against_cells(
        &table,
        &ct_base,
        &small_eval,
        Some(&exact_small),
    ));
    let s_strat = summarize_by_group(&evaluate_queries_against_cells(
        &table,
        &ct_strat,
        &small_eval,
        Some(&exact_small),
    ));
    let bq = s_base.iter().find(|s| s.group == "frequent_Q").unwrap();
    let sq = s_strat.iter().find(|s| s.group == "frequent_Q").unwrap();
    let bqu = s_base.iter().find(|s| s.group == "Q_x_unseen").unwrap();
    let squ = s_strat.iter().find(|s| s.group == "Q_x_unseen").unwrap();
    assert!(
        sq.tier1_mean_err < 0.25 * bq.tier1_mean_err && sq.tier1_mean_cert < 0.40 * bq.tier1_mean_cert,
        "stratified small-Q should crush both Q err ({:.5} vs {:.5}) and cert ({:.5} vs {:.5})",
        sq.tier1_mean_err,
        bq.tier1_mean_err,
        sq.tier1_mean_cert,
        bq.tier1_mean_cert
    );
    assert!(
        squ.tier1_mean_err <= bqu.tier1_mean_err + 1e-4 && squ.tier1_mean_cert < 0.65 * bqu.tier1_mean_cert,
        "stratified small-Q should tighten compositional Q^P_new cert ({:.5} vs {:.5})",
        squ.tier1_mean_cert,
        bqu.tier1_mean_cert
    );
}
