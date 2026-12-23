use cellpack::pareto_q::{
    SufficientStatQConfig, compute_pareto_converse_frontier, evaluate_q_alignment_info,
    extract_col_tuple_states, inv_phi_audenaert, inv_psi_entropy_to_var,
    partition_sufficient_stat_q, phi_audenaert, psi_var_to_entropy,
};
use cellpack::partition::{
    DoobTreeConfig, OtAvgConfig, WorkloadQConfig, partition_doob_tree, partition_ot_avg,
    partition_workload_q,
};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{generate_pareto_q_block_table, generate_pareto_q_block_table_exact};

#[test]
fn lemma3_1_and_3_2_exact_tv_continuity_and_concave_psi_identities() {
    // 1. Verify psi(v) and inv_psi(h) exact roundtrip + strict concavity + 4v <= psi(v).
    for i in 0..=100 {
        let v = 0.25 * (i as f64) / 100.0;
        let h = psi_var_to_entropy(v);
        assert!(h + 1e-12 >= 4.0 * v, "4v <= psi(v) violated at v={v}");
        let v_back = inv_psi_entropy_to_var(h);
        assert!((v - v_back).abs() < 1e-10, "inv_psi roundtrip failed at v={v}");
    }
    // Concavity check: psi((v1+v2)/2) >= (psi(v1)+psi(v2))/2.
    for &(v1, v2) in &[(0.01, 0.24), (0.05, 0.20), (0.0, 0.25), (0.10, 0.18)] {
        assert!(
            psi_var_to_entropy(0.5 * (v1 + v2)) + 1e-12
                >= 0.5 * (psi_var_to_entropy(v1) + psi_var_to_entropy(v2))
        );
    }

    // 2. Verify Phi_d(delta) and inv_phi roundtrip across d = 2, 4, 16, 64.
    for d in [2usize, 4, 16, 64] {
        let cap = 1.0 - 1.0 / (d as f64);
        for i in 0..=50 {
            let delta = cap * (i as f64) / 50.0;
            let bits = phi_audenaert(d, delta);
            let back = inv_phi_audenaert(d, bits);
            assert!(
                (delta - back).abs() < 1e-9,
                "d={d}: inv_phi roundtrip failed ({delta} -> {bits} -> {back})"
            );
        }
    }

    // 3. Exhaustively verify Lemma 3.1:
    //    sup_{P_new in F(X_sbar)} |E[q ^ P_new] - E_hat[q ^ P_new]| == 0.5 * TV(P_{q, sbar}, hat{P}_{q, sbar})
    //    on a small discrete table where we enumerate ALL 2^{d_sbar} Boolean predicates P_new!
    let table = generate_pareto_q_block_table(1_600, 3, 2, 2, 1, 101);
    let q_cols = vec![0usize]; // single binary query q = col 0
    let sbar_cols: Vec<usize> = (table.subsets[1].col_start..table.subsets[1].col_end).collect();
    let b_cols: Vec<usize> = (table.subsets[2].col_start..table.subsets[2].col_end).collect();

    let (yq_st, d_q) = extract_col_tuple_states(&table, &q_cols);
    let (sbar_st, d_sbar) = extract_col_tuple_states(&table, &sbar_cols);
    assert_eq!(d_q, 2);
    assert!(d_sbar <= 8);

    let sketch = compute_weighted_pca_sketch(&table, table.num_cols, None, 2, 7);
    let part = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 200,
            max_cells: Some(4),
            target_sketch_mse: None,
        },
    );
    let info = evaluate_q_alignment_info(
        &table,
        &part.cells,
        200,
        &yq_st,
        d_q,
        &sbar_st,
        d_sbar,
        &b_cols,
    );

    // Exhaustively enumerate all 2^{d_sbar} Boolean functions f: {0..d_sbar} -> {0, 1}!
    let n = table.num_rows as f64;
    let mut brute_sup = 0.0f64;
    for mask in 0..(1usize << d_sbar) {
        let mut exact_val = 0.0f64;
        for r in 0..table.num_rows {
            if yq_st[r] == 1 && ((mask >> sbar_st[r]) & 1) == 1 {
                exact_val += 1.0;
            }
        }
        exact_val /= n;

        let mut hat_val = 0.0f64;
        for members in &part.cells {
            let nm = members.len() as f64;
            let mut q1 = 0.0f64;
            let mut f1 = 0.0f64;
            for &r in members {
                if yq_st[r] == 1 {
                    q1 += 1.0;
                }
                if ((mask >> sbar_st[r]) & 1) == 1 {
                    f1 += 1.0;
                }
            }
            hat_val += (nm / n) * (q1 / nm) * (f1 / nm);
        }
        let err = (exact_val - hat_val).abs();
        if err > brute_sup {
            brute_sup = err;
        }
    }

    assert!(
        (brute_sup - 0.5 * info.delta_q_tv).abs() < 1e-11,
        "Lemma 3.1 exact TV equivalence failed: brute_sup={brute_sup:.10}, 0.5*TV={:.10}",
        0.5 * info.delta_q_tv
    );
    assert!(
        (brute_sup - info.worst_binary_q_comp_err).abs() < 1e-11,
        "Lemma 3.1 worst_binary_q_comp_err mismatch: brute_sup={brute_sup:.10} vs {:.10}",
        info.worst_binary_q_comp_err
    );
}

#[test]
fn theorem3_1_converse_and_theorem3_2_sufficient_stat_dominates_naive_stratification() {
    // 1. Exact zero-noise tightness test (Theorem 3.2(2)):
    //    shared_bits = 3 -> I(Y_Q; X_{\bar{S}}) == 3.000 bits exact
    //    q_noise_bits = 3 -> H(Y_Q | X_{\bar{S}}) == 3.000 bits exact (total H(Y_Q) == 6.000 bits)
    //    orth_bits = 4 -> H(X_B) == 4.000 bits exact, I(Y_Q; X_B) == 0.000 bits exact
    //    N = 16,384 (2^10 states * 16 copies), k_min = 512 -> M <= 32, B(k_min) == 5.000 bits exact!
    //    Theorem 3.1 exact frontier at delta_Q = 0: H(X_B | G) >= 4 + 3 - 0 - 5 == 2.000 bits!
    //    Naive stratified-Q lower bound: H(X_B | G) >= 4 + 6 - 0 - 5 == 5.0 -> capped at 4.000 bits!
    let table_exact = generate_pareto_q_block_table_exact(3, 3, 4, 2, 16);
    let n = table_exact.num_rows;
    let k_min = 512usize;
    let q_cols: Vec<usize> = (table_exact.subsets[0].col_start..table_exact.subsets[0].col_end).collect();
    let sbar_shared_cols: Vec<usize> = (0..3).map(|b| table_exact.subsets[1].col_start + b).collect();
    let block_b_cols: Vec<usize> = (0..4).map(|b| table_exact.subsets[2].col_start + b).collect();
    let mut all_sbar_basis = sbar_shared_cols.clone();
    all_sbar_basis.extend_from_slice(&block_b_cols);

    let (yq_st, d_q) = extract_col_tuple_states(&table_exact, &q_cols);
    let (sbar_st, d_sbar) = extract_col_tuple_states(&table_exact, &all_sbar_basis);

    let q_responses: Vec<Vec<u8>> = q_cols
        .iter()
        .map(|&col| (0..n).map(|r| u8::from(table_exact.get_bit(r, col))).collect())
        .collect();
    let q_weights = vec![1.0f64; q_cols.len()];
    let base_sketch = compute_weighted_pca_sketch(&table_exact, table_exact.num_cols, None, 2, 11);

    let p_general = partition_doob_tree(
        &base_sketch,
        DoobTreeConfig {
            k_min,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let p_ot = partition_ot_avg(
        &base_sketch,
        OtAvgConfig {
            k_min,
            max_cells: Some(p_general.cells.len()),
            lloyd_iters: 3,
            dual_iters: 12,
            seed: 11,
        },
    );
    let p_wq_mid = partition_workload_q(
        &base_sketch,
        &q_responses,
        &q_weights,
        WorkloadQConfig {
            k_min,
            max_cells: None,
            gamma: 0.5,
            stratified: false,
            ot_refine_iters: 0,
            seed: 11,
        },
    );
    let p_strat = partition_workload_q(
        &base_sketch,
        &q_responses,
        &q_weights,
        WorkloadQConfig {
            k_min,
            max_cells: None,
            gamma: 1.0,
            stratified: true,
            ot_refine_iters: 0,
            seed: 11,
        },
    );
    let p_suff_cont = partition_sufficient_stat_q(
        &table_exact,
        &q_cols,
        &q_responses,
        &q_weights,
        SufficientStatQConfig {
            k_min,
            max_cells: None,
            gamma: 0.85,
            stratified_suff: false,
            sketch_dim: 16,
            ot_refine_iters: 3,
            seed: 11,
        },
    );
    let p_suff_strat = partition_sufficient_stat_q(
        &table_exact,
        &q_cols,
        &q_responses,
        &q_weights,
        SufficientStatQConfig {
            k_min,
            max_cells: None,
            gamma: 1.0,
            stratified_suff: true,
            sketch_dim: 16,
            ot_refine_iters: 0,
            seed: 11,
        },
    );

    let allocs = [
        ("doob-tree", &p_general.cells),
        ("ot-avg", &p_ot.cells),
        ("workload-q(0.5)", &p_wq_mid.cells),
        ("stratified-Q", &p_strat.cells),
        ("suff-stat-cont(0.85+OT)", &p_suff_cont.cells),
        ("suff-stat-stratified", &p_suff_strat.cells),
    ];

    let mut strat_info = None;
    let mut suff_info = None;

    for (name, cells) in allocs {
        let info = evaluate_q_alignment_info(
            &table_exact,
            cells,
            k_min,
            &yq_st,
            d_q,
            &sbar_st,
            d_sbar,
            &block_b_cols,
        );
        eprintln!(
            "{name:<24} | H(G)={:.2}/{:.2} | delta_Q={:.4} (Pinsker<={:.4}) | H(X_B|G)={:.3} | Thm3.1 LHS={:.3} >= RHS_kmin={:.3}",
            info.cell_entropy_hg_bits,
            info.capacity_ceiling_bits,
            info.delta_q_tv,
            info.pinsker_delta_q_ub,
            info.h_xb_given_g_bits,
            info.theorem3_1_lhs_bits,
            info.theorem3_1_rhs_kmin_bits,
        );

        assert!(
            info.i_yq_g_bits + 1e-6 >= info.i_hat_yq_sbar_bits,
            "{name}: DPI violated: I(Y_Q;G)={} < I_hat={}",
            info.i_yq_g_bits,
            info.i_hat_yq_sbar_bits
        );
        assert!(
            info.i_yq_sbar_bits - info.i_hat_yq_sbar_bits
                <= phi_audenaert(d_q, info.delta_q_tv) + 1e-6,
            "{name}: Lemma 3.2(1) Zhang-Audenaert continuity violated!"
        );
        assert!(
            info.h_xb_given_g_bits <= info.block_b_sum_psi_var_bits + 1e-6,
            "{name}: Lemma 3.2(2) variance-to-entropy inequality violated!"
        );
        assert!(
            info.delta_q_tv <= info.pinsker_delta_q_ub + 1e-6,
            "{name}: Pinsker upper bound violated: {} > {}",
            info.delta_q_tv,
            info.pinsker_delta_q_ub
        );
        assert!(
            info.theorem3_1_lhs_bits + 1e-6 >= info.theorem3_1_rhs_hg_bits,
            "{name}: Theorem 3.1 (H(G)) violated: {:.4} < {:.4}",
            info.theorem3_1_lhs_bits,
            info.theorem3_1_rhs_hg_bits
        );
        assert!(
            info.theorem3_1_lhs_bits + 1e-6 >= info.theorem3_1_rhs_kmin_bits,
            "{name}: Theorem 3.1 (k_min) violated: {:.4} < {:.4}",
            info.theorem3_1_lhs_bits,
            info.theorem3_1_rhs_kmin_bits
        );

        if name == "stratified-Q" {
            strat_info = Some(info);
        } else if name == "suff-stat-stratified" {
            suff_info = Some(info);
        }
    }

    let st = strat_info.unwrap();
    let sf = suff_info.unwrap();

    // Exact tightness verification: sufficient-stat-stratified achieves ZERO compositional error
    // AND hits the exact Theorem 3.1 lower bound H(X_B | G) == 2.000 bits (vs naive stratified-Q == 4.000 bits)!
    assert!(
        sf.delta_q_tv < 1e-9,
        "exact-grid sufficient-stat-stratified should achieve delta_Q == 0, got {:.6}",
        sf.delta_q_tv
    );
    assert!(
        sf.h_xb_given_g_bits + 1.5 < st.h_xb_given_g_bits,
        "sufficient-stat-stratified H(X_B|G) ({:.3}) should beat naive stratified-Q ({:.3}) by >1.5 bits!",
        sf.h_xb_given_g_bits,
        st.h_xb_given_g_bits
    );

    let frontier = compute_pareto_converse_frontier(
        d_q,
        sf.h_yq_bits,
        sf.i_yq_sbar_bits,
        sf.i_yq_xb_bits,
        sf.h_xb_bits,
        block_b_cols.len(),
        n,
        k_min,
        21,
    );
    assert!(
        (frontier[0].min_h_xb_given_g_bits - 2.0).abs() < 1e-9,
        "exact frontier at delta_Q=0 must be 2.000 bits, got {:.6}",
        frontier[0].min_h_xb_given_g_bits
    );
    assert!(
        (sf.h_xb_given_g_bits - frontier[0].min_h_xb_given_g_bits).abs() < 0.05,
        "sufficient-stat-stratified ({:.4} bits) should hit exact Theorem 3.1 frontier ({:.4} bits)!",
        sf.h_xb_given_g_bits,
        frontier[0].min_h_xb_given_g_bits
    );

    // 2. Also verify robustness on a noisy Monte Carlo sample (8,000 rows, k_min=250).
    let table_mc = generate_pareto_q_block_table(8_000, 3, 3, 4, 2, 20263);
    let q_resp_mc: Vec<Vec<u8>> = q_cols
        .iter()
        .map(|&col| {
            (0..table_mc.num_rows)
                .map(|r| u8::from(table_mc.get_bit(r, col)))
                .collect()
        })
        .collect();
    let (yq_mc, dq_mc) = extract_col_tuple_states(&table_mc, &q_cols);
    let (sb_mc, dsb_mc) = extract_col_tuple_states(&table_mc, &all_sbar_basis);
    let sk_mc = compute_weighted_pca_sketch(&table_mc, table_mc.num_cols, None, 2, 19);
    let mc_strat = partition_workload_q(
        &sk_mc,
        &q_resp_mc,
        &q_weights,
        WorkloadQConfig {
            k_min: 250,
            max_cells: None,
            gamma: 1.0,
            stratified: true,
            ot_refine_iters: 0,
            seed: 19,
        },
    );
    let mc_suff = partition_sufficient_stat_q(
        &table_mc,
        &q_cols,
        &q_resp_mc,
        &q_weights,
        SufficientStatQConfig {
            k_min: 250,
            max_cells: None,
            gamma: 1.0,
            stratified_suff: true,
            sketch_dim: 16,
            ot_refine_iters: 0,
            seed: 19,
        },
    );
    let info_mc_strat = evaluate_q_alignment_info(
        &table_mc,
        &mc_strat.cells,
        250,
        &yq_mc,
        dq_mc,
        &sb_mc,
        dsb_mc,
        &block_b_cols,
    );
    let info_mc_suff = evaluate_q_alignment_info(
        &table_mc,
        &mc_suff.cells,
        250,
        &yq_mc,
        dq_mc,
        &sb_mc,
        dsb_mc,
        &block_b_cols,
    );
    assert!(
        info_mc_suff.theorem3_1_lhs_bits + 1e-6 >= info_mc_suff.theorem3_1_rhs_kmin_bits
            && info_mc_strat.theorem3_1_lhs_bits + 1e-6 >= info_mc_strat.theorem3_1_rhs_kmin_bits
    );
    assert!(
        info_mc_suff.delta_q_tv < 0.35 * info_mc_strat.delta_q_tv
            && info_mc_suff.h_xb_given_g_bits + 1.2 < info_mc_strat.h_xb_given_g_bits,
        "MC suff-stat (delta={:.4}, H_B={:.3}) must strongly dominate naive stratified-Q (delta={:.4}, H_B={:.3})",
        info_mc_suff.delta_q_tv,
        info_mc_suff.h_xb_given_g_bits,
        info_mc_strat.delta_q_tv,
        info_mc_strat.h_xb_given_g_bits
    );
}
