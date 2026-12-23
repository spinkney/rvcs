use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bounds::compute_global_certificate;
use cellpack::cell::{CellTable, QuantMode};
use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta};
use cellpack::joint_opt::{
    ByteCostModel, DoobTreeHierarchy, JointBudgetConfig, JointTreeObjective,
    global_second_moment_spectral_lb, pack_joint_budgeted, solve_fantope_variable_rank_minimax,
    solve_joint_tree_exact_dp, solve_joint_tree_lagrangian, solve_joint_tree_worst_cell_spectral,
    solve_tier1_minimax_tree_pruning,
};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{
    build_standard_eval_suite, evaluate_exact_batch, evaluate_queries_against_cells,
};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

/// Exhaustively enumerate all valid `(pruning, rank_assignment)` pairs of a small `DoobTreeHierarchy`
/// within `byte_budget` to verify exact global optimality of Theorem 2.1a and 2.1b.
fn brute_force_enumerate_tree(
    tree: &DoobTreeHierarchy,
    nid: usize,
    r_max: usize,
    cost_model: ByteCostModel,
    byte_budget: usize,
) -> Vec<(usize, Vec<(usize, usize)>)> {
    let nd = &tree.nodes[nid];
    let mut out = Vec::new();
    for r in 0..=r_max {
        let c = nd.byte_cost(cost_model, r);
        if c <= byte_budget {
            out.push((c, vec![(nid, r)]));
        }
    }
    if let (Some(l), Some(rc)) = (nd.left, nd.right) {
        let left_opts = brute_force_enumerate_tree(tree, l, r_max, cost_model, byte_budget);
        let right_opts = brute_force_enumerate_tree(tree, rc, r_max, cost_model, byte_budget);
        for (cl, pl) in &left_opts {
            for (cr, pr) in &right_opts {
                if cl + cr <= byte_budget {
                    let mut comb = pl.clone();
                    comb.extend_from_slice(pr);
                    out.push((cl + cr, comb));
                }
            }
        }
    }
    out
}

#[test]
fn theorem2_1_exact_tree_dp_and_worst_cell_match_brute_force_optimum() {
    let table = generate_population(&SynthConfig {
        num_rows: 700,
        num_cols: 32,
        seed: 20261,
        latent_rank: 6,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 4,
    });
    let sketch = compute_weighted_pca_sketch(&table, 16, None, 2, 7);
    let tree = DoobTreeHierarchy::build(
        &table,
        &sketch,
        100,
        3,
        QuantMode::DyadicBits(8),
        Some(5), // <= 5 leaves -> small enough for complete brute-force enumeration!
        false,
    );

    for &cost_model in &[ByteCostModel::Dense, ByteCostModel::PureAwareSparse] {
        // Choose an interesting mid-range budget where both splits and rank increments compete.
        let root_r0 = tree.nodes[0].byte_cost(cost_model, 0);
        let budget = root_r0 * 4 + 40;
        let all_feas = brute_force_enumerate_tree(&tree, 0, 3, cost_model, budget);
        assert!(
            all_feas.len() >= 10,
            "expected nontrivial feasible search space, got {}",
            all_feas.len()
        );

        // 1. Verify Theorem 2.1a (worst-cell spectral error) matches brute-force OPT exactly.
        let bf_worst = all_feas
            .iter()
            .map(|(_, items)| {
                items
                    .iter()
                    .map(|&(nid, r)| tree.nodes[nid].tail_eval(r))
                    .fold(0.0f64, f64::max)
            })
            .fold(f64::INFINITY, f64::min);
        let sol_worst =
            solve_joint_tree_worst_cell_spectral(&tree, budget, cost_model, 3, false).unwrap();
        assert!(sol_worst.used_bytes <= budget);
        assert!(
            (sol_worst.primal_objective - bf_worst).abs() < 1e-9,
            "{cost_model:?}: Theorem 2.1a worst-cell {:.8} != brute-force OPT {:.8}",
            sol_worst.primal_objective,
            bf_worst
        );

        // 2. Verify Theorem 2.1b exact DP (q=1) matches brute-force OPT, and Lagrangian dual bounds OPT!
        for obj in [
            JointTreeObjective::AdditiveSpectralTail,
            JointTreeObjective::WeightedTrace,
            JointTreeObjective::MultiOrderHybrid { alpha_2way: 0.5 },
        ] {
            let bf_add = all_feas
                .iter()
                .map(|(_, items)| {
                    items
                        .iter()
                        .map(|&(nid, r)| tree.nodes[nid].additive_loss(obj, r, tree.num_cols))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            let sol_dp =
                solve_joint_tree_exact_dp(&tree, budget, cost_model, obj, 3, 1).unwrap();
            assert!(sol_dp.used_bytes <= budget);
            assert!(
                (sol_dp.primal_objective - bf_add).abs() < 1e-9,
                "{cost_model:?} {obj:?}: exact DP {:.8} != brute-force OPT {:.8}",
                sol_dp.primal_objective,
                bf_add
            );

            let sol_lag =
                solve_joint_tree_lagrangian(&tree, budget, cost_model, obj, 3).unwrap();
            assert!(sol_lag.used_bytes <= budget);
            let dl = sol_lag.dual_lower_bound.expect("dual lb");
            assert!(
                dl <= bf_add + 1e-8 && bf_add <= sol_lag.primal_objective + 1e-8,
                "{cost_model:?} {obj:?}: dual {dl:.6} <= OPT {bf_add:.6} <= primal {:.6} violated!",
                sol_lag.primal_objective
            );
        }
    }
}

#[test]
fn proposition2_1_global_spectral_lb_and_block_sparse_separation() {
    // Construct K = 6 disjoint blocks, each active on 8 dedicated columns (C = 48) with local rank 2.
    let k_blocks = 6usize;
    let cols_per_block = 8usize;
    let c = k_blocks * cols_per_block;
    let rows_per_block = 200usize;
    let n = k_blocks * rows_per_block;

    let subsets: Vec<SubsetMeta> = (0..k_blocks)
        .map(|b| SubsetMeta {
            id: b,
            name: format!("block_{b}"),
            description: format!("disjoint block {b}"),
            col_start: b * cols_per_block,
            col_end: (b + 1) * cols_per_block,
        })
        .collect();
    let columns: Vec<ColumnMeta> = (0..c)
        .map(|j| ColumnMeta {
            id: j,
            name: format!("b{}_c{}", j / cols_per_block, j % cols_per_block),
            subset_id: j / cols_per_block,
            raw_attribute: format!("blk_{}", j / cols_per_block),
            raw_value: format!("{}", j % cols_per_block),
        })
        .collect();
    let mut table = BitTable::new("block_sparse", n, columns, subsets, vec![], vec![]);
    let mut rng = ChaCha8Rng::seed_from_u64(5151);
    for b in 0..k_blocks {
        for local_r in 0..rows_per_block {
            let r = b * rows_per_block + local_r;
            // Local rank-2 binary pattern inside block b's 8 columns (all other 40 columns are pure 0!).
            let f1 = rng.gen_bool(0.5);
            let f2 = rng.gen_bool(0.5);
            for j in 0..cols_per_block {
                let bit = match j % 4 {
                    0 => f1,
                    1 => !f1,
                    2 => f2,
                    _ => !f2,
                };
                if bit {
                    table.set_bit(r, b * cols_per_block + j);
                }
            }
        }
    }

    // Exact block partition with variable rank 2 per block under PureAwareSparse!
    let block_cells: Vec<Vec<usize>> = (0..k_blocks)
        .map(|b| (b * rows_per_block..(b + 1) * rows_per_block).collect())
        .collect();
    let ranks = vec![2usize; k_blocks];
    let ct_sparse = CellTable::build_from_partition_variable_ranks(
        &table,
        "block-sparse-t2",
        rows_per_block,
        &block_cells,
        &ranks,
        None,
        QuantMode::ExactF32,
        true,
    )
    .unwrap();
    let ct_dense = CellTable::build_from_partition_variable_ranks(
        &table,
        "block-dense-t2",
        rows_per_block,
        &block_cells,
        &ranks,
        None,
        QuantMode::ExactF32,
        false,
    )
    .unwrap();
    let st_sparse =
        ct_sparse.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
    let st_dense =
        ct_dense.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
    // Sparse Tier 2 stores only 8 active columns per block instead of 48 -> >3x smaller Tier 2!
    assert!(
        st_sparse.tier2_factor_bytes * 3 < st_dense.tier2_factor_bytes,
        "expected >3x sparse Tier 2 savings: sparse={} vs dense={}",
        st_sparse.tier2_factor_bytes,
        st_dense.tier2_factor_bytes
    );

    // Check Proposition 2.1 lower bound: at budget allowing D_max = 6 (b1 = 56, b2 = 52 -> B = 312),
    // M_2 has rank 6*3 = 18 (1 mean + 2 local covariance modes per block), so lambda_7(M_2) > 0!
    let (d_max, spec_lb) = global_second_moment_spectral_lb(&table, 312, 56, 52, None);
    assert_eq!(d_max, 6);
    assert!(
        spec_lb > 0.05,
        "Proposition 2.1 global spectral lower bound lambda_7(M_2) should be > 0.05, got {spec_lb:.5}"
    );
}

#[test]
fn theorem2_2_minimax_tree_pruning_and_fantope_rounding_guarantees_and_soundness() {
    let table = generate_population(&SynthConfig {
        num_rows: 2_000,
        num_cols: 40,
        seed: 8080,
        latent_rank: 6,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 6,
    });
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 13);

    // 1. Verify Theorem 2.2a (Tier-1 Minimax Tree Pruning with tau = 0.5).
    let tree = DoobTreeHierarchy::build(
        &table,
        &sketch,
        100,
        4,
        QuantMode::DyadicBits(8),
        None,
        true,
    );
    let tau = 0.5;
    let m_res = solve_tier1_minimax_tree_pruning(&tree, 10, 14, 1.5, tau).unwrap();
    assert!(
        m_res.certified_lp_dual_lb <= m_res.fractional_max_col_var + 1e-6,
        "Theorem 2.2a dual LB ({:.6}) > fractional primal ({:.6})",
        m_res.certified_lp_dual_lb,
        m_res.fractional_max_col_var
    );
    assert!(
        m_res.empirical_error_ratio_vs_frac <= (1.0 / tau) + 1e-6,
        "Theorem 2.2a error ratio {:.4} exceeded 1/tau = {:.4}",
        m_res.empirical_error_ratio_vs_frac,
        1.0 / tau
    );
    assert!(
        m_res.empirical_budget_ratio_vs_frac <= (1.0 / (1.0 - tau)) + 1e-6,
        "Theorem 2.2a budget ratio {:.4} exceeded 1/(1-tau) = {:.4}",
        m_res.empirical_budget_ratio_vs_frac,
        1.0 / (1.0 - tau)
    );

    // 2. Verify Theorem 2.2b (Convex Fantope Variable-Rank Minimax + deterministic theta-spectral rounding).
    let base_part = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: Some(12),
            target_sketch_mse: None,
        },
    );
    let rank_budget = 12 * 2 * (table.num_cols + 4); // avg rank ~2 across 12 cells
    let theta = 0.5;

    // (a) Bicriteria mode: strict_budget = false
    let f_bi = solve_fantope_variable_rank_minimax(
        &table,
        &base_part.cells,
        rank_budget,
        ByteCostModel::PureAwareSparse,
        4,
        12,
        theta,
        false,
    );
    assert!(
        f_bi.certified_lp_dual_lb <= f_bi.fractional_max_col_res_var + 1e-6,
        "Fantope dual LB ({:.6}) > frac primal ({:.6})",
        f_bi.certified_lp_dual_lb,
        f_bi.fractional_max_col_res_var
    );
    assert!(
        f_bi.empirical_error_ratio_vs_frac <= (1.0 / (1.0 - theta)) + 1e-4,
        "Theorem 2.2b error ratio {:.4} exceeded 1/(1-theta) = {:.4}",
        f_bi.empirical_error_ratio_vs_frac,
        1.0 / (1.0 - theta)
    );
    assert!(
        f_bi.empirical_budget_ratio_vs_frac <= (1.0 / theta) + 1e-4,
        "Theorem 2.2b budget ratio {:.4} exceeded 1/theta = {:.4}",
        f_bi.empirical_budget_ratio_vs_frac,
        1.0 / theta
    );

    // (b) Strict-budget mode: strict_budget = true -> rounded bytes <= rank_budget strictly!
    let f_strict = solve_fantope_variable_rank_minimax(
        &table,
        &base_part.cells,
        rank_budget,
        ByteCostModel::PureAwareSparse,
        4,
        12,
        theta,
        true,
    );
    assert!(
        f_strict.rounded_rank_bytes <= rank_budget,
        "strict Fantope rounded_rank_bytes {} > budget {}",
        f_strict.rounded_rank_bytes,
        rank_budget
    );

    // 3. Exhaustive deterministic interval soundness + binary roundtrip for BOTH Fantope & JointBudget!
    let ct_fantope = CellTable::build_from_partition_variable_ranks(
        &table,
        "fantope-minimax",
        100,
        &base_part.cells,
        &f_strict.cell_ranks,
        Some(f_strict.custom_tier2),
        QuantMode::DyadicBits(8),
        true,
    )
    .unwrap();

    let total_budget = 1400usize;
    let (ct_joint, joint_sol) = pack_joint_budgeted(
        &table,
        &sketch,
        JointBudgetConfig {
            k_min: 100,
            byte_budget: total_budget,
            cost_model: ByteCostModel::PureAwareSparse,
            objective: JointTreeObjective::MultiOrderHybrid { alpha_2way: 0.6 },
            r_max: 4,
            quant_mode: QuantMode::DyadicBits(8),
        },
    )
    .unwrap();
    let joint_storage =
        ct_joint.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
    assert!(
        joint_storage.total_compressed_bytes <= total_budget,
        "pack_joint_budgeted exceeded byte budget: {} > {} (used_bytes={})",
        joint_storage.total_compressed_bytes,
        total_budget,
        joint_sol.used_bytes
    );

    let suite = build_standard_eval_suite(&table, 999);
    let exact = evaluate_exact_batch(&table, &suite);

    for ct in [&ct_fantope, &ct_joint] {
        let cert = compute_global_certificate(ct);
        let res = evaluate_queries_against_cells(&table, ct, &suite, Some(&exact));
        let tol = 1e-6;
        for r in &res {
            assert!(
                r.tier1_interval_sound,
                "{}: Tier 1 interval violated on {}",
                ct.method_name, r.name
            );
            if let (Some(t2_ok), Some(t2_err)) = (r.tier2_interval_sound, r.tier2_abs_err) {
                assert!(
                    t2_ok,
                    "{}: Tier 2 interval violated on {} (err={})",
                    ct.method_name, r.name, t2_err
                );
                if let Some(u2) = cert.tier2_universal_2way_bound {
                    assert!(
                        t2_err <= u2 + tol,
                        "{}: universal Tier 2 bound violated on {}: {} > {}",
                        ct.method_name, r.name, t2_err, u2
                    );
                }
            }
        }
    }

    // Binary save/load roundtrip check for sparse variable-rank Tier 2!
    let tmp = std::env::temp_dir().join("cellpack_sparse_t2_roundtrip.cells");
    ct_fantope.save(&tmp).expect("save sparse cells");
    let loaded = CellTable::load(&tmp).expect("load sparse cells");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(loaded.cells.len(), ct_fantope.cells.len());
    for (a, b) in ct_fantope.cells.iter().zip(loaded.cells.iter()) {
        assert_eq!(a.tier2.is_some(), b.tier2.is_some());
        if let (Some(ta), Some(tb)) = (&a.tier2, &b.tier2) {
            assert_eq!(ta.active_cols, tb.active_cols);
            assert_eq!(ta.factors_f32, tb.factors_f32);
        }
    }
}
