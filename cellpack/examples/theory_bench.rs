use std::collections::BTreeSet;
use std::fmt::Write as FmtWrite;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use cellpack::bounds::compute_global_certificate;
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
use cellpack::joint_opt::{
    ByteCostModel, DoobTreeHierarchy, JointTreeObjective, global_second_moment_spectral_lb,
    solve_fantope_variable_rank_minimax, solve_joint_tree_lagrangian,
    solve_joint_tree_worst_cell_spectral, solve_tier1_minimax_tree_pruning,
};
use cellpack::pareto_q::{
    QAlignmentInfoStats, SufficientStatQConfig, compute_pareto_converse_frontier,
    evaluate_q_alignment_info, extract_col_tuple_states, partition_sufficient_stat_q,
};
use cellpack::partition::{DoobTreeConfig, WorkloadQConfig, partition_doob_tree, partition_workload_q};
use cellpack::query::{
    build_standard_eval_suite, build_workload_q_experiment, evaluate_exact_batch,
    evaluate_queries_against_cells, extract_workload_atomic_columns, summarize_by_group,
};
use cellpack::simplex_bounds::{
    ParitySeparationRecord, analyze_simplex_multiway_bounds, evaluate_partition_kway_error,
    extract_kway_joint_from_subsets, parity_simplex_bounds, verify_uniform_diagonal_tightness,
};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{
    generate_nonuniform_kway_diagonal_table, generate_pareto_q_block_table_exact,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UniformTightnessRow {
    k_modes: usize,
    d_states: usize,
    w_min: f64,
    r_dilution: f64,
    achieved_tv: f64,
    theoretical_tv_lb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NonUniformSepRow {
    k_modes: usize,
    d_states: usize,
    w_min: f64,
    max_cells_m: usize,
    atg_cut_frob_floor: f64,
    simplex_tv_lb: f64,
    simplex_linf_lb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EmpiricalSimplexRow {
    dataset: String,
    tuple_label: String,
    k_modes: usize,
    support_size: usize,
    k_min: usize,
    max_cells_m: usize,
    simplex_tv_lb: f64,
    actual_doob_tv: f64,
    simplex_linf_lb: f64,
    actual_doob_linf: f64,
    atg_max_cut_frob_floor: f64,
    tc_bits: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JointBudgetRow {
    dataset: String,
    budget_mb: f64,
    method: String,
    compressed_mb: f64,
    num_cells: usize,
    min_rank: usize,
    mean_rank: f64,
    max_rank: usize,
    build_sec: f64,
    two_way_mean_err: f64,
    two_way_max_err: f64,
    three_way_mean_err: f64,
    three_way_max_err: f64,
    univ_2way_cert: f64,
    spectral_ub: Option<f64>,
    duality_gap_rel: Option<f64>,
    cert_violations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MinimaxTreePruningBenchRow {
    dataset: String,
    max_cells_budget: usize,
    tau: f64,
    frac_avg_cells: f64,
    frac_max_col_var: f64,
    certified_lp_dual_lb: f64,
    rounded_cells: usize,
    rounded_max_col_var: f64,
    error_ratio_vs_frac: f64,
    budget_ratio_vs_frac: f64,
    best_strict_max_col_var: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FantopeBenchRow {
    dataset: String,
    budget_mb: f64,
    num_cells: usize,
    theta: f64,
    frac_max_col_res_var: f64,
    certified_lp_dual_lb: f64,
    rounded_max_col_res_var: f64,
    rounded_rank_mb: f64,
    error_ratio_vs_frac: f64,
    budget_ratio_vs_frac: f64,
    mean_rank: f64,
    max_rank: usize,
    two_way_mean_err: f64,
    two_way_max_err: f64,
    cert_violations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParetoTightnessSweepRow {
    shared_bits: usize,
    q_noise_bits: usize,
    orth_bits: usize,
    b_kmin_bits: f64,
    method: String,
    delta_q_tv: f64,
    h_xb_given_g_bits: f64,
    thm3_1_frontier_at_zero_bits: f64,
    naive_strat_lb_bits: f64,
    thm3_1_lhs_bits: f64,
    thm3_1_rhs_kmin_bits: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EmpiricalParetoRow {
    dataset: String,
    method: String,
    num_cells: usize,
    build_sec: f64,
    q_mean_err: f64,
    q_max_err: f64,
    q_x_unseen_mean_err: f64,
    q_x_unseen_max_err: f64,
    other_mean_err: f64,
    other_max_err: f64,
    cert_violations: usize,
    info: QAlignmentInfoStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FullTheoryVerificationReport {
    uniform_tightness: Vec<UniformTightnessRow>,
    nonuniform_separation: Vec<NonUniformSepRow>,
    parity_separation: Vec<ParitySeparationRecord>,
    empirical_simplex: Vec<EmpiricalSimplexRow>,
    joint_budget_comparison: Vec<JointBudgetRow>,
    global_spectral_lbs: Vec<(String, f64, usize, f64)>,
    minimax_tree_pruning: Vec<MinimaxTreePruningBenchRow>,
    fantope_minimax: Vec<FantopeBenchRow>,
    pareto_tightness_sweep: Vec<ParetoTightnessSweepRow>,
    empirical_pareto: Vec<EmpiricalParetoRow>,
}

fn eval_cell_table_row(
    dataset: &str,
    budget_mb: f64,
    method: &str,
    table: &BitTable,
    ct: &CellTable,
    suite: &[cellpack::query::QuerySpec],
    exact: &[f64],
    build_sec: f64,
    duality_gap_rel: Option<f64>,
) -> JointBudgetRow {
    let storage = ct.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
    let cert = compute_global_certificate(ct);
    let res = evaluate_queries_against_cells(table, ct, suite, Some(exact));
    let sums = summarize_by_group(&res);
    let use_t2 = ct.cells.iter().any(|c| c.tier2.is_some());

    let g2 = sums.iter().find(|g| g.group == "2-way");
    let g3 = sums.iter().find(|g| g.group == "3-way");
    let two_way_mean = if use_t2 {
        g2.and_then(|g| g.tier2_mean_err).unwrap_or(0.0)
    } else {
        g2.map(|g| g.tier1_mean_err).unwrap_or(0.0)
    };
    let two_way_max = if use_t2 {
        g2.and_then(|g| g.tier2_max_err).unwrap_or(0.0)
    } else {
        g2.map(|g| g.tier1_max_err).unwrap_or(0.0)
    };
    let three_way_mean = g3.map(|g| g.tier1_mean_err).unwrap_or(0.0);
    let three_way_max = g3.map(|g| g.tier1_max_err).unwrap_or(0.0);
    let viols: usize = sums
        .iter()
        .map(|g| g.tier1_violations + g.tier2_violations)
        .sum();

    let ranks: Vec<usize> = ct
        .cells
        .iter()
        .map(|c| c.tier2.as_ref().map(|t| t.rank).unwrap_or(0))
        .collect();
    let min_rank = ranks.iter().copied().min().unwrap_or(0);
    let max_rank = ranks.iter().copied().max().unwrap_or(0);
    let mean_rank = ranks.iter().sum::<usize>() as f64 / (ranks.len().max(1) as f64);
    let univ_2way = if use_t2 {
        cert.tier2_universal_2way_bound
            .unwrap_or(cert.tier1_universal_2way_bound)
    } else {
        cert.tier1_universal_2way_bound
    };

    JointBudgetRow {
        dataset: dataset.to_string(),
        budget_mb,
        method: method.to_string(),
        compressed_mb: storage.total_compressed_bytes as f64 / (1024.0 * 1024.0),
        num_cells: ct.cells.len(),
        min_rank,
        mean_rank,
        max_rank,
        build_sec,
        two_way_mean_err: two_way_mean,
        two_way_max_err: two_way_max,
        three_way_mean_err: three_way_mean,
        three_way_max_err: three_way_max,
        univ_2way_cert: univ_2way,
        spectral_ub: cert.tier2_bilinear_spectral_ub,
        duality_gap_rel,
        cert_violations: viols,
    }
}

fn run_empirical_dataset_experiments(
    label: &str,
    table: &BitTable,
    simplex_tuples: &[Vec<usize>],
    seed: u64,
    out_simplex: &mut Vec<EmpiricalSimplexRow>,
    out_joint: &mut Vec<JointBudgetRow>,
    out_spec_lbs: &mut Vec<(String, f64, usize, f64)>,
    out_minimax_tree: &mut Vec<MinimaxTreePruningBenchRow>,
    out_fantope: &mut Vec<FantopeBenchRow>,
    out_pareto: &mut Vec<EmpiricalParetoRow>,
) -> Result<(), String> {
    eprintln!("\n=== [{label}] ({} rows x {} cols, {} subsets) ===", table.num_rows, table.num_cols, table.subsets.len());
    let t_sk = Instant::now();
    let sketch = compute_weighted_pca_sketch(table, 48, None, 2, seed);
    eprintln!("[{label}] PCA sketch built in {:.2}s ({:.1}% var)", t_sk.elapsed().as_secs_f64(), sketch.captured_variance_ratio * 100.0);

    // -------------------------------------------------------------------------
    // EXPERIMENT 1C: Multi-way Simplex Lower Bounds vs ATG & Actual Partitions
    // -------------------------------------------------------------------------
    let k_mins = [100usize, 250, 500, 1000, 2500, 5000];
    eprintln!("[{label}] Exp 1C: computing K-way simplex lower bounds vs ATG...");
    let srep = analyze_simplex_multiway_bounds(table, simplex_tuples, &k_mins, Some(120_000));
    // Prebuild doob-tree partitions for k_mins once to evaluate actual K-way TV & L_inf.
    let doob_parts: Vec<(usize, Vec<Vec<usize>>)> = k_mins
        .iter()
        .map(|&km| {
            let p = partition_doob_tree(
                &sketch,
                DoobTreeConfig {
                    k_min: km,
                    max_cells: None,
                    target_sketch_mse: None,
                },
            );
            (km, p.cells)
        })
        .collect();

    for (t_idx, sids) in simplex_tuples.iter().enumerate() {
        let dist = extract_kway_joint_from_subsets(table, sids, 6);
        let analysis = &srep.tuple_analyses[t_idx];
        for (k_idx, &(km, ref cells)) in doob_parts.iter().enumerate() {
            let (actual_tv, actual_linf) = evaluate_partition_kway_error(&dist, cells);
            let b = &analysis.bounds_by_kmin[k_idx];
            assert!(
                actual_tv + 1e-8 >= b.tv_lb_best,
                "{label} {} k_min={km}: actual TV {actual_tv} < lb {}",
                analysis.label,
                b.tv_lb_best
            );
            out_simplex.push(EmpiricalSimplexRow {
                dataset: label.to_string(),
                tuple_label: analysis.label.clone(),
                k_modes: analysis.k_modes,
                support_size: analysis.support_size,
                k_min: km,
                max_cells_m: b.max_cells_m,
                simplex_tv_lb: b.tv_lb_best,
                actual_doob_tv: actual_tv,
                simplex_linf_lb: b.linf_lb,
                actual_doob_linf: actual_linf,
                atg_max_cut_frob_floor: b.atg_max_cut_frob_floor,
                tc_bits: analysis.total_correlation_bits,
            });
        }
    }

    // -------------------------------------------------------------------------
    // EXPERIMENT 2: Joint Partition + Variable Per-Cell Rank under Byte Budget
    // -------------------------------------------------------------------------
    eprintln!("[{label}] Exp 2: precomputing exact eval suite & DoobTreeHierarchy (k_min=500)...");
    let suite = build_standard_eval_suite(table, seed ^ 0xA5A5);
    let exact = evaluate_exact_batch(table, &suite);
    let qmode = QuantMode::DyadicBits(8);
    let k_min_j = 500usize;
    let r_max = 6usize;

    let t_hier = Instant::now();
    let tree = DoobTreeHierarchy::build(table, &sketch, k_min_j, r_max, qmode, None, true);
    let hier_sec = t_hier.elapsed().as_secs_f64();
    eprintln!(
        "[{label}] DoobTreeHierarchy built in {:.2}s ({} nodes)",
        hier_sec,
        tree.nodes.len()
    );

    let b1_dense = tree.nodes[0].dense_t1_bytes;
    let b2_dense = tree.nodes[0].dense_t2_per_rank_bytes;

    for &budget_mb in &[1.0f64, 2.5, 5.0] {
        let budget_bytes = (budget_mb * 1024.0 * 1024.0).round() as usize;
        eprintln!("[{label}] Exp 2 @ B = {budget_mb:.1} MB ({budget_bytes} bytes)...");

        // Proposition 2.1 global spectral lower bound (skip if D_max >= C -> trivially 0).
        let (d_max, spec_lb) =
            global_second_moment_spectral_lb(table, budget_bytes, b1_dense, b2_dense, Some(120_000));
        out_spec_lbs.push((label.to_string(), budget_mb, d_max, spec_lb));

        // 1. Single-cell global SVD baseline (Proposition 2.1 check: M=1, rank up to 32 within budget).
        {
            let ts = Instant::now();
            let avail_r = budget_bytes.saturating_sub(b1_dense) / b2_dense;
            let r1 = avail_r.min(32).min(table.num_cols);
            let single_cell = vec![(0..table.num_rows).collect::<Vec<usize>>()];
            let ct = CellTable::build_from_partition(
                table,
                format!("single-cell-svd(r={r1})"),
                k_min_j,
                &single_cell,
                qmode,
                Tier2Config {
                    max_rank: r1,
                    spectral_trigger: 0.0,
                },
            )?;
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                &format!("Single-cell global SVD (M=1, r={r1})"),
                table,
                &ct,
                &suite,
                &exact,
                ts.elapsed().as_secs_f64(),
                None,
            ));
        }

        // 2. Pure Tier 1 doob-tree (r_m = 0, maximum cells fitting strictly inside budget_bytes).
        {
            let ts = Instant::now();
            let sol_t1 = solve_joint_tree_lagrangian(
                &tree,
                budget_bytes,
                ByteCostModel::PureAwareSparse,
                JointTreeObjective::WeightedTrace,
                0,
            )?;
            let (cells, ranks) = sol_t1.materialize_cells_and_ranks(&tree);
            let ct = CellTable::build_from_partition_variable_ranks(
                table,
                "pure-tier1-budget",
                k_min_j,
                &cells,
                &ranks,
                None,
                qmode,
                true,
            )?;
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                "Pure Tier 1 (r=0, sparse)",
                table,
                &ct,
                &suite,
                &exact,
                hier_sec + ts.elapsed().as_secs_f64(),
                sol_t1.duality_gap_rel,
            ));
        }

        // 3. Fixed uniform Tier 2 rank=4 (dense), capping max_cells so compressed size <= budget_bytes.
        {
            let ts = Instant::now();
            let per_cell_u4 = b1_dense + 4 * b2_dense;
            let m_u4 = (budget_bytes / per_cell_u4).max(1);
            let part = partition_doob_tree(
                &sketch,
                DoobTreeConfig {
                    k_min: k_min_j,
                    max_cells: Some(m_u4),
                    target_sketch_mse: None,
                },
            );
            let ct = CellTable::build_from_partition(
                table,
                "uniform-t2-r4-dense",
                k_min_j,
                &part.cells,
                qmode,
                Tier2Config {
                    max_rank: 4,
                    spectral_trigger: 0.0,
                },
            )?;
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                "Uniform Tier 2 (r=4, dense)",
                table,
                &ct,
                &suite,
                &exact,
                ts.elapsed().as_secs_f64(),
                None,
            ));
        }

        // 4. Joint Tree-DP Lagrangian (Dense, Multi-Order Hybrid alpha=0.6, variable r_m <= 6).
        {
            let ts = Instant::now();
            let sol = solve_joint_tree_lagrangian(
                &tree,
                budget_bytes,
                ByteCostModel::Dense,
                JointTreeObjective::MultiOrderHybrid { alpha_2way: 0.6 },
                r_max,
            )?;
            let (cells, ranks) = sol.materialize_cells_and_ranks(&tree);
            let ct = CellTable::build_from_partition_variable_ranks(
                table,
                "joint-tree-dense",
                k_min_j,
                &cells,
                &ranks,
                None,
                qmode,
                false,
            )?;
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                "Joint Tree-DP (variable r, dense)",
                table,
                &ct,
                &suite,
                &exact,
                hier_sec + ts.elapsed().as_secs_f64(),
                sol.duality_gap_rel,
            ));
        }

        // 5. Joint Tree-DP Lagrangian (PureAwareSparse, Multi-Order Hybrid alpha=0.6, variable r_m <= 6).
        {
            let ts = Instant::now();
            let sol = solve_joint_tree_lagrangian(
                &tree,
                budget_bytes,
                ByteCostModel::PureAwareSparse,
                JointTreeObjective::MultiOrderHybrid { alpha_2way: 0.6 },
                r_max,
            )?;
            let (cells, ranks) = sol.materialize_cells_and_ranks(&tree);
            let ct = CellTable::build_from_partition_variable_ranks(
                table,
                "joint-tree-sparse",
                k_min_j,
                &cells,
                &ranks,
                None,
                qmode,
                true,
            )?;
            let storage =
                ct.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
            assert!(
                storage.total_compressed_bytes <= budget_bytes,
                "{label} B={budget_mb}MB: joint-sparse exceeded budget ({} > {})",
                storage.total_compressed_bytes,
                budget_bytes
            );
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                "Joint Tree-DP (variable r, sparse)",
                table,
                &ct,
                &suite,
                &exact,
                hier_sec + ts.elapsed().as_secs_f64(),
                sol.duality_gap_rel,
            ));
        }

        // 6. Joint Tree-DP Worst-Cell Spectral (Theorem 2.1a, PureAwareSparse, variable r_m <= 6).
        {
            let ts = Instant::now();
            let sol = solve_joint_tree_worst_cell_spectral(
                &tree,
                budget_bytes,
                ByteCostModel::PureAwareSparse,
                r_max,
                false,
            )?;
            let (cells, ranks) = sol.materialize_cells_and_ranks(&tree);
            let ct = CellTable::build_from_partition_variable_ranks(
                table,
                "joint-worst-cell-sparse",
                k_min_j,
                &cells,
                &ranks,
                None,
                qmode,
                true,
            )?;
            out_joint.push(eval_cell_table_row(
                label,
                budget_mb,
                "Joint Worst-Cell Spectral (sparse)",
                table,
                &ct,
                &suite,
                &exact,
                hier_sec + ts.elapsed().as_secs_f64(),
                sol.duality_gap_rel,
            ));
        }
    }

    // Theorem 2.2a: Tier-1 Minimax Tree Pruning check at M = 500 cells, tau = 0.5.
    {
        eprintln!("[{label}] Exp 2b: Tier-1 Minimax Tree Pruning (M=500, tau=0.5)...");
        let m_res = solve_tier1_minimax_tree_pruning(&tree, 500, 12, 1.5, 0.5)?;
        out_minimax_tree.push(MinimaxTreePruningBenchRow {
            dataset: label.to_string(),
            max_cells_budget: 500,
            tau: 0.5,
            frac_avg_cells: m_res.fractional_avg_cells,
            frac_max_col_var: m_res.fractional_max_col_var,
            certified_lp_dual_lb: m_res.certified_lp_dual_lb,
            rounded_cells: m_res.rounded_cells,
            rounded_max_col_var: m_res.rounded_max_col_var,
            error_ratio_vs_frac: m_res.empirical_error_ratio_vs_frac,
            budget_ratio_vs_frac: m_res.empirical_budget_ratio_vs_frac,
            best_strict_max_col_var: m_res.best_strict_budget_max_col_var,
        });
    }

    // Theorem 2.2b: Convex Fantope Variable-Rank Minimax on M = 400 cells @ B_2 = 1.5 MB rank budget.
    {
        eprintln!("[{label}] Exp 2c: Convex Fantope Variable-Rank Minimax (M=400, B_rank=1.5MB)...");
        let p_400 = partition_doob_tree(
            &sketch,
            DoobTreeConfig {
                k_min: 1000,
                max_cells: Some(400),
                target_sketch_mse: None,
            },
        );
        let rank_budget_bytes = (1.5 * 1024.0 * 1024.0) as usize;
        let f_res = solve_fantope_variable_rank_minimax(
            table,
            &p_400.cells,
            rank_budget_bytes,
            ByteCostModel::PureAwareSparse,
            4,
            6,
            0.5,
            true,
        );
        let ct_f = CellTable::build_from_partition_variable_ranks(
            table,
            "fantope-minimax-strict",
            1000,
            &p_400.cells,
            &f_res.cell_ranks,
            Some(f_res.custom_tier2),
            qmode,
            true,
        )?;
        let qres = evaluate_queries_against_cells(table, &ct_f, &suite, Some(&exact));
        let sums = summarize_by_group(&qres);
        let g2 = sums.iter().find(|g| g.group == "2-way");
        let viols: usize = sums
            .iter()
            .map(|g| g.tier1_violations + g.tier2_violations)
            .sum();
        assert_eq!(viols, 0, "{label}: Fantope minimax had certificate violations!");
        out_fantope.push(FantopeBenchRow {
            dataset: label.to_string(),
            budget_mb: 1.5,
            num_cells: p_400.cells.len(),
            theta: 0.5,
            frac_max_col_res_var: f_res.fractional_max_col_res_var,
            certified_lp_dual_lb: f_res.certified_lp_dual_lb,
            rounded_max_col_res_var: f_res.rounded_max_col_res_var,
            rounded_rank_mb: f_res.rounded_rank_bytes as f64 / (1024.0 * 1024.0),
            error_ratio_vs_frac: f_res.empirical_error_ratio_vs_frac,
            budget_ratio_vs_frac: f_res.empirical_budget_ratio_vs_frac,
            mean_rank: f_res.mean_rank,
            max_rank: f_res.max_rank,
            two_way_mean_err: g2.and_then(|g| g.tier2_mean_err).unwrap_or(0.0),
            two_way_max_err: g2.and_then(|g| g.tier2_max_err).unwrap_or(0.0),
            cert_violations: viols,
        });
    }

    // -------------------------------------------------------------------------
    // EXPERIMENT 3B: Compositional Q-Alignment Pareto Frontier on 1M-Row Data
    // -------------------------------------------------------------------------
    eprintln!("[{label}] Exp 3B: compositional Q-alignment Pareto sweep (k_min=500)...");
    let q_kmin = 500usize;
    let (q_freq, q_x_unseen, q_other) = build_workload_q_experiment(table, 60, 240, seed ^ 0xBEEF);
    let (q_responses, q_weights) = extract_workload_atomic_columns(table, &q_freq);

    // Collect atomic Q column IDs and compact discrete state projections for exact Theorem 3.1 evaluation.
    let mut q_col_set = BTreeSet::new();
    for q in &q_freq {
        for &(c, _) in &q.predicates {
            q_col_set.insert(c);
        }
    }
    let q_cols: Vec<usize> = q_col_set.into_iter().collect();

    // Pick top-6 highest-variance Q columns (d_q <= 64), top-7 coupled non-Q columns (d_sbar <= 128),
    // and 6 held-out non-Q columns from `q_other` as block B for exact Theorem 3.1 accounting.
    let means = table.col_means();
    let mut q_ranked = q_cols.clone();
    q_ranked.sort_by(|&a, &b| (means[b] * (1.0 - means[b])).total_cmp(&(means[a] * (1.0 - means[a]))));
    let yq_eval_cols: Vec<usize> = q_ranked.into_iter().take(6).collect();

    let mut other_col_set = BTreeSet::new();
    for q in &q_other {
        for &(c, _) in &q.predicates {
            if !q_cols.contains(&c) {
                other_col_set.insert(c);
            }
        }
    }
    let mut other_ranked: Vec<usize> = other_col_set.into_iter().collect();
    other_ranked.sort_by(|&a, &b| (means[b] * (1.0 - means[b])).total_cmp(&(means[a] * (1.0 - means[a]))));
    let sbar_eval_cols: Vec<usize> = other_ranked.iter().copied().take(7).collect();
    let block_b_cols: Vec<usize> = other_ranked.iter().copied().skip(7).take(6).collect();
    let block_b_cols = if block_b_cols.len() < 4 {
        other_ranked.iter().copied().take(6).collect()
    } else {
        block_b_cols
    };

    let (yq_st, d_q) = extract_col_tuple_states(table, &yq_eval_cols);
    let (sbar_st, d_sbar) = extract_col_tuple_states(table, &sbar_eval_cols);

    let mut all_q_eval = Vec::new();
    all_q_eval.extend(q_freq.clone());
    all_q_eval.extend(q_x_unseen.clone());
    all_q_eval.extend(q_other.clone());
    let exact_q_all = evaluate_exact_batch(table, &all_q_eval);

    enum QModeSpec {
        WorkloadQ { gamma: f64, stratified: bool },
        SuffStatQ { gamma: f64, stratified_suff: bool },
    }
    let modes = vec![
        ("general (gamma=0.00)", QModeSpec::WorkloadQ { gamma: 0.0, stratified: false }),
        ("workload-q (gamma=0.50)", QModeSpec::WorkloadQ { gamma: 0.5, stratified: false }),
        ("workload-q (gamma=0.95)", QModeSpec::WorkloadQ { gamma: 0.95, stratified: false }),
        ("stratified-Q", QModeSpec::WorkloadQ { gamma: 1.0, stratified: true }),
        ("sufficient-stat-q (gamma=0.50)", QModeSpec::SuffStatQ { gamma: 0.5, stratified_suff: false }),
        ("sufficient-stat-q (gamma=0.90)", QModeSpec::SuffStatQ { gamma: 0.9, stratified_suff: false }),
        ("sufficient-stat-q (stratified)", QModeSpec::SuffStatQ { gamma: 1.0, stratified_suff: true }),
    ];

    for (m_lbl, spec) in modes {
        let ts = Instant::now();
        let part = match spec {
            QModeSpec::WorkloadQ { gamma, stratified } => partition_workload_q(
                &sketch,
                &q_responses,
                &q_weights,
                WorkloadQConfig {
                    k_min: q_kmin,
                    max_cells: None,
                    gamma,
                    stratified,
                    ot_refine_iters: 0,
                    seed,
                },
            ),
            QModeSpec::SuffStatQ {
                gamma,
                stratified_suff,
            } => partition_sufficient_stat_q(
                table,
                &q_cols,
                &q_responses,
                &q_weights,
                SufficientStatQConfig {
                    k_min: q_kmin,
                    max_cells: None,
                    gamma,
                    stratified_suff,
                    sketch_dim: 48,
                    ot_refine_iters: 0,
                    seed,
                },
            ),
        };
        let build_sec = ts.elapsed().as_secs_f64();
        let ct = CellTable::build_from_partition(
            table,
            m_lbl,
            q_kmin,
            &part.cells,
            qmode,
            Tier2Config::default(),
        )?;
        let res = evaluate_queries_against_cells(table, &ct, &all_q_eval, Some(&exact_q_all));
        let sums = summarize_by_group(&res);
        let gq = sums.iter().find(|s| s.group == "frequent_Q");
        let gqu = sums.iter().find(|s| s.group == "Q_x_unseen");
        let go = sums.iter().find(|s| s.group == "held_out_other");
        let viols: usize = sums.iter().map(|s| s.tier1_violations).sum();
        assert_eq!(viols, 0, "{label} {m_lbl}: had Tier 1 certificate violations!");

        let info = evaluate_q_alignment_info(
            table,
            &part.cells,
            q_kmin,
            &yq_st,
            d_q,
            &sbar_st,
            d_sbar,
            &block_b_cols,
        );
        assert!(
            info.theorem3_1_lhs_bits + 1e-6 >= info.theorem3_1_rhs_kmin_bits,
            "{label} {m_lbl}: Theorem 3.1 converse violated!"
        );

        out_pareto.push(EmpiricalParetoRow {
            dataset: label.to_string(),
            method: m_lbl.to_string(),
            num_cells: part.cells.len(),
            build_sec,
            q_mean_err: gq.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            q_max_err: gq.map(|s| s.tier1_max_err).unwrap_or(0.0),
            q_x_unseen_mean_err: gqu.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            q_x_unseen_max_err: gqu.map(|s| s.tier1_max_err).unwrap_or(0.0),
            other_mean_err: go.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            other_max_err: go.map(|s| s.tier1_max_err).unwrap_or(0.0),
            cert_violations: viols,
            info,
        });
    }

    Ok(())
}

fn format_markdown_report(rep: &FullTheoryVerificationReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Empirical Verification Report: Theorems 1–3 at 1M-Row Scale\n");

    // Section 1
    let _ = writeln!(md, "## 1. Problem 1: Minimum-Cell-Weight Simplex Tensor Lower Bounds\n");
    let _ = writeln!(md, "### 1A. Uniform $K$-Way Diagonal Tightness ($D_{{1\\dots K}}(d)$)\n");
    let _ = writeln!(md, "| $K$ | $d$ | $w_{{\\min}}$ | Dilution $r = d w_{{\\min}}$ | Constructive TV | Theorem 1.1 Vertex LB | Gap |");
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.uniform_tightness {
        let _ = writeln!(
            md,
            "| {} | {} | {:.3} | {:.1} | {:.6} | {:.6} | {:.2e} |",
            r.k_modes,
            r.d_states,
            r.w_min,
            r.r_dilution,
            r.achieved_tv,
            r.theoretical_tv_lb,
            (r.achieved_tv - r.theoretical_tv_lb).abs()
        );
    }

    let _ = writeln!(md, "\n### 1B. Non-Uniform Sub-Threshold Separation ($d = 20 = \\lfloor 1/w_{{\\min}} \\rfloor$, All Rank Bounds = 0)\n");
    let _ = writeln!(md, "| $K$ | $d$ | $w_{{\\min}}$ | Max Cells $M$ | ATG 2-Way Cut Floor | Theorem 1.1 TV LB | Theorem 1.1 $L_\\infty$ LB |");
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.nonuniform_separation {
        let _ = writeln!(
            md,
            "| {} | {} | {:.3} | {} | {:.6} | {:.6} | {:.6} |",
            r.k_modes,
            r.d_states,
            r.w_min,
            r.max_cells_m,
            r.atg_cut_frob_floor,
            r.simplex_tv_lb,
            r.simplex_linf_lb
        );
    }

    let _ = writeln!(md, "\n### 1C. $K$-Way Parity Exponential Separation ($P_{{\\mathrm{{par}}}}^{{(K)}}$)\n");
    let _ = writeln!(md, "| $K$ | $w_{{\\min}}$ | $M$ | Exact Simplex Rank | Unconstrained CP / Cut Rank | ATG Frob Floor | Thm 1.2 TV LB | Thm 1.1 Codim-1 TV LB | Thm 1.2 Rel Frob LB |");
    let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.parity_separation {
        let _ = writeln!(
            md,
            "| {} | {:.3} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} |",
            r.k_modes,
            r.w_min,
            r.max_cells_m,
            r.exact_simplex_rank,
            r.unconstrained_cp_rank,
            r.atg_unconstrained_frob_floor,
            r.simplex_tv_lb,
            r.cover_codim1_tv_lb,
            r.simplex_rel_frob_lb
        );
    }

    let _ = writeln!(md, "\n### 1D. 1M-Row Empirical Multi-Way Simplex Bounds vs. ATG & Actual Partitions\n");
    let _ = writeln!(md, "| Dataset | $K$-Subset Tuple | $K$ | $k_{{\\min}}$ | $M$ | Simplex TV LB | Actual Doob TV | Simplex $L_\\infty$ LB | Actual Doob $L_\\infty$ | ATG Cut Frob Floor |");
    let _ = writeln!(md, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.empirical_simplex {
        let _ = writeln!(
            md,
            "| {} | `{}` | {} | {} | {} | {:.5} | {:.5} | {:.6} | {:.6} | {:.5} |",
            r.dataset,
            r.tuple_label,
            r.k_modes,
            r.k_min,
            r.max_cells_m,
            r.simplex_tv_lb,
            r.actual_doob_tv,
            r.simplex_linf_lb,
            r.actual_doob_linf,
            r.atg_max_cut_frob_floor
        );
    }

    // Section 2
    let _ = writeln!(md, "\n## 2. Problem 2: Joint Partition + Variable Per-Cell Rank under Fixed Byte Budget\n");
    let _ = writeln!(md, "### 2A. Fixed Byte-Budget Head-to-Head on 1M Rows ($k_{{\\min}} = 500$, 8-bit Quantization)\n");
    let _ = writeln!(md, "| Dataset | Budget (MB) | Method | Size (MB) | Cells | Rank min/mean/max | Time (s) | 2-way Mean | 2-way Max | 3-way Mean | 3-way Max | Univ 2-way Cert | Gap % | Viol |");
    let _ = writeln!(md, "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.joint_budget_comparison {
        let gap_s = match r.duality_gap_rel {
            Some(g) => format!("{:.2}%", g * 100.0),
            None => "-".to_string(),
        };
        let _ = writeln!(
            md,
            "| {} | {:.1} | {} | {:.2} | {} | {}/{:.2}/{} | {:.2} | {:.5} | {:.5} | {:.5} | {:.5} | {:.4} | {} | {} |",
            r.dataset,
            r.budget_mb,
            r.method,
            r.compressed_mb,
            r.num_cells,
            r.min_rank,
            r.mean_rank,
            r.max_rank,
            r.build_sec,
            r.two_way_mean_err,
            r.two_way_max_err,
            r.three_way_mean_err,
            r.three_way_max_err,
            r.univ_2way_cert,
            gap_s,
            r.cert_violations
        );
    }

    let _ = writeln!(md, "\n### 2B. Theorem 2.2a Tier-1 Minimax Tree Pruning ($M = 500, \\tau = 0.5$)\n");
    let _ = writeln!(md, "| Dataset | Frac Cells | Frac Max Col Var | LP Dual LB | Rounded Cells | Rounded Max Col Var | Err Ratio ($\\le 2$) | Cell Ratio ($\\le 2$) | Best Strict Max Var |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.minimax_tree_pruning {
        let _ = writeln!(
            md,
            "| {} | {:.1} | {:.5} | {:.5} | {} | {:.5} | {:.3}x | {:.3}x | {:.5} |",
            r.dataset,
            r.frac_avg_cells,
            r.frac_max_col_var,
            r.certified_lp_dual_lb,
            r.rounded_cells,
            r.rounded_max_col_var,
            r.error_ratio_vs_frac,
            r.budget_ratio_vs_frac,
            r.best_strict_max_col_var
        );
    }

    let _ = writeln!(md, "\n### 2C. Theorem 2.2b Convex Fantope Variable-Rank Minimax ($M = 400$, Strict $B_2 = 1.5$ MB, $\\theta = 0.5$)\n");
    let _ = writeln!(md, "| Dataset | Frac Max Col Var | LP Dual LB | Rounded Max Col Var | Used Rank MB | Err Ratio ($\\le 2$) | Budget Ratio ($\\le 2$) | Mean/Max Rank | 2-way Mean | 2-way Max | Viol |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|");
    for r in &rep.fantope_minimax {
        let _ = writeln!(
            md,
            "| {} | {:.5} | {:.5} | {:.5} | {:.3} | {:.3}x | {:.3}x | {:.2}/{} | {:.5} | {:.5} | {} |",
            r.dataset,
            r.frac_max_col_res_var,
            r.certified_lp_dual_lb,
            r.rounded_max_col_res_var,
            r.rounded_rank_mb,
            r.error_ratio_vs_frac,
            r.budget_ratio_vs_frac,
            r.mean_rank,
            r.max_rank,
            r.two_way_mean_err,
            r.two_way_max_err,
            r.cert_violations
        );
    }

    // Section 3
    let _ = writeln!(md, "\n## 3. Problem 3: Compositional $Q$-Alignment Information-Theoretic Pareto Frontier\n");
    let _ = writeln!(md, "### 3A. Theorem 3.1/3.2 Exact Tightness Sweep (Varying $I(Y_Q; X_{{\\bar{{S}}}})$ at $H(Y_Q|X_{{\\bar{{S}}}})=3$, $H(X_B)=4$, $B(k_{{\\min}})=5$)\n");
    let _ = writeln!(md, "| $I(Y_Q; X_{{\\bar{{S}}}})$ | Method | $\\delta_Q$ (TV) | $H(X_B \\mid G)$ | Thm 3.1 Frontier ($\\delta_Q=0$) | Naive Strat LB | Thm 3.1 LHS $\\ge$ RHS |");
    let _ = writeln!(md, "|---:|---|---:|---:|---:|---:|---|");
    for r in &rep.pareto_tightness_sweep {
        let _ = writeln!(
            md,
            "| {} bits | {} | {:.4} | {:.3} | {:.3} | {:.3} | {:.3} >= {:.3} |",
            r.shared_bits,
            r.method,
            r.delta_q_tv,
            r.h_xb_given_g_bits,
            r.thm3_1_frontier_at_zero_bits,
            r.naive_strat_lb_bits,
            r.thm3_1_lhs_bits,
            r.thm3_1_rhs_kmin_bits
        );
    }

    let _ = writeln!(md, "\n### 3B. 1M-Row Empirical Pareto Trade-Off ($k_{{\\min}} = 500$)\n");
    let _ = writeln!(md, "| Dataset | Method | Cells | Q Mean | QxUnseen Mean | QxUnseen Max | Other Mean | Other Max | $\\delta_Q$ | $H(X_B|G)$ | $I(Y_Q; X_{{\\bar{{S}}}})$ | $H(Y_Q|X_{{\\bar{{S}}}})$ | Thm 3.1 LHS $\\ge$ RHS | Viol |");
    let _ = writeln!(md, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
    for r in &rep.empirical_pareto {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.4} | {:.3} | {:.3} | {:.3} | {:.3} >= {:.3} | {} |",
            r.dataset,
            r.method,
            r.num_cells,
            r.q_mean_err,
            r.q_x_unseen_mean_err,
            r.q_x_unseen_max_err,
            r.other_mean_err,
            r.other_max_err,
            r.info.delta_q_tv,
            r.info.h_xb_given_g_bits,
            r.info.i_yq_sbar_bits,
            r.info.h_yq_given_sbar_bits,
            r.info.theorem3_1_lhs_bits,
            r.info.theorem3_1_rhs_kmin_bits,
            r.cert_violations
        );
    }

    md
}

fn main() -> Result<(), String> {
    let t_total = Instant::now();

    // 1A. Uniform K-way diagonal tightness table.
    let mut uniform_tightness = Vec::new();
    for &(k, d, w) in &[
        (2usize, 100usize, 0.02f64),
        (3, 100, 0.02),
        (4, 100, 0.02),
        (5, 100, 0.02),
        (3, 150, 0.02),
        (3, 160, 0.05),
        (4, 240, 0.05),
    ] {
        let (ach, lb) = verify_uniform_diagonal_tightness(k, d, w);
        uniform_tightness.push(UniformTightnessRow {
            k_modes: k,
            d_states: d,
            w_min: w,
            r_dilution: (d as f64) * w,
            achieved_tv: ach,
            theoretical_tv_lb: lb,
        });
    }

    // 1B. Non-uniform sub-threshold separation (d = 20 = floor(1/w_min) -> all rank bounds = 0!).
    let mut nonuniform_separation = Vec::new();
    let mut counts = vec![170usize; 5];
    counts.extend(vec![10usize; 15]);
    for k in [3usize, 4, 5] {
        let tbl = generate_nonuniform_kway_diagonal_table(k, &counts);
        let sids: Vec<usize> = (0..k).collect();
        let rep = analyze_simplex_multiway_bounds(&tbl, &[sids], &[50], None);
        let b = &rep.tuple_analyses[0].bounds_by_kmin[0];
        nonuniform_separation.push(NonUniformSepRow {
            k_modes: k,
            d_states: 20,
            w_min: 0.05,
            max_cells_m: b.max_cells_m,
            atg_cut_frob_floor: b.atg_max_cut_frob_floor,
            simplex_tv_lb: b.tv_lb_best,
            simplex_linf_lb: b.linf_lb,
        });
    }

    // 1C. Parity exponential separation.
    let parity_separation = vec![
        parity_simplex_bounds(3, 0.5),
        parity_simplex_bounds(4, 0.25),
        parity_simplex_bounds(4, 0.5),
        parity_simplex_bounds(5, 0.125),
        parity_simplex_bounds(5, 0.25),
    ];

    // 3A. Exact tightness sweep varying I(Y_Q; X_{\bar{S}}) in {1, 2, 3, 4} bits.
    let mut pareto_tightness_sweep = Vec::new();
    for sh in [1usize, 2, 3, 4] {
        let qn = 3usize;
        let or = 4usize;
        let copies = 1usize << (4 - sh).min(3); // keep N reasonable (<= 32,768)
        let tbl = generate_pareto_q_block_table_exact(sh, qn, or, 2, copies);
        let n = tbl.num_rows;
        let k_min = n / 32; // exact B(k_min) = 5.0 bits!
        let q_cols: Vec<usize> = (tbl.subsets[0].col_start..tbl.subsets[0].col_end).collect();
        let sh_cols: Vec<usize> = (0..sh).map(|b| tbl.subsets[1].col_start + b).collect();
        let b_cols: Vec<usize> = (0..or).map(|b| tbl.subsets[2].col_start + b).collect();
        let mut sbar_basis = sh_cols;
        sbar_basis.extend_from_slice(&b_cols);
        let (yq_st, d_q) = extract_col_tuple_states(&tbl, &q_cols);
        let (sb_st, d_sb) = extract_col_tuple_states(&tbl, &sbar_basis);
        let q_resp: Vec<Vec<u8>> = q_cols
            .iter()
            .map(|&col| (0..n).map(|r| u8::from(tbl.get_bit(r, col))).collect())
            .collect();
        let q_w = vec![1.0f64; q_cols.len()];
        let sk = compute_weighted_pca_sketch(&tbl, tbl.num_cols, None, 2, 7);

        let p_dt = partition_doob_tree(
            &sk,
            DoobTreeConfig {
                k_min,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        let p_strat = partition_workload_q(
            &sk,
            &q_resp,
            &q_w,
            WorkloadQConfig {
                k_min,
                max_cells: None,
                gamma: 1.0,
                stratified: true,
                ot_refine_iters: 0,
                seed: 7,
            },
        );
        let p_suff = partition_sufficient_stat_q(
            &tbl,
            &q_cols,
            &q_resp,
            &q_w,
            SufficientStatQConfig {
                k_min,
                max_cells: None,
                gamma: 1.0,
                stratified_suff: true,
                sketch_dim: 16,
                ot_refine_iters: 0,
                seed: 7,
            },
        );

        let front = compute_pareto_converse_frontier(
            d_q,
            (sh + qn) as f64,
            sh as f64,
            0.0,
            or as f64,
            b_cols.len(),
            n,
            k_min,
            5,
        );
        for (lbl, cells) in [
            ("general doob-tree", &p_dt.cells),
            ("naive stratified-Q", &p_strat.cells),
            ("sufficient-stat-q", &p_suff.cells),
        ] {
            let info =
                evaluate_q_alignment_info(&tbl, cells, k_min, &yq_st, d_q, &sb_st, d_sb, &b_cols);
            pareto_tightness_sweep.push(ParetoTightnessSweepRow {
                shared_bits: sh,
                q_noise_bits: qn,
                orth_bits: or,
                b_kmin_bits: info.capacity_ceiling_bits,
                method: lbl.to_string(),
                delta_q_tv: info.delta_q_tv,
                h_xb_given_g_bits: info.h_xb_given_g_bits,
                thm3_1_frontier_at_zero_bits: front[0].min_h_xb_given_g_bits,
                naive_strat_lb_bits: front[0].naive_stratified_min_h_xb_bits,
                thm3_1_lhs_bits: info.theorem3_1_lhs_bits,
                thm3_1_rhs_kmin_bits: info.theorem3_1_rhs_kmin_bits,
            });
        }
    }

    // 1M-row empirical datasets!
    let mut empirical_simplex = Vec::new();
    let mut joint_budget_comparison = Vec::new();
    let mut global_spectral_lbs = Vec::new();
    let mut minimax_tree_pruning = Vec::new();
    let mut fantope_minimax = Vec::new();
    let mut empirical_pareto = Vec::new();

    let pums_path = Path::new("/Users/sean/code/rvcs/cellpack/data/acs_pums_1m.cpkbin");
    if pums_path.exists() {
        let pums = BitTable::load(pums_path)?;
        // Subsets: 0=geography, 1=demographics, 2=education_language, 3=employment_occupation, 4=income_poverty
        run_empirical_dataset_experiments(
            "acs_pums_1m",
            &pums,
            &[vec![0, 3, 4], vec![0, 1, 2, 4]],
            42,
            &mut empirical_simplex,
            &mut joint_budget_comparison,
            &mut global_spectral_lbs,
            &mut minimax_tree_pruning,
            &mut fantope_minimax,
            &mut empirical_pareto,
        )?;
    }

    let synth_path = Path::new("/Users/sean/code/rvcs/cellpack/data/synth_1m.cpkbin");
    if synth_path.exists() {
        let synth = BitTable::load(synth_path)?;
        // Subsets: 0=demographics_geo, 1=attitudes_core, 3=purchase_behavior, 4=atg_multiway
        run_empirical_dataset_experiments(
            "synth_1m",
            &synth,
            &[vec![0, 1, 4], vec![0, 1, 3, 4]],
            42,
            &mut empirical_simplex,
            &mut joint_budget_comparison,
            &mut global_spectral_lbs,
            &mut minimax_tree_pruning,
            &mut fantope_minimax,
            &mut empirical_pareto,
        )?;
    }

    let report = FullTheoryVerificationReport {
        uniform_tightness,
        nonuniform_separation,
        parity_separation,
        empirical_simplex,
        joint_budget_comparison,
        global_spectral_lbs,
        minimax_tree_pruning,
        fantope_minimax,
        pareto_tightness_sweep,
        empirical_pareto,
    };

    let out_dir = Path::new("/Users/sean/code/rvcs/cellpack/out");
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir out: {e}"))?;
    let json_path = out_dir.join("theory_verification.json");
    let md_path = out_dir.join("theory_verification.md");
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&report).map_err(|e| format!("json: {e}"))?,
    )
    .map_err(|e| format!("write json: {e}"))?;
    std::fs::write(&md_path, format_markdown_report(&report))
        .map_err(|e| format!("write md: {e}"))?;

    eprintln!(
        "\n[theory_bench] DONE in {:.2}s -> {} & {}",
        t_total.elapsed().as_secs_f64(),
        json_path.display(),
        md_path.display()
    );
    Ok(())
}
