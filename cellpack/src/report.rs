use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::atg::{AtgReport, analyze_table_atg};
use crate::audit::{
    ExceedanceAuditReport, MeanBettingReport, audit_mean_error_ucb, audit_query_exceedance,
};
use crate::bounds::{GlobalCertificate, compute_global_certificate};
use crate::cell::{CellTable, QuantMode, StorageAccounting, Tier2Config};
use crate::dataset::BitTable;
use crate::partition::{
    CapKCenterConfig, DoobTreeConfig, MinimaxConfig, OtAvgConfig, PartitionDiagnostics,
    WorkloadQConfig, partition_cap_kcenter, partition_doob_tree, partition_minimax_mwu,
    partition_ot_avg, partition_workload_q,
};
use crate::query::{
    GroupErrorSummary, build_standard_eval_suite, build_workload_q_experiment,
    evaluate_exact_batch, evaluate_queries_against_cells, extract_workload_atomic_columns,
    summarize_by_group,
};
use crate::sketch::compute_weighted_pca_sketch;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleRunRecord {
    pub label: String,
    pub k_min: usize,
    pub quant_mode: QuantMode,
    pub tier2_rank: usize,
    pub build_seconds: f64,
    pub partition_diag: PartitionDiagnostics,
    pub storage: StorageAccounting,
    pub global_cert: GlobalCertificate,
    pub group_summaries: Vec<GroupErrorSummary>,
    pub exceedance_audit: ExceedanceAuditReport,
    pub mean_ucb_audit: MeanBettingReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadGammaRecord {
    pub label: String,
    pub gamma: f64,
    pub stratified: bool,
    pub build_seconds: f64,
    pub num_cells: usize,
    pub min_cell_size: usize,
    pub q_mean_err: f64,
    pub q_max_err: f64,
    pub q_mean_cert: f64,
    pub q_x_unseen_mean_err: f64,
    pub q_x_unseen_max_err: f64,
    pub other_mean_err: f64,
    pub other_max_err: f64,
    pub total_violations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullSweepReport {
    pub dataset_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub num_subsets: usize,
    pub sketch_dim: usize,
    pub sketch_seconds: f64,
    pub sketch_captured_var_ratio: f64,
    pub atg: AtgReport,
    pub kmin_sweep: Vec<SingleRunRecord>,
    pub allocator_comparison: Vec<SingleRunRecord>,
    pub workload_q_sweep: Vec<WorkloadGammaRecord>,
}

/// Run the full benchmark sweep on any `BitTable` and write both `.json` and `.md` reports.
pub fn run_full_sweep(
    table: &BitTable,
    out_dir: &Path,
    sketch_dim: usize,
    quant_bits: u8,
    seed: u64,
) -> Result<FullSweepReport, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("create out dir {}: {e}", out_dir.display()))?;

    let k_mins = [100usize, 250, 500, 1000, 2500, 5000];
    let quant_mode = QuantMode::DyadicBits(quant_bits);

    eprintln!(
        "[sweep] {} ({} rows x {} cols, {} subsets): computing rank-{} PCA sketch...",
        table.name,
        table.num_rows,
        table.num_cols,
        table.subsets.len(),
        sketch_dim
    );
    let t0 = Instant::now();
    let base_sketch = compute_weighted_pca_sketch(table, sketch_dim, None, 2, seed);
    let sketch_seconds = t0.elapsed().as_secs_f64();
    eprintln!(
        "[sweep] sketch done in {:.2}s (captured {:.1}% of total variance)",
        sketch_seconds,
        base_sketch.captured_variance_ratio * 100.0
    );

    eprintln!("[sweep] running Arithmetic Tensor Geometry cut-rank & Gaussian cut analysis...");
    let atg = analyze_table_atg(table, &k_mins, Some(150_000), seed);

    eprintln!("[sweep] precomputing exact ground-truth query suite...");
    let eval_suite = build_standard_eval_suite(table, seed ^ 0xA5A5);
    let exact_eval = evaluate_exact_batch(table, &eval_suite);

    let eval_run = |label: &str,
                    k_min: usize,
                    part: crate::partition::PartitionResult,
                    t_build: f64,
                    qmode: QuantMode,
                    t2_cfg: Tier2Config|
     -> Result<SingleRunRecord, String> {
        let ct = CellTable::build_from_partition(
            table,
            label,
            k_min,
            &part.cells,
            qmode,
            t2_cfg,
        )?;
        let storage = ct.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes());
        let global_cert = compute_global_certificate(&ct);
        let qres = evaluate_queries_against_cells(table, &ct, &eval_suite, Some(&exact_eval));
        let group_summaries = summarize_by_group(&qres);
        let use_t2 = t2_cfg.max_rank > 0;
        let exceedance_audit = audit_query_exceedance(&qres, use_t2, 0.02, 5, 100, 5, 100)?;
        let mean_ucb_audit = audit_mean_error_ucb(&qres, use_t2, 0.05);
        Ok(SingleRunRecord {
            label: label.to_string(),
            k_min,
            quant_mode: qmode,
            tier2_rank: t2_cfg.max_rank,
            build_seconds: t_build,
            partition_diag: part.diagnostics,
            storage,
            global_cert,
            group_summaries,
            exceedance_audit,
            mean_ucb_audit,
        })
    };

    // 1. Cell-size frontier sweep (k_min = 100..5000) with doob-tree + Tier 1
    let mut kmin_sweep = Vec::new();
    for &km in &k_mins {
        if table.num_rows < km {
            continue;
        }
        eprintln!("[sweep] k_min={km} (doob-tree Tier 1)...");
        let ts = Instant::now();
        let part = partition_doob_tree(
            &base_sketch,
            DoobTreeConfig {
                k_min: km,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        let rec = eval_run(
            &format!("doob-tree(k={km})"),
            km,
            part,
            ts.elapsed().as_secs_f64(),
            quant_mode,
            Tier2Config::default(),
        )?;
        kmin_sweep.push(rec);
    }

    // 2. Allocator head-to-head comparison at k_min = 100 and k_min = 500
    let mut allocator_comparison = Vec::new();
    for &km in &[100usize, 500usize] {
        if table.num_rows < 2 * km {
            continue;
        }
        // a) doob-tree Tier 1
        eprintln!("[sweep] allocator compare k={km}: doob-tree (Tier 1)...");
        let ts = Instant::now();
        let p_dt = partition_doob_tree(
            &base_sketch,
            DoobTreeConfig {
                k_min: km,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        let dt_time = ts.elapsed().as_secs_f64();
        let target_m = p_dt.cells.len();
        allocator_comparison.push(eval_run(
            &format!("doob-tree-t1(k={km})"),
            km,
            p_dt.clone(),
            dt_time,
            quant_mode,
            Tier2Config::default(),
        )?);

        // b) ot-avg Tier 1 (exact Laguerre OT with certified LP duality gap)
        eprintln!("[sweep] allocator compare k={km}: ot-avg (Tier 1)...");
        let ts = Instant::now();
        let p_ot = partition_ot_avg(
            &base_sketch,
            OtAvgConfig {
                k_min: km,
                max_cells: Some(target_m),
                lloyd_iters: 4,
                dual_iters: 14,
                seed,
            },
        );
        let ot_time = ts.elapsed().as_secs_f64();
        allocator_comparison.push(eval_run(
            &format!("ot-avg-t1(k={km})"),
            km,
            p_ot.clone(),
            ot_time,
            quant_mode,
            Tier2Config::default(),
        )?);

        // c) ot-avg + Tier 2 adaptive rank-4 low-rank covariance
        eprintln!("[sweep] allocator compare k={km}: ot-avg (Tier 2 rank=4)...");
        let ts = Instant::now();
        let t2_rec = eval_run(
            &format!("ot-avg-t2-r4(k={km})"),
            km,
            p_ot,
            ot_time + ts.elapsed().as_secs_f64(),
            quant_mode,
            Tier2Config {
                max_rank: 4,
                spectral_trigger: 0.0,
            },
        )?;
        allocator_comparison.push(t2_rec);

        // d) minimax-mwu (worst-column / worst-query minimax)
        eprintln!("[sweep] allocator compare k={km}: minimax-mwu...");
        let ts = Instant::now();
        let p_mwu = partition_minimax_mwu(
            table,
            MinimaxConfig {
                k_min: km,
                max_cells: Some(target_m),
                mwu_rounds: 4,
                eta: 1.5,
                sketch_dim: sketch_dim.min(32),
                ot_refine_iters: 0,
                seed,
            },
        );
        allocator_comparison.push(eval_run(
            &format!("minimax-mwu-t1(k={km})"),
            km,
            p_mwu,
            ts.elapsed().as_secs_f64(),
            quant_mode,
            Tier2Config::default(),
        )?);

        // e) cap-kcenter (worst-cell radius minimization, p=4 Laguerre OT)
        eprintln!("[sweep] allocator compare k={km}: cap-kcenter...");
        let ts = Instant::now();
        let p_kc = partition_cap_kcenter(
            &base_sketch,
            CapKCenterConfig {
                k_min: km,
                max_cells: Some(target_m),
                power_p: 4.0,
                outer_iters: 3,
                dual_iters: 12,
                seed,
            },
        );
        allocator_comparison.push(eval_run(
            &format!("cap-kcenter-t1(k={km})"),
            km,
            p_kc,
            ts.elapsed().as_secs_f64(),
            quant_mode,
            Tier2Config::default(),
        )?);
    }

    // 3. Frequent workload Q prioritization Pareto sweep (at k_min = 500 to make trade-off stark and fast)
    let q_kmin = 500usize.min(table.num_rows / 4).max(100);
    eprintln!("[sweep] running frequent workload Q Pareto sweep at k_min={q_kmin}...");
    let (q_freq, q_x_unseen, q_other) = build_workload_q_experiment(table, 60, 240, seed ^ 0xBEEF);
    let (q_responses, q_weights) = extract_workload_atomic_columns(table, &q_freq);

    let mut all_q_eval = Vec::new();
    all_q_eval.extend(q_freq.clone());
    all_q_eval.extend(q_x_unseen.clone());
    all_q_eval.extend(q_other.clone());
    let exact_q_all = evaluate_exact_batch(table, &all_q_eval);

    let mut workload_q_sweep = Vec::new();
    let modes: Vec<(&str, f64, bool)> = vec![
        ("gamma=0.00 (general)", 0.00, false),
        ("gamma=0.25", 0.25, false),
        ("gamma=0.50", 0.50, false),
        ("gamma=0.80", 0.80, false),
        ("gamma=0.95", 0.95, false),
        ("gamma=0.99", 0.99, false),
        ("stratified-Q", 1.00, true),
    ];

    for (lbl, gamma, stratified) in modes {
        eprintln!("[sweep] workload-q mode: {lbl}...");
        let ts = Instant::now();
        let part = partition_workload_q(
            &base_sketch,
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
        );
        let build_s = ts.elapsed().as_secs_f64();
        let ct = CellTable::build_from_partition(
            table,
            lbl,
            q_kmin,
            &part.cells,
            quant_mode,
            Tier2Config::default(),
        )?;
        let res = evaluate_queries_against_cells(table, &ct, &all_q_eval, Some(&exact_q_all));
        let sums = summarize_by_group(&res);
        let get_g = |name: &str| sums.iter().find(|s| s.group == name);
        let gq = get_g("frequent_Q");
        let gqu = get_g("Q_x_unseen");
        let go = get_g("held_out_other");
        let viols: usize = sums.iter().map(|s| s.tier1_violations).sum();

        workload_q_sweep.push(WorkloadGammaRecord {
            label: lbl.to_string(),
            gamma,
            stratified,
            build_seconds: build_s,
            num_cells: part.cells.len(),
            min_cell_size: part.diagnostics.min_cell_size,
            q_mean_err: gq.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            q_max_err: gq.map(|s| s.tier1_max_err).unwrap_or(0.0),
            q_mean_cert: gq.map(|s| s.tier1_mean_cert).unwrap_or(0.0),
            q_x_unseen_mean_err: gqu.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            q_x_unseen_max_err: gqu.map(|s| s.tier1_max_err).unwrap_or(0.0),
            other_mean_err: go.map(|s| s.tier1_mean_err).unwrap_or(0.0),
            other_max_err: go.map(|s| s.tier1_max_err).unwrap_or(0.0),
            total_violations: viols,
        });
    }

    let report = FullSweepReport {
        dataset_name: table.name.clone(),
        num_rows: table.num_rows,
        num_cols: table.num_cols,
        num_subsets: table.subsets.len(),
        sketch_dim: base_sketch.dim,
        sketch_seconds,
        sketch_captured_var_ratio: base_sketch.captured_variance_ratio,
        atg,
        kmin_sweep,
        allocator_comparison,
        workload_q_sweep,
    };

    let json_path = out_dir.join(format!("{}_sweep.json", table.name));
    let md_path = out_dir.join(format!("{}_sweep.md", table.name));
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&report).map_err(|e| format!("json: {e}"))?,
    )
    .map_err(|e| format!("write {}: {e}", json_path.display()))?;
    std::fs::write(&md_path, format_sweep_markdown(&report))
        .map_err(|e| format!("write {}: {e}", md_path.display()))?;

    eprintln!(
        "[sweep] wrote {} and {}",
        json_path.display(),
        md_path.display()
    );
    Ok(report)
}

pub fn format_sweep_markdown(rep: &FullSweepReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Benchmark Report: {}\n", rep.dataset_name);
    let _ = writeln!(
        s,
        "- Rows: **{}**, Columns: **{}**, Subsets: **{}**",
        rep.num_rows, rep.num_cols, rep.num_subsets
    );
    let _ = writeln!(
        s,
        "- Sketch: rank {} in {:.2}s ({:.1}% of total variance captured)\n",
        rep.sketch_dim,
        rep.sketch_seconds,
        rep.sketch_captured_var_ratio * 100.0
    );

    let _ = writeln!(s, "## 1. Cell-Size Frontier (`k_min` Sweep)\n");
    let _ = writeln!(
        s,
        "| k_min | Cells (M) | Min/Med/Max Size | Compressed MB | Ratio vs Bitpacked | Ratio vs Byte | Time (s) | Explained Var | 2-way Mean Err | 2-way Max Err | 2-way Mean Cert | Univ 2-way Bound | 3-way Mean Err | 3-way Max Err | Viol |"
    );
    let _ = writeln!(
        s,
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for r in &rep.kmin_sweep {
        let g2 = r.group_summaries.iter().find(|g| g.group == "2-way");
        let g3 = r.group_summaries.iter().find(|g| g.group == "3-way");
        let viols: usize = r.group_summaries.iter().map(|g| g.tier1_violations).sum();
        let _ = writeln!(
            s,
            "| {} | {} | {}/{}/{} | {:.2} | {:.1}x | {:.1}x | {:.2} | {:.1}% | {:.5} | {:.5} | {:.5} | {:.4} | {:.5} | {:.5} | {} |",
            r.k_min,
            r.storage.num_cells,
            r.storage.min_cell_size,
            r.storage.median_cell_size,
            r.storage.max_cell_size,
            r.storage.total_compressed_bytes as f64 / (1024.0 * 1024.0),
            r.storage.ratio_vs_bitpacked,
            r.storage.ratio_vs_byte_table,
            r.build_seconds,
            r.global_cert.explained_variance_fraction * 100.0,
            g2.map(|g| g.tier1_mean_err).unwrap_or(0.0),
            g2.map(|g| g.tier1_max_err).unwrap_or(0.0),
            g2.map(|g| g.tier1_mean_cert).unwrap_or(0.0),
            r.global_cert.tier1_universal_2way_bound,
            g3.map(|g| g.tier1_mean_err).unwrap_or(0.0),
            g3.map(|g| g.tier1_max_err).unwrap_or(0.0),
            viols
        );
    }

    let _ = writeln!(s, "\n## 2. Allocator Comparison (Average vs. Worst-Case vs. Tier 2)\n");
    let _ = writeln!(
        s,
        "| Method | k_min | Cells | Size MB | Time (s) | Sketch SSE | LP Gap | Max Radius | Max Col Var | Univ 2-way Bound | 2-way Mean Err | 2-way Max Err | 2-way Cert | rvcs Audit (eps=0.02, rho=5%) | Mean UCB (95%) |"
    );
    let _ = writeln!(
        s,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"
    );
    for r in &rep.allocator_comparison {
        let g2 = r.group_summaries.iter().find(|g| g.group == "2-way");
        let use_t2 = r.tier2_rank > 0;
        let mean_2 = if use_t2 {
            g2.and_then(|g| g.tier2_mean_err).unwrap_or(0.0)
        } else {
            g2.map(|g| g.tier1_mean_err).unwrap_or(0.0)
        };
        let max_2 = if use_t2 {
            g2.and_then(|g| g.tier2_max_err).unwrap_or(0.0)
        } else {
            g2.map(|g| g.tier1_max_err).unwrap_or(0.0)
        };
        let cert_2 = if use_t2 {
            g2.and_then(|g| g.tier2_mean_cert).unwrap_or(0.0)
        } else {
            g2.map(|g| g.tier1_mean_cert).unwrap_or(0.0)
        };
        let univ_2 = if use_t2 {
            r.global_cert
                .tier2_universal_2way_bound
                .unwrap_or(r.global_cert.tier1_universal_2way_bound)
        } else {
            r.global_cert.tier1_universal_2way_bound
        };
        let gap_str = match r.partition_diag.duality_gap_rel {
            Some(g) => format!("{:.2}%", g * 100.0),
            None => "-".to_string(),
        };
        let audit_short = if let Some(t) = r.exceedance_audit.accepted_at {
            format!("ACCEPT@{t} ({} viol)", r.exceedance_audit.violations)
        } else if let Some(t) = r.exceedance_audit.rejected_at {
            format!("REJECT@{t} ({} viol)", r.exceedance_audit.violations)
        } else {
            format!("INCONC ({} viol)", r.exceedance_audit.violations)
        };
        let _ = writeln!(
            s,
            "| {} | {} | {} | {:.2} | {:.2} | {:.0} | {} | {:.3} | {:.4} | {:.4} | {:.5} | {:.5} | {:.5} | {} | {:.5} |",
            r.label,
            r.k_min,
            r.storage.num_cells,
            r.storage.total_compressed_bytes as f64 / (1024.0 * 1024.0),
            r.build_seconds,
            r.partition_diag.sketch_primal_sse,
            gap_str,
            r.partition_diag.max_cell_radius,
            r.global_cert.max_col_residual_var,
            univ_2,
            mean_2,
            max_2,
            cert_2,
            audit_short,
            r.mean_ucb_audit.anytime_valid_mean_ucb
        );
    }

    let _ = writeln!(s, "\n## 3. Frequent Workload Q Prioritization (Pareto Trade-Off)\n");
    let _ = writeln!(
        s,
        "| Mode | Cells | Min Size | Time (s) | Q Mean Err | Q Max Err | Q Mean Cert | Q x Unseen Mean Err | Q x Unseen Max Err | Other Mean Err | Other Max Err | Viol |"
    );
    let _ = writeln!(
        s,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for w in &rep.workload_q_sweep {
        let _ = writeln!(
            s,
            "| {} | {} | {} | {:.2} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {} |",
            w.label,
            w.num_cells,
            w.min_cell_size,
            w.build_seconds,
            w.q_mean_err,
            w.q_max_err,
            w.q_mean_cert,
            w.q_x_unseen_mean_err,
            w.q_x_unseen_max_err,
            w.other_mean_err,
            w.other_max_err,
            w.total_violations
        );
    }

    let _ = writeln!(s, "\n## 4. Arithmetic Tensor Geometry Cut-Rank & Wire Diagnostics\n");
    let _ = writeln!(
        s,
        "- Gaussian cut integral `H_exact(T; x)`: **{:.3} bits**, `H_eps05(T; x)`: **{:.3} bits**, `H_eps10(T; x)`: **{:.3} bits**",
        rep.atg.gaussian_cut_integral_exact_rank,
        rep.atg.gaussian_cut_integral_eps05,
        rep.atg.gaussian_cut_integral_eps10
    );
    let _ = writeln!(
        s,
        "- Bottleneck cut (eps=0.05 eff-rank {} / exact rank {}): `{}` | `{}`\n",
        rep.atg.max_cut_eff_rank_eps05,
        rep.atg.max_cut_exact_rank,
        rep.atg.bottleneck_cut_a.join(", "),
        rep.atg.bottleneck_cut_b.join(", ")
    );
    let _ = writeln!(
        s,
        "| Subset A | Subset B | Coupling Frob | Eff-Rank (eps=0.05) | Embedded Dist |"
    );
    let _ = writeln!(s, "|---|---|---:|---:|---:|");
    for rec in rep.atg.top_wire_recommendations.iter().take(10) {
        let _ = writeln!(
            s,
            "| {} | {} | {:.4} | {} | {:.3} |",
            rec.subset_a, rec.subset_b, rec.coupling_frob, rec.eff_rank_eps05, rec.geometric_distance
        );
    }

    s
}
