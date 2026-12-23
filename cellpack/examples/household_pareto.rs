use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use cellpack::bounds::{
    compute_global_certificate, tier1_conjunction_interval, tier1_target_conjunction_interval,
};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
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
) -> (f64, f64, f64, f64, usize) {
    let mut abs_sum = 0.0f64;
    let mut abs_max = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let mut cert_sum = 0.0f64;
    let mut viol = 0usize;
    let tol = 1e-6 * n;

    for (i, q) in queries.iter().enumerate() {
        let iv = tier1_conjunction_interval(ct, &q.predicates);
        let truth = exact[i] * n;
        let est = iv.estimate * n;
        let lo = iv.lower_bound * n;
        let hi = iv.upper_bound * n;
        let err = (est - truth).abs();
        abs_sum += err;
        if err > abs_max {
            abs_max = err;
        }
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
        cert_sum += iv.max_abs_bound * n;
        if truth + tol < lo || truth > hi + tol {
            viol += 1;
        }
    }
    let m = queries.len().max(1) as f64;
    (
        abs_sum / m,
        abs_max,
        rel_sum / (rel_cnt.max(1) as f64),
        cert_sum / m,
        viol,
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
    let get = |name: &str| -> usize {
        *col_map
            .get(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
    };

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

    // 1. Frequent Workload Q (80 queries over household/utility/auto/marital/state axes)
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let core_q_cols = [veh2, elep200, mar1, hht1, ten1, hfl3, hincp100k];
    let top_states = [st_ca, st_tx, st_fl, st_ny];
    let mut q_freq: Vec<QuerySpec> = vec![
        QuerySpec {
            id: 0,
            name: "core_3way".to_string(),
            group: "Q".to_string(),
            predicates: vec![(veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "ca_4way".to_string(),
            group: "Q".to_string(),
            predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "tx_4way".to_string(),
            group: "Q".to_string(),
            predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "fl_4way".to_string(),
            group: "Q".to_string(),
            predicates: vec![(st_fl, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
    ];
    for idx in 4..80 {
        let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
        let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
        while b == a {
            b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
        }
        let preds = if idx % 2 == 0 {
            let st = top_states[rng.gen_range(0..top_states.len())];
            vec![(st, false), (a, false), (b, false)]
        } else {
            let mut c = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while c == a || c == b {
                c = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            }
            vec![(a, false), (b, false), (c, false)]
        };
        q_freq.push(QuerySpec {
            id: idx,
            name: format!("q_{idx}"),
            group: "Q".to_string(),
            predicates: preds,
            target_idx: None,
            weight: 1.0,
        });
    }

    // 2. Completely disjoint unseen columns (subsets 2=education/language, 3=employment/occupation,
    //    5=commuting, 6=health/disability/ancestry) for BOTH Q x P_new AND held-out Q_other!
    let unseen_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| {
            matches!(c.subset_id, 2 | 3 | 5 | 6)
                && (0.04..=0.90).contains(&means[c.id])
        })
        .map(|c| c.id)
        .collect();

    // Compositional Q x P_new (60 queries: core 3-way VEH_2 ^ ELEP_ge_200 ^ MAR_1 intersected with unseen cols)
    let mut q_x_unseen = Vec::with_capacity(60);
    for i in 0..60 {
        let p_new = unseen_cols[rng.gen_range(0..unseen_cols.len())];
        q_x_unseen.push(QuerySpec {
            id: i,
            name: format!("qxu_{i}"),
            group: "Q_x_unseen".to_string(),
            predicates: vec![(veh2, false), (elep200, false), (mar1, false), (p_new, false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    // Completely unrelated held-out Q_other (250 2-way & 3-way queries strictly over unseen subsets 2,3,5,6)
    let mut q_other = Vec::with_capacity(250);
    for i in 0..250 {
        let k = if i % 2 == 0 { 2 } else { 3 };
        let mut cols = Vec::with_capacity(k);
        while cols.len() < k {
            let c = unseen_cols[rng.gen_range(0..unseen_cols.len())];
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        q_other.push(QuerySpec {
            id: i,
            name: format!("other_{i}"),
            group: "other".to_string(),
            predicates: cols.into_iter().map(|c| (c, false)).collect(),
            target_idx: None,
            weight: 1.0,
        });
    }

    let q_sum_elep = QuerySpec {
        id: 0,
        name: "SUM(ELEP)".to_string(),
        group: "sum_elep".to_string(),
        predicates: vec![(veh2, false), (elep200, false), (mar1, false)],
        target_idx: Some(2),
        weight: 1.0,
    };

    let exact_q = evaluate_exact_batch(&table, &q_freq);
    let exact_qxu = evaluate_exact_batch(&table, &q_x_unseen);
    let exact_other = evaluate_exact_batch(&table, &q_other);
    let exact_sum_elep = evaluate_exact_batch(&table, &[q_sum_elep.clone()])[0] * n * 600.0;

    // Prepare base sketch and Q-priority column bitvecs.
    eprintln!("[pareto] computing rank-48 PCA sketch on {} households...", table.num_rows);
    let sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);

    // Full Q priority axes (7 core household/utility/marital flags + all states)
    let mut full_q_cols: Vec<(usize, f64)> = vec![
        (veh2, 4.0),
        (elep200, 4.0),
        (mar1, 4.0),
        (hht1, 2.5),
        (ten1, 2.0),
        (hfl3, 2.0),
        (hincp100k, 2.0),
    ];
    for &st in &state_cols {
        full_q_cols.push((st, 1.5));
    }
    let (full_resp, full_w) = extract_cols(&table, &full_q_cols);

    // Core-3 priority axes only (just 3 bits = 8 top-level strata, leaving ~99% of capacity for general attributes!)
    let core3_cols: Vec<(usize, f64)> = vec![(veh2, 1.0), (elep200, 1.0), (mar1, 1.0)];
    let (core3_resp, core3_w) = extract_cols(&table, &core3_cols);

    let qmode = QuantMode::DyadicBits(8);
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Q-Alignment Pareto Frontier: 2023 ACS PUMS Joined Households (`1.34M × 1,351`)\n"
    );
    let _ = writeln!(
        md,
        "- **Frequent workload $Q$**: 80 queries over `VEH_2`, `ELEP_ge_200`, `MAR_1`, `HHT_1`, `TEN_1`, `HFL_3`, `HINCP_ge_100000`, and `STATE_*` (plus `SUM(ELEP)` on `VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, true `$44.19M/mo`)."
    );
    let _ = writeln!(
        md,
        "- **Compositional $Q \\wedge P_{{\\text{{new}}}}$**: 60 4-way queries intersecting `VEH_2 ∧ ELEP_ge_200 ∧ MAR_1` with unseen columns from `education_language`, `employment_occupation`, `commuting_migration`, and `health_insurance_disability`."
    );
    let _ = writeln!(
        md,
        "- **Disjoint held-out $Q_{{\\text{{other}}}}$**: 250 2-way and 3-way queries strictly within those unseen subsets (zero column overlap with $Q$).\n"
    );

    for k_min in [100usize, 500usize] {
        let _ = writeln!(md, "## Pareto Frontier at `k_min = {k_min}`\n");
        let _ = writeln!(
            md,
            "| Operating Point | Cells | Size (MB) | Build (s) | Explained Var (All 1,351 cols) | Core 3-way Err (HHs) | `SUM(ELEP)` Rel Err | $Q$ Mean Err (HHs / Rel%) | $Q$ Mean Cert (HHs) | $Q \\wedge P_{{\\text{{new}}}}$ Mean Err (HHs / Rel%) | Held-Out $Q_{{\\text{{other}}}}$ Mean Err (HHs / Rel%) | $Q_{{\\text{{other}}}}$ Max Err (HHs) | Viol |"
        );
        let _ = writeln!(
            md,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );

        let points: Vec<(&str, f64, bool, bool)> = vec![
            ("`gamma=0.00` (pure general)", 0.00, false, false),
            ("`gamma=0.10` (Mahalanobis)", 0.10, false, false),
            ("`gamma=0.25` (Mahalanobis)", 0.25, false, false),
            ("`gamma=0.50` (Mahalanobis)", 0.50, false, false),
            ("`gamma=0.75` (Mahalanobis)", 0.75, false, false),
            ("`gamma=0.90` (Mahalanobis)", 0.90, false, false),
            ("`gamma=0.99` (Mahalanobis)", 0.99, false, false),
            ("**`stratified-core3` (3-bit knee)**", 1.00, true, true),
            ("**`stratified-full-Q` (all Q+State)**", 1.00, true, false),
        ];

        for (label, gamma, stratified, use_core3) in points {
            eprintln!("[pareto] k_min={k_min} {label}...");
            let t0 = Instant::now();
            let (resp, w) = if use_core3 {
                (&core3_resp, &core3_w)
            } else {
                (&full_resp, &full_w)
            };
            let part = partition_workload_q(
                &sketch,
                resp,
                w,
                WorkloadQConfig {
                    k_min,
                    max_cells: None,
                    gamma,
                    stratified,
                    ot_refine_iters: 0,
                    seed: 42,
                },
            );
            let build_s = t0.elapsed().as_secs_f64();
            let ct = CellTable::build_from_partition(
                &table,
                label,
                k_min,
                &part.cells,
                qmode,
                Tier2Config::default(),
            )?;
            let size_mb = ct
                .storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes())
                .total_compressed_bytes as f64
                / (1024.0 * 1024.0);
            let gcert = compute_global_certificate(&ct);

            let (q_mean, _q_max, q_rel, q_cert, v1) = eval_group(&ct, &q_freq, &exact_q, n);
            let (qu_mean, _qu_max, qu_rel, _qu_cert, v2) =
                eval_group(&ct, &q_x_unseen, &exact_qxu, n);
            let (o_mean, o_max, o_rel, _o_cert, v3) = eval_group(&ct, &q_other, &exact_other, n);

            let core_iv = tier1_conjunction_interval(&ct, &q_freq[0].predicates);
            let core_err = (core_iv.estimate * n - exact_q[0] * n).abs();

            let sum_iv = tier1_target_conjunction_interval(&ct, 2, &q_sum_elep.predicates);
            let sum_est = sum_iv.estimate * n * 600.0;
            let sum_rel = 100.0 * (sum_est - exact_sum_elep).abs() / exact_sum_elep;
            let sum_viol = usize::from(
                exact_sum_elep + 1e-3 < sum_iv.lower_bound * n * 600.0
                    || exact_sum_elep > sum_iv.upper_bound * n * 600.0 + 1e-3,
            );

            let _ = writeln!(
                md,
                "| {} | {} | {:.2} | {:.2} | {:.1}% | {:.0} | {:.2}% | {:.1} ({:.2}%) | {:.0} | {:.1} ({:.2}%) | {:.1} ({:.2}%) | {:.0} | {} |",
                label,
                ct.cells.len(),
                size_mb,
                build_s,
                gcert.explained_variance_fraction * 100.0,
                core_err,
                sum_rel,
                q_mean,
                q_rel,
                q_cert,
                qu_mean,
                qu_rel,
                o_mean,
                o_rel,
                o_max,
                v1 + v2 + v3 + sum_viol
            );
        }
        let _ = writeln!(md, "");
    }

    let out_path = Path::new("/Users/sean/code/rvcs/cellpack/out/household_pareto.md");
    std::fs::write(out_path, &md).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!("{md}");
    Ok(())
}
