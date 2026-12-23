use std::collections::HashSet;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bounds::{
    tier1_conjunction_interval, tier1_target_conjunction_interval, tier2_pair_interval,
};
use crate::cell::CellTable;
use crate::dataset::BitTable;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuerySpec {
    pub id: usize,
    pub name: String,
    pub group: String,
    /// `(col_idx, negated)` predicates in the conjunction.
    pub predicates: Vec<(usize, bool)>,
    /// If `Some(t)`, evaluates normalized `E[target_t * prod P_j]`; otherwise `E[prod P_j]`.
    pub target_idx: Option<usize>,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryEvalResult {
    pub query_id: usize,
    pub name: String,
    pub group: String,
    pub exact_val: f64,
    pub tier1_est: f64,
    pub tier1_abs_err: f64,
    pub tier1_cert_bound: f64,
    pub tier1_interval_sound: bool,
    pub tier2_est: Option<f64>,
    pub tier2_abs_err: Option<f64>,
    pub tier2_cert_bound: Option<f64>,
    pub tier2_interval_sound: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupErrorSummary {
    pub group: String,
    pub count: usize,
    pub tier1_mean_err: f64,
    pub tier1_p95_err: f64,
    pub tier1_max_err: f64,
    pub tier1_mean_cert: f64,
    pub tier1_max_cert: f64,
    pub tier1_violations: usize,
    pub tier2_mean_err: Option<f64>,
    pub tier2_max_err: Option<f64>,
    pub tier2_mean_cert: Option<f64>,
    pub tier2_violations: usize,
}

/// Evaluate exact ground-truth normalized query values on `BitTable` in parallel.
pub fn evaluate_exact_batch(table: &BitTable, queries: &[QuerySpec]) -> Vec<f64> {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let inv_n = 1.0 / (n.max(1) as f64);

    // Precompile each query into fast (word_idx, mask, expect_bit) tuples.
    let compiled: Vec<(Vec<(usize, u64, bool)>, Option<usize>)> = queries
        .iter()
        .map(|q| {
            let preds = q
                .predicates
                .iter()
                .map(|&(col, neg)| (col >> 6, 1u64 << (col & 63), !neg))
                .collect();
            (preds, q.target_idx)
        })
        .collect();

    let chunk_rows = 8192usize;
    let num_chunks = n.div_ceil(chunk_rows);
    let q_len = queries.len();

    let totals = (0..num_chunks)
        .into_par_iter()
        .map(|cidx| {
            let s = cidx * chunk_rows;
            let e = ((cidx + 1) * chunk_rows).min(n);
            let mut local = vec![0.0f64; q_len];
            for r in s..e {
                let row_w = &table.words[r * wpr..(r + 1) * wpr];
                for (qi, (preds, t_idx)) in compiled.iter().enumerate() {
                    let mut ok = true;
                    for &(wi, mask, want_one) in preds {
                        let is_one = (row_w[wi] & mask) != 0;
                        if is_one != want_one {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        match t_idx {
                            Some(t) => local[qi] += table.targets[*t][r] as f64,
                            None => local[qi] += 1.0,
                        }
                    }
                }
            }
            local
        })
        .reduce(
            || vec![0.0f64; q_len],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        );

    totals.into_iter().map(|s| s * inv_n).collect()
}

/// Extract the atomic constituent columns referenced by workload `Q`, returning
/// `(col_bit_vectors, col_weights)` where each column `c in union_{q in Q} cols(q)` receives
/// weight proportional to the total importance of queries in `Q` referencing `c`.
/// Weighting/stratifying on atomic constituent columns (rather than compound conjunction indicators)
/// avoids inducing negative intra-cell covariance inside `q = 0` cells under Tier 1 product-of-marginals.
pub fn extract_workload_atomic_columns(
    table: &BitTable,
    queries: &[QuerySpec],
) -> (Vec<Vec<u8>>, Vec<f64>) {
    let mut col_weights_map: std::collections::BTreeMap<usize, f64> =
        std::collections::BTreeMap::new();
    for q in queries {
        for &(col, _) in &q.predicates {
            *col_weights_map.entry(col).or_insert(0.0) += q.weight;
        }
    }
    let cols_and_w: Vec<(usize, f64)> = col_weights_map.into_iter().collect();
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let bit_vecs: Vec<Vec<u8>> = cols_and_w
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
    let weights: Vec<f64> = cols_and_w.into_iter().map(|(_, w)| w).collect();
    (bit_vecs, weights)
}

/// Evaluate binary 0/1 response vectors `resp[q][row]` for a frequent workload `Q`.
pub fn evaluate_query_responses(table: &BitTable, queries: &[QuerySpec]) -> Vec<Vec<u8>> {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    queries
        .par_iter()
        .map(|q| {
            let preds: Vec<(usize, u64, bool)> = q
                .predicates
                .iter()
                .map(|&(col, neg)| (col >> 6, 1u64 << (col & 63), !neg))
                .collect();
            let mut out = vec![0u8; n];
            for r in 0..n {
                let row_w = &table.words[r * wpr..(r + 1) * wpr];
                let mut ok = true;
                for &(wi, mask, want_one) in &preds {
                    if ((row_w[wi] & mask) != 0) != want_one {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    out[r] = 1;
                }
            }
            out
        })
        .collect()
}

/// Evaluate exact vs. compressed Tier 1 / Tier 2 estimates and verify interval soundness.
pub fn evaluate_queries_against_cells(
    table: &BitTable,
    cells: &CellTable,
    queries: &[QuerySpec],
    exact_cache: Option<&[f64]>,
) -> Vec<QueryEvalResult> {
    let exact_owned;
    let exact = match exact_cache {
        Some(slice) => slice,
        None => {
            exact_owned = evaluate_exact_batch(table, queries);
            &exact_owned
        }
    };
    let has_tier2 = cells.cells.iter().any(|c| c.tier2.is_some());
    let tol = 1e-9f64;

    queries
        .par_iter()
        .enumerate()
        .map(|(i, q)| {
            let truth = exact[i];
            let t1 = match q.target_idx {
                Some(t) => tier1_target_conjunction_interval(cells, t, &q.predicates),
                None => tier1_conjunction_interval(cells, &q.predicates),
            };
            let t1_err = (t1.estimate - truth).abs();
            let t1_sound = truth + tol >= t1.lower_bound && truth <= t1.upper_bound + tol;

            let (t2_est, t2_err, t2_cert, t2_sound) =
                if has_tier2 && q.target_idx.is_none() && q.predicates.len() == 2 {
                    let t2 = tier2_pair_interval(cells, q.predicates[0], q.predicates[1]);
                    let err = (t2.estimate - truth).abs();
                    let ok = truth + tol >= t2.lower_bound && truth <= t2.upper_bound + tol;
                    (Some(t2.estimate), Some(err), Some(t2.max_abs_bound), Some(ok))
                } else {
                    (None, None, None, None)
                };

            QueryEvalResult {
                query_id: q.id,
                name: q.name.clone(),
                group: q.group.clone(),
                exact_val: truth,
                tier1_est: t1.estimate,
                tier1_abs_err: t1_err,
                tier1_cert_bound: t1.max_abs_bound,
                tier1_interval_sound: t1_sound,
                tier2_est: t2_est,
                tier2_abs_err: t2_err,
                tier2_cert_bound: t2_cert,
                tier2_interval_sound: t2_sound,
            }
        })
        .collect()
}

pub fn summarize_by_group(results: &[QueryEvalResult]) -> Vec<GroupErrorSummary> {
    let mut group_order: Vec<String> = Vec::new();
    for r in results {
        if !group_order.contains(&r.group) {
            group_order.push(r.group.clone());
        }
    }

    let mut out = Vec::with_capacity(group_order.len());
    for g in group_order {
        let items: Vec<&QueryEvalResult> = results.iter().filter(|r| r.group == g).collect();
        let cnt = items.len();
        let mut errs: Vec<f64> = items.iter().map(|r| r.tier1_abs_err).collect();
        errs.sort_by(|a, b| a.total_cmp(b));
        let mean_err = errs.iter().sum::<f64>() / (cnt.max(1) as f64);
        let p95_err = errs[((cnt as f64 * 0.95) as usize).min(cnt.saturating_sub(1))];
        let max_err = errs.last().copied().unwrap_or(0.0);
        let mean_cert = items.iter().map(|r| r.tier1_cert_bound).sum::<f64>() / (cnt.max(1) as f64);
        let max_cert = items
            .iter()
            .map(|r| r.tier1_cert_bound)
            .fold(0.0f64, f64::max);
        let t1_viol = items.iter().filter(|r| !r.tier1_interval_sound).count();

        let t2_items: Vec<&QueryEvalResult> =
            items.iter().copied().filter(|r| r.tier2_abs_err.is_some()).collect();
        let (t2_mean, t2_max, t2_mean_cert, t2_viol) = if t2_items.is_empty() {
            (None, None, None, 0)
        } else {
            let m = t2_items.iter().map(|r| r.tier2_abs_err.unwrap()).sum::<f64>()
                / (t2_items.len() as f64);
            let mx = t2_items
                .iter()
                .map(|r| r.tier2_abs_err.unwrap())
                .fold(0.0f64, f64::max);
            let mc = t2_items
                .iter()
                .map(|r| r.tier2_cert_bound.unwrap())
                .sum::<f64>()
                / (t2_items.len() as f64);
            let v = t2_items
                .iter()
                .filter(|r| !r.tier2_interval_sound.unwrap_or(true))
                .count();
            (Some(m), Some(mx), Some(mc), v)
        };

        out.push(GroupErrorSummary {
            group: g,
            count: cnt,
            tier1_mean_err: mean_err,
            tier1_p95_err: p95_err,
            tier1_max_err: max_err,
            tier1_mean_cert: mean_cert,
            tier1_max_cert: max_cert,
            tier1_violations: t1_viol,
            tier2_mean_err: t2_mean,
            tier2_max_err: t2_max,
            tier2_mean_cert: t2_mean_cert,
            tier2_violations: t2_viol,
        });
    }
    out
}

/// Build a comprehensive evaluation suite of 1-way, 2-way, 3-way, 4-way, and AVG target queries
/// spanning distinct column subsets (focusing on non-degenerate informative columns).
pub fn build_standard_eval_suite(table: &BitTable, seed: u64) -> Vec<QuerySpec> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let means = table.col_means();

    // Active columns with prevalence in [0.02, 0.98] grouped by subset.
    let mut active_by_subset: Vec<Vec<usize>> = vec![Vec::new(); table.subsets.len()];
    for (c, &p) in means.iter().enumerate() {
        if (0.02..=0.98).contains(&p) {
            active_by_subset[table.columns[c].subset_id].push(c);
        }
    }
    let all_active: Vec<usize> = active_by_subset.iter().flatten().copied().collect();
    let nonempty_subsets: Vec<usize> = (0..table.subsets.len())
        .filter(|&s| !active_by_subset[s].is_empty())
        .collect();

    let mut queries = Vec::new();
    let mut qid = 0usize;

    // 1-way queries (up to 120)
    let n1 = all_active.len().min(120);
    for i in 0..n1 {
        let col = all_active[(i * all_active.len()) / n1];
        queries.push(QuerySpec {
            id: qid,
            name: format!("1way_{}", table.columns[col].name),
            group: "1-way".to_string(),
            predicates: vec![(col, false)],
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }

    let pick_distinct_cols = |rng: &mut ChaCha8Rng, k: usize| -> Vec<(usize, bool)> {
        let mut chosen = Vec::with_capacity(k);
        let mut used_cols = HashSet::new();
        let mut used_subs = HashSet::new();
        for _ in 0..k {
            // Prefer distinct subsets when possible.
            let sub = if used_subs.len() < nonempty_subsets.len() {
                let avail: Vec<usize> = nonempty_subsets
                    .iter()
                    .copied()
                    .filter(|s| !used_subs.contains(s))
                    .collect();
                let s = avail[rng.gen_range(0..avail.len())];
                used_subs.insert(s);
                s
            } else {
                nonempty_subsets[rng.gen_range(0..nonempty_subsets.len())]
            };
            let pool = &active_by_subset[sub];
            let mut col = pool[rng.gen_range(0..pool.len())];
            for _ in 0..10 {
                if !used_cols.contains(&col) {
                    break;
                }
                col = all_active[rng.gen_range(0..all_active.len())];
            }
            if used_cols.insert(col) {
                let neg = rng.gen_bool(0.15);
                chosen.push((col, neg));
            }
        }
        chosen
    };

    // 2-way cross-subset conjunctions (400)
    for idx in 0..400 {
        let preds = pick_distinct_cols(&mut rng, 2);
        if preds.len() == 2 {
            queries.push(QuerySpec {
                id: qid,
                name: format!("2way_{idx:03}"),
                group: "2-way".to_string(),
                predicates: preds,
                target_idx: None,
                weight: 1.0,
            });
            qid += 1;
        }
    }

    // 3-way cross-subset conjunctions (300)
    for idx in 0..300 {
        let preds = pick_distinct_cols(&mut rng, 3);
        if preds.len() == 3 {
            queries.push(QuerySpec {
                id: qid,
                name: format!("3way_{idx:03}"),
                group: "3-way".to_string(),
                predicates: preds,
                target_idx: None,
                weight: 1.0,
            });
            qid += 1;
        }
    }

    // 4-way cross-subset conjunctions (150)
    for idx in 0..150 {
        let preds = pick_distinct_cols(&mut rng, 4);
        if preds.len() == 4 {
            queries.push(QuerySpec {
                id: qid,
                name: format!("4way_{idx:03}"),
                group: "4-way".to_string(),
                predicates: preds,
                target_idx: None,
                weight: 1.0,
            });
            qid += 1;
        }
    }

    // Conditional continuous target queries (up to 100)
    if !table.targets.is_empty() {
        for idx in 0..100 {
            let k = if idx % 2 == 0 { 2 } else { 3 };
            let preds = pick_distinct_cols(&mut rng, k);
            let t_idx = idx % table.targets.len();
            queries.push(QuerySpec {
                id: qid,
                name: format!("avg_{}_{idx:03}", table.target_meta[t_idx].name),
                group: "avg-target".to_string(),
                predicates: preds,
                target_idx: Some(t_idx),
                weight: 1.0,
            });
            qid += 1;
        }
    }

    queries
}

/// Build a realistic frequent workload `Q`, a disjoint held-out workload `Q_other`,
/// and a compositional test set `Q_x_unseen` (each `q in Q` intersected with an unseen column predicate
/// never touched by `Q`, directly testing Theorem 4).
/// Realistic frequent queries concentrate on a focused business segment (a small set of hot columns
/// from specific target subsets such as purchase behavior / income / demographics), while `Q_other`
/// spans the remaining subsets.
pub fn build_workload_q_experiment(
    table: &BitTable,
    num_q: usize,
    num_other: usize,
    seed: u64,
) -> (Vec<QuerySpec>, Vec<QuerySpec>, Vec<QuerySpec>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let means = table.col_means();

    // Concentrate frequent workload Q on 1-2 dedicated subsets (e.g., purchase/extended/income subsets)
    // and select ~10-12 hot columns from those subsets; hold out all other subsets for Q_other and P_new!
    let k_subs = table.subsets.len();
    let mut target_subs = Vec::new();
    if k_subs >= 4 {
        // Pick purchase/multiway/income-style middle-to-late subsets so Q has distinct subfactors from global PC1.
        target_subs.push(k_subs - 2);
        target_subs.push(k_subs - 3);
    } else {
        target_subs.push(k_subs.saturating_sub(1));
    }

    let mut hot_pool: Vec<usize> = Vec::new();
    let mut cold_pool: Vec<usize> = Vec::new();
    for (c, &p) in means.iter().enumerate() {
        if !(0.08..=0.92).contains(&p) {
            continue;
        }
        let sid = table.columns[c].subset_id;
        if target_subs.contains(&sid) {
            hot_pool.push(c);
        } else {
            cold_pool.push(c);
        }
    }

    // Shuffle both pools deterministically.
    for i in (1..hot_pool.len()).rev() {
        let j = rng.gen_range(0..=i);
        hot_pool.swap(i, j);
    }
    for i in (1..cold_pool.len()).rev() {
        let j = rng.gen_range(0..=i);
        cold_pool.swap(i, j);
    }

    // Fallback if target subsets were sparse (e.g. tiny synthetic test).
    if hot_pool.len() < 8 {
        let mut all: Vec<usize> = means
            .iter()
            .enumerate()
            .filter(|&(_, &p)| (0.08..=0.92).contains(&p))
            .map(|(c, _)| c)
            .collect();
        for i in (1..all.len()).rev() {
            let j = rng.gen_range(0..=i);
            all.swap(i, j);
        }
        let split = (all.len() / 4).clamp(6, 12).min(all.len());
        hot_pool = all[..split].to_vec();
        cold_pool = all[split..].to_vec();
    }

    let hot_size = hot_pool.len().min(12);
    let hot_cols = &hot_pool[..hot_size];
    let cold_cols = &cold_pool[..];

    let mut q_list = Vec::with_capacity(num_q);
    let mut seen_keys = HashSet::new();
    let mut qid = 0usize;
    let mut attempts = 0usize;

    while q_list.len() < num_q && attempts < num_q * 20 {
        attempts += 1;
        let k = if q_list.len() % 3 == 0 { 3 } else { 2 };
        let mut cols = Vec::with_capacity(k);
        while cols.len() < k {
            let c = hot_cols[rng.gen_range(0..hot_cols.len())];
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        cols.sort_unstable();
        if !seen_keys.insert(cols.clone()) {
            continue;
        }
        let preds: Vec<(usize, bool)> = cols.into_iter().map(|c| (c, false)).collect();
        q_list.push(QuerySpec {
            id: qid,
            name: format!("Q_{:03}", q_list.len()),
            group: "frequent_Q".to_string(),
            predicates: preds,
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }

    // Build compositional queries Q ^ P_new where P_new comes strictly from cold_cols.
    let mut q_x_unseen = Vec::with_capacity(q_list.len());
    if !cold_cols.is_empty() {
        for (idx, q) in q_list.iter().enumerate() {
            let p_new = cold_cols[idx % cold_cols.len()];
            let mut preds = q.predicates.clone();
            preds.push((p_new, false));
            q_x_unseen.push(QuerySpec {
                id: qid,
                name: format!("Q_x_unseen_{idx:03}"),
                group: "Q_x_unseen".to_string(),
                predicates: preds,
                target_idx: None,
                weight: 1.0,
            });
            qid += 1;
        }
    }

    // Build disjoint held-out queries strictly on cold_cols.
    let mut q_other = Vec::with_capacity(num_other);
    let pool = if cold_cols.len() >= 4 {
        cold_cols
    } else {
        hot_cols
    };
    for idx in 0..num_other {
        let k = if idx % 3 == 0 { 3 } else { 2 };
        let mut cols = Vec::with_capacity(k);
        while cols.len() < k {
            let c = pool[rng.gen_range(0..pool.len())];
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        let preds: Vec<(usize, bool)> = cols.into_iter().map(|c| (c, false)).collect();
        q_other.push(QuerySpec {
            id: qid,
            name: format!("other_{idx:03}"),
            group: "held_out_other".to_string(),
            predicates: preds,
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }

    (q_list, q_x_unseen, q_other)
}
