use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::atg::submatrix_singular_values_for_cols;
use crate::dataset::BitTable;

/// Empirical K-way joint probability tensor P in Delta(Omega_1 x ... x Omega_K)
/// extracted from K >= 2 column subsets (or explicit column groups) of a BitTable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KWayJointDistribution {
    pub subset_names: Vec<String>,
    pub alphabet_sizes: Vec<usize>,
    pub num_rows: usize,
    /// Sparse nonzero entries `(state_tuple, probability)` sorted descending by probability.
    pub entries: Vec<(Vec<usize>, f64)>,
    /// Exact total correlation TC(P) = sum_s H(P_s) - H(P) in bits.
    pub total_correlation_bits: f64,
    /// Exact joint Shannon entropy H(P) in bits.
    pub joint_entropy_bits: f64,
    /// Per-mode marginal Shannon entropies H(P_s) in bits.
    pub marginal_entropies_bits: Vec<f64>,
    /// Per-row state tuple indices (not serialized to keep JSON reports compact).
    #[serde(skip)]
    pub row_states: Vec<Vec<usize>>,
}

/// Certified fractional-cover fiber-degree certificate for Lemma 1.1 on a witness subset S.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractionalCoverCert {
    pub k_modes: usize,
    /// Order r of uniform r-subset cover F = binom([K], r); alpha = r / K.
    pub cover_order: usize,
    pub alpha: f64,
    pub witness_size: usize,
    pub witness_mass: f64,
    pub max_witness_prob: f64,
    /// Maximum J-fiber size t_J(S) over each J in binom([K], r).
    pub max_fiber_degrees: Vec<usize>,
    /// Exact fractional-cover packing constant tau = (prod_{|J|=r} t_J(S))^(1 / binom(K, r)).
    pub tau: f64,
    /// Indices into `KWayJointDistribution::entries` forming witness S (kept sorted descending by prob).
    #[serde(skip)]
    pub witness_entry_indices: Vec<usize>,
}

/// Theorem 1.1 / 1.3 minimum-cell-weight simplex lower bounds evaluated at a single k_min,
/// paired directly against ATG's 2-way cut-rank Eckart-Young floor on the same K subsets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimplexBoundAtKMin {
    pub k_min: usize,
    pub w_min: f64,
    pub max_cells_m: usize,
    /// General continuous TV lower bound from Theorem 1.1 (optimized over nested tail thresholds).
    pub tv_lb_continuous: f64,
    /// Sub-threshold heavy/tail dilution TV lower bound (strictly positive even when |S| <= 1/w_min).
    pub tv_lb_tail_dilution: f64,
    /// Exact integer-vertex TV lower bound using phi_alpha(r) (tight to equality when tau == 1).
    pub tv_lb_vertex: f64,
    /// Best certified TV lower bound = max of continuous, tail-dilution, and vertex bounds.
    pub tv_lb_best: f64,
    /// Certified worst-case K-way conjunction (L_inf) lower bound via exact bisection.
    pub linf_lb: f64,
    /// Multi-way total correlation excess (TC(P) - (K-1) log2 floor(1/w_min))_+ in bits (Theorem 1.3).
    pub tc_excess_bits: f64,
    /// Best ATG 2-way cut relative Frobenius Eckart-Young floor at rank M = floor(N / k_min).
    pub atg_max_cut_frob_floor: f64,
    /// Maximum 2-way cut exact rank across the K subsets.
    pub atg_max_cut_exact_rank: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KWayTupleAnalysis {
    pub label: String,
    pub subset_names: Vec<String>,
    pub k_modes: usize,
    pub alphabet_sizes: Vec<usize>,
    pub support_size: usize,
    pub total_correlation_bits: f64,
    pub matching_cert_r1: FractionalCoverCert,
    pub full_support_cert_r1: FractionalCoverCert,
    pub codim1_cert: Option<FractionalCoverCert>,
    pub bounds_by_kmin: Vec<SimplexBoundAtKMin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParitySeparationRecord {
    pub k_modes: usize,
    pub w_min: f64,
    pub max_cells_m: usize,
    pub exact_simplex_rank: usize,
    pub unconstrained_cp_rank: usize,
    pub max_2way_cut_rank: usize,
    pub wyner_common_info_bits: f64,
    pub total_correlation_bits: f64,
    /// Theorem 1.2 sharp TV lower bound for w_min-bounded simplex CP.
    pub simplex_tv_lb: f64,
    /// Theorem 1.2 sharp relative Frobenius lower bound for w_min-bounded simplex CP.
    pub simplex_rel_frob_lb: f64,
    /// Theorem 1.1 codimension-1 cover (alpha = (K-1)/K, tau = 1) vertex TV lower bound.
    pub cover_codim1_tv_lb: f64,
    /// ATG unconstrained cut-rank / complex CP relative Frobenius floor at rank M = floor(1/w_min).
    pub atg_unconstrained_frob_floor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimplexMultiwayReport {
    pub dataset_name: String,
    pub num_rows: usize,
    pub tuple_analyses: Vec<KWayTupleAnalysis>,
    pub parity_separations: Vec<ParitySeparationRecord>,
}

#[inline]
fn shannon_entropy_from_probs(probs: impl Iterator<Item = f64>) -> f64 {
    let mut h = 0.0f64;
    for p in probs {
        if p > 1e-15 {
            h -= p * p.log2();
        }
    }
    h
}

/// Check whether a column group is mutually exclusive (at most one 1 per row) on a sample of rows.
fn is_mutually_exclusive(table: &BitTable, cols: &[usize]) -> bool {
    let n = table.num_rows;
    let step = (n / 4096).max(1);
    let mut r = 0usize;
    while r < n {
        let mut ones = 0usize;
        for &c in cols {
            if table.get_bit(r, c) {
                ones += 1;
                if ones > 1 {
                    return false;
                }
            }
        }
        r += step;
    }
    true
}

/// Automatically select a clean discrete state representation for one subset `subset_id` of `table`:
/// 1. If the entire subset is mutually exclusive (e.g. one-hot diagonal/parity/categorical block), use all columns directly.
/// 2. Otherwise, pick the mutually-exclusive `raw_attribute` group inside the subset with maximum Shannon entropy
///    (e.g. `ST`/`PUMA` in geography, `AGEP` in demographics, `OCCP`/`ESR` in employment, `PINCP` in income).
/// 3. Fallback: pick up to `max_fallback_bits` highest-variance binary columns as a bit-pattern signature.
pub fn select_subset_state_columns(
    table: &BitTable,
    subset_id: usize,
    max_fallback_bits: usize,
) -> Vec<usize> {
    let sub = &table.subsets[subset_id];
    let all_cols: Vec<usize> = (sub.col_start..sub.col_end).collect();
    if all_cols.is_empty() {
        return vec![];
    }
    if is_mutually_exclusive(table, &all_cols) {
        return all_cols;
    }

    // Group columns by `raw_attribute` and score mutually-exclusive groups by Shannon entropy.
    let mut by_attr: HashMap<&str, Vec<usize>> = HashMap::new();
    for &c in &all_cols {
        by_attr
            .entry(table.columns[c].raw_attribute.as_str())
            .or_default()
            .push(c);
    }

    let means = table.col_means();
    let mut best_group: Option<(f64, Vec<usize>)> = None;
    for (_attr, mut cols) in by_attr {
        if cols.len() < 2 {
            continue;
        }
        cols.sort_unstable();
        if !is_mutually_exclusive(table, &cols) {
            continue;
        }
        let sum_p: f64 = cols.iter().map(|&c| means[c]).sum();
        let rem = (1.0 - sum_p).max(0.0);
        let h = shannon_entropy_from_probs(
            cols.iter()
                .map(|&c| means[c])
                .chain(std::iter::once(rem)),
        );
        if best_group.as_ref().map(|b| h > b.0).unwrap_or(true) {
            best_group = Some((h, cols));
        }
    }
    if let Some((h, cols)) = best_group {
        if h >= 0.5 {
            return cols;
        }
    }

    // Fallback: pick top-variance columns (up to max_fallback_bits <= 10) for bit-pattern state encoding.
    let mut ranked: Vec<(usize, f64)> = all_cols
        .into_iter()
        .map(|c| {
            let p = means[c];
            (c, p * (1.0 - p))
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
        .into_iter()
        .take(max_fallback_bits.clamp(1, 10))
        .map(|(c, _)| c)
        .collect()
}

/// Extract an exact K-way empirical joint probability tensor from explicit column groups `col_groups[0..K]`.
/// Each group is encoded either as a 1-hot index (if mutually exclusive) or as an exact bit-pattern signature,
/// then compressed to contiguous state IDs `0..alphabet_sizes[s]`.
pub fn extract_kway_joint_from_col_groups(
    table: &BitTable,
    group_names: Vec<String>,
    col_groups: &[Vec<usize>],
) -> KWayJointDistribution {
    let k = col_groups.len();
    assert!(k >= 2, "K-way joint distribution requires K >= 2 modes");
    assert_eq!(group_names.len(), k);
    let n = table.num_rows;

    // Encode each mode in parallel over rows.
    let mut mode_raw_codes: Vec<Vec<u64>> = Vec::with_capacity(k);
    for cols in col_groups {
        let one_hot = is_mutually_exclusive(table, cols);
        let codes: Vec<u64> = (0..n)
            .into_par_iter()
            .map(|r| {
                if one_hot {
                    for (idx, &c) in cols.iter().enumerate() {
                        if table.get_bit(r, c) {
                            return (idx + 1) as u64;
                        }
                    }
                    0u64
                } else {
                    let mut sig = 0u64;
                    for (bit_pos, &c) in cols.iter().take(63).enumerate() {
                        if table.get_bit(r, c) {
                            sig |= 1u64 << bit_pos;
                        }
                    }
                    sig
                }
            })
            .collect();
        mode_raw_codes.push(codes);
    }

    // Compress each mode's observed raw codes to contiguous IDs 0..d_s (sorted by raw code for determinism).
    let mut alphabet_sizes = Vec::with_capacity(k);
    let mut mode_ids: Vec<Vec<usize>> = Vec::with_capacity(k);
    for raw in &mode_raw_codes {
        let mut uniq: Vec<u64> = raw.iter().copied().collect::<HashSet<_>>().into_iter().collect();
        uniq.sort_unstable();
        let map: HashMap<u64, usize> = uniq
            .iter()
            .enumerate()
            .map(|(id, &code)| (code, id))
            .collect();
        alphabet_sizes.push(uniq.len().max(1));
        mode_ids.push(raw.iter().map(|c| map[c]).collect());
    }

    // Assemble per-row state tuples and exact empirical counts.
    let mut row_states = vec![vec![0usize; k]; n];
    let mut counts: HashMap<Vec<usize>, u64> = HashMap::new();
    let mut marg_counts: Vec<Vec<u64>> = alphabet_sizes.iter().map(|&d| vec![0u64; d]).collect();

    for r in 0..n {
        let tuple = &mut row_states[r];
        for s in 0..k {
            let v = mode_ids[s][r];
            tuple[s] = v;
            marg_counts[s][v] += 1;
        }
        *counts.entry(tuple.clone()).or_insert(0) += 1;
    }

    let inv_n = 1.0 / (n.max(1) as f64);
    let mut entries: Vec<(Vec<usize>, f64)> = counts
        .into_iter()
        .map(|(tup, cnt)| (tup, (cnt as f64) * inv_n))
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let joint_entropy_bits = shannon_entropy_from_probs(entries.iter().map(|e| e.1));
    let marginal_entropies_bits: Vec<f64> = marg_counts
        .iter()
        .map(|mc| shannon_entropy_from_probs(mc.iter().map(|&c| (c as f64) * inv_n)))
        .collect();
    let total_correlation_bits =
        (marginal_entropies_bits.iter().sum::<f64>() - joint_entropy_bits).max(0.0);

    KWayJointDistribution {
        subset_names: group_names,
        alphabet_sizes,
        num_rows: n,
        entries,
        total_correlation_bits,
        joint_entropy_bits,
        marginal_entropies_bits,
        row_states,
    }
}

/// Extract an exact K-way empirical joint distribution over `subset_ids` of `table`.
pub fn extract_kway_joint_from_subsets(
    table: &BitTable,
    subset_ids: &[usize],
    max_fallback_bits: usize,
) -> KWayJointDistribution {
    let names: Vec<String> = subset_ids
        .iter()
        .map(|&sid| table.subsets[sid].name.clone())
        .collect();
    let groups: Vec<Vec<usize>> = subset_ids
        .iter()
        .map(|&sid| select_subset_state_columns(table, sid, max_fallback_bits))
        .collect();
    extract_kway_joint_from_col_groups(table, names, &groups)
}

/// Build an exact K-way joint distribution directly from explicit weighted tuples (for synthetic proofs/tests).
pub fn kway_joint_from_entries(
    subset_names: Vec<String>,
    alphabet_sizes: Vec<usize>,
    mut entries: Vec<(Vec<usize>, f64)>,
    num_rows: usize,
) -> KWayJointDistribution {
    let k = subset_names.len();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut marg = alphabet_sizes.iter().map(|&d| vec![0.0f64; d]).collect::<Vec<_>>();
    for (tup, p) in &entries {
        for s in 0..k {
            marg[s][tup[s]] += *p;
        }
    }
    let joint_entropy_bits = shannon_entropy_from_probs(entries.iter().map(|e| e.1));
    let marginal_entropies_bits: Vec<f64> = marg
        .iter()
        .map(|mv| shannon_entropy_from_probs(mv.iter().copied()))
        .collect();
    let total_correlation_bits =
        (marginal_entropies_bits.iter().sum::<f64>() - joint_entropy_bits).max(0.0);
    KWayJointDistribution {
        subset_names,
        alphabet_sizes,
        num_rows,
        entries,
        total_correlation_bits,
        joint_entropy_bits,
        marginal_entropies_bits,
        row_states: vec![],
    }
}

/// Generate all r-element combinations of `0..k`.
fn combinations(k: usize, r: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(r);
    fn rec(start: usize, k: usize, r: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == r {
            out.push(cur.clone());
            return;
        }
        let need = r - cur.len();
        for i in start..=(k - need) {
            cur.push(i);
            rec(i + 1, k, r, cur, out);
            cur.pop();
        }
    }
    if r >= 1 && r <= k {
        rec(0, k, r, &mut cur, &mut out);
    }
    out
}

/// Certify exact Lemma 1.1 fiber-degree packing constant `tau = (prod_{|J|=r} t_J(S))^(1/binom(K,r))`
/// for a witness index set `witness_indices` and uniform cover order `r in [1, K-1]`.
pub fn certify_fractional_cover(
    dist: &KWayJointDistribution,
    witness_indices: Vec<usize>,
    cover_order: usize,
) -> FractionalCoverCert {
    let k = dist.subset_names.len();
    assert!(
        cover_order >= 1 && cover_order < k,
        "cover_order must be in 1..K-1"
    );
    let alpha = (cover_order as f64) / (k as f64);
    let combs = combinations(k, cover_order);

    let mut max_fiber_degrees = Vec::with_capacity(combs.len());
    let mut log_prod = 0.0f64;
    for j_set in &combs {
        let mut fiber_counts: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut max_deg = 0usize;
        for &idx in &witness_indices {
            let tup = &dist.entries[idx].0;
            let key: Vec<usize> = j_set.iter().map(|&s| tup[s]).collect();
            let c = fiber_counts.entry(key).or_insert(0);
            *c += 1;
            if *c > max_deg {
                max_deg = *c;
            }
        }
        let d = max_deg.max(1);
        max_fiber_degrees.push(d);
        log_prod += (d as f64).ln();
    }

    let tau = (log_prod / (combs.len() as f64)).exp();
    let witness_mass: f64 = witness_indices.iter().map(|&i| dist.entries[i].1).sum();
    let max_witness_prob = witness_indices
        .iter()
        .map(|&i| dist.entries[i].1)
        .fold(0.0f64, f64::max);

    FractionalCoverCert {
        k_modes: k,
        cover_order,
        alpha,
        witness_size: witness_indices.len(),
        witness_mass,
        max_witness_prob,
        max_fiber_degrees,
        tau,
        witness_entry_indices: witness_indices,
    }
}

/// Greedy maximum-weight K-way matching (guarantees t_{s}(S) = 1 for all s, hence tau_1 = 1, alpha = 1/K).
pub fn greedy_max_weight_kway_matching(dist: &KWayJointDistribution) -> FractionalCoverCert {
    let k = dist.subset_names.len();
    let mut used: Vec<HashSet<usize>> = (0..k).map(|_| HashSet::new()).collect();
    let mut chosen = Vec::new();
    for (idx, (tup, _p)) in dist.entries.iter().enumerate() {
        let mut ok = true;
        for s in 0..k {
            if used[s].contains(&tup[s]) {
                ok = false;
                break;
            }
        }
        if ok {
            for s in 0..k {
                used[s].insert(tup[s]);
            }
            chosen.push(idx);
        }
    }
    certify_fractional_cover(dist, chosen, 1)
}

/// Greedy maximum-weight codimension-1 functional code (guarantees t_{[K]\{s\}}(S) = 1 for all s,
/// hence tau_{K-1} = 1, alpha = (K-1)/K). Recovers the full support of K-way parity / Latin hypercubes / MDS codes!
pub fn greedy_max_weight_codim1_code(dist: &KWayJointDistribution) -> FractionalCoverCert {
    let k = dist.subset_names.len();
    assert!(k >= 2);
    let mut used_proj: Vec<HashSet<Vec<usize>>> = (0..k).map(|_| HashSet::new()).collect();
    let mut chosen = Vec::new();
    let mut key = Vec::with_capacity(k - 1);

    for (idx, (tup, _p)) in dist.entries.iter().enumerate() {
        let mut ok = true;
        for omit in 0..k {
            key.clear();
            for s in 0..k {
                if s != omit {
                    key.push(tup[s]);
                }
            }
            if used_proj[omit].contains(&key) {
                ok = false;
                break;
            }
        }
        if ok {
            for omit in 0..k {
                key.clear();
                for s in 0..k {
                    if s != omit {
                        key.push(tup[s]);
                    }
                }
                used_proj[omit].insert(key.clone());
            }
            chosen.push(idx);
        }
    }
    certify_fractional_cover(dist, chosen, k - 1)
}

/// Exact integer-vertex overlap ceiling phi_alpha(r) = (floor(r^alpha) + (r^alpha - floor(r^alpha))^(1/alpha)) / r
/// for r >= 1 and alpha in (0, 1). Strictly decreasing in r >= 1; tight to equality on uniform D_{1..K}(d)!
#[inline]
pub fn phi_alpha_vertex_overlap(alpha: f64, r: f64) -> f64 {
    if r <= 1.0 {
        return 1.0;
    }
    let u = r.powf(alpha);
    let k_floor = u.floor();
    let frac = (u - k_floor).max(0.0);
    let num = k_floor + frac.powf(1.0 / alpha);
    (num / r).clamp(0.0, 1.0)
}

/// Evaluate Theorem 1.1 TV lower bounds (continuous, sub-threshold heavy/tail dilution, and exact integer-vertex)
/// on witness certificate `cert` at minimum cell weight `w_min = k_min / N`.
/// Returns `(tv_lb_continuous, tv_lb_tail_dilution, tv_lb_vertex)`.
pub fn simplex_tv_lower_bounds(
    dist: &KWayJointDistribution,
    cert: &FractionalCoverCert,
    w_min: f64,
) -> (f64, f64, f64) {
    if cert.witness_entry_indices.is_empty() || w_min <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let alpha = cert.alpha;
    let tau = cert.tau;
    let is_unit_tau = (tau - 1.0).abs() <= 1e-12;

    // Witness entries sorted descending by probability p_0 >= p_1 >= ... >= p_{L-1}.
    let mut probs: Vec<f64> = cert
        .witness_entry_indices
        .iter()
        .map(|&i| dist.entries[i].1)
        .collect();
    probs.sort_by(|a, b| b.total_cmp(a));

    let l = probs.len();
    let mut prefix_sum = vec![0.0f64; l + 1];
    for i in 0..l {
        prefix_sum[i + 1] = prefix_sum[i] + probs[i];
    }
    let total_mass = prefix_sum[l];

    let mut best_cont = 0.0f64;
    let mut best_tail = 0.0f64;
    let mut best_vertex = 0.0f64;

    // Scan every nested suffix S_{<= t} = {i >= start} with p_max = probs[start] and S_{> t} = {i < start}.
    // Since S_{<= t} is a subset of S, its fiber packing constant is <= tau (and == 1 when tau == 1).
    for start in 0..l {
        let p_max = probs[start];
        if p_max <= 0.0 {
            break;
        }
        let tail_mass = total_mass - prefix_sum[start];
        let heavy_mass = prefix_sum[start];

        // 1. General continuous bound on S' = S_{<= p_max}: P(S') - tau * (p_max / w_min)^(1 - alpha)
        let cont = (tail_mass - tau * (p_max / w_min).powf(1.0 - alpha)).max(0.0);
        if cont > best_cont {
            best_cont = cont;
        }

        // 2. Heavy/tail split dilution bound (valid whenever p_max <= w_min):
        //    TV >= P(S_<=t) - (tau - P(S_>t))_+ * (t / w_min)^(1 - alpha).
        if p_max < w_min {
            let rem_cap = (tau - heavy_mass).max(0.0);
            let tail_lb = (tail_mass - rem_cap * (p_max / w_min).powf(1.0 - alpha)).max(0.0);
            if tail_lb > best_tail {
                best_tail = tail_lb;
            }
        }

        // 3. Exact integer-vertex bound when tau == 1 and p_max < w_min:
        //    TV >= P(S') - phi_alpha(w_min / p_max).
        if is_unit_tau && p_max < w_min {
            let r = w_min / p_max;
            let v_lb = (tail_mass - phi_alpha_vertex_overlap(alpha, r)).max(0.0);
            if v_lb > best_vertex {
                best_vertex = v_lb;
            }
        }
    }

    (best_cont, best_tail, best_vertex)
}

/// Evaluate Theorem 1.1 exact bisection L_inf (worst-case K-way conjunction) lower bound on `cert`.
pub fn simplex_linf_lower_bound(
    dist: &KWayJointDistribution,
    cert: &FractionalCoverCert,
    w_min: f64,
) -> f64 {
    if cert.witness_entry_indices.is_empty() || w_min <= 0.0 {
        return 0.0;
    }
    let alpha = cert.alpha;
    let tau = cert.tau;
    let is_unit_tau = (tau - 1.0).abs() <= 1e-12;

    let mut probs: Vec<f64> = cert
        .witness_entry_indices
        .iter()
        .map(|&i| dist.entries[i].1)
        .collect();
    probs.sort_by(|a, b| b.total_cmp(a));
    let l = probs.len();

    let mut prefix = vec![0.0f64; l + 1];
    for i in 0..l {
        prefix[i + 1] = prefix[i] + probs[i];
    }

    let mut best_eps = 0.0f64;

    // Test candidate sub-windows S' = probs[start..end] (suffixes and heavy-tail sub-blocks).
    // For efficiency on large supports, scan all distinct probability levels for start and log-spaced / full end.
    let mut starts = Vec::new();
    for i in 0..l {
        if i == 0 || (probs[i] - probs[i - 1]).abs() > 1e-15 {
            starts.push(i);
        }
    }
    if starts.len() > 256 {
        let step = starts.len() / 256;
        starts = starts.into_iter().step_by(step.max(1)).collect();
    }

    for start in starts {
        let p_max = probs[start];
        let mut ends = vec![l];
        let mut sz = 1usize;
        while start + sz < l {
            ends.push(start + sz);
            sz = (sz * 2).min(l - start);
        }
        for end in ends {
            let count = (end - start) as f64;
            let mass = prefix[end] - prefix[start];
            let rhs = |eps: f64| -> f64 {
                let cap = p_max + eps;
                if is_unit_tau && cap < w_min {
                    phi_alpha_vertex_overlap(alpha, w_min / cap)
                } else {
                    (tau * (cap / w_min).powf(1.0 - alpha)).min(1.0)
                }
            };
            // Check if eps = 0 already violates LHS <= RHS.
            if mass <= rhs(0.0) + 1e-15 {
                continue;
            }
            let mut lo = 0.0f64;
            let mut hi = (mass / count).min(1.0);
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                if mass - count * mid > rhs(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if lo > best_eps {
                best_eps = lo;
            }
        }
    }
    best_eps
}

/// Evaluate Theorem 1.2 exact exponential-separation bounds for the K-way parity tensor P_par^(K)
/// on {0,1}^K under minimum cell weight w_min.
pub fn parity_simplex_bounds(k_modes: usize, w_min: f64) -> ParitySeparationRecord {
    assert!(k_modes >= 2, "parity requires K >= 2");
    let exact_simplex_rank = 1usize << (k_modes - 1);
    let max_cells_m = if w_min > 0.0 {
        (1.0 / w_min + 1e-12).floor() as usize
    } else {
        exact_simplex_rank
    };
    let rho_min = w_min * (exact_simplex_rank as f64);

    // 1. Sharp TV lower bound from Theorem 1.2: (1 - 1/rho_min) / (2 * (1 - 2^-K)) for rho_min > 1.
    let simplex_tv_lb = if rho_min > 1.0 {
        let beta = 1.0 / rho_min;
        let denom = 2.0 * (1.0 - 2.0f64.powi(-(k_modes as i32)));
        ((1.0 - beta) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2. Codimension-1 fractional cover (alpha = (K-1)/K, tau = 1) vertex TV bound from Theorem 1.1.
    let cover_codim1_tv_lb = if rho_min > 1.0 {
        let alpha = ((k_modes - 1) as f64) / (k_modes as f64);
        (1.0 - phi_alpha_vertex_overlap(alpha, rho_min)).max(0.0)
    } else {
        0.0
    };

    // 3. Sharp Relative Frobenius lower bound from Theorem 1.2:
    //    rel_frob^2 >= sup_{lam in [0,1], t >= 0} min_{gamma in [0,1]}
    //      [ lam * (t*(1-gamma) - 0.5*t^2) + (1-lam) * (rho_min * 2^{-K} * (1 + gamma^{2/K})^K - gamma) ].
    let simplex_rel_frob_lb = if rho_min > 1.0 {
        let two_neg_k = 2.0f64.powi(-(k_modes as i32));
        let inv_k2 = 2.0 / (k_modes as f64);
        let kf = k_modes as f64;
        // Precompute fine grid on gamma in [0, 1] (plus dense cluster near 0 where gamma^{2/K} has steep slope).
        let mut gammas = Vec::with_capacity(401);
        for i in 0..=200 {
            let u = (i as f64) / 200.0;
            gammas.push(u * u); // dense near 0
        }
        for i in 1..=200 {
            gammas.push((i as f64) / 200.0);
        }
        gammas.sort_by(|a, b| a.total_cmp(b));
        gammas.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

        let f1_vals: Vec<f64> = gammas
            .iter()
            .map(|&g| rho_min * two_neg_k * (1.0 + g.powf(inv_k2)).powf(kf) - g)
            .collect();

        let mut best_sq = 0.0f64;
        // Grid search over (lam, t) and certify exact global minimum over gamma via fine grid + conservative bound.
        for li in 0..=40 {
            let lam = (li as f64) / 40.0;
            let t_steps = if li == 0 { 1 } else { 40 };
            for ti in 0..=t_steps {
                let t = (ti as f64) / (t_steps.max(1) as f64);
                // Minimum over gamma in [0, 1] (plus analytic Lipschitz cushion across grid spacing).
                let mut min_v = f64::INFINITY;
                for i in 0..gammas.len() {
                    let g = gammas[i];
                    let val = lam * (t * (1.0 - g) - 0.5 * t * t) + (1.0 - lam) * f1_vals[i];
                    if val < min_v {
                        min_v = val;
                    }
                    // Interval lower bound on [gammas[i], gammas[i+1]]:
                    // (1-g) is decreasing, -g is decreasing, and (1 + g^{2/K})^K is increasing!
                    // So on [g_lo, g_hi], exact sound lower bound uses g_hi for linear negative terms
                    // and g_lo for the increasing term (1 + g^{2/K})^K!
                    if i + 1 < gammas.len() {
                        let g_lo = g;
                        let g_hi = gammas[i + 1];
                        let sound_f1 =
                            rho_min * two_neg_k * (1.0 + g_lo.powf(inv_k2)).powf(kf) - g_hi;
                        let sound_lin = t * (1.0 - g_hi) - 0.5 * t * t;
                        let sound_val = lam * sound_lin + (1.0 - lam) * sound_f1;
                        if sound_val < min_v {
                            min_v = sound_val;
                        }
                    }
                }
                if min_v > best_sq {
                    best_sq = min_v;
                }
            }
        }
        best_sq.max(0.0).sqrt()
    } else {
        0.0
    };

    // Unconstrained CP rank & every 2-way flattening cut rank of P_par^(K) are BOTH 2!
    // Hence whenever max_cells_m >= 2, ATG's cut-rank / Eckart-Young floor is identically 0.0!
    let atg_unconstrained_frob_floor = if max_cells_m >= 2 {
        0.0
    } else {
        // Rank-1 approximation to rank-2 parity cut (singular values 1/sqrt(2), 1/sqrt(2)) has rel frob 1/sqrt(2).
        std::f64::consts::FRAC_1_SQRT_2
    };

    ParitySeparationRecord {
        k_modes,
        w_min,
        max_cells_m,
        exact_simplex_rank,
        unconstrained_cp_rank: 2,
        max_2way_cut_rank: 2,
        wyner_common_info_bits: (k_modes - 1) as f64,
        total_correlation_bits: 1.0,
        simplex_tv_lb,
        simplex_rel_frob_lb,
        cover_codim1_tv_lb,
        atg_unconstrained_frob_floor,
    }
}

/// Construct the explicit optimal w_min-bounded simplex CP mixture achieving phi_{1/K}(d * w_min)
/// with exact equality on the uniform K-way diagonal tensor D_{1..K}(d) (when M = floor(1/w_min) divides d
/// or via exact simplex packing per cell), returning `(achieved_tv, theoretical_tv_lb)`.
pub fn verify_uniform_diagonal_tightness(k_modes: usize, d: usize, w_min: f64) -> (f64, f64) {
    assert!(k_modes >= 2 && d >= 1 && w_min > 0.0);
    let r = (d as f64) * w_min;
    let alpha = 1.0 / (k_modes as f64);
    let theoretical_tv_lb = if r > 1.0 {
        (1.0 - phi_alpha_vertex_overlap(alpha, r)).max(0.0)
    } else {
        0.0
    };

    // Construct exact symmetric cell weights w_m = 1 / M >= w_min where M = floor(1 / w_min).
    let m = (1.0 / w_min + 1e-12).floor() as usize;
    if m == 0 {
        return (1.0, theoretical_tv_lb);
    }
    let w_m = 1.0 / (m as f64);
    let r_eff = (d as f64) * w_m; // >= r
    if r_eff <= 1.0 + 1e-12 {
        return (0.0, theoretical_tv_lb);
    }

    // In each cell m, allocate floor(r_eff^{1/K}) full states with marginal p = r_eff^{-1/K}
    // and 1 remainder state with marginal p_rem = 1 - floor(r_eff^{1/K}) * p.
    // Assign disjoint diagonal states across cells (wrapping if needed; when M*(k_full+1) <= d all are disjoint!).
    let u = r_eff.powf(alpha);
    let k_full = u.floor() as usize;
    let p_full = r_eff.powf(-alpha);
    let p_rem = (1.0 - (k_full as f64) * p_full).max(0.0);

    let mut diag_hat = vec![0.0f64; d];
    let mut cursor = 0usize;
    for _cell in 0..m {
        for _ in 0..k_full {
            if cursor < d {
                diag_hat[cursor] += w_m * p_full.powi(k_modes as i32);
                cursor += 1;
            }
        }
        if p_rem > 1e-15 && cursor < d {
            diag_hat[cursor] += w_m * p_rem.powi(k_modes as i32);
            cursor += 1;
        }
    }

    let p_true = 1.0 / (d as f64);
    let overlap: f64 = diag_hat.iter().map(|&qh| qh.min(p_true)).sum();
    let achieved_tv = (1.0 - overlap).max(0.0);
    (achieved_tv, theoretical_tv_lb)
}

/// Evaluate the ACTUAL K-way TV and L_inf error of a concrete cell partition `cells` (each |P_m| >= k_min)
/// against the exact empirical K-way joint distribution `dist` (where cell m uses its exact within-cell
/// subset marginals mu_{m,s} in Delta(Omega_s), forming hat{P} = sum_m w_m bigotimes_s mu_{m,s} in C_K(w_min)).
pub fn evaluate_partition_kway_error(
    dist: &KWayJointDistribution,
    cells: &[Vec<usize>],
) -> (f64, f64) {
    assert!(
        !dist.row_states.is_empty(),
        "row_states must be populated to evaluate a row partition"
    );
    let k = dist.subset_names.len();
    let n = dist.num_rows.max(1) as f64;

    // Precompute per-cell marginals mu_{m, s}[v].
    let cell_margs: Vec<(f64, Vec<Vec<f64>>)> = cells
        .par_iter()
        .map(|members| {
            let nm = members.len().max(1) as f64;
            let mut margs: Vec<Vec<f64>> = dist
                .alphabet_sizes
                .iter()
                .map(|&d| vec![0.0f64; d])
                .collect();
            for &r in members {
                let st = &dist.row_states[r];
                for s in 0..k {
                    margs[s][st[s]] += 1.0;
                }
            }
            for s in 0..k {
                for v in &mut margs[s] {
                    *v /= nm;
                }
            }
            (nm / n, margs)
        })
        .collect();

    // Evaluate hat{P}(x) on every nonzero support tuple x in supp(P).
    // Note: TV(P, hat{P}) = sum_{x in supp(P)} (P(x) - hat{P}(x))_+ ALWAYS holds identically!
    // (Proof: sum_x (P(x) - hat{P}(x))_+ = 1 - sum_x min(P(x), hat{P}(x)), and for x not in supp(P), P(x) = 0.)
    let mut tv = 0.0f64;
    let mut max_linf_on_supp = 0.0f64;
    for (tup, p_true_ref) in &dist.entries {
        let p_true = *p_true_ref;
        let mut p_hat = 0.0f64;
        for (w, margs) in &cell_margs {
            let mut prod = *w;
            for s in 0..k {
                prod *= margs[s][tup[s]];
                if prod == 0.0 {
                    break;
                }
            }
            p_hat += prod;
        }
        if p_true > p_hat {
            tv += p_true - p_hat;
        }
        let diff = (p_true - p_hat).abs();
        if diff > max_linf_on_supp {
            max_linf_on_supp = diff;
        }
    }
    (tv, max_linf_on_supp)
}

/// Analyze K-way simplex lower bounds vs. ATG 2-way cut-rank floors across specified subset tuples
/// of `table` and `k_mins`.
pub fn analyze_simplex_multiway_bounds(
    table: &BitTable,
    subset_tuples: &[Vec<usize>],
    k_mins: &[usize],
    cov_sample_rows: Option<usize>,
) -> SimplexMultiwayReport {
    let (cov, _sampled) = crate::atg::compute_covariance_matrix(table, cov_sample_rows);
    let n = table.num_rows.max(1) as f64;

    let mut tuple_analyses = Vec::with_capacity(subset_tuples.len());
    for sids in subset_tuples {
        if sids.len() < 3 {
            continue;
        }
        let k = sids.len();
        let dist = extract_kway_joint_from_subsets(table, sids, 6);
        let matching_cert_r1 = greedy_max_weight_kway_matching(&dist);
        let all_idx: Vec<usize> = (0..dist.entries.len()).collect();
        let full_support_cert_r1 = certify_fractional_cover(&dist, all_idx, 1);
        let codim1_cert = if dist.entries.len() <= 8192 {
            Some(greedy_max_weight_codim1_code(&dist))
        } else {
            None
        };

        // Compute ATG 2-way cut singular values restricted to the union of subsets in `sids`.
        let total_masks = 1u64 << k;
        let mut cut_spectra: Vec<Vec<f64>> = Vec::new();
        let mut max_cut_exact_rank = 1usize;
        for mask in 1..(total_masks - 1) {
            if (mask & 1) == 0 {
                continue;
            }
            let mut cols_a = Vec::new();
            let mut cols_b = Vec::new();
            for local_s in 0..k {
                let sub = &table.subsets[sids[local_s]];
                if (mask & (1u64 << local_s)) != 0 {
                    cols_a.extend(sub.col_start..sub.col_end);
                } else {
                    cols_b.extend(sub.col_start..sub.col_end);
                }
            }
            let svals = submatrix_singular_values_for_cols(&cov, table.num_cols, &cols_a, &cols_b);
            let erank = svals
                .iter()
                .filter(|&&s| s > 1e-6 * svals.first().copied().unwrap_or(0.0).max(1e-12))
                .count()
                .max(1);
            if erank > max_cut_exact_rank {
                max_cut_exact_rank = erank;
            }
            cut_spectra.push(svals);
        }

        let mut bounds_by_kmin = Vec::with_capacity(k_mins.len());
        for &km in k_mins {
            if km == 0 || km > table.num_rows {
                continue;
            }
            let w_min = (km as f64) / n;
            let max_m = (table.num_rows / km).max(1);

            // Evaluate Theorem 1.1 across matching_r1, full_support_r1, and codim1_cert, taking the tightest sound bound.
            let mut certs: Vec<&FractionalCoverCert> =
                vec![&matching_cert_r1, &full_support_cert_r1];
            if let Some(ref c1) = codim1_cert {
                certs.push(c1);
            }
            let mut best_cont = 0.0f64;
            let mut best_tail = 0.0f64;
            let mut best_vert = 0.0f64;
            let mut best_linf = 0.0f64;
            for c in certs {
                let (bc, bt, bv) = simplex_tv_lower_bounds(&dist, c, w_min);
                best_cont = best_cont.max(bc);
                best_tail = best_tail.max(bt);
                best_vert = best_vert.max(bv);
                best_linf = best_linf.max(simplex_linf_lower_bound(&dist, c, w_min));
            }
            let tv_lb_best = best_cont.max(best_tail).max(best_vert);

            // Theorem 1.3 multi-way total correlation excess: (TC(P) - (K-1)*log2(max_m))_+.
            let tc_cap = ((k - 1) as f64) * (max_m as f64).log2();
            let tc_excess_bits = (dist.total_correlation_bits - tc_cap).max(0.0);

            // ATG best 2-way cut relative Frobenius floor at rank max_m.
            let mut atg_max_cut_frob_floor = 0.0f64;
            for svals in &cut_spectra {
                let tot_sq: f64 = svals.iter().map(|&s| s * s).sum();
                if tot_sq > 1e-18 {
                    let tail_sq: f64 = svals.iter().skip(max_m).map(|&s| s * s).sum();
                    let rel = (tail_sq / tot_sq).sqrt();
                    if rel > atg_max_cut_frob_floor {
                        atg_max_cut_frob_floor = rel;
                    }
                }
            }

            bounds_by_kmin.push(SimplexBoundAtKMin {
                k_min: km,
                w_min,
                max_cells_m: max_m,
                tv_lb_continuous: best_cont,
                tv_lb_tail_dilution: best_tail,
                tv_lb_vertex: best_vert,
                tv_lb_best,
                linf_lb: best_linf,
                tc_excess_bits,
                atg_max_cut_frob_floor,
                atg_max_cut_exact_rank: max_cut_exact_rank,
            });
        }

        tuple_analyses.push(KWayTupleAnalysis {
            label: dist.subset_names.join(" x "),
            subset_names: dist.subset_names.clone(),
            k_modes: k,
            alphabet_sizes: dist.alphabet_sizes.clone(),
            support_size: dist.entries.len(),
            total_correlation_bits: dist.total_correlation_bits,
            matching_cert_r1,
            full_support_cert_r1,
            codim1_cert,
            bounds_by_kmin,
        });
    }

    // Standard K-way parity separation benchmarks (K = 3, 4, 5 at M = 2, 4, 8 where ATG = 0).
    let parity_separations = vec![
        parity_simplex_bounds(3, 0.5),
        parity_simplex_bounds(4, 0.25),
        parity_simplex_bounds(4, 0.5),
        parity_simplex_bounds(5, 0.125),
        parity_simplex_bounds(5, 0.25),
    ];

    SimplexMultiwayReport {
        dataset_name: table.name.clone(),
        num_rows: table.num_rows,
        tuple_analyses,
        parity_separations,
    }
}
