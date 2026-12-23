use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dataset::BitTable;
use crate::partition::{
    DoobTreeConfig, OtAvgConfig, PartitionResult, partition_doob_tree, partition_ot_avg,
};
use crate::sketch::{RowSketch, compute_weighted_pca_sketch, jacobi_symmetric_eigen};

/// Binary Shannon entropy h_2(p) in bits for p in [0, 1].
#[inline]
pub fn binary_entropy(p: f64) -> f64 {
    let p = p.clamp(0.0, 1.0);
    if p <= 1e-15 || p >= 1.0 - 1e-15 {
        0.0
    } else {
        -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
    }
}

/// Lemma 3.2(2): Exact strictly concave variance-to-entropy envelope
/// `psi(v) = h_2((1 - sqrt(1 - 4v)) / 2)` for Bernoulli variance `v = p(1-p) in [0, 0.25]`.
#[inline]
pub fn psi_var_to_entropy(v: f64) -> f64 {
    let v = v.clamp(0.0, 0.25);
    let disc = (1.0 - 4.0 * v).max(0.0).sqrt();
    let p = 0.5 * (1.0 - disc);
    binary_entropy(p)
}

/// Exact inverse of `psi_var_to_entropy`: smallest Bernoulli variance `v in [0, 0.25]`
/// with `psi(v) >= h_bits` (returns 0 for `h_bits <= 0` and 0.25 for `h_bits >= 1`).
pub fn inv_psi_entropy_to_var(h_bits: f64) -> f64 {
    if h_bits <= 0.0 {
        return 0.0;
    }
    if h_bits >= 1.0 {
        return 0.25;
    }
    let mut lo = 0.0f64;
    let mut hi = 0.25f64;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if psi_var_to_entropy(mid) < h_bits {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Lemma 3.2(1): Tight Zhang-Audenaert conditional-entropy continuity modulus (dimension-free in |Omega_{\bar{S}}|!):
/// `Phi_d(delta) = delta * log2(d - 1) + h_2(delta)` for `delta <= 1 - 1/d`, and `log2(d)` for `delta > 1 - 1/d`.
#[inline]
pub fn phi_audenaert(d: usize, delta: f64) -> f64 {
    if d <= 1 || delta <= 0.0 {
        return 0.0;
    }
    let df = d as f64;
    let cap = 1.0 - 1.0 / df;
    if delta >= cap {
        df.log2()
    } else {
        delta * ((d - 1) as f64).log2() + binary_entropy(delta)
    }
}

/// Exact inverse of `phi_audenaert`: smallest TV distance `delta in [0, 1 - 1/d]`
/// with `Phi_d(delta) >= bits`.
pub fn inv_phi_audenaert(d: usize, bits: f64) -> f64 {
    if d <= 1 || bits <= 0.0 {
        return 0.0;
    }
    let df = d as f64;
    let max_bits = df.log2();
    let cap = 1.0 - 1.0 / df;
    if bits >= max_bits {
        return cap;
    }
    let mut lo = 0.0f64;
    let mut hi = cap;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if phi_audenaert(d, mid) < bits {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Compress a sequence of raw u64 signatures into contiguous state IDs `0..d`.
pub fn compress_row_signatures(raw: &[u64]) -> (Vec<usize>, usize) {
    let mut uniq: Vec<u64> = raw.iter().copied().collect::<HashSet<_>>().into_iter().collect();
    uniq.sort_unstable();
    let map: HashMap<u64, usize> = uniq
        .iter()
        .enumerate()
        .map(|(id, &code)| (code, id))
        .collect();
    let states = raw.iter().map(|c| map[c]).collect();
    (states, uniq.len().max(1))
}

/// Encode a subset of binary columns `cols` (up to 63 columns) of `table` into contiguous state IDs `0..d`.
pub fn extract_col_tuple_states(table: &BitTable, cols: &[usize]) -> (Vec<usize>, usize) {
    let n = table.num_rows;
    let raw: Vec<u64> = (0..n)
        .into_par_iter()
        .map(|r| {
            let mut sig = 0u64;
            for (pos, &c) in cols.iter().take(63).enumerate() {
                if table.get_bit(r, c) {
                    sig |= 1u64 << pos;
                }
            }
            sig
        })
        .collect();
    compress_row_signatures(&raw)
}

#[inline]
fn entropy_from_counts(counts: &[u64], n: f64) -> f64 {
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Exact joint entropy H(A, B) from per-row discrete states `a[r]` and `b[r]`.
pub fn exact_joint_entropy(a: &[usize], b: &[usize]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len().max(1) as f64;
    let mut map: HashMap<(usize, usize), u64> = HashMap::new();
    for i in 0..a.len() {
        *map.entry((a[i], b[i])).or_insert(0) += 1;
    }
    let mut h = 0.0f64;
    for cnt in map.values() {
        let p = (*cnt as f64) / n;
        h -= p * p.log2();
    }
    h
}

/// Exact mutual information I(A; B) = H(A) + H(B) - H(A, B) in bits.
pub fn exact_mutual_information(a: &[usize], d_a: usize, b: &[usize], d_b: usize) -> (f64, f64, f64) {
    let n = a.len().max(1) as f64;
    let mut ca = vec![0u64; d_a];
    let mut cb = vec![0u64; d_b];
    for i in 0..a.len() {
        ca[a[i]] += 1;
        cb[b[i]] += 1;
    }
    let ha = entropy_from_counts(&ca, n);
    let hb = entropy_from_counts(&cb, n);
    let hab = exact_joint_entropy(a, b);
    let mi = (ha + hb - hab).max(0.0);
    (ha, hb, mi)
}

/// Exact empirical information-theoretic & compositional-error diagnostics for a partition `G`
/// (verifying Lemmas 3.1, 3.2 and Theorem 3.1 directly on data).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QAlignmentInfoStats {
    pub num_rows: usize,
    pub k_min: usize,
    pub num_cells: usize,
    pub cell_entropy_hg_bits: f64,
    pub capacity_ceiling_bits: f64,
    pub d_q: usize,
    pub d_sbar: usize,
    pub d_b: usize,
    pub num_b_cols: usize,
    pub h_yq_bits: f64,
    pub i_yq_g_bits: f64,
    pub i_yq_sbar_bits: f64,
    /// Exact stratification noise overhead H(Y_Q | X_{\bar{S}}) = H(Y_Q) - I(Y_Q; X_{\bar{S}}).
    pub h_yq_given_sbar_bits: f64,
    /// Exact conditional mutual information I(Y_Q; X_{\bar{S}} | G) (0 iff Y_Q _|_ X_{\bar{S}} | G).
    pub i_yq_sbar_given_g_bits: f64,
    /// Exact mutual information of the Tier-1 cell-reconstructed joint distribution I_{hat{P}}(Y_Q; X_{\bar{S}}).
    pub i_hat_yq_sbar_bits: f64,
    pub h_xb_bits: f64,
    pub h_xb_given_g_bits: f64,
    pub i_yq_xb_bits: f64,
    /// Exact joint TV distance delta_Q(G) = TV(P_{Y_Q, X_{\bar{S}}}, hat{P}_{Y_Q, X_{\bar{S}}}).
    pub delta_q_tv: f64,
    /// Exact Lemma 3.1 worst-case unseen intersection error max_{y in Y_Q} 0.5 * TV(P_{1[Y_Q=y], X_{\bar{S}}}, hat{P}).
    pub worst_binary_q_comp_err: f64,
    /// Exact Pinsker achievability upper bound sqrt((ln 2 / 2) * I(Y_Q; X_{\bar{S}} | G)).
    pub pinsker_delta_q_ub: f64,
    /// Worst-case per-column residual Doob variance max_{j in B} V_j(G) on non-Q block B.
    pub block_b_max_col_var: f64,
    /// Mean per-column residual Doob variance on non-Q block B.
    pub block_b_mean_col_var: f64,
    /// Exact sum_{j in B} psi(V_j(G)) upper-bounding H(X_B | G) by Lemma 3.2(2).
    pub block_b_sum_psi_var_bits: f64,
    /// Theorem 3.1 LHS = Phi_{d_Q}(delta_Q) + H(X_B | G).
    pub theorem3_1_lhs_bits: f64,
    /// Theorem 3.1 exact RHS using H(G) = H(X_B) + I(Y_Q; X_{\bar{S}}) - I(Y_Q; X_B) - H(G).
    pub theorem3_1_rhs_hg_bits: f64,
    /// Theorem 3.1 worst-case RHS using capacity ceiling log2 floor(N/k_min).
    pub theorem3_1_rhs_kmin_bits: f64,
}

/// Evaluate all exact information-theoretic and compositional-error quantities of Lemmas 3.1, 3.2
/// and Theorem 3.1 for a concrete cell partition `cells` (each |P_m| >= k_min).
pub fn evaluate_q_alignment_info(
    table: &BitTable,
    cells: &[Vec<usize>],
    k_min: usize,
    yq_states: &[usize],
    d_q: usize,
    sbar_states: &[usize],
    d_sbar: usize,
    block_b_cols: &[usize],
) -> QAlignmentInfoStats {
    let n = table.num_rows;
    let nf = n.max(1) as f64;
    assert_eq!(yq_states.len(), n);
    assert_eq!(sbar_states.len(), n);

    let (xb_states, d_b) = extract_col_tuple_states(table, block_b_cols);

    // Cell assignment vector G[r] = m and cell entropy H(G).
    let mut g_assign = vec![0usize; n];
    let mut g_counts = Vec::with_capacity(cells.len());
    for (cid, members) in cells.iter().enumerate() {
        g_counts.push(members.len() as u64);
        for &r in members {
            g_assign[r] = cid;
        }
    }
    let h_g = entropy_from_counts(&g_counts, nf);
    let max_m = (n / k_min.max(1)).max(1);
    let b_kmin = (max_m as f64).log2();

    // Global entropies and mutual informations.
    let (h_yq, _h_sbar, i_yq_sbar) = exact_mutual_information(yq_states, d_q, sbar_states, d_sbar);
    let (_, h_xb, i_yq_xb) = exact_mutual_information(yq_states, d_q, &xb_states, d_b);
    let (_, _, i_yq_g) = exact_mutual_information(yq_states, d_q, &g_assign, cells.len());
    let h_yq_given_sbar = (h_yq - i_yq_sbar).max(0.0);

    // Per-cell conditional entropies H(X_B | G), I(Y_Q; X_{\bar{S}} | G), and exact reconstructed distribution hat{P}.
    let mut p_true: HashMap<(usize, usize), f64> = HashMap::new();
    let mut p_marg_yq = vec![0.0f64; d_q];
    let mut p_marg_sbar = vec![0.0f64; d_sbar];
    for r in 0..n {
        let q = yq_states[r];
        let s = sbar_states[r];
        *p_true.entry((q, s)).or_insert(0.0) += 1.0 / nf;
        p_marg_yq[q] += 1.0 / nf;
        p_marg_sbar[s] += 1.0 / nf;
    }

    let cell_stats: Vec<(f64, f64, Vec<(usize, f64)>, Vec<(usize, f64)>, Vec<f64>)> = cells
        .par_iter()
        .map(|members| {
            let nm = members.len().max(1) as f64;
            let wm = nm / nf;

            // H(X_B | G = m)
            let mut xb_cnt: HashMap<usize, u64> = HashMap::new();
            let mut q_cnt: HashMap<usize, u64> = HashMap::new();
            let mut s_cnt: HashMap<usize, u64> = HashMap::new();
            let mut qs_cnt: HashMap<(usize, usize), u64> = HashMap::new();
            let mut col_ones = vec![0u64; block_b_cols.len()];

            for &r in members {
                let q = yq_states[r];
                let s = sbar_states[r];
                *xb_cnt.entry(xb_states[r]).or_insert(0) += 1;
                *q_cnt.entry(q).or_insert(0) += 1;
                *s_cnt.entry(s).or_insert(0) += 1;
                *qs_cnt.entry((q, s)).or_insert(0) += 1;
                for (bi, &col) in block_b_cols.iter().enumerate() {
                    if table.get_bit(r, col) {
                        col_ones[bi] += 1;
                    }
                }
            }

            let h_xb_m = entropy_from_counts(&xb_cnt.values().copied().collect::<Vec<_>>(), nm);
            let h_q_m = entropy_from_counts(&q_cnt.values().copied().collect::<Vec<_>>(), nm);
            let h_s_m = entropy_from_counts(&s_cnt.values().copied().collect::<Vec<_>>(), nm);
            let h_qs_m = entropy_from_counts(&qs_cnt.values().copied().collect::<Vec<_>>(), nm);
            let mi_m = (h_q_m + h_s_m - h_qs_m).max(0.0);

            let q_sparse: Vec<(usize, f64)> = q_cnt
                .into_iter()
                .map(|(k, v)| (k, (v as f64) / nm))
                .collect();
            let s_sparse: Vec<(usize, f64)> = s_cnt
                .into_iter()
                .map(|(k, v)| (k, (v as f64) / nm))
                .collect();
            let col_vars: Vec<f64> = col_ones
                .into_iter()
                .map(|cnt| {
                    let p = (cnt as f64) / nm;
                    wm * p * (1.0 - p)
                })
                .collect();

            (wm * h_xb_m, wm * mi_m, q_sparse, s_sparse, col_vars)
        })
        .collect();

    let mut h_xb_given_g = 0.0f64;
    let mut i_yq_sbar_given_g = 0.0f64;
    let mut b_col_vars = vec![0.0f64; block_b_cols.len()];
    let mut p_hat: HashMap<(usize, usize), f64> = HashMap::new();

    for (cid, (whb, wmi, q_sp, s_sp, cv)) in cell_stats.into_iter().enumerate() {
        let wm = (cells[cid].len() as f64) / nf;
        h_xb_given_g += whb;
        i_yq_sbar_given_g += wmi;
        for (bi, v) in cv.into_iter().enumerate() {
            b_col_vars[bi] += v;
        }
        for &(q, pq) in &q_sp {
            let wpq = wm * pq;
            for &(s, ps) in &s_sp {
                *p_hat.entry((q, s)).or_insert(0.0) += wpq * ps;
            }
        }
    }

    // Exact delta_Q = TV(P_{Y_Q, X_{\bar{S}}}, hat{P}_{Y_Q, X_{\bar{S}}}),
    // exact worst binary compositional error max_q sum_s (P(q,s) - hat{P}(q,s))_+,
    // and exact reconstructed mutual information I_{hat{P}}(Y_Q; X_{\bar{S}}).
    let mut delta_q_tv = 0.0f64;
    let mut pos_diff_by_q = vec![0.0f64; d_q];
    for (&(q, s), &pt) in &p_true {
        let ph = p_hat.get(&(q, s)).copied().unwrap_or(0.0);
        if pt > ph {
            let diff = pt - ph;
            delta_q_tv += diff;
            pos_diff_by_q[q] += diff;
        }
    }
    let worst_binary_q_comp_err = pos_diff_by_q.iter().copied().fold(0.0f64, f64::max);

    let mut h_hat_joint = 0.0f64;
    for &ph in p_hat.values() {
        if ph > 1e-15 {
            h_hat_joint -= ph * ph.log2();
        }
    }
    let h_sbar_exact = p_marg_sbar
        .iter()
        .filter(|&&p| p > 1e-15)
        .map(|&p| -p * p.log2())
        .sum::<f64>();
    let i_hat_yq_sbar = (h_yq + h_sbar_exact - h_hat_joint).max(0.0);

    let pinsker_delta_q_ub = (0.5 * std::f64::consts::LN_2 * i_yq_sbar_given_g)
        .max(0.0)
        .sqrt()
        .min(1.0);
    let block_b_max_col_var = b_col_vars.iter().copied().fold(0.0f64, f64::max);
    let block_b_mean_col_var =
        b_col_vars.iter().sum::<f64>() / (block_b_cols.len().max(1) as f64);
    let block_b_sum_psi_var_bits: f64 = b_col_vars.iter().map(|&v| psi_var_to_entropy(v)).sum();

    let theorem3_1_lhs_bits = phi_audenaert(d_q, delta_q_tv) + h_xb_given_g;
    let theorem3_1_rhs_hg_bits = h_xb + i_yq_sbar - i_yq_xb - h_g;
    let theorem3_1_rhs_kmin_bits = h_xb + i_yq_sbar - i_yq_xb - b_kmin;

    QAlignmentInfoStats {
        num_rows: n,
        k_min,
        num_cells: cells.len(),
        cell_entropy_hg_bits: h_g,
        capacity_ceiling_bits: b_kmin,
        d_q,
        d_sbar,
        d_b,
        num_b_cols: block_b_cols.len(),
        h_yq_bits: h_yq,
        i_yq_g_bits: i_yq_g,
        i_yq_sbar_bits: i_yq_sbar,
        h_yq_given_sbar_bits: h_yq_given_sbar,
        i_yq_sbar_given_g_bits: i_yq_sbar_given_g,
        i_hat_yq_sbar_bits: i_hat_yq_sbar,
        h_xb_bits: h_xb,
        h_xb_given_g_bits: h_xb_given_g,
        i_yq_xb_bits: i_yq_xb,
        delta_q_tv,
        worst_binary_q_comp_err,
        pinsker_delta_q_ub,
        block_b_max_col_var,
        block_b_mean_col_var,
        block_b_sum_psi_var_bits,
        theorem3_1_lhs_bits,
        theorem3_1_rhs_hg_bits,
        theorem3_1_rhs_kmin_bits,
    }
}

/// One point along the Theorem 3.1 information-theoretic Pareto converse frontier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoConversePoint {
    pub delta_q_tv: f64,
    pub phi_delta_q_bits: f64,
    /// Lower bound on conditional non-Q entropy H(X_B | G) in bits.
    pub min_h_xb_given_g_bits: f64,
    /// Lower bound on worst-case non-Q column residual variance max_{j in B} V_j(G).
    pub min_max_col_var_b: f64,
    /// Strictly worse non-Q entropy lower bound suffered by naive Q-stratification (H(Y_Q|G) = 0).
    pub naive_stratified_min_h_xb_bits: f64,
    pub naive_stratified_min_max_col_var_b: f64,
}

/// Compute the complete Theorem 3.1 Pareto converse curve across `grid_points` values of `delta_Q`.
pub fn compute_pareto_converse_frontier(
    d_q: usize,
    h_yq_bits: f64,
    i_yq_sbar_bits: f64,
    i_yq_xb_bits: f64,
    h_xb_bits: f64,
    num_b_cols: usize,
    num_rows: usize,
    k_min: usize,
    grid_points: usize,
) -> Vec<ParetoConversePoint> {
    let max_m = (num_rows / k_min.max(1)).max(1);
    let b_kmin = (max_m as f64).log2();
    let cap_deficit = (i_yq_sbar_bits - b_kmin).max(0.0);
    let delta_min = inv_phi_audenaert(d_q, cap_deficit);
    let delta_max = if d_q <= 1 {
        0.0
    } else {
        1.0 - 1.0 / (d_q as f64)
    };

    let nb = num_b_cols.max(1) as f64;
    let naive_h = (h_xb_bits + h_yq_bits - i_yq_xb_bits - b_kmin).max(0.0);
    let naive_var = inv_psi_entropy_to_var(naive_h / nb);

    let pts = grid_points.max(2);
    let mut out = Vec::with_capacity(pts);
    for i in 0..pts {
        let frac = (i as f64) / ((pts - 1) as f64);
        let delta = delta_min + frac * (delta_max - delta_min).max(0.0);
        let phi = phi_audenaert(d_q, delta);
        let min_h = (h_xb_bits + i_yq_sbar_bits - i_yq_xb_bits - b_kmin - phi).max(0.0);
        let min_v = inv_psi_entropy_to_var(min_h / nb);
        out.push(ParetoConversePoint {
            delta_q_tv: delta,
            phi_delta_q_bits: phi,
            min_h_xb_given_g_bits: min_h,
            min_max_col_var_b: min_v,
            naive_stratified_min_h_xb_bits: naive_h,
            naive_stratified_min_max_col_var_b: naive_var,
        });
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct SufficientStatQConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    /// Trade-off weight in [0, 1] between predicting E[Y_Q | X_{\bar{S}}] and general non-Q geometry.
    pub gamma: f64,
    /// If true, Stage 1 greedily purifies the coordinate sufficient-statistic predictors
    /// `phi_hat_q(X_{\bar{S}}) = (Z_{\bar{S}} B_{Q|\bar{S}})_q` (automatically ignoring Q-only noise
    /// where `Var(phi_hat_q) ~ 0`!) before Stage 2 subdivides on `Z_{\bar{S}}`.
    pub stratified_suff: bool,
    /// Dimension of the non-Q PCA sketch Z_{\bar{S}}.
    pub sketch_dim: usize,
    /// Optional OT refinement iterations (0 = fast Doob tree).
    pub ot_refine_iters: usize,
    pub seed: u64,
}

/// Theorem 3.2(1): Sufficient-Statistic Q-Alignment Allocator (`sufficient-stat-q`).
/// Builds a denoised PCA sketch strictly on the non-Q columns `\bar{S} = [C] \ S_Q`
/// (guaranteeing H(G | X_{\bar{S}}) = 0 and ZERO wasted cell capacity on Q-only noise H(Y_Q | X_{\bar{S}})!)
/// and transforms `Z_{\bar{S}}` via the ridge-regularized conditional-expectation metric
/// `M_suff(gamma)` aligned to `phi_hat(X_{\bar{S}}) = E[Y_Q | X_{\bar{S}}]`.
pub fn partition_sufficient_stat_q(
    table: &BitTable,
    q_col_indices: &[usize],
    q_responses: &[Vec<u8>],
    q_weights: &[f64],
    cfg: SufficientStatQConfig,
) -> PartitionResult {
    let n = table.num_rows;
    let c = table.num_cols;
    let q_set: HashSet<usize> = q_col_indices.iter().copied().collect();

    // Mask Q columns to weight 0.0 so the base sketch Z_{\bar{S}} depends STRICTLY on X_{\bar{S}}!
    let mut sbar_col_weights = vec![1.0f64; c];
    for &qc in &q_set {
        if qc < c {
            sbar_col_weights[qc] = 0.0;
        }
    }
    let non_q_count = sbar_col_weights.iter().filter(|&&w| w > 0.0).count();
    let sbar_sketch = compute_weighted_pca_sketch(
        table,
        cfg.sketch_dim.min(non_q_count.max(1)),
        Some(&sbar_col_weights),
        2,
        cfg.seed,
    );

    let d = sbar_sketch.dim;
    let l = q_responses.len();
    let gamma = cfg.gamma.clamp(0.0, 1.0);

    if d == 0 || l == 0 || (!cfg.stratified_suff && gamma <= 0.0) {
        let mut res = partition_doob_tree(
            &sbar_sketch,
            DoobTreeConfig {
                k_min: cfg.k_min,
                max_cells: cfg.max_cells,
                target_sketch_mse: None,
            },
        );
        res.diagnostics.method = format!("sufficient-stat-q(gamma={gamma:.2})");
        return res;
    }

    // Compute exact Gram Z_{\bar{S}}^T Z_{\bar{S}} (d x d) and cross-moment Z_{\bar{S}}^T Y_Q (d x L).
    let q_means: Vec<f64> = q_responses
        .par_iter()
        .map(|qv| qv.iter().map(|&b| b as u64).sum::<u64>() as f64 / (n.max(1) as f64))
        .collect();

    let chunk = 4096usize;
    let num_chunks = n.div_ceil(chunk);
    let (mut ztz, zty) = (0..num_chunks)
        .into_par_iter()
        .map(|cidx| {
            let s = cidx * chunk;
            let e = ((cidx + 1) * chunk).min(n);
            let mut loc_g = vec![0.0f64; d * d];
            let mut loc_c = vec![0.0f64; d * l];
            for i in s..e {
                let zr = sbar_sketch.row(i);
                for a in 0..d {
                    let za = zr[a] as f64;
                    let g_row = &mut loc_g[a * d..(a + 1) * d];
                    for b in a..d {
                        g_row[b] += za * (zr[b] as f64);
                    }
                    let c_row = &mut loc_c[a * l..(a + 1) * l];
                    for q in 0..l {
                        c_row[q] += za * (q_responses[q][i] as f64 - q_means[q]);
                    }
                }
            }
            (loc_g, loc_c)
        })
        .reduce(
            || (vec![0.0f64; d * d], vec![0.0f64; d * l]),
            |(mut g1, mut c1), (g2, c2)| {
                for (x, y) in g1.iter_mut().zip(g2.iter()) {
                    *x += *y;
                }
                for (x, y) in c1.iter_mut().zip(c2.iter()) {
                    *x += *y;
                }
                (g1, c1)
            },
        );
    for a in 0..d {
        for b in (a + 1)..d {
            ztz[b * d + a] = ztz[a * d + b];
        }
    }

    let (z_evals, z_evecs) = jacobi_symmetric_eigen(&ztz, d);
    let total_z_var: f64 = z_evals.iter().map(|&ev| ev.max(0.0)).sum::<f64>().max(1e-12);
    let ridge = 0.02 * (total_z_var / (d as f64));

    let mut vt_zty = vec![0.0f64; d * l];
    for a in 0..d {
        let inv_ev = 1.0 / (z_evals[a].max(0.0) + ridge);
        for q in 0..l {
            let mut acc = 0.0f64;
            for r in 0..d {
                acc += z_evecs[r * d + a] * zty[r * l + q];
            }
            vt_zty[a * l + q] = acc * inv_ev;
        }
    }
    let mut b_q = vec![0.0f64; d * l];
    for r in 0..d {
        for q in 0..l {
            let mut acc = 0.0f64;
            for a in 0..d {
                acc += z_evecs[r * d + a] * vt_zty[a * l + q];
            }
            b_q[r * l + q] = acc;
        }
    }

    // Mode 1: Coordinate-aligned sufficient-statistic stratification (`stratified_suff == true`).
    // Evaluates predicted coordinates `phi_hat[q][i] = (Z_{\bar{S}} B_{Q|\bar{S}})[i, q]` strictly from X_{\bar{S}},
    // splits along the coordinate with highest variance reduction on phi_hat (ignoring Q-only noise where
    // Var(phi_hat_q) ~ 0!), and once phi_hat is purified, subdivides remaining cells >= 2*k_min on Z_{\bar{S}}.
    if cfg.stratified_suff {
        let max_cells = cfg
            .max_cells
            .unwrap_or(n / cfg.k_min)
            .min(n / cfg.k_min)
            .max(1);

        // Compute predicted sufficient-statistic coordinates phi_hat[q][row] in parallel.
        let phi_hat: Vec<Vec<f32>> = (0..l)
            .into_par_iter()
            .map(|q| {
                let mut col_b = vec![0.0f32; d];
                for a in 0..d {
                    col_b[a] = b_q[a * l + q] as f32;
                }
                (0..n)
                    .map(|i| {
                        let zr = sbar_sketch.row(i);
                        let mut acc = 0.0f32;
                        for a in 0..d {
                            acc += zr[a] * col_b[a];
                        }
                        acc
                    })
                    .collect()
            })
            .collect();

        // Filter to informative coordinates whose predicted R^2 (variance of phi_hat_q relative to q_var) > 0.01.
        let active_q: Vec<usize> = (0..l)
            .filter(|&q| {
                let pv = q_means[q] * (1.0 - q_means[q]);
                if pv <= 1e-9 {
                    return false;
                }
                let mean_phi: f64 = phi_hat[q].iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
                let var_phi: f64 = phi_hat[q]
                    .iter()
                    .map(|&v| {
                        let dv = v as f64 - mean_phi;
                        dv * dv
                    })
                    .sum::<f64>()
                    / (n as f64);
                (var_phi / pv) > 0.01
            })
            .collect();

        let phi_total_sse: f64 = active_q
            .iter()
            .map(|&q| {
                let mean_phi: f64 = phi_hat[q].iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
                let sse: f64 = phi_hat[q]
                    .iter()
                    .map(|&v| {
                        let dv = v as f64 - mean_phi;
                        dv * dv
                    })
                    .sum();
                q_weights[q] * sse
            })
            .sum::<f64>()
            .max(1e-12);
        let (base_total_sse, _) = crate::partition::evaluate_partition_sketch_metrics(
            &sbar_sketch,
            &[(0..n).collect()],
        );
        let base_norm = base_total_sse.max(1e-12);

        #[derive(Clone)]
        struct SuffCand {
            score: f64,
            cell_idx: usize,
            split_offset: usize,
        }
        impl PartialEq for SuffCand {
            fn eq(&self, other: &Self) -> bool {
                self.score == other.score && self.cell_idx == other.cell_idx
            }
        }
        impl Eq for SuffCand {}
        impl PartialOrd for SuffCand {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for SuffCand {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.cell_idx.cmp(&self.cell_idx))
            }
        }

        // Evaluate best split on a cell: if any informative sufficient-statistic coordinate has nontrivial
        // feasible split gain (> 1e-4 of phi_total_sse / max_cells), split on the best coordinate of phi_hat
        // (sorting members in place); otherwise fall back to non-Q Doob PC split on sbar_sketch!
        let eval_suff_cell = |cell_idx: usize, members: &mut [usize]| -> Option<SuffCand> {
            let nm = members.len();
            if nm < 2 * cfg.k_min {
                return None;
            }
            let lo_cut = cfg.k_min;
            let hi_cut = nm - cfg.k_min;
            let step = ((hi_cut - lo_cut) / 64).max(1);

            let mut best_q_gain = 0.0f64;
            let mut best_q_idx = usize::MAX;
            let mut best_q_cut = lo_cut;

            for &q in &active_q {
                let pv = &phi_hat[q];
                // Quick variance check on cell before sorting.
                let mut sum = 0.0f64;
                let mut sum_sq = 0.0f64;
                for &r in members.iter() {
                    let v = pv[r] as f64;
                    sum += v;
                    sum_sq += v * v;
                }
                let cell_sse = (sum_sq - sum * sum / (nm as f64)).max(0.0);
                if q_weights[q] * cell_sse <= 1e-4 * (phi_total_sse / (max_cells as f64)) {
                    continue;
                }
                let mut keyed: Vec<(f32, usize)> =
                    members.iter().map(|&r| (pv[r], r)).collect();
                keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

                let base_term = (sum * sum) / (nm as f64);
                let mean_phi = sum / (nm as f64);
                // Always include the exact mean-crossing index (optimal for binary/bimodal predictors!)
                // plus an evenly spaced grid inside [lo_cut, hi_cut].
                let cross_pos = keyed
                    .partition_point(|&(v, _)| (v as f64) < mean_phi)
                    .clamp(lo_cut, hi_cut);
                let mut cand_cuts = Vec::with_capacity(68);
                let mut p_iter = lo_cut;
                loop {
                    cand_cuts.push(p_iter);
                    if p_iter >= hi_cut {
                        break;
                    }
                    p_iter = (p_iter + step).min(hi_cut);
                }
                cand_cuts.push(cross_pos);
                cand_cuts.push((nm / 2).clamp(lo_cut, hi_cut));
                cand_cuts.sort_unstable();
                cand_cuts.dedup();

                let mut left_sum = 0.0f64;
                let mut prev_pos = 0usize;
                for &pos in &cand_cuts {
                    for i in prev_pos..pos {
                        left_sum += keyed[i].0 as f64;
                    }
                    prev_pos = pos;
                    let nl = pos as f64;
                    let nr = (nm - pos) as f64;
                    let rs = sum - left_sum;
                    let g = q_weights[q]
                        * ((left_sum * left_sum) / nl + (rs * rs) / nr - base_term).max(0.0);
                    if g > best_q_gain {
                        best_q_gain = g;
                        best_q_idx = q;
                        best_q_cut = pos;
                    }
                }
            }

            if best_q_idx != usize::MAX
                && best_q_gain > 1e-4 * (phi_total_sse / (max_cells as f64))
            {
                let pv = &phi_hat[best_q_idx];
                members.sort_unstable_by(|&a, &b| pv[a].total_cmp(&pv[b]));
                return Some(SuffCand {
                    score: 10.0 + best_q_gain / phi_total_sse,
                    cell_idx,
                    split_offset: best_q_cut,
                });
            }

            crate::partition::evaluate_and_sort_cell_split(&sbar_sketch, members, cfg.k_min)
                .map(|(b_gain, off)| SuffCand {
                    score: b_gain / base_norm,
                    cell_idx,
                    split_offset: off,
                })
        };

        let mut cells: Vec<Vec<usize>> = vec![(0..n).collect()];
        let mut heap = std::collections::BinaryHeap::new();
        if let Some(c) = eval_suff_cell(0, &mut cells[0]) {
            heap.push(c);
        }

        while cells.len() < max_cells && !heap.is_empty() {
            let budget = max_cells - cells.len();
            let batch_size = budget.min(32).min(heap.len());
            let mut batch = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                if let Some(cand) = heap.pop() {
                    batch.push(cand);
                }
            }
            if batch.is_empty() {
                break;
            }
            let mut child_slices: Vec<(usize, Vec<usize>)> = Vec::with_capacity(batch.len() * 2);
            for cand in batch {
                let mut left = std::mem::take(&mut cells[cand.cell_idx]);
                let right = left.split_off(cand.split_offset);
                let right_idx = cells.len();
                cells.push(Vec::new());
                child_slices.push((cand.cell_idx, left));
                child_slices.push((right_idx, right));
            }
            let evaluated: Vec<(usize, Vec<usize>, Option<SuffCand>)> = child_slices
                .into_par_iter()
                .map(|(cidx, mut members)| {
                    let next = eval_suff_cell(cidx, &mut members);
                    (cidx, members, next)
                })
                .collect();
            for (cidx, members, next) in evaluated {
                cells[cidx] = members;
                if let Some(c) = next {
                    heap.push(c);
                }
            }
        }

        let (sse, max_radius) =
            crate::partition::evaluate_partition_sketch_metrics(&sbar_sketch, &cells);
        let min_sz = cells.iter().map(|c| c.len()).min().unwrap_or(0);
        let max_sz = cells.iter().map(|c| c.len()).max().unwrap_or(0);
        return PartitionResult {
            diagnostics: crate::partition::PartitionDiagnostics {
                method: "sufficient-stat-q-stratified".to_string(),
                num_cells: cells.len(),
                min_cell_size: min_sz,
                max_cell_size: max_sz,
                sketch_primal_sse: sse,
                sketch_dual_lb: None,
                duality_gap_abs: None,
                duality_gap_rel: None,
                max_cell_radius: max_radius,
                mwu_rounds_max_bound: vec![],
            },
            cells,
        };
    }

    // Mode 2: Continuous Mahalanobis sufficient-statistic metric strictly on Z_{\bar{S}}.
    let aligned_sketch = {
        let mut g_q = vec![0.0f64; d * d];
        for a in 0..d {
            for b in a..d {
                let mut acc = 0.0f64;
                for q in 0..l {
                    acc += q_weights[q] * b_q[a * l + q] * b_q[b * l + q];
                }
                g_q[a * d + b] = acc;
                g_q[b * d + a] = acc;
            }
        }
        let mut tr_gq = 0.0f64;
        for a in 0..d {
            for b in 0..d {
                tr_gq += ztz[a * d + b] * g_q[b * d + a];
            }
        }
        let tr_gq = tr_gq.max(1e-12);

        let mut m_mat = vec![0.0f64; d * d];
        let base_coef = (1.0 - gamma) / total_z_var;
        let q_coef = gamma / tr_gq;
        for a in 0..d {
            for b in 0..d {
                let mut val = q_coef * g_q[a * d + b];
                if a == b {
                    val += base_coef;
                }
                m_mat[a * d + b] = val;
            }
        }

        let (m_evals, m_evecs) = jacobi_symmetric_eigen(&m_mat, d);
        let mut t_mat = vec![0.0f32; d * d];
        for a in 0..d {
            for b in 0..d {
                let mut acc = 0.0f64;
                for k in 0..d {
                    let s = m_evals[k].max(0.0).sqrt();
                    acc += m_evecs[a * d + k] * s * m_evecs[b * d + k];
                }
                t_mat[a * d + b] = acc as f32;
            }
        }

        let mut data = vec![0.0f32; n * d];
        data.par_chunks_mut(d).enumerate().for_each(|(i, out)| {
            let zr = sbar_sketch.row(i);
            for b in 0..d {
                let mut acc = 0.0f32;
                for a in 0..d {
                    acc += zr[a] * t_mat[a * d + b];
                }
                out[b] = acc;
            }
        });

        RowSketch {
            num_rows: n,
            dim: d,
            data,
            singular_values: sbar_sketch.singular_values,
            captured_variance_ratio: sbar_sketch.captured_variance_ratio,
        }
    };

    let mut res = if cfg.ot_refine_iters > 0 {
        partition_ot_avg(
            &aligned_sketch,
            OtAvgConfig {
                k_min: cfg.k_min,
                max_cells: cfg.max_cells,
                lloyd_iters: cfg.ot_refine_iters,
                dual_iters: 12,
                seed: cfg.seed,
            },
        )
    } else {
        partition_doob_tree(
            &aligned_sketch,
            DoobTreeConfig {
                k_min: cfg.k_min,
                max_cells: cfg.max_cells,
                target_sketch_mse: None,
            },
        )
    };
    res.diagnostics.method = format!("sufficient-stat-q(gamma={gamma:.2})");
    res
}
