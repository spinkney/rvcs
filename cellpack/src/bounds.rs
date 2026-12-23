use serde::{Deserialize, Serialize};

use crate::cell::CellTable;

/// Deterministic accuracy certificates computed solely from the compressed `CellTable` (Theorems 1-3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalCertificate {
    pub total_variance: f64,
    pub between_cell_energy: f64,
    pub within_cell_residual_var: f64,
    pub doob_conservation_err: f64,
    pub explained_variance_fraction: f64,
    pub mean_col_residual_var: f64,
    pub max_col_residual_var: f64,
    pub top2_col_residual_vars: (f64, f64),
    /// Theorem 1: exact 1-way bound (0 for exact f32, 2^{-(b+1)} for b-bit dyadic quantization).
    pub tier1_1way_bound: f64,
    /// Theorem 2: universal deterministic worst-case bound over ALL C*(C-1)/2 2-way conjunctions.
    pub tier1_universal_2way_bound: f64,
    /// Theorem 2: universal deterministic worst-case bound over ALL 3-way conjunctions.
    pub tier1_universal_3way_bound: f64,
    /// Theorem 2: universal deterministic worst-case bound over ALL 4-way conjunctions.
    pub tier1_universal_4way_bound: f64,
    /// Theorem 3: universal Tier 2 2-way conjunction bound (when Tier 2 factors are present).
    pub tier2_universal_2way_bound: Option<f64>,
    /// Theorem 3: universal Tier 2 bilinear spectral norm bound sup_{||u||=||v||=1} |u^T (M2 - M2_hat) v|.
    pub tier2_bilinear_spectral_ub: Option<f64>,
    pub tier2_bilinear_spectral_est: Option<f64>,
    /// Exact per-column residual Doob variance V_c = E[Var(X_c | G)].
    #[serde(skip)]
    pub col_residual_vars: Vec<f64>,
}

/// Exact deterministic interval `[estimate - lower_slack, estimate + upper_slack]` for one query.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QueryInterval {
    pub estimate: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub max_abs_bound: f64,
}

#[inline]
fn max_bernoulli_var_in_interval(lo: f64, hi: f64) -> f64 {
    if lo <= 0.5 && hi >= 0.5 {
        0.25
    } else {
        (lo * (1.0 - lo)).max(hi * (1.0 - hi)).max(0.0)
    }
}

/// Compute global deterministic certificates (Theorems 1-3) directly from `CellTable`.
/// Note: when `quant_mode` is `DyadicBits(b)`, quantization error slack `delta_q = 2^{-(b+1)}`
/// is propagated conservatively so every bound remains sound relative to the unquantized ground truth.
pub fn compute_global_certificate(ct: &CellTable) -> GlobalCertificate {
    let n = ct.num_rows.max(1) as f64;
    let c = ct.num_cols;
    let dq = ct.quant_mode.max_entry_error();

    let mut global_means = vec![0.0f64; c];
    let mut within_var_exact_from_means = vec![0.0f64; c];
    let mut within_var_sound = vec![0.0f64; c];
    let mut between_energy = vec![0.0f64; c];

    for cell in &ct.cells {
        let w = (cell.count as f64) / n;
        for j in 0..c {
            let p = cell.means[j] as f64;
            global_means[j] += w * p;
            within_var_exact_from_means[j] += w * p * (1.0 - p);
            let (lo, hi) = ct.quant_mode.entry_interval(p);
            within_var_sound[j] += w * max_bernoulli_var_in_interval(lo, hi);
        }
    }

    for cell in &ct.cells {
        let w = (cell.count as f64) / n;
        for j in 0..c {
            let diff = (cell.means[j] as f64) - global_means[j];
            between_energy[j] += w * diff * diff;
        }
    }

    let total_variance: f64 = global_means.iter().map(|&p| p * (1.0 - p)).sum();
    let between_cell_energy: f64 = between_energy.iter().sum();
    let within_cell_residual_var: f64 = within_var_exact_from_means.iter().sum();
    let doob_conservation_err = (total_variance - (between_cell_energy + within_cell_residual_var)).abs();
    let explained_variance_fraction = if total_variance > 1e-12 {
        (between_cell_energy / total_variance).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut sorted_sound = within_var_sound.clone();
    sorted_sound.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    let v1 = sorted_sound.first().copied().unwrap_or(0.0);
    let v2 = sorted_sound.get(1).copied().unwrap_or(0.0);
    let v3 = sorted_sound.get(2).copied().unwrap_or(0.0);

    let mean_col_residual_var = within_cell_residual_var / (c.max(1) as f64);
    let max_col_residual_var = within_var_exact_from_means
        .iter()
        .copied()
        .fold(0.0f64, f64::max);

    let tier1_1way_bound = dq;
    let tier1_universal_2way_bound = (v1 * v2).sqrt() + 2.0 * dq;
    let tier1_universal_3way_bound = 0.5 * (v1.sqrt() + v2.sqrt()) + 3.0 * dq;
    let tier1_universal_4way_bound = 0.5 * (v1.sqrt() + v2.sqrt() + v3.sqrt()) + 4.0 * dq;

    // Tier 2 certificates (if any cell has Tier 2 factors).
    let has_tier2 = ct.cells.iter().any(|cell| cell.tier2.is_some());
    let (tier2_universal_2way_bound, tier2_bilinear_spectral_ub, tier2_bilinear_spectral_est) =
        if has_tier2 {
            let mut res_var = vec![0.0f64; c];
            let mut max_q_pair_slack = 0.0f64;
            let mut spec_ub = 0.0f64;
            let mut spec_est = 0.0f64;
            for cell in &ct.cells {
                let w = (cell.count as f64) / n;
                if let Some(ref t2) = cell.tier2 {
                    let mut max_e = 0.0f64;
                    let mut max_n = 0.0f64;
                    for j in 0..c {
                        res_var[j] += w * (t2.residual_col_var[j] as f64);
                        max_e = max_e.max(t2.u_quant_err[j] as f64);
                        max_n = max_n.max(t2.u_norm[j] as f64);
                    }
                    max_q_pair_slack += w * (2.0 * max_e * max_n + max_e * max_e);
                    spec_ub += w * (t2.tail_eigenvalue_ub + t2.quant_spectral_slack);
                    spec_est += w * (t2.tail_eigenvalue_est + t2.quant_spectral_slack);
                } else {
                    let mut cell_tr = 0.0f64;
                    for j in 0..c {
                        let p = cell.means[j] as f64;
                        let lo = (p - dq).max(0.0);
                        let hi = (p + dq).min(1.0);
                        let v = max_bernoulli_var_in_interval(lo, hi);
                        res_var[j] += w * v;
                        cell_tr += v;
                    }
                    spec_ub += w * cell_tr;
                    spec_est += w * cell_tr;
                }
            }
            let mut sorted_r = res_var;
            sorted_r.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let r1 = sorted_r.first().copied().unwrap_or(0.0);
            let r2 = sorted_r.get(1).copied().unwrap_or(0.0);
            let u2 = (r1 * r2).sqrt() + max_q_pair_slack + 2.0 * dq;
            (Some(u2), Some(spec_ub + 2.0 * dq), Some(spec_est + 2.0 * dq))
        } else {
            (None, None, None)
        };

    GlobalCertificate {
        total_variance,
        between_cell_energy,
        within_cell_residual_var,
        doob_conservation_err,
        explained_variance_fraction,
        mean_col_residual_var,
        max_col_residual_var,
        top2_col_residual_vars: (v1, v2),
        tier1_1way_bound,
        tier1_universal_2way_bound,
        tier1_universal_3way_bound,
        tier1_universal_4way_bound,
        tier2_universal_2way_bound,
        tier2_bilinear_spectral_ub,
        tier2_bilinear_spectral_est,
        col_residual_vars: within_var_exact_from_means,
    }
}

/// Exact Tier 1 Fréchet-Hoeffding + telescoping deterministic interval for a k-way binary conjunction
/// `prod_{t=1}^k P_t` where each predicate is `(col_idx, negated)`.
/// Uses exact zero/one pure-cell intervals so cells outside a pure geography/stratum contribute zero slack.
pub fn tier1_conjunction_interval(ct: &CellTable, predicates: &[(usize, bool)]) -> QueryInterval {
    let n = ct.num_rows.max(1) as f64;
    let k = predicates.len();
    if k == 0 {
        return QueryInterval {
            estimate: 1.0,
            lower_bound: 1.0,
            upper_bound: 1.0,
            max_abs_bound: 0.0,
        };
    }

    let mut est = 0.0f64;
    let mut lo_total = 0.0f64;
    let mut hi_total = 0.0f64;
    let mut probs = Vec::with_capacity(k);
    let mut intervals = Vec::with_capacity(k);

    for cell in &ct.cells {
        let w = (cell.count as f64) / n;
        probs.clear();
        intervals.clear();
        for &(col, neg) in predicates {
            let raw = cell.means[col] as f64;
            let (raw_lo, raw_hi) = ct.quant_mode.entry_interval(raw);
            if neg {
                probs.push(1.0 - raw);
                intervals.push((1.0 - raw_hi, 1.0 - raw_lo));
            } else {
                probs.push(raw);
                intervals.push((raw_lo, raw_hi));
            }
        }

        let prod: f64 = probs.iter().product();
        est += w * prod;

        // Sound Fréchet-Hoeffding bounds using per-entry exact-zero/one intervals.
        let mut frechet_hi = 1.0f64;
        let mut sum_one_minus_lo = 0.0f64;
        for &(p_lo, p_hi) in &intervals {
            frechet_hi = frechet_hi.min(p_hi);
            sum_one_minus_lo += 1.0 - p_lo;
        }
        let frechet_lo = (1.0 - sum_one_minus_lo).max(0.0);

        // For k >= 3, intersect Fréchet with sound Cauchy-Schwarz telescoping bound.
        let (cell_lo, cell_hi) = if k <= 2 || frechet_hi <= 0.0 {
            (frechet_lo, frechet_hi)
        } else {
            let mut ordered: Vec<(f64, f64, f64)> = intervals
                .iter()
                .zip(probs.iter())
                .map(|(&(p_lo, p_hi), &p)| {
                    let v = max_bernoulli_var_in_interval(p_lo, p_hi);
                    let entry_dq = (p - p_lo).max(p_hi - p);
                    (p_hi, v, entry_dq)
                })
                .collect();
            ordered.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut prefix_hi = 1.0f64;
            let mut cs_err: f64 = ordered.iter().map(|x| x.2).sum();
            for t in 0..(k - 1) {
                let mut suffix_min_hi = 1.0f64;
                for j in (t + 1)..k {
                    suffix_min_hi = suffix_min_hi.min(ordered[j].0);
                }
                let rem_var_ub = suffix_min_hi.min(0.25);
                cs_err += prefix_hi * (ordered[t].1 * rem_var_ub).sqrt();
                prefix_hi *= ordered[t].0;
            }
            (
                frechet_lo.max((prod - cs_err).max(0.0)),
                frechet_hi.min((prod + cs_err).min(1.0)),
            )
        };

        lo_total += w * cell_lo;
        hi_total += w * cell_hi;
    }

    let max_abs_bound = (est - lo_total).max(hi_total - est).max(0.0);
    QueryInterval {
        estimate: est,
        lower_bound: lo_total,
        upper_bound: hi_total,
        max_abs_bound,
    }
}

/// Tier 2 covariance-corrected 2-way conjunction estimate and exact sound interval (Theorem 3).
pub fn tier2_pair_interval(
    ct: &CellTable,
    p1: (usize, bool),
    p2: (usize, bool),
) -> QueryInterval {
    let n = ct.num_rows.max(1) as f64;
    let sign = if p1.1 == p2.1 { 1.0 } else { -1.0 };

    let mut est = 0.0f64;
    let mut lo_total = 0.0f64;
    let mut hi_total = 0.0f64;

    for cell in &ct.cells {
        let w = (cell.count as f64) / n;
        let raw1 = cell.means[p1.0] as f64;
        let raw2 = cell.means[p2.0] as f64;
        let (r1_lo, r1_hi) = ct.quant_mode.entry_interval(raw1);
        let (r2_lo, r2_hi) = ct.quant_mode.entry_interval(raw2);
        let (a, a_lo, a_hi) = if p1.1 {
            (1.0 - raw1, 1.0 - r1_hi, 1.0 - r1_lo)
        } else {
            (raw1, r1_lo, r1_hi)
        };
        let (b, b_lo, b_hi) = if p2.1 {
            (1.0 - raw2, 1.0 - r2_hi, 1.0 - r2_lo)
        } else {
            (raw2, r2_lo, r2_hi)
        };

        let frechet_lo = (a_lo + b_lo - 1.0).max(0.0);
        let frechet_hi = a_hi.min(b_hi);
        let prod_lo = a_lo * b_lo;
        let prod_hi = a_hi * b_hi;

        if let Some(ref t2) = cell.tier2 {
            let cov = sign * t2.cov_approx(ct.num_cols, p1.0, p2.0);
            let cell_est = (a * b + cov).clamp(frechet_lo, frechet_hi);
            let cov_err = t2.pair_error_bound(p1.0, p2.0);
            let c_lo = (prod_lo + cov - cov_err).max(frechet_lo);
            let c_hi = (prod_hi + cov + cov_err).min(frechet_hi);
            est += w * cell_est;
            lo_total += w * c_lo.min(cell_est);
            hi_total += w * c_hi.max(cell_est);
        } else {
            est += w * (a * b);
            lo_total += w * frechet_lo;
            hi_total += w * frechet_hi;
        }
    }

    let max_abs_bound = (est - lo_total).max(hi_total - est).max(0.0);
    QueryInterval {
        estimate: est,
        lower_bound: lo_total,
        upper_bound: hi_total,
        max_abs_bound,
    }
}

/// Deterministic interval for conditional mean `AVG(target | P_1 ^ ... ^ P_k)` numerator
/// `E[Y * prod P_t]` where `Y in [0, 1]` is continuous target `target_idx`.
pub fn tier1_target_conjunction_interval(
    ct: &CellTable,
    target_idx: usize,
    predicates: &[(usize, bool)],
) -> QueryInterval {
    let n = ct.num_rows.max(1) as f64;
    let k = predicates.len();

    let mut est = 0.0f64;
    let mut lo_total = 0.0f64;
    let mut hi_total = 0.0f64;

    for cell in &ct.cells {
        let w = (cell.count as f64) / n;
        let y_mu = cell.target_means[target_idx] as f64;
        let y_var = cell.target_vars[target_idx] as f64;
        let (y_lo, y_hi) = ct.quant_mode.entry_interval(y_mu);
        let y_dq = (y_mu - y_lo).max(y_hi - y_mu);

        let mut p_prod = 1.0f64;
        let mut p_min_hi = 1.0f64;
        let mut sum_one_minus_lo = 0.0f64;
        let mut p_var_sum_sqrt = 0.0f64;
        let mut sum_p_dq = 0.0f64;
        for &(col, neg) in predicates {
            let raw = cell.means[col] as f64;
            let (raw_lo, raw_hi) = ct.quant_mode.entry_interval(raw);
            let (p, p_lo, p_hi) = if neg {
                (1.0 - raw, 1.0 - raw_hi, 1.0 - raw_lo)
            } else {
                (raw, raw_lo, raw_hi)
            };
            p_prod *= p;
            p_min_hi = p_min_hi.min(p_hi);
            sum_one_minus_lo += 1.0 - p_lo;
            p_var_sum_sqrt += max_bernoulli_var_in_interval(p_lo, p_hi).sqrt();
            sum_p_dq += (p - p_lo).max(p_hi - p);
        }
        let p_frechet_lo = (1.0 - sum_one_minus_lo).max(0.0);
        let p_frechet_hi = p_min_hi;

        let q_err = if k <= 1 {
            sum_p_dq
        } else {
            let f_gap = (p_frechet_hi - p_prod).max(p_prod - p_frechet_lo);
            f_gap.min(0.5 * p_var_sum_sqrt + sum_p_dq)
        };
        let cov_err = (y_var * p_frechet_hi.min(0.25)).max(0.0).sqrt();
        let total_err = y_hi * q_err + y_dq * p_frechet_hi + cov_err;

        let cell_est = y_mu * p_prod;
        let cell_lo = (cell_est - total_err).max((y_lo + p_frechet_lo - 1.0).max(0.0));
        let cell_hi = (cell_est + total_err).min(y_hi.min(p_frechet_hi));

        est += w * cell_est;
        lo_total += w * cell_lo;
        hi_total += w * cell_hi;
    }

    let max_abs_bound = (est - lo_total).max(hi_total - est).max(0.0);
    QueryInterval {
        estimate: est,
        lower_bound: lo_total,
        upper_bound: hi_total,
        max_abs_bound,
    }
}
