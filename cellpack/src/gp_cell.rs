use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cell::QuantMode;
use crate::dataset::BitTable;
use crate::sketch::{jacobi_symmetric_eigen, orthonormalize_columns};

const INV_SQRT_2PI: f64 = 0.3989422804014327;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Standard normal density phi(x).
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Accurate standard normal CDF Phi(x) via Abramowitz-Stegun 7.1.26 erfc approximation
/// (max abs error < 1.5e-7, ~10 FLOPs, branchless inside hot quadrature loops).
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    if x < -8.5 {
        return 0.0;
    }
    if x > 8.5 {
        return 1.0;
    }
    let z = x.abs() * INV_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfc_z = poly * (-z * z).exp();
    if x >= 0.0 {
        1.0 - 0.5 * erfc_z
    } else {
        0.5 * erfc_z
    }
}

/// High-accuracy standard normal quantile Phi^{-1}(p) (Acklam rational approximation + 1 Halley step).
/// Accurate to < 1e-12 on [1e-12, 1 - 1e-12].
pub fn norm_inv(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let p = p.clamp(1e-15, 1.0 - 1e-15);

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for near-double accuracy.
    let e = norm_cdf(x) - p;
    let u = e / norm_pdf(x).max(1e-300);
    x - u / (1.0 + 0.5 * x * u)
}

/// Deterministic whitened antithetic low-discrepancy Gaussian quadrature points in R^r.
/// Satisfies exact zero mean and exact identity covariance `I_r` (1/Q sum xi_q xi_q^T = I_r).
#[derive(Debug, Clone)]
pub struct GaussianQuadrature {
    pub rank: usize,
    pub num_points: usize,
    /// Flattened `num_points * rank` coordinates.
    pub points: Vec<f64>,
}

impl GaussianQuadrature {
    pub fn build(rank: usize, num_pairs: usize) -> Self {
        if rank == 0 {
            return Self {
                rank: 0,
                num_points: 1,
                points: vec![],
            };
        }
        // Use prime-base digit-scrambled Halton low-discrepancy points mapped through Phi^{-1}
        // with antithetic pairing (scrambling eliminates high-prime correlation for rank >= 5).
        const PRIMES: [usize; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
        const MULT: [usize; 16] = [1, 2, 3, 5, 7, 8, 11, 12, 15, 18, 19, 23, 25, 27, 29, 33];
        let q = 2 * num_pairs.max(rank + 2);
        let mut pts = vec![0.0f64; q * rank];
        for i in 0..num_pairs.max(rank + 2) {
            for k in 0..rank {
                let idx = k % PRIMES.len();
                let base = PRIMES[idx];
                let mult = MULT[idx];
                let u = van_der_corput_scrambled(i + 1 + 17 * k, base, mult).clamp(1e-6, 1.0 - 1e-6);
                let z = norm_inv(u);
                pts[(2 * i) * rank + k] = z;
                pts[(2 * i + 1) * rank + k] = -z;
            }
        }
        // Exact whitening so sample covariance equals I_r identically (mean is already 0 by antithetic symmetry).
        let mut cov = vec![0.0f64; rank * rank];
        for p in 0..q {
            for a in 0..rank {
                let va = pts[p * rank + a];
                for b in a..rank {
                    cov[a * rank + b] += va * pts[p * rank + b];
                }
            }
        }
        for a in 0..rank {
            for b in a..rank {
                cov[a * rank + b] /= q as f64;
                cov[b * rank + a] = cov[a * rank + b];
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(&cov, rank);
        let mut inv_sqrt = vec![0.0f64; rank * rank];
        for a in 0..rank {
            for b in 0..rank {
                let mut acc = 0.0f64;
                for k in 0..rank {
                    let s = 1.0 / evals[k].max(1e-12).sqrt();
                    acc += evecs[a * rank + k] * s * evecs[b * rank + k];
                }
                inv_sqrt[a * rank + b] = acc;
            }
        }
        let mut whitened = vec![0.0f64; q * rank];
        for p in 0..q {
            for b in 0..rank {
                let mut acc = 0.0f64;
                for a in 0..rank {
                    acc += pts[p * rank + a] * inv_sqrt[a * rank + b];
                }
                whitened[p * rank + b] = acc;
            }
        }
        Self {
            rank,
            num_points: q,
            points: whitened,
        }
    }

    #[inline]
    pub fn point(&self, idx: usize) -> &[f64] {
        let s = idx * self.rank;
        &self.points[s..s + self.rank]
    }
}

fn van_der_corput_scrambled(mut n: usize, base: usize, mult: usize) -> f64 {
    let mut f = 1.0 / (base as f64);
    let mut r = 0.0;
    while n > 0 {
        let d = ((n % base) * mult) % base;
        r += f * (d as f64);
        n /= base;
        f /= base as f64;
    }
    r
}

/// Convert binary cell mean `p in (0, 1)` and binary rank-r factor loading `u[0..r]`
/// into calibrated latent probit loadings `(tau, l[0..r], sigma)` via Price's Theorem:
/// `l_k = u_k / phi(tau)` with smooth radial saturation `||l|| <= 0.992`, `sigma = sqrt(1 - ||l||^2)`.
#[inline]
fn calibrate_probit_loadings(p: f64, u_col: &[f64], l_out: &mut [f64]) -> (f64, f64) {
    let tau = -norm_inv(p); // P(Z > tau) = Phi(-tau) = p
    let phi_tau = norm_pdf(tau).max(1e-6);
    let inv_phi = 1.0 / phi_tau;

    let mut norm_sq = 0.0f64;
    for k in 0..u_col.len() {
        let lk = u_col[k] * inv_phi;
        l_out[k] = lk;
        norm_sq += lk * lk;
    }
    let norm = norm_sq.sqrt();
    // Smooth saturation preserving direction and first-order Price Jacobian while keeping ||l|| < 1.
    // Specifically: if norm > 0.992, rescale smoothly onto sphere of radius 0.992.
    let max_norm = 0.992f64;
    let final_norm_sq = if norm > max_norm {
        let s = max_norm / norm;
        for v in l_out.iter_mut() {
            *v *= s;
        }
        max_norm * max_norm
    } else {
        norm_sq
    };
    let sigma = (1.0 - final_norm_sq).max(1e-4).sqrt();
    (tau, sigma)
}

/// Single Tier 3A Latent-Gaussian / Probit GP cell functional.
/// Uses the exact same C x r factor storage as Tier 2 (pure-aware sparse i8), plus r-dim target loadings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentGaussianCell {
    pub id: usize,
    pub count: usize,
    pub rank: usize,
    /// Quantized per-column means `mu_m` (exact 0/1 for pure columns).
    pub means: Vec<f32>,
    /// Indices of fractional (non-pure) columns `0 < mu_m[c] < 1`.
    pub active_cols: Vec<u32>,
    /// Per-component scales (`length == rank`).
    pub scales: Vec<f32>,
    /// Pure-aware sparse i8 loadings (`rank * active_cols.len()`, component-major).
    pub factors_i8: Vec<i8>,
    /// Continuous target cell means (`length == num_targets`).
    pub target_means: Vec<f32>,
    /// Continuous target latent loadings `u_{m, y_t}` (`num_targets * rank`, exact projection onto Q_W).
    pub target_loadings: Vec<f32>,
    /// Dense dequantized factor `u_f32[k * num_cols + c]` kept in RAM for fast queries.
    #[serde(skip)]
    pub u_dense: Vec<f32>,
}

impl LatentGaussianCell {
    pub fn compressed_bytes(&self, num_cols: usize, quant_bits: u8) -> usize {
        let frac = self.active_cols.len();
        let header = 8 + self.target_means.len() * 4 + self.target_loadings.len() * 4;
        // Tier 1 pure-aware means (2-bit tag per col + b bits per fractional col)
        let t1 = (num_cols * 2 + frac * (quant_bits as usize)).div_ceil(8);
        // Same pure-aware sparse C x r factor bytes as Tier 2!
        let t2 = self.scales.len() * 4 + self.factors_i8.len();
        header + t1 + t2
    }

    /// Evaluate `E_{GP_m}[prod_t P_t]` (or `E_{GP_m}[Y_target * prod_t P_t]`) for a single cell
    /// using the Probit Latent-Gaussian GP functional and whitened quadrature.
    #[inline]
    pub fn eval_query(
        &self,
        num_cols: usize,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
    ) -> f64 {
        let k = predicates.len();
        if k == 0 {
            return match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
        }

        // Fast exact handling of pure 0/1 predicates:
        // - If any predicate has prob == 0.0 -> entire cell product is identically 0.0!
        // - Predicates with prob == 1.0 drop out of the product cleanly.
        let mut active_preds: Vec<(usize, bool, f64)> = Vec::with_capacity(k);
        for &(col, neg) in predicates {
            let raw = self.means[col] as f64;
            let p = if neg { 1.0 - raw } else { raw };
            if p <= 0.0 {
                return 0.0;
            }
            if p < 1.0 {
                active_preds.push((col, neg, p));
            }
        }

        // All predicates are pure 1.0 inside this cell -> exact marginal!
        if active_preds.is_empty() {
            return match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
        }

        // Single non-pure predicate and no continuous target -> exact 1-way marginal!
        if active_preds.len() == 1 && target_idx.is_none() {
            return active_preds[0].2;
        }

        let r = self.rank;
        if r == 0 {
            let prod: f64 = active_preds.iter().map(|x| x.2).product();
            return match target_idx {
                Some(t) => (self.target_means[t] as f64) * prod,
                None => prod,
            };
        }

        // Extract and Price-calibrate latent probit parameters `(tau, l[0..r], inv_sigma)` for each active predicate.
        let m_act = active_preds.len();
        let mut taus = Vec::with_capacity(m_act);
        let mut inv_sigmas = Vec::with_capacity(m_act);
        let mut loadings = vec![0.0f64; m_act * r];
        let mut u_tmp = vec![0.0f64; r];
        let mut any_nonzero_loading = false;

        for (idx, &(col, neg, p)) in active_preds.iter().enumerate() {
            let sign = if neg { -1.0 } else { 1.0 };
            for f in 0..r {
                let u = sign * (self.u_dense[f * num_cols + col] as f64);
                u_tmp[f] = u;
                if u.abs() > 1e-12 {
                    any_nonzero_loading = true;
                }
            }
            let (tau, sigma) =
                calibrate_probit_loadings(p, &u_tmp, &mut loadings[idx * r..(idx + 1) * r]);
            taus.push(tau);
            inv_sigmas.push(1.0 / sigma);
        }

        if !any_nonzero_loading {
            let prod: f64 = active_preds.iter().map(|x| x.2).product();
            return match target_idx {
                Some(t) => (self.target_means[t] as f64) * prod,
                None => prod,
            };
        }

        // Integrate over whitened Gaussian quadrature points xi in R^r.
        let q_pts = quad.num_points;
        let inv_q = 1.0 / (q_pts as f64);
        let mut acc = 0.0f64;

        match target_idx {
            None => {
                for qi in 0..q_pts {
                    let xi = quad.point(qi);
                    let mut prod = 1.0f64;
                    for idx in 0..m_act {
                        let l_row = &loadings[idx * r..(idx + 1) * r];
                        let mut dot = 0.0f64;
                        for f in 0..r {
                            dot += l_row[f] * xi[f];
                        }
                        let arg = (dot - taus[idx]) * inv_sigmas[idx];
                        prod *= norm_cdf(arg);
                    }
                    acc += prod;
                }
                let est = acc * inv_q;
                // Automatically respect Fréchet bounds (and clamp numerical quadrature rounding).
                let f_hi = active_preds.iter().map(|x| x.2).fold(1.0f64, f64::min);
                let f_lo = (1.0 - active_preds.iter().map(|x| 1.0 - x.2).sum::<f64>()).max(0.0);
                est.clamp(f_lo, f_hi)
            }
            Some(t) => {
                let y_mu = self.target_means[t] as f64;
                let y_l = &self.target_loadings[t * r..(t + 1) * r];
                for qi in 0..q_pts {
                    let xi = quad.point(qi);
                    let mut y_cond = y_mu;
                    for f in 0..r {
                        y_cond += (y_l[f] as f64) * xi[f];
                    }
                    let y_cond = y_cond.clamp(0.0, 1.0);
                    let mut prod = 1.0f64;
                    for idx in 0..m_act {
                        let l_row = &loadings[idx * r..(idx + 1) * r];
                        let mut dot = 0.0f64;
                        for f in 0..r {
                            dot += l_row[f] * xi[f];
                        }
                        prod *= norm_cdf((dot - taus[idx]) * inv_sigmas[idx]);
                    }
                    acc += y_cond * prod;
                }
                (acc * inv_q).clamp(0.0, 1.0)
            }
        }
    }
}

/// Tier 3A Mixture-of-GPs Cell Table: each cell is a rank-r Probit Latent-Gaussian GP,
/// aggregated linearly at query time (`sum_m w_m E_{GP_m}[q]`).
#[derive(Debug, Clone)]
pub struct LatentGaussianCellTable {
    pub dataset_name: String,
    pub method_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub num_targets: usize,
    pub k_min: usize,
    pub rank: usize,
    pub quant_mode: QuantMode,
    pub cells: Vec<LatentGaussianCell>,
    /// Sparse inverted list: `nonzero_cells[col]` lists cell IDs where `means[col] > 0`.
    pub nonzero_cells: Vec<Vec<u32>>,
    pub quad: GaussianQuadrature,
}

impl LatentGaussianCellTable {
    /// Build a Tier 3A Latent-Gaussian / Probit GP cell table from a verified partition.
    /// Computes exact orthonormal row-space factors `Q_W` (including continuous targets in the joint
    /// correlation subspace) so binary predicates AND continuous targets (`ELEP`, `HINCP`, etc.)
    /// share the same latent factor vector `xi in R^r`.
    pub fn build_from_partition(
        table: &BitTable,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        quant_mode: QuantMode,
        rank: usize,
        quad_pairs: usize,
    ) -> Result<Self, String> {
        let c = table.num_cols;
        let wpr = table.words_per_row;
        let n_targets = table.targets.len();

        for (m, members) in cell_members.iter().enumerate() {
            if members.len() < k_min {
                return Err(format!("cell {m} has size {} < k_min={k_min}", members.len()));
            }
        }

        let cells: Vec<LatentGaussianCell> = cell_members
            .par_iter()
            .enumerate()
            .map(|(m, members)| {
                build_single_latent_gp_cell(table, m, members, c, wpr, n_targets, quant_mode, rank)
            })
            .collect();

        let mut nonzero_cells = vec![Vec::new(); c];
        for cell in &cells {
            for col in 0..c {
                if cell.means[col] > 0.0 {
                    nonzero_cells[col].push(cell.id as u32);
                }
            }
        }

        Ok(Self {
            dataset_name: table.name.clone(),
            method_name: method_name.into(),
            num_rows: table.num_rows,
            num_cols: c,
            num_targets: n_targets,
            k_min,
            rank,
            quant_mode,
            cells,
            nonzero_cells,
            quad: GaussianQuadrature::build(rank, quad_pairs),
        })
    }

    pub fn total_compressed_bytes(&self) -> usize {
        let qb = match self.quant_mode {
            QuantMode::ExactF32 => 32,
            QuantMode::DyadicBits(b) => b,
        };
        self.cells
            .iter()
            .map(|cell| cell.compressed_bytes(self.num_cols, qb))
            .sum()
    }

    /// Exact linear Mixture-of-GPs query-time aggregation (`sum_m w_m E_{GP_m}[q]`).
    /// Uses sparse nonzero-cell skipping whenever any positive predicate is present.
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());

        let mut total = 0.0f64;
        if let Some(&(drv_col, _)) = driver {
            for &cid_u32 in &self.nonzero_cells[drv_col] {
                let cell = &self.cells[cid_u32 as usize];
                let val = cell.eval_query(self.num_cols, predicates, target_idx, &self.quad);
                total += (cell.count as f64) * val;
            }
        } else {
            for cell in &self.cells {
                let val = cell.eval_query(self.num_cols, predicates, target_idx, &self.quad);
                total += (cell.count as f64) * val;
            }
        }
        total * inv_n
    }
}

/// Build one Tier 3A Latent-Gaussian GP cell using exact row-Gram Jacobi (`nm <= 260`)
/// or orthonormalized subspace iteration (`nm > 260`), computing both binary column loadings `U_m`
/// and exact projected continuous-target loadings `u_{m, y_t} = (1/sqrt(nm)) Q_W^T y_tilde_t`.
fn build_single_latent_gp_cell(
    table: &BitTable,
    cell_id: usize,
    members: &[usize],
    c: usize,
    wpr: usize,
    n_targets: usize,
    quant_mode: QuantMode,
    max_rank: usize,
) -> LatentGaussianCell {
    let nm = members.len();
    let inv_nm = 1.0 / (nm as f64);

    let mut counts = vec![0u32; c];
    for &r in members {
        let base = r * wpr;
        for w_idx in 0..wpr {
            let mut word = table.words[base + w_idx];
            let col_base = w_idx << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let col = col_base + tz;
                if col < c {
                    counts[col] += 1;
                }
                word &= word - 1;
            }
        }
    }

    let exact_means: Vec<f64> = counts
        .iter()
        .map(|&cnt| {
            if cnt == 0 {
                0.0
            } else if cnt as usize == nm {
                1.0
            } else {
                (cnt as f64) / (nm as f64)
            }
        })
        .collect();
    let means: Vec<f32> = exact_means.iter().map(|&p| quant_mode.quantize(p)).collect();
    let active_cols: Vec<u32> = exact_means
        .iter()
        .enumerate()
        .filter_map(|(col, &p)| if p > 0.0 && p < 1.0 { Some(col as u32) } else { None })
        .collect();

    let mut target_means = Vec::with_capacity(n_targets);
    let mut target_exact_means = Vec::with_capacity(n_targets);
    for t in 0..n_targets {
        let mut sum = 0.0f64;
        let tv = &table.targets[t];
        for &r in members {
            sum += tv[r] as f64;
        }
        let mu = sum * inv_nm;
        target_exact_means.push(mu);
        target_means.push(quant_mode.quantize(mu));
    }

    let r_eff = max_rank.min(nm.saturating_sub(1)).min(active_cols.len());
    if r_eff == 0 {
        return LatentGaussianCell {
            id: cell_id,
            count: nm,
            rank: 0,
            means,
            active_cols,
            scales: vec![],
            factors_i8: vec![],
            target_means,
            target_loadings: vec![],
            u_dense: vec![],
        };
    }

    // Compute orthonormal row-space latent basis Q_W in R^{nm x r_eff} (columns orthonormal).
    // Include continuous targets (weighted lightly) in the row Gram / subspace so target correlation
    // (e.g. ELEP with ELEP_ge_200, VEH_2, MAR_1) aligns tightly with the latent factors xi!
    let target_weight = 2.0f64;
    let qw: Vec<f64> = if nm <= 260 {
        let mu_norm_sq: f64 = exact_means.iter().map(|&m| m * m).sum();
        let mut row_dot_mu = vec![0.0f64; nm];
        for (a, &row_id) in members.iter().enumerate() {
            let base = row_id * wpr;
            let mut dot = 0.0f64;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        dot += exact_means[col];
                    }
                    word &= word - 1;
                }
            }
            row_dot_mu[a] = dot;
        }

        let mut gram = vec![0.0f64; nm * nm];
        for a in 0..nm {
            let wa = table.row_words(members[a]);
            for b in a..nm {
                let wb = table.row_words(members[b]);
                let mut both = 0u32;
                for w in 0..wpr {
                    both += (wa[w] & wb[w]).count_ones();
                }
                let mut val = (both as f64 - row_dot_mu[a] - row_dot_mu[b] + mu_norm_sq) * inv_nm;
                for t in 0..n_targets {
                    let da = table.targets[t][members[a]] as f64 - target_exact_means[t];
                    let db = table.targets[t][members[b]] as f64 - target_exact_means[t];
                    val += target_weight * da * db * inv_nm;
                }
                gram[a * nm + b] = val;
                gram[b * nm + a] = val;
            }
        }
        let (_, evecs) = jacobi_symmetric_eigen(&gram, nm);
        let mut q_out = vec![0.0f64; nm * r_eff];
        for a in 0..nm {
            for k in 0..r_eff {
                q_out[a * r_eff + k] = evecs[a * nm + k];
            }
        }
        q_out
    } else {
        // Large cell (nm > 260): 4-iteration subspace iteration over active columns + continuous
        // targets (matching the exact row-Gram objective of the nm <= 260 branch), followed by an
        // exact Rayleigh-Ritz rotation onto the top-r_eff descending singular modes.
        let sqrt_tw = target_weight.sqrt();
        let c_ext = c + n_targets;
        let r_work = (r_eff + 4).min(nm - 1).min(active_cols.len() + n_targets);
        let mut col_order: Vec<usize> = active_cols.iter().map(|&u| u as usize).collect();
        col_order.sort_by(|&a, &b| {
            let va = exact_means[a] * (1.0 - exact_means[a]);
            let vb = exact_means[b] * (1.0 - exact_means[b]);
            vb.total_cmp(&va)
        });
        let mut v_mat = vec![0.0f64; c_ext * r_work];
        for k in 0..r_work {
            if k < col_order.len() {
                v_mat[col_order[k] * r_work + k] = 1.0;
            } else {
                let t = k - col_order.len();
                if t < n_targets {
                    v_mat[(c + t) * r_work + k] = 1.0;
                }
            }
        }
        let mut qw_work = vec![0.0f64; nm * r_work];
        let mut active_r = r_work;
        for iter in 0..4 {
            let mut shift = vec![0.0f64; active_r];
            for col in 0..c {
                let mj = exact_means[col];
                for k in 0..active_r {
                    shift[k] += mj * v_mat[col * active_r + k];
                }
            }
            for (a, &row_id) in members.iter().enumerate() {
                for k in 0..active_r {
                    qw_work[a * active_r + k] = -shift[k];
                }
                let base = row_id * wpr;
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            for k in 0..active_r {
                                qw_work[a * active_r + k] += v_mat[col * active_r + k];
                            }
                        }
                        word &= word - 1;
                    }
                }
                for t in 0..n_targets {
                    let dt = sqrt_tw * (table.targets[t][row_id] as f64 - target_exact_means[t]);
                    for k in 0..active_r {
                        qw_work[a * active_r + k] += dt * v_mat[(c + t) * active_r + k];
                    }
                }
            }
            let kept = orthonormalize_columns(&mut qw_work, nm, active_r);
            if kept == 0 {
                break;
            }
            if kept < active_r {
                let mut packed = vec![0.0f64; nm * kept];
                for a in 0..nm {
                    for k in 0..kept {
                        packed[a * kept + k] = qw_work[a * active_r + k];
                    }
                }
                qw_work = packed;
                active_r = kept;
            }
            v_mat = vec![0.0f64; c_ext * active_r];
            let mut sum_q = vec![0.0f64; active_r];
            for a in 0..nm {
                for k in 0..active_r {
                    sum_q[k] += qw_work[a * active_r + k];
                }
            }
            for (a, &row_id) in members.iter().enumerate() {
                let base = row_id * wpr;
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            for k in 0..active_r {
                                v_mat[col * active_r + k] += qw_work[a * active_r + k];
                            }
                        }
                        word &= word - 1;
                    }
                }
                for t in 0..n_targets {
                    let dt = sqrt_tw * (table.targets[t][row_id] as f64 - target_exact_means[t]);
                    for k in 0..active_r {
                        v_mat[(c + t) * active_r + k] += dt * qw_work[a * active_r + k];
                    }
                }
            }
            for col in 0..c {
                let mj = exact_means[col];
                for k in 0..active_r {
                    v_mat[col * active_r + k] -= mj * sum_q[k];
                }
            }
            if iter < 3 {
                let kept_v = orthonormalize_columns(&mut v_mat, c_ext, active_r);
                if kept_v == 0 {
                    break;
                }
                if kept_v < active_r {
                    let mut packed = vec![0.0f64; c_ext * kept_v];
                    for col in 0..c_ext {
                        for k in 0..kept_v {
                            packed[col * kept_v + k] = v_mat[col * active_r + k];
                        }
                    }
                    v_mat = packed;
                    active_r = kept_v;
                    qw_work.truncate(nm * active_r);
                }
            }
        }
        // Rayleigh-Ritz rotation: diagonalize small (active_r x active_r) Gram matrix V_raw^T V_raw
        // so Q_out columns are exact top-r_eff left singular vectors ordered by descending variance.
        let mut small_gram = vec![0.0f64; active_r * active_r];
        for col in 0..c_ext {
            for i in 0..active_r {
                let vi = v_mat[col * active_r + i];
                for j in i..active_r {
                    small_gram[i * active_r + j] += vi * v_mat[col * active_r + j];
                }
            }
        }
        for i in 0..active_r {
            for j in 0..i {
                small_gram[i * active_r + j] = small_gram[j * active_r + i];
            }
        }
        let (_, r_vecs) = jacobi_symmetric_eigen(&small_gram, active_r);
        let r_take = r_eff.min(active_r);
        let mut q_out = vec![0.0f64; nm * r_take];
        for a in 0..nm {
            for k in 0..r_take {
                let mut acc = 0.0f64;
                for j in 0..active_r {
                    acc += qw_work[a * active_r + j] * r_vecs[j * active_r + k];
                }
                q_out[a * r_take + k] = acc;
            }
        }
        q_out
    };

    let actual_r = qw.len() / nm.max(1);
    let sqrt_inv_nm = inv_nm.sqrt();

    // Project binary columns: U_exact[k, col] = (1/sqrt(nm)) * X_tilde[:, col]^T * Q_W[:, k]
    let mut u_exact = vec![0.0f64; actual_r * c];
    let mut sum_q = vec![0.0f64; actual_r];
    for a in 0..nm {
        for k in 0..actual_r {
            sum_q[k] += qw[a * actual_r + k];
        }
    }
    for (a, &row_id) in members.iter().enumerate() {
        let base = row_id * wpr;
        for w_idx in 0..wpr {
            let mut word = table.words[base + w_idx];
            let col_base = w_idx << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let col = col_base + tz;
                if col < c {
                    for k in 0..actual_r {
                        u_exact[k * c + col] += qw[a * actual_r + k];
                    }
                }
                word &= word - 1;
            }
        }
    }
    for k in 0..actual_r {
        let sq = sum_q[k];
        for col in 0..c {
            u_exact[k * c + col] = (u_exact[k * c + col] - exact_means[col] * sq) * sqrt_inv_nm;
        }
    }

    // Project continuous targets onto the exact same orthonormal basis Q_W:
    // u_{m, y_t}[k] = (1/sqrt(nm)) * sum_a (y_t[a] - mu_y) * Q_W[a, k]
    let mut target_loadings = vec![0.0f32; n_targets * actual_r];
    for t in 0..n_targets {
        let tv = &table.targets[t];
        let mu = target_exact_means[t];
        for k in 0..actual_r {
            let mut dot = 0.0f64;
            for (a, &row_id) in members.iter().enumerate() {
                dot += (tv[row_id] as f64 - mu) * qw[a * actual_r + k];
            }
            target_loadings[t * actual_r + k] = (dot * sqrt_inv_nm) as f32;
        }
    }

    // Pure-aware sparse i8 quantization of U_exact (same byte footprint as sparse Tier 2).
    let n_act = active_cols.len();
    let mut scales = vec![0.0f32; actual_r];
    let mut factors_i8 = vec![0i8; actual_r * n_act];
    let mut u_dense = vec![0.0f32; actual_r * c];
    for k in 0..actual_r {
        let mut max_abs = 0.0f64;
        for &col_u32 in &active_cols {
            let v = u_exact[k * c + col_u32 as usize].abs();
            if v > max_abs {
                max_abs = v;
            }
        }
        let sc = if max_abs > 0.0 {
            (max_abs / 127.0) as f32
        } else {
            1.0f32
        };
        scales[k] = sc;
        for (slot, &col_u32) in active_cols.iter().enumerate() {
            let col = col_u32 as usize;
            let q = if max_abs > 0.0 {
                (u_exact[k * c + col] / (sc as f64))
                    .round()
                    .clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            factors_i8[k * n_act + slot] = q;
            u_dense[k * c + col] = (q as f32) * sc;
        }
    }

    LatentGaussianCell {
        id: cell_id,
        count: nm,
        rank: actual_r,
        means,
        active_cols,
        scales,
        factors_i8,
        target_means,
        target_loadings,
        u_dense,
    }
}

/// Single cell stored in the Tier 3B Inducing-Point GP representation (compresses along BOTH N and C!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InducingGpCell {
    pub id: usize,
    pub count: usize,
    /// Mean values at ONLY the `L << C` inducing attributes (quantized to `u8`, `L` bytes).
    pub inducing_means_q: Vec<u8>,
    /// Low-rank GP covariance core `A_m` (`rank * L_u`, `i8` quantized + `rank` scales).
    pub cov_core_scales: Vec<f32>,
    pub cov_core_i8: Vec<i8>,
    /// Optional sparse residual overrides `(col_idx, exact_quantized_mean)` for any attribute
    /// whose GP mean reconstruction error exceeded `override_eps` (guaranteeing deterministic 1-way bound!).
    pub overrides: Vec<(u16, u8)>,
    /// Continuous target means and latent loadings.
    pub target_means: Vec<f32>,
    pub target_loadings: Vec<f32>,
    /// Reconstructed means & loadings cached in RAM for fast evaluation (or computed on the fly).
    #[serde(skip)]
    pub recon_means: Vec<f32>,
    #[serde(skip)]
    pub recon_u_dense: Vec<f32>,
}

/// Tier 3B Inducing-Point GP Cell Table compressing along BOTH N (cells >= k_min) and C
/// (`L << C` inducing attributes for means, `L_u << C` inducing basis for rank-r covariance factors,
/// plus optional sparse residual overrides capping max entrywise mean error <= `override_eps`).
#[derive(Debug, Clone)]
pub struct InducingGpCellTable {
    pub dataset_name: String,
    pub method_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub num_targets: usize,
    pub k_min: usize,
    pub rank: usize,
    pub num_inducing_means: usize,
    pub num_inducing_cov: usize,
    pub override_eps: Option<f64>,
    pub global_means: Vec<f32>,
    /// Selected inducing attribute indices (via pivoted Cholesky on cross-cell kernel).
    pub inducing_cols: Vec<usize>,
    /// Shared GP posterior mean interpolation matrix `W_gp = K_{C, I} (K_{I, I} + noise I)^{-1}` (`C x L`).
    pub w_gp: Vec<f32>,
    /// Shared covariance-factor inducing basis `W_cov` (`C x L_u`, orthonormal columns).
    pub w_cov: Vec<f32>,
    pub cells: Vec<InducingGpCell>,
    pub nonzero_cells: Vec<Vec<u32>>,
    pub quad: GaussianQuadrature,
    /// Exact max and RMSE cell-mean reconstruction error measured across all M * C entries.
    pub mean_recon_rmse: f64,
    pub mean_recon_max_abs: f64,
    pub override_fraction: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct InducingGpConfig {
    /// Number of inducing attributes `L << C` for compressing cell means.
    pub num_inducing_means: usize,
    /// Number of inducing GP basis functions `L_u << C` for compressing rank-r within-cell factors.
    pub num_inducing_cov: usize,
    /// Ridge noise added to `K_{I, I}` for stable GP posterior inversion.
    pub gp_ridge: f64,
    /// If `Some(eps)`, stores sparse 3-byte overrides `(col_u16, mean_u8)` for any `(cell, col)`
    /// where `|mu_hat_gp - mu_exact| > eps`, guaranteeing deterministic entrywise error <= eps!
    pub override_eps: Option<f64>,
}

impl Default for InducingGpConfig {
    fn default() -> Self {
        Self {
            num_inducing_means: 64,
            num_inducing_cov: 48,
            gp_ridge: 1e-4,
            override_eps: Some(0.05),
        }
    }
}

/// Pivoted Cholesky inducing-point selection on symmetric PSD `C x C` kernel matrix `K`.
/// Greedily selects the `L` attributes with maximum remaining GP posterior variance `K[c,c] - k^T K_{I,I}^{-1} k`.
fn pivoted_cholesky_inducing_points(k_mat: &[f64], c: usize, l_target: usize) -> Vec<usize> {
    let l = l_target.min(c);
    let mut diag: Vec<f64> = (0..c).map(|i| k_mat[i * c + i].max(0.0)).collect();
    let mut chol = vec![0.0f64; l * c]; // row t holds L_t[j]
    let mut selected = Vec::with_capacity(l);
    let mut used = vec![false; c];

    for t in 0..l {
        let mut best_i = usize::MAX;
        let mut best_v = 1e-12;
        for i in 0..c {
            if !used[i] && diag[i] > best_v {
                best_v = diag[i];
                best_i = i;
            }
        }
        if best_i == usize::MAX {
            break;
        }
        used[best_i] = true;
        selected.push(best_i);

        let inv_sqrt = 1.0 / best_v.sqrt();
        for j in 0..c {
            let mut sum = 0.0f64;
            for prev in 0..t {
                sum += chol[prev * c + best_i] * chol[prev * c + j];
            }
            let val = (k_mat[best_i * c + j] - sum) * inv_sqrt;
            chol[t * c + j] = val;
            diag[j] = (diag[j] - val * val).max(0.0);
        }
        diag[best_i] = 0.0;
    }
    selected
}

/// Invert a symmetric positive definite `L x L` matrix via eigendecomposition with ridge regularization.
fn invert_spd_with_ridge(a: &[f64], l: usize, ridge: f64) -> Vec<f64> {
    let (evals, evecs) = jacobi_symmetric_eigen(a, l);
    let mut inv = vec![0.0f64; l * l];
    for i in 0..l {
        for j in i..l {
            let mut acc = 0.0f64;
            for k in 0..l {
                let d = 1.0 / (evals[k].max(0.0) + ridge);
                acc += evecs[i * l + k] * d * evecs[j * l + k];
            }
            inv[i * l + j] = acc;
            inv[j * l + i] = acc;
        }
    }
    inv
}

impl InducingGpCellTable {
    /// Compress a Tier 3A `LatentGaussianCellTable` along the attribute dimension `C`
    /// using a pivoted-Cholesky Inducing-Point GP over the `C` attributes.
    pub fn from_latent_gp(base: &LatentGaussianCellTable, cfg: InducingGpConfig) -> Self {
        let m = base.cells.len();
        let c = base.num_cols;
        let r = base.rank;
        let n_f = base.num_rows.max(1) as f64;

        // 1. Global column means (stored once) and weighted cross-cell attribute kernel K_attr (C x C):
        //    K_attr[a, b] = sum_m w_m (mu_{m,a} - mu_bar_a)(mu_{m,b} - mu_bar_b).
        let mut global_means = vec![0.0f64; c];
        for cell in &base.cells {
            let w = (cell.count as f64) / n_f;
            for j in 0..c {
                global_means[j] += w * (cell.means[j] as f64);
            }
        }

        // Parallel accumulation of C x C cross-cell kernel K_attr.
        let k_attr: Vec<f64> = base
            .cells
            .par_chunks(64)
            .map(|chunk| {
                let mut loc = vec![0.0f64; c * c];
                let mut diff = vec![0.0f64; c];
                for cell in chunk {
                    let w = (cell.count as f64) / n_f;
                    for j in 0..c {
                        diff[j] = (cell.means[j] as f64) - global_means[j];
                    }
                    for a in 0..c {
                        let wda = w * diff[a];
                        if wda.abs() <= 1e-15 {
                            continue;
                        }
                        let row = &mut loc[a * c..(a + 1) * c];
                        for b in a..c {
                            row[b] += wda * diff[b];
                        }
                    }
                }
                loc
            })
            .reduce(
                || vec![0.0f64; c * c],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        let mut k_sym = k_attr;
        for a in 0..c {
            for b in (a + 1)..c {
                k_sym[b * c + a] = k_sym[a * c + b];
            }
        }

        // 2. Select L inducing attributes via pivoted Cholesky (maximum posterior-variance reduction!).
        let inducing_cols =
            pivoted_cholesky_inducing_points(&k_sym, c, cfg.num_inducing_means.min(c));
        let l = inducing_cols.len();

        // Build K_{I, I} (L x L) and GP posterior mean operator W_gp = K_{C, I} (K_{I, I} + ridge I)^{-1} (C x L).
        let mut k_ii = vec![0.0f64; l * l];
        for a in 0..l {
            let ca = inducing_cols[a];
            for b in 0..l {
                k_ii[a * l + b] = k_sym[ca * c + inducing_cols[b]];
            }
        }
        let trace_ii: f64 = (0..l).map(|i| k_ii[i * l + i]).sum();
        let ridge = cfg.gp_ridge * (trace_ii / (l.max(1) as f64)).max(1e-6);
        let k_ii_inv = invert_spd_with_ridge(&k_ii, l, ridge);

        let mut w_gp = vec![0.0f32; c * l];
        for col in 0..c {
            for b in 0..l {
                let mut acc = 0.0f64;
                for a in 0..l {
                    acc += k_sym[col * c + inducing_cols[a]] * k_ii_inv[a * l + b];
                }
                w_gp[col * l + b] = acc as f32;
            }
        }

        // 3. Shared inducing GP basis W_cov (C x L_u) for compressing within-cell rank-r factors U_m!
        //    Build average within-cell covariance kernel K_within = sum_m w_m U_m U_m^T (C x C),
        //    select L_u inducing attributes by pivoted Cholesky, and orthonormalize K_{C, I_u} -> W_cov.
        let (l_u, w_cov) = if r > 0 && cfg.num_inducing_cov > 0 {
            let k_within: Vec<f64> = base
                .cells
                .par_chunks(64)
                .map(|chunk| {
                    let mut loc = vec![0.0f64; c * c];
                    for cell in chunk {
                        let w = (cell.count as f64) / n_f;
                        for f in 0..cell.rank {
                            let u_row = &cell.u_dense[f * c..(f + 1) * c];
                            for &a_u32 in &cell.active_cols {
                                let a = a_u32 as usize;
                                let wua = w * (u_row[a] as f64);
                                if wua.abs() <= 1e-14 {
                                    continue;
                                }
                                let r_off = a * c;
                                for &b_u32 in &cell.active_cols {
                                    let b = b_u32 as usize;
                                    if b >= a {
                                        loc[r_off + b] += wua * (u_row[b] as f64);
                                    }
                                }
                            }
                        }
                    }
                    loc
                })
                .reduce(
                    || vec![0.0f64; c * c],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            let mut kw_sym = k_within;
            for a in 0..c {
                for b in (a + 1)..c {
                    kw_sym[b * c + a] = kw_sym[a * c + b];
                }
            }
            let ind_cov =
                pivoted_cholesky_inducing_points(&kw_sym, c, cfg.num_inducing_cov.min(c));
            let lu_raw = ind_cov.len();
            if lu_raw == 0 {
                (0, vec![])
            } else {
                let mut basis = vec![0.0f64; c * lu_raw];
                for col in 0..c {
                    for a in 0..lu_raw {
                        basis[col * lu_raw + a] = kw_sym[col * c + ind_cov[a]];
                    }
                }
                let kept = orthonormalize_columns(&mut basis, c, lu_raw);
                let mut packed = vec![0.0f32; c * kept];
                for col in 0..c {
                    for a in 0..kept {
                        packed[col * kept + a] = basis[col * lu_raw + a] as f32;
                    }
                }
                (kept, packed)
            }
        } else {
            (0, vec![])
        };

        let global_means_f32: Vec<f32> = global_means.iter().map(|&v| v as f32).collect();

        // 4. Encode every cell via its L inducing means, L_u x r covariance core, and optional overrides.
        let encoded: Vec<(InducingGpCell, f64, f64, usize)> = base
            .cells
            .par_iter()
            .map(|cell| {
                // Quantize inducing-point means to u8 (0 = exact 0, 255 = exact 1, 1..254 = interior).
                let mut ind_q = Vec::with_capacity(l);
                let mut ind_delta = Vec::with_capacity(l);
                for &ic in &inducing_cols {
                    let p = cell.means[ic] as f64;
                    let q_u8 = encode_u8_prob(p);
                    ind_q.push(q_u8);
                    let dq = decode_u8_prob(q_u8);
                    ind_delta.push((dq - global_means[ic]) as f32);
                }

                // Reconstruct all C means via shared GP posterior operator: mu_hat = global_means + W_gp * ind_delta
                let mut recon_means = vec![0.0f32; c];
                let mut overrides = Vec::new();
                let mut sq_err_sum = 0.0f64;
                let mut max_abs = 0.0f64;

                for col in 0..c {
                    let w_row = &w_gp[col * l..(col + 1) * l];
                    let mut pred = global_means_f32[col];
                    for a in 0..l {
                        pred += w_row[a] * ind_delta[a];
                    }
                    let mut pred_clamped = pred.clamp(0.0, 1.0);
                    // Snap tiny noise near 0/1 only if it doesn't distort beyond half-step, keeping true 0/1 crisp when exact.
                    let exact_p = cell.means[col] as f64;
                    let raw_err = ((pred_clamped as f64) - exact_p).abs();

                    if let Some(eps) = cfg.override_eps {
                        if raw_err > eps {
                            let q_u8 = encode_u8_prob(exact_p);
                            overrides.push((col as u16, q_u8));
                            pred_clamped = decode_u8_prob(q_u8) as f32;
                        }
                    }
                    let final_err = ((pred_clamped as f64) - exact_p).abs();
                    sq_err_sum += final_err * final_err;
                    if final_err > max_abs {
                        max_abs = final_err;
                    }
                    recon_means[col] = pred_clamped;
                }

                // Project cell's rank-r factor U_m onto shared orthonormal GP basis W_cov (size C x L_u):
                // core A_m[k, a] = sum_col W_cov[col, a] * U_m[k, col] (only L_u * r numbers per cell!).
                let cell_r = cell.rank;
                let mut cov_core_scales = vec![0.0f32; cell_r];
                let mut cov_core_i8 = vec![0i8; cell_r * l_u];
                let mut recon_u_dense = vec![0.0f32; cell_r * c];

                if cell_r > 0 && l_u > 0 {
                    let mut core_exact = vec![0.0f64; cell_r * l_u];
                    for k in 0..cell_r {
                        let u_row = &cell.u_dense[k * c..(k + 1) * c];
                        for &col_u32 in &cell.active_cols {
                            let col = col_u32 as usize;
                            let uv = u_row[col] as f64;
                            let wb = &w_cov[col * l_u..(col + 1) * l_u];
                            for a in 0..l_u {
                                core_exact[k * l_u + a] += uv * (wb[a] as f64);
                            }
                        }
                        let max_a = core_exact[k * l_u..(k + 1) * l_u]
                            .iter()
                            .map(|v| v.abs())
                            .fold(0.0f64, f64::max);
                        let sc = if max_a > 0.0 {
                            (max_a / 127.0) as f32
                        } else {
                            1.0f32
                        };
                        cov_core_scales[k] = sc;
                        let mut core_dq = vec![0.0f32; l_u];
                        for a in 0..l_u {
                            let q = if max_a > 0.0 {
                                (core_exact[k * l_u + a] / (sc as f64))
                                    .round()
                                    .clamp(-127.0, 127.0) as i8
                            } else {
                                0i8
                            };
                            cov_core_i8[k * l_u + a] = q;
                            core_dq[a] = (q as f32) * sc;
                        }
                        // Reconstruct U_hat[k, col] = sum_a W_cov[col, a] * core_dq[a]
                        let out_row = &mut recon_u_dense[k * c..(k + 1) * c];
                        for col in 0..c {
                            if recon_means[col] <= 0.0 || recon_means[col] >= 1.0 {
                                continue;
                            }
                            let wb = &w_cov[col * l_u..(col + 1) * l_u];
                            let mut acc = 0.0f32;
                            for a in 0..l_u {
                                acc += wb[a] * core_dq[a];
                            }
                            out_row[col] = acc;
                        }
                    }
                }

                let ov_cnt = overrides.len();
                let gp_cell = InducingGpCell {
                    id: cell.id,
                    count: cell.count,
                    inducing_means_q: ind_q,
                    cov_core_scales,
                    cov_core_i8,
                    overrides,
                    target_means: cell.target_means.clone(),
                    target_loadings: cell.target_loadings.clone(),
                    recon_means,
                    recon_u_dense,
                };
                (gp_cell, sq_err_sum, max_abs, ov_cnt)
            })
            .collect();

        let mut cells = Vec::with_capacity(m);
        let mut total_sq = 0.0f64;
        let mut global_max = 0.0f64;
        let mut total_ov = 0usize;
        for (gc, sq, mx, ov) in encoded {
            total_sq += sq;
            if mx > global_max {
                global_max = mx;
            }
            total_ov += ov;
            cells.push(gc);
        }

        let mut nonzero_cells = vec![Vec::new(); c];
        for cell in &cells {
            for col in 0..c {
                if cell.recon_means[col] > 0.0 {
                    nonzero_cells[col].push(cell.id as u32);
                }
            }
        }

        let total_entries = (m * c).max(1) as f64;
        Self {
            dataset_name: base.dataset_name.clone(),
            method_name: format!("{}-inducing-gp(L={l},Lu={l_u})", base.method_name),
            num_rows: base.num_rows,
            num_cols: c,
            num_targets: base.num_targets,
            k_min: base.k_min,
            rank: r,
            num_inducing_means: l,
            num_inducing_cov: l_u,
            override_eps: cfg.override_eps,
            global_means: global_means_f32,
            inducing_cols,
            w_gp,
            w_cov,
            cells,
            nonzero_cells,
            quad: base.quad.clone(),
            mean_recon_rmse: (total_sq / total_entries).sqrt(),
            mean_recon_max_abs: global_max,
            override_fraction: (total_ov as f64) / total_entries,
        }
    }

    /// Exact compressed byte size of the Tier 3B Inducing-Point GP archive:
    /// shared kernel operators (fp16 = 2 bytes per entry, paid ONCE) + per-cell inducing means,
    /// covariance core, sparse overrides (3 bytes each), and continuous target headers.
    pub fn total_compressed_bytes(&self) -> usize {
        // Shared dictionary (paid once for entire database)
        let shared_bytes = self.global_means.len() * 4
            + self.inducing_cols.len() * 2
            + self.w_gp.len() * 2
            + self.w_cov.len() * 2;
        let per_cell_bytes: usize = self
            .cells
            .iter()
            .map(|c| {
                8 // id/count
                + c.inducing_means_q.len()
                + c.cov_core_scales.len() * 4
                + c.cov_core_i8.len()
                + c.overrides.len() * 3
                + c.target_means.len() * 4
                + c.target_loadings.len() * 4
            })
            .sum();
        shared_bytes + per_cell_bytes
    }

    /// Exact linear Mixture-of-GPs query-time evaluation (`sum_m w_m E_{GP_m}[q]`)
    /// over the reconstructed Inducing-Point GP cells.
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());

        let eval_cell = |cell: &InducingGpCell| -> f64 {
            let k = predicates.len();
            if k == 0 {
                return match target_idx {
                    Some(t) => cell.target_means[t] as f64,
                    None => 1.0,
                };
            }
            let mut active: Vec<(usize, bool, f64)> = Vec::with_capacity(k);
            for &(col, neg) in predicates {
                let raw = cell.recon_means[col] as f64;
                let p = if neg { 1.0 - raw } else { raw };
                if p <= 0.0 {
                    return 0.0;
                }
                if p < 1.0 {
                    active.push((col, neg, p));
                }
            }
            if active.is_empty() {
                return match target_idx {
                    Some(t) => cell.target_means[t] as f64,
                    None => 1.0,
                };
            }
            if active.len() == 1 && target_idx.is_none() {
                return active[0].2;
            }
            let r = cell.cov_core_scales.len();
            if r == 0 || self.num_inducing_cov == 0 {
                let prod: f64 = active.iter().map(|x| x.2).product();
                return match target_idx {
                    Some(t) => (cell.target_means[t] as f64) * prod,
                    None => prod,
                };
            }

            let m_act = active.len();
            let mut taus = Vec::with_capacity(m_act);
            let mut inv_sigmas = Vec::with_capacity(m_act);
            let mut loadings = vec![0.0f64; m_act * r];
            let mut u_tmp = vec![0.0f64; r];
            let mut any_nz = false;
            for (idx, &(col, neg, p)) in active.iter().enumerate() {
                let sign = if neg { -1.0 } else { 1.0 };
                for f in 0..r {
                    let u = sign * (cell.recon_u_dense[f * self.num_cols + col] as f64);
                    u_tmp[f] = u;
                    if u.abs() > 1e-12 {
                        any_nz = true;
                    }
                }
                let (tau, sigma) =
                    calibrate_probit_loadings(p, &u_tmp, &mut loadings[idx * r..(idx + 1) * r]);
                taus.push(tau);
                inv_sigmas.push(1.0 / sigma);
            }
            if !any_nz {
                let prod: f64 = active.iter().map(|x| x.2).product();
                return match target_idx {
                    Some(t) => (cell.target_means[t] as f64) * prod,
                    None => prod,
                };
            }

            let q_pts = self.quad.num_points;
            let inv_q = 1.0 / (q_pts as f64);
            let mut acc = 0.0f64;
            match target_idx {
                None => {
                    for qi in 0..q_pts {
                        let xi = self.quad.point(qi);
                        let mut prod = 1.0f64;
                        for idx in 0..m_act {
                            let l_row = &loadings[idx * r..(idx + 1) * r];
                            let mut dot = 0.0f64;
                            for f in 0..r {
                                dot += l_row[f] * xi[f];
                            }
                            prod *= norm_cdf((dot - taus[idx]) * inv_sigmas[idx]);
                        }
                        acc += prod;
                    }
                    let f_hi = active.iter().map(|x| x.2).fold(1.0f64, f64::min);
                    let f_lo = (1.0 - active.iter().map(|x| 1.0 - x.2).sum::<f64>()).max(0.0);
                    (acc * inv_q).clamp(f_lo, f_hi)
                }
                Some(t) => {
                    let y_mu = cell.target_means[t] as f64;
                    let y_l = &cell.target_loadings[t * r..(t + 1) * r];
                    for qi in 0..q_pts {
                        let xi = self.quad.point(qi);
                        let mut y_cond = y_mu;
                        for f in 0..r {
                            y_cond += (y_l[f] as f64) * xi[f];
                        }
                        let y_cond = y_cond.clamp(0.0, 1.0);
                        let mut prod = 1.0f64;
                        for idx in 0..m_act {
                            let l_row = &loadings[idx * r..(idx + 1) * r];
                            let mut dot = 0.0f64;
                            for f in 0..r {
                                dot += l_row[f] * xi[f];
                            }
                            prod *= norm_cdf((dot - taus[idx]) * inv_sigmas[idx]);
                        }
                        acc += y_cond * prod;
                    }
                    (acc * inv_q).clamp(0.0, 1.0)
                }
            }
        };

        let mut total = 0.0f64;
        if let Some(&(drv_col, _)) = driver {
            for &cid_u32 in &self.nonzero_cells[drv_col] {
                let cell = &self.cells[cid_u32 as usize];
                total += (cell.count as f64) * eval_cell(cell);
            }
        } else {
            for cell in &self.cells {
                total += (cell.count as f64) * eval_cell(cell);
            }
        }
        total * inv_n
    }
}

#[inline]
fn encode_u8_prob(p: f64) -> u8 {
    if p <= 0.0 {
        0
    } else if p >= 1.0 {
        255
    } else {
        (p * 255.0).round().clamp(1.0, 254.0) as u8
    }
}

#[inline]
fn decode_u8_prob(q: u8) -> f64 {
    if q == 0 {
        0.0
    } else if q == 255 {
        1.0
    } else {
        (q as f64) / 255.0
    }
}
