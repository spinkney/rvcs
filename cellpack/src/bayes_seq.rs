//! Path B: Hierarchical Bayesian Sequential Conditional Synthesizer.
//!
//! Models the full joint distribution over all `A` mixed-type native attributes via an exact
//! causal/survey sequential conditional factorization:
//!
//!   P(GEO) * prod_{t=1}^{A} P(X_{pi(t)} | X_{pa(pi(t))})
//!
//! Key statistical components:
//! 1. **Exact Mode-by-Mode Isometric `zero_sum_nd` Stan Helmert Operator:**
//!    Separable Kronecker product `(H_{K_0} (x) ... (x) H_{K_{D-1}}) vec(x)` built from the
//!    exact O(n) orthonormal Stan Helmert 1-D map (`H^T H = I`, `1^T H = 0`), plus exact O(prod K_d)
//!    adjoint transpose. Guarantees exact zero sums along every 1-D fiber in every mode, exact
//!    Frobenius isometry `||Z||_F == ||x||_2`, and exchangeable prior variance across all corners.
//! 2. **Exact Bayesian Geography Factor `P(STATE, REGION, DIVISION, PUMA)`:**
//!    Dirichlet-Multinomial posterior for `STATE`, exact deterministic `REGION|STATE` and
//!    `DIVISION|STATE`, and exact hierarchical per-state Dirichlet-Multinomial `PUMA|STATE`
//!    strictly over valid `(STATE, PUMA)` pairs (`0.00%` invalid geography pairs).
//! 3. **Stan BYM2 / ICAR Spatial Random Effects (`Bym2Graph`) + `STATE x Parent` 3-D Helmert
//!    Interactions + Hierarchical `(STATE, PUMA)` Shrinkage:**
//!    Reuses the exact Riebler-scaled 48-state + DC Queen adjacency graph (`s_ICAR = 0.525021`,
//!    AK/HI island singletons) with per-attribute Empirical Bayes `(rho_a, sigma_a^2)` spatial
//!    precision penalty directly inside every conditional multinomial regression, exact
//!    `(H_K^T diag(p) H_K - (H_K^T p)^2)` softmax Hessian curvature, full-data orthogonalized
//!    intercept + BYM2 `51x51` Newton-Laplace posterior Cholesky, and second-pass Helmert PUMA
//!    shrinkage with zero double-counting.
//! 4. **Non-Parametric Bayesian Conditional Continuous Draws (`PINCP`, `HINCP`, `ELEP`, `VALP`):**
//!    Exact hurdle/cap + threshold-aligned adaptive quantile bins modeled by the same BYM2 +
//!    isometric `zero_sum_nd` hierarchical multinomial engine, paired with bit-exact (`f32::to_bits`)
//!    Dirichlet Bayesian Bootstrap empirical atoms inside each bin (preserving exact `$10` ELEP
//!    grids, exact `$250k/$500k/$750k/$1M` VALP rounding heaps, exact caps, and exact `HINCP/PINCP`
//!    household structure).
//! 5. **Posterior Uncertainty Quantification & Ancestor-Pruned Exact Sequential Importance Sampling:**
//!    Supports genuine posterior parameter draws `theta^(m) ~ p(theta | D)` for credible interval
//!    calibration, plus ancestor-pruned unbiased Sequential Importance Sampling (SIS) for exact
//!    Rao-Blackwellized SQL evaluation (`COUNT`, `SUM`, `GROUP BY`) and conditional generation.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dataset::BitTable;
use crate::geo_icar::Bym2Graph;
use crate::native_schema::{
    CompiledQueryCondition, NativePerson, NativeSchema, TargetColDomain, box_muller,
};

// ============================================================================
// 1. Exact Mode-by-Mode Isometric `zero_sum_nd` Stan Helmert Operator
// ============================================================================

/// Exact O(n) 1-D orthonormal Stan Helmert sum-to-zero transform `H_K: R^{K-1} -> R^K`.
/// Satisfies `sum_i z[i] == 0` and `||z||_2 == ||y||_2` identically (`H^T H = I`, `1^T H = 0`).
#[inline]
pub fn zero_sum_constrain_1d(y: &[f64], out_z: &mut [f64]) {
    let n = y.len();
    debug_assert_eq!(out_z.len(), n + 1);
    out_z.fill(0.0);
    let mut acc = 0.0f64;
    for i in (0..n).rev() {
        let w = y[i] / (((i + 1) as f64) * ((i + 2) as f64)).sqrt();
        acc += w;
        out_z[i] += acc;
        out_z[i + 1] -= w * ((i + 1) as f64);
    }
}

/// Exact O(K) adjoint (transpose) `H_K^T: R^K -> R^{K-1}` of `zero_sum_constrain_1d`.
/// Satisfies `<H_K y, v> == <y, H_K^T v>` to machine precision.
#[inline]
pub fn zero_sum_constrain_1d_transpose(v: &[f64], out_g: &mut [f64]) {
    let n = out_g.len();
    debug_assert_eq!(v.len(), n + 1);
    let mut pref = 0.0f64;
    for i in 0..n {
        pref += v[i];
        out_g[i] = (pref - ((i + 1) as f64) * v[i + 1])
            / (((i + 1) as f64) * ((i + 2) as f64)).sqrt();
    }
}

/// Exact separable mode-by-mode isometric N-D sum-to-zero transform:
///   `Z = (H_{d_0+1} (x) H_{d_1+1} (x) ... (x) H_{d_{D-1}+1}) vec(x)`.
///
/// Maps unconstrained tensor `x` of shape `dims_in = [d_0, ..., d_{D-1}]` (each `d_m >= 1`)
/// to zero-sum tensor `Z` of shape `dims_out = [d_0 + 1, ..., d_{D-1} + 1]`.
pub fn zero_sum_nd_isometric(x: &[f64], dims_in: &[usize]) -> Vec<f64> {
    let d = dims_in.len();
    assert!(d >= 1, "dims_in must be non-empty");
    let expected_in: usize = dims_in.iter().product();
    assert_eq!(x.len(), expected_in, "x length must match prod(dims_in)");
    for &dm in dims_in {
        assert!(dm >= 1, "each dims_in[m] must be >= 1");
    }

    let mut cur = x.to_vec();
    let mut cur_dims = dims_in.to_vec();

    for axis in 0..d {
        let n_in = cur_dims[axis];
        let n_out = n_in + 1;
        let outer: usize = cur_dims[..axis].iter().product();
        let inner: usize = cur_dims[axis + 1..].iter().product();

        let mut next = vec![0.0f64; outer * n_out * inner];
        let mut line_in = vec![0.0f64; n_in];
        let mut line_out = vec![0.0f64; n_out];

        for o in 0..outer {
            let base_in = o * n_in * inner;
            let base_out = o * n_out * inner;
            if inner == 1 {
                zero_sum_constrain_1d(
                    &cur[base_in..base_in + n_in],
                    &mut next[base_out..base_out + n_out],
                );
            } else {
                for inn in 0..inner {
                    for k in 0..n_in {
                        line_in[k] = cur[base_in + k * inner + inn];
                    }
                    zero_sum_constrain_1d(&line_in, &mut line_out);
                    for k in 0..n_out {
                        next[base_out + k * inner + inn] = line_out[k];
                    }
                }
            }
        }
        cur = next;
        cur_dims[axis] = n_out;
    }
    cur
}

/// Exact adjoint (transpose) of `zero_sum_nd_isometric`:
/// maps gradient tensor `v` of shape `[d_0 + 1, ..., d_{D-1} + 1]` back to shape `dims_in`.
pub fn zero_sum_nd_isometric_transpose(v: &[f64], dims_in: &[usize]) -> Vec<f64> {
    let d = dims_in.len();
    assert!(d >= 1, "dims_in must be non-empty");
    let mut cur_dims: Vec<usize> = dims_in.iter().map(|&dm| dm + 1).collect();
    let expected_out: usize = cur_dims.iter().product();
    assert_eq!(v.len(), expected_out, "v length must match prod(dims_in + 1)");

    let mut cur = v.to_vec();
    for axis in (0..d).rev() {
        let n_in = dims_in[axis];
        let n_out = cur_dims[axis];
        let outer: usize = cur_dims[..axis].iter().product();
        let inner: usize = cur_dims[axis + 1..].iter().product();

        let mut next = vec![0.0f64; outer * n_in * inner];
        let mut line_out = vec![0.0f64; n_out];
        let mut line_in = vec![0.0f64; n_in];

        for o in 0..outer {
            let base_out = o * n_out * inner;
            let base_in = o * n_in * inner;
            if inner == 1 {
                zero_sum_constrain_1d_transpose(
                    &cur[base_out..base_out + n_out],
                    &mut next[base_in..base_in + n_in],
                );
            } else {
                for inn in 0..inner {
                    for k in 0..n_out {
                        line_out[k] = cur[base_out + k * inner + inn];
                    }
                    zero_sum_constrain_1d_transpose(&line_out, &mut line_in);
                    for k in 0..n_in {
                        next[base_in + k * inner + inn] = line_in[k];
                    }
                }
            }
        }
        cur = next;
        cur_dims[axis] = n_in;
    }
    cur
}

/// Fast diagonal pull-back across a 1-D Helmert matrix `H_K`:
/// returns exact diagonal `(H_K^T diag(diag_z) H_K)_{u, u}` for `u in 0..K-1`.
#[inline]
fn helmert_diag_pullback_1d(diag_z: &[f64], out_diag_y: &mut [f64]) {
    let n = out_diag_y.len();
    debug_assert_eq!(diag_z.len(), n + 1);
    let mut pref = 0.0f64;
    for u in 0..n {
        pref += diag_z[u];
        let uf = (u + 1) as f64;
        let denom = uf * (uf + 1.0);
        out_diag_y[u] = (pref + uf * uf * diag_z[u + 1]) / denom;
    }
}

/// Exact diagonal of the softmax Fisher information matrix in 1-D Helmert coordinates:
///   `(H_K^T (diag(p) - p p^T) H_K)_{u, u} = (H_K^T diag(p) H_K)_{u, u} - ((H_K^T p)_u)^2`.
/// Exact for all `K >= 2` (including `2 p (1 - p)` for `K = 2`) in `O(K)`!
#[inline]
fn helmert_softmax_fisher_diag_1d(p: &[f64], out_f: &mut [f64]) {
    let n = out_f.len();
    debug_assert_eq!(p.len(), n + 1);
    let mut pref = 0.0f64;
    for u in 0..n {
        pref += p[u];
        let uf = (u + 1) as f64;
        let denom = uf * (uf + 1.0);
        let term1 = (pref + uf * uf * p[u + 1]) / denom;
        let hp_u = (pref - uf * p[u + 1]) / denom.sqrt();
        out_f[u] = (term1 - hp_u * hp_u).max(0.0);
    }
}

/// Exact diagonal pull-back across N-D isometric Helmert `(H_0 (x) ... (x) H_{D-1})`
/// where the last axis is already in `(K_out - 1)` Helmert Fisher coordinates (`dims_in_leading`).
fn helmert_diag_pullback_leading(diag_leading_h: &[f64], dims_in_leading: &[usize], h_out: usize) -> Vec<f64> {
    let d = dims_in_leading.len();
    let mut cur_dims: Vec<usize> = dims_in_leading.iter().map(|&dm| dm + 1).collect();
    cur_dims.push(h_out);
    let mut cur = diag_leading_h.to_vec();
    for axis in (0..d).rev() {
        let n_in = dims_in_leading[axis];
        let n_out = cur_dims[axis];
        let outer: usize = cur_dims[..axis].iter().product();
        let inner: usize = cur_dims[axis + 1..].iter().product();
        let mut next = vec![0.0f64; outer * n_in * inner];
        let mut line_out = vec![0.0f64; n_out];
        let mut line_in = vec![0.0f64; n_in];
        for o in 0..outer {
            let base_out = o * n_out * inner;
            let base_in = o * n_in * inner;
            for inn in 0..inner {
                for k in 0..n_out {
                    line_out[k] = cur[base_out + k * inner + inn];
                }
                helmert_diag_pullback_1d(&line_out, &mut line_in);
                for k in 0..n_in {
                    next[base_in + k * inner + inn] = line_in[k];
                }
            }
        }
        cur = next;
        cur_dims[axis] = n_in;
    }
    cur
}

// ============================================================================
// 2. Probability, Cholesky & Exact Gamma/Dirichlet Posterior Samplers
// ============================================================================

/// Exact Gamma(alpha, scale=1) sampler using Marsaglia-Tsang (2000).
#[inline]
pub fn sample_gamma(alpha: f64, rng: &mut impl Rng) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha < 1.0 {
        let u: f64 = rng.gen_range(1e-12..1.0);
        return sample_gamma(alpha + 1.0, rng) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = box_muller(rng);
        let v0 = 1.0 + c * x;
        if v0 <= 0.0 {
            continue;
        }
        let v = v0 * v0 * v0;
        let u: f64 = rng.gen_range(1e-12..1.0);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Exact Dirichlet(alphas) posterior probability draw.
pub fn sample_dirichlet(alphas: &[f64], rng: &mut impl Rng) -> Vec<f64> {
    let mut out = Vec::with_capacity(alphas.len());
    let mut sum = 0.0f64;
    for &a in alphas {
        let g = if a > 1e-12 { sample_gamma(a, rng) } else { 0.0 };
        out.push(g);
        sum += g;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in &mut out {
            *v *= inv;
        }
    } else if !out.is_empty() {
        let u = 1.0 / (out.len() as f64);
        out.fill(u);
    }
    out
}

/// Dense SPD Cholesky factorization `A = L L^T` (`n x n` row-major). Returns `true` on success.
fn cholesky_factor(a: &[f64], n: usize, l_mat: &mut [f64]) -> bool {
    l_mat.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l_mat[i * n + k] * l_mat[j * n + k];
            }
            if i == j {
                if s <= 1e-12 || !s.is_finite() {
                    return false;
                }
                l_mat[i * n + i] = s.sqrt();
            } else {
                l_mat[i * n + j] = s / l_mat[j * n + j];
            }
        }
    }
    true
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
fn cholesky_solve_from_l(l_mat: &[f64], b: &[f64], n: usize, out_x: &mut [f64]) {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l_mat[i * n + j] * y[j];
        }
        y[i] = s / l_mat[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l_mat[j * n + i] * out_x[j];
        }
        out_x[i] = s / l_mat[i * n + i];
    }
}

/// Draw `delta ~ N(0, (L L^T)^{-1})` by solving `L^T delta = z` with `z ~ N(0, I_n)`.
fn cholesky_sample_precision(l_mat: &[f64], n: usize, rng: &mut impl Rng) -> Vec<f64> {
    let mut z = vec![0.0f64; n];
    for i in 0..n {
        z[i] = box_muller(rng);
    }
    let mut delta = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = z[i];
        for j in (i + 1)..n {
            s -= l_mat[j * n + i] * delta[j];
        }
        delta[i] = s / l_mat[i * n + i];
    }
    delta
}

#[inline]
fn sample_categorical(probs: &[f64], rng: &mut impl Rng) -> usize {
    let u: f64 = rng.gen_range(0.0..1.0);
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

// ============================================================================
// 3. Column-Major Native Row Matrix & Survey Causal Ordering
// ============================================================================

/// Identifier of a node in the sequential conditional DAG (either categorical or continuous).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeqAttrRef {
    Cat(usize),  // index into schema.cat_attr_indices
    Cont(usize), // index into schema.cont_attr_indices
}

/// Column-major decoded dataset used strictly during fitting (freed after build).
/// Recover exact f64 normalized value from f32 BitTable target so integer-dollar cutpoints
/// (e.g. `$250/$600` or `$40,000/$250,000` that round down by ~1e-8 in f32) match `TargetColDomain`
/// bit-for-bit with zero threshold leakage.
#[inline]
fn snap_norm_f64(y_f32: f32, max_val: f64) -> f64 {
    let y = (y_f32 as f64).clamp(0.0, 1.0);
    if max_val >= 10.0 && y > 0.0 && y < 1.0 {
        let nat = y * max_val;
        let rounded = nat.round();
        if (nat - rounded).abs() <= (max_val * 2e-7).max(1e-3) {
            return (rounded / max_val).clamp(0.0, 1.0);
        }
    }
    y
}

struct NativeRowMatrix {
    num_rows: usize,
    cat_cols: Vec<Vec<u16>>,
    cont_vals: Vec<Vec<f64>>,
    /// `0 = zero/NA`, `1 = interior (0, 1)`, `2 = neg`, `3 = exact cap`.
    cont_state: Vec<Vec<u8>>,
    /// Fine adaptive non-parametric bins aligned with all schema cutpoints.
    cont_bins: Vec<Vec<u16>>,
    /// Compact 8-bin coarse quantile view of each continuous target (for 3-D interaction tensors!).
    cont_coarse: Vec<Vec<u16>>,
    /// 4 smooth spline features per continuous target (`[is_zero_or_neg, is_cap, std_log, std_log^2]`).
    cont_splines: Vec<Vec<[f32; 4]>>,
    cont_bin_specs: Vec<ContBinSpec>,
}

/// Non-parametric discretization specification for one continuous target `Y_t`.
#[derive(Debug, Clone)]
pub struct ContBinSpec {
    pub cont_pos: usize,
    pub target_idx: usize,
    pub max_val: f64,
    pub has_neg: bool,
    pub has_na: bool,
    pub zero_bin: u16,
    pub neg_bin: Option<u16>,
    pub cap_bin: u16,
    pub first_int_bin: u16,
    pub int_edges: Vec<f64>,
    pub num_bins: usize,
    /// Deterministic mapping `fine_bin -> coarse_bin in 0..num_coarse_bins` (compact `<= 8` bins).
    pub bin_to_coarse: Vec<u8>,
    pub num_coarse_bins: usize,
    pub log_mean: f64,
    pub log_std: f64,
}

impl ContBinSpec {
    #[inline]
    pub fn bin_of(&self, y_norm: f64, state: u8) -> u16 {
        if state == 2 {
            if let Some(nb) = self.neg_bin {
                return nb;
            }
            return self.zero_bin;
        }
        if state == 0 || y_norm <= 0.0 {
            return self.zero_bin;
        }
        if state == 3 || y_norm >= 1.0 - 1e-6 {
            return self.cap_bin;
        }
        let n_int = self.int_edges.len().saturating_sub(1);
        if n_int == 0 {
            return self.cap_bin;
        }
        let idx = self
            .int_edges
            .partition_point(|&e| e <= y_norm + 1e-9)
            .saturating_sub(1)
            .min(n_int - 1);
        self.first_int_bin + (idx as u16)
    }

    #[inline]
    pub fn coarse_of_bin(&self, fine_bin: usize) -> usize {
        self.bin_to_coarse
            .get(fine_bin)
            .copied()
            .unwrap_or(0) as usize
    }

    #[inline]
    pub fn spline_of(&self, y_norm: f64, hurdle_cls: u8) -> [f64; 4] {
        let is_zn = if hurdle_cls != 1 || y_norm <= 0.0 { 1.0 } else { 0.0 };
        let is_cap = if hurdle_cls == 1 && y_norm >= 1.0 - 1e-6 { 1.0 } else { 0.0 };
        let z = if hurdle_cls == 1 && y_norm > 0.0 {
            ((y_norm.max(1e-6).ln() - self.log_mean) / self.log_std).clamp(-3.5, 3.5)
        } else {
            0.0
        };
        [is_zn, is_cap, z, (z * z - 1.0).clamp(-3.0, 6.0)]
    }

    pub fn allowed_bins_for_domain(&self, dom: &TargetColDomain) -> Vec<u16> {
        let mut out = Vec::new();
        if dom.allow_zero {
            out.push(self.zero_bin);
        }
        if let Some(nb) = self.neg_bin {
            if dom.allow_neg {
                out.push(nb);
            }
        }
        let n_int = self.int_edges.len().saturating_sub(1);
        for bi in 0..n_int {
            let b_lo = self.int_edges[bi];
            let b_hi = self.int_edges[bi + 1];
            let mid = 0.5 * (b_lo + b_hi);
            let overlaps = dom.intervals.iter().any(|&(d_lo, d_hi)| {
                let hi_eff = d_hi.min(1.0);
                (b_hi > d_lo + 1e-9 && b_lo < hi_eff - 1e-9)
                    || (mid >= d_lo - 1e-9 && (d_hi > 1.0 || mid < d_hi - 1e-9))
            });
            if overlaps {
                out.push(self.first_int_bin + (bi as u16));
            }
        }
        if dom.contains(1.0, 1) {
            out.push(self.cap_bin);
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Extract column-major native representation + threshold-aligned non-parametric continuous bins.
fn build_native_row_matrix(
    table: &BitTable,
    schema: &NativeSchema,
    target_int_bins: usize,
) -> NativeRowMatrix {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let n_cat = schema.cat_attr_indices.len();
    let n_cont = schema.cont_attr_indices.len();

    let cat_cols: Vec<Vec<u16>> = (0..n_cat)
        .into_par_iter()
        .map(|cat_pos| {
            let attr = &schema.attributes[schema.cat_attr_indices[cat_pos]];
            let mut col = vec![0u16; n];
            if attr.kind == "categorical" {
                let other_cls = (attr.num_classes - 1) as u16;
                let cids = &attr.col_ids;
                for r in 0..n {
                    let row = &table.words[r * wpr..(r + 1) * wpr];
                    let mut hit = if attr.has_other { other_cls } else { 0u16 };
                    for (li, &cid) in cids.iter().enumerate() {
                        if ((row[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            hit = li as u16;
                            break;
                        }
                    }
                    col[r] = hit;
                }
            } else {
                let mut bm_to_state: HashMap<u64, u16> =
                    HashMap::with_capacity(attr.state_bitmasks.len() * 2);
                for (si, &bm) in attr.state_bitmasks.iter().enumerate() {
                    bm_to_state.insert(bm, si as u16);
                }
                let cids = &attr.col_ids;
                for r in 0..n {
                    let row = &table.words[r * wpr..(r + 1) * wpr];
                    let mut pat = 0u64;
                    for (bp, &cid) in cids.iter().enumerate() {
                        if ((row[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            pat |= 1u64 << bp;
                        }
                    }
                    col[r] = *bm_to_state.get(&pat).unwrap_or(&0);
                }
            }
            col
        })
        .collect();

    let mut cont_vals = Vec::with_capacity(n_cont);
    let mut cont_state = Vec::with_capacity(n_cont);
    let mut cont_bins = Vec::with_capacity(n_cont);
    let mut cont_coarse = Vec::with_capacity(n_cont);
    let mut cont_splines = Vec::with_capacity(n_cont);
    let mut cont_bin_specs = Vec::with_capacity(n_cont);

    for cont_pos in 0..n_cont {
        let attr = &schema.attributes[schema.cont_attr_indices[cont_pos]];
        let t_idx = attr.target_idx.unwrap();
        let raw_t = &table.targets[t_idx];
        let mut vals = vec![0.0f64; n];
        let mut st = vec![0u8; n];
        let mut int_sample = Vec::with_capacity((n / 4).max(4096));
        let stride = (n / 150_000).max(1);
        let mut log_sum = 0.0f64;
        let mut log_sq = 0.0f64;
        let mut log_cnt = 0usize;

        for r in 0..n {
            let row = &table.words[r * wpr..(r + 1) * wpr];
            let is_neg = attr
                .has_neg_col
                .is_some_and(|cid| ((row[cid >> 6] >> (cid & 63)) & 1) != 0);
            let is_na = attr
                .has_na_col
                .is_some_and(|cid| ((row[cid >> 6] >> (cid & 63)) & 1) != 0);
            let y = snap_norm_f64(raw_t[r], attr.max_val);
            if is_neg {
                vals[r] = 0.0;
                st[r] = 2;
            } else if is_na || y <= 0.0 {
                vals[r] = 0.0;
                st[r] = 0;
            } else if y >= 1.0 - 1e-6 {
                vals[r] = 1.0;
                st[r] = 3;
                log_cnt += 1;
            } else {
                vals[r] = y;
                st[r] = 1;
                let lv = y.max(1e-6).ln();
                log_sum += lv;
                log_sq += lv * lv;
                log_cnt += 1;
                if r % stride == 0 {
                    int_sample.push(y);
                }
            }
        }
        let log_mean = if log_cnt > 0 { log_sum / (log_cnt as f64) } else { -1.5 };
        let log_var = if log_cnt > 1 {
            (log_sq / (log_cnt as f64) - log_mean * log_mean).max(0.05)
        } else {
            1.0
        };
        let log_std = log_var.sqrt();

        // Start with ALL exact schema cutpoints in (0, 1) so zero bins ever straddle query thresholds!
        let mut schema_cuts: Vec<f64> = vec![0.0, 1.0];
        for dom in &attr.col_domains {
            for &(lo, hi) in &dom.intervals {
                if lo > 1e-6 && lo < 1.0 - 1e-6 {
                    schema_cuts.push(lo);
                }
                if hi > 1e-6 && hi < 1.0 - 1e-6 {
                    schema_cuts.push(hi);
                }
            }
        }
        schema_cuts.sort_by(|a, b| a.total_cmp(b));
        let mut edges = Vec::new();
        for v in schema_cuts {
            if edges.last().is_none_or(|&prev| v > prev + 1e-5) {
                edges.push(v);
            }
        }
        // Only add extra quantile cuts if schema cuts alone give fewer than `target_int_bins` interior bins
        int_sample.sort_by(|a, b| a.total_cmp(b));
        if edges.len().saturating_sub(1) < target_int_bins && !int_sample.is_empty() {
            let need = target_int_bins;
            for q in 1..need {
                let idx = (int_sample.len() * q) / need;
                let v = int_sample[idx.min(int_sample.len() - 1)];
                if v > 1e-6 && v < 1.0 - 1e-6 && edges.iter().all(|&e| (e - v).abs() > 0.015) {
                    edges.push(v);
                }
            }
            edges.sort_by(|a, b| a.total_cmp(b));
        }
        if edges.len() < 2 {
            edges = vec![0.0, 1.0];
        }

        let n_int = edges.len() - 1;
        let zero_bin = 0u16;
        let (neg_bin, first_int_bin) = if attr.has_neg_col.is_some() {
            (Some(1u16), 2u16)
        } else {
            (None, 1u16)
        };
        let cap_bin = first_int_bin + (n_int as u16);
        let num_bins = (cap_bin as usize) + 1;

        // Build compact 8-bin coarse mapping: 0=zero/neg, 1..=6=6 interior buckets, 7=cap
        let n_int_coarse = 6usize.min(n_int.max(1));
        let mut bin_to_coarse = vec![0u8; num_bins];
        bin_to_coarse[zero_bin as usize] = 0;
        if let Some(nb) = neg_bin {
            bin_to_coarse[nb as usize] = 0;
        }
        for bi in 0..n_int {
            let cb = 1 + ((bi * n_int_coarse) / n_int.max(1)).min(n_int_coarse - 1);
            bin_to_coarse[(first_int_bin as usize) + bi] = cb as u8;
        }
        let cap_coarse = (1 + n_int_coarse) as u8;
        bin_to_coarse[cap_bin as usize] = cap_coarse;
        let num_coarse_bins = (cap_coarse as usize) + 1;

        let spec = ContBinSpec {
            cont_pos,
            target_idx: t_idx,
            max_val: attr.max_val,
            has_neg: attr.has_neg_col.is_some(),
            has_na: attr.has_na_col.is_some(),
            zero_bin,
            neg_bin,
            cap_bin,
            first_int_bin,
            int_edges: edges,
            num_bins,
            bin_to_coarse,
            num_coarse_bins,
            log_mean,
            log_std,
        };

        let mut bins = vec![0u16; n];
        let mut coarse = vec![0u16; n];
        let mut splines = vec![[0.0f32; 4]; n];
        for r in 0..n {
            let fb = spec.bin_of(vals[r] as f64, st[r]);
            bins[r] = fb;
            coarse[r] = spec.coarse_of_bin(fb as usize) as u16;
            let h_cls = match st[r] {
                0 => 0,
                2 => 2,
                _ => 1,
            };
            let sp = spec.spline_of(vals[r] as f64, h_cls);
            splines[r] = [sp[0] as f32, sp[1] as f32, sp[2] as f32, sp[3] as f32];
        }

        cont_vals.push(vals);
        cont_state.push(st);
        cont_bins.push(bins);
        cont_coarse.push(coarse);
        cont_splines.push(splines);
        cont_bin_specs.push(spec);
    }

    NativeRowMatrix {
        num_rows: n,
        cat_cols,
        cont_vals,
        cont_state,
        cont_bins,
        cont_coarse,
        cont_splines,
        cont_bin_specs,
    }
}

/// Canonical causal/survey topological ordering for ACS PUMS (places parents before derived
/// variables and components before summary totals, while falling back cleanly for arbitrary schemas).
fn build_topological_order(schema: &NativeSchema) -> Vec<SeqAttrRef> {
    const PRIORITY: &[(&str, usize)] = &[
        // Block 0: Exact Geography
        ("STATE", 10),
        ("ST", 10),
        ("REGION", 11),
        ("DIVISION", 12),
        ("PUMA", 13),
        // Block 1: Core person demographics (precede HH composition, education, income, and tenure!)
        ("AGEP", 20),
        ("SEX", 21),
        ("MAR", 22),
        ("RAC1P", 25),
        ("RAC2P", 26),
        ("RAC3P", 27),
        ("RACNUM", 28),
        ("RACWHT", 29),
        ("RACBLK", 30),
        ("RACASN", 31),
        ("RACAIAN", 32),
        ("HISP", 33),
        ("NATIVITY", 35),
        ("CIT", 36),
        ("WAOB", 37),
        ("POBP", 38),
        ("YOEP", 39),
        ("DECADE", 40),
        ("ANC", 41),
        ("ANC1P", 42),
        ("ANC2P", 43),
        ("LANX", 45),
        ("ENG", 46),
        ("LANP", 47),
        // Block 2: Household composition & family structure (directly conditioned on AGEP, SEX, MAR!)
        ("NP", 50),
        ("HHT", 51),
        ("HHT2", 52),
        ("NPF", 53),
        ("NOC", 54),
        ("R18", 55),
        ("R65", 56),
        ("MULTG", 57),
        ("PARTNER", 58),
        ("RELSHIPP", 59),
        ("MARHT", 60),
        ("MARHM", 61),
        ("MARHD", 62),
        ("MARHW", 63),
        ("MARHYP", 64),
        ("PAOC", 65),
        ("OC", 66),
        ("RC", 67),
        // Block 3: Education & Labor Force
        ("SCH", 75),
        ("SCHG", 76),
        ("SCHL", 77),
        ("FOD1P", 78),
        ("FOD2P", 79),
        ("SCIENGP", 80),
        ("SCIENGRLP", 81),
        ("ESR", 85),
        ("WRK", 86),
        ("WKL", 87),
        ("COW", 88),
        ("WKHP", 89),
        ("WKWN", 90),
        ("NWAB", 91),
        ("NWAV", 92),
        ("NWLA", 93),
        ("NWLK", 94),
        ("ESP", 95),
        ("OCCP", 96),
        ("INDP", 97),
        ("WIF", 98),
        // Block 4: Income components -> PINCP -> HINCP -> POVPIP & FS
        ("WAGP", 105),
        ("SEMP", 106),
        ("PERNP", 107),
        ("RETP", 108),
        ("INTP", 109),
        ("SSP", 110),
        ("SSIP", 111),
        ("OIP", 112),
        ("PAP", 113),
        ("PINCP", 115),
        ("HINCP", 120),
        ("POVPIP", 125),
        ("FS", 126),
        ("PWGTP", 127),
        // Block 5: Housing Tenure (directly conditioned on AGEP, MAR, HHT, HINCP!), Property Value & Costs
        ("TEN", 135),
        ("BLD", 140),
        ("YRBLT", 141),
        ("RMSP", 142),
        ("BDSP", 143),
        ("ACR", 144),
        ("MV", 145),
        ("HFL", 146),
        ("VEH", 147),
        ("VALP", 150),
        ("ELEFP", 152),
        ("ELEP", 155),
        ("GASFP", 158),
        ("GASP", 159),
        ("WATFP", 160),
        ("WATP", 161),
        ("MRGP", 162),
        ("TAXAMT", 163),
        ("INSP", 164),
        ("SMOCP", 165),
        ("OCPIP", 166),
        ("RNTP", 167),
        ("GRNTP", 168),
        ("GRPIP", 169),
        // Block 6: Commuting, Migration, Health Insurance, Disability, Military, Fertility, Internet
        ("JWTRNS", 175),
        ("DRIVESP", 176),
        ("JWRIP", 177),
        ("JWMNP", 178),
        ("JWDP", 179),
        ("JWAP", 180),
        ("POWSP", 181),
        ("MIG", 183),
        ("MIGSP", 184),
        // Summary coverage/disability gates BEFORE component indicators so 6-way OR boundaries are exact!
        ("HICOV", 190),
        ("PRIVCOV", 191),
        ("PUBCOV", 192),
        ("HINS3", 193),
        ("HINS4", 194),
        ("HINS6", 195),
        ("HINS1", 196),
        ("HINS2", 197),
        ("HINS5", 198),
        ("HINS7", 199),
        ("DIS", 205),
        ("DPHY", 206),
        ("DREM", 207),
        ("DEAR", 208),
        ("DOUT", 209),
        ("DEYE", 210),
        ("DDRS", 211),
        ("MIL", 215),
        ("VPS", 216),
        ("DRATX", 217),
        ("DRAT", 218),
        ("FER", 220),
        ("GCL", 221),
        ("GCR", 222),
        ("ACCESSINET", 225),
        ("BROADBND", 226),
        ("HISPEED", 227),
        ("SATELLITE", 228),
        ("SMARTPHONE", 229),
        ("LAPTOP", 230),
        ("TABLET", 231),
        ("COMPOTHX", 232),
    ];

    let prio_map: HashMap<&str, usize> = PRIORITY.iter().copied().collect();
    let mut items: Vec<(usize, usize, SeqAttrRef)> = Vec::new();
    for (cat_pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let name = schema.attributes[ai].name.as_str();
        let pr = prio_map.get(name).copied().unwrap_or(500 + ai);
        items.push((pr, ai, SeqAttrRef::Cat(cat_pos)));
    }
    for (cont_pos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        let name = schema.attributes[ai].name.as_str();
        let pr = prio_map.get(name).copied().unwrap_or(800 + ai);
        items.push((pr, ai, SeqAttrRef::Cont(cont_pos)));
    }
    items.sort_by_key(|&(pr, ai, _)| (pr, ai));
    items.into_iter().map(|(_, _, r)| r).collect()
}

// ============================================================================
// 4. Information-Theoretic Parent & 2-Way / State Interaction Discovery
// ============================================================================

fn mutual_info_discrete(
    y: &[u16],
    k_y: usize,
    x: &[u16],
    k_x: usize,
    sample_rows: &[usize],
) -> (f64, f64) {
    let n = sample_rows.len() as f64;
    if n <= 1.0 || k_y <= 1 || k_x <= 1 {
        return (0.0, 0.0);
    }
    let mut cy = vec![0usize; k_y];
    let mut cx = vec![0usize; k_x];
    let mut cxy = vec![0usize; k_x * k_y];
    for &r in sample_rows {
        let xi = x[r] as usize;
        let yi = y[r] as usize;
        cx[xi] += 1;
        cy[yi] += 1;
        cxy[xi * k_y + yi] += 1;
    }
    let mut hy = 0.0f64;
    for &c in &cy {
        if c > 0 {
            let p = c as f64 / n;
            hy -= p * p.ln();
        }
    }
    let mut hy_given_x = 0.0f64;
    for xi in 0..k_x {
        let nx = cx[xi];
        if nx == 0 {
            continue;
        }
        let nxf = nx as f64;
        let row = &cxy[xi * k_y..(xi + 1) * k_y];
        let mut h_loc = 0.0f64;
        for &c in row {
            if c > 0 {
                let p = c as f64 / nxf;
                h_loc -= p * p.ln();
            }
        }
        hy_given_x += (nxf / n) * h_loc;
    }
    ((hy - hy_given_x).max(0.0), hy_given_x.max(0.0))
}

fn cond_entropy_tuple(
    y: &[u16],
    k_y: usize,
    parents: &[(&[u16], usize)],
    sample_rows: &[usize],
) -> f64 {
    let mut prod = 1usize;
    for &(_, k) in parents {
        prod = prod.saturating_mul(k);
    }
    if prod == 0 || prod > 8192 || sample_rows.is_empty() {
        return f64::INFINITY;
    }
    let mut c_cell = vec![0usize; prod];
    let mut c_joint = vec![0usize; prod * k_y];
    for &r in sample_rows {
        let mut idx = 0usize;
        for &(col, k) in parents {
            idx = idx * k + (col[r] as usize);
        }
        let yi = y[r] as usize;
        c_cell[idx] += 1;
        c_joint[idx * k_y + yi] += 1;
    }
    let n = sample_rows.len() as f64;
    let mut h = 0.0f64;
    for ci in 0..prod {
        let nc = c_cell[ci];
        if nc == 0 {
            continue;
        }
        let ncf = nc as f64;
        let row = &c_joint[ci * k_y..(ci + 1) * k_y];
        let mut h_loc = 0.0f64;
        for &c in row {
            if c > 0 {
                let p = c as f64 / ncf;
                h_loc -= p * p.ln();
            }
        }
        h += (ncf / n) * h_loc;
    }
    h
}

/// Check if predecessor `x` has a near-deterministic one-sided implication `P(Y = y_0 | X = v) >= 0.996`
/// (catches rare disjunctive Boolean components like `HINS5 -> PRIVCOV`, `HINS6 -> PUBCOV`, `DREM -> DIS`).
fn has_strong_implication(
    y: &[u16],
    k_y: usize,
    x: &[u16],
    k_x: usize,
    sample_rows: &[usize],
) -> bool {
    if k_x > 8 || k_y > 8 {
        return false;
    }
    let mut cx = vec![0usize; k_x];
    let mut cxy = vec![0usize; k_x * k_y];
    let mut cy = vec![0usize; k_y];
    for &r in sample_rows {
        let xi = x[r] as usize;
        let yi = y[r] as usize;
        cx[xi] += 1;
        cy[yi] += 1;
        cxy[xi * k_y + yi] += 1;
    }
    let n = sample_rows.len().max(1) as f64;
    for xi in 0..k_x {
        if cx[xi] < 60 {
            continue;
        }
        for yi in 0..k_y {
            let p_cond = (cxy[xi * k_y + yi] as f64) / (cx[xi] as f64);
            let p_marg = (cy[yi] as f64) / n;
            if p_cond >= 0.996 && p_marg <= 0.96 {
                return true;
            }
        }
    }
    false
}

/// Parent discovery result for one node.
#[derive(Debug, Clone)]
struct DiscoveredParents {
    exact_tuple: Option<Vec<SeqAttrRef>>,
    main_parents: Vec<SeqAttrRef>,
    /// Selected 2-way synergistic pairs `(idx_a, idx_b, coarse_a, coarse_b)` indexing into `main_parents`.
    inter_pairs: Vec<(usize, usize, bool, bool)>,
    /// Selected `STATE x main_parents[idx]` isometric 3-D interactions `(idx, use_coarse)` (up to 2).
    state_inters: Vec<(usize, bool)>,
    cont_parents: Vec<usize>,
    puma_cond_mi: f64,
}

fn get_discrete_col<'a>(mat: &'a NativeRowMatrix, r: SeqAttrRef, coarse: bool) -> &'a [u16] {
    match r {
        SeqAttrRef::Cat(cp) => &mat.cat_cols[cp],
        SeqAttrRef::Cont(cp) => {
            if coarse {
                &mat.cont_coarse[cp]
            } else {
                &mat.cont_bins[cp]
            }
        }
    }
}

fn discrete_cardinality(
    schema: &NativeSchema,
    mat: &NativeRowMatrix,
    r: SeqAttrRef,
    coarse: bool,
) -> usize {
    match r {
        SeqAttrRef::Cat(cp) => schema.attributes[schema.cat_attr_indices[cp]].num_classes,
        SeqAttrRef::Cont(cp) => {
            if coarse {
                mat.cont_bin_specs[cp].num_coarse_bins
            } else {
                mat.cont_bin_specs[cp].num_bins
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn discover_parents(
    schema: &NativeSchema,
    mat: &NativeRowMatrix,
    target_y: &[u16],
    k_y: usize,
    predecessors: &[SeqAttrRef],
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
    sample_rows: &[usize],
    max_parents: usize,
    max_inter_pairs: usize,
) -> DiscoveredParents {
    let mut mi_scores: Vec<(SeqAttrRef, f64, f64, usize)> = Vec::new();
    let mut hy_ref = 0.0f64;
    {
        let mut cy = vec![0usize; k_y];
        for &r in sample_rows {
            cy[target_y[r] as usize] += 1;
        }
        let nf = sample_rows.len().max(1) as f64;
        for &c in &cy {
            if c > 0 {
                let p = c as f64 / nf;
                hy_ref -= p * p.ln();
            }
        }
    }

    for &pred in predecessors {
        let kp = discrete_cardinality(schema, mat, pred, false);
        if kp <= 1 {
            continue;
        }
        let col = get_discrete_col(mat, pred, false);
        let (mi, hy_x) = mutual_info_discrete(target_y, k_y, col, kp, sample_rows);
        mi_scores.push((pred, mi, hy_x, kp));
    }
    mi_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Check Miller-Madow bias-corrected conditional MI `I(Y; PUMA | STATE)`
    let mut puma_cond_mi = 0.0f64;
    let mut state_mi = 0.0f64;
    if let Some(st_pos) = state_cat_pos {
        if predecessors.contains(&SeqAttrRef::Cat(st_pos)) {
            let k_st = discrete_cardinality(schema, mat, SeqAttrRef::Cat(st_pos), false);
            let (mi_st, h_st) =
                mutual_info_discrete(target_y, k_y, &mat.cat_cols[st_pos], k_st, sample_rows);
            state_mi = mi_st;
            if let Some(pu_pos) = puma_cat_pos {
                if predecessors.contains(&SeqAttrRef::Cat(pu_pos)) {
                    let mut sp_cnt: HashMap<u32, Vec<usize>> = HashMap::new();
                    for &r in sample_rows {
                        let key = ((mat.cat_cols[st_pos][r] as u32) << 16)
                            | (mat.cat_cols[pu_pos][r] as u32);
                        let entry = sp_cnt.entry(key).or_insert_with(|| vec![0usize; k_y]);
                        entry[target_y[r] as usize] += 1;
                    }
                    let nf = sample_rows.len().max(1) as f64;
                    let mut h_sp = 0.0f64;
                    let mut df_pen = 0.0f64;
                    for counts in sp_cnt.values() {
                        let tot: usize = counts.iter().sum();
                        if tot == 0 {
                            continue;
                        }
                        let tf = tot as f64;
                        let mut h_loc = 0.0f64;
                        for &c in counts {
                            if c > 0 {
                                let p = c as f64 / tf;
                                h_loc -= p * p.ln();
                            }
                        }
                        h_sp += (tf / nf) * h_loc;
                        df_pen += ((k_y.saturating_sub(1)) as f64) / (2.0 * nf);
                    }
                    puma_cond_mi = (h_st - h_sp - df_pen).max(0.0);
                }
            }
        }
    }

    // 2. Exact deterministic / near-deterministic discrete rule search (catches PRIVCOV, PUBCOV,
    //    HICOV, DIS, REGION, DIVISION, JWRIP, RACNUM, RAC1P, pure XOR, etc. automatically!)
    let mut exact_tuple: Option<Vec<SeqAttrRef>> = None;
    if hy_ref > 1e-6 && k_y <= 32 {
        // Single-parent exact rule
        for &(pred, _mi, hy_x, kp) in mi_scores.iter().take(16) {
            if Some(pred) == puma_cat_pos.map(SeqAttrRef::Cat) {
                continue;
            }
            if kp <= 128 && hy_x < 0.0025 {
                exact_tuple = Some(vec![pred]);
                break;
            }
        }
        // Multi-parent exact Boolean/categorical formula search: prioritize low-K categoricals &
        // one-sided implications (so rare HINS5/HINS6/DREM components are NEVER crowded out!).
        if exact_tuple.is_none() {
            let mut cands: Vec<(SeqAttrRef, usize)> = Vec::new();
            let mut seen_c: HashSet<SeqAttrRef> = HashSet::new();
            // First include ALL low-K categorical predecessors with a strong one-sided implication!
            for &(p, _mi, _hy, kp) in &mi_scores {
                if matches!(p, SeqAttrRef::Cat(_))
                    && kp <= 8
                    && Some(p) != puma_cat_pos.map(SeqAttrRef::Cat)
                    && has_strong_implication(target_y, k_y, get_discrete_col(mat, p, false), kp, sample_rows)
                {
                    if seen_c.insert(p) {
                        cands.push((p, kp));
                    }
                }
            }
            // Add top-32 low-K categoricals by marginal MI
            for &(p, _mi, _hy, kp) in &mi_scores {
                if cands.len() >= 40 {
                    break;
                }
                if matches!(p, SeqAttrRef::Cat(_))
                    && kp <= 16
                    && Some(p) != puma_cat_pos.map(SeqAttrRef::Cat)
                    && seen_c.insert(p)
                {
                    cands.push((p, kp));
                }
            }

            let mut tuple_preds: Vec<SeqAttrRef> = Vec::new();
            let mut cur_prod = 1usize;
            let mut cur_h = hy_ref;
            for _step in 0..6 {
                let mut best_cand: Option<(SeqAttrRef, usize, f64)> = None;
                for &(cand, kc) in &cands {
                    if tuple_preds.contains(&cand) || cur_prod.saturating_mul(kc) > 512 {
                        continue;
                    }
                    let mut cols: Vec<(&[u16], usize)> = tuple_preds
                        .iter()
                        .map(|&p| {
                            (
                                get_discrete_col(mat, p, false),
                                discrete_cardinality(schema, mat, p, false),
                            )
                        })
                        .collect();
                    cols.push((get_discrete_col(mat, cand, false), kc));
                    let h = cond_entropy_tuple(target_y, k_y, &cols, sample_rows);
                    if h + 1e-4 < cur_h && best_cand.is_none_or(|b| h < b.2) {
                        best_cand = Some((cand, kc, h));
                    }
                }
                if let Some((best_p, best_k, best_h)) = best_cand {
                    tuple_preds.push(best_p);
                    cur_prod *= best_k;
                    cur_h = best_h;
                    if cur_h < 0.0025 {
                        exact_tuple = Some(tuple_preds.clone());
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    // 3. Forward Conditional-MI + mRMR Parent Selection!
    let mut main_parents: Vec<SeqAttrRef> = Vec::new();
    let skip_state = state_cat_pos.map(SeqAttrRef::Cat);
    let skip_puma = puma_cat_pos.map(SeqAttrRef::Cat);

    let pool: Vec<(SeqAttrRef, f64, usize)> = mi_scores
        .iter()
        .filter(|&&(p, _, _, _)| Some(p) != skip_state && Some(p) != skip_puma)
        .take(40)
        .map(|&(p, mi, _, kp)| (p, mi, kp))
        .collect();

    let eff_max_parents = if k_y >= 50 {
        max_parents.min(7)
    } else if k_y >= 24 {
        max_parents.min(10)
    } else {
        max_parents
    };

    // Detect pure 2-way XOR synergy (zero marginal MI!) over low-K predecessors
    let mut synergy_seed: Option<(SeqAttrRef, SeqAttrRef, f64)> = None;
    {
        let syn_pool: Vec<(SeqAttrRef, f64, usize)> = mi_scores
            .iter()
            .filter(|&&(p, _, _, kp)| kp <= 16 && Some(p) != skip_state && Some(p) != skip_puma)
            .take(12)
            .map(|&(p, mi, _, kp)| (p, mi, kp))
            .collect();
        for i in 0..syn_pool.len() {
            let (pa, mi_a, ka) = syn_pool[i];
            for j in (i + 1)..syn_pool.len() {
                let (pb, mi_b, kb) = syn_pool[j];
                if ka * kb > 128 {
                    continue;
                }
                let h_ab = cond_entropy_tuple(
                    target_y,
                    k_y,
                    &[
                        (get_discrete_col(mat, pa, false), ka),
                        (get_discrete_col(mat, pb, false), kb),
                    ],
                    sample_rows,
                );
                let syn = (hy_ref - h_ab) - (mi_a + mi_b);
                if syn > 0.05 && synergy_seed.is_none_or(|b| syn > b.2) {
                    synergy_seed = Some((pa, pb, syn));
                }
            }
        }
    }
    if let Some((pa, pb, _)) = synergy_seed {
        main_parents.push(pa);
        if !main_parents.contains(&pb) {
            main_parents.push(pb);
        }
    }

    // Step 3a: Pick #1 highest-MI parent if not already seeded
    if main_parents.is_empty() {
        if let Some(&(p0, mi0, _)) = pool.first() {
            if mi0 > 0.0003 {
                main_parents.push(p0);
            }
        }
    }

    // Step 3b: Compute TRUE conditional MI `I(Y; X_c | p_0_coarse)` across ALL predecessors
    // (this immediately discovers orthogonal formula co-parents like `NP` given `HINCP` for `POVPIP`!)
    let mut cmi_map: HashMap<SeqAttrRef, f64> = HashMap::new();
    if let Some(&p0) = main_parents.first() {
        let use_c0 = matches!(p0, SeqAttrRef::Cont(_));
        let k0 = discrete_cardinality(schema, mat, p0, use_c0);
        if k0 <= 32 {
            let col0 = get_discrete_col(mat, p0, use_c0);
            let (_, h_y_p0) = mutual_info_discrete(target_y, k_y, col0, k0, sample_rows);
            for &(cand, _mi_y, _hy_c, kc_raw) in mi_scores
                .iter()
                .filter(|&&(p, _, _, _)| p != p0 && Some(p) != skip_state && Some(p) != skip_puma)
                .take(55)
            {
                let use_cc = matches!(cand, SeqAttrRef::Cont(_));
                let kc = discrete_cardinality(schema, mat, cand, use_cc);
                if kc <= 1 || k0 * kc > 1024 {
                    continue;
                }
                let col_c = get_discrete_col(mat, cand, use_cc);
                let h_y_0c = cond_entropy_tuple(target_y, k_y, &[(col0, k0), (col_c, kc)], sample_rows);
                let df_pen = ((k0 * (kc - 1) * (k_y - 1)) as f64)
                    / (2.0 * sample_rows.len().max(1) as f64);
                let cmi = (h_y_p0 - h_y_0c - df_pen * 0.5).max(0.0);
                let _ = kc_raw;
                cmi_map.insert(cand, cmi);
            }
        }
    }

    // Step 3c: Pick #2 parent maximizing conditional MI `I(Y; X_c | p_0)` (if strong!), then greedy mRMR!
    if main_parents.len() == 1 && eff_max_parents >= 2 {
        if let Some((&best_c2, &best_cmi)) = cmi_map
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
        {
            if best_cmi > 0.005 {
                main_parents.push(best_c2);
            }
        }
    }

    let mut parent_pair_mi_cache: HashMap<(SeqAttrRef, SeqAttrRef), f64> = HashMap::new();
    while main_parents.len() < eff_max_parents {
        let mut best_pick: Option<(SeqAttrRef, f64)> = None;
        for &(cand, mi_y, kc) in &pool {
            if main_parents.contains(&cand) {
                continue;
            }
            let cmi_y = cmi_map.get(&cand).copied().unwrap_or(mi_y);
            let rel = 0.55 * cmi_y + 0.45 * mi_y;
            if rel < 0.0005 && !main_parents.is_empty() {
                continue;
            }
            let complexity_pen = if kc > 45 && k_y > 20 { 0.65 } else { 1.0 };
            let mut max_red = 0.0f64;
            for &sel in &main_parents {
                let red = *parent_pair_mi_cache.entry((cand, sel)).or_insert_with(|| {
                    let ks = discrete_cardinality(schema, mat, sel, false);
                    if kc * ks > 2500 {
                        0.0
                    } else {
                        mutual_info_discrete(
                            get_discrete_col(mat, cand, false),
                            kc,
                            get_discrete_col(mat, sel, false),
                            ks,
                            sample_rows,
                        )
                        .0
                    }
                });
                max_red = max_red.max(red);
            }
            let score = complexity_pen * (rel - 0.30 * max_red.min(rel * 0.80));
            if best_pick.is_none_or(|b| score > b.1) {
                best_pick = Some((cand, score));
            }
        }
        if let Some((p, sc)) = best_pick {
            if sc <= 0.0003 && !main_parents.is_empty() {
                break;
            }
            main_parents.push(p);
        } else {
            break;
        }
    }

    // 4. Select top 2-way isometric `zero_sum_nd` interaction pairs among `main_parents`
    //    (using compact 8-bin coarse views for continuous parents so `(HINCP_coarse x NP)` and
    //    `(HINCP_coarse x TEN)` are ALWAYS eligible!).
    let eff_max_inter = if k_y >= 50 {
        max_inter_pairs.min(1)
    } else if k_y >= 24 {
        max_inter_pairs.min(2)
    } else {
        max_inter_pairs
    };
    let mut inter_cands: Vec<(usize, usize, bool, bool, f64)> = Vec::new();
    let max_cell_prod = if k_y >= 24 { 96usize } else { 160usize };
    for i in 0..main_parents.len() {
        let ca = matches!(main_parents[i], SeqAttrRef::Cont(_));
        let ka = discrete_cardinality(schema, mat, main_parents[i], ca);
        if ka <= 1 || ka > 24 {
            continue;
        }
        let col_a = get_discrete_col(mat, main_parents[i], ca);
        let (mi_a, _) = mutual_info_discrete(target_y, k_y, col_a, ka, sample_rows);
        for j in (i + 1)..main_parents.len() {
            let cb = matches!(main_parents[j], SeqAttrRef::Cont(_));
            let kb = discrete_cardinality(schema, mat, main_parents[j], cb);
            if kb <= 1 || kb > 24 || ka * kb > max_cell_prod {
                continue;
            }
            let col_b = get_discrete_col(mat, main_parents[j], cb);
            let (mi_b, _) = mutual_info_discrete(target_y, k_y, col_b, kb, sample_rows);
            let h_ab = cond_entropy_tuple(target_y, k_y, &[(col_a, ka), (col_b, kb)], sample_rows);
            let mi_ab = (hy_ref - h_ab).max(0.0);
            let df_pen = ((ka - 1) * (kb - 1) * (k_y - 1)) as f64
                / (2.0 * sample_rows.len().max(1) as f64);
            let syn = mi_ab - (mi_a + mi_b) - df_pen * 0.5;
            let joint_extra = (mi_ab - mi_a.max(mi_b) - df_pen * 0.5).max(0.0);
            let score = syn + 0.15 * joint_extra;
            if score > 0.002 {
                inter_cands.push((i, j, ca, cb, score));
            }
        }
    }
    inter_cands.sort_by(|a, b| b.4.total_cmp(&a.4));
    let inter_pairs: Vec<(usize, usize, bool, bool)> = inter_cands
        .into_iter()
        .take(eff_max_inter)
        .map(|(i, j, ca, cb, _)| (i, j, ca, cb))
        .collect();

    // 5. Select up to 2 `STATE x parent_coarse` isometric 3-D interaction tensors!
    //    Captures state-specific slopes like `CA x HINCP -> VALP=$1.5M`, `CA x TEN`, and `FL/AK x HFL -> ELEP`!
    let mut state_inters: Vec<(usize, bool)> = Vec::new();
    if let Some(st_pos) = state_cat_pos {
        if predecessors.contains(&SeqAttrRef::Cat(st_pos)) && k_y <= 36 {
            let k_st = discrete_cardinality(schema, mat, SeqAttrRef::Cat(st_pos), false);
            let col_st = &mat.cat_cols[st_pos];
            let mut si_cands: Vec<(usize, bool, f64)> = Vec::new();
            for (pi, &p) in main_parents.iter().take(12).enumerate() {
                let use_c = matches!(p, SeqAttrRef::Cont(_));
                let kp = discrete_cardinality(schema, mat, p, use_c);
                if kp <= 1 || kp > 10 || k_st * kp > 600 {
                    continue;
                }
                let col_p = get_discrete_col(mat, p, use_c);
                let (mi_p, _) = mutual_info_discrete(target_y, k_y, col_p, kp, sample_rows);
                let h_sp =
                    cond_entropy_tuple(target_y, k_y, &[(col_st, k_st), (col_p, kp)], sample_rows);
                let mi_sp = (hy_ref - h_sp).max(0.0);
                let df_pen = ((k_st - 1) * (kp - 1) * (k_y - 1)) as f64
                    / (2.0 * sample_rows.len().max(1) as f64);
                let syn = mi_sp - (state_mi + mi_p) - df_pen * 0.35;
                if syn > 0.0025 {
                    si_cands.push((pi, use_c, syn));
                }
            }
            si_cands.sort_by(|a, b| b.2.total_cmp(&a.2));
            let take_n = if k_y <= 28 { 2 } else { 1 };
            for (pi, use_c, _) in si_cands.into_iter().take(take_n) {
                state_inters.push((pi, use_c));
            }
        }
    }

    // 6. Collect already-generated continuous parents for smooth spline features
    let mut cont_parents = Vec::new();
    for &pred in predecessors {
        if let SeqAttrRef::Cont(cp) = pred {
            let mi_c = mi_scores
                .iter()
                .find(|x| x.0 == pred)
                .map(|x| x.1)
                .unwrap_or(0.0);
            if mi_c > 0.003 || main_parents.contains(&pred) {
                cont_parents.push(cp);
            }
        }
    }

    DiscoveredParents {
        exact_tuple,
        main_parents,
        inter_pairs,
        state_inters,
        cont_parents,
        puma_cond_mi,
    }
}

// ============================================================================
// 5. Hierarchical BYM2 + Isometric `zero_sum_nd` Multinomial Block
// ============================================================================

/// Exact Dirichlet-Multinomial conditional lookup table for exact deterministic/geography factors.
#[derive(Debug, Clone)]
pub struct ExactLookupCond {
    pub parents: Vec<SeqAttrRef>,
    pub parent_cards: Vec<usize>,
    pub num_classes: usize,
    pub probs: Vec<f32>,
    pub dir_alphas: Vec<f32>,
}

impl ExactLookupCond {
    #[inline]
    fn cell_index(&self, get_state: impl Fn(SeqAttrRef) -> usize) -> usize {
        let mut idx = 0usize;
        for (i, &p) in self.parents.iter().enumerate() {
            idx = idx * self.parent_cards[i] + get_state(p).min(self.parent_cards[i] - 1);
        }
        idx
    }

    pub fn eval_probs(&self, get_state: impl Fn(SeqAttrRef) -> usize, out: &mut [f64]) {
        let ci = self.cell_index(get_state);
        let row = &self.probs[ci * self.num_classes..(ci + 1) * self.num_classes];
        for k in 0..self.num_classes {
            out[k] = row[k] as f64;
        }
    }

    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let n_cells = self.probs.len() / self.num_classes;
        let mut new_probs = vec![0.0f32; self.probs.len()];
        let mut alphas_buf = vec![0.0f64; self.num_classes];
        for ci in 0..n_cells {
            let base = ci * self.num_classes;
            let mut nz_cnt = 0usize;
            let mut single_k = 0usize;
            for k in 0..self.num_classes {
                let a = self.dir_alphas[base + k] as f64;
                alphas_buf[k] = a;
                if a > 0.0 {
                    nz_cnt += 1;
                    single_k = k;
                }
            }
            if nz_cnt <= 1 {
                if nz_cnt == 1 {
                    new_probs[base + single_k] = 1.0;
                } else {
                    new_probs[base..base + self.num_classes]
                        .copy_from_slice(&self.probs[base..base + self.num_classes]);
                }
            } else {
                let drawn = sample_dirichlet(&alphas_buf, rng);
                for k in 0..self.num_classes {
                    new_probs[base + k] = drawn[k] as f32;
                }
            }
        }
        Self {
            parents: self.parents.clone(),
            parent_cards: self.parent_cards.clone(),
            num_classes: self.num_classes,
            probs: new_probs,
            dir_alphas: self.dir_alphas.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.probs.len() * 4 + self.dir_alphas.len() * 4
    }
}

/// Fitted Stan BYM2 spatial block for one conditional model (`S` states x `K` zero-sum logits).
#[derive(Debug, Clone)]
pub struct Bym2StateEffect {
    pub state_cat_pos: usize,
    pub num_states: usize,
    pub num_classes: usize,
    pub fitted_rho: f64,
    pub fitted_sigma2: f64,
    pub u_logits: Vec<f32>,
    pub v_helmert: Vec<f32>,
    pub post_chol_l: Vec<Vec<f32>>,
}

impl Bym2StateEffect {
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let s = self.num_states;
        let k = self.num_classes;
        let h = k - 1;
        let mut new_v = self.v_helmert.clone();
        for hi in 0..h {
            if let Some(l_f32) = self.post_chol_l.get(hi) {
                let l_f64: Vec<f64> = l_f32.iter().map(|&v| v as f64).collect();
                let delta = cholesky_sample_precision(&l_f64, s, rng);
                for si in 0..s {
                    new_v[si * h + hi] += delta[si] as f32;
                }
            }
        }
        let mut new_u = vec![0.0f32; s * k];
        let mut v_row = vec![0.0f64; h];
        let mut u_row = vec![0.0f64; k];
        for si in 0..s {
            for hi in 0..h {
                v_row[hi] = new_v[si * h + hi] as f64;
            }
            zero_sum_constrain_1d(&v_row, &mut u_row);
            for ki in 0..k {
                new_u[si * k + ki] = u_row[ki] as f32;
            }
        }
        Self {
            state_cat_pos: self.state_cat_pos,
            num_states: s,
            num_classes: k,
            fitted_rho: self.fitted_rho,
            fitted_sigma2: self.fitted_sigma2,
            u_logits: new_u,
            v_helmert: new_v,
            post_chol_l: self.post_chol_l.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.u_logits.len() * 4 + self.v_helmert.len() * 4
    }
}

/// Hierarchical Empirical Bayes `(STATE, PUMA)` random-effect shrinkage table fitted in exact Helmert space.
#[derive(Debug, Clone)]
pub struct PumaShrinkageEffect {
    pub state_cat_pos: usize,
    pub puma_cat_pos: usize,
    pub num_classes: usize,
    pub sp_index: HashMap<u32, usize>,
    /// Zero-sum PUMA shrinkage logit offsets `[n_sp * num_classes]`.
    pub deltas: Vec<f32>,
    /// Unconstrained Helmert offsets `[n_sp * (num_classes - 1)]`.
    pub v_helmert: Vec<f32>,
    /// Exact Helmert-space Laplace posterior std dev `[n_sp * (num_classes - 1)]`.
    pub post_std_h: Vec<f32>,
}

impl PumaShrinkageEffect {
    #[inline]
    pub fn add_logits(&self, st: usize, pu: usize, logits: &mut [f64]) {
        let key = ((st as u32) << 16) | (pu as u32);
        if let Some(&slot) = self.sp_index.get(&key) {
            let sl = &self.deltas[slot * self.num_classes..(slot + 1) * self.num_classes];
            for k in 0..self.num_classes {
                logits[k] += sl[k] as f64;
            }
        }
    }

    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let k = self.num_classes;
        let h = k - 1;
        let n_sp = self.deltas.len() / k;
        let mut new_d = vec![0.0f32; self.deltas.len()];
        let mut new_v = vec![0.0f32; self.v_helmert.len()];
        let mut vh = vec![0.0f64; h];
        let mut zk = vec![0.0f64; k];
        for si in 0..n_sp {
            let base_h = si * h;
            for hi in 0..h {
                let v = (self.v_helmert[base_h + hi] as f64)
                    + (self.post_std_h[base_h + hi] as f64) * box_muller(rng);
                vh[hi] = v;
                new_v[base_h + hi] = v as f32;
            }
            zero_sum_constrain_1d(&vh, &mut zk);
            let base_k = si * k;
            for ki in 0..k {
                new_d[base_k + ki] = zk[ki] as f32;
            }
        }
        Self {
            state_cat_pos: self.state_cat_pos,
            puma_cat_pos: self.puma_cat_pos,
            num_classes: k,
            sp_index: self.sp_index.clone(),
            deltas: new_d,
            v_helmert: new_v,
            post_std_h: self.post_std_h.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.deltas.len() * 4 + self.v_helmert.len() * 4 + self.post_std_h.len() * 4 + self.sp_index.len() * 12
    }
}

/// One isometric `zero_sum_nd` 1-way main-effect block `B_p = (H_{K_p} (x) H_K) theta_p`.
#[derive(Debug, Clone)]
pub struct MainEffectBlock {
    pub parent: SeqAttrRef,
    pub k_parent: usize,
    pub k_out: usize,
    pub b_logits: Vec<f32>,
    pub theta: Vec<f32>,
    pub theta_std: Vec<f32>,
}

impl MainEffectBlock {
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let mut new_th = vec![0.0f64; self.theta.len()];
        for i in 0..self.theta.len() {
            new_th[i] = (self.theta[i] as f64) + (self.theta_std[i] as f64) * box_muller(rng);
        }
        let z = zero_sum_nd_isometric(&new_th, &[self.k_parent - 1, self.k_out - 1]);
        Self {
            parent: self.parent,
            k_parent: self.k_parent,
            k_out: self.k_out,
            b_logits: z.into_iter().map(|v| v as f32).collect(),
            theta: new_th.into_iter().map(|v| v as f32).collect(),
            theta_std: self.theta_std.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.b_logits.len() * 4 + self.theta.len() * 4 + self.theta_std.len() * 4
    }
}

/// One isometric `zero_sum_nd` 2-way parent-pair (or `STATE x parent`) interaction tensor:
///   `Gamma_{a,b} = (H_{K_a} (x) H_{K_b} (x) H_K) theta_{a,b}` of shape `[K_a, K_b, K_out]`.
#[derive(Debug, Clone)]
pub struct PairInteractionBlock {
    pub parent_a: SeqAttrRef,
    pub parent_b: SeqAttrRef,
    pub coarse_a: bool,
    pub coarse_b: bool,
    pub k_a: usize,
    pub k_b: usize,
    pub k_out: usize,
    pub gamma_logits: Vec<f32>,
    pub theta: Vec<f32>,
    pub theta_std: Vec<f32>,
}

impl PairInteractionBlock {
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let mut new_th = vec![0.0f64; self.theta.len()];
        for i in 0..self.theta.len() {
            new_th[i] = (self.theta[i] as f64) + (self.theta_std[i] as f64) * box_muller(rng);
        }
        let z = zero_sum_nd_isometric(&new_th, &[self.k_a - 1, self.k_b - 1, self.k_out - 1]);
        Self {
            parent_a: self.parent_a,
            parent_b: self.parent_b,
            coarse_a: self.coarse_a,
            coarse_b: self.coarse_b,
            k_a: self.k_a,
            k_b: self.k_b,
            k_out: self.k_out,
            gamma_logits: z.into_iter().map(|v| v as f32).collect(),
            theta: new_th.into_iter().map(|v| v as f32).collect(),
            theta_std: self.theta_std.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.gamma_logits.len() * 4 + self.theta.len() * 4 + self.theta_std.len() * 4
    }
}

/// Continuous spline feature weights `W_c` mapped via `H_K` to zero-sum class logits.
#[derive(Debug, Clone)]
pub struct ContSplineBlock {
    pub cont_pos: usize,
    pub k_out: usize,
    pub w_logits: Vec<f32>,
    pub theta: Vec<f32>,
    pub theta_std: Vec<f32>,
}

impl ContSplineBlock {
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let h = self.k_out - 1;
        let mut new_th = vec![0.0f64; self.theta.len()];
        let mut new_w = vec![0.0f32; 4 * self.k_out];
        let mut z = vec![0.0f64; self.k_out];
        for f in 0..4 {
            for hi in 0..h {
                let idx = f * h + hi;
                new_th[idx] =
                    (self.theta[idx] as f64) + (self.theta_std[idx] as f64) * box_muller(rng);
            }
            zero_sum_constrain_1d(&new_th[f * h..(f + 1) * h], &mut z);
            for ki in 0..self.k_out {
                new_w[f * self.k_out + ki] = z[ki] as f32;
            }
        }
        Self {
            cont_pos: self.cont_pos,
            k_out: self.k_out,
            w_logits: new_w,
            theta: new_th.into_iter().map(|v| v as f32).collect(),
            theta_std: self.theta_std.clone(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.w_logits.len() * 4 + self.theta.len() * 4 + self.theta_std.len() * 4
    }
}

/// Exact structural skip-pattern zero mask enforced BOTH during L-BFGS fitting and during inference.
#[derive(Debug, Clone)]
pub struct StructuralMaskRule {
    pub parent: SeqAttrRef,
    pub k_parent: usize,
    pub allowed: Vec<bool>,
}

/// Complete hierarchical BYM2 + isometric `zero_sum_nd` multinomial conditional distribution.
#[derive(Debug, Clone)]
pub struct HierarchicalMultinomialCond {
    pub num_classes: usize,
    pub intercept_logits: Vec<f32>,
    pub intercept_theta: Vec<f32>,
    pub intercept_std: Vec<f32>,
    pub bym2_state: Option<Bym2StateEffect>,
    pub puma_effect: Option<PumaShrinkageEffect>,
    pub main_effects: Vec<MainEffectBlock>,
    pub pair_interactions: Vec<PairInteractionBlock>,
    pub cont_splines: Vec<ContSplineBlock>,
    pub struct_masks: Vec<StructuralMaskRule>,
}

impl HierarchicalMultinomialCond {
    pub fn eval_probs(
        &self,
        get_disc: impl Fn(SeqAttrRef, bool) -> usize,
        get_spline: impl Fn(usize) -> [f64; 4],
        out_probs: &mut [f64],
    ) {
        let k = self.num_classes;
        for ki in 0..k {
            out_probs[ki] = self.intercept_logits[ki] as f64;
        }
        if let Some(ref bym) = self.bym2_state {
            let st = get_disc(SeqAttrRef::Cat(bym.state_cat_pos), false).min(bym.num_states - 1);
            let sl = &bym.u_logits[st * k..(st + 1) * k];
            for ki in 0..k {
                out_probs[ki] += sl[ki] as f64;
            }
        }
        if let Some(ref pu) = self.puma_effect {
            let st = get_disc(SeqAttrRef::Cat(pu.state_cat_pos), false);
            let pv = get_disc(SeqAttrRef::Cat(pu.puma_cat_pos), false);
            pu.add_logits(st, pv, out_probs);
        }
        for me in &self.main_effects {
            let pv = get_disc(me.parent, false).min(me.k_parent - 1);
            let sl = &me.b_logits[pv * k..(pv + 1) * k];
            for ki in 0..k {
                out_probs[ki] += sl[ki] as f64;
            }
        }
        for pi in &self.pair_interactions {
            let va = get_disc(pi.parent_a, pi.coarse_a).min(pi.k_a - 1);
            let vb = get_disc(pi.parent_b, pi.coarse_b).min(pi.k_b - 1);
            let off = (va * pi.k_b + vb) * k;
            let sl = &pi.gamma_logits[off..off + k];
            for ki in 0..k {
                out_probs[ki] += sl[ki] as f64;
            }
        }
        for cs in &self.cont_splines {
            let sp = get_spline(cs.cont_pos);
            for f in 0..4 {
                let sf = sp[f];
                if sf != 0.0 {
                    let sl = &cs.w_logits[f * k..(f + 1) * k];
                    for ki in 0..k {
                        out_probs[ki] += sf * (sl[ki] as f64);
                    }
                }
            }
        }

        // Exact structural skip-pattern zero masks (identical to training masks!)
        let mut mask_any_blocked = false;
        let mut allowed_buf = [true; 128];
        let mut allowed_vec: Vec<bool>;
        let allowed: &mut [bool] = if k <= 128 {
            &mut allowed_buf[..k]
        } else {
            allowed_vec = vec![true; k];
            &mut allowed_vec[..]
        };
        if !self.struct_masks.is_empty() {
            for rule in &self.struct_masks {
                let pv = get_disc(rule.parent, false).min(rule.k_parent - 1);
                let row = &rule.allowed[pv * k..(pv + 1) * k];
                for ki in 0..k {
                    if !row[ki] {
                        allowed[ki] = false;
                        mask_any_blocked = true;
                    }
                }
            }
            if mask_any_blocked && !allowed.iter().any(|&a| a) {
                allowed.fill(true);
                mask_any_blocked = false;
            }
        }

        let mut mx = f64::NEG_INFINITY;
        for ki in 0..k {
            if !mask_any_blocked || allowed[ki] {
                mx = mx.max(out_probs[ki]);
            }
        }
        let mut sum = 0.0f64;
        for ki in 0..k {
            if !mask_any_blocked || allowed[ki] {
                let e = (out_probs[ki] - mx).clamp(-40.0, 0.0).exp();
                out_probs[ki] = e;
                sum += e;
            } else {
                out_probs[ki] = 0.0;
            }
        }
        let inv = 1.0 / sum.max(1e-30);
        for ki in 0..k {
            out_probs[ki] *= inv;
        }
    }

    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let k = self.num_classes;
        let h = k - 1;
        let mut new_int_th = vec![0.0f64; h];
        for i in 0..h {
            new_int_th[i] =
                (self.intercept_theta[i] as f64) + (self.intercept_std[i] as f64) * box_muller(rng);
        }
        let mut new_int_l = vec![0.0f64; k];
        zero_sum_constrain_1d(&new_int_th, &mut new_int_l);

        Self {
            num_classes: k,
            intercept_logits: new_int_l.into_iter().map(|v| v as f32).collect(),
            intercept_theta: new_int_th.into_iter().map(|v| v as f32).collect(),
            intercept_std: self.intercept_std.clone(),
            bym2_state: self.bym2_state.as_ref().map(|b| b.sample_posterior(rng)),
            puma_effect: self.puma_effect.as_ref().map(|p| p.sample_posterior(rng)),
            main_effects: self.main_effects.iter().map(|m| m.sample_posterior(rng)).collect(),
            pair_interactions: self
                .pair_interactions
                .iter()
                .map(|p| p.sample_posterior(rng))
                .collect(),
            cont_splines: self.cont_splines.iter().map(|c| c.sample_posterior(rng)).collect(),
            struct_masks: self.struct_masks.clone(),
        }
    }

    pub fn parent_refs(&self) -> Vec<SeqAttrRef> {
        let mut out = Vec::new();
        if let Some(ref b) = self.bym2_state {
            out.push(SeqAttrRef::Cat(b.state_cat_pos));
        }
        if let Some(ref p) = self.puma_effect {
            out.push(SeqAttrRef::Cat(p.state_cat_pos));
            out.push(SeqAttrRef::Cat(p.puma_cat_pos));
        }
        for m in &self.main_effects {
            out.push(m.parent);
        }
        for p in &self.pair_interactions {
            out.push(p.parent_a);
            out.push(p.parent_b);
        }
        for c in &self.cont_splines {
            out.push(SeqAttrRef::Cont(c.cont_pos));
        }
        for r in &self.struct_masks {
            out.push(r.parent);
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        let mut b = self.intercept_logits.len() * 4
            + self.intercept_theta.len() * 4
            + self.intercept_std.len() * 4;
        if let Some(ref bym) = self.bym2_state {
            b += bym.memory_bytes();
        }
        if let Some(ref pu) = self.puma_effect {
            b += pu.memory_bytes();
        }
        for m in &self.main_effects {
            b += m.memory_bytes();
        }
        for p in &self.pair_interactions {
            b += p.memory_bytes();
        }
        for c in &self.cont_splines {
            b += c.memory_bytes();
        }
        for r in &self.struct_masks {
            b += r.allowed.len();
        }
        b
    }
}

/// Bit-exact empirical within-bin non-parametric discrete distribution (Bayesian Bootstrap atoms!).
/// Stores exact f64 dollar-snapped values (ZERO f32 round-down drift across query thresholds!).
#[derive(Debug, Clone)]
pub struct BinAtomReservoir {
    pub atom_vals: Vec<f64>,
    pub atom_probs: Vec<f32>,
    pub atom_counts: Vec<f32>,
    pub bin_lo: f64,
    pub bin_hi: f64,
}

impl BinAtomReservoir {
    fn from_values(vals: &[f64], bin_lo: f64, bin_hi: f64, max_atoms: usize) -> Self {
        if vals.is_empty() {
            let mid = 0.5 * (bin_lo + bin_hi);
            return Self {
                atom_vals: vec![mid],
                atom_probs: vec![1.0],
                atom_counts: vec![1.0],
                bin_lo,
                bin_hi,
            };
        }
        let mut freq: HashMap<u64, usize> = HashMap::new();
        for &v in vals {
            *freq.entry(v.to_bits()).or_insert(0) += 1;
        }
        let n = vals.len() as f64;
        let mut pairs: Vec<(f64, usize)> = freq
            .into_iter()
            .map(|(bits, cnt)| (f64::from_bits(bits), cnt))
            .collect();
        if pairs.len() <= max_atoms {
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            return Self {
                atom_vals: pairs.iter().map(|&(v, _)| v).collect(),
                atom_probs: pairs.iter().map(|&(_, c)| (c as f64 / n) as f32).collect(),
                atom_counts: pairs.iter().map(|&(_, c)| c as f32).collect(),
                bin_lo,
                bin_hi,
            };
        }

        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
        let n_heaps = (max_atoms / 2).min(pairs.len());
        let mut kept: Vec<(f64, f64)> = Vec::with_capacity(max_atoms);
        let mut heap_bits: HashSet<u64> = HashSet::with_capacity(n_heaps * 2);
        for &(v, cnt) in pairs.iter().take(n_heaps) {
            if (cnt as f64) / n >= 0.004 {
                kept.push((v, cnt as f64));
                heap_bits.insert(v.to_bits());
            }
        }
        let mut rem_vals: Vec<f64> = vals
            .iter()
            .copied()
            .filter(|v| !heap_bits.contains(&v.to_bits()))
            .collect();
        rem_vals.sort_by(|a, b| a.total_cmp(b));
        let rem_budget = max_atoms.saturating_sub(kept.len()).max(4);
        if !rem_vals.is_empty() {
            let chunk = (rem_vals.len() as f64) / (rem_budget as f64);
            for b in 0..rem_budget {
                let s = ((b as f64) * chunk).floor() as usize;
                let e = (((b + 1) as f64) * chunk).floor() as usize;
                let e = e.min(rem_vals.len());
                if e > s {
                    let med = rem_vals[(s + e) / 2];
                    kept.push((med, (e - s) as f64));
                }
            }
        }
        kept.sort_by(|a, b| a.0.total_cmp(&b.0));
        let tot: f64 = kept.iter().map(|x| x.1).sum::<f64>().max(1.0);
        Self {
            atom_vals: kept.iter().map(|x| x.0).collect(),
            atom_probs: kept.iter().map(|x| (x.1 / tot) as f32).collect(),
            atom_counts: kept.iter().map(|x| x.1 as f32).collect(),
            bin_lo,
            bin_hi,
        }
    }

    #[inline]
    pub fn sample_value(&self, min_val_opt: Option<f64>, rng: &mut impl Rng) -> f64 {
        if let Some(mv) = min_val_opt {
            let mut sum = 0.0f64;
            for (i, &v) in self.atom_vals.iter().enumerate() {
                if v >= mv - 1e-6 {
                    sum += self.atom_probs[i] as f64;
                }
            }
            if sum > 1e-9 {
                let u = rng.gen_range(0.0..sum);
                let mut acc = 0.0;
                for (i, &v) in self.atom_vals.iter().enumerate() {
                    if v >= mv - 1e-6 {
                        acc += self.atom_probs[i] as f64;
                        if u <= acc {
                            return v;
                        }
                    }
                }
            }
        }
        let u: f64 = rng.gen_range(0.0..1.0);
        let mut acc = 0.0;
        for (i, &p) in self.atom_probs.iter().enumerate() {
            acc += p as f64;
            if u <= acc {
                return self.atom_vals[i];
            }
        }
        *self.atom_vals.last().unwrap_or(&0.5)
    }

    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let alphas: Vec<f64> = self.atom_counts.iter().map(|&c| (c as f64).max(0.5)).collect();
        let drawn = sample_dirichlet(&alphas, rng);
        Self {
            atom_vals: self.atom_vals.clone(),
            atom_probs: drawn.into_iter().map(|v| v as f32).collect(),
            atom_counts: self.atom_counts.clone(),
            bin_lo: self.bin_lo,
            bin_hi: self.bin_hi,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.atom_vals.len() * 16
    }
}

/// Optional exact equality gate (used for `HINCP == PINCP` in single-person / single-earner HHs).
#[derive(Debug, Clone)]
pub struct ContinuousEqualityGate {
    pub ref_cont_pos: usize,
    pub ref_max_val: f64,
    pub eq_cond: HierarchicalMultinomialCond,
}

/// Complete Non-Parametric Bayesian Conditional Continuous Model for one target `Y_t`.
#[derive(Debug, Clone)]
pub struct NonParamContCond {
    pub spec: ContBinSpec,
    pub eq_gate: Option<ContinuousEqualityGate>,
    pub bin_cond: HierarchicalMultinomialCond,
    pub int_atoms: Vec<BinAtomReservoir>,
}

impl NonParamContCond {
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        Self {
            spec: self.spec.clone(),
            eq_gate: self.eq_gate.as_ref().map(|g| ContinuousEqualityGate {
                ref_cont_pos: g.ref_cont_pos,
                ref_max_val: g.ref_max_val,
                eq_cond: g.eq_cond.sample_posterior(rng),
            }),
            bin_cond: self.bin_cond.sample_posterior(rng),
            int_atoms: self.int_atoms.iter().map(|a| a.sample_posterior(rng)).collect(),
        }
    }

    pub fn parent_refs(&self) -> Vec<SeqAttrRef> {
        let mut out = self.bin_cond.parent_refs();
        if let Some(ref g) = self.eq_gate {
            out.push(SeqAttrRef::Cont(g.ref_cont_pos));
            out.extend(g.eq_cond.parent_refs());
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        let mut b = self.bin_cond.memory_bytes();
        if let Some(ref g) = self.eq_gate {
            b += g.eq_cond.memory_bytes();
        }
        for a in &self.int_atoms {
            b += a.memory_bytes();
        }
        b
    }
}

/// Node model in the sequential DAG.
#[derive(Debug, Clone)]
pub enum SeqNodeModel {
    ExactLookup(ExactLookupCond),
    HierarchicalCat(HierarchicalMultinomialCond),
    NonParamCont(NonParamContCond),
}

impl SeqNodeModel {
    pub fn parent_refs(&self) -> Vec<SeqAttrRef> {
        match self {
            SeqNodeModel::ExactLookup(e) => e.parents.clone(),
            SeqNodeModel::HierarchicalCat(h) => h.parent_refs(),
            SeqNodeModel::NonParamCont(c) => c.parent_refs(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            SeqNodeModel::ExactLookup(e) => e.memory_bytes(),
            SeqNodeModel::HierarchicalCat(h) => h.memory_bytes(),
            SeqNodeModel::NonParamCont(c) => c.memory_bytes(),
        }
    }
}

/// Configuration for building Path B (`BayesSeqModel`).
#[derive(Debug, Clone)]
pub struct BayesSeqConfig {
    pub lbfgs_sub_rows: usize,
    pub max_lbfgs_iters: usize,
    pub max_parents: usize,
    pub max_inter_pairs: usize,
    pub cont_int_bins: usize,
    pub max_atoms_per_bin: usize,
    pub lambda_main: f64,
    pub lambda_inter: f64,
    pub lambda_state_inter: f64,
    pub lambda_cont: f64,
    pub puma_mi_threshold: f64,
    pub puma_prior_prec: f64,
    pub enable_bym2: bool,
    pub enable_puma_shrinkage: bool,
    pub seed: u64,
}

impl Default for BayesSeqConfig {
    fn default() -> Self {
        Self {
            lbfgs_sub_rows: 140_000,
            max_lbfgs_iters: 55,
            max_parents: 14,
            max_inter_pairs: 3,
            cont_int_bins: 18,
            max_atoms_per_bin: 48,
            lambda_main: 0.25,
            lambda_inter: 2.0,
            lambda_state_inter: 4.0,
            lambda_cont: 0.25,
            puma_mi_threshold: 0.0015,
            puma_prior_prec: 12.0,
            enable_bym2: true,
            enable_puma_shrinkage: true,
            seed: 202612,
        }
    }
}

/// Build diagnostics summarizing Path B structure & spatial statistics.
#[derive(Debug, Clone)]
pub struct BayesSeqDiagnostics {
    pub build_secs: f64,
    pub num_nodes: usize,
    pub num_exact_lookup: usize,
    pub num_hierarchical_cat: usize,
    pub num_nonparam_cont: usize,
    pub num_bym2_nodes: usize,
    pub num_puma_nodes: usize,
    pub num_inter_tensors: usize,
    pub mean_bym2_rho: f64,
    pub total_memory_bytes: usize,
    pub valid_sp_pairs: usize,
}

// ============================================================================
// 6. Exact Normalized L-BFGS + Exact Softmax-Hessian BYM2 Newton-Laplace Solver
// ============================================================================

/// Specification of one 3-D interaction tensor inside `ParamLayout` (either `main_a x main_b` or `STATE x main_b`).
struct InterSpec {
    /// `None` means `STATE`, `Some(idx)` indexes into `main_parents`.
    slot_a: Option<usize>,
    slot_b: usize,
    coarse_a: bool,
    coarse_b: bool,
    k_a: usize,
    k_b: usize,
    lambda: f64,
}

struct ParamLayout {
    k_out: usize,
    h_out: usize,
    state_cat_pos: Option<usize>,
    n_states: usize,
    off_bym2: usize,
    main_parents: Vec<(SeqAttrRef, usize)>,
    off_main: Vec<usize>,
    inter_specs: Vec<InterSpec>,
    off_inter: Vec<usize>,
    cont_parents: Vec<usize>,
    off_cont: Vec<usize>,
    total_dim: usize,
}

impl ParamLayout {
    fn new(
        k_out: usize,
        state_cat_pos: Option<usize>,
        n_states: usize,
        main_parents: Vec<(SeqAttrRef, usize)>,
        inter_specs: Vec<InterSpec>,
        cont_parents: Vec<usize>,
    ) -> Self {
        let h_out = k_out - 1;
        let mut off = h_out;
        let off_bym2 = off;
        if state_cat_pos.is_some() && n_states >= 2 {
            off += n_states * h_out;
        }
        let mut off_main = Vec::with_capacity(main_parents.len());
        for &(_, kp) in &main_parents {
            off_main.push(off);
            off += (kp - 1) * h_out;
        }
        let mut off_inter = Vec::with_capacity(inter_specs.len());
        for sp in &inter_specs {
            off_inter.push(off);
            off += (sp.k_a - 1) * (sp.k_b - 1) * h_out;
        }
        let mut off_cont = Vec::with_capacity(cont_parents.len());
        for _ in &cont_parents {
            off_cont.push(off);
            off += 4 * h_out;
        }
        Self {
            k_out,
            h_out,
            state_cat_pos,
            n_states,
            off_bym2,
            main_parents,
            off_main,
            inter_specs,
            off_inter,
            cont_parents,
            off_cont,
            total_dim: off,
        }
    }
}

struct ExpandedParams {
    mu: Vec<f64>,
    u_state: Vec<f64>,
    b_main: Vec<Vec<f64>>,
    g_inter: Vec<Vec<f64>>,
    w_cont: Vec<Vec<f64>>,
}

impl ExpandedParams {
    fn from_theta(layout: &ParamLayout, theta: &[f64]) -> Self {
        let k = layout.k_out;
        let h = layout.h_out;
        let mut mu = vec![0.0f64; k];
        zero_sum_constrain_1d(&theta[0..h], &mut mu);

        let mut u_state = Vec::new();
        if layout.state_cat_pos.is_some() && layout.n_states >= 2 {
            u_state = vec![0.0f64; layout.n_states * k];
            for si in 0..layout.n_states {
                let src = &theta[layout.off_bym2 + si * h..layout.off_bym2 + (si + 1) * h];
                zero_sum_constrain_1d(src, &mut u_state[si * k..(si + 1) * k]);
            }
        }

        let mut b_main = Vec::with_capacity(layout.main_parents.len());
        for (pi, &(_, kp)) in layout.main_parents.iter().enumerate() {
            let off = layout.off_main[pi];
            let len = (kp - 1) * h;
            b_main.push(zero_sum_nd_isometric(&theta[off..off + len], &[kp - 1, h]));
        }

        let mut g_inter = Vec::with_capacity(layout.inter_specs.len());
        for (mi, sp) in layout.inter_specs.iter().enumerate() {
            let off = layout.off_inter[mi];
            let len = (sp.k_a - 1) * (sp.k_b - 1) * h;
            g_inter.push(zero_sum_nd_isometric(
                &theta[off..off + len],
                &[sp.k_a - 1, sp.k_b - 1, h],
            ));
        }

        let mut w_cont = Vec::with_capacity(layout.cont_parents.len());
        for (ci, _) in layout.cont_parents.iter().enumerate() {
            let off = layout.off_cont[ci];
            let mut w = vec![0.0f64; 4 * k];
            for f in 0..4 {
                zero_sum_constrain_1d(
                    &theta[off + f * h..off + (f + 1) * h],
                    &mut w[f * k..(f + 1) * k],
                );
            }
            w_cont.push(w);
        }

        Self {
            mu,
            u_state,
            b_main,
            g_inter,
            w_cont,
        }
    }
}

/// Apply structural zero masks for row `r` (indexed by `(parent_slot_in_main_cols, rule)`).
#[inline]
fn compute_row_allowed(
    k: usize,
    r: usize,
    main_cols: &[&[u16]],
    mask_slots: &[(usize, &StructuralMaskRule)],
    allowed: &mut [bool],
) -> bool {
    if mask_slots.is_empty() {
        return false;
    }
    allowed.fill(true);
    let mut any_blocked = false;
    for &(pi, rule) in mask_slots {
        let v = main_cols[pi][r] as usize;
        let row = &rule.allowed[v * k..(v + 1) * k];
        for ki in 0..k {
            if !row[ki] {
                allowed[ki] = false;
                any_blocked = true;
            }
        }
    }
    if any_blocked && !allowed.iter().any(|&a| a) {
        allowed.fill(true);
        return false;
    }
    any_blocked
}

/// Evaluate exact normalized penalized NLL (`NLL / inv_scale`) and exact gradient in unconstrained
/// isometric Helmert space, with exact structural skip-pattern masks enforced inside softmax!
#[allow(clippy::too_many_arguments)]
fn eval_multinomial_nll_grad(
    layout: &ParamLayout,
    theta: &[f64],
    rows: &[usize],
    weights: &[f64],
    target_y: &[u16],
    state_col: Option<&[u16]>,
    main_cols: &[&[u16]],
    inter_cols_a: &[&[u16]],
    inter_cols_b: &[&[u16]],
    cont_splines: &[&[[f32; 4]]],
    mask_slots: &[(usize, &StructuralMaskRule)],
    bym2_prec_scaled: Option<&[f64]>,
    lambda_main: f64,
    lambda_cont: f64,
    scale_div: f64,
    out_grad: &mut [f64],
) -> f64 {
    let k = layout.k_out;
    let h = layout.h_out;
    let exp_p = ExpandedParams::from_theta(layout, theta);

    let mut g_mu = vec![0.0f64; k];
    let mut g_state = vec![0.0f64; exp_p.u_state.len()];
    let mut g_main: Vec<Vec<f64>> = exp_p.b_main.iter().map(|b| vec![0.0f64; b.len()]).collect();
    let mut g_inter: Vec<Vec<f64>> = exp_p.g_inter.iter().map(|g| vec![0.0f64; g.len()]).collect();
    let mut g_cont: Vec<Vec<f64>> = exp_p.w_cont.iter().map(|w| vec![0.0f64; w.len()]).collect();

    let mut logits = vec![0.0f64; k];
    let mut probs = vec![0.0f64; k];
    let mut allowed = vec![true; k];
    let mut nll = 0.0f64;

    let has_state = !exp_p.u_state.is_empty() && state_col.is_some();
    let st_col = state_col.unwrap_or(&[]);

    for (idx_r, &r) in rows.iter().enumerate() {
        let w = weights[idx_r];
        let y = target_y[r] as usize;
        logits.copy_from_slice(&exp_p.mu);

        let si = if has_state { st_col[r] as usize } else { 0 };
        if has_state {
            let sl = &exp_p.u_state[si * k..(si + 1) * k];
            for ki in 0..k {
                logits[ki] += sl[ki];
            }
        }
        for pi in 0..main_cols.len() {
            let v = main_cols[pi][r] as usize;
            let sl = &exp_p.b_main[pi][v * k..(v + 1) * k];
            for ki in 0..k {
                logits[ki] += sl[ki];
            }
        }
        for (mi, sp) in layout.inter_specs.iter().enumerate() {
            let va = inter_cols_a[mi][r] as usize;
            let vb = inter_cols_b[mi][r] as usize;
            let off = (va * sp.k_b + vb) * k;
            let sl = &exp_p.g_inter[mi][off..off + k];
            for ki in 0..k {
                logits[ki] += sl[ki];
            }
        }
        for ci in 0..cont_splines.len() {
            let sp = cont_splines[ci][r];
            let wc = &exp_p.w_cont[ci];
            for f in 0..4 {
                let sf = sp[f] as f64;
                if sf != 0.0 {
                    let sl = &wc[f * k..(f + 1) * k];
                    for ki in 0..k {
                        logits[ki] += sf * sl[ki];
                    }
                }
            }
        }

        let masked = compute_row_allowed(k, r, main_cols, mask_slots, &mut allowed);
        if masked && !allowed[y] {
            allowed[y] = true;
        }

        let mut mx = f64::NEG_INFINITY;
        for ki in 0..k {
            if !masked || allowed[ki] {
                if logits[ki] > mx {
                    mx = logits[ki];
                }
            }
        }
        let mut s_exp = 0.0f64;
        for ki in 0..k {
            if !masked || allowed[ki] {
                let e = (logits[ki] - mx).exp();
                probs[ki] = e;
                s_exp += e;
            } else {
                probs[ki] = 0.0;
            }
        }
        let inv_s = 1.0 / s_exp;
        let log_z = mx + s_exp.ln();
        nll += w * (log_z - logits[y]);

        for ki in 0..k {
            let p_k = if !masked || allowed[ki] {
                probs[ki] * inv_s
            } else {
                0.0
            };
            let d = w * (p_k - if ki == y { 1.0 } else { 0.0 });
            probs[ki] = d;
            g_mu[ki] += d;
        }
        if has_state {
            let dst = &mut g_state[si * k..(si + 1) * k];
            for ki in 0..k {
                dst[ki] += probs[ki];
            }
        }
        for pi in 0..main_cols.len() {
            let v = main_cols[pi][r] as usize;
            let dst = &mut g_main[pi][v * k..(v + 1) * k];
            for ki in 0..k {
                dst[ki] += probs[ki];
            }
        }
        for (mi, sp) in layout.inter_specs.iter().enumerate() {
            let va = inter_cols_a[mi][r] as usize;
            let vb = inter_cols_b[mi][r] as usize;
            let off = (va * sp.k_b + vb) * k;
            let dst = &mut g_inter[mi][off..off + k];
            for ki in 0..k {
                dst[ki] += probs[ki];
            }
        }
        for ci in 0..cont_splines.len() {
            let sp = cont_splines[ci][r];
            let dst_c = &mut g_cont[ci];
            for f in 0..4 {
                let sf = sp[f] as f64;
                if sf != 0.0 {
                    let dst = &mut dst_c[f * k..(f + 1) * k];
                    for ki in 0..k {
                        dst[ki] += sf * probs[ki];
                    }
                }
            }
        }
    }

    out_grad.fill(0.0);
    zero_sum_constrain_1d_transpose(&g_mu, &mut out_grad[0..h]);
    let lam0 = 1e-3;
    for i in 0..h {
        nll += 0.5 * lam0 * theta[i] * theta[i];
        out_grad[i] += lam0 * theta[i];
    }

    if has_state {
        let s = layout.n_states;
        for si in 0..s {
            zero_sum_constrain_1d_transpose(
                &g_state[si * k..(si + 1) * k],
                &mut out_grad[layout.off_bym2 + si * h..layout.off_bym2 + (si + 1) * h],
            );
        }
        if let Some(p_mat) = bym2_prec_scaled {
            for hi in 0..h {
                for i in 0..s {
                    let vi = theta[layout.off_bym2 + i * h + hi];
                    let mut pv = 0.0f64;
                    let prow = &p_mat[i * s..(i + 1) * s];
                    for j in 0..s {
                        pv += prow[j] * theta[layout.off_bym2 + j * h + hi];
                    }
                    nll += 0.5 * vi * pv;
                    out_grad[layout.off_bym2 + i * h + hi] += pv;
                }
            }
        } else {
            for idx in 0..(s * h) {
                let v = theta[layout.off_bym2 + idx];
                nll += 0.5 * lambda_main * v * v;
                out_grad[layout.off_bym2 + idx] += lambda_main * v;
            }
        }
    }

    for (pi, &(_, kp)) in layout.main_parents.iter().enumerate() {
        let off = layout.off_main[pi];
        let g_th = zero_sum_nd_isometric_transpose(&g_main[pi], &[kp - 1, h]);
        for i in 0..g_th.len() {
            let v = theta[off + i];
            nll += 0.5 * lambda_main * v * v;
            out_grad[off + i] = g_th[i] + lambda_main * v;
        }
    }

    for (mi, sp) in layout.inter_specs.iter().enumerate() {
        let off = layout.off_inter[mi];
        let g_th = zero_sum_nd_isometric_transpose(&g_inter[mi], &[sp.k_a - 1, sp.k_b - 1, h]);
        let lam = sp.lambda;
        for i in 0..g_th.len() {
            let v = theta[off + i];
            nll += 0.5 * lam * v * v;
            out_grad[off + i] = g_th[i] + lam * v;
        }
    }

    for (ci, _) in layout.cont_parents.iter().enumerate() {
        let off = layout.off_cont[ci];
        let mut g_f = vec![0.0f64; h];
        for f in 0..4 {
            zero_sum_constrain_1d_transpose(&g_cont[ci][f * k..(f + 1) * k], &mut g_f);
            for hi in 0..h {
                let idx = off + f * h + hi;
                let v = theta[idx];
                nll += 0.5 * lambda_cont * v * v;
                out_grad[idx] = g_f[hi] + lambda_cont * v;
            }
        }
    }

    let inv_sc = 1.0 / scale_div.max(1.0);
    for g in out_grad.iter_mut() {
        *g *= inv_sc;
    }
    nll * inv_sc
}

/// Clean normalized L-BFGS minimizer (memory `m = 10`, Armijo backtracking) for strictly convex objectives.
fn lbfgs_minimize(
    x: &mut [f64],
    max_iters: usize,
    mut eval_fg: impl FnMut(&[f64], &mut [f64]) -> f64,
) -> f64 {
    let d = x.len();
    if d == 0 {
        return 0.0;
    }
    const M: usize = 10;
    let mut g = vec![0.0f64; d];
    let mut f = eval_fg(x, &mut g);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M);

    let mut q = vec![0.0f64; d];
    let mut dir = vec![0.0f64; d];
    let mut x_new = vec![0.0f64; d];
    let mut g_new = vec![0.0f64; d];
    let mut alpha_buf = [0.0f64; M];

    let g0_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-6);

    for _iter in 0..max_iters {
        let g_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if g_norm < 1e-4 * g0_norm || g_norm < 1e-7 {
            break;
        }
        q.copy_from_slice(&g);
        let k_hist = s_hist.len();
        for i in (0..k_hist).rev() {
            let dot: f64 = s_hist[i].iter().zip(&q).map(|(a, b)| a * b).sum();
            let a_i = rho_hist[i] * dot;
            alpha_buf[i] = a_i;
            for j in 0..d {
                q[j] -= a_i * y_hist[i][j];
            }
        }
        let gamma = if k_hist > 0 {
            let last = k_hist - 1;
            let sy: f64 = s_hist[last].iter().zip(&y_hist[last]).map(|(a, b)| a * b).sum();
            let yy: f64 = y_hist[last].iter().map(|v| v * v).sum();
            (sy / yy.max(1e-18)).clamp(1e-4, 1e4)
        } else {
            (1.0 / g_norm.max(0.5)).min(2.0)
        };
        for j in 0..d {
            dir[j] = -gamma * q[j];
        }
        for i in 0..k_hist {
            let dot: f64 = y_hist[i].iter().zip(&dir).map(|(a, b)| a * b).sum();
            let beta = rho_hist[i] * dot;
            let coeff = alpha_buf[i] - beta;
            for j in 0..d {
                dir[j] -= coeff * s_hist[i][j];
            }
        }
        let mut dg: f64 = dir.iter().zip(&g).map(|(a, b)| a * b).sum();
        if dg >= 0.0 || !dg.is_finite() {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let sc = (1.0 / g_norm.max(0.5)).min(2.0);
            for j in 0..d {
                dir[j] = -sc * g[j];
            }
            dg = -sc * g_norm * g_norm;
        }

        let mut step = 1.0f64;
        let mut accepted = false;
        let mut f_new = f;
        for _ls in 0..12 {
            for j in 0..d {
                x_new[j] = x[j] + step * dir[j];
            }
            f_new = eval_fg(&x_new, &mut g_new);
            if f_new.is_finite() && f_new <= f + 1e-4 * step * dg {
                accepted = true;
                break;
            }
            step *= 0.45;
        }
        if !accepted {
            break;
        }

        let mut s_vec = vec![0.0f64; d];
        let mut y_vec = vec![0.0f64; d];
        let mut sy = 0.0f64;
        for j in 0..d {
            s_vec[j] = x_new[j] - x[j];
            y_vec[j] = g_new[j] - g[j];
            sy += s_vec[j] * y_vec[j];
        }
        let df_rel = (f - f_new).abs() / f.abs().max(1e-6);
        x.copy_from_slice(&x_new);
        g.copy_from_slice(&g_new);
        f = f_new;

        if sy > 1e-14 {
            if s_hist.len() == M {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }
        if df_rel < 1e-7 {
            break;
        }
    }
    f
}

/// Fit one complete `HierarchicalMultinomialCond`:
/// 1. Discover exact high-confidence structural skip-pattern zero masks BEFORE L-BFGS.
/// 2. Empirical Bayes BYM2 `(rho_a, sigma_a^2)` on per-state Helmert log-odds.
/// 3. Normalized L-BFGS (`1/N_full` scaling, `m=10`, `55` iters) with exact masks + isometric 3-D tensors.
/// 4. Full-data Pass 1: orthogonalized intercept + exact `51x51` BYM2 Newton-Laplace update & Cholesky,
///    plus exact Helmert softmax Fisher diagonals (`H^T diag(p) H - (H^T p)^2`) on all blocks!
/// 5. Full-data Pass 2 (only if PUMA shrinkage active): recompute calibrated probs after Pass 1,
///    then fit exact Helmert-space hierarchical `(STATE, PUMA)` shrinkage with ZERO double-counting!
#[allow(clippy::too_many_arguments)]
fn fit_hierarchical_multinomial(
    schema: &NativeSchema,
    mat: &NativeRowMatrix,
    target_y: &[u16],
    k_out: usize,
    active_rows_full: &[usize],
    lbfgs_rows: &[usize],
    lbfgs_weights: &[f64],
    disc: &DiscoveredParents,
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
    bym2_graph: Option<&Bym2Graph>,
    cfg: &BayesSeqConfig,
) -> HierarchicalMultinomialCond {
    let h_out = k_out - 1;
    let use_bym2 = cfg.enable_bym2 && state_cat_pos.is_some() && bym2_graph.is_some();
    let n_states = state_cat_pos
        .map(|sp| schema.attributes[schema.cat_attr_indices[sp]].num_classes)
        .unwrap_or(0);

    // 1. Empirical Bayes BYM2 prior `(rho_a, sigma_a^2)` + global class frequencies
    let mut bym2_rho = 0.5f64;
    let mut bym2_sigma2 = 0.5f64;
    let mut bym2_prec_scaled: Option<Vec<f64>> = None;
    let mut bym2_warm_v: Vec<f64> = Vec::new();
    let mut tot_cls = vec![0usize; k_out];
    let n_tot = active_rows_full.len().max(1) as f64;

    if use_bym2 {
        let st_pos = state_cat_pos.unwrap();
        let st_col = &mat.cat_cols[st_pos];
        let graph = bym2_graph.unwrap();
        let mut st_cnt = vec![0usize; n_states];
        let mut st_cls = vec![0usize; n_states * k_out];
        for &r in active_rows_full {
            let si = st_col[r] as usize;
            let yi = target_y[r] as usize;
            st_cnt[si] += 1;
            st_cls[si * k_out + yi] += 1;
            tot_cls[yi] += 1;
        }
        let mut glob_lo = vec![0.0f64; k_out];
        for ki in 0..k_out {
            glob_lo[ki] = ((tot_cls[ki] as f64 + 1.0) / (n_tot + k_out as f64)).ln();
        }
        let mut st_helm = vec![0.0f64; n_states * h_out];
        let mut diff_k = vec![0.0f64; k_out];
        let mut h_tmp = vec![0.0f64; h_out];
        for si in 0..n_states {
            let ns = st_cnt[si] as f64;
            for ki in 0..k_out {
                let p_s = (st_cls[si * k_out + ki] as f64 + 1.0) / (ns + k_out as f64);
                diff_k[ki] = p_s.ln() - glob_lo[ki];
            }
            zero_sum_constrain_1d_transpose(&diff_k, &mut h_tmp);
            for hi in 0..h_out {
                st_helm[si * h_out + hi] = h_tmp[hi];
            }
        }
        let n_eb = h_out.min(12);
        let mut rho_sum = 0.0f64;
        let mut s2_sum = 0.0f64;
        let mut eb_cnt = 0usize;
        for hi in 0..n_eb {
            let obs: Vec<f64> = (0..n_states).map(|si| st_helm[si * h_out + hi]).collect();
            let (rk, s2k, _) = graph.fit_bym2_eb(&obs, &st_cnt, (k_out as f64).min(8.0));
            if s2k > 1e-5 {
                rho_sum += rk;
                s2_sum += s2k;
                eb_cnt += 1;
            }
        }
        if eb_cnt > 0 {
            bym2_rho = (rho_sum / eb_cnt as f64).clamp(0.10, 0.92);
            bym2_sigma2 = (s2_sum / eb_cnt as f64).clamp(0.05, 25.0);
        }
        let p_raw = graph.bym2_precision(bym2_rho);
        let inv_s2 = 1.0 / bym2_sigma2;
        bym2_prec_scaled = Some(p_raw.into_iter().map(|v| v * inv_s2).collect());
        // Warm-start BYM2 state field at 0.5x empirical Helmert log-odds (accelerates POBP/POWSP/VALP!)
        bym2_warm_v = st_helm.into_iter().map(|v| (0.5 * v).clamp(-4.0, 4.0)).collect();
    } else {
        for &r in active_rows_full {
            tot_cls[target_y[r] as usize] += 1;
        }
    }

    // 2. Build parameter layout (main effects + 2-way interactions + optional STATE x parent!)
    let main_parents_with_k: Vec<(SeqAttrRef, usize)> = disc
        .main_parents
        .iter()
        .map(|&p| (p, discrete_cardinality(schema, mat, p, false)))
        .collect();

    let mut inter_specs: Vec<InterSpec> = Vec::new();
    for &(ia, ib, ca, cb) in &disc.inter_pairs {
        let ka = discrete_cardinality(schema, mat, main_parents_with_k[ia].0, ca);
        let kb = discrete_cardinality(schema, mat, main_parents_with_k[ib].0, cb);
        inter_specs.push(InterSpec {
            slot_a: Some(ia),
            slot_b: ib,
            coarse_a: ca,
            coarse_b: cb,
            k_a: ka,
            k_b: kb,
            lambda: cfg.lambda_inter,
        });
    }
    if use_bym2 {
        for &(sb, cb) in &disc.state_inters {
            let kb = discrete_cardinality(schema, mat, main_parents_with_k[sb].0, cb);
            inter_specs.push(InterSpec {
                slot_a: None,
                slot_b: sb,
                coarse_a: false,
                coarse_b: cb,
                k_a: n_states,
                k_b: kb,
                lambda: cfg.lambda_state_inter,
            });
        }
    }

    let layout = ParamLayout::new(
        k_out,
        if use_bym2 { state_cat_pos } else { None },
        if use_bym2 { n_states } else { 0 },
        main_parents_with_k,
        inter_specs,
        disc.cont_parents.clone(),
    );

    let state_col: Option<&[u16]> = if use_bym2 {
        Some(&mat.cat_cols[state_cat_pos.unwrap()])
    } else {
        None
    };
    let main_cols: Vec<&[u16]> = layout
        .main_parents
        .iter()
        .map(|&(p, _)| get_discrete_col(mat, p, false))
        .collect();
    let inter_cols_a: Vec<&[u16]> = layout
        .inter_specs
        .iter()
        .map(|sp| match sp.slot_a {
            None => state_col.unwrap(),
            Some(ia) => get_discrete_col(mat, layout.main_parents[ia].0, sp.coarse_a),
        })
        .collect();
    let inter_cols_b: Vec<&[u16]> = layout
        .inter_specs
        .iter()
        .map(|sp| get_discrete_col(mat, layout.main_parents[sp.slot_b].0, sp.coarse_b))
        .collect();
    let cont_splines: Vec<&[[f32; 4]]> = layout
        .cont_parents
        .iter()
        .map(|&cp| mat.cont_splines[cp].as_slice())
        .collect();

    // 2b. Discover high-confidence structural zero skip-pattern masks BEFORE L-BFGS!
    //     Only mask when a non-geographic parent value has >= 500 obs, 0 obs of class k,
    //     AND global prevalence of class k is >= 0.005 (pure structural skip patterns, never finite-sample zeros!).
    let mut struct_masks: Vec<StructuralMaskRule> = Vec::new();
    let mut mask_parent_slots: Vec<usize> = Vec::new();
    for (pi, &(parent, kp)) in layout.main_parents.iter().enumerate() {
        if matches!(parent, SeqAttrRef::Cat(cp) if Some(cp) == state_cat_pos || Some(cp) == puma_cat_pos) {
            continue;
        }
        let col_p = main_cols[pi];
        let mut v_cnt = vec![0usize; kp];
        let mut vc_cnt = vec![0usize; kp * k_out];
        for &r in active_rows_full {
            let v = col_p[r] as usize;
            let y = target_y[r] as usize;
            v_cnt[v] += 1;
            vc_cnt[v * k_out + y] += 1;
        }
        let mut any_zero = false;
        let mut allowed = vec![true; kp * k_out];
        for v in 0..kp {
            if v_cnt[v] >= 500 {
                for ki in 0..k_out {
                    let p_glob = (tot_cls[ki] as f64) / n_tot;
                    if vc_cnt[v * k_out + ki] == 0 && p_glob >= 0.005 {
                        allowed[v * k_out + ki] = false;
                        any_zero = true;
                    }
                }
            }
        }
        if any_zero {
            mask_parent_slots.push(pi);
            struct_masks.push(StructuralMaskRule {
                parent,
                k_parent: kp,
                allowed,
            });
        }
    }
    let mask_slots: Vec<(usize, &StructuralMaskRule)> = mask_parent_slots
        .iter()
        .copied()
        .zip(struct_masks.iter())
        .collect();

    // 3. Initialize intercept + BYM2 warm start and run CLEAN normalized L-BFGS!
    let mut theta = vec![0.0f64; layout.total_dim];
    {
        let mut log_p = vec![0.0f64; k_out];
        for ki in 0..k_out {
            log_p[ki] = ((tot_cls[ki] as f64 + 0.5) / (n_tot + 0.5 * k_out as f64)).ln();
        }
        zero_sum_constrain_1d_transpose(&log_p, &mut theta[0..h_out]);
        if !bym2_warm_v.is_empty() {
            theta[layout.off_bym2..layout.off_bym2 + bym2_warm_v.len()]
                .copy_from_slice(&bym2_warm_v);
        }
    }

    let eff_w_sum: f64 = lbfgs_weights.iter().sum::<f64>().max(1.0);
    let w_norm_scale = n_tot / eff_w_sum;
    let norm_weights: Vec<f64> = lbfgs_weights.iter().map(|&w| w * w_norm_scale).collect();
    let p_bym2_ref = bym2_prec_scaled.as_deref();

    let _final_nll = lbfgs_minimize(&mut theta, cfg.max_lbfgs_iters, |th, gr| {
        eval_multinomial_nll_grad(
            &layout,
            th,
            lbfgs_rows,
            &norm_weights,
            target_y,
            state_col,
            &main_cols,
            &inter_cols_a,
            &inter_cols_b,
            &cont_splines,
            &mask_slots,
            p_bym2_ref,
            cfg.lambda_main,
            cfg.lambda_cont,
            n_tot,
            gr,
        )
    });

    // 4. Full-Data Pass 1: EXACT Helmert softmax Fisher information `(H^T diag(p) H - (H^T p)^2)`
    //    + exact orthogonalized intercept & `51x51` BYM2 Newton-Laplace update + Cholesky!
    let mut exp_p = ExpandedParams::from_theta(&layout, &theta);

    let mut g_mu_full = vec![0.0f64; k_out];
    let mut f_int_h = vec![0.0f64; h_out];
    let mut g_st_full = vec![0.0f64; if use_bym2 { n_states * k_out } else { 0 }];
    let mut f_st_h = vec![0.0f64; if use_bym2 { n_states * h_out } else { 0 }];
    let mut f_main_h: Vec<Vec<f64>> = layout
        .main_parents
        .iter()
        .map(|&(_, kp)| vec![0.0f64; kp * h_out])
        .collect();
    let mut f_inter_h: Vec<Vec<f64>> = layout
        .inter_specs
        .iter()
        .map(|sp| vec![0.0f64; sp.k_a * sp.k_b * h_out])
        .collect();
    let mut f_cont_h: Vec<Vec<f64>> = layout
        .cont_parents
        .iter()
        .map(|_| vec![0.0f64; 4 * h_out])
        .collect();

    let mut logits = vec![0.0f64; k_out];
    let mut probs = vec![0.0f64; k_out];
    let mut f_row_h = vec![0.0f64; h_out];
    let mut allowed = vec![true; k_out];

    for &r in active_rows_full {
        let y = target_y[r] as usize;
        logits.copy_from_slice(&exp_p.mu);
        let si = if use_bym2 { state_col.unwrap()[r] as usize } else { 0 };
        if use_bym2 {
            let sl = &exp_p.u_state[si * k_out..(si + 1) * k_out];
            for ki in 0..k_out {
                logits[ki] += sl[ki];
            }
        }
        for pi in 0..main_cols.len() {
            let v = main_cols[pi][r] as usize;
            let sl = &exp_p.b_main[pi][v * k_out..(v + 1) * k_out];
            for ki in 0..k_out {
                logits[ki] += sl[ki];
            }
        }
        for (mi, sp) in layout.inter_specs.iter().enumerate() {
            let va = inter_cols_a[mi][r] as usize;
            let vb = inter_cols_b[mi][r] as usize;
            let off = (va * sp.k_b + vb) * k_out;
            let sl = &exp_p.g_inter[mi][off..off + k_out];
            for ki in 0..k_out {
                logits[ki] += sl[ki];
            }
        }
        for ci in 0..cont_splines.len() {
            let sp = cont_splines[ci][r];
            let wc = &exp_p.w_cont[ci];
            for f in 0..4 {
                let sf = sp[f] as f64;
                if sf != 0.0 {
                    let sl = &wc[f * k_out..(f + 1) * k_out];
                    for ki in 0..k_out {
                        logits[ki] += sf * sl[ki];
                    }
                }
            }
        }

        let masked = compute_row_allowed(k_out, r, &main_cols, &mask_slots, &mut allowed);
        if masked && !allowed[y] {
            allowed[y] = true;
        }
        let mut mx = f64::NEG_INFINITY;
        for ki in 0..k_out {
            if !masked || allowed[ki] {
                mx = mx.max(logits[ki]);
            }
        }
        let mut s_exp = 0.0f64;
        for ki in 0..k_out {
            if !masked || allowed[ki] {
                let e = (logits[ki] - mx).exp();
                probs[ki] = e;
                s_exp += e;
            } else {
                probs[ki] = 0.0;
            }
        }
        let inv_s = 1.0 / s_exp;
        for ki in 0..k_out {
            probs[ki] *= inv_s;
            let d = probs[ki] - if ki == y { 1.0 } else { 0.0 };
            g_mu_full[ki] += d;
            if use_bym2 {
                g_st_full[si * k_out + ki] += d;
            }
        }
        // EXACT O(K) Helmert-space softmax Fisher diagonal for this row!
        helmert_softmax_fisher_diag_1d(&probs, &mut f_row_h);
        for hi in 0..h_out {
            f_int_h[hi] += f_row_h[hi];
            if use_bym2 {
                f_st_h[si * h_out + hi] += f_row_h[hi];
            }
        }
        for pi in 0..main_cols.len() {
            let v = main_cols[pi][r] as usize;
            let dst = &mut f_main_h[pi][v * h_out..(v + 1) * h_out];
            for hi in 0..h_out {
                dst[hi] += f_row_h[hi];
            }
        }
        for (mi, sp) in layout.inter_specs.iter().enumerate() {
            let va = inter_cols_a[mi][r] as usize;
            let vb = inter_cols_b[mi][r] as usize;
            let off = (va * sp.k_b + vb) * h_out;
            let dst = &mut f_inter_h[mi][off..off + h_out];
            for hi in 0..h_out {
                dst[hi] += f_row_h[hi];
            }
        }
        for ci in 0..cont_splines.len() {
            let sp = cont_splines[ci][r];
            let dst_c = &mut f_cont_h[ci];
            for f in 0..4 {
                let sf2 = (sp[f] as f64) * (sp[f] as f64);
                if sf2 > 0.0 {
                    let dst = &mut dst_c[f * h_out..(f + 1) * h_out];
                    for hi in 0..h_out {
                        dst[hi] += sf2 * f_row_h[hi];
                    }
                }
            }
        }
    }

    // 4a. Exact orthogonalized Intercept + BYM2 `51x51` Newton-Laplace update (ZERO double-counting!):
    //     First compute exact intercept step `d_int`, subtract `f_st_h[si, hi] * d_int` from `g_st_h`
    //     (first-order Schur complement!), then solve the exact `51x51` BYM2 system!
    let mut g_int_h = vec![0.0f64; h_out];
    zero_sum_constrain_1d_transpose(&g_mu_full, &mut g_int_h);
    let mut intercept_std = vec![0.0f32; h_out];
    let mut d_int = vec![0.0f64; h_out];
    for hi in 0..h_out {
        let prec = f_int_h[hi] + 1e-3;
        let step = (-(g_int_h[hi] + 1e-3 * theta[hi]) / prec).clamp(-1.5, 1.5);
        d_int[hi] = step;
        theta[hi] += step;
        intercept_std[hi] = (1.0 / prec).sqrt() as f32;
    }
    zero_sum_constrain_1d(&theta[0..h_out], &mut exp_p.mu);

    let bym2_state = if use_bym2 {
        let s = n_states;
        let p_mat = bym2_prec_scaled.as_ref().unwrap();
        let mut g_vh = vec![0.0f64; s * h_out];
        for si in 0..s {
            zero_sum_constrain_1d_transpose(
                &g_st_full[si * k_out..(si + 1) * k_out],
                &mut g_vh[si * h_out..(si + 1) * h_out],
            );
            // Schur-complement adjustment for the intercept step already applied above (zero double-counting!)
            for hi in 0..h_out {
                g_vh[si * h_out + hi] += f_st_h[si * h_out + hi] * d_int[hi];
            }
        }
        let mut post_chol_l = Vec::with_capacity(h_out);
        let mut a_mat = vec![0.0f64; s * s];
        let mut l_mat = vec![0.0f64; s * s];
        let mut rhs = vec![0.0f64; s];
        let mut delta = vec![0.0f64; s];

        for hi in 0..h_out {
            for i in 0..s {
                let mut pv = 0.0f64;
                for j in 0..s {
                    let pij = p_mat[i * s + j];
                    a_mat[i * s + j] = pij;
                    pv += pij * theta[layout.off_bym2 + j * h_out + hi];
                }
                a_mat[i * s + i] += f_st_h[i * h_out + hi].max(1e-6);
                rhs[i] = -(g_vh[i * h_out + hi] + pv);
            }
            if cholesky_factor(&a_mat, s, &mut l_mat) {
                cholesky_solve_from_l(&l_mat, &rhs, s, &mut delta);
                for i in 0..s {
                    theta[layout.off_bym2 + i * h_out + hi] += delta[i].clamp(-3.5, 3.5);
                }
                post_chol_l.push(l_mat.iter().map(|&v| v as f32).collect());
            } else {
                let mut diag_l = vec![0.0f32; s * s];
                for i in 0..s {
                    diag_l[i * s + i] = (f_st_h[i * h_out + hi] + 1.0).sqrt() as f32;
                }
                post_chol_l.push(diag_l);
            }
        }
        let mut u_logits = vec![0.0f32; s * k_out];
        let mut v_helmert = vec![0.0f32; s * h_out];
        let mut u_row = vec![0.0f64; k_out];
        for si in 0..s {
            let src = &theta[layout.off_bym2 + si * h_out..layout.off_bym2 + (si + 1) * h_out];
            zero_sum_constrain_1d(src, &mut u_row);
            for hi in 0..h_out {
                v_helmert[si * h_out + hi] = src[hi] as f32;
            }
            for ki in 0..k_out {
                u_logits[si * k_out + ki] = u_row[ki] as f32;
                exp_p.u_state[si * k_out + ki] = u_row[ki];
            }
        }
        Some(Bym2StateEffect {
            state_cat_pos: state_cat_pos.unwrap(),
            num_states: s,
            num_classes: k_out,
            fitted_rho: bym2_rho,
            fitted_sigma2: bym2_sigma2,
            u_logits,
            v_helmert,
            post_chol_l,
        })
    } else {
        None
    };

    // 5. Full-Data Pass 2 (ONLY when PUMA shrinkage is active): recompute calibrated probs AFTER
    //    updated intercept + BYM2, and fit exact Helmert-space hierarchical `(STATE, PUMA)` shrinkage!
    let do_puma = cfg.enable_puma_shrinkage
        && state_cat_pos.is_some()
        && puma_cat_pos.is_some()
        && disc.puma_cond_mi >= cfg.puma_mi_threshold;

    let puma_effect = if do_puma {
        let pu_st_col = mat.cat_cols[state_cat_pos.unwrap()].as_slice();
        let pu_col = mat.cat_cols[puma_cat_pos.unwrap()].as_slice();
        let mut puma_stats: HashMap<u32, (Vec<f64>, Vec<f64>)> = HashMap::new();
        let mut g_row_h = vec![0.0f64; h_out];
        let mut d_row_k = vec![0.0f64; k_out];

        for &r in active_rows_full {
            let y = target_y[r] as usize;
            logits.copy_from_slice(&exp_p.mu);
            let si = if use_bym2 { state_col.unwrap()[r] as usize } else { 0 };
            if use_bym2 {
                let sl = &exp_p.u_state[si * k_out..(si + 1) * k_out];
                for ki in 0..k_out {
                    logits[ki] += sl[ki];
                }
            }
            for pi in 0..main_cols.len() {
                let v = main_cols[pi][r] as usize;
                let sl = &exp_p.b_main[pi][v * k_out..(v + 1) * k_out];
                for ki in 0..k_out {
                    logits[ki] += sl[ki];
                }
            }
            for (mi, sp) in layout.inter_specs.iter().enumerate() {
                let va = inter_cols_a[mi][r] as usize;
                let vb = inter_cols_b[mi][r] as usize;
                let off = (va * sp.k_b + vb) * k_out;
                let sl = &exp_p.g_inter[mi][off..off + k_out];
                for ki in 0..k_out {
                    logits[ki] += sl[ki];
                }
            }
            for ci in 0..cont_splines.len() {
                let sp = cont_splines[ci][r];
                let wc = &exp_p.w_cont[ci];
                for f in 0..4 {
                    let sf = sp[f] as f64;
                    if sf != 0.0 {
                        let sl = &wc[f * k_out..(f + 1) * k_out];
                        for ki in 0..k_out {
                            logits[ki] += sf * sl[ki];
                        }
                    }
                }
            }
            let masked = compute_row_allowed(k_out, r, &main_cols, &mask_slots, &mut allowed);
            if masked && !allowed[y] {
                allowed[y] = true;
            }
            let mut mx = f64::NEG_INFINITY;
            for ki in 0..k_out {
                if !masked || allowed[ki] {
                    mx = mx.max(logits[ki]);
                }
            }
            let mut s_exp = 0.0f64;
            for ki in 0..k_out {
                if !masked || allowed[ki] {
                    let e = (logits[ki] - mx).exp();
                    probs[ki] = e;
                    s_exp += e;
                } else {
                    probs[ki] = 0.0;
                }
            }
            let inv_s = 1.0 / s_exp;
            for ki in 0..k_out {
                probs[ki] *= inv_s;
                d_row_k[ki] = probs[ki] - if ki == y { 1.0 } else { 0.0 };
            }
            zero_sum_constrain_1d_transpose(&d_row_k, &mut g_row_h);
            helmert_softmax_fisher_diag_1d(&probs, &mut f_row_h);

            let key = ((pu_st_col[r] as u32) << 16) | (pu_col[r] as u32);
            let entry = puma_stats
                .entry(key)
                .or_insert_with(|| (vec![0.0f64; h_out], vec![0.0f64; h_out]));
            for hi in 0..h_out {
                entry.0[hi] += g_row_h[hi];
                entry.1[hi] += f_row_h[hi];
            }
        }

        let mut keys: Vec<u32> = puma_stats.keys().copied().collect();
        keys.sort_unstable();
        let mut sp_index = HashMap::with_capacity(keys.len() * 2);
        let mut deltas = Vec::with_capacity(keys.len() * k_out);
        let mut v_helmert = Vec::with_capacity(keys.len() * h_out);
        let mut post_std_h = Vec::with_capacity(keys.len() * h_out);
        let lam_p = cfg.puma_prior_prec;
        let mut vh = vec![0.0f64; h_out];
        let mut zk = vec![0.0f64; k_out];

        for key in keys {
            let (ref g_h, ref f_h) = puma_stats[&key];
            for hi in 0..h_out {
                let prec = f_h[hi] + lam_p;
                vh[hi] = (-g_h[hi] / prec).clamp(-2.0, 2.0);
                v_helmert.push(vh[hi] as f32);
                post_std_h.push((1.0 / prec).sqrt() as f32);
            }
            zero_sum_constrain_1d(&vh, &mut zk);
            let slot = sp_index.len();
            sp_index.insert(key, slot);
            for ki in 0..k_out {
                deltas.push(zk[ki] as f32);
            }
        }
        Some(PumaShrinkageEffect {
            state_cat_pos: state_cat_pos.unwrap(),
            puma_cat_pos: puma_cat_pos.unwrap(),
            num_classes: k_out,
            sp_index,
            deltas,
            v_helmert,
            post_std_h,
        })
    } else {
        None
    };

    // 6. Assemble main effects, isometric 3-D interactions, and continuous spline blocks with exact Laplace stds
    let mut main_effects = Vec::with_capacity(layout.main_parents.len());
    for (pi, &(parent, kp)) in layout.main_parents.iter().enumerate() {
        let off = layout.off_main[pi];
        let len = (kp - 1) * h_out;
        let f_th = helmert_diag_pullback_leading(&f_main_h[pi], &[kp - 1], h_out);
        let theta_std: Vec<f32> = f_th
            .iter()
            .map(|&f| (1.0 / (f + cfg.lambda_main)).sqrt() as f32)
            .collect();
        main_effects.push(MainEffectBlock {
            parent,
            k_parent: kp,
            k_out,
            b_logits: exp_p.b_main[pi].iter().map(|&v| v as f32).collect(),
            theta: theta[off..off + len].iter().map(|&v| v as f32).collect(),
            theta_std,
        });
    }

    let mut pair_interactions = Vec::with_capacity(layout.inter_specs.len());
    for (mi, sp) in layout.inter_specs.iter().enumerate() {
        let off = layout.off_inter[mi];
        let len = (sp.k_a - 1) * (sp.k_b - 1) * h_out;
        let f_th = helmert_diag_pullback_leading(&f_inter_h[mi], &[sp.k_a - 1, sp.k_b - 1], h_out);
        let theta_std: Vec<f32> = f_th
            .iter()
            .map(|&f| (1.0 / (f + sp.lambda)).sqrt() as f32)
            .collect();
        let parent_a = match sp.slot_a {
            None => SeqAttrRef::Cat(state_cat_pos.unwrap()),
            Some(ia) => layout.main_parents[ia].0,
        };
        let parent_b = layout.main_parents[sp.slot_b].0;
        pair_interactions.push(PairInteractionBlock {
            parent_a,
            parent_b,
            coarse_a: sp.coarse_a,
            coarse_b: sp.coarse_b,
            k_a: sp.k_a,
            k_b: sp.k_b,
            k_out,
            gamma_logits: exp_p.g_inter[mi].iter().map(|&v| v as f32).collect(),
            theta: theta[off..off + len].iter().map(|&v| v as f32).collect(),
            theta_std,
        });
    }

    let mut cont_splines_out = Vec::with_capacity(layout.cont_parents.len());
    for (ci, &cp) in layout.cont_parents.iter().enumerate() {
        let off = layout.off_cont[ci];
        let th_std: Vec<f32> = f_cont_h[ci]
            .iter()
            .map(|&f| (1.0 / (f + cfg.lambda_cont)).sqrt() as f32)
            .collect();
        cont_splines_out.push(ContSplineBlock {
            cont_pos: cp,
            k_out,
            w_logits: exp_p.w_cont[ci].iter().map(|&v| v as f32).collect(),
            theta: theta[off..off + 4 * h_out].iter().map(|&v| v as f32).collect(),
            theta_std: th_std,
        });
    }

    HierarchicalMultinomialCond {
        num_classes: k_out,
        intercept_logits: exp_p.mu.into_iter().map(|v| v as f32).collect(),
        intercept_theta: theta[0..h_out].iter().map(|&v| v as f32).collect(),
        intercept_std,
        bym2_state,
        puma_effect,
        main_effects,
        pair_interactions,
        cont_splines: cont_splines_out,
        struct_masks,
    }
}

/// Fit an exact Dirichlet-Multinomial lookup table over `parents` on ALL rows.
fn fit_exact_lookup(
    schema: &NativeSchema,
    mat: &NativeRowMatrix,
    target_y: &[u16],
    k_out: usize,
    parents: &[SeqAttrRef],
    alpha_prior: f64,
) -> ExactLookupCond {
    let parent_cards: Vec<usize> = parents
        .iter()
        .map(|&p| discrete_cardinality(schema, mat, p, false))
        .collect();
    let n_cells: usize = parent_cards.iter().product::<usize>().max(1);
    let cols: Vec<&[u16]> = parents
        .iter()
        .map(|&p| get_discrete_col(mat, p, false))
        .collect();

    let mut counts = vec![0usize; n_cells * k_out];
    let mut cell_tot = vec![0usize; n_cells];
    let mut glob_cnt = vec![0usize; k_out];

    for r in 0..mat.num_rows {
        let mut ci = 0usize;
        for pi in 0..parents.len() {
            ci = ci * parent_cards[pi] + (cols[pi][r] as usize);
        }
        let y = target_y[r] as usize;
        counts[ci * k_out + y] += 1;
        cell_tot[ci] += 1;
        glob_cnt[y] += 1;
    }

    let n_tot = mat.num_rows.max(1) as f64;
    let mut probs = vec![0.0f32; n_cells * k_out];
    let mut dir_alphas = vec![0.0f32; n_cells * k_out];

    for ci in 0..n_cells {
        let ct = cell_tot[ci];
        let base = ci * k_out;
        if ct == 0 {
            for k in 0..k_out {
                let p = (glob_cnt[k] as f64) / n_tot;
                probs[base + k] = p as f32;
                dir_alphas[base + k] = (p * alpha_prior.max(1.0)) as f32;
            }
        } else {
            let mut a_sum = 0.0f64;
            for k in 0..k_out {
                let c = counts[base + k];
                let a = if c > 0 { (c as f64) + alpha_prior } else { 0.0 };
                dir_alphas[base + k] = a as f32;
                a_sum += a;
            }
            for k in 0..k_out {
                probs[base + k] = ((dir_alphas[base + k] as f64) / a_sum.max(1e-12)) as f32;
            }
        }
    }

    ExactLookupCond {
        parents: parents.to_vec(),
        parent_cards,
        num_classes: k_out,
        probs,
        dir_alphas,
    }
}

// ============================================================================
// 7. Complete Path B Synthesizer (`BayesSeqModel`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BayesSeqModel {
    pub schema: NativeSchema,
    pub config: BayesSeqConfig,
    pub order: Vec<SeqAttrRef>,
    pub nodes: Vec<SeqNodeModel>,
    pub ref_to_step: HashMap<SeqAttrRef, usize>,
    pub parent_steps: Vec<Vec<usize>>,
    pub cont_bin_specs: Vec<ContBinSpec>,
    pub state_cat_pos: Option<usize>,
    pub puma_cat_pos: Option<usize>,
    pub diag: BayesSeqDiagnostics,
}

impl BayesSeqModel {
    pub fn build(table: &BitTable, schema: &NativeSchema, cfg: BayesSeqConfig) -> Result<Self, String> {
        let t0 = Instant::now();
        let n = table.num_rows;
        let mat = build_native_row_matrix(table, schema, cfg.cont_int_bins);
        let order = build_topological_order(schema);

        let state_cat_pos = schema
            .find_cat_attr_pos("STATE")
            .or_else(|| schema.find_cat_attr_pos("ST"));
        let puma_cat_pos = schema.find_cat_attr_pos("PUMA");
        let region_cat_pos = schema.find_cat_attr_pos("REGION");
        let division_cat_pos = schema.find_cat_attr_pos("DIVISION");

        let bym2_graph = state_cat_pos.and_then(|sp| {
            let labels = &schema.attributes[schema.cat_attr_indices[sp]].value_labels;
            Bym2Graph::from_us_state_fips(labels)
        });

        let pincp_cont_pos = schema
            .cont_attr_indices
            .iter()
            .position(|&ai| schema.attributes[ai].name == "PINCP");
        let hincp_cont_pos = schema
            .cont_attr_indices
            .iter()
            .position(|&ai| schema.attributes[ai].name == "HINCP");

        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let n_mi = n.min(60_000);
        let mi_stride = (n / n_mi.max(1)).max(1);
        let mi_rows: Vec<usize> = (0..n).step_by(mi_stride).take(n_mi).collect();

        let (lbfgs_rows, lbfgs_weights) =
            build_stratified_lbfgs_sample(&mat, state_cat_pos, schema, cfg.lbfgs_sub_rows, &mut rng);
        let all_rows: Vec<usize> = (0..n).collect();

        let step_specs: Vec<(usize, SeqAttrRef, Vec<SeqAttrRef>)> = order
            .iter()
            .enumerate()
            .map(|(step, &aref)| (step, aref, order[..step].to_vec()))
            .collect();

        let nodes: Vec<SeqNodeModel> = step_specs
            .into_par_iter()
            .map(|(_step, aref, preds)| match aref {
                SeqAttrRef::Cat(cat_pos) => {
                    let k_out = schema.attributes[schema.cat_attr_indices[cat_pos]].num_classes;
                    let target_y = &mat.cat_cols[cat_pos];

                    if Some(cat_pos) == state_cat_pos {
                        return SeqNodeModel::ExactLookup(fit_exact_lookup(
                            schema, &mat, target_y, k_out, &[], 0.5,
                        ));
                    }
                    if Some(cat_pos) == region_cat_pos || Some(cat_pos) == division_cat_pos {
                        if let Some(st_pos) = state_cat_pos {
                            if preds.contains(&SeqAttrRef::Cat(st_pos)) {
                                return SeqNodeModel::ExactLookup(fit_exact_lookup(
                                    schema,
                                    &mat,
                                    target_y,
                                    k_out,
                                    &[SeqAttrRef::Cat(st_pos)],
                                    0.0,
                                ));
                            }
                        }
                    }
                    if Some(cat_pos) == puma_cat_pos {
                        if let Some(st_pos) = state_cat_pos {
                            if preds.contains(&SeqAttrRef::Cat(st_pos)) {
                                return SeqNodeModel::ExactLookup(fit_exact_lookup(
                                    schema,
                                    &mat,
                                    target_y,
                                    k_out,
                                    &[SeqAttrRef::Cat(st_pos)],
                                    0.25,
                                ));
                            }
                        }
                    }

                    if k_out <= 1 || preds.is_empty() {
                        return SeqNodeModel::ExactLookup(fit_exact_lookup(
                            schema, &mat, target_y, k_out, &[], 0.5,
                        ));
                    }

                    let disc = discover_parents(
                        schema,
                        &mat,
                        target_y,
                        k_out,
                        &preds,
                        state_cat_pos.filter(|&s| preds.contains(&SeqAttrRef::Cat(s))),
                        puma_cat_pos.filter(|&p| preds.contains(&SeqAttrRef::Cat(p))),
                        &mi_rows,
                        cfg.max_parents,
                        cfg.max_inter_pairs,
                    );

                    if let Some(ref exact_p) = disc.exact_tuple {
                        return SeqNodeModel::ExactLookup(fit_exact_lookup(
                            schema, &mat, target_y, k_out, exact_p, 0.05,
                        ));
                    }

                    let cond = fit_hierarchical_multinomial(
                        schema,
                        &mat,
                        target_y,
                        k_out,
                        &all_rows,
                        &lbfgs_rows,
                        &lbfgs_weights,
                        &disc,
                        state_cat_pos.filter(|&s| preds.contains(&SeqAttrRef::Cat(s))),
                        puma_cat_pos.filter(|&p| preds.contains(&SeqAttrRef::Cat(p))),
                        bym2_graph.as_ref(),
                        &cfg,
                    );
                    SeqNodeModel::HierarchicalCat(cond)
                }
                SeqAttrRef::Cont(cont_pos) => {
                    let spec = mat.cont_bin_specs[cont_pos].clone();
                    let target_bins = &mat.cont_bins[cont_pos];
                    let k_out = spec.num_bins;
                    let st_in_preds = state_cat_pos.filter(|&s| preds.contains(&SeqAttrRef::Cat(s)));
                    let pu_in_preds = puma_cat_pos.filter(|&p| preds.contains(&SeqAttrRef::Cat(p)));

                    let (eq_gate, bin_fit_full, bin_fit_lbfgs, bin_fit_weights) =
                        if Some(cont_pos) == hincp_cont_pos
                            && pincp_cont_pos
                                .is_some_and(|pp| preds.contains(&SeqAttrRef::Cont(pp)))
                        {
                            let pp = pincp_cont_pos.unwrap();
                            let p_max = mat.cont_bin_specs[pp].max_val;
                            let h_max = spec.max_val;
                            let mut eq_y = vec![0u16; n];
                            let mut neq_full = Vec::with_capacity(n);
                            for r in 0..n {
                                let ps = mat.cont_state[pp][r];
                                let hs = mat.cont_state[cont_pos][r];
                                let pv = (mat.cont_vals[pp][r] as f64) * p_max;
                                let hv = (mat.cont_vals[cont_pos][r] as f64) * h_max;
                                let is_eq = (ps == hs && (ps == 0 || ps == 2))
                                    || (ps == 1 && hs == 1 && (pv - hv).abs() <= 1.5);
                                if is_eq {
                                    eq_y[r] = 1;
                                } else {
                                    neq_full.push(r);
                                }
                            }
                            let disc_eq = discover_parents(
                                schema,
                                &mat,
                                &eq_y,
                                2,
                                &preds,
                                st_in_preds,
                                None,
                                &mi_rows,
                                10,
                                2,
                            );
                            let eq_cond = fit_hierarchical_multinomial(
                                schema,
                                &mat,
                                &eq_y,
                                2,
                                &all_rows,
                                &lbfgs_rows,
                                &lbfgs_weights,
                                &disc_eq,
                                st_in_preds,
                                None,
                                bym2_graph.as_ref(),
                                &cfg,
                            );
                            let mut neq_lb = Vec::with_capacity(lbfgs_rows.len());
                            let mut neq_w = Vec::with_capacity(lbfgs_rows.len());
                            for (i, &r) in lbfgs_rows.iter().enumerate() {
                                if eq_y[r] == 0 {
                                    neq_lb.push(r);
                                    neq_w.push(lbfgs_weights[i]);
                                }
                            }
                            (
                                Some(ContinuousEqualityGate {
                                    ref_cont_pos: pp,
                                    ref_max_val: p_max,
                                    eq_cond,
                                }),
                                neq_full,
                                neq_lb,
                                neq_w,
                            )
                        } else {
                            (
                                None,
                                all_rows.clone(),
                                lbfgs_rows.clone(),
                                lbfgs_weights.clone(),
                            )
                        };

                    let mut disc = discover_parents(
                        schema,
                        &mat,
                        target_bins,
                        k_out,
                        &preds,
                        st_in_preds,
                        pu_in_preds,
                        &mi_rows,
                        cfg.max_parents.max(10),
                        cfg.max_inter_pairs.max(3),
                    );
                    disc.puma_cond_mi = disc.puma_cond_mi.max(cfg.puma_mi_threshold);

                    let bin_cond = fit_hierarchical_multinomial(
                        schema,
                        &mat,
                        target_bins,
                        k_out,
                        &bin_fit_full,
                        &bin_fit_lbfgs,
                        &bin_fit_weights,
                        &disc,
                        st_in_preds,
                        pu_in_preds,
                        bym2_graph.as_ref(),
                        &cfg,
                    );

                    let n_int = spec.int_edges.len().saturating_sub(1);
                    let mut bin_vals: Vec<Vec<f64>> = vec![Vec::new(); n_int];
                    let fi = spec.first_int_bin as usize;
                    for r in 0..n {
                        if mat.cont_state[cont_pos][r] == 1 {
                            let b = target_bins[r] as usize;
                            if b >= fi && b < fi + n_int {
                                bin_vals[b - fi].push(mat.cont_vals[cont_pos][r]);
                            }
                        }
                    }
                    let int_atoms: Vec<BinAtomReservoir> = (0..n_int)
                        .map(|bi| {
                            BinAtomReservoir::from_values(
                                &bin_vals[bi],
                                spec.int_edges[bi],
                                spec.int_edges[bi + 1],
                                cfg.max_atoms_per_bin,
                            )
                        })
                        .collect();

                    SeqNodeModel::NonParamCont(NonParamContCond {
                        spec,
                        eq_gate,
                        bin_cond,
                        int_atoms,
                    })
                }
            })
            .collect();

        let mut ref_to_step = HashMap::with_capacity(order.len() * 2);
        for (step, &r) in order.iter().enumerate() {
            ref_to_step.insert(r, step);
        }
        let parent_steps: Vec<Vec<usize>> = nodes
            .iter()
            .enumerate()
            .map(|(step, node)| {
                let mut ps: Vec<usize> = node
                    .parent_refs()
                    .into_iter()
                    .filter_map(|pr| ref_to_step.get(&pr).copied())
                    .filter(|&p_step| p_step < step)
                    .collect();
                ps.sort_unstable();
                ps.dedup();
                ps
            })
            .collect();

        let mut num_exact = 0usize;
        let mut num_hier = 0usize;
        let mut num_cont = 0usize;
        let mut num_bym2 = 0usize;
        let mut num_puma = 0usize;
        let mut num_inter = 0usize;
        let mut rho_sum = 0.0f64;
        let mut total_bytes = 0usize;
        let mut valid_sp_pairs = 0usize;

        for (step, node) in nodes.iter().enumerate() {
            total_bytes += node.memory_bytes();
            match node {
                SeqNodeModel::ExactLookup(e) => {
                    num_exact += 1;
                    if let SeqAttrRef::Cat(cp) = order[step] {
                        if Some(cp) == puma_cat_pos {
                            valid_sp_pairs = e.probs.iter().filter(|&&p| p > 0.0).count();
                        }
                    }
                }
                SeqNodeModel::HierarchicalCat(h) => {
                    num_hier += 1;
                    if let Some(ref b) = h.bym2_state {
                        num_bym2 += 1;
                        rho_sum += b.fitted_rho;
                    }
                    if h.puma_effect.is_some() {
                        num_puma += 1;
                    }
                    num_inter += h.pair_interactions.len();
                }
                SeqNodeModel::NonParamCont(c) => {
                    num_cont += 1;
                    if let Some(ref b) = c.bin_cond.bym2_state {
                        num_bym2 += 1;
                        rho_sum += b.fitted_rho;
                    }
                    if c.bin_cond.puma_effect.is_some() {
                        num_puma += 1;
                    }
                    num_inter += c.bin_cond.pair_interactions.len();
                }
            }
        }

        let diag = BayesSeqDiagnostics {
            build_secs: t0.elapsed().as_secs_f64(),
            num_nodes: nodes.len(),
            num_exact_lookup: num_exact,
            num_hierarchical_cat: num_hier,
            num_nonparam_cont: num_cont,
            num_bym2_nodes: num_bym2,
            num_puma_nodes: num_puma,
            num_inter_tensors: num_inter,
            mean_bym2_rho: if num_bym2 > 0 { rho_sum / (num_bym2 as f64) } else { 0.0 },
            total_memory_bytes: total_bytes,
            valid_sp_pairs,
        };

        Ok(Self {
            schema: schema.clone(),
            config: cfg,
            order,
            nodes,
            ref_to_step,
            parent_steps,
            cont_bin_specs: mat.cont_bin_specs,
            state_cat_pos,
            puma_cat_pos,
            diag,
        })
    }

    pub fn total_compressed_bytes(&self) -> usize {
        self.diag.total_memory_bytes
    }

    pub fn sample_posterior_model(&self, rng: &mut impl Rng) -> Self {
        let new_nodes: Vec<SeqNodeModel> = self
            .nodes
            .iter()
            .map(|n| match n {
                SeqNodeModel::ExactLookup(e) => SeqNodeModel::ExactLookup(e.sample_posterior(rng)),
                SeqNodeModel::HierarchicalCat(h) => {
                    SeqNodeModel::HierarchicalCat(h.sample_posterior(rng))
                }
                SeqNodeModel::NonParamCont(c) => SeqNodeModel::NonParamCont(c.sample_posterior(rng)),
            })
            .collect();
        let mut cloned = self.clone();
        cloned.nodes = new_nodes;
        cloned
    }

    /// Exact forward unconditional sample of one `NativePerson` in sequential topological order.
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        let n_cat = self.schema.cat_attr_indices.len();
        let n_cont = self.schema.cont_attr_indices.len();
        let mut cat_states = vec![0u16; n_cat];
        let mut cont_bins = vec![0u16; n_cont];
        let mut cont_vals_norm = vec![0.0f64; n_cont];
        let mut cont_vals_nat = vec![0.0f64; n_cont];
        let mut cont_hurdle = vec![0u8; n_cont];
        let mut cont_splines = vec![[0.0f64; 4]; n_cont];
        let mut prob_buf = vec![0.0f64; 128];

        for (step, &aref) in self.order.iter().enumerate() {
            match &self.nodes[step] {
                SeqNodeModel::ExactLookup(e) => {
                    if prob_buf.len() < e.num_classes {
                        prob_buf.resize(e.num_classes, 0.0);
                    }
                    e.eval_probs(
                        |r| match r {
                            SeqAttrRef::Cat(cp) => cat_states[cp] as usize,
                            SeqAttrRef::Cont(cp) => cont_bins[cp] as usize,
                        },
                        &mut prob_buf[..e.num_classes],
                    );
                    let s = sample_categorical(&prob_buf[..e.num_classes], rng) as u16;
                    if let SeqAttrRef::Cat(cp) = aref {
                        cat_states[cp] = s;
                    }
                }
                SeqNodeModel::HierarchicalCat(h) => {
                    if prob_buf.len() < h.num_classes {
                        prob_buf.resize(h.num_classes, 0.0);
                    }
                    h.eval_probs(
                        |r, coarse| match r {
                            SeqAttrRef::Cat(cp) => cat_states[cp] as usize,
                            SeqAttrRef::Cont(cp) => {
                                let fb = cont_bins[cp] as usize;
                                if coarse {
                                    self.cont_bin_specs[cp].coarse_of_bin(fb)
                                } else {
                                    fb
                                }
                            }
                        },
                        |cp| cont_splines[cp],
                        &mut prob_buf[..h.num_classes],
                    );
                    let s = sample_categorical(&prob_buf[..h.num_classes], rng) as u16;
                    if let SeqAttrRef::Cat(cp) = aref {
                        cat_states[cp] = s;
                    }
                }
                SeqNodeModel::NonParamCont(c) => {
                    let cp = c.spec.cont_pos;
                    let mut eq_prob = 0.0f64;
                    let mut eq_ref_cp = 0usize;
                    let mut floor_norm_opt: Option<f64> = None;
                    if let Some(ref gate) = c.eq_gate {
                        let ref_cp = gate.ref_cont_pos;
                        let ref_h = cont_hurdle[ref_cp];
                        let ref_y = cont_vals_norm[ref_cp];
                        if ref_h == 1 && ref_y > 0.0 {
                            floor_norm_opt = Some((cont_vals_nat[ref_cp] / c.spec.max_val).min(1.0));
                        }
                        if ref_h != 1 || ref_y < 1.0 - 1e-6 {
                            let mut eq_p = [0.0f64; 2];
                            gate.eq_cond.eval_probs(
                                |r, coarse| match r {
                                    SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                    SeqAttrRef::Cont(c_i) => {
                                        let fb = cont_bins[c_i] as usize;
                                        if coarse {
                                            self.cont_bin_specs[c_i].coarse_of_bin(fb)
                                        } else {
                                            fb
                                        }
                                    }
                                },
                                |c_i| cont_splines[c_i],
                                &mut eq_p,
                            );
                            eq_prob = eq_p[1];
                            eq_ref_cp = ref_cp;
                        }
                    }
                    if eq_prob > 0.0 && rng.gen_range(0.0..1.0) < eq_prob {
                        let ref_h = cont_hurdle[eq_ref_cp];
                        let y_nat = cont_vals_nat[eq_ref_cp];
                        let y_norm = if ref_h == 1 {
                            (y_nat / c.spec.max_val).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let st = if ref_h == 0 {
                            0
                        } else if ref_h == 2 {
                            2
                        } else if y_norm >= 1.0 - 1e-6 {
                            3
                        } else {
                            1
                        };
                        cont_hurdle[cp] = ref_h;
                        cont_vals_norm[cp] = y_norm;
                        cont_vals_nat[cp] = y_norm * c.spec.max_val;
                        cont_bins[cp] = c.spec.bin_of(y_norm, st);
                        cont_splines[cp] = c.spec.spline_of(y_norm, ref_h);
                    } else {
                        let k = c.spec.num_bins;
                        if prob_buf.len() < k {
                            prob_buf.resize(k, 0.0);
                        }
                        c.bin_cond.eval_probs(
                            |r, coarse| match r {
                                SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                SeqAttrRef::Cont(c_i) => {
                                    let fb = cont_bins[c_i] as usize;
                                    if coarse {
                                        self.cont_bin_specs[c_i].coarse_of_bin(fb)
                                    } else {
                                        fb
                                    }
                                }
                            },
                            |c_i| cont_splines[c_i],
                            &mut prob_buf[..k],
                        );
                        let bin = sample_categorical(&prob_buf[..k], rng) as u16;
                        let (y_norm, h_cls) = sample_from_cont_bin(c, bin, floor_norm_opt, rng);
                        cont_bins[cp] = bin;
                        cont_hurdle[cp] = h_cls;
                        cont_vals_norm[cp] = y_norm;
                        cont_vals_nat[cp] = y_norm * c.spec.max_val;
                        cont_splines[cp] = c.spec.spline_of(y_norm, h_cls);
                    }
                }
            }
        }

        NativePerson {
            cat_states,
            cont_values_norm: cont_vals_norm,
            cont_values_native: cont_vals_nat,
            cont_hurdle_class: cont_hurdle,
        }
    }

    pub fn sample_unconditional_batch(&self, n: usize, seed: u64) -> Vec<NativePerson> {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk = (n / (n_threads * 4)).max(128);
        let n_chunks = n.div_ceil(chunk);
        (0..n_chunks)
            .into_par_iter()
            .flat_map_iter(|ci| {
                let start = ci * chunk;
                let count = (n - start).min(chunk);
                let mut rng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_add((ci as u64 + 1) * 0x9E3779B97F4A7C15),
                );
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(self.sample_unconditional(&mut rng));
                }
                out
            })
            .collect()
    }

    fn compute_ancestor_steps(&self, active_refs: &[SeqAttrRef]) -> Vec<usize> {
        let mut needed = vec![false; self.order.len()];
        let mut stack: Vec<usize> = active_refs
            .iter()
            .filter_map(|r| self.ref_to_step.get(r).copied())
            .collect();
        while let Some(step) = stack.pop() {
            if needed[step] {
                continue;
            }
            needed[step] = true;
            for &ps in &self.parent_steps[step] {
                if !needed[ps] {
                    stack.push(ps);
                }
            }
        }
        needed
            .iter()
            .enumerate()
            .filter_map(|(s, &ok)| if ok { Some(s) } else { None })
            .collect()
    }

    pub fn evaluate_query_sis(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        n_particles: usize,
        seed: u64,
    ) -> f64 {
        let compiled = self.schema.compile_query(predicates, target_idx);
        if compiled.is_impossible {
            return 0.0;
        }
        self.evaluate_compiled_sis(&compiled, n_particles, seed)
    }

    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        self.evaluate_query_sis(predicates, target_idx, 2_048, 202612)
    }

    fn evaluate_compiled_sis(
        &self,
        compiled: &CompiledQueryCondition,
        n_particles: usize,
        seed: u64,
    ) -> f64 {
        let mut cat_allowed: HashMap<usize, Vec<u16>> = HashMap::new();
        let mut cont_doms: HashMap<usize, TargetColDomain> = HashMap::new();
        let mut active_refs = Vec::new();

        for cc in &compiled.cat_constraints {
            cat_allowed.insert(cc.cat_pos, cc.allowed_states.clone());
            active_refs.push(SeqAttrRef::Cat(cc.cat_pos));
        }
        for kc in &compiled.cont_constraints {
            cont_doms.insert(kc.cont_pos, kc.domain.clone());
            active_refs.push(SeqAttrRef::Cont(kc.cont_pos));
        }
        if let Some(tcp) = compiled.target_cont_pos {
            active_refs.push(SeqAttrRef::Cont(tcp));
        }
        if active_refs.is_empty() {
            return 1.0;
        }

        // Exact Bayes Rao-Blackwellization over STATE when PUMA is constrained without STATE
        let mut exact_state_posterior: Option<(usize, Vec<f64>, f64)> = None;
        if let (Some(st_pos), Some(pu_pos)) = (self.state_cat_pos, self.puma_cat_pos) {
            if let Some(pu_allow) = cat_allowed.get(&pu_pos) {
                if !cat_allowed.contains_key(&st_pos) {
                    if let (Some(&st_step), Some(&pu_step)) = (
                        self.ref_to_step.get(&SeqAttrRef::Cat(st_pos)),
                        self.ref_to_step.get(&SeqAttrRef::Cat(pu_pos)),
                    ) {
                        if let (
                            SeqNodeModel::ExactLookup(st_e),
                            SeqNodeModel::ExactLookup(pu_e),
                        ) = (&self.nodes[st_step], &self.nodes[pu_step])
                        {
                            let n_st = st_e.num_classes;
                            let n_pu = pu_e.num_classes;
                            let mut joint_st = vec![0.0f64; n_st];
                            let mut tot = 0.0f64;
                            for si in 0..n_st {
                                let ps = st_e.probs[si] as f64;
                                let mut pp = 0.0f64;
                                for &pv in pu_allow {
                                    pp += pu_e.probs[si * n_pu + (pv as usize)] as f64;
                                }
                                joint_st[si] = ps * pp;
                                tot += joint_st[si];
                            }
                            if tot <= 1e-15 {
                                return 0.0;
                            }
                            for v in &mut joint_st {
                                *v /= tot;
                            }
                            exact_state_posterior = Some((st_pos, joint_st, tot));
                        }
                    }
                }
            }
        }

        let anc_steps = self.compute_ancestor_steps(&active_refs);
        if anc_steps.is_empty() {
            return 1.0;
        }
        let n_cat = self.schema.cat_attr_indices.len();
        let n_cont = self.schema.cont_attr_indices.len();

        let mut cont_allowed_bins: HashMap<usize, Vec<u16>> = HashMap::new();
        for (&cp, dom) in &cont_doms {
            cont_allowed_bins.insert(cp, self.cont_bin_specs[cp].allowed_bins_for_domain(dom));
        }

        let target_cp = compiled.target_cont_pos;
        let chunks = rayon::current_num_threads().max(1).min(8);
        let per_chunk = n_particles.div_ceil(chunks);

        let sum_val: f64 = (0..chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * per_chunk;
                let cnt = n_particles.saturating_sub(start).min(per_chunk);
                if cnt == 0 {
                    return 0.0;
                }
                let mut rng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_add((ci as u64 + 1) * 0x517CC1B727220A95),
                );
                let mut cat_states = vec![0u16; n_cat];
                let mut cont_bins = vec![0u16; n_cont];
                let mut cont_vals_norm = vec![0.0f64; n_cont];
                let mut cont_vals_nat = vec![0.0f64; n_cont];
                let mut cont_hurdle = vec![0u8; n_cont];
                let mut cont_splines = vec![[0.0f64; 4]; n_cont];
                let mut prob_buf = vec![0.0f64; 128];
                let mut local_sum = 0.0f64;

                for _ in 0..cnt {
                    let mut w = 1.0f64;
                    let mut dead = false;
                    let mut rb_puma_already_weighted = false;

                    for &step in &anc_steps {
                        let aref = self.order[step];
                        match &self.nodes[step] {
                            SeqNodeModel::ExactLookup(e) => {
                                let cp = match aref {
                                    SeqAttrRef::Cat(cp) => cp,
                                    _ => unreachable!(),
                                };
                                if let Some((st_p, ref st_post, tot_sp)) = exact_state_posterior {
                                    if cp == st_p {
                                        cat_states[cp] = sample_categorical(st_post, &mut rng) as u16;
                                        w *= tot_sp;
                                        rb_puma_already_weighted = true;
                                        continue;
                                    }
                                }
                                if prob_buf.len() < e.num_classes {
                                    prob_buf.resize(e.num_classes, 0.0);
                                }
                                e.eval_probs(
                                    |r| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => cont_bins[c_i] as usize,
                                    },
                                    &mut prob_buf[..e.num_classes],
                                );
                                if let Some(allow) = cat_allowed.get(&cp) {
                                    let mass: f64 = allow.iter().map(|&a| prob_buf[a as usize]).sum();
                                    if mass <= 1e-18 {
                                        dead = true;
                                        break;
                                    }
                                    if !(rb_puma_already_weighted && Some(cp) == self.puma_cat_pos) {
                                        w *= mass;
                                    }
                                    let mut u = rng.gen_range(0.0..mass);
                                    let mut pick = allow[allow.len() - 1];
                                    for &a in allow {
                                        u -= prob_buf[a as usize];
                                        if u <= 0.0 {
                                            pick = a;
                                            break;
                                        }
                                    }
                                    cat_states[cp] = pick;
                                } else {
                                    cat_states[cp] =
                                        sample_categorical(&prob_buf[..e.num_classes], &mut rng)
                                            as u16;
                                }
                            }
                            SeqNodeModel::HierarchicalCat(h) => {
                                let cp = match aref {
                                    SeqAttrRef::Cat(cp) => cp,
                                    _ => unreachable!(),
                                };
                                if prob_buf.len() < h.num_classes {
                                    prob_buf.resize(h.num_classes, 0.0);
                                }
                                h.eval_probs(
                                    |r, coarse| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => {
                                            let fb = cont_bins[c_i] as usize;
                                            if coarse {
                                                self.cont_bin_specs[c_i].coarse_of_bin(fb)
                                            } else {
                                                fb
                                            }
                                        }
                                    },
                                    |c_i| cont_splines[c_i],
                                    &mut prob_buf[..h.num_classes],
                                );
                                if let Some(allow) = cat_allowed.get(&cp) {
                                    let mass: f64 = allow.iter().map(|&a| prob_buf[a as usize]).sum();
                                    if mass <= 1e-18 {
                                        dead = true;
                                        break;
                                    }
                                    w *= mass;
                                    let mut u = rng.gen_range(0.0..mass);
                                    let mut pick = allow[allow.len() - 1];
                                    for &a in allow {
                                        u -= prob_buf[a as usize];
                                        if u <= 0.0 {
                                            pick = a;
                                            break;
                                        }
                                    }
                                    cat_states[cp] = pick;
                                } else {
                                    cat_states[cp] =
                                        sample_categorical(&prob_buf[..h.num_classes], &mut rng)
                                            as u16;
                                }
                            }
                            SeqNodeModel::NonParamCont(c) => {
                                let cp = c.spec.cont_pos;
                                let k = c.spec.num_bins;
                                if prob_buf.len() < k {
                                    prob_buf.resize(k, 0.0);
                                }
                                let mut p_eq = 0.0f64;
                                let mut eq_y_norm = 0.0f64;
                                let mut eq_h_cls = 0u8;
                                let mut eq_bin = 0u16;
                                let mut floor_norm_opt: Option<f64> = None;
                                if let Some(ref gate) = c.eq_gate {
                                    let ref_cp = gate.ref_cont_pos;
                                    let rh = cont_hurdle[ref_cp];
                                    let ry = cont_vals_norm[ref_cp];
                                    if rh == 1 && ry > 0.0 {
                                        floor_norm_opt =
                                            Some((cont_vals_nat[ref_cp] / c.spec.max_val).min(1.0));
                                    }
                                    if rh != 1 || ry < 1.0 - 1e-6 {
                                        let mut eq_p = [0.0f64; 2];
                                        gate.eq_cond.eval_probs(
                                            |r, coarse| match r {
                                                SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                                SeqAttrRef::Cont(c_i) => {
                                                    let fb = cont_bins[c_i] as usize;
                                                    if coarse {
                                                        self.cont_bin_specs[c_i].coarse_of_bin(fb)
                                                    } else {
                                                        fb
                                                    }
                                                }
                                            },
                                            |c_i| cont_splines[c_i],
                                            &mut eq_p,
                                        );
                                        p_eq = eq_p[1];
                                        eq_h_cls = rh;
                                        eq_y_norm = if rh == 1 {
                                            (cont_vals_nat[ref_cp] / c.spec.max_val).clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        let st = if rh == 0 {
                                            0
                                        } else if rh == 2 {
                                            2
                                        } else if eq_y_norm >= 1.0 - 1e-6 {
                                            3
                                        } else {
                                            1
                                        };
                                        eq_bin = c.spec.bin_of(eq_y_norm, st);
                                    }
                                }
                                c.bin_cond.eval_probs(
                                    |r, coarse| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => {
                                            let fb = cont_bins[c_i] as usize;
                                            if coarse {
                                                self.cont_bin_specs[c_i].coarse_of_bin(fb)
                                            } else {
                                                fb
                                            }
                                        }
                                    },
                                    |c_i| cont_splines[c_i],
                                    &mut prob_buf[..k],
                                );

                                if let Some(dom) = cont_doms.get(&cp) {
                                    let allow_bins = &cont_allowed_bins[&cp];
                                    let mass_eq =
                                        if p_eq > 0.0 && dom.contains(eq_y_norm, eq_h_cls) {
                                            p_eq
                                        } else {
                                            0.0
                                        };
                                    let mass_bins: f64 =
                                        allow_bins.iter().map(|&b| prob_buf[b as usize]).sum();
                                    let mass = mass_eq + (1.0 - p_eq) * mass_bins;
                                    if mass <= 1e-18 {
                                        dead = true;
                                        break;
                                    }
                                    w *= mass;
                                    let u = rng.gen_range(0.0..mass);
                                    if u < mass_eq {
                                        cont_bins[cp] = eq_bin;
                                        cont_hurdle[cp] = eq_h_cls;
                                        cont_vals_norm[cp] = eq_y_norm;
                                        cont_vals_nat[cp] = eq_y_norm * c.spec.max_val;
                                        cont_splines[cp] = c.spec.spline_of(eq_y_norm, eq_h_cls);
                                    } else {
                                        let mut ub = (u - mass_eq) / (1.0 - p_eq).max(1e-18);
                                        let mut pick = allow_bins[allow_bins.len() - 1];
                                        for &b in allow_bins {
                                            ub -= prob_buf[b as usize];
                                            if ub <= 0.0 {
                                                pick = b;
                                                break;
                                            }
                                        }
                                        let (yn, hc) =
                                            sample_from_cont_bin_in_domain(c, pick, dom, &mut rng);
                                        cont_bins[cp] = pick;
                                        cont_hurdle[cp] = hc;
                                        cont_vals_norm[cp] = yn;
                                        cont_vals_nat[cp] = yn * c.spec.max_val;
                                        cont_splines[cp] = c.spec.spline_of(yn, hc);
                                    }
                                } else if p_eq > 0.0 && rng.gen_range(0.0..1.0) < p_eq {
                                    cont_bins[cp] = eq_bin;
                                    cont_hurdle[cp] = eq_h_cls;
                                    cont_vals_norm[cp] = eq_y_norm;
                                    cont_vals_nat[cp] = eq_y_norm * c.spec.max_val;
                                    cont_splines[cp] = c.spec.spline_of(eq_y_norm, eq_h_cls);
                                } else {
                                    let bin = sample_categorical(&prob_buf[..k], &mut rng) as u16;
                                    let (yn, hc) =
                                        sample_from_cont_bin(c, bin, floor_norm_opt, &mut rng);
                                    cont_bins[cp] = bin;
                                    cont_hurdle[cp] = hc;
                                    cont_vals_norm[cp] = yn;
                                    cont_vals_nat[cp] = yn * c.spec.max_val;
                                    cont_splines[cp] = c.spec.spline_of(yn, hc);
                                }
                            }
                        }
                    }

                    if !dead {
                        if let Some(tcp) = target_cp {
                            let y_val = if cont_hurdle[tcp] == 1 {
                                cont_vals_norm[tcp]
                            } else {
                                0.0
                            };
                            local_sum += w * y_val;
                        } else {
                            local_sum += w;
                        }
                    }
                }
                local_sum
            })
            .sum();

        sum_val / (n_particles.max(1) as f64)
    }

    pub fn evaluate_group_by_sis(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
        n_particles_per_group: usize,
        seed: u64,
    ) -> (f64, Vec<f64>) {
        let attr = &self.schema.attributes[self.schema.cat_attr_indices[group_cat_pos]];
        let k = attr.num_classes;
        let groups: Vec<f64> = (0..k)
            .into_par_iter()
            .map(|cls| {
                let mut preds = predicates.to_vec();
                if attr.kind == "categorical" && cls < attr.col_ids.len() {
                    preds.push((attr.col_ids[cls], false));
                } else {
                    return 0.0;
                }
                self.evaluate_query_sis(
                    &preds,
                    target_idx,
                    n_particles_per_group,
                    seed.wrapping_add((cls as u64 + 1) * 1009),
                )
            })
            .collect();
        let tot: f64 = groups.iter().sum();
        (tot, groups)
    }

    pub fn sample_conditional(
        &self,
        predicates: &[(usize, bool)],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<NativePerson> {
        let compiled = self.schema.compile_query(predicates, None);
        if compiled.is_impossible || n_samples == 0 {
            return Vec::new();
        }
        let mut cat_allowed: HashMap<usize, Vec<u16>> = HashMap::new();
        let mut cont_doms: HashMap<usize, TargetColDomain> = HashMap::new();
        let mut cont_allowed_bins: HashMap<usize, Vec<u16>> = HashMap::new();
        for cc in &compiled.cat_constraints {
            cat_allowed.insert(cc.cat_pos, cc.allowed_states.clone());
        }
        for kc in &compiled.cont_constraints {
            cont_allowed_bins.insert(
                kc.cont_pos,
                self.cont_bin_specs[kc.cont_pos].allowed_bins_for_domain(&kc.domain),
            );
            cont_doms.insert(kc.cont_pos, kc.domain.clone());
        }

        let pool_n = (n_samples * 4).max(2048);
        let seed: u64 = rng.r#gen();
        let n_cat = self.schema.cat_attr_indices.len();
        let n_cont = self.schema.cont_attr_indices.len();

        let chunks = rayon::current_num_threads().max(1).min(8);
        let per_chunk = pool_n.div_ceil(chunks);

        let particles: Vec<(NativePerson, f64)> = (0..chunks)
            .into_par_iter()
            .flat_map_iter(|ci| {
                let start = ci * per_chunk;
                let cnt = pool_n.saturating_sub(start).min(per_chunk);
                let mut lrng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_add((ci as u64 + 1) * 0x9E3779B97F4A7C15),
                );
                let mut prob_buf = vec![0.0f64; 128];
                let mut out = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    let mut cat_states = vec![0u16; n_cat];
                    let mut cont_bins = vec![0u16; n_cont];
                    let mut cont_vals_norm = vec![0.0f64; n_cont];
                    let mut cont_vals_nat = vec![0.0f64; n_cont];
                    let mut cont_hurdle = vec![0u8; n_cont];
                    let mut cont_splines = vec![[0.0f64; 4]; n_cont];
                    let mut w = 1.0f64;
                    let mut dead = false;

                    for (step, &aref) in self.order.iter().enumerate() {
                        match &self.nodes[step] {
                            SeqNodeModel::ExactLookup(e) => {
                                let cp = match aref { SeqAttrRef::Cat(cp) => cp, _ => unreachable!() };
                                if prob_buf.len() < e.num_classes { prob_buf.resize(e.num_classes, 0.0); }
                                e.eval_probs(
                                    |r| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => cont_bins[c_i] as usize,
                                    },
                                    &mut prob_buf[..e.num_classes],
                                );
                                if let Some(allow) = cat_allowed.get(&cp) {
                                    let mass: f64 = allow.iter().map(|&a| prob_buf[a as usize]).sum();
                                    if mass <= 1e-18 { dead = true; break; }
                                    w *= mass;
                                    let mut u = lrng.gen_range(0.0..mass);
                                    let mut pick = allow[allow.len() - 1];
                                    for &a in allow {
                                        u -= prob_buf[a as usize];
                                        if u <= 0.0 { pick = a; break; }
                                    }
                                    cat_states[cp] = pick;
                                } else {
                                    cat_states[cp] = sample_categorical(&prob_buf[..e.num_classes], &mut lrng) as u16;
                                }
                            }
                            SeqNodeModel::HierarchicalCat(h) => {
                                let cp = match aref { SeqAttrRef::Cat(cp) => cp, _ => unreachable!() };
                                if prob_buf.len() < h.num_classes { prob_buf.resize(h.num_classes, 0.0); }
                                h.eval_probs(
                                    |r, coarse| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => {
                                            let fb = cont_bins[c_i] as usize;
                                            if coarse { self.cont_bin_specs[c_i].coarse_of_bin(fb) } else { fb }
                                        }
                                    },
                                    |c_i| cont_splines[c_i],
                                    &mut prob_buf[..h.num_classes],
                                );
                                if let Some(allow) = cat_allowed.get(&cp) {
                                    let mass: f64 = allow.iter().map(|&a| prob_buf[a as usize]).sum();
                                    if mass <= 1e-18 { dead = true; break; }
                                    w *= mass;
                                    let mut u = lrng.gen_range(0.0..mass);
                                    let mut pick = allow[allow.len() - 1];
                                    for &a in allow {
                                        u -= prob_buf[a as usize];
                                        if u <= 0.0 { pick = a; break; }
                                    }
                                    cat_states[cp] = pick;
                                } else {
                                    cat_states[cp] = sample_categorical(&prob_buf[..h.num_classes], &mut lrng) as u16;
                                }
                            }
                            SeqNodeModel::NonParamCont(c) => {
                                let cp = c.spec.cont_pos;
                                let k = c.spec.num_bins;
                                if prob_buf.len() < k { prob_buf.resize(k, 0.0); }
                                let mut p_eq = 0.0f64;
                                let mut eq_y_norm = 0.0f64;
                                let mut eq_h_cls = 0u8;
                                let mut eq_bin = 0u16;
                                let mut floor_norm_opt: Option<f64> = None;
                                if let Some(ref gate) = c.eq_gate {
                                    let ref_cp = gate.ref_cont_pos;
                                    let rh = cont_hurdle[ref_cp];
                                    let ry = cont_vals_norm[ref_cp];
                                    if rh == 1 && ry > 0.0 {
                                        floor_norm_opt = Some((cont_vals_nat[ref_cp] / c.spec.max_val).min(1.0));
                                    }
                                    if rh != 1 || ry < 1.0 - 1e-6 {
                                        let mut eq_p = [0.0f64; 2];
                                        gate.eq_cond.eval_probs(
                                            |r, coarse| match r {
                                                SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                                SeqAttrRef::Cont(c_i) => {
                                                    let fb = cont_bins[c_i] as usize;
                                                    if coarse { self.cont_bin_specs[c_i].coarse_of_bin(fb) } else { fb }
                                                }
                                            },
                                            |c_i| cont_splines[c_i],
                                            &mut eq_p,
                                        );
                                        p_eq = eq_p[1];
                                        eq_h_cls = rh;
                                        eq_y_norm = if rh == 1 { (cont_vals_nat[ref_cp] / c.spec.max_val).clamp(0.0, 1.0) } else { 0.0 };
                                        let st = if rh == 0 { 0 } else if rh == 2 { 2 } else if eq_y_norm >= 1.0 - 1e-6 { 3 } else { 1 };
                                        eq_bin = c.spec.bin_of(eq_y_norm, st);
                                    }
                                }
                                c.bin_cond.eval_probs(
                                    |r, coarse| match r {
                                        SeqAttrRef::Cat(c_i) => cat_states[c_i] as usize,
                                        SeqAttrRef::Cont(c_i) => {
                                            let fb = cont_bins[c_i] as usize;
                                            if coarse { self.cont_bin_specs[c_i].coarse_of_bin(fb) } else { fb }
                                        }
                                    },
                                    |c_i| cont_splines[c_i],
                                    &mut prob_buf[..k],
                                );
                                if let Some(dom) = cont_doms.get(&cp) {
                                    let allow_bins = &cont_allowed_bins[&cp];
                                    let mass_eq = if p_eq > 0.0 && dom.contains(eq_y_norm, eq_h_cls) { p_eq } else { 0.0 };
                                    let mass_bins: f64 = allow_bins.iter().map(|&b| prob_buf[b as usize]).sum();
                                    let mass = mass_eq + (1.0 - p_eq) * mass_bins;
                                    if mass <= 1e-18 { dead = true; break; }
                                    w *= mass;
                                    let u = lrng.gen_range(0.0..mass);
                                    if u < mass_eq {
                                        cont_bins[cp] = eq_bin;
                                        cont_hurdle[cp] = eq_h_cls;
                                        cont_vals_norm[cp] = eq_y_norm;
                                        cont_vals_nat[cp] = eq_y_norm * c.spec.max_val;
                                        cont_splines[cp] = c.spec.spline_of(eq_y_norm, eq_h_cls);
                                    } else {
                                        let mut ub = (u - mass_eq) / (1.0 - p_eq).max(1e-18);
                                        let mut pick = allow_bins[allow_bins.len() - 1];
                                        for &b in allow_bins {
                                            ub -= prob_buf[b as usize];
                                            if ub <= 0.0 { pick = b; break; }
                                        }
                                        let (yn, hc) = sample_from_cont_bin_in_domain(c, pick, dom, &mut lrng);
                                        cont_bins[cp] = pick;
                                        cont_hurdle[cp] = hc;
                                        cont_vals_norm[cp] = yn;
                                        cont_vals_nat[cp] = yn * c.spec.max_val;
                                        cont_splines[cp] = c.spec.spline_of(yn, hc);
                                    }
                                } else if p_eq > 0.0 && lrng.gen_range(0.0..1.0) < p_eq {
                                    cont_bins[cp] = eq_bin;
                                    cont_hurdle[cp] = eq_h_cls;
                                    cont_vals_norm[cp] = eq_y_norm;
                                    cont_vals_nat[cp] = eq_y_norm * c.spec.max_val;
                                    cont_splines[cp] = c.spec.spline_of(eq_y_norm, eq_h_cls);
                                } else {
                                    let bin = sample_categorical(&prob_buf[..k], &mut lrng) as u16;
                                    let (yn, hc) = sample_from_cont_bin(c, bin, floor_norm_opt, &mut lrng);
                                    cont_bins[cp] = bin;
                                    cont_hurdle[cp] = hc;
                                    cont_vals_norm[cp] = yn;
                                    cont_vals_nat[cp] = yn * c.spec.max_val;
                                    cont_splines[cp] = c.spec.spline_of(yn, hc);
                                }
                            }
                        }
                    }
                    if !dead && w > 0.0 {
                        out.push((
                            NativePerson {
                                cat_states,
                                cont_values_norm: cont_vals_norm,
                                cont_values_native: cont_vals_nat,
                                cont_hurdle_class: cont_hurdle,
                            },
                            w,
                        ));
                    }
                }
                out
            })
            .collect();

        if particles.is_empty() {
            return (0..n_samples).map(|_| self.sample_unconditional(rng)).collect();
        }
        let tot_w: f64 = particles.iter().map(|x| x.1).sum();
        if tot_w <= 0.0 {
            return (0..n_samples).map(|_| self.sample_unconditional(rng)).collect();
        }

        let step = tot_w / (n_samples as f64);
        let mut u = rng.gen_range(0.0..step);
        let mut cum = particles[0].1;
        let mut idx = 0usize;
        let mut resampled = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            while cum < u && idx + 1 < particles.len() {
                idx += 1;
                cum += particles[idx].1;
            }
            resampled.push(particles[idx].0.clone());
            u += step;
        }
        resampled
    }
}

#[inline]
fn sample_from_cont_bin(
    c: &NonParamContCond,
    bin: u16,
    min_norm_opt: Option<f64>,
    rng: &mut impl Rng,
) -> (f64, u8) {
    if bin == c.spec.zero_bin {
        return (0.0, 0);
    }
    if Some(bin) == c.spec.neg_bin {
        return (0.0, 2);
    }
    if bin == c.spec.cap_bin {
        return (1.0, 1);
    }
    let bi = (bin - c.spec.first_int_bin) as usize;
    if let Some(res) = c.int_atoms.get(bi) {
        let y = res.sample_value(min_norm_opt, rng).clamp(1e-6, 1.0 - 1e-7);
        return (y, 1);
    }
    (0.5, 1)
}

#[inline]
fn sample_from_cont_bin_in_domain(
    c: &NonParamContCond,
    bin: u16,
    dom: &TargetColDomain,
    rng: &mut impl Rng,
) -> (f64, u8) {
    if bin == c.spec.zero_bin {
        return (0.0, 0);
    }
    if Some(bin) == c.spec.neg_bin {
        return (0.0, 2);
    }
    if bin == c.spec.cap_bin {
        return (1.0, 1);
    }
    let bi = (bin - c.spec.first_int_bin) as usize;
    if let Some(res) = c.int_atoms.get(bi) {
        let mut sum = 0.0f64;
        for (i, &v) in res.atom_vals.iter().enumerate() {
            if dom.contains(v as f64, 1) {
                sum += res.atom_probs[i] as f64;
            }
        }
        if sum > 1e-12 {
            let mut u = rng.gen_range(0.0..sum);
            for (i, &v) in res.atom_vals.iter().enumerate() {
                if dom.contains(v as f64, 1) {
                    u -= res.atom_probs[i] as f64;
                    if u <= 0.0 {
                        return ((v as f64).clamp(1e-6, 1.0 - 1e-7), 1);
                    }
                }
            }
        }
        for &(lo, hi) in &dom.intervals {
            let l = lo.max(res.bin_lo);
            let h = hi.min(res.bin_hi).min(1.0);
            if h > l {
                return (0.5 * (l + h), 1);
            }
        }
        return (res.sample_value(None, rng).clamp(1e-6, 1.0 - 1e-7), 1);
    }
    (0.5, 1)
}

fn build_stratified_lbfgs_sample(
    mat: &NativeRowMatrix,
    state_cat_pos: Option<usize>,
    schema: &NativeSchema,
    target_rows: usize,
    rng: &mut impl Rng,
) -> (Vec<usize>, Vec<f64>) {
    let n = mat.num_rows;
    if n <= target_rows {
        return ((0..n).collect(), vec![1.0; n]);
    }
    if let Some(st_pos) = state_cat_pos {
        let n_st = schema.attributes[schema.cat_attr_indices[st_pos]].num_classes;
        let st_col = &mat.cat_cols[st_pos];
        let mut by_st: Vec<Vec<usize>> = vec![Vec::new(); n_st];
        for r in 0..n {
            by_st[st_col[r] as usize].push(r);
        }
        let min_floor = (target_rows / (n_st * 2)).max(1_500);
        let mut rows = Vec::with_capacity(target_rows + n_st * 64);
        let mut weights = Vec::with_capacity(target_rows + n_st * 64);

        let mut taken = vec![0usize; n_st];
        let mut used = 0usize;
        for si in 0..n_st {
            let take = by_st[si].len().min(min_floor);
            taken[si] = take;
            used += take;
        }
        let rem_budget = target_rows.saturating_sub(used);
        let rem_pop: usize = (0..n_st)
            .map(|si| by_st[si].len().saturating_sub(taken[si]))
            .sum();
        if rem_budget > 0 && rem_pop > 0 {
            for si in 0..n_st {
                let extra_avail = by_st[si].len().saturating_sub(taken[si]);
                let extra = ((extra_avail as f64) * (rem_budget as f64) / (rem_pop as f64)).round()
                    as usize;
                taken[si] = (taken[si] + extra).min(by_st[si].len());
            }
        }
        for si in 0..n_st {
            let total_s = by_st[si].len();
            let k = taken[si];
            if total_s == 0 || k == 0 {
                continue;
            }
            let w = (total_s as f64) / (k as f64);
            if k >= total_s {
                for &r in &by_st[si] {
                    rows.push(r);
                    weights.push(1.0);
                }
            } else {
                let step = (total_s as f64) / (k as f64);
                let mut pos = rng.gen_range(0.0..step);
                for _ in 0..k {
                    let idx = (pos.floor() as usize).min(total_s - 1);
                    rows.push(by_st[si][idx]);
                    weights.push(w);
                    pos += step;
                }
            }
        }
        let mut pairs: Vec<(usize, f64)> = rows.into_iter().zip(weights).collect();
        pairs.sort_by_key(|&(r, _)| r);
        let (r_out, w_out): (Vec<usize>, Vec<f64>) = pairs.into_iter().unzip();
        return (r_out, w_out);
    }

    let step = (n as f64) / (target_rows as f64);
    let mut pos = rng.gen_range(0.0..step);
    let mut rows = Vec::with_capacity(target_rows);
    let mut used = BTreeSet::new();
    for _ in 0..target_rows {
        let r = (pos.floor() as usize).min(n - 1);
        if used.insert(r) {
            rows.push(r);
        }
        pos += step;
    }
    let w = (n as f64) / (rows.len().max(1) as f64);
    let weights = vec![w; rows.len()];
    (rows, weights)
}

#[derive(Debug, Clone)]
pub struct SynthSampleBank {
    pub num_rows: usize,
    pub num_cols: usize,
    pub words_per_row: usize,
    pub words: Vec<u64>,
    pub targets: Vec<Vec<f32>>,
}

impl SynthSampleBank {
    pub fn from_persons(schema: &NativeSchema, persons: &[NativePerson]) -> Self {
        let n = persons.len();
        let c = schema.num_cols;
        let wpr = c.div_ceil(64);
        let mut words = vec![0u64; n * wpr];
        let mut targets = vec![vec![0.0f32; n]; schema.num_targets];
        let cpos: Vec<Option<usize>> = schema.target_to_cont_pos.clone();

        for (r, p) in persons.iter().enumerate() {
            let bw = p.to_bit_words(schema);
            words[r * wpr..(r + 1) * wpr].copy_from_slice(&bw);
            for (t, cp_opt) in cpos.iter().enumerate() {
                if let Some(cp) = *cp_opt {
                    let v = if p.cont_hurdle_class[cp] == 1 {
                        p.cont_values_norm[cp] as f32
                    } else {
                        0.0
                    };
                    targets[t][r] = v;
                }
            }
        }
        Self {
            num_rows: n,
            num_cols: c,
            words_per_row: wpr,
            words,
            targets,
        }
    }

    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let n = self.num_rows;
        if n == 0 {
            return 0.0;
        }
        let wpr = self.words_per_row;
        let mut acc = 0.0f64;
        if let Some(t) = target_idx {
            let tv = &self.targets[t];
            for r in 0..n {
                let row = &self.words[r * wpr..(r + 1) * wpr];
                let mut ok = true;
                for &(cid, neg) in predicates {
                    let b = ((row[cid >> 6] >> (cid & 63)) & 1) != 0;
                    if b == neg {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    acc += tv[r] as f64;
                }
            }
        } else {
            let mut hits = 0usize;
            for r in 0..n {
                let row = &self.words[r * wpr..(r + 1) * wpr];
                let mut ok = true;
                for &(cid, neg) in predicates {
                    let b = ((row[cid >> 6] >> (cid & 63)) & 1) != 0;
                    if b == neg {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    hits += 1;
                }
            }
            acc = hits as f64;
        }
        acc / (n as f64)
    }

    pub fn memory_bytes(&self) -> usize {
        self.words.len() * 8 + self.targets.iter().map(|t| t.len() * 4).sum::<usize>()
    }
}

#[cfg(test)]
mod internal_tests {
    use super::*;

    #[test]
    fn finite_diff_grad_check_isometric_bym2_masks_and_state_inter() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let k_out = 4usize;
        let n_states = 5usize;
        let graph = Bym2Graph::from_edges(n_states, &[(0, 1), (1, 2), (2, 3)]);
        let p_bym2 = graph.bym2_precision(0.65);

        let main_parents = vec![(SeqAttrRef::Cat(1), 3usize), (SeqAttrRef::Cat(2), 4usize)];
        let inter_specs = vec![
            InterSpec { slot_a: Some(0), slot_b: 1, coarse_a: false, coarse_b: false, k_a: 3, k_b: 4, lambda: 1.5 },
            InterSpec { slot_a: None, slot_b: 0, coarse_a: false, coarse_b: false, k_a: n_states, k_b: 3, lambda: 3.0 },
        ];
        let cont_parents = vec![0usize];
        let layout = ParamLayout::new(
            k_out,
            Some(0),
            n_states,
            main_parents,
            inter_specs,
            cont_parents,
        );

        let n_rows = 40usize;
        let rows: Vec<usize> = (0..n_rows).collect();
        let weights: Vec<f64> = (0..n_rows).map(|i| 0.5 + (i % 4) as f64 * 0.3).collect();
        let st_col: Vec<u16> = (0..n_rows).map(|_| rng.gen_range(0..n_states) as u16).collect();
        let p0_col: Vec<u16> = (0..n_rows).map(|_| rng.gen_range(0..3) as u16).collect();
        let p1_col: Vec<u16> = (0..n_rows).map(|_| rng.gen_range(0..4) as u16).collect();
        // Structural mask: when p0 == 0, class 3 is structurally forbidden
        let mask_rule = StructuralMaskRule {
            parent: SeqAttrRef::Cat(1),
            k_parent: 3,
            allowed: vec![
                true, true, true, false,
                true, true, true, true,
                true, true, true, true,
            ],
        };
        let target_y: Vec<u16> = (0..n_rows)
            .map(|r| {
                let lim = if p0_col[r] == 0 { 3 } else { k_out };
                rng.gen_range(0..lim) as u16
            })
            .collect();
        let cont_sp: Vec<[f32; 4]> = (0..n_rows)
            .map(|_| {
                [
                    rng.gen_range(0.0..1.0),
                    rng.gen_range(0.0..1.0),
                    rng.gen_range(-1.5..1.5),
                    rng.gen_range(-1.0..2.0),
                ]
            })
            .collect();

        let theta: Vec<f64> = (0..layout.total_dim)
            .map(|_| rng.gen_range(-0.4..0.4))
            .collect();
        let mut grad = vec![0.0f64; layout.total_dim];
        let mask_slots = [(0usize, &mask_rule)];
        let inter_a: [&[u16]; 2] = [&p0_col, &st_col];
        let inter_b: [&[u16]; 2] = [&p1_col, &p0_col];

        let _f0 = eval_multinomial_nll_grad(
            &layout,
            &theta,
            &rows,
            &weights,
            &target_y,
            Some(&st_col),
            &[&p0_col, &p1_col],
            &inter_a,
            &inter_b,
            &[&cont_sp],
            &mask_slots,
            Some(&p_bym2),
            0.3,
            0.2,
            40.0,
            &mut grad,
        );

        let eps = 1e-6;
        let mut max_err = 0.0f64;
        let mut tmp_g = vec![0.0f64; layout.total_dim];
        for i in 0..layout.total_dim {
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[i] += eps;
            tm[i] -= eps;
            let fp = eval_multinomial_nll_grad(
                &layout, &tp, &rows, &weights, &target_y, Some(&st_col),
                &[&p0_col, &p1_col], &inter_a, &inter_b, &[&cont_sp], &mask_slots,
                Some(&p_bym2), 0.3, 0.2, 40.0, &mut tmp_g,
            );
            let fm = eval_multinomial_nll_grad(
                &layout, &tm, &rows, &weights, &target_y, Some(&st_col),
                &[&p0_col, &p1_col], &inter_a, &inter_b, &[&cont_sp], &mask_slots,
                Some(&p_bym2), 0.3, 0.2, 40.0, &mut tmp_g,
            );
            let fd = (fp - fm) / (2.0 * eps);
            max_err = max_err.max((grad[i] - fd).abs());
        }
        assert!(
            max_err < 1e-6,
            "analytic gradient must match central finite differences (max_err={max_err:.3e})"
        );
    }

    #[test]
    fn exact_helmert_softmax_fisher_matches_explicit_matrix() {
        let p = [0.15, 0.45, 0.10, 0.30];
        let k = p.len();
        let h = k - 1;
        let mut fast = vec![0.0f64; h];
        helmert_softmax_fisher_diag_1d(&p, &mut fast);
        // Compute exact H_K^T (diag(p) - p p^T) H_K diagonal explicitly
        for u in 0..h {
            let mut eu = vec![0.0f64; h];
            eu[u] = 1.0;
            let mut hu = vec![0.0f64; k];
            zero_sum_constrain_1d(&eu, &mut hu);
            let mut q = 0.0f64;
            let mut dot_p = 0.0f64;
            for i in 0..k {
                q += hu[i] * hu[i] * p[i];
                dot_p += hu[i] * p[i];
            }
            let exact = q - dot_p * dot_p;
            assert!((fast[u] - exact).abs() < 1e-13, "u={u}: fast={} exact={}", fast[u], exact);
        }
        // Binary exact check: must equal 2 * p * (1 - p)!
        let pb = [0.27, 0.73];
        let mut fb = [0.0f64; 1];
        helmert_softmax_fisher_diag_1d(&pb, &mut fb);
        assert!((fb[0] - 2.0 * 0.27 * 0.73).abs() < 1e-14);
    }
}
