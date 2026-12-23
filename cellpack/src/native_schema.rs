use std::collections::{BTreeMap, HashMap};

use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::dataset::BitTable;
use crate::gp_cell::norm_inv;

const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;
const INV_SQRT_PI: f64 = 0.5641895835477563;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const INV_SQRT_2PI: f64 = 0.3989422804014327;

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn fnv1a_u64(h: u64, val: u64) -> u64 {
    fnv1a_update(h, &val.to_le_bytes())
}

#[inline]
fn fnv1a_str(mut h: u64, s: &str) -> u64 {
    let b = s.as_bytes();
    h = fnv1a_u64(h, b.len() as u64);
    fnv1a_update(h, b)
}

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
}

/// High-precision scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
/// Accurate to `< 1e-12` for all `x >= 0` with zero overflow; exact reflection for `x < 0`.
#[inline]
pub fn erfcx_f64(x: f64) -> f64 {
    if x < 0.0 {
        let ax = -x;
        // Guard against overflow only for very negative x (callers guard v < 0 directly)
        return 2.0 * (ax * ax).exp() - erfcx_f64(ax);
    }
    if x <= 2.0 {
        // Strictly positive power series for exp(x^2)*erf(x):
        // erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{n>=0} (2^n * x^{2n+1}) / (2n+1)!!
        // => erfcx(x) = exp(x^2) - (2/sqrt(pi)) * sum_{n>=0} (2^n * x^{2n+1}) / (2n+1)!!
        let x2 = x * x;
        let two_x2 = 2.0 * x2;
        let mut term = x;
        let mut sum = term;
        for n in 1..40 {
            term *= two_x2 / ((2 * n + 1) as f64);
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        (x2.exp() - 2.0 * INV_SQRT_PI * sum).max(0.0)
    } else {
        // Laplace's exact continued fraction for x > 2.0 (strictly positive, zero cancellation):
        // erfcx(x) = (1/sqrt(pi)) / (x + 0.5 / (x + 1.0 / (x + 1.5 / (x + ...))))
        let depth = if x > 6.0 { 16 } else if x > 3.5 { 24 } else { 36 };
        let mut cf = 0.0f64;
        for k in (1..=depth).rev() {
            cf = (0.5 * (k as f64)) / (x + cf);
        }
        INV_SQRT_PI / (x + cf)
    }
}

/// High-precision standard normal CDF Phi(x) via `erfcx_f64` (accurate to `< 1e-13` everywhere).
#[inline]
pub fn norm_cdf_hp(x: f64) -> f64 {
    if x < -37.0 {
        return 0.0;
    }
    if x > 37.0 {
        return 1.0;
    }
    let ax = x.abs();
    let tail = 0.5 * (-0.5 * ax * ax).exp() * erfcx_f64(ax * INV_SQRT_2);
    if x >= 0.0 {
        (1.0 - tail).clamp(0.0, 1.0)
    } else {
        tail.clamp(0.0, 1.0)
    }
}

/// Exact subset of a normalized continuous target `[0, 1]` (plus negative/zero indicators).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetColDomain {
    pub col_id: usize,
    pub allow_neg: bool,
    pub allow_zero: bool,
    /// Disjoint half-open intervals `(lo, hi)` in `(0, 1]`; `hi > 1.0` includes the right-censored cap at `1.0`.
    pub intervals: Vec<(f64, f64)>,
}

impl TargetColDomain {
    pub fn full(has_neg: bool) -> Self {
        Self {
            col_id: usize::MAX,
            allow_neg: has_neg,
            allow_zero: true,
            intervals: vec![(0.0, 2.0)],
        }
    }

    pub fn is_empty(&self) -> bool {
        !self.allow_neg
            && !self.allow_zero
            && self.intervals.iter().all(|&(lo, hi)| hi <= lo + 1e-12)
    }

    pub fn is_full(&self, has_neg: bool) -> bool {
        let neg_ok = !has_neg || self.allow_neg;
        neg_ok
            && self.allow_zero
            && self.intervals.len() == 1
            && self.intervals[0].0 <= 1e-12
            && self.intervals[0].1 > 1.0
    }

    /// Complement of this domain inside `{neg} U {zero} U (0, 1]`.
    pub fn complement(&self, has_neg: bool) -> Self {
        let mut ivs = self.intervals.clone();
        ivs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut comp = Vec::new();
        let mut cur = 0.0f64;
        for (lo, hi) in ivs {
            if lo > cur + 1e-12 {
                comp.push((cur, lo.min(2.0)));
            }
            cur = cur.max(hi);
        }
        if cur < 1.0 + 1e-12 {
            comp.push((cur, 2.0));
        }
        Self {
            col_id: self.col_id,
            allow_neg: has_neg && !self.allow_neg,
            allow_zero: !self.allow_zero,
            intervals: comp,
        }
    }

    /// Exact set intersection of two domains.
    pub fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        for &(a0, a1) in &self.intervals {
            for &(b0, b1) in &other.intervals {
                let lo = a0.max(b0);
                let hi = a1.min(b1);
                if hi > lo + 1e-12 {
                    out.push((lo, hi));
                }
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Merge touching intervals
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (lo, hi) in out {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 + 1e-12 {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        Self {
            col_id: usize::MAX,
            allow_neg: self.allow_neg && other.allow_neg,
            allow_zero: self.allow_zero && other.allow_zero,
            intervals: merged,
        }
    }

    /// Check whether a raw `(y_norm, hurdle_class)` satisfies this domain (`0=zero, 1=pos, 2=neg`).
    #[inline]
    pub fn contains(&self, y_norm: f64, hurdle_cls: u8) -> bool {
        if hurdle_cls == 2 {
            return self.allow_neg;
        }
        if hurdle_cls == 0 || y_norm <= 0.0 {
            return self.allow_zero;
        }
        for &(lo, hi) in &self.intervals {
            if y_norm >= lo - 1e-9 && (hi > 1.0 || y_norm < hi - 1e-9) {
                return true;
            }
        }
        false
    }
}

/// 2-component Hurdle Right-Censored Log-Normal distribution on `{neg, 0} U (0, 1]`.
/// Matches `ContTargetHead` in `cellpack/python/dae_train/model.py` identically.
#[derive(Debug, Clone, Copy)]
pub struct HurdleLogNormalMix {
    pub has_neg: bool,
    pub pi_zero: f64,
    pub pi_pos: f64,
    pub pi_neg: f64,
    pub weights: [f64; 2],
    pub mu: [f64; 2],
    pub sigma: [f64; 2],
}

impl HurdleLogNormalMix {
    /// Decode 7 raw head outputs `[logit_zero, logit_neg, mix_logit, mu0, mu1, raw_s0, raw_s1]`.
    #[inline]
    pub fn from_raw_outputs(out: &[f64; 7], has_neg: bool) -> Self {
        let (pi_zero, pi_pos, pi_neg) = if has_neg {
            let lz = out[0];
            let lp = 0.0;
            let ln = out[1];
            let m = lz.max(lp).max(ln);
            let ez = (lz - m).exp();
            let ep = (lp - m).exp();
            let en = (ln - m).exp();
            let inv = 1.0 / (ez + ep + en);
            (ez * inv, ep * inv, en * inv)
        } else {
            let pz = sigmoid_f64(out[0]);
            (pz, 1.0 - pz, 0.0)
        };
        let w0 = sigmoid_f64(out[2]);
        let w1 = 1.0 - w0;
        let mu0 = out[3].clamp(-9.0, 4.0);
        let mu1 = out[4].clamp(-9.0, 4.0);
        let s0 = softplus_f64(out[5]).clamp(0.05, 2.5);
        let s1 = softplus_f64(out[6]).clamp(0.05, 2.5);
        Self {
            has_neg,
            pi_zero,
            pi_pos,
            pi_neg,
            weights: [w0, w1],
            mu: [mu0, mu1],
            sigma: [s0, s1],
        }
    }

    /// Component probability `P(lo <= min(1, e^U) < hi)` for `U ~ N(mu, sigma^2)`.
    #[inline]
    fn comp_prob_interval(mu: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
        let inv_s = 1.0 / sigma;
        let cdf_lo = if lo <= 0.0 {
            0.0
        } else if lo >= 1.0 {
            norm_cdf_hp(-mu * inv_s)
        } else {
            norm_cdf_hp((lo.ln() - mu) * inv_s)
        };
        let cdf_hi = if hi > 1.0 {
            1.0
        } else if hi <= 0.0 {
            0.0
        } else {
            norm_cdf_hp((hi.ln() - mu) * inv_s)
        };
        (cdf_hi - cdf_lo).max(0.0)
    }

    /// Overflow-free `E[e^U * 1_{U <= ln(t)}]` for `0 < t <= 1` and `U ~ N(mu, sigma^2)`.
    #[inline]
    fn comp_int_moment_upper(mu: f64, sigma: f64, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let a = t.ln();
        let inv_s2 = INV_SQRT_2 / sigma;
        let v = (mu + sigma * sigma - a) * inv_s2;
        if v >= 0.0 {
            let exponent = -((a - mu) * (a - mu)) / (2.0 * sigma * sigma);
            0.5 * t * exponent.exp() * erfcx_f64(v)
        } else {
            // v < 0 implies mu + sigma^2 < a <= 0 => mu + 0.5*sigma^2 < -0.5*sigma^2 < 0 (strictly no overflow)
            (mu + 0.5 * sigma * sigma).exp() * norm_cdf_hp((a - mu - sigma * sigma) / sigma)
        }
    }

    /// Exact component truncated expectation `E[min(1, e^U) * 1_{lo <= min(1, e^U) < hi}]`.
    #[inline]
    pub fn comp_truncated_mean(mu: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
        let b_int = hi.min(1.0);
        let a_int = lo.max(0.0);
        let interior = if b_int > a_int {
            (Self::comp_int_moment_upper(mu, sigma, b_int)
                - Self::comp_int_moment_upper(mu, sigma, a_int))
            .max(0.0)
        } else {
            0.0
        };
        let cap = if hi > 1.0 && lo <= 1.0 {
            norm_cdf_hp(mu / sigma)
        } else {
            0.0
        };
        (interior + cap).clamp(0.0, 1.0)
    }

    /// Exact probability `P(Y in dom | z)`.
    #[inline]
    pub fn prob_domain(&self, dom: &TargetColDomain) -> f64 {
        let mut p = 0.0f64;
        if dom.allow_zero {
            p += self.pi_zero;
        }
        if self.has_neg && dom.allow_neg {
            p += self.pi_neg;
        }
        if !dom.intervals.is_empty() && self.pi_pos > 0.0 {
            let mut pos_p = 0.0;
            for &(lo, hi) in &dom.intervals {
                for k in 0..2 {
                    pos_p += self.weights[k] * Self::comp_prob_interval(self.mu[k], self.sigma[k], lo, hi);
                }
            }
            p += self.pi_pos * pos_p.clamp(0.0, 1.0);
        }
        p.clamp(0.0, 1.0)
    }

    /// Exact joint truncated expectation `E[Y * 1_{Y in dom} | z]` (zero and neg contribute 0 to Y).
    #[inline]
    pub fn truncated_mean(&self, dom: &TargetColDomain) -> f64 {
        if dom.intervals.is_empty() || self.pi_pos <= 0.0 {
            return 0.0;
        }
        let mut acc = 0.0;
        for &(lo, hi) in &dom.intervals {
            for k in 0..2 {
                acc += self.weights[k] * Self::comp_truncated_mean(self.mu[k], self.sigma[k], lo, hi);
            }
        }
        (self.pi_pos * acc).clamp(0.0, 1.0)
    }

    /// Exact unconditional expectation `E[Y | z]`.
    #[inline]
    pub fn unconditional_mean(&self) -> f64 {
        if self.pi_pos <= 0.0 {
            return 0.0;
        }
        let mut acc = 0.0;
        for k in 0..2 {
            acc += self.weights[k] * Self::comp_truncated_mean(self.mu[k], self.sigma[k], 0.0, 2.0);
        }
        (self.pi_pos * acc).clamp(0.0, 1.0)
    }

    /// Analytic gradient `d log P(Y in dom | out) / d out` for exact Langevin / Laplace backprop.
    pub fn log_prob_and_grad_out(out: &[f64; 7], has_neg: bool, dom: &TargetColDomain) -> (f64, [f64; 7]) {
        let dist = Self::from_raw_outputs(out, has_neg);
        let mut comp_p = [0.0f64; 2];
        let mut dcomp_dmu = [0.0f64; 2];
        let mut dcomp_dsig = [0.0f64; 2];

        for &(lo, hi) in &dom.intervals {
            for k in 0..2 {
                let mu = dist.mu[k];
                let sig = dist.sigma[k];
                let inv_s = 1.0 / sig;
                comp_p[k] += Self::comp_prob_interval(mu, sig, lo, hi);
                // d/dmu Phi((a - mu)/sig) = -phi(z) / sig; d/dsig Phi((a - mu)/sig) = -phi(z) * z / sig
                if hi <= 1.0 && hi > 0.0 {
                    let zh = (hi.ln() - mu) * inv_s;
                    let ph = INV_SQRT_2PI * (-0.5 * zh * zh).exp();
                    dcomp_dmu[k] += -ph * inv_s;
                    dcomp_dsig[k] += -ph * zh * inv_s;
                }
                if lo > 0.0 && lo <= 1.0 {
                    let zl = (lo.ln() - mu) * inv_s;
                    let pl = INV_SQRT_2PI * (-0.5 * zl * zl).exp();
                    dcomp_dmu[k] -= -pl * inv_s;
                    dcomp_dsig[k] -= -pl * zl * inv_s;
                }
            }
        }
        let pos_p = (dist.weights[0] * comp_p[0] + dist.weights[1] * comp_p[1]).clamp(0.0, 1.0);
        let p_raw = (if dom.allow_zero { dist.pi_zero } else { 0.0 })
            + (if has_neg && dom.allow_neg { dist.pi_neg } else { 0.0 })
            + dist.pi_pos * pos_p;
        let p = p_raw.max(1e-12);
        let inv_p = 1.0 / p;

        let mut g = [0.0f64; 7];
        let az = if dom.allow_zero { 1.0 } else { 0.0 };
        let an = if has_neg && dom.allow_neg { 1.0 } else { 0.0 };
        if has_neg {
            // Softmax over [lz, 0, ln] with weights [pi_zero, pi_pos, pi_neg]
            let dp_dlz = dist.pi_zero * (az - p_raw);
            let dp_dln = dist.pi_neg * (an - p_raw);
            g[0] = dp_dlz * inv_p;
            g[1] = dp_dln * inv_p;
        } else {
            // pi_zero = sigmoid(lz), pi_pos = 1 - pi_zero
            let dp_dlz = dist.pi_zero * dist.pi_pos * (az - pos_p);
            g[0] = dp_dlz * inv_p;
            g[1] = 0.0;
        }
        // d/d mix_logit: w0 = sigmoid(ml), dw0/dml = w0 * w1
        let dp_dml = dist.pi_pos * dist.weights[0] * dist.weights[1] * (comp_p[0] - comp_p[1]);
        g[2] = dp_dml * inv_p;

        for k in 0..2 {
            // mu clamp (-9, 4)
            let dmu_ok = if out[3 + k] > -9.0 && out[3 + k] < 4.0 { 1.0 } else { 0.0 };
            g[3 + k] = dist.pi_pos * dist.weights[k] * dcomp_dmu[k] * dmu_ok * inv_p;
            // sigma = clamp(softplus(raw_s), 0.05, 2.5)
            let sp = softplus_f64(out[5 + k]);
            let dsig_draw = if sp > 0.05 && sp < 2.5 { sigmoid_f64(out[5 + k]) } else { 0.0 };
            g[5 + k] = dist.pi_pos * dist.weights[k] * dcomp_dsig[k] * dsig_draw * inv_p;
        }
        (p.ln(), g)
    }

    /// Sample `(y_norm, hurdle_class)` unconditionally (`0=zero, 1=pos, 2=neg`).
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> (f64, u8) {
        let u: f64 = rng.gen_range(0.0..1.0);
        if u < self.pi_zero {
            return (0.0, 0);
        }
        if self.has_neg && u < self.pi_zero + self.pi_neg {
            return (0.0, 2);
        }
        let k = if rng.gen_range(0.0..1.0) < self.weights[0] { 0 } else { 1 };
        let z = box_muller(rng);
        let y = (self.mu[k] + self.sigma[k] * z).exp().min(1.0);
        (y, 1)
    }

    /// Sample `(y_norm, hurdle_class)` conditioned on `dom` via exact inverse-CDF truncated normal draw.
    pub fn sample_conditional(&self, dom: &TargetColDomain, rng: &mut impl Rng) -> (f64, u8) {
        let p_zero = if dom.allow_zero { self.pi_zero } else { 0.0 };
        let p_neg = if self.has_neg && dom.allow_neg { self.pi_neg } else { 0.0 };
        let mut branch_masses: Vec<(f64, usize, f64, f64)> = Vec::new();
        let mut p_pos_tot = 0.0;
        for &(lo, hi) in &dom.intervals {
            for k in 0..2 {
                let m = self.pi_pos * self.weights[k] * Self::comp_prob_interval(self.mu[k], self.sigma[k], lo, hi);
                if m > 0.0 {
                    branch_masses.push((m, k, lo, hi));
                    p_pos_tot += m;
                }
            }
        }
        let tot = p_zero + p_neg + p_pos_tot;
        if tot <= 1e-15 {
            // Degenerate fallback: return midpoint of first allowed interval or 0
            if let Some(&(lo, hi)) = dom.intervals.first() {
                let y = if hi > 1.0 { (lo.max(0.01) + 1.0) * 0.5 } else { 0.5 * (lo + hi) };
                return (y.clamp(1e-5, 1.0), 1);
            }
            return (0.0, if dom.allow_neg && !dom.allow_zero { 2 } else { 0 });
        }
        let mut u = rng.gen_range(0.0..tot);
        if u < p_zero {
            return (0.0, 0);
        }
        u -= p_zero;
        if u < p_neg {
            return (0.0, 2);
        }
        u -= p_neg;
        for (m, k, lo, hi) in branch_masses {
            if u <= m {
                let mu = self.mu[k];
                let sig = self.sigma[k];
                let cdf_lo = if lo <= 0.0 { 0.0 } else if lo >= 1.0 { norm_cdf_hp(-mu / sig) } else { norm_cdf_hp((lo.ln() - mu) / sig) };
                let cdf_hi = if hi > 1.0 { 1.0 } else { norm_cdf_hp((hi.ln() - mu) / sig) };
                let q = (cdf_lo + rng.gen_range(0.0..1.0) * (cdf_hi - cdf_lo)).clamp(1e-12, 1.0 - 1e-12);
                let y = (mu + sig * norm_inv(q)).exp().min(1.0);
                return (y, 1);
            }
            u -= m;
        }
        self.sample_unconditional(rng)
    }
}

#[inline]
pub fn box_muller(rng: &mut impl Rng) -> f64 {
    let u1 = rng.gen_range(1e-12f64..1.0f64);
    let u2 = rng.gen_range(0.0f64..1.0f64);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// One native attribute in the compiled schema (matches Python `schema.py` JSON layout identically).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeAttribute {
    pub attr_id: usize,
    pub name: String,
    pub subset_id: usize,
    /// `"categorical"`, `"refined_interval"`, or `"continuous_target"`.
    pub kind: String,
    pub col_ids: Vec<usize>,
    #[serde(default)]
    pub num_classes: usize,
    #[serde(default)]
    pub has_other: bool,
    #[serde(default)]
    pub value_labels: Vec<String>,
    #[serde(default)]
    pub state_bitmasks: Vec<u64>,
    #[serde(default)]
    pub target_idx: Option<usize>,
    #[serde(default = "default_one")]
    pub max_val: f64,
    #[serde(default)]
    pub has_neg_col: Option<usize>,
    #[serde(default)]
    pub has_na_col: Option<usize>,
    #[serde(default)]
    pub col_domains: Vec<TargetColDomain>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone)]
pub enum ColLookup {
    /// Column belongs to categorical/refined_interval index `cat_pos` (`0..num_cat_attrs`)
    /// and is active whenever state `s` is in `active_states`.
    Cat {
        cat_pos: usize,
        attr_id: usize,
        active_states: Vec<u16>,
    },
    /// Column belongs to continuous target index `cont_pos` (`0..num_cont_attrs`)
    /// and corresponds to exact domain `domain`.
    Cont {
        cont_pos: usize,
        attr_id: usize,
        domain: TargetColDomain,
    },
}

/// Complete native mixed-type attribute schema with bit-exact correspondence to `BitTable`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeSchema {
    pub dataset_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub num_targets: usize,
    pub attributes: Vec<NativeAttribute>,
    pub cat_attr_indices: Vec<usize>,
    pub cont_attr_indices: Vec<usize>,
    pub total_cat_classes: usize,
    pub schema_hash: u64,
    /// Precomputed fast lookups (populated via `rebuild_indices`).
    #[serde(skip)]
    pub cat_class_offsets: Vec<usize>,
    #[serde(skip)]
    pub col_lookup: Vec<Option<ColLookup>>,
    #[serde(skip)]
    pub target_to_cont_pos: Vec<Option<usize>>,
}

impl NativeSchema {
    pub fn compute_hash(num_cols: usize, num_targets: usize, attributes: &[NativeAttribute]) -> u64 {
        let mut h = FNV_OFFSET;
        h = fnv1a_u64(h, num_cols as u64);
        h = fnv1a_u64(h, num_targets as u64);
        h = fnv1a_u64(h, attributes.len() as u64);
        for a in attributes {
            h = fnv1a_u64(h, a.attr_id as u64);
            h = fnv1a_str(h, &a.name);
            h = fnv1a_str(h, &a.kind);
            h = fnv1a_u64(h, a.col_ids.len() as u64);
            for &c in &a.col_ids {
                h = fnv1a_u64(h, c as u64);
            }
            h = fnv1a_u64(h, a.num_classes as u64);
            h = fnv1a_u64(h, u64::from(a.has_other));
            h = fnv1a_u64(h, a.state_bitmasks.len() as u64);
            for &bm in &a.state_bitmasks {
                h = fnv1a_u64(h, bm);
            }
            h = fnv1a_u64(
                h,
                a.target_idx.map(|t| t as u64).unwrap_or(0xFFFFFFFF),
            );
        }
        h
    }

    /// Rebuild fast query-time lookup tables after deserialization or construction.
    pub fn rebuild_indices(&mut self) {
        self.cat_class_offsets = Vec::with_capacity(self.cat_attr_indices.len());
        let mut off = 0usize;
        for &ai in &self.cat_attr_indices {
            self.cat_class_offsets.push(off);
            off += self.attributes[ai].num_classes;
        }
        self.col_lookup = vec![None; self.num_cols];
        for (cat_pos, &ai) in self.cat_attr_indices.iter().enumerate() {
            let attr = &self.attributes[ai];
            if attr.kind == "categorical" {
                for (local_idx, &cid) in attr.col_ids.iter().enumerate() {
                    if cid < self.num_cols {
                        self.col_lookup[cid] = Some(ColLookup::Cat {
                            cat_pos,
                            attr_id: ai,
                            active_states: vec![local_idx as u16],
                        });
                    }
                }
            } else if attr.kind == "refined_interval" {
                for (bit_pos, &cid) in attr.col_ids.iter().enumerate() {
                    if cid < self.num_cols {
                        let states: Vec<u16> = attr
                            .state_bitmasks
                            .iter()
                            .enumerate()
                            .filter(|&(_, &bm)| ((bm >> bit_pos) & 1) != 0)
                            .map(|(s, _)| s as u16)
                            .collect();
                        self.col_lookup[cid] = Some(ColLookup::Cat {
                            cat_pos,
                            attr_id: ai,
                            active_states: states,
                        });
                    }
                }
            }
        }
        self.target_to_cont_pos = vec![None; self.num_targets];
        for (cont_pos, &ai) in self.cont_attr_indices.iter().enumerate() {
            let attr = &self.attributes[ai];
            if let Some(t_idx) = attr.target_idx {
                if t_idx < self.num_targets {
                    self.target_to_cont_pos[t_idx] = Some(cont_pos);
                }
            }
            for dom in &attr.col_domains {
                if dom.col_id < self.num_cols {
                    self.col_lookup[dom.col_id] = Some(ColLookup::Cont {
                        cont_pos,
                        attr_id: ai,
                        domain: dom.clone(),
                    });
                }
            }
        }
    }

    /// Compile a `NativeSchema` directly from a `BitTable`, matching `schema.py` identically.
    pub fn from_bittable(table: &BitTable) -> Result<Self, String> {
        let n = table.num_rows;
        let c = table.num_cols;
        let wpr = table.words_per_row;

        let mut attr_order: Vec<String> = Vec::new();
        let mut by_attr: HashMap<String, Vec<usize>> = HashMap::new();
        for col in &table.columns {
            if !by_attr.contains_key(&col.raw_attribute) {
                attr_order.push(col.raw_attribute.clone());
            }
            by_attr.entry(col.raw_attribute.clone()).or_default().push(col.id);
        }

        // Match TargetMeta to raw_attribute names (e.g. "elep_norm" -> "ELEP")
        let mut target_by_attr: HashMap<String, usize> = HashMap::new();
        let mut matched_targets = vec![false; table.target_meta.len()];
        for (t_idx, tm) in table.target_meta.iter().enumerate() {
            let upper = tm.name.to_ascii_uppercase();
            let base = upper.strip_suffix("_NORM").unwrap_or(&upper).to_string();
            if let Some(cids) = by_attr.get(&base) {
                let has_na = cids.iter().any(|&id| table.columns[id].raw_value == "NA");
                let has_neg = cids.iter().any(|&id| table.columns[id].raw_value == "lt_0");
                let all_ok = cids.iter().all(|&id| {
                    parse_numeric_raw_value(&table.columns[id].raw_value, tm.max_val, has_na, has_neg)
                        .is_some()
                });
                if all_ok {
                    target_by_attr.insert(base, t_idx);
                    matched_targets[t_idx] = true;
                }
            }
        }

        let mut attributes = Vec::new();
        let mut cat_attr_indices = Vec::new();
        let mut cont_attr_indices = Vec::new();

        for ra in &attr_order {
            let col_ids = &by_attr[ra];
            let subset_id = table.columns[col_ids[0]].subset_id;

            if let Some(&t_idx) = target_by_attr.get(ra) {
                let tm = &table.target_meta[t_idx];
                let has_na_col = col_ids.iter().copied().find(|&id| table.columns[id].raw_value == "NA");
                let has_neg_col = col_ids.iter().copied().find(|&id| table.columns[id].raw_value == "lt_0");
                let mut col_domains = Vec::with_capacity(col_ids.len());
                for &cid in col_ids {
                    let (allow_neg, allow_zero, intervals) = parse_numeric_raw_value(
                        &table.columns[cid].raw_value,
                        tm.max_val,
                        has_na_col.is_some(),
                        has_neg_col.is_some(),
                    )
                    .ok_or_else(|| format!("failed to parse target col {}", table.columns[cid].name))?;
                    col_domains.push(TargetColDomain {
                        col_id: cid,
                        allow_neg,
                        allow_zero,
                        intervals,
                    });
                }
                let attr_id = attributes.len();
                attributes.push(NativeAttribute {
                    attr_id,
                    name: ra.clone(),
                    subset_id,
                    kind: "continuous_target".into(),
                    col_ids: col_ids.clone(),
                    num_classes: 0,
                    has_other: false,
                    value_labels: vec![],
                    state_bitmasks: vec![],
                    target_idx: Some(t_idx),
                    max_val: tm.max_val,
                    has_neg_col,
                    has_na_col,
                    col_domains,
                });
                cont_attr_indices.push(attr_id);
                continue;
            }

            let has_ge = col_ids
                .iter()
                .any(|&id| table.columns[id].raw_value.starts_with(">="));
            if has_ge {
                if col_ids.len() > 63 {
                    return Err(format!("RefinedInterval {ra} has > 63 cols"));
                }
                let mut seen: BTreeMap<u64, usize> = BTreeMap::new();
                for r in 0..n {
                    let row = &table.words[r * wpr..(r + 1) * wpr];
                    let mut pat = 0u64;
                    for (bp, &cid) in col_ids.iter().enumerate() {
                        if ((row[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            pat |= 1u64 << bp;
                        }
                    }
                    *seen.entry(pat).or_insert(0) += 1;
                }
                let state_bitmasks: Vec<u64> = seen.keys().copied().collect();
                let value_labels: Vec<String> = state_bitmasks
                    .iter()
                    .map(|&bm| {
                        let active: Vec<&str> = col_ids
                            .iter()
                            .enumerate()
                            .filter(|&(bp, _)| ((bm >> bp) & 1) != 0)
                            .map(|(_, &cid)| table.columns[cid].raw_value.as_str())
                            .collect();
                        if active.is_empty() {
                            "__OTHER__".to_string()
                        } else {
                            active.join("&")
                        }
                    })
                    .collect();
                let attr_id = attributes.len();
                attributes.push(NativeAttribute {
                    attr_id,
                    name: ra.clone(),
                    subset_id,
                    kind: "refined_interval".into(),
                    col_ids: col_ids.clone(),
                    num_classes: state_bitmasks.len(),
                    has_other: state_bitmasks.contains(&0),
                    value_labels,
                    state_bitmasks,
                    target_idx: None,
                    max_val: 1.0,
                    has_neg_col: None,
                    has_na_col: None,
                    col_domains: vec![],
                });
                cat_attr_indices.push(attr_id);
            } else {
                // Check mutual exclusivity across rows
                let mut any_zero = false;
                let mut any_multi = false;
                for r in 0..n {
                    let row = &table.words[r * wpr..(r + 1) * wpr];
                    let mut cnt = 0usize;
                    for &cid in col_ids {
                        if ((row[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            cnt += 1;
                        }
                    }
                    if cnt == 0 {
                        any_zero = true;
                    } else if cnt > 1 {
                        any_multi = true;
                        break;
                    }
                }
                if any_multi {
                    if col_ids.len() > 63 {
                        return Err(format!("Non-mutex attribute {ra} has > 63 cols"));
                    }
                    let mut seen: BTreeMap<u64, usize> = BTreeMap::new();
                    for r in 0..n {
                        let row = &table.words[r * wpr..(r + 1) * wpr];
                        let mut pat = 0u64;
                        for (bp, &cid) in col_ids.iter().enumerate() {
                            if ((row[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                pat |= 1u64 << bp;
                            }
                        }
                        *seen.entry(pat).or_insert(0) += 1;
                    }
                    let state_bitmasks: Vec<u64> = seen.keys().copied().collect();
                    let value_labels: Vec<String> = state_bitmasks
                        .iter()
                        .map(|&bm| {
                            let active: Vec<&str> = col_ids
                                .iter()
                                .enumerate()
                                .filter(|&(bp, _)| ((bm >> bp) & 1) != 0)
                                .map(|(_, &cid)| table.columns[cid].raw_value.as_str())
                                .collect();
                            if active.is_empty() {
                                "__OTHER__".to_string()
                            } else {
                                active.join("&")
                            }
                        })
                        .collect();
                    let attr_id = attributes.len();
                    attributes.push(NativeAttribute {
                        attr_id,
                        name: ra.clone(),
                        subset_id,
                        kind: "refined_interval".into(),
                        col_ids: col_ids.clone(),
                        num_classes: state_bitmasks.len(),
                        has_other: state_bitmasks.contains(&0),
                        value_labels,
                        state_bitmasks,
                        target_idx: None,
                        max_val: 1.0,
                        has_neg_col: None,
                        has_na_col: None,
                        col_domains: vec![],
                    });
                    cat_attr_indices.push(attr_id);
                } else {
                    let mut labels: Vec<String> = col_ids
                        .iter()
                        .map(|&cid| table.columns[cid].raw_value.clone())
                        .collect();
                    if any_zero {
                        labels.push("__OTHER__".to_string());
                    }
                    let attr_id = attributes.len();
                    attributes.push(NativeAttribute {
                        attr_id,
                        name: ra.clone(),
                        subset_id,
                        kind: "categorical".into(),
                        col_ids: col_ids.clone(),
                        num_classes: labels.len(),
                        has_other: any_zero,
                        value_labels: labels,
                        state_bitmasks: vec![],
                        target_idx: None,
                        max_val: 1.0,
                        has_neg_col: None,
                        has_na_col: None,
                        col_domains: vec![],
                    });
                    cat_attr_indices.push(attr_id);
                }
            }
        }

        for (t_idx, tm) in table.target_meta.iter().enumerate() {
            if matched_targets[t_idx] {
                continue;
            }
            let attr_id = attributes.len();
            attributes.push(NativeAttribute {
                attr_id,
                name: tm.name.clone(),
                subset_id: table.subsets.len(),
                kind: "continuous_target".into(),
                col_ids: vec![],
                num_classes: 0,
                has_other: false,
                value_labels: vec![],
                state_bitmasks: vec![],
                target_idx: Some(t_idx),
                max_val: tm.max_val,
                has_neg_col: None,
                has_na_col: None,
                col_domains: vec![],
            });
            cont_attr_indices.push(attr_id);
        }

        let total_cat_classes: usize = cat_attr_indices
            .iter()
            .map(|&ai| attributes[ai].num_classes)
            .sum();
        let schema_hash = Self::compute_hash(c, table.target_meta.len(), &attributes);
        let mut schema = Self {
            dataset_name: table.name.clone(),
            num_rows: n,
            num_cols: c,
            num_targets: table.target_meta.len(),
            attributes,
            cat_attr_indices,
            cont_attr_indices,
            total_cat_classes,
            schema_hash,
            cat_class_offsets: Vec::new(),
            col_lookup: Vec::new(),
            target_to_cont_pos: Vec::new(),
        };
        schema.rebuild_indices();
        Ok(schema)
    }

    pub fn find_cat_attr_pos(&self, name: &str) -> Option<usize> {
        self.cat_attr_indices
            .iter()
            .position(|&ai| self.attributes[ai].name == name)
    }

    /// Compile a `BitTable` conjunction + optional `target_idx` into attribute-grouped exact constraints.
    pub fn compile_query(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
    ) -> CompiledQueryCondition {
        let mut cat_map: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        let mut cont_map: BTreeMap<usize, TargetColDomain> = BTreeMap::new();
        let mut is_impossible = false;

        for &(col_id, neg) in predicates {
            if col_id >= self.col_lookup.len() {
                is_impossible = true;
                break;
            }
            match &self.col_lookup[col_id] {
                Some(ColLookup::Cat { cat_pos, attr_id, active_states }) => {
                    let k = self.attributes[*attr_id].num_classes;
                    let allowed = cat_map.entry(*cat_pos).or_insert_with(|| vec![true; k]);
                    let mut this_col = vec![false; k];
                    for &s in active_states {
                        this_col[s as usize] = true;
                    }
                    let mut any = false;
                    for s in 0..k {
                        let ok = if neg { !this_col[s] } else { this_col[s] };
                        allowed[s] = allowed[s] && ok;
                        any |= allowed[s];
                    }
                    if !any {
                        is_impossible = true;
                        break;
                    }
                }
                Some(ColLookup::Cont { cont_pos, attr_id, domain }) => {
                    let has_neg = self.attributes[*attr_id].has_neg_col.is_some();
                    let d_eff = if neg { domain.complement(has_neg) } else { domain.clone() };
                    let entry = cont_map
                        .entry(*cont_pos)
                        .or_insert_with(|| TargetColDomain::full(has_neg));
                    *entry = entry.intersect(&d_eff);
                    if entry.is_empty() {
                        is_impossible = true;
                        break;
                    }
                }
                None => {
                    is_impossible = true;
                    break;
                }
            }
        }

        let cat_constraints: Vec<CatConstraint> = cat_map
            .into_iter()
            .map(|(cat_pos, mask)| {
                let allowed_states: Vec<u16> = mask
                    .iter()
                    .enumerate()
                    .filter(|&(_, &ok)| ok)
                    .map(|(s, _)| s as u16)
                    .collect();
                CatConstraint {
                    cat_pos,
                    attr_id: self.cat_attr_indices[cat_pos],
                    allowed_states,
                }
            })
            .collect();

        let cont_constraints: Vec<ContConstraint> = cont_map
            .into_iter()
            .map(|(cont_pos, domain)| ContConstraint {
                cont_pos,
                attr_id: self.cont_attr_indices[cont_pos],
                domain,
            })
            .collect();

        let target_cont_pos = target_idx.and_then(|t| self.target_to_cont_pos.get(t).copied().flatten());

        CompiledQueryCondition {
            raw_predicates: predicates.to_vec(),
            cat_constraints,
            cont_constraints,
            target_idx,
            target_cont_pos,
            is_impossible,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CatConstraint {
    pub cat_pos: usize,
    pub attr_id: usize,
    pub allowed_states: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct ContConstraint {
    pub cont_pos: usize,
    pub attr_id: usize,
    pub domain: TargetColDomain,
}

#[derive(Debug, Clone)]
pub struct CompiledQueryCondition {
    pub raw_predicates: Vec<(usize, bool)>,
    pub cat_constraints: Vec<CatConstraint>,
    pub cont_constraints: Vec<ContConstraint>,
    pub target_idx: Option<usize>,
    pub target_cont_pos: Option<usize>,
    pub is_impossible: bool,
}

/// A fully decoded synthetic person / household in native attribute encodings.
#[derive(Debug, Clone)]
pub struct NativePerson {
    /// One mutually exclusive state index per categorical / refined_interval attribute.
    pub cat_states: Vec<u16>,
    /// Normalized continuous target values in `[0, 1]`.
    pub cont_values_norm: Vec<f64>,
    /// Continuous target values in native units (dollars/etc., `cont_values_norm * max_val`).
    pub cont_values_native: Vec<f64>,
    /// Hurdle class per continuous target: `0 = zero/NA`, `1 = positive`, `2 = neg`.
    pub cont_hurdle_class: Vec<u8>,
}

impl NativePerson {
    /// Project this native person into exact `BitTable` bit-packed words (`words_per_row` u64s).
    /// Guarantees 100% logical consistency across mutually exclusive categories, bins, and `>=` thresholds.
    pub fn to_bit_words(&self, schema: &NativeSchema) -> Vec<u64> {
        let wpr = schema.num_cols.div_ceil(64);
        let mut words = vec![0u64; wpr];
        let mut set_bit = |cid: usize| {
            if cid < schema.num_cols {
                words[cid >> 6] |= 1u64 << (cid & 63);
            }
        };
        for (cat_pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let s = self.cat_states[cat_pos] as usize;
            if attr.kind == "categorical" {
                if s < attr.col_ids.len() {
                    set_bit(attr.col_ids[s]);
                }
            } else if attr.kind == "refined_interval" {
                if s < attr.state_bitmasks.len() {
                    let bm = attr.state_bitmasks[s];
                    for (bp, &cid) in attr.col_ids.iter().enumerate() {
                        if ((bm >> bp) & 1) != 0 {
                            set_bit(cid);
                        }
                    }
                }
            }
        }
        for (cont_pos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let y = self.cont_values_norm[cont_pos];
            let h = self.cont_hurdle_class[cont_pos];
            for dom in &attr.col_domains {
                if dom.contains(y, h) {
                    set_bit(dom.col_id);
                }
            }
        }
        words
    }

    /// Check whether this native person satisfies all structural invariants (mutual exclusivity + threshold monotonicity).
    pub fn verify_encoding_invariants(&self, schema: &NativeSchema) -> bool {
        if self.cat_states.len() != schema.cat_attr_indices.len()
            || self.cont_values_norm.len() != schema.cont_attr_indices.len()
        {
            return false;
        }
        for (cat_pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
            if (self.cat_states[cat_pos] as usize) >= schema.attributes[ai].num_classes {
                return false;
            }
        }
        for (cont_pos, &y) in self.cont_values_norm.iter().enumerate() {
            if !y.is_finite() || !(0.0..=1.0).contains(&y) {
                return false;
            }
            if self.cont_hurdle_class[cont_pos] != 1 && y != 0.0 {
                return false;
            }
        }
        true
    }

    /// Format key attributes into a readable summary string (for inspection/reports).
    pub fn describe(&self, schema: &NativeSchema, attr_names: &[&str]) -> String {
        let mut parts = Vec::new();
        for &name in attr_names {
            if let Some(pos) = schema.find_cat_attr_pos(name) {
                let attr = &schema.attributes[schema.cat_attr_indices[pos]];
                let s = self.cat_states[pos] as usize;
                let lbl = attr.value_labels.get(s).map(|v| v.as_str()).unwrap_or("?");
                parts.push(format!("{name}={lbl}"));
            } else if let Some(cpos) = schema
                .cont_attr_indices
                .iter()
                .position(|&ai| schema.attributes[ai].name == name)
            {
                let h = self.cont_hurdle_class[cpos];
                let v = self.cont_values_native[cpos];
                if h == 0 {
                    parts.push(format!("{name}=0/NA"));
                } else if h == 2 {
                    parts.push(format!("{name}<0"));
                } else {
                    parts.push(format!("{name}=${v:.0}"));
                }
            }
        }
        parts.join(", ")
    }
}

fn parse_numeric_raw_value(
    raw_val: &str,
    max_val: f64,
    has_na_col: bool,
    has_neg_col: bool,
) -> Option<(bool, bool, Vec<(f64, f64)>)> {
    if raw_val == "NA" {
        return Some((false, true, vec![]));
    }
    if let Some(rest) = raw_val.strip_prefix("lt_") {
        let hi: f64 = rest.parse().ok()?;
        if hi <= 0.0 {
            return Some((true, false, vec![]));
        }
        let allow_zero = !has_na_col && !has_neg_col;
        return Some((!has_neg_col && !has_na_col, allow_zero, vec![(0.0, hi / max_val)]));
    }
    if let Some((a_s, b_s)) = raw_val.split_once("_to_") {
        let lo: f64 = a_s.parse().ok()?;
        let hi: f64 = b_s.parse().ok()?;
        if lo <= 0.0 && hi > 0.0 {
            return Some((false, !has_na_col, vec![(0.0, hi / max_val)]));
        }
        return Some((false, false, vec![(lo.max(0.0) / max_val, hi / max_val)]));
    }
    if let Some(rest) = raw_val
        .strip_prefix("ge_")
        .or_else(|| raw_val.strip_prefix(">="))
    {
        let lo: f64 = rest.parse().ok()?;
        return Some((false, lo <= 0.0 && !has_na_col, vec![(lo.max(0.0) / max_val, 2.0)]));
    }
    None
}
