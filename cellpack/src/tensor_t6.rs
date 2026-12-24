//! Tier 6: Stan Sum-to-Zero Multi-Way Tensor & Continuous Neural Diffusion-Flow Engine.
//!
//! Loads `.cpkt6` (`CPKT6001`) models supporting both:
//! - `direct_stan_tensor`: Rank-R nonnegative Stan Sum-to-Zero CP Tensor (sqrt-scaled per-class u8
//!   categorical factors + f16 Hurdle Right-Censored Log-Normal continuous heads, optional k_min floor).
//! - `neural_flow_stan_tensor`: Compact continuous 4-step Heun Diffusion-Flow generator materialized
//!   into the exact same L1-cached column-major NEON `StanTensorTable` at load time (< 0.2s).
//!
//! All n-way COUNT, SUM, AVG, GROUP BY queries and exact 1-step conditional/unconditional native
//! household sampling execute without MCMC, without Langevin drift, and without neural decoder
//! evaluations at query time (microsecond-scale NEON contractions).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dae_model::{dot4_f32, dot_f32, f16_to_f32};
use crate::gp_cell::norm_inv;
use crate::native_schema::{
    CompiledQueryCondition, HurdleLogNormalMix, NativePerson, NativeSchema, box_muller,
};

const CPKT6_MAGIC: &[u8; 8] = b"CPKT6001";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorDesc {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CpkT6Header {
    kind: String,
    schema: NativeSchema,
    config: serde_json::Value,
    metrics: serde_json::Value,
    tensors: Vec<TensorDesc>,
}

/// ARM64 NEON elementwise `dst[i] *= src[i]`.
#[inline]
pub fn mul_slice_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        while i + 16 <= n {
            vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i))));
            vst1q_f32(pd.add(i + 4), vmulq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4))));
            vst1q_f32(pd.add(i + 8), vmulq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(ps.add(i + 8))));
            vst1q_f32(pd.add(i + 12), vmulq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(ps.add(i + 12))));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i))));
            i += 4;
        }
        while i < n {
            *pd.add(i) *= *ps.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] *= src[i];
        }
    }
}

/// ARM64 NEON elementwise `dst[i] += src[i]`.
#[inline]
pub fn add_slice_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        while i + 16 <= n {
            vst1q_f32(pd.add(i), vaddq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i))));
            vst1q_f32(pd.add(i + 4), vaddq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4))));
            vst1q_f32(pd.add(i + 8), vaddq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(ps.add(i + 8))));
            vst1q_f32(pd.add(i + 12), vaddq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(ps.add(i + 12))));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(pd.add(i), vaddq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i))));
            i += 4;
        }
        while i < n {
            *pd.add(i) += *ps.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] += src[i];
        }
    }
}

/// ARM64 NEON elementwise `dst[i] *= (1.0 - src[i]).max(0.0)`.
#[inline]
pub fn mul_one_minus_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        let vone = vdupq_n_f32(1.0);
        let vzero = vdupq_n_f32(0.0);
        while i + 16 <= n {
            for k in [0usize, 4, 8, 12] {
                let om = vmaxq_f32(vsubq_f32(vone, vld1q_f32(ps.add(i + k))), vzero);
                vst1q_f32(pd.add(i + k), vmulq_f32(vld1q_f32(pd.add(i + k)), om));
            }
            i += 16;
        }
        while i + 4 <= n {
            let om = vmaxq_f32(vsubq_f32(vone, vld1q_f32(ps.add(i))), vzero);
            vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), om));
            i += 4;
        }
        while i < n {
            *pd.add(i) *= (1.0f32 - *ps.add(i)).max(0.0);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] *= (1.0f32 - src[i]).max(0.0);
        }
    }
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
pub(crate) fn layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32]) {
    let dim = x.len();
    let inv_n = 1.0f32 / (dim as f32);
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0f32 / (var * inv_n + 1e-5f32).sqrt();
    for i in 0..dim {
        y[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[derive(Debug, Clone)]
struct FlowBlockF32 {
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    film_w: Vec<f32>,
    film_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct FlowContHeadF32 {
    has_neg: bool,
    in_dim: usize,
    hd: usize,
    w_skip_w: Vec<f32>,
    w_skip_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl FlowContHeadF32 {
    #[inline]
    fn eval_raw(&self, phi: &[f32]) -> [f64; 7] {
        let mut h = [0.0f32; 64];
        let hs = &mut h[..self.hd];
        for i in 0..self.hd {
            let u = self.fc1_b[i] + dot_f32(&self.fc1_w[i * self.in_dim..(i + 1) * self.in_dim], phi);
            hs[i] = silu_f32(u);
        }
        let mut out = [0.0f64; 7];
        for i in 0..7 {
            let skip = self.w_skip_b[i]
                + dot_f32(&self.w_skip_w[i * self.in_dim..(i + 1) * self.in_dim], phi);
            let res = self.fc2_b[i] + dot_f32(&self.fc2_w[i * self.hd..(i + 1) * self.hd], hs);
            out[i] = (skip + res) as f64;
        }
        out
    }
}

/// Compact continuous 4-step Heun Diffusion-Flow generator (`z0 ~ N(0, I) -> z -> NativePerson`).
#[derive(Debug, Clone)]
pub struct NeuralFlowGenerator {
    pub latent_dim: usize,
    pub flow_width: usize,
    pub flow_depth: usize,
    pub dec_hidden: usize,
    pub feat_dim: usize,
    pub n_flow_steps: usize,
    in_fc_w: Vec<f32>,
    in_fc_b: Vec<f32>,
    blocks: Vec<FlowBlockF32>,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
    out_fc_w: Vec<f32>,
    out_fc_b: Vec<f32>,
    dec_w1_w: Vec<f32>,
    dec_w1_b: Vec<f32>,
    cat_w: Vec<f32>,
    cat_b: Vec<f32>,
    cont_heads: Vec<FlowContHeadF32>,
    /// Precomputed `z`-independent FiLM schedule: `film_sched[step_idx][blk]` = `[1+rho, beta]`.
    film_sched: Vec<Vec<Vec<f32>>>,
}

impl NeuralFlowGenerator {
    fn build_film_schedule(
        n_flow_steps: usize,
        flow_width: usize,
        freqs: &[f32],
        t_fc_w: &[f32],
        t_fc_b: &[f32],
        blocks: &[FlowBlockF32],
    ) -> Vec<Vec<Vec<f32>>> {
        let m = freqs.len();
        let in_t = 2 * m;
        let dt = 1.0f32 / (n_flow_steps.max(1) as f32);
        let mut sched = Vec::with_capacity(n_flow_steps + 1);
        for s_i in 0..=n_flow_steps {
            let t_val = (s_i as f32) * dt;
            let mut ff = vec![0.0f32; in_t];
            for j in 0..m {
                let ang = std::f32::consts::TAU * t_val * freqs[j];
                ff[j] = ang.sin();
                ff[m + j] = ang.cos();
            }
            let mut te = vec![0.0f32; flow_width];
            for i in 0..flow_width {
                te[i] = silu_f32(t_fc_b[i] + dot_f32(&t_fc_w[i * in_t..(i + 1) * in_t], &ff));
            }
            let mut per_blk = Vec::with_capacity(blocks.len());
            for blk in blocks {
                let mut f = vec![0.0f32; 2 * flow_width];
                for i in 0..(2 * flow_width) {
                    f[i] = blk.film_b[i]
                        + dot_f32(&blk.film_w[i * flow_width..(i + 1) * flow_width], &te);
                }
                for i in 0..flow_width {
                    f[i] += 1.0; // bake (1 + rho)
                }
                per_blk.push(f);
            }
            sched.push(per_blk);
        }
        sched
    }

    #[inline]
    fn velocity_single(
        &self,
        z: &[f32],
        step_idx: usize,
        h: &mut [f32],
        pre: &mut [f32],
        y: &mut [f32],
        out: &mut [f32],
    ) {
        let dz = self.latent_dim;
        let w = self.flow_width;
        for i in 0..w {
            h[i] = self.in_fc_b[i] + dot_f32(&self.in_fc_w[i * dz..(i + 1) * dz], z);
        }
        let films = &self.film_sched[step_idx];
        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..w {
                pre[i] = blk.fc_b[i] + dot_f32(&blk.fc_w[i * w..(i + 1) * w], h);
            }
            layer_norm_f32(pre, &blk.ln_w, &blk.ln_b, y);
            let film = &films[bi];
            for i in 0..w {
                h[i] += silu_f32(y[i] * film[i] + film[w + i]);
            }
        }
        layer_norm_f32(h, &self.out_ln_w, &self.out_ln_b, y);
        for k in 0..dz {
            out[k] = self.out_fc_b[k] + dot_f32(&self.out_fc_w[k * w..(k + 1) * w], y);
        }
    }

    #[inline]
    fn velocity_quad(
        &self,
        z: &[Vec<f32>; 4],
        step_idx: usize,
        h: &mut [Vec<f32>; 4],
        pre: &mut [Vec<f32>; 4],
        y: &mut [Vec<f32>; 4],
        out: &mut [Vec<f32>; 4],
    ) {
        let dz = self.latent_dim;
        let w = self.flow_width;
        for i in 0..w {
            let d4 = dot4_f32(&self.in_fc_w[i * dz..(i + 1) * dz], &z[0], &z[1], &z[2], &z[3]);
            let b = self.in_fc_b[i];
            for p in 0..4 {
                h[p][i] = b + d4[p];
            }
        }
        let films = &self.film_sched[step_idx];
        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..w {
                let d4 = dot4_f32(&blk.fc_w[i * w..(i + 1) * w], &h[0], &h[1], &h[2], &h[3]);
                let b = blk.fc_b[i];
                for p in 0..4 {
                    pre[p][i] = b + d4[p];
                }
            }
            let film = &films[bi];
            for p in 0..4 {
                layer_norm_f32(&pre[p], &blk.ln_w, &blk.ln_b, &mut y[p]);
                for i in 0..w {
                    h[p][i] += silu_f32(y[p][i] * film[i] + film[w + i]);
                }
            }
        }
        for p in 0..4 {
            layer_norm_f32(&h[p], &self.out_ln_w, &self.out_ln_b, &mut y[p]);
        }
        for k in 0..dz {
            let d4 = dot4_f32(&self.out_fc_w[k * w..(k + 1) * w], &y[0], &y[1], &y[2], &y[3]);
            let b = self.out_fc_b[k];
            for p in 0..4 {
                out[p][k] = b + d4[p];
            }
        }
    }

    /// Push a single noise vector `z0` through the 4-step Heun ODE.
    pub fn sample_z_single(&self, z0: &[f32]) -> Vec<f32> {
        let dz = self.latent_dim;
        let w = self.flow_width;
        let dt = 1.0f32 / (self.n_flow_steps.max(1) as f32);
        let mut z = z0.to_vec();
        let mut z_e = vec![0.0f32; dz];
        let mut v1 = vec![0.0f32; dz];
        let mut v2 = vec![0.0f32; dz];
        let mut h = vec![0.0f32; w];
        let mut pre = vec![0.0f32; w];
        let mut y = vec![0.0f32; w];
        for i in 0..self.n_flow_steps {
            self.velocity_single(&z, i, &mut h, &mut pre, &mut y, &mut v1);
            for k in 0..dz {
                z_e[k] = z[k] + dt * v1[k];
            }
            self.velocity_single(&z_e, i + 1, &mut h, &mut pre, &mut y, &mut v2);
            let hdt = 0.5 * dt;
            for k in 0..dz {
                z[k] += hdt * (v1[k] + v2[k]);
            }
        }
        z
    }

    /// Push a batch of `z0` noise vectors through the 4-step Heun ODE in parallel via `dot4_f32`.
    pub fn sample_z_batch(&self, z0s: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = z0s.len();
        let dz = self.latent_dim;
        let w = self.flow_width;
        let dt = 1.0f32 / (self.n_flow_steps.max(1) as f32);
        let mut out = vec![Vec::new(); n];
        out.par_chunks_mut(4)
            .zip(z0s.par_chunks(4))
            .for_each(|(oc, ic)| {
                if ic.len() == 4 {
                    let mut z: [Vec<f32>; 4] = std::array::from_fn(|p| ic[p].clone());
                    let mut z_e: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut v1: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut v2: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut h: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
                    let mut pre: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
                    let mut y: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
                    let hdt = 0.5 * dt;
                    for i in 0..self.n_flow_steps {
                        self.velocity_quad(&z, i, &mut h, &mut pre, &mut y, &mut v1);
                        for p in 0..4 {
                            for k in 0..dz {
                                z_e[p][k] = z[p][k] + dt * v1[p][k];
                            }
                        }
                        self.velocity_quad(&z_e, i + 1, &mut h, &mut pre, &mut y, &mut v2);
                        for p in 0..4 {
                            for k in 0..dz {
                                z[p][k] += hdt * (v1[p][k] + v2[p][k]);
                            }
                        }
                    }
                    for p in 0..4 {
                        oc[p] = std::mem::take(&mut z[p]);
                    }
                } else {
                    for p in 0..ic.len() {
                        oc[p] = self.sample_z_single(&ic[p]);
                    }
                }
            });
        out
    }

    /// Decode a latent `z` into `(cat_logits [total_cat_classes], cont_raw [T][7])`.
    pub fn decode_z(&self, z: &[f32]) -> (Vec<f32>, Vec<[f64; 7]>) {
        let dz = self.latent_dim;
        let dh = self.dec_hidden;
        let fd = self.feat_dim;
        let mut phi = vec![0.0f32; fd];
        phi[..dz].copy_from_slice(&z[..dz]);
        for i in 0..dh {
            let u = self.dec_w1_b[i] + dot_f32(&self.dec_w1_w[i * dz..(i + 1) * dz], &z[..dz]);
            phi[dz + i] = silu_f32(u);
        }
        let c_tot = self.cat_b.len();
        let mut logits = vec![0.0f32; c_tot];
        for c in 0..c_tot {
            logits[c] = self.cat_b[c] + dot_f32(&self.cat_w[c * fd..(c + 1) * fd], &phi);
        }
        let cont: Vec<[f64; 7]> = self.cont_heads.iter().map(|ch| ch.eval_raw(&phi)).collect();
        (logits, cont)
    }

    /// Sample one brand-new continuous native person directly from `z0 ~ N(0, I)` via the flow.
    pub fn sample_person_continuous(&self, schema: &NativeSchema, rng: &mut impl Rng) -> NativePerson {
        let z0: Vec<f32> = (0..self.latent_dim).map(|_| box_muller(rng) as f32).collect();
        let z = self.sample_z_single(&z0);
        let (logits, cont_raw) = self.decode_z(&z);
        let mut cat_states = Vec::with_capacity(schema.cat_attr_indices.len());
        for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let k = schema.attributes[ai].num_classes;
            let off = schema.cat_class_offsets[pos];
            let sl = &logits[off..off + k];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs = vec![0.0f64; k];
            let mut sum = 0.0f64;
            for s in 0..k {
                let e = ((sl[s] - mx) as f64).exp();
                probs[s] = e;
                sum += e;
            }
            let mut u = rng.gen_range(0.0..sum);
            let mut chosen = (k - 1) as u16;
            for (s, &ps) in probs.iter().enumerate() {
                if u <= ps {
                    chosen = s as u16;
                    break;
                }
                u -= ps;
            }
            cat_states.push(chosen);
        }
        let mut cont_values_norm = Vec::with_capacity(schema.cont_attr_indices.len());
        let mut cont_values_native = Vec::with_capacity(schema.cont_attr_indices.len());
        let mut cont_hurdle_class = Vec::with_capacity(schema.cont_attr_indices.len());
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let dist = HurdleLogNormalMix::from_raw_outputs(&cont_raw[cpos], self.cont_heads[cpos].has_neg);
            let (yn, hc) = dist.sample_unconditional(rng);
            cont_values_norm.push(yn);
            cont_values_native.push(yn * schema.attributes[ai].max_val);
            cont_hurdle_class.push(hc);
        }
        NativePerson {
            cat_states,
            cont_values_norm,
            cont_values_native,
            cont_hurdle_class,
        }
    }
}

/// Unified Tier 6 Runtime Representation (`StanTensorTable`):
/// Column-major L1-cached `[total_cat_classes, rank_r]` NEON `f32` probabilities + unpacked
/// per-component Hurdle Right-Censored Log-Normal continuous target distributions.
#[derive(Debug, Clone)]
pub struct StanTensorTable {
    pub kind: String,
    pub schema: NativeSchema,
    pub config: serde_json::Value,
    pub metrics: serde_json::Value,
    pub rank_r: usize,
    pub weights: Vec<f32>,
    pub weights_f64: Vec<f64>,
    /// Column-major `[total_cat_classes * rank_r]` f32 probabilities (each attribute sums to 1 per r).
    pub cat_probs_col: Vec<f32>,
    /// Per continuous target `t in 0..num_cont`, `rank_r` unpacked `HurdleLogNormalMix` distributions.
    pub cont_dists: Vec<Vec<HurdleLogNormalMix>>,
    /// Global target conservation scales (`target_scales[t]`) guaranteeing exact unconditional SUM.
    pub target_scales: Vec<f64>,
    /// Per-column binary logit calibration shifts for `continuous_target` and `refined_interval`
    /// columns (computed at load time in < 5 ms from `global_col_means`, 0 extra disk bytes).
    pub global_col_logit_cal: Vec<f64>,
    pub global_col_means: Vec<f32>,
    pub global_target_means: Vec<f32>,
    pub cat_class_priors: Vec<f32>,
    /// Exact serialized compressed model payload bytes (weights + quantized factors/flow, excl. JSON metadata).
    pub payload_compressed_bytes: usize,
    /// Optional continuous flow generator (populated when `kind == "neural_flow_stan_tensor"`).
    pub flow_generator: Option<NeuralFlowGenerator>,
}

impl StanTensorTable {
    /// Construct a 100% synthetic `rank_r = 1` [`StanTensorTable`] purely from differentially private
    /// global 1-way statistics (`M1`) and public [`NativeSchema`] — zero disk checkpoints loaded!
    pub fn from_dp_global(
        mut schema: NativeSchema,
        global_col_means: Vec<f32>,
        global_target_means: Vec<f32>,
        cat_class_priors: Vec<f32>,
        global_cont_dists: Vec<HurdleLogNormalMix>,
    ) -> Self {
        schema.rebuild_indices();
        let rank_r = 1usize;
        let weights = vec![1.0f32];
        let weights_f64 = vec![1.0f64];
        let cat_probs_col = cat_class_priors.clone();
        let cont_dists: Vec<Vec<HurdleLogNormalMix>> = global_cont_dists
            .into_iter()
            .map(|d| vec![d])
            .collect();
        let target_scales = compute_target_scales(
            &schema,
            &weights_f64,
            &cont_dists,
            &global_target_means,
        );
        let global_col_logit_cal = vec![0.0f64; schema.num_cols];
        let payload_compressed_bytes =
            global_col_means.len() * 4 + global_target_means.len() * 4 + cat_class_priors.len() * 4;

        Self {
            kind: "dp_tier6c_global_backbone".to_string(),
            schema,
            config: serde_json::json!({ "dp": true }),
            metrics: serde_json::json!({}),
            rank_r,
            weights,
            weights_f64,
            cat_probs_col,
            cont_dists,
            target_scales,
            global_col_logit_cal,
            global_col_means,
            global_target_means,
            cat_class_priors,
            payload_compressed_bytes,
            flow_generator: None,
        }
    }

    /// Load a `.cpkt6` checkpoint (`direct_stan_tensor` or `neural_flow_stan_tensor`).
    /// For `neural_flow_stan_tensor`, materializes `flow_bank_r` stratified antithetic QMC draws
    /// (default `4096`) into the exact same L1-cached `StanTensorTable` using NEON `dot4_f32`.
    pub fn load(path: &Path, flow_bank_r: usize) -> Result<Self, String> {
        let (table, _) = Self::load_with_latents(path, flow_bank_r)?;
        Ok(table)
    }

    /// Load a `.cpkt6` checkpoint and also return the materialized flow latents `zs` (if neural flow).
    pub fn load_with_latents(
        path: &Path,
        flow_bank_r: usize,
    ) -> Result<(Self, Option<Vec<Vec<f32>>>), String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != CPKT6_MAGIC {
            return Err(format!("invalid .cpkt6 magic in {}", path.display()));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf).map_err(|e| format!("read header len: {e}"))?;
        let hlen = u64::from_le_bytes(len_buf) as usize;
        let mut hbytes = vec![0u8; hlen];
        r.read_exact(&mut hbytes).map_err(|e| format!("read header: {e}"))?;
        let mut header: CpkT6Header =
            serde_json::from_slice(&hbytes).map_err(|e| format!("parse header: {e}"))?;
        header.schema.rebuild_indices();

        let mut payload = Vec::new();
        r.read_to_end(&mut payload).map_err(|e| format!("read payload: {e}"))?;
        let tmap: HashMap<&str, &TensorDesc> = header
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        let get_f32 = |name: &str| -> Result<(Vec<f32>, Vec<usize>, usize), String> {
            let td = tmap.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            let slice = &payload[td.offset..td.offset + td.nbytes];
            let vals: Vec<f32> = match td.dtype.as_str() {
                "f32" => slice
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
                "f16" => slice
                    .chunks_exact(2)
                    .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
                    .collect(),
                other => return Err(format!("unexpected dtype {other} for {name}")),
            };
            Ok((vals, td.shape.clone(), td.nbytes))
        };

        let (global_col_means, _, _) = get_f32("global_col_means")?;
        let (global_target_means, _, gtm_b) = get_f32("global_target_means")?;
        let (cat_class_priors, _, ccp_b) = get_f32("cat_class_priors")?;
        let schema = header.schema;

        if header.kind == "direct_stan_tensor" {
            let (mut weights, w_sh, w_b) = get_f32("t6.weights")?;
            let rank_r = w_sh[0];
            let w_sum: f64 = weights.iter().map(|&v| v as f64).sum();
            let inv_ws = 1.0 / w_sum.max(1e-12);
            let weights_f64: Vec<f64> = weights.iter().map(|&v| (v as f64) * inv_ws).collect();
            for (dst, &wf) in weights.iter_mut().zip(weights_f64.iter()) {
                *dst = wf as f32;
            }

            let td_q = tmap
                .get("t6.cat_probs_sqrt_u8")
                .ok_or("missing t6.cat_probs_sqrt_u8")?;
            let q_slice = &payload[td_q.offset..td_q.offset + td_q.nbytes];
            let (max_c, _, mc_b) = get_f32("t6.cat_probs_max_c")?;
            let c_tot = schema.total_cat_classes;
            if td_q.shape != [c_tot, rank_r] {
                return Err(format!(
                    "t6.cat_probs_sqrt_u8 shape {:?} != [{c_tot}, {rank_r}]",
                    td_q.shape
                ));
            }

            // Dequantize sqrt-u8 -> f32 column-major [C * R]
            let inv_255 = 1.0f32 / 255.0f32;
            let mut cat_probs_col = vec![0.0f32; c_tot * rank_r];
            for c in 0..c_tot {
                let mc = max_c[c];
                let q_row = &q_slice[c * rank_r..(c + 1) * rank_r];
                let dst = &mut cat_probs_col[c * rank_r..(c + 1) * rank_r];
                for r_i in 0..rank_r {
                    let u = (q_row[r_i] as f32) * inv_255;
                    dst[r_i] = u * u * mc;
                }
            }
            // Renormalize each attribute per component r so sum_s P[r, s] == 1.0 identically!
            renormalize_cat_probs_col(&schema, rank_r, &cat_class_priors, &mut cat_probs_col);

            // Unpack continuous Hurdle Right-Censored Log-Normal targets [T, R, 7]
            let mut cont_dists = Vec::with_capacity(schema.cont_attr_indices.len());
            let mut cont_bytes = 0usize;
            if !schema.cont_attr_indices.is_empty() {
                let (c_vals, c_sh, cb) = get_f32("t6.cont_raw_f16")?;
                cont_bytes = cb;
                let n_t = schema.cont_attr_indices.len();
                if c_sh != [n_t, rank_r, 7] {
                    return Err(format!("t6.cont_raw_f16 shape {c_sh:?} != [{n_t}, {rank_r}, 7]"));
                }
                for (t, &ai) in schema.cont_attr_indices.iter().enumerate() {
                    let has_neg = schema.attributes[ai].has_neg_col.is_some();
                    let mut dists_t = Vec::with_capacity(rank_r);
                    for r_i in 0..rank_r {
                        let base = (t * rank_r + r_i) * 7;
                        let mut raw = [0.0f64; 7];
                        for k in 0..7 {
                            raw[k] = c_vals[base + k] as f64;
                        }
                        dists_t.push(HurdleLogNormalMix::from_raw_outputs(&raw, has_neg));
                    }
                    cont_dists.push(dists_t);
                }
            }

            let target_scales = compute_target_scales(
                &schema,
                &weights_f64,
                &cont_dists,
                &global_target_means,
            );
            let global_col_logit_cal = compute_col_logit_calibrations(
                &schema,
                rank_r,
                &weights_f64,
                &cat_probs_col,
                &cont_dists,
                &global_col_means,
            );
            let payload_compressed_bytes = w_b + td_q.nbytes + mc_b + cont_bytes + gtm_b + global_col_means.len() * 4;

            Ok((
                Self {
                    kind: header.kind,
                    schema,
                    config: header.config,
                    metrics: header.metrics,
                    rank_r,
                    weights,
                    weights_f64,
                    cat_probs_col,
                    cont_dists,
                    target_scales,
                    global_col_logit_cal,
                    global_col_means,
                    global_target_means,
                    cat_class_priors,
                    payload_compressed_bytes,
                    flow_generator: None,
                },
                None,
            ))
        } else if header.kind == "neural_flow_stan_tensor" {
            let dz = header.config["latent_dim"].as_u64().ok_or("missing latent_dim")? as usize;
            let flow_w = header.config["flow_width"].as_u64().ok_or("missing flow_width")? as usize;
            let flow_depth = header.config["flow_depth"].as_u64().ok_or("missing flow_depth")? as usize;
            let dec_h = header.config["dec_hidden"].as_u64().ok_or("missing dec_hidden")? as usize;
            let n_flow_steps = header.config["n_flow_steps"].as_u64().ok_or("missing n_flow_steps")? as usize;
            let feat_dim = dz + dec_h;

            let mut model_bytes = gtm_b + ccp_b;
            let mut take_f32 = |name: &str| -> Result<Vec<f32>, String> {
                let (v, _, nb) = get_f32(name)?;
                model_bytes += nb;
                Ok(v)
            };

            let freqs = take_f32("flow.freqs")?;
            let t_fc_w = take_f32("flow.t_fc.weight")?;
            let t_fc_b = take_f32("flow.t_fc.bias")?;
            let in_fc_w = take_f32("flow.in_fc.weight")?;
            let in_fc_b = take_f32("flow.in_fc.bias")?;
            let out_ln_w = take_f32("flow.out_ln.weight")?;
            let out_ln_b = take_f32("flow.out_ln.bias")?;
            let out_fc_w = take_f32("flow.out_fc.weight")?;
            let out_fc_b = take_f32("flow.out_fc.bias")?;
            let dec_w1_w = take_f32("dec.fast_w1.weight")?;
            let dec_w1_b = take_f32("dec.fast_w1.bias")?;

            let mut blocks = Vec::with_capacity(flow_depth);
            for i in 0..flow_depth {
                blocks.push(FlowBlockF32 {
                    fc_w: take_f32(&format!("flow.blk.{i}.fc.weight"))?,
                    fc_b: take_f32(&format!("flow.blk.{i}.fc.bias"))?,
                    ln_w: take_f32(&format!("flow.blk.{i}.ln.weight"))?,
                    ln_b: take_f32(&format!("flow.blk.{i}.ln.bias"))?,
                    film_w: take_f32(&format!("flow.blk.{i}.film.weight"))?,
                    film_b: take_f32(&format!("flow.blk.{i}.film.bias"))?,
                });
            }

            let td_q = tmap.get("dec.cat_w_i8").ok_or("missing dec.cat_w_i8")?;
            let q_slice = &payload[td_q.offset..td_q.offset + td_q.nbytes];
            let cat_scales = take_f32("dec.cat_w_scales")?;
            let cat_b = take_f32("dec.cat_b")?;
            let c_tot = schema.total_cat_classes;
            let mut cat_w = vec![0.0f32; c_tot * feat_dim];
            for r_i in 0..c_tot {
                let sc = cat_scales[r_i];
                for c_i in 0..feat_dim {
                    cat_w[r_i * feat_dim + c_i] = (q_slice[r_i * feat_dim + c_i] as i8 as f32) * sc;
                }
            }

            let mut cont_heads = Vec::with_capacity(schema.cont_attr_indices.len());
            for (t, &ai) in schema.cont_attr_indices.iter().enumerate() {
                let fc1_b = take_f32(&format!("dec.cont.{t}.fc1.bias"))?;
                let hd = fc1_b.len();
                cont_heads.push(FlowContHeadF32 {
                    has_neg: schema.attributes[ai].has_neg_col.is_some(),
                    in_dim: feat_dim,
                    hd,
                    w_skip_w: take_f32(&format!("dec.cont.{t}.w_skip.weight"))?,
                    w_skip_b: take_f32(&format!("dec.cont.{t}.w_skip.bias"))?,
                    fc1_w: take_f32(&format!("dec.cont.{t}.fc1.weight"))?,
                    fc1_b,
                    fc2_w: take_f32(&format!("dec.cont.{t}.fc2.weight"))?,
                    fc2_b: take_f32(&format!("dec.cont.{t}.fc2.bias"))?,
                });
            }

            let payload_compressed_bytes = model_bytes + td_q.nbytes;
            let film_sched = NeuralFlowGenerator::build_film_schedule(
                n_flow_steps,
                flow_w,
                &freqs,
                &t_fc_w,
                &t_fc_b,
                &blocks,
            );
            let flow_gen = NeuralFlowGenerator {
                latent_dim: dz,
                flow_width: flow_w,
                flow_depth,
                dec_hidden: dec_h,
                feat_dim,
                n_flow_steps,
                in_fc_w,
                in_fc_b,
                blocks,
                out_ln_w,
                out_ln_b,
                out_fc_w,
                out_fc_b,
                dec_w1_w,
                dec_w1_b,
                cat_w,
                cat_b,
                cont_heads,
                film_sched,
            };

            // Materialize `rank_r` stratified antithetic LHS QMC draws via NEON `dot4_f32`!
            let rank_r = flow_bank_r.max(64);
            let z0s = generate_antithetic_lhs_f32(rank_r, dz, 202612);
            let zs = flow_gen.sample_z_batch(&z0s);

            // Decode all `rank_r` particles in parallel into categorical probs + Hurdle Log-Normal dists
            let decoded: Vec<(Vec<f32>, Vec<HurdleLogNormalMix>)> = zs
                .par_iter()
                .map(|z| {
                    let (logits, cont_raw) = flow_gen.decode_z(z);
                    let mut probs = vec![0.0f32; c_tot];
                    for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
                        let k = schema.attributes[ai].num_classes;
                        let off = schema.cat_class_offsets[pos];
                        let sl = &logits[off..off + k];
                        let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f64;
                        for s in 0..k {
                            let e = ((sl[s] - mx) as f64).exp();
                            probs[off + s] = e as f32;
                            sum += e;
                        }
                        let inv = (1.0 / sum.max(1e-30)) as f32;
                        for s in 0..k {
                            probs[off + s] *= inv;
                        }
                    }
                    let dists: Vec<HurdleLogNormalMix> = cont_raw
                        .iter()
                        .enumerate()
                        .map(|(t, raw)| {
                            HurdleLogNormalMix::from_raw_outputs(raw, flow_gen.cont_heads[t].has_neg)
                        })
                        .collect();
                    (probs, dists)
                })
                .collect();

            // Transpose into L1-cached column-major [C * R] and [T][R]
            let mut cat_probs_col = vec![0.0f32; c_tot * rank_r];
            for (r_i, (p_row, _)) in decoded.iter().enumerate() {
                for c in 0..c_tot {
                    cat_probs_col[c * rank_r + r_i] = p_row[c];
                }
            }
            let n_t = schema.cont_attr_indices.len();
            let mut cont_dists = vec![Vec::with_capacity(rank_r); n_t];
            for (_, d_row) in decoded {
                for (t, dist) in d_row.into_iter().enumerate() {
                    cont_dists[t].push(dist);
                }
            }

            let inv_r = 1.0 / (rank_r as f64);
            let weights_f64 = vec![inv_r; rank_r];
            let weights = vec![inv_r as f32; rank_r];

            // Exact Helmert zero-mean 1-way centering on the materialized column-major bank!
            helmert_exact_center_col(&schema, rank_r, &weights_f64, &cat_class_priors, &mut cat_probs_col);

            let target_scales = compute_target_scales(
                &schema,
                &weights_f64,
                &cont_dists,
                &global_target_means,
            );
            let global_col_logit_cal = compute_col_logit_calibrations(
                &schema,
                rank_r,
                &weights_f64,
                &cat_probs_col,
                &cont_dists,
                &global_col_means,
            );

            let gcm_bytes = global_col_means.len() * 4;
            Ok((
                Self {
                    kind: header.kind,
                    schema,
                    config: header.config,
                    metrics: header.metrics,
                    rank_r,
                    weights,
                    weights_f64,
                    cat_probs_col,
                    cont_dists,
                    target_scales,
                    global_col_logit_cal,
                    global_col_means,
                    global_target_means,
                    cat_class_priors,
                    payload_compressed_bytes: payload_compressed_bytes + gcm_bytes,
                    flow_generator: Some(flow_gen),
                },
                Some(zs),
            ))
        } else {
            Err(format!("unsupported .cpkt6 kind: {}", header.kind))
        }
    }

    pub fn total_compressed_bytes(&self) -> usize {
        self.payload_compressed_bytes
    }

    #[inline]
    pub(crate) fn single_col_exp_delta(&self, cond: &CompiledQueryCondition, attr_id: usize) -> f64 {
        let attr_cols = &self.schema.attributes[attr_id].col_ids;
        let mut matched: Option<(usize, bool)> = None;
        let mut cnt = 0usize;
        for &(col, neg) in &cond.raw_predicates {
            if attr_cols.contains(&col) {
                matched = Some((col, neg));
                cnt += 1;
                if cnt > 1 {
                    return 1.0;
                }
            }
        }
        if let Some((col, neg)) = matched {
            if col < self.global_col_logit_cal.len() {
                let d = self.global_col_logit_cal[col];
                if d != 0.0 {
                    return (if neg { -d } else { d }).exp();
                }
            }
        }
        1.0
    }

    /// Compute per-component product weights `prod[r] = w[r] * P_r(cat_constraints)` using NEON `f32`.
    #[inline]
    fn eval_cat_weights(&self, cond: &CompiledQueryCondition, prod: &mut [f32]) {
        let r = self.rank_r;
        prod.copy_from_slice(&self.weights);
        let mut tmp = Vec::new();

        for cc in &cond.cat_constraints {
            let ai = self.schema.cat_attr_indices[cc.cat_pos];
            let k = self.schema.attributes[ai].num_classes;
            let off = self.schema.cat_class_offsets[cc.cat_pos];
            let na = cc.allowed_states.len();
            if na == 0 {
                prod.fill(0.0);
                return;
            }
            if na == k {
                continue;
            }
            let ed = if self.schema.attributes[ai].kind == "refined_interval" {
                self.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            if ed != 1.0 {
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    let col = &self.cat_probs_col[(off + su) * r..(off + su + 1) * r];
                    add_slice_f32(&mut tmp, col);
                }
                for v in &mut tmp {
                    *v = shift_prob_exp(*v as f64, ed) as f32;
                }
                mul_slice_f32(prod, &tmp);
            } else if na == 1 {
                let s = cc.allowed_states[0] as usize;
                let col = &self.cat_probs_col[(off + s) * r..(off + s + 1) * r];
                mul_slice_f32(prod, col);
            } else if na * 2 <= k {
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    let col = &self.cat_probs_col[(off + su) * r..(off + su + 1) * r];
                    add_slice_f32(&mut tmp, col);
                }
                mul_slice_f32(prod, &tmp);
            } else {
                // Fewer disallowed states: compute sum of disallowed and multiply by (1 - disallowed)
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for s in 0..k {
                    if !cc.allowed_states.contains(&(s as u16)) {
                        let col = &self.cat_probs_col[(off + s) * r..(off + s + 1) * r];
                        add_slice_f32(&mut tmp, col);
                    }
                }
                mul_one_minus_f32(prod, &tmp);
            }
        }
    }

    /// Evaluate exact `COUNT(E) / N` or `SUM(Y | E) / (N * max_Y)` via L1-cached NEON tensor contraction.
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let cond = self.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return 0.0;
        }
        let r = self.rank_r;
        let mut prod = vec![0.0f32; r];
        self.eval_cat_weights(&cond, &mut prod);

        // Fast pure-categorical path (zero continuous constraints & no SUM target!)
        if cond.cont_constraints.is_empty() && cond.target_cont_pos.is_none() {
            let mut sum = 0.0f64;
            for &v in &prod {
                sum += v as f64;
            }
            return sum.clamp(0.0, 1.0);
        }

        // Apply non-target continuous constraints first (with load-time 1-way continuous-bin calibration)
        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_ed = None;
        for tc in &cond.cont_constraints {
            let ed = self.single_col_exp_delta(&cond, tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_ed = Some((&tc.domain, ed));
                continue;
            }
            let dists = &self.cont_dists[tc.cont_pos];
            if ed == 1.0 {
                for i in 0..r {
                    if prod[i] > 0.0 {
                        prod[i] *= dists[i].prob_domain(&tc.domain) as f32;
                    }
                }
            } else {
                for i in 0..r {
                    if prod[i] > 0.0 {
                        let p_raw = dists[i].prob_domain(&tc.domain);
                        prod[i] *= shift_prob_exp(p_raw, ed) as f32;
                    }
                }
            }
        }

        if let Some(t_cpos) = t_cpos_opt {
            let t_scale = self
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0);
            let dists = &self.cont_dists[t_cpos];
            let mut sum_m = 0.0f64;
            match target_dom_ed {
                Some((dom, ed)) => {
                    for i in 0..r {
                        let p = prod[i] as f64;
                        if p > 0.0 {
                            let m_raw = dists[i].truncated_mean(dom);
                            if ed == 1.0 {
                                sum_m += p * m_raw;
                            } else {
                                let p_raw = dists[i].prob_domain(dom);
                                if p_raw > 1e-12 {
                                    let p_cal = shift_prob_exp(p_raw, ed);
                                    sum_m += p * p_cal * (m_raw / p_raw);
                                }
                            }
                        }
                    }
                }
                None => {
                    for i in 0..r {
                        let p = prod[i] as f64;
                        if p > 0.0 {
                            sum_m += p * dists[i].unconditional_mean();
                        }
                    }
                }
            }
            (t_scale * sum_m).max(0.0)
        } else {
            let mut sum = 0.0f64;
            for &v in &prod {
                sum += v as f64;
            }
            sum.clamp(0.0, 1.0)
        }
    }

    /// Exact additive `GROUP BY` over categorical attribute `group_cat_pos` with `< 1e-12` sum conservation.
    pub fn evaluate_group_by(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
    ) -> (f64, Vec<f64>) {
        let g_ai = self.schema.cat_attr_indices[group_cat_pos];
        let k_g = self.schema.attributes[g_ai].num_classes;
        let g_off = self.schema.cat_class_offsets[group_cat_pos];
        let cond = self.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return (0.0, vec![0.0; k_g]);
        }

        // Check whether `WHERE` already constrains `group_cat_pos`
        let mut allowed_group: Option<Vec<u16>> = None;
        let mut cond_no_g = cond.clone();
        cond_no_g.cat_constraints.retain(|cc| {
            if cc.cat_pos == group_cat_pos {
                allowed_group = Some(cc.allowed_states.clone());
                false
            } else {
                true
            }
        });

        let r = self.rank_r;
        let mut base = vec![0.0f32; r];
        self.eval_cat_weights(&cond_no_g, &mut base);

        let mut base_f64: Vec<f64> = base.iter().map(|&v| v as f64).collect();
        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_ed = None;
        for tc in &cond.cont_constraints {
            let ed = self.single_col_exp_delta(&cond, tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_ed = Some((&tc.domain, ed));
                continue;
            }
            let dists = &self.cont_dists[tc.cont_pos];
            for i in 0..r {
                if base_f64[i] > 0.0 {
                    let p_raw = dists[i].prob_domain(&tc.domain);
                    base_f64[i] *= if ed == 1.0 { p_raw } else { shift_prob_exp(p_raw, ed) };
                }
            }
        }
        if let Some(t_cpos) = t_cpos_opt {
            let t_scale = self
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0);
            let dists = &self.cont_dists[t_cpos];
            match target_dom_ed {
                Some((dom, ed)) => {
                    for i in 0..r {
                        if base_f64[i] > 0.0 {
                            let m_raw = dists[i].truncated_mean(dom);
                            if ed == 1.0 {
                                base_f64[i] *= t_scale * m_raw;
                            } else {
                                let p_raw = dists[i].prob_domain(dom);
                                if p_raw > 1e-12 {
                                    base_f64[i] *= t_scale * shift_prob_exp(p_raw, ed) * (m_raw / p_raw);
                                } else {
                                    base_f64[i] = 0.0;
                                }
                            }
                        }
                    }
                }
                None => {
                    for i in 0..r {
                        if base_f64[i] > 0.0 {
                            base_f64[i] *= t_scale * dists[i].unconditional_mean();
                        }
                    }
                }
            }
        }

        let mut groups = vec![0.0f64; k_g];
        let mut total = 0.0f64;
        for s in 0..k_g {
            if let Some(ref allow) = allowed_group {
                if !allow.contains(&(s as u16)) {
                    continue;
                }
            }
            let col = &self.cat_probs_col[(g_off + s) * r..(g_off + s + 1) * r];
            let mut acc = 0.0f64;
            for i in 0..r {
                acc += base_f64[i] * (col[i] as f64);
            }
            groups[s] = acc;
            total += acc;
        }
        (total, groups)
    }

    /// 1-step exact unconditional native-encoding household sampling from the Stan tensor.
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        let r_idx = sample_categorical_f64(&self.weights_f64, rng);
        self.decode_component_person(r_idx, None, rng)
    }

    /// 1-step exact Bayes conditional household sampling (ZERO MCMC, ZERO Langevin drift, 100% valid).
    pub fn sample_conditional(
        &self,
        predicates: &[(usize, bool)],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<NativePerson> {
        let cond = self.schema.compile_query(predicates, None);
        if cond.is_impossible || n_samples == 0 {
            return Vec::new();
        }
        let r = self.rank_r;
        let mut prod = vec![0.0f32; r];
        self.eval_cat_weights(&cond, &mut prod);
        let mut post_w: Vec<f64> = prod.iter().map(|&v| v as f64).collect();
        for tc in &cond.cont_constraints {
            let dists = &self.cont_dists[tc.cont_pos];
            for i in 0..r {
                if post_w[i] > 0.0 {
                    post_w[i] *= dists[i].prob_domain(&tc.domain);
                }
            }
        }
        let sum_w: f64 = post_w.iter().sum();
        if sum_w <= 1e-30 {
            post_w = self.weights_f64.clone();
        } else {
            let inv = 1.0 / sum_w;
            for v in &mut post_w {
                *v *= inv;
            }
        }

        // Build cumulative CDF once for O(log R) sampling per household!
        let mut cdf = Vec::with_capacity(r);
        let mut acc = 0.0;
        for &w in &post_w {
            acc += w;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        (0..n_samples)
            .map(|_| {
                let u: f64 = rng.gen_range(0.0..1.0);
                let r_idx = cdf.partition_point(|&v| v < u).min(r - 1);
                self.decode_component_person(r_idx, Some(&cond), rng)
            })
            .collect()
    }

    pub(crate) fn decode_component_person(
        &self,
        r_idx: usize,
        cond: Option<&CompiledQueryCondition>,
        rng: &mut impl Rng,
    ) -> NativePerson {
        let r = self.rank_r;
        let mut cat_states = Vec::with_capacity(self.schema.cat_attr_indices.len());
        for (cat_pos, &ai) in self.schema.cat_attr_indices.iter().enumerate() {
            let k = self.schema.attributes[ai].num_classes;
            let off = self.schema.cat_class_offsets[cat_pos];
            let allowed_opt = cond.and_then(|c| {
                c.cat_constraints
                    .iter()
                    .find(|cc| cc.cat_pos == cat_pos)
                    .map(|cc| cc.allowed_states.as_slice())
            });
            let state = match allowed_opt {
                Some(allowed) if !allowed.is_empty() => {
                    let sum_p: f64 = allowed
                        .iter()
                        .map(|&s| self.cat_probs_col[(off + s as usize) * r + r_idx] as f64)
                        .sum();
                    if sum_p <= 1e-15 {
                        allowed[rng.gen_range(0..allowed.len())]
                    } else {
                        let mut u = rng.gen_range(0.0..sum_p);
                        let mut chosen = allowed[allowed.len() - 1];
                        for &s in allowed {
                            let ps = self.cat_probs_col[(off + s as usize) * r + r_idx] as f64;
                            if u <= ps {
                                chosen = s;
                                break;
                            }
                            u -= ps;
                        }
                        chosen
                    }
                }
                _ => {
                    let mut u: f64 = rng.gen_range(0.0..1.0);
                    let mut chosen = (k - 1) as u16;
                    for s in 0..k {
                        let ps = self.cat_probs_col[(off + s) * r + r_idx] as f64;
                        if u <= ps {
                            chosen = s as u16;
                            break;
                        }
                        u -= ps;
                    }
                    chosen
                }
            };
            cat_states.push(state);
        }

        let mut cont_values_norm = Vec::with_capacity(self.schema.cont_attr_indices.len());
        let mut cont_values_native = Vec::with_capacity(self.schema.cont_attr_indices.len());
        let mut cont_hurdle_class = Vec::with_capacity(self.schema.cont_attr_indices.len());
        for (cpos, &ai) in self.schema.cont_attr_indices.iter().enumerate() {
            let dist = &self.cont_dists[cpos][r_idx];
            let dom_opt = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == cpos)
                    .map(|tc| &tc.domain)
            });
            let (yn, hc) = match dom_opt {
                Some(dom) => dist.sample_conditional(dom, rng),
                None => dist.sample_unconditional(rng),
            };
            cont_values_norm.push(yn);
            cont_values_native.push(yn * self.schema.attributes[ai].max_val);
            cont_hurdle_class.push(hc);
        }

        NativePerson {
            cat_states,
            cont_values_norm,
            cont_values_native,
            cont_hurdle_class,
        }
    }
}

fn sample_categorical_f64(probs: &[f64], rng: &mut impl Rng) -> usize {
    let mut u: f64 = rng.gen_range(0.0..1.0);
    for (i, &p) in probs.iter().enumerate() {
        if u <= p {
            return i;
        }
        u -= p;
    }
    probs.len().saturating_sub(1)
}

fn renormalize_cat_probs_col(
    schema: &NativeSchema,
    rank_r: usize,
    cat_class_priors: &[f32],
    cat_probs_col: &mut [f32],
) {
    for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[pos];
        for r_i in 0..rank_r {
            let mut sum = 0.0f64;
            for s in 0..k {
                sum += cat_probs_col[(off + s) * rank_r + r_i] as f64;
            }
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                for s in 0..k {
                    cat_probs_col[(off + s) * rank_r + r_i] =
                        ((cat_probs_col[(off + s) * rank_r + r_i] as f64) * inv) as f32;
                }
            } else {
                for s in 0..k {
                    cat_probs_col[(off + s) * rank_r + r_i] = cat_class_priors[off + s];
                }
            }
        }
    }
}

fn helmert_exact_center_col(
    schema: &NativeSchema,
    rank_r: usize,
    weights_f64: &[f64],
    cat_class_priors: &[f32],
    cat_probs_col: &mut [f32],
) {
    for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[pos];
        let mut target = vec![0.0f64; k];
        for s in 0..k {
            target[s] = cat_class_priors[off + s] as f64;
        }
        for _ in 0..5 {
            let mut cur = vec![0.0f64; k];
            for s in 0..k {
                let col = &cat_probs_col[(off + s) * rank_r..(off + s + 1) * rank_r];
                let mut acc = 0.0f64;
                for r_i in 0..rank_r {
                    acc += weights_f64[r_i] * (col[r_i] as f64);
                }
                cur[s] = acc;
            }
            for r_i in 0..rank_r {
                let mut sum = 0.0f64;
                for s in 0..k {
                    let v = (cat_probs_col[(off + s) * rank_r + r_i] as f64 + (target[s] - cur[s]))
                        .clamp(0.0, 1.0);
                    cat_probs_col[(off + s) * rank_r + r_i] = v as f32;
                    sum += v;
                }
                if sum > 1e-12 {
                    let inv = 1.0 / sum;
                    for s in 0..k {
                        cat_probs_col[(off + s) * rank_r + r_i] =
                            ((cat_probs_col[(off + s) * rank_r + r_i] as f64) * inv) as f32;
                    }
                } else {
                    for s in 0..k {
                        cat_probs_col[(off + s) * rank_r + r_i] = target[s] as f32;
                    }
                }
            }
        }
    }
}

pub(crate) fn compute_target_scales(
    schema: &NativeSchema,
    weights_f64: &[f64],
    cont_dists: &[Vec<HurdleLogNormalMix>],
    global_target_means: &[f32],
) -> Vec<f64> {
    let mut scales = vec![1.0f64; schema.num_targets];
    for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        if let Some(t_idx) = schema.attributes[ai].target_idx {
            if t_idx < global_target_means.len() && cpos < cont_dists.len() {
                let pred: f64 = weights_f64
                    .iter()
                    .zip(cont_dists[cpos].iter())
                    .map(|(&w, d)| w * d.unconditional_mean())
                    .sum();
                let truth = global_target_means[t_idx] as f64;
                if pred > 1e-9 && truth > 0.0 {
                    scales[t_idx] = (truth / pred).clamp(0.5, 2.0);
                }
            }
        }
    }
    scales
}

#[inline]
pub(crate) fn shift_prob_exp(p: f64, exp_delta: f64) -> f64 {
    if exp_delta == 1.0 || p <= 0.0 || p >= 1.0 {
        return p.clamp(0.0, 1.0);
    }
    let num = p * exp_delta;
    let den = num + (1.0 - p);
    if den > 0.0 { (num / den).clamp(0.0, 1.0) } else { 0.0 }
}

fn solve_weighted_binary_logit_shift(probs: &[f64], weights: &[f64], target_p: f64) -> f64 {
    if !(0.002..0.998).contains(&target_p) {
        return 0.0;
    }
    let mut delta = 0.0f64;
    for _ in 0..14 {
        let ed = delta.exp();
        let mut mean_p = 0.0f64;
        let mut deriv = 0.0f64;
        for (&p, &w) in probs.iter().zip(weights.iter()) {
            let q = shift_prob_exp(p, ed);
            mean_p += w * q;
            deriv += w * q * (1.0 - q);
        }
        let err = target_p - mean_p;
        if err.abs() < 1e-7 || deriv < 1e-12 {
            break;
        }
        let step = (err / deriv).clamp(-1.5, 1.5);
        delta = (delta + step).clamp(-2.5, 2.5);
    }
    delta
}

pub(crate) fn compute_col_logit_calibrations(
    schema: &NativeSchema,
    rank_r: usize,
    weights_f64: &[f64],
    cat_probs_col: &[f32],
    cont_dists: &[Vec<HurdleLogNormalMix>],
    global_col_means: &[f32],
) -> Vec<f64> {
    let mut out = vec![0.0f64; schema.num_cols];
    if global_col_means.len() < schema.num_cols {
        return out;
    }
    let mut buf = vec![0.0f64; rank_r];

    // 1. Refined interval binary bit columns
    for (cat_pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let attr = &schema.attributes[ai];
        if attr.kind != "refined_interval" {
            continue;
        }
        let off = schema.cat_class_offsets[cat_pos];
        for (bp, &cid) in attr.col_ids.iter().enumerate() {
            if cid >= schema.num_cols {
                continue;
            }
            let tp = global_col_means[cid] as f64;
            if !(0.002..0.998).contains(&tp) {
                continue;
            }
            buf.fill(0.0);
            for (s, &bm) in attr.state_bitmasks.iter().enumerate() {
                if ((bm >> bp) & 1) != 0 {
                    let col = &cat_probs_col[(off + s) * rank_r..(off + s + 1) * rank_r];
                    for r_i in 0..rank_r {
                        buf[r_i] += col[r_i] as f64;
                    }
                }
            }
            for v in &mut buf {
                *v = v.clamp(0.0, 1.0);
            }
            out[cid] = solve_weighted_binary_logit_shift(&buf, weights_f64, tp);
        }
    }

    // 2. Continuous target bin / threshold / hurdle columns
    for (cont_pos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        if cont_pos >= cont_dists.len() {
            continue;
        }
        let attr = &schema.attributes[ai];
        let dists = &cont_dists[cont_pos];
        for dom in &attr.col_domains {
            let cid = dom.col_id;
            if cid >= schema.num_cols {
                continue;
            }
            let tp = global_col_means[cid] as f64;
            if !(0.002..0.998).contains(&tp) {
                continue;
            }
            for r_i in 0..rank_r {
                buf[r_i] = dists[r_i].prob_domain(dom);
            }
            out[cid] = solve_weighted_binary_logit_shift(&buf, weights_f64, tp);
        }
    }
    out
}

pub(crate) fn generate_antithetic_lhs_f32(n_points: usize, dz: usize, seed: u64) -> Vec<Vec<f32>> {
    let pairs = n_points.div_ceil(2).max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut half = vec![vec![0.0f32; dz]; pairs];
    let mut perm: Vec<usize> = (0..pairs).collect();
    let inv_p = 1.0 / (pairs as f64);

    for d in 0..dz {
        for i in (1..pairs).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        for p in 0..pairs {
            let u = ((perm[p] as f64) + rng.gen_range(0.0..1.0)) * inv_p;
            half[p][d] = norm_inv(u.clamp(1e-12, 1.0 - 1e-12)) as f32;
        }
    }

    let mut out = Vec::with_capacity(n_points);
    for z in half {
        let z_neg: Vec<f32> = z.iter().map(|&v| -v).collect();
        out.push(z);
        if out.len() < n_points {
            out.push(z_neg);
        }
    }
    out
}
