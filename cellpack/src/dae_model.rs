use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::native_schema::{
    CompiledQueryCondition, HurdleLogNormalMix, NativePerson, NativeSchema, TargetColDomain,
    sigmoid_f64,
};

const CPKDAE_MAGIC: &[u8; 8] = b"CPKDAE01";
const CPKLAT_MAGIC: &[u8; 8] = b"CPKLAT01";
const LN_EPS: f64 = 1e-5;
const LOG_2PI: f64 = 1.8378770664093453;

/// Exact IEEE-754 binary16 (f16) to f32 decoder (zero external crate dependencies).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaeModelConfig {
    pub latent_dim: usize,
    pub dec_hidden: usize,
    pub cont_hidden: usize,
    pub cont_mix_k: usize,
    pub enc_tok_dim: usize,
    pub enc_width: usize,
    pub enc_depth: usize,
    pub enc_heads: usize,
    pub time_dim: usize,
    pub fourier_scale: f64,
    pub beta_min: f64,
    pub beta_max: f64,
    pub s_eps: f64,
    pub gamma: f64,
    pub langevin_steps: usize,
    pub langevin_dt: f64,
    pub pf_ode_steps: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorDesc {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

fn default_trunk_kind() -> String {
    "resmlp_2layer".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct TrunkKindProbe {
    #[serde(default = "default_trunk_kind")]
    trunk_kind: String,
}

#[derive(Debug, Clone, Deserialize)]
struct CpkDaeHeaderTrunkProbe {
    config: TrunkKindProbe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CpkDaeHeader {
    schema: NativeSchema,
    config: DaeModelConfig,
    metrics: serde_json::Value,
    tensors: Vec<TensorDesc>,
}

/// ARM64 NEON-accelerated `f32` dot product (4 independent FMA accumulators), with portable fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        while i + 4 <= n {
            acc = vfmaq_f32(acc, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut it_a = a.chunks_exact(4);
        let mut it_b = b.chunks_exact(4);
        for (ca, cb) in it_a.by_ref().zip(it_b.by_ref()) {
            acc0 += ca[0] * cb[0];
            acc1 += ca[1] * cb[1];
            acc2 += ca[2] * cb[2];
            acc3 += ca[3] * cb[3];
        }
        let mut sum = (acc0 + acc1) + (acc2 + acc3);
        for (&va, &vb) in it_a.remainder().iter().zip(it_b.remainder().iter()) {
            sum += va * vb;
        }
        sum
    }
}

/// Register-blocked 4-vector NEON `f32` dot product: computes `[w.x0, w.x1, w.x2, w.x3]`
/// loading each element of `w` once across 4 sigma points.
#[inline]
pub fn dot4_f32(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    let n = w.len();
    debug_assert_eq!(x0.len(), n);
    debug_assert_eq!(x1.len(), n);
    debug_assert_eq!(x2.len(), n);
    debug_assert_eq!(x3.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let pw = w.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let p2 = x2.as_ptr();
        let p3 = x3.as_ptr();
        while i + 4 <= n {
            let vw = vld1q_f32(pw.add(i));
            a0 = vfmaq_f32(a0, vw, vld1q_f32(p0.add(i)));
            a1 = vfmaq_f32(a1, vw, vld1q_f32(p1.add(i)));
            a2 = vfmaq_f32(a2, vw, vld1q_f32(p2.add(i)));
            a3 = vfmaq_f32(a3, vw, vld1q_f32(p3.add(i)));
            i += 4;
        }
        let mut s0 = vaddvq_f32(a0);
        let mut s1 = vaddvq_f32(a1);
        let mut s2 = vaddvq_f32(a2);
        let mut s3 = vaddvq_f32(a3);
        while i < n {
            let wv = *pw.add(i);
            s0 += wv * *p0.add(i);
            s1 += wv * *p1.add(i);
            s2 += wv * *p2.add(i);
            s3 += wv * *p3.add(i);
            i += 1;
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        [
            dot_f32(w, x0),
            dot_f32(w, x1),
            dot_f32(w, x2),
            dot_f32(w, x3),
        ]
    }
}

/// NEON-accelerated `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(y.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let va = vdupq_n_f32(alpha);
        let px = x.as_ptr();
        let py = y.as_mut_ptr();
        while i + 16 <= n {
            vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), vld1q_f32(px.add(i)), va));
            vst1q_f32(py.add(i + 4), vfmaq_f32(vld1q_f32(py.add(i + 4)), vld1q_f32(px.add(i + 4)), va));
            vst1q_f32(py.add(i + 8), vfmaq_f32(vld1q_f32(py.add(i + 8)), vld1q_f32(px.add(i + 8)), va));
            vst1q_f32(py.add(i + 12), vfmaq_f32(vld1q_f32(py.add(i + 12)), vld1q_f32(px.add(i + 12)), va));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), vld1q_f32(px.add(i)), va));
            i += 4;
        }
        while i < n {
            *py.add(i) += alpha * *px.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            y[i] += alpha * x[i];
        }
    }
}

/// NEON-accelerated `y[i] += a[i] * b[i]`.
#[inline]
pub fn fma_vec_f32(a: &[f32], b: &[f32], y: &mut [f32]) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(y.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let py = y.as_mut_ptr();
        while i + 16 <= n {
            vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
            vst1q_f32(py.add(i + 4), vfmaq_f32(vld1q_f32(py.add(i + 4)), vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4))));
            vst1q_f32(py.add(i + 8), vfmaq_f32(vld1q_f32(py.add(i + 8)), vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8))));
            vst1q_f32(py.add(i + 12), vfmaq_f32(vld1q_f32(py.add(i + 12)), vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12))));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
            i += 4;
        }
        while i < n {
            *py.add(i) += *pa.add(i) * *pb.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            y[i] += a[i] * b[i];
        }
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32]) {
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
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Row-major `out_dim * in_dim`.
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub serialized_bytes: usize,
}

impl LinearLayer {
    #[inline]
    pub fn forward(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.out_dim {
            let row = &self.weight[i * self.in_dim..(i + 1) * self.in_dim];
            let mut acc = self.bias[i];
            for k in 0..self.in_dim {
                acc += row[k] * x[k];
            }
            out[i] = acc;
        }
    }

    #[inline]
    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.out_dim];
        self.forward(x, &mut out);
        out
    }

    /// Batched linear tangent propagation: `d_out[d, i] = sum_k W[i, k] * d_in[d, k]` for `d in 0..dz`.
    #[inline]
    pub fn jvp_batch(&self, dz: usize, d_in: &[f64], d_out: &mut [f64]) {
        for d in 0..dz {
            let src = &d_in[d * self.in_dim..(d + 1) * self.in_dim];
            let dst = &mut d_out[d * self.out_dim..(d + 1) * self.out_dim];
            for i in 0..self.out_dim {
                let row = &self.weight[i * self.in_dim..(i + 1) * self.in_dim];
                let mut acc = 0.0;
                for k in 0..self.in_dim {
                    acc += row[k] * src[k];
                }
                dst[i] = acc;
            }
        }
    }

    /// Vector-Jacobian product (backprop): adds `W^T * g_out` into `g_in`.
    #[inline]
    pub fn vjp_add(&self, g_out: &[f64], g_in: &mut [f64]) {
        for i in 0..self.out_dim {
            let gi = g_out[i];
            if gi == 0.0 {
                continue;
            }
            let row = &self.weight[i * self.in_dim..(i + 1) * self.in_dim];
            for k in 0..self.in_dim {
                g_in[k] += gi * row[k];
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerNormParams {
    pub dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub serialized_bytes: usize,
}

impl LayerNormParams {
    /// Forward pass returning `(y, x_hat, inv_std)` for backprop/JVP.
    #[inline]
    pub fn forward_with_cache(&self, x: &[f64], y: &mut [f64], x_hat: &mut [f64]) -> f64 {
        let inv_n = 1.0 / (self.dim as f64);
        let mean: f64 = x.iter().sum::<f64>() * inv_n;
        let mut var = 0.0;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_n + LN_EPS).sqrt();
        for i in 0..self.dim {
            let xh = (x[i] - mean) * inv_std;
            x_hat[i] = xh;
            y[i] = xh * self.weight[i] + self.bias[i];
        }
        inv_std
    }

    #[inline]
    pub fn forward(&self, x: &[f64], y: &mut [f64]) {
        let inv_n = 1.0 / (self.dim as f64);
        let mean: f64 = x.iter().sum::<f64>() * inv_n;
        let mut var = 0.0;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_n + LN_EPS).sqrt();
        for i in 0..self.dim {
            y[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }

    /// Forward-mode JVP of LayerNorm for `dz` tangent vectors simultaneously.
    #[inline]
    pub fn jvp_batch(&self, dz: usize, x_hat: &[f64], inv_std: f64, d_in: &[f64], d_out: &mut [f64]) {
        let dim = self.dim;
        let inv_n = 1.0 / (dim as f64);
        for d in 0..dz {
            let src = &d_in[d * dim..(d + 1) * dim];
            let dst = &mut d_out[d * dim..(d + 1) * dim];
            let mut mean_dx = 0.0;
            let mut dot_xh = 0.0;
            for i in 0..dim {
                mean_dx += src[i];
                dot_xh += src[i] * x_hat[i];
            }
            mean_dx *= inv_n;
            dot_xh *= inv_n;
            for i in 0..dim {
                let d_xh = (src[i] - mean_dx - x_hat[i] * dot_xh) * inv_std;
                dst[i] = d_xh * self.weight[i];
            }
        }
    }

    /// Reverse-mode VJP of LayerNorm.
    #[inline]
    pub fn vjp(&self, x_hat: &[f64], inv_std: f64, g_out: &[f64], g_in: &mut [f64]) {
        let dim = self.dim;
        let inv_n = 1.0 / (dim as f64);
        let mut sum_gw = 0.0;
        let mut sum_gwx = 0.0;
        for i in 0..dim {
            let gw = g_out[i] * self.weight[i];
            sum_gw += gw;
            sum_gwx += gw * x_hat[i];
        }
        for i in 0..dim {
            let gw = g_out[i] * self.weight[i];
            g_in[i] = (gw - inv_n * sum_gw - inv_n * x_hat[i] * sum_gwx) * inv_std;
        }
    }
}

#[inline]
fn silu_val_deriv(x: f64) -> (f64, f64) {
    let s = sigmoid_f64(x);
    (x * s, s * (1.0 + x * (1.0 - s)))
}

#[derive(Debug, Clone)]
pub struct ContHeadParams {
    pub has_neg: bool,
    pub w_skip: LinearLayer,
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
    w_skip_w_f32: Vec<f32>,
    w_skip_b_f32: Vec<f32>,
    fc1_w_f32: Vec<f32>,
    fc1_b_f32: Vec<f32>,
    fc2_w_f32: Vec<f32>,
    fc2_b_f32: Vec<f32>,
}

impl ContHeadParams {
    fn from_layers(has_neg: bool, w_skip: LinearLayer, fc1: LinearLayer, fc2: LinearLayer) -> Self {
        let w_skip_w_f32 = w_skip.weight.iter().map(|&v| v as f32).collect();
        let w_skip_b_f32 = w_skip.bias.iter().map(|&v| v as f32).collect();
        let fc1_w_f32 = fc1.weight.iter().map(|&v| v as f32).collect();
        let fc1_b_f32 = fc1.bias.iter().map(|&v| v as f32).collect();
        let fc2_w_f32 = fc2.weight.iter().map(|&v| v as f32).collect();
        let fc2_b_f32 = fc2.bias.iter().map(|&v| v as f32).collect();
        Self {
            has_neg,
            w_skip,
            fc1,
            fc2,
            w_skip_w_f32,
            w_skip_b_f32,
            fc1_w_f32,
            fc1_b_f32,
            fc2_w_f32,
            fc2_b_f32,
        }
    }

    #[inline]
    pub fn eval_raw(&self, phi: &[f64]) -> [f64; 7] {
        let mut out = [0.0f64; 7];
        self.w_skip.forward(phi, &mut out);
        let hd = self.fc1.out_dim;
        debug_assert!(hd <= 128);
        let mut h_buf = [0.0f64; 128];
        let h = &mut h_buf[..hd];
        self.fc1.forward(phi, h);
        for v in h.iter_mut() {
            *v = *v * sigmoid_f64(*v);
        }
        let mut res = [0.0f64; 7];
        self.fc2.forward(h, &mut res);
        for i in 0..7 {
            out[i] += res[i];
        }
        out
    }

    #[inline]
    pub fn eval_raw_f32(&self, phi: &[f32]) -> [f64; 7] {
        let in_d = self.w_skip.in_dim;
        let hd = self.fc1.out_dim;
        debug_assert!(hd <= 128);
        let mut h_buf = [0.0f32; 128];
        let h = &mut h_buf[..hd];
        for i in 0..hd {
            let u = self.fc1_b_f32[i] + dot_f32(&self.fc1_w_f32[i * in_d..(i + 1) * in_d], phi);
            h[i] = silu_f32(u);
        }
        let mut out = [0.0f64; 7];
        for i in 0..7 {
            let skip = self.w_skip_b_f32[i]
                + dot_f32(&self.w_skip_w_f32[i * in_d..(i + 1) * in_d], phi);
            let res = self.fc2_b_f32[i] + dot_f32(&self.fc2_w_f32[i * hd..(i + 1) * hd], h);
            out[i] = (skip + res) as f64;
        }
        out
    }

    #[inline]
    pub fn eval_dist(&self, phi: &[f64]) -> HurdleLogNormalMix {
        let out = self.eval_raw(phi);
        HurdleLogNormalMix::from_raw_outputs(&out, self.has_neg)
    }

    #[inline]
    pub fn eval_dist_f32(&self, phi: &[f32]) -> HurdleLogNormalMix {
        let out = self.eval_raw_f32(phi);
        HurdleLogNormalMix::from_raw_outputs(&out, self.has_neg)
    }

    /// Backprop gradient `g_out` (`[f64; 7]`) into `g_phi`.
    pub fn vjp_add(&self, phi: &[f64], g_out: &[f64; 7], g_phi: &mut [f64]) {
        self.w_skip.vjp_add(g_out, g_phi);
        let mut pre = vec![0.0; self.fc1.out_dim];
        self.fc1.forward(phi, &mut pre);
        let mut g_h = vec![0.0; self.fc1.out_dim];
        self.fc2.vjp_add(g_out, &mut g_h);
        for j in 0..pre.len() {
            let (_, dy) = silu_val_deriv(pre[j]);
            g_h[j] *= dy;
        }
        self.fc1.vjp_add(&g_h, g_phi);
    }

    pub fn serialized_bytes(&self) -> usize {
        self.w_skip.serialized_bytes + self.fc1.serialized_bytes + self.fc2.serialized_bytes
    }
}

/// Decoder latent trunk weights supporting both legacy 2-layer ResMLP and fast 1-layer residual skip.
#[derive(Debug, Clone)]
pub enum TrunkWeights {
    ResMlp2Layer {
        in_proj: LinearLayer,
        ln1: LayerNormParams,
        res_fc1: LinearLayer,
        res_fc2: LinearLayer,
        ln2: LayerNormParams,
        in_proj_w_f32: Vec<f32>,
        in_proj_b_f32: Vec<f32>,
        ln1_w_f32: Vec<f32>,
        ln1_b_f32: Vec<f32>,
        res_fc1_w_f32: Vec<f32>,
        res_fc1_b_f32: Vec<f32>,
        res_fc2_w_f32: Vec<f32>,
        res_fc2_b_f32: Vec<f32>,
        ln2_w_f32: Vec<f32>,
        ln2_b_f32: Vec<f32>,
    },
    FastSkip1Layer {
        w1_f32: Vec<f32>,
        b1_f32: Vec<f32>,
        hidden_dim: usize,
        serialized_bytes: usize,
    },
}

/// Shared coordinate-separable native-attribute decoder `p_psi(x | z)`.
#[derive(Debug, Clone)]
pub struct NativeDecoder {
    pub latent_dim: usize,
    /// Feature dimension `feat_dim` consumed by categorical & continuous heads
    /// (`dec_hidden` for `resmlp_2layer`, or `latent_dim + fast_hidden` for `fast_skip_1layer`).
    pub hidden_dim: usize,
    pub total_cat_classes: usize,
    pub trunk: TrunkWeights,
    /// Dequantized categorical weights (`total_cat_classes * hidden_dim`, exact i8*scale values).
    pub cat_w: Vec<f64>,
    pub cat_b: Vec<f64>,
    pub cat_w_f32: Vec<f32>,
    pub cat_b_f32: Vec<f32>,
    pub cat_serialized_bytes: usize,
    pub cont_heads: Vec<ContHeadParams>,
}

impl NativeDecoder {
    pub fn trunk_kind(&self) -> &'static str {
        match &self.trunk {
            TrunkWeights::ResMlp2Layer { .. } => "resmlp_2layer",
            TrunkWeights::FastSkip1Layer { .. } => "fast_skip_1layer",
        }
    }

    pub fn compressed_bytes(&self) -> usize {
        let trunk = match &self.trunk {
            TrunkWeights::ResMlp2Layer {
                in_proj,
                ln1,
                res_fc1,
                res_fc2,
                ln2,
                ..
            } => {
                in_proj.serialized_bytes
                    + ln1.serialized_bytes
                    + res_fc1.serialized_bytes
                    + res_fc2.serialized_bytes
                    + ln2.serialized_bytes
            }
            TrunkWeights::FastSkip1Layer {
                serialized_bytes, ..
            } => *serialized_bytes,
        };
        let cont: usize = self.cont_heads.iter().map(|h| h.serialized_bytes()).sum();
        trunk + self.cat_serialized_bytes + cont
    }

    /// Evaluate shared latent trunk `phi(z) in R^{feat_dim}` in `f64` (zero heap allocations for `feat_dim <= 256`).
    #[inline]
    pub fn eval_trunk(&self, z: &[f64], out_phi: &mut [f64]) {
        match &self.trunk {
            TrunkWeights::ResMlp2Layer {
                in_proj,
                ln1,
                res_fc1,
                res_fc2,
                ln2,
                ..
            } => {
                let h_dim = self.hidden_dim;
                debug_assert!(h_dim <= 256);
                let mut buf1 = [0.0f64; 256];
                let mut h = [0.0f64; 256];
                let mut r1 = [0.0f64; 256];
                let mut r2 = [0.0f64; 256];

                let b1 = &mut buf1[..h_dim];
                let hs = &mut h[..h_dim];
                let r1s = &mut r1[..h_dim];
                let r2s = &mut r2[..h_dim];

                in_proj.forward(z, b1);
                ln1.forward(b1, hs);
                for v in hs.iter_mut() {
                    *v = *v * sigmoid_f64(*v);
                }
                res_fc1.forward(hs, r1s);
                for v in r1s.iter_mut() {
                    *v = *v * sigmoid_f64(*v);
                }
                res_fc2.forward(r1s, r2s);
                for i in 0..h_dim {
                    r2s[i] += hs[i];
                }
                ln2.forward(r2s, out_phi);
            }
            TrunkWeights::FastSkip1Layer {
                w1_f32,
                b1_f32,
                hidden_dim,
                ..
            } => {
                let d = self.latent_dim;
                let m = *hidden_dim;
                out_phi[..d].copy_from_slice(&z[..d]);
                for i in 0..m {
                    let row = &w1_f32[i * d..(i + 1) * d];
                    let mut acc = b1_f32[i] as f64;
                    for k in 0..d {
                        acc += (row[k] as f64) * z[k];
                    }
                    out_phi[d + i] = acc * sigmoid_f64(acc);
                }
            }
        }
    }

    /// Zero-allocation SIMD `f32` latent trunk evaluation `phi(z) in R^{feat_dim}`.
    #[inline]
    pub fn eval_trunk_f32(&self, z: &[f32], out_phi: &mut [f32]) {
        match &self.trunk {
            TrunkWeights::FastSkip1Layer {
                w1_f32,
                b1_f32,
                hidden_dim,
                ..
            } => {
                let d = self.latent_dim;
                let m = *hidden_dim;
                out_phi[..d].copy_from_slice(&z[..d]);
                for i in 0..m {
                    let u = b1_f32[i] + dot_f32(&w1_f32[i * d..(i + 1) * d], &z[..d]);
                    out_phi[d + i] = silu_f32(u);
                }
            }
            TrunkWeights::ResMlp2Layer {
                in_proj_w_f32,
                in_proj_b_f32,
                ln1_w_f32,
                ln1_b_f32,
                res_fc1_w_f32,
                res_fc1_b_f32,
                res_fc2_w_f32,
                res_fc2_b_f32,
                ln2_w_f32,
                ln2_b_f32,
                ..
            } => {
                let d = self.latent_dim;
                let h_dim = self.hidden_dim;
                debug_assert!(h_dim <= 256);
                let mut buf1 = [0.0f32; 256];
                let mut h = [0.0f32; 256];
                let mut r1 = [0.0f32; 256];
                let mut r2 = [0.0f32; 256];
                let b1 = &mut buf1[..h_dim];
                let hs = &mut h[..h_dim];
                let r1s = &mut r1[..h_dim];
                let r2s = &mut r2[..h_dim];
                for i in 0..h_dim {
                    b1[i] = in_proj_b_f32[i] + dot_f32(&in_proj_w_f32[i * d..(i + 1) * d], &z[..d]);
                }
                layer_norm_f32(b1, ln1_w_f32, ln1_b_f32, hs);
                for v in hs.iter_mut() {
                    *v = silu_f32(*v);
                }
                for i in 0..h_dim {
                    let u = res_fc1_b_f32[i]
                        + dot_f32(&res_fc1_w_f32[i * h_dim..(i + 1) * h_dim], hs);
                    r1s[i] = silu_f32(u);
                }
                for i in 0..h_dim {
                    r2s[i] = res_fc2_b_f32[i]
                        + dot_f32(&res_fc2_w_f32[i * h_dim..(i + 1) * h_dim], r1s)
                        + hs[i];
                }
                layer_norm_f32(r2s, ln2_w_f32, ln2_b_f32, out_phi);
            }
        }
    }

    /// Batched 4-sigma-point NEON trunk evaluation: computes `out_phis[s * feat_dim .. (s+1) * feat_dim]`
    /// for all `s in 0..s_pts`, loading each row of `W1` once per 4 sigma points for `FastSkip1Layer`.
    #[inline]
    pub fn eval_trunk_f32_batch(&self, z_batch: &[f32], out_phis: &mut [f32], s_pts: usize) {
        let d = self.latent_dim;
        let h_dim = self.hidden_dim;
        match &self.trunk {
            TrunkWeights::FastSkip1Layer {
                w1_f32,
                b1_f32,
                hidden_dim,
                ..
            } => {
                let m = *hidden_dim;
                let mut s = 0usize;
                while s + 4 <= s_pts {
                    let z0 = &z_batch[s * d..(s + 1) * d];
                    let z1 = &z_batch[(s + 1) * d..(s + 2) * d];
                    let z2 = &z_batch[(s + 2) * d..(s + 3) * d];
                    let z3 = &z_batch[(s + 3) * d..(s + 4) * d];
                    let o0 = s * h_dim;
                    let o1 = (s + 1) * h_dim;
                    let o2 = (s + 2) * h_dim;
                    let o3 = (s + 3) * h_dim;
                    out_phis[o0..o0 + d].copy_from_slice(z0);
                    out_phis[o1..o1 + d].copy_from_slice(z1);
                    out_phis[o2..o2 + d].copy_from_slice(z2);
                    out_phis[o3..o3 + d].copy_from_slice(z3);
                    for i in 0..m {
                        let w_row = &w1_f32[i * d..(i + 1) * d];
                        let b = b1_f32[i];
                        let dots = dot4_f32(w_row, z0, z1, z2, z3);
                        out_phis[o0 + d + i] = silu_f32(b + dots[0]);
                        out_phis[o1 + d + i] = silu_f32(b + dots[1]);
                        out_phis[o2 + d + i] = silu_f32(b + dots[2]);
                        out_phis[o3 + d + i] = silu_f32(b + dots[3]);
                    }
                    s += 4;
                }
                while s < s_pts {
                    self.eval_trunk_f32(
                        &z_batch[s * d..(s + 1) * d],
                        &mut out_phis[s * h_dim..(s + 1) * h_dim],
                    );
                    s += 1;
                }
            }
            TrunkWeights::ResMlp2Layer { .. } => {
                for s in 0..s_pts {
                    self.eval_trunk_f32(
                        &z_batch[s * d..(s + 1) * d],
                        &mut out_phis[s * h_dim..(s + 1) * h_dim],
                    );
                }
            }
        }
    }

    /// Zero-allocation SIMD `f32` categorical probabilities (NEON `f32` logits + exact `f64` softmax).
    /// Returns `num_classes` written into `out_probs[..k]`.
    #[inline]
    pub fn eval_cat_probs_f32(
        &self,
        schema: &NativeSchema,
        cat_pos: usize,
        phi: &[f32],
        out_probs: &mut [f64],
    ) -> usize {
        let ai = schema.cat_attr_indices[cat_pos];
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cat_pos];
        let h = self.hidden_dim;
        let mut max_l = f64::NEG_INFINITY;
        for s in 0..k {
            let row = &self.cat_w_f32[(off + s) * h..(off + s + 1) * h];
            let acc = (self.cat_b_f32[off + s] + dot_f32(row, phi)) as f64;
            out_probs[s] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }
        let mut sum_e = 0.0f64;
        for s in 0..k {
            let e = (out_probs[s] - max_l).exp();
            out_probs[s] = e;
            sum_e += e;
        }
        let inv = 1.0 / sum_e;
        for s in 0..k {
            out_probs[s] *= inv;
        }
        k
    }

    /// Batched register-blocked NEON evaluation of categorical subset event probability
    /// `P(X_a in allowed_states | phi_s)` for all `s in 0..s_pts` with zero heap allocations for `K <= 128`.
    #[inline]
    pub fn eval_cat_event_probs_f32_batch(
        &self,
        schema: &NativeSchema,
        cat_pos: usize,
        allowed_states: &[u16],
        phis: &[f32],
        s_pts: usize,
        out_event_probs: &mut [f64],
    ) {
        let ai = schema.cat_attr_indices[cat_pos];
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cat_pos];
        let h = self.hidden_dim;

        if k <= 128 {
            let mut s = 0usize;
            let mut logits4 = [[0.0f64; 4]; 128];
            while s + 4 <= s_pts {
                let phi0 = &phis[s * h..(s + 1) * h];
                let phi1 = &phis[(s + 1) * h..(s + 2) * h];
                let phi2 = &phis[(s + 2) * h..(s + 3) * h];
                let phi3 = &phis[(s + 3) * h..(s + 4) * h];
                let mut max_l = [f64::NEG_INFINITY; 4];
                for c in 0..k {
                    let row = &self.cat_w_f32[(off + c) * h..(off + c + 1) * h];
                    let b = self.cat_b_f32[off + c];
                    let d4 = dot4_f32(row, phi0, phi1, phi2, phi3);
                    for m in 0..4 {
                        let v = (b + d4[m]) as f64;
                        logits4[c][m] = v;
                        if v > max_l[m] {
                            max_l[m] = v;
                        }
                    }
                }
                let mut sum_e = [0.0f64; 4];
                for c in 0..k {
                    for m in 0..4 {
                        let e = (logits4[c][m] - max_l[m]).exp();
                        logits4[c][m] = e;
                        sum_e[m] += e;
                    }
                }
                let mut allow_e = [0.0f64; 4];
                for &st in allowed_states {
                    let u = st as usize;
                    for m in 0..4 {
                        allow_e[m] += logits4[u][m];
                    }
                }
                for m in 0..4 {
                    out_event_probs[s + m] = (allow_e[m] / sum_e[m]).clamp(0.0, 1.0);
                }
                s += 4;
            }
            let mut probs_buf = [0.0f64; 128];
            while s < s_pts {
                let phi = &phis[s * h..(s + 1) * h];
                self.eval_cat_probs_f32(schema, cat_pos, phi, &mut probs_buf[..k]);
                let p_a: f64 = allowed_states.iter().map(|&st| probs_buf[st as usize]).sum();
                out_event_probs[s] = p_a.clamp(0.0, 1.0);
                s += 1;
            }
        } else {
            let mut probs_buf = vec![0.0f64; k];
            for s in 0..s_pts {
                let phi = &phis[s * h..(s + 1) * h];
                self.eval_cat_probs_f32(schema, cat_pos, phi, &mut probs_buf);
                let p_a: f64 = allowed_states.iter().map(|&st| probs_buf[st as usize]).sum();
                out_event_probs[s] = p_a.clamp(0.0, 1.0);
            }
        }
    }

    /// Evaluate categorical softmax probabilities for attribute `cat_pos` given trunk features `phi`.
    #[inline]
    pub fn eval_cat_probs(&self, schema: &NativeSchema, cat_pos: usize, phi: &[f64], out_probs: &mut Vec<f64>) {
        let ai = schema.cat_attr_indices[cat_pos];
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cat_pos];
        let h = self.hidden_dim;
        out_probs.resize(k, 0.0);
        let mut max_l = f64::NEG_INFINITY;
        for s in 0..k {
            let row = &self.cat_w[(off + s) * h..(off + s + 1) * h];
            let mut acc = self.cat_b[off + s];
            for j in 0..h {
                acc += row[j] * phi[j];
            }
            out_probs[s] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }
        let mut sum_e = 0.0;
        for s in 0..k {
            let e = (out_probs[s] - max_l).exp();
            out_probs[s] = e;
            sum_e += e;
        }
        let inv = 1.0 / sum_e;
        for s in 0..k {
            out_probs[s] *= inv;
        }
    }

    /// Evaluate raw categorical logits for attribute `cat_pos` (for testing / calibration).
    pub fn eval_cat_logits(&self, schema: &NativeSchema, cat_pos: usize, phi: &[f64]) -> Vec<f64> {
        let ai = schema.cat_attr_indices[cat_pos];
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cat_pos];
        let h = self.hidden_dim;
        let mut out = vec![0.0; k];
        for s in 0..k {
            let row = &self.cat_w[(off + s) * h..(off + s + 1) * h];
            let mut acc = self.cat_b[off + s];
            for j in 0..h {
                acc += row[j] * phi[j];
            }
            out[s] = acc;
        }
        out
    }

    /// Evaluate exact Rao-Blackwellized query factors at latent trunk `phi`:
    /// returns `(P_psi(E | z), E_psi[Y_t * 1_E | z])`.
    /// When `target_idx` shares a continuous attribute with `predicates`, uses the exact
    /// closed-form `erfcx` truncated moment `E[Y_t * 1_{Y_t in dom} | z]` directly!
    pub fn eval_query_factors_from_phi(
        &self,
        schema: &NativeSchema,
        cond: &CompiledQueryCondition,
        phi: &[f64],
        scratch_probs: &mut Vec<f64>,
    ) -> (f64, f64) {
        if cond.is_impossible {
            return (0.0, 0.0);
        }
        let mut prob = 1.0f64;
        for cc in &cond.cat_constraints {
            self.eval_cat_probs(schema, cc.cat_pos, phi, scratch_probs);
            let p_a: f64 = cc.allowed_states.iter().map(|&s| scratch_probs[s as usize]).sum();
            prob *= p_a.clamp(0.0, 1.0);
            if prob <= 0.0 {
                return (0.0, 0.0);
            }
        }
        let mut target_handled = false;
        let mut moment = prob;
        for tc in &cond.cont_constraints {
            let dist = self.cont_heads[tc.cont_pos].eval_dist(phi);
            let p_t = dist.prob_domain(&tc.domain);
            if cond.target_cont_pos == Some(tc.cont_pos) {
                let m_t = dist.truncated_mean(&tc.domain);
                moment = prob * m_t;
                prob *= p_t;
                target_handled = true;
            } else {
                prob *= p_t;
                moment *= p_t;
            }
            if prob <= 0.0 && moment <= 0.0 {
                return (0.0, 0.0);
            }
        }
        if let Some(t_cpos) = cond.target_cont_pos {
            if !target_handled {
                let dist = self.cont_heads[t_cpos].eval_dist(phi);
                moment = prob * dist.unconditional_mean();
            }
        } else {
            moment = prob;
        }
        (prob, moment)
    }

    /// Evaluate exact `log P_psi(E | z)` and its exact gradient `grad_z log P_psi(E | z)`
    /// via backprop through the trunk (either `resmlp_2layer` or `fast_skip_1layer`) and ONLY
    /// the queried attribute heads.
    pub fn log_likelihood_and_grad_z(
        &self,
        schema: &NativeSchema,
        cond: &CompiledQueryCondition,
        z: &[f64],
    ) -> (f64, Vec<f64>) {
        let d = self.latent_dim;
        if cond.is_impossible {
            return (-1e9, vec![0.0; d]);
        }
        let h_dim = self.hidden_dim;

        let eval_heads = |phi: &[f64]| -> (f64, Vec<f64>) {
            let mut logp = 0.0f64;
            let mut g_phi = vec![0.0; h_dim];
            let mut probs = Vec::new();

            for cc in &cond.cat_constraints {
                self.eval_cat_probs(schema, cc.cat_pos, phi, &mut probs);
                let mut p_sub = 0.0;
                for &s in &cc.allowed_states {
                    p_sub += probs[s as usize];
                }
                let p_safe = p_sub.max(1e-15);
                logp += p_safe.ln();

                let off = schema.cat_class_offsets[cc.cat_pos];
                let k = probs.len();
                let mut is_allowed = vec![false; k];
                for &s in &cc.allowed_states {
                    is_allowed[s as usize] = true;
                }
                for s in 0..k {
                    let g_l = if is_allowed[s] {
                        probs[s] / p_safe - probs[s]
                    } else {
                        -probs[s]
                    };
                    if g_l.abs() > 1e-18 {
                        let row = &self.cat_w[(off + s) * h_dim..(off + s + 1) * h_dim];
                        for j in 0..h_dim {
                            g_phi[j] += g_l * row[j];
                        }
                    }
                }
            }

            for tc in &cond.cont_constraints {
                let head = &self.cont_heads[tc.cont_pos];
                let raw = head.eval_raw(phi);
                let (lp, g_out) =
                    HurdleLogNormalMix::log_prob_and_grad_out(&raw, head.has_neg, &tc.domain);
                logp += lp;
                head.vjp_add(phi, &g_out, &mut g_phi);
            }
            (logp, g_phi)
        };

        match &self.trunk {
            TrunkWeights::FastSkip1Layer {
                w1_f32,
                b1_f32,
                hidden_dim,
                ..
            } => {
                let m = *hidden_dim;
                let mut phi = vec![0.0f64; h_dim];
                phi[..d].copy_from_slice(&z[..d]);
                let mut du = vec![0.0f64; m];
                for i in 0..m {
                    let row = &w1_f32[i * d..(i + 1) * d];
                    let mut u = b1_f32[i] as f64;
                    for k in 0..d {
                        u += (row[k] as f64) * z[k];
                    }
                    let (yv, dy) = silu_val_deriv(u);
                    phi[d + i] = yv;
                    du[i] = dy;
                }
                let (logp, g_phi) = eval_heads(&phi);
                // Skip path gradient + W1^T (g_phi[d..] * silu'(u))
                let mut g_z = g_phi[..d].to_vec();
                for i in 0..m {
                    let gu = g_phi[d + i] * du[i];
                    if gu.abs() > 1e-18 {
                        let row = &w1_f32[i * d..(i + 1) * d];
                        for k in 0..d {
                            g_z[k] += gu * (row[k] as f64);
                        }
                    }
                }
                (logp, g_z)
            }
            TrunkWeights::ResMlp2Layer {
                in_proj,
                ln1,
                res_fc1,
                res_fc2,
                ln2,
                ..
            } => {
                let mut pre_ln1 = vec![0.0; h_dim];
                in_proj.forward(z, &mut pre_ln1);
                let mut y_ln1 = vec![0.0; h_dim];
                let mut xh1 = vec![0.0; h_dim];
                let inv_s1 = ln1.forward_with_cache(&pre_ln1, &mut y_ln1, &mut xh1);

                let mut h = vec![0.0; h_dim];
                let mut dh = vec![0.0; h_dim];
                for i in 0..h_dim {
                    let (yv, dy) = silu_val_deriv(y_ln1[i]);
                    h[i] = yv;
                    dh[i] = dy;
                }

                let mut pre_r1 = vec![0.0; h_dim];
                res_fc1.forward(&h, &mut pre_r1);
                let mut r1 = vec![0.0; h_dim];
                let mut dr1 = vec![0.0; h_dim];
                for i in 0..h_dim {
                    let (yv, dy) = silu_val_deriv(pre_r1[i]);
                    r1[i] = yv;
                    dr1[i] = dy;
                }

                let mut pre_ln2 = vec![0.0; h_dim];
                res_fc2.forward(&r1, &mut pre_ln2);
                for i in 0..h_dim {
                    pre_ln2[i] += h[i];
                }
                let mut phi = vec![0.0; h_dim];
                let mut xh2 = vec![0.0; h_dim];
                let inv_s2 = ln2.forward_with_cache(&pre_ln2, &mut phi, &mut xh2);

                let (logp, g_phi) = eval_heads(&phi);

                let mut g_pre_ln2 = vec![0.0; h_dim];
                ln2.vjp(&xh2, inv_s2, &g_phi, &mut g_pre_ln2);

                let mut g_h = g_pre_ln2.clone();
                let mut g_r1 = vec![0.0; h_dim];
                res_fc2.vjp_add(&g_pre_ln2, &mut g_r1);
                for i in 0..h_dim {
                    g_r1[i] *= dr1[i];
                }
                res_fc1.vjp_add(&g_r1, &mut g_h);

                for i in 0..h_dim {
                    g_h[i] *= dh[i];
                }
                let mut g_pre_ln1 = vec![0.0; h_dim];
                ln1.vjp(&xh1, inv_s1, &g_h, &mut g_pre_ln1);

                let mut g_z = vec![0.0; d];
                in_proj.vjp_add(&g_pre_ln1, &mut g_z);
                (logp, g_z)
            }
        }
    }

    /// Decode a full `NativePerson` from latent `z`, optionally conditioned on `cond`.
    pub fn decode_person(
        &self,
        schema: &NativeSchema,
        z: &[f64],
        cond: Option<&CompiledQueryCondition>,
        rng: &mut impl Rng,
    ) -> NativePerson {
        let mut phi = vec![0.0; self.hidden_dim];
        self.eval_trunk(z, &mut phi);

        let mut cat_states = Vec::with_capacity(schema.cat_attr_indices.len());
        let mut probs = Vec::new();
        for cat_pos in 0..schema.cat_attr_indices.len() {
            self.eval_cat_probs(schema, cat_pos, &phi, &mut probs);
            let allowed_opt = cond.and_then(|c| {
                c.cat_constraints
                    .iter()
                    .find(|cc| cc.cat_pos == cat_pos)
                    .map(|cc| cc.allowed_states.as_slice())
            });
            let state = match allowed_opt {
                Some(allowed) if !allowed.is_empty() => {
                    let sum_p: f64 = allowed.iter().map(|&s| probs[s as usize]).sum();
                    if sum_p <= 1e-15 {
                        allowed[rng.gen_range(0..allowed.len())]
                    } else {
                        let mut u = rng.gen_range(0.0..sum_p);
                        let mut chosen = allowed[allowed.len() - 1];
                        for &s in allowed {
                            let ps = probs[s as usize];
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
                    let mut u = rng.gen_range(0.0..1.0);
                    let mut chosen = (probs.len() - 1) as u16;
                    for (s, &ps) in probs.iter().enumerate() {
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

        let mut cont_values_norm = Vec::with_capacity(schema.cont_attr_indices.len());
        let mut cont_values_native = Vec::with_capacity(schema.cont_attr_indices.len());
        let mut cont_hurdle_class = Vec::with_capacity(schema.cont_attr_indices.len());

        for (cont_pos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let dist = self.cont_heads[cont_pos].eval_dist(&phi);
            let dom_opt = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == cont_pos)
                    .map(|tc| &tc.domain)
            });
            let (y_norm, h_cls) = match dom_opt {
                Some(dom) => dist.sample_conditional(dom, rng),
                None => dist.sample_unconditional(rng),
            };
            cont_values_norm.push(y_norm);
            cont_values_native.push(y_norm * schema.attributes[ai].max_val);
            cont_hurdle_class.push(h_cls);
        }

        NativePerson {
            cat_states,
            cont_values_norm,
            cont_values_native,
            cont_hurdle_class,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdaLnBlock {
    pub width: usize,
    pub tok_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub q_proj: LinearLayer,
    pub k_proj: LinearLayer,
    pub v_proj: LinearLayer,
    pub o_proj: LinearLayer,
    pub cond_proj: LinearLayer,
    pub film_proj: LinearLayer,
    pub fc: LinearLayer,
    pub ln: LayerNormParams,
}

impl AdaLnBlock {
    pub fn serialized_bytes(&self) -> usize {
        self.q_proj.serialized_bytes
            + self.k_proj.serialized_bytes
            + self.v_proj.serialized_bytes
            + self.o_proj.serialized_bytes
            + self.cond_proj.serialized_bytes
            + self.film_proj.serialized_bytes
            + self.fc.serialized_bytes
            + self.ln.serialized_bytes
    }

    /// Forward pass given pre-projected `x_pool [tok_dim]`, `keys [N_tok, tok_dim]`, and `vals [N_tok, tok_dim]`.
    pub fn forward(&self, h: &[f64], e_s: &[f64], x_pool: &[f64], keys: &[Vec<f64>], vals: &[Vec<f64>]) -> Vec<f64> {
        let attended = if keys.len() == 1 {
            // Single-token fast path (e.g. [NULL] or 1-predicate query): attention weight is identically 1.0!
            self.o_proj.forward_vec(&vals[0])
        } else {
            let q = self.q_proj.forward_vec(h);
            let n_tok = keys.len();
            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let mut raw_att = vec![0.0; self.tok_dim];
            for hd in 0..self.num_heads {
                let off = hd * self.head_dim;
                let mut logits = vec![0.0; n_tok];
                let mut max_l = f64::NEG_INFINITY;
                for t in 0..n_tok {
                    let mut dot = 0.0;
                    for j in 0..self.head_dim {
                        dot += q[off + j] * keys[t][off + j];
                    }
                    let l = dot * scale;
                    logits[t] = l;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let mut sum_e = 0.0;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_e += *l;
                }
                let inv = 1.0 / sum_e;
                for t in 0..n_tok {
                    let w = logits[t] * inv;
                    for j in 0..self.head_dim {
                        raw_att[off + j] += w * vals[t][off + j];
                    }
                }
            }
            self.o_proj.forward_vec(&raw_att)
        };

        let mut cond_in = Vec::with_capacity(e_s.len() + 2 * self.tok_dim);
        cond_in.extend_from_slice(e_s);
        cond_in.extend_from_slice(x_pool);
        cond_in.extend_from_slice(&attended);
        let mut c = self.cond_proj.forward_vec(&cond_in);
        for v in &mut c {
            *v = *v * sigmoid_f64(*v);
        }
        let film = self.film_proj.forward_vec(&c);
        let pre = self.fc.forward_vec(h);
        let mut y = vec![0.0; self.width];
        self.ln.forward(&pre, &mut y);
        for i in 0..self.width {
            let mod_v = y[i] * (1.0 + film[i]) + film[self.width + i];
            y[i] = h[i] + mod_v * sigmoid_f64(mod_v);
        }
        y
    }

    /// Exact batched forward-mode JVP propagating `dz` tangent vectors `d_h [dz * width]`
    /// alongside primal state `h [width]`.
    pub fn forward_jvp(
        &self,
        dz: usize,
        h: &[f64],
        d_h: &[f64],
        e_s: &[f64],
        x_pool: &[f64],
        keys: &[Vec<f64>],
        vals: &[Vec<f64>],
    ) -> (Vec<f64>, Vec<f64>) {
        let w = self.width;
        let td = self.tok_dim;
        let n_tok = keys.len();

        // 1. Attention & its exact tangent d_attended [dz * tok_dim]
        let (attended, d_attended) = if n_tok == 1 {
            // Single token => attention weight is constant 1.0 => derivative w.r.t. h is 0!
            (self.o_proj.forward_vec(&vals[0]), vec![0.0; dz * td])
        } else {
            let q = self.q_proj.forward_vec(h);
            let mut d_q = vec![0.0; dz * td];
            self.q_proj.jvp_batch(dz, d_h, &mut d_q);

            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let mut raw_att = vec![0.0; td];
            let mut d_raw_att = vec![0.0; dz * td];

            for hd in 0..self.num_heads {
                let off = hd * self.head_dim;
                let mut weights = vec![0.0; n_tok];
                let mut max_l = f64::NEG_INFINITY;
                for t in 0..n_tok {
                    let mut dot = 0.0;
                    for j in 0..self.head_dim {
                        dot += q[off + j] * keys[t][off + j];
                    }
                    let l = dot * scale;
                    weights[t] = l;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let mut sum_e = 0.0;
                for l in &mut weights {
                    *l = (*l - max_l).exp();
                    sum_e += *l;
                }
                let inv = 1.0 / sum_e;
                for t in 0..n_tok {
                    weights[t] *= inv;
                    for j in 0..self.head_dim {
                        raw_att[off + j] += weights[t] * vals[t][off + j];
                    }
                }
                // Tangent of softmax attention for each direction d in 0..dz:
                // d_logit[t] = scale * <d_q, k[t]>, d_w[t] = w[t] * (d_logit[t] - sum_u w[u] d_logit[u])
                let mut d_logits = vec![0.0; n_tok];
                for d in 0..dz {
                    let dq_slice = &d_q[d * td + off..d * td + off + self.head_dim];
                    let mut mean_dl = 0.0;
                    for t in 0..n_tok {
                        let mut dot = 0.0;
                        for j in 0..self.head_dim {
                            dot += dq_slice[j] * keys[t][off + j];
                        }
                        let dl = dot * scale;
                        d_logits[t] = dl;
                        mean_dl += weights[t] * dl;
                    }
                    let dst = &mut d_raw_att[d * td + off..d * td + off + self.head_dim];
                    for t in 0..n_tok {
                        let dw = weights[t] * (d_logits[t] - mean_dl);
                        for j in 0..self.head_dim {
                            dst[j] += dw * vals[t][off + j];
                        }
                    }
                }
            }
            let att = self.o_proj.forward_vec(&raw_att);
            let mut d_att = vec![0.0; dz * td];
            self.o_proj.jvp_batch(dz, &d_raw_att, &mut d_att);
            (att, d_att)
        };

        // 2. Conditioning vector c and FiLM (rho, beta) + their exact tangents
        let mut cond_in = Vec::with_capacity(e_s.len() + 2 * td);
        cond_in.extend_from_slice(e_s);
        cond_in.extend_from_slice(x_pool);
        cond_in.extend_from_slice(&attended);
        let pre_c = self.cond_proj.forward_vec(&cond_in);
        let mut c = vec![0.0; w];
        let mut dc_act = vec![0.0; w];
        for i in 0..w {
            let (yv, dy) = silu_val_deriv(pre_c[i]);
            c[i] = yv;
            dc_act[i] = dy;
        }
        let film = self.film_proj.forward_vec(&c);

        let mut d_film = vec![0.0; dz * 2 * w];
        if n_tok > 1 {
            // Only the attended tail of cond_in depends on h (e_s and x_pool are constant in z)
            let att_off = e_s.len() + td;
            let mut d_c = vec![0.0; dz * w];
            for d in 0..dz {
                let da = &d_attended[d * td..(d + 1) * td];
                let dst = &mut d_c[d * w..(d + 1) * w];
                for i in 0..w {
                    let row = &self.cond_proj.weight[i * self.cond_proj.in_dim + att_off
                        ..(i + 1) * self.cond_proj.in_dim];
                    let mut acc = 0.0;
                    for k in 0..td {
                        acc += row[k] * da[k];
                    }
                    dst[i] = acc * dc_act[i];
                }
            }
            self.film_proj.jvp_batch(dz, &d_c, &mut d_film);
        }

        // 3. Main branch: fc -> ln -> FiLM -> silu -> residual
        let pre_ln = self.fc.forward_vec(h);
        let mut d_pre_ln = vec![0.0; dz * w];
        self.fc.jvp_batch(dz, d_h, &mut d_pre_ln);

        let mut y_ln = vec![0.0; w];
        let mut x_hat = vec![0.0; w];
        let inv_std = self.ln.forward_with_cache(&pre_ln, &mut y_ln, &mut x_hat);
        let mut d_y_ln = vec![0.0; dz * w];
        self.ln.jvp_batch(dz, &x_hat, inv_std, &d_pre_ln, &mut d_y_ln);

        let mut h_next = vec![0.0; w];
        let mut d_mod_act = vec![0.0; w];
        for i in 0..w {
            let mod_v = y_ln[i] * (1.0 + film[i]) + film[w + i];
            let (yv, dy) = silu_val_deriv(mod_v);
            h_next[i] = h[i] + yv;
            d_mod_act[i] = dy;
        }

        let mut d_h_next = vec![0.0; dz * w];
        for d in 0..dz {
            for i in 0..w {
                let d_mod = d_y_ln[d * w + i] * (1.0 + film[i])
                    + y_ln[i] * d_film[d * 2 * w + i]
                    + d_film[d * 2 * w + w + i];
                d_h_next[d * w + i] = d_h[d * w + i] + d_mod_act[i] * d_mod;
            }
        }
        (h_next, d_h_next)
    }
}

/// Pre-projected token pool + keys/values across all blocks for a fixed query condition (computed ONCE per query!).
#[derive(Debug, Clone)]
pub struct PrecomputedTokenCache {
    pub x_pool: Vec<f64>,
    pub pool_h0: Vec<f64>,
    pub keys_per_blk: Vec<Vec<Vec<f64>>>,
    pub vals_per_blk: Vec<Vec<Vec<f64>>>,
}

/// Entropy-matching Diffusion Encoder `e_theta(z_tilde, s; x_obs)` in Rust.
#[derive(Debug, Clone)]
pub struct DiffusionEncoderNet {
    pub cfg: DaeModelConfig,
    pub b_s: Vec<f64>,
    pub time_fc: LinearLayer,
    pub null_token: Vec<f64>,
    pub attr_emb: Vec<f64>,
    pub cat_val_emb: Vec<f64>,
    pub cont_val_fc: LinearLayer,
    pub z_in: LinearLayer,
    pub pool_in: LinearLayer,
    pub blocks: Vec<AdaLnBlock>,
    pub out_ln: LayerNormParams,
    pub out_proj: LinearLayer,
    pub token_tables_serialized_bytes: usize,
}

impl DiffusionEncoderNet {
    pub fn compressed_bytes(&self) -> usize {
        let blks: usize = self.blocks.iter().map(|b| b.serialized_bytes()).sum();
        self.token_tables_serialized_bytes
            + self.time_fc.serialized_bytes
            + self.cont_val_fc.serialized_bytes
            + self.z_in.serialized_bytes
            + self.pool_in.serialized_bytes
            + blks
            + self.out_ln.serialized_bytes
            + self.out_proj.serialized_bytes
    }

    #[inline]
    pub fn beta(&self, s: f64) -> f64 {
        self.cfg.beta_min + s * (self.cfg.beta_max - self.cfg.beta_min)
    }

    #[inline]
    pub fn alpha_bar(&self, s: f64) -> f64 {
        let integral = self.cfg.beta_min * s + 0.5 * (self.cfg.beta_max - self.cfg.beta_min) * s * s;
        (-integral).exp()
    }

    #[inline]
    pub fn inv_sqrt_one_minus_ab(&self, s: f64) -> f64 {
        1.0 / (1.0 - self.alpha_bar(s)).max(1e-6).sqrt()
    }

    #[inline]
    pub fn embed_time(&self, s: f64) -> Vec<f64> {
        let m = self.cfg.time_dim;
        let mut ff = vec![0.0; 2 * m];
        for i in 0..m {
            let ang = std::f64::consts::TAU * s * self.b_s[i];
            ff[i] = ang.sin();
            ff[m + i] = ang.cos();
        }
        let mut out = self.time_fc.forward_vec(&ff);
        for v in &mut out {
            *v = *v * sigmoid_f64(*v);
        }
        out
    }

    /// Build `[NULL]` token cache for unconditional aggregate prior `q_agg(z)`.
    pub fn precompute_null_tokens(&self) -> PrecomputedTokenCache {
        self.precompute_tokens(&[self.null_token.clone()])
    }

    /// Build observed-predicate tokens for a partial query `cond`, using prior-weighted
    /// state embedding averages for set/range predicates and representative continuous features.
    pub fn precompute_query_tokens(
        &self,
        schema: &NativeSchema,
        cond: &CompiledQueryCondition,
        cat_class_priors: &[f32],
    ) -> PrecomputedTokenCache {
        let td = self.cfg.enc_tok_dim;
        let num_cat = schema.cat_attr_indices.len();
        let mut tokens: Vec<Vec<f64>> = Vec::new();

        for cc in &cond.cat_constraints {
            let off = schema.cat_class_offsets[cc.cat_pos];
            let mut avg_val = vec![0.0; td];
            let mut w_sum = 0.0;
            for &s in &cc.allowed_states {
                let gidx = off + (s as usize);
                let w = (cat_class_priors.get(gidx).copied().unwrap_or(1.0) as f64).max(1e-5);
                w_sum += w;
                let emb = &self.cat_val_emb[gidx * td..(gidx + 1) * td];
                for j in 0..td {
                    avg_val[j] += w * emb[j];
                }
            }
            let inv_w = 1.0 / w_sum.max(1e-12);
            let a_emb = &self.attr_emb[cc.cat_pos * td..(cc.cat_pos + 1) * td];
            for j in 0..td {
                avg_val[j] = avg_val[j] * inv_w + a_emb[j];
            }
            tokens.push(avg_val);
        }

        for tc in &cond.cont_constraints {
            // Only pin a continuous attribute as a point-token in the encoder when the domain is
            // narrow (exact zero/NA or narrow interval width <= 0.15). Wide range predicates like
            // `ELEP >= 200` span a broad latent manifold; leaving them unpinned avoids collapsing
            // the PF-ODE importance proposal onto a single midpoint value while exact `P_psi(dom|z)`
            // reweights the full range cleanly.
            let is_narrow = tc.domain.intervals.is_empty()
                || (tc.domain.intervals.len() == 1
                    && tc.domain.intervals[0].1 <= 1.0
                    && (tc.domain.intervals[0].1 - tc.domain.intervals[0].0) <= 0.15);
            if is_narrow {
                let feat = representative_domain_features(&tc.domain);
                let mut tok = self.cont_val_fc.forward_vec(&feat);
                let a_idx = num_cat + tc.cont_pos;
                let a_emb = &self.attr_emb[a_idx * td..(a_idx + 1) * td];
                for j in 0..td {
                    tok[j] += a_emb[j];
                }
                tokens.push(tok);
            }
        }

        if tokens.is_empty() {
            tokens.push(self.null_token.clone());
        }
        self.precompute_tokens(&tokens)
    }

    pub fn precompute_tokens(&self, tokens: &[Vec<f64>]) -> PrecomputedTokenCache {
        let td = self.cfg.enc_tok_dim;
        let inv_sqrt_n = 1.0 / (tokens.len().max(1) as f64).sqrt();
        let mut x_pool = vec![0.0; td];
        for tok in tokens {
            for j in 0..td {
                x_pool[j] += tok[j] * inv_sqrt_n;
            }
        }
        let pool_h0 = self.pool_in.forward_vec(&x_pool);
        let mut keys_per_blk = Vec::with_capacity(self.blocks.len());
        let mut vals_per_blk = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let ks: Vec<Vec<f64>> = tokens.iter().map(|t| blk.k_proj.forward_vec(t)).collect();
            let vs: Vec<Vec<f64>> = tokens.iter().map(|t| blk.v_proj.forward_vec(t)).collect();
            keys_per_blk.push(ks);
            vals_per_blk.push(vs);
        }
        PrecomputedTokenCache {
            x_pool,
            pool_h0,
            keys_per_blk,
            vals_per_blk,
        }
    }

    /// Evaluate `e_theta(z, s; tokens) = raw_net(z, s; tokens) / sqrt(1 - alpha_bar(s)) in R^{D_Z}`.
    pub fn eval(&self, z: &[f64], s: f64, cache: &PrecomputedTokenCache) -> Vec<f64> {
        let e_s = self.embed_time(s);
        let mut h = self.z_in.forward_vec(z);
        for i in 0..h.len() {
            h[i] += cache.pool_h0[i];
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            h = blk.forward(&h, &e_s, &cache.x_pool, &cache.keys_per_blk[i], &cache.vals_per_blk[i]);
        }
        let mut h_ln = vec![0.0; self.cfg.enc_width];
        self.out_ln.forward(&h, &mut h_ln);
        let mut out = self.out_proj.forward_vec(&h_ln);
        let inv_std = self.inv_sqrt_one_minus_ab(s);
        for v in &mut out {
            *v *= inv_std;
        }
        out
    }

    /// Evaluate `e_theta(z, s; tokens)` AND its exact divergence `tr(d e_theta / d z)` via
    /// batched forward-mode JVP (zero stochastic Hutchinson bias!).
    pub fn eval_and_trace_jac(&self, z: &[f64], s: f64, cache: &PrecomputedTokenCache) -> (Vec<f64>, f64) {
        let dz = self.cfg.latent_dim;
        let w = self.cfg.enc_width;
        let e_s = self.embed_time(s);

        // Initial J_z = I_{D_Z} -> d_h = W_{z_in}^T (pool_h0 is constant in z!)
        let mut h = self.z_in.forward_vec(z);
        for i in 0..w {
            h[i] += cache.pool_h0[i];
        }
        let mut d_h = vec![0.0; dz * w];
        for d in 0..dz {
            for i in 0..w {
                d_h[d * w + i] = self.z_in.weight[i * dz + d];
            }
        }

        for (i, blk) in self.blocks.iter().enumerate() {
            let (h_nxt, dh_nxt) = blk.forward_jvp(
                dz,
                &h,
                &d_h,
                &e_s,
                &cache.x_pool,
                &cache.keys_per_blk[i],
                &cache.vals_per_blk[i],
            );
            h = h_nxt;
            d_h = dh_nxt;
        }

        let mut h_ln = vec![0.0; w];
        let mut x_hat = vec![0.0; w];
        let inv_std = self.out_ln.forward_with_cache(&h, &mut h_ln, &mut x_hat);
        let mut d_h_ln = vec![0.0; dz * w];
        self.out_ln.jvp_batch(dz, &x_hat, inv_std, &d_h, &mut d_h_ln);

        let mut e_out = self.out_proj.forward_vec(&h_ln);
        // Trace = sum_{d=0..dz-1} (W_out[d, :] . d_h_ln[d, :])
        let mut trace = 0.0;
        for d in 0..dz {
            let w_row = &self.out_proj.weight[d * w..(d + 1) * w];
            let dh_row = &d_h_ln[d * w..(d + 1) * w];
            for j in 0..w {
                trace += w_row[j] * dh_row[j];
            }
        }
        let scale = self.inv_sqrt_one_minus_ab(s);
        for v in &mut e_out {
            *v *= scale;
        }
        (e_out, trace * scale)
    }

    /// Exact score of the unconditional aggregate prior `grad_z log p_omega(z) = -z + e_theta(z, s_eps; NULL)`
    /// (Premkumar & Lucioni Eqs. 25-26).
    #[inline]
    pub fn prior_score(&self, z: &[f64], null_cache: &PrecomputedTokenCache) -> Vec<f64> {
        let e = self.eval(z, self.cfg.s_eps.max(0.015), null_cache);
        let mut sc = vec![0.0; self.cfg.latent_dim];
        for i in 0..self.cfg.latent_dim {
            sc[i] = -z[i] + e[i];
        }
        sc
    }

    /// Integrate the exact entropy-matching PF-ODE with Heun's method:
    /// - `reverse_to_data = true`: `s: 1 -> s_eps` (`dz/dt = +(beta(s)/2) * e_theta(z, s)`), returning `(z_T, log q(z_T))`.
    /// - `reverse_to_data = false`: `s: s_eps -> 1` (`dz/ds = -(beta(s)/2) * e_theta(z, s)`), returning `(z_noise, log p(z_init))`.
    pub fn heun_pf_ode(
        &self,
        z_init: &[f64],
        cache: &PrecomputedTokenCache,
        reverse_to_data: bool,
        n_steps: usize,
        compute_logp: bool,
    ) -> (Vec<f64>, f64) {
        let dz = self.cfg.latent_dim;
        let steps = n_steps.max(1);
        let s_eps = self.cfg.s_eps;
        let s_grid: Vec<f64> = (0..=steps)
            .map(|i| {
                let u = if reverse_to_data {
                    1.0 - (i as f64) / (steps as f64)
                } else {
                    (i as f64) / (steps as f64)
                };
                s_eps + (1.0 - s_eps) * u * u
            })
            .collect();

        let mut z = z_init.to_vec();
        let mut delta_logp = 0.0f64;

        for i in 0..steps {
            let s_cur = s_grid[i];
            let s_nxt = s_grid[i + 1];
            let dt = (s_cur - s_nxt).abs();
            let sign = if reverse_to_data { 1.0 } else { -1.0 };
            let h1 = 0.5 * self.beta(s_cur);

            let (e1, tr1) = if compute_logp {
                self.eval_and_trace_jac(&z, s_cur, cache)
            } else {
                (self.eval(&z, s_cur, cache), 0.0)
            };

            let mut z_euler = vec![0.0; dz];
            for k in 0..dz {
                z_euler[k] = z[k] + dt * sign * h1 * e1[k];
            }

            let h2 = 0.5 * self.beta(s_nxt);
            let (e2, tr2) = if compute_logp {
                self.eval_and_trace_jac(&z_euler, s_nxt, cache)
            } else {
                (self.eval(&z_euler, s_nxt, cache), 0.0)
            };
            for k in 0..dz {
                z[k] += 0.5 * dt * sign * (h1 * e1[k] + h2 * e2[k]);
            }
            if compute_logp {
                // Both directions accumulate `-0.5 * beta(s) * tr(d e_theta / d z) * |ds|`:
                // reverse: log q(z_T) = log N(z_0) - int_0^T (beta/2) tr(J) dt
                // forward: log p(z_0) = log N(z_T) - int_0^T (beta/2) tr(J) ds
                delta_logp -= 0.5 * dt * (h1 * tr1 + h2 * tr2);
            }
        }

        let logp = if compute_logp {
            let base = if reverse_to_data { z_init } else { &z };
            standard_normal_logp(base) + delta_logp
        } else {
            0.0
        };
        (z, logp)
    }

    /// Build a NEON `f32` accelerated unconditional (`[NULL]`) encoder for fast batch PF-ODE sampling.
    pub fn build_fast_null_f32(&self, null_cache: &PrecomputedTokenCache) -> FastNullEncoderF32 {
        FastNullEncoderF32::from_encoder(self, null_cache)
    }
}

/// Precomputed `z`-independent FiLM modulation schedule for a fixed `[NULL]` reverse PF-ODE time grid.
///
/// For `[NULL]` (single token), `e_s`, `x_pool`, `attended`, `cond_proj`, and `film_proj` depend
/// ONLY on time `s` and are mathematically identical across all latent particles `z`. Precomputing
/// them once per grid eliminates ~75% of encoder FLOPs with zero approximation error.
#[derive(Debug, Clone)]
pub struct NullFilmScheduleF32 {
    pub steps: usize,
    /// `steps + 1` time points `s_grid[i]` descending from `s_start` to `s_eps`.
    pub s_grid: Vec<f64>,
    /// `0.5 * beta(s_grid[i])` in `f32`.
    pub half_beta_f32: Vec<f32>,
    /// `1.0 / sqrt(1 - alpha_bar(s_grid[i]))` in `f32`.
    pub inv_std_f32: Vec<f32>,
    /// Per time index `i in 0..=steps`, per block `b in 0..depth`:
    /// `(scale = 1.0 + rho [width], shift = beta [width])` flattened as `2 * width` f32s.
    pub film_per_step: Vec<Vec<Vec<f32>>>,
}

impl NullFilmScheduleF32 {
    pub fn new(
        encoder: &DiffusionEncoderNet,
        null_cache: &PrecomputedTokenCache,
        s_start: f64,
        n_steps: usize,
    ) -> Self {
        let steps = n_steps.max(1);
        let s_eps = encoder.cfg.s_eps;
        let s0 = s_start.clamp(s_eps + 1e-6, 1.0);
        let s_grid: Vec<f64> = (0..=steps)
            .map(|i| {
                let u = 1.0 - (i as f64) / (steps as f64);
                s_eps + (s0 - s_eps) * u * u
            })
            .collect();

        // Single-token [NULL] attended output per block is constant in both z and s.
        let attended_per_blk: Vec<Vec<f64>> = encoder
            .blocks
            .iter()
            .enumerate()
            .map(|(bi, blk)| blk.o_proj.forward_vec(&null_cache.vals_per_blk[bi][0]))
            .collect();

        let half_beta_f32: Vec<f32> = s_grid
            .iter()
            .map(|&s| (0.5 * encoder.beta(s)) as f32)
            .collect();
        let inv_std_f32: Vec<f32> = s_grid
            .iter()
            .map(|&s| encoder.inv_sqrt_one_minus_ab(s) as f32)
            .collect();

        let w = encoder.cfg.enc_width;
        let mut film_per_step = Vec::with_capacity(steps + 1);
        for &s in &s_grid {
            let e_s = encoder.embed_time(s);
            let mut per_blk = Vec::with_capacity(encoder.blocks.len());
            for (bi, blk) in encoder.blocks.iter().enumerate() {
                let mut cond_in = Vec::with_capacity(e_s.len() + 2 * blk.tok_dim);
                cond_in.extend_from_slice(&e_s);
                cond_in.extend_from_slice(&null_cache.x_pool);
                cond_in.extend_from_slice(&attended_per_blk[bi]);
                let mut c = blk.cond_proj.forward_vec(&cond_in);
                for v in &mut c {
                    *v = *v * sigmoid_f64(*v);
                }
                let film = blk.film_proj.forward_vec(&c);
                let mut packed = vec![0.0f32; 2 * w];
                for j in 0..w {
                    packed[j] = (1.0 + film[j]) as f32;
                    packed[w + j] = film[w + j] as f32;
                }
                per_blk.push(packed);
            }
            film_per_step.push(per_blk);
        }

        Self {
            steps,
            s_grid,
            half_beta_f32,
            inv_std_f32,
            film_per_step,
        }
    }
}

#[derive(Debug, Clone)]
struct FastNullBlockF32 {
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
}

/// ARM64 NEON `f32` accelerated `[NULL]` Diffusion Encoder for fast prior-bank & FB-DMH PF-ODE integration.
/// Uses 4-particle register-blocked `dot4_f32` across precomputed time-grid FiLM schedules.
#[derive(Debug, Clone)]
pub struct FastNullEncoderF32 {
    pub latent_dim: usize,
    pub width: usize,
    z_in_w: Vec<f32>,
    /// Pre-summed `z_in.bias + null_cache.pool_h0`.
    z_in_b_pool: Vec<f32>,
    blocks: Vec<FastNullBlockF32>,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
    out_proj_w: Vec<f32>,
    out_proj_b: Vec<f32>,
}

impl FastNullEncoderF32 {
    pub fn from_encoder(encoder: &DiffusionEncoderNet, null_cache: &PrecomputedTokenCache) -> Self {
        let width = encoder.cfg.enc_width;
        let z_in_w: Vec<f32> = encoder.z_in.weight.iter().map(|&v| v as f32).collect();
        let z_in_b_pool: Vec<f32> = encoder
            .z_in
            .bias
            .iter()
            .zip(null_cache.pool_h0.iter())
            .map(|(&b, &p)| (b + p) as f32)
            .collect();
        let blocks: Vec<FastNullBlockF32> = encoder
            .blocks
            .iter()
            .map(|blk| FastNullBlockF32 {
                fc_w: blk.fc.weight.iter().map(|&v| v as f32).collect(),
                fc_b: blk.fc.bias.iter().map(|&v| v as f32).collect(),
                ln_w: blk.ln.weight.iter().map(|&v| v as f32).collect(),
                ln_b: blk.ln.bias.iter().map(|&v| v as f32).collect(),
            })
            .collect();
        Self {
            latent_dim: encoder.cfg.latent_dim,
            width,
            z_in_w,
            z_in_b_pool,
            blocks,
            out_ln_w: encoder.out_ln.weight.iter().map(|&v| v as f32).collect(),
            out_ln_b: encoder.out_ln.bias.iter().map(|&v| v as f32).collect(),
            out_proj_w: encoder.out_proj.weight.iter().map(|&v| v as f32).collect(),
            out_proj_b: encoder.out_proj.bias.iter().map(|&v| v as f32).collect(),
        }
    }

    /// Evaluate `e_theta(z, s_grid[grid_idx]; NULL)` for 1 particle using NEON `dot_f32` and reused buffers.
    #[inline]
    fn eval_single_at(
        &self,
        z: &[f32],
        grid_idx: usize,
        sched: &NullFilmScheduleF32,
        h: &mut [f32],
        pre: &mut [f32],
        y: &mut [f32],
        out: &mut [f32],
    ) {
        let dz = self.latent_dim;
        let w = self.width;
        for i in 0..w {
            h[i] = self.z_in_b_pool[i] + dot_f32(&self.z_in_w[i * dz..(i + 1) * dz], z);
        }
        let films = &sched.film_per_step[grid_idx];
        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..w {
                pre[i] = blk.fc_b[i] + dot_f32(&blk.fc_w[i * w..(i + 1) * w], h);
            }
            layer_norm_f32(pre, &blk.ln_w, &blk.ln_b, y);
            let film = &films[bi];
            for i in 0..w {
                let mod_v = y[i] * film[i] + film[w + i];
                h[i] += silu_f32(mod_v);
            }
        }
        layer_norm_f32(h, &self.out_ln_w, &self.out_ln_b, y);
        let inv_std = sched.inv_std_f32[grid_idx];
        for k in 0..dz {
            out[k] = (self.out_proj_b[k] + dot_f32(&self.out_proj_w[k * w..(k + 1) * w], y)) * inv_std;
        }
    }

    /// Evaluate `e_theta(z, s_grid[grid_idx]; NULL)` for 4 particles simultaneously using `dot4_f32`.
    #[inline]
    fn eval_quad_at(
        &self,
        z: &[Vec<f32>; 4],
        grid_idx: usize,
        sched: &NullFilmScheduleF32,
        h: &mut [Vec<f32>; 4],
        pre: &mut [Vec<f32>; 4],
        y: &mut [Vec<f32>; 4],
        out: &mut [Vec<f32>; 4],
    ) {
        let dz = self.latent_dim;
        let w = self.width;
        for i in 0..w {
            let d4 = dot4_f32(&self.z_in_w[i * dz..(i + 1) * dz], &z[0], &z[1], &z[2], &z[3]);
            let bp = self.z_in_b_pool[i];
            h[0][i] = bp + d4[0];
            h[1][i] = bp + d4[1];
            h[2][i] = bp + d4[2];
            h[3][i] = bp + d4[3];
        }
        let films = &sched.film_per_step[grid_idx];
        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..w {
                let d4 = dot4_f32(&blk.fc_w[i * w..(i + 1) * w], &h[0], &h[1], &h[2], &h[3]);
                let b = blk.fc_b[i];
                pre[0][i] = b + d4[0];
                pre[1][i] = b + d4[1];
                pre[2][i] = b + d4[2];
                pre[3][i] = b + d4[3];
            }
            let film = &films[bi];
            for p in 0..4 {
                layer_norm_f32(&pre[p], &blk.ln_w, &blk.ln_b, &mut y[p]);
                for i in 0..w {
                    let mod_v = y[p][i] * film[i] + film[w + i];
                    h[p][i] += silu_f32(mod_v);
                }
            }
        }
        for p in 0..4 {
            layer_norm_f32(&h[p], &self.out_ln_w, &self.out_ln_b, &mut y[p]);
        }
        let inv_std = sched.inv_std_f32[grid_idx];
        for k in 0..dz {
            let d4 = dot4_f32(&self.out_proj_w[k * w..(k + 1) * w], &y[0], &y[1], &y[2], &y[3]);
            let b = self.out_proj_b[k];
            out[0][k] = (b + d4[0]) * inv_std;
            out[1][k] = (b + d4[1]) * inv_std;
            out[2][k] = (b + d4[2]) * inv_std;
            out[3][k] = (b + d4[3]) * inv_std;
        }
    }

    /// Reverse Heun PF-ODE under `[NULL]` for a single latent vector using NEON `f32`.
    pub fn heun_pf_ode_single(&self, z_init: &[f64], sched: &NullFilmScheduleF32) -> Vec<f64> {
        let dz = self.latent_dim;
        let w = self.width;
        let mut z: Vec<f32> = z_init.iter().map(|&v| v as f32).collect();
        let mut z_euler = vec![0.0f32; dz];
        let mut e1 = vec![0.0f32; dz];
        let mut e2 = vec![0.0f32; dz];
        let mut h = vec![0.0f32; w];
        let mut pre = vec![0.0f32; w];
        let mut y = vec![0.0f32; w];

        for i in 0..sched.steps {
            let dt = (sched.s_grid[i] - sched.s_grid[i + 1]) as f32;
            let h1 = sched.half_beta_f32[i];
            let h2 = sched.half_beta_f32[i + 1];
            self.eval_single_at(&z, i, sched, &mut h, &mut pre, &mut y, &mut e1);
            let c1 = dt * h1;
            for k in 0..dz {
                z_euler[k] = z[k] + c1 * e1[k];
            }
            self.eval_single_at(&z_euler, i + 1, sched, &mut h, &mut pre, &mut y, &mut e2);
            let half_dt = 0.5 * dt;
            for k in 0..dz {
                z[k] += half_dt * (h1 * e1[k] + h2 * e2[k]);
            }
        }
        z.into_iter().map(|v| v as f64).collect()
    }

    /// Parallel reverse Heun PF-ODE under `[NULL]` for a batch of latent vectors using 4-wide `dot4_f32`.
    pub fn heun_pf_ode_batch4(
        &self,
        z_inits: &[Vec<f64>],
        sched: &NullFilmScheduleF32,
    ) -> Vec<Vec<f64>> {
        let n = z_inits.len();
        if n == 0 {
            return Vec::new();
        }
        let dz = self.latent_dim;
        let w = self.width;
        let mut results = vec![Vec::new(); n];
        results
            .par_chunks_mut(4)
            .zip(z_inits.par_chunks(4))
            .for_each(|(out_chunk, in_chunk)| {
                let m = in_chunk.len();
                if m == 4 {
                    let mut z: [Vec<f32>; 4] = std::array::from_fn(|p| {
                        in_chunk[p].iter().map(|&v| v as f32).collect()
                    });
                    let mut z_euler: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut e1: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut e2: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; dz]);
                    let mut h: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
                    let mut pre: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
                    let mut y: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);

                    for i in 0..sched.steps {
                        let dt = (sched.s_grid[i] - sched.s_grid[i + 1]) as f32;
                        let h1 = sched.half_beta_f32[i];
                        let h2 = sched.half_beta_f32[i + 1];
                        self.eval_quad_at(&z, i, sched, &mut h, &mut pre, &mut y, &mut e1);
                        let c1 = dt * h1;
                        for p in 0..4 {
                            for k in 0..dz {
                                z_euler[p][k] = z[p][k] + c1 * e1[p][k];
                            }
                        }
                        self.eval_quad_at(&z_euler, i + 1, sched, &mut h, &mut pre, &mut y, &mut e2);
                        let half_dt = 0.5 * dt;
                        for p in 0..4 {
                            for k in 0..dz {
                                z[p][k] += half_dt * (h1 * e1[p][k] + h2 * e2[p][k]);
                            }
                        }
                    }
                    for p in 0..4 {
                        out_chunk[p] = z[p].iter().map(|&v| v as f64).collect();
                    }
                } else {
                    for p in 0..m {
                        out_chunk[p] = self.heun_pf_ode_single(&in_chunk[p], sched);
                    }
                }
            });
        results
    }
}

#[inline]
pub fn standard_normal_logp(z: &[f64]) -> f64 {
    let sq: f64 = z.iter().map(|&v| v * v).sum();
    -0.5 * ((z.len() as f64) * LOG_2PI + sq)
}

fn representative_domain_features(dom: &TargetColDomain) -> [f64; 6] {
    if dom.intervals.is_empty() {
        let is_zero = if dom.allow_zero { 1.0 } else { 0.0 };
        let is_neg = if dom.allow_neg { 1.0 } else { 0.0 };
        let log_y = (1e-4f64.ln() + 2.0) * 0.5;
        return [is_zero, is_neg, 0.0, log_y, 0.0, 1.0];
    }
    let (lo, hi) = dom.intervals[0];
    let y_rep = if hi > 1.0 {
        (lo + 0.5 * (1.0 - lo).max(0.0)).clamp(1e-4, 1.0)
    } else {
        (0.5 * (lo + hi)).clamp(1e-4, 1.0)
    };
    let is_cap = if lo >= 1.0 - 1e-6 { 1.0 } else { 0.0 };
    let log_y = (y_rep.ln() + 2.0) * 0.5;
    [
        0.0,
        0.0,
        is_cap,
        log_y,
        (std::f64::consts::PI * y_rep).sin(),
        (std::f64::consts::PI * y_rep).cos(),
    ]
}

/// Complete loaded Diffusion Encoder + Native-Attribute Decoder bundle from `.cpkdae`.
#[derive(Debug, Clone)]
pub struct LoadedDaeModel {
    pub schema: NativeSchema,
    pub config: DaeModelConfig,
    pub metrics: serde_json::Value,
    pub decoder: NativeDecoder,
    pub encoder: DiffusionEncoderNet,
    pub global_col_means: Vec<f32>,
    pub global_target_means: Vec<f32>,
    pub cat_class_priors: Vec<f32>,
}

impl LoadedDaeModel {
    pub fn trunk_kind(&self) -> &'static str {
        self.decoder.trunk_kind()
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != CPKDAE_MAGIC {
            return Err(format!("invalid .cpkdae magic in {}", path.display()));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf).map_err(|e| format!("read header len: {e}"))?;
        let hlen = u64::from_le_bytes(len_buf) as usize;
        let mut hbytes = vec![0u8; hlen];
        r.read_exact(&mut hbytes).map_err(|e| format!("read header: {e}"))?;
        let mut header: CpkDaeHeader =
            serde_json::from_slice(&hbytes).map_err(|e| format!("parse header: {e}"))?;
        let trunk_probe: CpkDaeHeaderTrunkProbe =
            serde_json::from_slice(&hbytes).map_err(|e| format!("parse trunk_kind: {e}"))?;
        header.schema.rebuild_indices();

        let mut payload = Vec::new();
        r.read_to_end(&mut payload).map_err(|e| format!("read payload: {e}"))?;
        let tmap: HashMap<&str, &TensorDesc> = header
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        let get_f64 = |name: &str| -> Result<(Vec<f64>, Vec<usize>, usize), String> {
            let td = tmap
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let slice = &payload[td.offset..td.offset + td.nbytes];
            let vals: Vec<f64> = match td.dtype.as_str() {
                "f32" => slice
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                "f16" => slice
                    .chunks_exact(2)
                    .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64)
                    .collect(),
                other => return Err(format!("unexpected dtype {other} for {name}")),
            };
            Ok((vals, td.shape.clone(), td.nbytes))
        };

        let get_linear = |prefix: &str| -> Result<LinearLayer, String> {
            let (w, shape, wb) = get_f64(&format!("{prefix}.weight"))?;
            let (b, _, bb) = get_f64(&format!("{prefix}.bias"))?;
            if shape.len() != 2 {
                return Err(format!("{prefix}.weight expected 2D shape, got {shape:?}"));
            }
            Ok(LinearLayer {
                out_dim: shape[0],
                in_dim: shape[1],
                weight: w,
                bias: b,
                serialized_bytes: wb + bb,
            })
        };

        let get_ln = |prefix: &str| -> Result<LayerNormParams, String> {
            let (w, _, wb) = get_f64(&format!("{prefix}.weight"))?;
            let (b, _, bb) = get_f64(&format!("{prefix}.bias"))?;
            Ok(LayerNormParams {
                dim: w.len(),
                weight: w,
                bias: b,
                serialized_bytes: wb + bb,
            })
        };

        let (gcm_f64, _, _) = get_f64("global_col_means")?;
        let (gtm_f64, _, _) = get_f64("global_target_means")?;
        let (ccp_f64, _, _) = get_f64("cat_class_priors")?;

        let cfg = header.config;
        let schema = header.schema;

        let is_fast_skip = trunk_probe.config.trunk_kind == "fast_skip_1layer"
            || tmap.contains_key("dec.fast_w1.weight");

        let (trunk, feat_dim) = if is_fast_skip {
            let (w1_f64, shape, wb) = get_f64("dec.fast_w1.weight")?;
            let (b1_f64, _, bb) = get_f64("dec.fast_w1.bias")?;
            if shape.len() != 2 || shape[1] != cfg.latent_dim {
                return Err(format!(
                    "dec.fast_w1.weight shape {shape:?} incompatible with latent_dim={}",
                    cfg.latent_dim
                ));
            }
            let fast_hidden = shape[0];
            let tw = TrunkWeights::FastSkip1Layer {
                w1_f32: w1_f64.into_iter().map(|v| v as f32).collect(),
                b1_f32: b1_f64.into_iter().map(|v| v as f32).collect(),
                hidden_dim: fast_hidden,
                serialized_bytes: wb + bb,
            };
            (tw, cfg.latent_dim + fast_hidden)
        } else {
            let in_proj = get_linear("dec.in_proj")?;
            let ln1 = get_ln("dec.ln1")?;
            let res_fc1 = get_linear("dec.res_fc1")?;
            let res_fc2 = get_linear("dec.res_fc2")?;
            let ln2 = get_ln("dec.ln2")?;
            let tw = TrunkWeights::ResMlp2Layer {
                in_proj_w_f32: in_proj.weight.iter().map(|&v| v as f32).collect(),
                in_proj_b_f32: in_proj.bias.iter().map(|&v| v as f32).collect(),
                ln1_w_f32: ln1.weight.iter().map(|&v| v as f32).collect(),
                ln1_b_f32: ln1.bias.iter().map(|&v| v as f32).collect(),
                res_fc1_w_f32: res_fc1.weight.iter().map(|&v| v as f32).collect(),
                res_fc1_b_f32: res_fc1.bias.iter().map(|&v| v as f32).collect(),
                res_fc2_w_f32: res_fc2.weight.iter().map(|&v| v as f32).collect(),
                res_fc2_b_f32: res_fc2.bias.iter().map(|&v| v as f32).collect(),
                ln2_w_f32: ln2.weight.iter().map(|&v| v as f32).collect(),
                ln2_b_f32: ln2.bias.iter().map(|&v| v as f32).collect(),
                in_proj,
                ln1,
                res_fc1,
                res_fc2,
                ln2,
            };
            (tw, cfg.dec_hidden)
        };

        // Decode categorical heads (i8 * scale)
        let (cat_w, cat_b, cat_bytes) = if schema.total_cat_classes > 0 {
            let td_q = tmap.get("dec.cat_w_i8").ok_or("missing dec.cat_w_i8")?;
            let q_slice = &payload[td_q.offset..td_q.offset + td_q.nbytes];
            let (scales, _, sc_b) = get_f64("dec.cat_w_scales")?;
            let (bias, _, b_b) = get_f64("dec.cat_b")?;
            let rows = td_q.shape[0];
            let cols = td_q.shape[1];
            if cols != feat_dim {
                return Err(format!(
                    "dec.cat_w_i8 cols={cols} != expected feat_dim={feat_dim}"
                ));
            }
            let mut w = vec![0.0f64; rows * cols];
            for r_i in 0..rows {
                let sc = scales[r_i];
                for c_i in 0..cols {
                    let q = q_slice[r_i * cols + c_i] as i8;
                    w[r_i * cols + c_i] = (q as f64) * sc;
                }
            }
            (w, bias, td_q.nbytes + sc_b + b_b)
        } else {
            (vec![], vec![], 0)
        };
        let cat_w_f32: Vec<f32> = cat_w.iter().map(|&v| v as f32).collect();
        let cat_b_f32: Vec<f32> = cat_b.iter().map(|&v| v as f32).collect();

        let mut cont_heads = Vec::with_capacity(schema.cont_attr_indices.len());
        for (t, &ai) in schema.cont_attr_indices.iter().enumerate() {
            cont_heads.push(ContHeadParams::from_layers(
                schema.attributes[ai].has_neg_col.is_some(),
                get_linear(&format!("dec.cont.{t}.w_skip"))?,
                get_linear(&format!("dec.cont.{t}.fc1"))?,
                get_linear(&format!("dec.cont.{t}.fc2"))?,
            ));
        }

        let decoder = NativeDecoder {
            latent_dim: cfg.latent_dim,
            hidden_dim: feat_dim,
            total_cat_classes: schema.total_cat_classes,
            trunk,
            cat_w,
            cat_b,
            cat_w_f32,
            cat_b_f32,
            cat_serialized_bytes: cat_bytes,
            cont_heads,
        };

        let (b_s, _, bs_bytes) = get_f64("enc.b_s")?;
        let (null_token, _, nt_bytes) = get_f64("enc.null_token")?;
        let (attr_emb, _, ae_bytes) = get_f64("enc.attr_emb")?;
        let (cat_val_emb, cve_bytes) = if schema.total_cat_classes > 0 {
            let (v, _, b) = get_f64("enc.cat_val_emb")?;
            (v, b)
        } else {
            (vec![], 0)
        };

        let mut blocks = Vec::with_capacity(cfg.enc_depth);
        for i in 0..cfg.enc_depth {
            blocks.push(AdaLnBlock {
                width: cfg.enc_width,
                tok_dim: cfg.enc_tok_dim,
                num_heads: cfg.enc_heads,
                head_dim: cfg.enc_tok_dim / cfg.enc_heads,
                q_proj: get_linear(&format!("enc.blk.{i}.q_proj"))?,
                k_proj: get_linear(&format!("enc.blk.{i}.k_proj"))?,
                v_proj: get_linear(&format!("enc.blk.{i}.v_proj"))?,
                o_proj: get_linear(&format!("enc.blk.{i}.o_proj"))?,
                cond_proj: get_linear(&format!("enc.blk.{i}.cond_proj"))?,
                film_proj: get_linear(&format!("enc.blk.{i}.film_proj"))?,
                fc: get_linear(&format!("enc.blk.{i}.fc"))?,
                ln: get_ln(&format!("enc.blk.{i}.ln"))?,
            });
        }

        let encoder = DiffusionEncoderNet {
            cfg: cfg.clone(),
            b_s,
            time_fc: get_linear("enc.time_fc")?,
            null_token,
            attr_emb,
            cat_val_emb,
            cont_val_fc: get_linear("enc.cont_val_fc")?,
            z_in: get_linear("enc.z_in")?,
            pool_in: get_linear("enc.pool_in")?,
            blocks,
            out_ln: get_ln("enc.out_ln")?,
            out_proj: get_linear("enc.out_proj")?,
            token_tables_serialized_bytes: bs_bytes + nt_bytes + ae_bytes + cve_bytes,
        };

        Ok(Self {
            schema,
            config: cfg,
            metrics: header.metrics,
            decoder,
            encoder,
            global_col_means: gcm_f64.into_iter().map(|v| v as f32).collect(),
            global_target_means: gtm_f64.into_iter().map(|v| v as f32).collect(),
            cat_class_priors: ccp_f64.into_iter().map(|v| v as f32).collect(),
        })
    }
}

/// Scratch posterior draws `[num_rows, num_draws, latent_dim]` loaded from `.cpklat`.
#[derive(Debug, Clone)]
pub struct PosteriorLatentDraws {
    pub num_rows: usize,
    pub num_draws: usize,
    pub latent_dim: usize,
    /// Flattened `num_rows * num_draws * latent_dim` f32 values.
    pub data: Vec<f32>,
}

impl PosteriorLatentDraws {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
        if &magic != CPKLAT_MAGIC {
            return Err(format!("invalid .cpklat magic in {}", path.display()));
        }
        let mut hdr = [0u8; 24];
        r.read_exact(&mut hdr).map_err(|e| format!("read header: {e}"))?;
        let num_rows = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
        let num_draws = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let latent_dim = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
        let total = num_rows * num_draws * latent_dim;

        let mut raw = vec![0u8; total * 2];
        r.read_exact(&mut raw).map_err(|e| format!("read f16 latents: {e}"))?;
        let mut data = Vec::with_capacity(total);
        for chunk in raw.chunks_exact(2) {
            data.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
        Ok(Self {
            num_rows,
            num_draws,
            latent_dim,
            data,
        })
    }

    #[inline]
    pub fn draw(&self, row: usize, draw_idx: usize) -> &[f32] {
        let off = (row * self.num_draws + draw_idx) * self.latent_dim;
        &self.data[off..off + self.latent_dim]
    }

    /// Convert per-row posterior means into a `RowSketch` for latent-space cell partitioning.
    pub fn row_mean_sketch(&self) -> crate::sketch::RowSketch {
        let d = self.latent_dim;
        let inv_b = 1.0 / (self.num_draws.max(1) as f32);
        let mut out = vec![0.0f32; self.num_rows * d];
        for r in 0..self.num_rows {
            let dst = &mut out[r * d..(r + 1) * d];
            for b in 0..self.num_draws {
                let src = self.draw(r, b);
                for k in 0..d {
                    dst[k] += src[k] * inv_b;
                }
            }
        }
        crate::sketch::RowSketch {
            num_rows: self.num_rows,
            dim: d,
            data: out,
            singular_values: vec![1.0; d],
            captured_variance_ratio: 1.0,
        }
    }
}
