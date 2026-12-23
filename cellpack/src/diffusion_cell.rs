use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cell::QuantMode;
use crate::dataset::BitTable;
use crate::gp_cell::{GaussianQuadrature, norm_inv};
use crate::sketch::{RowSketch, jacobi_symmetric_eigen, orthonormalize_columns};

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f32(x: f32) -> (f32, f32) {
    let s = sigmoid_f32(x);
    let y = x * s;
    let dy = s * (1.0 + x * (1.0 - s));
    (y, dy)
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

/// Smooth positive activation `softplus_beta(x) = (1/beta) * ln(1 + exp(beta * x))`
/// with beta = 4.0 so it tightly tracks max(0, x) for normalized non-negative targets.
#[inline]
fn softplus4_f32(x: f32) -> (f32, f32) {
    let bx = 4.0 * x;
    let y = if bx > 20.0 {
        x
    } else if bx < -20.0 {
        0.25 * bx.exp()
    } else {
        0.25 * (1.0 + bx.exp()).ln()
    };
    let dy = sigmoid_f32(bx);
    (y, dy)
}

#[inline]
fn softplus4_f64(x: f64) -> f64 {
    let bx = 4.0 * x;
    if bx > 25.0 {
        x
    } else if bx < -25.0 {
        0.25 * bx.exp()
    } else {
        0.25 * (1.0 + bx.exp()).ln()
    }
}

/// Configuration for training and building a Tier 4 Attribute-Parallel Masked-Diffusion Latent Cell Table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionLatentConfig {
    /// Latent vector dimension `d << C`.
    pub latent_dim: usize,
    /// Shared nonlinear 1-step inverse hidden dimension `h`.
    pub hidden_dim: usize,
    /// Target MLP hidden dimension per continuous target.
    pub target_hidden_dim: usize,
    /// Within-cell latent covariance rank `r` (`0` = mean-only point decoding `D(z_bar)` ablation).
    pub cov_rank: usize,
    /// Number of antithetic whitened Gaussian quadrature pairs (`S = 2 * quad_pairs`).
    pub quad_pairs: usize,
    /// Number of AdamW masked-diffusion training steps.
    pub train_steps: usize,
    /// Mini-batch size per training step (split into parallel sub-batches across CPU cores).
    pub batch_size: usize,
    /// Peak AdamW learning rate (cosine-decayed to 10%).
    pub learning_rate: f32,
    /// Forward latent Gaussian diffusion noise std during training.
    pub latent_noise_std: f32,
    /// Weight multiplier on continuous target MSE loss relative to per-column binary BCE.
    pub target_loss_weight: f32,
    /// Optional 1-way marginal error ceiling `eps`: stores sparse 3-byte overrides wherever
    /// `|mu_hat_{m,c} - mu_{m,c}| > eps` and applies Newton logit calibration at query time.
    pub override_eps: Option<f64>,
    /// Random seed for reproducible training.
    pub seed: u64,
}

impl Default for DiffusionLatentConfig {
    fn default() -> Self {
        Self {
            latent_dim: 40,
            hidden_dim: 48,
            target_hidden_dim: 24,
            cov_rank: 6,
            quad_pairs: 12,
            train_steps: 700,
            batch_size: 256,
            learning_rate: 5e-3,
            latent_noise_std: 0.15,
            target_loss_weight: 20.0,
            override_eps: Some(0.05),
            seed: 202612,
        }
    }
}

/// Dedicated 1-step nonlinear residual target head:
/// `phi(z) in R^{d+h} -> softplus4(b2 + w_skip^T phi + w2^T silu(W1 phi + b1))`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetHead {
    pub in_dim: usize,
    pub hidden_dim: usize,
    /// Linear skip weights `in_dim`.
    pub w_skip: Vec<f32>,
    /// `hidden_dim * in_dim`, row-major.
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// `hidden_dim`.
    pub w2: Vec<f32>,
    pub b2: f32,
}

impl TargetHead {
    fn new(in_dim: usize, hidden_dim: usize, init_mean: f32, rng: &mut ChaCha8Rng) -> Self {
        let scale_skip = (1.0 / (in_dim as f32)).sqrt() * 0.25;
        let scale1 = (2.0 / (in_dim as f32)).sqrt() * 0.6;
        let scale2 = (1.0 / (hidden_dim as f32)).sqrt() * 0.6;
        let w_skip = (0..in_dim)
            .map(|_| rng.gen_range(-scale_skip..scale_skip))
            .collect();
        let w1 = (0..hidden_dim * in_dim)
            .map(|_| rng.gen_range(-scale1..scale1))
            .collect();
        let b1 = vec![0.0f32; hidden_dim];
        let w2 = (0..hidden_dim)
            .map(|_| rng.gen_range(-scale2..scale2))
            .collect();
        // Initialize bias so softplus4(b2) ~= init_mean.
        let b2 = init_mean.max(0.02);
        Self {
            in_dim,
            hidden_dim,
            w_skip,
            w1,
            b1,
            w2,
            b2,
        }
    }

    #[inline]
    pub fn eval_f32(&self, feat: &[f32]) -> f64 {
        let mut out = self.b2;
        for k in 0..self.in_dim {
            out += self.w_skip[k] * feat[k];
        }
        for j in 0..self.hidden_dim {
            let row = &self.w1[j * self.in_dim..(j + 1) * self.in_dim];
            let mut acc = self.b1[j];
            for k in 0..self.in_dim {
                acc += row[k] * feat[k];
            }
            let s = sigmoid_f32(acc);
            out += self.w2[j] * (acc * s);
        }
        softplus4_f64(out as f64)
    }

    #[inline]
    pub fn eval_f64(&self, feat: &[f64]) -> f64 {
        let mut out = self.b2 as f64;
        for k in 0..self.in_dim {
            out += (self.w_skip[k] as f64) * feat[k];
        }
        for j in 0..self.hidden_dim {
            let row = &self.w1[j * self.in_dim..(j + 1) * self.in_dim];
            let mut acc = self.b1[j] as f64;
            for k in 0..self.in_dim {
                acc += (row[k] as f64) * feat[k];
            }
            out += (self.w2[j] as f64) * silu_f64(acc);
        }
        softplus4_f64(out)
    }

    fn compressed_bytes(&self) -> usize {
        // Store in f16 (2 bytes per parameter).
        (self.w_skip.len() + self.w1.len() + self.b1.len() + self.w2.len() + 1) * 2
    }
}

/// Build a 257-knot empirical quantile table for monotone quantile-Gaussianization
/// `y -> Phi^{-1}(F_hat(y))`, mapping arbitrary right-skewed targets (`ELEP`, `HINCP`, exponential
/// tails) to exact standard Normal N(0, 1) inputs for the latent encoder.
fn build_target_quantiles(vals: &[f32]) -> Vec<f32> {
    let n = vals.len();
    if n == 0 {
        return vec![0.0; 257];
    }
    let ns = n.min(65_536);
    let stride = (n / ns).max(1);
    let mut sample: Vec<f32> = (0..ns).map(|i| vals[(i * stride) % n]).collect();
    sample.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut knots = Vec::with_capacity(257);
    for k in 0..=256 {
        let idx = ((k * (sample.len() - 1)) as f64 / 256.0).round() as usize;
        knots.push(sample[idx.min(sample.len() - 1)]);
    }
    knots
}

/// Map raw continuous target `y` to its empirical normal score `Phi^{-1}(F_hat(y)) in [-2.9, +2.9]`.
#[inline]
fn quantile_gauss_target(y: f32, knots: &[f32]) -> f32 {
    if knots.len() < 2 {
        return 0.0;
    }
    let m = knots.len() - 1; // 256
    if y <= knots[0] {
        return norm_inv(0.5 / (m as f64)) as f32;
    }
    if y >= knots[m] {
        return norm_inv(1.0 - 0.5 / (m as f64)) as f32;
    }
    // Binary search for the first knot >= y (handling ties smoothly by averaging lo..hi tie span).
    let mut lo = 0usize;
    let mut hi = m;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if knots[mid] < y {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let u = if lo > 0 && knots[lo] > knots[lo - 1] {
        let frac = ((y - knots[lo - 1]) / (knots[lo] - knots[lo - 1])).clamp(0.0, 1.0) as f64;
        ((lo - 1) as f64 + frac) / (m as f64)
    } else {
        // Tie plateau: place at midpoint of the plateau for unbiased normal score.
        let mut r = lo;
        while r < m && knots[r + 1] <= y {
            r += 1;
        }
        (0.5 * (lo as f64 + r as f64)) / (m as f64)
    };
    norm_inv(u.clamp(0.002, 0.998)) as f32
}

/// Shared attribute-parallel masked-diffusion encoder and 1-step coordinate-separable nonlinear decoder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionLatentModel {
    pub num_cols: usize,
    pub num_targets: usize,
    pub latent_dim: usize,
    pub hidden_dim: usize,
    pub feat_dim: usize,
    /// Global attribute means used to center attribute embeddings (masked attrs -> 0).
    pub col_means: Vec<f32>,
    /// Global continuous target raw means and 257-knot quantile tables for exact Gaussianization.
    pub tgt_raw_means: Vec<f32>,
    pub tgt_quantiles: Vec<Vec<f32>>,
    /// Attribute-parallel encoder embeddings `C * d` (row-major by column `c`).
    pub enc_w: Vec<f32>,
    /// Continuous-target encoder embeddings `T * d`.
    pub enc_tgt_w: Vec<f32>,
    /// Precomputed `-sum_c col_means[c] * enc_w[c]` for sparse O(nnz * d) full-row encoding.
    pub enc_base_shift: Vec<f32>,
    /// Shared 1-step nonlinear latent denoiser layer `W1: h * d`, `b1: h`.
    pub hid_w: Vec<f32>,
    pub hid_b: Vec<f32>,
    /// Quantized coordinate-separable binary attribute decoder weights `C * (d + h)` (`i8`).
    pub dec_w_i8: Vec<i8>,
    pub dec_scales: Vec<f32>,
    pub dec_b: Vec<f32>,
    /// Dequantized `f32` copy of `dec_w` kept in RAM so queries evaluate the exact quantized weights.
    #[serde(skip)]
    pub dec_w: Vec<f32>,
    /// Per-target 1-step nonlinear heads.
    pub target_heads: Vec<TargetHead>,
    /// Final training masked-BCE and target-MSE diagnostics.
    pub final_masked_bce: f64,
    pub final_target_mse: f64,
    pub train_seconds: f64,
}

impl DiffusionLatentModel {
    /// Storage size of the shared inverse transform (decoder only; encoder is not needed at query time).
    pub fn decoder_compressed_bytes(&self) -> usize {
        // Shared latent hidden layer in f16 (2 bytes/param)
        let hid_bytes = (self.hid_w.len() + self.hid_b.len()) * 2;
        // Coordinate-separable heads: i8 weights + f32 scale + f32 bias per column
        let dec_bytes = self.dec_w_i8.len() + self.dec_scales.len() * 4 + self.dec_b.len() * 4;
        let tgt_bytes: usize = self.target_heads.iter().map(|h| h.compressed_bytes()).sum();
        hid_bytes + dec_bytes + tgt_bytes
    }

    /// Encode a single clean row `row_id` into `out_z[0..d]` in O(nnz * d) time.
    #[inline]
    pub fn encode_row(&self, table: &BitTable, row_id: usize, out_z: &mut [f32]) {
        let d = self.latent_dim;
        let c_lim = self.num_cols;
        let wpr = table.words_per_row;
        out_z.copy_from_slice(&self.enc_base_shift);
        let base = row_id * wpr;
        for w_idx in 0..wpr {
            let mut word = table.words[base + w_idx];
            let col_base = w_idx << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let col = col_base + tz;
                if col < c_lim {
                    let ew = &self.enc_w[col * d..(col + 1) * d];
                    for k in 0..d {
                        out_z[k] += ew[k];
                    }
                }
                word &= word - 1;
            }
        }
        for t in 0..self.num_targets {
            let zt = quantile_gauss_target(table.targets[t][row_id], &self.tgt_quantiles[t]);
            let ew = &self.enc_tgt_w[t * d..(t + 1) * d];
            for k in 0..d {
                out_z[k] += zt * ew[k];
            }
        }
    }

    /// Encode the entire `BitTable` in parallel across rows into a `RowSketch` (`N * d`),
    /// which can be fed directly into `partition_ot_avg` / `partition_doob_tree` or aggregated per cell.
    pub fn encode_table(&self, table: &BitTable) -> RowSketch {
        let n = table.num_rows;
        let d = self.latent_dim;
        let mut data = vec![0.0f32; n * d];
        data.par_chunks_mut(d)
            .enumerate()
            .for_each(|(r, slot)| self.encode_row(table, r, slot));
        RowSketch {
            num_rows: n,
            dim: d,
            data,
            singular_values: vec![1.0; d],
            captured_variance_ratio: 1.0,
        }
    }

    /// Fast SIMD-friendly f32 evaluation of `phi(z) = [z, silu(W1 * z + b1)]`.
    #[inline]
    pub fn eval_latent_features_f32(&self, z: &[f32], out_feat: &mut [f32]) {
        let d = self.latent_dim;
        let h = self.hidden_dim;
        out_feat[..d].copy_from_slice(&z[..d]);
        for j in 0..h {
            let row = &self.hid_w[j * d..(j + 1) * d];
            let mut acc = self.hid_b[j];
            for k in 0..d {
                acc += row[k] * z[k];
            }
            out_feat[d + j] = acc * sigmoid_f32(acc);
        }
    }

    /// Fast SIMD-friendly f32 evaluation of a single binary attribute head's logit.
    #[inline]
    pub fn eval_col_logit_f32(&self, col: usize, feat: &[f32]) -> f64 {
        let f = self.feat_dim;
        let row = &self.dec_w[col * f..(col + 1) * f];
        let mut acc = self.dec_b[col];
        for k in 0..f {
            acc += row[k] * feat[k];
        }
        acc as f64
    }

    /// Evaluate the 1-step nonlinear latent feature vector `phi(z) = [z, silu(W1 * z + b1)]`.
    #[inline]
    pub fn eval_latent_features_f64(&self, z: &[f64], out_feat: &mut [f64]) {
        let d = self.latent_dim;
        let h = self.hidden_dim;
        out_feat[..d].copy_from_slice(&z[..d]);
        for j in 0..h {
            let row = &self.hid_w[j * d..(j + 1) * d];
            let mut acc = self.hid_b[j] as f64;
            for k in 0..d {
                acc += (row[k] as f64) * z[k];
            }
            out_feat[d + j] = silu_f64(acc);
        }
    }

    /// Evaluate a single binary attribute head's logit `w_c^T phi(z) + b_c`.
    #[inline]
    pub fn eval_col_logit_f64(&self, col: usize, feat: &[f64]) -> f64 {
        let f = self.feat_dim;
        let row = &self.dec_w[col * f..(col + 1) * f];
        let mut acc = self.dec_b[col] as f64;
        for k in 0..f {
            acc += (row[k] as f64) * feat[k];
        }
        acc
    }

    /// Quantize `dec_w` to per-column `i8` + `f32` scale and replace `dec_w` with the exact dequantized values.
    fn quantize_decoder_weights(&mut self) {
        let c = self.num_cols;
        let f = self.feat_dim;
        self.dec_w_i8.resize(c * f, 0);
        self.dec_scales.resize(c, 0.0);
        for col in 0..c {
            let row = &mut self.dec_w[col * f..(col + 1) * f];
            let mut max_abs = 0.0f32;
            for &v in row.iter() {
                max_abs = max_abs.max(v.abs());
            }
            if max_abs <= 1e-12 {
                self.dec_scales[col] = 0.0;
                for k in 0..f {
                    self.dec_w_i8[col * f + k] = 0;
                    row[k] = 0.0;
                }
            } else {
                let scale = max_abs / 127.0;
                let inv_s = 1.0 / scale;
                self.dec_scales[col] = scale;
                for k in 0..f {
                    let q = (row[k] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    self.dec_w_i8[col * f + k] = q;
                    row[k] = (q as f32) * scale;
                }
            }
        }
    }

    /// Train the attribute-parallel masked-diffusion encoder + 1-step nonlinear decoder on `table`.
    pub fn train(table: &BitTable, cfg: &DiffusionLatentConfig) -> Self {
        let t_start = std::time::Instant::now();
        let n = table.num_rows;
        let c = table.num_cols;
        let t_cnt = table.targets.len();
        let d = cfg.latent_dim.min(c + t_cnt).max(2);
        let h = cfg.hidden_dim.max(4);
        let f_dim = d + h;
        let th = cfg.target_hidden_dim.max(4);

        let col_means_f64 = table.col_means();
        let col_means: Vec<f32> = col_means_f64.iter().map(|&m| m as f32).collect();

        let mut tgt_raw_means = vec![0.25f32; t_cnt];
        let mut tgt_quantiles = Vec::with_capacity(t_cnt);
        for t in 0..t_cnt {
            let tv = &table.targets[t];
            let raw_mean = (tv.iter().map(|&v| v as f64).sum::<f64>() / (n.max(1) as f64))
                .max(1e-3) as f32;
            tgt_raw_means[t] = raw_mean;
            tgt_quantiles.push(build_target_quantiles(tv));
        }

        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

        // 1. Fast spectral warm-start for enc_w and enc_tgt_w using a stratified/random subsample.
        let (mut enc_w, mut enc_tgt_w) = spectral_warmstart_encoder(
            table,
            d,
            &col_means,
            &tgt_quantiles,
            &mut rng,
        );

        // 2. Initialize shared 1-step nonlinear hidden layer + coordinate heads + target heads.
        let hid_scale = (2.0 / (d as f32)).sqrt() * 0.5;
        let mut hid_w: Vec<f32> = (0..h * d)
            .map(|_| rng.gen_range(-hid_scale..hid_scale))
            .collect();
        let mut hid_b = vec![0.0f32; h];

        let dec_scale = (1.0 / (f_dim as f32)).sqrt() * 0.35;
        let mut dec_w: Vec<f32> = (0..c * f_dim)
            .map(|_| rng.gen_range(-dec_scale..dec_scale))
            .collect();
        let mut dec_b: Vec<f32> = col_means
            .iter()
            .map(|&p| {
                let pc = (p as f64).clamp(1e-4, 1.0 - 1e-4);
                (pc / (1.0 - pc)).ln() as f32
            })
            .collect();

        let mut target_heads: Vec<TargetHead> = (0..t_cnt)
            .map(|t| TargetHead::new(f_dim, th, tgt_raw_means[t], &mut rng))
            .collect();

        // AdamW moments
        let mut m_enc_w = vec![0.0f32; enc_w.len()];
        let mut v_enc_w = vec![0.0f32; enc_w.len()];
        let mut m_enc_t = vec![0.0f32; enc_tgt_w.len()];
        let mut v_enc_t = vec![0.0f32; enc_tgt_w.len()];
        let mut m_hid_w = vec![0.0f32; hid_w.len()];
        let mut v_hid_w = vec![0.0f32; hid_w.len()];
        let mut m_hid_b = vec![0.0f32; hid_b.len()];
        let mut v_hid_b = vec![0.0f32; hid_b.len()];
        let mut m_dec_w = vec![0.0f32; dec_w.len()];
        let mut v_dec_w = vec![0.0f32; dec_w.len()];
        let mut m_dec_b = vec![0.0f32; dec_b.len()];
        let mut v_dec_b = vec![0.0f32; dec_b.len()];

        let mut m_th_skip: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w_skip.len()]).collect();
        let mut v_th_skip: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w_skip.len()]).collect();
        let mut m_th_w1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w1.len()]).collect();
        let mut v_th_w1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w1.len()]).collect();
        let mut m_th_b1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.b1.len()]).collect();
        let mut v_th_b1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.b1.len()]).collect();
        let mut m_th_w2: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w2.len()]).collect();
        let mut v_th_w2: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w2.len()]).collect();
        let mut m_th_b2 = vec![0.0f32; t_cnt];
        let mut v_th_b2 = vec![0.0f32; t_cnt];

        let num_sub = 8usize;
        let sub_b = (cfg.batch_size / num_sub).max(4);
        let eff_batch = num_sub * sub_b;
        let inv_batch = 1.0 / (eff_batch as f32);
        let wpr = table.words_per_row;

        let mut final_masked_bce = 0.0f64;
        let mut final_target_mse = 0.0f64;

        for step in 0..cfg.train_steps {
            let progress = (step as f32) / (cfg.train_steps.max(1) as f32);
            let lr = cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

            // Prepare 8 independent sub-batch seeds + row indices so rayon executes cleanly & reproducibly.
            let sub_specs: Vec<(u64, bool, Vec<usize>)> = (0..num_sub)
                .map(|sb| {
                    let s_seed: u64 = rng.gen_range(0..u64::MAX);
                    // 4 of 8 sub-batches train on clean t=0 (razor-sharp cell-inference match);
                    // 4 of 8 sub-batches train on masked-attribute + latent-noise diffusion!
                    let is_clean = sb % 2 == 0;
                    let rows: Vec<usize> = (0..sub_b).map(|_| rng.gen_range(0..n)).collect();
                    (s_seed, is_clean, rows)
                })
                .collect();

            // Parallel forward + backward over the 8 sub-batches.
            struct SubGrad {
                enc_w: Vec<f32>,
                enc_t: Vec<f32>,
                hid_w: Vec<f32>,
                hid_b: Vec<f32>,
                dec_w: Vec<f32>,
                dec_b: Vec<f32>,
                th_skip: Vec<Vec<f32>>,
                th_w1: Vec<Vec<f32>>,
                th_b1: Vec<Vec<f32>>,
                th_w2: Vec<Vec<f32>>,
                th_b2: Vec<f32>,
                bce_sum: f64,
                bce_cnt: usize,
                tgt_mse_sum: f64,
                tgt_cnt: usize,
            }

            let sub_grads: Vec<SubGrad> = sub_specs
                .par_iter()
                .map(|(s_seed, is_clean, rows)| {
                    let mut srng = ChaCha8Rng::seed_from_u64(*s_seed);
                    let mask_rate: f32 = if *is_clean {
                        0.0
                    } else {
                        srng.gen_range(0.10f32..0.45f32)
                    };
                    let keep_scale: f32 = if mask_rate > 0.0 {
                        1.0 / (1.0 - mask_rate)
                    } else {
                        1.0
                    };
                    let noise_std: f32 = if *is_clean {
                        0.0
                    } else {
                        cfg.latent_noise_std * (mask_rate / 0.45)
                    };

                    // Parallel attribute mask shared within this 32-row sub-batch (exact sparse shift!)
                    let mut keep_col = vec![true; c];
                    let mut col_loss_w = vec![0.5f32; c];
                    if mask_rate > 0.0 {
                        for col in 0..c {
                            if srng.gen_range(0.0f32..1.0f32) < mask_rate {
                                keep_col[col] = false;
                                col_loss_w[col] = 1.0; // higher weight on masked diffusion prediction
                            } else {
                                col_loss_w[col] = 0.45;
                            }
                        }
                    } else {
                        for col in 0..c {
                            col_loss_w[col] = 0.75;
                        }
                    }
                    let mut keep_tgt = vec![true; t_cnt];
                    if mask_rate > 0.0 {
                        for t in 0..t_cnt {
                            if srng.gen_range(0.0f32..1.0f32) < mask_rate {
                                keep_tgt[t] = false;
                            }
                        }
                    }

                    // Precompute centered base shift for kept columns.
                    let mut shift_keep = vec![0.0f32; d];
                    for col in 0..c {
                        if keep_col[col] {
                            let mc = col_means[col];
                            let ew = &enc_w[col * d..(col + 1) * d];
                            for k in 0..d {
                                shift_keep[k] -= mc * ew[k];
                            }
                        }
                    }

                    let mut g_enc_w = vec![0.0f32; c * d];
                    let mut g_enc_t = vec![0.0f32; t_cnt * d];
                    let mut g_hid_w = vec![0.0f32; h * d];
                    let mut g_hid_b = vec![0.0f32; h];
                    let mut g_dec_w = vec![0.0f32; c * f_dim];
                    let mut g_dec_b = vec![0.0f32; c];
                    let mut g_th_skip: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w_skip.len()]).collect();
                    let mut g_th_w1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w1.len()]).collect();
                    let mut g_th_b1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.b1.len()]).collect();
                    let mut g_th_w2: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w2.len()]).collect();
                    let mut g_th_b2 = vec![0.0f32; t_cnt];

                    let mut sum_gz_for_shift = vec![0.0f32; d];
                    let mut z_vec = vec![0.0f32; d];
                    let mut feat = vec![0.0f32; f_dim];
                    let mut hid_deriv = vec![0.0f32; h];
                    let mut g_feat = vec![0.0f32; f_dim];
                    let mut g_z = vec![0.0f32; d];
                    let mut x_row = vec![0.0f32; c];
                    let mut th_h = vec![0.0f32; th];
                    let mut th_dh = vec![0.0f32; th];

                    let mut bce_sum = 0.0f64;
                    let mut bce_cnt = 0usize;
                    let mut tgt_mse_sum = 0.0f64;
                    let mut tgt_cnt = 0usize;

                    for &row_id in rows {
                        // Sparse attribute-parallel forward encoder.
                        z_vec.copy_from_slice(&shift_keep);
                        x_row.fill(0.0);
                        let base = row_id * wpr;
                        for w_idx in 0..wpr {
                            let mut word = table.words[base + w_idx];
                            let col_base = w_idx << 6;
                            while word != 0 {
                                let tz = word.trailing_zeros() as usize;
                                let col = col_base + tz;
                                if col < c {
                                    x_row[col] = 1.0;
                                    if keep_col[col] {
                                        let ew = &enc_w[col * d..(col + 1) * d];
                                        for k in 0..d {
                                            z_vec[k] += ew[k];
                                        }
                                    }
                                }
                                word &= word - 1;
                            }
                        }
                        for t in 0..t_cnt {
                            if keep_tgt[t] {
                                let zt = quantile_gauss_target(table.targets[t][row_id], &tgt_quantiles[t]);
                                let ew = &enc_tgt_w[t * d..(t + 1) * d];
                                for k in 0..d {
                                    z_vec[k] += zt * ew[k];
                                }
                            }
                        }
                        for k in 0..d {
                            z_vec[k] *= keep_scale;
                            if noise_std > 0.0 {
                                // Fast Box-Muller Gaussian diffusion noise in latent space.
                                let u1 = srng.gen_range(1e-6f32..1.0f32);
                                let u2 = srng.gen_range(0.0f32..1.0f32);
                                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                                z_vec[k] += noise_std * g;
                            }
                        }

                        // Shared 1-step nonlinear denoiser layer: feat = [z, silu(W1 * z + b1)].
                        feat[..d].copy_from_slice(&z_vec);
                        for j in 0..h {
                            let row = &hid_w[j * d..(j + 1) * d];
                            let mut acc = hid_b[j];
                            for k in 0..d {
                                acc += row[k] * z_vec[k];
                            }
                            let (y, dy) = silu_f32(acc);
                            feat[d + j] = y;
                            hid_deriv[j] = dy;
                        }

                        g_feat.fill(0.0);

                        // Attribute-parallel binary decoder heads + BCE gradients.
                        for col in 0..c {
                            let dw = &dec_w[col * f_dim..(col + 1) * f_dim];
                            let mut logit = dec_b[col];
                            for k in 0..f_dim {
                                logit += dw[k] * feat[k];
                            }
                            let p = sigmoid_f32(logit);
                            let y = x_row[col];
                            let w_col = col_loss_w[col];
                            let gl = w_col * (p - y);
                            if !keep_col[col] {
                                let pc = (p as f64).clamp(1e-6, 1.0 - 1e-6);
                                bce_sum += if y > 0.5 { -pc.ln() } else { -(1.0 - pc).ln() };
                                bce_cnt += 1;
                            }
                            g_dec_b[col] += gl;
                            let gdw = &mut g_dec_w[col * f_dim..(col + 1) * f_dim];
                            for k in 0..f_dim {
                                gdw[k] += gl * feat[k];
                                g_feat[k] += gl * dw[k];
                            }
                        }

                        // Nonlinear residual continuous target heads + weighted MSE gradients.
                        for t in 0..t_cnt {
                            let head = &target_heads[t];
                            let mut out = head.b2;
                            for k in 0..f_dim {
                                out += head.w_skip[k] * feat[k];
                            }
                            for j in 0..th {
                                let row = &head.w1[j * f_dim..(j + 1) * f_dim];
                                let mut acc = head.b1[j];
                                for k in 0..f_dim {
                                    acc += row[k] * feat[k];
                                }
                                let (hy, hdy) = silu_f32(acc);
                                th_h[j] = hy;
                                th_dh[j] = hdy;
                                out += head.w2[j] * hy;
                            }
                            let (y_hat, d_sp) = softplus4_f32(out);
                            let y_true = table.targets[t][row_id];
                            let diff = y_hat - y_true;
                            tgt_mse_sum += (diff as f64) * (diff as f64);
                            tgt_cnt += 1;

                            let tail_w = if y_true > tgt_raw_means[t] { 1.4 } else { 1.0 };
                            let g_out = (2.0 * cfg.target_loss_weight * tail_w * diff) * d_sp;
                            g_th_b2[t] += g_out;
                            for k in 0..f_dim {
                                g_th_skip[t][k] += g_out * feat[k];
                                g_feat[k] += g_out * head.w_skip[k];
                            }
                            for j in 0..th {
                                g_th_w2[t][j] += g_out * th_h[j];
                                let g_h = g_out * head.w2[j] * th_dh[j];
                                g_th_b1[t][j] += g_h;
                                let row = &head.w1[j * f_dim..(j + 1) * f_dim];
                                let gw1 = &mut g_th_w1[t][j * f_dim..(j + 1) * f_dim];
                                for k in 0..f_dim {
                                    gw1[k] += g_h * feat[k];
                                    g_feat[k] += g_h * row[k];
                                }
                            }
                        }

                        // Backprop through shared 1-step nonlinear denoiser into z.
                        g_z.copy_from_slice(&g_feat[..d]);
                        for j in 0..h {
                            let g_pre = g_feat[d + j] * hid_deriv[j];
                            g_hid_b[j] += g_pre;
                            let row = &hid_w[j * d..(j + 1) * d];
                            let ghw = &mut g_hid_w[j * d..(j + 1) * d];
                            for k in 0..d {
                                ghw[k] += g_pre * z_vec[k];
                                g_z[k] += g_pre * row[k];
                            }
                        }

                        // Backprop into sparse attribute-parallel encoder.
                        for k in 0..d {
                            g_z[k] *= keep_scale;
                            sum_gz_for_shift[k] += g_z[k];
                        }
                        for w_idx in 0..wpr {
                            let mut word = table.words[base + w_idx];
                            let col_base = w_idx << 6;
                            while word != 0 {
                                let tz = word.trailing_zeros() as usize;
                                let col = col_base + tz;
                                if col < c && keep_col[col] {
                                    let gew = &mut g_enc_w[col * d..(col + 1) * d];
                                    for k in 0..d {
                                        gew[k] += g_z[k];
                                    }
                                }
                                word &= word - 1;
                            }
                        }
                        for t in 0..t_cnt {
                            if keep_tgt[t] {
                                let zt = quantile_gauss_target(table.targets[t][row_id], &tgt_quantiles[t]);
                                let gew = &mut g_enc_t[t * d..(t + 1) * d];
                                for k in 0..d {
                                    gew[k] += zt * g_z[k];
                                }
                            }
                        }
                    }

                    // Apply centered shift gradient once for all 32 rows in this sub-batch.
                    for col in 0..c {
                        if keep_col[col] {
                            let mc = col_means[col];
                            let gew = &mut g_enc_w[col * d..(col + 1) * d];
                            for k in 0..d {
                                gew[k] -= mc * sum_gz_for_shift[k];
                            }
                        }
                    }

                    SubGrad {
                        enc_w: g_enc_w,
                        enc_t: g_enc_t,
                        hid_w: g_hid_w,
                        hid_b: g_hid_b,
                        dec_w: g_dec_w,
                        dec_b: g_dec_b,
                        th_skip: g_th_skip,
                        th_w1: g_th_w1,
                        th_b1: g_th_b1,
                        th_w2: g_th_w2,
                        th_b2: g_th_b2,
                        bce_sum,
                        bce_cnt,
                        tgt_mse_sum,
                        tgt_cnt,
                    }
                })
                .collect();

            // Reduce sub-batch gradients and apply AdamW step.
            let mut g_enc_w = vec![0.0f32; enc_w.len()];
            let mut g_enc_t = vec![0.0f32; enc_tgt_w.len()];
            let mut g_hid_w = vec![0.0f32; hid_w.len()];
            let mut g_hid_b = vec![0.0f32; hid_b.len()];
            let mut g_dec_w = vec![0.0f32; dec_w.len()];
            let mut g_dec_b = vec![0.0f32; dec_b.len()];
            let mut g_th_skip: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w_skip.len()]).collect();
            let mut g_th_w1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w1.len()]).collect();
            let mut g_th_b1: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.b1.len()]).collect();
            let mut g_th_w2: Vec<Vec<f32>> = target_heads.iter().map(|th| vec![0.0; th.w2.len()]).collect();
            let mut g_th_b2 = vec![0.0f32; t_cnt];

            let mut step_bce = 0.0f64;
            let mut step_bce_cnt = 0usize;
            let mut step_tmse = 0.0f64;
            let mut step_tcnt = 0usize;

            for sg in &sub_grads {
                for i in 0..g_enc_w.len() { g_enc_w[i] += sg.enc_w[i]; }
                for i in 0..g_enc_t.len() { g_enc_t[i] += sg.enc_t[i]; }
                for i in 0..g_hid_w.len() { g_hid_w[i] += sg.hid_w[i]; }
                for i in 0..g_hid_b.len() { g_hid_b[i] += sg.hid_b[i]; }
                for i in 0..g_dec_w.len() { g_dec_w[i] += sg.dec_w[i]; }
                for i in 0..g_dec_b.len() { g_dec_b[i] += sg.dec_b[i]; }
                for t in 0..t_cnt {
                    for i in 0..g_th_skip[t].len() { g_th_skip[t][i] += sg.th_skip[t][i]; }
                    for i in 0..g_th_w1[t].len() { g_th_w1[t][i] += sg.th_w1[t][i]; }
                    for i in 0..g_th_b1[t].len() { g_th_b1[t][i] += sg.th_b1[t][i]; }
                    for i in 0..g_th_w2[t].len() { g_th_w2[t][i] += sg.th_w2[t][i]; }
                    g_th_b2[t] += sg.th_b2[t];
                }
                step_bce += sg.bce_sum;
                step_bce_cnt += sg.bce_cnt;
                step_tmse += sg.tgt_mse_sum;
                step_tcnt += sg.tgt_cnt;
            }

            let t_step = (step + 1) as i32;
            let wd = 2e-4f32;
            adamw_update(&mut enc_w, &g_enc_w, &mut m_enc_w, &mut v_enc_w, inv_batch, lr, wd, t_step);
            adamw_update(&mut enc_tgt_w, &g_enc_t, &mut m_enc_t, &mut v_enc_t, inv_batch, lr, wd, t_step);
            adamw_update(&mut hid_w, &g_hid_w, &mut m_hid_w, &mut v_hid_w, inv_batch, lr, wd, t_step);
            adamw_update(&mut hid_b, &g_hid_b, &mut m_hid_b, &mut v_hid_b, inv_batch, lr, 0.0, t_step);
            adamw_update(&mut dec_w, &g_dec_w, &mut m_dec_w, &mut v_dec_w, inv_batch, lr, wd, t_step);
            adamw_update(&mut dec_b, &g_dec_b, &mut m_dec_b, &mut v_dec_b, inv_batch, lr, 0.0, t_step);
            for t in 0..t_cnt {
                adamw_update(&mut target_heads[t].w_skip, &g_th_skip[t], &mut m_th_skip[t], &mut v_th_skip[t], inv_batch, lr, wd, t_step);
                adamw_update(&mut target_heads[t].w1, &g_th_w1[t], &mut m_th_w1[t], &mut v_th_w1[t], inv_batch, lr, wd, t_step);
                adamw_update(&mut target_heads[t].b1, &g_th_b1[t], &mut m_th_b1[t], &mut v_th_b1[t], inv_batch, lr, 0.0, t_step);
                adamw_update(&mut target_heads[t].w2, &g_th_w2[t], &mut m_th_w2[t], &mut v_th_w2[t], inv_batch, lr, wd, t_step);
                let mut b2_arr = [target_heads[t].b2];
                let gb2_arr = [g_th_b2[t]];
                let mut mb2_arr = [m_th_b2[t]];
                let mut vb2_arr = [v_th_b2[t]];
                adamw_update(&mut b2_arr, &gb2_arr, &mut mb2_arr, &mut vb2_arr, inv_batch, lr, 0.0, t_step);
                target_heads[t].b2 = b2_arr[0];
                m_th_b2[t] = mb2_arr[0];
                v_th_b2[t] = vb2_arr[0];
            }

            if step + 1 == cfg.train_steps {
                final_masked_bce = step_bce / (step_bce_cnt.max(1) as f64);
                final_target_mse = step_tmse / (step_tcnt.max(1) as f64);
            }
        }

        let mut enc_base_shift = vec![0.0f32; d];
        for col in 0..c {
            let mc = col_means[col];
            let ew = &enc_w[col * d..(col + 1) * d];
            for k in 0..d {
                enc_base_shift[k] -= mc * ew[k];
            }
        }

        let mut model = Self {
            num_cols: c,
            num_targets: t_cnt,
            latent_dim: d,
            hidden_dim: h,
            feat_dim: f_dim,
            col_means,
            tgt_raw_means,
            tgt_quantiles,
            enc_w,
            enc_tgt_w,
            enc_base_shift,
            hid_w,
            hid_b,
            dec_w_i8: Vec::new(),
            dec_scales: Vec::new(),
            dec_b,
            dec_w,
            target_heads,
            final_masked_bce,
            final_target_mse,
            train_seconds: t_start.elapsed().as_secs_f64(),
        };
        model.quantize_decoder_weights();
        model
    }
}

fn adamw_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    inv_batch: f32,
    lr: f32,
    wd: f32,
    t_step: i32,
) {
    let beta1 = 0.9f32;
    let beta2 = 0.99f32;
    let bc1 = 1.0 - beta1.powi(t_step);
    let bc2 = 1.0 - beta2.powi(t_step);
    let step_lr = lr / bc1;
    let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
    let decay = 1.0 - lr * wd;
    for i in 0..params.len() {
        let g = (grads[i] * inv_batch).clamp(-5.0, 5.0);
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        let denom = v[i].sqrt() * inv_sqrt_bc2 + 1e-7;
        params[i] = params[i] * decay - step_lr * (m[i] / denom);
    }
}

/// Fast 3-iteration subspace warm-start on up to 24,576 rows of `[X_tilde, 2.0 * Y_tilde]`
/// so the latent space begins aligned with global cross-attribute + target geometry.
fn spectral_warmstart_encoder(
    table: &BitTable,
    d: usize,
    col_means: &[f32],
    tgt_quantiles: &[Vec<f32>],
    rng: &mut ChaCha8Rng,
) -> (Vec<f32>, Vec<f32>) {
    let n = table.num_rows;
    let c = table.num_cols;
    let t_cnt = table.targets.len();
    let c_ext = c + t_cnt;
    let wpr = table.words_per_row;
    let ns = n.min(24_576);
    let stride = (n / ns).max(1);
    let rows: Vec<usize> = (0..ns).map(|i| (i * stride) % n).collect();
    let tgt_w = 2.0f64;

    // Random Gaussian right basis V in R^{c_ext x d}.
    let mut v_mat = vec![0.0f64; c_ext * d];
    for val in &mut v_mat {
        *val = rng.gen_range(-1.0f64..1.0f64);
    }
    let mut active_r = orthonormalize_columns(&mut v_mat, c_ext, d);
    let mut u_mat = vec![0.0f64; ns * active_r];

    for _ in 0..3 {
        let mut shift = vec![0.0f64; active_r];
        for col in 0..c {
            let mc = col_means[col] as f64;
            for k in 0..active_r {
                shift[k] += mc * v_mat[col * active_r + k];
            }
        }
        u_mat.par_chunks_mut(active_r).enumerate().for_each(|(a, u_row)| {
            let row_id = rows[a];
            for k in 0..active_r {
                u_row[k] = -shift[k];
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
                            u_row[k] += v_mat[col * active_r + k];
                        }
                    }
                    word &= word - 1;
                }
            }
            for t in 0..t_cnt {
                let zt = tgt_w * (quantile_gauss_target(table.targets[t][row_id], &tgt_quantiles[t]) as f64);
                for k in 0..active_r {
                    u_row[k] += zt * v_mat[(c + t) * active_r + k];
                }
            }
        });
        let kept_u = orthonormalize_columns(&mut u_mat, ns, active_r);
        if kept_u == 0 {
            break;
        }
        if kept_u < active_r {
            let mut packed = vec![0.0f64; ns * kept_u];
            for a in 0..ns {
                for k in 0..kept_u {
                    packed[a * kept_u + k] = u_mat[a * active_r + k];
                }
            }
            u_mat = packed;
            active_r = kept_u;
        }

        // Accumulate V = A^T * U
        let mut sum_u = vec![0.0f64; active_r];
        for a in 0..ns {
            for k in 0..active_r {
                sum_u[k] += u_mat[a * active_r + k];
            }
        }
        v_mat = vec![0.0f64; c_ext * active_r];
        for (a, &row_id) in rows.iter().enumerate() {
            let u_row = &u_mat[a * active_r..(a + 1) * active_r];
            let base = row_id * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        for k in 0..active_r {
                            v_mat[col * active_r + k] += u_row[k];
                        }
                    }
                    word &= word - 1;
                }
            }
            for t in 0..t_cnt {
                let zt = tgt_w * (quantile_gauss_target(table.targets[t][row_id], &tgt_quantiles[t]) as f64);
                for k in 0..active_r {
                    v_mat[(c + t) * active_r + k] += zt * u_row[k];
                }
            }
        }
        for col in 0..c {
            let mc = col_means[col] as f64;
            for k in 0..active_r {
                v_mat[col * active_r + k] -= mc * sum_u[k];
            }
        }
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
            u_mat.truncate(ns * active_r);
        }
    }

    // Scale each column of V so latent coordinates have ~unit standard deviation across the sample.
    let mut enc_w = vec![0.0f32; c * d];
    let mut enc_tgt_w = vec![0.0f32; t_cnt * d];
    let mut col_std = vec![1.0f64; active_r];
    if active_r > 0 {
        let mut shift = vec![0.0f64; active_r];
        for col in 0..c {
            let mc = col_means[col] as f64;
            for k in 0..active_r {
                shift[k] += mc * v_mat[col * active_r + k];
            }
        }
        let mut var_k = vec![0.0f64; active_r];
        let mut z_tmp = vec![0.0f64; active_r];
        for &row_id in &rows {
            for k in 0..active_r {
                z_tmp[k] = -shift[k];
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
                            z_tmp[k] += v_mat[col * active_r + k];
                        }
                    }
                    word &= word - 1;
                }
            }
            for t in 0..t_cnt {
                let zt = tgt_w * (quantile_gauss_target(table.targets[t][row_id], &tgt_quantiles[t]) as f64);
                for k in 0..active_r {
                    z_tmp[k] += zt * v_mat[(c + t) * active_r + k];
                }
            }
            for k in 0..active_r {
                var_k[k] += z_tmp[k] * z_tmp[k];
            }
        }
        for k in 0..active_r {
            col_std[k] = (var_k[k] / (ns.max(1) as f64)).sqrt().max(0.25);
        }
    }

    for col in 0..c {
        for k in 0..active_r {
            enc_w[col * d + k] = (v_mat[col * active_r + k] / col_std[k]) as f32;
        }
        for k in active_r..d {
            enc_w[col * d + k] = rng.gen_range(-0.02f32..0.02f32);
        }
    }
    for t in 0..t_cnt {
        for k in 0..active_r {
            enc_tgt_w[t * d + k] = (tgt_w * v_mat[(c + t) * active_r + k] / col_std[k]) as f32;
        }
        for k in active_r..d {
            enc_tgt_w[t * d + k] = rng.gen_range(-0.02f32..0.02f32);
        }
    }
    (enc_w, enc_tgt_w)
}

/// One aggregated latent cell storing `(z_bar, L_m)` + exact 2-bit pure mask + target means + sparse overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionLatentCell {
    pub id: usize,
    pub count: usize,
    pub cov_rank: usize,
    /// Packed 2-bit pure state per column: `0 = pure 0`, `1 = pure 1`, `2 = mixed`.
    pub pure_mask: Vec<u8>,
    /// Cell latent mean `z_bar in R^d` (quantized to f16-precision `i16` + scale, stored dequantized in RAM).
    pub z_mean: Vec<f32>,
    /// Within-cell latent covariance factor `L_m in R^{d x r}` quantized to `i8` + per-factor `f32` scale.
    pub l_scales: Vec<f32>,
    pub l_factors_i8: Vec<i8>,
    /// Dequantized `L_m` (`cov_rank * latent_dim`, factor-major) kept ready for fast quadrature.
    #[serde(skip)]
    pub l_dense: Vec<f32>,
    /// Exact quantized continuous target means for multiplicative cell-mean conservation.
    pub target_means: Vec<f32>,
    /// Optional sparse 3-byte overrides `(col, mean_u8)` wherever `|mu_hat - mu_exact| > override_eps`,
    /// sorted by `col` for binary search.
    pub mean_overrides: Vec<(u16, u8)>,
}

/// Reusable scratch buffers eliminating per-cell heap allocations in hot query loops.
pub struct DiffusionQueryScratch {
    active: Vec<(usize, bool, Option<f64>)>,
    z_pt: Vec<f32>,
    feats: Vec<f32>,
    logits: Vec<f64>,
    prod: Vec<f64>,
    tgt_vals: Vec<f64>,
}

impl DiffusionQueryScratch {
    pub fn new(latent_dim: usize, feat_dim: usize, max_s: usize) -> Self {
        Self {
            active: Vec::with_capacity(8),
            z_pt: vec![0.0f32; latent_dim],
            feats: vec![0.0f32; max_s * feat_dim],
            logits: vec![0.0f64; max_s],
            prod: vec![1.0f64; max_s],
            tgt_vals: vec![0.0f64; max_s],
        }
    }
}

impl DiffusionLatentCell {
    #[inline]
    pub fn pure_state(&self, col: usize) -> u8 {
        let byte = self.pure_mask[col >> 2];
        let shift = (col & 3) << 1;
        (byte >> shift) & 0x03
    }

    #[inline]
    pub fn lookup_override(&self, col: usize) -> Option<f64> {
        let key = col as u16;
        self.mean_overrides
            .binary_search_by_key(&key, |&(c, _)| c)
            .ok()
            .map(|idx| (self.mean_overrides[idx].1 as f64) / 255.0)
    }

    pub fn compressed_bytes(&self) -> usize {
        let header = 8 + self.target_means.len() * 4;
        // z_mean stored as i16 (2 bytes/dim) + 4-byte scale
        let mean_bytes = 4 + self.z_mean.len() * 2;
        // L_m stored as i8 + f32 scale per factor
        let cov_bytes = self.l_scales.len() * 4 + self.l_factors_i8.len();
        let override_bytes = self.mean_overrides.len() * 3;
        header + self.pure_mask.len() + mean_bytes + cov_bytes + override_bytes
    }

    /// Evaluate `E_{D_m}[prod_j P_j]` or `E_{D_m}[Y_t * prod_j P_j]` by pushing whitened sigma points
    /// `z_{m,s} = z_bar_m + L_m xi_s` through the shared 1-step nonlinear denoiser and ONLY the `k`
    /// queried coordinate heads.
    pub fn eval_query(
        &self,
        model: &DiffusionLatentModel,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
    ) -> f64 {
        let mut scratch = DiffusionQueryScratch::new(
            model.latent_dim,
            model.feat_dim,
            quad.num_points.max(1),
        );
        self.eval_query_with_scratch(model, predicates, target_idx, quad, &mut scratch)
    }

    /// Zero-allocation SIMD-friendly cell evaluation reusing `scratch`.
    pub fn eval_query_with_scratch(
        &self,
        model: &DiffusionLatentModel,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
        scratch: &mut DiffusionQueryScratch,
    ) -> f64 {
        let k = predicates.len();
        if k == 0 {
            return match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
        }

        // Exact pure 0/1 short-circuit.
        scratch.active.clear();
        for &(col, neg) in predicates {
            let st = self.pure_state(col);
            if st == 0 {
                if !neg {
                    return 0.0;
                }
            } else if st == 1 {
                if neg {
                    return 0.0;
                }
            } else {
                scratch.active.push((col, neg, self.lookup_override(col)));
            }
        }

        if scratch.active.is_empty() {
            return match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
        }

        // Fast exact O(1) override path for 1-way marginal without continuous target.
        if scratch.active.len() == 1 && target_idx.is_none() {
            if let Some(p_ov) = scratch.active[0].2 {
                return if scratch.active[0].1 { 1.0 - p_ov } else { p_ov };
            }
        }

        let d = model.latent_dim;
        let f_dim = model.feat_dim;
        let r = self.cov_rank;
        let s_pts = if r == 0 { 1 } else { quad.num_points };
        let inv_s = 1.0 / (s_pts as f64);

        // 1. Compute 1-step nonlinear latent features phi(z_{m,s}) for all S sigma points in f32.
        for s in 0..s_pts {
            scratch.z_pt[..d].copy_from_slice(&self.z_mean[..d]);
            if r > 0 {
                let xi = &quad.points[s * r..(s + 1) * r];
                for f in 0..r {
                    let xf = xi[f] as f32;
                    let l_row = &self.l_dense[f * d..(f + 1) * d];
                    for j in 0..d {
                        scratch.z_pt[j] += l_row[j] * xf;
                    }
                }
            }
            model.eval_latent_features_f32(&scratch.z_pt, &mut scratch.feats[s * f_dim..(s + 1) * f_dim]);
        }

        // 2. Evaluate ONLY the k active coordinate heads (with exact Newton logit calibration on overrides!).
        for s in 0..s_pts {
            scratch.prod[s] = 1.0;
        }
        let m_act = scratch.active.len();
        for idx in 0..m_act {
            let (col, neg, ov_opt) = scratch.active[idx];
            for s in 0..s_pts {
                scratch.logits[s] =
                    model.eval_col_logit_f32(col, &scratch.feats[s * f_dim..(s + 1) * f_dim]);
            }
            let delta = if let Some(p_target) = ov_opt {
                calibrate_logit_shift_newton(&scratch.logits[..s_pts], p_target)
            } else {
                0.0
            };
            for s in 0..s_pts {
                let p = sigmoid_f64(scratch.logits[s] + delta);
                scratch.prod[s] *= if neg { 1.0 - p } else { p };
            }
        }

        // 3. Optionally evaluate the continuous target head with exact cell-mean conservation.
        if let Some(t) = target_idx {
            let head = &model.target_heads[t];
            let mut mean_hat = 0.0f64;
            for s in 0..s_pts {
                let v = head.eval_f32(&scratch.feats[s * f_dim..(s + 1) * f_dim]);
                scratch.tgt_vals[s] = v;
                mean_hat += v;
            }
            mean_hat *= inv_s;
            let mu_exact = self.target_means[t] as f64;
            if mu_exact <= 0.0 {
                for s in 0..s_pts {
                    scratch.prod[s] = 0.0;
                }
            } else if mean_hat > 1e-8 {
                let ratio = mu_exact / mean_hat;
                if (0.15..=6.0).contains(&ratio) {
                    for s in 0..s_pts {
                        scratch.prod[s] *= scratch.tgt_vals[s] * ratio;
                    }
                } else {
                    let shift = mu_exact - mean_hat;
                    for s in 0..s_pts {
                        scratch.prod[s] *= (scratch.tgt_vals[s] + shift).max(0.0);
                    }
                }
            } else {
                for s in 0..s_pts {
                    scratch.prod[s] *= mu_exact;
                }
            }
        }

        // 4. Integrate over the S sigma points.
        let mut acc = 0.0f64;
        for s in 0..s_pts {
            acc += scratch.prod[s];
        }
        let val = acc * inv_s;
        if target_idx.is_none() {
            val.clamp(0.0, 1.0)
        } else {
            val.max(0.0)
        }
    }
}

/// Find scalar shift `delta` such that `(1/S) sum_s sigmoid(logits[s] + delta) == p_target`
/// via 5 damped Newton iterations (strictly monotone, converges to < 1e-7 in 2-3 steps).
#[inline]
fn calibrate_logit_shift_newton(logits: &[f64], p_target: f64) -> f64 {
    let p_t = p_target.clamp(1e-6, 1.0 - 1e-6);
    let inv_s = 1.0 / (logits.len().max(1) as f64);
    let mut delta = 0.0f64;
    for _ in 0..5 {
        let mut mean_p = 0.0f64;
        let mut deriv = 0.0f64;
        for &eta in logits {
            let p = sigmoid_f64(eta + delta);
            mean_p += p;
            deriv += p * (1.0 - p);
        }
        mean_p *= inv_s;
        deriv *= inv_s;
        let err = mean_p - p_t;
        if err.abs() < 1e-7 || deriv < 1e-9 {
            break;
        }
        delta -= (err / deriv).clamp(-4.0, 4.0);
    }
    delta
}

/// Tier 4 Attribute-Parallel Diffusion-Latent Cell Table.
#[derive(Debug, Clone)]
pub struct DiffusionLatentCellTable {
    pub dataset_name: String,
    pub method_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub k_min: usize,
    pub cov_rank: usize,
    pub override_eps: Option<f64>,
    pub model: DiffusionLatentModel,
    pub cells: Vec<DiffusionLatentCell>,
    /// Sparse inverted list: `nonzero_cells[col]` lists cell IDs where `pure_state(col) != 0`.
    pub nonzero_cells: Vec<Vec<u32>>,
    pub quad: GaussianQuadrature,
    /// Diagnostics measured during cell construction.
    pub mean_recon_rmse: f64,
    pub override_fraction: f64,
    pub mean_latent_var_captured: f64,
}

impl DiffusionLatentCellTable {
    /// Build a Tier 4 cell table from an already-trained `DiffusionLatentModel`, pre-encoded
    /// `latent_sketch` (`N * d`), and a verified partition `cell_members`.
    pub fn build_from_encoded(
        table: &BitTable,
        model: DiffusionLatentModel,
        latent_sketch: &RowSketch,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        cov_rank: usize,
        quad_pairs: usize,
        override_eps: Option<f64>,
    ) -> Result<Self, String> {
        let c = table.num_cols;
        let wpr = table.words_per_row;
        let t_cnt = table.targets.len();
        let d = model.latent_dim;
        let f_dim = model.feat_dim;
        let r = cov_rank.min(d);

        for (m, members) in cell_members.iter().enumerate() {
            if members.len() < k_min {
                return Err(format!("cell {m} has size {} < k_min={k_min}", members.len()));
            }
        }

        let quad = GaussianQuadrature::build(r, quad_pairs);
        let qmode = QuantMode::DyadicBits(8);
        let mask_bytes = c.div_ceil(4);

        let built: Vec<(DiffusionLatentCell, f64, usize, usize, f64)> = cell_members
            .par_iter()
            .enumerate()
            .map(|(m, members)| {
                let nm = members.len();
                let inv_nm = 1.0 / (nm as f64);

                // 1. Exact binary counts for pure 2-bit mask & optional override verification.
                let mut counts = vec![0u32; c];
                for &row_id in members {
                    let base = row_id * wpr;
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
                let mut pure_mask = vec![0u8; mask_bytes];
                let mut active_cols = Vec::new();
                for col in 0..c {
                    let st: u8 = if counts[col] == 0 {
                        0
                    } else if counts[col] as usize == nm {
                        1
                    } else {
                        active_cols.push(col);
                        2
                    };
                    pure_mask[col >> 2] |= st << ((col & 3) << 1);
                }

                // 2. Exact cell continuous target means.
                let mut target_means = Vec::with_capacity(t_cnt);
                for t in 0..t_cnt {
                    let tv = &table.targets[t];
                    let sum: f64 = members.iter().map(|&r_id| tv[r_id] as f64).sum();
                    target_means.push((sum * inv_nm) as f32);
                }

                // 3. Aggregate subject latent vectors inside cell m: mean z_bar and d x d covariance.
                let mut z_mean_f64 = vec![0.0f64; d];
                for &row_id in members {
                    let zr = latent_sketch.row(row_id);
                    for j in 0..d {
                        z_mean_f64[j] += zr[j] as f64;
                    }
                }
                for j in 0..d {
                    z_mean_f64[j] *= inv_nm;
                }

                // Quantize z_mean to i16 precision (2 bytes/dim + 4-byte scale) and use dequantized copy.
                let max_z = z_mean_f64
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()))
                    .max(1e-6);
                let z_scale = max_z / 32767.0;
                let z_mean: Vec<f32> = z_mean_f64
                    .iter()
                    .map(|&v| {
                        let q = (v / z_scale).round().clamp(-32767.0, 32767.0);
                        (q * z_scale) as f32
                    })
                    .collect();

                // Exact d x d latent covariance & top-r Jacobi eigendecomposition.
                let mut l_scales = Vec::new();
                let mut l_factors_i8 = Vec::new();
                let mut l_dense = Vec::new();
                let mut var_captured = 0.0f64;
                if r > 0 {
                    let mut cov = vec![0.0f64; d * d];
                    let mut dz = vec![0.0f64; d];
                    for &row_id in members {
                        let zr = latent_sketch.row(row_id);
                        for j in 0..d {
                            dz[j] = zr[j] as f64 - z_mean_f64[j];
                        }
                        for i in 0..d {
                            let di = dz[i];
                            for j in i..d {
                                cov[i * d + j] += di * dz[j];
                            }
                        }
                    }
                    let mut total_var = 0.0f64;
                    for i in 0..d {
                        for j in i..d {
                            let v = cov[i * d + j] * inv_nm;
                            cov[i * d + j] = v;
                            cov[j * d + i] = v;
                        }
                        total_var += cov[i * d + i].max(0.0);
                    }
                    let (evals, evecs) = jacobi_symmetric_eigen(&cov, d);
                    let mut top_var = 0.0f64;
                    l_scales = vec![0.0f32; r];
                    l_factors_i8 = vec![0i8; r * d];
                    l_dense = vec![0.0f32; r * d];
                    for f in 0..r {
                        let ev = evals[f].max(0.0);
                        top_var += ev;
                        let s_ev = ev.sqrt();
                        let mut max_abs = 0.0f64;
                        for j in 0..d {
                            max_abs = max_abs.max((evecs[j * d + f] * s_ev).abs());
                        }
                        if max_abs > 1e-12 {
                            let sc = (max_abs / 127.0) as f32;
                            let inv_sc = 1.0 / (sc as f64);
                            l_scales[f] = sc;
                            for j in 0..d {
                                let v = evecs[j * d + f] * s_ev;
                                let q = (v * inv_sc).round().clamp(-127.0, 127.0) as i8;
                                l_factors_i8[f * d + j] = q;
                                l_dense[f * d + j] = (q as f32) * sc;
                            }
                        }
                    }
                    var_captured = if total_var > 1e-12 {
                        (top_var / total_var).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                }

                // 4. Verify decoded 1-way marginals on active columns & store optional sparse overrides.
                let s_pts = if r == 0 { 1 } else { quad.num_points };
                let inv_s = 1.0 / (s_pts as f64);
                let mut z_pt = vec![0.0f64; d];
                let mut feats = vec![0.0f64; s_pts * f_dim];
                for s in 0..s_pts {
                    for j in 0..d {
                        z_pt[j] = z_mean[j] as f64;
                    }
                    if r > 0 {
                        let xi = &quad.points[s * r..(s + 1) * r];
                        for f in 0..r {
                            let xf = xi[f];
                            let l_row = &l_dense[f * d..(f + 1) * d];
                            for j in 0..d {
                                z_pt[j] += (l_row[j] as f64) * xf;
                            }
                        }
                    }
                    model.eval_latent_features_f64(&z_pt, &mut feats[s * f_dim..(s + 1) * f_dim]);
                }

                let mut sq_err_sum = 0.0f64;
                let mut mean_overrides = Vec::new();
                for &col in &active_cols {
                    let p_exact = (counts[col] as f64) * inv_nm;
                    let mut p_hat = 0.0f64;
                    for s in 0..s_pts {
                        let eta = model.eval_col_logit_f64(col, &feats[s * f_dim..(s + 1) * f_dim]);
                        p_hat += sigmoid_f64(eta);
                    }
                    p_hat *= inv_s;
                    let err = (p_hat - p_exact).abs();
                    sq_err_sum += err * err;
                    if let Some(eps) = override_eps {
                        if err > eps {
                            let pq = qmode.quantize(p_exact) as f64;
                            let u8_val = (pq * 255.0).round().clamp(1.0, 254.0) as u8;
                            mean_overrides.push((col as u16, u8_val));
                        }
                    }
                }
                let ov_cnt = mean_overrides.len();

                let cell = DiffusionLatentCell {
                    id: m,
                    count: nm,
                    cov_rank: r,
                    pure_mask,
                    z_mean,
                    l_scales,
                    l_factors_i8,
                    l_dense,
                    target_means,
                    mean_overrides,
                };
                (cell, sq_err_sum, active_cols.len(), ov_cnt, var_captured)
            })
            .collect();

        let mut cells = Vec::with_capacity(built.len());
        let mut total_sq = 0.0f64;
        let mut total_act = 0usize;
        let mut total_ov = 0usize;
        let mut total_vc = 0.0f64;
        for (cell, sq, act, ov, vc) in built {
            cells.push(cell);
            total_sq += sq;
            total_act += act;
            total_ov += ov;
            total_vc += vc;
        }

        let mut nonzero_cells = vec![Vec::new(); c];
        for cell in &cells {
            for col in 0..c {
                if cell.pure_state(col) != 0 {
                    nonzero_cells[col].push(cell.id as u32);
                }
            }
        }

        let total_entries = cells.len() * c;
        Ok(Self {
            dataset_name: table.name.clone(),
            method_name: method_name.into(),
            num_rows: table.num_rows,
            num_cols: c,
            k_min,
            cov_rank: r,
            override_eps,
            model,
            cells,
            nonzero_cells,
            quad,
            mean_recon_rmse: (total_sq / (total_act.max(1) as f64)).sqrt(),
            override_fraction: total_ov as f64 / (total_entries.max(1) as f64),
            mean_latent_var_captured: total_vc / (cell_members.len().max(1) as f64),
        })
    }

    pub fn total_compressed_bytes(&self) -> usize {
        let cell_bytes: usize = self.cells.iter().map(|c| c.compressed_bytes()).sum();
        self.model.decoder_compressed_bytes() + cell_bytes
    }

    /// Exact linear Mixture-of-Diffusion-Cells aggregation (`sum_m (n_m / N) * E_{D_m}[q]`),
    /// zero-allocation single-threaded across cells.
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());

        let mut scratch = DiffusionQueryScratch::new(
            self.model.latent_dim,
            self.model.feat_dim,
            self.quad.num_points.max(1),
        );
        let mut total = 0.0f64;
        if let Some(&(drv_col, _)) = driver {
            for &cid_u32 in &self.nonzero_cells[drv_col] {
                let cell = &self.cells[cid_u32 as usize];
                let val = cell.eval_query_with_scratch(
                    &self.model,
                    predicates,
                    target_idx,
                    &self.quad,
                    &mut scratch,
                );
                total += (cell.count as f64) * val;
            }
        } else {
            for cell in &self.cells {
                let val = cell.eval_query_with_scratch(
                    &self.model,
                    predicates,
                    target_idx,
                    &self.quad,
                    &mut scratch,
                );
                total += (cell.count as f64) * val;
            }
        }
        total * inv_n
    }

    /// Parallel Mixture-of-Diffusion-Cells aggregation across CPU cores for low interactive latency.
    pub fn evaluate_query_par(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());

        let total: f64 = if let Some(&(drv_col, _)) = driver {
            let list = &self.nonzero_cells[drv_col];
            if list.len() < 256 {
                return self.evaluate_query(predicates, target_idx);
            }
            list.par_chunks(128)
                .map(|chunk| {
                    let mut scratch = DiffusionQueryScratch::new(
                        self.model.latent_dim,
                        self.model.feat_dim,
                        self.quad.num_points.max(1),
                    );
                    let mut acc = 0.0f64;
                    for &cid_u32 in chunk {
                        let cell = &self.cells[cid_u32 as usize];
                        let val = cell.eval_query_with_scratch(
                            &self.model,
                            predicates,
                            target_idx,
                            &self.quad,
                            &mut scratch,
                        );
                        acc += (cell.count as f64) * val;
                    }
                    acc
                })
                .sum()
        } else {
            self.cells
                .par_chunks(128)
                .map(|chunk| {
                    let mut scratch = DiffusionQueryScratch::new(
                        self.model.latent_dim,
                        self.model.feat_dim,
                        self.quad.num_points.max(1),
                    );
                    let mut acc = 0.0f64;
                    for cell in chunk {
                        let val = cell.eval_query_with_scratch(
                            &self.model,
                            predicates,
                            target_idx,
                            &self.quad,
                            &mut scratch,
                        );
                        acc += (cell.count as f64) * val;
                    }
                    acc
                })
                .sum()
        };
        total * inv_n
    }
}
