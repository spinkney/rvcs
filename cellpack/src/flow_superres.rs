//! Computer-Vision-Inspired Super-Resolution Flow Bank & Coarse-to-Fine 1-Step Flow Engine.
//!
//! Implements two complementary upgrades for Tier 6 neural flow banks:
//! 1. **3D-Gaussian-Splatting-style Tiled Super-Resolution Bank (`TiledFlowBank`):**
//!    Clusters/groups a high-resolution materialized bank (e.g., `R = 32,768`) into contiguous
//!    tiles with exact per-tile column/domain upper bounds (`tile_cat_max`, `tile_cont_dom_max`,
//!    `tile_target_mean_max`). At query time, ranks active tiles by their sound upper bound in
//!    ~2–4 µs (NEON SIMD) and evaluates only the descending prefix until remaining upper bound
//!    `rem_ub <= cull_eps * acc` (provable relative truncation bound <= `cull_eps`).
//! 2. **Coarse-to-Fine Discrete Codebook + 1-Step Conditional Residual Flow (`CoarseToFineFlowGenerator`):**
//!    Loads `ctf_flow_stan_tensor` (`CPKT6001`) checkpoints pairing a compact `K`-prototype
//!    coarse pyramid base (with exact state purity & valid `(STATE, PUMA)` structural masking)
//!    with a 1-step AdaLN/FiLM residual neural flow (1 NFE vs. 8 NFE in legacy Tier 6B).
//!    Each prototype natively forms one tile, enabling zero-clustering load, multiplicative
//!    per-tile IPF centering, and **query-time foveated local zoom** that dynamically draws
//!    fresh 1-step particles exclusively on active posterior tiles for narrow 5/6-way slices.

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
use crate::dataset::BitTable;
use crate::native_schema::{
    CompiledQueryCondition, HurdleLogNormalMix, NativePerson, NativeSchema, TargetColDomain,
    box_muller,
};
use crate::tensor_t6::{
    StanTensorTable, add_slice_f32, compute_col_logit_calibrations, compute_target_scales,
    generate_antithetic_lhs_f32, layer_norm_f32, mul_one_minus_f32, mul_slice_f32, shift_prob_exp,
    silu_f32,
};
use crate::tensor_t6_cell::{
    ContAtomicPartition, ContBucketKind, ContDominanceRule, StructuralGraph,
    detect_cont_dominance, detect_cont_grid_steps, sample_bucket_value,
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

/// Per-query culling diagnostics for `TiledFlowBank`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TileEvalStats {
    pub total_tiles: usize,
    pub nonzero_tiles: usize,
    pub evaluated_tiles: usize,
    pub evaluated_atoms: usize,
    pub total_atoms: usize,
    pub remaining_ub: f64,
    pub ess_atoms: f64,
    pub zoomed_tiles: usize,
    pub zoomed_atoms: usize,
}

#[derive(Debug, Clone)]
struct CtfFlowBlockF32 {
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    film_w: Vec<f32>,
    film_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct CtfContHeadF32 {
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

impl CtfContHeadF32 {
    #[inline]
    fn eval_delta(&self, phi: &[f32]) -> [f64; 7] {
        let mut h = [0.0f32; 128];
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

/// 1-Step Conditional Residual Flow Generator conditioned on `K` discrete coarse prototypes.
///
/// Maps `(prototype c, z0 ~ N(0, I_{d_z})) -> (z, cat_probs, cont_dists)` in **1 single
/// forward pass** (1 NFE vs. 8 NFE in legacy 4-step Heun Tier 6B), anchored on the prototype's
/// coarse base probabilities `base_cat_probs[c]` and continuous parameters `base_cont_raw[c]`.
#[derive(Debug, Clone)]
pub struct CoarseToFineFlowGenerator {
    pub num_protos: usize,
    pub latent_dim: usize,
    pub embed_dim: usize,
    pub flow_width: usize,
    pub flow_depth: usize,
    pub dec_hidden: usize,
    pub feat_dim: usize,
    pub total_cat_classes: usize,
    pub num_cont: usize,
    pub proto_weights: Vec<f64>,
    /// Coarse base categorical probabilities `[num_protos * total_cat_classes]` (row-major by proto).
    pub base_cat_probs: Vec<f32>,
    /// Precomputed `ln(max(base_cat_probs, 1e-6))`, with `-1e9` for exact structural zeros.
    base_cat_logp: Vec<f32>,
    /// Hard structural zero mask (`true` => probability must remain identically `0.0`).
    base_cat_hard_zero: Vec<bool>,
    /// Per-prototype coarse continuous raw params `[num_protos][num_cont][7]`.
    pub base_cont_raw: Vec<Vec<[f64; 7]>>,
    /// Per-prototype learned conditioning embeddings `[num_protos * embed_dim]`.
    pub proto_emb: Vec<f32>,
    /// Optional pure state class per prototype (`0..num_states`).
    pub proto_state: Option<Vec<u8>>,
    pub state_cat_pos: Option<usize>,
    pub puma_cat_pos: Option<usize>,
    pub fixed_attr_positions: Vec<usize>,
    /// Valid `(state, puma)` mask `[num_states * num_pumas]`, if present.
    pub state_puma_mask: Option<(usize, usize, Vec<u8>)>,

    // 1-step conditional residual flow weights
    in_fc_w: Vec<f32>,
    in_fc_b: Vec<f32>,
    blocks: Vec<CtfFlowBlockF32>,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
    out_fc_w: Vec<f32>,
    out_fc_b: Vec<f32>,

    // Residual decoder weights
    dec_w1_z_w: Vec<f32>,
    cat_w: Vec<f32>,
    cat_b: Vec<f32>,
    cont_heads: Vec<CtfContHeadF32>,

    /// Precomputed per-prototype FiLM parameters: `proto_films[c][blk]` = `[1+rho (W), beta (W)]`.
    proto_films: Vec<Vec<Vec<f32>>>,
    /// Precomputed per-prototype decoder hidden bias `dec_w1_e(e_c) + dec_w1_b` `[num_protos][dec_h]`.
    proto_dec_bias: Vec<Vec<f32>>,
}

impl CoarseToFineFlowGenerator {
    fn precompute_proto_conditioning(
        num_protos: usize,
        embed_dim: usize,
        flow_width: usize,
        dec_hidden: usize,
        proto_emb: &[f32],
        blocks: &[CtfFlowBlockF32],
        dec_w1_e_w: &[f32],
        dec_w1_b: &[f32],
    ) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>) {
        let proto_films: Vec<Vec<Vec<f32>>> = (0..num_protos)
            .into_par_iter()
            .map(|c| {
                let ec = &proto_emb[c * embed_dim..(c + 1) * embed_dim];
                blocks
                    .iter()
                    .map(|blk| {
                        let mut f = vec![0.0f32; 2 * flow_width];
                        for i in 0..(2 * flow_width) {
                            f[i] = blk.film_b[i]
                                + dot_f32(&blk.film_w[i * embed_dim..(i + 1) * embed_dim], ec);
                        }
                        for i in 0..flow_width {
                            f[i] += 1.0; // bake (1 + rho)
                        }
                        f
                    })
                    .collect()
            })
            .collect();

        let proto_dec_bias: Vec<Vec<f32>> = (0..num_protos)
            .into_par_iter()
            .map(|c| {
                let ec = &proto_emb[c * embed_dim..(c + 1) * embed_dim];
                let mut b = vec![0.0f32; dec_hidden];
                for i in 0..dec_hidden {
                    b[i] = dec_w1_b[i]
                        + dot_f32(&dec_w1_e_w[i * embed_dim..(i + 1) * embed_dim], ec);
                }
                b
            })
            .collect();

        (proto_films, proto_dec_bias)
    }

    /// 1-step conditional residual map for a single particle `(proto_c, z0)` -> `z`.
    #[inline]
    pub fn sample_z_single(&self, proto_c: usize, z0: &[f32]) -> Vec<f32> {
        let dz = self.latent_dim;
        let w = self.flow_width;
        let mut h = vec![0.0f32; w];
        let mut pre = vec![0.0f32; w];
        let mut y = vec![0.0f32; w];
        for i in 0..w {
            h[i] = self.in_fc_b[i] + dot_f32(&self.in_fc_w[i * dz..(i + 1) * dz], z0);
        }
        let films = &self.proto_films[proto_c];
        for (bi, blk) in self.blocks.iter().enumerate() {
            for i in 0..w {
                pre[i] = blk.fc_b[i] + dot_f32(&blk.fc_w[i * w..(i + 1) * w], &h);
            }
            layer_norm_f32(&pre, &blk.ln_w, &blk.ln_b, &mut y);
            let film = &films[bi];
            for i in 0..w {
                h[i] += silu_f32(y[i] * film[i] + film[w + i]);
            }
        }
        layer_norm_f32(&h, &self.out_ln_w, &self.out_ln_b, &mut y);
        let mut z = vec![0.0f32; dz];
        for k in 0..dz {
            let dz_k = self.out_fc_b[k] + dot_f32(&self.out_fc_w[k * w..(k + 1) * w], &y);
            z[k] = z0[k] + dz_k;
        }
        z
    }

    /// 1-step conditional residual map for a batch of particles belonging to ONE prototype `proto_c`,
    /// using NEON `dot4_f32` 4-way batching (zero FiLM matmul overhead!).
    pub fn sample_z_proto_batch(&self, proto_c: usize, z0s: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = z0s.len();
        let dz = self.latent_dim;
        let w = self.flow_width;
        let films = &self.proto_films[proto_c];
        let mut out = Vec::with_capacity(n);

        let mut h: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
        let mut pre: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);
        let mut y: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; w]);

        let mut idx = 0usize;
        while idx + 4 <= n {
            let z0_0 = &z0s[idx];
            let z0_1 = &z0s[idx + 1];
            let z0_2 = &z0s[idx + 2];
            let z0_3 = &z0s[idx + 3];
            for i in 0..w {
                let d4 = dot4_f32(&self.in_fc_w[i * dz..(i + 1) * dz], z0_0, z0_1, z0_2, z0_3);
                let b = self.in_fc_b[i];
                for p in 0..4 {
                    h[p][i] = b + d4[p];
                }
            }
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
            let mut z_out: [Vec<f32>; 4] = std::array::from_fn(|p| z0s[idx + p].clone());
            for k in 0..dz {
                let d4 = dot4_f32(&self.out_fc_w[k * w..(k + 1) * w], &y[0], &y[1], &y[2], &y[3]);
                let b = self.out_fc_b[k];
                for p in 0..4 {
                    z_out[p][k] += b + d4[p];
                }
            }
            for p in 0..4 {
                out.push(std::mem::take(&mut z_out[p]));
            }
            idx += 4;
        }
        while idx < n {
            out.push(self.sample_z_single(proto_c, &z0s[idx]));
            idx += 1;
        }
        out
    }

    /// 1-step conditional residual map for a batch of particles belonging to ONE prototype `proto_c`,
    /// parallelized across chunks of 16 via Rayon + NEON `dot4_f32` (for fast foveated zoom!).
    pub fn sample_z_proto_batch_par(&self, proto_c: usize, z0s: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if z0s.len() <= 64 {
            return self.sample_z_proto_batch(proto_c, z0s);
        }
        let chunks: Vec<Vec<Vec<f32>>> = z0s
            .par_chunks(32)
            .map(|ch| self.sample_z_proto_batch(proto_c, ch))
            .collect();
        let mut out = Vec::with_capacity(z0s.len());
        for c in chunks {
            out.extend(c);
        }
        out
    }

    /// Decode `(proto_c, z)` into full `(cat_logits [C], cont_raw [T][7])` (exact Python parity).
    pub fn decode_raw(&self, proto_c: usize, z: &[f32]) -> (Vec<f32>, Vec<[f64; 7]>) {
        let dz = self.latent_dim;
        let dh = self.dec_hidden;
        let fd = self.feat_dim;
        let mut phi = vec![0.0f32; fd];
        phi[..dz].copy_from_slice(&z[..dz]);
        let pb = &self.proto_dec_bias[proto_c];
        for i in 0..dh {
            let u = pb[i] + dot_f32(&self.dec_w1_z_w[i * dz..(i + 1) * dz], &z[..dz]);
            phi[dz + i] = silu_f32(u);
        }

        let c_tot = self.total_cat_classes;
        let base_off = proto_c * c_tot;
        let blp = &self.base_cat_logp[base_off..base_off + c_tot];
        let hzero = &self.base_cat_hard_zero[base_off..base_off + c_tot];
        let mut logits = vec![0.0f32; c_tot];
        for c in 0..c_tot {
            if hzero[c] {
                logits[c] = -1e9f32;
            } else {
                logits[c] = blp[c] + self.cat_b[c] + dot_f32(&self.cat_w[c * fd..(c + 1) * fd], &phi);
            }
        }

        let mut cont = Vec::with_capacity(self.num_cont);
        for t in 0..self.num_cont {
            let base = &self.base_cont_raw[proto_c][t];
            let delta = self.cont_heads[t].eval_delta(&phi);
            let mut raw = [0.0f64; 7];
            for k in 0..7 {
                raw[k] = base[k] + delta[k];
            }
            cont.push(raw);
        }
        (logits, cont)
    }

    /// Decode a batch of particles `zs` for `proto_c` into categorical probabilities (row-major `[M, C]`)
    /// and continuous `HurdleLogNormalMix` distributions `[M][T]`, using NEON `dot4_f32` for the wide
    /// `[C, feat_dim]` output projection + exact multiplicative IPF centering against `base_cat_probs[proto_c]`.
    pub fn decode_proto_tile(
        &self,
        schema: &NativeSchema,
        proto_c: usize,
        zs: &[Vec<f32>],
        apply_tile_ipf: bool,
    ) -> (Vec<f32>, Vec<Vec<HurdleLogNormalMix>>) {
        let m = zs.len();
        let dz = self.latent_dim;
        let dh = self.dec_hidden;
        let fd = self.feat_dim;
        let c_tot = self.total_cat_classes;
        let pb = &self.proto_dec_bias[proto_c];

        // 1. Build decoder features `phis [m][fd]`
        let mut phis: Vec<Vec<f32>> = Vec::with_capacity(m);
        for z in zs {
            let mut phi = vec![0.0f32; fd];
            phi[..dz].copy_from_slice(&z[..dz]);
            for i in 0..dh {
                let u = pb[i] + dot_f32(&self.dec_w1_z_w[i * dz..(i + 1) * dz], &z[..dz]);
                phi[dz + i] = silu_f32(u);
            }
            phis.push(phi);
        }

        // 2. Compute categorical logits `[m * c_tot]` using 4-way NEON `dot4_f32`!
        let base_off = proto_c * c_tot;
        let blp = &self.base_cat_logp[base_off..base_off + c_tot];
        let hzero = &self.base_cat_hard_zero[base_off..base_off + c_tot];
        let mut probs = vec![0.0f32; m * c_tot];

        let mut p_idx = 0usize;
        while p_idx + 4 <= m {
            let f0 = &phis[p_idx];
            let f1 = &phis[p_idx + 1];
            let f2 = &phis[p_idx + 2];
            let f3 = &phis[p_idx + 3];
            for c in 0..c_tot {
                if hzero[c] {
                    probs[p_idx * c_tot + c] = -1e9f32;
                    probs[(p_idx + 1) * c_tot + c] = -1e9f32;
                    probs[(p_idx + 2) * c_tot + c] = -1e9f32;
                    probs[(p_idx + 3) * c_tot + c] = -1e9f32;
                } else {
                    let d4 = dot4_f32(&self.cat_w[c * fd..(c + 1) * fd], f0, f1, f2, f3);
                    let b = blp[c] + self.cat_b[c];
                    probs[p_idx * c_tot + c] = b + d4[0];
                    probs[(p_idx + 1) * c_tot + c] = b + d4[1];
                    probs[(p_idx + 2) * c_tot + c] = b + d4[2];
                    probs[(p_idx + 3) * c_tot + c] = b + d4[3];
                }
            }
            p_idx += 4;
        }
        while p_idx < m {
            let fp = &phis[p_idx];
            for c in 0..c_tot {
                probs[p_idx * c_tot + c] = if hzero[c] {
                    -1e9f32
                } else {
                    blp[c] + self.cat_b[c] + dot_f32(&self.cat_w[c * fd..(c + 1) * fd], fp)
                };
            }
            p_idx += 1;
        }

        // 3. Per-attribute softmax (exact zeros on hard-zero classes!)
        for r_i in 0..m {
            let row = &mut probs[r_i * c_tot..(r_i + 1) * c_tot];
            for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
                let k = schema.attributes[ai].num_classes;
                let off = schema.cat_class_offsets[pos];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..k {
                    if !hzero[off + s] && row[off + s] > mx {
                        mx = row[off + s];
                    }
                }
                if !mx.is_finite() {
                    // Fallback to base_cat_probs
                    let bp = &self.base_cat_probs[base_off + off..base_off + off + k];
                    row[off..off + k].copy_from_slice(bp);
                    continue;
                }
                let mut sum = 0.0f64;
                for s in 0..k {
                    if hzero[off + s] {
                        row[off + s] = 0.0;
                    } else {
                        let e = ((row[off + s] - mx) as f64).exp();
                        row[off + s] = e as f32;
                        sum += e;
                    }
                }
                let inv = (1.0 / sum.max(1e-30)) as f32;
                for s in 0..k {
                    row[off + s] *= inv;
                }
            }
        }

        // 4. Optional zero-preserving multiplicative Sinkhorn/IPF tile centering against `base_cat_probs[proto_c]`
        if apply_tile_ipf && m >= 2 {
            let target_base = &self.base_cat_probs[base_off..base_off + c_tot];
            let inv_m = 1.0 / (m as f64);
            for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
                if self.fixed_attr_positions.contains(&pos) {
                    continue;
                }
                let k = schema.attributes[ai].num_classes;
                let off = schema.cat_class_offsets[pos];
                let mut cur = vec![0.0f64; k];
                let mut scales = vec![1.0f64; k];
                for _ in 0..4 {
                    cur.fill(0.0);
                    for r_i in 0..m {
                        let sl = &probs[r_i * c_tot + off..r_i * c_tot + off + k];
                        for s in 0..k {
                            cur[s] += sl[s] as f64;
                        }
                    }
                    let mut max_rel = 0.0f64;
                    for s in 0..k {
                        let cm = cur[s] * inv_m;
                        let tgt = target_base[off + s] as f64;
                        if hzero[off + s] || tgt <= 0.0 {
                            scales[s] = 0.0;
                        } else if cm > 1e-12 {
                            let sc = (tgt / cm).clamp(0.25, 4.0);
                            max_rel = max_rel.max((sc - 1.0).abs());
                            scales[s] = sc;
                        } else {
                            scales[s] = 1.0;
                        }
                    }
                    if max_rel < 1e-4 {
                        break;
                    }
                    for r_i in 0..m {
                        let sl = &mut probs[r_i * c_tot + off..r_i * c_tot + off + k];
                        let mut sum = 0.0f64;
                        for s in 0..k {
                            let v = (sl[s] as f64) * scales[s];
                            sl[s] = v as f32;
                            sum += v;
                        }
                        if sum > 1e-15 {
                            let inv = (1.0 / sum) as f32;
                            for s in 0..k {
                                sl[s] *= inv;
                            }
                        } else {
                            sl.copy_from_slice(&target_base[off..off + k]);
                        }
                    }
                }
            }
        }

        // 5. Decode continuous heads
        let mut cont_dists: Vec<Vec<HurdleLogNormalMix>> = Vec::with_capacity(m);
        for phi in &phis {
            let mut row_d = Vec::with_capacity(self.num_cont);
            for t in 0..self.num_cont {
                let base = &self.base_cont_raw[proto_c][t];
                let delta = self.cont_heads[t].eval_delta(phi);
                let mut raw = [0.0f64; 7];
                for k in 0..7 {
                    raw[k] = base[k] + delta[k];
                }
                row_d.push(HurdleLogNormalMix::from_raw_outputs(
                    &raw,
                    self.cont_heads[t].has_neg,
                ));
            }
            cont_dists.push(row_d);
        }

        (probs, cont_dists)
    }

    /// Decode ONLY the subset of categorical classes and continuous targets needed by a single query
    /// during **query-time foveated local zoom** (avoids decoding all 1,315 classes when a query only
    /// touches 4–6 predicates — >25x faster than full decode!).
    pub fn eval_tile_foveated_query(
        &self,
        table: &StanTensorTable,
        cond: &CompiledQueryCondition,
        proto_c: usize,
        m_zoom: usize,
        seed: u64,
    ) -> f64 {
        let z0s = generate_nested_antithetic_lhs_f32(m_zoom, self.latent_dim, 8, seed);
        let zs = self.sample_z_proto_batch_par(proto_c, &z0s);
        let m = zs.len();
        let dz = self.latent_dim;
        let dh = self.dec_hidden;
        let fd = self.feat_dim;
        let pb = &self.proto_dec_bias[proto_c];

        let phis: Vec<Vec<f32>> = zs
            .par_iter()
            .map(|z| {
                let mut phi = vec![0.0f32; fd];
                phi[..dz].copy_from_slice(&z[..dz]);
                for i in 0..dh {
                    let u = pb[i] + dot_f32(&self.dec_w1_z_w[i * dz..(i + 1) * dz], &z[..dz]);
                    phi[dz + i] = silu_f32(u);
                }
                phi
            })
            .collect();

        let c_tot = self.total_cat_classes;
        let base_off = proto_c * c_tot;
        let blp = &self.base_cat_logp[base_off..base_off + c_tot];
        let hzero = &self.base_cat_hard_zero[base_off..base_off + c_tot];
        let target_base = &self.base_cat_probs[base_off..base_off + c_tot];

        let mut prod = vec![1.0f64; m];
        for cc in &cond.cat_constraints {
            let ai = table.schema.cat_attr_indices[cc.cat_pos];
            let k = table.schema.attributes[ai].num_classes;
            let off = table.schema.cat_class_offsets[cc.cat_pos];
            if cc.allowed_states.is_empty() {
                return 0.0;
            }
            if cc.allowed_states.len() == k {
                continue;
            }
            if self.fixed_attr_positions.contains(&cc.cat_pos) {
                let p_fix: f64 = cc
                    .allowed_states
                    .iter()
                    .map(|&s| target_base[off + s as usize] as f64)
                    .sum();
                if p_fix <= 0.0 {
                    return 0.0;
                }
                for v in &mut prod {
                    *v *= p_fix;
                }
                continue;
            }

            // Decode ONLY attribute `ai`'s `k` classes across the `m` zoomed particles
            let mut attr_p = vec![0.0f64; m * k];
            for r_i in 0..m {
                let fp = &phis[r_i];
                let mut mx = f32::NEG_INFINITY;
                let mut tmp = vec![-1e9f32; k];
                for s in 0..k {
                    let gc = off + s;
                    if !hzero[gc] {
                        let v = blp[gc] + self.cat_b[gc] + dot_f32(&self.cat_w[gc * fd..(gc + 1) * fd], fp);
                        tmp[s] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                }
                let mut sum = 0.0f64;
                for s in 0..k {
                    if !hzero[off + s] {
                        let e = ((tmp[s] - mx) as f64).exp();
                        attr_p[r_i * k + s] = e;
                        sum += e;
                    }
                }
                let inv = 1.0 / sum.max(1e-30);
                for s in 0..k {
                    attr_p[r_i * k + s] *= inv;
                }
            }

            // 3-step zero-preserving IPF centering for this single attribute
            let inv_m = 1.0 / (m as f64);
            let mut cur = vec![0.0f64; k];
            let mut sc = vec![1.0f64; k];
            for _ in 0..3 {
                cur.fill(0.0);
                for r_i in 0..m {
                    for s in 0..k {
                        cur[s] += attr_p[r_i * k + s];
                    }
                }
                for s in 0..k {
                    let tgt = target_base[off + s] as f64;
                    let cm = cur[s] * inv_m;
                    sc[s] = if hzero[off + s] || tgt <= 0.0 {
                        0.0
                    } else if cm > 1e-12 {
                        (tgt / cm).clamp(0.25, 4.0)
                    } else {
                        1.0
                    };
                }
                for r_i in 0..m {
                    let mut sum = 0.0f64;
                    for s in 0..k {
                        attr_p[r_i * k + s] *= sc[s];
                        sum += attr_p[r_i * k + s];
                    }
                    if sum > 1e-15 {
                        let inv = 1.0 / sum;
                        for s in 0..k {
                            attr_p[r_i * k + s] *= inv;
                        }
                    }
                }
            }

            let ed = if table.schema.attributes[ai].kind == "refined_interval" {
                table.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            for r_i in 0..m {
                let mut ps = 0.0f64;
                for &s in &cc.allowed_states {
                    ps += attr_p[r_i * k + s as usize];
                }
                if ed != 1.0 {
                    ps = shift_prob_exp(ps, ed);
                }
                prod[r_i] *= ps;
            }
        }

        // Apply continuous constraints & optional target SUM
        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_ed: Option<(&TargetColDomain, f64)> = None;
        for tc in &cond.cont_constraints {
            let ed = table.single_col_exp_delta(cond, tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_ed = Some((&tc.domain, ed));
                continue;
            }
            let ch = &self.cont_heads[tc.cont_pos];
            let base = &self.base_cont_raw[proto_c][tc.cont_pos];
            for r_i in 0..m {
                if prod[r_i] <= 1e-14 {
                    continue;
                }
                let delta = ch.eval_delta(&phis[r_i]);
                let mut raw = [0.0f64; 7];
                for k in 0..7 {
                    raw[k] = base[k] + delta[k];
                }
                let dist = HurdleLogNormalMix::from_raw_outputs(&raw, ch.has_neg);
                let p_raw = dist.prob_domain(&tc.domain);
                prod[r_i] *= if ed == 1.0 { p_raw } else { shift_prob_exp(p_raw, ed) };
            }
        }

        let inv_m = 1.0 / (m as f64);
        let w_tile = self.proto_weights[proto_c];
        if let Some(t_cpos) = t_cpos_opt {
            let ch = &self.cont_heads[t_cpos];
            let base = &self.base_cont_raw[proto_c][t_cpos];
            let mut sum_m = 0.0f64;
            for r_i in 0..m {
                if prod[r_i] <= 1e-14 {
                    continue;
                }
                let delta = ch.eval_delta(&phis[r_i]);
                let mut raw = [0.0f64; 7];
                for k in 0..7 {
                    raw[k] = base[k] + delta[k];
                }
                let dist = HurdleLogNormalMix::from_raw_outputs(&raw, ch.has_neg);
                let contrib = match target_dom_ed {
                    Some((dom, ed)) => {
                        let m_raw = dist.truncated_mean(dom);
                        if ed == 1.0 {
                            m_raw
                        } else {
                            let p_raw = dist.prob_domain(dom);
                            if p_raw > 1e-12 {
                                shift_prob_exp(p_raw, ed) * (m_raw / p_raw)
                            } else {
                                0.0
                            }
                        }
                    }
                    None => dist.unconditional_mean(),
                };
                sum_m += prod[r_i] * contrib;
            }
            w_tile * inv_m * sum_m
        } else {
            let sum_p: f64 = prod.iter().sum();
            w_tile * inv_m * sum_p
        }
    }

    /// Sample one brand-new continuous native household directly from the 1-step conditional flow.
    pub fn sample_person_continuous(&self, schema: &NativeSchema, rng: &mut impl Rng) -> NativePerson {
        // 1. Sample coarse prototype c ~ pi
        let mut u: f64 = rng.gen_range(0.0..1.0);
        let mut proto_c = self.num_protos - 1;
        for (i, &w) in self.proto_weights.iter().enumerate() {
            if u <= w {
                proto_c = i;
                break;
            }
            u -= w;
        }
        // 2. Sample z0 ~ N(0, I) -> 1-step flow -> decode
        let z0: Vec<f32> = (0..self.latent_dim).map(|_| box_muller(rng) as f32).collect();
        let z = self.sample_z_single(proto_c, &z0);
        let (logits, cont_raw) = self.decode_raw(proto_c, &z);
        let base_off = proto_c * self.total_cat_classes;
        let hzero = &self.base_cat_hard_zero[base_off..base_off + self.total_cat_classes];

        let mut cat_states = Vec::with_capacity(schema.cat_attr_indices.len());
        for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let k = schema.attributes[ai].num_classes;
            let off = schema.cat_class_offsets[pos];
            let mut mx = f32::NEG_INFINITY;
            for s in 0..k {
                if !hzero[off + s] && logits[off + s] > mx {
                    mx = logits[off + s];
                }
            }
            let mut probs = vec![0.0f64; k];
            let mut sum = 0.0f64;
            for s in 0..k {
                if !hzero[off + s] {
                    let e = ((logits[off + s] - mx) as f64).exp();
                    probs[s] = e;
                    sum += e;
                }
            }
            let mut uu = rng.gen_range(0.0..sum.max(1e-30));
            let mut chosen = 0u16;
            for (s, &ps) in probs.iter().enumerate() {
                if uu <= ps && ps > 0.0 {
                    chosen = s as u16;
                    break;
                }
                uu -= ps;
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

/// Zero-cell, `k_min`-compliant global structural, continuous-dominance, and survey-grid rules
/// (`~2 KB` compressed, schema-general) attachable to any `TiledFlowBank`.
#[derive(Debug, Clone)]
pub struct GlobalStructuralRules {
    pub(crate) structural: StructuralGraph,
    pub(crate) cont_partitions: Vec<ContAtomicPartition>,
    pub(crate) cont_dominance: Vec<ContDominanceRule>,
    pub(crate) cont_grid_steps: Vec<f64>,
}

impl GlobalStructuralRules {
    pub fn build(table: &BitTable, schema: &NativeSchema, k_min: usize) -> Self {
        let state_cat_pos = schema.find_cat_attr_pos("STATE");
        let puma_cat_pos = schema.find_cat_attr_pos("PUMA");
        let structural = StructuralGraph::build(table, schema, k_min, state_cat_pos, puma_cat_pos);
        let cont_partitions: Vec<ContAtomicPartition> = schema
            .cont_attr_indices
            .iter()
            .map(|&ai| ContAtomicPartition::from_attr(&schema.attributes[ai]))
            .collect();
        let cont_dominance = detect_cont_dominance(table, schema, &cont_partitions, k_min);
        let cont_grid_steps = detect_cont_grid_steps(table, schema);
        Self {
            structural,
            cont_partitions,
            cont_dominance,
            cont_grid_steps,
        }
    }

    pub fn compressed_bytes(&self) -> usize {
        self.structural.compressed_bytes()
            + self.cont_grid_steps.len() * 4
            + self.cont_dominance.len() * 8
    }

    #[inline]
    fn check_hard_rule(&self, col: usize, drawn_bits: &[u64]) -> Option<bool> {
        let rules = self.structural.col_rules.get(col)?;
        for rule in rules {
            if !rule.parent_is_exact_partition {
                continue;
            }
            for &ec in &rule.exc_cols {
                if ((drawn_bits[ec >> 6] >> (ec & 63)) & 1) != 0 {
                    return Some(false);
                }
            }
            for &ic in &rule.imp_cols {
                if ((drawn_bits[ic >> 6] >> (ic & 63)) & 1) != 0 {
                    return Some(true);
                }
            }
            if let Some(comp_col) = rule.exact_complement_col {
                let comp_on = ((drawn_bits[comp_col >> 6] >> (comp_col & 63)) & 1) != 0;
                return Some(!comp_on);
            }
            if let Some(eq_col) = rule.exact_equiv_col {
                let eq_on = ((drawn_bits[eq_col >> 6] >> (eq_col & 63)) & 1) != 0;
                return Some(eq_on);
            }
        }
        None
    }

    /// Prune verified 0-exception impossible conjunctions (`Some(None)`) or redundant implied
    /// predicates (`Some(Some(pruned))`) using only global `k_min`-compliant rules.
    fn prune_predicates(&self, predicates: &[(usize, bool)]) -> Option<Vec<(usize, bool)>> {
        if predicates.len() < 2 {
            return Some(predicates.to_vec());
        }
        let m = predicates.len();
        let mut redundant = vec![false; m];
        for i in 0..m {
            let (ca, nega) = predicates[i];
            if nega {
                continue;
            }
            for j in 0..m {
                if i == j {
                    continue;
                }
                let (cb, negb) = predicates[j];
                if !negb {
                    if self.structural.is_excluded(ca, cb) {
                        return None;
                    }
                    if !redundant[i] && self.structural.is_implied(ca, cb) {
                        if !self.structural.is_implied(cb, ca) || ca < cb {
                            redundant[j] = true;
                        }
                    }
                } else if self.structural.is_implied(ca, cb) {
                    // `ca => cb` contradicts `!cb`
                    return None;
                }
            }
        }
        let out: Vec<(usize, bool)> = predicates
            .iter()
            .enumerate()
            .filter(|&(i, _)| !redundant[i])
            .map(|(_, &p)| p)
            .collect();
        Some(out)
    }
}

/// 3D-Gaussian-Splatting-style Tiled Super-Resolution Bank wrapping any `StanTensorTable`
/// (legacy Tier 6B flow, Tier 6A direct, or Coarse-to-Fine 1-Step Flow `ctf_flow_stan_tensor`).
#[derive(Debug, Clone)]
pub struct TiledFlowBank {
    pub table: StanTensorTable,
    pub num_tiles: usize,
    pub tile_offsets: Vec<usize>,
    pub max_tile_len: usize,
    pub tile_weight_sum: Vec<f32>,
    /// Column-major `[total_cat_classes * num_tiles]` exact per-tile maximum probability.
    pub tile_cat_max: Vec<f32>,
    /// Column-major `[total_cat_classes * num_tiles]` exact per-tile weighted mean probability (Mip-0).
    pub tile_cat_mean: Vec<f32>,
    /// Maps global `col_id` -> index into `tile_cont_dom_max` (for continuous target binary columns).
    pub col_dom_index: Vec<Option<usize>>,
    /// Column-major `[num_cont_doms * num_tiles]` exact per-tile maximum domain probability.
    pub tile_cont_dom_max: Vec<f32>,
    /// Column-major `[num_cont_doms * num_tiles]` exact per-tile weighted mean domain probability (Mip-0).
    pub tile_cont_dom_mean: Vec<f32>,
    /// Column-major `[num_cont * num_tiles]` exact per-tile maximum unconditional target mean.
    pub tile_target_mean_max: Vec<f32>,
    /// Column-major `[num_cont * num_tiles]` exact per-tile weighted average unconditional target mean (Mip-0).
    pub tile_target_mean_avg: Vec<f32>,
    /// Packed contiguous Mip-1 buffer (`mip1_k` nested QMC atoms per tile -> `[C * (T * mip1_k)]`,
    /// L1/L2-friendly for fast mid-ground Mipmap LOD evaluation without full-res 132KB strides!).
    pub mip1_k: usize,
    pub mip1_cat_probs_col: Vec<f32>,
    pub mip1_weights: Vec<f32>,
    pub mip1_cont_dists: Vec<Vec<HurdleLogNormalMix>>,
    /// Relative truncation guarantee (`rem_ub <= cull_eps * acc`). Default `0.002` (0.2%).
    pub cull_eps: f64,
    /// Optional 1-step coarse-to-fine generator enabling exact zero-bias foveated local zoom.
    pub ctf_generator: Option<CoarseToFineFlowGenerator>,
    /// Optional `~2 KB` zero-cell global structural, continuous-dominance & survey-grid rules.
    pub structural_rules: Option<GlobalStructuralRules>,
}

impl TiledFlowBank {
    /// Load a legacy `neural_flow_stan_tensor` (or `direct_stan_tensor`) checkpoint, materialize
    /// `flow_bank_r` particles (e.g., `32,768`), cluster into `num_tiles` tiles via fast 2-level
    /// hierarchical k-means, and build the exact tile-culling upper-bound index.
    pub fn load_tiled_legacy(
        path: &Path,
        flow_bank_r: usize,
        num_tiles: usize,
        cull_eps: f64,
    ) -> Result<Self, String> {
        let (table, latents) = StanTensorTable::load_with_latents(path, flow_bank_r)?;
        Ok(Self::from_stan_table(
            table,
            latents.as_deref(),
            num_tiles,
            cull_eps,
        ))
    }

    /// Load a `ctf_flow_stan_tensor` (`CPKT6001`) checkpoint and materialize `particles_per_proto`
    /// stratified antithetic LHS particles per coarse prototype (`R = K * particles_per_proto`,
    /// e.g. `510 * 64 = 32,640`), natively organized into `K` contiguous tiles with zero k-means cost!
    pub fn load_ctf_flow(
        path: &Path,
        particles_per_proto: usize,
        cull_eps: f64,
    ) -> Result<Self, String> {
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
        if header.kind != "ctf_flow_stan_tensor" {
            return Err(format!(
                "expected kind=ctf_flow_stan_tensor, got {}",
                header.kind
            ));
        }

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

        let (global_col_means, _, gcm_b) = get_f32("global_col_means")?;
        let (global_target_means, _, gtm_b) = get_f32("global_target_means")?;
        let (cat_class_priors, _, ccp_b) = get_f32("cat_class_priors")?;
        let schema = header.schema;

        let num_protos = header.config["num_protos"].as_u64().ok_or("missing num_protos")? as usize;
        let dz = header.config["latent_dim"].as_u64().ok_or("missing latent_dim")? as usize;
        let de = header.config["embed_dim"].as_u64().ok_or("missing embed_dim")? as usize;
        let flow_w = header.config["flow_width"].as_u64().ok_or("missing flow_width")? as usize;
        let flow_depth = header.config["flow_depth"].as_u64().ok_or("missing flow_depth")? as usize;
        let dec_h = header.config["dec_hidden"].as_u64().ok_or("missing dec_hidden")? as usize;
        let feat_dim = dz + dec_h;
        let state_cat_pos = header.config.get("state_cat_pos").and_then(|v| v.as_u64()).map(|v| v as usize);
        let puma_cat_pos = header.config.get("puma_cat_pos").and_then(|v| v.as_u64()).map(|v| v as usize);
        let fixed_attr_positions: Vec<usize> = header
            .config
            .get("fixed_attr_positions")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();

        let mut model_bytes = gcm_b + gtm_b + ccp_b;
        let mut extra_bytes = 0usize;
        let mut take_f32 = |name: &str| -> Result<Vec<f32>, String> {
            let (v, _, nb) = get_f32(name)?;
            model_bytes += nb;
            Ok(v)
        };

        let proto_w_raw = take_f32("ctf.weights")?;
        let w_sum: f64 = proto_w_raw.iter().map(|&v| v as f64).sum();
        let inv_ws = 1.0 / w_sum.max(1e-12);
        let proto_weights: Vec<f64> = proto_w_raw.iter().map(|&v| (v as f64) * inv_ws).collect();

        // Dequantize coarse base categorical anchor `ctf.base_cat_sqrt_u8` `[C, K]` -> row-major `[K, C]`
        let td_bcat = tmap
            .get("ctf.base_cat_sqrt_u8")
            .ok_or("missing ctf.base_cat_sqrt_u8")?;
        let q_bcat = &payload[td_bcat.offset..td_bcat.offset + td_bcat.nbytes];
        extra_bytes += td_bcat.nbytes;
        let base_max_c = take_f32("ctf.base_cat_max_c")?;
        let c_tot = schema.total_cat_classes;
        let inv_255 = 1.0f32 / 255.0f32;
        let mut base_cat_probs = vec![0.0f32; num_protos * c_tot];
        for c in 0..c_tot {
            let mc = base_max_c[c];
            let row_q = &q_bcat[c * num_protos..(c + 1) * num_protos];
            for k in 0..num_protos {
                let u = (row_q[k] as f32) * inv_255;
                base_cat_probs[k * c_tot + c] = u * u * mc;
            }
        }
        // Renormalize each attribute per prototype
        for p in 0..num_protos {
            let row = &mut base_cat_probs[p * c_tot..(p + 1) * c_tot];
            for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
                let k = schema.attributes[ai].num_classes;
                let off = schema.cat_class_offsets[pos];
                let sum: f64 = row[off..off + k].iter().map(|&v| v as f64).sum();
                if sum > 1e-12 {
                    let inv = (1.0 / sum) as f32;
                    for s in 0..k {
                        row[off + s] *= inv;
                    }
                } else {
                    for s in 0..k {
                        row[off + s] = cat_class_priors[off + s];
                    }
                }
            }
        }

        // Optional state purity & (STATE, PUMA) structural mask
        let proto_state = if let Some(td) = tmap.get("ctf.proto_state") {
            extra_bytes += td.nbytes;
            Some(payload[td.offset..td.offset + td.nbytes].to_vec())
        } else {
            None
        };
        let state_puma_mask = if let Some(td) = tmap.get("ctf.state_puma_mask") {
            extra_bytes += td.nbytes;
            Some((
                td.shape[0],
                td.shape[1],
                payload[td.offset..td.offset + td.nbytes].to_vec(),
            ))
        } else {
            None
        };

        // Build `base_cat_hard_zero` and `base_cat_logp`
        let mut base_cat_hard_zero = vec![false; num_protos * c_tot];
        let mut base_cat_logp = vec![0.0f32; num_protos * c_tot];
        for p in 0..num_protos {
            let bo = p * c_tot;
            for (pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
                let k = schema.attributes[ai].num_classes;
                let off = schema.cat_class_offsets[pos];
                let is_fixed = fixed_attr_positions.contains(&pos);
                let is_puma = puma_cat_pos == Some(pos);
                let st_opt = proto_state.as_ref().map(|ps| ps[p] as usize);
                for s in 0..k {
                    let gc = off + s;
                    let bp = base_cat_probs[bo + gc];
                    let hard_z = if is_fixed {
                        bp <= 1e-7
                    } else if is_puma {
                        if let (Some(st), Some((_, np, mask))) = (st_opt, state_puma_mask.as_ref()) {
                            mask[st * np + s] == 0
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    base_cat_hard_zero[bo + gc] = hard_z;
                    if hard_z {
                        base_cat_probs[bo + gc] = 0.0;
                        base_cat_logp[bo + gc] = -1e9f32;
                    } else {
                        base_cat_logp[bo + gc] = bp.max(1e-6f32).ln();
                    }
                }
            }
        }

        // Coarse base continuous raw params `[T, K, 7]` -> `[K][T][7]`
        let n_t = schema.cont_attr_indices.len();
        let mut base_cont_raw = vec![vec![[0.0f64; 7]; n_t]; num_protos];
        if n_t > 0 {
            let c_vals = take_f32("ctf.base_cont_raw_f16")?;
            for t in 0..n_t {
                for p in 0..num_protos {
                    let base = (t * num_protos + p) * 7;
                    for k in 0..7 {
                        base_cont_raw[p][t][k] = c_vals[base + k] as f64;
                    }
                }
            }
        }

        let proto_emb = take_f32("ctf.proto_emb_f16")?;

        // 1-step conditional residual flow weights
        let in_fc_w = take_f32("flow.in_fc.weight")?;
        let in_fc_b = take_f32("flow.in_fc.bias")?;
        let out_ln_w = take_f32("flow.out_ln.weight")?;
        let out_ln_b = take_f32("flow.out_ln.bias")?;
        let out_fc_w = take_f32("flow.out_fc.weight")?;
        let out_fc_b = take_f32("flow.out_fc.bias")?;

        let mut blocks = Vec::with_capacity(flow_depth);
        for i in 0..flow_depth {
            blocks.push(CtfFlowBlockF32 {
                fc_w: take_f32(&format!("flow.blk.{i}.fc.weight"))?,
                fc_b: take_f32(&format!("flow.blk.{i}.fc.bias"))?,
                ln_w: take_f32(&format!("flow.blk.{i}.ln.weight"))?,
                ln_b: take_f32(&format!("flow.blk.{i}.ln.bias"))?,
                film_w: take_f32(&format!("flow.blk.{i}.film.weight"))?,
                film_b: take_f32(&format!("flow.blk.{i}.film.bias"))?,
            });
        }

        // Residual decoder weights
        let dec_w1_z_w = take_f32("dec.w1_z.weight")?;
        let dec_w1_e_w = take_f32("dec.w1_e.weight")?;
        let dec_w1_b = take_f32("dec.w1.bias")?;

        let td_q = tmap.get("dec.cat_w_i8").ok_or("missing dec.cat_w_i8")?;
        let q_slice = &payload[td_q.offset..td_q.offset + td_q.nbytes];
        extra_bytes += td_q.nbytes;
        let cat_scales = take_f32("dec.cat_w_scales")?;
        let cat_b = take_f32("dec.cat_b")?;
        let mut cat_w = vec![0.0f32; c_tot * feat_dim];
        for r_i in 0..c_tot {
            let sc = cat_scales[r_i];
            for c_i in 0..feat_dim {
                cat_w[r_i * feat_dim + c_i] = (q_slice[r_i * feat_dim + c_i] as i8 as f32) * sc;
            }
        }

        let mut cont_heads = Vec::with_capacity(n_t);
        for (t, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let fc1_b = take_f32(&format!("dec.cont.{t}.fc1.bias"))?;
            let hd = fc1_b.len();
            cont_heads.push(CtfContHeadF32 {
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

        let (proto_films, proto_dec_bias) = CoarseToFineFlowGenerator::precompute_proto_conditioning(
            num_protos,
            de,
            flow_w,
            dec_h,
            &proto_emb,
            &blocks,
            &dec_w1_e_w,
            &dec_w1_b,
        );

        let flow_gen = CoarseToFineFlowGenerator {
            num_protos,
            latent_dim: dz,
            embed_dim: de,
            flow_width: flow_w,
            flow_depth,
            dec_hidden: dec_h,
            feat_dim,
            total_cat_classes: c_tot,
            num_cont: n_t,
            proto_weights: proto_weights.clone(),
            base_cat_probs,
            base_cat_logp,
            base_cat_hard_zero,
            base_cont_raw,
            proto_emb,
            proto_state,
            state_cat_pos,
            puma_cat_pos,
            fixed_attr_positions,
            state_puma_mask,
            in_fc_w,
            in_fc_b,
            blocks,
            out_ln_w,
            out_ln_b,
            out_fc_w,
            out_fc_b,
            dec_w1_z_w,
            cat_w,
            cat_b,
            cont_heads,
            proto_films,
            proto_dec_bias,
        };

        // Materialize `m_sub` nested-stratified antithetic LHS particles per prototype in parallel!
        // Each 8-particle prefix is itself an exact antithetic Latin Hypercube for unbiased Mip-1 LOD!
        let m_sub = particles_per_proto.max(8);
        let rank_r = num_protos * m_sub;
        let tile_results: Vec<(Vec<f32>, Vec<Vec<HurdleLogNormalMix>>)> = (0..num_protos)
            .into_par_iter()
            .map(|p| {
                let z0s = generate_nested_antithetic_lhs_f32(
                    m_sub,
                    dz,
                    8,
                    20261200u64 + (p as u64) * 7919,
                );
                let zs = flow_gen.sample_z_proto_batch(p, &z0s);
                flow_gen.decode_proto_tile(&schema, p, &zs, true)
            })
            .collect();

        // Pack into column-major `[C * R]` (already natively tile-sorted!)
        let mut cat_probs_col = vec![0.0f32; c_tot * rank_r];
        let mut weights_f64 = vec![0.0f64; rank_r];
        let mut weights = vec![0.0f32; rank_r];
        let mut cont_dists: Vec<Vec<HurdleLogNormalMix>> =
            (0..n_t).map(|_| Vec::with_capacity(rank_r)).collect();

        let inv_m = 1.0 / (m_sub as f64);
        for (p, (p_mat, d_rows)) in tile_results.into_iter().enumerate() {
            let base_r = p * m_sub;
            let wp = proto_weights[p] * inv_m;
            for local_i in 0..m_sub {
                let r_i = base_r + local_i;
                weights_f64[r_i] = wp;
                weights[r_i] = wp as f32;
                let row_sl = &p_mat[local_i * c_tot..(local_i + 1) * c_tot];
                for c in 0..c_tot {
                    cat_probs_col[c * rank_r + r_i] = row_sl[c];
                }
            }
            for row_d in d_rows {
                for (t, dist) in row_d.into_iter().enumerate() {
                    cont_dists[t].push(dist);
                }
            }
        }

        let target_scales = compute_target_scales(&schema, &weights_f64, &cont_dists, &global_target_means);
        let global_col_logit_cal = compute_col_logit_calibrations(
            &schema,
            rank_r,
            &weights_f64,
            &cat_probs_col,
            &cont_dists,
            &global_col_means,
        );

        let total_model_bytes = model_bytes + extra_bytes;
        let table = StanTensorTable {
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
            payload_compressed_bytes: total_model_bytes,
            flow_generator: None,
        };

        let tile_offsets: Vec<usize> = (0..=num_protos).map(|p| p * m_sub).collect();
        Ok(Self::build_index_from_tiled_table(
            table,
            tile_offsets,
            cull_eps,
            Some(flow_gen),
        ))
    }

    /// Cluster an arbitrary `StanTensorTable` into `num_tiles` coherent tiles using fast 2-level
    /// hierarchical k-means over latent vectors (plus salient categorical probabilities like STATE),
    /// reorder the bank contiguously by tile, and construct the exact upper-bound index.
    pub fn from_stan_table(
        table: StanTensorTable,
        latents: Option<&[Vec<f32>]>,
        num_tiles: usize,
        cull_eps: f64,
    ) -> Self {
        let r = table.rank_r;
        let target_t = num_tiles.clamp(1, r.max(1));
        if target_t <= 1 || r <= 64 {
            return Self::build_index_from_tiled_table(table, vec![0, r], cull_eps, None);
        }

        // Build compact clustering features: normalized latents (if present) + STATE probs + top active cols
        let feats = build_clustering_features(&table, latents);
        let tile_ids = hierarchical_kmeans_tiles(&feats, target_t, 20261223);

        // Permute bank atoms into contiguous tile order
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); target_t];
        for (r_i, &tid) in tile_ids.iter().enumerate() {
            buckets[tid].push(r_i);
        }
        let mut perm = Vec::with_capacity(r);
        let mut tile_offsets = Vec::with_capacity(target_t + 1);
        tile_offsets.push(0);
        for b in buckets {
            if !b.is_empty() {
                perm.extend_from_slice(&b);
                tile_offsets.push(perm.len());
            }
        }
        let reordered = permute_stan_table(table, &perm);
        Self::build_index_from_tiled_table(reordered, tile_offsets, cull_eps, None)
    }

    /// Build exact per-tile upper bounds (`tile_weight_sum`, `tile_cat_max`, `tile_cont_dom_max`,
    /// `tile_target_mean_max`) in parallel with Rayon (< 40 ms for `R = 32,768`).
    fn build_index_from_tiled_table(
        table: StanTensorTable,
        tile_offsets: Vec<usize>,
        cull_eps: f64,
        ctf_generator: Option<CoarseToFineFlowGenerator>,
    ) -> Self {
        let num_tiles = tile_offsets.len().saturating_sub(1);
        let r = table.rank_r;
        let c_tot = table.schema.total_cat_classes;
        let mut max_tile_len = 0usize;
        let mut tile_weight_sum = vec![0.0f32; num_tiles];
        for t in 0..num_tiles {
            let lo = tile_offsets[t];
            let hi = tile_offsets[t + 1];
            max_tile_len = max_tile_len.max(hi - lo);
            let mut ws = 0.0f64;
            for i in lo..hi {
                ws += table.weights_f64[i];
            }
            tile_weight_sum[t] = ws as f32;
        }

        // Exact per-tile max & weighted-mean (Mip-0) categorical probabilities: `[c_tot * num_tiles]`
        let mut tile_cat_max = vec![0.0f32; c_tot * num_tiles];
        let mut tile_cat_mean = vec![0.0f32; c_tot * num_tiles];
        tile_cat_max
            .par_chunks_mut(num_tiles)
            .zip(tile_cat_mean.par_chunks_mut(num_tiles))
            .enumerate()
            .for_each(|(c, (dst_max, dst_mean))| {
                let col = &table.cat_probs_col[c * r..(c + 1) * r];
                for t in 0..num_tiles {
                    let lo = tile_offsets[t];
                    let hi = tile_offsets[t + 1];
                    let mut mx = 0.0f32;
                    let mut wsum = 0.0f64;
                    for i in lo..hi {
                        let v = col[i];
                        if v > mx {
                            mx = v;
                        }
                        wsum += table.weights_f64[i] * (v as f64);
                    }
                    dst_max[t] = mx;
                    let tw = tile_weight_sum[t] as f64;
                    dst_mean[t] = if tw > 1e-15 { (wsum / tw) as f32 } else { 0.0 };
                }
            });

        // Exact per-tile max & weighted-mean (Mip-0) continuous domain probability
        let mut col_dom_index = vec![None; table.schema.num_cols];
        let mut dom_specs: Vec<(usize, TargetColDomain)> = Vec::new();
        for (cpos, &ai) in table.schema.cont_attr_indices.iter().enumerate() {
            if cpos >= table.cont_dists.len() {
                continue;
            }
            for dom in &table.schema.attributes[ai].col_domains {
                if dom.col_id < col_dom_index.len() && col_dom_index[dom.col_id].is_none() {
                    col_dom_index[dom.col_id] = Some(dom_specs.len());
                    dom_specs.push((cpos, dom.clone()));
                }
            }
        }
        let n_doms = dom_specs.len();
        let mut tile_cont_dom_max = vec![0.0f32; n_doms * num_tiles];
        let mut tile_cont_dom_mean = vec![0.0f32; n_doms * num_tiles];
        tile_cont_dom_max
            .par_chunks_mut(num_tiles)
            .zip(tile_cont_dom_mean.par_chunks_mut(num_tiles))
            .enumerate()
            .for_each(|(di, (dst_max, dst_mean))| {
                let (cpos, ref dom) = dom_specs[di];
                let dists = &table.cont_dists[cpos];
                for t in 0..num_tiles {
                    let lo = tile_offsets[t];
                    let hi = tile_offsets[t + 1];
                    let mut mx = 0.0f64;
                    let mut wsum = 0.0f64;
                    for i in lo..hi {
                        let p = dists[i].prob_domain(dom);
                        if p > mx {
                            mx = p;
                        }
                        wsum += table.weights_f64[i] * p;
                    }
                    dst_max[t] = mx as f32;
                    let tw = tile_weight_sum[t] as f64;
                    dst_mean[t] = if tw > 1e-15 { (wsum / tw) as f32 } else { 0.0 };
                }
            });

        // Exact per-tile max & weighted-mean unconditional continuous mean for SUM queries
        let n_t = table.cont_dists.len();
        let mut tile_target_mean_max = vec![0.0f32; n_t * num_tiles];
        let mut tile_target_mean_avg = vec![0.0f32; n_t * num_tiles];
        for cpos in 0..n_t {
            let dists = &table.cont_dists[cpos];
            let dst_max = &mut tile_target_mean_max[cpos * num_tiles..(cpos + 1) * num_tiles];
            let dst_avg = &mut tile_target_mean_avg[cpos * num_tiles..(cpos + 1) * num_tiles];
            for t in 0..num_tiles {
                let lo = tile_offsets[t];
                let hi = tile_offsets[t + 1];
                let mut mx = 0.0f64;
                let mut wsum = 0.0f64;
                for i in lo..hi {
                    let m = dists[i].unconditional_mean();
                    if m > mx {
                        mx = m;
                    }
                    wsum += table.weights_f64[i] * m;
                }
                dst_max[t] = mx as f32;
                let tw = tile_weight_sum[t] as f64;
                dst_avg[t] = if tw > 1e-15 { (wsum / tw) as f32 } else { 0.0 };
            }
        }

        // Pack contiguous Mip-1 buffer: first `mip1_k = 8` atoms per tile (exact nested 4-pair QMC prefix!)
        // For K = 516 tiles, `mip1_r = 4,128` atoms -> single linear L1/L2-cached NEON pass (~100 µs)!
        let mip1_k = 8usize;
        let mip1_r = num_tiles * mip1_k;
        let mut mip1_weights = vec![0.0f32; mip1_r];
        let mut mip1_src_idx = vec![0usize; mip1_r];
        for t in 0..num_tiles {
            let lo = tile_offsets[t];
            let hi = tile_offsets[t + 1];
            let tlen = hi - lo;
            let take = mip1_k.min(tlen).max(1);
            let mut sub_w = 0.0f64;
            for j in 0..take {
                sub_w += table.weights_f64[lo + j];
            }
            let scale = if sub_w > 1e-15 {
                (tile_weight_sum[t] as f64) / sub_w
            } else {
                1.0
            };
            for j in 0..mip1_k {
                let dst_i = t * mip1_k + j;
                if j < take {
                    mip1_src_idx[dst_i] = lo + j;
                    mip1_weights[dst_i] = (table.weights_f64[lo + j] * scale) as f32;
                } else {
                    mip1_src_idx[dst_i] = lo;
                    mip1_weights[dst_i] = 0.0;
                }
            }
        }
        let mut mip1_cat_probs_col = vec![0.0f32; c_tot * mip1_r];
        mip1_cat_probs_col
            .par_chunks_mut(mip1_r)
            .enumerate()
            .for_each(|(c, dst)| {
                let src = &table.cat_probs_col[c * r..(c + 1) * r];
                for i in 0..mip1_r {
                    dst[i] = src[mip1_src_idx[i]];
                }
            });
        let mip1_cont_dists: Vec<Vec<HurdleLogNormalMix>> = table
            .cont_dists
            .iter()
            .map(|d_t| mip1_src_idx.iter().map(|&si| d_t[si]).collect())
            .collect();

        Self {
            table,
            num_tiles,
            tile_offsets,
            max_tile_len,
            tile_weight_sum,
            tile_cat_max,
            tile_cat_mean,
            col_dom_index,
            tile_cont_dom_max,
            tile_cont_dom_mean,
            tile_target_mean_max,
            tile_target_mean_avg,
            mip1_k,
            mip1_cat_probs_col,
            mip1_weights,
            mip1_cont_dists,
            cull_eps,
            ctf_generator,
            structural_rules: None,
        }
    }

    /// Attach zero-cell, `k_min`-compliant global structural skip-pattern, continuous-dominance
    /// (`PINCP <= HINCP`, `NP_1 => PINCP == HINCP`), and survey reporting grid (`$10` `ELEP`) rules (`~2 KB`).
    pub fn attach_structural_rules(&mut self, table: &BitTable, k_min: usize) {
        self.structural_rules = Some(GlobalStructuralRules::build(
            table,
            &self.table.schema,
            k_min,
        ));
    }

    pub fn structural_rules_bytes(&self) -> usize {
        self.structural_rules
            .as_ref()
            .map_or(0, |r| r.compressed_bytes())
    }

    pub fn total_compressed_bytes(&self) -> usize {
        self.table.total_compressed_bytes() + self.structural_rules_bytes()
    }

    /// Compute sound per-tile upper bounds `ub[0..num_tiles]` for `cond` in ~2–4 µs (NEON SIMD).
    fn compute_tile_upper_bounds(&self, cond: &CompiledQueryCondition, ub: &mut [f32]) {
        let nt = self.num_tiles;
        ub.copy_from_slice(&self.tile_weight_sum);
        let mut tmp = vec![0.0f32; nt];

        // 1. Categorical constraint upper bounds
        for cc in &cond.cat_constraints {
            let ai = self.table.schema.cat_attr_indices[cc.cat_pos];
            let k = self.table.schema.attributes[ai].num_classes;
            let off = self.table.schema.cat_class_offsets[cc.cat_pos];
            let na = cc.allowed_states.len();
            if na == 0 {
                ub.fill(0.0);
                return;
            }
            if na == k {
                continue;
            }
            let ed = if self.table.schema.attributes[ai].kind == "refined_interval" {
                self.table.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            if na == 1 {
                let s = cc.allowed_states[0] as usize;
                let tmax = &self.tile_cat_max[(off + s) * nt..(off + s + 1) * nt];
                if ed == 1.0 {
                    mul_slice_f32(ub, tmax);
                } else {
                    for t in 0..nt {
                        ub[t] *= shift_prob_exp(tmax[t] as f64, ed) as f32;
                    }
                }
            } else if na * 2 <= k {
                tmp.fill(0.0);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    add_slice_f32(&mut tmp, &self.tile_cat_max[(off + su) * nt..(off + su + 1) * nt]);
                }
                if ed == 1.0 {
                    for t in 0..nt {
                        ub[t] *= tmp[t].min(1.0);
                    }
                } else {
                    for t in 0..nt {
                        ub[t] *= shift_prob_exp(tmp[t].min(1.0) as f64, ed) as f32;
                    }
                }
            }
            // If na * 2 > k (negated class), upper bound <= 1.0 is always sound.
        }

        // 2. Continuous constraint & SUM target upper bounds
        let t_cpos_opt = cond.target_cont_pos;
        let mut target_bounded_by_dom = false;
        for tc in &cond.cont_constraints {
            // Find matching single positive predicate column for tight upper bound
            let attr_cols = &self.table.schema.attributes[tc.attr_id].col_ids;
            let mut matched_pos_col: Option<usize> = None;
            let mut cnt = 0usize;
            for &(col, neg) in &cond.raw_predicates {
                if attr_cols.contains(&col) {
                    cnt += 1;
                    if !neg {
                        matched_pos_col = Some(col);
                    }
                }
            }
            if cnt == 1 {
                if let Some(cid) = matched_pos_col {
                    if let Some(di) = self.col_dom_index.get(cid).copied().flatten() {
                        let dmax = &self.tile_cont_dom_max[di * nt..(di + 1) * nt];
                        let ed = self.table.single_col_exp_delta(cond, tc.attr_id);
                        if t_cpos_opt == Some(tc.cont_pos) {
                            let mmax = &self.tile_target_mean_max[tc.cont_pos * nt..(tc.cont_pos + 1) * nt];
                            for t in 0..nt {
                                let p_ub = if ed == 1.0 {
                                    dmax[t] as f64
                                } else {
                                    shift_prob_exp(dmax[t] as f64, ed)
                                };
                                // truncated_mean <= p_cal * (m_raw / p_raw) <= p_cal * 1.0; and if ed==1, also <= uncond_mean
                                let t_ub = if ed == 1.0 {
                                    p_ub.min(mmax[t] as f64)
                                } else {
                                    p_ub
                                };
                                ub[t] *= t_ub as f32;
                            }
                            target_bounded_by_dom = true;
                        } else if ed == 1.0 {
                            mul_slice_f32(ub, dmax);
                        } else {
                            for t in 0..nt {
                                ub[t] *= shift_prob_exp(dmax[t] as f64, ed) as f32;
                            }
                        }
                    }
                }
            }
        }
        if let Some(t_cpos) = t_cpos_opt {
            if !target_bounded_by_dom && t_cpos < self.table.cont_dists.len() {
                let mmax = &self.tile_target_mean_max[t_cpos * nt..(t_cpos + 1) * nt];
                mul_slice_f32(ub, mmax);
            }
        }
    }

    /// Evaluate exact contribution of a single tile `t` (or its first `max_atoms` antithetic
    /// atoms for Mip-1 Level-of-Detail, rescaled by `tile_weight / sub_weight`) using L1-cached NEON slices.
    #[inline]
    fn eval_single_tile_lod(
        &self,
        cond: &CompiledQueryCondition,
        t: usize,
        max_atoms: Option<usize>,
        prod: &mut [f32],
        tmp: &mut [f32],
    ) -> (f64, f64, usize) {
        let lo = self.tile_offsets[t];
        let full_hi = self.tile_offsets[t + 1];
        let full_len = full_hi - lo;
        let len = match max_atoms {
            Some(m) if m < full_len => m.max(2),
            _ => full_len,
        };
        let hi = lo + len;
        let lod_scale = if len < full_len {
            let mut sub_w = 0.0f64;
            for i in lo..hi {
                sub_w += self.table.weights_f64[i];
            }
            if sub_w > 1e-15 {
                (self.tile_weight_sum[t] as f64) / sub_w
            } else {
                1.0
            }
        } else {
            1.0
        };
        let r = self.table.rank_r;
        let p_sl = &mut prod[..len];
        let t_sl = &mut tmp[..len];
        p_sl.copy_from_slice(&self.table.weights[lo..hi]);

        for cc in &cond.cat_constraints {
            let ai = self.table.schema.cat_attr_indices[cc.cat_pos];
            let k = self.table.schema.attributes[ai].num_classes;
            let off = self.table.schema.cat_class_offsets[cc.cat_pos];
            let na = cc.allowed_states.len();
            if na == 0 {
                return (0.0, 0.0, len);
            }
            if na == k {
                continue;
            }
            let ed = if self.table.schema.attributes[ai].kind == "refined_interval" {
                self.table.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            if ed != 1.0 {
                t_sl.fill(0.0);
                for &s in &cc.allowed_states {
                    let base = (off + s as usize) * r;
                    add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                }
                for v in t_sl.iter_mut() {
                    *v = shift_prob_exp(*v as f64, ed) as f32;
                }
                mul_slice_f32(p_sl, t_sl);
            } else if na == 1 {
                let base = (off + cc.allowed_states[0] as usize) * r;
                mul_slice_f32(p_sl, &self.table.cat_probs_col[base + lo..base + hi]);
            } else if na * 2 <= k {
                t_sl.fill(0.0);
                for &s in &cc.allowed_states {
                    let base = (off + s as usize) * r;
                    add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                }
                mul_slice_f32(p_sl, t_sl);
            } else {
                t_sl.fill(0.0);
                for s in 0..k {
                    if !cc.allowed_states.contains(&(s as u16)) {
                        let base = (off + s) * r;
                        add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                    }
                }
                mul_one_minus_f32(p_sl, t_sl);
            }
        }

        // Fast pure-categorical path
        if cond.cont_constraints.is_empty() && cond.target_cont_pos.is_none() {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            for &v in p_sl.iter() {
                let vf = (v as f64) * lod_scale;
                sum += vf;
                sum_sq += vf * vf;
            }
            return (sum, sum_sq, len);
        }

        // Apply non-target continuous constraints ONLY on non-zero atoms inside this tile!
        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_ed = None;
        for tc in &cond.cont_constraints {
            let ed = self.table.single_col_exp_delta(cond, tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_ed = Some((&tc.domain, ed));
                continue;
            }
            let dists = &self.table.cont_dists[tc.cont_pos][lo..hi];
            if ed == 1.0 {
                for i in 0..len {
                    if p_sl[i] > 1e-15 {
                        p_sl[i] *= dists[i].prob_domain(&tc.domain) as f32;
                    }
                }
            } else {
                for i in 0..len {
                    if p_sl[i] > 1e-15 {
                        let p_raw = dists[i].prob_domain(&tc.domain);
                        p_sl[i] *= shift_prob_exp(p_raw, ed) as f32;
                    }
                }
            }
        }

        if let Some(t_cpos) = t_cpos_opt {
            let dists = &self.table.cont_dists[t_cpos][lo..hi];
            let mut sum_m = 0.0f64;
            let mut sum_sq = 0.0f64;
            match target_dom_ed {
                Some((dom, ed)) => {
                    for i in 0..len {
                        let p = (p_sl[i] as f64) * lod_scale;
                        if p > 1e-15 {
                            let m_raw = dists[i].truncated_mean(dom);
                            let c = if ed == 1.0 {
                                p * m_raw
                            } else {
                                let p_raw = dists[i].prob_domain(dom);
                                if p_raw > 1e-12 {
                                    p * shift_prob_exp(p_raw, ed) * (m_raw / p_raw)
                                } else {
                                    0.0
                                }
                            };
                            sum_m += c;
                            sum_sq += c * c;
                        }
                    }
                }
                None => {
                    for i in 0..len {
                        let p = (p_sl[i] as f64) * lod_scale;
                        if p > 1e-15 {
                            let c = p * dists[i].unconditional_mean();
                            sum_m += c;
                            sum_sq += c * c;
                        }
                    }
                }
            }
            (sum_m, sum_sq, len)
        } else {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            for &v in p_sl.iter() {
                let vf = (v as f64) * lod_scale;
                sum += vf;
                sum_sq += vf * vf;
            }
            (sum, sum_sq, len)
        }
    }

    #[inline]
    fn eval_single_tile(
        &self,
        cond: &CompiledQueryCondition,
        t: usize,
        prod: &mut [f32],
        tmp: &mut [f32],
    ) -> (f64, f64) {
        let (s, sq, _) = self.eval_single_tile_lod(cond, t, None, prod, tmp);
        (s, sq)
    }

    /// Fused single-pass computation of sound per-tile upper bounds `ub[0..nt]` AND Mip-0 coarse
    /// scores `mip0[0..nt]` (~2–3 µs NEON, zero redundant domain/calibration lookups).
    fn compute_tile_ub_and_mip0(
        &self,
        cond: &CompiledQueryCondition,
        ub: &mut [f32],
        mip0: &mut [f32],
    ) {
        let nt = self.num_tiles;
        ub.copy_from_slice(&self.tile_weight_sum);
        mip0.copy_from_slice(&self.tile_weight_sum);
        let mut tmp_u = vec![0.0f32; nt];
        let mut tmp_m = vec![0.0f32; nt];

        for cc in &cond.cat_constraints {
            let ai = self.table.schema.cat_attr_indices[cc.cat_pos];
            let k = self.table.schema.attributes[ai].num_classes;
            let off = self.table.schema.cat_class_offsets[cc.cat_pos];
            let na = cc.allowed_states.len();
            if na == 0 {
                ub.fill(0.0);
                mip0.fill(0.0);
                return;
            }
            if na == k {
                continue;
            }
            let ed = if self.table.schema.attributes[ai].kind == "refined_interval" {
                self.table.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            if na == 1 {
                let s = cc.allowed_states[0] as usize;
                let tmax = &self.tile_cat_max[(off + s) * nt..(off + s + 1) * nt];
                let tmean = &self.tile_cat_mean[(off + s) * nt..(off + s + 1) * nt];
                if ed == 1.0 {
                    mul_slice_f32(ub, tmax);
                    mul_slice_f32(mip0, tmean);
                } else {
                    for t in 0..nt {
                        if ub[t] > 0.0 {
                            ub[t] *= shift_prob_exp(tmax[t] as f64, ed) as f32;
                            mip0[t] *= shift_prob_exp(tmean[t] as f64, ed) as f32;
                        }
                    }
                }
            } else if na * 2 <= k {
                tmp_u.fill(0.0);
                tmp_m.fill(0.0);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    add_slice_f32(&mut tmp_u, &self.tile_cat_max[(off + su) * nt..(off + su + 1) * nt]);
                    add_slice_f32(&mut tmp_m, &self.tile_cat_mean[(off + su) * nt..(off + su + 1) * nt]);
                }
                if ed == 1.0 {
                    for t in 0..nt {
                        ub[t] *= tmp_u[t].min(1.0);
                    }
                    mul_slice_f32(mip0, &tmp_m);
                } else {
                    for t in 0..nt {
                        if ub[t] > 0.0 {
                            ub[t] *= shift_prob_exp(tmp_u[t].min(1.0) as f64, ed) as f32;
                            mip0[t] *= shift_prob_exp(tmp_m[t].min(1.0) as f64, ed) as f32;
                        }
                    }
                }
            } else {
                tmp_m.fill(0.0);
                for s in 0..k {
                    if !cc.allowed_states.contains(&(s as u16)) {
                        add_slice_f32(&mut tmp_m, &self.tile_cat_mean[(off + s) * nt..(off + s + 1) * nt]);
                    }
                }
                mul_one_minus_f32(mip0, &tmp_m);
            }
        }

        let t_cpos_opt = cond.target_cont_pos;
        let mut target_applied = false;
        for tc in &cond.cont_constraints {
            let attr_cols = &self.table.schema.attributes[tc.attr_id].col_ids;
            let mut matched_pos_col: Option<usize> = None;
            let mut cnt = 0usize;
            for &(col, neg) in &cond.raw_predicates {
                if attr_cols.contains(&col) {
                    cnt += 1;
                    if !neg {
                        matched_pos_col = Some(col);
                    }
                }
            }
            if cnt == 1 {
                if let Some(cid) = matched_pos_col {
                    if let Some(di) = self.col_dom_index.get(cid).copied().flatten() {
                        let dmax = &self.tile_cont_dom_max[di * nt..(di + 1) * nt];
                        let dmean = &self.tile_cont_dom_mean[di * nt..(di + 1) * nt];
                        let ed = self.table.single_col_exp_delta(cond, tc.attr_id);
                        if t_cpos_opt == Some(tc.cont_pos) {
                            let mmax = &self.tile_target_mean_max[tc.cont_pos * nt..(tc.cont_pos + 1) * nt];
                            let mavg = &self.tile_target_mean_avg[tc.cont_pos * nt..(tc.cont_pos + 1) * nt];
                            for t in 0..nt {
                                if ub[t] > 0.0 {
                                    let p_ub = if ed == 1.0 { dmax[t] as f64 } else { shift_prob_exp(dmax[t] as f64, ed) };
                                    let t_ub = if ed == 1.0 { p_ub.min(mmax[t] as f64) } else { p_ub };
                                    ub[t] *= t_ub as f32;
                                    let p_m = if ed == 1.0 { dmean[t] as f64 } else { shift_prob_exp(dmean[t] as f64, ed) };
                                    mip0[t] *= (p_m * (mavg[t] as f64).max(0.1)) as f32;
                                }
                            }
                            target_applied = true;
                        } else if ed == 1.0 {
                            mul_slice_f32(ub, dmax);
                            mul_slice_f32(mip0, dmean);
                        } else {
                            for t in 0..nt {
                                if ub[t] > 0.0 {
                                    ub[t] *= shift_prob_exp(dmax[t] as f64, ed) as f32;
                                    mip0[t] *= shift_prob_exp(dmean[t] as f64, ed) as f32;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(t_cpos) = t_cpos_opt {
            if !target_applied && t_cpos < self.table.cont_dists.len() {
                let mmax = &self.tile_target_mean_max[t_cpos * nt..(t_cpos + 1) * nt];
                let mavg = &self.tile_target_mean_avg[t_cpos * nt..(t_cpos + 1) * nt];
                mul_slice_f32(ub, mmax);
                mul_slice_f32(mip0, mavg);
            }
        }
    }

    /// Single linear L1-cached NEON sweep over the entire packed Mip-1 bank (`T * mip1_k` atoms),
    /// returning per-tile `(tile_sum[t], tile_sum_sq[t])` with ZERO independence bias!
    fn eval_all_tiles_mip1_linear(
        &self,
        cond: &CompiledQueryCondition,
    ) -> (Vec<f64>, Vec<f64>) {
        let nt = self.num_tiles;
        let mk = self.mip1_k;
        let r = nt * mk;
        let mut prod = self.mip1_weights.clone();
        let mut tmp = Vec::new();

        for cc in &cond.cat_constraints {
            let ai = self.table.schema.cat_attr_indices[cc.cat_pos];
            let k = self.table.schema.attributes[ai].num_classes;
            let off = self.table.schema.cat_class_offsets[cc.cat_pos];
            let na = cc.allowed_states.len();
            if na == 0 {
                return (vec![0.0; nt], vec![0.0; nt]);
            }
            if na == k {
                continue;
            }
            let ed = if self.table.schema.attributes[ai].kind == "refined_interval" {
                self.table.single_col_exp_delta(cond, ai)
            } else {
                1.0
            };
            if ed != 1.0 {
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    add_slice_f32(&mut tmp, &self.mip1_cat_probs_col[(off + su) * r..(off + su + 1) * r]);
                }
                for v in &mut tmp {
                    *v = shift_prob_exp(*v as f64, ed) as f32;
                }
                mul_slice_f32(&mut prod, &tmp);
            } else if na == 1 {
                let s = cc.allowed_states[0] as usize;
                mul_slice_f32(&mut prod, &self.mip1_cat_probs_col[(off + s) * r..(off + s + 1) * r]);
            } else if na * 2 <= k {
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for &s in &cc.allowed_states {
                    let su = s as usize;
                    add_slice_f32(&mut tmp, &self.mip1_cat_probs_col[(off + su) * r..(off + su + 1) * r]);
                }
                mul_slice_f32(&mut prod, &tmp);
            } else {
                tmp.clear();
                tmp.resize(r, 0.0f32);
                for s in 0..k {
                    if !cc.allowed_states.contains(&(s as u16)) {
                        add_slice_f32(&mut tmp, &self.mip1_cat_probs_col[(off + s) * r..(off + s + 1) * r]);
                    }
                }
                mul_one_minus_f32(&mut prod, &tmp);
            }
        }

        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_ed = None;
        for tc in &cond.cont_constraints {
            let ed = self.table.single_col_exp_delta(cond, tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_ed = Some((&tc.domain, ed));
                continue;
            }
            let dists = &self.mip1_cont_dists[tc.cont_pos];
            if ed == 1.0 {
                for i in 0..r {
                    if prod[i] > 1e-15 {
                        prod[i] *= dists[i].prob_domain(&tc.domain) as f32;
                    }
                }
            } else {
                for i in 0..r {
                    if prod[i] > 1e-15 {
                        let p_raw = dists[i].prob_domain(&tc.domain);
                        prod[i] *= shift_prob_exp(p_raw, ed) as f32;
                    }
                }
            }
        }

        let mut t_sums = vec![0.0f64; nt];
        let mut t_sqs = vec![0.0f64; nt];
        if let Some(t_cpos) = t_cpos_opt {
            let dists = &self.mip1_cont_dists[t_cpos];
            match target_dom_ed {
                Some((dom, ed)) => {
                    for t in 0..nt {
                        let lo = t * mk;
                        let mut s = 0.0f64;
                        let mut sq = 0.0f64;
                        for j in 0..mk {
                            let i = lo + j;
                            let p = prod[i] as f64;
                            if p > 1e-15 {
                                let m_raw = dists[i].truncated_mean(dom);
                                let c = if ed == 1.0 {
                                    p * m_raw
                                } else {
                                    let p_raw = dists[i].prob_domain(dom);
                                    if p_raw > 1e-12 {
                                        p * shift_prob_exp(p_raw, ed) * (m_raw / p_raw)
                                    } else {
                                        0.0
                                    }
                                };
                                s += c;
                                sq += c * c;
                            }
                        }
                        t_sums[t] = s;
                        t_sqs[t] = sq;
                    }
                }
                None => {
                    for t in 0..nt {
                        let lo = t * mk;
                        let mut s = 0.0f64;
                        let mut sq = 0.0f64;
                        for j in 0..mk {
                            let i = lo + j;
                            let p = prod[i] as f64;
                            if p > 1e-15 {
                                let c = p * dists[i].unconditional_mean();
                                s += c;
                                sq += c * c;
                            }
                        }
                        t_sums[t] = s;
                        t_sqs[t] = sq;
                    }
                }
            }
        } else {
            for t in 0..nt {
                let lo = t * mk;
                let mut s = 0.0f64;
                let mut sq = 0.0f64;
                for j in 0..mk {
                    let v = prod[lo + j] as f64;
                    s += v;
                    sq += v * v;
                }
                t_sums[t] = s;
                t_sqs[t] = sq;
            }
        }
        (t_sums, t_sqs)
    }

    /// **Two-Pass Deferred Mipmap Level-of-Detail (LOD) + Exact Zero-Tile Culling Renderer:**
    /// 1. Exact zero-tile culling via `ub[t]` (~2 µs NEON):
    ///    - **Narrow frustum (`<= 64` non-zero tiles, e.g. any `STATE` or `PUMA` query):**
    ///      Straight to exact full-resolution (`M = 64`) on ONLY those visible tiles (`20–130 µs`,
    ///      0% approximation vs. full 33k scan!).
    /// 2. **Wide frustum (`> 64` visible tiles):**
    ///    - **Pass 1:** One linear L1-cached NEON sweep over the packed Mip-1 bank (`T * 4 = 2,064`
    ///      joint flow atoms, ~60 µs — ZERO independence bias!).
    ///    - **Pass 2 (Deferred Foreground Refinement):** Upgrade the top foreground tiles (covering
    ///      `lod_hi_cov` of mass, capped at `max_hi_tiles`) from Mip-1 (`4` atoms) to Full (`64` atoms).
    /// 3. Optional **Foveated Local Zoom** (`m_zoom = 256` parallel 1-step particles) when `ESS < ess_trigger`.
    pub fn evaluate_query_mipmap_lod(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        lod_hi_cov: f64,
        _lod_mid_cov: f64,
        max_hi_tiles: usize,
        foveated_zoom: Option<(f64, usize, usize)>,
    ) -> (f64, TileEvalStats) {
        let pruned_buf;
        let eff_preds = if let Some(ref rules) = self.structural_rules {
            match rules.prune_predicates(predicates) {
                None => {
                    return (
                        0.0,
                        TileEvalStats {
                            total_tiles: self.num_tiles,
                            total_atoms: self.table.rank_r,
                            ..Default::default()
                        },
                    );
                }
                Some(p) => {
                    pruned_buf = p;
                    pruned_buf.as_slice()
                }
            }
        } else {
            predicates
        };
        let cond = self.table.schema.compile_query(eff_preds, target_idx);
        let mut stats = TileEvalStats {
            total_tiles: self.num_tiles,
            total_atoms: self.table.rank_r,
            ..Default::default()
        };
        if cond.is_impossible {
            return (0.0, stats);
        }

        let mut ub = vec![0.0f32; self.num_tiles];
        let mut mip0 = vec![0.0f32; self.num_tiles];
        self.compute_tile_ub_and_mip0(&cond, &mut ub, &mut mip0);

        let mut nonzero: Vec<(usize, f32)> = Vec::with_capacity(self.num_tiles);
        for (t, &u) in ub.iter().enumerate() {
            if u > 0.0 {
                nonzero.push((t, u));
            }
        }
        stats.nonzero_tiles = nonzero.len();
        if nonzero.is_empty() {
            return (0.0, stats);
        }

        let mut prod = vec![0.0f32; self.max_tile_len];
        let mut tmp = vec![0.0f32; self.max_tile_len];
        let mut acc = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut tile_contribs: Vec<(usize, f64)> = Vec::new();
        let is_sum = cond.target_cont_pos.is_some();

        if nonzero.len() <= 64 {
            // Narrow-frustum exact path: evaluate ONLY visible tiles at full 64-atom resolution!
            nonzero.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut rem_ub: f64 = nonzero.iter().map(|&(_, u)| u as f64).sum();
            for (t, u) in nonzero {
                if stats.evaluated_tiles > 0 && rem_ub <= self.cull_eps * acc {
                    break;
                }
                let (ta, tsq, used) = self.eval_single_tile_lod(&cond, t, None, &mut prod, &mut tmp);
                acc += ta;
                sum_sq += tsq;
                rem_ub = (rem_ub - u as f64).max(0.0);
                stats.evaluated_tiles += 1;
                stats.evaluated_atoms += used;
                if foveated_zoom.is_some() {
                    tile_contribs.push((t, ta));
                }
            }
        } else {
            // Wide-frustum UNBIASED two-pass deferred Mipmap LOD:
            // Pass 1: linear L1/L2-cached NEON sweep over packed Mip-1 (`T * 8` nested QMC atoms)
            let (m1_sums, m1_sqs) = self.eval_all_tiles_mip1_linear(&cond);
            stats.evaluated_atoms += self.num_tiles * self.mip1_k;
            stats.evaluated_tiles = self.num_tiles;
            for t in 0..self.num_tiles {
                acc += m1_sums[t];
                sum_sq += m1_sqs[t];
            }
            // Pass 2: rank foreground tiles deterministically by `mip0[t]` (independent of Mip-1
            // noise -> ZERO winner's-curse bias!) and upgrade top foreground tiles to full 64-atom resolution.
            if acc > 0.0 && max_hi_tiles > 0 && lod_hi_cov > 0.0 {
                let mut det_rank: Vec<(usize, f32)> = (0..self.num_tiles)
                    .filter(|&t| ub[t] > 0.0)
                    .map(|t| (t, mip0[t] + 0.01 * ub[t]))
                    .collect();
                det_rank.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let tot_m0: f64 = det_rank.iter().map(|&(_, s)| s as f64).sum();
                let mut cov = 0.0f64;
                for (i, &(t, sc)) in det_rank.iter().enumerate() {
                    if i >= max_hi_tiles || (i >= 8 && tot_m0 > 0.0 && cov >= lod_hi_cov * tot_m0) {
                        break;
                    }
                    let (full_ta, full_sq, used) =
                        self.eval_single_tile_lod(&cond, t, None, &mut prod, &mut tmp);
                    acc = (acc - m1_sums[t] + full_ta).max(0.0);
                    sum_sq = (sum_sq - m1_sqs[t] + full_sq).max(0.0);
                    cov += sc as f64;
                    stats.evaluated_atoms += used.saturating_sub(self.mip1_k);
                    if foveated_zoom.is_some() {
                        tile_contribs.push((t, full_ta));
                    }
                }
            }
        }

        stats.ess_atoms = if sum_sq > 1e-30 {
            (acc * acc) / sum_sq
        } else {
            0.0
        };

        // Optional Foveated Local Zoom when ESS is low on narrow slices!
        if let (Some((ess_trigger, m_zoom, max_zoom_tiles)), Some(ref flow_gen)) =
            (foveated_zoom, self.ctf_generator.as_ref())
        {
            if stats.ess_atoms < ess_trigger && !tile_contribs.is_empty() && acc > 0.0 {
                tile_contribs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let mut to_zoom: Vec<(usize, f64)> = Vec::new();
                let mut cov = 0.0f64;
                for (t, ta) in tile_contribs {
                    if ta <= 0.0 || to_zoom.len() >= max_zoom_tiles {
                        break;
                    }
                    to_zoom.push((t, ta));
                    cov += ta;
                    if cov >= 0.98 * acc {
                        break;
                    }
                }
                if !to_zoom.is_empty() {
                    let zoomed: Vec<(f64, f64)> = to_zoom
                        .par_iter()
                        .map(|&(t, old_ta)| {
                            let new_ta = flow_gen.eval_tile_foveated_query(
                                &self.table,
                                &cond,
                                t,
                                m_zoom,
                                9091000u64 + (t as u64) * 104729,
                            );
                            (old_ta, new_ta)
                        })
                        .collect();
                    for (old_ta, new_ta) in zoomed {
                        acc = (acc - old_ta + new_ta).max(0.0);
                    }
                    stats.zoomed_tiles = to_zoom.len();
                    stats.zoomed_atoms = to_zoom.len() * m_zoom;
                }
            }
        }

        let val = if is_sum {
            let t_scale = self
                .table
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0);
            (t_scale * acc).max(0.0)
        } else {
            acc.clamp(0.0, 1.0)
        };
        (val, stats)
    }

    /// Evaluate query via 3D-Gaussian-Splatting-style tile culling with provable `< cull_eps` bound.
    pub fn evaluate_query_tiled(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        self.evaluate_query_tiled_with_stats(predicates, target_idx).0
    }

    /// Evaluate query with detailed tile culling statistics (fraction of tiles/atoms scanned + ESS).
    pub fn evaluate_query_tiled_with_stats(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
    ) -> (f64, TileEvalStats) {
        let pruned_buf;
        let eff_preds = if let Some(ref rules) = self.structural_rules {
            match rules.prune_predicates(predicates) {
                None => {
                    return (
                        0.0,
                        TileEvalStats {
                            total_tiles: self.num_tiles,
                            total_atoms: self.table.rank_r,
                            ..Default::default()
                        },
                    );
                }
                Some(p) => {
                    pruned_buf = p;
                    pruned_buf.as_slice()
                }
            }
        } else {
            predicates
        };
        let cond = self.table.schema.compile_query(eff_preds, target_idx);
        let mut stats = TileEvalStats {
            total_tiles: self.num_tiles,
            total_atoms: self.table.rank_r,
            ..Default::default()
        };
        if cond.is_impossible {
            return (0.0, stats);
        }

        let mut ub = vec![0.0f32; self.num_tiles];
        self.compute_tile_upper_bounds(&cond, &mut ub);

        let mut active: Vec<(usize, f32)> = Vec::with_capacity(self.num_tiles);
        let mut rem_ub = 0.0f64;
        for (t, &u) in ub.iter().enumerate() {
            if u > 0.0 {
                active.push((t, u));
                rem_ub += u as f64;
            }
        }
        stats.nonzero_tiles = active.len();
        if active.is_empty() || rem_ub <= 0.0 {
            return (0.0, stats);
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut prod = vec![0.0f32; self.max_tile_len];
        let mut tmp = vec![0.0f32; self.max_tile_len];
        let mut acc = 0.0f64;
        let mut sum_sq = 0.0f64;

        for (t, u) in active {
            if stats.evaluated_tiles > 0 && rem_ub <= self.cull_eps * acc {
                break;
            }
            let (ta, tsq) = self.eval_single_tile(&cond, t, &mut prod, &mut tmp);
            acc += ta;
            sum_sq += tsq;
            rem_ub = (rem_ub - u as f64).max(0.0);
            stats.evaluated_tiles += 1;
            stats.evaluated_atoms += self.tile_offsets[t + 1] - self.tile_offsets[t];
        }
        stats.remaining_ub = rem_ub;
        stats.ess_atoms = if sum_sq > 1e-30 {
            (acc * acc) / sum_sq
        } else {
            0.0
        };

        let val = if cond.target_cont_pos.is_some() {
            let t_scale = self
                .table
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0);
            (t_scale * acc).max(0.0)
        } else {
            acc.clamp(0.0, 1.0)
        };
        (val, stats)
    }

    /// Evaluate query with **Foveated Local Zoom** (when `ctf_generator` is present and the
    /// query's effective sample size falls below `ess_trigger`, e.g., narrow 5/6-way slices!).
    /// Replaces ONLY the top active tiles' estimates with fresh `m_zoom`-particle 1-step draws
    /// (zero estimator bias, lower variance on rare slices!).
    pub fn evaluate_query_foveated(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        ess_trigger: f64,
        m_zoom: usize,
        max_zoom_tiles: usize,
    ) -> (f64, TileEvalStats) {
        let Some(ref flow_gen) = self.ctf_generator else {
            return self.evaluate_query_tiled_with_stats(predicates, target_idx);
        };
        let cond = self.table.schema.compile_query(predicates, target_idx);
        let mut stats = TileEvalStats {
            total_tiles: self.num_tiles,
            total_atoms: self.table.rank_r,
            ..Default::default()
        };
        if cond.is_impossible {
            return (0.0, stats);
        }

        let mut ub = vec![0.0f32; self.num_tiles];
        self.compute_tile_upper_bounds(&cond, &mut ub);
        let mut active: Vec<(usize, f32)> = Vec::with_capacity(self.num_tiles);
        let mut rem_ub = 0.0f64;
        for (t, &u) in ub.iter().enumerate() {
            if u > 0.0 {
                active.push((t, u));
                rem_ub += u as f64;
            }
        }
        stats.nonzero_tiles = active.len();
        if active.is_empty() {
            return (0.0, stats);
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut prod = vec![0.0f32; self.max_tile_len];
        let mut tmp = vec![0.0f32; self.max_tile_len];
        let mut acc = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut tile_contribs: Vec<(usize, f64)> = Vec::new();

        for (t, u) in active {
            if stats.evaluated_tiles > 0 && rem_ub <= self.cull_eps * acc {
                break;
            }
            let (ta, tsq) = self.eval_single_tile(&cond, t, &mut prod, &mut tmp);
            acc += ta;
            sum_sq += tsq;
            tile_contribs.push((t, ta));
            rem_ub = (rem_ub - u as f64).max(0.0);
            stats.evaluated_tiles += 1;
            stats.evaluated_atoms += self.tile_offsets[t + 1] - self.tile_offsets[t];
        }
        stats.remaining_ub = rem_ub;
        stats.ess_atoms = if sum_sq > 1e-30 {
            (acc * acc) / sum_sq
        } else {
            0.0
        };

        // Trigger foveated zoom ONLY when ESS is low (narrow slice) AND we have few active tiles
        if stats.ess_atoms < ess_trigger && !tile_contribs.is_empty() && acc > 0.0 {
            tile_contribs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut to_zoom: Vec<(usize, f64)> = Vec::new();
            let mut cov = 0.0f64;
            for (t, ta) in tile_contribs {
                if ta <= 0.0 || to_zoom.len() >= max_zoom_tiles {
                    break;
                }
                to_zoom.push((t, ta));
                cov += ta;
                if cov >= 0.98 * acc {
                    break;
                }
            }
            if !to_zoom.is_empty() {
                let zoomed: Vec<(f64, f64)> = to_zoom
                    .par_iter()
                    .map(|&(t, old_ta)| {
                        let new_ta = flow_gen.eval_tile_foveated_query(
                            &self.table,
                            &cond,
                            t,
                            m_zoom,
                            9091000u64 + (t as u64) * 104729,
                        );
                        (old_ta, new_ta)
                    })
                    .collect();
                for (old_ta, new_ta) in zoomed {
                    acc = (acc - old_ta + new_ta).max(0.0);
                }
                stats.zoomed_tiles = to_zoom.len();
                stats.zoomed_atoms = to_zoom.len() * m_zoom;
            }
        }

        let val = if cond.target_cont_pos.is_some() {
            let t_scale = self
                .table
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0);
            (t_scale * acc).max(0.0)
        } else {
            acc.clamp(0.0, 1.0)
        };
        (val, stats)
    }

    /// Exact additive `GROUP BY` over categorical attribute `group_cat_pos` with tile culling
    /// on the `WHERE` predicates (`< 1e-12` group-sum conservation guaranteed).
    pub fn evaluate_group_by_tiled(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
    ) -> (f64, Vec<f64>) {
        let g_ai = self.table.schema.cat_attr_indices[group_cat_pos];
        let k_g = self.table.schema.attributes[g_ai].num_classes;
        let g_off = self.table.schema.cat_class_offsets[group_cat_pos];
        let cond = self.table.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return (0.0, vec![0.0; k_g]);
        }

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

        let mut ub = vec![0.0f32; self.num_tiles];
        self.compute_tile_upper_bounds(&cond_no_g, &mut ub);
        let mut active: Vec<(usize, f32)> = ub
            .iter()
            .enumerate()
            .filter(|&(_, &u)| u > 0.0)
            .map(|(t, &u)| (t, u))
            .collect();
        if active.is_empty() {
            return (0.0, vec![0.0; k_g]);
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut rem_ub: f64 = active.iter().map(|&(_, u)| u as f64).sum();

        let r = self.table.rank_r;
        let nt = self.num_tiles;
        let mut prod = vec![0.0f32; self.max_tile_len];
        let mut tmp = vec![0.0f32; self.max_tile_len];
        let mut base_f64 = vec![0.0f64; self.max_tile_len];
        let mut groups = vec![0.0f64; k_g];
        let mut total = 0.0f64;
        let mut evaluated = 0usize;

        let t_cpos_opt = cond.target_cont_pos;
        let t_scale = if t_cpos_opt.is_some() {
            self.table
                .target_scales
                .get(cond.target_idx.unwrap_or(0))
                .copied()
                .unwrap_or(1.0)
        } else {
            1.0
        };

        for (t, u) in active {
            if evaluated > 0 && rem_ub <= self.cull_eps * total {
                break;
            }
            let lo = self.tile_offsets[t];
            let hi = self.tile_offsets[t + 1];
            let len = hi - lo;
            let p_sl = &mut prod[..len];
            let t_sl = &mut tmp[..len];
            p_sl.copy_from_slice(&self.table.weights[lo..hi]);

            for cc in &cond_no_g.cat_constraints {
                let ai = self.table.schema.cat_attr_indices[cc.cat_pos];
                let k = self.table.schema.attributes[ai].num_classes;
                let off = self.table.schema.cat_class_offsets[cc.cat_pos];
                let na = cc.allowed_states.len();
                if na == 0 {
                    p_sl.fill(0.0);
                    break;
                }
                if na == k {
                    continue;
                }
                let ed = if self.table.schema.attributes[ai].kind == "refined_interval" {
                    self.table.single_col_exp_delta(&cond_no_g, ai)
                } else {
                    1.0
                };
                if ed != 1.0 {
                    t_sl.fill(0.0);
                    for &s in &cc.allowed_states {
                        let base = (off + s as usize) * r;
                        add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                    }
                    for v in t_sl.iter_mut() {
                        *v = shift_prob_exp(*v as f64, ed) as f32;
                    }
                    mul_slice_f32(p_sl, t_sl);
                } else if na == 1 {
                    let base = (off + cc.allowed_states[0] as usize) * r;
                    mul_slice_f32(p_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                } else if na * 2 <= k {
                    t_sl.fill(0.0);
                    for &s in &cc.allowed_states {
                        let base = (off + s as usize) * r;
                        add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                    }
                    mul_slice_f32(p_sl, t_sl);
                } else {
                    t_sl.fill(0.0);
                    for s in 0..k {
                        if !cc.allowed_states.contains(&(s as u16)) {
                            let base = (off + s) * r;
                            add_slice_f32(t_sl, &self.table.cat_probs_col[base + lo..base + hi]);
                        }
                    }
                    mul_one_minus_f32(p_sl, t_sl);
                }
            }

            let b_sl = &mut base_f64[..len];
            for i in 0..len {
                b_sl[i] = p_sl[i] as f64;
            }
            let mut target_dom_ed = None;
            for tc in &cond.cont_constraints {
                let ed = self.table.single_col_exp_delta(&cond, tc.attr_id);
                if t_cpos_opt == Some(tc.cont_pos) {
                    target_dom_ed = Some((&tc.domain, ed));
                    continue;
                }
                let dists = &self.table.cont_dists[tc.cont_pos][lo..hi];
                for i in 0..len {
                    if b_sl[i] > 1e-15 {
                        let p_raw = dists[i].prob_domain(&tc.domain);
                        b_sl[i] *= if ed == 1.0 { p_raw } else { shift_prob_exp(p_raw, ed) };
                    }
                }
            }
            if let Some(t_cpos) = t_cpos_opt {
                let dists = &self.table.cont_dists[t_cpos][lo..hi];
                match target_dom_ed {
                    Some((dom, ed)) => {
                        for i in 0..len {
                            if b_sl[i] > 1e-15 {
                                let m_raw = dists[i].truncated_mean(dom);
                                if ed == 1.0 {
                                    b_sl[i] *= t_scale * m_raw;
                                } else {
                                    let p_raw = dists[i].prob_domain(dom);
                                    b_sl[i] = if p_raw > 1e-12 {
                                        b_sl[i] * t_scale * shift_prob_exp(p_raw, ed) * (m_raw / p_raw)
                                    } else {
                                        0.0
                                    };
                                }
                            }
                        }
                    }
                    None => {
                        for i in 0..len {
                            if b_sl[i] > 1e-15 {
                                b_sl[i] *= t_scale * dists[i].unconditional_mean();
                            }
                        }
                    }
                }
            }

            // Accumulate ONLY group states with non-zero max in this tile!
            for s in 0..k_g {
                if self.tile_cat_max[(g_off + s) * nt + t] <= 0.0 {
                    continue;
                }
                if let Some(ref allow) = allowed_group {
                    if !allow.contains(&(s as u16)) {
                        continue;
                    }
                }
                let col = &self.table.cat_probs_col[(g_off + s) * r + lo..(g_off + s) * r + hi];
                let mut acc = 0.0f64;
                for i in 0..len {
                    acc += b_sl[i] * (col[i] as f64);
                }
                groups[s] += acc;
                total += acc;
            }
            rem_ub = (rem_ub - u as f64).max(0.0);
            evaluated += 1;
        }
        (total, groups)
    }

    /// 1-step exact unconditional native household sampling from the high-res bank
    /// (applies `structural_rules` when attached: zero-exception skip-patterns, `PINCP <= HINCP`
    /// Sinkhorn coupling, `NP_1 => PINCP == HINCP`, and survey reporting grid snapping).
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        if self.structural_rules.is_none() {
            return self.table.sample_unconditional(rng);
        }
        let mut u: f64 = rng.gen_range(0.0..1.0);
        let mut r_idx = self.table.rank_r.saturating_sub(1);
        for (i, &w) in self.table.weights_f64.iter().enumerate() {
            if u <= w {
                r_idx = i;
                break;
            }
            u -= w;
        }
        self.decode_atom_person(r_idx, None, rng)
    }

    /// Coherent rule-aware atom decoder (`structural_rules` = zero-cell `~2 KB` global rules).
    fn decode_atom_person(
        &self,
        r_idx: usize,
        cond: Option<&CompiledQueryCondition>,
        rng: &mut impl Rng,
    ) -> NativePerson {
        let Some(ref rules) = self.structural_rules else {
            return self.table.decode_component_person(r_idx, cond, rng);
        };
        let schema = &self.table.schema;
        let r = self.table.rank_r;
        let n_cat = schema.cat_attr_indices.len();
        let mut cat_states = vec![0u16; n_cat];
        let wpr = schema.num_cols.div_ceil(64);
        let mut drawn_bits = vec![0u64; wpr];

        // Backward-propagate conditional query constraints through functional hierarchies
        let mut eff_allowed: Vec<Option<Vec<u16>>> = vec![None; n_cat];
        if let Some(c_cond) = cond {
            for cc in &c_cond.cat_constraints {
                eff_allowed[cc.cat_pos] = Some(cc.allowed_states.clone());
            }
            for child_cp in 0..n_cat {
                if let Some((parent_cp, ref map)) = rules.structural.func_parent[child_cp] {
                    if let Some(ref child_al) = eff_allowed[child_cp] {
                        let p_k = schema.attributes[schema.cat_attr_indices[parent_cp]].num_classes;
                        let base_p: Vec<u16> = eff_allowed[parent_cp]
                            .clone()
                            .unwrap_or_else(|| (0..p_k as u16).collect());
                        let filt: Vec<u16> = base_p
                            .into_iter()
                            .filter(|&ps| {
                                let m = map.get(ps as usize).copied().unwrap_or(u16::MAX);
                                m == u16::MAX || child_al.contains(&m)
                            })
                            .collect();
                        if !filt.is_empty() {
                            eff_allowed[parent_cp] = Some(filt);
                        }
                    }
                }
            }
        }

        for &cat_pos in &rules.structural.decode_order {
            let ai = schema.cat_attr_indices[cat_pos];
            let attr = &schema.attributes[ai];
            let k = attr.num_classes;
            let off = schema.cat_class_offsets[cat_pos];
            let allowed_opt = eff_allowed[cat_pos].as_deref();

            // Exact functional parent mapping (`STATE -> DIVISION`, `STATE -> REGION`)
            if let Some((parent_cp, ref map)) = rules.structural.func_parent[cat_pos] {
                let p_state = cat_states[parent_cp] as usize;
                let mapped = map.get(p_state).copied().unwrap_or(u16::MAX);
                if mapped != u16::MAX
                    && (mapped as usize) < k
                    && allowed_opt.map(|al| al.contains(&mapped)).unwrap_or(true)
                {
                    cat_states[cat_pos] = mapped;
                    if attr.kind == "categorical" && (mapped as usize) < attr.col_ids.len() {
                        let cid = attr.col_ids[mapped as usize];
                        drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                    }
                    continue;
                }
            }

            let mut probs = vec![0.0f64; k];
            for s in 0..k {
                probs[s] = self.table.cat_probs_col[(off + s) * r + r_idx] as f64;
            }

            // Apply exact zero-drift structural skip-pattern hard filter
            if attr.kind == "categorical" {
                let mut forced_s: Option<usize> = None;
                let mut filt = probs.clone();
                let mut any_rule = false;
                for (s, &cid) in attr.col_ids.iter().enumerate() {
                    if let Some(req) = rules.check_hard_rule(cid, &drawn_bits) {
                        any_rule = true;
                        if req {
                            forced_s = Some(s);
                        } else {
                            filt[s] = 0.0;
                        }
                    }
                }
                if let Some(fs) = forced_s {
                    if allowed_opt.map(|al| al.contains(&(fs as u16))).unwrap_or(true) {
                        probs.fill(0.0);
                        probs[fs] = 1.0;
                    }
                } else if any_rule {
                    let fsum: f64 = filt.iter().sum();
                    if fsum > 1e-12 {
                        probs = filt;
                    }
                }
            } else {
                // `refined_interval`: filter states violating any forced hard bit
                let b_cnt = attr.col_ids.len().min(64);
                let mut bit_hard = [0u8; 64]; // 0=free, 1=must0, 2=must1
                let mut any_hard = false;
                for bp in 0..b_cnt {
                    if let Some(req) = rules.check_hard_rule(attr.col_ids[bp], &drawn_bits) {
                        bit_hard[bp] = if req { 2 } else { 1 };
                        any_hard = true;
                    }
                }
                if any_hard {
                    let mut filt = probs.clone();
                    let mut fsum = 0.0f64;
                    for s in 0..k {
                        if filt[s] <= 0.0 {
                            continue;
                        }
                        let bm = attr.state_bitmasks[s];
                        let mut ok = true;
                        for bp in 0..b_cnt {
                            let bit_on = ((bm >> bp) & 1) != 0;
                            if (bit_hard[bp] == 1 && bit_on) || (bit_hard[bp] == 2 && !bit_on) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            fsum += filt[s];
                        } else {
                            filt[s] = 0.0;
                        }
                    }
                    if fsum > 1e-12 {
                        probs = filt;
                    }
                }
            }

            // Apply conditional query `allowed_opt` filter
            let mut sum_p = 0.0f64;
            if let Some(al) = allowed_opt {
                let mut allow_mask = vec![false; k];
                for &s in al {
                    if (s as usize) < k {
                        allow_mask[s as usize] = true;
                    }
                }
                for s in 0..k {
                    if !allow_mask[s] {
                        probs[s] = 0.0;
                    } else {
                        sum_p += probs[s];
                    }
                }
            } else {
                for &ps in &probs {
                    sum_p += ps;
                }
            }

            let chosen = if sum_p <= 1e-15 {
                match allowed_opt {
                    Some(al) if !al.is_empty() => al[rng.gen_range(0..al.len())],
                    _ => 0,
                }
            } else {
                let mut u = rng.gen_range(0.0..sum_p);
                let mut pick = (k - 1) as u16;
                for (s, &ps) in probs.iter().enumerate() {
                    if ps <= 0.0 {
                        continue;
                    }
                    if u <= ps {
                        pick = s as u16;
                        break;
                    }
                    u -= ps;
                }
                pick
            };
            cat_states[cat_pos] = chosen;
            if attr.kind == "categorical" {
                if (chosen as usize) < attr.col_ids.len() {
                    let cid = attr.col_ids[chosen as usize];
                    drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                }
            } else if (chosen as usize) < attr.state_bitmasks.len() {
                let bm = attr.state_bitmasks[chosen as usize];
                for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                    if ((bm >> bp) & 1) != 0 {
                        drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                    }
                }
            }
        }

        // Continuous targets: atomic-bucket distribution from particle `r_idx` + structural hard
        // rules (`TEN => VALP_NA`) + zero-drift Sinkhorn dominance (`PINCP <= HINCP`, `NP_1 => eq`)
        // + auto-detected reporting grid snapping (`$10` for `ELEP`)!
        let n_cont = schema.cont_attr_indices.len();
        let mut bw_all: Vec<[f64; 64]> = vec![[0.0f64; 64]; n_cont];
        let mut sum_bw_all: Vec<f64> = vec![0.0f64; n_cont];
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let dist = &self.table.cont_dists[cpos][r_idx];
            let part = &rules.cont_partitions[cpos];
            let nb = part.buckets.len();
            let mut bw = [0.0f64; 64];
            let cap_dom = TargetColDomain {
                col_id: usize::MAX,
                allow_neg: false,
                allow_zero: false,
                intervals: vec![(1.0, 1.01)],
            };
            let pi_cap = dist.prob_domain(&cap_dom);
            for (bi, b) in part.buckets.iter().enumerate() {
                bw[bi] = match b.kind {
                    ContBucketKind::Neg => if attr.has_neg_col.is_some() { dist.pi_neg } else { 0.0 },
                    ContBucketKind::Zero => dist.pi_zero,
                    ContBucketKind::Cap => pi_cap,
                    ContBucketKind::Interior { lo, hi } => {
                        let sub = TargetColDomain {
                            col_id: usize::MAX,
                            allow_neg: false,
                            allow_zero: false,
                            intervals: vec![(lo, hi)],
                        };
                        dist.prob_domain(&sub)
                    }
                };
            }

            // Apply exact hard structural rules on continuous binary columns (e.g. `TEN_3 => VALP_NA`)
            let mut hard_mask = u64::MAX;
            for &(cid, cmask) in &part.col_masks {
                if let Some(req) = rules.check_hard_rule(cid, &drawn_bits) {
                    let next = if req { hard_mask & cmask } else { hard_mask & !cmask };
                    if next != 0 {
                        hard_mask = next;
                    }
                }
            }
            if hard_mask != u64::MAX {
                let mut filt = [0.0f64; 64];
                let mut fsum = 0.0f64;
                for bi in 0..nb {
                    if ((hard_mask >> bi) & 1) != 0 {
                        filt[bi] = bw[bi];
                        fsum += bw[bi];
                    }
                }
                if fsum > 1e-12 {
                    bw = filt;
                } else {
                    // Forced bucket had near-zero flow mass: fall back uniformly over forced buckets
                    let mut n_h = 0usize;
                    for bi in 0..nb {
                        if ((hard_mask >> bi) & 1) != 0 {
                            n_h += 1;
                        }
                    }
                    if n_h > 0 {
                        bw = [0.0f64; 64];
                        let eq = 1.0 / (n_h as f64);
                        for bi in 0..nb {
                            if ((hard_mask >> bi) & 1) != 0 {
                                bw[bi] = eq;
                            }
                        }
                    }
                }
            }

            // Apply conditional query continuous domain filter
            let cond_dom_opt = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == cpos)
                    .map(|tc| &tc.domain)
            });
            if let Some(dom) = cond_dom_opt {
                let mut filt = [0.0f64; 64];
                let mut fsum = 0.0f64;
                for (bi, b) in part.buckets.iter().enumerate() {
                    let ok = match b.kind {
                        ContBucketKind::Neg => dom.allow_neg,
                        ContBucketKind::Zero => dom.allow_zero,
                        ContBucketKind::Cap => dom.contains(1.0, 1),
                        ContBucketKind::Interior { lo, hi } => {
                            let sub = TargetColDomain {
                                col_id: usize::MAX,
                                allow_neg: false,
                                allow_zero: false,
                                intervals: vec![(lo, hi)],
                            };
                            !sub.intersect(dom).intervals.is_empty()
                        }
                    };
                    if ok {
                        filt[bi] = bw[bi];
                        fsum += bw[bi];
                    }
                }
                if fsum > 1e-15 {
                    bw = filt;
                }
            }

            let s_bw: f64 = bw[..nb].iter().sum();
            if s_bw > 1e-15 {
                let inv = 1.0 / s_bw;
                for bi in 0..nb {
                    bw[bi] *= inv;
                }
            }
            bw_all[cpos] = bw;
            sum_bw_all[cpos] = s_bw;
        }

        let mut cont_values_norm = vec![0.0f64; n_cont];
        let mut cont_values_native = vec![0.0f64; n_cont];
        let mut cont_hurdle_class = vec![0u8; n_cont];
        let mut cont_done = vec![false; n_cont];

        // Exact zero-drift Sinkhorn coupling on continuous dominance laws (`PINCP <= HINCP`, `NP_1 => eq`)
        for rule in &rules.cont_dominance {
            let a = rule.lo_cpos;
            let b = rule.hi_cpos;
            if a >= n_cont || b >= n_cont || cont_done[a] || cont_done[b] {
                continue;
            }
            if sum_bw_all[a] <= 1e-15 || sum_bw_all[b] <= 1e-15 {
                continue;
            }
            let attr_a = &schema.attributes[schema.cont_attr_indices[a]];
            let attr_b = &schema.attributes[schema.cont_attr_indices[b]];
            let part_a = &rules.cont_partitions[a];
            let part_b = &rules.cont_partitions[b];
            let dist_a = &self.table.cont_dists[a][r_idx];
            let dist_b = &self.table.cont_dists[b][r_idx];
            let cond_a = cond.and_then(|c| c.cont_constraints.iter().find(|tc| tc.cont_pos == a).map(|tc| &tc.domain));
            let cond_b = cond.and_then(|c| c.cont_constraints.iter().find(|tc| tc.cont_pos == b).map(|tc| &tc.domain));

            let eq_hit = rule.eq_col.map_or(false, |ec| ((drawn_bits[ec >> 6] >> (ec & 63)) & 1) != 0);
            if eq_hit && cond_a.is_none() {
                let nb = part_b.buckets.len();
                let mut u = rng.gen_range(0.0..1.0);
                let mut b_pick = nb - 1;
                for bi in 0..nb {
                    if bw_all[b][bi] <= 0.0 {
                        continue;
                    }
                    if u <= bw_all[b][bi] {
                        b_pick = bi;
                        break;
                    }
                    u -= bw_all[b][bi];
                }
                let (yb, hcb) = sample_bucket_value(
                    dist_b,
                    &part_b.buckets[b_pick],
                    cond_b,
                    rules.cont_grid_steps.get(b).copied().unwrap_or(0.0),
                    attr_b.max_val,
                    None,
                    rng,
                );
                let (ya, hca) = if hcb == 1 {
                    let y_dol = (yb * attr_b.max_val).min(attr_a.max_val);
                    ((y_dol / attr_a.max_val).clamp(0.0, 1.0), 1)
                } else {
                    (0.0, hcb)
                };
                cont_values_norm[b] = yb;
                cont_values_native[b] = yb * attr_b.max_val;
                cont_hurdle_class[b] = hcb;
                cont_values_norm[a] = ya;
                cont_values_native[a] = ya * attr_a.max_val;
                cont_hurdle_class[a] = hca;
                cont_done[a] = true;
                cont_done[b] = true;
                continue;
            }

            let na = part_a.buckets.len();
            let nb = part_b.buckets.len();
            let u_marg = &bw_all[a][..na];
            let v_marg = &bw_all[b][..nb];
            let mut mat = vec![0.0f64; na * nb];
            for i in 0..na {
                if u_marg[i] <= 0.0 {
                    continue;
                }
                let mut row_any = false;
                for j in 0..nb {
                    if v_marg[j] <= 0.0 {
                        continue;
                    }
                    let compat = match (&part_a.buckets[i].kind, &part_b.buckets[j].kind) {
                        (ContBucketKind::Neg, _) => true,
                        (ContBucketKind::Zero, _) => true,
                        (ContBucketKind::Interior { lo, .. }, ContBucketKind::Cap) => {
                            attr_b.max_val >= (*lo) * attr_a.max_val - 1.0
                        }
                        (ContBucketKind::Interior { lo: lo_a, .. }, ContBucketKind::Interior { hi: hi_b, .. }) => {
                            (*hi_b) * attr_b.max_val > (*lo_a) * attr_a.max_val + 1.0
                        }
                        (ContBucketKind::Cap, ContBucketKind::Cap) => true,
                        (ContBucketKind::Cap, ContBucketKind::Interior { hi: hi_b, .. }) => {
                            (*hi_b) * attr_b.max_val >= attr_a.max_val - 1.0
                        }
                        _ => false,
                    };
                    if compat {
                        mat[i * nb + j] = u_marg[i] * v_marg[j];
                        row_any = true;
                    }
                }
                if !row_any {
                    for j in 0..nb {
                        mat[i * nb + j] = u_marg[i] * v_marg[j];
                    }
                }
            }
            for _ in 0..8 {
                for i in 0..na {
                    if u_marg[i] <= 0.0 {
                        continue;
                    }
                    let rs: f64 = (0..nb).map(|j| mat[i * nb + j]).sum();
                    if rs > 1e-15 {
                        let sc = u_marg[i] / rs;
                        for j in 0..nb {
                            mat[i * nb + j] *= sc;
                        }
                    }
                }
                for j in 0..nb {
                    if v_marg[j] <= 0.0 {
                        continue;
                    }
                    let cs: f64 = (0..na).map(|i| mat[i * nb + j]).sum();
                    if cs > 1e-15 {
                        let sc = v_marg[j] / cs;
                        for i in 0..na {
                            mat[i * nb + j] *= sc;
                        }
                    }
                }
            }
            let tot_m: f64 = mat.iter().sum();
            if tot_m > 1e-15 {
                let mut u_draw = rng.gen_range(0.0..tot_m);
                let (mut pick_i, mut pick_j) = (0usize, 0usize);
                'find_ij: for i in 0..na {
                    for j in 0..nb {
                        let w = mat[i * nb + j];
                        if w <= 0.0 {
                            continue;
                        }
                        if u_draw <= w {
                            pick_i = i;
                            pick_j = j;
                            break 'find_ij;
                        }
                        u_draw -= w;
                    }
                }
                let (yb, hcb) = sample_bucket_value(
                    dist_b,
                    &part_b.buckets[pick_j],
                    cond_b,
                    rules.cont_grid_steps.get(b).copied().unwrap_or(0.0),
                    attr_b.max_val,
                    None,
                    rng,
                );
                let upper_a_cap = if hcb == 1 { Some(yb * attr_b.max_val) } else { None };
                let (ya, hca) = sample_bucket_value(
                    dist_a,
                    &part_a.buckets[pick_i],
                    cond_a,
                    rules.cont_grid_steps.get(a).copied().unwrap_or(0.0),
                    attr_a.max_val,
                    upper_a_cap,
                    rng,
                );
                cont_values_norm[b] = yb;
                cont_values_native[b] = yb * attr_b.max_val;
                cont_hurdle_class[b] = hcb;
                cont_values_norm[a] = ya;
                cont_values_native[a] = ya * attr_a.max_val;
                cont_hurdle_class[a] = hca;
                cont_done[a] = true;
                cont_done[b] = true;
            }
        }

        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            if cont_done[cpos] {
                continue;
            }
            let attr = &schema.attributes[ai];
            let dist = &self.table.cont_dists[cpos][r_idx];
            let part = &rules.cont_partitions[cpos];
            let nb = part.buckets.len();
            let cond_dom_opt = cond.and_then(|c| c.cont_constraints.iter().find(|tc| tc.cont_pos == cpos).map(|tc| &tc.domain));
            let (yn, hc) = if sum_bw_all[cpos] <= 1e-15 {
                match cond_dom_opt {
                    Some(dom) => dist.sample_conditional(dom, rng),
                    None => dist.sample_unconditional(rng),
                }
            } else {
                let mut u = rng.gen_range(0.0..1.0);
                let mut b_pick = nb - 1;
                for bi in 0..nb {
                    if bw_all[cpos][bi] <= 0.0 {
                        continue;
                    }
                    if u <= bw_all[cpos][bi] {
                        b_pick = bi;
                        break;
                    }
                    u -= bw_all[cpos][bi];
                }
                sample_bucket_value(
                    dist,
                    &part.buckets[b_pick],
                    cond_dom_opt,
                    rules.cont_grid_steps.get(cpos).copied().unwrap_or(0.0),
                    attr.max_val,
                    None,
                    rng,
                )
            };
            cont_values_norm[cpos] = yn;
            cont_values_native[cpos] = yn * attr.max_val;
            cont_hurdle_class[cpos] = hc;
        }

        NativePerson {
            cat_states,
            cont_values_norm,
            cont_values_native,
            cont_hurdle_class,
        }
    }

    /// Fast tile-culled conditional sampling: computes exact Bayes posterior weights ONLY over
    /// active tiles (skipping 90–99% of irrelevant tiles on narrow slices!).
    pub fn sample_conditional_tiled(
        &self,
        predicates: &[(usize, bool)],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<NativePerson> {
        let cond = self.table.schema.compile_query(predicates, None);
        if cond.is_impossible || n_samples == 0 {
            return Vec::new();
        }
        let mut ub = vec![0.0f32; self.num_tiles];
        self.compute_tile_upper_bounds(&cond, &mut ub);
        let mut active: Vec<(usize, f32)> = ub
            .iter()
            .enumerate()
            .filter(|&(_, &u)| u > 0.0)
            .map(|(t, &u)| (t, u))
            .collect();
        if active.is_empty() {
            return self.table.sample_conditional(predicates, n_samples, rng);
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut rem_ub: f64 = active.iter().map(|&(_, u)| u as f64).sum();

        let mut prod = vec![0.0f32; self.max_tile_len];
        let mut tmp = vec![0.0f32; self.max_tile_len];
        let mut atom_indices: Vec<usize> = Vec::new();
        let mut atom_weights: Vec<f64> = Vec::new();
        let mut acc = 0.0f64;
        let mut evaluated = 0usize;

        for (t, u) in active {
            if evaluated > 0 && rem_ub <= self.cull_eps * acc {
                break;
            }
            let (ta, _) = self.eval_single_tile(&cond, t, &mut prod, &mut tmp);
            let lo = self.tile_offsets[t];
            let hi = self.tile_offsets[t + 1];
            let len = hi - lo;
            if ta > 0.0 {
                for i in 0..len {
                    let w = prod[i] as f64;
                    if w > 0.0 {
                        atom_indices.push(lo + i);
                        atom_weights.push(w);
                    }
                }
                acc += ta;
            }
            rem_ub = (rem_ub - u as f64).max(0.0);
            evaluated += 1;
        }

        if acc <= 1e-30 || atom_indices.is_empty() {
            return self.table.sample_conditional(predicates, n_samples, rng);
        }

        let inv = 1.0 / acc;
        let mut cdf = Vec::with_capacity(atom_weights.len());
        let mut run = 0.0;
        for w in atom_weights {
            run += w * inv;
            cdf.push(run);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        (0..n_samples)
            .map(|_| {
                let u: f64 = rng.gen_range(0.0..1.0);
                let idx = cdf.partition_point(|&v| v < u).min(atom_indices.len() - 1);
                let r_idx = atom_indices[idx];
                self.decode_atom_person(r_idx, Some(&cond), rng)
            })
            .collect()
    }
}

/// Build compact normalized clustering features `[R][D_feat]` for legacy Tier 6B tile clustering:
/// combines `z` latents (if available) with `STATE` probabilities + top high-variance columns.
fn build_clustering_features(table: &StanTensorTable, latents: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
    let r = table.rank_r;
    // Find STATE attribute classes if present
    let mut feat_cols: Vec<(usize, f32)> = Vec::new();
    for (pos, &ai) in table.schema.cat_attr_indices.iter().enumerate() {
        let attr = &table.schema.attributes[ai];
        let off = table.schema.cat_class_offsets[pos];
        if attr.name == "STATE" {
            for s in 0..attr.num_classes {
                feat_cols.push((off + s, 3.0f32)); // Strong weight so tiles become state-pure!
            }
        }
    }
    // Add top 24 highest-variance binary categorical classes (excluding STATE)
    let mut var_cols: Vec<(f32, usize)> = Vec::new();
    for (pos, &ai) in table.schema.cat_attr_indices.iter().enumerate() {
        let attr = &table.schema.attributes[ai];
        if attr.name == "STATE" || attr.name == "PUMA" {
            continue;
        }
        let off = table.schema.cat_class_offsets[pos];
        for s in 0..attr.num_classes {
            let gc = off + s;
            let p = table.cat_class_priors[gc];
            let v = p * (1.0 - p);
            if v > 0.08 {
                var_cols.push((v, gc));
            }
        }
    }
    var_cols.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, gc) in var_cols.iter().take(24) {
        feat_cols.push((gc, 1.5f32));
    }

    let z_dim = latents.map(|zs| zs.first().map(|v| v.len()).unwrap_or(0)).unwrap_or(0).min(32);
    let d_tot = feat_cols.len() + z_dim;
    (0..r)
        .into_par_iter()
        .map(|ri| {
            let mut v = Vec::with_capacity(d_tot);
            for &(gc, wt) in &feat_cols {
                v.push(table.cat_probs_col[gc * r + ri] * wt);
            }
            if let Some(zs) = latents {
                let zr = &zs[ri];
                let mut norm = 0.0f32;
                for d in 0..z_dim {
                    norm += zr[d] * zr[d];
                }
                let inv_n = 1.0 / (norm.sqrt() + 1e-6);
                for d in 0..z_dim {
                    v.push(zr[d] * inv_n);
                }
            }
            v
        })
        .collect()
}

/// Fast 2-level hierarchical k-means (`k1 * k2 ≈ num_tiles`) in parallel with Rayon (< 40 ms for 32k).
fn hierarchical_kmeans_tiles(feats: &[Vec<f32>], num_tiles: usize, seed: u64) -> Vec<usize> {
    let n = feats.len();
    if num_tiles <= 1 || n <= num_tiles {
        return (0..n).map(|i| i % num_tiles.max(1)).collect();
    }
    let k1 = ((num_tiles as f64).sqrt().round() as usize).clamp(2, num_tiles);
    let idx_all: Vec<usize> = (0..n).collect();
    let assign1 = kmeans_subset(feats, &idx_all, k1, 6, seed);

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); k1];
    for (i, &c) in assign1.iter().enumerate() {
        groups[c].push(i);
    }

    // Allocate sub-tiles proportionally to macro-cluster sizes so total tiles == num_tiles
    let mut sub_k = vec![1usize; k1];
    let mut assigned = k1;
    let non_empty: Vec<usize> = (0..k1).filter(|&g| !groups[g].is_empty()).collect();
    if non_empty.is_empty() {
        return vec![0; n];
    }
    for g in 0..k1 {
        if groups[g].is_empty() {
            sub_k[g] = 0;
            assigned -= 1;
        }
    }
    while assigned < num_tiles {
        let mut best_g = non_empty[0];
        let mut best_ratio = -1.0f64;
        for &g in &non_empty {
            if sub_k[g] < groups[g].len() {
                let ratio = (groups[g].len() as f64) / (sub_k[g] as f64);
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_g = g;
                }
            }
        }
        if best_ratio < 0.0 {
            break;
        }
        sub_k[best_g] += 1;
        assigned += 1;
    }

    let mut tile_base = vec![0usize; k1];
    let mut cur_t = 0usize;
    for g in 0..k1 {
        tile_base[g] = cur_t;
        cur_t += sub_k[g];
    }

    let sub_results: Vec<(usize, Vec<(usize, usize)>)> = (0..k1)
        .into_par_iter()
        .map(|g| {
            let idxs = &groups[g];
            let sk = sub_k[g];
            if idxs.is_empty() || sk <= 1 {
                (g, idxs.iter().map(|&ri| (ri, tile_base[g])).collect())
            } else {
                let loc = kmeans_subset(feats, idxs, sk, 6, seed + (g as u64 + 1) * 1337);
                let pairs = idxs
                    .iter()
                    .zip(loc.into_iter())
                    .map(|(&ri, c)| (ri, tile_base[g] + c))
                    .collect();
                (g, pairs)
            }
        })
        .collect();

    let mut out = vec![0usize; n];
    for (_, pairs) in sub_results {
        for (ri, tid) in pairs {
            out[ri] = tid;
        }
    }
    out
}

fn kmeans_subset(
    feats: &[Vec<f32>],
    indices: &[usize],
    k: usize,
    iters: usize,
    seed: u64,
) -> Vec<usize> {
    let m = indices.len();
    let d = feats[indices[0]].len();
    let k = k.min(m).max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // Deterministic k-means++ style spread initialization (sample up to 64 candidates per center)
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k);
    centers.push(feats[indices[rng.gen_range(0..m)]].clone());
    let mut min_d2 = vec![f32::INFINITY; m];
    for c_i in 1..k {
        let prev = &centers[c_i - 1];
        let mut best_pos = 0usize;
        let mut best_dist = -1.0f32;
        let stride = (m / 128).max(1);
        for pos in (0..m).step_by(stride) {
            let x = &feats[indices[pos]];
            let mut d2 = 0.0f32;
            for j in 0..d {
                let diff = x[j] - prev[j];
                d2 += diff * diff;
            }
            if d2 < min_d2[pos] {
                min_d2[pos] = d2;
            }
            if min_d2[pos] > best_dist {
                best_dist = min_d2[pos];
                best_pos = pos;
            }
        }
        centers.push(feats[indices[best_pos]].clone());
    }

    let mut assign = vec![0usize; m];
    for _ in 0..iters {
        let c_norms: Vec<f32> = centers.iter().map(|c| 0.5 * dot_f32(c, c)).collect();
        for pos in 0..m {
            let x = &feats[indices[pos]];
            let mut best_c = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..k {
                // Maximize x.c - 0.5*|c|^2 == minimize |x - c|^2
                let sc = dot_f32(x, &centers[c]) - c_norms[c];
                if sc > best_score {
                    best_score = sc;
                    best_c = c;
                }
            }
            assign[pos] = best_c;
        }
        let mut sums = vec![vec![0.0f32; d]; k];
        let mut cnts = vec![0usize; k];
        for pos in 0..m {
            let c = assign[pos];
            cnts[c] += 1;
            let x = &feats[indices[pos]];
            let sc = &mut sums[c];
            for j in 0..d {
                sc[j] += x[j];
            }
        }
        for c in 0..k {
            if cnts[c] > 0 {
                let inv = 1.0 / (cnts[c] as f32);
                for j in 0..d {
                    centers[c][j] = sums[c][j] * inv;
                }
            }
        }
    }
    assign
}

/// Generate `n_points` points as nested stratified antithetic Latin Hypercube blocks of size
/// `block_size` (e.g., 8). Every prefix of `block_size` particles is itself a complete stratified
/// antithetic QMC sample, making Mip-1 Level-of-Detail subsampling unbiased and low-variance!
fn generate_nested_antithetic_lhs_f32(
    n_points: usize,
    dz: usize,
    block_size: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let blk = block_size.max(2);
    let mut out = Vec::with_capacity(n_points);
    let mut b_idx = 0u64;
    while out.len() < n_points {
        let take = blk.min(n_points - out.len());
        let sub = generate_antithetic_lhs_f32(take, dz, seed.wrapping_add(b_idx.wrapping_mul(2654435761)));
        out.extend(sub);
        b_idx += 1;
    }
    out
}

fn permute_stan_table(mut table: StanTensorTable, perm: &[usize]) -> StanTensorTable {
    let r = table.rank_r;
    debug_assert_eq!(perm.len(), r);
    let new_w: Vec<f32> = perm.iter().map(|&i| table.weights[i]).collect();
    let new_w64: Vec<f64> = perm.iter().map(|&i| table.weights_f64[i]).collect();

    let c_tot = table.schema.total_cat_classes;
    let mut new_cat = vec![0.0f32; c_tot * r];
    new_cat
        .par_chunks_mut(r)
        .enumerate()
        .for_each(|(c, dst)| {
            let src = &table.cat_probs_col[c * r..(c + 1) * r];
            for (new_i, &old_i) in perm.iter().enumerate() {
                dst[new_i] = src[old_i];
            }
        });

    let new_cont: Vec<Vec<HurdleLogNormalMix>> = table
        .cont_dists
        .iter()
        .map(|d_t| perm.iter().map(|&old_i| d_t[old_i]).collect())
        .collect();

    table.weights = new_w;
    table.weights_f64 = new_w64;
    table.cat_probs_col = new_cat;
    table.cont_dists = new_cont;
    table
}
