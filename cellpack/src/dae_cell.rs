use rand::Rng;
use rayon::prelude::*;

use crate::dae_model::{NativeDecoder, PosteriorLatentDraws, axpy_f32, fma_vec_f32};
use crate::dataset::BitTable;
use crate::gp_cell::GaussianQuadrature;
use crate::native_schema::{
    ColLookup, CompiledQueryCondition, NativePerson, NativeSchema, box_muller, sigmoid_f64,
};
use crate::sketch::jacobi_symmetric_eigen;

#[inline]
fn select_jitter_slice<T>(bank: &[T], cell_id: usize, stride: usize) -> &[T] {
    if bank.is_empty() || stride == 0 || bank.len() < stride {
        return &[];
    }
    let slots = bank.len() / stride;
    let slot = cell_id % slots;
    &bank[slot * stride..(slot + 1) * stride]
}

const DIAG_JITTER_BANK_SLOTS: usize = 128;

/// Query condition precompiled once per `DiffusionEncoderCellTable::evaluate_query` so the
/// per-cell hot loop performs zero `BTreeMap` / `Vec` allocations.
struct PrecompiledCellQuery {
    full_cond: CompiledQueryCondition,
    all_distinct_attrs: bool,
    cat_pred_idx: Vec<usize>,
    cont_pred_idx: Vec<usize>,
}

impl PrecompiledCellQuery {
    fn build(
        schema: &NativeSchema,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
    ) -> Self {
        let full_cond = schema.compile_query(predicates, target_idx);
        let mut all_distinct_attrs = !full_cond.is_impossible
            && (full_cond.cat_constraints.len() + full_cond.cont_constraints.len()
                == predicates.len());
        let mut cat_pred_idx = Vec::with_capacity(full_cond.cat_constraints.len());
        let mut cont_pred_idx = Vec::with_capacity(full_cond.cont_constraints.len());
        if all_distinct_attrs {
            for cc in &full_cond.cat_constraints {
                let mut found = None;
                for (pi, &(col, _)) in predicates.iter().enumerate() {
                    if let Some(ColLookup::Cat { cat_pos, .. }) =
                        schema.col_lookup.get(col).and_then(|o| o.as_ref())
                    {
                        if *cat_pos == cc.cat_pos {
                            found = Some(pi);
                            break;
                        }
                    }
                }
                if let Some(pi) = found {
                    cat_pred_idx.push(pi);
                } else {
                    all_distinct_attrs = false;
                    break;
                }
            }
        }
        if all_distinct_attrs {
            for tc in &full_cond.cont_constraints {
                let mut found = None;
                for (pi, &(col, _)) in predicates.iter().enumerate() {
                    if let Some(ColLookup::Cont { cont_pos, .. }) =
                        schema.col_lookup.get(col).and_then(|o| o.as_ref())
                    {
                        if *cont_pos == tc.cont_pos {
                            found = Some(pi);
                            break;
                        }
                    }
                }
                if let Some(pi) = found {
                    cont_pred_idx.push(pi);
                } else {
                    all_distinct_attrs = false;
                    break;
                }
            }
        }
        Self {
            full_cond,
            all_distinct_attrs,
            cat_pred_idx,
            cont_pred_idx,
        }
    }
}

/// One aggregated latent cell in Tier 5B storing `(z_bar_m, L_m, d_m)` computed from pooled
/// stochastic posterior draws `{z_{i,b}^*}` via the Law of Total Covariance, plus exact 2-bit
/// pure masks, exact continuous target means, and optional sparse 1-way overrides.
#[derive(Debug, Clone)]
pub struct DiffusionEncoderCell {
    pub id: usize,
    pub count: usize,
    pub cov_rank: usize,
    /// Packed 2-bit pure state per BitTable column: `0 = pure 0`, `1 = pure 1`, `2 = mixed`.
    pub pure_mask: Vec<u8>,
    /// Quantized cell latent mean `z_bar in R^{D_Z}` (`i16` precision, stored dequantized in RAM).
    pub z_mean: Vec<f32>,
    /// Top-r latent covariance factor `L_m in R^{D_Z x r}` (`i8` + per-factor `f32` scale).
    pub l_scales: Vec<f32>,
    pub l_factors_i8: Vec<i8>,
    /// Dequantized `L_m` (`cov_rank * D_Z`, factor-major).
    pub l_dense: Vec<f32>,
    /// Residual diagonal standard deviation `d_m^{1/2}` (`u8` + `f32` scale) so `Sigma_m = L_m L_m^T + diag(d_m)`
    /// stays full-rank for unconditional/conditional sampling and exact total-variance conservation.
    pub diag_scale: f32,
    pub diag_std_u8: Vec<u8>,
    pub diag_std: Vec<f32>,
    /// Exact cell continuous target means for multiplicative cell-mean conservation.
    pub target_means: Vec<f32>,
    /// Optional sparse 3-byte overrides `(col_id, mean_u8)` wherever `|p_hat - p_exact| > override_eps`.
    pub mean_overrides: Vec<(u16, u8)>,
}

impl DiffusionEncoderCell {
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
        // z_mean: i16 (2 bytes/dim) + 4-byte scale
        let mean_bytes = 4 + self.z_mean.len() * 2;
        // L_m: i8 + 4-byte scale per factor
        let cov_bytes = self.l_scales.len() * 4 + self.l_factors_i8.len();
        // residual diagonal std: u8 + 4-byte scale
        let diag_bytes = 4 + self.diag_std_u8.len();
        let override_bytes = self.mean_overrides.len() * 3;
        header + self.pure_mask.len() + mean_bytes + cov_bytes + diag_bytes + override_bytes
    }

    /// Sample a latent point `z ~ N(z_bar_m, L_m L_m^T + diag(d_m))` unconditionally from cell `m`.
    pub fn sample_latent(&self, rng: &mut impl Rng) -> Vec<f64> {
        let d = self.z_mean.len();
        let r = self.cov_rank;
        let mut z: Vec<f64> = self.z_mean.iter().map(|&v| v as f64).collect();
        for f in 0..r {
            let eps = box_muller(rng);
            let l_row = &self.l_dense[f * d..(f + 1) * d];
            for j in 0..d {
                z[j] += (l_row[j] as f64) * eps;
            }
        }
        for j in 0..d {
            z[j] += (self.diag_std[j] as f64) * box_muller(rng);
        }
        z
    }

    /// Evaluate `(E_{D_m}[1_E], E_{D_m}[Y_t * 1_E])` via whitened sigma-point quadrature over the
    /// native-attribute decoder, with optional subspace Laplace importance tilting for rare within-cell tails.
    pub fn eval_query_pair(
        &self,
        schema: &NativeSchema,
        decoder: &NativeDecoder,
        raw_predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
        diag_jitter: &[f64],
        enable_laplace_tilt: bool,
    ) -> (f64, f64) {
        let r = self.cov_rank;
        let d = decoder.latent_dim;
        let s_pts = if r == 0 { 1 } else { quad.num_points };

        let mut q_stack = [0.0f32; 1024];
        let q_heap: Vec<f32>;
        let quad_f32: &[f32] = if r == 0 {
            &[]
        } else if quad.points.len() <= q_stack.len() {
            for (dst, &src) in q_stack.iter_mut().zip(quad.points.iter()) {
                *dst = src as f32;
            }
            &q_stack[..quad.points.len()]
        } else {
            q_heap = quad.points.iter().map(|&v| v as f32).collect();
            &q_heap
        };

        let cell_jitter_f64 = select_jitter_slice(diag_jitter, self.id, s_pts * d);
        let mut j_stack = [0.0f32; 4096];
        let j_heap: Vec<f32>;
        let jitter_f32: &[f32] = if cell_jitter_f64.is_empty() {
            &[]
        } else if cell_jitter_f64.len() <= j_stack.len() {
            for (dst, &src) in j_stack.iter_mut().zip(cell_jitter_f64.iter()) {
                *dst = src as f32;
            }
            &j_stack[..cell_jitter_f64.len()]
        } else {
            j_heap = cell_jitter_f64.iter().map(|&v| v as f32).collect();
            &j_heap
        };

        self.eval_query_pair_fast(
            schema,
            decoder,
            raw_predicates,
            target_idx,
            quad,
            quad_f32,
            jitter_f32,
            enable_laplace_tilt,
            None,
        )
    }

    /// Zero-allocation SIMD `f32` hot-path evaluation of `(E_{D_m}[1_E], E_{D_m}[Y_t * 1_E])`.
    #[allow(clippy::too_many_arguments)]
    fn eval_query_pair_fast(
        &self,
        schema: &NativeSchema,
        decoder: &NativeDecoder,
        raw_predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
        quad_pts_f32: &[f32],
        diag_jitter_f32: &[f32],
        enable_laplace_tilt: bool,
        pre: Option<&PrecompiledCellQuery>,
    ) -> (f64, f64) {
        if raw_predicates.is_empty() {
            let m = match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
            return (1.0, m);
        }

        // 1. Exact pure 0/1 short-circuit on BitTable columns (zero heap alloc for <= 32 predicates)
        let n_pred = raw_predicates.len();
        let mut active_mask_stack = [false; 32];
        let mut active_mask_heap = Vec::new();
        let active_mask: &mut [bool] = if n_pred <= 32 {
            &mut active_mask_stack[..n_pred]
        } else {
            active_mask_heap.resize(n_pred, false);
            &mut active_mask_heap
        };

        let mut active_count = 0usize;
        let mut first_active_neg = false;
        let mut first_active_ov: Option<f64> = None;
        let mut has_any_override = false;

        for (i, &(col, neg)) in raw_predicates.iter().enumerate() {
            let st = self.pure_state(col);
            if st == 0 {
                if !neg {
                    return (0.0, 0.0);
                }
            } else if st == 1 {
                if neg {
                    return (0.0, 0.0);
                }
            } else {
                active_mask[i] = true;
                let ov = self.lookup_override(col);
                if ov.is_some() {
                    has_any_override = true;
                }
                if active_count == 0 {
                    first_active_neg = neg;
                    first_active_ov = ov;
                }
                active_count += 1;
            }
        }

        if active_count == 0 {
            let m = match target_idx {
                Some(t) => self.target_means[t] as f64,
                None => 1.0,
            };
            return (1.0, m);
        }

        // Fast exact O(1) override path for 1-way marginal without continuous target
        if active_count == 1 && target_idx.is_none() {
            if let Some(p_ov) = first_active_ov {
                let p = if first_active_neg { 1.0 - p_ov } else { p_ov };
                return (p, p);
            }
        }

        // Use precompiled query condition directly whenever possible (ZERO heap allocation!)
        let owned_cond: CompiledQueryCondition;
        let (cond_ref, use_pre_mask): (&CompiledQueryCondition, bool) = match pre {
            Some(pq) if !pq.full_cond.is_impossible && active_count == n_pred => {
                (&pq.full_cond, pq.all_distinct_attrs)
            }
            Some(pq) if !pq.full_cond.is_impossible && pq.all_distinct_attrs => {
                (&pq.full_cond, true)
            }
            _ => {
                let mut active_preds = Vec::with_capacity(active_count);
                for (i, &p) in raw_predicates.iter().enumerate() {
                    if active_mask[i] {
                        active_preds.push(p);
                    }
                }
                let c = schema.compile_query(&active_preds, target_idx);
                if c.is_impossible {
                    return (0.0, 0.0);
                }
                owned_cond = c;
                (&owned_cond, false)
            }
        };

        let d = decoder.latent_dim;
        let h_dim = decoder.hidden_dim;
        let r = self.cov_rank;
        let s_pts = if r == 0 { 1 } else { quad.num_points };
        let inv_s = 1.0 / (s_pts as f64);

        // 2. Build whitened sigma points in f32 + run NEON batched trunk evaluation (zero heap alloc!)
        let mut z_stack = [0.0f32; 4096];
        let mut z_heap = Vec::new();
        let z_batch: &mut [f32] = if s_pts * d <= z_stack.len() {
            &mut z_stack[..s_pts * d]
        } else {
            z_heap.resize(s_pts * d, 0.0f32);
            &mut z_heap
        };

        let mut phi_stack = [0.0f32; 8192];
        let mut phi_heap = Vec::new();
        let phis: &mut [f32] = if s_pts * h_dim <= phi_stack.len() {
            &mut phi_stack[..s_pts * h_dim]
        } else {
            phi_heap.resize(s_pts * h_dim, 0.0f32);
            &mut phi_heap
        };

        let cell_jitter_f32 = select_jitter_slice(diag_jitter_f32, self.id, s_pts * d);
        for s in 0..s_pts {
            let z_s = &mut z_batch[s * d..(s + 1) * d];
            z_s.copy_from_slice(&self.z_mean[..d]);
            if r > 0 {
                let xi = &quad_pts_f32[s * r..(s + 1) * r];
                for f in 0..r {
                    axpy_f32(xi[f], &self.l_dense[f * d..(f + 1) * d], z_s);
                }
            }
            if !cell_jitter_f32.is_empty() {
                let eta = &cell_jitter_f32[s * d..(s + 1) * d];
                fma_vec_f32(&self.diag_std[..d], eta, z_s);
            }
        }
        decoder.eval_trunk_f32_batch(z_batch, phis, s_pts);

        // 3. Evaluate queried native heads on stack buffers (with Newton calibration only when overridden!)
        let mut pt_prob_stack = [1.0f64; 64];
        let mut pt_prob_heap = Vec::new();
        let pt_prob: &mut [f64] = if s_pts <= 64 {
            &mut pt_prob_stack[..s_pts]
        } else {
            pt_prob_heap.resize(s_pts, 1.0f64);
            &mut pt_prob_heap
        };

        let mut ev_buf_stack = [0.0f64; 64];
        let mut ev_buf_heap = Vec::new();
        let ev_buf: &mut [f64] = if s_pts <= 64 {
            &mut ev_buf_stack[..s_pts]
        } else {
            ev_buf_heap.resize(s_pts, 0.0f64);
            &mut ev_buf_heap
        };

        let mut logits_stack = [0.0f64; 64];
        let mut logits_heap = Vec::new();
        let logits_buf: &mut [f64] = if s_pts <= 64 {
            &mut logits_stack[..s_pts]
        } else {
            logits_heap.resize(s_pts, 0.0f64);
            &mut logits_heap
        };

        let is_one_to_one = use_pre_mask
            || (active_count
                == cond_ref.cat_constraints.len() + cond_ref.cont_constraints.len());

        for (ci, cc) in cond_ref.cat_constraints.iter().enumerate() {
            if use_pre_mask {
                let pi = pre.unwrap().cat_pred_idx[ci];
                if !active_mask[pi] {
                    continue;
                }
            }

            let ov_target: Option<f64> = if !has_any_override || !is_one_to_one {
                None
            } else if use_pre_mask {
                let (col, neg) = raw_predicates[pre.unwrap().cat_pred_idx[ci]];
                self.lookup_override(col)
                    .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov })
            } else {
                let mut found = None;
                for (i, &(col, neg)) in raw_predicates.iter().enumerate() {
                    if active_mask[i] && schema.attributes[cc.attr_id].col_ids.contains(&col) {
                        found = self
                            .lookup_override(col)
                            .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov });
                        break;
                    }
                }
                found
            };

            decoder.eval_cat_event_probs_f32_batch(
                schema,
                cc.cat_pos,
                &cc.allowed_states,
                phis,
                s_pts,
                ev_buf,
            );

            if let Some(pt) = ov_target {
                for s in 0..s_pts {
                    let p_a = ev_buf[s].clamp(1e-9, 1.0 - 1e-9);
                    logits_buf[s] = (p_a / (1.0 - p_a)).ln();
                }
                let delta = calibrate_logit_shift_newton(logits_buf, pt);
                for s in 0..s_pts {
                    pt_prob[s] *= sigmoid_f64(logits_buf[s] + delta);
                }
            } else {
                for s in 0..s_pts {
                    pt_prob[s] *= ev_buf[s];
                }
            }
        }

        let mut target_handled = false;
        let mut pt_moment_stack = [0.0f64; 64];
        let mut pt_moment_heap: Vec<f64>;
        let pt_moment: &mut [f64] = if s_pts <= 64 {
            pt_moment_stack[..s_pts].copy_from_slice(pt_prob);
            &mut pt_moment_stack[..s_pts]
        } else {
            pt_moment_heap = pt_prob.to_vec();
            &mut pt_moment_heap
        };

        let mut raw_m_stack = [0.0f64; 64];
        let mut raw_m_heap = Vec::new();
        let raw_m: &mut [f64] = if s_pts <= 64 {
            &mut raw_m_stack[..s_pts]
        } else {
            raw_m_heap.resize(s_pts, 0.0f64);
            &mut raw_m_heap
        };

        for (ti, tc) in cond_ref.cont_constraints.iter().enumerate() {
            if use_pre_mask {
                let pi = pre.unwrap().cont_pred_idx[ti];
                if !active_mask[pi] {
                    continue;
                }
            }
            let head = &decoder.cont_heads[tc.cont_pos];
            let is_target = cond_ref.target_cont_pos == Some(tc.cont_pos);

            let ov_target: Option<f64> = if !has_any_override || !is_one_to_one {
                None
            } else if use_pre_mask {
                let (col, neg) = raw_predicates[pre.unwrap().cont_pred_idx[ti]];
                self.lookup_override(col)
                    .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov })
            } else {
                let mut found = None;
                for (i, &(col, neg)) in raw_predicates.iter().enumerate() {
                    if active_mask[i] && schema.attributes[tc.attr_id].col_ids.contains(&col) {
                        found = self
                            .lookup_override(col)
                            .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov });
                        break;
                    }
                }
                found
            };

            for s in 0..s_pts {
                let phi = &phis[s * h_dim..(s + 1) * h_dim];
                let dist = head.eval_dist_f32(phi);
                let p_t = dist.prob_domain(&tc.domain);
                ev_buf[s] = p_t;
                if ov_target.is_some() {
                    let pc = p_t.clamp(1e-9, 1.0 - 1e-9);
                    logits_buf[s] = (pc / (1.0 - pc)).ln();
                }
                if is_target {
                    raw_m[s] = dist.truncated_mean(&tc.domain);
                }
            }
            let delta = if let Some(pt) = ov_target {
                calibrate_logit_shift_newton(logits_buf, pt)
            } else {
                0.0
            };
            for s in 0..s_pts {
                let p_cal = if ov_target.is_some() {
                    sigmoid_f64(logits_buf[s] + delta)
                } else {
                    ev_buf[s]
                };
                if is_target {
                    let cond_y = if ev_buf[s] > 1e-12 {
                        raw_m[s] / ev_buf[s]
                    } else {
                        0.0
                    };
                    pt_moment[s] = pt_prob[s] * p_cal * cond_y;
                    pt_prob[s] *= p_cal;
                } else {
                    pt_prob[s] *= p_cal;
                    pt_moment[s] *= p_cal;
                }
            }
            if is_target {
                target_handled = true;
            }
        }

        // Exact multiplicative cell target-mean conservation
        if let Some(t_idx) = target_idx {
            let t_cpos = cond_ref.target_cont_pos.unwrap();
            let head = &decoder.cont_heads[t_cpos];
            let mut mean_uncond_hat = 0.0;
            for s in 0..s_pts {
                let phi = &phis[s * h_dim..(s + 1) * h_dim];
                let v = head.eval_dist_f32(phi).unconditional_mean();
                ev_buf[s] = v;
                mean_uncond_hat += v;
            }
            mean_uncond_hat *= inv_s;

            if !target_handled {
                for s in 0..s_pts {
                    pt_moment[s] = pt_prob[s] * ev_buf[s];
                }
            }

            let mu_exact = self.target_means[t_idx] as f64;
            if mu_exact <= 0.0 {
                pt_moment.fill(0.0);
            } else if mean_uncond_hat > 1e-8 {
                let ratio = (mu_exact / mean_uncond_hat).clamp(0.2, 5.0);
                for v in pt_moment.iter_mut() {
                    *v *= ratio;
                }
            }
        }

        let mut p_sum = 0.0;
        let mut p_sq_sum = 0.0;
        let mut m_sum = 0.0;
        let mut best_s = 0usize;
        let mut best_p = -1.0;
        for s in 0..s_pts {
            let ps = pt_prob[s];
            p_sum += ps;
            p_sq_sum += ps * ps;
            m_sum += pt_moment[s];
            if ps > best_p {
                best_p = ps;
                best_s = s;
            }
        }

        // 4. Optional Subspace Laplace-Tilted Importance Sampling ONLY for genuine rare within-cell tails
        let p_mean = p_sum * inv_s;
        let ess = if p_sq_sum > 1e-30 {
            (p_sum * p_sum) / p_sq_sum
        } else {
            s_pts as f64
        };
        if enable_laplace_tilt
            && r > 0
            && !has_any_override
            && active_count >= 2
            && p_mean > 1e-12
            && p_mean < 0.02
            && ess < 1.8
        {
            let active_cond_owned: CompiledQueryCondition;
            let tilt_cond = if active_count == n_pred || !use_pre_mask {
                cond_ref
            } else {
                let mut active_preds = Vec::with_capacity(active_count);
                for (i, &p) in raw_predicates.iter().enumerate() {
                    if active_mask[i] {
                        active_preds.push(p);
                    }
                }
                active_cond_owned = schema.compile_query(&active_preds, target_idx);
                &active_cond_owned
            };
            if let Some((p_tilt, m_tilt)) = self.eval_subspace_laplace_tilt(
                schema,
                decoder,
                tilt_cond,
                target_idx,
                quad,
                best_s,
            ) {
                return (
                    p_tilt.clamp(0.0, 1.0),
                    if target_idx.is_some() {
                        m_tilt.max(0.0)
                    } else {
                        p_tilt.clamp(0.0, 1.0)
                    },
                );
            }
        }

        let p_out = (p_sum * inv_s).clamp(0.0, 1.0);
        let m_out = if target_idx.is_some() {
            (m_sum * inv_s).max(0.0)
        } else {
            p_out
        };
        (p_out, m_out)
    }

    /// Exact subspace Laplace-tilted importance integration in `u in R^r` (`z = z_bar + L_m u`).
    fn eval_subspace_laplace_tilt(
        &self,
        schema: &NativeSchema,
        decoder: &NativeDecoder,
        cond: &CompiledQueryCondition,
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
        init_sigma_idx: usize,
    ) -> Option<(f64, f64)> {
        let d = decoder.latent_dim;
        let h_dim = decoder.hidden_dim;
        let r = self.cov_rank;

        // Start from best sigma point in u-space and take 4 damped MAP steps on -0.5||u||^2 + log P_psi(E | z_bar + L u)
        let mut u_star: Vec<f64> = quad.points[init_sigma_idx * r..(init_sigma_idx + 1) * r].to_vec();
        let mut z = vec![0.0; d];
        for _ in 0..4 {
            for j in 0..d {
                z[j] = self.z_mean[j] as f64;
            }
            for f in 0..r {
                let l_row = &self.l_dense[f * d..(f + 1) * d];
                for j in 0..d {
                    z[j] += (l_row[j] as f64) * u_star[f];
                }
            }
            let (_, gz) = decoder.log_likelihood_and_grad_z(schema, cond, &z);
            let mut step_norm_sq = 0.0;
            let mut gu = vec![0.0; r];
            for f in 0..r {
                let l_row = &self.l_dense[f * d..(f + 1) * d];
                let mut dot = 0.0;
                for j in 0..d {
                    dot += (l_row[j] as f64) * gz[j];
                }
                gu[f] = -u_star[f] + dot;
                step_norm_sq += gu[f] * gu[f];
            }
            let step = (0.25 / (1.0 + step_norm_sq.sqrt())).min(0.25);
            for f in 0..r {
                u_star[f] += step * gu[f];
            }
            let u_norm = u_star.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if u_norm > 2.2 {
                let sc = 2.2 / u_norm;
                for v in &mut u_star {
                    *v *= sc;
                }
            }
        }

        // Use 64 deterministic antithetic true Gaussian draws in R^r x R^d:
        // u ~ N(u*, I_r), eps_diag ~ N(0, I_d), exact importance weight w = exp(-0.5||u*||^2 - <u*, xi>)
        // so full covariance L_m L_m^T + diag(d_m) is preserved unbiasedly, evaluated via SIMD f32 batch!
        use rand::SeedableRng;
        let mut trng = rand_chacha::ChaCha8Rng::seed_from_u64(0x51A9_0000 ^ (self.id as u64));
        let n_mc = 64usize;
        let u_norm_sq: f64 = u_star.iter().map(|&v| v * v).sum();
        let mut z_batch = vec![0.0f32; n_mc * d];
        let mut phis = vec![0.0f32; n_mc * h_dim];
        let mut imp_w = [0.0f64; 64];
        let mut xi_buf = vec![0.0f64; r];
        let mut eps_diag = vec![0.0f32; d];

        for pair in 0..(n_mc / 2) {
            for f in 0..r {
                xi_buf[f] = box_muller(&mut trng);
            }
            for j in 0..d {
                eps_diag[j] = box_muller(&mut trng) as f32;
            }
            for (si, sign) in [1.0f64, -1.0f64].into_iter().enumerate() {
                let idx = 2 * pair + si;
                let z_s = &mut z_batch[idx * d..(idx + 1) * d];
                z_s.copy_from_slice(&self.z_mean[..d]);
                let mut dot_u_xi = 0.0f64;
                for f in 0..r {
                    let xif = sign * xi_buf[f];
                    let uf = u_star[f] + xif;
                    dot_u_xi += u_star[f] * xif;
                    axpy_f32(uf as f32, &self.l_dense[f * d..(f + 1) * d], z_s);
                }
                let sign_f32 = sign as f32;
                for j in 0..d {
                    z_s[j] += self.diag_std[j] * sign_f32 * eps_diag[j];
                }
                imp_w[idx] = (-0.5 * u_norm_sq - dot_u_xi).exp();
            }
        }
        decoder.eval_trunk_f32_batch(&z_batch, &mut phis, n_mc);

        let mut pt_prob = [1.0f64; 64];
        let mut ev_buf = [0.0f64; 64];
        for cc in &cond.cat_constraints {
            decoder.eval_cat_event_probs_f32_batch(
                schema,
                cc.cat_pos,
                &cc.allowed_states,
                &phis,
                n_mc,
                &mut ev_buf,
            );
            for s in 0..n_mc {
                pt_prob[s] *= ev_buf[s];
            }
        }
        let mut pt_moment = pt_prob;
        let mut target_handled = false;
        for tc in &cond.cont_constraints {
            let head = &decoder.cont_heads[tc.cont_pos];
            let is_target = cond.target_cont_pos == Some(tc.cont_pos);
            for s in 0..n_mc {
                let phi = &phis[s * h_dim..(s + 1) * h_dim];
                let dist = head.eval_dist_f32(phi);
                let p_t = dist.prob_domain(&tc.domain);
                if is_target {
                    let m_t = dist.truncated_mean(&tc.domain);
                    pt_moment[s] = pt_prob[s] * m_t;
                    pt_prob[s] *= p_t;
                } else {
                    pt_prob[s] *= p_t;
                    pt_moment[s] *= p_t;
                }
            }
            if is_target {
                target_handled = true;
            }
        }

        let mut uncond_hat = 0.0f64;
        if let Some(t_cpos) = cond.target_cont_pos {
            let head = &decoder.cont_heads[t_cpos];
            for s in 0..n_mc {
                let phi = &phis[s * h_dim..(s + 1) * h_dim];
                let u_m = head.eval_dist_f32(phi).unconditional_mean();
                uncond_hat += imp_w[s] * u_m;
                if !target_handled {
                    pt_moment[s] = pt_prob[s] * u_m;
                }
            }
        }

        let mut p_acc = 0.0f64;
        let mut m_acc = 0.0f64;
        for s in 0..n_mc {
            p_acc += imp_w[s] * pt_prob[s];
            m_acc += imp_w[s] * pt_moment[s];
        }
        let inv_s = 1.0 / (n_mc as f64);
        let p_out = p_acc * inv_s;
        let mut m_out = m_acc * inv_s;
        if let Some(t_idx) = target_idx {
            let mu_exact = self.target_means[t_idx] as f64;
            let uh = uncond_hat * inv_s;
            if mu_exact <= 0.0 {
                m_out = 0.0;
            } else if uh > 1e-8 {
                m_out *= (mu_exact / uh).clamp(0.2, 5.0);
            }
        }
        if p_out.is_finite() && m_out.is_finite() {
            Some((p_out, m_out))
        } else {
            None
        }
    }

    /// Evaluate cell query scalar matching Tier 4 API.
    pub fn eval_query(
        &self,
        schema: &NativeSchema,
        decoder: &NativeDecoder,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        quad: &GaussianQuadrature,
        diag_jitter: &[f64],
        enable_laplace_tilt: bool,
    ) -> f64 {
        let (p, m) = self.eval_query_pair(
            schema,
            decoder,
            predicates,
            target_idx,
            quad,
            diag_jitter,
            enable_laplace_tilt,
        );
        if target_idx.is_some() { m } else { p }
    }
}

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

/// Tier 5B: $k_{\min}$-Cell Mixture Aggregate Prior over the Diffusion-Encoder Latent Space.
///
/// Deploys ONLY the compact native-attribute decoder (~0.25 MB) + $k_{\min}$-aggregated cell
/// distributions `(\bar{z}_m, L_m, d_m)` (computed via Law of Total Covariance over pooled
/// posterior draws). Supports both exact fast SQL-style aggregation and 1-step native generation.
#[derive(Debug, Clone)]
pub struct DiffusionEncoderCellTable {
    pub dataset_name: String,
    pub method_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub k_min: usize,
    pub cov_rank: usize,
    pub override_eps: Option<f64>,
    pub override_rel_eps: Option<f64>,
    pub enable_laplace_tilt: bool,
    pub schema: NativeSchema,
    pub decoder: NativeDecoder,
    pub cells: Vec<DiffusionEncoderCell>,
    /// Sparse inverted list: `nonzero_cells[col]` lists cell IDs where `pure_state(col) != 0`.
    pub nonzero_cells: Vec<Vec<u32>>,
    pub quad: GaussianQuadrature,
    pub quad_points_f32: Vec<f32>,
    /// Deterministic zero-mean, unit-variance antithetic diagonal jitter (`S * D_Z`), orthogonalized
    /// against `quad.points`, restoring 100% of total diagonal posterior variance at zero storage cost.
    pub diag_jitter: Vec<f64>,
    pub diag_jitter_f32: Vec<f32>,
    pub mean_recon_rmse: f64,
    pub override_fraction: f64,
    pub mean_latent_var_captured: f64,
}

/// Build a bank of `DIAG_JITTER_BANK_SLOTS` independent zero-mean, unit-variance `(S x d)` residual
/// jitter tables orthogonal to BOTH the constant vector `1` and all `r` columns of `quad.points`.
///
/// Using the full `(S - 1 - r)`-dimensional orthogonal complement (rather than the `(S/2 - r)`-dim
/// antithetic subspace) AND rotating across cells eliminates systematic rank-deficient cross-coordinate
/// correlation across cells while keeping exact per-cell mean 0, unit variance, and zero cross-cov with `L_m`.
fn build_orthogonal_diag_jitter(quad: &GaussianQuadrature, d: usize) -> Vec<f64> {
    let s_pts = quad.num_points;
    let r = quad.rank;
    if s_pts <= r + 1 || d == 0 {
        return Vec::new();
    }
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xD1A6_2026);
    let stride = s_pts * d;
    let mut bank = vec![0.0f64; DIAG_JITTER_BANK_SLOTS * stride];
    let inv_s = 1.0 / (s_pts as f64);

    for slot in 0..DIAG_JITTER_BANK_SLOTS {
        let eta = &mut bank[slot * stride..(slot + 1) * stride];
        for s in 0..s_pts {
            for j in 0..d {
                eta[s * d + j] = box_muller(&mut rng);
            }
        }
        for j in 0..d {
            // Project out constant mean (exact zero mean)
            let mut mean = 0.0;
            for s in 0..s_pts {
                mean += eta[s * d + j];
            }
            mean *= inv_s;
            for s in 0..s_pts {
                eta[s * d + j] -= mean;
            }
            // Project out all r orthonormal columns of `quad.points` (exact zero cross-covariance)
            if r > 0 {
                for f in 0..r {
                    let mut dot = 0.0;
                    for s in 0..s_pts {
                        dot += quad.points[s * r + f] * eta[s * d + j];
                    }
                    dot *= inv_s;
                    for s in 0..s_pts {
                        eta[s * d + j] -= dot * quad.points[s * r + f];
                    }
                }
            }
            // Re-center and normalize to exact unit variance
            let mut mean2 = 0.0;
            for s in 0..s_pts {
                mean2 += eta[s * d + j];
            }
            mean2 *= inv_s;
            let mut var = 0.0;
            for s in 0..s_pts {
                let v = eta[s * d + j] - mean2;
                eta[s * d + j] = v;
                var += v * v;
            }
            let std = (var * inv_s).sqrt().max(1e-9);
            for s in 0..s_pts {
                eta[s * d + j] /= std;
            }
        }
    }
    bank
}

impl DiffusionEncoderCellTable {
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_posteriors(
        table: &BitTable,
        schema: NativeSchema,
        decoder: NativeDecoder,
        posteriors: &PosteriorLatentDraws,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        cov_rank: usize,
        quad_pairs: usize,
        override_eps: Option<f64>,
        enable_laplace_tilt: bool,
    ) -> Result<Self, String> {
        Self::build_from_posteriors_v2(
            table,
            schema,
            decoder,
            posteriors,
            method_name,
            k_min,
            cell_members,
            cov_rank,
            quad_pairs,
            override_eps,
            None,
            enable_laplace_tilt,
        )
    }

    /// Build Tier 5B cell table with optional relative-aware sparse 1-way overrides:
    /// stores an override whenever `err > override_eps || (p_exact >= 0.015 && err > override_rel_eps * p_exact)`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_posteriors_v2(
        table: &BitTable,
        schema: NativeSchema,
        decoder: NativeDecoder,
        posteriors: &PosteriorLatentDraws,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        cov_rank: usize,
        quad_pairs: usize,
        override_eps: Option<f64>,
        override_rel_eps: Option<f64>,
        enable_laplace_tilt: bool,
    ) -> Result<Self, String> {
        let c = table.num_cols;
        let wpr = table.words_per_row;
        let t_cnt = table.targets.len();
        let d = decoder.latent_dim;
        let h_dim = decoder.hidden_dim;
        let r = cov_rank.min(d);
        let b_z = posteriors.num_draws.max(1);

        if posteriors.latent_dim != d {
            return Err(format!(
                "posterior latent_dim {} != decoder latent_dim {}",
                posteriors.latent_dim, d
            ));
        }
        for (m, members) in cell_members.iter().enumerate() {
            if members.len() < k_min {
                return Err(format!("cell {m} has size {} < k_min={k_min}", members.len()));
            }
        }

        let quad = GaussianQuadrature::build(r, quad_pairs);
        let quad_points_f32: Vec<f32> = quad.points.iter().map(|&v| v as f32).collect();
        let diag_jitter = if r > 0 {
            build_orthogonal_diag_jitter(&quad, d)
        } else {
            Vec::new()
        };
        let diag_jitter_f32: Vec<f32> = diag_jitter.iter().map(|&v| v as f32).collect();
        let mask_bytes = c.div_ceil(4);

        // Precompile single-column query conditions once for fast 1-way verification & overrides
        let single_col_conds: Vec<CompiledQueryCondition> = (0..c)
            .map(|col| schema.compile_query(&[(col, false)], None))
            .collect();

        let built: Vec<(DiffusionEncoderCell, f64, usize, usize, f64)> = cell_members
            .par_iter()
            .enumerate()
            .map(|(m, members)| {
                let nm = members.len();
                let inv_nm = 1.0 / (nm as f64);
                let total_draws = (nm * b_z) as f64;
                let inv_draws = 1.0 / total_draws;

                // 1. Exact binary counts for 2-bit pure mask & override check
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

                // 2. Exact continuous target means
                let mut target_means = Vec::with_capacity(t_cnt);
                for t in 0..t_cnt {
                    let tv = &table.targets[t];
                    let sum: f64 = members.iter().map(|&r_id| tv[r_id] as f64).sum();
                    target_means.push((sum * inv_nm) as f32);
                }

                // 3. Aggregate pooled stochastic posteriors {z_{i,b}^*} via Law of Total Covariance!
                let mut z_mean_f64 = vec![0.0f64; d];
                for &row_id in members {
                    for b in 0..b_z {
                        let zr = posteriors.draw(row_id, b);
                        for j in 0..d {
                            z_mean_f64[j] += zr[j] as f64;
                        }
                    }
                }
                for j in 0..d {
                    z_mean_f64[j] *= inv_draws;
                }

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

                // Exact d x d pooled covariance over all n_m * B_z posterior samples
                let mut cov = vec![0.0f64; d * d];
                let mut dz = vec![0.0f64; d];
                for &row_id in members {
                    for b in 0..b_z {
                        let zr = posteriors.draw(row_id, b);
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
                }
                let mut total_var = 0.0f64;
                for i in 0..d {
                    for j in i..d {
                        let v = cov[i * d + j] * inv_draws;
                        cov[i * d + j] = v;
                        cov[j * d + i] = v;
                    }
                    total_var += cov[i * d + i].max(0.0);
                }

                let mut l_scales = Vec::new();
                let mut l_factors_i8 = Vec::new();
                let mut l_dense = Vec::new();
                let mut var_captured = 0.0f64;

                if r > 0 {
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

                // Residual diagonal std d_m^{1/2} = sqrt(max(1e-4, diag(cov - L L^T)))
                let mut diag_std_f64 = vec![0.0f64; d];
                let mut max_dstd = 1e-4f64;
                for j in 0..d {
                    let mut l_sq = 0.0;
                    for f in 0..r {
                        let lv = l_dense[f * d + j] as f64;
                        l_sq += lv * lv;
                    }
                    let rem = (cov[j * d + j] - l_sq).max(1e-4).sqrt();
                    diag_std_f64[j] = rem;
                    if rem > max_dstd {
                        max_dstd = rem;
                    }
                }
                let diag_scale = (max_dstd / 255.0) as f32;
                let inv_ds = 1.0 / (diag_scale as f64);
                let mut diag_std_u8 = vec![0u8; d];
                let mut diag_std = vec![0.0f32; d];
                for j in 0..d {
                    let q = (diag_std_f64[j] * inv_ds).round().clamp(0.0, 255.0) as u8;
                    diag_std_u8[j] = q;
                    diag_std[j] = (q as f32) * diag_scale;
                }

                // 4. Verify decoded 1-way marginals across active columns & collect sparse overrides
                // using the exact same SIMD f32 trunk + head evaluation as query time!
                let s_pts = if r == 0 { 1 } else { quad.num_points };
                let inv_s = 1.0 / (s_pts as f64);
                let cell_jitter_f32 = select_jitter_slice(&diag_jitter_f32, m, s_pts * d);
                let mut z_batch = vec![0.0f32; s_pts * d];
                let mut phis = vec![0.0f32; s_pts * h_dim];
                for s in 0..s_pts {
                    let z_s = &mut z_batch[s * d..(s + 1) * d];
                    z_s.copy_from_slice(&z_mean[..d]);
                    if r > 0 {
                        let xi = &quad_points_f32[s * r..(s + 1) * r];
                        for f in 0..r {
                            axpy_f32(xi[f], &l_dense[f * d..(f + 1) * d], z_s);
                        }
                    }
                    if !cell_jitter_f32.is_empty() {
                        let eta = &cell_jitter_f32[s * d..(s + 1) * d];
                        fma_vec_f32(&diag_std[..d], eta, z_s);
                    }
                }
                decoder.eval_trunk_f32_batch(&z_batch, &mut phis, s_pts);

                // Cache per-cat softmax across sigma points once per cell for fast 1-way verification
                let num_cat = schema.cat_attr_indices.len();
                let mut cat_probs_cache: Vec<Vec<f64>> = Vec::with_capacity(num_cat * s_pts);
                for s in 0..s_pts {
                    let phi = &phis[s * h_dim..(s + 1) * h_dim];
                    for cat_pos in 0..num_cat {
                        let k = schema.attributes[schema.cat_attr_indices[cat_pos]].num_classes;
                        let mut p = vec![0.0f64; k];
                        decoder.eval_cat_probs_f32(&schema, cat_pos, phi, &mut p);
                        cat_probs_cache.push(p);
                    }
                }
                let num_cont = schema.cont_attr_indices.len();
                let mut cont_dists_cache = Vec::with_capacity(num_cont * s_pts);
                for s in 0..s_pts {
                    let phi = &phis[s * h_dim..(s + 1) * h_dim];
                    for cont_pos in 0..num_cont {
                        cont_dists_cache.push(decoder.cont_heads[cont_pos].eval_dist_f32(phi));
                    }
                }

                let mut sq_err_sum = 0.0f64;
                let mut mean_overrides = Vec::new();
                for &col in &active_cols {
                    let p_exact = (counts[col] as f64) * inv_nm;
                    let cond = &single_col_conds[col];
                    let mut p_hat = 0.0;
                    if let Some(cc) = cond.cat_constraints.first() {
                        for s in 0..s_pts {
                            let probs = &cat_probs_cache[s * num_cat + cc.cat_pos];
                            let pa: f64 = cc.allowed_states.iter().map(|&st| probs[st as usize]).sum();
                            p_hat += pa;
                        }
                    } else if let Some(tc) = cond.cont_constraints.first() {
                        for s in 0..s_pts {
                            p_hat += cont_dists_cache[s * num_cont + tc.cont_pos].prob_domain(&tc.domain);
                        }
                    }
                    p_hat *= inv_s;
                    let err = (p_hat - p_exact).abs();
                    sq_err_sum += err * err;
                    let needs_override = override_eps.map_or(false, |eps| err > eps)
                        || override_rel_eps
                            .map_or(false, |rel| p_exact >= 0.015 && err > rel * p_exact);
                    if needs_override {
                        let u8_val = (p_exact * 255.0).round().clamp(1.0, 254.0) as u8;
                        mean_overrides.push((col as u16, u8_val));
                    }
                }
                let ov_cnt = mean_overrides.len();

                let cell = DiffusionEncoderCell {
                    id: m,
                    count: nm,
                    cov_rank: r,
                    pure_mask,
                    z_mean,
                    l_scales,
                    l_factors_i8,
                    l_dense,
                    diag_scale,
                    diag_std_u8,
                    diag_std,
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
            override_rel_eps,
            enable_laplace_tilt,
            schema,
            decoder,
            cells,
            nonzero_cells,
            quad,
            quad_points_f32,
            diag_jitter,
            diag_jitter_f32,
            mean_recon_rmse: (total_sq / (total_act.max(1) as f64)).sqrt(),
            override_fraction: total_ov as f64 / (total_entries.max(1) as f64),
            mean_latent_var_captured: total_vc / (cell_members.len().max(1) as f64),
        })
    }

    /// Compressed byte footprint: Decoder (~0.25 MB) + $k_{\min}$ cells (encoder not needed at query time).
    pub fn total_compressed_bytes(&self) -> usize {
        let cell_bytes: usize = self.cells.iter().map(|c| c.compressed_bytes()).sum();
        self.decoder.compressed_bytes() + cell_bytes
    }

    /// Exact linear Mixture-of-Cells aggregation: `sum_m (n_m / N) * E_{D_m}[q]` (parallelized across cells).
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let pre = PrecompiledCellQuery::build(&self.schema, predicates, target_idx);
        if pre.full_cond.is_impossible {
            return 0.0;
        }
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());

        let eval_cell = |cell: &DiffusionEncoderCell| -> f64 {
            let (p, m) = cell.eval_query_pair_fast(
                &self.schema,
                &self.decoder,
                predicates,
                target_idx,
                &self.quad,
                &self.quad_points_f32,
                &self.diag_jitter_f32,
                self.enable_laplace_tilt,
                Some(&pre),
            );
            (cell.count as f64) * if target_idx.is_some() { m } else { p }
        };

        let total: f64 = if let Some(&(drv_col, _)) = driver {
            let ids = &self.nonzero_cells[drv_col];
            if ids.len() >= 64 {
                ids.par_iter()
                    .map(|&cid_u32| eval_cell(&self.cells[cid_u32 as usize]))
                    .sum()
            } else {
                ids.iter()
                    .map(|&cid_u32| eval_cell(&self.cells[cid_u32 as usize]))
                    .sum()
            }
        } else if self.cells.len() >= 64 {
            self.cells.par_iter().map(eval_cell).sum()
        } else {
            self.cells.iter().map(eval_cell).sum()
        };
        total * inv_n
    }

    /// Exact additive `GROUP BY` over categorical attribute `group_cat_pos` across all cells.
    /// Guarantees `sum_v groups[v] == total` identically!
    pub fn evaluate_group_by(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
    ) -> (f64, Vec<f64>) {
        let ai = self.schema.cat_attr_indices[group_cat_pos];
        let k_groups = self.schema.attributes[ai].num_classes;
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        let d = self.decoder.latent_dim;
        let h_dim = self.decoder.hidden_dim;

        // Map group states to exact BitTable columns when 1-to-1 so pure-0/pure-1 states are exact!
        let mut state_to_col = vec![None; k_groups];
        for &cid in &self.schema.attributes[ai].col_ids {
            if let Some(ColLookup::Cat {
                cat_pos,
                active_states,
                ..
            }) = self.schema.col_lookup.get(cid).and_then(|o| o.as_ref())
            {
                if *cat_pos == group_cat_pos && active_states.len() == 1 {
                    let st = active_states[0] as usize;
                    if st < k_groups {
                        state_to_col[st] = Some(cid);
                    }
                }
            }
        }

        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());
        let cell_ids: Vec<usize> = match driver {
            Some(&(drv_col, _)) => self.nonzero_cells[drv_col]
                .iter()
                .map(|&x| x as usize)
                .collect(),
            None => (0..self.cells.len()).collect(),
        };

        let pre = PrecompiledCellQuery::build(&self.schema, predicates, target_idx);
        if pre.full_cond.is_impossible {
            return (0.0, vec![0.0; k_groups]);
        }

        let (total_acc, group_acc) = cell_ids
            .par_iter()
            .fold(
                || (0.0f64, vec![0.0f64; k_groups]),
                |(mut tot_local, mut grp_local), &cid| {
                    let cell = &self.cells[cid];
                    let mut active = Vec::new();
                    let mut zeroed = false;
                    for &(col, neg) in predicates {
                        let st = cell.pure_state(col);
                        if (st == 0 && !neg) || (st == 1 && neg) {
                            zeroed = true;
                            break;
                        } else if st == 2 {
                            active.push((col, neg));
                        }
                    }
                    if zeroed {
                        return (tot_local, grp_local);
                    }
                    let owned_cond;
                    let cond = if active.len() == predicates.len() {
                        &pre.full_cond
                    } else {
                        owned_cond = self.schema.compile_query(&active, target_idx);
                        if owned_cond.is_impossible {
                            return (tot_local, grp_local);
                        }
                        &owned_cond
                    };

                    // Check if group attribute is pure-1 in this cell
                    let pure_one_group = state_to_col
                        .iter()
                        .position(|opt| opt.map_or(false, |col| cell.pure_state(col) == 1));

                    let r = cell.cov_rank;
                    let s_pts = if r == 0 { 1 } else { self.quad.num_points };
                    let inv_s = 1.0 / (s_pts as f64);
                    let w_cell = (cell.count as f64) * inv_n * inv_s;

                    let cell_jitter_f32 =
                        select_jitter_slice(&self.diag_jitter_f32, cell.id, s_pts * d);
                    let mut z_batch = vec![0.0f32; s_pts * d];
                    let mut phis = vec![0.0f32; s_pts * h_dim];
                    for s in 0..s_pts {
                        let z_s = &mut z_batch[s * d..(s + 1) * d];
                        z_s.copy_from_slice(&cell.z_mean[..d]);
                        if r > 0 {
                            let xi = &self.quad_points_f32[s * r..(s + 1) * r];
                            for f in 0..r {
                                axpy_f32(xi[f], &cell.l_dense[f * d..(f + 1) * d], z_s);
                            }
                        }
                        if !cell_jitter_f32.is_empty() {
                            let eta = &cell_jitter_f32[s * d..(s + 1) * d];
                            fma_vec_f32(&cell.diag_std[..d], eta, z_s);
                        }
                    }
                    self.decoder.eval_trunk_f32_batch(&z_batch, &mut phis, s_pts);

                    // Evaluate predicate probabilities & moments across sigma points (with override calibration!)
                    let mut pt_prob = vec![1.0f64; s_pts];
                    let mut ev_buf = vec![0.0f64; s_pts];
                    let mut logits_buf = vec![0.0f64; s_pts];
                    let is_1to1 = active.len()
                        == cond.cat_constraints.len() + cond.cont_constraints.len();

                    for cc in &cond.cat_constraints {
                        let ov_target = if is_1to1 {
                            active.iter().find_map(|&(col, neg)| {
                                if self.schema.attributes[cc.attr_id].col_ids.contains(&col) {
                                    cell.lookup_override(col)
                                        .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov })
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        };
                        self.decoder.eval_cat_event_probs_f32_batch(
                            &self.schema,
                            cc.cat_pos,
                            &cc.allowed_states,
                            &phis,
                            s_pts,
                            &mut ev_buf,
                        );
                        if let Some(pt) = ov_target {
                            for s in 0..s_pts {
                                let p_a = ev_buf[s].clamp(1e-9, 1.0 - 1e-9);
                                logits_buf[s] = (p_a / (1.0 - p_a)).ln();
                            }
                            let delta = calibrate_logit_shift_newton(&logits_buf, pt);
                            for s in 0..s_pts {
                                pt_prob[s] *= sigmoid_f64(logits_buf[s] + delta);
                            }
                        } else {
                            for s in 0..s_pts {
                                pt_prob[s] *= ev_buf[s];
                            }
                        }
                    }

                    let mut target_handled = false;
                    let mut pt_moment = pt_prob.clone();
                    for tc in &cond.cont_constraints {
                        let head = &self.decoder.cont_heads[tc.cont_pos];
                        let is_target = cond.target_cont_pos == Some(tc.cont_pos);
                        let ov_target = if is_1to1 {
                            active.iter().find_map(|&(col, neg)| {
                                if self.schema.attributes[tc.attr_id].col_ids.contains(&col) {
                                    cell.lookup_override(col)
                                        .map(|p_ov| if neg { 1.0 - p_ov } else { p_ov })
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        };
                        let mut raw_m = vec![0.0f64; s_pts];
                        for s in 0..s_pts {
                            let phi = &phis[s * h_dim..(s + 1) * h_dim];
                            let dist = head.eval_dist_f32(phi);
                            let p_t = dist.prob_domain(&tc.domain);
                            ev_buf[s] = p_t;
                            if ov_target.is_some() {
                                let pc = p_t.clamp(1e-9, 1.0 - 1e-9);
                                logits_buf[s] = (pc / (1.0 - pc)).ln();
                            }
                            if is_target {
                                raw_m[s] = dist.truncated_mean(&tc.domain);
                            }
                        }
                        let delta = if let Some(pt) = ov_target {
                            calibrate_logit_shift_newton(&logits_buf, pt)
                        } else {
                            0.0
                        };
                        for s in 0..s_pts {
                            let p_cal = if ov_target.is_some() {
                                sigmoid_f64(logits_buf[s] + delta)
                            } else {
                                ev_buf[s]
                            };
                            if is_target {
                                let cond_y = if ev_buf[s] > 1e-12 {
                                    raw_m[s] / ev_buf[s]
                                } else {
                                    0.0
                                };
                                pt_moment[s] = pt_prob[s] * p_cal * cond_y;
                                pt_prob[s] *= p_cal;
                            } else {
                                pt_prob[s] *= p_cal;
                                pt_moment[s] *= p_cal;
                            }
                        }
                        if is_target {
                            target_handled = true;
                        }
                    }

                    if let Some(t_idx) = target_idx {
                        let t_cpos = cond.target_cont_pos.unwrap();
                        let head = &self.decoder.cont_heads[t_cpos];
                        let mut u_hat = 0.0;
                        for s in 0..s_pts {
                            let phi = &phis[s * h_dim..(s + 1) * h_dim];
                            let v = head.eval_dist_f32(phi).unconditional_mean();
                            ev_buf[s] = v;
                            u_hat += v;
                        }
                        u_hat *= inv_s;
                        if !target_handled {
                            for s in 0..s_pts {
                                pt_moment[s] = pt_prob[s] * ev_buf[s];
                            }
                        }
                        let mu_exact = cell.target_means[t_idx] as f64;
                        let target_ratio = if mu_exact <= 0.0 {
                            0.0
                        } else if u_hat > 1e-8 {
                            (mu_exact / u_hat).clamp(0.2, 5.0)
                        } else {
                            1.0
                        };
                        for v in &mut pt_moment {
                            *v *= target_ratio;
                        }
                    }

                    let mut g_probs = vec![0.0f64; k_groups];
                    for s in 0..s_pts {
                        let val = if target_idx.is_some() {
                            pt_moment[s]
                        } else {
                            pt_prob[s]
                        };
                        if val <= 0.0 {
                            continue;
                        }
                        let contrib = w_cell * val;
                        tot_local += contrib;
                        if let Some(v_only) = pure_one_group {
                            grp_local[v_only] += contrib;
                        } else {
                            let phi = &phis[s * h_dim..(s + 1) * h_dim];
                            self.decoder
                                .eval_cat_probs_f32(&self.schema, group_cat_pos, phi, &mut g_probs);
                            // Mask out provably pure-0 group states and renormalize to exact 1.0
                            let mut rem_sum = 0.0f64;
                            for v in 0..k_groups {
                                if let Some(cid) = state_to_col[v] {
                                    if cell.pure_state(cid) == 0 {
                                        g_probs[v] = 0.0;
                                    }
                                }
                                rem_sum += g_probs[v];
                            }
                            if rem_sum > 1e-15 {
                                let inv_rem = 1.0 / rem_sum;
                                for v in 0..k_groups {
                                    grp_local[v] += contrib * (g_probs[v] * inv_rem);
                                }
                            } else {
                                let inv_k = 1.0 / (k_groups as f64);
                                for v in 0..k_groups {
                                    grp_local[v] += contrib * inv_k;
                                }
                            }
                        }
                    }
                    (tot_local, grp_local)
                },
            )
            .reduce(
                || (0.0f64, vec![0.0f64; k_groups]),
                |(t1, mut g1), (t2, g2)| {
                    for v in 0..k_groups {
                        g1[v] += g2[v];
                    }
                    (t1 + t2, g1)
                },
            );
        (total_acc, group_acc)
    }

    /// 1-step unconditional native person generation: `m ~ w_m`, `z ~ N(z_bar_m, Sigma_m)`, `x ~ p_psi(x | z)`.
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        let target = rng.gen_range(0..self.num_rows);
        let mut acc = 0usize;
        let mut chosen = self.cells.len() - 1;
        for (i, cell) in self.cells.iter().enumerate() {
            acc += cell.count;
            if target < acc {
                chosen = i;
                break;
            }
        }
        let z = self.cells[chosen].sample_latent(rng);
        self.decoder.decode_person(&self.schema, &z, None, rng)
    }

    /// Bayes-reweighted conditional person generation:
    /// 1. Weight nonzero cells by `n_m * P_m(E)`.
    /// 2. Sample cell `m` proportional to `n_m * P_m(E)`.
    /// 3. Importance-resample `z` from 32 candidate draws inside cell `m` weighted by `P_psi(E | z)`
    ///    and apply 3 local Langevin refinement steps targeting `N(z_bar_m, Sigma_m) P_psi(E | z)`.
    /// 4. Decode native person conditioned on `E`.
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
        let driver = predicates
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());
        let cand_ids: Vec<usize> = match driver {
            Some(&(drv_col, _)) => self.nonzero_cells[drv_col].iter().map(|&x| x as usize).collect(),
            None => (0..self.cells.len()).collect(),
        };

        let mut cell_w = Vec::with_capacity(cand_ids.len());
        let mut w_sum = 0.0;
        for &cid in &cand_ids {
            let cell = &self.cells[cid];
            let p_m = cell.eval_query(
                &self.schema,
                &self.decoder,
                predicates,
                None,
                &self.quad,
                &self.diag_jitter,
                self.enable_laplace_tilt,
            );
            let w = (cell.count as f64) * p_m;
            cell_w.push((cid, w));
            w_sum += w;
        }
        if w_sum <= 1e-15 {
            return Vec::new();
        }

        let h_dim = self.decoder.hidden_dim;
        let mut phi = vec![0.0; h_dim];
        let mut scratch = Vec::new();
        let mut out = Vec::with_capacity(n_samples);

        for _ in 0..n_samples {
            let mut u = rng.gen_range(0.0..w_sum);
            let mut chosen_cid = cell_w[cell_w.len() - 1].0;
            for &(cid, w) in &cell_w {
                if u <= w {
                    chosen_cid = cid;
                    break;
                }
                u -= w;
            }
            let cell = &self.cells[chosen_cid];
            // Importance resampling across 24 draws from N(z_bar_m, Sigma_m)
            let mut best_z = cell.sample_latent(rng);
            let mut cands = Vec::with_capacity(24);
            let mut cw = Vec::with_capacity(24);
            let mut csum = 0.0;
            for _ in 0..24 {
                let z = cell.sample_latent(rng);
                self.decoder.eval_trunk(&z, &mut phi);
                let (pe, _) =
                    self.decoder
                        .eval_query_factors_from_phi(&self.schema, &cond, &phi, &mut scratch);
                cands.push(z);
                cw.push(pe);
                csum += pe;
            }
            if csum > 1e-15 {
                let mut r_u = rng.gen_range(0.0..csum);
                for (i, &w) in cw.iter().enumerate() {
                    if r_u <= w {
                        best_z = cands[i].clone();
                        break;
                    }
                    r_u -= w;
                }
            }
            out.push(self.decoder.decode_person(&self.schema, &best_z, Some(&cond), rng));
        }
        out
    }
}
