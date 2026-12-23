use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dae_model::{
    FastNullEncoderF32, LoadedDaeModel, NullFilmScheduleF32, PrecomputedTokenCache, dot_f32,
};
use crate::gp_cell::norm_inv;
use crate::native_schema::{CompiledQueryCondition, NativePerson, box_muller};

/// Configuration for Tier 5A Global Latent Diffusion aggregation & sampling.
#[derive(Debug, Clone)]
pub struct GlobalAggConfig {
    /// Size of pre-sampled unconditional aggregate-prior bank (computed at load time, 0 disk bytes).
    pub prior_bank_size: usize,
    /// Number of active particles in Predicate-SMC when ESS drops below threshold.
    pub smc_particles: usize,
    /// Rejuvenation steps per SMC stage (FB-DMH steps).
    pub smc_rejuv_steps: usize,
    /// Step size parameter (used by exact MALA helper / backwards compatibility).
    pub smc_rejuv_dt: f64,
    /// Whether to apply global 1-way marginal & target conservation calibration (5.4 KB, 0 cells).
    pub use_global_1way_anchor: bool,
    /// Number of antithetic particles for exact PF-ODE Importance Sampling.
    pub pf_is_samples: usize,
    /// Number of Heun steps for PF-ODE integration.
    pub pf_ode_steps: usize,
    pub seed: u64,
}

impl Default for GlobalAggConfig {
    fn default() -> Self {
        Self {
            prior_bank_size: 16_384,
            smc_particles: 64,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 16,
            pf_ode_steps: 8,
            seed: 202612,
        }
    }
}

/// Diagnostic result returned by Tier 5A estimators (`COUNT` / `SUM` normalized by `N`).
#[derive(Debug, Clone)]
pub struct GlobalQueryResult {
    pub estimate: f64,
    pub event_prob: f64,
    pub ess: f64,
    pub rel_std_err: f64,
}

/// Pre-resolved per-query calibration factors (computed once per query).
#[derive(Debug, Clone)]
struct PreparedQueryCal {
    /// Binary logit shift `exp(delta)` per categorical/refined_interval constraint
    /// (`1.0` for `categorical` attributes whose calibration lives in `cat_class_logit_cal`).
    cat_exp_deltas: Vec<f64>,
    /// Binary logit shift `exp(delta)` per continuous target constraint.
    cont_exp_deltas: Vec<f64>,
    /// Multiplicative target conservation scale (`global_target_cal[t]`, or `1.0`).
    target_scale: f64,
    /// Whether softmax bias calibration `cat_class_logit_cal` is enabled.
    use_cat_cal: bool,
}

#[derive(Clone, Copy)]
enum SmcStage {
    Cat(usize),
    Cont(usize),
}

/// Tier 5A-v2: Zero-Cell Global Latent Diffusion Representation with:
/// 1. Quasi-random antithetic prior bank (`prior_bank_size` default 16,384, 0 disk bytes).
/// 2. Optional 5.4 KB global 1-way marginal + target conservation calibration (0 cells).
/// 3. ESS-gated direct prior-bank Rao-Blackwellized integration (zero drift when `ESS >= threshold`).
/// 4. Adaptive-prefix + tempered Forward-Backward Diffusion Metropolis-Hastings (FB-DMH)
///    SMC rejuvenation for rare events (`ESS < threshold`), plus an exact PF-ODE MALA helper.
/// 5. Exact PF-ODE Importance Sampling with batched JVP divergence.
#[derive(Debug, Clone)]
pub struct GlobalDiffusionLatent {
    pub model: LoadedDaeModel,
    pub cfg: GlobalAggConfig,
    pub null_cache: PrecomputedTokenCache,
    /// Pre-sampled unconditional latent bank `z^(s) ~ q_theta(z | NULL)` (`prior_bank_size x D_Z`).
    pub prior_bank_z: Vec<Vec<f64>>,
    /// Pre-evaluated decoder trunk features `phi(z^(s))` for fast Rao-Blackwellized integration.
    pub prior_bank_phi: Vec<Vec<f64>>,
    /// Per-column binary logit calibration shifts `delta_c` (length `num_cols`, clamped to `[-2.5, 2.5]`).
    pub global_col_logit_cal: Vec<f64>,
    /// Per-class softmax bias calibration shifts for `categorical` attributes (length `total_cat_classes`).
    pub cat_class_logit_cal: Vec<f64>,
    /// Per-target multiplicative conservation scales `global_target_means[t] / mean_hat_t` (clamped `[0.5, 2.0]`).
    pub global_target_cal: Vec<f64>,
    /// Direct prior-bank ESS threshold; queries with `ESS < ess_rejuv_threshold` invoke FB-DMH SMC.
    pub ess_rejuv_threshold: f64,
    /// Forward VP-SDE noising horizon `s_0` for FB-DMH rejuvenation (default `0.12`).
    pub fb_dmh_s0: f64,
    /// Number of Heun reverse PF-ODE steps per FB-DMH proposal (default `4`).
    pub fb_dmh_ode_steps: usize,
    /// Contiguous f32 cache of `prior_bank_phi` (`n_bank * h_dim`) for SIMD direct integration.
    prior_bank_phi_f32: Vec<f32>,
    /// Contiguous f32 cache of `decoder.cat_w` (`total_cat_classes * h_dim`).
    cat_w_f32: Vec<f32>,
    /// Contiguous f32 cache of raw `decoder.cat_b`.
    cat_b_raw_f32: Vec<f32>,
    /// Contiguous f32 cache of calibrated `decoder.cat_b + cat_class_logit_cal`.
    cat_b_cal_f32: Vec<f32>,
    /// NEON `f32` accelerated `[NULL]` diffusion encoder + precomputed prior PF-ODE schedule.
    fast_null_enc: FastNullEncoderF32,
    prior_null_sched: NullFilmScheduleF32,
}

impl GlobalDiffusionLatent {
    pub fn new(model: LoadedDaeModel, cfg: GlobalAggConfig) -> Self {
        let null_cache = model.encoder.precompute_null_tokens();
        let fast_null_enc = model.encoder.build_fast_null_f32(&null_cache);
        let dz = model.config.latent_dim;
        let h_dim = model.decoder.hidden_dim;
        let n_bank = cfg.prior_bank_size.max(64);

        // Stratified antithetic Latin Hypercube base noise z0 ~ N(0, I) pushed through
        // NEON f32 4-particle batched unconditional Heun PF-ODE in parallel via rayon.
        let base_z0 = generate_antithetic_lhs_z0(n_bank, dz, 1.0, cfg.seed);
        let ode_steps = cfg.pf_ode_steps;
        let prior_null_sched = NullFilmScheduleF32::new(&model.encoder, &null_cache, 1.0, ode_steps);
        let prior_bank_z = fast_null_enc.heun_pf_ode_batch4(&base_z0, &prior_null_sched);
        let prior_bank_phi: Vec<Vec<f64>> = prior_bank_z
            .par_iter()
            .map(|z| {
                let mut phi = vec![0.0; h_dim];
                model.decoder.eval_trunk(z, &mut phi);
                phi
            })
            .collect();

        let mut prior_bank_phi_f32 = Vec::with_capacity(prior_bank_phi.len() * h_dim);
        for phi in &prior_bank_phi {
            for &v in phi {
                prior_bank_phi_f32.push(v as f32);
            }
        }
        let cat_w_f32: Vec<f32> = model.decoder.cat_w.iter().map(|&v| v as f32).collect();
        let cat_b_raw_f32: Vec<f32> = model.decoder.cat_b.iter().map(|&v| v as f32).collect();

        let (global_col_logit_cal, cat_class_logit_cal, global_target_cal) =
            compute_global_calibrations(&model, &prior_bank_phi, &prior_bank_phi_f32, &cat_w_f32, &cat_b_raw_f32);

        let cat_b_cal_f32: Vec<f32> = model
            .decoder
            .cat_b
            .iter()
            .zip(cat_class_logit_cal.iter())
            .map(|(&b, &d)| (b + d) as f32)
            .collect();

        Self {
            model,
            cfg,
            null_cache,
            prior_bank_z,
            prior_bank_phi,
            global_col_logit_cal,
            cat_class_logit_cal,
            global_target_cal,
            ess_rejuv_threshold: 32.0,
            fb_dmh_s0: 0.12,
            fb_dmh_ode_steps: 4,
            prior_bank_phi_f32,
            cat_w_f32,
            cat_b_raw_f32,
            cat_b_cal_f32,
            fast_null_enc,
            prior_null_sched,
        }
    }

    /// Override the ESS threshold below which queries switch from direct prior-bank integration to FB-DMH SMC.
    pub fn with_ess_rejuv_threshold(mut self, thresh: f64) -> Self {
        self.ess_rejuv_threshold = thresh.max(1.0);
        self
    }

    /// Override FB-DMH forward-noise horizon `s_0` and Heun reverse ODE step count.
    pub fn with_fb_dmh_params(mut self, s0: f64, ode_steps: usize) -> Self {
        self.fb_dmh_s0 = s0.clamp(self.model.config.s_eps + 1e-4, 1.0);
        self.fb_dmh_ode_steps = ode_steps.max(1);
        self
    }

    /// Cheaply clone this representation with `use_global_1way_anchor` toggled, reusing the exact prior bank.
    pub fn clone_with_anchor(&self, use_global_1way_anchor: bool) -> Self {
        let mut copy = self.clone();
        copy.cfg.use_global_1way_anchor = use_global_1way_anchor;
        copy
    }

    /// Total compressed model size in bytes (Decoder + Diffusion Encoder + optional 1-way anchors).
    /// Excludes runtime-generated `prior_bank`.
    pub fn total_compressed_bytes(&self) -> usize {
        let anchor_bytes = if self.cfg.use_global_1way_anchor {
            (self.model.global_col_means.len() + self.model.global_target_means.len()) * 4
        } else {
            0
        };
        self.model.decoder.compressed_bytes() + self.model.encoder.compressed_bytes() + anchor_bytes
    }

    /// Unconditionally sample a full person/household in native encodings via PF-ODE from `q_theta(z | NULL)`.
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        let dz = self.model.config.latent_dim;
        let mut z0 = vec![0.0; dz];
        for v in &mut z0 {
            *v = box_muller(rng);
        }
        let z = self
            .fast_null_enc
            .heun_pf_ode_single(&z0, &self.prior_null_sched);
        self.model
            .decoder
            .decode_person(&self.model.schema, &z, None, rng)
    }

    /// Conditionally generate `n_samples` full native people satisfying `predicates`,
    /// targeting `p(z | E) proportional to p_omega(z) P_psi(E | z)` without Langevin manifold drift.
    pub fn sample_conditional(
        &self,
        predicates: &[(usize, bool)],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<NativePerson> {
        let cond = self.model.schema.compile_query(predicates, None);
        if cond.is_impossible || n_samples == 0 {
            return Vec::new();
        }
        let seed: u64 = rng.gen_range(0..u64::MAX);
        if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
            let mut local_rng = ChaCha8Rng::seed_from_u64(seed);
            let n_bank = self.prior_bank_z.len();
            return (0..n_samples)
                .map(|_| {
                    let idx = local_rng.gen_range(0..n_bank);
                    self.model
                        .decoder
                        .decode_person(&self.model.schema, &self.prior_bank_z[idx], None, rng)
                })
                .collect();
        }

        let cal = self.prepare_query_cal(&cond);
        let (weights, _, sum_p, sum_p2, _, _) = self.eval_prior_bank_weights(&cond, &cal);
        let ess = if sum_p2 > 1e-30 {
            (sum_p * sum_p) / sum_p2
        } else {
            0.0
        };

        let mut particles = if ess >= self.ess_rejuv_threshold && sum_p > 1e-30 {
            let mut r_rng = ChaCha8Rng::seed_from_u64(seed);
            let mut resampled =
                systematic_resample(&self.prior_bank_z, &weights, sum_p, n_samples, &mut r_rng);
            // Apply 2 manifold-preserving FB-DMH steps for sample diversity without cap-clipping drift.
            let div_steps = self.cfg.smc_rejuv_steps.min(2);
            if div_steps > 0 {
                self.rejuvenate_fb_dmh(&mut resampled, &cond, &cal, None, 0.0, div_steps, &mut r_rng);
            }
            resampled
        } else {
            let (_, smc_p) = self.run_smc_particles_impl(&cond, n_samples.max(32), seed, true);
            smc_p
        };

        if particles.is_empty() {
            // Fallback to prior bank draw if query had vanishing support
            particles.push(self.prior_bank_z[0].clone());
        }

        (0..n_samples)
            .map(|i| {
                let z = &particles[i % particles.len()];
                self.model
                    .decoder
                    .decode_person(&self.model.schema, z, Some(&cond), rng)
            })
            .collect()
    }

    /// Direct Rao-Blackwellized evaluation across the full `prior_bank_phi` (no SMC fallback).
    pub fn evaluate_prior_bank_direct(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
    ) -> GlobalQueryResult {
        let cond = self.model.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return GlobalQueryResult {
                estimate: 0.0,
                event_prob: 0.0,
                ess: 0.0,
                rel_std_err: 0.0,
            };
        }
        let cal = self.prepare_query_cal(&cond);
        self.eval_prior_bank_summary(&cond, &cal)
    }

    /// Exact Aggregation Method 1: PF-ODE Importance Sampling with exact batched JVP divergence.
    ///
    /// Samples `z^(s) ~ q_theta(z | E)` via Heun PF-ODE, computes exact `log q_theta(z^(s) | E)` and
    /// `log p_omega(z^(s))` (zero Hutchinson bias), and forms unbiased evidence weights:
    /// `w_s = exp(log p_omega(z^(s)) - log q_theta(z^(s) | E)) * P_psi(E | z^(s))`.
    pub fn evaluate_query_pf_ode_is(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        seed: u64,
    ) -> GlobalQueryResult {
        let cond = self.model.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return GlobalQueryResult {
                estimate: 0.0,
                event_prob: 0.0,
                ess: 0.0,
                rel_std_err: 0.0,
            };
        }
        let cal = self.prepare_query_cal(&cond);
        if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
            return self.eval_unconditional_result(&cond, &cal);
        }

        let q_cache = self.model.encoder.precompute_query_tokens(
            &self.model.schema,
            &cond,
            &self.model.cat_class_priors,
        );
        let dz = self.model.config.latent_dim;
        let h_dim = self.model.decoder.hidden_dim;
        let s_cnt = self.cfg.pf_is_samples.max(4);

        // Mild defensive tail-widening tau = 1.05 tuned for D_Z ~ 40 prevents shell collapse while
        // preserving exact closed-form Gaussian base density.
        let tau = 1.05f64;
        let inv_tau2 = 1.0 / (tau * tau);
        let log_tau_correction = -(dz as f64) * tau.ln();
        let z0_list = generate_antithetic_lhs_z0(s_cnt, dz, tau, seed);

        let steps = self.cfg.pf_ode_steps.max(16);
        let samples: Vec<(f64, f64)> = z0_list
            .par_iter()
            .map(|z0| {
                // heun_pf_ode returns log N(z0; 0, I) + delta_logp; adjust base density to N(0, tau^2 I)
                let (z, log_q_unit) = self.model.encoder.heun_pf_ode(z0, &q_cache, true, steps, true);
                let z0_sq: f64 = z0.iter().map(|&v| v * v).sum();
                let log_q = log_q_unit + 0.5 * z0_sq * (1.0 - inv_tau2) + log_tau_correction;
                let (_, log_p) = self
                    .model
                    .encoder
                    .heun_pf_ode(&z, &self.null_cache, false, steps, true);
                let mut phi = vec![0.0; h_dim];
                self.model.decoder.eval_trunk(&z, &mut phi);
                let mut probs = Vec::new();
                let (p_e, m_e) = self.eval_query_factors_cal(&cond, &cal, &phi, &mut probs);
                let log_ratio = (log_p - log_q).clamp(-40.0, 40.0);
                let ratio = log_ratio.exp();
                let w = ratio * p_e;
                let mw = ratio * m_e;
                (w, mw)
            })
            .collect();

        let n_f = samples.len() as f64;
        let sum_w: f64 = samples.iter().map(|&(w, _)| w).sum();
        let sum_w2: f64 = samples.iter().map(|&(w, _)| w * w).sum();
        let sum_mw: f64 = samples.iter().map(|&(_, mw)| mw).sum();
        let sum_mw2: f64 = samples.iter().map(|&(_, mw)| mw * mw).sum();

        let ev_prob = (sum_w / n_f).clamp(0.0, 1.0);
        let ess = if sum_w2 > 1e-30 {
            (sum_w * sum_w) / sum_w2
        } else {
            0.0
        };
        let est = if target_idx.is_some() {
            (sum_mw / n_f).max(0.0)
        } else {
            ev_prob
        };
        let rel_se = if target_idx.is_some() {
            let var_m = ((sum_mw2 / n_f) - est * est).max(0.0);
            if est > 1e-12 {
                (var_m / n_f).sqrt() / est
            } else {
                0.0
            }
        } else {
            let var_w = ((sum_w2 / n_f) - ev_prob * ev_prob).max(0.0);
            if ev_prob > 1e-12 {
                (var_w / n_f).sqrt() / ev_prob
            } else {
                0.0
            }
        };

        GlobalQueryResult {
            estimate: est,
            event_prob: ev_prob,
            ess,
            rel_std_err: rel_se,
        }
    }

    /// Exact Aggregation Method 2: ESS-Gated Direct Prior-Bank + Tempered FB-DMH Predicate-SMC.
    ///
    /// First evaluates `P_psi(E | z^(s))` across the full `prior_bank_phi` in parallel.
    /// Whenever `ESS(E) >= ess_rejuv_threshold`, returns the exact Rao-Blackwellized average directly
    /// with zero resampling noise and zero manifold drift.
    /// For rare queries with `ESS(E) < ess_rejuv_threshold`, absorbs the longest high-ESS prefix into
    /// the prior bank and transitions the rare tail stages via adaptive likelihood tempering with
    /// manifold-preserving Forward-Backward Diffusion Metropolis-Hastings (FB-DMH) rejuvenation.
    pub fn evaluate_query_smc(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        seed: u64,
    ) -> GlobalQueryResult {
        let cond = self.model.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return GlobalQueryResult {
                estimate: 0.0,
                event_prob: 0.0,
                ess: 0.0,
                rel_std_err: 0.0,
            };
        }
        let cal = self.prepare_query_cal(&cond);
        if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
            return self.eval_unconditional_result(&cond, &cal);
        }

        // Fast exact Rao-Blackwellized direct pass over the full quasi-random prior bank.
        let direct = self.eval_prior_bank_summary(&cond, &cal);
        if direct.ess >= self.ess_rejuv_threshold {
            return direct;
        }

        // Rare-event path: adaptive prefix absorption + tempered FB-DMH SMC.
        let need_particles = cond.target_cont_pos.is_some();
        let (ev_prob, particles) =
            self.run_smc_particles_impl(&cond, self.cfg.smc_particles, seed, need_particles);
        if ev_prob <= 0.0 {
            return GlobalQueryResult {
                estimate: 0.0,
                event_prob: 0.0,
                ess: 0.0,
                rel_std_err: 0.0,
            };
        }

        let est = if let Some(t_cpos) = cond.target_cont_pos {
            if particles.is_empty() {
                return GlobalQueryResult {
                    estimate: 0.0,
                    event_prob: 0.0,
                    ess: 0.0,
                    rel_std_err: 0.0,
                };
            }
            let h_dim = self.model.decoder.hidden_dim;
            let dom_opt = cond
                .cont_constraints
                .iter()
                .find(|tc| tc.cont_pos == t_cpos)
                .map(|tc| &tc.domain);
            let sum_cond_y: f64 = particles
                .par_iter()
                .map(|z| {
                    let mut phi = vec![0.0; h_dim];
                    self.model.decoder.eval_trunk(z, &mut phi);
                    let dist = self.model.decoder.cont_heads[t_cpos].eval_dist(&phi);
                    let ey = match dom_opt {
                        Some(dom) => {
                            let p = dist.prob_domain(dom);
                            if p > 1e-12 {
                                dist.truncated_mean(dom) / p
                            } else {
                                dist.unconditional_mean()
                            }
                        }
                        None => dist.unconditional_mean(),
                    };
                    cal.target_scale * ey
                })
                .sum();
            ev_prob * (sum_cond_y / (particles.len() as f64))
        } else {
            ev_prob
        };

        GlobalQueryResult {
            estimate: est,
            event_prob: ev_prob,
            ess: if need_particles {
                particles.len() as f64
            } else {
                self.cfg.smc_particles as f64
            },
            rel_std_err: 0.0,
        }
    }

    /// Convenience `evaluate_query` matching Tier 1-4 signature (uses ESS-gated Direct + FB-DMH SMC).
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let mut h = self.cfg.seed;
        for &(c, n) in predicates {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(((c as u64) << 1) | u64::from(n));
        }
        if let Some(t) = target_idx {
            h ^= (t as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
        }
        self.evaluate_query_smc(predicates, target_idx, h).estimate
    }

    /// Exact additive `GROUP BY` over a categorical attribute `group_cat_pos`.
    /// Uses direct parallel prior-bank Rao-Blackwellized accumulation whenever `ESS(E) >= threshold`
    /// and tempered FB-DMH SMC for rare queries, guaranteeing `sum_v result[v] == total_estimate`
    /// to machine precision (`< 1e-15`).
    pub fn evaluate_group_by_smc(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
        seed: u64,
    ) -> (f64, Vec<f64>) {
        let ai = self.model.schema.cat_attr_indices[group_cat_pos];
        let k_groups = self.model.schema.attributes[ai].num_classes;
        let cond = self.model.schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return (0.0, vec![0.0; k_groups]);
        }
        let cal = self.prepare_query_cal(&cond);
        let group_allowed: Option<&[u16]> = cond
            .cat_constraints
            .iter()
            .find(|cc| cc.cat_pos == group_cat_pos)
            .map(|cc| cc.allowed_states.as_slice());

        // Check direct prior-bank ESS first
        let (p_weights, m_weights, sum_p, sum_p2, _, _) =
            if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
                let n_bank = self.prior_bank_phi.len();
                if let Some(t_cpos) = cond.target_cont_pos {
                    let mw: Vec<f64> = self
                        .prior_bank_phi
                        .par_iter()
                        .map(|phi| {
                            cal.target_scale
                                * self.model.decoder.cont_heads[t_cpos]
                                    .eval_dist(phi)
                                    .unconditional_mean()
                        })
                        .collect();
                    let sm: f64 = mw.iter().sum();
                    (vec![1.0; n_bank], mw, n_bank as f64, n_bank as f64, sm, 0.0)
                } else {
                    (
                        vec![1.0; n_bank],
                        vec![1.0; n_bank],
                        n_bank as f64,
                        n_bank as f64,
                        n_bank as f64,
                        n_bank as f64,
                    )
                }
            } else {
                self.eval_prior_bank_weights(&cond, &cal)
            };

        let ess = if sum_p2 > 1e-30 {
            (sum_p * sum_p) / sum_p2
        } else {
            0.0
        };

        if ess >= self.ess_rejuv_threshold && sum_p > 1e-30 {
            let h_dim = self.model.decoder.hidden_dim;
            let inv_n = 1.0 / (self.prior_bank_phi.len() as f64);
            let use_m = target_idx.is_some();
            let weights_ref = if use_m { &m_weights } else { &p_weights };

            let (total_acc, group_acc) = self
                .prior_bank_phi_f32
                .par_chunks(256 * h_dim)
                .zip(weights_ref.par_chunks(256))
                .map(|(phi_chunk, w_chunk)| {
                    let mut local_tot = 0.0f64;
                    let mut local_grp = vec![0.0f64; k_groups];
                    let mut probs = Vec::with_capacity(k_groups);
                    for (local_i, &raw_w) in w_chunk.iter().enumerate() {
                        let w = raw_w * inv_n;
                        if w <= 0.0 {
                            continue;
                        }
                        let phi_f32 = &phi_chunk[local_i * h_dim..(local_i + 1) * h_dim];
                        self.eval_cat_probs_cal_f32(group_cat_pos, phi_f32, cal.use_cat_cal, &mut probs);
                        local_tot += w;
                        if let Some(allowed) = group_allowed {
                            let sub_sum: f64 = allowed.iter().map(|&s| probs[s as usize]).sum();
                            if sub_sum > 1e-15 {
                                let inv_sub = 1.0 / sub_sum;
                                for &s in allowed {
                                    local_grp[s as usize] += w * probs[s as usize] * inv_sub;
                                }
                            } else {
                                let uni = w / (allowed.len().max(1) as f64);
                                for &s in allowed {
                                    local_grp[s as usize] += uni;
                                }
                            }
                        } else {
                            for v in 0..k_groups {
                                local_grp[v] += w * probs[v];
                            }
                        }
                    }
                    (local_tot, local_grp)
                })
                .reduce(
                    || (0.0f64, vec![0.0f64; k_groups]),
                    |(t1, mut g1), (t2, g2)| {
                        for v in 0..k_groups {
                            g1[v] += g2[v];
                        }
                        (t1 + t2, g1)
                    },
                );
            return (total_acc, group_acc);
        }

        // Rare-event path via tempered FB-DMH SMC
        let (ev_prob, particles) =
            self.run_smc_particles_impl(&cond, self.cfg.smc_particles, seed, true);
        if ev_prob <= 0.0 || particles.is_empty() {
            return (0.0, vec![0.0; k_groups]);
        }

        let h_dim = self.model.decoder.hidden_dim;
        let inv_s = 1.0 / (particles.len() as f64);
        let dom_opt = cond.target_cont_pos.and_then(|t_cpos| {
            cond.cont_constraints
                .iter()
                .find(|tc| tc.cont_pos == t_cpos)
                .map(|tc| &tc.domain)
        });

        let (total_acc, group_acc) = particles
            .par_iter()
            .map(|z| {
                let mut phi = vec![0.0; h_dim];
                let mut probs = Vec::with_capacity(k_groups);
                self.model.decoder.eval_trunk(z, &mut phi);
                self.eval_cat_probs_cal(group_cat_pos, &phi, cal.use_cat_cal, &mut probs);
                let y_mult = match cond.target_cont_pos {
                    Some(t_cpos) => {
                        let dist = self.model.decoder.cont_heads[t_cpos].eval_dist(&phi);
                        let ey = match dom_opt {
                            Some(dom) => {
                                let p = dist.prob_domain(dom);
                                if p > 1e-12 {
                                    dist.truncated_mean(dom) / p
                                } else {
                                    dist.unconditional_mean()
                                }
                            }
                            None => dist.unconditional_mean(),
                        };
                        cal.target_scale * ey
                    }
                    None => 1.0,
                };
                let w = ev_prob * inv_s * y_mult;
                let mut g = vec![0.0f64; k_groups];
                if let Some(allowed) = group_allowed {
                    let sub_sum: f64 = allowed.iter().map(|&s| probs[s as usize]).sum();
                    if sub_sum > 1e-15 {
                        let inv_sub = 1.0 / sub_sum;
                        for &s in allowed {
                            g[s as usize] = w * probs[s as usize] * inv_sub;
                        }
                    } else {
                        let uni = w / (allowed.len().max(1) as f64);
                        for &s in allowed {
                            g[s as usize] = uni;
                        }
                    }
                } else {
                    for v in 0..k_groups {
                        g[v] = w * probs[v];
                    }
                }
                (w, g)
            })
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

    /// Forward-Backward Diffusion Metropolis-Hastings (FB-DMH) step targeting
    /// `pi(z) proportional to p_omega(z) * P_psi(E | z)^temp`.
    ///
    /// Uses ONLY `encoder.alpha_bar(s_0)`, `encoder.beta(s)`, and `encoder.eval(z, s, &null_cache)`:
    /// 1. Forward VP-SDE noise: `z_noisy = sqrt(alpha_bar(s_0)) * z + sqrt(1 - alpha_bar(s_0)) * eps`.
    /// 2. Reverse Heun PF-ODE denoising `z_noisy -> z_prop` from `s = s_0` down to `s = s_eps` under `NULL`.
    /// 3. Metropolis-Hastings acceptance `alpha = min(1, (P_psi(E | z_prop) / P_psi(E | z))^temp)`.
    ///
    /// Returns `(accepted, new_log_lik_scaled)`.
    pub fn fb_dmh_step(
        &self,
        z: &mut Vec<f64>,
        cond: &CompiledQueryCondition,
        s_0: f64,
        ode_steps: usize,
        temp: f64,
        rng: &mut impl Rng,
    ) -> (bool, f64) {
        let cal = self.prepare_query_cal(cond);
        let mut phi = vec![0.0; self.model.decoder.hidden_dim];
        let mut probs = Vec::new();
        let cur_lp = temp * self.eval_log_prob_z(cond, &cal, z, &mut phi, &mut probs);
        self.fb_dmh_step_with_cal(z, cond, &cal, None, 0.0, s_0, ode_steps, temp, cur_lp, &mut phi, &mut probs, rng)
    }

    /// Exact Metropolis-Adjusted Langevin Algorithm (MALA) transition preserving
    /// `pi(z) proportional to p_omega(z) * P_psi(E | z)`, using exact batched-JVP PF-ODE
    /// log-density `heun_pf_ode(..., false, ode_steps, true)` for `log p_omega(z)`.
    ///
    /// Returns `(accepted, new_log_target)`.
    pub fn mala_step_exact_pf_ode(
        &self,
        z: &mut Vec<f64>,
        cond: &CompiledQueryCondition,
        dt: f64,
        ode_steps: usize,
        rng: &mut impl Rng,
    ) -> (bool, f64) {
        let dz = self.model.config.latent_dim;
        let steps = ode_steps.max(8);
        let sqrt_2dt = (2.0 * dt).sqrt();

        let eval_state = |pt: &[f64]| -> (f64, Vec<f64>) {
            let (_, log_p_prior) =
                self.model
                    .encoder
                    .heun_pf_ode(pt, &self.null_cache, false, steps, true);
            let prior_g = self.model.encoder.prior_score(pt, &self.null_cache);
            let (log_lik, lik_g) = if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
                (0.0, vec![0.0; dz])
            } else {
                self.model
                    .decoder
                    .log_likelihood_and_grad_z(&self.model.schema, cond, pt)
            };
            let mut drift = vec![0.0; dz];
            for k in 0..dz {
                drift[k] = (prior_g[k] + lik_g[k]).clamp(-8.0, 8.0);
            }
            (log_p_prior + log_lik, drift)
        };

        let (log_pi_cur, drift_cur) = eval_state(z);
        let mut z_prop = vec![0.0; dz];
        let mut eps_sq = 0.0;
        for k in 0..dz {
            let e = box_muller(rng);
            eps_sq += e * e;
            z_prop[k] = z[k] + dt * drift_cur[k] + sqrt_2dt * e;
        }
        // log q(z_prop | z) = -||z_prop - z - dt*drift_cur||^2 / (4*dt) = -0.5 * ||eps||^2
        let log_q_fwd = -0.5 * eps_sq;

        let (log_pi_prop, drift_prop) = eval_state(&z_prop);
        let mut rev_sq = 0.0;
        for k in 0..dz {
            let d = z[k] - z_prop[k] - dt * drift_prop[k];
            rev_sq += d * d;
        }
        let log_q_rev = -rev_sq / (4.0 * dt);

        let log_alpha = (log_pi_prop - log_pi_cur + log_q_rev - log_q_fwd).min(0.0);
        let accept = if log_alpha >= 0.0 {
            true
        } else {
            let u: f64 = rng.gen_range(1e-15f64..1.0f64);
            u.ln() < log_alpha
        };
        if accept {
            *z = z_prop;
            (true, log_pi_prop)
        } else {
            (false, log_pi_cur)
        }
    }

    // -------------------------------------------------------------------------
    // Internal helpers: Calibration, Direct Prior Bank, FB-DMH, Tempered SMC
    // -------------------------------------------------------------------------

    fn prepare_query_cal(&self, cond: &CompiledQueryCondition) -> PreparedQueryCal {
        if !self.cfg.use_global_1way_anchor {
            return PreparedQueryCal {
                cat_exp_deltas: vec![1.0; cond.cat_constraints.len()],
                cont_exp_deltas: vec![1.0; cond.cont_constraints.len()],
                target_scale: 1.0,
                use_cat_cal: false,
            };
        }

        let single_col_exp_delta = |attr_id: usize| -> f64 {
            let attr_cols = &self.model.schema.attributes[attr_id].col_ids;
            let mut matched: Option<(usize, bool)> = None;
            let mut count = 0usize;
            for &(col, neg) in &cond.raw_predicates {
                if attr_cols.contains(&col) {
                    matched = Some((col, neg));
                    count += 1;
                    if count > 1 {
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
        };

        let cat_exp_deltas: Vec<f64> = cond
            .cat_constraints
            .iter()
            .map(|cc| {
                if self.model.schema.attributes[cc.attr_id].kind == "refined_interval" {
                    single_col_exp_delta(cc.attr_id)
                } else {
                    1.0
                }
            })
            .collect();

        let cont_exp_deltas: Vec<f64> = cond
            .cont_constraints
            .iter()
            .map(|tc| single_col_exp_delta(tc.attr_id))
            .collect();

        let target_scale = cond
            .target_idx
            .and_then(|t| self.global_target_cal.get(t).copied())
            .unwrap_or(1.0);

        PreparedQueryCal {
            cat_exp_deltas,
            cont_exp_deltas,
            target_scale,
            use_cat_cal: !self.cat_class_logit_cal.is_empty(),
        }
    }

    #[inline]
    fn eval_cat_probs_cal_f32(
        &self,
        cat_pos: usize,
        phi_f32: &[f32],
        use_cat_cal: bool,
        out_probs: &mut Vec<f64>,
    ) {
        let ai = self.model.schema.cat_attr_indices[cat_pos];
        let k = self.model.schema.attributes[ai].num_classes;
        let off = self.model.schema.cat_class_offsets[cat_pos];
        let h = self.model.decoder.hidden_dim;
        let biases = if use_cat_cal {
            &self.cat_b_cal_f32
        } else {
            &self.cat_b_raw_f32
        };
        out_probs.resize(k, 0.0);
        let mut max_l = f64::NEG_INFINITY;
        for s in 0..k {
            let row = &self.cat_w_f32[(off + s) * h..(off + s + 1) * h];
            let acc = biases[off + s] + dot_f32(row, phi_f32);
            let val = acc as f64;
            out_probs[s] = val;
            if val > max_l {
                max_l = val;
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

    #[inline]
    fn eval_query_factors_cal_bank(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
        phi_f32: &[f32],
        _phi_f64: &[f64],
        scratch_probs: &mut Vec<f64>,
    ) -> (f64, f64) {
        if cond.is_impossible {
            return (0.0, 0.0);
        }
        let mut prob = 1.0f64;
        for (idx, cc) in cond.cat_constraints.iter().enumerate() {
            self.eval_cat_probs_cal_f32(cc.cat_pos, phi_f32, cal.use_cat_cal, scratch_probs);
            let p_raw: f64 = cc
                .allowed_states
                .iter()
                .map(|&s| scratch_probs[s as usize])
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let p_a = shift_prob_exp(p_raw, cal.cat_exp_deltas[idx]);
            prob *= p_a;
            if prob <= 0.0 {
                return (0.0, 0.0);
            }
        }

        let mut target_handled = false;
        let mut moment = prob;
        for (idx, tc) in cond.cont_constraints.iter().enumerate() {
            let dist = self.model.decoder.cont_heads[tc.cont_pos].eval_dist_f32(phi_f32);
            let p_raw = dist.prob_domain(&tc.domain);
            let ed = cal.cont_exp_deltas[idx];
            let p_cal = shift_prob_exp(p_raw, ed);
            if cond.target_cont_pos == Some(tc.cont_pos) {
                let m_raw = dist.truncated_mean(&tc.domain);
                let m_cal = if ed == 1.0 {
                    cal.target_scale * m_raw
                } else if p_raw > 1e-12 {
                    cal.target_scale * p_cal * (m_raw / p_raw)
                } else {
                    0.0
                };
                moment = prob * m_cal;
                prob *= p_cal;
                target_handled = true;
            } else {
                prob *= p_cal;
                moment *= p_cal;
            }
            if prob <= 0.0 && moment <= 0.0 {
                return (0.0, 0.0);
            }
        }

        if let Some(t_cpos) = cond.target_cont_pos {
            if !target_handled {
                let dist = self.model.decoder.cont_heads[t_cpos].eval_dist_f32(phi_f32);
                moment = prob * cal.target_scale * dist.unconditional_mean();
            }
        } else {
            moment = prob;
        }
        (prob, moment)
    }

    #[inline]
    fn eval_cat_probs_cal(
        &self,
        cat_pos: usize,
        phi: &[f64],
        use_cat_cal: bool,
        out_probs: &mut Vec<f64>,
    ) {
        let ai = self.model.schema.cat_attr_indices[cat_pos];
        let k = self.model.schema.attributes[ai].num_classes;
        let off = self.model.schema.cat_class_offsets[cat_pos];
        let h = self.model.decoder.hidden_dim;
        out_probs.resize(k, 0.0);
        let mut max_l = f64::NEG_INFINITY;
        let apply_cal = use_cat_cal && self.model.schema.attributes[ai].kind == "categorical";
        for s in 0..k {
            let row = &self.model.decoder.cat_w[(off + s) * h..(off + s + 1) * h];
            let mut acc = self.model.decoder.cat_b[off + s];
            if apply_cal {
                acc += self.cat_class_logit_cal[off + s];
            }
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

    #[inline]
    fn eval_query_factors_cal(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
        phi: &[f64],
        scratch_probs: &mut Vec<f64>,
    ) -> (f64, f64) {
        if cond.is_impossible {
            return (0.0, 0.0);
        }
        let mut prob = 1.0f64;
        for (idx, cc) in cond.cat_constraints.iter().enumerate() {
            self.eval_cat_probs_cal(cc.cat_pos, phi, cal.use_cat_cal, scratch_probs);
            let p_raw: f64 = cc
                .allowed_states
                .iter()
                .map(|&s| scratch_probs[s as usize])
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let p_a = shift_prob_exp(p_raw, cal.cat_exp_deltas[idx]);
            prob *= p_a;
            if prob <= 0.0 {
                return (0.0, 0.0);
            }
        }

        let mut target_handled = false;
        let mut moment = prob;
        for (idx, tc) in cond.cont_constraints.iter().enumerate() {
            let dist = self.model.decoder.cont_heads[tc.cont_pos].eval_dist(phi);
            let p_raw = dist.prob_domain(&tc.domain);
            let ed = cal.cont_exp_deltas[idx];
            let p_cal = shift_prob_exp(p_raw, ed);
            if cond.target_cont_pos == Some(tc.cont_pos) {
                let m_raw = dist.truncated_mean(&tc.domain);
                let m_cal = if ed == 1.0 {
                    cal.target_scale * m_raw
                } else if p_raw > 1e-12 {
                    cal.target_scale * p_cal * (m_raw / p_raw)
                } else {
                    0.0
                };
                moment = prob * m_cal;
                prob *= p_cal;
                target_handled = true;
            } else {
                prob *= p_cal;
                moment *= p_cal;
            }
            if prob <= 0.0 && moment <= 0.0 {
                return (0.0, 0.0);
            }
        }

        if let Some(t_cpos) = cond.target_cont_pos {
            if !target_handled {
                let dist = self.model.decoder.cont_heads[t_cpos].eval_dist(phi);
                moment = prob * cal.target_scale * dist.unconditional_mean();
            }
        } else {
            moment = prob;
        }
        (prob, moment)
    }

    #[inline]
    fn eval_stage_prob_cal(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
        stage: SmcStage,
        phi: &[f64],
        scratch_probs: &mut Vec<f64>,
    ) -> f64 {
        match stage {
            SmcStage::Cat(idx) => {
                let cc = &cond.cat_constraints[idx];
                self.eval_cat_probs_cal(cc.cat_pos, phi, cal.use_cat_cal, scratch_probs);
                let p_raw: f64 = cc
                    .allowed_states
                    .iter()
                    .map(|&s| scratch_probs[s as usize])
                    .sum::<f64>()
                    .clamp(0.0, 1.0);
                shift_prob_exp(p_raw, cal.cat_exp_deltas[idx])
            }
            SmcStage::Cont(idx) => {
                let tc = &cond.cont_constraints[idx];
                let p_raw = self.model.decoder.cont_heads[tc.cont_pos]
                    .eval_dist(phi)
                    .prob_domain(&tc.domain);
                shift_prob_exp(p_raw, cal.cont_exp_deltas[idx])
            }
        }
    }

    /// Log-space evaluation of `log P_cal(cond | z)` (zero underflow across many predicates).
    fn eval_log_prob_z(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
        z: &[f64],
        phi: &mut [f64],
        scratch_probs: &mut Vec<f64>,
    ) -> f64 {
        if cond.cat_constraints.is_empty() && cond.cont_constraints.is_empty() {
            return 0.0;
        }
        self.model.decoder.eval_trunk(z, phi);
        self.eval_log_prob_phi(cond, cal, phi, scratch_probs)
    }

    fn eval_log_prob_phi(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
        phi: &[f64],
        scratch_probs: &mut Vec<f64>,
    ) -> f64 {
        let mut lp = 0.0f64;
        for (idx, cc) in cond.cat_constraints.iter().enumerate() {
            self.eval_cat_probs_cal(cc.cat_pos, phi, cal.use_cat_cal, scratch_probs);
            let p_raw: f64 = cc
                .allowed_states
                .iter()
                .map(|&s| scratch_probs[s as usize])
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let p_a = shift_prob_exp(p_raw, cal.cat_exp_deltas[idx]);
            lp += p_a.max(1e-300).ln();
        }
        for (idx, tc) in cond.cont_constraints.iter().enumerate() {
            let p_raw = self.model.decoder.cont_heads[tc.cont_pos]
                .eval_dist(phi)
                .prob_domain(&tc.domain);
            let p_t = shift_prob_exp(p_raw, cal.cont_exp_deltas[idx]);
            lp += p_t.max(1e-300).ln();
        }
        lp
    }

    fn eval_unconditional_result(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
    ) -> GlobalQueryResult {
        let val = match cond.target_idx {
            Some(t) => {
                if self.cfg.use_global_1way_anchor && t < self.model.global_target_means.len() {
                    self.model.global_target_means[t] as f64
                } else {
                    let cpos = cond.target_cont_pos.unwrap();
                    let s: f64 = self
                        .prior_bank_phi
                        .par_iter()
                        .map(|phi| {
                            cal.target_scale
                                * self.model.decoder.cont_heads[cpos]
                                    .eval_dist(phi)
                                    .unconditional_mean()
                        })
                        .sum();
                    s / (self.prior_bank_phi.len() as f64)
                }
            }
            None => 1.0,
        };
        GlobalQueryResult {
            estimate: val,
            event_prob: 1.0,
            ess: self.prior_bank_phi.len() as f64,
            rel_std_err: 0.0,
        }
    }

    /// Parallel Rao-Blackwellized evaluation across `prior_bank_phi`, returning
    /// `(p_vec, m_vec, sum_p, sum_p2, sum_m, sum_m2)`.
    fn eval_prior_bank_weights(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
    ) -> (Vec<f64>, Vec<f64>, f64, f64, f64, f64) {
        let n_bank = self.prior_bank_phi.len();
        let h_dim = self.model.decoder.hidden_dim;
        let mut p_out = vec![0.0f64; n_bank];
        let mut m_out = vec![0.0f64; n_bank];
        let (sum_p, sum_p2, sum_m, sum_m2) = self
            .prior_bank_phi_f32
            .par_chunks(256 * h_dim)
            .zip(self.prior_bank_phi.par_chunks(256))
            .zip(p_out.par_chunks_mut(256))
            .zip(m_out.par_chunks_mut(256))
            .map(|(((phi_f32_chunk, phi_f64_chunk), pc), mc)| {
                let mut sp = 0.0;
                let mut sp2 = 0.0;
                let mut sm = 0.0;
                let mut sm2 = 0.0;
                let mut probs = Vec::new();
                for (i, ((phi64, p_slot), m_slot)) in phi_f64_chunk
                    .iter()
                    .zip(pc.iter_mut())
                    .zip(mc.iter_mut())
                    .enumerate()
                {
                    let phi32 = &phi_f32_chunk[i * h_dim..(i + 1) * h_dim];
                    let (p, m) =
                        self.eval_query_factors_cal_bank(cond, cal, phi32, phi64, &mut probs);
                    *p_slot = p;
                    *m_slot = m;
                    sp += p;
                    sp2 += p * p;
                    sm += m;
                    sm2 += m * m;
                }
                (sp, sp2, sm, sm2)
            })
            .reduce(
                || (0.0, 0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
            );
        (p_out, m_out, sum_p, sum_p2, sum_m, sum_m2)
    }

    /// Zero-allocation parallel Rao-Blackwellized summary over `prior_bank_phi`.
    fn eval_prior_bank_summary(
        &self,
        cond: &CompiledQueryCondition,
        cal: &PreparedQueryCal,
    ) -> GlobalQueryResult {
        let n_f = self.prior_bank_phi.len() as f64;
        let h_dim = self.model.decoder.hidden_dim;
        let (sum_p, sum_p2, sum_m, sum_m2) = self
            .prior_bank_phi_f32
            .par_chunks(256 * h_dim)
            .zip(self.prior_bank_phi.par_chunks(256))
            .map(|(phi_f32_chunk, phi_f64_chunk)| {
                let mut sp = 0.0;
                let mut sp2 = 0.0;
                let mut sm = 0.0;
                let mut sm2 = 0.0;
                let mut probs = Vec::new();
                for (i, phi64) in phi_f64_chunk.iter().enumerate() {
                    let phi32 = &phi_f32_chunk[i * h_dim..(i + 1) * h_dim];
                    let (p, m) =
                        self.eval_query_factors_cal_bank(cond, cal, phi32, phi64, &mut probs);
                    sp += p;
                    sp2 += p * p;
                    sm += m;
                    sm2 += m * m;
                }
                (sp, sp2, sm, sm2)
            })
            .reduce(
                || (0.0, 0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
            );

        let ev_prob = (sum_p / n_f).clamp(0.0, 1.0);
        let ess = if sum_p2 > 1e-30 {
            (sum_p * sum_p) / sum_p2
        } else {
            0.0
        };
        let est = if cond.target_idx.is_some() {
            (sum_m / n_f).max(0.0)
        } else {
            ev_prob
        };
        let rel_se = if cond.target_idx.is_some() {
            let var_m = ((sum_m2 / n_f) - est * est).max(0.0);
            if est > 1e-12 {
                (var_m / n_f).sqrt() / est
            } else {
                0.0
            }
        } else {
            let var_p = ((sum_p2 / n_f) - ev_prob * ev_prob).max(0.0);
            if ev_prob > 1e-12 {
                (var_p / n_f).sqrt() / ev_prob
            } else {
                0.0
            }
        };

        GlobalQueryResult {
            estimate: est,
            event_prob: ev_prob,
            ess,
            rel_std_err: rel_se,
        }
    }

    /// Reverse Heun PF-ODE integration from `s = s_0` down to `s = s_eps` under `[NULL]` prior.
    fn heun_pf_ode_from_null(&self, z_noisy: &[f64], s_0: f64, n_steps: usize) -> Vec<f64> {
        let sched = NullFilmScheduleF32::new(&self.model.encoder, &self.null_cache, s_0, n_steps);
        self.fast_null_enc.heun_pf_ode_single(z_noisy, &sched)
    }

    #[allow(clippy::too_many_arguments)]
    fn fb_dmh_step_with_cal(
        &self,
        z: &mut [f64],
        prefix: &CompiledQueryCondition,
        prefix_cal: &PreparedQueryCal,
        extra_stage: Option<(&CompiledQueryCondition, &PreparedQueryCal, SmcStage)>,
        extra_gamma: f64,
        s_0: f64,
        ode_steps: usize,
        prefix_temp: f64,
        cur_log_lik: f64,
        phi: &mut [f64],
        probs: &mut Vec<f64>,
        rng: &mut impl Rng,
    ) -> (bool, f64) {
        let dz = self.model.config.latent_dim;
        let ab = self.model.encoder.alpha_bar(s_0);
        let sqrt_ab = ab.sqrt();
        let sqrt_1m_ab = (1.0 - ab).max(0.0).sqrt();

        let mut z_noisy = vec![0.0; dz];
        for k in 0..dz {
            z_noisy[k] = sqrt_ab * z[k] + sqrt_1m_ab * box_muller(rng);
        }
        let z_prop = self.heun_pf_ode_from_null(&z_noisy, s_0, ode_steps);

        self.model.decoder.eval_trunk(&z_prop, phi);
        let mut prop_log_lik = if prefix_temp > 0.0
            && (!prefix.cat_constraints.is_empty() || !prefix.cont_constraints.is_empty())
        {
            prefix_temp * self.eval_log_prob_phi(prefix, prefix_cal, phi, probs)
        } else {
            0.0
        };
        if let Some((full_cond, full_cal, st)) = extra_stage {
            if extra_gamma > 0.0 {
                let p_st = self.eval_stage_prob_cal(full_cond, full_cal, st, phi, probs);
                prop_log_lik += extra_gamma * p_st.max(1e-300).ln();
            }
        }

        let log_alpha = (prop_log_lik - cur_log_lik).min(0.0);
        let accept = if log_alpha >= 0.0 {
            true
        } else {
            let u: f64 = rng.gen_range(1e-15f64..1.0f64);
            u.ln() < log_alpha
        };
        if accept {
            z.copy_from_slice(&z_prop);
            (true, prop_log_lik)
        } else {
            (false, cur_log_lik)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rejuvenate_fb_dmh(
        &self,
        particles: &mut [Vec<f64>],
        prefix: &CompiledQueryCondition,
        prefix_cal: &PreparedQueryCal,
        extra_stage: Option<(&CompiledQueryCondition, &PreparedQueryCal, SmcStage)>,
        extra_gamma: f64,
        n_steps: usize,
        rng: &mut ChaCha8Rng,
    ) {
        if n_steps == 0 || particles.is_empty() {
            return;
        }
        let dz = self.model.config.latent_dim;
        let h_dim = self.model.decoder.hidden_dim;
        let s0_base = self.fb_dmh_s0;
        let s0_fine = (0.5 * s0_base).max(self.model.config.s_eps + 1e-3);
        let ode_steps = self.fb_dmh_ode_steps;

        let sched_base =
            NullFilmScheduleF32::new(&self.model.encoder, &self.null_cache, s0_base, ode_steps);
        let sched_fine =
            NullFilmScheduleF32::new(&self.model.encoder, &self.null_cache, s0_fine, ode_steps);

        let ab_base = self.model.encoder.alpha_bar(s0_base);
        let ab_fine = self.model.encoder.alpha_bar(s0_fine);

        let mut lrngs: Vec<ChaCha8Rng> = (0..particles.len())
            .map(|_| ChaCha8Rng::seed_from_u64(rng.gen_range(0..u64::MAX)))
            .collect();

        let has_prefix = !prefix.cat_constraints.is_empty() || !prefix.cont_constraints.is_empty();
        let eval_lp = |z: &[f64], phi: &mut [f64], probs: &mut Vec<f64>| -> f64 {
            self.model.decoder.eval_trunk(z, phi);
            let mut lp = if has_prefix {
                self.eval_log_prob_phi(prefix, prefix_cal, phi, probs)
            } else {
                0.0
            };
            if let Some((full_cond, full_cal, st)) = extra_stage {
                if extra_gamma > 0.0 {
                    let p_st = self.eval_stage_prob_cal(full_cond, full_cal, st, phi, probs);
                    lp += extra_gamma * p_st.max(1e-300).ln();
                }
            }
            lp
        };

        let mut cur_lps: Vec<f64> = particles
            .par_iter()
            .map(|z| {
                let mut phi = vec![0.0; h_dim];
                let mut probs = Vec::new();
                eval_lp(z, &mut phi, &mut probs)
            })
            .collect();

        for step_i in 0..n_steps {
            // Alternate bold (s_0) and local (0.5 * s_0) FB-DMH kernels; each preserves p_omega(z).
            let (ab, sched) = if step_i % 2 == 0 {
                (ab_base, &sched_base)
            } else {
                (ab_fine, &sched_fine)
            };
            let sqrt_ab = ab.sqrt();
            let sqrt_1m_ab = (1.0 - ab).max(0.0).sqrt();

            // 1. Forward VP-SDE noising per particle
            let z_noisy_all: Vec<Vec<f64>> = particles
                .iter()
                .zip(lrngs.iter_mut())
                .map(|(z, lrng)| {
                    let mut zn = vec![0.0; dz];
                    for k in 0..dz {
                        zn[k] = sqrt_ab * z[k] + sqrt_1m_ab * box_muller(lrng);
                    }
                    zn
                })
                .collect();

            // 2. Batched 4-wide NEON f32 reverse Heun PF-ODE across all particles simultaneously
            let z_props = self.fast_null_enc.heun_pf_ode_batch4(&z_noisy_all, sched);

            // 3. Parallel exact decoder log-likelihood evaluation & MH accept/reject
            let u_draws: Vec<f64> = lrngs
                .iter_mut()
                .map(|lrng| lrng.gen_range(1e-15f64..1.0f64).ln())
                .collect();

            particles
                .par_iter_mut()
                .zip(cur_lps.par_iter_mut())
                .zip(z_props.par_iter())
                .zip(u_draws.par_iter())
                .for_each(|(((z, cur_lp), z_prop), &log_u)| {
                    let mut phi = vec![0.0; h_dim];
                    let mut probs = Vec::new();
                    let prop_lp = eval_lp(z_prop, &mut phi, &mut probs);
                    let log_alpha = (prop_lp - *cur_lp).min(0.0);
                    if log_alpha >= 0.0 || log_u < log_alpha {
                        z.copy_from_slice(z_prop);
                        *cur_lp = prop_lp;
                    }
                });
        }
    }

    /// Rare-event Predicate-SMC with adaptive prior-bank prefix absorption and
    /// adaptive likelihood tempering + exact FB-DMH rejuvenation.
    fn run_smc_particles_impl(
        &self,
        cond: &CompiledQueryCondition,
        n_particles: usize,
        seed: u64,
        need_particles: bool,
    ) -> (f64, Vec<Vec<f64>>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let cal = self.prepare_query_cal(cond);
        let n_bank = self.prior_bank_phi.len();
        let n_part = n_particles.max(16);

        let mut stages: Vec<(SmcStage, f64)> = Vec::new();
        let pilot_n = n_bank.min(512);
        let mut scratch = Vec::new();
        for idx in 0..cond.cat_constraints.len() {
            let mut acc = 0.0;
            for p_idx in 0..pilot_n {
                acc += self.eval_stage_prob_cal(
                    cond,
                    &cal,
                    SmcStage::Cat(idx),
                    &self.prior_bank_phi[p_idx],
                    &mut scratch,
                );
            }
            stages.push((SmcStage::Cat(idx), acc / (pilot_n as f64)));
        }
        for idx in 0..cond.cont_constraints.len() {
            let mut acc = 0.0;
            for p_idx in 0..pilot_n {
                acc += self.eval_stage_prob_cal(
                    cond,
                    &cal,
                    SmcStage::Cont(idx),
                    &self.prior_bank_phi[p_idx],
                    &mut scratch,
                );
            }
            stages.push((SmcStage::Cont(idx), acc / (pilot_n as f64)));
        }

        if stages.is_empty() {
            return (1.0, self.prior_bank_z[..n_part.min(n_bank)].to_vec());
        }

        // Order descending by prevalence so the longest prefix stays high-ESS on the full prior bank.
        stages.sort_by(|a, b| b.1.total_cmp(&a.1));

        // 1. Absorb the longest high-ESS prefix directly over the full prior_bank_phi.
        let mut cum_weights = vec![1.0f64; n_bank];
        let mut z_hat = 1.0f64;
        let mut absorbed = 0usize;

        for (s_idx, &(st, _)) in stages.iter().enumerate() {
            let mut cand_w = vec![0.0f64; n_bank];
            let (cand_sum, cand_sum2) = self
                .prior_bank_phi
                .par_chunks(256)
                .zip(cum_weights.par_chunks(256))
                .zip(cand_w.par_chunks_mut(256))
                .map(|((phi_c, prev_c), dst_c)| {
                    let mut s1 = 0.0;
                    let mut s2 = 0.0;
                    let mut sc = Vec::new();
                    for ((phi, &pw), dst) in phi_c.iter().zip(prev_c.iter()).zip(dst_c.iter_mut()) {
                        let w = if pw > 0.0 {
                            pw * self.eval_stage_prob_cal(cond, &cal, st, phi, &mut sc)
                        } else {
                            0.0
                        };
                        *dst = w;
                        s1 += w;
                        s2 += w * w;
                    }
                    (s1, s2)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

            let cand_ess = if cand_sum2 > 1e-30 {
                (cand_sum * cand_sum) / cand_sum2
            } else {
                0.0
            };

            if cand_ess >= self.ess_rejuv_threshold || (s_idx == 0 && cand_ess >= 8.0) {
                cum_weights = cand_w;
                z_hat = cand_sum / (n_bank as f64);
                absorbed = s_idx + 1;
            } else {
                break;
            }
        }

        // Build incremental prefix condition and matching calibration
        let mut prefix = CompiledQueryCondition {
            raw_predicates: cond.raw_predicates.clone(),
            cat_constraints: Vec::new(),
            cont_constraints: Vec::new(),
            target_idx: None,
            target_cont_pos: None,
            is_impossible: false,
        };
        let mut prefix_cal = PreparedQueryCal {
            cat_exp_deltas: Vec::new(),
            cont_exp_deltas: Vec::new(),
            target_scale: 1.0,
            use_cat_cal: cal.use_cat_cal,
        };
        let push_stage = |pref: &mut CompiledQueryCondition,
                          pcal: &mut PreparedQueryCal,
                          st: SmcStage| match st {
            SmcStage::Cat(idx) => {
                pref.cat_constraints.push(cond.cat_constraints[idx].clone());
                pcal.cat_exp_deltas.push(cal.cat_exp_deltas[idx]);
            }
            SmcStage::Cont(idx) => {
                pref.cont_constraints.push(cond.cont_constraints[idx].clone());
                pcal.cont_exp_deltas.push(cal.cont_exp_deltas[idx]);
            }
        };
        for &(st, _) in &stages[..absorbed] {
            push_stage(&mut prefix, &mut prefix_cal, st);
        }

        // Initialize active particle swarm from the absorbed prefix
        let mut particles = if absorbed > 0 {
            let w_sum: f64 = cum_weights.iter().sum();
            if z_hat <= 1e-300 || w_sum <= 1e-300 {
                return (0.0, Vec::new());
            }
            if absorbed == stages.len() && !need_particles {
                return (z_hat.clamp(0.0, 1.0), Vec::new());
            }
            let mut p =
                systematic_resample(&self.prior_bank_z, &cum_weights, w_sum, n_part, &mut rng);
            let div_steps = self.cfg.smc_rejuv_steps.min(2);
            if div_steps > 0 && (absorbed < stages.len() || need_particles) {
                self.rejuvenate_fb_dmh(&mut p, &prefix, &prefix_cal, None, 0.0, div_steps, &mut rng);
            }
            p
        } else {
            // Even Stage 0 is ultra-rare: draw stratified particles uniformly from the prior bank
            let stride = (n_bank / n_part).max(1);
            let offset = rng.gen_range(0..stride);
            (0..n_part)
                .map(|i| self.prior_bank_z[(offset + i * stride) % n_bank].clone())
                .collect()
        };

        // 2. Tempered FB-DMH SMC for remaining rare stages
        let h_dim = self.model.decoder.hidden_dim;
        let ess_target = (0.4 * (n_part as f64)).max(8.0);
        let max_temper_steps = 4usize;

        for s_idx in absorbed..stages.len() {
            let st = stages[s_idx].0;
            let is_last_stage = s_idx + 1 == stages.len();
            let mut gamma = 0.0f64;

            for t_step in 0..max_temper_steps {
                if gamma >= 1.0 - 1e-12 {
                    break;
                }
                let log_w: Vec<f64> = particles
                    .par_iter()
                    .map(|z| {
                        let mut phi = vec![0.0; h_dim];
                        let mut sc = Vec::new();
                        self.model.decoder.eval_trunk(z, &mut phi);
                        let p = self.eval_stage_prob_cal(cond, &cal, st, &phi, &mut sc);
                        p.max(1e-300).ln()
                    })
                    .collect();

                let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if !max_lw.is_finite() || max_lw <= -650.0 {
                    return (0.0, Vec::new());
                }
                // Structurally vanishing conjunction guard: if even the best particle has < 1e-7 joint prob,
                // evaluate directly without burning multiple tempering bridges on near-zero mass.
                if t_step == 0 && max_lw < -14.0 && z_hat * max_lw.exp() < 1e-7 && !need_particles {
                    let mean_p: f64 = log_w.iter().map(|&lw| lw.exp()).sum::<f64>()
                        / (particles.len() as f64);
                    z_hat *= mean_p;
                    break;
                }

                let rem = 1.0 - gamma;
                let ess_at = |dg: f64| -> f64 {
                    let mut s1 = 0.0;
                    let mut s2 = 0.0;
                    for &lw in &log_w {
                        let w = (dg * (lw - max_lw)).exp();
                        s1 += w;
                        s2 += w * w;
                    }
                    if s2 > 1e-300 {
                        (s1 * s1) / s2
                    } else {
                        0.0
                    }
                };

                let dg = if t_step + 1 >= max_temper_steps || ess_at(rem) >= ess_target {
                    rem
                } else {
                    let mut lo = 0.0f64;
                    let mut hi = rem;
                    for _ in 0..20 {
                        let mid = 0.5 * (lo + hi);
                        if ess_at(mid) >= ess_target {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo.max(0.05 * rem).min(rem)
                };

                let max_scaled = dg * max_lw;
                let mut rel_w = vec![0.0f64; particles.len()];
                let mut rel_sum = 0.0f64;
                for (i, &lw) in log_w.iter().enumerate() {
                    let w = (dg * lw - max_scaled).exp();
                    rel_w[i] = w;
                    rel_sum += w;
                }
                if rel_sum <= 1e-300 || !rel_sum.is_finite() {
                    return (0.0, Vec::new());
                }

                let log_inc = max_scaled + (rel_sum / (particles.len() as f64)).ln();
                z_hat *= log_inc.exp();
                if z_hat <= 1e-300 || !z_hat.is_finite() {
                    return (0.0, Vec::new());
                }

                gamma = (gamma + dg).min(1.0);
                let finished_all = is_last_stage && gamma >= 1.0 - 1e-12;
                if finished_all && !need_particles {
                    break;
                }

                particles = systematic_resample(&particles, &rel_w, rel_sum, n_part, &mut rng);
                let n_rejuv = if gamma < 1.0 - 1e-12 {
                    self.cfg.smc_rejuv_steps.clamp(1, 3)
                } else {
                    self.cfg.smc_rejuv_steps.max(1)
                };
                self.rejuvenate_fb_dmh(
                    &mut particles,
                    &prefix,
                    &prefix_cal,
                    Some((cond, &cal, st)),
                    gamma,
                    n_rejuv,
                    &mut rng,
                );
            }

            push_stage(&mut prefix, &mut prefix_cal, st);
        }

        (z_hat.clamp(0.0, 1.0), particles)
    }
}

/// Apply pre-exponentiated binary logit shift `exp_delta = exp(delta)` to `p in [0, 1]`.
#[inline]
fn shift_prob_exp(p: f64, exp_delta: f64) -> f64 {
    if exp_delta == 1.0 || p <= 0.0 {
        return p.clamp(0.0, 1.0);
    }
    if p >= 1.0 {
        return 1.0;
    }
    let num = p * exp_delta;
    (num / ((1.0 - p) + num)).clamp(0.0, 1.0)
}

/// Solve 1D Newton for `delta in [-2.5, 2.5]` such that
/// `(1/S_0) sum_s sigmoid(logit(p_s) + delta) == target_p` for active columns (`0.002 < p < 0.998`).
fn solve_binary_logit_shift(probs: &[f64], target_p: f64) -> f64 {
    if probs.is_empty() || !(0.002..0.998).contains(&target_p) {
        return 0.0;
    }
    let inv_n = 1.0 / (probs.len() as f64);
    let mean_p: f64 = probs.iter().sum::<f64>() * inv_n;
    if !(1e-6..1.0 - 1e-6).contains(&mean_p) {
        return 0.0;
    }
    let mut delta = ((target_p / (1.0 - target_p)).ln() - (mean_p / (1.0 - mean_p)).ln())
        .clamp(-2.5, 2.5);
    for _ in 0..8 {
        let ed = delta.exp();
        let mut sum_q = 0.0;
        let mut sum_var = 0.0;
        for &p in probs {
            if p <= 0.0 {
                continue;
            }
            if p >= 1.0 {
                sum_q += 1.0;
                continue;
            }
            let num = p * ed;
            let q = num / ((1.0 - p) + num);
            sum_q += q;
            sum_var += q * (1.0 - q);
        }
        let hat_p = sum_q * inv_n;
        let err = target_p - hat_p;
        if err.abs() < 1e-9 {
            break;
        }
        let deriv = sum_var * inv_n;
        if deriv < 1e-12 {
            break;
        }
        let step = (err / deriv).clamp(-1.5, 1.5);
        delta = (delta + step).clamp(-2.5, 2.5);
    }
    delta
}

/// Precompute global 1-way marginal logit shifts & continuous target conservation scales from `prior_bank_phi`.
fn compute_global_calibrations(
    model: &LoadedDaeModel,
    prior_bank_phi: &[Vec<f64>],
    prior_bank_phi_f32: &[f32],
    cat_w_f32: &[f32],
    cat_b_raw_f32: &[f32],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let num_cols = model.schema.num_cols;
    let total_cat = model.schema.total_cat_classes;
    let num_targets = model.schema.num_targets;

    let mut global_col_logit_cal = vec![0.0f64; num_cols];
    let mut cat_class_logit_cal = vec![0.0f64; total_cat];
    let mut global_target_cal = vec![1.0f64; num_targets];

    if prior_bank_phi.is_empty() || model.global_col_means.len() < num_cols {
        return (global_col_logit_cal, cat_class_logit_cal, global_target_cal);
    }

    let n_bank = prior_bank_phi.len();
    let inv_n = 1.0 / (n_bank as f64);
    let h_dim = model.decoder.hidden_dim;

    // 1. Categorical & refined_interval attributes in parallel
    let cat_results: Vec<(usize, Vec<f64>, Vec<(usize, f64)>)> = (0..model
        .schema
        .cat_attr_indices
        .len())
        .into_par_iter()
        .map(|cat_pos| {
            let ai = model.schema.cat_attr_indices[cat_pos];
            let attr = &model.schema.attributes[ai];
            let k = attr.num_classes;
            let off = model.schema.cat_class_offsets[cat_pos];

            // Compute raw logits once across prior_bank_phi using NEON f32 dot products
            let mut raw_logits = vec![0.0f32; n_bank * k];
            for i in 0..n_bank {
                let phi = &prior_bank_phi_f32[i * h_dim..(i + 1) * h_dim];
                let dst = &mut raw_logits[i * k..(i + 1) * k];
                for s in 0..k {
                    let row = &cat_w_f32[(off + s) * h_dim..(off + s + 1) * h_dim];
                    dst[s] = cat_b_raw_f32[off + s] + dot_f32(row, phi);
                }
            }

            if attr.kind == "categorical" {
                let mut target_p = vec![0.0f64; k];
                let mut sum_listed = 0.0f64;
                for (s, &cid) in attr.col_ids.iter().enumerate() {
                    let tp = (model.global_col_means[cid] as f64).clamp(0.0, 1.0);
                    target_p[s] = tp;
                    sum_listed += tp;
                }
                if attr.has_other && attr.col_ids.len() < k {
                    target_p[k - 1] = (1.0 - sum_listed).clamp(0.0, 1.0);
                }

                let active: Vec<bool> = target_p
                    .iter()
                    .map(|&p| (0.002..0.998).contains(&p))
                    .collect();
                let all_active = active.iter().all(|&a| a);

                // Also compute scalar per-column binary logit shifts on raw softmax probabilities
                let mut raw_probs_col: Vec<Vec<f64>> = (0..attr.col_ids.len())
                    .map(|_| Vec::with_capacity(n_bank))
                    .collect();
                let mut buf = vec![0.0f64; k];
                for i in 0..n_bank {
                    let row = &raw_logits[i * k..(i + 1) * k];
                    let mut mx = f64::NEG_INFINITY;
                    for s in 0..k {
                        let v = row[s] as f64;
                        buf[s] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut se = 0.0;
                    for s in 0..k {
                        let e = (buf[s] - mx).exp();
                        buf[s] = e;
                        se += e;
                    }
                    let inv = 1.0 / se;
                    for s in 0..attr.col_ids.len() {
                        raw_probs_col[s].push(buf[s] * inv);
                    }
                }
                let col_shifts: Vec<(usize, f64)> = attr
                    .col_ids
                    .iter()
                    .enumerate()
                    .map(|(s, &cid)| (cid, solve_binary_logit_shift(&raw_probs_col[s], target_p[s])))
                    .collect();

                // Solve softmax bias shifts b[0..k] using provably convergent MM diagonal Newton (H <= 2D)
                let mut b = vec![0.0f64; k];
                if active.iter().any(|&a| a) {
                    let mut hat_p = vec![0.0f64; k];
                    let mut diag_h = vec![0.0f64; k];
                    for _ in 0..20 {
                        hat_p.fill(0.0);
                        diag_h.fill(0.0);
                        for i in 0..n_bank {
                            let row = &raw_logits[i * k..(i + 1) * k];
                            let mut mx = f64::NEG_INFINITY;
                            for s in 0..k {
                                let v = row[s] as f64 + b[s];
                                buf[s] = v;
                                if v > mx {
                                    mx = v;
                                }
                            }
                            let mut se = 0.0;
                            for s in 0..k {
                                let e = (buf[s] - mx).exp();
                                buf[s] = e;
                                se += e;
                            }
                            let inv = 1.0 / se;
                            for s in 0..k {
                                let p = buf[s] * inv;
                                hat_p[s] += p;
                                diag_h[s] += p * (1.0 - p);
                            }
                        }
                        let mut max_err = 0.0f64;
                        for s in 0..k {
                            hat_p[s] *= inv_n;
                            diag_h[s] *= inv_n;
                            if active[s] {
                                max_err = max_err.max((target_p[s] - hat_p[s]).abs());
                            }
                        }
                        if max_err < 1e-7 {
                            break;
                        }
                        if k == 2 && active[0] && active[1] {
                            let d = diag_h[0].max(1e-9);
                            let step = ((target_p[0] - hat_p[0]) / d).clamp(-1.5, 1.5);
                            b[0] = (b[0] + step).clamp(-2.5, 2.5);
                            b[1] = 0.0;
                        } else {
                            for s in 0..k {
                                if active[s] {
                                    let d = diag_h[s].max(1e-8);
                                    let step = (0.5 * (target_p[s] - hat_p[s]) / d).clamp(-1.0, 1.0);
                                    b[s] += step;
                                }
                            }
                            if all_active {
                                let mean_b = b.iter().sum::<f64>() / (k as f64);
                                for v in &mut b {
                                    *v -= mean_b;
                                }
                            }
                            for s in 0..k {
                                if active[s] {
                                    b[s] = b[s].clamp(-2.5, 2.5);
                                }
                            }
                        }
                    }
                }
                (off, b, col_shifts)
            } else {
                // refined_interval: keep softmax unshifted and calibrate each bit column via binary logit shift
                let mut probs_mat = vec![0.0f32; n_bank * k];
                let mut buf = vec![0.0f64; k];
                for i in 0..n_bank {
                    let row = &raw_logits[i * k..(i + 1) * k];
                    let mut mx = f64::NEG_INFINITY;
                    for s in 0..k {
                        let v = row[s] as f64;
                        buf[s] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut se = 0.0;
                    for s in 0..k {
                        let e = (buf[s] - mx).exp();
                        buf[s] = e;
                        se += e;
                    }
                    let inv = 1.0 / se;
                    let dst = &mut probs_mat[i * k..(i + 1) * k];
                    for s in 0..k {
                        dst[s] = (buf[s] * inv) as f32;
                    }
                }
                let mut col_shifts = Vec::with_capacity(attr.col_ids.len());
                let mut col_probs = vec![0.0f64; n_bank];
                for (bp, &cid) in attr.col_ids.iter().enumerate() {
                    let tp = model.global_col_means[cid] as f64;
                    if !(0.002..0.998).contains(&tp) {
                        col_shifts.push((cid, 0.0));
                        continue;
                    }
                    let active_states: Vec<usize> = attr
                        .state_bitmasks
                        .iter()
                        .enumerate()
                        .filter(|&(_, &bm)| ((bm >> bp) & 1) != 0)
                        .map(|(s, _)| s)
                        .collect();
                    for i in 0..n_bank {
                        let row = &probs_mat[i * k..(i + 1) * k];
                        let mut p = 0.0;
                        for &s in &active_states {
                            p += row[s] as f64;
                        }
                        col_probs[i] = p.clamp(0.0, 1.0);
                    }
                    col_shifts.push((cid, solve_binary_logit_shift(&col_probs, tp)));
                }
                (off, vec![0.0; k], col_shifts)
            }
        })
        .collect();

    for (off, b, col_shifts) in cat_results {
        for (s, val) in b.into_iter().enumerate() {
            cat_class_logit_cal[off + s] = val;
        }
        for (cid, delta) in col_shifts {
            if cid < num_cols {
                global_col_logit_cal[cid] = delta;
            }
        }
    }

    // 2. Continuous targets: target conservation scales + threshold/interval column logit shifts
    let cont_results: Vec<(Option<(usize, f64)>, Vec<(usize, f64)>)> = (0..model
        .schema
        .cont_attr_indices
        .len())
        .into_par_iter()
        .map(|cont_pos| {
            let ai = model.schema.cont_attr_indices[cont_pos];
            let attr = &model.schema.attributes[ai];
            let head = &model.decoder.cont_heads[cont_pos];
            let dists: Vec<_> = (0..n_bank)
                .map(|i| head.eval_dist_f32(&prior_bank_phi_f32[i * h_dim..(i + 1) * h_dim]))
                .collect();

            let target_cal = attr.target_idx.and_then(|t_idx| {
                if t_idx < model.global_target_means.len() {
                    let mean_hat: f64 =
                        dists.iter().map(|d| d.unconditional_mean()).sum::<f64>() * inv_n;
                    let true_mean = model.global_target_means[t_idx] as f64;
                    if mean_hat > 1e-9 && true_mean > 0.0 {
                        Some((t_idx, (true_mean / mean_hat).clamp(0.5, 2.0)))
                    } else {
                        Some((t_idx, 1.0))
                    }
                } else {
                    None
                }
            });

            let mut col_shifts = Vec::with_capacity(attr.col_domains.len());
            let mut col_probs = vec![0.0f64; n_bank];
            for dom in &attr.col_domains {
                let cid = dom.col_id;
                if cid >= num_cols {
                    continue;
                }
                let tp = model.global_col_means[cid] as f64;
                if !(0.002..0.998).contains(&tp) {
                    col_shifts.push((cid, 0.0));
                    continue;
                }
                for (i, d) in dists.iter().enumerate() {
                    col_probs[i] = d.prob_domain(dom);
                }
                col_shifts.push((cid, solve_binary_logit_shift(&col_probs, tp)));
            }
            (target_cal, col_shifts)
        })
        .collect();

    for (t_cal, col_shifts) in cont_results {
        if let Some((t_idx, sc)) = t_cal {
            if t_idx < num_targets {
                global_target_cal[t_idx] = sc;
            }
        }
        for (cid, delta) in col_shifts {
            if cid < num_cols {
                global_col_logit_cal[cid] = delta;
            }
        }
    }

    (global_col_logit_cal, cat_class_logit_cal, global_target_cal)
}

/// Generate `n_points` stratified antithetic Latin Hypercube Gaussian base draws `z0 ~ N(0, tau^2 I)`.
/// Every coordinate has exact 1D stratification into `ceil(n_points/2)` bins + exact antithetic symmetry
/// (`z`, `-z`), zero high-dimensional lattice correlation, and unbiased prefix slices.
fn generate_antithetic_lhs_z0(n_points: usize, dz: usize, tau: f64, seed: u64) -> Vec<Vec<f64>> {
    let pairs = n_points.div_ceil(2).max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut half = vec![vec![0.0f64; dz]; pairs];
    let mut perm: Vec<usize> = (0..pairs).collect();
    let inv_p = 1.0 / (pairs as f64);

    for d in 0..dz {
        // Fisher-Yates shuffle for independent stratification per latent dimension
        for i in (1..pairs).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        for p in 0..pairs {
            let u = ((perm[p] as f64) + rng.gen_range(0.0..1.0)) * inv_p;
            let z = tau * norm_inv(u.clamp(1e-12, 1.0 - 1e-12));
            half[p][d] = z;
        }
    }

    let mut out = Vec::with_capacity(n_points);
    for z in half {
        let z_neg: Vec<f64> = z.iter().map(|&v| -v).collect();
        out.push(z);
        if out.len() < n_points {
            out.push(z_neg);
        }
    }
    out
}

fn systematic_resample(
    particles: &[Vec<f64>],
    weights: &[f64],
    w_sum: f64,
    out_n: usize,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(out_n);
    let step = w_sum / (out_n as f64);
    let u0 = rng.gen_range(0.0..step);
    let mut cum = weights[0];
    let mut j = 0usize;
    for i in 0..out_n {
        let target = u0 + (i as f64) * step;
        while cum < target && j + 1 < particles.len() {
            j += 1;
            cum += weights[j];
        }
        out.push(particles[j].clone());
    }
    out
}
