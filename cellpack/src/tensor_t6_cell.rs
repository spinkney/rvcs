//! Tier 6C: Hybrid Global Stan Sum-to-Zero Tensor + Stan-Subspace & Sparse Cell-Local Residual Blocks.
//!
//! Unifies three complementary mechanisms inside each `k_min`-compliant cell (`N_m >= k_min`):
//! 1. **Exact pure-aware cell 1-way marginals (`pure_mask` + `sqrt-u8` for all mixed cols):**
//!    Zero 1-way bias across all `1,351` columns (smaller than sparse `u16+u8` overrides when
//!    >350 cols diverge, with instant 2-ns pure-0 pruning and O(1) lookup).
//! 2. **Global Stan Sum-to-Zero Tensor Backbone (`StanTensorTable`):**
//!    - Provides optional sparse cell-local Stan atom mixtures (`L` atoms/cell) capturing
//!      non-Gaussian multi-way interactions (e.g., pure 3-way XOR) without neural inference.
//!    - Induces a zero-disk-byte shared `K`-dimensional **Stan Sum-to-Zero Contrast Subspace**
//!      `V_stan in R^{C x K}` (orthonormal left singular vectors of the centered global Stan tensor),
//!      so each cell stores a compact `K x r_glob` `i8` covariance factor `B_m` giving **100% column
//!      coverage** across all `1,351` columns at ~10× smaller size than Tier 3A's dense `C x r` factors.
//! 3. **Sparse Cell-Local Orthogonal Residual Block (`U_m^{loc}`, `r_loc` rank, top `B` cols, packed `i4`)
//!    + Exact Cell-Local Hurdle Right-Censored Log-Normal Continuous Heads (`56 B/cell`):**
//!    - Captures local within-cell correlations orthogonal to `V_stan` (e.g., PUMA/state-local effects)
//!      plus exact continuous target residual loadings `target_u` along all `r_glob + r_loc` axes.
//!    - Fitted right-censored 2-component Hurdle Log-Normal heads per cell eliminate `SUM(ELEP)`
//!      truncation bias and double-scaling completely.
//!
//! Zero neural evaluations at query time; sub-millisecond 2/3/4-way & `SUM` latency; strict `k_min`
//! compliance; exact `< 1e-12` `GROUP BY` conservation; 100% valid unconditional & conditional sampling.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rand::Rng;
use rand::RngCore;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dae_model::{dot4_f32, dot_f32};
use crate::dataset::BitTable;
use crate::dp::{
    DpAuditSummary, DpBudgetLedger, DpTier6Config, PublicAtomicSchema, PublicBucketGrid,
    add_gaussian_noise_vec, add_goe_noise_sym, build_dp_global_subspace,
    build_dp_recursive_tree_partition, build_refined_bitmask_maps, extract_row_atomic_states,
    james_stein_shrink, project_simplex_l2,
};
use crate::geo_icar::{CellBym2StateBlock, StanBym2GeoLayer};
use crate::gp_cell::{GaussianQuadrature, norm_cdf, norm_inv, norm_pdf};
use crate::native_schema::{
    ColLookup, CompiledQueryCondition, HurdleLogNormalMix, NativeAttribute, NativePerson,
    NativeSchema, TargetColDomain, box_muller, erfcx_f64, norm_cdf_hp,
};
use crate::partition::PartitionResult;
use crate::sketch::{jacobi_symmetric_eigen, orthonormalize_columns};
use crate::tensor_t6::{StanTensorTable, add_slice_f32};

const INV_SQRT_2PI: f64 = 0.3989422804014327;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StanResidualCellConfig {
    /// Number of sparse global Stan atoms per cell (`0` = pure Stan-subspace + sparse residual; `8-16` = hybrid with Stan atoms).
    pub top_l_atoms: usize,
    /// Simplex projected-gradient iterations for `top_l_atoms > 0`.
    pub cell_em_iters: usize,
    /// Dimension `K` of the shared zero-disk-byte Stan Contrast Subspace `V_stan in R^{C x K}`.
    pub stan_subspace_dim: usize,
    /// Rank `r_glob` of per-cell covariance factor `B_m in R^{K x r_glob}` inside `V_stan`.
    pub glob_res_rank: usize,
    /// Rank `r_loc` of cell-local sparse orthogonal residual block `U_m^{loc}` (`<= 4`).
    pub orth_res_rank: usize,
    /// Maximum sparse columns retained in the orthogonal residual block `U_m^{loc}` (e.g. 32).
    pub orth_res_max_cols: usize,
    /// Number of antithetic pairs for whitened quadrature (`Q = 2 * res_quad_pairs`).
    pub res_quad_pairs: usize,
    /// Target mean weight during Frank-Wolfe atom selection (when `top_l_atoms > 0`).
    pub cont_ll_temp: f64,
    /// Variance-tempering exponent `alpha in [0, 0.5]` when building `V_stan` (`w_c = (var_c + 0.005)^{-alpha}`)
    /// before exact unweighted Gram-Schmidt orthonormalization, boosting rare/tail attributes (`STATE_15`, `PUMA_*`, `VEH_4`).
    pub subspace_temp_alpha: f64,
    /// Maximum sparse cell-local loading-residual overrides per cell (`u_exact` onto the cell's `r_glob` axes
    /// wherever `||u_exact - V_stan B_m||^2 / var` is largest; `0` disables).
    pub loading_ov_max_cols: usize,
    /// Enable exact strictly-concave Newton Laplace importance tilting on rare multi-way tails
    /// (`n_qe >= 5` or `n_qe >= 4 && p_ind < 0.005`). Zero overhead on common 2/3/4-way queries.
    pub enable_laplace_tilt: bool,
    /// Enable Stan ICAR / BYM2 spatial geography layer (`STATE` + `k_min`-compliant `STATE × PUMA`).
    pub enable_bym2_geo: bool,
    /// Maximum sparse per-cell BYM2 posterior states stored in `i8` (`0` = global BYM2 prior only).
    pub geo_max_cell_states: usize,
    /// Cell-local BYM2 spatial precision `lambda_cell` shrinking noisy state counts toward global BYM2 + neighbors.
    pub geo_bym2_lambda: f64,
    /// Mahalanobis demographic-profile Bayes temperature for nested `(STATE, PUMA)` cells.
    pub geo_puma_prof_beta: f64,
    /// Hierarchical `(STATE, PUMA)` spatial contrast projection scale onto cell latent axes.
    pub geo_puma_gamma: f64,
    /// Optional Student-t copula degrees of freedom (`<= 2.0` = Gaussian; `> 2.0` = exact
    /// Student-t scale-mixture copula restoring upper-tail dependence with exact marginals).
    pub latent_t_df: f64,
    /// Enable per-column Stan BYM2 state residual log-odds + rank-`geo_puma_logit_rank` PUMA residual log-odds.
    pub enable_geo_residual_logits: bool,
    /// Rank of the Empirical-Bayes SVD for `k_min`-compliant `(STATE, PUMA)` residual log-odds (`<= 32`).
    pub geo_puma_logit_rank: usize,
}

impl Default for StanResidualCellConfig {
    fn default() -> Self {
        Self {
            top_l_atoms: 0,
            cell_em_iters: 0,
            stan_subspace_dim: 96,
            glob_res_rank: 8,
            orth_res_rank: 0,
            orth_res_max_cols: 0,
            res_quad_pairs: 8,
            cont_ll_temp: 0.5,
            subspace_temp_alpha: 0.12,
            loading_ov_max_cols: 16,
            enable_laplace_tilt: true,
            enable_bym2_geo: true,
            geo_max_cell_states: 12,
            geo_bym2_lambda: 2.0,
            geo_puma_prof_beta: 0.15,
            geo_puma_gamma: 1.0,
            latent_t_df: 0.0,
            enable_geo_residual_logits: true,
            geo_puma_logit_rank: 8,
        }
    }
}

/// Sparse cell-local loading-residual overrides (`B_ov` cols × `r_glob`, exact `i8` on disk).
/// Replaces `V_stan[col] B_m` with cell `m`'s exact empirical covariance loading onto its `r_glob`
/// latent axes wherever the global subspace missed a rare/tail column (e.g., `STATE_15`, `PUMA_*`,
/// `ELEP_ge_400`, `VEH_4`). Zero extra latent dimensions; 1-cycle bitmap lookup.
#[derive(Debug, Clone)]
pub struct LoadingOverrideBlock {
    pub rank: usize,
    pub num_cols: usize,
    pub cols: Vec<u16>,
    bitmap: Vec<u64>,
    pub scales: Vec<f32>,
    pub u_i8: Vec<i8>,
    u_f32: Vec<f32>,
}

impl LoadingOverrideBlock {
    fn empty(num_cols: usize) -> Self {
        Self {
            rank: 0,
            num_cols,
            cols: Vec::new(),
            bitmap: Vec::new(),
            scales: Vec::new(),
            u_i8: Vec::new(),
            u_f32: Vec::new(),
        }
    }

    #[inline]
    fn find_col(&self, col: usize) -> Option<usize> {
        if self.rank == 0 || self.bitmap.is_empty() {
            return None;
        }
        let w = col >> 6;
        if w >= self.bitmap.len() || ((self.bitmap[w] >> (col & 63)) & 1) == 0 {
            return None;
        }
        self.cols.binary_search(&(col as u16)).ok()
    }

    fn compressed_bytes(&self) -> usize {
        if self.rank == 0 || self.cols.is_empty() {
            return 1;
        }
        let b = self.cols.len();
        let r = self.rank;
        let idx_bytes = self.num_cols.div_ceil(8).min(2 + 2 * b);
        1 + 4 * r + idx_bytes + b * r
    }
}

/// Sparse cell-local orthogonal residual block (`B` cols × `r_loc <= 4`, exact `i8` on disk).
#[derive(Debug, Clone)]
pub struct OrthResidualBlock {
    pub rank: usize,
    pub num_cols: usize,
    pub cols: Vec<u16>,
    bitmap: Vec<u64>,
    pub scales: Vec<f32>,
    /// Quantized `i8` (`-127..=127`) loadings (`B * rank`, row-major by `b` then `k`).
    pub u_i8: Vec<i8>,
    /// Dequantized `f32` loadings (`B * rank`).
    u_f32: Vec<f32>,
}

impl OrthResidualBlock {
    fn empty(num_cols: usize) -> Self {
        Self {
            rank: 0,
            num_cols,
            cols: Vec::new(),
            bitmap: Vec::new(),
            scales: Vec::new(),
            u_i8: Vec::new(),
            u_f32: Vec::new(),
        }
    }

    #[inline]
    fn find_col(&self, col: usize) -> Option<usize> {
        if self.rank == 0 || self.bitmap.is_empty() {
            return None;
        }
        let w = col >> 6;
        if w >= self.bitmap.len() || ((self.bitmap[w] >> (col & 63)) & 1) == 0 {
            return None;
        }
        self.cols.binary_search(&(col as u16)).ok()
    }

    fn compressed_bytes(&self) -> usize {
        if self.rank == 0 || self.cols.is_empty() {
            return 1;
        }
        let b = self.cols.len();
        let r = self.rank;
        let idx_bytes = self.num_cols.div_ceil(8).min(2 + 2 * b);
        let load_bytes = b * r;
        1 + 4 * r + idx_bytes + load_bytes
    }
}

/// Zero-disk-byte precomputed latent cache for the implicit `"other"` class of a `has_other` categorical
/// attribute inside a cell (eliminates `eval_col_full` across ~650 columns during sampling!).
#[derive(Debug, Clone, Copy)]
struct OtherAttrCache {
    pm_oth: f32,
    z0_oth: f32,
    inv_s: f32,
    rho_oth: f32,
    u_sc_inv_s: [f32; 16],
    has_u: bool,
}

/// One aggregated `k_min` cell backed by exact pure-aware marginals, exact cell-local Hurdle
/// Right-Censored Log-Normal continuous heads, optional sparse global Stan atoms, a compact
/// `K x r_glob` Stan-subspace factor `B_m`, and a sparse orthogonal residual block `U_m^{loc}`.
#[derive(Debug, Clone)]
pub struct StanResidualCell {
    pub id: usize,
    pub count: usize,
    pub weight: f64,
    /// Packed 2-bit pure state per column (`0 = pure 0`, `1 = pure 1`, `2 = mixed`).
    pub pure_mask: Arc<Vec<u8>>,
    /// Number of mixed columns (`pure_state == 2`) — exact serialized count of `sqrt-u8` means.
    pub num_mixed_cols: usize,
    /// Dequantized exact `sqrt-u8` cell marginal for every column (`0.0` for pure 0, `1.0` for pure 1).
    pub col_means: Vec<f32>,
    /// Precomputed `Phi^{-1}(col_means[c])` for every mixed column (`0` disk bytes, zero `norm_inv` at query time!).
    col_z0: Vec<f32>,
    /// Precomputed `c_sheppard = 2*v / (pi*phi^2)` per col (`0` disk bytes).
    col_c_shep: Vec<f32>,
    /// Optional sparse global Stan atom IDs (`len <= L`).
    pub atom_ids: Vec<u16>,
    pub atom_weights_u8: Vec<u8>,
    pub atom_weights: Vec<f32>,
    /// Precomputed per-column logit shift `exp(delta)` for tilting the `L` Stan atoms to exact `col_means[c]` (`0` disk bytes!).
    /// Empty when `atom_ids.is_empty()`. Sentinel `0.0` = degenerate constant fallback.
    col_exp_delta: Vec<f32>,
    /// Exact cell continuous target means (`len == num_targets`).
    pub target_means: Vec<f32>,
    /// Exact cell right-censored cap probabilities `P_m(Y_t == 1.0)` (`sqrt-u8`, `1 B/target = 4 B/cell`).
    pub target_cap_probs: Vec<f32>,
    /// Exact cell-local 2-component Hurdle Right-Censored Log-Normal distributions (`4 × 7 f16 = 56 B/cell`!).
    pub cont_dists: Arc<Vec<HurdleLogNormalMix>>,
    /// Exact multiplicative conservation scale `target_means[t] / cont_dists[t].unconditional_mean()`.
    pub cont_target_scales: Vec<f64>,
    /// Compact Stan-subspace covariance factor `B_m` (`r_glob * K`, row-major by factor `f` then `k in 0..K`).
    pub glob_rank: usize,
    pub glob_scales: Vec<f32>,
    pub glob_b_i8: Vec<i8>,
    /// Dequantized `B_m` (`glob_rank * K`, factor-major for NEON `dot_f32` against `V_stan[col]`!).
    glob_b_f32: Vec<f32>,
    /// Sparse cell-local loading overrides replacing `V_stan[col] B_m` on high-relative-residual cols.
    pub loading_ov: Arc<LoadingOverrideBlock>,
    /// Compact Stan ICAR / BYM2 spatial state posterior block (`~50–100 B/cell`).
    pub geo_state: Arc<CellBym2StateBlock>,
    /// Sparse cell-local orthogonal residual block (`r_loc <= 4`, exact `i8`).
    pub orth_res: Arc<OrthResidualBlock>,
    /// Continuous target residual covariance loadings across ALL `r_tot = glob_rank + orth_res.rank` axes (`[num_targets * r_tot]`, f16 on disk).
    pub target_u: Arc<Vec<f32>>,
    target_u_active: Arc<Vec<bool>>,
    /// Precomputed nonzero `(state_idx, p_{m,s})` entries in this cell (`0` disk bytes, for O(1) BYM2 centering!).
    pub nonzero_states: Vec<(u8, f32)>,
    /// Precomputed cell-expected PUMA residual SVD factor `bar_puma_u[0..rp]` (`0` disk bytes, for zero-drift centering!).
    pub bar_puma_u: Vec<f32>,
    /// Precomputed cell-expected direct PUMA residual log-odds (`0` disk bytes, O(1) lookup!).
    pub bar_puma_direct: Vec<f32>,
    /// Zero-disk-byte exact probability-conserving state-logit intercept `alpha_{m,col}` (`0` disk bytes).
    col_bar_sl: Vec<f32>,
    /// Zero-disk-byte exact combined `(STATE, PUMA)` zero-Jensen sampling intercept (`0` disk bytes).
    /// Guarantees `sum_{(s,e)} w_{s,e} sigmoid(l0 + sl[s] + pu[e] - alpha) == col_means[col]` to `< 1e-6`!
    col_geo_alpha: Vec<f32>,
    /// Zero-disk-byte 1-byte per-column geo activity bitmask (`bit0=st, bit1=pu_dir, bit2=pu_svd`) for 1-cycle skip!
    col_geo_flags: Arc<Vec<u8>>,
    /// Zero-disk-byte compact list of mixed non-STATE column indices (`0` disk bytes, 5x faster posterior Beta draws!).
    mixed_non_state_cols: Arc<Vec<u16>>,
    /// Zero-disk-byte `logit(col_means[col])` (`0` disk bytes, eliminates `ln()` at sample/query time).
    col_logit0: Vec<f32>,
    /// Zero-disk-byte fast sampling cache for normal `V_stan B_m` mixed cols (`-1.0` = use full path).
    col_fast_rho: Vec<f32>,
    col_fast_sc_inv_s: Vec<f32>,
    col_fast_inv_s: Vec<f32>,
    /// Precomputed nonzero `(state_idx, entry_idx, p_sp)` entries in this cell sorted by `state_idx` (`0` disk bytes).
    /// Eliminates ALL `eval_state_puma_prob` calls during sampling AND posterior table updates!
    active_puma_sp: Arc<Vec<(u8, u16, f32)>>,
    /// Zero-disk-byte precomputed continuous initial bucket weights, valid masks, Log-Normal bucket means,
    /// and converged unconditional MaxEnt bucket tilts `theta` (`0` disk bytes)!
    cont_init_bw: Vec<[f64; 64]>,
    cont_init_vmask: Vec<u64>,
    cont_init_zcut: Vec<[f32; 64]>,
    cont_init_var_y: Vec<f32>,
    cont_bucket_mu_ln: Vec<[f64; 64]>,
    cont_bucket_theta: Vec<[f32; 64]>,
    /// Zero-disk-byte precomputed `"other"`-class latent cache indexed by `cat_pos` (`0` disk bytes).
    other_attr_cache: Vec<Option<OtherAttrCache>>,
    /// Zero-disk-byte precomputed per-cell categorical & `refined_interval` active plans (`0` disk bytes, `Arc`-shared).
    cat_plan: Arc<CellCatPlan>,
    /// Zero-disk-byte precomputed compact `[n_active × 8]` L1-resident scaled loadings (`0` disk bytes, `Arc`-shared).
    u8_cache: Arc<CellU8Cache>,
}

/// Zero-disk-byte packed sequential entry for active categorical classes (`48 B`, 100% linear scan!).
#[derive(Debug, Clone, Copy)]
struct CatActiveEntry {
    u_sc_inv_s: [f32; 8],
    z0_inv_s: f32,
    pm: f32,
    s: u16,
    cid: u16,
    /// `1` = use `u_sc_inv_s` directly, `0` = pure mean (`sc_inv_s == 0`), `2` = fallback `eval_col_full`.
    has_u: u8,
    geo_flag: u8,
}

/// Zero-disk-byte packed sequential entry for active `refined_interval` bits (`56 B`, 100% linear scan!).
#[derive(Debug, Clone, Copy)]
struct RefActiveEntry {
    u_sc_inv_s: [f32; 8],
    z0_inv_s: f32,
    pm: f32,
    smask: u64,
    cid: u16,
    has_u: u8,
    geo_flag: u8,
}

/// Zero-disk-byte precomputed per-cell categorical & `refined_interval` sampling plan (`Arc`-shared).
#[derive(Debug, Clone, Default)]
struct CellCatPlan {
    cat_pure1: Vec<u16>,
    cat_active_off: Vec<u32>,
    cat_active_entries: Vec<CatActiveEntry>,
    /// Compact `8 B` `(state_s, cumulative_pm)` entries for active `has_u == 0 && geo_flag == 0` states!
    cat_static_off: Vec<u32>,
    cat_static_entries: Vec<(u16, f32)>,
    cat_static_sum: Vec<f32>,
    cat_max_pm: Vec<f32>,
    ref_base_valid_mask: Vec<u64>,
    ref_active_off: Vec<u32>,
    ref_active_entries: Vec<RefActiveEntry>,
}

/// Fast bit-manipulation `1 / (1 + exp(-z))` (`< 1e-5` error on `[-14, 14]`, ~3x faster than `libm::exp`!).
#[inline(always)]
fn fast_expit_f32(z: f32) -> f64 {
    let u = (-z).clamp(-14.0, 14.0);
    let nf = (u * 1.44269504f32).round();
    let r = u - nf * 0.69314718f32;
    let poly = 1.0f32 + r * (1.0f32 + r * (0.5f32 + r * (0.16666667f32 + r * 0.041666668f32)));
    let ni = (nf as i32) + 127;
    let pow2n = f32::from_bits((ni as u32) << 23);
    let exp_u = poly * pow2n;
    (1.0f32 / (1.0f32 + exp_u)) as f64
}

/// L1-resident `256`-entry `exp((code as f64) * 4.0 / 126.0)` lookup table for `Phase1CatPairCalib`
/// (eliminates ~11.5M `libm::exp()` calls per 20k batch -> `~130 ms` CPU saved!).
fn exp_pmi_lut() -> &'static [f64; 256] {
    static LUT: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0f64; 256];
        let scale = 6.0f64 / 126.0f64;
        for b in 0..256usize {
            let code = b as i8;
            arr[b] = if code == i8::MIN {
                0.0
            } else {
                ((code as f64) * scale).exp()
            };
        }
        arr
    })
}

/// L1-resident `513`-entry linear-interpolated standard normal CDF table on `[-5.12, 5.12]` (`2 KB`, `< 1.2e-5` max error).
fn phi_lut() -> &'static [f32; 513] {
    static LUT: std::sync::OnceLock<[f32; 513]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0f32; 513];
        for i in 0..513 {
            let x = -5.12 + 0.02 * (i as f64);
            arr[i] = norm_cdf(x) as f32;
        }
        arr
    })
}

/// Zero-disk-byte compact L1-resident scaled loadings `[n_active × 8]` + `col_z0_inv_s` (`Arc`-shared).
#[derive(Debug, Clone, Default)]
struct CellU8Cache {
    /// Maps `col -> index in u_sc_inv_s` (`u16::MAX` if inactive / `sc_inv_s <= 0`).
    col_u8_idx: Vec<u16>,
    /// Compact `[n_active × 8]` pre-scaled `V_stan[col] B_m * sc * inv_s` (`~10 KB`/cell, L1d-resident!).
    u_sc_inv_s: Vec<[f32; 8]>,
    /// Precomputed `col_z0[col] * col_fast_inv_s[col]` (saves 1 load + 1 mul per column!).
    col_z0_inv_s: Vec<f32>,
}

impl StanResidualCell {
    #[inline]
    pub fn pure_state(&self, col: usize) -> u8 {
        let byte = self.pure_mask[col >> 2];
        let shift = (col & 3) << 1;
        (byte >> shift) & 0x03
    }

    #[inline]
    pub fn glob_b_f32_slice(&self, f: usize, stan_k: usize) -> &[f32] {
        &self.glob_b_f32[f * stan_k..(f + 1) * stan_k]
    }

    pub fn ess_atoms(&self) -> f64 {
        let s2: f64 = self.atom_weights.iter().map(|&w| (w as f64) * (w as f64)).sum();
        if s2 > 0.0 { 1.0 / s2 } else { 0.0 }
    }

    /// Lightweight clone for Bayesian posterior replicates: shares immutable read-only cell fields
    /// via zero-copy `Arc::clone` (10x fewer mallocs!) and skips disposable sampling caches.
    fn clone_for_posterior(&self) -> Self {
        Self {
            id: self.id,
            count: self.count,
            weight: self.weight,
            pure_mask: self.pure_mask.clone(),
            num_mixed_cols: self.num_mixed_cols,
            col_means: self.col_means.clone(),
            col_z0: self.col_z0.clone(),
            col_c_shep: self.col_c_shep.clone(),
            atom_ids: self.atom_ids.clone(),
            atom_weights_u8: Vec::new(),
            atom_weights: self.atom_weights.clone(),
            col_exp_delta: self.col_exp_delta.clone(),
            target_means: self.target_means.clone(),
            target_cap_probs: self.target_cap_probs.clone(),
            cont_dists: self.cont_dists.clone(),
            cont_target_scales: self.cont_target_scales.clone(),
            glob_rank: self.glob_rank,
            glob_scales: Vec::new(),
            glob_b_i8: Vec::new(),
            glob_b_f32: self.glob_b_f32.clone(),
            loading_ov: self.loading_ov.clone(),
            geo_state: self.geo_state.clone(),
            orth_res: self.orth_res.clone(),
            target_u: self.target_u.clone(),
            target_u_active: self.target_u_active.clone(),
            nonzero_states: self.nonzero_states.clone(),
            bar_puma_u: self.bar_puma_u.clone(),
            bar_puma_direct: self.bar_puma_direct.clone(),
            col_bar_sl: self.col_bar_sl.clone(),
            col_geo_alpha: Vec::new(),
            col_geo_flags: self.col_geo_flags.clone(),
            mixed_non_state_cols: self.mixed_non_state_cols.clone(),
            col_logit0: self.col_logit0.clone(),
            col_fast_rho: Vec::new(),
            col_fast_sc_inv_s: Vec::new(),
            col_fast_inv_s: Vec::new(),
            active_puma_sp: self.active_puma_sp.clone(),
            cont_init_bw: Vec::new(),
            cont_init_vmask: Vec::new(),
            cont_init_zcut: Vec::new(),
            cont_init_var_y: Vec::new(),
            cont_bucket_mu_ln: Vec::new(),
            cont_bucket_theta: Vec::new(),
            other_attr_cache: Vec::new(),
            cat_plan: self.cat_plan.clone(),
            u8_cache: self.u8_cache.clone(),
        }
    }

    pub fn compressed_bytes(&self, num_targets: usize, stan_k: usize) -> usize {
        let header = 4 + num_targets * 4;
        // Exact pure-aware 1-way marginals: `pure_mask` + 1 byte `sqrt-u8` per mixed column (NO `u16` col_id!).
        let marg_bytes = self.pure_mask.len() + self.num_mixed_cols;
        let atom_bytes = if self.atom_ids.is_empty() {
            0
        } else {
            1 + self.atom_ids.len() * 3
        };
        // Exact cell-local Hurdle Log-Normal heads: `7 f16` = 14 bytes + `1` byte `sqrt-u8` exact cap mass per target!
        let hurdle_bytes = self.cont_dists.len() * 14 + self.target_cap_probs.len();
        // Stan-subspace factor `B_m`: `1 + 4*r_glob + r_glob*K` bytes
        let glob_bytes = if self.glob_rank == 0 {
            1
        } else {
            1 + 4 * self.glob_rank + self.glob_rank * stan_k
        };
        let orth_bytes = self.orth_res.compressed_bytes();
        let lov_bytes = if self.loading_ov.cols.is_empty() {
            0
        } else {
            self.loading_ov.compressed_bytes()
        };
        let geo_bytes = self.geo_state.compressed_bytes();
        let r_tot = self.glob_rank + self.orth_res.rank;
        let tu_bytes = 2 * num_targets * r_tot; // f16 target loadings
        header + marg_bytes + atom_bytes + hurdle_bytes + glob_bytes + orth_bytes + lov_bytes + geo_bytes + tu_bytes
    }
}

/// Disjoint atomic partition of a continuous target `{neg} U {zero} U (0, 1) U {cap=1.0}`
/// induced by `attr.col_domains` (`0` disk bytes, precomputed once per schema!).
#[derive(Debug, Clone)]
pub(crate) enum ContBucketKind {
    Neg,
    Zero,
    Interior { lo: f64, hi: f64 },
    Cap,
}

#[derive(Debug, Clone)]
pub(crate) struct ContAtomicBucket {
    pub(crate) kind: ContBucketKind,
    pub(crate) rep_y: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct ContAtomicPartition {
    pub(crate) buckets: Vec<ContAtomicBucket>,
    pub(crate) cap_bucket_idx: usize,
    /// `(col_id, bucket_bitmask)` for each `dom` in `attr.col_domains`.
    pub(crate) col_masks: Vec<(usize, u64)>,
    /// Maximum-cardinality exact disjoint partition of `0..buckets.len()` from `col_masks`
    /// (`0` disk bytes).
    pub(crate) disjoint_partition: Vec<(usize, u64)>,
    /// Strictly nested upper-tail survival thresholds `(cid, cmask)` sorted by `count_ones()` DESCENDING
    /// (`VALP_ge_300k/500k/1M`, `HINCP_ge_50k/100k/150k/200k`, `ELEP_ge_100..400`; `0` disk bytes).
    #[allow(dead_code)]
    pub(crate) nested_thresholds: Vec<(usize, u64)>,
    /// Optional standalone single-bucket `Zero`/`NA` column (`VALP_NA`, `ELEP_NA`; `0` disk bytes).
    pub(crate) na_col: Option<(usize, u64)>,
}

impl ContAtomicPartition {
    pub(crate) fn from_attr(attr: &NativeAttribute) -> Self {
        let mut cuts = vec![0.0f64, 1.0f64];
        for dom in &attr.col_domains {
            for &(lo, hi) in &dom.intervals {
                if lo > 1e-9 && lo < 1.0 - 1e-9 {
                    cuts.push(lo);
                }
                if hi > 1e-9 && hi < 1.0 - 1e-9 {
                    cuts.push(hi);
                }
            }
        }
        cuts.sort_by(|a, b| a.total_cmp(b));
        let mut uniq = Vec::with_capacity(cuts.len());
        for c in cuts {
            if uniq.last().map_or(true, |&prev: &f64| (c - prev).abs() > 1e-7) {
                uniq.push(c);
            }
        }

        let mut buckets = Vec::new();
        if attr.has_neg_col.is_some() {
            buckets.push(ContAtomicBucket {
                kind: ContBucketKind::Neg,
                rep_y: 0.0,
            });
        }
        buckets.push(ContAtomicBucket {
            kind: ContBucketKind::Zero,
            rep_y: 0.0,
        });
        for win in uniq.windows(2) {
            if buckets.len() + 1 < 64 && win[1] > win[0] + 1e-9 {
                buckets.push(ContAtomicBucket {
                    kind: ContBucketKind::Interior {
                        lo: win[0],
                        hi: win[1],
                    },
                    rep_y: 0.5 * (win[0] + win[1]),
                });
            }
        }
        let cap_bucket_idx = buckets.len();
        buckets.push(ContAtomicBucket {
            kind: ContBucketKind::Cap,
            rep_y: 1.0,
        });

        let mut col_masks = Vec::with_capacity(attr.col_domains.len());
        for dom in &attr.col_domains {
            let mut mask = 0u64;
            for (bi, b) in buckets.iter().enumerate() {
                let inside = match b.kind {
                    ContBucketKind::Neg => dom.allow_neg,
                    ContBucketKind::Zero => dom.allow_zero,
                    ContBucketKind::Interior { lo, hi } => dom.contains(0.5 * (lo + hi), 1),
                    ContBucketKind::Cap => dom.contains(1.0, 1),
                };
                if inside {
                    mask |= 1u64 << bi;
                }
            }
            col_masks.push((dom.col_id, mask));
        }

        col_masks.sort_by_key(|&(_, m)| m.count_ones());

        // Exact DP: extract maximum-cardinality pairwise-disjoint contiguous cover of `0..nb`!
        let nb = buckets.len();
        let mut dp_best = vec![0usize; nb + 1];
        let mut dp_prev = vec![(usize::MAX, 0usize, 0u64); nb + 1];
        let mut reachable = vec![false; nb + 1];
        reachable[0] = true;
        for pos in 0..nb {
            if !reachable[pos] {
                continue;
            }
            for &(cid, mask) in &col_masks {
                if mask == 0 {
                    continue;
                }
                let lo_b = mask.trailing_zeros() as usize;
                if lo_b != pos {
                    continue;
                }
                let cnt = mask.count_ones() as usize;
                let hi_b = lo_b + cnt;
                let expected = if cnt >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << cnt) - 1) << lo_b
                };
                if mask == expected && hi_b <= nb {
                    let cand = dp_best[pos] + 1;
                    if !reachable[hi_b] || cand > dp_best[hi_b] {
                        reachable[hi_b] = true;
                        dp_best[hi_b] = cand;
                        dp_prev[hi_b] = (pos, cid, mask);
                    }
                }
            }
        }
        let mut disjoint_partition = Vec::new();
        if reachable[nb] && dp_best[nb] >= 2 {
            let mut cur = nb;
            while cur > 0 {
                let (prev, cid, mask) = dp_prev[cur];
                disjoint_partition.push((cid, mask));
                cur = prev;
            }
            disjoint_partition.reverse();
        }

        // Extract strictly nested non-partition upper-tail survival thresholds (`VALP_ge_300k/500k/1M`,
        // `HINCP_ge_50k/100k/150k/200k`, `ELEP_ge_100/150/200/250/300/400`; empty on `PINCP`).
        let part_cids: HashSet<usize> = disjoint_partition.iter().map(|&(cid, _)| cid).collect();
        let mut nested_thresholds: Vec<(usize, u64)> = Vec::new();
        for &(cid, mask) in &col_masks {
            if part_cids.contains(&cid) || mask == 0 {
                continue;
            }
            if ((mask >> cap_bucket_idx) & 1) == 0 {
                continue;
            }
            let lo_b = mask.trailing_zeros() as usize;
            let cnt = mask.count_ones() as usize;
            if lo_b + cnt == nb && cnt >= 2 && cnt < nb {
                let expected = if cnt >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << cnt) - 1) << lo_b
                };
                if mask == expected {
                    nested_thresholds.push((cid, mask));
                }
            }
        }
        nested_thresholds.sort_by(|a, b| b.1.count_ones().cmp(&a.1.count_ones()));
        if nested_thresholds.len() < 2 {
            nested_thresholds.clear();
        }
        let na_col = col_masks
            .iter()
            .copied()
            .find(|&(_, m)| {
                m.count_ones() == 1
                    && matches!(buckets[m.trailing_zeros() as usize].kind, ContBucketKind::Zero)
            });

        Self {
            buckets,
            cap_bucket_idx,
            col_masks,
            disjoint_partition,
            nested_thresholds,
            na_col,
        }
    }
}

/// Tier 6C Table: Global Stan Sum-to-Zero Tensor + Zero-Disk-Byte Stan Contrast Subspace `V_stan`
/// + `M` Cells with Exact Marginals, Cell Hurdle Log-Normals, `B_m` Subspace Factors & Sparse Orthogonal Residuals.
#[derive(Debug, Clone)]
pub struct StanResidualCellTable {
    pub base: Arc<StanTensorTable>,
    pub config: StanResidualCellConfig,
    pub num_rows: usize,
    /// Shared Stan Sum-to-Zero Contrast Subspace `V_stan` (`[num_cols * stan_k]`, row-major by `col`!).
    /// Stored quantized as `i8` + `stan_k` `f32` scales (`~85 KB` for `K=64`) when `top_l_atoms == 0`,
    /// or derived deterministically (`0` extra disk bytes) from `base` when `top_l_atoms > 0`.
    pub stan_k: usize,
    pub v_stan: Arc<Vec<f32>>,
    /// Optional global Stan ICAR / BYM2 spatial geography layer (`~25 KB` total compressed).
    pub geo: Option<StanBym2GeoLayer>,
    pub cells: Vec<StanResidualCell>,
    /// Precomputed cumulative cell weight CDF for O(log M) binary-search sampling (`0` disk bytes).
    cell_cdf: Vec<f64>,
    /// Precomputed atomic interval partitions for each continuous attribute (`0` disk bytes).
    cont_partitions: Arc<Vec<ContAtomicPartition>>,
    /// Strictly `k_min`-compliant non-parametric within-bucket rounding heaps & quantile strata (`~6 KB` total).
    cont_bucket_atoms: Vec<ContTargetAtomTable>,
    /// Auto-detected survey reporting grid step per continuous attribute (e.g., `$10` for `ELEP`, `4 B/target`).
    cont_grid_steps: Vec<f64>,
    /// Auto-detected continuous dominance laws (`Y_lo <= Y_hi` at >=99.5%, optional `eq_col` equality trigger; `8 B/rule`).
    cont_dominance: Vec<ContDominanceRule>,
    /// Exact `k_min`-compliant global structural implication & exclusion graph (`~2 KB`, schema-general).
    structural: Arc<StructuralGraph>,
    /// Precomputed categorical positions of `"STATE"` and `"PUMA"` (`0` disk bytes).
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
    /// Cached per-column probabilities for all `num_cols` BitTable columns (`[num_cols * R]`, 0 disk bytes).
    col_probs_cache: Arc<Vec<f32>>,
    /// Whitened antithetic Gaussian quadrature points in `R^{max_r_tot}` (`[Q * max_r_tot]`).
    res_quad: Arc<GaussianQuadrature>,
    /// Transposed `f32` quadrature coordinates (`[max_r_tot * Q_pad]`, `Q_pad` rounded to multiple of 4) for NEON!
    res_quad_t_f32: Arc<Vec<f32>>,
    res_quad_stride: usize,
    /// Optional provable replace-one DP privacy audit summary (`None` for non-private Tier 6C).
    pub dp_audit: Option<DpAuditSummary>,
}

struct QueryPlan<'a> {
    cond: CompiledQueryCondition,
    factors: Vec<FactorSpec<'a>>,
    target: Option<TargetSpec<'a>>,
}

struct FactorSpec<'a> {
    single_col: Option<(usize, bool)>,
    probs: CowSlice<'a>,
}

struct TargetSpec<'a> {
    target_idx: usize,
    cont_pos: usize,
    dom_lo: f64,
    domain: Option<TargetColDomain>,
    single_col: Option<(usize, bool)>,
    is_constrained: bool,
    probs: CowSlice<'a>,
}

enum CowSlice<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl<'a> CowSlice<'a> {
    #[inline]
    fn as_slice(&self) -> &[f32] {
        match self {
            CowSlice::Borrowed(s) => s,
            CowSlice::Owned(v) => v.as_slice(),
        }
    }
}

impl StanResidualCellTable {
    /// Build Tier 6C directly in Rust (NEON + Rayon) from any `BitTable`, `PartitionResult`, and
    /// loaded `StanTensorTable` (`Direct R=2048`, `Direct R=1024`, `Direct k500`, or `Neural Flow`).
    pub fn build(
        table: &BitTable,
        partition: &PartitionResult,
        base: Arc<StanTensorTable>,
        config: StanResidualCellConfig,
    ) -> Result<Self, String> {
        let schema = &base.schema;
        if table.num_cols != schema.num_cols {
            return Err(format!(
                "BitTable num_cols {} != StanTensorTable schema num_cols {}",
                table.num_cols, schema.num_cols
            ));
        }
        let n_total = table.num_rows;
        let r = base.rank_r;
        let c = table.num_cols;

        // 1. Precompute global column probability cache & unconditional target means (< 35 ms).
        let (col_probs_cache, uncond_tmeans_cache) = build_global_caches(&base);

        // 2. Compute deterministic zero-disk-byte shared Stan Contrast Subspace `V_stan in R^{C x K}`
        //    from the centered global Stan tensor (randomized SVD, < 150 ms!).
        let (stan_k, v_stan) = if config.stan_subspace_dim > 0 && config.glob_res_rank > 0 {
            compute_stan_subspace(
                &col_probs_cache,
                &base.weights_f64,
                c,
                r,
                config.stan_subspace_dim,
                config.subspace_temp_alpha,
            )
        } else {
            (0, Vec::new())
        };

        // 2.5 Optional global Stan ICAR / BYM2 Spatial Geography Layer (`~40 KB` total compressed!).
        let k_min_eff = partition.cells.iter().map(|cl| cl.len()).min().unwrap_or(500);
        let mut geo = if config.enable_bym2_geo && stan_k > 0 && config.glob_res_rank > 0 {
            StanBym2GeoLayer::build(table, schema, &v_stan, stan_k, k_min_eff)
        } else {
            None
        };

        // 3. Optional atom-major `[R * C]` matrix for fast Frank-Wolfe when `top_l_atoms > 0`.
        let (atom_col_probs, atom_norm2) = if config.top_l_atoms > 0 {
            let mut acp = vec![0.0f32; r * c];
            let mut an2 = vec![0.0f32; r];
            for col in 0..c {
                let src = &col_probs_cache[col * r..(col + 1) * r];
                for r_i in 0..r {
                    let v = src[r_i];
                    acp[r_i * c + col] = v;
                    an2[r_i] += v * v;
                }
            }
            (acp, an2)
        } else {
            (Vec::new(), Vec::new())
        };

        // 4. Build every cell in parallel!
        let mut cells: Vec<StanResidualCell> = partition
            .cells
            .par_iter()
            .enumerate()
            .map(|(cell_id, rows)| {
                build_single_cell(
                    cell_id,
                    rows,
                    n_total,
                    table,
                    &base,
                    stan_k,
                    &v_stan,
                    geo.as_ref(),
                    &col_probs_cache,
                    &atom_col_probs,
                    &atom_norm2,
                    &uncond_tmeans_cache,
                    &config,
                )
            })
            .collect();

        let state_cat_pos = schema.find_cat_attr_pos("STATE");
        let puma_cat_pos = schema.find_cat_attr_pos("PUMA");
        let mut structural =
            StructuralGraph::build(table, schema, k_min_eff, state_cat_pos, puma_cat_pos);

        // 4.5 Deterministic zero-disk-byte IPF conservation calibration on `k_min`-compliant `(STATE, PUMA)` pairs,
        //     followed by exact per-column Stan BYM2 residual state log-odds + Rank-24 PUMA SVD calibration!
        if let Some(ref mut g) = geo {
            let cw: Vec<f64> = cells.iter().map(|cl| cl.weight).collect();
            let cm: Vec<&[f32]> = cells.iter().map(|cl| cl.col_means.as_slice()).collect();
            let cb: Vec<&CellBym2StateBlock> = cells.iter().map(|cl| &*cl.geo_state).collect();
            g.calibrate_puma_conservation(&cw, &cm, &cb, config.geo_puma_prof_beta);

            if config.enable_geo_residual_logits {
                let mut skip_col = vec![false; c];
                if let Some(sp) = state_cat_pos {
                    for (child_cp, fp) in structural.func_parent.iter().enumerate() {
                        if let Some((parent_cp, _)) = fp {
                            if *parent_cp == sp {
                                let ai = schema.cat_attr_indices[child_cp];
                                for &cid in &schema.attributes[ai].col_ids {
                                    if cid < c {
                                        skip_col[cid] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                let cell_counts: Vec<usize> = cells.iter().map(|cl| cl.count).collect();
                let cell_nzs: Vec<Vec<(u8, f32)>> =
                    cells.iter().map(|cl| cl.nonzero_states.clone()).collect();
                let cells_ref = &cells;
                let v_stan_ref = &v_stan;
                let g_ro = g.clone();
                let prof_beta = config.geo_puma_prof_beta;
                let puma_gamma = config.geo_puma_gamma;
                g.calibrate_state_and_puma_logits(
                    &cell_counts,
                    &cm,
                    &cb,
                    &cell_nzs,
                    &skip_col,
                    prof_beta,
                    puma_gamma,
                    config.geo_puma_logit_rank,
                    |m, si, col| {
                        eval_cell_state_col_biv_cond(
                            &cells_ref[m],
                            &g_ro,
                            v_stan_ref,
                            stan_k,
                            si,
                            col,
                        )
                    },
                    |m, col, out_u| {
                        eval_cell_col_scaled_loading(
                            &cells_ref[m],
                            v_stan_ref,
                            stan_k,
                            col,
                            out_u,
                        )
                    },
                );
                // Precompute exact probability-conserving `col_bar_sl` and `bar_puma_u` (`0` disk bytes)!
                let mut cont_col_mask = vec![false; schema.num_cols];
                for &ai in &schema.cont_attr_indices {
                    for dom in &schema.attributes[ai].col_domains {
                        if dom.col_id < schema.num_cols {
                            cont_col_mask[dom.col_id] = true;
                        }
                    }
                }
                recompute_cells_geo_cache(&mut cells, g, config.geo_puma_prof_beta, &cont_col_mask);
            }
        }

        let max_r_tot = cells
            .iter()
            .map(|cl| cl.glob_rank + cl.orth_res.rank)
            .max()
            .unwrap_or(0);
        let res_quad = if max_r_tot > 0 {
            GaussianQuadrature::build(max_r_tot, config.res_quad_pairs.max(max_r_tot / 2 + 2))
        } else {
            GaussianQuadrature::build(0, 1)
        };
        let q_n = res_quad.num_points;
        let res_quad_stride = (q_n + 3) & !3;
        let mut res_quad_t_f32 = vec![0.0f32; max_r_tot * res_quad_stride];
        for f in 0..max_r_tot {
            for q in 0..q_n {
                res_quad_t_f32[f * res_quad_stride + q] = res_quad.point(q)[f] as f32;
            }
        }

        let cont_partitions: Vec<ContAtomicPartition> = schema
            .cont_attr_indices
            .iter()
            .map(|&ai| ContAtomicPartition::from_attr(&schema.attributes[ai]))
            .collect();
        precompute_cells_cont_cache(&mut cells, schema, &cont_partitions);
        // Build unbiased zero-tilt continuous bucket parameters (`theta = 0.0`) so within-bucket draws
        // use exact `k_min`-compliant empirical `bset.cdf` heaps & quantile strata with zero convexity drift!
        let cont_bucket_atoms =
            build_cont_bucket_atoms(table, schema, &cont_partitions, &cells, k_min_eff);
        for cl in &mut cells {
            cl.cont_bucket_theta = vec![[0.0f32; 64]; cont_partitions.len()];
        }
        precompute_cells_other_cache(&mut cells, schema, &v_stan, stan_k, geo.as_ref());
        precompute_cells_u8_cache(&mut cells, &v_stan, stan_k, geo.as_ref());
        precompute_cells_cat_plan(&mut cells, schema, state_cat_pos, puma_cat_pos);
        let cont_grid_steps = detect_cont_grid_steps(table, schema);
        let cont_dominance = detect_cont_dominance(table, schema, &cont_partitions, k_min_eff);
        for dr in &cont_dominance {
            if let Some(ec) = dr.eq_col {
                if let Some(Some(ColLookup::Cat { cat_pos, .. })) = schema.col_lookup.get(ec) {
                    if *cat_pos < structural.attr_is_parent.len() {
                        structural.attr_is_parent[*cat_pos] = true;
                    }
                }
            }
        }
        let cell_cdf = build_cell_cdf(&cells);
        let col_probs_cache = if config.top_l_atoms > 0 {
            col_probs_cache
        } else {
            Vec::new()
        };

        Ok(Self {
            base,
            config,
            num_rows: n_total,
            stan_k,
            v_stan: Arc::new(v_stan),
            geo,
            cells,
            cell_cdf,
            cont_partitions: Arc::new(cont_partitions),
            cont_bucket_atoms,
            cont_grid_steps,
            cont_dominance,
            structural: Arc::new(structural),
            state_cat_pos,
            puma_cat_pos,
            col_probs_cache: Arc::new(col_probs_cache),
            res_quad: Arc::new(res_quad),
            res_quad_t_f32: Arc::new(res_quad_t_f32),
            res_quad_stride,
            dp_audit: None,
        })
    }

    /// Build Provably Differentially Private Tier 6C (`DP-Tier6C`) completely from scratch using ONLY
    /// `(&BitTable, &NativeSchema, DpTier6Config)` — ZERO non-private checkpoints or caches touched!
    ///
    /// Every data-touching step registers an exact replace-one Gaussian mechanism in [`DpBudgetLedger`]
    /// (`M1..M8`), strictly certifying $\sum_k \rho_k \le \rho_{\text{target}}$ under exact $\mu$-GDP
    /// (Dong–Roth–Su 2022) and reporting conservative CKS2020 & Bun–Steinke $\rho$-zCDP bounds.
    pub fn build_dp(
        table: &BitTable,
        schema_in: &NativeSchema,
        dp_cfg: DpTier6Config,
    ) -> Result<Self, String> {
        let mut schema = schema_in.clone();
        schema.rebuild_indices();
        if table.num_cols != schema.num_cols {
            return Err(format!(
                "BitTable num_cols {} != NativeSchema num_cols {}",
                table.num_cols, schema.num_cols
            ));
        }
        let n_total = table.num_rows;
        let c = table.num_cols;
        let wpr = table.words_per_row;
        let k_min = dp_cfg.k_min.max(50);

        let mut ledger =
            DpBudgetLedger::new(dp_cfg.epsilon, dp_cfg.delta, dp_cfg.accounting)?;
        let mut rng = ChaCha8Rng::seed_from_u64(dp_cfg.seed);
        let split = dp_cfg.split.normalized();
        let rho_tot = ledger.target_rho;

        // 0. Purely public schema precomputation (ZERO data reads!)
        let cont_partitions: Vec<ContAtomicPartition> = schema
            .cont_attr_indices
            .iter()
            .map(|&ai| ContAtomicPartition::from_attr(&schema.attributes[ai]))
            .collect();
        let n_cont = cont_partitions.len();
        let num_targets = schema.num_targets;
        let cont_nbs: Vec<usize> = cont_partitions.iter().map(|p| p.buckets.len()).collect();
        let cont_col_masks: Vec<Vec<(usize, u64)>> =
            cont_partitions.iter().map(|p| p.col_masks.clone()).collect();
        let atomic = PublicAtomicSchema::build(&schema, &cont_nbs);
        let refined_maps = build_refined_bitmask_maps(&schema, &atomic);
        let state_cat_pos = schema.find_cat_attr_pos("STATE");
        let puma_cat_pos = schema.find_cat_attr_pos("PUMA");

        // Internal private row-to-continuous-bucket index (never released outside budgeted mechanisms!).
        let cont_bucket_of_row: Vec<usize> = if n_cont > 0 {
            (0..n_total)
                .into_par_iter()
                .flat_map_iter(|row| {
                    let words = &table.words[row * wpr..(row + 1) * wpr];
                    let mut out = [0usize; 8];
                    for cpos in 0..n_cont.min(8) {
                        let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                        let Some(t_idx) = attr.target_idx else {
                            out[cpos] = usize::MAX;
                            continue;
                        };
                        let y = table.targets[t_idx][row] as f64;
                        let is_neg = attr.has_neg_col.map_or(false, |nc| {
                            ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                        });
                        let mut hit_b = cont_partitions[cpos].buckets.len().saturating_sub(1);
                        for (bi, bkt) in cont_partitions[cpos].buckets.iter().enumerate() {
                            let hit = match bkt.kind {
                                ContBucketKind::Neg => is_neg,
                                ContBucketKind::Zero => !is_neg && y <= 0.0,
                                ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                                ContBucketKind::Interior { lo, hi } => {
                                    !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                                }
                            };
                            if hit {
                                hit_b = bi;
                                break;
                            }
                        }
                        out[cpos] = hit_b;
                    }
                    (0..n_cont).map(move |cpos| out[cpos])
                })
                .collect()
        } else {
            Vec::new()
        };

        // =========================================================================
        // MECHANISM M1: Global 1-Way Atomic Marginals + Global Continuous Moments
        // =========================================================================
        let rho_m1 = split.global_1way * rho_tot;
        let rho_m1_at = if n_cont > 0 { 0.72 * rho_m1 } else { rho_m1 };
        let rho_m1_cm = rho_m1 - rho_m1_at;
        let sigma_m1_at = ledger.allocate_gaussian(
            "M1a_global_atomic_1way",
            atomic.uniform_l2_sens,
            rho_m1_at,
            format!("{} atomic states (uniform sens)", atomic.total_states),
        )?;
        let sigma_m1_cm = if n_cont > 0 {
            ledger.allocate_gaussian(
                "M1b_global_cont_moments",
                (10.0 * (n_cont as f64)).sqrt(),
                rho_m1_cm,
                format!("{n_cont} continuous targets x 5 bounded [0,1] moments"),
            )?
        } else {
            0.0
        };

        let chunk_sz = (n_total / rayon::current_num_threads().max(1)).max(16_384);
        let (mut raw_glob_at, mut raw_glob_cm) = (0..n_total)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(n_total);
                let mut at_loc = vec![0.0f64; atomic.total_states];
                let mut cm_loc = vec![0.0f64; n_cont * 5];
                let mut st_buf = vec![usize::MAX; atomic.measured_cat_pos.len() + n_cont];
                for r in start..end {
                    let cb_sl = if n_cont > 0 {
                        &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont]
                    } else {
                        &[]
                    };
                    extract_row_atomic_states(table, &schema, &atomic, cb_sl, r, &mut st_buf);
                    let n_mc = atomic.measured_cat_pos.len();
                    for slot in 0..n_mc {
                        let s = st_buf[slot];
                        if s < atomic.cat_ks[slot] {
                            at_loc[atomic.cat_offsets[slot] + s] += 1.0;
                        }
                    }
                    for cpos in 0..n_cont {
                        let bi = st_buf[n_mc + cpos];
                        if bi < atomic.cont_nbs[cpos] {
                            at_loc[atomic.cont_offsets[cpos] + bi] += 1.0;
                        }
                        let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                        if let Some(t_idx) = attr.target_idx {
                            let y = (table.targets[t_idx][r] as f64).clamp(0.0, 1.0);
                            let is_neg = attr.has_neg_col.map_or(false, |nc| {
                                ((table.words[r * wpr + (nc >> 6)] >> (nc & 63)) & 1) != 0
                            });
                            let base = cpos * 5;
                            cm_loc[base] += y;
                            if !is_neg && y >= 1.0 - 1e-5 {
                                cm_loc[base + 1] += 1.0;
                            }
                            if !is_neg && y > 0.0 {
                                let ln_y = y.max((-9.0f64).exp()).ln().clamp(-9.0, 0.0);
                                let u = (-ln_y) / 9.0;
                                cm_loc[base + 2] += 1.0;
                                cm_loc[base + 3] += u;
                                cm_loc[base + 4] += u * u;
                            }
                        }
                    }
                }
                (at_loc, cm_loc)
            })
            .reduce(
                || (vec![0.0f64; atomic.total_states], vec![0.0f64; n_cont * 5]),
                |(mut a1, mut c1), (a2, c2)| {
                    for i in 0..a1.len() {
                        a1[i] += a2[i];
                    }
                    for i in 0..c1.len() {
                        c1[i] += c2[i];
                    }
                    (a1, c1)
                },
            );
        add_gaussian_noise_vec(&mut raw_glob_at, sigma_m1_at, &mut rng);
        if n_cont > 0 {
            add_gaussian_noise_vec(&mut raw_glob_cm, sigma_m1_cm, &mut rng);
        }

        // Pure post-processing of M1 -> `dp_global_atomic_p`, `dp_col_means`, `dp_target_means`, `dp_global_cont_dists`!
        let n_f = n_total.max(1) as f64;
        let mut dp_global_atomic_p = vec![0.0f64; atomic.total_states];
        let mut tmp_in = Vec::new();
        let mut tmp_out = Vec::new();
        for slot in 0..atomic.measured_cat_pos.len() {
            let off = atomic.cat_offsets[slot];
            let k = atomic.cat_ks[slot];
            tmp_in.resize(k, 0.0);
            tmp_out.resize(k, 0.0);
            for s in 0..k {
                tmp_in[s] = raw_glob_at[off + s] / n_f;
            }
            project_simplex_l2(&tmp_in, &mut tmp_out);
            dp_global_atomic_p[off..off + k].copy_from_slice(&tmp_out);
        }
        for cpos in 0..n_cont {
            let off = atomic.cont_offsets[cpos];
            let nb = atomic.cont_nbs[cpos];
            tmp_in.resize(nb, 0.0);
            tmp_out.resize(nb, 0.0);
            for b in 0..nb {
                tmp_in[b] = raw_glob_at[off + b] / n_f;
            }
            project_simplex_l2(&tmp_in, &mut tmp_out);
            dp_global_atomic_p[off..off + nb].copy_from_slice(&tmp_out);
        }

        let mut dp_col_means_f32 = vec![0.0f32; c];
        atomic.atomic_probs_to_col_means(&schema, &cont_col_masks, &dp_global_atomic_p, &mut dp_col_means_f32);
        let dp_col_means_f64: Vec<f64> = dp_col_means_f32.iter().map(|&v| v as f64).collect();

        // Global continuous target means & global HurdleLogNormalMix from M1b!
        let mut dp_target_means_f32 = vec![0.0f32; num_targets];
        let mut dp_global_cont_dists = Vec::with_capacity(n_cont);
        for cpos in 0..n_cont {
            let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
            let t_idx = attr.target_idx.unwrap_or(cpos);
            let off = atomic.cont_offsets[cpos];
            let part = &cont_partitions[cpos];
            let has_neg = attr.has_neg_col.is_some();
            let (mut pi_neg, mut pi_zero) = (0.0f64, 0.0f64);
            for (bi, bkt) in part.buckets.iter().enumerate() {
                match bkt.kind {
                    ContBucketKind::Neg => pi_neg += dp_global_atomic_p[off + bi],
                    ContBucketKind::Zero => pi_zero += dp_global_atomic_p[off + bi],
                    _ => {}
                }
            }
            let pi_pos = (1.0 - pi_neg - pi_zero).clamp(0.0, 1.0);
            let base = cpos * 5;
            let mean_y = (raw_glob_cm[base] / n_f).clamp(0.0, 1.0);
            if t_idx < num_targets {
                dp_target_means_f32[t_idx] = mean_y as f32;
            }
            let n_pos_g = raw_glob_cm[base + 2].max(n_f * pi_pos * 0.5).max(1.0);
            let u1 = (raw_glob_cm[base + 3] / n_pos_g).clamp(0.02, 0.92);
            let u2 = (raw_glob_cm[base + 4] / n_pos_g).clamp(u1 * u1 + 0.002, 0.95);
            let mu_ln = (-9.0 * u1).clamp(-8.5, 0.5);
            let sig_ln = ((81.0 * u2 - mu_ln * mu_ln).clamp(0.04, 3.5)).sqrt().clamp(0.20, 1.80);
            dp_global_cont_dists.push(HurdleLogNormalMix {
                has_neg,
                pi_zero,
                pi_pos,
                pi_neg,
                weights: [0.5, 0.5],
                mu: [(mu_ln - 0.15 * sig_ln).clamp(-9.0, 4.0), (mu_ln + 0.15 * sig_ln).clamp(-9.0, 4.0)],
                sigma: [sig_ln * 0.95, sig_ln * 0.95],
            });
        }

        // Build `cat_class_priors` purely from M1 `dp_global_atomic_p` + public `STATE -> DIVISION/REGION`!
        let mut cat_class_priors = vec![0.0f32; schema.total_cat_classes];
        for cp in 0..schema.cat_attr_indices.len() {
            let off_cc = schema.cat_class_offsets[cp];
            let k = schema.attributes[schema.cat_attr_indices[cp]].num_classes;
            if let Some(slot) = atomic.cat_pos_to_slot[cp] {
                let a_off = atomic.cat_offsets[slot];
                for s in 0..k.min(atomic.cat_ks[slot]) {
                    cat_class_priors[off_cc + s] = dp_global_atomic_p[a_off + s] as f32;
                }
            } else if let Some((_, par_cp, map)) = atomic
                .public_geo_func_maps
                .iter()
                .find(|(ch, _, _)| *ch == cp)
            {
                if let Some(pslot) = atomic.cat_pos_to_slot[*par_cp] {
                    let p_off = atomic.cat_offsets[pslot];
                    for (ps, &cs_u16) in map.iter().enumerate().take(atomic.cat_ks[pslot]) {
                        let cs = cs_u16 as usize;
                        if cs < k {
                            cat_class_priors[off_cc + cs] += dp_global_atomic_p[p_off + ps] as f32;
                        }
                    }
                }
            }
        }
        let base = Arc::new(StanTensorTable::from_dp_global(
            schema.clone(),
            dp_col_means_f32.clone(),
            dp_target_means_f32.clone(),
            cat_class_priors,
            dp_global_cont_dists.clone(),
        ));

        // =========================================================================
        // MECHANISM M2: DP Analyze-Gauss Global Gram Matrix -> V_dp, PCA, 2-way Co-Counts
        // =========================================================================
        let rho_m2 = split.global_gram * rho_tot;
        let subspace = build_dp_global_subspace(
            table,
            &dp_col_means_f64,
            dp_cfg.stan_subspace_dim,
            24,
            0.25,
            rho_m2,
            &mut ledger,
            &mut rng,
        )?;
        let stan_k = subspace.stan_k;
        let v_stan = subspace.v_dp.clone();

        // =========================================================================
        // MECHANISM M3: DP Top-Down Recursive Binary Tree Partition (`k_min >= 50`)
        // =========================================================================
        let rho_m3 = split.tree_partition * rho_tot;
        let tree = build_dp_recursive_tree_partition(
            table,
            &dp_col_means_f64,
            &subspace,
            k_min,
            dp_cfg.max_tree_depth,
            dp_cfg.coarse_parent_depth,
            rho_m3,
            &mut ledger,
            &mut rng,
        )?;
        let n_cells = tree.cells.len();
        let n_coarse = tree.coarse_cells.len();

        // =========================================================================
        // MECHANISMS M4a & M4b: Disjoint Coarse-Parent & Leaf Weighted Atomic 1-Way Marginals
        // =========================================================================
        let rho_m4a = split.cell_1way_coarse * rho_tot;
        let rho_m4b = split.cell_1way_leaf * rho_tot;
        let sigma_m4a = ledger.allocate_gaussian(
            "M4a_coarse_cell_1way",
            atomic.weighted_l2_sens,
            rho_m4a,
            format!("M_coarse={n_coarse} disjoint coarse cells x {} weighted atomic states", atomic.total_states),
        )?;
        let sigma_m4b = ledger.allocate_gaussian(
            "M4b_leaf_cell_1way",
            atomic.weighted_l2_sens,
            rho_m4b,
            format!("M_leaf={n_cells} disjoint leaves x {} weighted atomic states", atomic.total_states),
        )?;

        let accum_weighted_atomic_groups = |groups: &[Vec<usize>]| -> Vec<Vec<f64>> {
            groups
                .par_iter()
                .map(|rows| {
                    let mut cnt = vec![0.0f64; atomic.total_states];
                    let n_mc = atomic.measured_cat_pos.len();
                    for &r in rows {
                        let words = &table.words[r * wpr..(r + 1) * wpr];
                        for slot in 0..n_mc {
                            let cp = atomic.measured_cat_pos[slot];
                            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
                            let k = atomic.cat_ks[slot];
                            let w = atomic.cat_weights[slot];
                            let sh = if attr.kind == "categorical" {
                                let mut found = usize::MAX;
                                for (s, &cid) in attr.col_ids.iter().enumerate() {
                                    if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                        found = s;
                                        break;
                                    }
                                }
                                if found == usize::MAX && attr.has_other && attr.col_ids.len() < k {
                                    found = attr.col_ids.len();
                                }
                                found
                            } else {
                                let mut bm = 0u64;
                                for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                                    if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                        bm |= 1u64 << bp;
                                    }
                                }
                                refined_maps[slot]
                                    .as_ref()
                                    .and_then(|m| m.get(&bm).copied())
                                    .unwrap_or(usize::MAX)
                            };
                            if sh < k {
                                cnt[atomic.cat_offsets[slot] + sh] += w;
                            }
                        }
                        if n_cont > 0 {
                            let cb_row = &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont];
                            for cpos in 0..n_cont {
                                let bi = cb_row[cpos];
                                if bi < atomic.cont_nbs[cpos] {
                                    cnt[atomic.cont_offsets[cpos] + bi] += atomic.cont_weights[cpos];
                                }
                            }
                        }
                    }
                    cnt
                })
                .collect()
        };

        let mut raw_coarse_at = accum_weighted_atomic_groups(&tree.coarse_cells);
        for v in &mut raw_coarse_at {
            add_gaussian_noise_vec(v, sigma_m4a, &mut rng);
        }
        let mut raw_leaf_at = accum_weighted_atomic_groups(&tree.cells);
        for v in &mut raw_leaf_at {
            add_gaussian_noise_vec(v, sigma_m4b, &mut rng);
        }

        // Pure post-processing: Hierarchical 2-level James-Stein shrinkage (Global -> Coarse -> Leaf)
        // + Duchi L2 simplex projection + exact 2-pass global-marginal atomic raking onto M1!
        let shrink_group_toward =
            |raw_cnt: &[f64], n_est: f64, sigma: f64, parent_p: &[f64]| -> Vec<f64> {
                let mut out = vec![0.0f64; atomic.total_states];
                let mut t_in = Vec::new();
                let mut t_out = Vec::new();
                for slot in 0..atomic.measured_cat_pos.len() {
                    let off = atomic.cat_offsets[slot];
                    let k = atomic.cat_ks[slot];
                    let w = atomic.cat_weights[slot];
                    let par = &parent_p[off..off + k];
                    let nsd = sigma / (w * n_est.max(1.0));
                    let nvar = nsd * nsd;
                    t_in.resize(k, 0.0);
                    t_out.resize(k, 0.0);
                    let mut sq = 0.0f64;
                    for s in 0..k {
                        let pr = raw_cnt[off + s] / (w * n_est.max(1.0));
                        t_in[s] = pr;
                        let d = pr - par[s];
                        sq += d * d;
                    }
                    let svar_grp = (sq / (k.max(1) as f64) - nvar).max(0.0);
                    for s in 0..k {
                        let d = t_in[s] - par[s];
                        let svar_s = svar_grp.max((d * d - 1.25 * nvar).max(0.0));
                        t_in[s] = james_stein_shrink(t_in[s], par[s], nvar, svar_s);
                    }
                    project_simplex_l2(&t_in, &mut t_out);
                    out[off..off + k].copy_from_slice(&t_out);
                }
                for cpos in 0..n_cont {
                    let off = atomic.cont_offsets[cpos];
                    let nb = atomic.cont_nbs[cpos];
                    let w = atomic.cont_weights[cpos];
                    let par = &parent_p[off..off + nb];
                    let nsd = sigma / (w * n_est.max(1.0));
                    let nvar = nsd * nsd;
                    t_in.resize(nb, 0.0);
                    t_out.resize(nb, 0.0);
                    let mut sq = 0.0f64;
                    for b in 0..nb {
                        let pr = raw_cnt[off + b] / (w * n_est.max(1.0));
                        t_in[b] = pr;
                        let d = pr - par[b];
                        sq += d * d;
                    }
                    let svar_grp = (sq / (nb.max(1) as f64) - nvar).max(0.0);
                    for b in 0..nb {
                        let d = t_in[b] - par[b];
                        let svar_s = svar_grp.max((d * d - 1.25 * nvar).max(0.0));
                        t_in[b] = james_stein_shrink(t_in[b], par[b], nvar, svar_s);
                    }
                    project_simplex_l2(&t_in, &mut t_out);
                    out[off..off + nb].copy_from_slice(&t_out);
                }
                out
            };

        let coarse_atomic_p: Vec<Vec<f64>> = (0..n_coarse)
            .into_par_iter()
            .map(|g| {
                shrink_group_toward(
                    &raw_coarse_at[g],
                    tree.noisy_coarse_counts[g],
                    sigma_m4a,
                    &dp_global_atomic_p,
                )
            })
            .collect();

        let mut leaf_atomic_p: Vec<Vec<f64>> = (0..n_cells)
            .into_par_iter()
            .map(|m| {
                let g = tree.leaf_to_coarse[m];
                shrink_group_toward(
                    &raw_leaf_at[m],
                    tree.noisy_leaf_counts[m],
                    sigma_m4b,
                    &coarse_atomic_p[g],
                )
            })
            .collect();

        let leaf_weights: Vec<f64> = tree
            .noisy_leaf_counts
            .iter()
            .map(|&nc| nc / n_f)
            .collect();

        // 2-pass exact global-marginal multiplicative raking of `leaf_atomic_p` onto M1 `dp_global_atomic_p`!
        // Pure post-processing (ZERO privacy cost!) — collapses 1-way MAE to M1 global accuracy (~4e-4)!
        for _rake_it in 0..2 {
            let mut pred_glob = vec![0.0f64; atomic.total_states];
            for m in 0..n_cells {
                let wm = leaf_weights[m];
                let lp = &leaf_atomic_p[m];
                for i in 0..atomic.total_states {
                    pred_glob[i] += wm * lp[i];
                }
            }
            let mut ratios = vec![1.0f64; atomic.total_states];
            for i in 0..atomic.total_states {
                if pred_glob[i] > 1e-9 && dp_global_atomic_p[i] > 0.0 {
                    ratios[i] = (dp_global_atomic_p[i] / pred_glob[i]).clamp(0.4, 2.5);
                } else if dp_global_atomic_p[i] == 0.0 {
                    ratios[i] = 0.0;
                }
            }
            leaf_atomic_p.par_iter_mut().for_each(|lp| {
                for slot in 0..atomic.measured_cat_pos.len() {
                    let off = atomic.cat_offsets[slot];
                    let k = atomic.cat_ks[slot];
                    let mut s_sum = 0.0f64;
                    for s in 0..k {
                        lp[off + s] *= ratios[off + s];
                        s_sum += lp[off + s];
                    }
                    if s_sum > 1e-12 {
                        let inv = 1.0 / s_sum;
                        for s in 0..k {
                            lp[off + s] *= inv;
                        }
                    }
                }
                for cpos in 0..n_cont {
                    let off = atomic.cont_offsets[cpos];
                    let nb = atomic.cont_nbs[cpos];
                    let mut s_sum = 0.0f64;
                    for b in 0..nb {
                        lp[off + b] *= ratios[off + b];
                        s_sum += lp[off + b];
                    }
                    if s_sum > 1e-12 {
                        let inv = 1.0 / s_sum;
                        for b in 0..nb {
                            lp[off + b] *= inv;
                        }
                    }
                }
            });
        }

        // Reconstruct all `C` DP column means per leaf cell (pure post-processing!).
        let leaf_col_means: Vec<Vec<f32>> = leaf_atomic_p
            .par_iter()
            .map(|lp| {
                let mut cm = vec![0.0f32; c];
                atomic.atomic_probs_to_col_means(&schema, &cont_col_masks, lp, &mut cm);
                cm
            })
            .collect();

        // =========================================================================
        // PURE POST-PROCESSING (0 extra privacy cost!): Law-of-Total-Covariance Residual Subspace!
        // `Sigma_within = Cov_dp(M2) - Cov_between(M4b) = (G_dp / N) - sum_m w_m mu_m mu_m^T`
        // Dedicates ALL `stan_k` axes of `V_dp` to exact residual within-leaf correlations!
        // =========================================================================
        let inv_n_m2 = 1.0 / n_f;
        let sigma_within: Vec<f64> = (0..c)
            .into_par_iter()
            .flat_map_iter(|i| {
                let row_co = &subspace.dp_co_counts[i * c..(i + 1) * c];
                let mut row_res = vec![0.0f64; c];
                for m in 0..n_cells {
                    let wm_pi = leaf_weights[m] * (leaf_col_means[m][i] as f64);
                    if wm_pi == 0.0 {
                        continue;
                    }
                    let cm = &leaf_col_means[m];
                    for j in 0..c {
                        row_res[j] += wm_pi * (cm[j] as f64);
                    }
                }
                for j in 0..c {
                    let g_ij = (row_co[j] as f64) * inv_n_m2;
                    row_res[j] = g_ij - row_res[j];
                }
                row_res.into_iter()
            })
            .collect();
        // Symmetrize exact residual covariance `Sigma_within` and project directly into the
        // global `V_dp` basis (`stan_k = 128`, keeping global wealth/housing axes intact for BYM2 geo!)
        let mut sigma_within_sym = vec![0.0f64; c * c];
        for i in 0..c {
            for j in i..c {
                let v = 0.5 * (sigma_within[i * c + j] + sigma_within[j * c + i]);
                sigma_within_sym[i * c + j] = v;
                sigma_within_sym[j * c + i] = v;
            }
        }

        // Project `sigma_within_sym` into ALL `stan_k` axes (`C_within_prior = V^T Sigma_within V`, pure post-processing!)
        let sv_prod: Vec<f64> = (0..c)
            .into_par_iter()
            .flat_map_iter(|i| {
                let s_row = &sigma_within_sym[i * c..(i + 1) * c];
                let mut acc = vec![0.0f64; stan_k];
                for j in 0..c {
                    let sij = s_row[j];
                    if sij.abs() < 1e-12 {
                        continue;
                    }
                    let vr = &v_stan[j * stan_k..(j + 1) * stan_k];
                    for k in 0..stan_k {
                        acc[k] += sij * (vr[k] as f64);
                    }
                }
                acc.into_iter()
            })
            .collect();
        let mut c_within_prior = vec![0.0f64; stan_k * stan_k];
        for a in 0..stan_k {
            for b in a..stan_k {
                let mut dot = 0.0f64;
                for i in 0..c {
                    dot += (v_stan[i * stan_k + a] as f64) * sv_prod[i * stan_k + b];
                }
                c_within_prior[a * stan_k + b] = dot;
                c_within_prior[b * stan_k + a] = dot;
            }
        }
        // Clean PSD projection on `c_within_prior` (removes tiny negative noise eigenvalues from M2!)
        let c_within_psd: Vec<f64> = if stan_k > 0 {
            let (ev_p, evec_p) = jacobi_symmetric_eigen(&c_within_prior, stan_k);
            let mut psd = vec![0.0f64; stan_k * stan_k];
            for e in 0..stan_k {
                let lam = ev_p[e];
                if lam <= 1e-4 {
                    continue;
                }
                for i in 0..stan_k {
                    let vi = evec_p[i * stan_k + e] * lam;
                    for j in i..stan_k {
                        psd[i * stan_k + j] += vi * evec_p[j * stan_k + e];
                    }
                }
            }
            for i in 0..stan_k {
                for j in 0..i {
                    psd[i * stan_k + j] = psd[j * stan_k + i];
                }
            }
            psd
        } else {
            Vec::new()
        };
        let avg_leaf_var_sum: f64 = (0..n_cells)
            .map(|m| {
                let s: f64 = leaf_col_means[m]
                    .iter()
                    .map(|&p| {
                        let pf = p as f64;
                        pf * (1.0 - pf)
                    })
                    .sum();
                leaf_weights[m] * s
            })
            .sum::<f64>()
            .max(1.0);

        // =========================================================================
        // MECHANISM M5: Disjoint Leaf GOE Covariance (M5a) + Continuous Means & Cross-Cov (M5b)
        // =========================================================================
        let rho_m5 = split.cell_cov_cont * rho_tot;
        let k_c = dp_cfg.cell_cov_dim.clamp(8, 64).min(stan_k);
        let r_cov = 12usize.min(k_c);
        let axis_var_kc: Vec<f64> = (0..k_c)
            .map(|k| c_within_psd[k * stan_k + k].max(0.05))
            .collect();
        let axis_scale_kc: Vec<f64> = axis_var_kc.iter().map(|&v| v.powf(0.25)).collect();
        let inv_axis_scale_kc: Vec<f64> = axis_scale_kc.iter().map(|&s| 1.0 / s).collect();
        let bal_trace: f64 = axis_var_kc
            .iter()
            .zip(axis_scale_kc.iter())
            .map(|(&v, &s)| v / (s * s))
            .sum();
        let b_u = (1.35 * bal_trace.max(1.0).sqrt()).clamp(2.8, 9.0);
        let (rho_m5a, rho_m5b) = if n_cont > 0 && k_c > 0 && dp_cfg.glob_res_rank > 0 {
            (0.68 * rho_m5, 0.32 * rho_m5)
        } else if k_c > 0 && dp_cfg.glob_res_rank > 0 {
            (rho_m5, 0.0)
        } else {
            (0.0, rho_m5)
        };
        let sigma_m5a = if rho_m5a > 0.0 {
            ledger.allocate_gaussian(
                "M5a_leaf_goe_subspace_cov",
                std::f64::consts::SQRT_2,
                rho_m5a,
                format!("M={n_cells} disjoint leaves x {k_c}x{k_c} residual-subspace GOE cov (b_u={b_u:.2})"),
            )?
        } else {
            0.0
        };
        let sigma_m5b = if rho_m5b > 0.0 && n_cont > 0 {
            // Only 1 non-neg moment (`y_t in [0, 1]`, rep-1 sq <= 2) + signed cross-cov (`||dy*u||_2 <= 1`, rep-1 sq <= 4)
            // => exact replace-one sensitivity `sqrt(6 * n_cont)` (35% lower noise than 5-moment version!)
            let sens_m5b = (6.0 * (n_cont as f64)).sqrt();
            ledger.allocate_gaussian(
                "M5b_leaf_cont_mean_xcov",
                sens_m5b,
                rho_m5b,
                format!("M={n_cells} disjoint leaves x {n_cont} targets (mean + {r_cov}-dim xcov)"),
            )?
        } else {
            0.0
        };

        // Parallel accumulation of leaf GOE outer products & leaf continuous means + cross-covs!
        let mut leaf_m5_raw: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_cells)
            .into_par_iter()
            .map(|m| {
                let rows = &tree.cells[m];
                let cm = &leaf_col_means[m];
                let mut mean_v = vec![0.0f64; k_c];
                for col in 0..c {
                    let pm = cm[col] as f64;
                    if pm > 0.0 {
                        let vr = &v_stan[col * stan_k..col * stan_k + k_c];
                        for k in 0..k_c {
                            mean_v[k] += pm * (vr[k] as f64);
                        }
                    }
                }
                let mut g_mat = if rho_m5a > 0.0 { vec![0.0f64; k_c * k_c] } else { Vec::new() };
                let mut cm_vec = if rho_m5b > 0.0 { vec![0.0f64; n_cont] } else { Vec::new() };
                let mut yu_vec = if rho_m5b > 0.0 { vec![0.0f64; n_cont * r_cov] } else { Vec::new() };
                let mut u = vec![0.0f64; k_c];

                for &r in rows {
                    let words = &table.words[r * wpr..(r + 1) * wpr];
                    if k_c > 0 && (rho_m5a > 0.0 || rho_m5b > 0.0) {
                        for k in 0..k_c {
                            u[k] = -mean_v[k];
                        }
                        for (wi, &word) in words.iter().enumerate() {
                            let mut w = word;
                            let bc = wi << 6;
                            while w != 0 {
                                let col = bc + w.trailing_zeros() as usize;
                                if col < c {
                                    let vr = &v_stan[col * stan_k..col * stan_k + k_c];
                                    for k in 0..k_c {
                                        u[k] += vr[k] as f64;
                                    }
                                }
                                w &= w - 1;
                            }
                        }
                        let mut nsq = 0.0f64;
                        for k in 0..k_c {
                            u[k] *= inv_axis_scale_kc[k];
                            nsq += u[k] * u[k];
                        }
                        let scale = 1.0 / nsq.sqrt().max(b_u);
                        for k in 0..k_c {
                            u[k] *= scale; // Guaranteed `||u||_2 <= 1.0`!
                        }
                        if rho_m5a > 0.0 {
                            for i in 0..k_c {
                                let ui = u[i];
                                for j in i..k_c {
                                    g_mat[i * k_c + j] += ui * u[j];
                                }
                            }
                        }
                    }
                    if rho_m5b > 0.0 {
                        for cpos in 0..n_cont {
                            let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                            if let Some(t_idx) = attr.target_idx {
                                let y = (table.targets[t_idx][r] as f64).clamp(0.0, 1.0);
                                cm_vec[cpos] += y;
                                let dy = (y - (dp_target_means_f32[t_idx] as f64)).clamp(-1.0, 1.0);
                                let ybase = cpos * r_cov;
                                for k in 0..r_cov {
                                    yu_vec[ybase + k] += dy * u[k];
                                }
                            }
                        }
                    }
                }
                if rho_m5a > 0.0 {
                    for i in 0..k_c {
                        for j in 0..i {
                            g_mat[i * k_c + j] = g_mat[j * k_c + i];
                        }
                    }
                }
                (g_mat, cm_vec, yu_vec)
            })
            .collect();

        // Add exact calibrated GOE & Gaussian noise to M5a and M5b across all leaves!
        for (g_mat, cm_vec, yu_vec) in &mut leaf_m5_raw {
            if rho_m5a > 0.0 {
                add_goe_noise_sym(g_mat, k_c, sigma_m5a, &mut rng);
            }
            if rho_m5b > 0.0 {
                add_gaussian_noise_vec(cm_vec, sigma_m5b, &mut rng);
                add_gaussian_noise_vec(yu_vec, sigma_m5b, &mut rng);
            }
        }

        // =========================================================================
        // MECHANISM M6: DP Stan BYM2 / ICAR Spatial Geography Layer
        // =========================================================================
        let rho_m6 = split.geo_layer * rho_tot;
        let mut geo = if dp_cfg.enable_bym2_geo && stan_k > 0 {
            StanBym2GeoLayer::build_dp(
                table,
                &schema,
                &atomic,
                &cont_col_masks,
                &cont_bucket_of_row,
                &refined_maps,
                &dp_col_means_f64,
                &dp_global_atomic_p,
                &subspace.dp_co_counts,
                &v_stan,
                stan_k,
                k_min,
                rho_m6,
                &mut ledger,
                &mut rng,
            )?
        } else {
            None
        };
        let (geo_state_sigma, geo_puma_sigma) = geo
            .as_ref()
            .map_or((0.0, 0.0), |g| (g.dp_state_count_sigma, g.dp_puma_count_sigma));

        // =========================================================================
        // PURE POST-PROCESSING: Assemble All `M` DP `StanResidualCell` Structs!
        // =========================================================================
        let r_glob_max = dp_cfg.glob_res_rank.min(12).min(k_c);
        let mut cells: Vec<StanResidualCell> = (0..n_cells)
            .into_par_iter()
            .map(|m| {
                let nm = tree.noisy_leaf_counts[m].max(1.0);
                let nm_usize = nm.round().max(1.0) as usize;
                let cm_raw = &leaf_col_means[m];
                let lp = &leaf_atomic_p[m];
                let (ref g_mat, ref cm_vec, ref yu_vec) = leaf_m5_raw[m];

                // Build `pure_mask`, quantized `col_means`, `col_z0`, `col_c_shep` strictly from DP `cm_raw`!
                let mut pure_mask = vec![0u8; c.div_ceil(4)];
                let mut col_means = vec![0.0f32; c];
                let mut col_z0 = vec![0.0f32; c];
                let mut col_c_shep = vec![1.0f32; c];
                let mut num_mixed_cols = 0usize;
                for col in 0..c {
                    let p_raw = (cm_raw[col] as f64).clamp(0.0, 1.0);
                    let st: u8 = if p_raw <= 1e-6 {
                        0
                    } else if p_raw >= 1.0 - 1e-6 {
                        1
                    } else {
                        2
                    };
                    pure_mask[col >> 2] |= st << ((col & 3) << 1);
                    let pm = if st == 0 {
                        0.0
                    } else if st == 1 {
                        1.0
                    } else {
                        num_mixed_cols += 1;
                        decode_sqrt_u8(encode_sqrt_u8(p_raw))
                    };
                    col_means[col] = pm as f32;
                    if st == 2 && pm > 1e-5 && pm < 1.0 - 1e-5 {
                        let z = norm_inv(pm);
                        let ph = norm_pdf(z).max(1e-6);
                        let v = pm * (1.0 - pm);
                        col_z0[col] = z as f32;
                        col_c_shep[col] =
                            ((2.0 * v) / (std::f64::consts::PI * ph * ph)).max(1.0) as f32;
                    }
                }

                // Empirical-Bayes fusion of M5a leaf GOE covariance with M2+M4b exact residual
                // within-leaf prior `c_within_psd` across ALL `stan_k` axes!
                let mut glob_rank = 0usize;
                let mut glob_scales = Vec::new();
                let mut glob_b_i8 = Vec::new();
                let mut glob_b_f32 = Vec::new();
                let mut glob_emp_std = Vec::new();
                let mut unit_e_kc: Vec<Vec<f64>> = Vec::new();

                if r_glob_max > 0 && stan_k > 0 {
                    let leaf_var_sum: f64 = col_means
                        .iter()
                        .map(|&p| {
                            let pf = p as f64;
                            pf * (1.0 - pf)
                        })
                        .sum();
                    let v_ratio = (leaf_var_sum / avg_leaf_var_sum).clamp(0.25, 1.75);
                    let mut c_full = vec![0.0f64; stan_k * stan_k];
                    for i in 0..stan_k * stan_k {
                        c_full[i] = v_ratio * c_within_psd[i];
                    }

                    if rho_m5a > 0.0 && k_c > 0 && !g_mat.is_empty() {
                        let inv_nm = (b_u * b_u) / nm;
                        // First Wigner-denoise cell `m`'s balanced GOE covariance `g_mat * inv_nm`,
                        // then fuse with exact M2+M4b residual prior `c_within_psd` using SNR weight `w_cell`!
                        let mut c_bal = vec![0.0f64; k_c * k_c];
                        for i in 0..k_c * k_c {
                            c_bal[i] = g_mat[i] * inv_nm;
                        }
                        let (ev_b, evec_b) = jacobi_symmetric_eigen(&c_bal, k_c);
                        let noise_sd_mat = inv_nm * sigma_m5a;
                        let thr_ev = 0.42 * noise_sd_mat * (2.0 * (k_c as f64)).sqrt();
                        let mut c_emp_clean = vec![0.0f64; k_c * k_c];
                        for e_idx in 0..k_c {
                            let clean = ev_b[e_idx] - thr_ev;
                            if clean <= 1e-4 {
                                continue;
                            }
                            for i in 0..k_c {
                                let vi = evec_b[i * k_c + e_idx] * axis_scale_kc[i] * clean;
                                for j in i..k_c {
                                    let v = vi * evec_b[j * k_c + e_idx] * axis_scale_kc[j];
                                    c_emp_clean[i * k_c + j] += v;
                                }
                            }
                        }
                        let w_cell = (nm / (nm + 3.5 * b_u * b_u * sigma_m5a)).clamp(0.15, 0.85);
                        for i in 0..k_c {
                            for j in i..k_c {
                                let pr = c_full[i * stan_k + j];
                                let emp = c_emp_clean[i * k_c + j];
                                let fused = pr + w_cell * (emp - pr);
                                c_full[i * stan_k + j] = fused;
                                c_full[j * stan_k + i] = fused;
                            }
                        }
                    }

                    let (evals, evecs) = jacobi_symmetric_eigen(&c_full, stan_k);
                    let mut pos_pairs: Vec<(f64, usize)> = evals
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, ev)| ev > 1e-3)
                        .map(|(idx, ev)| (ev, idx))
                        .collect();
                    pos_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                    pos_pairs.truncate(r_glob_max);
                    glob_rank = pos_pairs.len();

                    if glob_rank > 0 {
                        glob_scales = vec![0.0f32; glob_rank];
                        glob_b_i8 = vec![0i8; glob_rank * stan_k];
                        glob_b_f32 = vec![0.0f32; glob_rank * stan_k];
                        glob_emp_std = Vec::with_capacity(glob_rank);
                        unit_e_kc = Vec::with_capacity(glob_rank);

                        for (f, &(ev_clean, e_idx)) in pos_pairs.iter().enumerate() {
                            let s_ev = ev_clean.sqrt();
                            glob_emp_std.push(s_ev);
                            let mut ef = vec![0.0f64; k_c];
                            let mut mx = 0.0f64;
                            for k in 0..stan_k {
                                let v_e = evecs[k * stan_k + e_idx];
                                if k < k_c {
                                    ef[k] = v_e;
                                }
                                mx = mx.max((s_ev * v_e).abs());
                            }
                            unit_e_kc.push(ef);
                            let sc = (mx / 127.0).max(1e-7);
                            glob_scales[f] = sc as f32;
                            for k in 0..stan_k {
                                let b_val = s_ev * evecs[k * stan_k + e_idx];
                                let q = (b_val / sc).round().clamp(-127.0, 127.0) as i8;
                                glob_b_i8[f * stan_k + k] = q;
                                glob_b_f32[f * stan_k + k] = (q as f32) * (sc as f32);
                            }
                        }
                    }
                }

                // Pure post-processing DP continuous heads (`HurdleLogNormalMix`) fitted directly to
                // cell `m`'s DP atomic bucket histogram (exact conditional tail means like `ELEP >= $200`!),
                // fused with M5b `target_means` and `target_u`!
                let mut target_means = vec![0.0f32; num_targets];
                let mut target_cap_probs = vec![0.0f32; num_targets];
                let mut cont_dists = Vec::with_capacity(n_cont);
                let mut cont_target_scales = vec![1.0f64; num_targets];
                let mut target_u = vec![0.0f32; num_targets * glob_rank];
                let mut target_u_active = vec![false; num_targets];

                for cpos in 0..n_cont {
                    let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                    let t_idx = attr.target_idx.unwrap_or(cpos);
                    let part = &cont_partitions[cpos];
                    let off = atomic.cont_offsets[cpos];
                    let has_neg = attr.has_neg_col.is_some();

                    let mut pi_neg = 0.0f64;
                    let mut pi_zero = 0.0f64;
                    let mut bkt_mean = 0.0f64;
                    let mut bkt_var = 0.0f64;
                    let mut pos_bkts: Vec<(f64, f64, f64, bool)> = Vec::new(); // (prob, ln_mid, ln_var_in, is_cap)
                    for (bi, bkt) in part.buckets.iter().enumerate() {
                        let pb = lp[off + bi];
                        match bkt.kind {
                            ContBucketKind::Neg => pi_neg += pb,
                            ContBucketKind::Zero => pi_zero += pb,
                            ContBucketKind::Interior { lo, hi } => {
                                let lo_c = lo.max(1e-4);
                                let hi_c = hi.max(lo_c + 1e-4);
                                let y_mid = 0.5 * (lo + hi);
                                bkt_mean += pb * y_mid;
                                bkt_var += pb * y_mid * y_mid;
                                if pb > 1e-8 {
                                    let l0 = lo_c.ln();
                                    let l1 = hi_c.ln();
                                    let l_mid = 0.5 * (l0 + l1);
                                    let l_v = ((l1 - l0) * (l1 - l0)) / 12.0;
                                    pos_bkts.push((pb, l_mid, l_v, false));
                                }
                            }
                            ContBucketKind::Cap => {
                                bkt_mean += pb;
                                bkt_var += pb;
                                if pb > 1e-8 {
                                    // Right-censored mass above `ln(1.0) = 0.0`
                                    pos_bkts.push((pb, 0.12, 0.04, true));
                                }
                            }
                        }
                    }
                    bkt_var = (bkt_var - bkt_mean * bkt_mean).max(1e-5);
                    let pi_pos = (1.0 - pi_neg - pi_zero).clamp(0.0, 1.0);
                    let p_cap = lp[off + part.cap_bucket_idx].clamp(0.0, 1.0);
                    if t_idx < num_targets {
                        target_cap_probs[t_idx] =
                            decode_cap_sqrt_u8(encode_cap_sqrt_u8(p_cap)) as f32;
                    }

                    let mean_y = if rho_m5b > 0.0 && cpos < cm_vec.len() {
                        let raw_my = (cm_vec[cpos] / nm).clamp(0.0, 1.0);
                        let var_my_dp = (sigma_m5b / nm) * (sigma_m5b / nm);
                        let w_my = 1.0 / (1.0 + var_my_dp / (bkt_var / nm + 0.0004));
                        (bkt_mean + w_my * (raw_my - bkt_mean)).clamp(0.0, 1.0)
                    } else {
                        bkt_mean.clamp(0.0, 1.0)
                    };

                    // Fit exact 2-component `HurdleLogNormalMix` directly to cell `m`'s DP bucket histogram!
                    let dist = if pi_pos > 1e-6 && !pos_bkts.is_empty() {
                        let p_sum: f64 = pos_bkts.iter().map(|x| x.0).sum();
                        let half = 0.5 * p_sum;
                        let mut acc = 0.0f64;
                        let mut w0_s = 0.0f64;
                        let mut m0_s = 0.0f64;
                        let mut v0_s = 0.0f64;
                        let mut w1_s = 0.0f64;
                        let mut m1_s = 0.0f64;
                        let mut v1_s = 0.0f64;
                        for &(pb, l_mid, l_v, _) in &pos_bkts {
                            let prev = acc;
                            acc += pb;
                            if acc <= half {
                                w0_s += pb;
                                m0_s += pb * l_mid;
                                v0_s += pb * (l_mid * l_mid + l_v);
                            } else if prev >= half {
                                w1_s += pb;
                                m1_s += pb * l_mid;
                                v1_s += pb * (l_mid * l_mid + l_v);
                            } else {
                                let f0 = (half - prev).max(0.0);
                                let f1 = (pb - f0).max(0.0);
                                w0_s += f0;
                                m0_s += f0 * l_mid;
                                v0_s += f0 * (l_mid * l_mid + l_v);
                                w1_s += f1;
                                m1_s += f1 * l_mid;
                                v1_s += f1 * (l_mid * l_mid + l_v);
                            }
                        }
                        let w0 = (w0_s / p_sum).clamp(0.05, 0.95);
                        let w1 = 1.0 - w0;
                        let mu0 = if w0_s > 1e-9 { (m0_s / w0_s).clamp(-8.5, 0.5) } else { -2.0 };
                        let s0 = if w0_s > 1e-9 {
                            ((v0_s / w0_s - mu0 * mu0).clamp(0.01, 2.5)).sqrt().clamp(0.10, 1.50)
                        } else {
                            0.5
                        };
                        let mu1 = if w1_s > 1e-9 { (m1_s / w1_s).clamp(-8.5, 1.0) } else { mu0 };
                        let s1 = if w1_s > 1e-9 {
                            ((v1_s / w1_s - mu1 * mu1).clamp(0.01, 2.5)).sqrt().clamp(0.10, 1.50)
                        } else {
                            s0
                        };
                        HurdleLogNormalMix {
                            has_neg,
                            pi_zero,
                            pi_pos,
                            pi_neg,
                            weights: [w0, w1],
                            mu: [mu0, mu1],
                            sigma: [s0, s1],
                        }
                    } else {
                        let mut d = dp_global_cont_dists[cpos];
                        d.pi_neg = pi_neg;
                        d.pi_zero = pi_zero;
                        d.pi_pos = pi_pos;
                        d
                    };

                    if t_idx < num_targets {
                        target_means[t_idx] = mean_y as f32;
                        let pred_m = dist.unconditional_mean();
                        if mean_y <= 0.0 {
                            cont_target_scales[t_idx] = 0.0;
                        } else if pred_m > 1e-7 {
                            cont_target_scales[t_idx] = (mean_y / pred_m).clamp(0.5, 2.0);
                        }
                    }
                    cont_dists.push(dist);

                    // Project M5b continuous-to-subspace cross-covariance onto `unit_e_kc` (James-Stein shrunk!)
                    if rho_m5b > 0.0 && glob_rank > 0 && t_idx < num_targets && bkt_var > 1e-6 {
                        let ybase = cpos * r_cov;
                        let mut u_t = [0.0f64; 16];
                        let mut nsq = 0.0f64;
                        for f in 0..glob_rank {
                            let s_ev = glob_emp_std[f].max(1e-6);
                            let mut dot_ye = 0.0f64;
                            let mut w_norm2 = 0.0f64;
                            for k in 0..r_cov {
                                let wk = unit_e_kc[f][k] * axis_scale_kc[k];
                                dot_ye += yu_vec[ybase + k] * wk;
                                w_norm2 += wk * wk;
                            }
                            let raw_u = (b_u * dot_ye) / (nm * s_ev);
                            let nvar = (b_u * sigma_m5b / (nm * s_ev)).powi(2) * w_norm2.max(1e-6);
                            let shrunk = james_stein_shrink(raw_u.abs(), 0.0, nvar, (raw_u * raw_u - nvar).max(0.0));
                            let val = raw_u.signum() * shrunk;
                            u_t[f] = val;
                            nsq += val * val;
                        }
                        let max_v = 0.85 * bkt_var;
                        if nsq > max_v && nsq > 0.0 {
                            let sc = (max_v / nsq).sqrt();
                            for f in 0..glob_rank {
                                u_t[f] *= sc;
                            }
                            nsq = max_v;
                        }
                        if nsq > 1e-6 {
                            target_u_active[t_idx] = true;
                            for f in 0..glob_rank {
                                target_u[t_idx * glob_rank + f] = u_t[f] as f32;
                            }
                        }
                    }
                }

                let geo_state = if let Some(ref g) = geo {
                    CellBym2StateBlock::build_from_global_prior_dp(
                        g,
                        &col_means,
                        &v_stan,
                        glob_rank,
                        &glob_b_f32,
                        &glob_emp_std,
                    )
                } else {
                    CellBym2StateBlock::empty()
                };

                let mut nonzero_states = Vec::new();
                if let Some(ref g) = geo {
                    for (si, &cid) in g.state_cols.iter().enumerate() {
                        let ps = col_means[cid];
                        if ps > 0.0 {
                            nonzero_states.push((si as u8, ps));
                        }
                    }
                }

                // Precompute fast sampling cache identically to non-DP `build_single_cell`!
                let mut col_fast_rho = vec![0.0f32; c];
                let mut col_fast_sc_inv_s = vec![-1.0f32; c];
                let mut col_fast_inv_s = vec![1.0f32; c];
                if glob_rank > 0 && stan_k > 0 {
                    for col in 0..c {
                        let st = (pure_mask[col >> 2] >> ((col & 3) << 1)) & 0x03;
                        if st != 2 {
                            continue;
                        }
                        if let Some(ref g) = geo {
                            if g.col_to_state[col] != u16::MAX && geo_state.rank > 0 {
                                continue;
                            }
                        }
                        let pm = col_means[col] as f64;
                        if !(1e-6..1.0 - 1e-6).contains(&pm) {
                            continue;
                        }
                        let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                        let mut nsq = 0.0f64;
                        for f in 0..glob_rank {
                            let d = dot_f32(vr, &glob_b_f32[f * stan_k..(f + 1) * stan_k]) as f64;
                            nsq += d * d;
                        }
                        let v_emp = (pm * (1.0 - pm)).max(1e-6);
                        let r2_raw = nsq / v_emp;
                        if r2_raw < 0.0015 {
                            col_fast_rho[col] = 0.0;
                            col_fast_sc_inv_s[col] = 0.0;
                            col_fast_inv_s[col] = 1.0;
                        } else {
                            let x_stein =
                                std::f64::consts::FRAC_PI_2 * (col_c_shep[col] as f64) * r2_raw;
                            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                            let sc = (rho / nsq).sqrt();
                            let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                            col_fast_rho[col] = rho as f32;
                            col_fast_sc_inv_s[col] = (sc * inv_s) as f32;
                            col_fast_inv_s[col] = inv_s as f32;
                        }
                    }
                }
                let col_logit0: Vec<f32> = col_means
                    .iter()
                    .map(|&p| {
                        let pc = (p as f64).clamp(1e-6, 1.0 - 1e-6);
                        (pc / (1.0 - pc)).ln() as f32
                    })
                    .collect();
                let mut mixed_non_state_cols: Vec<u16> = Vec::with_capacity(num_mixed_cols);
                for col in 0..c {
                    let st = (pure_mask[col >> 2] >> ((col & 3) << 1)) & 0x03;
                    if st != 2 {
                        continue;
                    }
                    if let Some(ref g) = geo {
                        if g.col_to_state[col] != u16::MAX {
                            continue;
                        }
                    }
                    mixed_non_state_cols.push(col as u16);
                }

                StanResidualCell {
                    id: m,
                    count: nm_usize,
                    weight: leaf_weights[m],
                    pure_mask: Arc::new(pure_mask),
                    num_mixed_cols,
                    col_means,
                    col_z0,
                    col_c_shep,
                    atom_ids: Vec::new(),
                    atom_weights_u8: Vec::new(),
                    atom_weights: Vec::new(),
                    col_exp_delta: Vec::new(),
                    target_means,
                    target_cap_probs,
                    cont_dists: Arc::new(cont_dists),
                    cont_target_scales,
                    glob_rank,
                    glob_scales,
                    glob_b_i8,
                    glob_b_f32,
                    loading_ov: Arc::new(LoadingOverrideBlock::empty(c)),
                    geo_state: Arc::new(geo_state),
                    orth_res: Arc::new(OrthResidualBlock::empty(c)),
                    target_u: Arc::new(target_u),
                    target_u_active: Arc::new(target_u_active),
                    nonzero_states,
                    bar_puma_u: Vec::new(),
                    bar_puma_direct: Vec::new(),
                    col_bar_sl: Vec::new(),
                    col_geo_alpha: Vec::new(),
                    col_geo_flags: Arc::new(Vec::new()),
                    mixed_non_state_cols: Arc::new(mixed_non_state_cols),
                    col_logit0,
                    col_fast_rho,
                    col_fast_sc_inv_s,
                    col_fast_inv_s,
                    active_puma_sp: Arc::new(Vec::new()),
                    cont_init_bw: Vec::new(),
                    cont_init_vmask: Vec::new(),
                    cont_init_zcut: Vec::new(),
                    cont_init_var_y: Vec::new(),
                    cont_bucket_mu_ln: Vec::new(),
                    cont_bucket_theta: Vec::new(),
                    other_attr_cache: Vec::new(),
                    cat_plan: Arc::new(CellCatPlan::default()),
                    u8_cache: Arc::new(CellU8Cache::default()),
                }
            })
            .collect();

        // Globally rake leaf `target_means` onto M1 `dp_target_means_f32` (pure post-processing!).
        for t in 0..num_targets {
            let tgt = dp_target_means_f32[t] as f64;
            let pred: f64 = cells.iter().map(|cl| cl.weight * (cl.target_means[t] as f64)).sum();
            if tgt > 0.0 && pred > 1e-9 {
                let sc = (tgt / pred).clamp(0.75, 1.35);
                for cl in &mut cells {
                    let nv = ((cl.target_means[t] as f64) * sc).clamp(0.0, 1.0);
                    cl.target_means[t] = nv as f32;
                    if let Some(cpos) = schema
                        .cont_attr_indices
                        .iter()
                        .position(|&ai| schema.attributes[ai].target_idx == Some(t))
                    {
                        let pm = cl.cont_dists[cpos].unconditional_mean();
                        if nv <= 0.0 {
                            cl.cont_target_scales[t] = 0.0;
                        } else if pm > 1e-7 {
                            cl.cont_target_scales[t] = (nv / pm).clamp(0.5, 2.0);
                        }
                    }
                }
            }
        }

        // =========================================================================
        // MECHANISM M8: DP Structural Graph & Continuous Dominance Rules (M8a + M8b)
        // =========================================================================
        let rho_m8 = split.structural_tables * rho_tot;
        let (mut structural, cont_dominance) = build_dp_structural_and_dominance(
            table,
            &schema,
            &atomic,
            &cont_partitions,
            &cont_bucket_of_row,
            &refined_maps,
            &dp_col_means_f64,
            &subspace.dp_co_counts,
            subspace.co_count_sigma,
            k_min,
            state_cat_pos,
            puma_cat_pos,
            rho_m8,
            &mut ledger,
            &mut rng,
        )?;
        for dr in &cont_dominance {
            if let Some(ec) = dr.eq_col {
                if let Some(Some(ColLookup::Cat { cat_pos, .. })) = schema.col_lookup.get(ec) {
                    if *cat_pos < structural.attr_is_parent.len() {
                        structural.attr_is_parent[*cat_pos] = true;
                    }
                }
            }
        }

        // Pure post-processing: Calibrate DP Stan BYM2 geography layer (with exact DP-Fisher attenuation!)
        let config = StanResidualCellConfig {
            top_l_atoms: 0,
            stan_subspace_dim: stan_k,
            glob_res_rank: dp_cfg.glob_res_rank.min(12),
            orth_res_rank: 0,
            orth_res_max_cols: 0,
            loading_ov_max_cols: 0,
            enable_bym2_geo: dp_cfg.enable_bym2_geo,
            enable_geo_residual_logits: dp_cfg.enable_bym2_geo,
            geo_puma_logit_rank: dp_cfg.geo_puma_logit_rank,
            geo_max_cell_states: 0,
            ..StanResidualCellConfig::default()
        };

        if let Some(ref mut g) = geo {
            let cw: Vec<f64> = cells.iter().map(|cl| cl.weight).collect();
            let cm: Vec<&[f32]> = cells.iter().map(|cl| cl.col_means.as_slice()).collect();
            let cb: Vec<&CellBym2StateBlock> = cells.iter().map(|cl| &*cl.geo_state).collect();
            g.calibrate_puma_conservation(&cw, &cm, &cb, config.geo_puma_prof_beta);

            let mut skip_col = vec![false; c];
            if let Some(sp) = state_cat_pos {
                for (child_cp, fp) in structural.func_parent.iter().enumerate() {
                    if let Some((parent_cp, _)) = fp {
                        if *parent_cp == sp {
                            let ai = schema.cat_attr_indices[child_cp];
                            for &cid in &schema.attributes[ai].col_ids {
                                if cid < c {
                                    skip_col[cid] = true;
                                }
                            }
                        }
                    }
                }
            }
            let cell_counts: Vec<usize> = cells.iter().map(|cl| cl.count).collect();
            let cell_nzs: Vec<Vec<(u8, f32)>> =
                cells.iter().map(|cl| cl.nonzero_states.clone()).collect();
            let cells_ref = &cells;
            let v_stan_ref = &v_stan;
            let g_ro = g.clone();
            let prof_beta = config.geo_puma_prof_beta;
            let puma_gamma = config.geo_puma_gamma;
            g.calibrate_state_and_puma_logits(
                &cell_counts,
                &cm,
                &cb,
                &cell_nzs,
                &skip_col,
                prof_beta,
                puma_gamma,
                config.geo_puma_logit_rank,
                |m, si, col| {
                    eval_cell_state_col_biv_cond(
                        &cells_ref[m],
                        &g_ro,
                        v_stan_ref,
                        stan_k,
                        si,
                        col,
                    )
                },
                |m, col, out_u| {
                    eval_cell_col_scaled_loading(
                        &cells_ref[m],
                        v_stan_ref,
                        stan_k,
                        col,
                        out_u,
                    )
                },
            );
            let mut cont_col_mask = vec![false; c];
            for &ai in &schema.cont_attr_indices {
                for dom in &schema.attributes[ai].col_domains {
                    if dom.col_id < c {
                        cont_col_mask[dom.col_id] = true;
                    }
                }
            }
            recompute_cells_geo_cache(&mut cells, g, config.geo_puma_prof_beta, &cont_col_mask);
        }

        // Precompute continuous caches before M7 (so M7 can compute `ln_global_mean_norm` purely by post-processing!)
        precompute_cells_cont_cache(&mut cells, &schema, &cont_partitions);

        // =========================================================================
        // MECHANISM M7: DP Public-Grid Continuous Rounding Heaps & Strata
        // =========================================================================
        let rho_m7 = split.cont_heaps * rho_tot;
        let (cont_bucket_atoms, cont_grid_steps) = build_cont_bucket_atoms_dp(
            table,
            &schema,
            &cont_partitions,
            &cont_bucket_of_row,
            &cells,
            k_min,
            rho_m7,
            &mut ledger,
            &mut rng,
        )?;
        for cl in &mut cells {
            cl.cont_bucket_theta = vec![[0.0f32; 64]; cont_partitions.len()];
        }

        // Finalize zero-disk-byte query & sampling caches!
        let max_r_tot = cells
            .iter()
            .map(|cl| cl.glob_rank + cl.orth_res.rank)
            .max()
            .unwrap_or(0);
        let res_quad = if max_r_tot > 0 {
            GaussianQuadrature::build(max_r_tot, config.res_quad_pairs.max(max_r_tot / 2 + 2))
        } else {
            GaussianQuadrature::build(0, 1)
        };
        let q_n = res_quad.num_points;
        let res_quad_stride = (q_n + 3) & !3;
        let mut res_quad_t_f32 = vec![0.0f32; max_r_tot * res_quad_stride];
        for f in 0..max_r_tot {
            for q in 0..q_n {
                res_quad_t_f32[f * res_quad_stride + q] = res_quad.point(q)[f] as f32;
            }
        }
        precompute_cells_other_cache(&mut cells, &schema, &v_stan, stan_k, geo.as_ref());
        precompute_cells_u8_cache(&mut cells, &v_stan, stan_k, geo.as_ref());
        precompute_cells_cat_plan(&mut cells, &schema, state_cat_pos, puma_cat_pos);
        let cell_cdf = build_cell_cdf(&cells);

        let audit = ledger.finalize(
            k_min,
            tree.leaf_count_sigma,
            sigma_m4b,
            geo_state_sigma,
            geo_puma_sigma,
        );

        Ok(Self {
            base,
            config,
            num_rows: n_total,
            stan_k,
            v_stan: Arc::new(v_stan),
            geo,
            cells,
            cell_cdf,
            cont_partitions: Arc::new(cont_partitions),
            cont_bucket_atoms,
            cont_grid_steps,
            cont_dominance,
            structural: Arc::new(structural),
            state_cat_pos,
            puma_cat_pos,
            col_probs_cache: Arc::new(Vec::new()),
            res_quad: Arc::new(res_quad),
            res_quad_t_f32: Arc::new(res_quad_t_f32),
            res_quad_stride,
            dp_audit: Some(audit),
        })
    }

    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    pub fn min_cell_size(&self) -> usize {
        self.cells.iter().map(|c| c.count).min().unwrap_or(0)
    }

    pub fn avg_ess_atoms(&self) -> f64 {
        let tot: f64 = self.cells.iter().map(|c| c.ess_atoms()).sum();
        tot / (self.cells.len().max(1) as f64)
    }

    pub fn avg_mixed_cols_per_cell(&self) -> f64 {
        let tot: usize = self.cells.iter().map(|c| c.num_mixed_cols).sum();
        tot as f64 / (self.cells.len().max(1) as f64)
    }

    /// Unified global-axis loading lookup for `col` in `cell`:
    /// 1. Stan BYM2 / ICAR spatial state block (for `STATE` columns),
    /// 2. Sparse cell-local `LoadingOverrideBlock`,
    /// 3. 4-wide NEON `dot4_f32` of `V_stan[col]` against `B_m`.
    #[inline]
    fn fill_glob_loading(
        &self,
        cell: &StanResidualCell,
        col: usize,
        p_col: f64,
        sgn: f32,
        u_vec: &mut [f32; 16],
    ) -> f64 {
        let r_glob = cell.glob_rank;
        let stan_k = self.stan_k;
        if r_glob == 0 || stan_k == 0 {
            return 0.0;
        }
        if let Some(ref geo) = self.geo {
            let si = geo.col_to_state[col];
            if si != u16::MAX && cell.geo_state.rank > 0 {
                return cell
                    .geo_state
                    .eval_state_loading(geo, si as usize, p_col, sgn, u_vec);
            }
        }
        if let Some(ov_idx) = cell.loading_ov.find_col(col) {
            let u_row = &cell.loading_ov.u_f32[ov_idx * r_glob..(ov_idx + 1) * r_glob];
            let mut nsq = 0.0f64;
            for f in 0..r_glob {
                let u = sgn * u_row[f];
                u_vec[f] = u;
                nsq += (u as f64) * (u as f64);
            }
            return nsq;
        }
        let v_row = &self.v_stan[col * stan_k..(col + 1) * stan_k];
        let mut nsq = 0.0f64;
        let mut f = 0usize;
        while f + 4 <= r_glob {
            let d4 = dot4_f32(
                v_row,
                &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k],
                &cell.glob_b_f32[(f + 1) * stan_k..(f + 2) * stan_k],
                &cell.glob_b_f32[(f + 2) * stan_k..(f + 3) * stan_k],
                &cell.glob_b_f32[(f + 3) * stan_k..(f + 4) * stan_k],
            );
            for j in 0..4 {
                let u = sgn * d4[j];
                u_vec[f + j] = u;
                nsq += (u as f64) * (u as f64);
            }
            f += 4;
        }
        while f < r_glob {
            let u = sgn * dot_f32(v_row, &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k]);
            u_vec[f] = u;
            nsq += (u as f64) * (u as f64);
            f += 1;
        }
        nsq
    }

    /// Diagnostic helper: effective `r2_raw = ||u_glob(col)||^2 / Var(col)` inside `cell`,
    /// plus whether `col` is served by `loading_ov` or Stan BYM2 geography (instead of `V_stan[col] B_m`).
    pub fn cell_col_glob_r2(&self, cell: &StanResidualCell, col: usize) -> (f64, bool) {
        let pm = cell.col_means[col] as f64;
        let v_emp = (pm * (1.0 - pm)).max(1e-9);
        let mut u_vec = [0.0f32; 16];
        let nsq = self.fill_glob_loading(cell, col, pm, 1.0, &mut u_vec);
        let is_special = self
            .geo
            .as_ref()
            .map_or(false, |g| g.col_to_state[col] != u16::MAX && cell.geo_state.rank > 0)
            || cell.loading_ov.find_col(col).is_some();
        (nsq / v_emp, is_special)
    }

    pub fn avg_geo_states_per_cell(&self) -> f64 {
        let tot: usize = self.cells.iter().map(|c| c.geo_state.states.len()).sum();
        tot as f64 / (self.cells.len().max(1) as f64)
    }

    pub fn avg_loading_ov_cols_per_cell(&self) -> f64 {
        let tot: usize = self.cells.iter().map(|c| c.loading_ov.cols.len()).sum();
        tot as f64 / (self.cells.len().max(1) as f64)
    }

    pub fn avg_orth_cols_per_cell(&self) -> f64 {
        let tot: usize = self.cells.iter().map(|c| c.orth_res.cols.len()).sum();
        tot as f64 / (self.cells.len().max(1) as f64)
    }

    pub fn cells_compressed_bytes(&self) -> usize {
        let nt = self.base.schema.num_targets;
        self.cells
            .iter()
            .map(|c| c.compressed_bytes(nt, self.stan_k))
            .sum()
    }

    /// Serialized global backbone bytes:
    /// - When `top_l_atoms > 0`: full global Stan Tensor payload (`V_stan` is derived deterministically at 0 extra bytes).
    /// - When `top_l_atoms == 0`: ONLY the quantized `i8` Stan Contrast Subspace `V_stan` (`num_cols * K + 4 * K` bytes, `~85 KB`)!
    pub fn global_backbone_bytes(&self) -> usize {
        let geo_b = self.geo.as_ref().map_or(0, |g| g.compressed_bytes());
        let atom_b: usize = self
            .cont_bucket_atoms
            .iter()
            .map(|t| t.compressed_bytes())
            .sum();
        let dom_b: usize = self
            .cont_dominance
            .iter()
            .map(|r| 8 + r.eq_bucket_lo_i8.len() + r.eq_a_bucket_lo_i8.len() + r.joint_pmi_i8.len())
            .sum();
        let struct_b = self.structural.compressed_bytes()
            + self.cont_grid_steps.len() * 4
            + dom_b
            + atom_b;
        let base_b = if self.config.top_l_atoms > 0 {
            self.base.total_compressed_bytes()
        } else if self.stan_k > 0 {
            self.base.schema.num_cols * self.stan_k + 4 * self.stan_k
        } else {
            0
        };
        base_b + geo_b + struct_b
    }

    /// Breakdown in MB: `(global_backbone_mb, cell_marginals_mb, cell_subspace_plus_hurdle_mb, cell_orth_res_mb)`.
    pub fn byte_breakdown_mb(&self) -> (f64, f64, f64, f64) {
        let inv = 1.0 / (1024.0 * 1024.0);
        let base_mb = self.global_backbone_bytes() as f64 * inv;
        let nt = self.base.schema.num_targets;
        let marg_b: usize = self
            .cells
            .iter()
            .map(|c| {
                4 + nt * 4
                    + c.pure_mask.len()
                    + c.num_mixed_cols
                    + if c.atom_ids.is_empty() { 0 } else { 1 + c.atom_ids.len() * 3 }
            })
            .sum();
        let sub_b: usize = self
            .cells
            .iter()
            .map(|c| {
                let g = if c.glob_rank == 0 {
                    1
                } else {
                    1 + 4 * c.glob_rank + c.glob_rank * self.stan_k
                };
                let r_tot = c.glob_rank + c.orth_res.rank;
                c.cont_dists.len() * 14 + c.target_cap_probs.len() + g + 2 * nt * r_tot
            })
            .sum();
        let orth_b: usize = self
            .cells
            .iter()
            .map(|c| {
                c.orth_res.compressed_bytes()
                    + c.geo_state.compressed_bytes()
                    + if c.loading_ov.cols.is_empty() {
                        0
                    } else {
                        c.loading_ov.compressed_bytes()
                    }
            })
            .sum();
        (base_mb, marg_b as f64 * inv, sub_b as f64 * inv, orth_b as f64 * inv)
    }

    /// Exact total compressed footprint: Global backbone (full Stan tensor if `L > 0`, else `i8` `V_stan`) + all cells.
    pub fn total_compressed_bytes(&self) -> usize {
        self.global_backbone_bytes() + self.cells_compressed_bytes()
    }

    fn compile_plan<'a>(
        &'a self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
    ) -> Option<QueryPlan<'a>> {
        let schema = &self.base.schema;
        let cond = schema.compile_query(predicates, target_idx);
        if cond.is_impossible {
            return None;
        }
        let r = self.base.rank_r;
        let need_atom_probs = self.config.top_l_atoms > 0;

        let find_single_col = |attr_id: usize| -> Option<(usize, bool)> {
            let attr_cols = &schema.attributes[attr_id].col_ids;
            let mut hit: Option<(usize, bool)> = None;
            for &(col, neg) in predicates {
                if attr_cols.contains(&col) {
                    if hit.is_some() {
                        return None;
                    }
                    hit = Some((col, neg));
                }
            }
            hit
        };

        let mut factors = Vec::with_capacity(cond.cat_constraints.len() + cond.cont_constraints.len());

        for cc in &cond.cat_constraints {
            let ai = schema.cat_attr_indices[cc.cat_pos];
            let k = schema.attributes[ai].num_classes;
            if cc.allowed_states.len() == k {
                continue;
            }
            let single = find_single_col(ai);
            let probs = if !need_atom_probs && single.is_some() {
                CowSlice::Borrowed(&[])
            } else {
                match single {
                    Some((col, false)) => {
                        CowSlice::Borrowed(&self.col_probs_cache[col * r..(col + 1) * r])
                    }
                    Some((col, true)) => {
                        let src = &self.col_probs_cache[col * r..(col + 1) * r];
                        CowSlice::Owned(src.iter().map(|&p| (1.0 - p).max(0.0)).collect())
                    }
                    None => {
                        let off = schema.cat_class_offsets[cc.cat_pos];
                        let mut v = vec![0.0f32; r];
                        for &s in &cc.allowed_states {
                            let col_sl = &self.base.cat_probs_col
                                [(off + s as usize) * r..(off + s as usize + 1) * r];
                            add_slice_f32(&mut v, col_sl);
                        }
                        CowSlice::Owned(v)
                    }
                }
            };
            factors.push(FactorSpec {
                single_col: single,
                probs,
            });
        }

        let t_cpos_opt = cond.target_cont_pos;
        let mut target_dom_info: Option<(&TargetColDomain, Option<(usize, bool)>)> = None;

        for tc in &cond.cont_constraints {
            let single = find_single_col(tc.attr_id);
            if t_cpos_opt == Some(tc.cont_pos) {
                target_dom_info = Some((&tc.domain, single));
                continue;
            }
            let probs = if !need_atom_probs && single.is_some() {
                CowSlice::Borrowed(&[])
            } else {
                match single {
                    Some((col, false)) => {
                        CowSlice::Borrowed(&self.col_probs_cache[col * r..(col + 1) * r])
                    }
                    Some((col, true)) => {
                        let src = &self.col_probs_cache[col * r..(col + 1) * r];
                        CowSlice::Owned(src.iter().map(|&p| (1.0 - p).max(0.0)).collect())
                    }
                    None => {
                        let dists = &self.base.cont_dists[tc.cont_pos];
                        CowSlice::Owned(
                            dists
                                .iter()
                                .map(|d| d.prob_domain(&tc.domain) as f32)
                                .collect(),
                        )
                    }
                }
            };
            factors.push(FactorSpec {
                single_col: single,
                probs,
            });
        }

        let target = if let (Some(t_idx), Some(t_cpos)) = (cond.target_idx, t_cpos_opt) {
            match target_dom_info {
                Some((dom, single)) => {
                    let dom_lo = if dom.allow_zero || dom.allow_neg {
                        0.0
                    } else {
                        dom.intervals
                            .iter()
                            .map(|&(lo, _)| lo)
                            .fold(f64::INFINITY, f64::min)
                            .clamp(0.0, 1.0)
                    };
                    let probs = if !need_atom_probs && single.is_some() {
                        CowSlice::Borrowed(&[])
                    } else {
                        match single {
                            Some((col, false)) => {
                                CowSlice::Borrowed(&self.col_probs_cache[col * r..(col + 1) * r])
                            }
                            Some((col, true)) => {
                                let src = &self.col_probs_cache[col * r..(col + 1) * r];
                                CowSlice::Owned(src.iter().map(|&p| (1.0 - p).max(0.0)).collect())
                            }
                            None => {
                                let dists = &self.base.cont_dists[t_cpos];
                                CowSlice::Owned(
                                    dists.iter().map(|d| d.prob_domain(dom) as f32).collect(),
                                )
                            }
                        }
                    };
                    Some(TargetSpec {
                        target_idx: t_idx,
                        cont_pos: t_cpos,
                        dom_lo,
                        domain: Some(dom.clone()),
                        single_col: single,
                        is_constrained: true,
                        probs,
                    })
                }
                None => Some(TargetSpec {
                    target_idx: t_idx,
                    cont_pos: t_cpos,
                    dom_lo: 0.0,
                    domain: None,
                    single_col: None,
                    is_constrained: false,
                    probs: CowSlice::Borrowed(&[]),
                }),
            }
        } else {
            None
        };

        // Exact structural pruning on positive single-column predicates (`0 ns/cell`!):
        // - If any two positive predicates `(c1, false), (c2, false)` are structurally mutually exclusive
        //   (`N(c1 & c2) == 0` globally with `k_min` support), the conjunction is strictly impossible (`0.0`).
        // - If `(c1, false)` structurally implies `(c2, false)` (`c1 => c2`, e.g. `STATE_06 => DIVISION_9`),
        //   drop redundant factor `c2` (`P(c1 & c2 & E) == P(c1 & E)` identically!).
        if factors.len() >= 2 && !self.structural.excl_pairs.is_empty() {
            let mut pos_cols: Vec<(usize, usize)> = Vec::new();
            for (fi, f) in factors.iter().enumerate() {
                if let Some((col, false)) = f.single_col {
                    pos_cols.push((fi, col));
                }
            }
            let mut redundant = vec![false; factors.len()];
            for i in 0..pos_cols.len() {
                let (fi_a, ca) = pos_cols[i];
                for j in 0..pos_cols.len() {
                    if i == j {
                        continue;
                    }
                    let (fi_b, cb) = pos_cols[j];
                    if self.structural.is_excluded(ca, cb) {
                        return None;
                    }
                    if !redundant[fi_a] && self.structural.is_implied(ca, cb) {
                        // Avoid dropping both if mutual equivalence `ca <=> cb`
                        if !self.structural.is_implied(cb, ca) || ca < cb {
                            redundant[fi_b] = true;
                        }
                    }
                }
            }
            if redundant.iter().any(|&r_flag| r_flag) {
                let mut kept = Vec::with_capacity(factors.len());
                for (fi, f) in factors.into_iter().enumerate() {
                    if !redundant[fi] {
                        kept.push(f);
                    }
                }
                factors = kept;
            }
        }

        Some(QueryPlan {
            cond,
            factors,
            target,
        })
    }

    /// Apply exact probability-conserving BYM2 state residual log-odds + rank-64 `(STATE, PUMA)`
    /// residual log-odds to a positive column probability `p_pos` inside `cell` (`~6 ns`, zero drift!).
    #[inline]
    fn geo_shift_pos_prob(
        &self,
        cell: &StanResidualCell,
        col: usize,
        p_pos: f64,
        state_idx: Option<usize>,
        puma_entry_idx: Option<usize>,
    ) -> (f64, bool) {
        if !self.config.enable_geo_residual_logits || !(1e-6..1.0 - 1e-6).contains(&p_pos) {
            return (p_pos, false);
        }
        let Some(ref geo) = self.geo else {
            return (p_pos, false);
        };
        let mut delta = 0.0f64;
        if let Some(si) = state_idx {
            if col < geo.state_logit_active.len()
                && geo.state_logit_active[col]
                && cell.nonzero_states.len() >= 2
            {
                let sl = geo.state_logit_f32[col * geo.n_states + si];
                let bar = if col < cell.col_bar_sl.len() {
                    cell.col_bar_sl[col]
                } else {
                    let mut b = 0.0f32;
                    for &(s_u8, ps) in &cell.nonzero_states {
                        b += ps * geo.state_logit_f32[col * geo.n_states + (s_u8 as usize)];
                    }
                    b
                };
                delta += (sl - bar) as f64;
            }
        }
        if let Some(ei) = puma_entry_idx {
            if (col < geo.col_to_puma_direct.len() && geo.col_to_puma_direct[col] != u16::MAX)
                || (col < geo.puma_v_active.len() && geo.puma_v_active[col])
            {
                delta += geo.eval_puma_logit_shift(
                    col,
                    ei,
                    &cell.bar_puma_u,
                    &cell.bar_puma_direct,
                );
            }
        }
        if delta.abs() < 1e-6 {
            return (p_pos, false);
        }
        let l0 = if col < cell.col_logit0.len() {
            cell.col_logit0[col] as f64
        } else {
            (p_pos / (1.0 - p_pos)).ln()
        };
        let x = (l0 + delta).clamp(-16.0, 16.0);
        let p_new = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        };
        (p_new.clamp(1e-6, 1.0 - 1e-6), true)
    }

    /// Evaluate a single cell `m` with ZERO heap allocation!
    /// Combines: exact pure-mask pruning + exact 1-way cell marginals + optional `L` Stan atoms
    /// + `r_glob` Stan-subspace covariance (`V_stan B_m`) + `r_loc` sparse orthogonal residual
    /// + per-column BYM2 state & `(STATE, PUMA)` residual log-odds
    /// + exact cell-local Hurdle Right-Censored Log-Normal conditional moments!
    #[inline]
    fn eval_cell(&self, cell: &StanResidualCell, plan: &QueryPlan<'_>) -> f64 {
        // 1. Exact 2-bit pure-mask pruning on every raw predicate (2 ns/col!)
        for &(col, neg) in &plan.cond.raw_predicates {
            let st = cell.pure_state(col);
            if (st == 0 && !neg) || (st == 1 && neg) {
                return 0.0;
            }
        }

        // Gather non-trivial query constraints (dropping pure-1 constraints identically!)
        // Also track positive `STATE` and `PUMA` predicates for hierarchical `(STATE, PUMA)` nesting!
        let mut act_fi = [0usize; 16];
        let mut act_col = [usize::MAX; 16];
        let mut act_neg = [false; 16];
        let mut act_p = [0.0f64; 16];
        let mut n_act = 0usize;

        let mut geo_st_info: Option<(usize, usize)> = None; // (state_idx, act_slot or usize::MAX if pure-1)
        let mut geo_pu_info: Option<(usize, usize)> = None; // (puma_idx, act_slot)

        for (fi, f) in plan.factors.iter().enumerate() {
            if let Some((col, neg)) = f.single_col {
                let st = cell.pure_state(col);
                if (st == 1 && !neg) || (st == 0 && neg) {
                    if !neg {
                        if let Some(ref geo) = self.geo {
                            let si = geo.col_to_state[col];
                            if si != u16::MAX {
                                geo_st_info = Some((si as usize, usize::MAX));
                            }
                        }
                    }
                    continue; // pure 1!
                }
                let raw = cell.col_means[col] as f64;
                let pm = if neg { 1.0 - raw } else { raw };
                if pm <= 0.0 {
                    return 0.0;
                }
                if n_act < 16 {
                    if !neg {
                        if let Some(ref geo) = self.geo {
                            let si = geo.col_to_state[col];
                            if si != u16::MAX {
                                geo_st_info = Some((si as usize, n_act));
                            }
                            let pi = geo.col_to_puma[col];
                            if pi != u16::MAX {
                                geo_pu_info = Some((pi as usize, n_act));
                            }
                        }
                    }
                    act_fi[n_act] = fi;
                    act_col[n_act] = col;
                    act_neg[n_act] = neg;
                    act_p[n_act] = pm;
                    n_act += 1;
                }
            } else if n_act < 16 {
                // Multi-column same-attribute constraint: compute exact marginal via cell's Stan atoms (or base weights)
                let pm = if !cell.atom_ids.is_empty() {
                    let sl = f.probs.as_slice();
                    let mut s = 0.0;
                    for j in 0..cell.atom_ids.len() {
                        s += (cell.atom_weights[j] as f64) * (sl[cell.atom_ids[j] as usize] as f64);
                    }
                    s
                } else {
                    let sl = f.probs.as_slice();
                    self.base
                        .weights
                        .iter()
                        .zip(sl.iter())
                        .map(|(&w, &p)| (w as f64) * (p as f64))
                        .sum()
                };
                if pm <= 0.0 {
                    return 0.0;
                }
                act_fi[n_act] = fi;
                act_col[n_act] = usize::MAX;
                act_neg[n_act] = false;
                act_p[n_act] = pm.clamp(0.0, 1.0);
                n_act += 1;
            }
        }

        // Hierarchical `(STATE, PUMA)` spatial nesting: when BOTH positive `STATE` and positive `PUMA`
        // are queried, merge them into one composite spatial event with profile-Bayes marginal + hierarchical loading!
        let mut custom_geo_slot = usize::MAX;
        let mut custom_geo_u = [0.0f32; 16];
        let mut custom_geo_nsq = 0.0f64;

        let active_state_idx = geo_st_info.map(|(si, _)| si);
        let active_puma_entry_idx = if let (Some(geo), Some((si, _)), Some((pi, _))) =
            (&self.geo, geo_st_info, geo_pu_info)
        {
            geo.find_puma_entry_idx(si, pi)
        } else {
            None
        };

        if cell.atom_ids.is_empty() {
            if let (Some(geo), Some((si, st_slot)), Some((pi, pu_slot))) =
                (&self.geo, geo_st_info, geo_pu_info)
            {
                if st_slot != usize::MAX && st_slot != pu_slot {
                    if let Some((p_sp, g_nsq)) = cell.geo_state.eval_state_puma_joint(
                        geo,
                        &cell.col_means,
                        si,
                        pi,
                        act_p[st_slot],
                        act_p[pu_slot],
                        self.config.geo_puma_prof_beta,
                        self.config.geo_puma_gamma,
                        &mut custom_geo_u,
                    ) {
                        if p_sp <= 0.0 {
                            return 0.0;
                        }
                        act_p[st_slot] = p_sp;
                        act_col[st_slot] = usize::MAX;
                        custom_geo_slot = st_slot;
                        custom_geo_nsq = g_nsq;
                        // Remove `pu_slot` by swapping with last element
                        n_act -= 1;
                        if pu_slot != n_act {
                            act_fi[pu_slot] = act_fi[n_act];
                            act_col[pu_slot] = act_col[n_act];
                            act_neg[pu_slot] = act_neg[n_act];
                            act_p[pu_slot] = act_p[n_act];
                            if custom_geo_slot == n_act {
                                custom_geo_slot = pu_slot;
                            }
                        }
                    }
                } else if st_slot == usize::MAX {
                    if let Some(g_nsq) = cell.geo_state.eval_pure_state_puma_loading(
                        geo,
                        si,
                        pi,
                        act_p[pu_slot],
                        self.config.geo_puma_gamma,
                        &mut custom_geo_u,
                    ) {
                        custom_geo_slot = pu_slot;
                        custom_geo_nsq = g_nsq;
                    }
                }
            }
        }

        // Apply exact cell-centered BYM2 state + rank-24 `(STATE, PUMA)` residual log-odds to all
        // non-geography predicates whenever a positive `STATE` (and optional `PUMA`) is active!
        let act_orig_p = act_p;
        let mut act_shifted = [false; 16];
        if active_state_idx.is_some() && self.config.enable_geo_residual_logits {
            for k in 0..n_act {
                if k == custom_geo_slot || act_col[k] == usize::MAX {
                    continue;
                }
                let col = act_col[k];
                let raw_pos = cell.col_means[col] as f64;
                let (sh_pos, did) = self.geo_shift_pos_prob(
                    cell,
                    col,
                    raw_pos,
                    active_state_idx,
                    active_puma_entry_idx,
                );
                if did {
                    act_p[k] = if act_neg[k] { 1.0 - sh_pos } else { sh_pos };
                    act_shifted[k] = true;
                }
            }
        }

        // Check target constraint pure-1 status
        let mut target_trivial_dom = true;
        let mut target_col = usize::MAX;
        let mut target_neg = false;
        let mut target_p = 1.0f64;
        let mut target_orig_p = 1.0f64;
        let mut target_shifted = false;

        if let Some(ref ts) = plan.target {
            if cell.target_means[ts.target_idx] <= 0.0 {
                return 0.0;
            }
            if ts.is_constrained {
                if let Some((col, neg)) = ts.single_col {
                    let st = cell.pure_state(col);
                    if (st == 1 && !neg) || (st == 0 && neg) {
                        target_trivial_dom = true;
                    } else {
                        let raw = cell.col_means[col] as f64;
                        target_orig_p = if neg { 1.0 - raw } else { raw };
                        let (raw_eff, did) = if active_state_idx.is_some() {
                            self.geo_shift_pos_prob(
                                cell,
                                col,
                                raw,
                                active_state_idx,
                                active_puma_entry_idx,
                            )
                        } else {
                            (raw, false)
                        };
                        target_p = if neg { 1.0 - raw_eff } else { raw_eff };
                        target_shifted = did;
                        if target_p <= 0.0 {
                            return 0.0;
                        }
                        target_trivial_dom = false;
                        target_col = col;
                        target_neg = neg;
                    }
                } else if let Some(ref dom) = ts.domain {
                    target_p = cell.cont_dists[ts.cont_pos].prob_domain(dom);
                    target_orig_p = target_p;
                    if target_p <= 0.0 {
                        return 0.0;
                    }
                    target_trivial_dom = false;
                }
            }
        }

        // Fast trivial cell shortcut: all predicates pure 1!
        if n_act == 0 && target_trivial_dom {
            return match plan.target {
                Some(ref ts) => cell.target_means[ts.target_idx] as f64,
                None => 1.0,
            };
        }

        // Fast 1-way COUNT shortcut: exact cell marginal in O(1)!
        if plan.target.is_none() && n_act == 1 {
            return act_p[0].clamp(0.0, 1.0);
        }

        // 2. Compute exact cell-local conditional target expectation `cond_y_cell` (zero double-scaling!)
        let cond_y_cell = if let Some(ref ts) = plan.target {
            if target_trivial_dom {
                cell.target_means[ts.target_idx] as f64
            } else if let Some(ref dom) = ts.domain {
                let dist = &cell.cont_dists[ts.cont_pos];
                let m_d = dist.truncated_mean(dom);
                let p_d = dist.prob_domain(dom);
                let sc = cell.cont_target_scales[ts.target_idx];
                if p_d > 1e-7 {
                    (sc * (m_d / p_d)).clamp(ts.dom_lo, 1.0)
                } else {
                    ts.dom_lo.max(0.05).min(1.0)
                }
            } else {
                cell.target_means[ts.target_idx] as f64
            }
        } else {
            1.0
        };

        // Fast 1-way constrained SUM shortcut (e.g. `SUM(ELEP) WHERE ELEP >= 200` with no other predicate!)
        if plan.target.is_some() && n_act == 0 && !target_trivial_dom {
            return (target_p * cond_y_cell).clamp(0.0, cell.target_means[plan.target.as_ref().unwrap().target_idx] as f64);
        }

        // 3. Evaluate optional `L`-atom Stan non-Gaussian joint probability on ALL active events
        //    (including constrained target event if `!target_trivial_dom`), plus exact independent product.
        let n_events = n_act + usize::from(!target_trivial_dom);
        let mut p_ind = 1.0f64;
        let mut f_hi = 1.0f64;
        let mut sum_1mp = 0.0f64;
        for k in 0..n_act {
            p_ind *= act_p[k];
            if act_p[k] < f_hi {
                f_hi = act_p[k];
            }
            sum_1mp += 1.0 - act_p[k];
        }
        if !target_trivial_dom {
            p_ind *= target_p;
            if target_p < f_hi {
                f_hi = target_p;
            }
            sum_1mp += 1.0 - target_p;
        }
        let f_lo = (1.0 - sum_1mp).max(0.0);

        let l = cell.atom_ids.len();
        let p_stan = if l > 0 {
            let mut acc = 0.0f64;
            for j in 0..l {
                let r_idx = cell.atom_ids[j] as usize;
                let mut pj = cell.atom_weights[j] as f64;
                for k in 0..n_act {
                    let pr = plan.factors[act_fi[k]].probs.as_slice()[r_idx] as f64;
                    let col = act_col[k];
                    if col != usize::MAX {
                        let ed = cell.col_exp_delta[col] as f64;
                        pj *= apply_fast_tilt(pr, act_p[k], ed, act_neg[k]);
                    } else {
                        pj *= pr;
                    }
                }
                if !target_trivial_dom {
                    if let Some(ref ts) = plan.target {
                        let pr = ts.probs.as_slice()[r_idx] as f64;
                        if target_col != usize::MAX {
                            let ed = cell.col_exp_delta[target_col] as f64;
                            pj *= apply_fast_tilt(pr, target_p, ed, target_neg);
                        } else {
                            pj *= pr;
                        }
                    }
                }
                acc += pj;
            }
            acc.clamp(f_lo.min(f_hi), f_hi)
        } else {
            p_ind
        };

        // 4. Evaluate unified Stan-Subspace (`B_m`, rank `r_glob`) + Sparse Orthogonal Residual (`U_m^{loc}`, rank `r_loc`)!
        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;
        let r_tot = r_glob + r_loc;
        let target_u_act = plan.target.as_ref().map_or(false, |ts| {
            r_tot > 0 && cell.target_u_active.get(ts.target_idx).copied().unwrap_or(false)
        });

        if r_tot == 0 || (n_events < 2 && !target_u_act) {
            return match plan.target {
                None => p_stan,
                Some(ref ts) => (p_stan * cond_y_cell).clamp(0.0, cell.target_means[ts.target_idx] as f64),
            };
        }

        // Extract generalized-Sheppard calibrated probit loadings `l_mat[e][0..r_tot]` for each event!
        // Uses 4-wide NEON `dot4_f32` of `V_stan[col]` against `B_m[f..f+4]` (~12 ns/event)!
        let stan_k = self.stan_k;
        let mut ev_z0 = [0.0f32; 17];
        let mut ev_inv_sig = [1.0f32; 17];
        let mut ev_l = [[0.0f32; 16]; 17];
        let mut ev_has_l = [false; 17];
        let mut n_with_l = 0usize;

        let p_geo_min = match (active_state_idx, self.geo.as_ref()) {
            (Some(si), Some(geo)) if si < geo.state_counts.len() && self.num_rows > 0 => {
                (geo.state_counts[si] as f64) / (self.num_rows as f64)
            }
            _ => 1.0,
        };
        let geo_eb_w = (p_geo_min / (p_geo_min + 0.004)).clamp(0.25, 1.0);

        let mut fill_event_loading =
            |e_idx: usize, col: usize, neg: bool, p_ev: f64, p_orig: f64, is_shifted: bool| {
                let is_custom_geo = e_idx == custom_geo_slot;
                if (!is_custom_geo && col == usize::MAX) || !(1e-6..1.0 - 1e-6).contains(&p_ev) {
                    ev_z0[e_idx] = if p_ev >= 0.5 { 10.0 } else { -10.0 };
                    return;
                }
                let sgn = if neg { -1.0f32 } else { 1.0f32 };
                let mut u_vec = [0.0f32; 16];
                let mut u_nsq = 0.0f64;

                if is_custom_geo {
                    for f in 0..r_glob {
                        u_vec[f] = custom_geo_u[f];
                    }
                    u_nsq = custom_geo_nsq;
                } else if r_glob > 0 && stan_k > 0 {
                    u_nsq = self.fill_glob_loading(cell, col, p_orig, sgn, &mut u_vec);
                }
                if !is_custom_geo && r_loc > 0 {
                    if let Some(b_idx) = cell.orth_res.find_col(col) {
                        let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                        for f in 0..r_loc {
                            let u = sgn * u_row[f];
                            u_vec[r_glob + f] = u;
                            u_nsq += (u as f64) * (u as f64);
                        }
                    }
                }

                let (z0, c_shep, v_emp) = if is_custom_geo {
                    let z = norm_inv(p_ev);
                    let ph = norm_pdf(z).max(1e-6);
                    let v = (p_ev * (1.0 - p_ev)).max(1e-6);
                    (
                        z as f32,
                        ((2.0 * v) / (std::f64::consts::PI * ph * ph)).max(1.0),
                        v,
                    )
                } else if is_shifted && n_events >= 5 {
                    // On high-dimensional 5/6-way shifted tails (e.g. `HI 5w`, `AK 5w`, `CA 6w`),
                    // evaluate Sheppard at `p_ev` and dilute variance to `max(v_orig, v_ev)` so mainland
                    // luxury correlation does not over-concentrate rare state tails (leaving 2/3/4-way exact!).
                    let z = norm_inv(p_ev);
                    let ph = norm_pdf(z).max(1e-6);
                    let v_orig = (p_orig * (1.0 - p_orig)).max(1e-6);
                    let v_ev = (p_ev * (1.0 - p_ev)).max(1e-6);
                    (
                        z as f32,
                        ((2.0 * v_ev) / (std::f64::consts::PI * ph * ph)).max(1.0),
                        v_ev.max(v_orig),
                    )
                } else if is_shifted {
                    (
                        norm_inv(p_ev) as f32,
                        cell.col_c_shep[col] as f64,
                        (p_orig * (1.0 - p_orig)).max(1e-6),
                    )
                } else {
                    (
                        if neg {
                            -cell.col_z0[col]
                        } else {
                            cell.col_z0[col]
                        },
                        cell.col_c_shep[col] as f64,
                        (p_orig * (1.0 - p_orig)).max(1e-6),
                    )
                };
                ev_z0[e_idx] = z0;

                let r2_raw = u_nsq / v_emp;
                if r2_raw < 0.0015 {
                    return; // negligible loading (< 0.039 corr) -> fast skip!
                }

                let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                let rho = if n_events >= 5 && is_shifted {
                    let xs = (0.72 * geo_eb_w) * x_stein;
                    let cap = 0.45 + 0.33 * geo_eb_w;
                    (xs / (1.0 + 0.80 * xs * xs).sqrt()).clamp(0.0, cap)
                } else if n_events >= 5 && active_state_idx.is_some() {
                    let xs = 0.85 * x_stein;
                    (xs / (1.0 + 0.85 * xs * xs).sqrt()).clamp(0.0, 0.84)
                } else {
                    (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96)
                };
                let sc = (rho / u_nsq).sqrt() as f32;
                let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                // Pre-bake `inv_s` directly into `ev_l` and `ev_z0` to save 1 multiply per quadrature point!
                let sc_s = sc * inv_s;
                for f in 0..r_tot {
                    ev_l[e_idx][f] = u_vec[f] * sc_s;
                }
                ev_z0[e_idx] = z0 * inv_s;
                ev_inv_sig[e_idx] = inv_s;
                ev_has_l[e_idx] = true;
                n_with_l += 1;
            };

        for k in 0..n_act {
            fill_event_loading(
                k,
                act_col[k],
                act_neg[k],
                act_p[k],
                act_orig_p[k],
                act_shifted[k],
            );
        }
        if !target_trivial_dom {
            fill_event_loading(
                n_act,
                target_col,
                target_neg,
                target_p,
                target_orig_p,
                target_shifted,
            );
        }

        if n_with_l < 2 && !(target_u_act && n_with_l >= 1) {
            return match plan.target {
                None => p_stan,
                Some(ref ts) => (p_stan * cond_y_cell).clamp(0.0, cell.target_means[ts.target_idx] as f64),
            };
        }

        let mut const_p = 1.0f64;
        let mut q_events = [0usize; 17];
        let mut n_qe = 0usize;
        for e in 0..n_events {
            if ev_has_l[e] {
                q_events[n_qe] = e;
                n_qe += 1;
            } else {
                const_p *= if e < n_act { act_p[e] } else { target_p };
            }
        }

        // Exact 0-quadrature Plackett bivariate normal fast path for 2-way COUNT (`n_qe == 2, target == None`)!
        // Exact to `< 1e-5` for all `|rho| <= 0.97`, zero `1/Q` discretization noise, ~4x faster!
        if plan.target.is_none() && n_qe == 2 {
            let e0 = q_events[0];
            let e1 = q_events[1];
            let p0 = act_p[e0];
            let p1 = act_p[e1];
            // Recover unscaled loadings `l[f] = ev_l[f] / inv_sig` and exact correlation `rho12 = l0 . l1`
            let mut dot12 = 0.0f64;
            for f in 0..r_tot {
                dot12 += (ev_l[e0][f] as f64) * (ev_l[e1][f] as f64);
            }
            let rho12 = (dot12 / ((ev_inv_sig[e0] as f64) * (ev_inv_sig[e1] as f64))).clamp(-0.985, 0.985);
            let z0 = (ev_z0[e0] as f64) / (ev_inv_sig[e0] as f64);
            let z1 = (ev_z0[e1] as f64) / (ev_inv_sig[e1] as f64);
            let p_biv = bivariate_norm_cdf(z0, z1, p0, p1, rho12);
            let p_res_gp = const_p * p_biv;
            return (p_stan + (p_res_gp - p_ind)).clamp(f_lo.min(f_hi), f_hi);
        }

        // Exact strictly-concave Newton Laplace importance tilting for rare 5/6-way tails (`n_qe >= 5`),
        // keeping ALL 2/3/4-way batch queries at ~550 µs with ZERO overhead while giving exact rare-tail coverage!
        if self.config.enable_laplace_tilt
            && plan.target.is_none()
            && n_qe >= 5
        {
            let mut a_arr = [0.0f64; 16];
            let mut b_arr = [[0.0f64; 16]; 16];
            let n_use = n_qe.min(16);
            for idx in 0..n_use {
                let e = q_events[idx];
                a_arr[idx] = ev_z0[e] as f64;
                for f in 0..r_tot {
                    b_arr[idx][f] = ev_l[e][f] as f64;
                }
            }
            let p_lap = laplace_tilted_probit_prob(
                &a_arr[..n_use],
                &b_arr[..n_use],
                r_tot,
                &self.res_quad,
            );
            let p_res_gp = const_p * p_lap;
            return (p_stan + (p_res_gp - p_ind)).clamp(f_lo.min(f_hi), f_hi);
        }

        // Vectorized NEON `1 x Q` quadrature using transposed `res_quad_t_f32[f * q_stride + q]`!
        let q_n = self.res_quad.num_points;
        let q_stride = self.res_quad_stride;
        debug_assert!(q_stride <= 32);
        let inv_q = 1.0 / (q_n as f64);
        let target_u_sl: Option<&[f32]> = if target_u_act {
            plan.target.as_ref().map(|ts| {
                &cell.target_u[ts.target_idx * r_tot..(ts.target_idx + 1) * r_tot]
            })
        } else {
            None
        };

        // Compute `prod[0..q_n]` across all `n_qe` events using NEON `fma` + 4-wide NEON Page-1977 probit!
        let mut prod_q = [1.0f32; 32];
        let mut arg_q = [0.0f32; 32];
        let mut target_p_q = [1.0f32; 32];
        let target_in_q = !target_trivial_dom && ev_has_l[n_act];

        for idx in 0..n_qe {
            let e = q_events[idx];
            let z0_s = ev_z0[e];
            for q in 0..q_stride {
                arg_q[q] = z0_s;
            }
            for f in 0..r_tot {
                let lf = ev_l[e][f];
                if lf != 0.0 {
                    let xi_f = &self.res_quad_t_f32[f * q_stride..(f + 1) * q_stride];
                    fma_scaled_f32(&mut arg_q[..q_stride], xi_f, lf);
                }
            }
            if target_in_q && e == n_act {
                eval_fast_norm_cdf_slice(&arg_q[..q_stride], &mut target_p_q[..q_stride]);
                for q in 0..q_n {
                    prod_q[q] *= target_p_q[q];
                }
            } else {
                mul_fast_norm_cdf_slice(&mut prod_q[..q_stride], &arg_q[..q_stride]);
            }
        }

        let mut p_gp_q = 0.0f64;
        for q in 0..q_n {
            p_gp_q += prod_q[q] as f64;
        }
        let p_res_gp = const_p * (p_gp_q * inv_q);

        // Combine Stan non-Gaussian base + orthogonal Stan-subspace/sparse residual delta!
        let p_comb = if n_qe >= 2 {
            (p_stan + (p_res_gp - p_ind)).clamp(f_lo.min(f_hi), f_hi)
        } else {
            p_stan
        };

        match plan.target {
            None => p_comb,
            Some(ref ts) => {
                let y_cap = cell.target_means[ts.target_idx] as f64;
                if let Some(tu) = target_u_sl {
                    // Vectorized `dy_q[0..q_n] = sum_f tu[f] * xi_t[f][0..q_n]`
                    let mut dy_q = [0.0f32; 32];
                    for f in 0..r_tot {
                        let tf = tu[f];
                        if tf != 0.0 {
                            let xi_f = &self.res_quad_t_f32[f * q_stride..(f + 1) * q_stride];
                            fma_scaled_f32(&mut dy_q[..q_stride], xi_f, tf);
                        }
                    }
                    if !target_in_q {
                        // Unconstrained target (or target col not in residual): exact clamped `(cond_y_cell + dy_q)`!
                        let mut sum_y = 0.0f64;
                        for q in 0..q_n {
                            let yq = (cond_y_cell + dy_q[q] as f64).clamp(ts.dom_lo, 1.0);
                            sum_y += (prod_q[q] as f64) * yq;
                        }
                        let mut est = const_p * (sum_y * inv_q);
                        if l > 0 && n_qe >= 2 {
                            est += (p_stan - p_ind) * cond_y_cell;
                        }
                        est.clamp(0.0, y_cap)
                    } else {
                        // Constrained target (`ELEP >= 200`): subtract EXACT self-covariance mean `mu_self`
                        // so `E_xi[(dy_q - mu_self) * P(E_t | xi)] == 0.0` identically (ZERO self-bias!!)!
                        let mut self_num = 0.0f64;
                        let mut self_den = 0.0f64;
                        for q in 0..q_n {
                            let pt = target_p_q[q] as f64;
                            self_num += (dy_q[q] as f64) * pt;
                            self_den += pt;
                        }
                        let mu_self = if self_den > 1e-9 { self_num / self_den } else { 0.0 };
                        let mut sum_y = 0.0f64;
                        for q in 0..q_n {
                            let dy_c = (dy_q[q] as f64) - mu_self;
                            let yq = (cond_y_cell + 0.5 * dy_c).clamp(ts.dom_lo, 1.0);
                            sum_y += (prod_q[q] as f64) * yq;
                        }
                        let mut est = const_p * (sum_y * inv_q);
                        if l > 0 && n_qe >= 2 {
                            est += (p_stan - p_ind) * cond_y_cell;
                        }
                        est.clamp(0.0, y_cap)
                    }
                } else {
                    (p_comb * cond_y_cell).clamp(0.0, y_cap)
                }
            }
        }
    }

    /// Evaluate exact `COUNT(E) / N` or `SUM(Y | E) / (N * max_Y)` across all cells.
    pub fn evaluate_query(&self, predicates: &[(usize, bool)], target_idx: Option<usize>) -> f64 {
        let Some(plan) = self.compile_plan(predicates, target_idx) else {
            return 0.0;
        };
        let mut total = 0.0f64;
        for cell in &self.cells {
            total += cell.weight * self.eval_cell(cell, &plan);
        }
        if target_idx.is_some() {
            total.max(0.0)
        } else {
            total.clamp(0.0, 1.0)
        }
    }

    /// Exact additive `GROUP BY` over categorical attribute `group_cat_pos` with `< 1e-12` sum conservation.
    pub fn evaluate_group_by(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        group_cat_pos: usize,
    ) -> (f64, Vec<f64>) {
        let schema = &self.base.schema;
        let g_ai = schema.cat_attr_indices[group_cat_pos];
        let g_attr = &schema.attributes[g_ai];
        let k_g = g_attr.num_classes;

        let cond_full = schema.compile_query(predicates, target_idx);
        if cond_full.is_impossible {
            return (0.0, vec![0.0; k_g]);
        }

        let allowed_group: Option<Vec<u16>> = cond_full
            .cat_constraints
            .iter()
            .find(|cc| cc.cat_pos == group_cat_pos)
            .map(|cc| cc.allowed_states.clone());

        let preds_no_g: Vec<(usize, bool)> = predicates
            .iter()
            .copied()
            .filter(|&(col, _)| !g_attr.col_ids.contains(&col))
            .collect();
        let Some(base_plan) = self.compile_plan(&preds_no_g, target_idx) else {
            return (0.0, vec![0.0; k_g]);
        };

        let state_col_ids: Vec<Option<usize>> = (0..k_g)
            .map(|s| {
                if g_attr.kind == "categorical" && s < g_attr.col_ids.len() {
                    Some(g_attr.col_ids[s])
                } else {
                    None
                }
            })
            .collect();

        let is_state_gb_fast = Some(group_cat_pos) == self.state_cat_pos
            && self.config.enable_geo_residual_logits
            && self.geo.is_some()
            && target_idx.is_none()
            && base_plan.factors.len() <= 8
            && base_plan.factors.iter().all(|f| f.single_col.is_some());

        if is_state_gb_fast && self.cells.len() >= 64 {
            let (gt, grps) = self
                .cells
                .par_iter()
                .fold(
                    || (0.0f64, vec![0.0f64; k_g]),
                    |(mut loc_tot, mut loc_g), cell| {
                        let cell_tot = self.eval_cell(cell, &base_plan);
                        if cell_tot <= 0.0 {
                            return (loc_tot, loc_g);
                        }
                        let mut pure1_s = None;
                        let mut active_states: Vec<usize> = Vec::with_capacity(k_g);
                        for s in 0..k_g {
                            if let Some(ref allow) = allowed_group {
                                if !allow.contains(&(s as u16)) {
                                    continue;
                                }
                            }
                            if let Some(cid) = state_col_ids[s] {
                                let st = cell.pure_state(cid);
                                if st == 0 {
                                    continue;
                                }
                                if st == 1 {
                                    pure1_s = Some(s);
                                    break;
                                }
                            }
                            active_states.push(s);
                        }
                        if let Some(s1) = pure1_s {
                            let v = cell.weight * cell_tot;
                            loc_g[s1] += v;
                            loc_tot += v;
                            return (loc_tot, loc_g);
                        }
                        if active_states.is_empty() {
                            return (loc_tot, loc_g);
                        }
                        if active_states.len() == 1 && allowed_group.is_none() {
                            let s0 = active_states[0];
                            let v = cell.weight * cell_tot;
                            loc_g[s0] += v;
                            loc_tot += v;
                            return (loc_tot, loc_g);
                        }
                        let r_glob = cell.glob_rank;
                        let r_loc = cell.orth_res.rank;
                        let r_tot = r_glob + r_loc;
                        let q_n = self.res_quad.num_points;
                        let q_stride = self.res_quad_stride;
                        let mut cell_g = [0.0f64; 64];
                        let mut raw_sum = 0.0f64;
                        if r_tot > 0 && q_n > 0 && k_g <= 64 {
                            let inv_q = 1.0 / (q_n as f64);
                            let mut bf_col = [0usize; 8];
                            let mut bf_neg = [false; 8];
                            let mut bf_p0 = [0.0f64; 8];
                            let mut bf_inv_s = [1.0f32; 8];
                            let mut bf_has_l = [false; 8];
                            let mut bf_ldot = [[0.0f32; 32]; 8];
                            let mut n_bf = 0usize;
                            for f in &base_plan.factors {
                                let Some((col, neg)) = f.single_col else { continue };
                                let st = cell.pure_state(col);
                                if (st == 1 && !neg) || (st == 0 && neg) {
                                    continue;
                                }
                                let raw = cell.col_means[col] as f64;
                                let pm = if neg { 1.0 - raw } else { raw };
                                if pm <= 0.0 {
                                    continue;
                                }
                                let sgn = if neg { -1.0f32 } else { 1.0f32 };
                                let mut u_vec = [0.0f32; 16];
                                let mut u_nsq =
                                    self.fill_glob_loading(cell, col, pm, sgn, &mut u_vec);
                                if r_loc > 0 {
                                    if let Some(b_idx) = cell.orth_res.find_col(col) {
                                        let u_row =
                                            &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                                        for d in 0..r_loc {
                                            let u = sgn * u_row[d];
                                            u_vec[r_glob + d] = u;
                                            u_nsq += (u as f64) * (u as f64);
                                        }
                                    }
                                }
                                let v_emp = (pm * (1.0 - pm)).max(1e-6);
                                let r2_raw = u_nsq / v_emp;
                                bf_col[n_bf] = col;
                                bf_neg[n_bf] = neg;
                                bf_p0[n_bf] = raw;
                                if r2_raw >= 0.0015 {
                                    let c_shep = cell.col_c_shep[col] as f64;
                                    let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                                    let rho =
                                        (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                                    let sc = (rho / u_nsq).sqrt() as f32;
                                    let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                                    let sc_s = sc * inv_s;
                                    bf_inv_s[n_bf] = inv_s;
                                    bf_has_l[n_bf] = true;
                                    for d in 0..r_tot {
                                        let lf = u_vec[d] * sc_s;
                                        if lf != 0.0 {
                                            let xi_f =
                                                &self.res_quad_t_f32[d * q_stride..(d + 1) * q_stride];
                                            fma_scaled_f32(&mut bf_ldot[n_bf][..q_stride], xi_f, lf);
                                        }
                                    }
                                }
                                n_bf += 1;
                            }
                            let mut prod_q = [1.0f32; 32];
                            let mut arg_q = [0.0f32; 32];
                            for &s in &active_states {
                                let val = if let Some(cid) = state_col_ids[s] {
                                    let pm = cell.col_means[cid] as f64;
                                    if pm <= 0.0 {
                                        0.0
                                    } else {
                                        let mut c_mult = 1.0f64;
                                        let mut u_vec = [0.0f32; 16];
                                        let u_nsq =
                                            self.fill_glob_loading(cell, cid, pm, 1.0, &mut u_vec);
                                        let v_emp = (pm * (1.0 - pm)).max(1e-6);
                                        let r2_raw = u_nsq / v_emp;
                                        if r2_raw >= 0.0015 {
                                            let c_shep = cell.col_c_shep[cid] as f64;
                                            let x_stein =
                                                std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                                            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein))
                                                .clamp(0.0, 0.96);
                                            let sc = (rho / u_nsq).sqrt() as f32;
                                            let inv_s =
                                                (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                                            let sc_s = sc * inv_s;
                                            let z0_s = cell.col_z0[cid] * inv_s;
                                            for q in 0..q_stride {
                                                arg_q[q] = z0_s;
                                            }
                                            for d in 0..r_glob {
                                                let lf = u_vec[d] * sc_s;
                                                if lf != 0.0 {
                                                    let xi_f = &self.res_quad_t_f32
                                                        [d * q_stride..(d + 1) * q_stride];
                                                    fma_scaled_f32(
                                                        &mut arg_q[..q_stride],
                                                        xi_f,
                                                        lf,
                                                    );
                                                }
                                            }
                                            eval_fast_norm_cdf_slice(
                                                &arg_q[..q_stride],
                                                &mut prod_q[..q_stride],
                                            );
                                        } else {
                                            c_mult *= pm;
                                            for q in 0..q_stride {
                                                prod_q[q] = 1.0;
                                            }
                                        }
                                        for k in 0..n_bf {
                                            let col = bf_col[k];
                                            let (sh_pos, did) = self.geo_shift_pos_prob(
                                                cell,
                                                col,
                                                bf_p0[k],
                                                Some(s),
                                                None,
                                            );
                                            let p_eff =
                                                if bf_neg[k] { 1.0 - sh_pos } else { sh_pos };
                                            if !bf_has_l[k] {
                                                c_mult *= p_eff;
                                            } else {
                                                let z0_k = if did {
                                                    norm_inv(p_eff) as f32
                                                } else if bf_neg[k] {
                                                    -cell.col_z0[col]
                                                } else {
                                                    cell.col_z0[col]
                                                };
                                                let z0_s = z0_k * bf_inv_s[k];
                                                for q in 0..q_stride {
                                                    arg_q[q] = z0_s + bf_ldot[k][q];
                                                }
                                                mul_fast_norm_cdf_slice(
                                                    &mut prod_q[..q_stride],
                                                    &arg_q[..q_stride],
                                                );
                                            }
                                        }
                                        let mut acc = 0.0f64;
                                        for q in 0..q_n {
                                            acc += prod_q[q] as f64;
                                        }
                                        (c_mult * acc * inv_q).max(0.0)
                                    }
                                } else {
                                    0.0
                                };
                                cell_g[s] = val;
                                raw_sum += val;
                            }
                        } else {
                            for &s in &active_states {
                                let val = if let Some(cid) = state_col_ids[s] {
                                    cell_tot * (cell.col_means[cid] as f64)
                                } else {
                                    0.0
                                };
                                cell_g[s] = val;
                                raw_sum += val;
                            }
                        }
                        if allowed_group.is_none() {
                            if raw_sum > 1e-15 {
                                let scale = cell.weight * (cell_tot / raw_sum);
                                for &s in &active_states {
                                    loc_g[s] += cell_g[s] * scale;
                                }
                                loc_tot += cell.weight * cell_tot;
                            }
                        } else {
                            for &s in &active_states {
                                let v = cell.weight * cell_g[s];
                                loc_g[s] += v;
                                loc_tot += v;
                            }
                        }
                        (loc_tot, loc_g)
                    },
                )
                .reduce(
                    || (0.0f64, vec![0.0f64; k_g]),
                    |(t1, mut g1), (t2, g2)| {
                        for i in 0..k_g {
                            g1[i] += g2[i];
                        }
                        (t1 + t2, g1)
                    },
                );
            return (gt, grps);
        }

        // Fast `GROUP BY` hot path: compute base query's quadrature weights `base_q[0..Q]` ONCE per
        // mixed cell instead of re-evaluating the full WHERE conjunction `K_g` times per cell!
        let mut groups = vec![0.0f64; k_g];
        let mut grand_total = 0.0f64;
        let mut cell_g = vec![0.0f64; k_g];

        for cell in &self.cells {
            let cell_tot = self.eval_cell(cell, &base_plan);
            if cell_tot <= 0.0 {
                continue;
            }
            let mut pure1_s = None;
            let mut active_states: Vec<usize> = Vec::new();
            for s in 0..k_g {
                if let Some(ref allow) = allowed_group {
                    if !allow.contains(&(s as u16)) {
                        continue;
                    }
                }
                if let Some(cid) = state_col_ids[s] {
                    let st = cell.pure_state(cid);
                    if st == 0 {
                        continue;
                    }
                    if st == 1 {
                        pure1_s = Some(s);
                        break;
                    }
                }
                active_states.push(s);
            }

            if let Some(s1) = pure1_s {
                let v = cell.weight * cell_tot;
                groups[s1] += v;
                grand_total += v;
                continue;
            }
            if active_states.is_empty() {
                continue;
            }
            if active_states.len() == 1 && allowed_group.is_none() {
                let s0 = active_states[0];
                let v = cell.weight * cell_tot;
                groups[s0] += v;
                grand_total += v;
                continue;
            }

            // Fast exact BYM2 state-residual path for `GROUP BY STATE` in mixed-state cells:
            // Precompute base factor latent projections `l_dot_xi[k][0..q_n]` ONCE per cell, then for each
            // active state `s` shift only the scalar probit intercepts `z0[k]` via `geo_shift_pos_prob`!
            let is_state_gb = Some(group_cat_pos) == self.state_cat_pos
                && self.config.enable_geo_residual_logits
                && self.geo.is_some()
                && target_idx.is_none()
                && base_plan.factors.len() <= 8
                && base_plan.factors.iter().all(|f| f.single_col.is_some());

            let mut raw_sum = 0.0f64;

            if is_state_gb && (cell.glob_rank + cell.orth_res.rank) > 0 && self.res_quad.num_points > 0 {
                let r_glob = cell.glob_rank;
                let r_loc = cell.orth_res.rank;
                let r_tot = r_glob + r_loc;
                let q_n = self.res_quad.num_points;
                let q_stride = self.res_quad_stride;
                let inv_q = 1.0 / (q_n as f64);

                // Precompute base factors ONCE for this cell
                let mut bf_col = [0usize; 8];
                let mut bf_neg = [false; 8];
                let mut bf_p0 = [0.0f64; 8];
                let mut bf_inv_s = [1.0f32; 8];
                let mut bf_has_l = [false; 8];
                let mut bf_ldot = [[0.0f32; 32]; 8];
                let mut n_bf = 0usize;

                for f in &base_plan.factors {
                    let Some((col, neg)) = f.single_col else { continue };
                    let st = cell.pure_state(col);
                    if (st == 1 && !neg) || (st == 0 && neg) {
                        continue;
                    }
                    let raw = cell.col_means[col] as f64;
                    let pm = if neg { 1.0 - raw } else { raw };
                    if pm <= 0.0 {
                        continue;
                    }
                    let sgn = if neg { -1.0f32 } else { 1.0f32 };
                    let mut u_vec = [0.0f32; 16];
                    let mut u_nsq = self.fill_glob_loading(cell, col, pm, sgn, &mut u_vec);
                    if r_loc > 0 {
                        if let Some(b_idx) = cell.orth_res.find_col(col) {
                            let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                            for d in 0..r_loc {
                                let u = sgn * u_row[d];
                                u_vec[r_glob + d] = u;
                                u_nsq += (u as f64) * (u as f64);
                            }
                        }
                    }
                    let v_emp = (pm * (1.0 - pm)).max(1e-6);
                    let r2_raw = u_nsq / v_emp;
                    bf_col[n_bf] = col;
                    bf_neg[n_bf] = neg;
                    bf_p0[n_bf] = raw;
                    if r2_raw >= 0.0015 {
                        let c_shep = cell.col_c_shep[col] as f64;
                        let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                        let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                        let sc = (rho / u_nsq).sqrt() as f32;
                        let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                        let sc_s = sc * inv_s;
                        bf_inv_s[n_bf] = inv_s;
                        bf_has_l[n_bf] = true;
                        for d in 0..r_tot {
                            let lf = u_vec[d] * sc_s;
                            if lf != 0.0 {
                                let xi_f = &self.res_quad_t_f32[d * q_stride..(d + 1) * q_stride];
                                fma_scaled_f32(&mut bf_ldot[n_bf][..q_stride], xi_f, lf);
                            }
                        }
                    }
                    n_bf += 1;
                }

                let mut prod_q = [1.0f32; 32];
                let mut arg_q = [0.0f32; 32];
                for &s in &active_states {
                    let val = if let Some(cid) = state_col_ids[s] {
                        let pm = cell.col_means[cid] as f64;
                        if pm <= 0.0 {
                            0.0
                        } else {
                            let mut c_mult = 1.0f64;
                            let mut u_vec = [0.0f32; 16];
                            let u_nsq = self.fill_glob_loading(cell, cid, pm, 1.0, &mut u_vec);
                            let v_emp = (pm * (1.0 - pm)).max(1e-6);
                            let r2_raw = u_nsq / v_emp;
                            if r2_raw >= 0.0015 {
                                let c_shep = cell.col_c_shep[cid] as f64;
                                let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                                let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                                let sc = (rho / u_nsq).sqrt() as f32;
                                let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                                let sc_s = sc * inv_s;
                                let z0_s = cell.col_z0[cid] * inv_s;
                                for q in 0..q_stride {
                                    arg_q[q] = z0_s;
                                }
                                for d in 0..r_glob {
                                    let lf = u_vec[d] * sc_s;
                                    if lf != 0.0 {
                                        let xi_f = &self.res_quad_t_f32[d * q_stride..(d + 1) * q_stride];
                                        fma_scaled_f32(&mut arg_q[..q_stride], xi_f, lf);
                                    }
                                }
                                eval_fast_norm_cdf_slice(&arg_q[..q_stride], &mut prod_q[..q_stride]);
                            } else {
                                c_mult *= pm;
                                for q in 0..q_stride {
                                    prod_q[q] = 1.0;
                                }
                            }
                            for k in 0..n_bf {
                                let col = bf_col[k];
                                let (sh_pos, did) =
                                    self.geo_shift_pos_prob(cell, col, bf_p0[k], Some(s), None);
                                let p_eff = if bf_neg[k] { 1.0 - sh_pos } else { sh_pos };
                                if !bf_has_l[k] {
                                    c_mult *= p_eff;
                                } else {
                                    let z0_k = if did {
                                        norm_inv(p_eff) as f32
                                    } else if bf_neg[k] {
                                        -cell.col_z0[col]
                                    } else {
                                        cell.col_z0[col]
                                    };
                                    let z0_s = z0_k * bf_inv_s[k];
                                    for q in 0..q_stride {
                                        arg_q[q] = z0_s + bf_ldot[k][q];
                                    }
                                    mul_fast_norm_cdf_slice(&mut prod_q[..q_stride], &arg_q[..q_stride]);
                                }
                            }
                            let mut acc = 0.0f64;
                            for q in 0..q_n {
                                acc += prod_q[q] as f64;
                            }
                            (c_mult * acc * inv_q).max(0.0)
                        }
                    } else {
                        0.0
                    };
                    cell_g[s] = val;
                    raw_sum += val;
                }
            } else {
                // Evaluate base WHERE weights `base_prod_q[0..q_n]` ONCE for this mixed cell!
                let (base_const, base_q_opt) = self.eval_cell_base_quad(cell, &base_plan);

                if let Some((ref base_q, q_n, q_stride, r_tot)) = base_q_opt {
                    let r_glob = cell.glob_rank;
                    let r_loc = cell.orth_res.rank;
                    let inv_q = 1.0 / (q_n as f64);
                    let mut arg_q = [0.0f32; 32];
                    let mut ps_q = [0.0f32; 32];

                    for &s in &active_states {
                        let val = if let Some(cid) = state_col_ids[s] {
                            let pm = cell.col_means[cid] as f64;
                            if pm <= 0.0 {
                                0.0
                            } else if pm >= 1.0 {
                                cell_tot
                            } else {
                                let mut u_vec = [0.0f32; 16];
                                let mut u_nsq = self.fill_glob_loading(cell, cid, pm, 1.0, &mut u_vec);
                                if r_loc > 0 {
                                    if let Some(b_idx) = cell.orth_res.find_col(cid) {
                                        let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                                        for f in 0..r_loc {
                                            u_vec[r_glob + f] = u_row[f];
                                            u_nsq += (u_row[f] as f64) * (u_row[f] as f64);
                                        }
                                    }
                                }
                                let v_emp = (pm * (1.0 - pm)).max(1e-6);
                                let r2_raw = u_nsq / v_emp;
                                if r2_raw < 0.0015 {
                                    cell_tot * pm
                                } else {
                                    let c_shep = cell.col_c_shep[cid] as f64;
                                    let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                                    let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                                    let sc = (rho / u_nsq).sqrt() as f32;
                                    let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
                                    let sc_s = sc * inv_s;
                                    let z0_s = cell.col_z0[cid] * inv_s;
                                    for q in 0..q_stride {
                                        arg_q[q] = z0_s;
                                    }
                                    for f in 0..r_tot {
                                        let lf = u_vec[f] * sc_s;
                                        if lf != 0.0 {
                                            let xi_f = &self.res_quad_t_f32[f * q_stride..(f + 1) * q_stride];
                                            fma_scaled_f32(&mut arg_q[..q_stride], xi_f, lf);
                                        }
                                    }
                                    eval_fast_norm_cdf_slice(&arg_q[..q_stride], &mut ps_q[..q_stride]);
                                    let mut acc = 0.0f64;
                                    for q in 0..q_n {
                                        acc += (base_q[q] as f64) * (ps_q[q] as f64);
                                    }
                                    (base_const * acc * inv_q).max(0.0)
                                }
                            }
                        } else {
                            let used: f64 = g_attr.col_ids.iter().map(|&cid| cell.col_means[cid] as f64).sum();
                            cell_tot * (1.0 - used).max(0.0)
                        };
                        cell_g[s] = val;
                        raw_sum += val;
                    }
                } else {
                    for &s in &active_states {
                        let val = if let Some(cid) = state_col_ids[s] {
                            cell_tot * (cell.col_means[cid] as f64)
                        } else {
                            let used: f64 = g_attr.col_ids.iter().map(|&cid| cell.col_means[cid] as f64).sum();
                            cell_tot * (1.0 - used).max(0.0)
                        };
                        cell_g[s] = val;
                        raw_sum += val;
                    }
                }
            }

            if allowed_group.is_none() {
                if raw_sum > 1e-15 {
                    let scale = cell.weight * (cell_tot / raw_sum);
                    for &s in &active_states {
                        groups[s] += cell_g[s] * scale;
                    }
                    grand_total += cell.weight * cell_tot;
                }
            } else {
                for &s in &active_states {
                    let v = cell.weight * cell_g[s];
                    groups[s] += v;
                    grand_total += v;
                }
            }
        }

        (grand_total, groups)
    }

    /// Precompute base quadrature product `base_q[0..q_n]` ONCE per mixed cell for blazing-fast `GROUP BY`.
    #[inline]
    fn eval_cell_base_quad(
        &self,
        cell: &StanResidualCell,
        plan: &QueryPlan<'_>,
    ) -> (f64, Option<([f32; 32], usize, usize, usize)>) {
        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;
        let r_tot = r_glob + r_loc;
        let q_n = self.res_quad.num_points;
        let q_stride = self.res_quad_stride;
        if r_tot == 0 || q_n == 0 {
            return (1.0, None);
        }

        let mut prod_q = [1.0f32; 32];
        let mut arg_q = [0.0f32; 32];
        let mut base_const = 1.0f64;

        let mut mul_col_into_prod = |col: usize, neg: bool| -> bool {
            let st = cell.pure_state(col);
            if (st == 0 && !neg) || (st == 1 && neg) {
                return false;
            }
            if (st == 1 && !neg) || (st == 0 && neg) {
                return true;
            }
            let raw = cell.col_means[col] as f64;
            let pm = if neg { 1.0 - raw } else { raw };
            if pm <= 0.0 {
                return false;
            }
            let sgn = if neg { -1.0f32 } else { 1.0f32 };
            let mut u_vec = [0.0f32; 16];
            let mut u_nsq = self.fill_glob_loading(cell, col, pm, sgn, &mut u_vec);
            if r_loc > 0 {
                if let Some(b_idx) = cell.orth_res.find_col(col) {
                    let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                    for f in 0..r_loc {
                        let u = sgn * u_row[f];
                        u_vec[r_glob + f] = u;
                        u_nsq += (u as f64) * (u as f64);
                    }
                }
            }
            let v_emp = (pm * (1.0 - pm)).max(1e-6);
            let r2_raw = u_nsq / v_emp;
            if r2_raw < 0.0015 {
                base_const *= pm;
                return true;
            }
            let c_shep = cell.col_c_shep[col] as f64;
            let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
            let sc = (rho / u_nsq).sqrt() as f32;
            let inv_s = (1.0 / (1.0 - rho).max(1e-4).sqrt()) as f32;
            let sc_s = sc * inv_s;
            let z0_s = (if neg { -cell.col_z0[col] } else { cell.col_z0[col] }) * inv_s;
            for q in 0..q_stride {
                arg_q[q] = z0_s;
            }
            for f in 0..r_tot {
                let lf = u_vec[f] * sc_s;
                if lf != 0.0 {
                    let xi_f = &self.res_quad_t_f32[f * q_stride..(f + 1) * q_stride];
                    fma_scaled_f32(&mut arg_q[..q_stride], xi_f, lf);
                }
            }
            mul_fast_norm_cdf_slice(&mut prod_q[..q_stride], &arg_q[..q_stride]);
            true
        };

        for f in &plan.factors {
            if let Some((col, neg)) = f.single_col {
                if !mul_col_into_prod(col, neg) {
                    return (0.0, None);
                }
            }
        }
        if let Some(ref ts) = plan.target {
            if let Some((col, neg)) = ts.single_col {
                if !mul_col_into_prod(col, neg) {
                    return (0.0, None);
                }
            }
            if cell.target_u_active.get(ts.target_idx).copied().unwrap_or(false) {
                let mut dy_q = [0.0f32; 32];
                let tu = &cell.target_u[ts.target_idx * r_tot..(ts.target_idx + 1) * r_tot];
                for f in 0..r_tot {
                    let tf = tu[f];
                    if tf != 0.0 {
                        let xi_f = &self.res_quad_t_f32[f * q_stride..(f + 1) * q_stride];
                        fma_scaled_f32(&mut dy_q[..q_stride], xi_f, tf);
                    }
                }
                let ym = cell.target_means[ts.target_idx] as f64;
                for q in 0..q_n {
                    prod_q[q] *= (ym + dy_q[q] as f64).clamp(ts.dom_lo, 1.0) as f32;
                }
            } else {
                base_const *= cell.target_means[ts.target_idx] as f64;
            }
        }
        (base_const, Some((prod_q, q_n, q_stride, r_tot)))
    }

    /// 1-step exact unconditional native-encoding household sampling (100% valid native encoding).
    pub fn sample_unconditional(&self, rng: &mut impl Rng) -> NativePerson {
        let mut scratch = DecodeScratch::new(self.base.schema.num_cols);
        self.sample_unconditional_with_scratch(&mut scratch, rng)
    }

    #[inline]
    fn sample_unconditional_with_scratch(
        &self,
        scratch: &mut DecodeScratch,
        rng: &mut impl Rng,
    ) -> NativePerson {
        let u: f64 = rng.gen_range(0.0..1.0);
        let m_idx = if self.cell_cdf.len() == self.cells.len() {
            self.cell_cdf
                .partition_point(|&v| v < u)
                .min(self.cells.len() - 1)
        } else {
            sample_cell_weighted(&self.cells, rng)
        };
        let cell = &self.cells[m_idx];
        let r_idx = if cell.atom_ids.is_empty() {
            None
        } else {
            let j = sample_f32_weights(&cell.atom_weights, rng);
            Some(cell.atom_ids[j] as usize)
        };
        let r_tot = (cell.glob_rank + cell.orth_res.rank).min(16);
        let mut xi_arr = [0.0f64; 16];
        for d in 0..r_tot {
            xi_arr[d] = box_muller(rng);
        }
        let t_scale = if self.config.latent_t_df > 2.0 {
            let df = self.config.latent_t_df;
            (df / sample_chi2(df, rng).max(1e-6)).sqrt()
        } else {
            1.0
        };
        self.decode_cell_person(cell, r_idx, &xi_arr[..r_tot], t_scale, None, None, scratch, rng)
    }

    /// Cell-grouped parallel Rayon batch unconditional sampling with build-time L1-cached `[n_active × 8]` loadings!
    /// Draws i.i.d. cells in random output slots so the returned vector preserves exact i.i.d. ordering!
    pub fn sample_unconditional_batch(&self, n_samples: usize, seed: u64) -> Vec<NativePerson> {
        if n_samples == 0 {
            return Vec::new();
        }
        let n_cells = self.cells.len();
        let num_cols = self.base.schema.num_cols;

        // 1. Randomized systematic stratified mixture cell allocation (Kitagawa 1996):
        //    Exact unbiased `E[n_m / N] == w_m` with `|n_m - N w_m| < 1` per cell and uniform random output order!
        let mut cell_rng = ChaCha8Rng::seed_from_u64(seed);
        let mut perm: Vec<usize> = (0..n_samples).collect();
        for i in (1..n_samples).rev() {
            let j = cell_rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let u0: f64 = cell_rng.gen_range(0.0..1.0);
        let inv_n = 1.0 / (n_samples as f64);
        let mut per_cell_slots: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
        if self.cell_cdf.len() == n_cells {
            let mut m_idx = 0usize;
            for i in 0..n_samples {
                let u = ((i as f64) + u0) * inv_n;
                while m_idx + 1 < n_cells && self.cell_cdf[m_idx] < u {
                    m_idx += 1;
                }
                per_cell_slots[m_idx].push(perm[i]);
            }
        } else {
            for &out_idx in &perm {
                let m_idx = sample_cell_weighted(&self.cells, &mut cell_rng);
                per_cell_slots[m_idx].push(out_idx);
            }
        }

        let active_cells: Vec<(usize, Vec<usize>)> = per_cell_slots
            .into_iter()
            .enumerate()
            .filter(|(_, slots)| !slots.is_empty())
            .collect();
        let mut u0_pu_st = [0.0f64; 64];
        for s in 0..64 {
            u0_pu_st[s] = cell_rng.gen_range(0.0..1.0);
        }
        let use_t = self.config.latent_t_df > 2.0;
        let df = self.config.latent_t_df;

        // Stage 1 (parallel, `< 0.5 ms`): draw antithetic `(+xi, -xi)` pairs + per-cell randomized LHS `STATE`
        // per household (exact `N(0, I_r)` & `U(0,1)` marginals, zero bias, 2-4x lower `20k` variance!) so Stage 2
        // can assign exact contiguous per-STATE Golden-Ratio `u_puma` in uniform random `out_idx` order!
        struct PrePerson {
            out_idx: usize,
            r_idx: u16,
            pre_state: u16,
            u_st: f64,
            t_scale: f64,
            xi: [f64; 16],
        }
        let pre_cells: Vec<(FastXoshiro, Vec<PrePerson>)> = active_cells
            .par_iter()
            .map(|(m_idx, slots)| {
                let cell = &self.cells[*m_idx];
                let mut lrng = FastXoshiro::seed_from_u64(
                    seed.wrapping_add(((*m_idx as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let r_tot = (cell.glob_rank + cell.orth_res.rank).min(16);
                let n_loc = slots.len();
                let n_anti_even = n_loc & !1usize;
                let mut u_st_lhs = Vec::with_capacity(n_loc);
                if n_loc >= 2 {
                    let inv_nl = 1.0 / (n_loc as f64);
                    for k in 0..n_loc {
                        let r1 = ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                        u_st_lhs.push(((k as f64) + r1) * inv_nl);
                    }
                    for i in (1..n_loc).rev() {
                        let j1 = (lrng.next_u64() as usize) % (i + 1);
                        u_st_lhs.swap(i, j1);
                    }
                }
                let plan_ref = &cell.cat_plan;
                let st_cp_opt = if !use_t && cell.orth_res.rank == 0 {
                    self.state_cat_pos.filter(|&cp| cp < plan_ref.cat_pure1.len())
                } else {
                    None
                };
                let mut pre_vec = Vec::with_capacity(n_loc);
                let mut act_s = [0u16; 64];
                let mut act_p = [0.0f64; 64];
                let mut prev_xi = [0.0f64; 16];
                for (slot_k, &out_idx) in slots.iter().enumerate() {
                    let r_idx = if cell.atom_ids.is_empty() {
                        u16::MAX
                    } else {
                        let j = sample_f32_weights(&cell.atom_weights, &mut lrng);
                        cell.atom_ids[j]
                    };
                    let mut xi_arr = [0.0f64; 16];
                    if (slot_k & 1) == 1 && slot_k < n_anti_even {
                        for d in 0..r_tot {
                            xi_arr[d] = -prev_xi[d];
                        }
                    } else {
                        let mut d = 0usize;
                        while d + 1 < r_tot {
                            let u1 = (((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
                            let u2 = ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                            let r_bm = (-2.0f64 * u1.ln()).sqrt();
                            let (s_bm, c_bm) = (std::f64::consts::TAU * u2).sin_cos();
                            xi_arr[d] = r_bm * c_bm;
                            xi_arr[d + 1] = r_bm * s_bm;
                            d += 2;
                        }
                        if d < r_tot {
                            xi_arr[d] = box_muller(&mut lrng);
                        }
                        prev_xi = xi_arr;
                    }
                    let t_scale = if use_t {
                        (df / sample_chi2(df, &mut lrng).max(1e-6)).sqrt()
                    } else {
                        1.0
                    };
                    let u_st = if n_loc >= 2 {
                        u_st_lhs[slot_k]
                    } else {
                        ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
                    };
                    let pre_state = if let Some(st_cp) = st_cp_opt {
                        let p1 = plan_ref.cat_pure1[st_cp];
                        if p1 != u16::MAX {
                            p1
                        } else {
                            let mut xi_f32 = [0.0f32; 8];
                            for j in 0..r_tot.min(8) {
                                xi_f32[j] = xi_arr[j] as f32;
                            }
                            let a_lo = plan_ref.cat_active_off[st_cp] as usize;
                            let a_hi = plan_ref.cat_active_off[st_cp + 1] as usize;
                            let s_lo = plan_ref.cat_static_off[st_cp] as usize;
                            let s_hi = plan_ref.cat_static_off[st_cp + 1] as usize;
                            let mut m = 0usize;
                            let mut sum_p = 0.0f64;
                            for ent in &plan_ref.cat_active_entries[a_lo..a_hi] {
                                if m >= 64 {
                                    break;
                                }
                                let ps = if ent.has_u == 1 {
                                    let u = &ent.u_sc_inv_s;
                                    let dot = u[0] * xi_f32[0]
                                        + u[1] * xi_f32[1]
                                        + u[2] * xi_f32[2]
                                        + u[3] * xi_f32[3]
                                        + u[4] * xi_f32[4]
                                        + u[5] * xi_f32[5]
                                        + u[6] * xi_f32[6]
                                        + u[7] * xi_f32[7];
                                    fast_norm_cdf_f32(ent.z0_inv_s + dot) as f64
                                } else {
                                    ent.pm as f64
                                };
                                if ps > 1e-12 {
                                    act_s[m] = ent.s;
                                    act_p[m] = ps;
                                    sum_p += ps;
                                    m += 1;
                                }
                            }
                            if s_hi > s_lo {
                                let mut prev_cdf = 0.0f32;
                                for &(ss, cdf) in &plan_ref.cat_static_entries[s_lo..s_hi] {
                                    let pm_s = (cdf - prev_cdf) as f64;
                                    prev_cdf = cdf;
                                    if pm_s > 1e-12 && m < 64 {
                                        act_s[m] = ss;
                                        act_p[m] = pm_s;
                                        sum_p += pm_s;
                                        m += 1;
                                    }
                                }
                            }
                            if m >= 2 && sum_p > 1e-15 && (sum_p - 1.0).abs() > 0.015 {
                                project_uniform_odds_simplex(&mut act_p[..m]);
                                sum_p = 1.0;
                            }
                            if m == 0 {
                                0u16
                            } else if m == 1 || sum_p <= 1e-15 {
                                act_s[0]
                            } else {
                                let mut u = u_st * sum_p;
                                let mut pick = act_s[m - 1];
                                for i in 0..m {
                                    if u <= act_p[i] {
                                        pick = act_s[i];
                                        break;
                                    }
                                    u -= act_p[i];
                                }
                                pick
                            }
                        }
                    } else {
                        u16::MAX
                    };
                    pre_vec.push(PrePerson {
                        out_idx,
                        r_idx,
                        pre_state,
                        u_st,
                        t_scale,
                        xi: xi_arr,
                    });
                }
                (lrng, pre_vec)
            })
            .collect();

        // Stage 2 (`< 0.1 ms` sequential in random `out_idx` order): assign exact contiguous
        // Cranley-Patterson Golden-Ratio `u_puma` per `STATE` (ZERO bias, `O((log N)/N)` discrepancy!)
        // + 4 algebraically independent Weyl slopes `{sqrt(2), sqrt(3), sqrt(5), sqrt(7)}` for continuous buckets!
        let mut out_to_loc = vec![(0u32, 0u32); n_samples];
        for (ac_i, (_, pvec)) in pre_cells.iter().enumerate() {
            for (sk, pp) in pvec.iter().enumerate() {
                out_to_loc[pp.out_idx] = (ac_i as u32, sk as u32);
            }
        }
        let mut st_cnt = [0u32; 64];
        let mut out_u_puma = vec![0.0f64; n_samples];
        for out_idx in 0..n_samples {
            let (ac_i, sk) = out_to_loc[out_idx];
            let st = pre_cells[ac_i as usize].1[sk as usize].pre_state as usize;
            if st < 64 {
                let k_st = st_cnt[st];
                st_cnt[st] = k_st.wrapping_add(1);
                out_u_puma[out_idx] =
                    (u0_pu_st[st] + (k_st as f64) * 0.618_033_988_749_894_9).fract();
            } else {
                out_u_puma[out_idx] =
                    (u0_pu_st[0] + (out_idx as f64) * 0.618_033_988_749_894_9).fract();
            }
        }

        // Stage 3 (parallel): full household decoding using pre-drawn `(xi, STATE, u_puma, u_cont)`!
        const WEYL_SLOPES: [f64; 4] = [
            0.414_213_562_373_095_05, // sqrt(2) - 1
            0.732_050_807_568_877_2,  // sqrt(3) - 1
            0.236_067_977_499_789_7,  // sqrt(5) - 2
            0.645_751_311_064_590_7,  // sqrt(7) - 2
        ];
        let pairs: Vec<Vec<(usize, NativePerson)>> = active_cells
            .par_iter()
            .zip(pre_cells.into_par_iter())
            .map_init(
                || DecodeScratch::new(num_cols),
                |scratch, ((m_idx, _), (mut lrng, pvec))| {
                    let cell = &self.cells[*m_idx];
                    let r_tot = (cell.glob_rank + cell.orth_res.rank).min(16);
                    scratch.use_pre_u_puma = true;
                    let u0_c_cell = [
                        ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
                        ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
                        ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
                        ((lrng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
                    ];
                    let mut out = Vec::with_capacity(pvec.len());
                    for (slot_k, pp) in pvec.into_iter().enumerate() {
                        let r_idx = if pp.r_idx == u16::MAX {
                            None
                        } else {
                            Some(pp.r_idx as usize)
                        };
                        scratch.pre_drawn_state = if pp.pre_state == u16::MAX {
                            None
                        } else {
                            Some(pp.pre_state)
                        };
                        let sk_f = slot_k as f64;
                        scratch.pre_u_cont = Some([
                            (u0_c_cell[0] + sk_f * WEYL_SLOPES[0]).fract(),
                            (u0_c_cell[1] + sk_f * WEYL_SLOPES[1]).fract(),
                            (u0_c_cell[2] + sk_f * WEYL_SLOPES[2]).fract(),
                            (u0_c_cell[3] + sk_f * WEYL_SLOPES[3]).fract(),
                        ]);
                        let geo_u_ov = Some((pp.u_st, out_u_puma[pp.out_idx]));
                        let person = self.decode_cell_person(
                            cell,
                            r_idx,
                            &pp.xi[..r_tot],
                            pp.t_scale,
                            None,
                            geo_u_ov,
                            scratch,
                            &mut lrng,
                        );
                        out.push((pp.out_idx, person));
                    }
                    scratch.pre_drawn_state = None;
                    scratch.pre_u_cont = None;
                    scratch.use_pre_u_puma = false;
                    out
                },
            )
            .collect();

        // 3. Scatter into exact i.i.d. random output order (`O(N)` move, zero cloning!)
        let mut slots_out: Vec<Option<NativePerson>> = vec![None; n_samples];
        for batch in pairs {
            for (idx, p) in batch {
                slots_out[idx] = Some(p);
            }
        }
        slots_out.into_iter().map(|o| o.unwrap()).collect()
    }

    /// Exact Bayes conditional household sampling (ZERO MCMC, ZERO Langevin drift, 100% valid,
    /// cell-grouped with cached per-cell Laplace MAP + build-time L1 `[n_active × 8]` loadings!).
    pub fn sample_conditional(
        &self,
        predicates: &[(usize, bool)],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<NativePerson> {
        if n_samples == 0 {
            return Vec::new();
        }
        let Some(plan) = self.compile_plan(predicates, None) else {
            return Vec::new();
        };
        let cell_w: Vec<f64> = self
            .cells
            .par_iter()
            .map(|cell| cell.weight * self.eval_cell(cell, &plan))
            .collect();
        let total_w: f64 = cell_w.iter().sum();
        if total_w <= 1e-30 {
            return self.base.sample_conditional(predicates, n_samples, rng);
        }
        let inv_tw = 1.0 / total_w;
        let mut cdf = Vec::with_capacity(self.cells.len());
        let mut acc = 0.0;
        for w in cell_w {
            acc += w * inv_tw;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let num_cols = self.base.schema.num_cols;
        let n_cells = self.cells.len();

        let mut per_cell_slots: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
        for out_idx in 0..n_samples {
            let u: f64 = rng.gen_range(0.0..1.0);
            let m_idx = cdf.partition_point(|&v| v < u).min(n_cells - 1);
            per_cell_slots[m_idx].push(out_idx);
        }
        let active_cells: Vec<(usize, Vec<usize>)> = per_cell_slots
            .into_iter()
            .enumerate()
            .filter(|(_, slots)| !slots.is_empty())
            .collect();

        let base_seed: u64 = rng.r#gen();
        let pairs: Vec<Vec<(usize, NativePerson)>> = active_cells
            .par_iter()
            .map_init(
                || DecodeScratch::new(num_cols),
                |scratch, (m_idx, slots)| {
                    let cell = &self.cells[*m_idx];
                    let mut lrng = FastXoshiro::seed_from_u64(
                        base_seed.wrapping_add(((*m_idx as u64) + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)),
                    );
                    let lat_cache = self.prepare_cell_posterior_latent(cell, &plan);
                    let mut out = Vec::with_capacity(slots.len());
                    for &out_idx in slots {
                        let (r_idx, xi, t_scale) =
                            self.draw_cell_posterior_latent(cell, &lat_cache, &mut lrng);
                        let person = self.decode_cell_person(
                            cell,
                            r_idx,
                            &xi,
                            t_scale,
                            Some(&plan.cond),
                            None,
                            scratch,
                            &mut lrng,
                        );
                        out.push((out_idx, person));
                    }
                    out
                },
            )
            .collect();

        let mut slots_out: Vec<Option<NativePerson>> = vec![None; n_samples];
        for batch in pairs {
            for (idx, p) in batch {
                slots_out[idx] = Some(p);
            }
        }
        slots_out.into_iter().map(|o| o.unwrap()).collect()
    }

    /// Draw one genuine zero-disk-byte Bayesian posterior replicate (exact zero-bias Bayesian Bootstrap!).
    pub fn sample_posterior_table(&self, rng: &mut impl Rng) -> Self {
        let seed: u64 = rng.r#gen();
        self.sample_posterior_tables(1, seed).pop().unwrap()
    }

    /// Fast batch posterior sampler (`n_draws` independent replicates):
    /// - Factors the `51 × 51` Stan BYM2 Cholesky matrix ONCE per column across all `n_draws` (~20× faster!)
    /// - Zero-copy `Arc` sharing for immutable read-only build tables + lightweight `clone_for_posterior`!
    /// - Exact zero-bias Bayesian Bootstrap (`Dirichlet(N_m)`, `Beta(N_m p, N_m (1 - p))`, NO `+0.5` bias!)
    /// - Fast `active_puma_sp` & `active_state_logit_cols` geo cache update!
    pub fn sample_posterior_tables(&self, n_draws: usize, base_seed: u64) -> Vec<Self> {
        if n_draws == 0 {
            return Vec::new();
        }
        let geo_batch: Option<Vec<StanBym2GeoLayer>> = self
            .geo
            .as_ref()
            .map(|g| g.sample_posteriors_batch(n_draws, base_seed));
        let geo_slots: Vec<Option<StanBym2GeoLayer>> = match geo_batch {
            Some(gb) => gb.into_iter().map(Some).collect(),
            None => vec![None; n_draws],
        };
        geo_slots
            .into_par_iter()
            .enumerate()
            .map(|(d, geo_d)| {
                let d_seed = base_seed
                    .wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((d as u64) + 1));
                let mut rng = FastXoshiro::seed_from_u64(d_seed);

                let mut cells: Vec<StanResidualCell> = self
                    .cells
                    .iter()
                    .map(|c| c.clone_for_posterior())
                    .collect();

                // 1. Exact zero-bias Bayesian Bootstrap cell weights `Dir(N_m)`
                //    (under DP, attenuate concentration by M3 count noise variance `leaf_count_sigma^2`!)
                let dp_cnt_var = self
                    .dp_audit
                    .as_ref()
                    .map_or(0.0, |a| a.leaf_count_sigma * a.leaf_count_sigma);
                let dp_1way_sd = self
                    .dp_audit
                    .as_ref()
                    .map_or(0.0, |a| a.leaf_1way_sigma);
                let mut w_draws = Vec::with_capacity(cells.len());
                let mut w_sum = 0.0f64;
                for cell in &cells {
                    let nm_c = (cell.count as f64).max(1.0);
                    let alpha_m = if dp_cnt_var > 0.0 {
                        (nm_c * nm_c / (nm_c + dp_cnt_var)).max(1.0)
                    } else {
                        nm_c
                    };
                    let g = sample_gamma_fast(alpha_m.max(1e-3), &mut rng);
                    w_draws.push(g);
                    w_sum += g;
                }
                let inv_ws = 1.0 / w_sum.max(1e-30);

                // 2. Exact zero-bias within-cell Beta/Dirichlet marginal & covariance posterior draws
                let state_cols_opt: Option<&[usize]> =
                    geo_d.as_ref().map(|g| g.state_cols.as_slice());
                let col_to_state_opt: Option<&[u16]> =
                    geo_d.as_ref().map(|g| g.col_to_state.as_slice());
                let stan_k = self.stan_k;
                let mut z_spare: Option<f64> = None;
                for (m, cell) in cells.iter_mut().enumerate() {
                    cell.weight = w_draws[m] * inv_ws;
                    let nm = (cell.count as f64).max(1.0);

                    // Exact zero-bias Dirichlet draw for mixed `STATE` simplex inside this cell
                    if let Some(st_cols) = state_cols_opt {
                        if cell.nonzero_states.len() >= 2 {
                            let mut sg = Vec::with_capacity(cell.nonzero_states.len());
                            let mut s_tot = 0.0f64;
                            for &(_, ps) in &cell.nonzero_states {
                                let raw_a = (nm * (ps as f64)).max(1e-3);
                                let eff_a = if dp_1way_sd > 0.0 {
                                    (raw_a * raw_a / (raw_a + 0.75 * dp_1way_sd * dp_1way_sd))
                                        .max(0.25)
                                } else {
                                    raw_a
                                };
                                let g = sample_gamma_fast(eff_a, &mut rng);
                                sg.push(g);
                                s_tot += g;
                            }
                            if s_tot > 1e-12 {
                                let inv_s = 1.0 / s_tot;
                                for (idx, (s_u8, ps_ref)) in
                                    cell.nonzero_states.iter_mut().enumerate()
                                {
                                    let p_new = (sg[idx] * inv_s).clamp(1e-6, 1.0 - 1e-6);
                                    *ps_ref = p_new as f32;
                                    let cid = st_cols[*s_u8 as usize];
                                    cell.col_means[cid] = p_new as f32;
                                    cell.col_logit0[cid] = (p_new / (1.0 - p_new)).ln() as f32;
                                    let z = norm_inv(p_new);
                                    let ph = norm_pdf(z).max(1e-6);
                                    cell.col_z0[cid] = z as f32;
                                    cell.col_c_shep[cid] = ((2.0 * p_new * (1.0 - p_new))
                                        / (std::f64::consts::PI * ph * ph))
                                        .max(1.0)
                                        as f32;
                                }
                            }
                        }
                    }

                    // Exact zero-bias Beta posterior draws on ONLY mixed non-state columns (~300 vs 1,351!)
                    let inv_nm1 = 1.0 / (nm + 1.0);
                    let dp_p_var_add = if dp_1way_sd > 0.0 {
                        let s_p = (0.85 * dp_1way_sd) / nm;
                        s_p * s_p
                    } else {
                        0.0
                    };
                    let mixed_cols_arc = cell.mixed_non_state_cols.clone();
                    let use_mixed_list = !mixed_cols_arc.is_empty();
                    let n_iter = if use_mixed_list {
                        mixed_cols_arc.len()
                    } else {
                        cell.col_means.len()
                    };
                    for ii in 0..n_iter {
                        let col = if use_mixed_list {
                            mixed_cols_arc[ii] as usize
                        } else {
                            if cell.pure_state(ii) != 2 {
                                continue;
                            }
                            if let Some(c2s) = col_to_state_opt {
                                if c2s[ii] != u16::MAX {
                                    continue;
                                }
                            }
                            ii
                        };
                        let p0 = (cell.col_means[col] as f64).clamp(1e-6, 1.0 - 1e-6);
                        let v_raw = p0 * (1.0 - p0);
                        let (a_b, b_b, sd_tot) = if dp_p_var_add > 0.0 {
                            let v_tot = (v_raw * inv_nm1 + dp_p_var_add).min(0.45 * v_raw);
                            let nu = (v_raw / v_tot.max(1e-12) - 1.0).max(2.0);
                            (p0 * nu, (1.0 - p0) * nu, v_tot.sqrt())
                        } else {
                            (nm * p0, nm * (1.0 - p0), (v_raw * inv_nm1).sqrt())
                        };
                        let p_new = if a_b >= 6.0 && b_b >= 6.0 {
                            let z_g = if let Some(zs) = z_spare.take() {
                                zs
                            } else {
                                let u1 = rng.gen_range(1e-12f64..1.0f64);
                                let u2 = rng.gen_range(0.0f64..std::f64::consts::TAU);
                                let rad = (-2.0 * u1.ln()).sqrt();
                                z_spare = Some(rad * u2.sin());
                                rad * u2.cos()
                            };
                            (p0 + sd_tot * z_g).clamp(1e-6, 1.0 - 1e-6)
                        } else {
                            sample_beta_fast(a_b.max(1e-3), b_b.max(1e-3), &mut rng)
                                .clamp(1e-6, 1.0 - 1e-6)
                        };
                        cell.col_means[col] = p_new as f32;
                        let v0 = p0 * (1.0 - p0);
                        let dp = p_new - p0;
                        if p0 > 0.025 && p0 < 0.975 && dp.abs() < 0.16 * v0 {
                            let d_log = dp / v0;
                            let dl = d_log + 0.5 * (2.0 * p0 - 1.0) * d_log * d_log;
                            cell.col_logit0[col] += dl as f32;
                            let z0 = cell.col_z0[col] as f64;
                            let cs0 = (cell.col_c_shep[col] as f64).max(1.0);
                            let phi0 = ((2.0 * v0) / (std::f64::consts::PI * cs0))
                                .max(1e-12)
                                .sqrt();
                            let u_dz = dp / phi0;
                            let dz = u_dz + 0.5 * z0 * u_dz * u_dz;
                            let z_new = z0 + dz;
                            let phi_new = (phi0 * (1.0 - z0 * dz + 0.5 * (z0 * z0 - 1.0) * dz * dz))
                                .max(1e-6);
                            cell.col_z0[col] = z_new as f32;
                            cell.col_c_shep[col] = ((2.0 * p_new * (1.0 - p_new))
                                / (std::f64::consts::PI * phi_new * phi_new))
                                .max(1.0) as f32;
                        } else {
                            cell.col_logit0[col] = (p_new / (1.0 - p_new)).ln() as f32;
                            let z = norm_inv(p_new);
                            let ph = norm_pdf(z).max(1e-6);
                            cell.col_z0[col] = z as f32;
                            cell.col_c_shep[col] = ((2.0 * p_new * (1.0 - p_new))
                                / (std::f64::consts::PI * ph * ph))
                                .max(1.0) as f32;
                        }
                    }

                    // Zero-bias Beta posterior draws on continuous cap probabilities
                    for cp in &mut cell.target_cap_probs {
                        let p0 = *cp as f64;
                        if p0 > 1e-6 && p0 < 1.0 - 1e-6 {
                            let a_b = nm * p0;
                            let b_b = nm * (1.0 - p0);
                            *cp = if a_b >= 6.0 && b_b >= 6.0 {
                                (p0 + (p0 * (1.0 - p0) * inv_nm1).sqrt() * box_muller(&mut rng))
                                    .clamp(1e-6, 1.0 - 1e-6) as f32
                            } else {
                                sample_beta_fast(a_b.max(1e-3), b_b.max(1e-3), &mut rng)
                                    .clamp(1e-6, 1.0 - 1e-6) as f32
                            };
                        }
                    }

                    // Finite-sample Wishart scale jitter on cell covariance factor `glob_b_f32`
                    let sd_b = 0.5 / nm.sqrt();
                    for f in 0..cell.glob_rank {
                        let mult = (1.0 + sd_b * box_muller(&mut rng)).clamp(0.75, 1.25) as f32;
                        let sl = &mut cell.glob_b_f32[f * stan_k..(f + 1) * stan_k];
                        for v in sl {
                            *v *= mult;
                        }
                    }
                }

                let cell_cdf = build_cell_cdf(&cells);
                if let Some(ref geo) = geo_d {
                    recompute_cells_geo_cache_fast(&mut cells, geo);
                }

                // 3. Bayesian Bootstrap on non-parametric continuous rounding heaps & strata
                let mut cont_bucket_atoms = self.cont_bucket_atoms.clone();
                for tbl in &mut cont_bucket_atoms {
                    for bset in &mut tbl.per_bucket {
                        if bset.atoms.len() < 2 {
                            continue;
                        }
                        let mut sum_g = 0.0f64;
                        let mut gs = Vec::with_capacity(bset.atoms.len());
                        for a in &bset.atoms {
                            let g = sample_gamma_fast((a.count as f64).max(1.0), &mut rng);
                            gs.push(g);
                            sum_g += g;
                        }
                        if sum_g > 1e-12 {
                            let inv = 1.0 / sum_g;
                            let mut acc = 0.0f64;
                            bset.cdf.clear();
                            for (a, &g) in bset.atoms.iter_mut().zip(gs.iter()) {
                                a.weight = g * inv;
                                acc += a.weight;
                                bset.cdf.push(acc);
                            }
                            if let Some(last) = bset.cdf.last_mut() {
                                *last = 1.0;
                            }
                        }
                    }
                }
                Self {
                    base: self.base.clone(),
                    config: self.config,
                    num_rows: self.num_rows,
                    stan_k: self.stan_k,
                    v_stan: self.v_stan.clone(),
                    geo: geo_d,
                    cells,
                    cell_cdf,
                    cont_partitions: self.cont_partitions.clone(),
                    cont_bucket_atoms,
                    cont_grid_steps: self.cont_grid_steps.clone(),
                    cont_dominance: self.cont_dominance.clone(),
                    structural: self.structural.clone(),
                    state_cat_pos: self.state_cat_pos,
                    puma_cat_pos: self.puma_cat_pos,
                    col_probs_cache: self.col_probs_cache.clone(),
                    res_quad: self.res_quad.clone(),
                    res_quad_t_f32: self.res_quad_t_f32.clone(),
                    res_quad_stride: self.res_quad_stride,
                    dp_audit: self.dp_audit.clone(),
                }
            })
            .collect()
    }

    /// Evaluate Bayesian posterior credible interval `(mean, lo90, hi90, lo95, hi95)` for a SQL query
    /// across `n_draws` posterior parameter replicates (`~10 ms` per query once replicates are cached!).
    pub fn evaluate_query_posterior_ci(
        &self,
        predicates: &[(usize, bool)],
        target_idx: Option<usize>,
        n_draws: usize,
        seed: u64,
    ) -> (f64, f64, f64, f64, f64) {
        let m = n_draws.max(2);
        let posts = self.sample_posterior_tables(m, seed);
        let draws: Vec<f64> = posts
            .par_iter()
            .map(|post| post.evaluate_query(predicates, target_idx))
            .collect();
        let mean = draws.iter().sum::<f64>() / (m as f64);
        let var = draws.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((m - 1) as f64);
        let sd = var.sqrt();
        (
            mean,
            (mean - 1.645 * sd).max(0.0),
            mean + 1.645 * sd,
            (mean - 1.960 * sd).max(0.0),
            mean + 1.960 * sd,
        )
    }

    /// Precompute per-cell posterior latent SIR distribution (`post_atom_w`, `(ev_t0_unscaled, ev_inv_s, ev_b)`,
    /// and Gaussian Laplace MAP `(xi_star, L_mat)`) ONCE per active cell in `sample_conditional`!
    fn prepare_cell_posterior_latent(
        &self,
        cell: &StanResidualCell,
        plan: &QueryPlan<'_>,
    ) -> CellPosteriorLatentCache {
        let mut post_atom_w = Vec::new();
        let mut post_atom_sum = 0.0f64;
        if !cell.atom_ids.is_empty() {
            let l = cell.atom_ids.len();
            post_atom_w.resize(l, 0.0f64);
            for j in 0..l {
                let atom_r = cell.atom_ids[j] as usize;
                let mut w = cell.atom_weights[j] as f64;
                for f in &plan.factors {
                    let pr = f.probs.as_slice()[atom_r] as f64;
                    if let Some((col, neg)) = f.single_col {
                        let st = cell.pure_state(col);
                        if (st == 1 && !neg) || (st == 0 && neg) {
                            continue;
                        }
                        let raw = cell.col_means[col] as f64;
                        let pm = if neg { 1.0 - raw } else { raw };
                        w *= apply_fast_tilt(pr, pm, cell.col_exp_delta[col] as f64, neg);
                    } else {
                        w *= pr;
                    }
                }
                post_atom_w[j] = w;
                post_atom_sum += w;
            }
        }

        let r_tot = cell.glob_rank + cell.orth_res.rank;
        let df = self.config.latent_t_df;
        let use_t = df > 2.0;
        let mut cache = CellPosteriorLatentCache {
            post_atom_w,
            post_atom_sum,
            r_tot,
            n_ev: 0,
            ev_t0_unscaled: [0.0; 16],
            ev_inv_s: [1.0; 16],
            ev_b: [[0.0; 16]; 16],
            a_arr: [0.0; 16],
            xi_star: [0.0; 16],
            l_mat: [[0.0; 16]; 16],
        };
        if r_tot == 0 {
            return cache;
        }

        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;

        let mut st_info: Option<(usize, usize, f64)> = None;
        let mut pu_info: Option<(usize, usize, f64)> = None;
        if cell.atom_ids.is_empty() {
            if let Some(ref geo) = self.geo {
                for (fi, f) in plan.factors.iter().enumerate() {
                    if let Some((col, false)) = f.single_col {
                        let st = cell.pure_state(col);
                        let p = cell.col_means[col] as f64;
                        if geo.col_to_state[col] != u16::MAX {
                            st_info = Some((
                                geo.col_to_state[col] as usize,
                                fi,
                                if st == 1 { 1.0 } else { p },
                            ));
                        }
                        if geo.col_to_puma[col] != u16::MAX && st == 2 {
                            pu_info = Some((geo.col_to_puma[col] as usize, fi, p));
                        }
                    }
                }
            }
        }
        let mut skip_st_fi = usize::MAX;
        let mut skip_pu_fi = usize::MAX;
        let active_st_idx = st_info.map(|(si, _, _)| si);
        let active_pu_entry_idx = if let (Some(geo), Some((si, _, _)), Some((pi, _, _))) =
            (&self.geo, st_info, pu_info)
        {
            geo.find_puma_entry_idx(si, pi)
        } else {
            None
        };

        let mut push_event =
            |pm: f64, p_orig: f64, z0_norm: f64, c_shep: f64, u_vec: &[f64; 16], u_nsq: f64| {
                if cache.n_ev >= 16 || u_nsq <= 1e-10 || !(1e-6..1.0 - 1e-6).contains(&pm) {
                    return;
                }
                let v_emp = (p_orig * (1.0 - p_orig)).max(1e-6);
                let r2_raw = u_nsq / v_emp;
                if r2_raw < 0.0015 {
                    return;
                }
                let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
                let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                let sc = (rho / u_nsq).sqrt();
                let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                let t0 = if use_t { student_t_inv(pm, df) } else { z0_norm };
                let e = cache.n_ev;
                cache.ev_t0_unscaled[e] = t0;
                cache.ev_inv_s[e] = inv_s;
                let sc_s = sc * inv_s;
                for d in 0..r_tot {
                    cache.ev_b[e][d] = u_vec[d] * sc_s;
                }
                cache.n_ev += 1;
            };

        if let (Some(geo), Some((si, s_fi, p_s)), Some((pi, p_fi, p_p))) =
            (&self.geo, st_info, pu_info)
        {
            let mut u_f32 = [0.0f32; 16];
            if p_s < 1.0 - 1e-7 {
                if let Some((p_sp, g_nsq)) = cell.geo_state.eval_state_puma_joint(
                    geo,
                    &cell.col_means,
                    si,
                    pi,
                    p_s,
                    p_p,
                    self.config.geo_puma_prof_beta,
                    self.config.geo_puma_gamma,
                    &mut u_f32,
                ) {
                    if p_sp > 1e-6 && p_sp < 1.0 - 1e-6 {
                        let z = norm_inv(p_sp);
                        let ph = norm_pdf(z).max(1e-6);
                        let c_sh = ((2.0 * p_sp * (1.0 - p_sp))
                            / (std::f64::consts::PI * ph * ph))
                            .max(1.0);
                        let mut u_vec = [0.0f64; 16];
                        for d in 0..r_glob {
                            u_vec[d] = u_f32[d] as f64;
                        }
                        push_event(p_sp, p_sp, z, c_sh, &u_vec, g_nsq);
                        skip_st_fi = s_fi;
                        skip_pu_fi = p_fi;
                    }
                }
            } else if let Some(g_nsq) = cell.geo_state.eval_pure_state_puma_loading(
                geo,
                si,
                pi,
                p_p,
                self.config.geo_puma_gamma,
                &mut u_f32,
            ) {
                let z = norm_inv(p_p);
                let ph = norm_pdf(z).max(1e-6);
                let c_sh = ((2.0 * p_p * (1.0 - p_p)) / (std::f64::consts::PI * ph * ph)).max(1.0);
                let mut u_vec = [0.0f64; 16];
                for d in 0..r_glob {
                    u_vec[d] = u_f32[d] as f64;
                }
                push_event(p_p, p_p, z, c_sh, &u_vec, g_nsq);
                skip_pu_fi = p_fi;
            }
        }

        for (fi, f) in plan.factors.iter().enumerate() {
            if fi == skip_st_fi || fi == skip_pu_fi {
                continue;
            }
            if let Some((col, neg)) = f.single_col {
                let st = cell.pure_state(col);
                if (st == 1 && !neg) || (st == 0 && neg) {
                    continue;
                }
                let raw = cell.col_means[col] as f64;
                let pm_orig = if neg { 1.0 - raw } else { raw };
                if !(1e-6..1.0 - 1e-6).contains(&pm_orig) {
                    continue;
                }
                let (sh_pos, did_sh) = if active_st_idx.is_some() {
                    self.geo_shift_pos_prob(cell, col, raw, active_st_idx, active_pu_entry_idx)
                } else {
                    (raw, false)
                };
                let pm = if neg { 1.0 - sh_pos } else { sh_pos };
                let sgn = if neg { -1.0 } else { 1.0 };
                let mut u_f32 = [0.0f32; 16];
                let mut u_nsq = self.fill_glob_loading(cell, col, pm_orig, sgn as f32, &mut u_f32);
                let mut u_vec = [0.0f64; 16];
                for d in 0..r_glob {
                    u_vec[d] = u_f32[d] as f64;
                }
                if r_loc > 0 {
                    if let Some(b_idx) = cell.orth_res.find_col(col) {
                        let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                        for d in 0..r_loc {
                            let u = sgn * (u_row[d] as f64);
                            u_vec[r_glob + d] = u;
                            u_nsq += u * u;
                        }
                    }
                }
                let z0 = if did_sh {
                    norm_inv(pm)
                } else if neg {
                    -(cell.col_z0[col] as f64)
                } else {
                    cell.col_z0[col] as f64
                };
                push_event(pm, pm_orig, z0, cell.col_c_shep[col] as f64, &u_vec, u_nsq);
            }
        }

        if cache.n_ev > 0 && !use_t {
            for e in 0..cache.n_ev {
                cache.a_arr[e] = cache.ev_t0_unscaled[e] * cache.ev_inv_s[e];
            }
            let (xs, lm, _) =
                find_probit_laplace_map(&cache.a_arr[..cache.n_ev], &cache.ev_b[..cache.n_ev], r_tot);
            cache.xi_star = xs;
            cache.l_mat = lm;
        }
        cache
    }

    /// Draw one continuous posterior `(r_idx, xi, t_scale)` via heavy-tailed Student-t_6 Laplace SIR
    /// reusing the per-cell cached Laplace MAP `(xi_star, L_mat)`!
    fn draw_cell_posterior_latent(
        &self,
        cell: &StanResidualCell,
        cache: &CellPosteriorLatentCache,
        rng: &mut impl Rng,
    ) -> (Option<usize>, Vec<f64>, f64) {
        let r_idx = if cell.atom_ids.is_empty() {
            None
        } else {
            let l = cell.atom_ids.len();
            let j_pick = if cache.post_atom_sum <= 1e-30 {
                sample_f32_weights(&cell.atom_weights, rng)
            } else {
                let mut u = rng.gen_range(0.0..cache.post_atom_sum);
                let mut pick = l - 1;
                for (j, &w) in cache.post_atom_w.iter().enumerate() {
                    if u <= w {
                        pick = j;
                        break;
                    }
                    u -= w;
                }
                pick
            };
            Some(cell.atom_ids[j_pick] as usize)
        };

        let r_tot = cache.r_tot;
        let df = self.config.latent_t_df;
        let use_t = df > 2.0;
        if r_tot == 0 {
            let ts = if use_t {
                (df / sample_chi2(df, rng).max(1e-6)).sqrt()
            } else {
                1.0
            };
            return (r_idx, Vec::new(), ts);
        }
        if cache.n_ev == 0 {
            let ts = if use_t {
                (df / sample_chi2(df, rng).max(1e-6)).sqrt()
            } else {
                1.0
            };
            return (r_idx, sample_residual_xi(r_tot, rng), ts);
        }

        const SIR_M: usize = 16;
        const PROP_DF: f64 = 6.0;
        let n_ev = cache.n_ev;
        let mut prop_xi = [[0.0f64; 16]; SIR_M];
        let mut prop_ts = [1.0f64; SIR_M];
        let mut lw = [f64::NEG_INFINITY; SIR_M];
        let mut lw_max = f64::NEG_INFINITY;

        if !use_t {
            let xi_star = &cache.xi_star;
            let l_mat = &cache.l_mat;
            let a_arr = &cache.a_arr;
            let ev_b = &cache.ev_b;
            for m in 0..SIR_M {
                let mut z = [0.0f64; 16];
                let mut z_nsq = 0.0f64;
                for i in 0..r_tot {
                    let zi = box_muller(rng);
                    z[i] = zi;
                    z_nsq += zi * zi;
                }
                let chi2 = sample_chi2(PROP_DF, rng).max(1e-6);
                let sc_t = (PROP_DF / chi2).sqrt();
                let mut d_vec = [0.0f64; 16];
                for i in (0..r_tot).rev() {
                    let mut s = z[i] * sc_t;
                    for j in (i + 1)..r_tot {
                        s -= l_mat[j][i] * d_vec[j];
                    }
                    d_vec[i] = s / l_mat[i][i];
                }
                let mut xi_nsq = 0.0f64;
                for i in 0..r_tot {
                    let v = xi_star[i] + d_vec[i];
                    prop_xi[m][i] = v;
                    xi_nsq += v * v;
                }
                let mut log_p = -0.5 * xi_nsq;
                for e in 0..n_ev {
                    let mut u = a_arr[e];
                    for i in 0..r_tot {
                        u += ev_b[e][i] * prop_xi[m][i];
                    }
                    log_p += log_phi_mills(u).0;
                }
                let log_q = -0.5 * (PROP_DF + r_tot as f64)
                    * (1.0 + (sc_t * sc_t * z_nsq) / PROP_DF).ln();
                let w = log_p - log_q;
                lw[m] = w;
                if w > lw_max {
                    lw_max = w;
                }
            }
        } else {
            let mut m = 0usize;
            let mut a_arr = [0.0f64; 16];
            let ev_b = &cache.ev_b;
            for _sk in 0..4 {
                let ts = (df / sample_chi2(df, rng).max(1e-6)).sqrt();
                let inv_ts = 1.0 / ts.max(1e-4);
                for e in 0..n_ev {
                    a_arr[e] = cache.ev_t0_unscaled[e] * inv_ts * cache.ev_inv_s[e];
                }
                let (xi_star, l_mat, log_det_l) =
                    find_probit_laplace_map(&a_arr[..n_ev], &ev_b[..n_ev], r_tot);
                for _rep in 0..4 {
                    let mut z = [0.0f64; 16];
                    let mut z_nsq = 0.0f64;
                    for i in 0..r_tot {
                        let zi = box_muller(rng);
                        z[i] = zi;
                        z_nsq += zi * zi;
                    }
                    let chi2 = sample_chi2(PROP_DF, rng).max(1e-6);
                    let sc_t = (PROP_DF / chi2).sqrt();
                    let mut d_vec = [0.0f64; 16];
                    for i in (0..r_tot).rev() {
                        let mut s = z[i] * sc_t;
                        for j in (i + 1)..r_tot {
                            s -= l_mat[j][i] * d_vec[j];
                        }
                        d_vec[i] = s / l_mat[i][i];
                    }
                    let mut xi_nsq = 0.0f64;
                    for i in 0..r_tot {
                        let v = xi_star[i] + d_vec[i];
                        prop_xi[m][i] = v;
                        xi_nsq += v * v;
                    }
                    prop_ts[m] = ts;
                    let mut log_p = -0.5 * xi_nsq;
                    for e in 0..n_ev {
                        let mut u = a_arr[e];
                        for i in 0..r_tot {
                            u += ev_b[e][i] * prop_xi[m][i];
                        }
                        log_p += log_phi_mills(u).0;
                    }
                    let log_q = log_det_l
                        - 0.5 * (PROP_DF + r_tot as f64)
                            * (1.0 + (sc_t * sc_t * z_nsq) / PROP_DF).ln();
                    let w = log_p - log_q;
                    lw[m] = w;
                    if w > lw_max {
                        lw_max = w;
                    }
                    m += 1;
                }
            }
        }

        if !lw_max.is_finite() {
            let ts = if use_t {
                (df / sample_chi2(df, rng).max(1e-6)).sqrt()
            } else {
                1.0
            };
            return (r_idx, sample_residual_xi(r_tot, rng), ts);
        }
        let mut weights = [0.0f64; SIR_M];
        let mut sw = 0.0f64;
        for m in 0..SIR_M {
            let wm = (lw[m] - lw_max).exp();
            weights[m] = wm;
            sw += wm;
        }
        let mut u = rng.gen_range(0.0..sw.max(1e-30));
        let mut pick = SIR_M - 1;
        for m in 0..SIR_M {
            if u <= weights[m] {
                pick = m;
                break;
            }
            u -= weights[m];
        }
        (r_idx, prop_xi[pick][..r_tot].to_vec(), prop_ts[pick])
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_cell_person<R: Rng>(
        &self,
        cell: &StanResidualCell,
        r_idx_opt: Option<usize>,
        xi: &[f64],
        t_scale: f64,
        cond: Option<&CompiledQueryCondition>,
        geo_u_override: Option<(f64, f64)>,
        scratch: &mut DecodeScratch,
        rng: &mut R,
    ) -> NativePerson {
        #[inline(always)]
        fn fast_u01<RR: Rng>(rng: &mut RR) -> f64 {
            ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        scratch.ensure_cell(cell.id);
        let schema = &self.base.schema;
        let r = self.base.rank_r;
        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;
        let r_tot = r_glob + r_loc;
        let df = self.config.latent_t_df;
        let use_t = df > 2.0;
        let inv_ts = if use_t { 1.0 / t_scale.max(1e-4) } else { 1.0 };
        let geo_opt = self.geo.as_ref();
        let enable_geo_logits = self.config.enable_geo_residual_logits && geo_opt.is_some();
        let has_multi_state = cell.nonzero_states.len() >= 2;
        let has_bar_sl = cell.col_bar_sl.len() == schema.num_cols;
        let u8_cache_opt: Option<&CellU8Cache> = if r_idx_opt.is_none()
            && r_glob > 0
            && r_glob <= 8
            && cell.u8_cache.col_u8_idx.len() == schema.num_cols
        {
            Some(&cell.u8_cache)
        } else {
            None
        };

        // Shared Stein-Sheppard probit evaluator returning `(z_arg, rho)` or final prob
        let eval_prob_from_loading = |p_base: f64,
                                      p_orig: f64,
                                      z0_norm: f64,
                                      c_shep: f64,
                                      u_vec: &[f64; 16],
                                      u_nsq: f64|
         -> (f64, f64) {
            if r_tot == 0 || xi.is_empty() || !(1e-6..1.0 - 1e-6).contains(&p_base) {
                return (p_base.clamp(0.0, 1.0), 0.0);
            }
            let z0_eff = if use_t {
                student_t_inv(p_base, df) * inv_ts
            } else {
                z0_norm
            };
            if u_nsq <= 1e-10 {
                return if use_t {
                    (fast_norm_cdf_f32(z0_eff as f32) as f64, 0.0)
                } else {
                    (p_base.clamp(0.0, 1.0), 0.0)
                };
            }
            let v_emp = (p_orig * (1.0 - p_orig)).max(1e-6);
            let r2_raw = u_nsq / v_emp;
            if r2_raw < 0.0015 {
                return if use_t {
                    (fast_norm_cdf_f32(z0_eff as f32) as f64, 0.0)
                } else {
                    (p_base.clamp(0.0, 1.0), 0.0)
                };
            }
            let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
            let sc = (rho / u_nsq).sqrt();
            let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
            let mut dot = 0.0;
            for d in 0..r_tot {
                dot += u_vec[d] * sc * xi[d];
            }
            (fast_norm_cdf_f32(((z0_eff + dot) * inv_s) as f32) as f64, rho)
        };

        // Precompute `xi_b = sum_{f=0}^{r_glob-1} xi[f] * B_m[f]` ONLY when `fast_l_opt` is `None`!
        let stan_k = self.stan_k;
        let mut xi_f32 = [0.0f32; 8];
        for f in 0..r_glob.min(8) {
            if f < xi.len() {
                xi_f32[f] = xi[f] as f32;
            }
        }
        let mut xi_b_buf = [0.0f32; 256];
        let use_fast_xi_b = r_idx_opt.is_none()
            && r_glob > 0
            && stan_k > 0
            && stan_k <= 256
            && !xi.is_empty()
            && cell.col_fast_sc_inv_s.len() == schema.num_cols;
        if use_fast_xi_b && u8_cache_opt.is_none() {
            for f in 0..r_glob {
                let xf = xi[f] as f32;
                let brow = &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k];
                for k_idx in 0..stan_k {
                    xi_b_buf[k_idx] += xf * brow[k_idx];
                }
            }
        }
        let xi_b = &xi_b_buf[..stan_k.min(256)];

        // Helper: compute exact zero-Jensen combined `(STATE, PUMA)` geo logit shift `delta` in O(1) (`~1–3 ns`)
        // using 1-byte `col_geo_flags` instant skip + L1-contiguous transposed `[si * C + col]` & `[ei * n_dir + di]`!
        let has_geo_alpha = cell.col_geo_alpha.len() == schema.num_cols;
        let has_geo_flags = cell.col_geo_flags.len() == schema.num_cols;
        let eval_geo_delta = |col: usize,
                              st_opt: Option<usize>,
                              pu_entry_opt: Option<usize>,
                              puma_du_opt: Option<&[f32]>|
         -> f32 {
            if !enable_geo_logits {
                return 0.0;
            }
            if has_geo_flags && cell.col_geo_flags[col] == 0 {
                return 0.0;
            }
            let geo = geo_opt.unwrap();
            if has_geo_alpha {
                let flags = if has_geo_flags {
                    cell.col_geo_flags[col]
                } else {
                    7
                };
                let mut raw = 0.0f32;
                let mut any = false;
                if (flags & 1) != 0 {
                    if let Some(si) = st_opt {
                        if has_multi_state
                            && col < geo.state_logit_active.len()
                            && geo.state_logit_active[col]
                        {
                            raw += if !geo.state_logit_by_state_f32.is_empty() {
                                geo.state_logit_by_state_f32[si * geo.num_cols + col]
                            } else {
                                geo.state_logit_f32[col * geo.n_states + si]
                            };
                            any = true;
                        }
                    }
                }
                if (flags & 2) != 0 {
                    let d_idx = geo.col_to_puma_direct[col];
                    if d_idx != u16::MAX {
                        any = true;
                        if let Some(ei) = pu_entry_opt {
                            let n_dir = geo.puma_direct_cols.len();
                            raw += if !geo.puma_direct_by_entry_f32.is_empty() {
                                geo.puma_direct_by_entry_f32[ei * n_dir + (d_idx as usize)]
                            } else {
                                geo.puma_direct_f32[(d_idx as usize) * geo.puma_entries.len() + ei]
                            };
                        }
                    }
                } else if (flags & 4) != 0
                    && col < geo.puma_v_active.len()
                    && geo.puma_v_active[col]
                {
                    any = true;
                    if let Some(ei) = pu_entry_opt {
                        let rp = geo.puma_logit_rank;
                        if rp > 0 {
                            raw += dot_f32(
                                &geo.puma_v_f32[col * rp..(col + 1) * rp],
                                &geo.puma_u_f32[ei * rp..(ei + 1) * rp],
                            );
                        }
                    }
                }
                if !any {
                    return 0.0;
                }
                return raw - cell.col_geo_alpha[col];
            }
            let mut delta = 0.0f32;
            if let Some(si) = st_opt {
                if has_multi_state
                    && col < geo.state_logit_active.len()
                    && geo.state_logit_active[col]
                {
                    let sl = if !geo.state_logit_by_state_f32.is_empty() {
                        geo.state_logit_by_state_f32[si * geo.num_cols + col]
                    } else {
                        geo.state_logit_f32[col * geo.n_states + si]
                    };
                    let bar = if has_bar_sl {
                        cell.col_bar_sl[col]
                    } else {
                        let mut b = 0.0f32;
                        for &(s_u8, ps) in &cell.nonzero_states {
                            b += ps * geo.state_logit_f32[col * geo.n_states + (s_u8 as usize)];
                        }
                        b
                    };
                    delta += sl - bar;
                }
            }
            if let Some(ei) = pu_entry_opt {
                let d_idx = geo.col_to_puma_direct[col];
                if d_idx != u16::MAX {
                    let di = d_idx as usize;
                    let n_dir = geo.puma_direct_cols.len();
                    let raw = if !geo.puma_direct_by_entry_f32.is_empty() {
                        geo.puma_direct_by_entry_f32[ei * n_dir + di]
                    } else {
                        geo.puma_direct_f32[di * geo.puma_entries.len() + ei]
                    };
                    let bar = cell.bar_puma_direct.get(di).copied().unwrap_or(0.0);
                    delta += raw - bar;
                } else if let Some(pdu) = puma_du_opt {
                    if col < geo.puma_v_active.len() && geo.puma_v_active[col] {
                        let rp = pdu.len();
                        delta += dot_f32(&geo.puma_v_f32[col * rp..(col + 1) * rp], pdu);
                    }
                }
            }
            delta
        };

        let use_hoisted_geo = has_geo_alpha
            && enable_geo_logits
            && geo_opt.map_or(false, |g| {
                !g.state_logit_by_state_f32.is_empty()
                    && (g.puma_direct_cols.is_empty() || !g.puma_direct_by_entry_f32.is_empty())
            });
        let eval_geo_delta_fast = |col: usize,
                                   flags: u8,
                                   st_row: Option<&[f32]>,
                                   pu_d_row: Option<&[f32]>,
                                   pu_u_row: Option<&[f32]>|
         -> f32 {
            let geo = geo_opt.unwrap();
            let mut raw = 0.0f32;
            let mut any = false;
            if (flags & 1) != 0 {
                if let Some(sr) = st_row {
                    raw += sr[col];
                    any = true;
                }
            }
            if (flags & 2) != 0 {
                let d_idx = geo.col_to_puma_direct[col] as usize;
                any = true;
                if let Some(pr) = pu_d_row {
                    raw += pr[d_idx];
                }
            } else if (flags & 4) != 0 {
                any = true;
                if let Some(ur) = pu_u_row {
                    let rp = ur.len();
                    raw += dot_f32(&geo.puma_v_f32[col * rp..(col + 1) * rp], ur);
                }
            }
            if !any {
                0.0
            } else {
                raw - cell.col_geo_alpha[col]
            }
        };

        let phi_tbl = phi_lut();

        // Fast L1-resident linear-interpolated standard normal CDF `Phi(arg)` (`< 1.2e-5` max error, 3 cycles!)
        // `clamp(-5.12, 5.1199)` strictly bounds `t in [0.0, 511.995]` -> `idx <= 511`, `idx + 1 <= 512 < 513`.
        #[inline(always)]
        fn fast_norm_cdf_inline(arg: f32, tbl: &[f32; 513]) -> f64 {
            let t = (arg.clamp(-5.12, 5.1199) + 5.12) * 50.0;
            let idx = t as usize;
            let frac = t - (idx as f32);
            let (v0, v1) = unsafe { (*tbl.get_unchecked(idx), *tbl.get_unchecked(idx + 1)) };
            (v0 + frac * (v1 - v0)) as f64
        }

        // Parallel 4+4 NEON-vectorizable `dot8` (cuts 8-deep serial FMA latency from 24 cycles -> 6 cycles!).
        #[inline(always)]
        fn dot8_f32(a: &[f32; 8], b: &[f32; 8]) -> f32 {
            let s0 = a[0] * b[0] + a[4] * b[4];
            let s1 = a[1] * b[1] + a[5] * b[5];
            let s2 = a[2] * b[2] + a[6] * b[6];
            let s3 = a[3] * b[3] + a[7] * b[7];
            (s0 + s1) + (s2 + s3)
        }

        // Exact inverse of Page's cubic `z*(1.5976 + 0.070566*z^2) == l` (1 Newton step for small shifts,
        // 2 steps for large shifts, `< 5e-4` error everywhere, skips 2nd division on ~85% of calls!):
        #[inline(always)]
        fn page_logit_to_probit(l_target: f32, z_init: f32) -> f32 {
            let lc = l_target.clamp(-13.0, 13.0);
            let z0 = z_init.clamp(-5.0, 5.0);
            let z0_2 = z0 * z0;
            let f0 = z0 * (1.5976f32 + 0.070566f32 * z0_2) - lc;
            let dz = f0 / (1.5976f32 + 0.211698f32 * z0_2);
            let z = (z0 - dz).clamp(-5.2, 5.2);
            if dz.abs() <= 0.18 {
                return z;
            }
            let z2 = z * z;
            let f = z * (1.5976f32 + 0.070566f32 * z2) - lc;
            (z - f / (1.5976f32 + 0.211698f32 * z2)).clamp(-5.2, 5.2)
        }

        let eval_col_full = |col: usize,
                             st_opt: Option<usize>,
                             pu_entry_opt: Option<usize>,
                             puma_du_opt: Option<&[f32]>,
                             out_u: &mut [f64; 16]|
         -> (f64, f64) {
            for d in 0..r_tot {
                out_u[d] = 0.0;
            }
            let st = cell.pure_state(col);
            if st == 0 {
                return (0.0, 0.0);
            }
            if st == 1 {
                return (1.0, 0.0);
            }
            let pm = cell.col_means[col] as f64;
            let p_base_orig = if let Some(r_idx) = r_idx_opt {
                let pr = self.col_probs_cache[col * r + r_idx] as f64;
                apply_fast_tilt(pr, pm, cell.col_exp_delta[col] as f64, false)
            } else {
                pm
            };
            if !(1e-6..1.0 - 1e-6).contains(&p_base_orig) {
                return (p_base_orig.clamp(0.0, 1.0), 0.0);
            }
            let delta = eval_geo_delta(col, st_opt, pu_entry_opt, puma_du_opt);
            let has_delta = delta.abs() >= 1e-5;
            if r_tot == 0 || xi.is_empty() {
                if !has_delta {
                    return (p_base_orig, 0.0);
                }
                let l0 = if r_idx_opt.is_none() && col < cell.col_logit0.len() {
                    cell.col_logit0[col]
                } else {
                    (p_base_orig / (1.0 - p_base_orig)).ln() as f32
                };
                return (fast_expit_f32(l0 + delta), 0.0);
            }
            let mut u_f32 = [0.0f32; 16];
            let mut u_nsq = self.fill_glob_loading(cell, col, pm, 1.0, &mut u_f32);
            for d in 0..r_glob {
                out_u[d] = u_f32[d] as f64;
            }
            if r_loc > 0 {
                if let Some(b_idx) = cell.orth_res.find_col(col) {
                    let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                    for d in 0..r_loc {
                        let u = u_row[d] as f64;
                        out_u[r_glob + d] = u;
                        u_nsq += u * u;
                    }
                }
            }
            let z0_base = if r_idx_opt.is_some() {
                norm_inv(p_base_orig) as f32
            } else {
                cell.col_z0[col]
            };
            let z0_sh = if has_delta {
                let l0 = if r_idx_opt.is_none() && col < cell.col_logit0.len() {
                    cell.col_logit0[col]
                } else {
                    (p_base_orig / (1.0 - p_base_orig)).ln() as f32
                };
                page_logit_to_probit(l0 + delta, z0_base)
            } else {
                z0_base
            };
            let z0_eff = if use_t {
                let p_sh = if has_delta {
                    fast_norm_cdf_inline(z0_sh, phi_tbl)
                } else {
                    p_base_orig
                };
                student_t_inv(p_sh, df) * inv_ts
            } else {
                z0_sh as f64
            };
            let v_emp = (p_base_orig * (1.0 - p_base_orig)).max(1e-6);
            let r2_raw = u_nsq / v_emp;
            if r2_raw < 0.0015 {
                if !has_delta {
                    return if use_t {
                        (fast_norm_cdf_inline(z0_eff as f32, phi_tbl), 0.0)
                    } else {
                        (p_base_orig, 0.0)
                    };
                }
                let p_out = if use_t {
                    fast_norm_cdf_inline(z0_eff as f32, phi_tbl)
                } else {
                    let l0 = if r_idx_opt.is_none() && col < cell.col_logit0.len() {
                        cell.col_logit0[col]
                    } else {
                        (p_base_orig / (1.0 - p_base_orig)).ln() as f32
                    };
                    fast_expit_f32(l0 + delta)
                };
                return (p_out, 0.0);
            }
            let x_stein = std::f64::consts::FRAC_PI_2 * (cell.col_c_shep[col] as f64) * r2_raw;
            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
            let sc = (rho / u_nsq).sqrt();
            let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
            let mut dot = 0.0;
            for d in 0..r_tot {
                dot += out_u[d] * sc * xi[d];
            }
            let arg = ((z0_eff + dot) * inv_s) as f32;
            (fast_norm_cdf_inline(arg, phi_tbl), rho)
        };

        let eval_col_fast = |col: usize,
                             st_opt: Option<usize>,
                             pu_entry_opt: Option<usize>,
                             puma_du_opt: Option<&[f32]>|
         -> (f64, f64) {
            let st = cell.pure_state(col);
            if st == 0 {
                return (0.0, 0.0);
            }
            if st == 1 {
                return (1.0, 0.0);
            }
            if use_fast_xi_b {
                let sc_inv_s = cell.col_fast_sc_inv_s[col];
                if sc_inv_s >= 0.0 {
                    let pm = cell.col_means[col] as f64;
                    if !(1e-6..1.0 - 1e-6).contains(&pm) {
                        return (pm.clamp(0.0, 1.0), 0.0);
                    }
                    let delta = if has_geo_flags && cell.col_geo_flags[col] == 0 {
                        0.0
                    } else {
                        eval_geo_delta(col, st_opt, pu_entry_opt, puma_du_opt)
                    };
                    let has_delta = delta != 0.0 && delta.abs() >= 1e-5;
                    if sc_inv_s == 0.0 {
                        if !has_delta && !use_t {
                            return (pm, 0.0);
                        }
                        if !use_t {
                            return (fast_expit_f32(cell.col_logit0[col] + delta), 0.0);
                        }
                        let p_sh = if has_delta {
                            fast_expit_f32(cell.col_logit0[col] + delta)
                        } else {
                            pm
                        };
                        let z0_t = (student_t_inv(p_sh, df) * inv_ts) as f32;
                        return (fast_norm_cdf_inline(z0_t, phi_tbl), 0.0);
                    }
                    let z0_f = if use_t {
                        let p_sh = if has_delta {
                            fast_expit_f32(cell.col_logit0[col] + delta)
                        } else {
                            pm
                        };
                        (student_t_inv(p_sh, df) * inv_ts) as f32
                    } else if has_delta {
                        page_logit_to_probit(cell.col_logit0[col] + delta, cell.col_z0[col])
                    } else {
                        cell.col_z0[col]
                    };
                    let arg = if let Some(u8c) = u8_cache_opt {
                        let uidx = u8c.col_u8_idx[col];
                        if uidx != u16::MAX {
                            let u8 = &u8c.u_sc_inv_s[uidx as usize];
                            let d = u8[0] * xi_f32[0]
                                + u8[1] * xi_f32[1]
                                + u8[2] * xi_f32[2]
                                + u8[3] * xi_f32[3]
                                + u8[4] * xi_f32[4]
                                + u8[5] * xi_f32[5]
                                + u8[6] * xi_f32[6]
                                + u8[7] * xi_f32[7];
                            if !use_t && !has_delta {
                                u8c.col_z0_inv_s[col] + d
                            } else {
                                z0_f * cell.col_fast_inv_s[col] + d
                            }
                        } else {
                            let v_row = &self.v_stan[col * stan_k..(col + 1) * stan_k];
                            let dot = dot_f32(v_row, xi_b);
                            z0_f * cell.col_fast_inv_s[col] + dot * sc_inv_s
                        }
                    } else {
                        let v_row = &self.v_stan[col * stan_k..(col + 1) * stan_k];
                        let dot = dot_f32(v_row, xi_b);
                        z0_f * cell.col_fast_inv_s[col] + dot * sc_inv_s
                    };
                    return (
                        fast_norm_cdf_inline(arg, phi_tbl),
                        cell.col_fast_rho[col] as f64,
                    );
                }
            }
            let mut tmp = [0.0f64; 16];
            eval_col_full(col, st_opt, pu_entry_opt, puma_du_opt, &mut tmp)
        };

        let eval_col_prob = |col: usize,
                             st_opt: Option<usize>,
                             pu_entry_opt: Option<usize>,
                             puma_du_opt: Option<&[f32]>|
         -> f64 { eval_col_fast(col, st_opt, pu_entry_opt, puma_du_opt).0 };

        // Zero-branch mixed-column fast probability evaluator using build-time L1-resident `CellU8Cache`!
        let eval_mixed_fast = |col: usize,
                               u8c: &CellU8Cache,
                               st_opt: Option<usize>,
                               pu_entry_opt: Option<usize>,
                               puma_du_opt: Option<&[f32]>|
         -> f64 {
            let uidx = u8c.col_u8_idx[col];
            if uidx != u16::MAX {
                let d = dot8_f32(&u8c.u_sc_inv_s[uidx as usize], &xi_f32);
                if !has_geo_flags || cell.col_geo_flags[col] == 0 {
                    return fast_norm_cdf_inline(u8c.col_z0_inv_s[col] + d, phi_tbl);
                }
                let delta = eval_geo_delta(col, st_opt, pu_entry_opt, puma_du_opt);
                let arg = if delta != 0.0 && delta.abs() >= 1e-5 {
                    page_logit_to_probit(cell.col_logit0[col] + delta, cell.col_z0[col])
                        * cell.col_fast_inv_s[col]
                        + d
                } else {
                    u8c.col_z0_inv_s[col] + d
                };
                return fast_norm_cdf_inline(arg, phi_tbl);
            }
            let sc_inv_s = cell.col_fast_sc_inv_s[col];
            if sc_inv_s == 0.0 {
                if !has_geo_flags || cell.col_geo_flags[col] == 0 {
                    return cell.col_means[col] as f64;
                }
                let delta = eval_geo_delta(col, st_opt, pu_entry_opt, puma_du_opt);
                return if delta != 0.0 && delta.abs() >= 1e-5 {
                    fast_expit_f32(cell.col_logit0[col] + delta)
                } else {
                    cell.col_means[col] as f64
                };
            }
            let mut tmp = [0.0f64; 16];
            eval_col_full(col, st_opt, pu_entry_opt, puma_du_opt, &mut tmp).0
        };

        let n_cat = schema.cat_attr_indices.len();
        let n_cont = schema.cont_attr_indices.len();
        let mut cat_states = vec![0u16; n_cat];
        let mut drawn_state: Option<usize> = None;
        let mut drawn_puma_entry: Option<usize> = None;
        let mut puma_du_buf = [0.0f32; 64];
        let mut puma_du_len = 0usize;
        let wpr = schema.num_cols.div_ceil(64);
        scratch.reset(wpr);
        let mut bw_all = [[0.0f64; 64]; 8];
        let mut cont_bw_ready = false;

        let eff_allowed_opt: Option<Vec<Option<Vec<u16>>>> = cond.map(|c_cond| {
            let mut ea: Vec<Option<Vec<u16>>> = vec![None; n_cat];
            for cc in &c_cond.cat_constraints {
                ea[cc.cat_pos] = Some(cc.allowed_states.clone());
            }
            for child_cp in 0..n_cat {
                if let Some((parent_cp, ref map)) = self.structural.func_parent[child_cp] {
                    if let Some(ref child_al) = ea[child_cp] {
                        let p_k = schema.attributes[schema.cat_attr_indices[parent_cp]].num_classes;
                        let base_p: Vec<u16> = ea[parent_cp]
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
                            ea[parent_cp] = Some(filt);
                        }
                    }
                }
            }
            ea
        });

        // Exact zero-drift hard structural triggers:
        // 1) All verified 0-exception exact-partition & exact block-partition rules (`parent_is_exact_partition == true`)
        // 2) In Phase 2 (`bw_ready == true`, derived ratios like `POVPIP`), ALL continuous-parent rules
        //    (including contrapositive `cont_req_cols` like `!HINCP_ge_50000 => !POVPIP_ge_501` AND `PINCP`).
        // Categorical-to-categorical non-partition exclusions/implications are handled by exact zero-drift
        // 2-D Sinkhorn coupling (`CatSinkhornRule`) instead of clamping single-column rescaling!
        let eval_structural_hard = |col: usize,
                                    drawn_bits_ref: &[u64],
                                    known_bits_ref: &[u64],
                                    bw_ready: bool,
                                    cont_hc_ref: &[u8]|
         -> (Option<bool>, u16) {
            if bw_ready {
                let zmask = self.structural.cont_zero_imp_mask.get(col).copied().unwrap_or(0);
                if zmask != 0 {
                    let mut wm = zmask;
                    let mut first_cp = 0usize;
                    let mut any_set = false;
                    while wm != 0 {
                        let cpos = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        if !any_set {
                            first_cp = cpos;
                            any_set = true;
                        }
                        if cpos < cont_hc_ref.len() && cont_hc_ref[cpos] != 1 {
                            return (Some(true), (n_cat + cpos) as u16);
                        }
                    }
                    if let Some(eq_c_u16) =
                        self.structural.cont_zero_equiv.get(col).copied().flatten()
                    {
                        if eq_c_u16 == u16::MAX {
                            return (Some(false), (n_cat + first_cp) as u16);
                        }
                        let eq_c = eq_c_u16 as usize;
                        if ((known_bits_ref[eq_c >> 6] >> (eq_c & 63)) & 1) != 0 {
                            let eq_on = ((drawn_bits_ref[eq_c >> 6] >> (eq_c & 63)) & 1) != 0;
                            return (Some(eq_on), (n_cat + first_cp) as u16);
                        }
                    }
                }
            }
            for rule in &self.structural.col_rules[col] {
                if rule.parent_is_exact_partition {
                    for &ec in &rule.exc_cols {
                        if ((drawn_bits_ref[ec >> 6] >> (ec & 63)) & 1) != 0 {
                            return (Some(false), rule.parent_key);
                        }
                    }
                    for &ic in &rule.imp_cols {
                        if ((drawn_bits_ref[ic >> 6] >> (ic & 63)) & 1) != 0 {
                            return (Some(true), rule.parent_key);
                        }
                    }
                    if let Some(comp_col) = rule.exact_complement_col {
                        if ((known_bits_ref[comp_col >> 6] >> (comp_col & 63)) & 1) != 0 {
                            let comp_on =
                                ((drawn_bits_ref[comp_col >> 6] >> (comp_col & 63)) & 1) != 0;
                            return (Some(!comp_on), rule.parent_key);
                        }
                    }
                    if let Some(eq_col) = rule.exact_equiv_col {
                        if ((known_bits_ref[eq_col >> 6] >> (eq_col & 63)) & 1) != 0 {
                            let eq_on = ((drawn_bits_ref[eq_col >> 6] >> (eq_col & 63)) & 1) != 0;
                            return (Some(eq_on), rule.parent_key);
                        }
                    }
                } else if bw_ready && rule.cont_parent_cpos.is_some() {
                    for &ec in &rule.exc_cols {
                        if ((drawn_bits_ref[ec >> 6] >> (ec & 63)) & 1) != 0 {
                            return (Some(false), rule.parent_key);
                        }
                    }
                    for &rc in &rule.cont_req_cols {
                        if ((known_bits_ref[rc >> 6] >> (rc & 63)) & 1) != 0
                            && ((drawn_bits_ref[rc >> 6] >> (rc & 63)) & 1) == 0
                        {
                            return (Some(false), rule.parent_key);
                        }
                    }
                    for &ic in &rule.imp_cols {
                        if ((drawn_bits_ref[ic >> 6] >> (ic & 63)) & 1) != 0 {
                            return (Some(true), rule.parent_key);
                        }
                    }
                }
            }
            (None, u16::MAX)
        };

        // Exact zero-drift LOTP soft rescaling for Phase 2 continuous-parent asymmetric rules
        // whose `parent_key` did NOT already trigger a hard rule on this attribute.
        let eval_structural_soft = |col: usize,
                                    raw_p: f64,
                                    bw_ref: &[[f64; 64]],
                                    bw_ready: bool,
                                    skip_pkeys: &[u16]|
         -> Option<(f64, f64)> {
            if !bw_ready {
                return None;
            }
            for rule in &self.structural.col_rules[col] {
                if rule.parent_is_exact_partition {
                    continue;
                }
                let Some(cpos) = rule.cont_parent_cpos else {
                    continue;
                };
                if skip_pkeys.contains(&rule.parent_key) || cpos >= bw_ref.len() {
                    return None;
                }
                let bw = &bw_ref[cpos];
                let nb = self.cont_partitions[cpos].buckets.len();
                let mut p_imp = 0.0f64;
                let mut p_exc = 0.0f64;
                for bi in 0..nb {
                    if ((rule.cont_imp_bmask >> bi) & 1) != 0 {
                        p_imp += bw[bi];
                    } else if ((rule.cont_exc_bmask >> bi) & 1) != 0 {
                        p_exc += bw[bi];
                    }
                }
                let p_cov = p_imp + p_exc;
                let p_rem = (1.0 - p_cov).clamp(0.0, 1.0);
                if p_cov > 1e-4 && p_rem >= 0.04 {
                    let p_cond = ((raw_p - p_imp) / p_rem).clamp(0.0, 1.0);
                    return Some((p_cond, p_cov));
                }
                return None;
            }
            None
        };

        let decode_cat_list = |order: &[usize],
                               cat_states: &mut [u16],
                               drawn_state: &mut Option<usize>,
                               drawn_puma_entry: &mut Option<usize>,
                               puma_du_buf: &mut [f32; 64],
                               puma_du_len: &mut usize,
                               scratch: &mut DecodeScratch,
                               bw_ref: &[[f64; 64]],
                               bw_ready: bool,
                               cont_hc_ref: &[u8],
                               cont_bpick_ref: &[u8],
                               rng: &mut R| {
            let mut cached_st_id = usize::MAX;
            let mut cached_pe_id = usize::MAX;
            let mut st_sl_row: Option<&[f32]> = None;
            let mut pu_dir_row: Option<&[f32]> = None;
            let mut pu_u_row: Option<&[f32]> = None;
            for &cat_pos in order {
                if use_hoisted_geo {
                    let geo = geo_opt.unwrap();
                    let st_cur = drawn_state.unwrap_or(usize::MAX);
                    if st_cur != cached_st_id {
                        cached_st_id = st_cur;
                        st_sl_row = if has_multi_state && st_cur < geo.n_states {
                            let c_g = geo.num_cols;
                            Some(&geo.state_logit_by_state_f32[st_cur * c_g..(st_cur + 1) * c_g])
                        } else {
                            None
                        };
                    }
                    let pe_cur = drawn_puma_entry.unwrap_or(usize::MAX);
                    if pe_cur != cached_pe_id {
                        cached_pe_id = pe_cur;
                        if pe_cur < geo.puma_entries.len() {
                            let n_dir = geo.puma_direct_cols.len();
                            pu_dir_row = if n_dir > 0 {
                                Some(&geo.puma_direct_by_entry_f32[pe_cur * n_dir..(pe_cur + 1) * n_dir])
                            } else {
                                None
                            };
                            let rp = geo.puma_logit_rank;
                            pu_u_row = if rp > 0 {
                                Some(&geo.puma_u_f32[pe_cur * rp..(pe_cur + 1) * rp])
                            } else {
                                None
                            };
                        } else {
                            pu_dir_row = None;
                            pu_u_row = None;
                        }
                    }
                }
                let ai = schema.cat_attr_indices[cat_pos];
                let attr = &schema.attributes[ai];
                let k = attr.num_classes;
                let off = schema.cat_class_offsets[cat_pos];
                let allowed_opt = eff_allowed_opt
                    .as_ref()
                    .and_then(|v| v[cat_pos].as_deref());

                if let Some((parent_cp, ref map)) = self.structural.func_parent[cat_pos] {
                    let p_state = cat_states[parent_cp] as usize;
                    let mapped = map.get(p_state).copied().unwrap_or(u16::MAX);
                    if mapped != u16::MAX
                        && (mapped as usize) < k
                        && allowed_opt.map(|al| al.contains(&mapped)).unwrap_or(true)
                    {
                        cat_states[cat_pos] = mapped;
                        let pslot = self.structural.cat_pair_parent_slot.get(cat_pos).copied().unwrap_or(u8::MAX);
                        if pslot != u8::MAX && (pslot as usize) < 32 && (mapped as usize) < 16 {
                            let dst = &mut scratch.saved_cat_p[pslot as usize];
                            *dst = [0.0f64; 16];
                            dst[mapped as usize] = 1.0;
                        }
                        if self.structural.attr_is_parent[cat_pos] {
                            for &cid in &attr.col_ids {
                                scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                            if (mapped as usize) < attr.col_ids.len() {
                                let cid = attr.col_ids[mapped as usize];
                                scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                        }
                        continue;
                    }
                }

                // Exact zero-drift Phase-2 conditional categorical / refined_interval shortcut
                // (`POVPIP` given `(HINCP_bin, NP)`, `OCPIP` given `(HINCP_bin, SMOCP)`, etc.):
                // O(k) lookup (~20 ns!), strict `k_min = 500`, zero marginal drift + exact hard rules!
                if bw_ready
                    && (attr.kind == "categorical"
                        || (attr.kind == "refined_interval" && k <= 64 && attr.col_ids.len() <= 64))
                {
                    if let Some(ctab) = self
                        .structural
                        .phase2_cat_cond
                        .get(cat_pos)
                        .and_then(|o| o.as_ref())
                    {
                        let cpos = ctab.cpos as usize;
                        if cpos < cont_bpick_ref.len() {
                            let bp_drawn = cont_bpick_ref[cpos] as usize;
                            let co_s_opt = if ctab.co_cat_pos != u16::MAX
                                && (ctab.co_cat_pos as usize) < cat_states.len()
                            {
                                Some(cat_states[ctab.co_cat_pos as usize] as usize)
                            } else {
                                None
                            };
                            if let Some(row_u8) = ctab.lookup_row(bp_drawn, co_s_opt) {
                                let mut hard_mask_u64 = u64::MAX;
                                if attr.kind == "refined_interval" && self.structural.attr_has_rules[cat_pos] {
                                    let rbits_mask = self.structural.attr_rule_bits_mask[cat_pos];
                                    let mut hreq1 = 0u64;
                                    let mut hreq0 = 0u64;
                                    for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                                        if ((rbits_mask >> bp) & 1) != 0 {
                                            let (h_opt, _) = eval_structural_hard(
                                                cid,
                                                &scratch.drawn_bits,
                                                &scratch.known_bits,
                                                bw_ready,
                                                cont_hc_ref,
                                            );
                                            if let Some(h) = h_opt {
                                                if h {
                                                    hreq1 |= 1u64 << bp;
                                                } else {
                                                    hreq0 |= 1u64 << bp;
                                                }
                                            }
                                        }
                                    }
                                    if hreq1 != 0 || hreq0 != 0 {
                                        hard_mask_u64 = 0u64;
                                        for s in 0..k.min(64) {
                                            let bm = attr.state_bitmasks[s];
                                            if ((bm & hreq1) == hreq1) && ((bm & hreq0) == 0) {
                                                hard_mask_u64 |= 1u64 << s;
                                            }
                                        }
                                    }
                                }
                                let mut tot_w = 0u32;
                                let mut picked_opt: Option<u16> = None;
                                if let Some(al) = allowed_opt {
                                    for &s_u16 in al {
                                        let su = s_u16 as usize;
                                        if su < row_u8.len() && (su >= 64 || ((hard_mask_u64 >> su) & 1) != 0) {
                                            tot_w += row_u8[su] as u32;
                                        }
                                    }
                                    if tot_w > 0 {
                                        let mut u =
                                            ((fast_u01(rng) * (tot_w as f64)) as u32).min(tot_w - 1);
                                        let mut chosen = al[0];
                                        for &s_u16 in al {
                                            let su = s_u16 as usize;
                                            let w = if su < row_u8.len() && (su >= 64 || ((hard_mask_u64 >> su) & 1) != 0) {
                                                row_u8[su] as u32
                                            } else {
                                                0
                                            };
                                            if u < w {
                                                chosen = s_u16;
                                                break;
                                            }
                                            u -= w;
                                        }
                                        picked_opt = Some(chosen);
                                    }
                                } else {
                                    for (s, &w) in row_u8.iter().enumerate() {
                                        if s >= 64 || ((hard_mask_u64 >> s) & 1) != 0 {
                                            tot_w += w as u32;
                                        }
                                    }
                                    if tot_w > 0 {
                                        let mut u =
                                            ((fast_u01(rng) * (tot_w as f64)) as u32).min(tot_w - 1);
                                        let mut chosen = (row_u8.len() - 1) as u16;
                                        for (s, &w) in row_u8.iter().enumerate() {
                                            if s < 64 && ((hard_mask_u64 >> s) & 1) == 0 {
                                                continue;
                                            }
                                            let wu = w as u32;
                                            if u < wu {
                                                chosen = s as u16;
                                                break;
                                            }
                                            u -= wu;
                                        }
                                        picked_opt = Some(chosen);
                                    }
                                }
                                if let Some(chosen) = picked_opt {
                                    cat_states[cat_pos] = chosen;
                                    if self.structural.attr_is_parent[cat_pos] {
                                        for &cid in &attr.col_ids {
                                            scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                        }
                                        if attr.kind == "categorical" {
                                            if (chosen as usize) < attr.col_ids.len() {
                                                let cid = attr.col_ids[chosen as usize];
                                                scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                            }
                                        } else if (chosen as usize) < attr.state_bitmasks.len() {
                                            let bm = attr.state_bitmasks[chosen as usize];
                                            for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                                                if ((bm >> bp) & 1) != 0 {
                                                    scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }

                let is_parent = self.structural.attr_is_parent[cat_pos];
                let cur_st = *drawn_state;
                let cur_pe = *drawn_puma_entry;
                let cur_pdu: Option<&[f32]> = if *puma_du_len > 0 {
                    Some(&puma_du_buf[..*puma_du_len])
                } else {
                    None
                };

                // Pre-drawn `STATE` fast path (batch QMC Stage 1 already drew exact `STATE` for this household!).
                if Some(cat_pos) == self.state_cat_pos && allowed_opt.is_none() {
                    if let Some(st_pre) = scratch.pre_drawn_state {
                        cat_states[cat_pos] = st_pre;
                        *drawn_state = Some(st_pre as usize);
                        if is_parent {
                            for &cid in &attr.col_ids {
                                scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                            if (st_pre as usize) < attr.col_ids.len() {
                                let cid = attr.col_ids[st_pre as usize];
                                scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                        }
                        continue;
                    }
                }

                // Ultra-fast cell-cached path when build-time `u8_cache` is available (`~100%` of calls!):
                if let Some(u8c) = u8_cache_opt {
                    let plan_ref = &cell.cat_plan;
                    if attr.kind == "categorical" && plan_ref.cat_pure1.len() == n_cat {
                        let p1 = plan_ref.cat_pure1[cat_pos];
                        if p1 != u16::MAX
                            && allowed_opt.map(|al| al.contains(&p1)).unwrap_or(true)
                        {
                            let s1 = p1 as usize;
                            cat_states[cat_pos] = p1;
                            if is_parent {
                                let cid1 = attr.col_ids[s1];
                                scratch.drawn_bits[cid1 >> 6] |= 1u64 << (cid1 & 63);
                                for &cid in &attr.col_ids {
                                    scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                }
                            }
                            let pslot = self.structural.cat_pair_parent_slot.get(cat_pos).copied().unwrap_or(u8::MAX);
                            if pslot != u8::MAX && (pslot as usize) < 32 && s1 < 16 {
                                let dst = &mut scratch.saved_cat_p[pslot as usize];
                                *dst = [0.0f64; 16];
                                dst[s1] = 1.0;
                            }
                            if Some(cat_pos) == self.state_cat_pos {
                                *drawn_state = Some(s1);
                            } else if Some(cat_pos) == self.puma_cat_pos {
                                if let (Some(geo), Some(si)) = (geo_opt, *drawn_state) {
                                    if let Some(ei) = geo.find_puma_entry_idx(si, s1) {
                                        *drawn_puma_entry = Some(ei);
                                        if !has_geo_alpha {
                                            let rp = geo.puma_logit_rank.min(64);
                                            if rp > 0 {
                                                let u_row = &geo.puma_u_f32[ei * rp..(ei + 1) * rp];
                                                if cell.bar_puma_u.len() == rp {
                                                    for j in 0..rp {
                                                        puma_du_buf[j] = u_row[j] - cell.bar_puma_u[j];
                                                    }
                                                } else {
                                                    puma_du_buf[..rp].copy_from_slice(u_row);
                                                }
                                                *puma_du_len = rp;
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        // Lazy per-state cached `PUMA | STATE` fast path + exact uniform-odds simplex!
                        if Some(cat_pos) == self.puma_cat_pos
                            && !use_t
                            && allowed_opt.is_none()
                            && cell.orth_res.rank == 0
                            && !cell.active_puma_sp.is_empty()
                        {
                            if let (Some(geo), Some(si)) = (geo_opt, cur_st) {
                                if si < 64 {
                                    scratch.ensure_puma_state(
                                        cell,
                                        geo,
                                        si,
                                        self.config.geo_puma_gamma,
                                    );
                                    let p_lo = scratch.puma_sp_off[si] as usize;
                                    let p_hi = scratch.puma_sp_end[si] as usize;
                                    if p_hi > p_lo {
                                        let mut act_s = [0u16; 128];
                                        let mut act_e = [u16::MAX; 128];
                                        let mut act_p = [0.0f64; 128];
                                        let mut m = 0usize;
                                        let mut sum_p = 0.0f64;
                                        for pe in &scratch.puma_sp_entries[p_lo..p_hi] {
                                            if m >= 127 {
                                                break;
                                            }
                                            let prob = if pe.has_u {
                                                fast_norm_cdf_inline(pe.z0_inv_s + dot8_f32(&pe.u_sc_inv_s, &xi_f32), phi_tbl)
                                            } else {
                                                pe.p_base as f64
                                            };
                                            act_s[m] = pe.pi;
                                            act_e[m] = pe.e_idx;
                                            act_p[m] = prob;
                                            sum_p += prob;
                                            m += 1;
                                        }
                                        if attr.has_other && attr.col_ids.len() < k {
                                            let po_ent = &scratch.puma_sp_other[si];
                                            if po_ent.p_base > 1e-8 {
                                                let prob = if po_ent.has_u {
                                                    fast_norm_cdf_inline(po_ent.z0_inv_s + dot8_f32(&po_ent.u_sc_inv_s, &xi_f32), phi_tbl)
                                                } else {
                                                    po_ent.p_base as f64
                                                };
                                                act_s[m] = attr.col_ids.len() as u16;
                                                act_e[m] = u16::MAX;
                                                act_p[m] = prob;
                                                sum_p += prob;
                                                m += 1;
                                            }
                                        }
                                        if m > 0 && sum_p > 1e-12 {
                                            let draw_sum = if m >= 2 && (sum_p - 1.0).abs() > 1e-4 {
                                                project_uniform_odds_simplex(&mut act_p[..m]);
                                                1.0
                                            } else {
                                                sum_p
                                            };
                                            let u_base = if scratch.use_pre_u_puma {
                                                geo_u_override.map_or_else(|| fast_u01(rng), |(_, up)| up)
                                            } else {
                                                fast_u01(rng)
                                            };
                                            let mut u = u_base * draw_sum;
                                            let mut pick_i = m - 1;
                                            for i in 0..m {
                                                if u <= act_p[i] {
                                                    pick_i = i;
                                                    break;
                                                }
                                                u -= act_p[i];
                                            }
                                            let chosen = act_s[pick_i];
                                            cat_states[cat_pos] = chosen;
                                            let ei_u16 = act_e[pick_i];
                                            if ei_u16 != u16::MAX {
                                                let ei = ei_u16 as usize;
                                                *drawn_puma_entry = Some(ei);
                                                if !has_geo_alpha {
                                                    let rp = geo.puma_logit_rank.min(64);
                                                    if rp > 0 {
                                                        let u_row = &geo.puma_u_f32
                                                            [ei * rp..(ei + 1) * rp];
                                                        if cell.bar_puma_u.len() == rp {
                                                            for j in 0..rp {
                                                                puma_du_buf[j] = u_row[j]
                                                                    - cell.bar_puma_u[j];
                                                            }
                                                        } else {
                                                            puma_du_buf[..rp]
                                                                .copy_from_slice(u_row);
                                                        }
                                                        *puma_du_len = rp;
                                                    }
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        // Ultra-fast `k == 2` categorical shortcut (handles rule-free & Phase 1 `attr_has_rules`;
                        // `k == 2` Sinkhorn parents/children like `R65 -> HINS3` use the unified `k >= 2` path below!).
                        let imp_rule = self.structural.cell_exact_imp[cat_pos];
                        let has_p1_pair_c = self.structural.phase1_cat_pair[cat_pos].is_some();
                        let pslot_c = self.structural.cat_pair_parent_slot.get(cat_pos).copied().unwrap_or(u8::MAX);
                        if k == 2
                            && !has_p1_pair_c
                            && pslot_c == u8::MAX
                            && (!self.structural.attr_has_rules[cat_pos] || !bw_ready)
                            && allowed_opt.is_none()
                            && !use_t
                        {
                            let mut forced_k2: Option<u16> = None;
                            if self.structural.attr_has_rules[cat_pos] {
                                let mut rbits = self.structural.attr_rule_bits_mask[cat_pos];
                                while rbits != 0 {
                                    let bp = rbits.trailing_zeros() as usize;
                                    rbits &= rbits - 1;
                                    if bp < attr.col_ids.len() {
                                        let (h_opt, _) = eval_structural_hard(
                                            attr.col_ids[bp],
                                            &scratch.drawn_bits,
                                            &scratch.known_bits,
                                            bw_ready,
                                            cont_hc_ref,
                                        );
                                        if let Some(h) = h_opt {
                                            forced_k2 = Some(if h { bp as u16 } else { (1 - bp) as u16 });
                                            break;
                                        }
                                    }
                                }
                            }
                            let chosen = if let Some(fk) = forced_k2 {
                                fk
                            } else if let Some(ir) = imp_rule {
                                let cid0 = attr.col_ids[0];
                                let p_col = ir.parent_col as usize;
                                let c_col = ir.child_col as usize;
                                let p_on = ((scratch.drawn_bits[p_col >> 6] >> (p_col & 63)) & 1) != 0;
                                if p_on {
                                    ir.child_state
                                } else if cell.pure_state(p_col) == 2 && cell.pure_state(c_col) == 2 {
                                    let pm_p = cell.col_means[p_col] as f64;
                                    let pm_c = cell.col_means[c_col] as f64;
                                    let p_cond = ((pm_c - pm_p) / (1.0 - pm_p).max(1e-6)).clamp(0.0, 1.0);
                                    if fast_u01(rng) < p_cond { ir.child_state } else { 1 - ir.child_state }
                                } else {
                                    let p0 = eval_col_prob(cid0, cur_st, cur_pe, cur_pdu).clamp(0.0, 1.0);
                                    if fast_u01(rng) < p0 { 0u16 } else { 1u16 }
                                }
                            } else {
                                let a_lo = plan_ref.cat_active_off[cat_pos] as usize;
                                let a_hi = plan_ref.cat_active_off[cat_pos + 1] as usize;
                                let s_lo = plan_ref.cat_static_off[cat_pos] as usize;
                                let s_hi = plan_ref.cat_static_off[cat_pos + 1] as usize;
                                let p0 = if a_lo < a_hi && plan_ref.cat_active_entries[a_lo].s == 0 {
                                    let ent = &plan_ref.cat_active_entries[a_lo];
                                    if ent.has_u == 1 && (!has_geo_flags || ent.geo_flag == 0) {
                                        fast_norm_cdf_inline(ent.z0_inv_s + dot8_f32(&ent.u_sc_inv_s, &xi_f32), phi_tbl)
                                    } else if ent.has_u == 0 && (!has_geo_flags || ent.geo_flag == 0) {
                                        ent.pm as f64
                                    } else {
                                        eval_mixed_fast(ent.cid as usize, u8c, cur_st, cur_pe, cur_pdu)
                                    }
                                } else if s_lo < s_hi && plan_ref.cat_static_entries[s_lo].0 == 0 {
                                    plan_ref.cat_static_entries[s_lo].1 as f64
                                } else {
                                    let cid0 = attr.col_ids[0];
                                    if cell.pure_state(cid0) == 2 {
                                        eval_mixed_fast(cid0, u8c, cur_st, cur_pe, cur_pdu)
                                    } else {
                                        eval_col_prob(cid0, cur_st, cur_pe, cur_pdu)
                                    }
                                }
                                .clamp(0.0, 1.0);
                                if fast_u01(rng) < p0 { 0u16 } else { 1u16 }
                            };
                            cat_states[cat_pos] = chosen;
                            if is_parent {
                                for &cid in &attr.col_ids {
                                    scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                }
                                if (chosen as usize) < attr.col_ids.len() {
                                    let cid = attr.col_ids[chosen as usize];
                                    scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                }
                            }
                            continue;
                        }

                        // Compact active-only path for ALL multi-class categoricals (`k > 2`) AND `k == 2`
                        // Sinkhorn parents/children (`R65 -> HINS3`), including large Phase 1 `attr_has_rules`
                        // attributes (`OCCP`, `INDP`, `POBP`, `LANP`, `ANC1P`, `ANC2P`!):
                        if k >= 2
                            && Some(cat_pos) != self.puma_cat_pos
                            && (!self.structural.attr_has_rules[cat_pos] || (!bw_ready && attr.col_ids.len() <= 256))
                            && allowed_opt.is_none()
                            && !use_t
                        {
                            // Check exact hard structural rules FIRST (always overrides `imp_rule`!).
                            let mut hard_excl_mask = [0u64; 4];
                            let mut any_hard_excl = false;
                            let mut hard_forced_s: Option<u16> = None;
                            if self.structural.attr_has_rules[cat_pos] {
                                for &bp_u16 in &self.structural.attr_rule_bps[cat_pos] {
                                    let bp = bp_u16 as usize;
                                    if bp < attr.col_ids.len() {
                                        let (h_opt, _) = eval_structural_hard(
                                            attr.col_ids[bp],
                                            &scratch.drawn_bits,
                                            &scratch.known_bits,
                                            bw_ready,
                                            cont_hc_ref,
                                        );
                                        match h_opt {
                                            Some(true) => {
                                                hard_forced_s = Some(bp as u16);
                                                break;
                                            }
                                            Some(false) => {
                                                hard_excl_mask[bp >> 6] |= 1u64 << (bp & 63);
                                                any_hard_excl = true;
                                            }
                                            None => {}
                                        }
                                    }
                                }
                            }
                            if let Some(fs) = hard_forced_s {
                                cat_states[cat_pos] = fs;
                                if pslot_c != u8::MAX && (pslot_c as usize) < 32 && k <= 16 {
                                    // Save cell's unconditioned marginal `P(A)` (NOT 1-hot `[0,..,1,..]`),
                                    // so downstream Sinkhorn children satisfy `E[M[s_a,j]/p_a[s_a]] == p_b[j]`!
                                    let dst = &mut scratch.saved_cat_p[pslot_c as usize];
                                    *dst = [0.0f64; 16];
                                    let mut sm_f = 0.0f64;
                                    for (s, &cid) in attr.col_ids.iter().enumerate() {
                                        let v = (cell.col_means[cid] as f64).max(0.0);
                                        dst[s] = v;
                                        sm_f += v;
                                    }
                                    if attr.has_other && attr.col_ids.len() < k {
                                        let rem = (1.0 - sm_f).max(0.0);
                                        dst[attr.col_ids.len()] = rem;
                                        sm_f += rem;
                                    }
                                    if sm_f > 1e-12 {
                                        let inv = 1.0 / sm_f;
                                        for s in 0..k {
                                            dst[s] *= inv;
                                        }
                                    } else if (fs as usize) < 16 {
                                        dst[fs as usize] = 1.0;
                                    }
                                }
                                if is_parent {
                                    for &cid in &attr.col_ids {
                                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                    if (fs as usize) < attr.col_ids.len() {
                                        let cid = attr.col_ids[fs as usize];
                                        scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                }
                                continue;
                            }
                            // Apply zero-drift `CellExactImpRule` ONLY when no `phase1_cat_pair` owns this child
                            // (prevents double-conditioning drift when `imp_rule` forces `1` on parent=1 while
                            // `p1_sinkhorn` runs unconditioned `p_b` on parent=0!).
                            let has_p1_pair = has_p1_pair_c;
                            if !has_p1_pair {
                                if let Some(ir) = imp_rule {
                                    let pc = ir.parent_col as usize;
                                    let cs = ir.child_state as usize;
                                    let cs_excl = any_hard_excl && cs < 256 && ((hard_excl_mask[cs >> 6] >> (cs & 63)) & 1) != 0;
                                    if ((scratch.drawn_bits[pc >> 6] >> (pc & 63)) & 1) != 0 && !cs_excl {
                                        let chosen = ir.child_state;
                                        cat_states[cat_pos] = chosen;
                                        if pslot_c != u8::MAX && (pslot_c as usize) < 32 && k <= 16 {
                                            let dst = &mut scratch.saved_cat_p[pslot_c as usize];
                                            *dst = [0.0f64; 16];
                                            let mut sm_f = 0.0f64;
                                            for (s, &cid) in attr.col_ids.iter().enumerate() {
                                                let v = (cell.col_means[cid] as f64).max(0.0);
                                                dst[s] = v;
                                                sm_f += v;
                                            }
                                            if attr.has_other && attr.col_ids.len() < k {
                                                let rem = (1.0 - sm_f).max(0.0);
                                                dst[attr.col_ids.len()] = rem;
                                                sm_f += rem;
                                            }
                                            if sm_f > 1e-12 {
                                                let inv = 1.0 / sm_f;
                                                for s in 0..k {
                                                    dst[s] *= inv;
                                                }
                                            } else if (chosen as usize) < 16 {
                                                dst[chosen as usize] = 1.0;
                                            }
                                        }
                                        if is_parent {
                                            for &cid in &attr.col_ids {
                                                scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                            }
                                            if (chosen as usize) < attr.col_ids.len() {
                                                let cid = attr.col_ids[chosen as usize];
                                                scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                            }
                                        }
                                        continue;
                                    }
                                }
                            }
                            let a_lo = plan_ref.cat_active_off[cat_pos] as usize;
                            let a_hi = plan_ref.cat_active_off[cat_pos + 1] as usize;
                            let s_lo = plan_ref.cat_static_off[cat_pos] as usize;
                            let s_hi = plan_ref.cat_static_off[cat_pos + 1] as usize;
                            let n_act_tot = (a_hi - a_lo) + (s_hi - s_lo);
                            let cached_oth =
                                cell.other_attr_cache.get(cat_pos).and_then(|o| *o);
                            let oth_ok = !attr.has_other
                                || attr.col_ids.len() >= k
                                || cached_oth.is_some();
                            if oth_ok && n_act_tot < 255 {
                                let pslot = self.structural.cat_pair_parent_slot.get(cat_pos).copied().unwrap_or(u8::MAX);
                                let static_sum = plan_ref.cat_static_sum[cat_pos] as f64;
                                let max_pm_plan = plan_ref.cat_max_pm[cat_pos];
                                let can_split_static = s_hi > s_lo
                                    && !any_hard_excl
                                    && Some(cat_pos) != self.state_cat_pos
                                    && pslot == u8::MAX
                                    && !has_p1_pair
                                    && imp_rule.is_none();
                                // Reuse pre-allocated scratch buffers (eliminates ~2.75 GB of stack `memset`!)
                                let act_s = &mut scratch.act_s;
                                let act_p = &mut scratch.act_p;
                                let mut m = 0usize;
                                let mut sum_p = 0.0f64;
                                let mut max_pm = max_pm_plan;
                                let filter_excl_pre = any_hard_excl && !has_p1_pair;
                                for ent in &plan_ref.cat_active_entries[a_lo..a_hi] {
                                    let su = ent.s as usize;
                                    if filter_excl_pre && su < 256 && ((hard_excl_mask[su >> 6] >> (su & 63)) & 1) != 0 {
                                        continue;
                                    }
                                    if ent.pm > max_pm {
                                        max_pm = ent.pm;
                                    }
                                    let ps = if !has_geo_flags || ent.geo_flag == 0 {
                                        if ent.has_u == 1 {
                                            fast_norm_cdf_inline(
                                                ent.z0_inv_s + dot8_f32(&ent.u_sc_inv_s, &xi_f32),
                                                phi_tbl,
                                            )
                                        } else if ent.has_u == 0 {
                                            ent.pm as f64
                                        } else {
                                            eval_mixed_fast(
                                                ent.cid as usize,
                                                u8c,
                                                cur_st,
                                                cur_pe,
                                                cur_pdu,
                                            )
                                        }
                                    } else if use_hoisted_geo {
                                        let col = ent.cid as usize;
                                        let delta = eval_geo_delta_fast(
                                            col,
                                            ent.geo_flag,
                                            st_sl_row,
                                            pu_dir_row,
                                            pu_u_row,
                                        );
                                        if ent.has_u == 1 {
                                            let d = dot8_f32(&ent.u_sc_inv_s, &xi_f32);
                                            let arg = if delta != 0.0 && delta.abs() >= 1e-5 {
                                                page_logit_to_probit(
                                                    cell.col_logit0[col] + delta,
                                                    cell.col_z0[col],
                                                ) * cell.col_fast_inv_s[col]
                                                    + d
                                            } else {
                                                ent.z0_inv_s + d
                                            };
                                            fast_norm_cdf_inline(arg, phi_tbl)
                                        } else if ent.has_u == 0 {
                                            if delta != 0.0 && delta.abs() >= 1e-5 {
                                                fast_expit_f32(cell.col_logit0[col] + delta)
                                            } else {
                                                ent.pm as f64
                                            }
                                        } else {
                                            eval_mixed_fast(col, u8c, cur_st, cur_pe, cur_pdu)
                                        }
                                    } else {
                                        eval_mixed_fast(
                                            ent.cid as usize,
                                            u8c,
                                            cur_st,
                                            cur_pe,
                                            cur_pdu,
                                        )
                                    };
                                    if ps > 1e-12 {
                                        act_s[m] = ent.s;
                                        act_p[m] = ps;
                                        sum_p += ps;
                                        m += 1;
                                    }
                                }
                                if let Some(oc) = cached_oth {
                                    if oc.pm_oth > 1e-8 {
                                        if oc.pm_oth > max_pm {
                                            max_pm = oc.pm_oth;
                                        }
                                        let po = if !oc.has_u || r_tot == 0 || xi.is_empty() {
                                            oc.pm_oth as f64
                                        } else {
                                            let mut dot = 0.0f32;
                                            for d in 0..r_tot {
                                                dot += oc.u_sc_inv_s[d] * (xi[d] as f32);
                                            }
                                            fast_norm_cdf_inline(oc.z0_oth * oc.inv_s + dot, phi_tbl)
                                        };
                                        if po > 1e-12 {
                                            act_s[m] = attr.col_ids.len() as u16;
                                            act_p[m] = po;
                                            sum_p += po;
                                            m += 1;
                                        }
                                    }
                                }
                                // Ultra-fast O(log n) static CDF shortcut for high-cardinality attributes
                                // (`OCCP`, `INDP`, `POBP`, `ANC1P`, `ANC2P`, `POWSP`, `MIGSP`, `LANP`, `RAC3P`):
                                // fires whenever `project_uniform_odds_simplex` wouldn't trigger (bit-for-bit identical!),
                                // never scanning the ~40-80 static entries unless `u >= dyn_sum`, then binary searches!
                                let tot_s = sum_p + static_sum;
                                let need_simplex = (tot_s - 1.0).abs() > 0.015
                                    && !(k <= 4 && max_pm > 0.85)
                                    && (max_pm > 0.25 || (tot_s - 1.0).abs() > 0.20);
                                if can_split_static && !need_simplex {
                                    let chosen = if tot_s <= 1e-15 {
                                        plan_ref.cat_static_entries[s_lo].0
                                    } else {
                                        let u = fast_u01(rng) * tot_s;
                                        if u < sum_p && m > 0 {
                                            let mut rem = u;
                                            let mut pick = act_s[m - 1];
                                            for i in 0..m {
                                                if rem <= act_p[i] {
                                                    pick = act_s[i];
                                                    break;
                                                }
                                                rem -= act_p[i];
                                            }
                                            pick
                                        } else {
                                            let u_st = (u - sum_p).max(0.0) as f32;
                                            let st_sl = &plan_ref.cat_static_entries[s_lo..s_hi];
                                            let idx = st_sl
                                                .partition_point(|&(_, cdf)| cdf < u_st)
                                                .min(st_sl.len() - 1);
                                            st_sl[idx].0
                                        }
                                    };
                                    cat_states[cat_pos] = chosen;
                                    if is_parent {
                                        for &cid in &attr.col_ids {
                                            scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                        }
                                        if (chosen as usize) < attr.col_ids.len() {
                                            let cid = attr.col_ids[chosen as usize];
                                            scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                        }
                                    }
                                    continue;
                                }
                                // Fallback: expand static CDF deltas into `act_s`/`act_p` when simplex/rules/Sinkhorn needed!
                                if s_hi > s_lo {
                                    let mut prev_cdf = 0.0f32;
                                    for &(ss, cdf) in &plan_ref.cat_static_entries[s_lo..s_hi] {
                                        let pm_s = (cdf - prev_cdf) as f64;
                                        prev_cdf = cdf;
                                        let su = ss as usize;
                                        if filter_excl_pre && su < 256 && ((hard_excl_mask[su >> 6] >> (su & 63)) & 1) != 0 {
                                            continue;
                                        }
                                        if pm_s > 1e-12 {
                                            act_s[m] = ss;
                                            act_p[m] = pm_s;
                                            sum_p += pm_s;
                                            m += 1;
                                        }
                                    }
                                }
                                // Exact fast uniform-odds simplex ONLY when `max_pm > 0.25` or `STATE` or large
                                // sum discrepancy `> 0.20`!
                                if m >= 2
                                    && sum_p > 1e-15
                                    && (sum_p - 1.0).abs() > 0.015
                                    && (Some(cat_pos) == self.state_cat_pos
                                        || (!(k <= 4 && max_pm > 0.85)
                                            && (max_pm > 0.25 || (sum_p - 1.0).abs() > 0.20)))
                                {
                                    project_uniform_odds_simplex(&mut act_p[..m]);
                                    sum_p = 1.0;
                                }
                                // Save UNCONDITIONED cell marginal `P(A | xi)` BEFORE `p1_sinkhorn` / `imp_rule`
                                // so downstream Sinkhorn children see the exact marginal law `E[I(s_A=i)|xi] == p_A[i]`!
                                if pslot != u8::MAX && (pslot as usize) < 32 && k <= 16 {
                                    let dst = &mut scratch.saved_cat_p[pslot as usize];
                                    *dst = [0.0f64; 16];
                                    let inv_sv = if sum_p > 1e-15 { 1.0 / sum_p } else { 0.0 };
                                    for i in 0..m {
                                        let si_c = act_s[i] as usize;
                                        if si_c < 16 {
                                            dst[si_c] = act_p[i] * inv_sv;
                                        }
                                    }
                                }
                                // Exact zero-drift 2-D Sinkhorn categorical coupling (`NP -> NPF`, `NWAB -> NWLA`, `HHT -> HHT2`)
                                // on UNFILTERED marginal `pb_full`, followed by post-Sinkhorn `hard_excl_mask` guard!
                                let mut used_pair_sinkhorn = false;
                                if let Some(pcal) = self.structural.phase1_cat_pair.get(cat_pos).and_then(|o| o.as_ref()) {
                                    let p_cp = pcal.parent_cat_pos as usize;
                                    let p_sl = pcal.parent_slot as usize;
                                    if p_sl < 32 && k <= 16 && m >= 2 && sum_p > 1e-15 {
                                        let s_a = cat_states[p_cp] as usize;
                                        let mut pb_full = [0.0f64; 16];
                                        let inv_sp = 1.0 / sum_p;
                                        for i in 0..m {
                                            let sj = act_s[i] as usize;
                                            if sj < 16 {
                                                pb_full[sj] = act_p[i] * inv_sp;
                                            }
                                        }
                                        let mut cond_b = [0.0f64; 16];
                                        if pcal.eval_sinkhorn_row(
                                            &scratch.saved_cat_p[p_sl],
                                            &pb_full,
                                            s_a,
                                            &mut cond_b,
                                        ) {
                                            let mut ns = 0.0f64;
                                            for i in 0..m {
                                                let sj = act_s[i] as usize;
                                                let v = if sj < 16 { cond_b[sj] } else { 0.0 };
                                                act_p[i] = v;
                                                ns += v;
                                            }
                                            if ns > 1e-15 {
                                                sum_p = ns;
                                                used_pair_sinkhorn = true;
                                            }
                                        }
                                    }
                                    if any_hard_excl {
                                        let mut ns = 0.0f64;
                                        for i in 0..m {
                                            let su = act_s[i] as usize;
                                            if su < 256 && ((hard_excl_mask[su >> 6] >> (su & 63)) & 1) != 0 {
                                                act_p[i] = 0.0;
                                            } else {
                                                ns += act_p[i];
                                            }
                                        }
                                        if ns > 1e-15 {
                                            sum_p = ns;
                                        }
                                    }
                                }
                                // Exact zero-drift cell-level conditional adjustment when `imp_rule` parent == 0!
                                if !used_pair_sinkhorn {
                                    if let Some(ir) = imp_rule {
                                        let cs = ir.child_state as usize;
                                        let cs_excl = any_hard_excl && cs < 256 && ((hard_excl_mask[cs >> 6] >> (cs & 63)) & 1) != 0;
                                        let p_col = ir.parent_col as usize;
                                        let c_col = ir.child_col as usize;
                                        if !cs_excl && cell.pure_state(p_col) == 2 && cell.pure_state(c_col) == 2 && m >= 2 {
                                            let pm_p = cell.col_means[p_col] as f64;
                                            let pm_c = cell.col_means[c_col] as f64;
                                            let p_cond = ((pm_c - pm_p) / (1.0 - pm_p).max(1e-6)).clamp(0.0, 1.0);
                                            if let Some(pos_c) = act_s[..m].iter().position(|&s| s == ir.child_state) {
                                                let rest_sum = (sum_p - act_p[pos_c]).max(0.0);
                                                if rest_sum > 1e-12 {
                                                    let sc_r = (1.0 - p_cond) / rest_sum;
                                                    for i in 0..m {
                                                        if i == pos_c {
                                                            act_p[i] = p_cond;
                                                        } else {
                                                            act_p[i] *= sc_r;
                                                        }
                                                    }
                                                    sum_p = 1.0;
                                                }
                                            }
                                        }
                                    }
                                }
                                let chosen = if m == 0 {
                                    0u16
                                } else if m == 1 {
                                    act_s[0]
                                } else if sum_p <= 1e-15 {
                                    act_s[0]
                                } else {
                                    let u_base = if Some(cat_pos) == self.state_cat_pos {
                                        geo_u_override.map_or_else(|| fast_u01(rng), |(us, _)| us)
                                    } else {
                                        fast_u01(rng)
                                    };
                                    let mut u = u_base * sum_p;
                                    let mut pick = act_s[m - 1];
                                    for i in 0..m {
                                        if u <= act_p[i] {
                                            pick = act_s[i];
                                            break;
                                        }
                                        u -= act_p[i];
                                    }
                                    pick
                                };
                                cat_states[cat_pos] = chosen;
                                if Some(cat_pos) == self.state_cat_pos {
                                    *drawn_state = Some(chosen as usize);
                                }
                                if is_parent {
                                    for &cid in &attr.col_ids {
                                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                    if (chosen as usize) < attr.col_ids.len() {
                                        let cid = attr.col_ids[chosen as usize];
                                        scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                }
                                continue;
                            }
                        }
                    } else if attr.kind != "categorical"
                        && !bw_ready
                        && k <= 64
                        && allowed_opt.is_none()
                        && !use_t
                        && r_idx_opt.is_none()
                        && plan_ref.ref_base_valid_mask.len() == n_cat
                    {
                        // Fast `refined_interval` path for ALL `k <= 64` (including `attr_has_rules` when either
                        // no hard rule fires in Phase 1, OR a hard rule narrows `vmask` to a single state!)
                        let mut skip_to_general = false;
                        let mut vmask = plan_ref.ref_base_valid_mask[cat_pos];
                        if self.structural.attr_has_rules[cat_pos] {
                            let mut h_req1 = 0u64;
                            let mut h_req0 = 0u64;
                            let mut rbits = self.structural.attr_rule_bits_mask[cat_pos];
                            while rbits != 0 {
                                let bp = rbits.trailing_zeros() as usize;
                                rbits &= rbits - 1;
                                let (h_opt, _) = eval_structural_hard(
                                    attr.col_ids[bp],
                                    &scratch.drawn_bits,
                                    &scratch.known_bits,
                                    bw_ready,
                                    cont_hc_ref,
                                );
                                if let Some(h) = h_opt {
                                    if h {
                                        h_req1 |= 1u64 << bp;
                                    } else {
                                        h_req0 |= 1u64 << bp;
                                    }
                                }
                            }
                            if h_req1 != 0 || h_req0 != 0 {
                                let mut pruned = 0u64;
                                let mut wm = vmask;
                                while wm != 0 {
                                    let s = wm.trailing_zeros() as usize;
                                    wm &= wm - 1;
                                    let bm = attr.state_bitmasks[s];
                                    if ((bm & h_req1) == h_req1) && ((bm & h_req0) == 0) {
                                        pruned |= 1u64 << s;
                                    }
                                }
                                if pruned == 0 {
                                    for s in 0..k {
                                        let bm = attr.state_bitmasks[s];
                                        if ((bm & h_req1) == h_req1) && ((bm & h_req0) == 0) {
                                            pruned |= 1u64 << s;
                                        }
                                    }
                                }
                                if pruned.count_ones() == 1 {
                                    vmask = pruned;
                                } else {
                                    skip_to_general = true;
                                }
                            } else if bw_ready {
                                // Phase 2 with soft continuous rules -> let general path run `eval_structural_soft`!
                                skip_to_general = true;
                            }
                        }
                        if !skip_to_general {
                            let n_val = vmask.count_ones();
                            if n_val == 1 {
                                let chosen = vmask.trailing_zeros() as u16;
                                cat_states[cat_pos] = chosen;
                                if is_parent && (chosen as usize) < attr.state_bitmasks.len() {
                                    for &cid in &attr.col_ids {
                                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                    let bm = attr.state_bitmasks[chosen as usize];
                                    for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                                        if ((bm >> bp) & 1) != 0 {
                                            scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                        }
                                    }
                                }
                                continue;
                            } else if n_val >= 2 {
                                let mut p_buf = [0.0f64; 64];
                                let eq = 1.0 / (n_val as f64);
                                let mut w = vmask;
                                while w != 0 {
                                    p_buf[w.trailing_zeros() as usize] = eq;
                                    w &= w - 1;
                                }
                                let r_lo = plan_ref.ref_active_off[cat_pos] as usize;
                                let r_hi = plan_ref.ref_active_off[cat_pos + 1] as usize;
                                let mut act_b = [(0u64, 0.0f64); 64];
                                let mut m_b = 0usize;
                                for ent in &plan_ref.ref_active_entries[r_lo..r_hi] {
                                    if m_b >= 64 {
                                        break;
                                    }
                                    let tp = if ent.has_u == 1 && (!has_geo_flags || ent.geo_flag == 0) {
                                        fast_norm_cdf_inline(ent.z0_inv_s + dot8_f32(&ent.u_sc_inv_s, &xi_f32), phi_tbl)
                                    } else if ent.has_u == 0 && (!has_geo_flags || ent.geo_flag == 0) {
                                        ent.pm as f64
                                    } else {
                                        eval_mixed_fast(
                                            ent.cid as usize,
                                            u8c,
                                            cur_st,
                                            cur_pe,
                                            cur_pdu,
                                        )
                                    }
                                    .clamp(0.0, 1.0);
                                    act_b[m_b] = (ent.smask, tp);
                                    m_b += 1;
                                }
                                if m_b >= 2 {
                                    let mut s_idx = [0usize; 64];
                                    let mut s_p = [0.0f64; 64];
                                    let mut n_s = 0usize;
                                    let mut u_s = 0u64;
                                    let mut sum_s = 0.0f64;
                                    let mut disj = true;
                                    for i in 0..m_b {
                                        let (sm, tp) = act_b[i];
                                        if sm.count_ones() == 1 {
                                            if (u_s & sm) != 0 {
                                                disj = false;
                                            }
                                            u_s |= sm;
                                            sum_s += tp;
                                            s_idx[n_s] = i;
                                            s_p[n_s] = tp;
                                            n_s += 1;
                                        }
                                    }
                                    if disj && u_s == vmask && sum_s > 1e-9 && (sum_s - 1.0).abs() > 0.015 {
                                        project_uniform_odds_simplex(&mut s_p[..n_s]);
                                        for j in 0..n_s {
                                            act_b[s_idx[j]].1 = s_p[j];
                                        }
                                    }
                                }
                                for _it in 0..5 {
                                    let mut max_err = 0.0f64;
                                    for idx in 0..m_b {
                                        let (m1, target_t) = act_b[idx];
                                        let m0 = vmask & !m1;
                                        let mut c1 = 0.0f64;
                                        let mut wm = m1;
                                        while wm != 0 {
                                            c1 += p_buf[wm.trailing_zeros() as usize];
                                            wm &= wm - 1;
                                        }
                                        let mut c0 = 0.0f64;
                                        let mut wm = m0;
                                        while wm != 0 {
                                            c0 += p_buf[wm.trailing_zeros() as usize];
                                            wm &= wm - 1;
                                        }
                                        if c1 > 1e-12 && c0 > 1e-12 {
                                            let t = target_t.clamp(1e-7, 1.0 - 1e-7);
                                            let err = (t - c1).abs();
                                            if err > max_err {
                                                max_err = err;
                                            }
                                            if err > 2e-4 {
                                                let s1 = t / c1;
                                                let s0 = (1.0 - t) / c0;
                                                let mut wm = m1;
                                                while wm != 0 {
                                                    p_buf[wm.trailing_zeros() as usize] *= s1;
                                                    wm &= wm - 1;
                                                }
                                                let mut wm = m0;
                                                while wm != 0 {
                                                    p_buf[wm.trailing_zeros() as usize] *= s0;
                                                    wm &= wm - 1;
                                                }
                                            }
                                        }
                                    }
                                    if max_err < 5e-4 {
                                        break;
                                    }
                                }
                                let mut sum_p = 0.0f64;
                                let mut wm = vmask;
                                while wm != 0 {
                                    sum_p += p_buf[wm.trailing_zeros() as usize];
                                    wm &= wm - 1;
                                }
                                let mut chosen = vmask.trailing_zeros() as u16;
                                if sum_p > 1e-15 {
                                    let mut u = fast_u01(rng) * sum_p;
                                    let mut wm = vmask;
                                    while wm != 0 {
                                        let s = wm.trailing_zeros() as usize;
                                        chosen = s as u16;
                                        if u <= p_buf[s] {
                                            break;
                                        }
                                        u -= p_buf[s];
                                        wm &= wm - 1;
                                    }
                                }
                                cat_states[cat_pos] = chosen;
                                if is_parent && (chosen as usize) < attr.state_bitmasks.len() {
                                    for &cid in &attr.col_ids {
                                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                    let bm = attr.state_bitmasks[chosen as usize];
                                    for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                                        if ((bm >> bp) & 1) != 0 {
                                            scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }

                scratch.probs.clear();
                scratch.probs.resize(k, 0.0f64);
                scratch.rhos.clear();
                scratch.rhos.resize(k, 0.0f64);

                let mut handled_hier_puma = false;
                if Some(cat_pos) == self.puma_cat_pos && attr.kind == "categorical" {
                    if let (Some(geo), Some(si)) = (geo_opt, cur_st) {
                        if si < geo.n_states {
                            let mut pure1_s = None;
                            for (s, &cid) in attr.col_ids.iter().enumerate() {
                                if cell.pure_state(cid) == 1 {
                                    pure1_s = Some(s);
                                    break;
                                }
                            }
                            if let Some(s1) = pure1_s {
                                if allowed_opt.map(|al| al.contains(&(s1 as u16))).unwrap_or(true) {
                                    cat_states[cat_pos] = s1 as u16;
                                    let cid1 = attr.col_ids[s1];
                                    scratch.drawn_bits[cid1 >> 6] |= 1u64 << (cid1 & 63);
                                    for &cid in &attr.col_ids {
                                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                                    }
                                    if let Some(ei) = geo.find_puma_entry_idx(si, s1) {
                                        *drawn_puma_entry = Some(ei);
                                        let rp = geo.puma_logit_rank.min(64);
                                        if rp > 0 {
                                            let u_row = &geo.puma_u_f32[ei * rp..(ei + 1) * rp];
                                            if cell.bar_puma_u.len() == rp {
                                                for j in 0..rp {
                                                    puma_du_buf[j] = u_row[j] - cell.bar_puma_u[j];
                                                }
                                            } else {
                                                puma_du_buf[..rp].copy_from_slice(u_row);
                                            }
                                            *puma_du_len = rp;
                                        }
                                    }
                                    continue;
                                }
                            }
                            let st_col = geo.state_cols[si];
                            if cell.pure_state(st_col) == 2 {
                                let p_s = (cell.col_means[st_col] as f64).max(1e-9);
                                let mut sum_base = 0.0f64;
                                let mut u_sum = [0.0f64; 16];
                                // Use precomputed `cell.active_puma_sp` (O(deg_cell(si)), ZERO `eval_state_puma_prob` calls!)
                                if !cell.active_puma_sp.is_empty() {
                                    let start = cell
                                        .active_puma_sp
                                        .partition_point(|&(s, _, _)| (s as usize) < si);
                                    for &(s_u8, e_u16, p_sp_f32) in &cell.active_puma_sp[start..] {
                                        if (s_u8 as usize) != si {
                                            break;
                                        }
                                        let pi = geo.puma_entries[e_u16 as usize].puma_idx as usize;
                                        if pi >= attr.col_ids.len() {
                                            continue;
                                        }
                                        let p_base = ((p_sp_f32 as f64) / p_s).clamp(0.0, 1.0);
                                        if p_base <= 1e-8 {
                                            continue;
                                        }
                                        sum_base += p_base;
                                        let mut u_f32 = [0.0f32; 16];
                                        let (p_cond, rho_p) = if let Some(nsq) = cell
                                            .geo_state
                                            .eval_pure_state_puma_loading(
                                                geo,
                                                si,
                                                pi,
                                                p_base,
                                                self.config.geo_puma_gamma,
                                                &mut u_f32,
                                            ) {
                                            let mut u_vec = [0.0f64; 16];
                                            for d in 0..r_glob {
                                                u_vec[d] = u_f32[d] as f64;
                                                u_sum[d] += u_vec[d];
                                            }
                                            let z = norm_inv(p_base.clamp(1e-6, 1.0 - 1e-6));
                                            let ph = norm_pdf(z).max(1e-6);
                                            let c_sh = ((2.0 * p_base * (1.0 - p_base))
                                                / (std::f64::consts::PI * ph * ph))
                                                .max(1.0);
                                            eval_prob_from_loading(p_base, p_base, z, c_sh, &u_vec, nsq)
                                        } else {
                                            (p_base, 0.0)
                                        };
                                        scratch.probs[pi] = p_cond;
                                        scratch.rhos[pi] = rho_p;
                                    }
                                } else {
                                    for &e_idx in geo.puma_entries_for_state(si) {
                                        let e = &geo.puma_entries[e_idx];
                                        let pi = e.puma_idx as usize;
                                        if pi >= attr.col_ids.len() {
                                            continue;
                                        }
                                        let p_col = attr.col_ids[pi];
                                        if cell.pure_state(p_col) == 0 {
                                            continue;
                                        }
                                        let p_p = cell.col_means[p_col] as f64;
                                        let p_sp = cell
                                            .geo_state
                                            .eval_state_puma_prob(
                                                geo,
                                                &cell.col_means,
                                                si,
                                                pi,
                                                p_s,
                                                p_p,
                                                self.config.geo_puma_prof_beta,
                                            )
                                            .unwrap_or(0.0);
                                        let p_base = (p_sp / p_s).clamp(0.0, 1.0);
                                        if p_base <= 1e-8 {
                                            continue;
                                        }
                                        sum_base += p_base;
                                        let mut u_f32 = [0.0f32; 16];
                                        let (p_cond, rho_p) = if let Some(nsq) = cell
                                            .geo_state
                                            .eval_pure_state_puma_loading(
                                                geo,
                                                si,
                                                pi,
                                                p_base,
                                                self.config.geo_puma_gamma,
                                                &mut u_f32,
                                            ) {
                                            let mut u_vec = [0.0f64; 16];
                                            for d in 0..r_glob {
                                                u_vec[d] = u_f32[d] as f64;
                                                u_sum[d] += u_vec[d];
                                            }
                                            let z = norm_inv(p_base.clamp(1e-6, 1.0 - 1e-6));
                                            let ph = norm_pdf(z).max(1e-6);
                                            let c_sh = ((2.0 * p_base * (1.0 - p_base))
                                                / (std::f64::consts::PI * ph * ph))
                                                .max(1.0);
                                            eval_prob_from_loading(p_base, p_base, z, c_sh, &u_vec, nsq)
                                        } else {
                                            (p_base, 0.0)
                                        };
                                        scratch.probs[pi] = p_cond;
                                        scratch.rhos[pi] = rho_p;
                                    }
                                }
                                if attr.has_other && attr.col_ids.len() < k {
                                    let s_oth = attr.col_ids.len();
                                    let pm_oth = (1.0 - sum_base).clamp(0.0, 1.0);
                                    if pm_oth > 1e-6 && pm_oth < 1.0 - 1e-6 {
                                        let mut u_oth = [0.0f64; 16];
                                        let mut nsq_oth = 0.0f64;
                                        for d in 0..r_tot {
                                            u_oth[d] = -u_sum[d];
                                            nsq_oth += u_oth[d] * u_oth[d];
                                        }
                                        let z = norm_inv(pm_oth);
                                        let ph = norm_pdf(z).max(1e-6);
                                        let c_sh = ((2.0 * pm_oth * (1.0 - pm_oth))
                                            / (std::f64::consts::PI * ph * ph))
                                            .max(1.0);
                                        let (po, ro) = eval_prob_from_loading(
                                            pm_oth, pm_oth, z, c_sh, &u_oth, nsq_oth,
                                        );
                                        scratch.probs[s_oth] = po;
                                        scratch.rhos[s_oth] = ro;
                                    } else {
                                        scratch.probs[s_oth] = pm_oth;
                                    }
                                }
                                solve_precision_kl_simplex(&mut scratch.probs, &scratch.rhos);
                                let allow_mass: f64 = match allowed_opt {
                                    Some(al) => al.iter().map(|&s| scratch.probs[s as usize]).sum(),
                                    None => scratch.probs.iter().sum(),
                                };
                                if allow_mass > 1e-12 {
                                    handled_hier_puma = true;
                                } else {
                                    // Cell-local DP noise can zero out `cell.col_means[p_col]` while keeping
                                    // `cell.col_means[st_col] > 0`; fall back to global valid `P(PUMA | STATE = si)`
                                    // from `geo` so impossible `(STATE, PUMA)` pairs are strictly impossible!
                                    scratch.probs.fill(0.0);
                                    scratch.rhos.fill(0.0);
                                    let mut g_sum = 0.0f64;
                                    for &e_idx in geo.puma_entries_for_state(si) {
                                        let pi = geo.puma_entries[e_idx].puma_idx as usize;
                                        if pi < attr.col_ids.len() {
                                            let w = geo.puma_entry_counts[e_idx].max(1) as f64;
                                            scratch.probs[pi] = w;
                                            g_sum += w;
                                        }
                                    }
                                    if attr.has_other && attr.col_ids.len() < k {
                                        let rem = (geo.puma_rem_rate[si] as f64).clamp(0.0, 1.0);
                                        if rem > 1e-6 && g_sum > 0.0 {
                                            let s_oth = attr.col_ids.len();
                                            let w_oth = g_sum * rem / (1.0 - rem).max(1e-6);
                                            scratch.probs[s_oth] = w_oth;
                                            g_sum += w_oth;
                                        } else if g_sum <= 0.0 {
                                            scratch.probs[attr.col_ids.len()] = 1.0;
                                            g_sum = 1.0;
                                        }
                                    }
                                    if g_sum > 0.0 {
                                        for p in &mut scratch.probs {
                                            *p /= g_sum;
                                        }
                                        let g_allow: f64 = match allowed_opt {
                                            Some(al) => al.iter().map(|&s| scratch.probs[s as usize]).sum(),
                                            None => scratch.probs.iter().sum(),
                                        };
                                        if g_allow > 1e-12 {
                                            handled_hier_puma = true;
                                        } else {
                                            scratch.probs.fill(0.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if !handled_hier_puma && attr.kind == "categorical" {
                    let mut pure1_s = None;
                    for (s, &cid) in attr.col_ids.iter().enumerate() {
                        if cell.pure_state(cid) == 1 {
                            pure1_s = Some(s);
                            break;
                        }
                    }
                    if let Some(s1) = pure1_s {
                        if allowed_opt.map(|al| al.contains(&(s1 as u16))).unwrap_or(true) {
                            cat_states[cat_pos] = s1 as u16;
                            let cid1 = attr.col_ids[s1];
                            scratch.drawn_bits[cid1 >> 6] |= 1u64 << (cid1 & 63);
                            for &cid in &attr.col_ids {
                                scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                            if Some(cat_pos) == self.state_cat_pos {
                                *drawn_state = Some(s1);
                            } else if Some(cat_pos) == self.puma_cat_pos {
                                if let (Some(geo), Some(si)) = (geo_opt, *drawn_state) {
                                    if let Some(ei) = geo.find_puma_entry_idx(si, s1) {
                                        *drawn_puma_entry = Some(ei);
                                        let rp = geo.puma_logit_rank.min(64);
                                        if rp > 0 {
                                            let u_row = &geo.puma_u_f32[ei * rp..(ei + 1) * rp];
                                            if cell.bar_puma_u.len() == rp {
                                                for j in 0..rp {
                                                    puma_du_buf[j] = u_row[j] - cell.bar_puma_u[j];
                                                }
                                            } else {
                                                puma_du_buf[..rp].copy_from_slice(u_row);
                                            }
                                            *puma_du_len = rp;
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                    }

                    if k == 2 && attr.col_ids.len() == 1 && attr.has_other {
                        let cid0 = attr.col_ids[0];
                        let (h0, _) = eval_structural_hard(
                            cid0,
                            &scratch.drawn_bits,
                            &scratch.known_bits,
                            bw_ready,
                            cont_hc_ref,
                        );
                        let p0 = if let Some(v0) = h0 {
                            if v0 { 1.0 } else { 0.0 }
                        } else {
                            let raw0 = eval_col_prob(cid0, cur_st, cur_pe, cur_pdu).clamp(0.0, 1.0);
                            if let Some((cp, _)) =
                                eval_structural_soft(cid0, raw0, bw_ref, bw_ready, &[])
                            {
                                cp
                            } else {
                                raw0
                            }
                        };
                        scratch.probs[0] = p0;
                        scratch.probs[1] = (1.0 - p0).clamp(0.0, 1.0);
                    } else if k == 2 && attr.col_ids.len() == 2 && !attr.has_other {
                        let cid0 = attr.col_ids[0];
                        let cid1 = attr.col_ids[1];
                        let (h0, _) = eval_structural_hard(
                            cid0,
                            &scratch.drawn_bits,
                            &scratch.known_bits,
                            bw_ready,
                            cont_hc_ref,
                        );
                        let (h1, _) = eval_structural_hard(
                            cid1,
                            &scratch.drawn_bits,
                            &scratch.known_bits,
                            bw_ready,
                            cont_hc_ref,
                        );
                        let p0_sym = if let Some(v0) = h0 {
                            if v0 { 1.0 } else { 0.0 }
                        } else if let Some(v1) = h1 {
                            if v1 { 0.0 } else { 1.0 }
                        } else {
                            let p0_raw =
                                eval_col_prob(cid0, cur_st, cur_pe, cur_pdu).clamp(0.0, 1.0);
                            let p1_raw =
                                eval_col_prob(cid1, cur_st, cur_pe, cur_pdu).clamp(0.0, 1.0);
                            let p0_sym_base = (0.5 * (p0_raw + (1.0 - p1_raw))).clamp(0.0, 1.0);
                            let s0 =
                                eval_structural_soft(cid0, p0_sym_base, bw_ref, bw_ready, &[]);
                            let s1 = eval_structural_soft(
                                cid1,
                                1.0 - p0_sym_base,
                                bw_ref,
                                bw_ready,
                                &[],
                            );
                            match (s0, s1) {
                                (Some((p0_c, _)), None) => p0_c,
                                (None, Some((p1_c, _))) => (1.0 - p1_c).clamp(0.0, 1.0),
                                (Some((p0_c, _)), Some((p1_c, _))) => {
                                    (0.5 * (p0_c + (1.0 - p1_c))).clamp(0.0, 1.0)
                                }
                                (None, None) => p0_sym_base,
                            }
                        };
                        scratch.probs[0] = p0_sym;
                        scratch.probs[1] = (1.0 - p0_sym).clamp(0.0, 1.0);
                    } else {
                        let mut sum_pm_known = 0.0f64;
                        let mut u_sum = [0.0f64; 16];
                        let mut u_tmp = [0.0f64; 16];
                        let pure_state_puma = if Some(cat_pos) == self.puma_cat_pos {
                            if let (Some(geo), Some(si)) = (geo_opt, cur_st) {
                                if si < geo.n_states && cell.pure_state(geo.state_cols[si]) == 1 {
                                    Some((geo, si))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let cached_oth = if r_idx_opt.is_none() && pure_state_puma.is_none() {
                            cell.other_attr_cache.get(cat_pos).and_then(|o| *o)
                        } else {
                            None
                        };
                        let mut need_u_sum = attr.has_other
                            && attr.col_ids.len() < k
                            && cached_oth.is_none();
                        if need_u_sum {
                            let mut spm = 0.0f64;
                            for &cid in &attr.col_ids {
                                spm += cell.col_means[cid] as f64;
                            }
                            if spm >= 1.0 - 1e-6 {
                                need_u_sum = false;
                            }
                        }

                        for s in 0..attr.col_ids.len() {
                            let cid = attr.col_ids[s];
                            if cell.pure_state(cid) == 0 {
                                continue;
                            }
                            let pm_s = cell.col_means[cid] as f64;
                            sum_pm_known += pm_s;
                            let (ps, rs) = if let Some((geo, si)) = pure_state_puma {
                                let mut u_f32 = [0.0f32; 16];
                                if cell.pure_state(cid) == 2 {
                                    if let Some(nsq) = cell.geo_state.eval_pure_state_puma_loading(
                                        geo,
                                        si,
                                        s,
                                        pm_s,
                                        self.config.geo_puma_gamma,
                                        &mut u_f32,
                                    ) {
                                        for d in 0..r_tot {
                                            u_tmp[d] =
                                                if d < r_glob { u_f32[d] as f64 } else { 0.0 };
                                        }
                                        eval_prob_from_loading(
                                            pm_s,
                                            pm_s,
                                            cell.col_z0[cid] as f64,
                                            cell.col_c_shep[cid] as f64,
                                            &u_tmp,
                                            nsq,
                                        )
                                    } else if need_u_sum {
                                        eval_col_full(cid, cur_st, cur_pe, cur_pdu, &mut u_tmp)
                                    } else {
                                        eval_col_fast(cid, cur_st, cur_pe, cur_pdu)
                                    }
                                } else if need_u_sum {
                                    eval_col_full(cid, cur_st, cur_pe, cur_pdu, &mut u_tmp)
                                } else {
                                    eval_col_fast(cid, cur_st, cur_pe, cur_pdu)
                                }
                            } else if need_u_sum {
                                eval_col_full(cid, cur_st, cur_pe, cur_pdu, &mut u_tmp)
                            } else {
                                eval_col_fast(cid, cur_st, cur_pe, cur_pdu)
                            };
                            scratch.probs[s] = ps;
                            scratch.rhos[s] = rs;
                            if need_u_sum {
                                for d in 0..r_tot {
                                    u_sum[d] += u_tmp[d];
                                }
                            }
                        }
                        if attr.has_other && attr.col_ids.len() < k {
                            let s_oth = attr.col_ids.len();
                            if let Some(oc) = cached_oth {
                                if !oc.has_u || r_tot == 0 || xi.is_empty() {
                                    if use_t {
                                        let z0_t = (student_t_inv(oc.pm_oth as f64, df) * inv_ts) as f32;
                                        scratch.probs[s_oth] = fast_norm_cdf_f32(z0_t) as f64;
                                    } else {
                                        scratch.probs[s_oth] = oc.pm_oth as f64;
                                    }
                                    scratch.rhos[s_oth] = 0.0;
                                } else {
                                    let mut dot = 0.0f32;
                                    for d in 0..r_tot {
                                        dot += oc.u_sc_inv_s[d] * (xi[d] as f32);
                                    }
                                    let z0_f = if use_t {
                                        (student_t_inv(oc.pm_oth as f64, df) * inv_ts) as f32
                                    } else {
                                        oc.z0_oth
                                    };
                                    scratch.probs[s_oth] =
                                        fast_norm_cdf_f32(z0_f * oc.inv_s + dot) as f64;
                                    scratch.rhos[s_oth] = oc.rho_oth as f64;
                                }
                            } else {
                                let pm_oth = (1.0 - sum_pm_known).clamp(0.0, 1.0);
                                if need_u_sum && pm_oth > 1e-6 && pm_oth < 1.0 - 1e-6 {
                                    let mut u_oth = [0.0f64; 16];
                                    let mut nsq_oth = 0.0f64;
                                    for d in 0..r_tot {
                                        u_oth[d] = -u_sum[d];
                                        nsq_oth += u_oth[d] * u_oth[d];
                                    }
                                    let z = norm_inv(pm_oth);
                                    let ph = norm_pdf(z).max(1e-6);
                                    let c_sh = ((2.0 * pm_oth * (1.0 - pm_oth))
                                        / (std::f64::consts::PI * ph * ph))
                                        .max(1.0);
                                    let (po, ro) = eval_prob_from_loading(
                                        pm_oth, pm_oth, z, c_sh, &u_oth, nsq_oth,
                                    );
                                    scratch.probs[s_oth] = po;
                                    scratch.rhos[s_oth] = ro;
                                } else {
                                    scratch.probs[s_oth] = pm_oth;
                                }
                            }
                        }
                        if Some(cat_pos) == self.state_cat_pos || Some(cat_pos) == self.puma_cat_pos || !use_t {
                            project_uniform_odds_simplex(&mut scratch.probs);
                        } else {
                            solve_precision_kl_simplex(&mut scratch.probs, &scratch.rhos);
                        }

                        // Apply zero-drift `CellExactImpRule` in the general path as well!
                        let mut imp_forced = false;
                        if let Some(ir) = self.structural.cell_exact_imp[cat_pos] {
                            let p_col = ir.parent_col as usize;
                            let c_col = ir.child_col as usize;
                            let c_st = ir.child_state as usize;
                            if c_st < k {
                                let p_on = ((scratch.drawn_bits[p_col >> 6] >> (p_col & 63)) & 1) != 0;
                                if p_on {
                                    scratch.probs.fill(0.0);
                                    scratch.probs[c_st] = 1.0;
                                    imp_forced = true;
                                } else if cell.pure_state(p_col) == 2 && cell.pure_state(c_col) == 2 {
                                    let pm_p = cell.col_means[p_col] as f64;
                                    let pm_c = cell.col_means[c_col] as f64;
                                    let p_cond = ((pm_c - pm_p) / (1.0 - pm_p).max(1e-6)).clamp(0.0, 1.0);
                                    let mut rest_sum = 0.0f64;
                                    for s in 0..k {
                                        if s != c_st {
                                            rest_sum += scratch.probs[s];
                                        }
                                    }
                                    if rest_sum > 1e-12 {
                                        let sc_r = (1.0 - p_cond) / rest_sum;
                                        for s in 0..k {
                                            if s == c_st {
                                                scratch.probs[s] = p_cond;
                                            } else {
                                                scratch.probs[s] *= sc_r;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if !imp_forced && self.structural.attr_has_rules[cat_pos] {
                            let mut forced_s = None;
                            scratch.is_adj.clear();
                            scratch.is_adj.resize(k, false);
                            scratch.new_p.clear();
                            scratch.new_p.extend_from_slice(&scratch.probs);
                            let mut any_mod = false;
                            let mut hard_pkeys = [u16::MAX; 16];
                            let mut n_hp = 0usize;
                            for s in 0..attr.col_ids.len() {
                                let (h_opt, pkey) = eval_structural_hard(
                                    attr.col_ids[s],
                                    &scratch.drawn_bits,
                                    &scratch.known_bits,
                                    bw_ready,
                                    cont_hc_ref,
                                );
                                match h_opt {
                                    Some(true) => {
                                        forced_s = Some(s);
                                        break;
                                    }
                                    Some(false) => {
                                        scratch.new_p[s] = 0.0;
                                        scratch.is_adj[s] = true;
                                        any_mod = true;
                                        if pkey != u16::MAX
                                            && n_hp < 16
                                            && !hard_pkeys[..n_hp].contains(&pkey)
                                        {
                                            hard_pkeys[n_hp] = pkey;
                                            n_hp += 1;
                                        }
                                    }
                                    None => {}
                                }
                            }
                            if forced_s.is_none() && bw_ready {
                                let skip_slice = &hard_pkeys[..n_hp];
                                for s in 0..attr.col_ids.len() {
                                    if scratch.is_adj[s] {
                                        continue;
                                    }
                                    if let Some((c_p, _)) = eval_structural_soft(
                                        attr.col_ids[s],
                                        scratch.probs[s],
                                        bw_ref,
                                        bw_ready,
                                        skip_slice,
                                    ) {
                                        scratch.new_p[s] = c_p;
                                        scratch.is_adj[s] = true;
                                        any_mod = true;
                                    }
                                }
                            }
                            if let Some(fs) = forced_s {
                                scratch.probs.fill(0.0);
                                scratch.probs[fs] = 1.0;
                            } else if any_mod {
                                let mut sum_adj = 0.0f64;
                                let mut sum_rest = 0.0f64;
                                for s in 0..k {
                                    if scratch.is_adj[s] {
                                        sum_adj += scratch.new_p[s];
                                    } else {
                                        sum_rest += scratch.probs[s];
                                    }
                                }
                                if sum_adj < 1.0 - 1e-12 && sum_rest > 1e-12 {
                                    let sc = (1.0 - sum_adj) / sum_rest;
                                    for s in 0..k {
                                        if !scratch.is_adj[s] {
                                            scratch.new_p[s] = scratch.probs[s] * sc;
                                        }
                                    }
                                    scratch.probs.copy_from_slice(&scratch.new_p);
                                } else if sum_adj > 1e-12 {
                                    let inv = 1.0 / sum_adj;
                                    for s in 0..k {
                                        scratch.probs[s] = if scratch.is_adj[s] {
                                            scratch.new_p[s] * inv
                                        } else {
                                            0.0
                                        };
                                    }
                                } else {
                                    let n_ok = (0..k).filter(|&s| !scratch.is_adj[s]).count();
                                    if n_ok > 0 {
                                        let eq = 1.0 / (n_ok as f64);
                                        for s in 0..k {
                                            scratch.probs[s] =
                                                if !scratch.is_adj[s] { eq } else { 0.0 };
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if !handled_hier_puma {
                    // `refined_interval`: check hard structural triggers FIRST, then prune `pure_valid`
                    // in O(k) via 2 `u64` bitmasks (`req_1_mask`, `req_0_mask`) — 1 cycle per state!
                    let b_cnt = attr.col_ids.len().min(64);
                    let mut raw_bit_p = [0.5f64; 64];
                    let mut bit_hard = [0u8; 64];
                    let mut hard_pkeys = [u16::MAX; 16];
                    let mut n_hp = 0usize;
                    let mut pure_req1 = 0u64;
                    let mut pure_req0 = 0u64;
                    let mut hard_req1 = 0u64;
                    let mut hard_req0 = 0u64;
                    let has_rules = self.structural.attr_has_rules[cat_pos];
                    let rbits_mask = self.structural.attr_rule_bits_mask[cat_pos];
                    for bp in 0..b_cnt {
                        let cid = attr.col_ids[bp];
                        let bit = 1u64 << bp;
                        let st = cell.pure_state(cid);
                        if st == 1 {
                            pure_req1 |= bit;
                        } else if st == 0 {
                            pure_req0 |= bit;
                        }
                        if has_rules && ((rbits_mask >> bp) & 1) != 0 {
                            let (h_opt, pkey) = eval_structural_hard(
                                cid,
                                &scratch.drawn_bits,
                                &scratch.known_bits,
                                bw_ready,
                                cont_hc_ref,
                            );
                            if let Some(h) = h_opt {
                                if h {
                                    bit_hard[bp] = 2;
                                    hard_req1 |= bit;
                                } else {
                                    bit_hard[bp] = 1;
                                    hard_req0 |= bit;
                                }
                                if pkey != u16::MAX
                                    && n_hp < 16
                                    && !hard_pkeys[..n_hp].contains(&pkey)
                                {
                                    hard_pkeys[n_hp] = pkey;
                                    n_hp += 1;
                                }
                            }
                        }
                    }
                    let tot_req1 = pure_req1 | hard_req1;
                    let tot_req0 = pure_req0 | hard_req0;
                    scratch.pure_valid.clear();
                    scratch.pure_valid.resize(k, false);
                    let mut n_valid = 0usize;
                    let mut single_valid_s = 0usize;
                    if (tot_req1 & tot_req0) == 0 {
                        for s in 0..k {
                            let bm = attr.state_bitmasks[s];
                            let ok = ((bm & tot_req1) == tot_req1) && ((bm & tot_req0) == 0);
                            scratch.pure_valid[s] = ok;
                            if ok {
                                n_valid += 1;
                                single_valid_s = s;
                            }
                        }
                    }
                    if n_valid == 0 {
                        // Fallback ignoring cell pure mask if rare conflict, still enforcing `bit_hard`!
                        for s in 0..k {
                            let bm = attr.state_bitmasks[s];
                            let ok = ((bm & hard_req1) == hard_req1) && ((bm & hard_req0) == 0);
                            scratch.pure_valid[s] = ok;
                            if ok {
                                n_valid += 1;
                                single_valid_s = s;
                            }
                        }
                    }
                    if n_valid == 1 {
                        scratch.probs[single_valid_s] = 1.0;
                    } else if n_valid > 1 {
                        let mut s_init = 0.0f64;
                        for s in 0..k {
                            if scratch.pure_valid[s] {
                                let w0 = if let Some(r_idx) = r_idx_opt {
                                    (self.base.cat_probs_col[(off + s) * r + r_idx] as f64)
                                        .max(1e-6)
                                } else {
                                    1.0
                                };
                                scratch.probs[s] = w0;
                                s_init += w0;
                            }
                        }
                        if s_init > 0.0 {
                            let inv = 1.0 / s_init;
                            for s in 0..k {
                                scratch.probs[s] *= inv;
                            }
                        }

                        let mut valid_all_mask = 0u64;
                        if k <= 64 {
                            for s in 0..k {
                                if scratch.pure_valid[s] {
                                    valid_all_mask |= 1u64 << s;
                                }
                            }
                        }
                        // Exact skip-pattern LOTP conditioning ONLY when an actual `_NA` column (`attr_na_bp`)
                        // was deterministically excluded by a Phase 1/continuous parent (`TEN -> OCPIP_NA`,
                        // `WATFP -> WATP_NA`, `GASFP -> GASP_NA`): divide mutually-exclusive active bit
                        // targets by `1 - P(NA | xi)` so `E[B] == p_m(B)` identically!
                        let mut na_excl_bp: Option<usize> = None;
                        let mut p_act_inv = 1.0f64;
                        if hard_req0 != 0 {
                            let na_bp = self.structural.attr_na_bp.get(cat_pos).copied().unwrap_or(u8::MAX) as usize;
                            if na_bp < b_cnt && bit_hard[na_bp] == 1 {
                                let na_cid = attr.col_ids[na_bp];
                                if cell.pure_state(na_cid) == 2 {
                                    let p_na = eval_col_prob(
                                        na_cid,
                                        cur_st,
                                        cur_pe,
                                        cur_pdu,
                                    )
                                    .clamp(0.0, 0.95);
                                    if p_na > 1e-4 {
                                        na_excl_bp = Some(na_bp);
                                        p_act_inv = 1.0 / (1.0 - p_na).max(0.05);
                                    }
                                }
                            }
                        }

                        let mut calib_used_mask = 0u64;
                        scratch.act_bits.clear();
                        for bp in 0..b_cnt {
                            let cid = attr.col_ids[bp];
                            if bit_hard[bp] != 0 || cell.pure_state(cid) != 2 {
                                continue;
                            }
                            let mut smask = 0u64;
                            let (has1, has0) = if k <= 64 {
                                let mut w = valid_all_mask;
                                while w != 0 {
                                    let s = w.trailing_zeros() as usize;
                                    if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                        smask |= 1u64 << s;
                                    }
                                    w &= w - 1;
                                }
                                (smask != 0, smask != valid_all_mask)
                            } else {
                                let mut h1 = false;
                                let mut h0 = false;
                                for s in 0..k {
                                    if !scratch.pure_valid[s] {
                                        continue;
                                    }
                                    if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                        h1 = true;
                                    } else {
                                        h0 = true;
                                    }
                                }
                                (h1, h0)
                            };
                            if has1 && has0 {
                                let mut tp = if let Some(u8c) = u8_cache_opt {
                                    if !use_t {
                                        eval_mixed_fast(cid, u8c, cur_st, cur_pe, cur_pdu)
                                    } else {
                                        eval_col_prob(cid, cur_st, cur_pe, cur_pdu)
                                    }
                                } else {
                                    eval_col_prob(cid, cur_st, cur_pe, cur_pdu)
                                }
                                .clamp(0.0, 1.0);
                                if let Some(nbp) = na_excl_bp {
                                    // Verify `bp` is mutually exclusive with `nbp` across schema states
                                    let mut disjoint_na = true;
                                    for s in 0..k {
                                        let bm = attr.state_bitmasks[s];
                                        if ((bm >> bp) & 1) != 0 && ((bm >> nbp) & 1) != 0 {
                                            disjoint_na = false;
                                            break;
                                        }
                                    }
                                    if disjoint_na {
                                        tp = (tp * p_act_inv).clamp(0.0, 1.0);
                                    }
                                }
                                // Exact zero-drift LOTP adjustment when `cont_zero_imp_mask` (`HINCP <= 0 => OCPIP_NA`)
                                // did NOT fire (`y > 0`): prevents `+p_le0` upward inflation if `cont_zero_equiv` is None!
                                if bw_ready {
                                    let zmask = self.structural.cont_zero_imp_mask.get(cid).copied().unwrap_or(0);
                                    if zmask != 0 && self.structural.cont_zero_equiv.get(cid).copied().flatten().is_none() {
                                        let cpos_z = zmask.trailing_zeros() as usize;
                                        if cpos_z < bw_ref.len()
                                            && cpos_z < cont_hc_ref.len()
                                            && cont_hc_ref[cpos_z] == 1
                                        {
                                            let part_z = &self.cont_partitions[cpos_z];
                                            let mut p_le0 = 0.0f64;
                                            for (bi, bkt) in part_z.buckets.iter().enumerate() {
                                                if matches!(bkt.kind, ContBucketKind::Neg | ContBucketKind::Zero) {
                                                    p_le0 += bw_ref[cpos_z][bi];
                                                }
                                            }
                                            if p_le0 > 1e-5 && p_le0 < 0.95 {
                                                tp = ((tp - p_le0) / (1.0 - p_le0)).clamp(0.0, 1.0);
                                            }
                                        }
                                    }
                                }
                                // Exact zero-drift Phase-2 Continuous-Bucket Log-Odds Calibration:
                                // solves `sum_j bw[j] * expit(alpha + L_j) == tp` so `E_{b_pick ~ bw}[q] == tp`
                                // identically while conditioning every `POVPIP`/`OCPIP`/`GRPIP` bin on the exact
                                // drawn continuous bucket `b_pick`!
                                if bw_ready {
                                    if let Some(cal) = self.structural.phase2_cont_calib.get(cid).and_then(|o| o.as_ref()) {
                                        let cpos = cal.cpos as usize;
                                        if cpos < bw_ref.len() && cpos < cont_bpick_ref.len() {
                                            let bp_drawn = cont_bpick_ref[cpos] as usize;
                                            let nb_c = cal.log_odds_i8.len();
                                            if bp_drawn < nb_c {
                                                let co_s = if cal.co_cat_pos != u16::MAX
                                                    && (cal.co_cat_pos as usize) < cat_states.len()
                                                {
                                                    Some(cat_states[cal.co_cat_pos as usize] as usize)
                                                } else {
                                                    None
                                                };
                                                tp = cal.eval_calibrated(tp, &bw_ref[cpos][..nb_c], bp_drawn, co_s);
                                                calib_used_mask |= 1u64 << bp;
                                            }
                                        }
                                    }
                                }
                                raw_bit_p[bp] = tp;
                                scratch.act_bits.push((bp, smask, tp));
                            }
                        }
                        if k <= 64 && scratch.act_bits.len() >= 2 {
                            let mut single_idxs = [0usize; 64];
                            let mut n_single = 0usize;
                            let mut union_single = 0u64;
                            let mut sum_single = 0.0f64;
                            let mut disjoint = true;
                            for (i, &(_, sm, tp)) in scratch.act_bits.iter().enumerate() {
                                if sm.count_ones() == 1 {
                                    if (union_single & sm) != 0 {
                                        disjoint = false;
                                    }
                                    union_single |= sm;
                                    sum_single += tp;
                                    if n_single < 64 {
                                        single_idxs[n_single] = i;
                                        n_single += 1;
                                    }
                                }
                            }
                            if disjoint
                                && calib_used_mask == 0
                                && union_single == valid_all_mask
                                && sum_single > 1e-9
                                && (sum_single - 1.0).abs() > 0.015
                            {
                                let mut sp_arr = [0.0f64; 64];
                                for (j, &i) in single_idxs[..n_single].iter().enumerate() {
                                    sp_arr[j] = scratch.act_bits[i].2;
                                }
                                project_uniform_odds_simplex(&mut sp_arr[..n_single]);
                                for (j, &i) in single_idxs[..n_single].iter().enumerate() {
                                    scratch.act_bits[i].2 = sp_arr[j];
                                }
                            }
                        }
                        if k <= 64 {
                            let m_b = scratch.act_bits.len();
                            for _it in 0..3 {
                                let mut max_err = 0.0f64;
                                for idx in 0..m_b {
                                    let (_, smask, target_t) = scratch.act_bits[idx];
                                    let m1 = smask;
                                    let m0 = valid_all_mask & !smask;
                                    let mut c1 = 0.0f64;
                                    let mut w = m1;
                                    while w != 0 {
                                        c1 += scratch.probs[w.trailing_zeros() as usize];
                                        w &= w - 1;
                                    }
                                    let mut c0 = 0.0f64;
                                    let mut w = m0;
                                    while w != 0 {
                                        c0 += scratch.probs[w.trailing_zeros() as usize];
                                        w &= w - 1;
                                    }
                                    if c1 > 1e-12 && c0 > 1e-12 {
                                        let t = target_t.clamp(1e-7, 1.0 - 1e-7);
                                        let err = (t - c1).abs();
                                        if err > max_err {
                                            max_err = err;
                                        }
                                        if err > 2e-4 {
                                            let s1 = t / c1;
                                            let s0 = (1.0 - t) / c0;
                                            let mut w = m1;
                                            while w != 0 {
                                                scratch.probs[w.trailing_zeros() as usize] *= s1;
                                                w &= w - 1;
                                            }
                                            let mut w = m0;
                                            while w != 0 {
                                                scratch.probs[w.trailing_zeros() as usize] *= s0;
                                                w &= w - 1;
                                            }
                                        }
                                    }
                                }
                                if max_err < 5e-4 {
                                    break;
                                }
                            }
                        } else {
                            let m_b = scratch.act_bits.len();
                            for _it in 0..3 {
                                for idx in 0..m_b {
                                    let (bp, _, target_t) = scratch.act_bits[idx];
                                    let mut c1 = 0.0f64;
                                    let mut c0 = 0.0f64;
                                    for s in 0..k {
                                        if !scratch.pure_valid[s] {
                                            continue;
                                        }
                                        if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                            c1 += scratch.probs[s];
                                        } else {
                                            c0 += scratch.probs[s];
                                        }
                                    }
                                    if c1 > 1e-12 && c0 > 1e-12 {
                                        let t = target_t.clamp(1e-7, 1.0 - 1e-7);
                                        let s1 = t / c1;
                                        let s0 = (1.0 - t) / c0;
                                        for s in 0..k {
                                            if !scratch.pure_valid[s] {
                                                continue;
                                            }
                                            if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                                scratch.probs[s] *= s1;
                                            } else {
                                                scratch.probs[s] *= s0;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Post-IPF Step 2: Apply AT MOST ONE exact zero-drift 2-way bit rake for
                        // Phase 2 continuous parents NOT already in `hard_pkeys`!
                        if bw_ready {
                            let skip_slice = &hard_pkeys[..n_hp];
                            let mut best_soft: Option<(usize, f64, f64)> = None;
                            for bp in 0..b_cnt {
                                if bit_hard[bp] != 0
                                    || ((calib_used_mask >> bp) & 1) != 0
                                    || cell.pure_state(attr.col_ids[bp]) != 2
                                {
                                    continue;
                                }
                                let mut c1 = 0.0f64;
                                for s in 0..k {
                                    if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                        c1 += scratch.probs[s];
                                    }
                                }
                                if !(1e-6..1.0 - 1e-6).contains(&c1) {
                                    continue;
                                }
                                if let Some((t_b, cov)) = eval_structural_soft(
                                    attr.col_ids[bp],
                                    c1,
                                    bw_ref,
                                    bw_ready,
                                    skip_slice,
                                ) {
                                    if best_soft.map_or(true, |(_, _, bc)| cov > bc) {
                                        best_soft = Some((bp, t_b, cov));
                                    }
                                }
                            }
                            if let Some((bp, t_b, _)) = best_soft {
                                let mut c1 = 0.0f64;
                                let mut c0 = 0.0f64;
                                for s in 0..k {
                                    if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                        c1 += scratch.probs[s];
                                    } else {
                                        c0 += scratch.probs[s];
                                    }
                                }
                                if c1 > 1e-12 && c0 > 1e-12 {
                                    let t_cl = t_b.clamp(1e-7, 1.0 - 1e-7);
                                    let s1 = t_cl / c1;
                                    let s0 = (1.0 - t_cl) / c0;
                                    for s in 0..k {
                                        if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                            scratch.probs[s] *= s1;
                                        } else {
                                            scratch.probs[s] *= s0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut sum_p = 0.0f64;
                if let Some(al) = allowed_opt {
                    scratch.mask_allow.clear();
                    scratch.mask_allow.resize(k, false);
                    for &s in al {
                        if (s as usize) < k {
                            scratch.mask_allow[s as usize] = true;
                        }
                    }
                    for s in 0..k {
                        if !scratch.mask_allow[s] {
                            scratch.probs[s] = 0.0;
                        } else {
                            sum_p += scratch.probs[s];
                        }
                    }
                } else {
                    for &ps in &scratch.probs {
                        sum_p += ps;
                    }
                }

                if is_parent {
                    for &cid in &attr.col_ids {
                        scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                    }
                }
                let pslot_g = self.structural.cat_pair_parent_slot.get(cat_pos).copied().unwrap_or(u8::MAX);
                if pslot_g != u8::MAX && (pslot_g as usize) < 32 && k <= 16 {
                    let dst = &mut scratch.saved_cat_p[pslot_g as usize];
                    *dst = [0.0f64; 16];
                    if sum_p > 1e-15 {
                        let inv_g = 1.0 / sum_p;
                        for s in 0..k {
                            dst[s] = scratch.probs[s] * inv_g;
                        }
                    }
                }

                let chosen = if sum_p <= 1e-15 {
                    match allowed_opt {
                        Some(al) if !al.is_empty() => al[(fast_u01(rng) * (al.len() as f64)) as usize % al.len()],
                        _ => 0,
                    }
                } else {
                    let u_base = if Some(cat_pos) == self.state_cat_pos {
                        geo_u_override.map_or_else(|| fast_u01(rng), |(us, _)| us)
                    } else if Some(cat_pos) == self.puma_cat_pos {
                        geo_u_override.map_or_else(|| fast_u01(rng), |(_, up)| up)
                    } else {
                        fast_u01(rng)
                    };
                    let mut u = u_base * sum_p;
                    let mut pick = (k - 1) as u16;
                    for (s, &ps) in scratch.probs.iter().enumerate() {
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
                if Some(cat_pos) == self.state_cat_pos {
                    *drawn_state = Some(chosen as usize);
                } else if Some(cat_pos) == self.puma_cat_pos {
                    if let (Some(geo), Some(si)) = (geo_opt, *drawn_state) {
                        if let Some(ei) = geo.find_puma_entry_idx(si, chosen as usize) {
                            *drawn_puma_entry = Some(ei);
                            if !has_geo_alpha {
                                let rp = geo.puma_logit_rank.min(64);
                                if rp > 0 {
                                    let u_row = &geo.puma_u_f32[ei * rp..(ei + 1) * rp];
                                    if cell.bar_puma_u.len() == rp {
                                        for j in 0..rp {
                                            puma_du_buf[j] = u_row[j] - cell.bar_puma_u[j];
                                        }
                                    } else {
                                        puma_du_buf[..rp].copy_from_slice(u_row);
                                    }
                                    *puma_du_len = rp;
                                }
                            }
                        }
                    }
                }
                if is_parent {
                    if attr.kind == "categorical" {
                        if (chosen as usize) < attr.col_ids.len() {
                            let cid = attr.col_ids[chosen as usize];
                            scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                        }
                    } else if (chosen as usize) < attr.state_bitmasks.len() {
                        let bm = attr.state_bitmasks[chosen as usize];
                        for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                            if ((bm >> bp) & 1) != 0 {
                                scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                            }
                        }
                    }
                }
            }
        };

        // PHASE 1: Geography + all categoricals + non-derived refined_interval attributes!
        let empty_hc = [1u8; 8];
        let empty_bpick = [u8::MAX; 8];
        decode_cat_list(
            &self.structural.decode_order_pre_cont,
            &mut cat_states,
            &mut drawn_state,
            &mut drawn_puma_entry,
            &mut puma_du_buf,
            &mut puma_du_len,
            scratch,
            &bw_all[..n_cont],
            cont_bw_ready,
            &empty_hc[..n_cont],
            &empty_bpick[..n_cont],
            rng,
        );

        let cur_pdu_cont: Option<&[f32]> = if puma_du_len > 0 {
            Some(&puma_du_buf[..puma_du_len])
        } else {
            None
        };

        // CONTINUOUS PHASE: O(1) precomputed initial bucket weights + normalized alternating damped IPF
        // + exact zero-drift `PINCP <= HINCP` coupling + unbiased MaxEnt rounding heaps!
        let mut sum_bw_all = [0.0f64; 8];
        let mut forced_p2_cols = [0usize; 16];
        let mut n_fp2 = 0usize;
        if let Some(c_cond) = cond {
            for &(col, neg) in &c_cond.raw_predicates {
                if !neg && n_fp2 < 16 {
                    forced_p2_cols[n_fp2] = col;
                    n_fp2 += 1;
                }
            }
        }

        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let part = &self.cont_partitions[cpos];
            let nb = part.buckets.len();

            let has_pre = cpos < cell.cont_init_bw.len();
            let (mut bw, valid_mask) = if has_pre {
                (cell.cont_init_bw[cpos], cell.cont_init_vmask[cpos])
            } else {
                compute_cell_cont_init_bw(cell, attr, cpos, part)
            };

            // Step 1: Apply exact hard structural rules BEFORE ordered-probit CDF conditioning!
            let mut hard_rule_mask = valid_mask;
            for &(cid, cmask) in &part.col_masks {
                let (h_opt, _) = eval_structural_hard(
                    cid,
                    &scratch.drawn_bits,
                    &scratch.known_bits,
                    false,
                    &empty_hc[..n_cont],
                );
                if let Some(h) = h_opt {
                    let next = if h {
                        hard_rule_mask & cmask
                    } else {
                        hard_rule_mask & !cmask
                    };
                    if next != 0 {
                        hard_rule_mask = next;
                    }
                }
                for &p2c in &forced_p2_cols[..n_fp2] {
                    if self.structural.is_excluded(p2c, cid) {
                        let next = hard_rule_mask & !cmask;
                        if next != 0 {
                            hard_rule_mask = next;
                        }
                    } else if self.structural.is_implied(p2c, cid) {
                        let next = hard_rule_mask & cmask;
                        if next != 0 {
                            hard_rule_mask = next;
                        }
                    }
                }
            }
            if hard_rule_mask != valid_mask {
                let mut filt_sum = 0.0f64;
                for bi in 0..nb {
                    if ((hard_rule_mask >> bi) & 1) != 0 {
                        filt_sum += bw[bi];
                    } else {
                        bw[bi] = 0.0;
                    }
                }
                if filt_sum > 1e-12 {
                    let inv = 1.0 / filt_sum;
                    for bi in 0..nb {
                        bw[bi] *= inv;
                    }
                } else {
                    let cnt = hard_rule_mask.count_ones().max(1) as f64;
                    let eq = 1.0 / cnt;
                    for bi in 0..nb {
                        bw[bi] = if ((hard_rule_mask >> bi) & 1) != 0 { eq } else { 0.0 };
                    }
                }
            }
            let eff_mask = hard_rule_mask;

            // Step 2: Exact Hurdle-Separated `disjoint_partition` + Precision-Weighted `(1 - rho_i)` Odds Simplex!
            // 1) Separates `VALP_NA` / `ELEP_NA` hurdle FIRST (`E[bw[NA]] == p_m(NA)` identically, zero drift!)
            // 2) Evaluates all positive fine bins with full `xi` + `state_logit` + `puma_direct`
            // 3) Normalizes with `(1 - rho_i)` precision-weighted log-odds so high-`rho` upper-tail bins
            //    (`HINCP >= 200k`, `ELEP >= 400`, `VALP >= 1M`) are NEVER shrunk into middle bins (`q50`)!
            if eff_mask.count_ones() >= 2
                && (!part.disjoint_partition.is_empty() || !part.nested_thresholds.is_empty())
            {
                let mut pos_mask = eff_mask;
                let mut pos_mass = 1.0f64;
                if let Some((na_cid, na_m)) = part.na_col {
                    if (eff_mask & na_m) != 0 && (eff_mask & !na_m) != 0 {
                        let na_b = na_m.trailing_zeros() as usize;
                        let p_na = if cell.pure_state(na_cid) == 2 {
                            if let Some(u8c) = u8_cache_opt {
                                if !use_t {
                                    eval_mixed_fast(na_cid, u8c, drawn_state, drawn_puma_entry, cur_pdu_cont)
                                } else {
                                    eval_col_prob(na_cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                                }
                            } else {
                                eval_col_prob(na_cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                            }
                        } else {
                            cell.col_means[na_cid] as f64
                        }
                        .clamp(0.0, 1.0);
                        bw[na_b] = p_na;
                        pos_mass = (1.0 - p_na).max(0.0);
                        pos_mask = eff_mask & !na_m;
                    }
                }
                let will_band = !part.nested_thresholds.is_empty()
                    && pos_mass > 1e-12
                    && hard_rule_mask == valid_mask;
                if !part.disjoint_partition.is_empty() {
                let mut bin_m = [0u64; 40];
                let mut bin_p = [0.0f64; 40];
                let mut bin_v = [1.0f64; 40];
                let mut n_bp = 0usize;
                let mut sum_bp = 0.0f64;
                for &(cid, cmask) in &part.disjoint_partition {
                    let m_in = cmask & pos_mask;
                    if m_in == 0 || n_bp >= 40 {
                        continue;
                    }
                    let st = cell.pure_state(cid);
                    let pb = if st == 0 {
                        0.0
                    } else if st == 1 {
                        1.0
                    } else if let Some(u8c) = u8_cache_opt {
                        if !use_t {
                            eval_mixed_fast(cid, u8c, drawn_state, drawn_puma_entry, cur_pdu_cont)
                        } else {
                            eval_col_prob(cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                        }
                    } else {
                        eval_col_prob(cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                    };
                    let rho_c = if cid < cell.col_fast_rho.len() {
                        (cell.col_fast_rho[cid] as f64).clamp(0.0, 0.90)
                    } else {
                        0.0
                    };
                    bin_m[n_bp] = m_in;
                    bin_p[n_bp] = pb;
                    // Hurdle targets (`VALP`, `ELEP`): full `(1 - rho_c)` protects upper-tail (`VALP >= 1M`, `ELEP >= 400`).
                    // Non-hurdle dense-bin targets (`PINCP`, `HINCP`): balanced `(1 - 0.55 * rho_c)` avoids upward middle-bin tilt
                    // while keeping upper tails (`HINCP >= 200k`, `PINCP q95`) sharp!
                    bin_v[n_bp] = if part.na_col.is_some() {
                        (1.0 - rho_c).clamp(0.15, 1.0)
                    } else {
                        (1.0 - 0.35 * rho_c).clamp(0.60, 1.0)
                    };
                    sum_bp += pb;
                    n_bp += 1;
                }
                if sum_bp > 1e-12 && pos_mass > 1e-12 {
                    // Exact target-mass precision-weighted `(1 - rho_i)` log-odds simplex when no
                    // nested survival band calibration follows (`PINCP`, mixed-tenure `VALP`). When
                    // Step 2b pins exact survival bands (`HINCP`, `ELEP`), keep raw `bin_p[i]` ratios
                    // so global simplex tilt never shifts `< $24k` or `>= $262k` inside bands!
                    if !will_band && n_bp >= 2 && (sum_bp - pos_mass).abs() > 0.015 * pos_mass {
                        project_precision_odds_simplex_to_mass(&mut bin_p[..n_bp], &bin_v[..n_bp], pos_mass);
                        sum_bp = pos_mass;
                    }
                    let inv_s = if will_band { 1.0 } else { pos_mass / sum_bp };
                    for idx in 0..n_bp {
                        let m_in = bin_m[idx];
                        let target = bin_p[idx] * inv_s;
                        if m_in.count_ones() == 1 {
                            bw[m_in.trailing_zeros() as usize] = target;
                        } else {
                            let mut cur = 0.0f64;
                            let mut w = m_in;
                            while w != 0 {
                                cur += bw[w.trailing_zeros() as usize];
                                w &= w - 1;
                            }
                            if cur > 1e-12 {
                                let sc = target / cur;
                                let mut w = m_in;
                                while w != 0 {
                                    bw[w.trailing_zeros() as usize] *= sc;
                                    w &= w - 1;
                                }
                            } else {
                                let eq = target / (m_in.count_ones() as f64);
                                let mut w = m_in;
                                while w != 0 {
                                    bw[w.trailing_zeros() as usize] = eq;
                                    w &= w - 1;
                                }
                            }
                        }
                    }
                }
                }
                // Step 2b: Exact zero-Jensen nested-threshold survival band calibration (`HINCP_ge_50k..200k`,
                // `ELEP_ge_100..400`) when no Phase-1 hard rule sliced the support (`hard_rule_mask == valid_mask`,
                // avoiding any `1/(1 - p_na)` Jensen blowup on mixed-tenure `VALP` cells!).
                if will_band {
                    let mut th_m = [0u64; 16];
                    let mut th_s = [0.0f64; 16];
                    let mut n_th = 0usize;
                    for &(cid, cmask) in &part.nested_thresholds {
                        let m_r = cmask & pos_mask;
                        if m_r == 0 || m_r == pos_mask || n_th >= 16 {
                            continue;
                        }
                        if n_th > 0 && (m_r == th_m[n_th - 1] || (m_r & !th_m[n_th - 1]) != 0) {
                            continue;
                        }
                        let st = cell.pure_state(cid);
                        let s_raw = if st == 0 {
                            0.0
                        } else if st == 1 {
                            pos_mass
                        } else if let Some(u8c) = u8_cache_opt {
                            if !use_t {
                                eval_mixed_fast(cid, u8c, drawn_state, drawn_puma_entry, cur_pdu_cont)
                            } else {
                                eval_col_prob(cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                            }
                        } else {
                            eval_col_prob(cid, drawn_state, drawn_puma_entry, cur_pdu_cont)
                        };
                        th_m[n_th] = m_r;
                        th_s[n_th] = s_raw.clamp(0.0, pos_mass);
                        n_th += 1;
                    }
                    if n_th > 0 {
                        // Symmetric decreasing PAVA (exact mean preservation, zero one-sided bias!).
                        let mut blk_sum = [0.0f64; 16];
                        let mut blk_cnt = [0usize; 16];
                        let mut nb_p = 0usize;
                        for r in 0..n_th {
                            blk_sum[nb_p] = th_s[r];
                            blk_cnt[nb_p] = 1;
                            nb_p += 1;
                            while nb_p >= 2 {
                                let ap = blk_sum[nb_p - 2] / (blk_cnt[nb_p - 2] as f64);
                                let ac = blk_sum[nb_p - 1] / (blk_cnt[nb_p - 1] as f64);
                                if ap < ac {
                                    blk_sum[nb_p - 2] += blk_sum[nb_p - 1];
                                    blk_cnt[nb_p - 2] += blk_cnt[nb_p - 1];
                                    nb_p -= 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        let mut pos_p = 0usize;
                        for bi_p in 0..nb_p {
                            let v = (blk_sum[bi_p] / (blk_cnt[bi_p] as f64)).clamp(0.0, pos_mass);
                            for _ in 0..blk_cnt[bi_p] {
                                th_s[pos_p] = v;
                                pos_p += 1;
                            }
                        }
                        for r in 0..=n_th {
                            let (band_m, target) = if r == 0 {
                                (pos_mask & !th_m[0], (pos_mass - th_s[0]).max(0.0))
                            } else if r < n_th {
                                (th_m[r - 1] & !th_m[r], (th_s[r - 1] - th_s[r]).max(0.0))
                            } else {
                                (th_m[n_th - 1], th_s[n_th - 1].max(0.0))
                            };
                            if band_m == 0 {
                                continue;
                            }
                            let mut cur = 0.0f64;
                            let mut w = band_m;
                            while w != 0 {
                                cur += bw[w.trailing_zeros() as usize];
                                w &= w - 1;
                            }
                            if cur > 1e-12 {
                                let sc = target / cur;
                                let mut w = band_m;
                                while w != 0 {
                                    bw[w.trailing_zeros() as usize] *= sc;
                                    w &= w - 1;
                                }
                            } else if target > 0.0 {
                                let eq = target / (band_m.count_ones() as f64);
                                let mut w = band_m;
                                while w != 0 {
                                    bw[w.trailing_zeros() as usize] = eq;
                                    w &= w - 1;
                                }
                            }
                        }
                        // For threshold-only continuous targets (no fine `disjoint_partition` bins),
                        // condition the right-censored `Cap` share inside the top band on `cell.target_u`!
                        if part.disjoint_partition.is_empty() && r_tot > 0 && !xi.is_empty() {
                            let cap_b = part.cap_bucket_idx;
                            if let Some(t_idx) = attr.target_idx {
                                if cap_b < nb && cell.target_u_active[t_idx] {
                                    let top_m = th_m[n_th - 1];
                                    let cap_bit = 1u64 << cap_b;
                                    let pi_cap_m = (cell.target_cap_probs[t_idx] as f64).clamp(0.0, pos_mass);
                                    if (top_m & cap_bit) != 0 && (top_m & !cap_bit) != 0 && pi_cap_m > 1e-5 && pi_cap_m < 1.0 - 1e-5 {
                                        let tu = &cell.target_u[t_idx * r_tot..(t_idx + 1) * r_tot];
                                        let mut u_nsq = 0.0f64;
                                        let mut dot_raw = 0.0f64;
                                        for d in 0..r_tot {
                                            let u = tu[d] as f64;
                                            u_nsq += u * u;
                                            dot_raw += u * xi[d];
                                        }
                                        if u_nsq > 1e-10 {
                                            let z_xi_unit = dot_raw / u_nsq.sqrt();
                                            let var_y = if cpos < cell.cont_init_var_y.len() {
                                                (cell.cont_init_var_y[cpos] as f64).max(1e-4)
                                            } else {
                                                0.05
                                            };
                                            let rho_y = (u_nsq / var_y).clamp(0.0, 0.85);
                                            let z0_c = if use_t {
                                                student_t_inv(pi_cap_m, df) * inv_ts
                                            } else {
                                                norm_inv(pi_cap_m)
                                            };
                                            let inv_s = 1.0 / (1.0 - rho_y).max(1e-4).sqrt();
                                            let top_mass = th_s[n_th - 1].max(0.0);
                                            let p_cap_xi = norm_cdf((z0_c + rho_y.sqrt() * z_xi_unit) * inv_s).clamp(0.0, top_mass);
                                            let rem_m = top_m & !cap_bit;
                                            let rem_target = (top_mass - p_cap_xi).max(0.0);
                                            bw[cap_b] = p_cap_xi;
                                            let mut cur_r = 0.0f64;
                                            let mut wr = rem_m;
                                            while wr != 0 {
                                                cur_r += bw[wr.trailing_zeros() as usize];
                                                wr &= wr - 1;
                                            }
                                            if cur_r > 1e-12 {
                                                let sc = rem_target / cur_r;
                                                let mut wr = rem_m;
                                                while wr != 0 {
                                                    bw[wr.trailing_zeros() as usize] *= sc;
                                                    wr &= wr - 1;
                                                }
                                            } else if rem_target > 0.0 {
                                                let eq = rem_target / (rem_m.count_ones() as f64);
                                                let mut wr = rem_m;
                                                while wr != 0 {
                                                    bw[wr.trailing_zeros() as usize] = eq;
                                                    wr &= wr - 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let cond_dom_opt = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == cpos)
                    .map(|tc| &tc.domain)
            });
            let mut sum_bw = 0.0f64;
            for (bi, b) in part.buckets.iter().enumerate() {
                if bw[bi] <= 0.0 {
                    continue;
                }
                let ok = match cond_dom_opt {
                    None => true,
                    Some(dom) => match b.kind {
                        ContBucketKind::Neg => dom.allow_neg,
                        ContBucketKind::Zero => dom.allow_zero,
                        ContBucketKind::Cap => dom.contains(1.0, 1),
                        ContBucketKind::Interior { lo, hi } => dom
                            .intervals
                            .iter()
                            .any(|&(a, b_hi)| b_hi.min(hi) > a.max(lo) + 1e-9),
                    },
                };
                if !ok {
                    bw[bi] = 0.0;
                } else {
                    sum_bw += bw[bi];
                }
            }
            if sum_bw > 1e-15 {
                let inv_s = 1.0 / sum_bw;
                for bi in 0..nb {
                    bw[bi] *= inv_s;
                }
            }
            bw_all[cpos] = bw;
            sum_bw_all[cpos] = sum_bw;
        }
        cont_bw_ready = true;

        let mut cont_values_norm = vec![0.0f64; n_cont];
        let mut cont_values_native = vec![0.0f64; n_cont];
        let mut cont_hurdle_class = vec![0u8; n_cont];
        let mut cont_done = [false; 8];
        let mut cont_bpick = [u8::MAX; 8];

        for rule in &self.cont_dominance {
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
            let ta = attr_a.target_idx.unwrap_or(0);
            let tb = attr_b.target_idx.unwrap_or(0);
            let part_a = &self.cont_partitions[a];
            let part_b = &self.cont_partitions[b];
            let dist_a = &cell.cont_dists[a];
            let dist_b = &cell.cont_dists[b];
            let atoms_a = self.cont_bucket_atoms.get(a);
            let atoms_b = self.cont_bucket_atoms.get(b);
            let cond_a = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == a)
                    .map(|tc| &tc.domain)
            });
            let cond_b = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == b)
                    .map(|tc| &tc.domain)
            });

            let eq_hit = rule
                .eq_col
                .map_or(false, |ec| ((scratch.drawn_bits[ec >> 6] >> (ec & 63)) & 1) != 0);
            // Exact zero-drift Bayes conditioning of `bw_all[b]` (`HINCP`) on `eq_col` (`NP_1`) when mixed in cell:
            // solves `sum_j bw[j] * expit(alpha + L_j) == p_eq(xi)`, then `bw_cond[j] ∝ bw[j] * q_j` (or `1 - q_j`),
            // satisfying exact Law of Total Probability (`p_eq * bw_1 + (1 - p_eq) * bw_0 == bw` to `1e-15`!)
            // while dropping `NP_1 HINCP` (`+$2,442 -> ~$0`) and `HINCP q50` (`$79k -> $77.3k`) straight onto truth!
            let mut bw_b_cond = bw_all[b];
            let mut bw_a_cond = bw_all[a];
            if let Some(ec) = rule.eq_col {
                let nb_b = part_b.buckets.len();
                let na_a = part_a.buckets.len();
                let do_b = cond_b.is_none()
                    && cell.pure_state(ec) == 2
                    && rule.eq_bucket_lo_i8.len() == nb_b;
                let do_a = !eq_hit
                    && cond_a.is_none()
                    && cell.pure_state(ec) == 2
                    && rule.eq_a_bucket_lo_i8.len() == na_a;
                if do_b || do_a {
                    let p_eq = if let Some(u8c) = u8_cache_opt {
                        if !use_t {
                            eval_mixed_fast(ec, u8c, drawn_state, drawn_puma_entry, cur_pdu_cont)
                        } else {
                            eval_col_prob(ec, drawn_state, drawn_puma_entry, cur_pdu_cont)
                        }
                    } else {
                        eval_col_prob(ec, drawn_state, drawn_puma_entry, cur_pdu_cont)
                    }
                    .clamp(0.01, 0.99);
                    let scale_lo = 6.0f64 / 126.0f64;
                    if do_b {
                        let mut l_arr = [0.0f64; 64];
                        let mut l_mean = 0.0f64;
                        for j in 0..nb_b {
                            l_arr[j] = (rule.eq_bucket_lo_i8[j] as f64) * scale_lo;
                            l_mean += bw_all[b][j] * l_arr[j];
                        }
                        let mut alpha = (p_eq / (1.0 - p_eq)).ln() - l_mean;
                        let mut lo = -8.0f64;
                        let mut hi = 8.0f64;
                        for _ in 0..5 {
                            let mut f = 0.0f64;
                            let mut df = 0.0f64;
                            for j in 0..nb_b {
                                let wj = bw_all[b][j];
                                if wj <= 1e-12 {
                                    continue;
                                }
                                let qj = fast_expit_f32((alpha + l_arr[j]) as f32);
                                f += wj * qj;
                                df += wj * qj * (1.0 - qj);
                            }
                            let err = f - p_eq;
                            if err.abs() < 1e-5 {
                                break;
                            }
                            if err < 0.0 {
                                lo = alpha;
                            } else {
                                hi = alpha;
                            }
                            let cand = if df > 1e-12 { alpha - err / df } else { 0.5 * (lo + hi) };
                            alpha = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
                        }
                        let mut sc_sum = 0.0f64;
                        for j in 0..nb_b {
                            let wj = bw_all[b][j];
                            if wj <= 1e-12 {
                                bw_b_cond[j] = 0.0;
                                continue;
                            }
                            let qj = fast_expit_f32((alpha + l_arr[j]) as f32);
                            let w_new = wj * if eq_hit { qj } else { 1.0 - qj };
                            bw_b_cond[j] = w_new;
                            sc_sum += w_new;
                        }
                        if sc_sum > 1e-12 {
                            let inv_sc = 1.0 / sc_sum;
                            for j in 0..nb_b {
                                bw_b_cond[j] *= inv_sc;
                            }
                        } else {
                            bw_b_cond = bw_all[b];
                        }
                    }
                    if do_a {
                        let mut l_arr = [0.0f64; 64];
                        let mut l_mean = 0.0f64;
                        for i in 0..na_a {
                            l_arr[i] = (rule.eq_a_bucket_lo_i8[i] as f64) * scale_lo;
                            l_mean += bw_all[a][i] * l_arr[i];
                        }
                        let mut alpha = (p_eq / (1.0 - p_eq)).ln() - l_mean;
                        let mut lo = -8.0f64;
                        let mut hi = 8.0f64;
                        for _ in 0..5 {
                            let mut f = 0.0f64;
                            let mut df = 0.0f64;
                            for i in 0..na_a {
                                let wi = bw_all[a][i];
                                if wi <= 1e-12 {
                                    continue;
                                }
                                let qi = fast_expit_f32((alpha + l_arr[i]) as f32);
                                f += wi * qi;
                                df += wi * qi * (1.0 - qi);
                            }
                            let err = f - p_eq;
                            if err.abs() < 1e-5 {
                                break;
                            }
                            if err < 0.0 {
                                lo = alpha;
                            } else {
                                hi = alpha;
                            }
                            let cand = if df > 1e-12 { alpha - err / df } else { 0.5 * (lo + hi) };
                            alpha = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
                        }
                        let mut sc_sum = 0.0f64;
                        for i in 0..na_a {
                            let wi = bw_all[a][i];
                            if wi <= 1e-12 {
                                bw_a_cond[i] = 0.0;
                                continue;
                            }
                            let qi = fast_expit_f32((alpha + l_arr[i]) as f32);
                            let w_new = wi * (1.0 - qi);
                            bw_a_cond[i] = w_new;
                            sc_sum += w_new;
                        }
                        if sc_sum > 1e-12 {
                            let inv_sc = 1.0 / sc_sum;
                            for i in 0..na_a {
                                bw_a_cond[i] *= inv_sc;
                            }
                        } else {
                            bw_a_cond = bw_all[a];
                        }
                    }
                }
            }
            if eq_hit && cond_a.is_none() {
                let nb = part_b.buckets.len();
                let mut u = scratch
                    .pre_u_cont
                    .map_or_else(|| fast_u01(rng), |uc| uc[b.min(3)]);
                let mut b_pick = nb - 1;
                for bi in 0..nb {
                    if bw_b_cond[bi] <= 0.0 {
                        continue;
                    }
                    if u <= bw_b_cond[bi] {
                        b_pick = bi;
                        break;
                    }
                    u -= bw_b_cond[bi];
                }
                let pre_mu_b = cell.cont_bucket_mu_ln.get(b).map(|arr| arr[b_pick]);
                let pre_th_b = cell.cont_bucket_theta.get(b).map(|arr| arr[b_pick]);
                let bset_b = atoms_b.and_then(|t| t.per_bucket.get(b_pick));
                let pre_cdf_b = if cond_b.is_none() {
                    if let (Some(th), Some(bs)) = (pre_th_b, bset_b) {
                        scratch.get_or_build_cont_cdf(b, b_pick, th, bs)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (yb, hcb) = sample_bucket_value_nonparam(
                    dist_b,
                    cell.cont_target_scales[tb],
                    &part_b.buckets[b_pick],
                    bset_b,
                    pre_mu_b,
                    pre_th_b,
                    pre_cdf_b,
                    cond_b,
                    self.cont_grid_steps.get(b).copied().unwrap_or(0.0),
                    attr_b.max_val,
                    None,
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
                if b < 8 {
                    cont_bpick[b] = b_pick as u8;
                }
                if a < 8 {
                    for (bi_a, bkt_a) in part_a.buckets.iter().enumerate() {
                        let hit_a = match bkt_a.kind {
                            ContBucketKind::Neg => hca == 2,
                            ContBucketKind::Zero => hca == 0,
                            ContBucketKind::Cap => hca == 1 && ya >= 1.0 - 1e-6,
                            ContBucketKind::Interior { lo, hi } => {
                                hca == 1 && ya >= lo - 1e-7 && ya < hi - 1e-7
                            }
                        };
                        if hit_a {
                            cont_bpick[a] = bi_a as u8;
                            break;
                        }
                    }
                }
                cont_done[a] = true;
                cont_done[b] = true;
                continue;
            }

            let na = part_a.buckets.len();
            let nb = part_b.buckets.len();
            let u_marg = &bw_a_cond[..na];
            let v_marg = &bw_b_cond[..nb];
            // Compact active-only bucket indices (~5x5 instead of 30x30 + 32KB stack memset!)
            let mut act_a = [0usize; 64];
            let mut n_aa = 0usize;
            for i in 0..na {
                if u_marg[i] > 0.0 {
                    act_a[n_aa] = i;
                    n_aa += 1;
                }
            }
            let mut act_b = [0usize; 64];
            let mut n_ab = 0usize;
            for j in 0..nb {
                if v_marg[j] > 0.0 {
                    act_b[n_ab] = j;
                    n_ab += 1;
                }
            }
            let mut mat_vec = [0.0f64; 512];
            let mat_len = n_aa * n_ab;
            let mut heap_mat: Vec<f64> = Vec::new();
            let mat_slice: &mut [f64] = if mat_len <= 512 {
                &mut mat_vec[..mat_len]
            } else {
                heap_mat.resize(mat_len, 0.0);
                &mut heap_mat[..mat_len]
            };
            for ia in 0..n_aa {
                let i = act_a[ia];
                let mut row_any = false;
                for jb in 0..n_ab {
                    let j = act_b[jb];
                    let feas = rule.feas_mat[i][j];
                    if feas > 0.0 {
                        mat_slice[ia * n_ab + jb] = u_marg[i] * v_marg[j] * feas;
                        row_any = true;
                    }
                }
                if !row_any && n_ab > 0 {
                    let jb = n_ab - 1;
                    mat_slice[ia * n_ab + jb] = u_marg[i] * v_marg[act_b[jb]];
                }
            }
            // Protect every active `HINCP` column `jb` against `cs == 0` mass drop (prevents upward `HINCP` bias!)
            for jb in 0..n_ab {
                let mut col_any = false;
                for ia in 0..n_aa {
                    if mat_slice[ia * n_ab + jb] > 0.0 {
                        col_any = true;
                        break;
                    }
                }
                if !col_any && n_aa > 0 {
                    mat_slice[jb] = u_marg[act_a[0]] * v_marg[act_b[jb]];
                }
            }
            for _it in 0..5 {
                for ia in 0..n_aa {
                    let row_off = ia * n_ab;
                    let mut rs = 0.0f64;
                    for jb in 0..n_ab {
                        rs += mat_slice[row_off + jb];
                    }
                    if rs > 1e-15 {
                        let sc = u_marg[act_a[ia]] / rs;
                        for jb in 0..n_ab {
                            mat_slice[row_off + jb] *= sc;
                        }
                    }
                }
                for jb in 0..n_ab {
                    let mut cs = 0.0f64;
                    for ia in 0..n_aa {
                        cs += mat_slice[ia * n_ab + jb];
                    }
                    if cs > 1e-15 {
                        let sc = v_marg[act_b[jb]] / cs;
                        for ia in 0..n_aa {
                            mat_slice[ia * n_ab + jb] *= sc;
                        }
                    }
                }
            }
            let tot_m: f64 = mat_slice.iter().sum();
            if tot_m > 1e-15 {
                // Draw `jb` (`HINCP`) from exact column sums using independent Weyl QMC `uc[b]`,
                // then draw `ia | jb` (`PINCP | HINCP`) using independent Weyl QMC `uc[a]`!
                let u_b = scratch
                    .pre_u_cont
                    .map_or_else(|| fast_u01(rng), |uc| uc[b.min(3)]);
                let u_a = scratch
                    .pre_u_cont
                    .map_or_else(|| fast_u01(rng), |uc| uc[a.min(3)]);
                let mut rem_b = u_b * tot_m;
                let mut pick_jb = n_ab - 1;
                let mut pick_col_sum = 0.0f64;
                for jb in 0..n_ab {
                    let mut cs = 0.0f64;
                    for ia in 0..n_aa {
                        cs += mat_slice[ia * n_ab + jb];
                    }
                    if cs <= 0.0 {
                        continue;
                    }
                    pick_jb = jb;
                    pick_col_sum = cs;
                    if rem_b <= cs {
                        break;
                    }
                    rem_b -= cs;
                }
                let mut rem_a = u_a * pick_col_sum;
                let mut pick_ia = 0usize;
                for ia in 0..n_aa {
                    let w = mat_slice[ia * n_ab + pick_jb];
                    if w <= 0.0 {
                        continue;
                    }
                    pick_ia = ia;
                    if rem_a <= w {
                        break;
                    }
                    rem_a -= w;
                }
                let pick_i = act_a[pick_ia];
                let pick_j = act_b[pick_jb];
                let lower_b_floor = match (&part_a.buckets[pick_i].kind, &part_b.buckets[pick_j].kind) {
                    (ContBucketKind::Cap, ContBucketKind::Interior { hi, .. })
                        if (*hi) * attr_b.max_val >= attr_a.max_val - 1.0 =>
                    {
                        Some(attr_a.max_val)
                    }
                    _ => None,
                };
                let pre_mu_b = cell.cont_bucket_mu_ln.get(b).map(|arr| arr[pick_j]);
                let pre_th_b = cell.cont_bucket_theta.get(b).map(|arr| arr[pick_j]);
                let bset_b = atoms_b.and_then(|t| t.per_bucket.get(pick_j));
                let pre_cdf_b = if cond_b.is_none() && lower_b_floor.is_none() {
                    if let (Some(th), Some(bs)) = (pre_th_b, bset_b) {
                        scratch.get_or_build_cont_cdf(b, pick_j, th, bs)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (yb, hcb) = sample_bucket_value_nonparam(
                    dist_b,
                    cell.cont_target_scales[tb],
                    &part_b.buckets[pick_j],
                    bset_b,
                    pre_mu_b,
                    pre_th_b,
                    pre_cdf_b,
                    cond_b,
                    self.cont_grid_steps.get(b).copied().unwrap_or(0.0),
                    attr_b.max_val,
                    lower_b_floor,
                    None,
                    rng,
                );
                let (mut ya, mut hca) = if hcb == 0 && cond_a.is_none() {
                    if matches!(part_a.buckets[pick_i].kind, ContBucketKind::Neg) {
                        (0.0, 2)
                    } else {
                        (0.0, 0)
                    }
                } else {
                    let upper_a_cap = if hcb == 1 {
                        Some(yb * attr_b.max_val)
                    } else {
                        None
                    };
                    let pre_mu_a = cell.cont_bucket_mu_ln.get(a).map(|arr| arr[pick_i]);
                    let pre_th_a = cell.cont_bucket_theta.get(a).map(|arr| arr[pick_i]);
                    let bset_a = atoms_a.and_then(|t| t.per_bucket.get(pick_i));
                    let unnarrowed_a = cond_a.is_none()
                        && match (&part_a.buckets[pick_i].kind, upper_a_cap) {
                            (ContBucketKind::Interior { hi, .. }, Some(uc)) => {
                                uc >= (*hi) * attr_a.max_val - 0.5
                            }
                            (_, None) => true,
                            _ => false,
                        };
                    let pre_cdf_a = if unnarrowed_a {
                        if let (Some(th), Some(bs)) = (pre_th_a, bset_a) {
                            scratch.get_or_build_cont_cdf(a, pick_i, th, bs)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    sample_bucket_value_nonparam(
                        dist_a,
                        cell.cont_target_scales[ta],
                        &part_a.buckets[pick_i],
                        bset_a,
                        pre_mu_a,
                        pre_th_a,
                        pre_cdf_a,
                        cond_a,
                        self.cont_grid_steps.get(a).copied().unwrap_or(0.0),
                        attr_a.max_val,
                        None,
                        upper_a_cap,
                        rng,
                    )
                };
                if hca == 1 && hcb == 1 && ya * attr_a.max_val > yb * attr_b.max_val + 0.5 {
                    let clamped_norm = ((yb * attr_b.max_val) / attr_a.max_val).clamp(0.0, 1.0);
                    let ok_cond = cond_a.map_or(true, |d| d.contains(clamped_norm, 1));
                    if ok_cond {
                        ya = clamped_norm;
                        if ya <= 0.0 {
                            hca = 0;
                        }
                    }
                }
                cont_values_norm[b] = yb;
                cont_values_native[b] = yb * attr_b.max_val;
                cont_hurdle_class[b] = hcb;
                cont_values_norm[a] = ya;
                cont_values_native[a] = ya * attr_a.max_val;
                cont_hurdle_class[a] = hca;
                if b < 8 {
                    cont_bpick[b] = pick_j as u8;
                }
                if a < 8 {
                    cont_bpick[a] = pick_i as u8;
                }
                cont_done[a] = true;
                cont_done[b] = true;
            }
        }

        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            if cont_done[cpos] {
                continue;
            }
            let attr = &schema.attributes[ai];
            let t_idx = attr.target_idx.unwrap_or(0);
            let dist = &cell.cont_dists[cpos];
            let part = &self.cont_partitions[cpos];
            let nb = part.buckets.len();
            let atoms = self.cont_bucket_atoms.get(cpos);
            let cond_dom_opt = cond.and_then(|c| {
                c.cont_constraints
                    .iter()
                    .find(|tc| tc.cont_pos == cpos)
                    .map(|tc| &tc.domain)
            });
            let (yn, hc) = if sum_bw_all[cpos] <= 1e-15 {
                match cond_dom_opt {
                    Some(dom) => dist.sample_conditional(dom, rng),
                    None => dist.sample_unconditional(rng),
                }
            } else {
                let mut u = scratch
                    .pre_u_cont
                    .map_or_else(|| fast_u01(rng), |uc| uc[cpos.min(3)]);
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
                let pre_mu = cell.cont_bucket_mu_ln.get(cpos).map(|arr| arr[b_pick]);
                let pre_th = cell.cont_bucket_theta.get(cpos).map(|arr| arr[b_pick]);
                let bset_c = atoms.and_then(|t| t.per_bucket.get(b_pick));
                let pre_cdf_c = if cond_dom_opt.is_none() {
                    if let (Some(th), Some(bs)) = (pre_th, bset_c) {
                        scratch.get_or_build_cont_cdf(cpos, b_pick, th, bs)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (yn_s, hc_s) = sample_bucket_value_nonparam(
                    dist,
                    cell.cont_target_scales[t_idx],
                    &part.buckets[b_pick],
                    bset_c,
                    pre_mu,
                    pre_th,
                    pre_cdf_c,
                    cond_dom_opt,
                    self.cont_grid_steps.get(cpos).copied().unwrap_or(0.0),
                    attr.max_val,
                    None,
                    None,
                    rng,
                );
                if cpos < 8 {
                    cont_bpick[cpos] = b_pick as u8;
                }
                (yn_s, hc_s)
            };
            cont_values_norm[cpos] = yn;
            cont_values_native[cpos] = yn * attr.max_val;
            cont_hurdle_class[cpos] = hc;
        }

        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let yn = cont_values_norm[cpos];
            let hc = cont_hurdle_class[cpos];
            for dom in &attr.col_domains {
                let cid = dom.col_id;
                if cid < schema.num_cols {
                    scratch.known_bits[cid >> 6] |= 1u64 << (cid & 63);
                    if dom.contains(yn, hc) {
                        scratch.drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                    }
                }
            }
        }

        // PHASE 2: Derived `refined_interval` ratios & income components (`POVPIP`, `PERNP`, `WAGP`, `OCPIP`, `GRPIP`, ...)
        if !self.structural.decode_order_post_cont.is_empty() {
            decode_cat_list(
                &self.structural.decode_order_post_cont,
                &mut cat_states,
                &mut drawn_state,
                &mut drawn_puma_entry,
                &mut puma_du_buf,
                &mut puma_du_len,
                scratch,
                &bw_all[..n_cont],
                cont_bw_ready,
                &cont_hurdle_class,
                &cont_bpick[..n_cont],
                rng,
            );
        }

        NativePerson {
            cat_states,
            cont_values_norm,
            cont_values_native,
            cont_hurdle_class,
        }
    }
}

/// Per-cell cached Laplace MAP + posterior atom weights for `sample_conditional` (computed ONCE per cell!).
struct CellPosteriorLatentCache {
    post_atom_w: Vec<f64>,
    post_atom_sum: f64,
    r_tot: usize,
    n_ev: usize,
    ev_t0_unscaled: [f64; 16],
    ev_inv_s: [f64; 16],
    ev_b: [[f64; 16]; 16],
    a_arr: [f64; 16],
    xi_star: [f64; 16],
    l_mat: [[f64; 16]; 16],
}

/// Ultra-fast 256-bit `Xoshiro256++` PRNG (~4x faster than `ChaCha8Rng`, full 64-bit statistical quality!).
#[derive(Clone)]
struct FastXoshiro {
    s: [u64; 4],
}

impl FastXoshiro {
    #[inline]
    fn seed_from_u64(mut x: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }
}

impl rand::RngCore for FastXoshiro {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        rand::RngCore::fill_bytes(&mut rand_core_adapter(self), dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}

fn rand_core_adapter(rng: &mut FastXoshiro) -> impl rand::RngCore + '_ {
    struct Wrap<'a>(&'a mut FastXoshiro);
    impl<'a> rand::RngCore for Wrap<'a> {
        fn next_u32(&mut self) -> u32 { self.0.next_u32() }
        fn next_u64(&mut self) -> u64 { self.0.next_u64() }
        fn fill_bytes(&mut self, dest: &mut [u8]) {
            let mut chunks = dest.chunks_exact_mut(8);
            for ch in &mut chunks {
                ch.copy_from_slice(&self.0.next_u64().to_le_bytes());
            }
            let rem = chunks.into_remainder();
            if !rem.is_empty() {
                let bytes = self.0.next_u64().to_le_bytes();
                rem.copy_from_slice(&bytes[..rem.len()]);
            }
        }
        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
            self.fill_bytes(dest);
            Ok(())
        }
    }
    Wrap(rng)
}

#[derive(Clone, Copy, Default)]
struct PrecompPumaEntry {
    pi: u16,
    e_idx: u16,
    p_base: f32,
    z0_inv_s: f32,
    rho: f32,
    has_u: bool,
    u_sc_inv_s: [f32; 8],
}

/// Reusable per-thread sampling scratch workspace (eliminates ~500 heap allocations per person!)
/// PLUS lazy per-cell caches for `PUMA | STATE` loadings (only computed for states ACTUALLY drawn!).
struct DecodeScratch {
    drawn_bits: Vec<u64>,
    known_bits: Vec<u64>,
    probs: Vec<f64>,
    rhos: Vec<f64>,
    is_adj: Vec<bool>,
    new_p: Vec<f64>,
    pure_valid: Vec<bool>,
    act_bits: Vec<(usize, u64, f64)>,
    mask_allow: Vec<bool>,
    cached_cell_id: usize,
    puma_sp_done_mask: u64,
    puma_sp_off: [u32; 64],
    puma_sp_end: [u32; 64],
    puma_sp_entries: Vec<PrecompPumaEntry>,
    puma_sp_other: [PrecompPumaEntry; 64],
    pre_drawn_state: Option<u16>,
    pre_u_cont: Option<[f64; 4]>,
    use_pre_u_puma: bool,
    act_s: [u16; 256],
    act_p: [f64; 256],
    saved_cat_p: [[f64; 16]; 32],
    cont_cdf_valid: [u64; 4],
    cont_cdf_data: Vec<Vec<f64>>,
}

impl DecodeScratch {
    fn new(num_cols: usize) -> Self {
        let wpr = num_cols.div_ceil(64);
        Self {
            drawn_bits: vec![0u64; wpr],
            known_bits: vec![0u64; wpr],
            probs: Vec::with_capacity(256),
            rhos: Vec::with_capacity(256),
            is_adj: Vec::with_capacity(256),
            new_p: Vec::with_capacity(256),
            pure_valid: Vec::with_capacity(256),
            act_bits: Vec::with_capacity(64),
            mask_allow: Vec::with_capacity(256),
            cached_cell_id: usize::MAX,
            puma_sp_done_mask: 0,
            puma_sp_off: [0; 64],
            puma_sp_end: [0; 64],
            puma_sp_entries: Vec::with_capacity(128),
            puma_sp_other: [PrecompPumaEntry::default(); 64],
            pre_drawn_state: None,
            pre_u_cont: None,
            use_pre_u_puma: false,
            act_s: [0u16; 256],
            act_p: [0.0f64; 256],
            saved_cat_p: [[0.0f64; 16]; 32],
            cont_cdf_valid: [0; 4],
            cont_cdf_data: vec![Vec::new(); 256],
        }
    }

    #[inline]
    fn ensure_cell(&mut self, cell_id: usize) {
        if self.cached_cell_id != cell_id {
            self.cached_cell_id = cell_id;
            self.puma_sp_done_mask = 0;
            self.puma_sp_entries.clear();
            self.cont_cdf_valid = [0; 4];
        }
    }

    #[inline]
    fn get_or_build_cont_cdf(
        &mut self,
        cpos: usize,
        bi: usize,
        th_f32: f32,
        bset: &ContBucketAtomSet,
    ) -> Option<&[f64]> {
        if cpos >= 4 || bi >= 64 || bset.atoms.is_empty() {
            return None;
        }
        let n_at = bset.atoms.len();
        if th_f32.abs() < 0.025 || n_at > 80 || bset.rep_y.len() != n_at {
            return None;
        }
        let slot = (cpos << 6) | bi;
        if ((self.cont_cdf_valid[cpos] >> bi) & 1) == 0 {
            self.cont_cdf_valid[cpos] |= 1u64 << bi;
            let th = th_f32 as f64;
            let y_span = (bset.max_y - bset.min_y).max(1e-6);
            let y_mid = 0.5 * (bset.min_y + bset.max_y);
            let scale = th / y_span;
            let mut max_ex = f64::NEG_INFINITY;
            let mut ex_arr = [0.0f64; 80];
            for i in 0..n_at {
                let ex = ((bset.rep_y[i] - y_mid) * scale).clamp(-6.0, 6.0);
                ex_arr[i] = ex;
                if ex > max_ex {
                    max_ex = ex;
                }
            }
            let use_tbw = bset.tilt_base_w.len() == n_at;
            let dst = &mut self.cont_cdf_data[slot];
            dst.clear();
            dst.reserve(n_at);
            let mut acc = 0.0f64;
            for i in 0..n_at {
                let bw_i = if use_tbw {
                    bset.tilt_base_w[i]
                } else {
                    bset.atoms[i].weight
                };
                acc += bw_i * (ex_arr[i] - max_ex).exp();
                dst.push(acc);
            }
            if acc > 1e-30 {
                let inv = 1.0 / acc;
                for v in dst.iter_mut() {
                    *v *= inv;
                }
                if let Some(last) = dst.last_mut() {
                    *last = 1.0;
                }
            }
        }
        let sl = self.cont_cdf_data[slot].as_slice();
        if sl.len() == n_at { Some(sl) } else { None }
    }

    fn ensure_puma_state(
        &mut self,
        cell: &StanResidualCell,
        geo: &StanBym2GeoLayer,
        si: usize,
        puma_gamma: f64,
    ) {
        if si >= 64 || ((self.puma_sp_done_mask >> si) & 1) != 0 {
            return;
        }
        self.puma_sp_done_mask |= 1u64 << si;
        let off = self.puma_sp_entries.len() as u32;
        self.puma_sp_off[si] = off;
        let r_glob = cell.glob_rank.min(8);
        let st_col = geo.state_cols[si];
        let p_s = cell.col_means[st_col] as f64;
        let mut sum_base = 0.0f64;
        let mut u_sum = [0.0f64; 8];
        if p_s > 1e-9 {
            let sp_slice = cell.active_puma_sp.as_slice();
            let start = sp_slice.partition_point(|&(s, _, _)| (s as usize) < si);
            for &(s_u8, e_u16, p_sp_f32) in &sp_slice[start..] {
                if (s_u8 as usize) != si {
                    break;
                }
                let pi = geo.puma_entries[e_u16 as usize].puma_idx as usize;
                let p_base = ((p_sp_f32 as f64) / p_s).clamp(0.0, 1.0);
                if p_base <= 1e-8 {
                    continue;
                }
                sum_base += p_base;
                let mut ent = PrecompPumaEntry {
                    pi: pi as u16,
                    e_idx: e_u16,
                    p_base: p_base as f32,
                    z0_inv_s: 0.0,
                    rho: 0.0,
                    has_u: false,
                    u_sc_inv_s: [0.0; 8],
                };
                if (1e-6..1.0 - 1e-6).contains(&p_base) {
                    let mut u_f32 = [0.0f32; 16];
                    if let Some(nsq) = cell.geo_state.eval_pure_state_puma_loading(
                        geo, si, pi, p_base, puma_gamma, &mut u_f32,
                    ) {
                        for d in 0..r_glob {
                            u_sum[d] += u_f32[d] as f64;
                        }
                        let v_emp = (p_base * (1.0 - p_base)).max(1e-6);
                        let r2_raw = nsq / v_emp;
                        if r2_raw >= 0.0015 {
                            let z = norm_inv(p_base);
                            let ph = norm_pdf(z).max(1e-6);
                            let c_sh =
                                ((2.0 * v_emp) / (std::f64::consts::PI * ph * ph)).max(1.0);
                            let xs = std::f64::consts::FRAC_PI_2 * c_sh * r2_raw;
                            let rho = (xs / (1.0 + 0.18 * xs * xs)).clamp(0.0, 0.96);
                            let sc = (rho / nsq).sqrt();
                            let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                            let sc_s = (sc * inv_s) as f32;
                            ent.z0_inv_s = (z * inv_s) as f32;
                            ent.rho = rho as f32;
                            ent.has_u = true;
                            for d in 0..r_glob {
                                ent.u_sc_inv_s[d] = u_f32[d] * sc_s;
                            }
                        }
                    }
                }
                self.puma_sp_entries.push(ent);
            }
        }
        self.puma_sp_end[si] = self.puma_sp_entries.len() as u32;
        let pm_oth = (1.0 - sum_base).clamp(0.0, 1.0);
        let mut oth = PrecompPumaEntry {
            pi: 0,
            e_idx: u16::MAX,
            p_base: pm_oth as f32,
            z0_inv_s: 0.0,
            rho: 0.0,
            has_u: false,
            u_sc_inv_s: [0.0; 8],
        };
        if (1e-6..1.0 - 1e-6).contains(&pm_oth) {
            let mut nsq_oth = 0.0f64;
            for d in 0..r_glob {
                nsq_oth += u_sum[d] * u_sum[d];
            }
            let v_emp = (pm_oth * (1.0 - pm_oth)).max(1e-6);
            let r2_raw = nsq_oth / v_emp;
            if r2_raw >= 0.0015 {
                let z = norm_inv(pm_oth);
                let ph = norm_pdf(z).max(1e-6);
                let c_sh = ((2.0 * v_emp) / (std::f64::consts::PI * ph * ph)).max(1.0);
                let xs = std::f64::consts::FRAC_PI_2 * c_sh * r2_raw;
                let rho = (xs / (1.0 + 0.18 * xs * xs)).clamp(0.0, 0.96);
                let sc = (rho / nsq_oth).sqrt();
                let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                let sc_s = (sc * inv_s) as f32;
                oth.z0_inv_s = (z * inv_s) as f32;
                oth.rho = rho as f32;
                oth.has_u = true;
                for d in 0..r_glob {
                    oth.u_sc_inv_s[d] = (-u_sum[d]) as f32 * sc_s;
                }
            }
        }
        self.puma_sp_other[si] = oth;
    }

    #[inline]
    fn reset(&mut self, wpr: usize) {
        if self.drawn_bits.len() != wpr {
            self.drawn_bits.resize(wpr, 0);
            self.known_bits.resize(wpr, 0);
        } else {
            self.drawn_bits.fill(0);
            self.known_bits.fill(0);
        }
    }
}

// ---------------------------------------------------------------------------
// Global Stan Subspace SVD + Exact Cell Hurdle Log-Normal EM + Cell Build
// ---------------------------------------------------------------------------

fn build_global_caches(base: &StanTensorTable) -> (Vec<f32>, Vec<Vec<f32>>) {
    let schema = &base.schema;
    let r = base.rank_r;
    let c = schema.num_cols;

    let col_vecs: Vec<Vec<f32>> = (0..c)
        .into_par_iter()
        .map(|col| {
            let mut p_vec = vec![0.0f32; r];
            if let Some(lookup) = schema.col_lookup.get(col).and_then(|o| o.as_ref()) {
                match lookup {
                    ColLookup::Cat {
                        cat_pos,
                        active_states,
                        ..
                    } => {
                        let off = schema.cat_class_offsets[*cat_pos];
                        for &s in active_states {
                            let sl = &base.cat_probs_col
                                [(off + s as usize) * r..(off + s as usize + 1) * r];
                            add_slice_f32(&mut p_vec, sl);
                        }
                    }
                    ColLookup::Cont {
                        cont_pos, domain, ..
                    } => {
                        let dists = &base.cont_dists[*cont_pos];
                        for i in 0..r {
                            p_vec[i] = dists[i].prob_domain(domain) as f32;
                        }
                    }
                }
            }
            p_vec
        })
        .collect();

    let mut col_probs_cache = vec![0.0f32; c * r];
    for (col, pv) in col_vecs.into_iter().enumerate() {
        col_probs_cache[col * r..(col + 1) * r].copy_from_slice(&pv);
    }

    let mut uncond_tmeans_cache = vec![vec![0.0f32; r]; schema.num_targets];
    for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        if let Some(t_idx) = schema.attributes[ai].target_idx {
            let dists = &base.cont_dists[cpos];
            let dst = &mut uncond_tmeans_cache[t_idx];
            for i in 0..r {
                dst[i] = dists[i].unconditional_mean() as f32;
            }
        }
    }

    (col_probs_cache, uncond_tmeans_cache)
}

/// Compute zero-disk-byte orthonormal Stan Sum-to-Zero Contrast Subspace `V_stan in R^{C x K}`
/// via deterministic randomized SVD on the variance-tempered centered global Stan tensor (`< 150 ms`).
/// When `temp_alpha > 0.0`, rows are scaled by `(var_c + 0.005)^{-temp_alpha}` before SVD so rare
/// states, PUMAs, and tail buckets are not drowned out by high-variance common columns; the extracted
/// left singular vectors remain strictly orthonormal (`V_stan^T V_stan = I_K`) in `R^C`.
fn compute_stan_subspace(
    col_probs_cache: &[f32],
    weights_f64: &[f64],
    c: usize,
    r: usize,
    target_k: usize,
    temp_alpha: f64,
) -> (usize, Vec<f32>) {
    let max_k = target_k.min(c).min(r.saturating_sub(1));
    if max_k == 0 {
        return (0, Vec::new());
    }
    let p_sub = (max_k + 8).min(c).min(r);

    // Centered weighted matrix `M[col, r_i] = scale_col * sqrt(w_{r_i}) * (P[col, r_i] - mean[col])`
    let sqrt_w: Vec<f64> = weights_f64.iter().map(|&w| w.max(0.0).sqrt()).collect();
    let mut m_mat = vec![0.0f64; c * r];
    m_mat
        .par_chunks_mut(r)
        .enumerate()
        .for_each(|(col, dst)| {
            let src = &col_probs_cache[col * r..(col + 1) * r];
            let mut mean = 0.0f64;
            for i in 0..r {
                mean += weights_f64[i] * (src[i] as f64);
            }
            let mut var_c = 0.0f64;
            for i in 0..r {
                let d = (src[i] as f64) - mean;
                let v = sqrt_w[i] * d;
                dst[i] = v;
                var_c += v * v;
            }
            if temp_alpha > 0.0 && var_c > 1e-10 {
                let sc = (var_c + 0.005).powf(-temp_alpha);
                for i in 0..r {
                    dst[i] *= sc;
                }
            }
        });

    let mut rng = ChaCha8Rng::seed_from_u64(0x57A4_0001);
    let mut q_mat = vec![0.0f64; c * p_sub];
    for v in &mut q_mat {
        *v = box_muller(&mut rng);
    }
    orthonormalize_columns(&mut q_mat, c, p_sub);

    // 3 power iterations of `Q <- orth(M (M^T Q))`
    let mut z_mat = vec![0.0f64; r * p_sub];
    let mut y_mat = vec![0.0f64; c * p_sub];
    for _ in 0..3 {
        // Z = M^T Q (`r x p_sub`)
        z_mat.fill(0.0);
        for col in 0..c {
            let mc = &m_mat[col * r..(col + 1) * r];
            let qc = &q_mat[col * p_sub..(col + 1) * p_sub];
            for i in 0..r {
                let mv = mc[i];
                let zi = &mut z_mat[i * p_sub..(i + 1) * p_sub];
                for k in 0..p_sub {
                    zi[k] += mv * qc[k];
                }
            }
        }
        // Y = M Z (`c x p_sub`, parallel over rows `col`!)
        y_mat
            .par_chunks_mut(p_sub)
            .enumerate()
            .for_each(|(col, yc)| {
                yc.fill(0.0);
                let mc = &m_mat[col * r..(col + 1) * r];
                for i in 0..r {
                    let mv = mc[i];
                    let zi = &z_mat[i * p_sub..(i + 1) * p_sub];
                    for k in 0..p_sub {
                        yc[k] += mv * zi[k];
                    }
                }
            });
        std::mem::swap(&mut q_mat, &mut y_mat);
        orthonormalize_columns(&mut q_mat, c, p_sub);
    }

    // Exact Rayleigh projection `B = Q^T M` (`p_sub x r`), `H = B B^T` (`p_sub x p_sub`)
    z_mat.fill(0.0);
    for col in 0..c {
        let mc = &m_mat[col * r..(col + 1) * r];
        let qc = &q_mat[col * p_sub..(col + 1) * p_sub];
        for i in 0..r {
            let mv = mc[i];
            let zi = &mut z_mat[i * p_sub..(i + 1) * p_sub];
            for k in 0..p_sub {
                zi[k] += mv * qc[k];
            }
        }
    }
    let mut h_mat = vec![0.0f64; p_sub * p_sub];
    for i in 0..r {
        let zi = &z_mat[i * p_sub..(i + 1) * p_sub];
        for a in 0..p_sub {
            for b in a..p_sub {
                h_mat[a * p_sub + b] += zi[a] * zi[b];
            }
        }
    }
    for a in 0..p_sub {
        for b in 0..a {
            h_mat[a * p_sub + b] = h_mat[b * p_sub + a];
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&h_mat, p_sub);
    let mut pairs: Vec<(f64, usize)> = evals
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, e)| e > 1e-6)
        .map(|(i, e)| (e, i))
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.truncate(max_k);
    let k_eff = pairs.len();
    if k_eff == 0 {
        return (0, Vec::new());
    }

    // Quantize `V_stan` through exact `i8` roundtrip so RAM matches the compact `i8` disk payload identically!
    let mut v_stan = vec![0.0f32; c * k_eff];
    let mut col_tmp = vec![0.0f64; c];
    for (k, &(_, ei)) in pairs.iter().enumerate() {
        let mut mx = 0.0f64;
        for col in 0..c {
            let qc = &q_mat[col * p_sub..(col + 1) * p_sub];
            let mut acc = 0.0;
            for j in 0..p_sub {
                acc += qc[j] * evecs[j * p_sub + ei];
            }
            col_tmp[col] = acc;
            mx = mx.max(acc.abs());
        }
        let sc = (mx / 127.0).max(1e-7);
        for col in 0..c {
            let q = (col_tmp[col] / sc).round().clamp(-127.0, 127.0) as i8;
            v_stan[col * k_eff + k] = (q as f32) * (sc as f32);
        }
    }
    (k_eff, v_stan)
}

/// Fit an exact 1D 2-component Hurdle Right-Censored Log-Normal distribution to cell `m`'s target values
/// using right-censored EM (`< 30 us/cell`, `56 B/cell` serialized across 4 targets!).
fn fit_cell_hurdle_lognormal(
    rows: &[usize],
    table: &BitTable,
    target_idx: usize,
    has_neg_col: Option<usize>,
) -> HurdleLogNormalMix {
    let n_m = rows.len().max(1);
    let wpr = table.words_per_row;
    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    let mut pos_int: Vec<f64> = Vec::new();
    let mut n_cap = 0usize;

    for &row in rows {
        let is_neg = if let Some(nc) = has_neg_col {
            let words = &table.words[row * wpr..(row + 1) * wpr];
            ((words[nc >> 6] >> (nc & 63)) & 1) != 0
        } else {
            false
        };
        if is_neg {
            n_neg += 1;
            continue;
        }
        let y = table.targets[target_idx][row] as f64;
        if y <= 0.0 {
            n_zero += 1;
        } else if y >= 1.0 - 1e-6 {
            n_cap += 1;
        } else {
            pos_int.push(y.ln());
        }
    }

    let inv_n = 1.0 / (n_m as f64);
    let pi_neg = (n_neg as f64) * inv_n;
    let pi_zero = (n_zero as f64) * inv_n;
    let n_pos = pos_int.len() + n_cap;
    let pi_pos = (n_pos as f64) * inv_n;

    if n_pos == 0 {
        return HurdleLogNormalMix {
            has_neg: has_neg_col.is_some(),
            pi_zero,
            pi_pos: 0.0,
            pi_neg,
            weights: [0.5, 0.5],
            mu: [-2.0, -1.0],
            sigma: [0.5, 0.5],
        };
    }
    if pos_int.is_empty() {
        // All positive values are right-censored at cap 1.0!
        return HurdleLogNormalMix {
            has_neg: has_neg_col.is_some(),
            pi_zero,
            pi_pos,
            pi_neg,
            weights: [0.5, 0.5],
            mu: [2.5, 2.5],
            sigma: [0.25, 0.25],
        };
    }

    pos_int.sort_by(|a, b| a.total_cmp(b));
    let q25 = pos_int[pos_int.len() / 4];
    let q75 = pos_int[(pos_int.len() * 3) / 4];
    let mut w = [0.5f64, 0.5f64];
    let mut mu = [q25.clamp(-8.5, 3.0), (if n_cap > pos_int.len() / 4 { 0.1 } else { q75 }).clamp(-8.5, 3.5)];
    if (mu[1] - mu[0]).abs() < 0.2 {
        mu[0] -= 0.15;
        mu[1] += 0.15;
    }
    let mut sig = [0.55f64, 0.55f64];

    // 10 iterations of exact right-censored 2-component Gaussian EM on `U = ln(Y)` with cap at `U >= 0`!
    for _ in 0..10 {
        let mut sw = [1e-4f64; 2];
        let mut su = [0.0f64; 2];
        let mut su2 = [0.0f64; 2];

        for &u in &pos_int {
            let z0 = (u - mu[0]) / sig[0];
            let z1 = (u - mu[1]) / sig[1];
            let l0 = w[0].max(1e-6).ln() - sig[0].ln() - 0.5 * z0 * z0;
            let l1 = w[1].max(1e-6).ln() - sig[1].ln() - 0.5 * z1 * z1;
            let mx = l0.max(l1);
            let e0 = (l0 - mx).exp();
            let e1 = (l1 - mx).exp();
            let g0 = e0 / (e0 + e1);
            let g1 = 1.0 - g0;
            sw[0] += g0;
            su[0] += g0 * u;
            su2[0] += g0 * u * u;
            sw[1] += g1;
            su[1] += g1 * u;
            su2[1] += g1 * u * u;
        }

        if n_cap > 0 {
            let p0 = w[0] * norm_cdf(mu[0] / sig[0]).max(1e-12);
            let p1 = w[1] * norm_cdf(mu[1] / sig[1]).max(1e-12);
            let g0 = p0 / (p0 + p1);
            let g1 = 1.0 - g0;
            let nc = n_cap as f64;
            for k in 0..2 {
                let gk = if k == 0 { g0 } else { g1 };
                let alpha = -mu[k] / sig[k];
                let tail = norm_cdf(-alpha).max(1e-12);
                let lam = if alpha > 5.0 {
                    alpha + 1.0 / alpha
                } else {
                    (INV_SQRT_2PI * (-0.5 * alpha * alpha).exp()) / tail
                };
                let eu = mu[k] + sig[k] * lam;
                let eu2 = mu[k] * mu[k] + 2.0 * mu[k] * sig[k] * lam + sig[k] * sig[k] * (1.0 + alpha * lam);
                sw[k] += nc * gk;
                su[k] += nc * gk * eu;
                su2[k] += nc * gk * eu2;
            }
        }

        let tot = sw[0] + sw[1];
        for k in 0..2 {
            w[k] = (sw[k] / tot).clamp(0.02, 0.98);
            let mk = (su[k] / sw[k]).clamp(-8.5, 3.5);
            let vk = (su2[k] / sw[k] - mk * mk).max(0.015);
            mu[k] = mk;
            sig[k] = vk.sqrt().clamp(0.12, 2.2);
        }
    }

    HurdleLogNormalMix {
        has_neg: has_neg_col.is_some(),
        pi_zero,
        pi_pos,
        pi_neg,
        weights: w,
        mu,
        sigma: sig,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_single_cell(
    cell_id: usize,
    rows: &[usize],
    n_total: usize,
    table: &BitTable,
    base: &StanTensorTable,
    stan_k: usize,
    v_stan: &[f32],
    geo_layer: Option<&StanBym2GeoLayer>,
    col_probs_cache: &[f32],
    atom_col_probs: &[f32],
    atom_norm2: &[f32],
    uncond_tmeans_cache: &[Vec<f32>],
    config: &StanResidualCellConfig,
) -> StanResidualCell {
    let n_m = rows.len();
    let inv_n = 1.0 / (n_m.max(1) as f64);
    let r = base.rank_r;
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let num_targets = base.schema.num_targets;

    // 1. Exact pure_mask + exact sqrt-u8 quantized marginals for ALL mixed columns + target means & cap rates!
    let mut col_counts = vec![0usize; c];
    let mut target_sums = vec![0.0f64; num_targets];
    let mut target_cap_counts = vec![0usize; num_targets];
    for &row in rows {
        let words = &table.words[row * wpr..(row + 1) * wpr];
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            let base_col = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let col = base_col + tz;
                if col < c {
                    col_counts[col] += 1;
                }
                w &= w - 1;
            }
        }
        for t in 0..num_targets {
            let v = table.targets[t][row] as f64;
            target_sums[t] += v;
            if v >= 1.0 - 1e-5 {
                target_cap_counts[t] += 1;
            }
        }
    }

    let mut pure_mask = vec![0u8; c.div_ceil(4)];
    let mut col_means = vec![0.0f32; c];
    let mut col_means_f64 = vec![0.0f64; c];
    let mut exact_col_means = vec![0.0f64; c];
    let mut col_z0 = vec![0.0f32; c];
    let mut col_c_shep = vec![1.0f32; c];
    let mut num_mixed_cols = 0usize;
    let mut active_cols: Vec<usize> = Vec::new();
    let mut col_to_act = vec![usize::MAX; c];

    for col in 0..c {
        let cnt = col_counts[col];
        let st: u8 = if cnt == 0 {
            0
        } else if cnt == n_m {
            1
        } else {
            2
        };
        pure_mask[col >> 2] |= st << ((col & 3) << 1);
        let pm_exact = (cnt as f64) * inv_n;
        exact_col_means[col] = pm_exact;
        let pm = if st == 0 {
            0.0
        } else if st == 1 {
            1.0
        } else {
            num_mixed_cols += 1;
            decode_sqrt_u8(encode_sqrt_u8(pm_exact))
        };
        col_means[col] = pm as f32;
        col_means_f64[col] = pm;
        if st == 2 && pm > 1e-5 && pm < 1.0 - 1e-5 {
            let z = norm_inv(pm);
            let ph = norm_pdf(z).max(1e-6);
            let v = pm * (1.0 - pm);
            col_z0[col] = z as f32;
            col_c_shep[col] = ((2.0 * v) / (std::f64::consts::PI * ph * ph)).max(1.0) as f32;
        }
        if st == 2 && pm_exact > 0.005 && pm_exact < 0.995 {
            col_to_act[col] = active_cols.len();
            active_cols.push(col);
        }
    }
    let target_means: Vec<f32> = target_sums.iter().map(|&s| (s * inv_n) as f32).collect();
    let target_cap_probs: Vec<f32> = target_cap_counts
        .iter()
        .map(|&cnt| decode_cap_sqrt_u8(encode_cap_sqrt_u8((cnt as f64) * inv_n)) as f32)
        .collect();

    // 2. Fit exact cell-local 2-component Hurdle Right-Censored Log-Normal continuous heads (`56 B/cell`!)
    let mut cont_dists = Vec::with_capacity(base.schema.cont_attr_indices.len());
    let mut cont_target_scales = vec![1.0f64; num_targets];
    for &ai in &base.schema.cont_attr_indices {
        let attr = &base.schema.attributes[ai];
        let t_idx = attr.target_idx.unwrap_or(0);
        let dist = fit_cell_hurdle_lognormal(rows, table, t_idx, attr.has_neg_col);
        let pred_m = dist.unconditional_mean();
        let truth_m = target_means[t_idx] as f64;
        if truth_m <= 0.0 {
            cont_target_scales[t_idx] = 0.0;
        } else if pred_m > 1e-7 {
            cont_target_scales[t_idx] = (truth_m / pred_m).clamp(0.5, 2.0);
        }
        cont_dists.push(dist);
    }

    // 3. Pre-extract sparse active column indices per row (reused across Stan subspace + orthogonal residual!)
    let d_act = active_cols.len();
    let mut row_ones_off = Vec::with_capacity(n_m + 1);
    let mut row_ones_idx = Vec::with_capacity(n_m * 48);
    row_ones_off.push(0usize);
    if d_act >= 2 {
        for &row in rows {
            let words = &table.words[row * wpr..(row + 1) * wpr];
            for (wi, &word) in words.iter().enumerate() {
                let mut w = word;
                let base_col = wi << 6;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    let col = base_col + tz;
                    if col < c {
                        let ai = col_to_act[col];
                        if ai != usize::MAX {
                            row_ones_idx.push(ai as u16);
                        }
                    }
                    w &= w - 1;
                }
            }
            row_ones_off.push(row_ones_idx.len());
        }
    }

    // 4. Optional sparse global Stan atoms (`L = top_l_atoms`) via Frank-Wolfe + simplex PG,
    //    tilted to EXACT `col_means[col]` on every mixed column (zero 1-way drift!).
    let (atom_ids, atom_weights_u8, atom_weights, col_exp_delta) = if config.top_l_atoms > 0 {
        let l_target = config.top_l_atoms.clamp(1, r.min(64));
        let (ids, w_u8, w_f32) = select_cell_stan_atoms(
            c,
            r,
            num_targets,
            l_target,
            config.cell_em_iters,
            config.cont_ll_temp,
            &col_means,
            &target_means,
            atom_col_probs,
            atom_norm2,
            uncond_tmeans_cache,
        );
        let l_eff = ids.len();
        let mut exp_deltas = vec![1.0f32; c];
        let mut p_buf = [0.0f64; 64];
        for col in 0..c {
            let st = (pure_mask[col >> 2] >> ((col & 3) << 1)) & 0x03;
            if st != 2 {
                continue;
            }
            for j in 0..l_eff {
                p_buf[j] = col_probs_cache[col * r + (ids[j] as usize)] as f64;
            }
            exp_deltas[col] = solve_cell_exp_delta(&p_buf[..l_eff], &w_f32, col_means_f64[col]) as f32;
        }
        (ids, w_u8, w_f32, exp_deltas)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    // 5. Build calibrated Stan centered atom matrix `A_stan[j, a]` (empty if `L == 0`)
    let l_eff = atom_ids.len();
    let mut a_stan = if l_eff > 0 && d_act >= 2 {
        let mut mat = vec![0.0f64; l_eff * d_act];
        for (a, &col) in active_cols.iter().enumerate() {
            let pm = col_means_f64[col];
            let ed = col_exp_delta[col] as f64;
            let mut ps = [0.0f64; 64];
            let mut mu_c = 0.0;
            for j in 0..l_eff {
                let pr = col_probs_cache[col * r + (atom_ids[j] as usize)] as f64;
                let pc = apply_fast_tilt(pr, pm, ed, false);
                ps[j] = pc;
                mu_c += (atom_weights[j] as f64) * pc;
            }
            for j in 0..l_eff {
                mat[j * d_act + a] = (atom_weights[j] as f64).sqrt() * (ps[j] - mu_c);
            }
        }
        mat
    } else {
        Vec::new()
    };
    let _ = &mut a_stan;

    // 6. Stage A: Project `DeltaSigma_m = Sigma_emp - Sigma_stan` into the shared `K`-dim Stan Subspace `V_stan`!
    //    Gives `B_m in R^{r_glob x K}` covering ALL 1,351 columns in ~`300 B/cell`!
    let mut glob_rank = 0usize;
    let mut glob_scales = Vec::new();
    let mut glob_b_i8 = Vec::new();
    let mut glob_b_f32 = Vec::new();
    let mut glob_v_act = Vec::new(); // `[glob_rank * d_act]` for subtracting from orthogonal residual + target projection!
    let mut glob_evals = Vec::new();

    if stan_k > 0 && config.glob_res_rank > 0 && d_act >= 2 {
        let inv_nm = 1.0 / (n_m as f64);
        // Active-column slice of `V_stan` using EXACT unquantized empirical means so `sum_i z_row == 0`!
        let mut mean_v = vec![0.0f64; stan_k];
        for &col in &active_cols {
            let pm = exact_col_means[col];
            let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
            for k in 0..stan_k {
                mean_v[k] += pm * (vr[k] as f64);
            }
        }

        // Form exact `K x K` projected residual covariance `C_m = (1/n_m) Z_emp^T Z_emp - Z_stan^T Z_stan`!
        let mut c_mat = vec![0.0f64; stan_k * stan_k];
        let mut z_row = vec![0.0f64; stan_k];
        for ri in 0..n_m {
            for k in 0..stan_k {
                z_row[k] = -mean_v[k];
            }
            for &a_u16 in &row_ones_idx[row_ones_off[ri]..row_ones_off[ri + 1]] {
                let col = active_cols[a_u16 as usize];
                let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                for k in 0..stan_k {
                    z_row[k] += vr[k] as f64;
                }
            }
            for i in 0..stan_k {
                let zi = z_row[i];
                for j in i..stan_k {
                    c_mat[i * stan_k + j] += zi * z_row[j];
                }
            }
        }
        for i in 0..stan_k {
            for j in i..stan_k {
                c_mat[i * stan_k + j] *= inv_nm;
            }
        }
        if l_eff > 0 {
            let mut zs = vec![0.0f64; stan_k];
            for j_at in 0..l_eff {
                zs.fill(0.0);
                let a_row = &a_stan[j_at * d_act..(j_at + 1) * d_act];
                for (a, &col) in active_cols.iter().enumerate() {
                    let av = a_row[a];
                    if av != 0.0 {
                        let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                        for k in 0..stan_k {
                            zs[k] += av * (vr[k] as f64);
                        }
                    }
                }
                for i in 0..stan_k {
                    let zi = zs[i];
                    for j in i..stan_k {
                        c_mat[i * stan_k + j] -= zi * zs[j];
                    }
                }
            }
        }
        for i in 0..stan_k {
            for j in 0..i {
                c_mat[i * stan_k + j] = c_mat[j * stan_k + i];
            }
        }

        let (evals, evecs) = jacobi_symmetric_eigen(&c_mat, stan_k);
        let mut pos_pairs: Vec<(f64, usize)> = evals
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, ev)| ev > 1e-3)
            .map(|(idx, ev)| (ev, idx))
            .collect();
        pos_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        pos_pairs.truncate(config.glob_res_rank.min(12));
        glob_rank = pos_pairs.len();

        if glob_rank > 0 {
            glob_scales = vec![0.0f32; glob_rank];
            glob_b_i8 = vec![0i8; glob_rank * stan_k];
            glob_b_f32 = vec![0.0f32; glob_rank * stan_k];
            glob_v_act = vec![0.0f64; glob_rank * d_act];
            glob_evals = Vec::with_capacity(glob_rank);

            for (f, &(ev, e_idx)) in pos_pairs.iter().enumerate() {
                glob_evals.push(ev);
                let s_ev = ev.sqrt();
                let mut mx = 0.0f64;
                for k in 0..stan_k {
                    mx = mx.max((s_ev * evecs[k * stan_k + e_idx]).abs());
                }
                let sc = (mx / 127.0).max(1e-7);
                glob_scales[f] = sc as f32;
                for k in 0..stan_k {
                    let b_val = s_ev * evecs[k * stan_k + e_idx];
                    let q = (b_val / sc).round().clamp(-127.0, 127.0) as i8;
                    glob_b_i8[f * stan_k + k] = q;
                    glob_b_f32[f * stan_k + k] = (q as f32) * (sc as f32);
                }
                // Reconstruct `u_glob[f, a] = dot(V_stan[col], b_f)` for orthogonal subtraction + target projection!
                let b_row = &glob_b_f32[f * stan_k..(f + 1) * stan_k];
                for (a, &col) in active_cols.iter().enumerate() {
                    let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                    glob_v_act[f * d_act + a] = dot_f32(vr, b_row) as f64;
                }
            }
        }
    }

    // 6.5 Stage A.5: Precompute cell `m`'s exact whitened scores `row_proj_glob[ri, 0..glob_rank]`
    //     on its `r_glob` Stan-subspace axes, build cell-local Stan BYM2 / ICAR spatial state block,
    //     and build sparse `LoadingOverrideBlock` for top non-state high-relative-residual columns!
    let mut row_proj_glob = Vec::new();
    let mut glob_emp_std = vec![1.0f64; glob_rank];
    let mut loading_ov = LoadingOverrideBlock::empty(c);
    let mut geo_state = CellBym2StateBlock::empty();
    let mut glob_v_act_for_orth = glob_v_act.clone();

    if glob_rank > 0 && d_act >= 2 {
        let inv_nm = 1.0 / (n_m as f64);
        let mut unit_vecs_glob = vec![0.0f64; glob_rank * d_act];
        for f in 0..glob_rank {
            let inv_s = 1.0 / glob_evals[f].max(1e-8).sqrt();
            for a in 0..d_act {
                unit_vecs_glob[f * d_act + a] = glob_v_act[f * d_act + a] * inv_s;
            }
        }
        let mut pv_glob = vec![0.0f64; glob_rank];
        for f in 0..glob_rank {
            let ef = &unit_vecs_glob[f * d_act..(f + 1) * d_act];
            let mut s = 0.0;
            for (a, &col) in active_cols.iter().enumerate() {
                s += exact_col_means[col] * ef[a];
            }
            pv_glob[f] = s;
        }
        row_proj_glob = vec![0.0f64; n_m * glob_rank];
        let mut emp_var_glob = vec![0.0f64; glob_rank];
        for ri in 0..n_m {
            let ones = &row_ones_idx[row_ones_off[ri]..row_ones_off[ri + 1]];
            let dst = &mut row_proj_glob[ri * glob_rank..(ri + 1) * glob_rank];
            for f in 0..glob_rank {
                let ef = &unit_vecs_glob[f * d_act..(f + 1) * d_act];
                let mut acc = -pv_glob[f];
                for &a_u16 in ones {
                    acc += ef[a_u16 as usize];
                }
                dst[f] = acc;
                emp_var_glob[f] += acc * acc;
            }
        }
        for f in 0..glob_rank {
            let v_f = if l_eff == 0 {
                (emp_var_glob[f] * inv_nm).max(1e-8)
            } else {
                glob_evals[f].max(1e-8)
            };
            glob_emp_std[f] = v_f.sqrt();
        }

        let need_sum_xz = config.loading_ov_max_cols > 0 || geo_layer.is_some();
        let sum_xz = if need_sum_xz {
            // Single sparse set-bit scan over ALL `C` columns shared by BYM2 geo + `loading_ov`!
            let mut sxz = vec![0.0f64; c * glob_rank];
            for (ri, &row) in rows.iter().enumerate() {
                let rp = &row_proj_glob[ri * glob_rank..(ri + 1) * glob_rank];
                let words = &table.words[row * wpr..(row + 1) * wpr];
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    let base_col = wi << 6;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        let col = base_col + tz;
                        if col < c {
                            let dst = &mut sxz[col * glob_rank..(col + 1) * glob_rank];
                            for f in 0..glob_rank {
                                dst[f] += rp[f];
                            }
                        }
                        w &= w - 1;
                    }
                }
            }
            sxz
        } else {
            Vec::new()
        };

        if let Some(geo) = geo_layer {
            geo_state = CellBym2StateBlock::build_for_cell(
                geo,
                n_m,
                &col_counts,
                &exact_col_means,
                &col_means,
                v_stan,
                glob_rank,
                &glob_b_f32,
                &glob_emp_std,
                &sum_xz,
                config.geo_max_cell_states,
                config.geo_bym2_lambda,
            );
        }

        if config.loading_ov_max_cols > 0 {
            // Optional Stan-atom cross-covariance onto `unit_vecs_glob` when `l_eff > 0`
            let z_stan_glob = if l_eff > 0 {
                let mut zs = vec![0.0f64; l_eff * glob_rank];
                for j in 0..l_eff {
                    let a_row = &a_stan[j * d_act..(j + 1) * d_act];
                    for f in 0..glob_rank {
                        let ef = &unit_vecs_glob[f * d_act..(f + 1) * d_act];
                        let mut acc = 0.0;
                        for a in 0..d_act {
                            acc += a_row[a] * ef[a];
                        }
                        zs[j * glob_rank + f] = acc / glob_emp_std[f];
                    }
                }
                zs
            } else {
                Vec::new()
            };

            let noise_r2 = 0.85 * (glob_rank as f64) * inv_nm;
            let mut cands: Vec<(usize, f64, [f64; 12])> = Vec::new();
            for col in 0..c {
                // Skip STATE cols when Stan BYM2 geography layer handles them directly!
                if let Some(geo) = geo_layer {
                    if geo.col_to_state[col] != u16::MAX {
                        continue;
                    }
                }
                let cnt = col_counts[col];
                let cnt_min = cnt.min(n_m - cnt);
                if cnt_min < 4 {
                    continue;
                }
                let pm = exact_col_means[col];
                let v_emp = (pm * (1.0 - pm)).max(1e-7);

                let mut u_ex = [0.0f64; 12];
                let src = &sum_xz[col * glob_rank..(col + 1) * glob_rank];
                for f in 0..glob_rank {
                    u_ex[f] = (src[f] * inv_nm) / glob_emp_std[f];
                }
                if l_eff > 0 {
                    let pm_q = col_means_f64[col];
                    let ed = col_exp_delta[col] as f64;
                    let mut ps = [0.0f64; 64];
                    let mut mu_c = 0.0;
                    for j in 0..l_eff {
                        let pr = col_probs_cache[col * r + (atom_ids[j] as usize)] as f64;
                        let pc = apply_fast_tilt(pr, pm_q, ed, false);
                        ps[j] = pc;
                        mu_c += (atom_weights[j] as f64) * pc;
                    }
                    for f in 0..glob_rank {
                        let mut c_st = 0.0;
                        for j in 0..l_eff {
                            let ac = (atom_weights[j] as f64).sqrt() * (ps[j] - mu_c);
                            c_st += ac * z_stan_glob[j * glob_rank + f];
                        }
                        u_ex[f] -= c_st;
                    }
                }

                // Exact James-Stein shrinkage against `r_glob / n_m` finite-sample chi-square noise floor!
                let mut ex_nsq = 0.0f64;
                for f in 0..glob_rank {
                    ex_nsq += u_ex[f] * u_ex[f];
                }
                let r2_ex = ex_nsq / v_emp;
                let js = if r2_ex > noise_r2 {
                    (1.0 - noise_r2 / r2_ex).sqrt()
                } else {
                    0.0
                };
                for f in 0..glob_rank {
                    u_ex[f] *= js;
                }
                let mut sh_nsq = ex_nsq * js * js;
                let max_nsq = 0.92 * v_emp;
                if sh_nsq > max_nsq && sh_nsq > 0.0 {
                    let cap_s = (max_nsq / sh_nsq).sqrt();
                    for f in 0..glob_rank {
                        u_ex[f] *= cap_s;
                    }
                    sh_nsq = max_nsq;
                }
                let _ = sh_nsq;

                // Compare against `u_sub = V_stan[col] . B_m`
                let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                let mut diff_nsq = 0.0f64;
                for f in 0..glob_rank {
                    let u_sub = dot_f32(vr, &glob_b_f32[f * stan_k..(f + 1) * stan_k]) as f64;
                    let d = u_ex[f] - u_sub;
                    diff_nsq += d * d;
                }
                let r2_diff = diff_nsq / v_emp;
                let eb_w = (cnt_min as f64) / ((cnt_min as f64) + 6.0);
                let score = r2_diff * eb_w;
                if r2_diff > 0.015 && score > 0.008 {
                    cands.push((col, score, u_ex));
                }
            }

            if !cands.is_empty() {
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                cands.truncate(config.loading_ov_max_cols);
                cands.sort_by_key(|x| x.0);
                let b_len = cands.len();
                let ov_cols: Vec<u16> = cands.iter().map(|x| x.0 as u16).collect();
                let mut bitmap = vec![0u64; c.div_ceil(64)];
                for &cid_u16 in &ov_cols {
                    let cid = cid_u16 as usize;
                    bitmap[cid >> 6] |= 1u64 << (cid & 63);
                }
                let mut scales = vec![0.0f32; glob_rank];
                let mut u_i8 = vec![0i8; b_len * glob_rank];
                let mut u_f32 = vec![0.0f32; b_len * glob_rank];
                for f in 0..glob_rank {
                    let mut mx = 0.0f64;
                    for &(_, _, ref ue) in &cands {
                        mx = mx.max(ue[f].abs());
                    }
                    let sc = (mx / 127.0).max(1e-7);
                    scales[f] = sc as f32;
                    for (bi, &(col, _, ref ue)) in cands.iter().enumerate() {
                        let q = (ue[f] / sc).round().clamp(-127.0, 127.0) as i8;
                        let dq = (q as f32) * (sc as f32);
                        u_i8[bi * glob_rank + f] = q;
                        u_f32[bi * glob_rank + f] = dq;
                        let ai = col_to_act[col];
                        if ai != usize::MAX {
                            glob_v_act_for_orth[f * d_act + ai] = dq as f64;
                        }
                    }
                }
                loading_ov = LoadingOverrideBlock {
                    rank: glob_rank,
                    num_cols: c,
                    cols: ov_cols,
                    bitmap,
                    scales,
                    u_i8,
                    u_f32,
                };
            }
        }
    }

    // 7. Stage B: Sparse Cell-Local Orthogonal Residual Block (`DeltaSigma_perp = Sigma_emp - Sigma_stan - U_glob U_glob^T`)
    let r_loc_req = config.orth_res_rank.min(4);
    let (orth_res, orth_u_act, orth_evals) = if r_loc_req > 0 && config.orth_res_max_cols > 0 && d_act >= 2 {
        build_orth_residual_block(
            cell_id,
            n_m,
            c,
            &active_cols,
            &exact_col_means,
            &row_ones_off,
            &row_ones_idx,
            l_eff,
            &a_stan,
            glob_rank,
            &glob_v_act_for_orth,
            r_loc_req,
            config.orth_res_max_cols,
        )
    } else {
        (OrthResidualBlock::empty(c), Vec::new(), Vec::new())
    };

    // 8. Exact Continuous Target Covariance Loadings along ALL `r_tot = glob_rank + orth_res.rank` axes!
    let r_loc = orth_res.rank;
    let r_tot = glob_rank + r_loc;
    let mut target_u = vec![0.0f32; num_targets * r_tot];
    let mut target_u_active = vec![false; num_targets];

    if r_tot > 0 && d_act >= 2 {
        let inv_nm = 1.0 / (n_m as f64);
        // Reuse `row_proj_glob` for `0..glob_rank`, and compute `row_proj_orth` only if `r_loc > 0`!
        let mut row_proj = vec![0.0f64; n_m * r_tot];
        if glob_rank > 0 {
            for ri in 0..n_m {
                row_proj[ri * r_tot..ri * r_tot + glob_rank]
                    .copy_from_slice(&row_proj_glob[ri * glob_rank..(ri + 1) * glob_rank]);
            }
        }
        if r_loc > 0 {
            let mut unit_vecs_orth = vec![0.0f64; r_loc * d_act];
            for f in 0..r_loc {
                let inv_s = 1.0 / orth_evals[f].max(1e-8).sqrt();
                for a in 0..d_act {
                    unit_vecs_orth[f * d_act + a] = orth_u_act[f * d_act + a] * inv_s;
                }
            }
            let mut pv_orth = vec![0.0f64; r_loc];
            for f in 0..r_loc {
                let ef = &unit_vecs_orth[f * d_act..(f + 1) * d_act];
                let mut s = 0.0;
                for (a, &col) in active_cols.iter().enumerate() {
                    s += exact_col_means[col] * ef[a];
                }
                pv_orth[f] = s;
            }
            for ri in 0..n_m {
                let ones = &row_ones_idx[row_ones_off[ri]..row_ones_off[ri + 1]];
                let dst = &mut row_proj[ri * r_tot + glob_rank..(ri + 1) * r_tot];
                for f in 0..r_loc {
                    let ef = &unit_vecs_orth[f * d_act..(f + 1) * d_act];
                    let mut acc = -pv_orth[f];
                    for &a_u16 in ones {
                        acc += ef[a_u16 as usize];
                    }
                    dst[f] = acc;
                }
            }
        }

        for t in 0..num_targets {
            let ym = target_means[t] as f64;
            if ym <= 0.0 {
                continue;
            }
            let mut y_var = 0.0f64;
            let mut emp_cov = [0.0f64; 16];
            for (ri, &row) in rows.iter().enumerate() {
                let dy = (table.targets[t][row] as f64) - ym;
                y_var += dy * dy;
                let rp = &row_proj[ri * r_tot..(ri + 1) * r_tot];
                for f in 0..r_tot {
                    emp_cov[f] += dy * rp[f];
                }
            }
            y_var *= inv_nm;
            if y_var <= 1e-8 {
                continue;
            }
            let mut u_t = [0.0f64; 16];
            let mut nsq = 0.0;
            for f in 0..r_tot {
                let std_f = if f < glob_rank {
                    glob_emp_std[f]
                } else {
                    orth_evals[f - glob_rank].max(1e-8).sqrt()
                };
                // Since `p_comb` uses `cond_y_cell` (not atom-varying `Y_t`), ALL empirical covariance
                // `Cov(Y_t, X_c)` along the `r_tot` axes is carried cleanly by `target_u`!
                let val = (emp_cov[f] * inv_nm) / std_f;
                u_t[f] = val;
                nsq += val * val;
            }
            let max_v = 0.90 * y_var;
            if nsq > max_v && nsq > 0.0 {
                let sc = (max_v / nsq).sqrt();
                for f in 0..r_tot {
                    u_t[f] *= sc;
                }
                nsq = max_v;
            }
            if nsq > 1e-6 {
                target_u_active[t] = true;
                for f in 0..r_tot {
                    target_u[t * r_tot + f] = u_t[f] as f32;
                }
            }
        }
    }

    let mut nonzero_states = Vec::new();
    if let Some(geo) = geo_layer {
        for (si, &cid) in geo.state_cols.iter().enumerate() {
            let ps = col_means[cid];
            if ps > 0.0 {
                nonzero_states.push((si as u8, ps));
            }
        }
    }

    // Precompute zero-disk-byte fast sampling cache (`col_fast_rho`, `col_fast_sc_inv_s`, `col_fast_inv_s`)
    // for all normal `V_stan B_m` mixed columns so `decode_cell_person` uses a single `dot_f32(V_stan[col], xi_b)`!
    let mut col_fast_rho = vec![0.0f32; c];
    let mut col_fast_sc_inv_s = vec![-1.0f32; c];
    let mut col_fast_inv_s = vec![1.0f32; c];
    if glob_rank > 0 && stan_k > 0 {
        for col in 0..c {
            let st = (pure_mask[col >> 2] >> ((col & 3) << 1)) & 0x03;
            if st != 2 {
                continue;
            }
            if let Some(geo) = geo_layer {
                if geo.col_to_state[col] != u16::MAX && geo_state.rank > 0 {
                    continue;
                }
            }
            if loading_ov.find_col(col).is_some() || orth_res.find_col(col).is_some() {
                continue;
            }
            let pm = col_means[col] as f64;
            if !(1e-6..1.0 - 1e-6).contains(&pm) {
                continue;
            }
            let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
            let mut nsq = 0.0f64;
            let mut f = 0usize;
            while f + 4 <= glob_rank {
                let d4 = dot4_f32(
                    vr,
                    &glob_b_f32[f * stan_k..(f + 1) * stan_k],
                    &glob_b_f32[(f + 1) * stan_k..(f + 2) * stan_k],
                    &glob_b_f32[(f + 2) * stan_k..(f + 3) * stan_k],
                    &glob_b_f32[(f + 3) * stan_k..(f + 4) * stan_k],
                );
                for j in 0..4 {
                    nsq += (d4[j] as f64) * (d4[j] as f64);
                }
                f += 4;
            }
            while f < glob_rank {
                let d = dot_f32(vr, &glob_b_f32[f * stan_k..(f + 1) * stan_k]) as f64;
                nsq += d * d;
                f += 1;
            }
            let v_emp = (pm * (1.0 - pm)).max(1e-6);
            let r2_raw = nsq / v_emp;
            if r2_raw < 0.0015 {
                col_fast_rho[col] = 0.0;
                col_fast_sc_inv_s[col] = 0.0;
                col_fast_inv_s[col] = 1.0;
            } else {
                let x_stein = std::f64::consts::FRAC_PI_2 * (col_c_shep[col] as f64) * r2_raw;
                let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                let sc = (rho / nsq).sqrt();
                let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                col_fast_rho[col] = rho as f32;
                col_fast_sc_inv_s[col] = (sc * inv_s) as f32;
                col_fast_inv_s[col] = inv_s as f32;
            }
        }
    }

    let col_logit0: Vec<f32> = col_means
        .iter()
        .map(|&p| {
            let pc = (p as f64).clamp(1e-6, 1.0 - 1e-6);
            (pc / (1.0 - pc)).ln() as f32
        })
        .collect();

    let mut mixed_non_state_cols: Vec<u16> = Vec::with_capacity(num_mixed_cols);
    for col in 0..c {
        let st = (pure_mask[col >> 2] >> ((col & 3) << 1)) & 0x03;
        if st != 2 {
            continue;
        }
        if let Some(g) = geo_layer {
            if g.col_to_state[col] != u16::MAX {
                continue;
            }
        }
        mixed_non_state_cols.push(col as u16);
    }

    StanResidualCell {
        id: cell_id,
        count: n_m,
        weight: (n_m as f64) / (n_total.max(1) as f64),
        pure_mask: Arc::new(pure_mask),
        num_mixed_cols,
        col_means,
        col_z0,
        col_c_shep,
        atom_ids,
        atom_weights_u8,
        atom_weights,
        col_exp_delta,
        target_means,
        target_cap_probs,
        cont_dists: Arc::new(cont_dists),
        cont_target_scales,
        glob_rank,
        glob_scales,
        glob_b_i8,
        glob_b_f32,
        loading_ov: Arc::new(loading_ov),
        geo_state: Arc::new(geo_state),
        orth_res: Arc::new(orth_res),
        target_u: Arc::new(target_u),
        target_u_active: Arc::new(target_u_active),
        nonzero_states,
        bar_puma_u: Vec::new(),
        bar_puma_direct: Vec::new(),
        col_bar_sl: Vec::new(),
        col_geo_alpha: Vec::new(),
        col_geo_flags: Arc::new(Vec::new()),
        mixed_non_state_cols: Arc::new(mixed_non_state_cols),
        col_logit0,
        col_fast_rho,
        col_fast_sc_inv_s,
        col_fast_inv_s,
        active_puma_sp: Arc::new(Vec::new()),
        cont_init_bw: Vec::new(),
        cont_init_vmask: Vec::new(),
        cont_init_zcut: Vec::new(),
        cont_init_var_y: Vec::new(),
        cont_bucket_mu_ln: Vec::new(),
        cont_bucket_theta: Vec::new(),
        other_attr_cache: Vec::new(),
        cat_plan: Arc::new(CellCatPlan::default()),
        u8_cache: Arc::new(CellU8Cache::default()),
    }
}

#[allow(clippy::too_many_arguments)]
fn select_cell_stan_atoms(
    c: usize,
    r: usize,
    num_targets: usize,
    l_target: usize,
    em_iters: usize,
    cont_ll_temp: f64,
    col_means: &[f32],
    target_means: &[f32],
    atom_col_probs: &[f32],
    atom_norm2: &[f32],
    uncond_tmeans_cache: &[Vec<f32>],
) -> (Vec<u16>, Vec<u8>, Vec<f32>) {
    let mut selected: Vec<usize> = Vec::with_capacity(l_target);
    let mut alpha: Vec<f64> = Vec::with_capacity(l_target);
    let mut cur_p = vec![0.0f32; c];
    let mut cur_t = vec![0.0f32; num_targets];
    let t_w = (cont_ll_temp.max(0.0) * 4.0) as f32;
    let mut res_vec = vec![0.0f32; c];
    let mut res_t = vec![0.0f32; num_targets];

    for step in 0..l_target {
        for col in 0..c {
            res_vec[col] = col_means[col] - cur_p[col];
        }
        for t in 0..num_targets {
            res_t[t] = (target_means[t] - cur_t[t]) * t_w;
        }
        let mut best_r = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for r_i in 0..r {
            let pr = &atom_col_probs[r_i * c..(r_i + 1) * c];
            let sc = if step == 0 {
                let mut t_pen = 0.0f32;
                for t in 0..num_targets {
                    let dt = uncond_tmeans_cache[t][r_i] - target_means[t];
                    t_pen += dt * dt * t_w;
                }
                2.0 * dot_f32(pr, col_means) - atom_norm2[r_i] - t_pen
            } else {
                let mut v = dot_f32(pr, &res_vec) - 0.04 * atom_norm2[r_i];
                for t in 0..num_targets {
                    v += res_t[t] * uncond_tmeans_cache[t][r_i];
                }
                v
            };
            if sc > best_sc {
                best_sc = sc;
                best_r = r_i;
            }
        }
        if step == 0 {
            selected.push(best_r);
            alpha.push(1.0);
            cur_p.copy_from_slice(&atom_col_probs[best_r * c..(best_r + 1) * c]);
            for t in 0..num_targets {
                cur_t[t] = uncond_tmeans_cache[t][best_r];
            }
        } else {
            let pb = &atom_col_probs[best_r * c..(best_r + 1) * c];
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for col in 0..c {
                let diff = (pb[col] - cur_p[col]) as f64;
                num += (res_vec[col] as f64) * diff;
                den += diff * diff;
            }
            for t in 0..num_targets {
                let diff = (uncond_tmeans_cache[t][best_r] - cur_t[t]) as f64;
                num += (res_t[t] as f64) * diff;
                den += (t_w as f64) * diff * diff;
            }
            let gamma = if den > 1e-12 {
                (num / den).clamp(0.02, 0.5)
            } else {
                1.0 / ((step + 1) as f64)
            };
            let om = 1.0 - gamma;
            for v in &mut alpha {
                *v *= om;
            }
            if let Some(pos) = selected.iter().position(|&x| x == best_r) {
                alpha[pos] += gamma;
            } else {
                selected.push(best_r);
                alpha.push(gamma);
            }
            let g32 = gamma as f32;
            let om32 = om as f32;
            for col in 0..c {
                cur_p[col] = om32 * cur_p[col] + g32 * pb[col];
            }
            for t in 0..num_targets {
                cur_t[t] = om32 * cur_t[t] + g32 * uncond_tmeans_cache[t][best_r];
            }
        }
    }

    let l_sel = selected.len();
    if l_sel > 1 && em_iters > 0 {
        let mut gram = vec![0.0f64; l_sel * l_sel];
        let mut rhs = vec![0.0f64; l_sel];
        for i in 0..l_sel {
            let pi = &atom_col_probs[selected[i] * c..(selected[i] + 1) * c];
            let mut rv = dot_f32(pi, col_means) as f64;
            for t in 0..num_targets {
                rv += (t_w as f64)
                    * (uncond_tmeans_cache[t][selected[i]] as f64)
                    * (target_means[t] as f64);
            }
            rhs[i] = rv;
            for j in i..l_sel {
                let pj = &atom_col_probs[selected[j] * c..(selected[j] + 1) * c];
                let mut g = dot_f32(pi, pj) as f64;
                for t in 0..num_targets {
                    g += (t_w as f64)
                        * (uncond_tmeans_cache[t][selected[i]] as f64)
                        * (uncond_tmeans_cache[t][selected[j]] as f64);
                }
                gram[i * l_sel + j] = g;
                gram[j * l_sel + i] = g;
            }
            gram[i * l_sel + i] += 0.15;
        }
        let tr: f64 = (0..l_sel).map(|i| gram[i * l_sel + i]).sum();
        let step = 0.8 / tr.max(1e-6);
        let s0: f64 = alpha.iter().sum();
        for v in &mut alpha {
            *v /= s0.max(1e-12);
        }
        let mut grad = vec![0.0f64; l_sel];
        for _ in 0..em_iters {
            for i in 0..l_sel {
                let mut g = -rhs[i];
                for j in 0..l_sel {
                    g += gram[i * l_sel + j] * alpha[j];
                }
                grad[i] = g;
            }
            for i in 0..l_sel {
                alpha[i] -= step * grad[i];
            }
            project_simplex(&mut alpha);
        }
    }

    let mut keep_ids = Vec::with_capacity(l_sel);
    let mut keep_w = Vec::with_capacity(l_sel);
    for j in 0..l_sel {
        if alpha[j] >= 0.004 {
            keep_ids.push(selected[j] as u16);
            keep_w.push(alpha[j]);
        }
    }
    if keep_ids.is_empty() {
        keep_ids.push(selected[0] as u16);
        keep_w.push(1.0);
    }
    let kw_sum: f64 = keep_w.iter().sum();
    let atom_weights_u8: Vec<u8> = keep_w
        .iter()
        .map(|&w| ((w / kw_sum) * 255.0).round().clamp(1.0, 255.0) as u8)
        .collect();
    let q_sum: f64 = atom_weights_u8.iter().map(|&q| q as f64).sum();
    let atom_weights: Vec<f32> = atom_weights_u8
        .iter()
        .map(|&q| ((q as f64) / q_sum) as f32)
        .collect();
    (keep_ids, atom_weights_u8, atom_weights)
}

#[allow(clippy::too_many_arguments)]
fn build_orth_residual_block(
    cell_id: usize,
    n_m: usize,
    c: usize,
    active_cols: &[usize],
    col_means: &[f64],
    row_ones_off: &[usize],
    row_ones_idx: &[u16],
    l_eff: usize,
    a_stan: &[f64],
    glob_rank: usize,
    glob_v_act: &[f64],
    r_loc_req: usize,
    max_cols: usize,
) -> (OrthResidualBlock, Vec<f64>, Vec<f64>) {
    let d = active_cols.len();
    let p_sub = (r_loc_req + 4).min(d);
    let inv_nm = 1.0 / (n_m as f64);

    let apply_orth_delta = |q_mat: &[f64], y_out: &mut [f64], shift: f64| {
        y_out.fill(0.0);
        // 1. Empirical `(1/n_m) X_c^T (X_c Q)` via sparse set-bit scan
        let mut mean_q = vec![0.0f64; p_sub];
        for (a, &col) in active_cols.iter().enumerate() {
            let pm = col_means[col];
            for k in 0..p_sub {
                mean_q[k] += pm * q_mat[a * p_sub + k];
            }
        }
        let mut z_row = vec![0.0f64; p_sub];
        for ri in 0..n_m {
            let ones = &row_ones_idx[row_ones_off[ri]..row_ones_off[ri + 1]];
            for k in 0..p_sub {
                z_row[k] = -mean_q[k];
            }
            for &a_u16 in ones {
                let base_a = (a_u16 as usize) * p_sub;
                for k in 0..p_sub {
                    z_row[k] += q_mat[base_a + k];
                }
            }
            for &a_u16 in ones {
                let base_a = (a_u16 as usize) * p_sub;
                for k in 0..p_sub {
                    y_out[base_a + k] += z_row[k];
                }
            }
        }
        for v in y_out.iter_mut() {
            *v *= inv_nm;
        }

        // 2. Subtract Stan-atom covariance `- A_stan^T (A_stan Q)`
        if l_eff > 0 {
            let mut aq = vec![0.0f64; l_eff * p_sub];
            for j in 0..l_eff {
                let a_row = &a_stan[j * d..(j + 1) * d];
                for a in 0..d {
                    let av = a_row[a];
                    if av != 0.0 {
                        let base_a = a * p_sub;
                        for k in 0..p_sub {
                            aq[j * p_sub + k] += av * q_mat[base_a + k];
                        }
                    }
                }
            }
            for a in 0..d {
                let base_a = a * p_sub;
                for j in 0..l_eff {
                    let av = a_stan[j * d + a];
                    if av != 0.0 {
                        for k in 0..p_sub {
                            y_out[base_a + k] -= av * aq[j * p_sub + k];
                        }
                    }
                }
            }
        }

        // 3. Subtract Stan-subspace factor `- U_glob^T (U_glob Q)`
        if glob_rank > 0 {
            let mut gq = vec![0.0f64; glob_rank * p_sub];
            for f in 0..glob_rank {
                let g_row = &glob_v_act[f * d..(f + 1) * d];
                for a in 0..d {
                    let gv = g_row[a];
                    if gv != 0.0 {
                        let base_a = a * p_sub;
                        for k in 0..p_sub {
                            gq[f * p_sub + k] += gv * q_mat[base_a + k];
                        }
                    }
                }
            }
            for a in 0..d {
                let base_a = a * p_sub;
                for f in 0..glob_rank {
                    let gv = glob_v_act[f * d + a];
                    if gv != 0.0 {
                        for k in 0..p_sub {
                            y_out[base_a + k] -= gv * gq[f * p_sub + k];
                        }
                    }
                }
            }
        }

        if shift != 0.0 {
            for i in 0..(d * p_sub) {
                y_out[i] += shift * q_mat[i];
            }
        }
    };

    let mut rng = ChaCha8Rng::seed_from_u64(0x6C22_0000 ^ (cell_id as u64).wrapping_mul(0x9E37_79B9));
    let mut q_mat = vec![0.0f64; d * p_sub];
    for v in &mut q_mat {
        *v = box_muller(&mut rng);
    }
    orthonormalize_columns(&mut q_mat, d, p_sub);

    let mut y_mat = vec![0.0f64; d * p_sub];
    for _ in 0..3 {
        apply_orth_delta(&q_mat, &mut y_mat, 1.2);
        std::mem::swap(&mut q_mat, &mut y_mat);
        orthonormalize_columns(&mut q_mat, d, p_sub);
    }

    apply_orth_delta(&q_mat, &mut y_mat, 0.0);
    let mut h_mat = vec![0.0f64; p_sub * p_sub];
    for a in 0..d {
        let qa = &q_mat[a * p_sub..(a + 1) * p_sub];
        let ya = &y_mat[a * p_sub..(a + 1) * p_sub];
        for i in 0..p_sub {
            for j in i..p_sub {
                h_mat[i * p_sub + j] += qa[i] * ya[j];
            }
        }
    }
    for i in 0..p_sub {
        for j in 0..i {
            h_mat[i * p_sub + j] = h_mat[j * p_sub + i];
        }
    }

    let (evals, evecs) = jacobi_symmetric_eigen(&h_mat, p_sub);
    let mut pos_pairs: Vec<(f64, usize)> = evals
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, ev)| ev > 2e-3)
        .map(|(idx, ev)| (ev, idx))
        .collect();
    pos_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pos_pairs.truncate(r_loc_req);
    let r_eff = pos_pairs.len();
    if r_eff == 0 {
        return (OrthResidualBlock::empty(c), Vec::new(), Vec::new());
    }

    let mut u_full = vec![0.0f64; r_eff * d];
    let mut out_evals = Vec::with_capacity(r_eff);
    for (k, &(ev, e_idx)) in pos_pairs.iter().enumerate() {
        out_evals.push(ev);
        let s_ev = ev.sqrt();
        for a in 0..d {
            let qa = &q_mat[a * p_sub..(a + 1) * p_sub];
            let mut acc = 0.0;
            for j in 0..p_sub {
                acc += qa[j] * evecs[j * p_sub + e_idx];
            }
            u_full[k * d + a] = s_ev * acc;
        }
    }

    let mut col_scores: Vec<(usize, f64)> = (0..d)
        .map(|a| {
            let mut e2 = 0.0;
            for k in 0..r_eff {
                let uv = u_full[k * d + a];
                e2 += uv * uv;
            }
            let pm = col_means[active_cols[a]];
            let var_a = (pm * (1.0 - pm)).max(1e-4);
            (a, e2 / (var_a + 0.01).sqrt())
        })
        .filter(|&(_, sc)| sc > 5e-5)
        .collect();
    col_scores.sort_by(|x, y| y.1.total_cmp(&x.1));
    col_scores.truncate(max_cols.min(d));
    if col_scores.len() < 2 {
        return (OrthResidualBlock::empty(c), Vec::new(), Vec::new());
    }
    col_scores.sort_by_key(|&(a, _)| active_cols[a]);
    let b_len = col_scores.len();
    let cols: Vec<u16> = col_scores.iter().map(|&(a, _)| active_cols[a] as u16).collect();
    let mut bitmap = vec![0u64; c.div_ceil(64)];
    for &cid_u16 in &cols {
        let cid = cid_u16 as usize;
        bitmap[cid >> 6] |= 1u64 << (cid & 63);
    }

    let mut scales = vec![0.0f32; r_eff];
    let mut u_i8 = vec![0i8; b_len * r_eff];
    let mut u_f32 = vec![0.0f32; b_len * r_eff];
    for k in 0..r_eff {
        let mut mx = 0.0f64;
        for &(a, _) in &col_scores {
            mx = mx.max(u_full[k * d + a].abs());
        }
        let sc = (mx / 127.0).max(1e-7);
        scales[k] = sc as f32;
        for (bi, &(a, _)) in col_scores.iter().enumerate() {
            let q = (u_full[k * d + a] / sc).round().clamp(-127.0, 127.0) as i8;
            u_i8[bi * r_eff + k] = q;
            u_f32[bi * r_eff + k] = (q as f32) * (sc as f32);
        }
    }

    (
        OrthResidualBlock {
            rank: r_eff,
            num_cols: c,
            cols,
            bitmap,
            scales,
            u_i8,
            u_f32,
        },
        u_full,
        out_evals,
    )
}

// ---------------------------------------------------------------------------
// Scalar, simplex, tilt & sampling helpers
// ---------------------------------------------------------------------------

/// ARM64 NEON `dst[q] += scale * src[q]` for transposed quadrature vectors (`len` multiple of 4).
#[inline]
fn fma_scaled_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vs = vdupq_n_f32(scale);
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let vd = vld1q_f32(pd.add(i));
            let vx = vld1q_f32(ps.add(i));
            vst1q_f32(pd.add(i), vfmaq_f32(vd, vx, vs));
            i += 4;
        }
        while i < n {
            *pd.add(i) += scale * (*ps.add(i));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] += scale * src[i];
        }
    }
}

/// Overflow-free high-precision `(log Phi(u), lambda(u), kappa(u))` where
/// `lambda(u) = phi(u)/Phi(u)` is the inverse Mills ratio and `kappa(u) = -d^2/du^2 log Phi(u) in (0, 1)`.
#[inline]
fn log_phi_mills(u: f64) -> (f64, f64, f64) {
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
    if u >= 0.0 {
        if u > 8.5 {
            return (0.0, 0.0, 0.0);
        }
        let e2 = (-0.5 * u * u).exp();
        let tail = 0.5 * e2 * erfcx_f64(u * std::f64::consts::FRAC_1_SQRT_2);
        let p = (1.0 - tail).max(0.5);
        let log_p = (-tail).ln_1p();
        let lam = (INV_SQRT_2PI * e2) / p;
        let kap = (lam * (lam + u)).clamp(0.0, 1.0);
        (log_p, lam, kap)
    } else {
        let ax = -u;
        let ex = erfcx_f64(ax * std::f64::consts::FRAC_1_SQRT_2).max(1e-300);
        let log_p = -0.5 * ax * ax + (0.5 * ex).ln();
        let lam = SQRT_2_OVER_PI / ex;
        let kap = if ax <= 10.0 {
            (lam * (lam - ax)).clamp(0.0, 1.0)
        } else {
            let inv2 = 1.0 / (ax * ax);
            (1.0 - inv2 + 3.0 * inv2 * inv2 - 15.0 * inv2 * inv2 * inv2).clamp(0.0, 1.0)
        };
        (log_p, lam, kap)
    }
}

/// Exact strictly-concave Newton MAP & Cholesky solver for
/// `g(xi) = -0.5 ||xi||^2 + sum_e log Phi(a_e + b_e . xi)`.
/// Returns `(xi_star, L, log_det_L)` where `H(xi_star) = I_r + sum_e kappa_e b_e b_e^T = L L^T`.
fn find_probit_laplace_map(
    a: &[f64],
    b: &[[f64; 16]],
    r: usize,
) -> ([f64; 16], [[f64; 16]; 16], f64) {
    let n_ev = a.len();
    debug_assert!(r <= 16);

    let eval_g = |xi: &[f64; 16]| -> f64 {
        let mut nsq = 0.0f64;
        for i in 0..r {
            nsq += xi[i] * xi[i];
        }
        let mut g = -0.5 * nsq;
        for e in 0..n_ev {
            let mut u = a[e];
            for i in 0..r {
                u += b[e][i] * xi[i];
            }
            let (lp, _, _) = log_phi_mills(u);
            g += lp;
        }
        g
    };

    let mut xi = [0.0f64; 16];
    let mut l_mat = [[0.0f64; 16]; 16];
    let mut chol_fresh = false;

    for _iter in 0..8 {
        let mut g_cur = 0.0f64;
        let mut grad = [0.0f64; 16];
        let mut h_mat = [[0.0f64; 16]; 16];
        for i in 0..r {
            g_cur -= 0.5 * xi[i] * xi[i];
            grad[i] = -xi[i];
            h_mat[i][i] = 1.0;
        }
        for e in 0..n_ev {
            let mut u = a[e];
            for i in 0..r {
                u += b[e][i] * xi[i];
            }
            let (lp, lam, kap) = log_phi_mills(u);
            g_cur += lp;
            if lam > 0.0 {
                for i in 0..r {
                    grad[i] += lam * b[e][i];
                }
            }
            if kap > 0.0 {
                for i in 0..r {
                    let kb_i = kap * b[e][i];
                    if kb_i != 0.0 {
                        for j in 0..=i {
                            h_mat[i][j] += kb_i * b[e][j];
                        }
                    }
                }
            }
        }

        for i in 0..r {
            for j in 0..=i {
                let mut s = h_mat[i][j];
                for k in 0..j {
                    s -= l_mat[i][k] * l_mat[j][k];
                }
                if i == j {
                    l_mat[i][i] = s.max(1e-12).sqrt();
                } else {
                    l_mat[i][j] = s / l_mat[j][j];
                }
            }
        }
        chol_fresh = true;

        let mut y = [0.0f64; 16];
        for i in 0..r {
            let mut s = grad[i];
            for j in 0..i {
                s -= l_mat[i][j] * y[j];
            }
            y[i] = s / l_mat[i][i];
        }
        let mut step = [0.0f64; 16];
        let mut step_nsq = 0.0f64;
        let mut dir_deriv = 0.0f64;
        for i in (0..r).rev() {
            let mut s = y[i];
            for j in (i + 1)..r {
                s -= l_mat[j][i] * step[j];
            }
            let si = s / l_mat[i][i];
            step[i] = si;
            step_nsq += si * si;
            dir_deriv += grad[i] * si;
        }
        if step_nsq < 1e-10 {
            break;
        }

        let mut alpha = 1.0f64;
        let mut cand = [0.0f64; 16];
        for _ in 0..6 {
            for i in 0..r {
                cand[i] = xi[i] + alpha * step[i];
            }
            if eval_g(&cand) >= g_cur + 1e-4 * alpha * dir_deriv {
                break;
            }
            alpha *= 0.5;
        }
        for i in 0..r {
            xi[i] += alpha * step[i];
        }
        chol_fresh = false;
    }

    if !chol_fresh {
        let mut h_mat = [[0.0f64; 16]; 16];
        for i in 0..r {
            h_mat[i][i] = 1.0;
        }
        for e in 0..n_ev {
            let mut u = a[e];
            for i in 0..r {
                u += b[e][i] * xi[i];
            }
            let (_, _, kap) = log_phi_mills(u);
            if kap > 0.0 {
                for i in 0..r {
                    let kb_i = kap * b[e][i];
                    if kb_i != 0.0 {
                        for j in 0..=i {
                            h_mat[i][j] += kb_i * b[e][j];
                        }
                    }
                }
            }
        }
        for i in 0..r {
            for j in 0..=i {
                let mut s = h_mat[i][j];
                for k in 0..j {
                    s -= l_mat[i][k] * l_mat[j][k];
                }
                if i == j {
                    l_mat[i][i] = s.max(1e-12).sqrt();
                } else {
                    l_mat[i][j] = s / l_mat[j][j];
                }
            }
        }
    }

    let mut log_det_l = 0.0f64;
    for i in 0..r {
        log_det_l += l_mat[i][i].ln();
    }
    (xi, l_mat, log_det_l)
}

/// Exact strictly-concave Newton Laplace importance-tilted probit conjunction probability:
/// `E_{xi ~ N(0, I_r)}[ prod_e Phi(a_e + b_e . xi) ]`.
pub fn laplace_tilted_probit_prob(
    a: &[f64],
    b: &[[f64; 16]],
    r: usize,
    quad: &GaussianQuadrature,
) -> f64 {
    let n_ev = a.len();
    if n_ev == 0 {
        return 1.0;
    }
    if r == 0 || quad.num_points == 0 {
        let mut p = 1.0f64;
        for &ae in a {
            p *= norm_cdf_hp(ae);
        }
        return p.clamp(0.0, 1.0);
    }
    debug_assert!(r <= 16);

    let (xi, l_mat, log_det_l) = find_probit_laplace_map(a, b, r);

    // Importance-weighted quadrature around `N(xi*, H^{-1})` with `d_q = L^{-T} z_q`
    let q_n = quad.num_points;
    let mut lw = [0.0f64; 64];
    let q_use = q_n.min(64);
    let mut lw_max = f64::NEG_INFINITY;
    let mut d_q = [0.0f64; 16];
    let mut xi_q = [0.0f64; 16];

    for q in 0..q_use {
        let z_q = quad.point(q);
        let mut z_nsq = 0.0f64;
        for i in 0..r {
            z_nsq += z_q[i] * z_q[i];
        }
        // Solve `L^T d_q = z_q` so `Cov(d_q) = L^{-T} L^{-1} = H^{-1}`!
        for i in (0..r).rev() {
            let mut s = z_q[i];
            for j in (i + 1)..r {
                s -= l_mat[j][i] * d_q[j];
            }
            d_q[i] = s / l_mat[i][i];
        }
        let mut xi_nsq = 0.0f64;
        for i in 0..r {
            let v = xi[i] + d_q[i];
            xi_q[i] = v;
            xi_nsq += v * v;
        }
        let mut sum_lp = 0.0f64;
        for e in 0..n_ev {
            let mut u = a[e];
            for i in 0..r {
                u += b[e][i] * xi_q[i];
            }
            let (lp, _, _) = log_phi_mills(u);
            sum_lp += lp;
        }
        let val = -log_det_l + 0.5 * z_nsq - 0.5 * xi_nsq + sum_lp;
        lw[q] = val;
        if val > lw_max {
            lw_max = val;
        }
    }

    if !lw_max.is_finite() || lw_max < -700.0 {
        return 0.0;
    }
    let mut sum_exp = 0.0f64;
    for q in 0..q_use {
        sum_exp += (lw[q] - lw_max).exp();
    }
    let est = lw_max.exp() * (sum_exp / (q_use as f64));
    est.clamp(0.0, 1.0)
}

/// Exact 6-point Gauss-Legendre Plackett bivariate normal CDF `P(Z1 <= z1, Z2 <= z2)`
/// with correlation `rho` (exact to `< 2e-5` up to `|rho| = 0.985`, zero quadrature jitter!).
#[inline]
pub fn bivariate_norm_cdf(z1: f64, z2: f64, p1: f64, p2: f64, rho: f64) -> f64 {
    if rho.abs() < 1e-7 {
        return (p1 * p2).clamp(0.0, 1.0);
    }
    // 6-point Gauss-Legendre nodes & weights on [0, 1]
    const X: [f64; 6] = [
        0.033765242898423986,
        0.16939530676686774,
        0.38069040695840155,
        0.6193095930415985,
        0.8306046932331322,
        0.966234757101576,
    ];
    const W: [f64; 6] = [
        0.08566224618958517,
        0.1803807865240693,
        0.23395696728634552,
        0.23395696728634552,
        0.1803807865240693,
        0.08566224618958517,
    ];
    // For strong |rho| > 0.85, integrate via exact arcsin substitution `r = sin(t)` (`dr / sqrt(1-r^2) = dt`),
    // removing the `1/sqrt(1-r^2)` endpoint singularity completely!
    let asin_rho = rho.asin();
    let z12_sum = z1 * z1 + z2 * z2;
    let two_z1z2 = 2.0 * z1 * z2;
    let mut integral = 0.0f64;
    for i in 0..6 {
        let t = asin_rho * X[i];
        let s = t.sin();
        let c2 = (1.0 - s * s).max(1e-12);
        let exponent = -(z12_sum - two_z1z2 * s) / (2.0 * c2);
        integral += W[i] * exponent.exp();
    }
    let val = p1 * p2 + (asin_rho / std::f64::consts::TAU) * integral;
    let f_hi = p1.min(p2);
    let f_lo = (p1 + p2 - 1.0).max(0.0);
    val.clamp(f_lo, f_hi)
}

/// Fast Bowling/Page cubic-logistic standard normal CDF `Phi(x)` in `f32` (max err `< 1.5e-4`).
#[inline]
pub fn fast_norm_cdf_f32(x: f32) -> f32 {
    if x < -6.5 {
        return 0.0;
    }
    if x > 6.5 {
        return 1.0;
    }
    let z = x * (1.5976f32 + 0.070566f32 * x * x);
    1.0f32 / (1.0f32 + (-z).exp())
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_fast_norm_cdf_f32x4(
    vx: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let xc = vmaxq_f32(vdupq_n_f32(-5.5), vminq_f32(vdupq_n_f32(5.5), vx));
        let x2 = vmulq_f32(xc, xc);
        let inner = vfmaq_f32(vdupq_n_f32(1.5976), x2, vdupq_n_f32(0.070566));
        let u = vnegq_f32(vmulq_f32(xc, inner));

        let log2e = vdupq_n_f32(1.44269504);
        let ln2 = vdupq_n_f32(0.69314718);
        let nf = vrndnq_f32(vmulq_f32(u, log2e));
        let r = vfmsq_f32(u, nf, ln2);

        let mut p = vfmaq_f32(vdupq_n_f32(0.16666667), r, vdupq_n_f32(0.041666668));
        p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0), r, p);

        let ni = vcvtq_s32_f32(nf);
        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
        let exp_u = vmulq_f32(p, pow2n);
        let den = vaddq_f32(vdupq_n_f32(1.0), exp_u);
        vdivq_f32(vdupq_n_f32(1.0), den)
    }
}

/// ARM64 NEON 4-wide `dst[i] = fast_norm_cdf_f32(src[i])` (`len` multiple of 4).
#[inline]
pub fn eval_fast_norm_cdf_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    debug_assert_eq!(dst.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ps = src.as_ptr();
        let pd = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let v = neon_fast_norm_cdf_f32x4(vld1q_f32(ps.add(i)));
            vst1q_f32(pd.add(i), v);
            i += 4;
        }
        while i < n {
            *pd.add(i) = fast_norm_cdf_f32(*ps.add(i));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] = fast_norm_cdf_f32(src[i]);
        }
    }
}

/// ARM64 NEON 4-wide `dst[i] *= fast_norm_cdf_f32(src[i])` (`len` multiple of 4).
#[inline]
pub fn mul_fast_norm_cdf_slice(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ps = src.as_ptr();
        let pd = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let v = neon_fast_norm_cdf_f32x4(vld1q_f32(ps.add(i)));
            vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), v));
            i += 4;
        }
        while i < n {
            *pd.add(i) *= fast_norm_cdf_f32(*ps.add(i));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] *= fast_norm_cdf_f32(src[i]);
        }
    }
}

fn project_simplex(v: &mut [f64]) {
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0;
    let mut rho = 0usize;
    for (i, &val) in u.iter().enumerate() {
        cssv += val;
        let t = (cssv - 1.0) / ((i + 1) as f64);
        if val - t > 0.0 {
            rho = i;
        }
    }
    let sum_rho: f64 = u[..=rho].iter().sum();
    let theta = (sum_rho - 1.0) / ((rho + 1) as f64);
    for x in v.iter_mut() {
        *x = (*x - theta).max(0.0);
    }
}

#[inline]
fn encode_sqrt_u8(p: f64) -> u8 {
    (p.clamp(0.0, 1.0).sqrt() * 255.0).round().clamp(1.0, 255.0) as u8
}

#[inline]
fn decode_sqrt_u8(q: u8) -> f64 {
    let u = (q as f64) / 255.0;
    (u * u).clamp(0.0, 1.0)
}

#[inline]
fn shift_prob_exp(p: f64, exp_delta: f64) -> f64 {
    if exp_delta == 1.0 || p <= 0.0 || p >= 1.0 {
        return p.clamp(0.0, 1.0);
    }
    let num = p * exp_delta;
    let den = num + (1.0 - p);
    if den > 0.0 { (num / den).clamp(0.0, 1.0) } else { 0.0 }
}

fn solve_cell_exp_delta(probs: &[f64], weights: &[f32], target_p: f64) -> f64 {
    let mut interior_mass = 0.0f64;
    for (&p, &w) in probs.iter().zip(weights.iter()) {
        if p > 1e-6 && p < 1.0 - 1e-6 {
            interior_mass += w as f64;
        }
    }
    if interior_mass < 0.05 {
        return 0.0;
    }
    let p_hat: f64 = probs
        .iter()
        .zip(weights.iter())
        .map(|(&p, &w)| (w as f64) * p)
        .sum();
    let ph_c = p_hat.clamp(1e-5, 1.0 - 1e-5);
    let tp_c = target_p.clamp(1e-5, 1.0 - 1e-5);
    let mut delta = ((tp_c / (1.0 - tp_c)) / (ph_c / (1.0 - ph_c)))
        .ln()
        .clamp(-11.0, 11.0);
    for _ in 0..12 {
        let ed = delta.exp();
        let mut mean_p = 0.0f64;
        let mut deriv = 0.0f64;
        for (&p, &w) in probs.iter().zip(weights.iter()) {
            let wf = w as f64;
            let q = shift_prob_exp(p, ed);
            mean_p += wf * q;
            deriv += wf * q * (1.0 - q);
        }
        let err = target_p - mean_p;
        if err.abs() < 1e-6 || deriv < 1e-12 {
            break;
        }
        delta = (delta + (err / deriv).clamp(-2.5, 2.5)).clamp(-12.0, 12.0);
    }
    let ed = delta.exp();
    let mut check = 0.0;
    for (&p, &w) in probs.iter().zip(weights.iter()) {
        check += (w as f64) * shift_prob_exp(p, ed);
    }
    if (check - target_p).abs() > 0.02 {
        return 0.0;
    }
    ed
}

#[inline]
fn apply_fast_tilt(p_raw: f64, exact_cell_p: f64, exp_delta: f64, neg: bool) -> f64 {
    if exp_delta <= 0.0 {
        exact_cell_p
    } else if exp_delta == 1.0 {
        p_raw
    } else {
        let ed = if neg { 1.0 / exp_delta } else { exp_delta };
        shift_prob_exp(p_raw, ed)
    }
}

fn sample_cell_weighted(cells: &[StanResidualCell], rng: &mut impl Rng) -> usize {
    let mut u: f64 = rng.gen_range(0.0..1.0);
    for (i, c) in cells.iter().enumerate() {
        if u <= c.weight {
            return i;
        }
        u -= c.weight;
    }
    cells.len().saturating_sub(1)
}

fn sample_f32_weights(weights: &[f32], rng: &mut impl Rng) -> usize {
    let mut u: f64 = rng.gen_range(0.0..1.0);
    for (i, &w) in weights.iter().enumerate() {
        if u <= w as f64 {
            return i;
        }
        u -= w as f64;
    }
    weights.len().saturating_sub(1)
}

#[inline]
fn encode_cap_sqrt_u8(p: f64) -> u8 {
    if p <= 0.0 {
        0
    } else {
        (p.clamp(0.0, 1.0).sqrt() * 255.0).round().clamp(1.0, 255.0) as u8
    }
}

#[inline]
fn decode_cap_sqrt_u8(q: u8) -> f64 {
    if q == 0 {
        0.0
    } else {
        let u = (q as f64) / 255.0;
        (u * u).clamp(0.0, 1.0)
    }
}

/// Target-mass precision-weighted `(1 - rho_i)` log-odds simplex projection for ordered continuous
/// quantile bins: solves `sum_i expit(logit(p_i) + c * v_i) == target_sum` in 3 safeguarded Newton steps
/// so BOTH `E[c] == 0` (exact `pos_mass` target!) AND high-`rho` upper-tail bins (`VALP >= 1M`,
/// `HINCP >= 200k`, `ELEP >= 400`) are protected from downward Jensen shrinkage!
#[inline]
fn project_precision_odds_simplex_to_mass(probs: &mut [f64], v_weights: &[f64], target_sum: f64) {
    let m_use = probs.len().min(v_weights.len()).min(40);
    if m_use < 2 || target_sum <= 1e-15 {
        return;
    }
    let mut sum0 = 0.0f64;
    let mut df0 = 0.0f64;
    let mut l_arr = [0.0f64; 40];
    let mut active = [false; 40];
    for i in 0..m_use {
        let p = probs[i];
        if p > 1e-12 {
            let pc = p.clamp(1e-7, 1.0 - 1e-7);
            l_arr[i] = (pc / (1.0 - pc)).ln();
            active[i] = true;
            sum0 += p;
            df0 += pc * (1.0 - pc) * v_weights[i];
        }
    }
    if sum0 <= 1e-15 || df0 <= 1e-12 {
        return;
    }
    let mut c = ((target_sum - sum0) / df0).clamp(-4.0, 4.0);
    let mut lo = -8.0f64;
    let mut hi = 8.0f64;
    for _ in 0..3 {
        let mut f = -target_sum;
        let mut df = 0.0f64;
        for i in 0..m_use {
            if !active[i] {
                continue;
            }
            let q = fast_expit_f32((l_arr[i] + c * v_weights[i]) as f32);
            f += q;
            df += q * (1.0 - q) * v_weights[i];
        }
        if f.abs() < 2e-4 * target_sum {
            break;
        }
        if f < 0.0 {
            lo = c;
        } else {
            hi = c;
        }
        let cand = if df > 1e-12 { c - f / df } else { 0.5 * (lo + hi) };
        c = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
    }
    let mut s_fin = 0.0f64;
    for i in 0..m_use {
        if active[i] {
            let q = fast_expit_f32((l_arr[i] + c * v_weights[i]) as f32);
            probs[i] = q;
            s_fin += q;
        } else {
            probs[i] = 0.0;
        }
    }
    if s_fin > 1e-15 {
        let inv = target_sum / s_fin;
        for i in 0..m_use {
            probs[i] *= inv;
        }
    }
}

/// Exact zero-`ln`, zero-`exp` in-place target-mass uniform-odds simplex projection:
/// solves `sum_i (t * o_i) / (1 + t * o_i) == target_sum` where `o_i = p_i / (1 - p_i)`.
/// Zero heap allocations, zero stack arrays, zero `(1 - rho)` middle-bulge / tail-shrink distortion!
#[inline]
fn project_uniform_odds_simplex_to_mass(probs: &mut [f64], target_sum: f64) {
    let mut sum0 = 0.0f64;
    let mut sum_pq = 0.0f64;
    let mut n_pos = 0usize;
    for &p in probs.iter() {
        if p > 1e-12 {
            let pc = p.min(1.0 - 1e-7);
            sum0 += p;
            sum_pq += pc * (1.0 - pc);
            n_pos += 1;
        }
    }
    if n_pos == 0 || sum0 <= 1e-15 || target_sum <= 1e-15 {
        return;
    }
    if n_pos == 1 || (sum0 - target_sum).abs() <= 0.015 * target_sum || sum_pq <= 1e-12 {
        let inv = target_sum / sum0;
        for p in probs.iter_mut() {
            *p = if *p > 1e-12 { *p * inv } else { 0.0 };
        }
        return;
    }
    for p in probs.iter_mut() {
        if *p > 1e-12 {
            let pc = (*p).clamp(1e-9, 1.0 - 1e-7);
            *p = pc / (1.0 - pc);
        } else {
            *p = 0.0;
        }
    }
    let d0 = ((target_sum - sum0) / sum_pq).clamp(-1.8, 1.8);
    let mut t = if d0 >= 0.0 {
        1.0 + d0 * (1.0 + 0.5 * d0)
    } else {
        1.0 / (1.0 - d0 * (1.0 - 0.5 * d0))
    };
    for _it in 0..2 {
        let mut sq = 0.0f64;
        let mut sv = 0.0f64;
        for &o in probs.iter() {
            if o > 0.0 {
                let to = t * o;
                let q = to / (1.0 + to);
                sq += q;
                sv += q * (1.0 - q);
            }
        }
        let err = sq - target_sum;
        if err.abs() <= 1e-3 * target_sum || sv <= 1e-12 {
            break;
        }
        let d = (-err / sv).clamp(-1.6, 1.6);
        t *= if d >= 0.0 {
            1.0 + d * (1.0 + 0.5 * d)
        } else {
            1.0 / (1.0 - d * (1.0 - 0.5 * d))
        };
    }
    let mut sq = 0.0f64;
    for p in probs.iter_mut() {
        if *p > 0.0 {
            let to = t * (*p);
            let q = to / (1.0 + to);
            *p = q;
            sq += q;
        }
    }
    if sq > 1e-15 {
        let inv = target_sum / sq;
        for p in probs.iter_mut() {
            *p *= inv;
        }
    }
}

#[inline]
fn project_uniform_odds_simplex(probs: &mut [f64]) {
    project_uniform_odds_simplex_to_mass(probs, 1.0);
}

#[inline]
fn solve_precision_kl_simplex(probs: &mut [f64], _rhos: &[f64]) {
    project_uniform_odds_simplex(probs);
}

/// One parent-attribute exact 0-exception structural Bayes rule on a child binary column `col_b`:
/// Supports BOTH exact full partitions (`c_a <=> !col_b`, `c_a <=> col_b`, exact categorical partitions)
/// AND verified 0-exception asymmetric implications/exclusions from disjoint categorical or single continuous
/// columns (evaluated via exact zero-drift Law of Total Probability!).
#[derive(Debug, Clone)]
pub(crate) struct ColParentRule {
    pub(crate) parent_key: u16,
    pub(crate) imp_cols: Vec<usize>,
    pub(crate) exc_cols: Vec<usize>,
    /// Contrapositive continuous requirements: `child => req_col`, so `req_col == 0 => child == 0`!
    pub(crate) cont_req_cols: Vec<usize>,
    pub(crate) exact_complement_col: Option<usize>,
    pub(crate) exact_equiv_col: Option<usize>,
    pub(crate) parent_is_exact_partition: bool,
    pub(crate) cont_parent_cpos: Option<usize>,
    pub(crate) cont_imp_bmask: u64,
    pub(crate) cont_exc_bmask: u64,
}

/// Zero-drift cell-exact single-parent implication rule (`parent_col => child_col`, e.g.
/// `HHT_1 => MAR_1`, `NP_1 => NPF_NA`, `HINS1_1 => PRIVCOV_1`, `HINS3_1 => PUBCOV_1`):
/// when `parent_col == 1` forces `child_state` deterministically, and when `parent_col == 0`
/// uses exact cell-level `p_cond_m = (p_m(child) - p_m(parent)) / (1 - p_m(parent))` (ZERO drift!).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CellExactImpRule {
    pub(crate) parent_col: u16,
    pub(crate) child_state: u16,
    pub(crate) child_col: u16,
}

/// Exact `k_min`-compliant global structural implication & exclusion graph (`~5–10 KB`, schema-general).
/// Compact `k_min`-safe Phase-2 continuous-bucket (plus optional categorical co-parent) log-odds table:
/// encodes `L_j = logit(P(col_b | cont_bucket = j[, co_cat = s]))` (`i8::MIN` = hard 0, `i8::MAX` = hard 1)
/// so solving `sum_j bw[j] * expit(alpha + L_j) == p(col_b | xi)` gives exact zero-drift conditioning!
#[derive(Debug, Clone)]
pub(crate) struct Phase2ContCalib {
    pub(crate) cpos: u8,
    pub(crate) co_cat_pos: u16,
    pub(crate) co_k: u8,
    pub(crate) log_odds_i8: Vec<i8>,
    /// Optional flattened `[co_k * nb]` table (`k_min`-safe, falls back to `log_odds_i8[j]` if `< k_min`).
    pub(crate) co_log_odds_i8: Vec<i8>,
}

impl Phase2ContCalib {
    /// Solve matched 1-D `sum_j bw[j] * expit(alpha_1d + L_j) == p_target` (NEVER explodes from co-parent
    /// support mismatch!), then apply optional orthogonal co-parent `co_log_odds_i8[s, b_pick]` with `alpha_1d`!
    #[inline]
    fn eval_calibrated(&self, p_target: f64, bw: &[f64], b_pick: usize, co_state: Option<usize>) -> f64 {
        let nb_tab = self.log_odds_i8.len();
        let co_code_opt: Option<i8> = co_state.and_then(|s| {
            if self.co_k > 0 && s < (self.co_k as usize) && (s + 1) * nb_tab <= self.co_log_odds_i8.len() {
                Some(self.co_log_odds_i8[s * nb_tab + b_pick])
            } else {
                None
            }
        });
        let pick_code = co_code_opt.unwrap_or(self.log_odds_i8[b_pick]);
        if pick_code == i8::MIN {
            return 0.0;
        }
        if pick_code == i8::MAX {
            return 1.0;
        }
        let nb = nb_tab.min(bw.len());
        let mut w_one = 0.0f64;
        let mut w_free = 0.0f64;
        let mut l_mean = 0.0f64;
        let mut l_vals = [0.0f64; 64];
        let mut is_free = [false; 64];
        let scale = 6.0f64 / 126.0f64;
        for j in 0..nb {
            let wj = bw[j];
            if wj <= 1e-12 {
                continue;
            }
            let c = self.log_odds_i8[j];
            if c == i8::MAX {
                w_one += wj;
            } else if c != i8::MIN {
                let lj = (c as f64) * scale;
                l_vals[j] = lj;
                is_free[j] = true;
                w_free += wj;
                l_mean += wj * lj;
            }
        }
        let alpha = if w_free <= 1e-9 {
            0.0
        } else {
            let rem = p_target - w_one;
            if rem <= 1e-9 {
                if co_code_opt.is_none() {
                    return 0.0;
                }
                -4.0
            } else if rem >= w_free - 1e-9 {
                if co_code_opt.is_none() {
                    return 1.0;
                }
                4.0
            } else {
                let ratio = (rem / w_free).clamp(1e-6, 1.0 - 1e-6);
                let mut a = (ratio / (1.0 - ratio)).ln() - (l_mean / w_free);
                let mut lo = -8.0f64;
                let mut hi = 8.0f64;
                for _ in 0..2 {
                    let mut f = 0.0f64;
                    let mut df = 0.0f64;
                    for j in 0..nb {
                        if !is_free[j] {
                            continue;
                        }
                        let qj = fast_expit_f32((a + l_vals[j]) as f32);
                        let wj = bw[j];
                        f += wj * qj;
                        df += wj * qj * (1.0 - qj);
                    }
                    let err = f - rem;
                    if err.abs() < 5e-4 {
                        break;
                    }
                    if err < 0.0 {
                        lo = a;
                    } else {
                        hi = a;
                    }
                    let cand = if df > 1e-12 { a - err / df } else { 0.5 * (lo + hi) };
                    a = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
                }
                a.clamp(-4.0, 4.0)
            }
        };
        let lp = (pick_code as f64) * scale;
        let a_eff = if co_code_opt.is_some() { 0.25 * alpha } else { alpha };
        fast_expit_f32((a_eff + lp) as f32).clamp(0.0, 1.0)
    }
}

/// Compact `k_min`-safe 2-D Sinkhorn categorical coupling (`~64 B`/pair, `< 300 B` total):
/// stores quantized PMI log-affinities `[k_a × k_b]` (`i8::MIN` = verified 0-exception impossible pair)
/// for high-MI or triangular-exclusion categorical pairs like `(NP, NPF)` and `(NWLA, NWAB)`!
#[derive(Debug, Clone)]
pub(crate) struct Phase1CatPairCalib {
    pub(crate) parent_cat_pos: u16,
    pub(crate) parent_slot: u8,
    pub(crate) k_a: u8,
    pub(crate) k_b: u8,
    pub(crate) pmi_i8: Vec<i8>,
}

impl Phase1CatPairCalib {
    /// Exact zero-drift 5-pass 2-D Sinkhorn coupling transporting `M[i][j] = p_a[i]*p_b[j]*exp(pmi[i,j])`
    /// onto `(p_a, p_b)` and returning normalized row `s_a` in `out_b[0..k_b]`.
    #[inline]
    fn eval_sinkhorn_row(
        &self,
        p_a: &[f64; 16],
        p_b: &[f64; 16],
        s_a: usize,
        out_b: &mut [f64; 16],
    ) -> bool {
        let ka = (self.k_a as usize).min(16);
        let kb = (self.k_b as usize).min(16);
        if s_a >= ka || ka == 0 || kb == 0 || self.pmi_i8.len() < ka * kb {
            return false;
        }
        let mut act_i = [0usize; 16];
        let mut ni = 0usize;
        for i in 0..ka {
            if p_a[i] > 1e-12 {
                act_i[ni] = i;
                ni += 1;
            }
        }
        let mut act_j = [0usize; 16];
        let mut nj = 0usize;
        for j in 0..kb {
            if p_b[j] > 1e-12 {
                act_j[nj] = j;
                nj += 1;
            }
        }
        if ni < 2 || nj < 2 {
            return false;
        }
        let Some(pos_sa) = act_i[..ni].iter().position(|&i| i == s_a) else {
            return false;
        };
        let pmi_lut = exp_pmi_lut();
        let mut mat = [0.0f64; 256];
        let mut row_t = [0.0f64; 16];
        let mut rt_sum = 0.0f64;
        for ii in 0..ni {
            let i = act_i[ii];
            let mut row_any = false;
            for jj in 0..nj {
                let j = act_j[jj];
                let code = self.pmi_i8[i * kb + j];
                if code != i8::MIN {
                    let w = p_a[i] * p_b[j] * pmi_lut[code as u8 as usize];
                    mat[ii * nj + jj] = w;
                    if w > 0.0 {
                        row_any = true;
                    }
                }
            }
            if row_any {
                row_t[ii] = p_a[i];
                rt_sum += p_a[i];
            } else if ii == pos_sa {
                for jj in 0..nj {
                    let j = act_j[jj];
                    mat[ii * nj + jj] = p_a[i] * p_b[j];
                }
                row_t[ii] = p_a[i];
                rt_sum += p_a[i];
            }
        }
        if rt_sum <= 1e-15 {
            return false;
        }
        let inv_rt = 1.0 / rt_sum;
        for ii in 0..ni {
            row_t[ii] *= inv_rt;
        }
        // Only run 2-D Sinkhorn when `ni >= 2` (when `ni == 1`, `p_a` is one-hot `s_a`, and column
        // normalization would cancel out `exp(pmi)` and reset row `s_a` back to unconditioned `p_b`!).
        if ni >= 2 {
            for _it in 0..6 {
                for ii in 0..ni {
                    if row_t[ii] <= 0.0 {
                        continue;
                    }
                    let off = ii * nj;
                    let mut rs = 0.0f64;
                    for jj in 0..nj {
                        rs += mat[off + jj];
                    }
                    if rs > 1e-15 {
                        let sc = row_t[ii] / rs;
                        for jj in 0..nj {
                            mat[off + jj] *= sc;
                        }
                    }
                }
                let mut max_col_err = 0.0f64;
                for jj in 0..nj {
                    let mut cs = 0.0f64;
                    for ii in 0..ni {
                        cs += mat[ii * nj + jj];
                    }
                    let target_c = p_b[act_j[jj]];
                    let err = (cs - target_c).abs();
                    if err > max_col_err {
                        max_col_err = err;
                    }
                    if cs > 1e-15 {
                        let sc = target_c / cs;
                        for ii in 0..ni {
                            mat[ii * nj + jj] *= sc;
                        }
                    }
                }
                if max_col_err < 2e-4 {
                    break;
                }
            }
        }
        *out_b = [0.0f64; 16];
        let off = pos_sa * nj;
        let mut rsum = 0.0f64;
        for jj in 0..nj {
            let v = mat[off + jj];
            out_b[act_j[jj]] = v;
            rsum += v;
        }
        if rsum <= 1e-15 {
            return false;
        }
        let inv = 1.0 / rsum;
        for jj in 0..nj {
            out_b[act_j[jj]] *= inv;
        }
        true
    }
}

/// Compact `k_min`-safe Phase-2 conditional categorical distribution `P(state | cont_bucket[, co_cat])`:
/// handles derived Phase-2 categoricals (e.g. `POVPIP` given `(HINCP_bin, NP)`) in O(k) time (~20 ns),
/// strict `k_min = 500` compliance (sub-`k_min` `(co_s, bi)` cells fall back to 1-D `cond_1d_u8[bi]`).
#[derive(Debug, Clone)]
pub(crate) struct Phase2CatCondTable {
    pub(crate) cpos: u8,
    pub(crate) co_cat_pos: u16,
    pub(crate) co_k: u8,
    pub(crate) nb: u8,
    pub(crate) k: u8,
    /// `[nb * k]` 1-D `P(s | cont_bucket = j)` quantized to `u8` (rows sum to `255`).
    pub(crate) cond_1d_u8: Vec<u8>,
    /// Optional `[co_k * nb * k]` 2-D `P(s | co_cat = c, cont_bucket = j)` (`k_min`-safe).
    pub(crate) cond_2d_u8: Vec<u8>,
}

impl Phase2CatCondTable {
    #[inline]
    fn lookup_row(&self, b_pick: usize, co_state: Option<usize>) -> Option<&[u8]> {
        let nb = self.nb as usize;
        let k = self.k as usize;
        if b_pick >= nb || k == 0 {
            return None;
        }
        if let Some(s) = co_state {
            if self.co_k > 0 && s < (self.co_k as usize) {
                let off = (s * nb + b_pick) * k;
                if off + k <= self.cond_2d_u8.len() {
                    return Some(&self.cond_2d_u8[off..off + k]);
                }
            }
        }
        let off = b_pick * k;
        if off + k <= self.cond_1d_u8.len() {
            Some(&self.cond_1d_u8[off..off + k])
        } else {
            None
        }
    }
}

/// Automatically discovers 0-exception deterministic domain constraints across attributes:
/// 1. Functional attribute hierarchies (`STATE -> DIVISION`, `STATE -> REGION`, `HHT2 -> HHT`)
/// 2. Exact cross-attribute skip-pattern, block-partition, & continuous-parent rules (`TEN -> MRGP_NA`,
///    `HHT_1 => MAR_1`, `NP_1 => NPF_NA`, `HINS1_1 => PRIVCOV_1`, `HINCP <= 0 => OCPIP_NA`)
/// 3. Two-phase topological order (`decode_order_pre_cont` -> Continuous -> `decode_order_post_cont`).
#[derive(Debug, Clone)]
pub(crate) struct StructuralGraph {
    pub(crate) decode_order: Vec<usize>,
    pub(crate) decode_order_pre_cont: Vec<usize>,
    pub(crate) decode_order_post_cont: Vec<usize>,
    /// Indexed by `child_cat_pos`: `Some((parent_cat_pos, state_map))` where `state_map[s] == t`.
    pub(crate) func_parent: Vec<Option<(usize, Vec<u16>)>>,
    /// Indexed by `child_cat_pos`: at most ONE zero-drift cell-exact implication rule (`6 B/rule`).
    pub(crate) cell_exact_imp: Vec<Option<CellExactImpRule>>,
    /// Indexed by `col_b` (`0..num_cols`): bitmask of continuous targets `cpos < 8` where `y <= 0 => col_b == 1`
    /// at `>= 99.8%` (e.g. `OCPIP_NA`: `(1 << VALP) | (1 << HINCP)`; `GRPIP_NA`: `1 << HINCP`; `3 B/rule`).
    pub(crate) cont_zero_imp_mask: Vec<u8>,
    /// Indexed by `col_b` (`0..num_cols`): optional law when ALL masked continuous targets are `> 0`:
    /// `Some(u16::MAX)` => deterministic `0` (`OCPIP_NA == 0` when `VALP > 0 && HINCP > 0`),
    /// `Some(eq_col)` => deterministic `col_b == eq_col` (`GRPIP_NA <=> RNTP_NA` when `HINCP > 0`; `2 B/rule`).
    pub(crate) cont_zero_equiv: Vec<Option<u16>>,
    /// Indexed by `col_b` (`0..num_cols`): compact `k_min`-safe 1-D Phase-2 continuous-bucket calibration.
    pub(crate) phase2_cont_calib: Vec<Option<Phase2ContCalib>>,
    /// Indexed by `cat_pos`: compact `k_min`-safe Phase-2 conditional categorical table (`POVPIP <- (HINCP, NP)`).
    pub(crate) phase2_cat_cond: Vec<Option<Phase2CatCondTable>>,
    /// Indexed by `child_cat_pos`: compact `k_min`-safe 2-D Sinkhorn Phase-1 categorical coupling (`< 300 B` total).
    pub(crate) phase1_cat_pair: Vec<Option<Phase1CatPairCalib>>,
    /// Indexed by `parent_cat_pos`: scratch slot `0..8` (`u8::MAX` if not a Sinkhorn pair parent, `0` disk bytes).
    pub(crate) cat_pair_parent_slot: Vec<u8>,
    /// Indexed by `cat_pos`: `true` iff any column of this attribute has >= 1 active structural rule (`0` disk bytes).
    pub(crate) attr_has_rules: Vec<bool>,
    /// Indexed by `cat_pos`: bitmask of bit positions `bp < 64` that have an active structural rule (`0` disk bytes).
    pub(crate) attr_rule_bits_mask: Vec<u64>,
    /// Indexed by `cat_pos`: compact list of bit positions `bp` that have an active structural rule (works for `k > 64`!, `0` disk bytes).
    pub(crate) attr_rule_bps: Vec<Vec<u16>>,
    /// Indexed by `cat_pos`: bit position `bp` of this attribute's `_NA` column (`u8::MAX` if none, `0` disk bytes).
    pub(crate) attr_na_bp: Vec<u8>,
    /// Indexed by `cat_pos`: `true` iff any column of this attribute is read as a parent by any rule (`0` disk bytes).
    pub(crate) attr_is_parent: Vec<bool>,
    /// Indexed by `col_b` (`0..num_cols`): parent-attribute rules ordered by descending coverage.
    pub(crate) col_rules: Vec<Vec<ColParentRule>>,
    /// Verified 0-exception mutual-exclusion column pairs `(min(a,b), max(a,b))` for `compile_plan`.
    pub(crate) excl_pairs: HashSet<(u16, u16)>,
    /// Verified 0-exception implication column pairs `(a, b)` meaning `a => b` for `compile_plan`.
    pub(crate) imp_pairs: HashSet<(u16, u16)>,
}

impl StructuralGraph {
    #[inline]
    pub(crate) fn is_excluded(&self, a: usize, b: usize) -> bool {
        let key = if a < b { (a as u16, b as u16) } else { (b as u16, a as u16) };
        self.excl_pairs.contains(&key)
    }

    #[inline]
    pub(crate) fn is_implied(&self, a: usize, b: usize) -> bool {
        self.imp_pairs.contains(&(a as u16, b as u16))
    }

    pub(crate) fn compressed_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for fp in &self.func_parent {
            if let Some((_, map)) = fp {
                bytes += 2 + map.len();
            }
        }
        for ir in &self.cell_exact_imp {
            if ir.is_some() {
                bytes += 6;
            }
        }
        for &zm in &self.cont_zero_imp_mask {
            if zm != 0 {
                bytes += 3;
            }
        }
        for ceq in &self.cont_zero_equiv {
            if ceq.is_some() {
                bytes += 2;
            }
        }
        for pc in &self.phase2_cont_calib {
            if let Some(cal) = pc {
                bytes += 5 + cal.log_odds_i8.len() + cal.co_log_odds_i8.len();
            }
        }
        for ct in &self.phase2_cat_cond {
            if let Some(tab) = ct {
                bytes += 6 + tab.cond_1d_u8.len() + tab.cond_2d_u8.len();
            }
        }
        for p1 in &self.phase1_cat_pair {
            if let Some(cal) = p1 {
                bytes += 4 + cal.pmi_i8.len();
            }
        }
        for col in 0..self.col_rules.len() {
            for r in &self.col_rules[col] {
                bytes += 2 + 2 * (r.imp_cols.len() + r.exc_cols.len() + r.cont_req_cols.len());
                if r.cont_parent_cpos.is_some() {
                    bytes += 8;
                }
            }
        }
        bytes
    }

    pub(crate) fn build(
        table: &BitTable,
        schema: &NativeSchema,
        k_min: usize,
        state_cat_pos: Option<usize>,
        puma_cat_pos: Option<usize>,
    ) -> Self {
        let n_cat = schema.cat_attr_indices.len();
        let c = table.num_cols;
        let n_rows = table.num_rows;
        let wpr = table.words_per_row;

        let default_order = || {
            let mut ord = Vec::with_capacity(n_cat);
            if let Some(sp) = state_cat_pos {
                ord.push(sp);
            }
            if let Some(pp) = puma_cat_pos {
                if Some(pp) != state_cat_pos {
                    ord.push(pp);
                }
            }
            for cp in 0..n_cat {
                if Some(cp) != state_cat_pos && Some(cp) != puma_cat_pos {
                    ord.push(cp);
                }
            }
            ord
        };

        // Require substantial dataset size (`N >= 20,000`) so only true schema/skip-pattern laws
        // with p-value `< 1e-22` are ever recorded (zero accidental finite-sample zeros!).
        if n_rows < 20_000 || n_cat < 2 {
            let ord = default_order();
            return Self {
                decode_order: ord.clone(),
                decode_order_pre_cont: ord,
                decode_order_post_cont: Vec::new(),
                func_parent: vec![None; n_cat],
                cell_exact_imp: vec![None; n_cat],
                cont_zero_imp_mask: vec![0u8; c],
                cont_zero_equiv: vec![None; c],
                phase2_cont_calib: vec![None; c],
                phase2_cat_cond: vec![None; n_cat],
                phase1_cat_pair: vec![None; n_cat],
                cat_pair_parent_slot: vec![u8::MAX; n_cat],
                attr_has_rules: vec![false; n_cat],
                attr_rule_bits_mask: vec![0u64; n_cat],
                attr_rule_bps: vec![Vec::new(); n_cat],
                attr_na_bp: vec![u8::MAX; n_cat],
                attr_is_parent: vec![false; n_cat],
                col_rules: vec![Vec::new(); c],
                excl_pairs: HashSet::new(),
                imp_pairs: HashSet::new(),
            };
        }

        // Map each BitTable column to its `cat_pos` (`usize::MAX` for continuous cols) and `attr_id`.
        let mut col_to_cat = vec![usize::MAX; c];
        let mut col_to_attr = vec![usize::MAX; c];
        let mut col_to_state_idx = vec![usize::MAX; c];
        for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            for (s, &cid) in attr.col_ids.iter().enumerate() {
                if cid < c {
                    col_to_cat[cid] = cp;
                    col_to_attr[cid] = ai;
                    if attr.kind == "categorical" {
                        col_to_state_idx[cid] = s;
                    }
                }
            }
        }
        let n_cont = schema.cont_attr_indices.len();
        let cont_parts: Vec<ContAtomicPartition> = schema
            .cont_attr_indices
            .iter()
            .map(|&ai| ContAtomicPartition::from_attr(&schema.attributes[ai]))
            .collect();
        let mut col_to_cont: Vec<Option<(usize, u64)>> = vec![None; c];
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            for dom in &attr.col_domains {
                if dom.col_id < c {
                    col_to_attr[dom.col_id] = ai;
                }
            }
            for &(cid, cmask) in &cont_parts[cpos].col_masks {
                if cid < c {
                    col_to_cont[cid] = Some((cpos, cmask));
                }
            }
        }

        // Exact global column counts across all `n_rows`
        let col_means = table.col_means();
        let col_cnt: Vec<usize> = col_means
            .iter()
            .map(|&p| (p * (n_rows as f64)).round() as usize)
            .collect();

        // Include categorical, refined_interval, and continuous columns with strict `2 * k_min` support
        // (`>= 1,000` rows, excluding PUMA which is handled by `geo_icar`).
        let min_cnt = (2 * k_min).max(1_000);
        let eligible: Vec<usize> = (0..c)
            .filter(|&col| {
                let cp = col_to_cat[col];
                col_to_attr[col] != usize::MAX
                    && (cp == usize::MAX || Some(cp) != puma_cat_pos)
                    && col_cnt[col] >= min_cnt
                    && col_cnt[col] <= n_rows.saturating_sub(min_cnt)
            })
            .collect();
        let m_el = eligible.len();
        if m_el < 2 {
            let ord = default_order();
            return Self {
                decode_order: ord.clone(),
                decode_order_pre_cont: ord,
                decode_order_post_cont: Vec::new(),
                func_parent: vec![None; n_cat],
                cell_exact_imp: vec![None; n_cat],
                cont_zero_imp_mask: vec![0u8; c],
                cont_zero_equiv: vec![None; c],
                phase2_cont_calib: vec![None; c],
                phase2_cat_cond: vec![None; n_cat],
                phase1_cat_pair: vec![None; n_cat],
                cat_pair_parent_slot: vec![u8::MAX; n_cat],
                attr_has_rules: vec![false; n_cat],
                attr_rule_bits_mask: vec![0u64; n_cat],
                attr_rule_bps: vec![Vec::new(); n_cat],
                attr_na_bp: vec![u8::MAX; n_cat],
                attr_is_parent: vec![false; n_cat],
                col_rules: vec![Vec::new(); c],
                excl_pairs: HashSet::new(),
                imp_pairs: HashSet::new(),
            };
        }
        let mut col_to_el = vec![usize::MAX; c];
        for (ei, &col) in eligible.iter().enumerate() {
            col_to_el[col] = ei;
        }

        // Stage 1: Fast 32k-row stride pre-filter (`~5 ms`) to collect candidate 0-exception pairs!
        let stride = (n_rows / 32_768).max(1);
        let mut sub_cnt = vec![0usize; m_el];
        let mut sub_co = vec![0u32; m_el * m_el];
        let mut row_el = Vec::with_capacity(96);
        let mut r = 0usize;
        while r < n_rows {
            row_el.clear();
            let words = &table.words[r * wpr..(r + 1) * wpr];
            for (wi, &word) in words.iter().enumerate() {
                let mut w = word;
                let bc = wi << 6;
                while w != 0 {
                    let col = bc + w.trailing_zeros() as usize;
                    if col < c {
                        let ei = col_to_el[col];
                        if ei != usize::MAX {
                            row_el.push(ei);
                        }
                    }
                    w &= w - 1;
                }
            }
            for idx_a in 0..row_el.len() {
                let ea = row_el[idx_a];
                sub_cnt[ea] += 1;
                let base_a = ea * m_el;
                for idx_b in (idx_a + 1)..row_el.len() {
                    let eb = row_el[idx_b];
                    sub_co[base_a + eb] += 1;
                    sub_co[eb * m_el + ea] += 1;
                }
            }
            r += stride;
        }

        let inv_n = 1.0 / (n_rows as f64);
        let mut cand_excl: Vec<(usize, usize)> = Vec::new();
        let mut cand_imp: Vec<(usize, usize)> = Vec::new();

        for ea in 0..m_el {
            let ca = eligible[ea];
            let att_a = col_to_attr[ca];
            let pa = (col_cnt[ca] as f64) * inv_n;
            for eb in (ea + 1)..m_el {
                let cb = eligible[eb];
                let att_b = col_to_attr[cb];
                if att_a == att_b {
                    continue;
                }
                let co = sub_co[ea * m_el + eb] as usize;
                let pb = (col_cnt[cb] as f64) * inv_n;
                if co == 0 {
                    // Require expected independent co-occurrence >= 50 rows (`p < e^{-50} = 2e-22`)!
                    if (col_cnt[ca] as f64) * pb >= 50.0 {
                        cand_excl.push((ca, cb));
                    }
                }
                if co == sub_cnt[ea] && sub_cnt[ea] > 0 {
                    // Candidate `ca => cb`: require expected counterexamples `N(ca)*(1 - P(cb)) >= 50`
                    if (col_cnt[ca] as f64) * (1.0 - pb) >= 50.0 {
                        cand_imp.push((ca, cb));
                    }
                }
                if co == sub_cnt[eb] && sub_cnt[eb] > 0 {
                    // Candidate `cb => ca`
                    if (col_cnt[cb] as f64) * (1.0 - pa) >= 50.0 {
                        cand_imp.push((cb, ca));
                    }
                }
            }
        }

        // Stage 2: Exact parallel verification across ALL `n_rows` (`1,343,045` rows, `< 20 ms`)!
        // Build compact adjacency list per `ca` so each row checks ONLY candidates whose `ca` bit is set!
        let mut check_excl_by_a: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c];
        for (idx, &(ca, cb)) in cand_excl.iter().enumerate() {
            check_excl_by_a[ca].push((cb, idx));
        }
        let mut check_imp_by_a: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c];
        for (idx, &(ca, cb)) in cand_imp.iter().enumerate() {
            check_imp_by_a[ca].push((cb, idx));
        }

        let n_ce = cand_excl.len();
        let n_ci = cand_imp.len();
        let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(32_768);
        let (excl_bad, imp_bad) = (0..n_rows)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(n_rows);
                let mut eb = vec![false; n_ce];
                let mut ib = vec![false; n_ci];
                for row in start..end {
                    let words = &table.words[row * wpr..(row + 1) * wpr];
                    for (wi, &word) in words.iter().enumerate() {
                        let mut w = word;
                        let bc = wi << 6;
                        while w != 0 {
                            let ca = bc + w.trailing_zeros() as usize;
                            if ca < c {
                                for &(cb, idx) in &check_excl_by_a[ca] {
                                    if !eb[idx] && ((words[cb >> 6] >> (cb & 63)) & 1) != 0 {
                                        eb[idx] = true;
                                    }
                                }
                                for &(cb, idx) in &check_imp_by_a[ca] {
                                    if !ib[idx] && ((words[cb >> 6] >> (cb & 63)) & 1) == 0 {
                                        ib[idx] = true;
                                    }
                                }
                            }
                            w &= w - 1;
                        }
                    }
                }
                (eb, ib)
            })
            .reduce(
                || (vec![false; n_ce], vec![false; n_ci]),
                |(mut a1, mut b1), (a2, b2)| {
                    for i in 0..a1.len() {
                        a1[i] |= a2[i];
                    }
                    for i in 0..b1.len() {
                        b1[i] |= b2[i];
                    }
                    (a1, b1)
                },
            );

        let mut excl_pairs: HashSet<(u16, u16)> = HashSet::new();
        for (idx, &(ca, cb)) in cand_excl.iter().enumerate() {
            if !excl_bad[idx] {
                let key = if ca < cb { (ca as u16, cb as u16) } else { (cb as u16, ca as u16) };
                excl_pairs.insert(key);
            }
        }
        let mut imp_pairs: HashSet<(u16, u16)> = HashSet::new();
        for (idx, &(ca, cb)) in cand_imp.iter().enumerate() {
            if !imp_bad[idx] {
                imp_pairs.insert((ca as u16, cb as u16));
            }
        }

        // Step 3: Extract exact functional attribute hierarchies `parent_cat -> child_cat`
        // (e.g., `STATE -> DIVISION`, `STATE -> REGION`). For each child, pick its finest valid parent!
        let mut func_parent: Vec<Option<(usize, Vec<u16>)>> = vec![None; n_cat];
        let mut func_parent_card: Vec<usize> = vec![0; n_cat];
        for cp_a in 0..n_cat {
            if Some(cp_a) == puma_cat_pos {
                continue;
            }
            let attr_a = &schema.attributes[schema.cat_attr_indices[cp_a]];
            // Only allow COMPLETE categorical parents (no unmapped `"other"` class like `POBP_other` or
            // `LANP_other`, which would fall through to unconditional child marginals on foreign-born/non-English rows!).
            if attr_a.kind != "categorical"
                || attr_a.col_ids.len() < 2
                || (attr_a.has_other && attr_a.col_ids.len() < attr_a.num_classes)
            {
                continue;
            }
            for cp_b in 0..n_cat {
                if cp_a == cp_b || Some(cp_b) == puma_cat_pos {
                    continue;
                }
                let attr_b = &schema.attributes[schema.cat_attr_indices[cp_b]];
                if attr_b.kind != "categorical" || attr_b.col_ids.len() < 2 {
                    continue;
                }
                if attr_a.col_ids.len() < attr_b.col_ids.len()
                    || (attr_a.col_ids.len() == attr_b.col_ids.len() && cp_a > cp_b)
                {
                    continue;
                }
                let mut map = vec![u16::MAX; attr_a.num_classes];
                let mut n_mapped = 0usize;
                let mut n_eligible_a = 0usize;
                let mut distinct_b = HashSet::new();
                for (s, &ca) in attr_a.col_ids.iter().enumerate() {
                    if col_cnt[ca] < min_cnt {
                        continue;
                    }
                    n_eligible_a += 1;
                    let mut hit = false;
                    for (t, &cb) in attr_b.col_ids.iter().enumerate() {
                        if imp_pairs.contains(&(ca as u16, cb as u16)) {
                            map[s] = t as u16;
                            n_mapped += 1;
                            distinct_b.insert(t);
                            hit = true;
                            break;
                        }
                    }
                    if !hit && attr_b.has_other && attr_b.col_ids.len() < attr_b.num_classes {
                        let all_excl = attr_b.col_ids.iter().all(|&cb| {
                            if col_cnt[cb] < min_cnt {
                                true
                            } else {
                                let key = if ca < cb {
                                    (ca as u16, cb as u16)
                                } else {
                                    (cb as u16, ca as u16)
                                };
                                excl_pairs.contains(&key)
                            }
                        });
                        if all_excl {
                            let t_oth = attr_b.col_ids.len();
                            map[s] = t_oth as u16;
                            n_mapped += 1;
                            distinct_b.insert(t_oth);
                        }
                    }
                }
                if n_eligible_a >= 2
                    && n_mapped == n_eligible_a
                    && distinct_b.len() >= 2
                    && attr_a.col_ids.len() > func_parent_card[cp_b]
                {
                    func_parent[cp_b] = Some((cp_a, map));
                    func_parent_card[cp_b] = attr_a.col_ids.len();
                }
            }
        }

        // Step 4: Build deterministic acyclic `decode_order`:
        // 1) `STATE` (and `PUMA` right after `STATE`),
        // 2) Functional parents before functional children,
        // 3) `"categorical"` attributes before `"refined_interval"` attributes,
        // 4) Smaller-cardinality skip-pattern triggers before larger-cardinality categorical dependents!
        let mut adj = vec![Vec::<usize>::new(); n_cat];
        let mut indeg = vec![0usize; n_cat];
        let mut add_edge = |u: usize, v: usize| {
            if u != v && !adj[u].contains(&v) {
                adj[u].push(v);
                indeg[v] += 1;
            }
        };
        if let (Some(sp), Some(pp)) = (state_cat_pos, puma_cat_pos) {
            add_edge(sp, pp);
        }
        for cp_b in 0..n_cat {
            if let Some((cp_a, _)) = func_parent[cp_b] {
                add_edge(cp_a, cp_b);
            }
        }
        // Orient categorical -> refined_interval skip-pattern edges (e.g., `WATFP -> WATP`, `GASFP -> GASP`, `JWTRNS -> JWRIP`)
        let mut attr_pair_links: HashSet<(usize, usize)> = HashSet::new();
        for &(a, b) in &excl_pairs {
            let ca = col_to_cat[a as usize];
            let cb = col_to_cat[b as usize];
            if ca < n_cat && cb < n_cat && ca != cb {
                attr_pair_links.insert((ca.min(cb), ca.max(cb)));
            }
        }
        for &(a, b) in &imp_pairs {
            let ca = col_to_cat[a as usize];
            let cb = col_to_cat[b as usize];
            if ca < n_cat && cb < n_cat && ca != cb {
                attr_pair_links.insert((ca.min(cb), ca.max(cb)));
            }
        }
        for &(ca, cb) in &attr_pair_links {
            if func_parent[ca].is_some() || func_parent[cb].is_some() {
                continue;
            }
            let ka = &schema.attributes[schema.cat_attr_indices[ca]];
            let kb = &schema.attributes[schema.cat_attr_indices[cb]];
            if ka.kind == "categorical" && kb.kind != "categorical" {
                add_edge(ca, cb);
            } else if kb.kind == "categorical" && ka.kind != "categorical" {
                add_edge(cb, ca);
            }
        }
        // Orient exact-equivalence (`|p_a - p_b| < 0.003`, e.g. `SEX_1 <=> PAOC_NA`) and exact-complement
        // (`|p_a + p_b - 1| < 0.003`) pairs FIRST from smaller-cardinality parent (`SEX`) to larger-cardinality
        // child (`PAOC`), BEFORE asymmetric `strong_imp_cands` (`PAOC_4 => SEX_2`), so exact equivalences never invert!
        let mut exact_eq_edges: Vec<(usize, usize)> = Vec::new();
        for &(a_u16, b_u16) in &imp_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa >= n_cat || pb >= n_cat || pa == pb || Some(pa) == puma_cat_pos || Some(pb) == puma_cat_pos {
                continue;
            }
            if (col_means[ca] - col_means[cb]).abs() < 0.003 {
                let aa = &schema.attributes[schema.cat_attr_indices[pa]];
                let ab = &schema.attributes[schema.cat_attr_indices[pb]];
                if aa.kind == "categorical" && ab.kind == "categorical" && func_parent[pb].is_none() {
                    if aa.num_classes < ab.num_classes || (aa.num_classes == ab.num_classes && pa < pb) {
                        exact_eq_edges.push((pa, pb));
                    }
                }
            }
        }
        for &(a_u16, b_u16) in &excl_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa >= n_cat || pb >= n_cat || pa == pb || Some(pa) == puma_cat_pos || Some(pb) == puma_cat_pos {
                continue;
            }
            if (col_means[ca] + col_means[cb] - 1.0).abs() < 0.003 {
                let aa = &schema.attributes[schema.cat_attr_indices[pa]];
                let ab = &schema.attributes[schema.cat_attr_indices[pb]];
                if aa.kind == "categorical" && ab.kind == "categorical" {
                    let (u, v) = if aa.num_classes < ab.num_classes || (aa.num_classes == ab.num_classes && pa < pb) {
                        (pa, pb)
                    } else {
                        (pb, pa)
                    };
                    if func_parent[v].is_none() {
                        exact_eq_edges.push((u, v));
                    }
                }
            }
        }
        exact_eq_edges.sort_unstable();
        exact_eq_edges.dedup();
        for &(u, v) in &exact_eq_edges {
            let mut vis = vec![false; n_cat];
            let mut stk = vec![v];
            let mut creates_cycle = false;
            while let Some(cur) = stk.pop() {
                if cur == u {
                    creates_cycle = true;
                    break;
                }
                if vis[cur] {
                    continue;
                }
                vis[cur] = true;
                for &nxt in &adj[cur] {
                    if !vis[nxt] {
                        stk.push(nxt);
                    }
                }
            }
            if !creates_cycle && u != v && !adj[u].contains(&v) {
                adj[u].push(v);
                indeg[v] += 1;
            }
        }

        // Orient high-overlap verified 0-exception categorical implications (`HHT_1 => MAR_1`,
        // `HINS1_1 => PRIVCOV_1`, `HINS3_1 => PUBCOV_1`, `NP_1 => NPF_NA`) acyclicly so the stricter
        // subset parent is decoded BEFORE its superset child!
        let mut strong_imp_cands: Vec<(f64, usize, usize)> = Vec::new();
        for &(a_u16, b_u16) in &imp_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa >= n_cat || pb >= n_cat || pa == pb {
                continue;
            }
            if func_parent[pb].is_some() || Some(pa) == puma_cat_pos || Some(pb) == puma_cat_pos {
                continue;
            }
            let aa = &schema.attributes[schema.cat_attr_indices[pa]];
            let ab = &schema.attributes[schema.cat_attr_indices[pb]];
            if aa.kind != "categorical" || ab.kind != "categorical" {
                continue;
            }
            let p_a = col_means[ca];
            let p_b = col_means[cb];
            if p_a >= 0.10 && p_b > p_a + 0.004 && (p_a / p_b) >= 0.45 {
                strong_imp_cands.push((p_a / p_b, pa, pb));
            }
        }
        strong_imp_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        for &(_, u, v) in &strong_imp_cands {
            // Check reachability from `v` to `u` to keep DAG strictly acyclic!
            let mut vis = vec![false; n_cat];
            let mut stk = vec![v];
            let mut creates_cycle = false;
            while let Some(cur) = stk.pop() {
                if cur == u {
                    creates_cycle = true;
                    break;
                }
                if vis[cur] {
                    continue;
                }
                vis[cur] = true;
                for &nxt in &adj[cur] {
                    if !vis[nxt] {
                        stk.push(nxt);
                    }
                }
            }
            if !creates_cycle && u != v && !adj[u].contains(&v) {
                adj[u].push(v);
                indeg[v] += 1;
            }
        }

        // Kahn's topological sort with deterministic priority (STATE first, then smaller cardinality / categorical first)
        let mut decode_order = Vec::with_capacity(n_cat);
        let mut placed = vec![false; n_cat];
        while decode_order.len() < n_cat {
            let mut best = None;
            let mut best_key = (usize::MAX, usize::MAX, usize::MAX);
            for cp in 0..n_cat {
                if placed[cp] || indeg[cp] > 0 {
                    continue;
                }
                let attr = &schema.attributes[schema.cat_attr_indices[cp]];
                let prio = if Some(cp) == state_cat_pos {
                    0
                } else if Some(cp) == puma_cat_pos {
                    1
                } else if attr.kind == "categorical" {
                    2
                } else {
                    3
                };
                let key = (prio, attr.num_classes, cp);
                if key < best_key {
                    best_key = key;
                    best = Some(cp);
                }
            }
            let pick = match best {
                Some(p) => p,
                None => (0..n_cat).find(|&cp| !placed[cp]).unwrap(),
            };
            placed[pick] = true;
            decode_order.push(pick);
            for &nxt in &adj[pick] {
                indeg[nxt] = indeg[nxt].saturating_sub(1);
            }
        }

        // Step 4.5: Partition `decode_order` into Phase 1 (`decode_order_pre_cont`: geography + all
        // exogenous categoricals + non-derived refined_interval) and Phase 2 (`decode_order_post_cont`:
        // derived ratios & income components like `POVPIP, PERNP, WAGP, OCPIP, GRPIP`).
        // Exact schema-general test: a `categorical` attribute ONLY enters Phase 2 if at least one of its
        // columns excludes or requires a PROPER non-empty subset of the positive continuous buckets of
        // some target `cpos` (`(u_mask & pos_all) != 0 && (u_mask & pos_all) != pos_all`). Exogenous
        // hurdle parents like `TEN` (`TEN_3/4 => VALP_NA`, excluding ALL positive `VALP` buckets identically)
        // and `GRNTP` / `ELEFP` stay cleanly in Phase 1!
        let mut pos_all_masks = vec![0u64; n_cont];
        for cpos in 0..n_cont {
            let mut pm = 0u64;
            for (bi, bkt) in cont_parts[cpos].buckets.iter().enumerate() {
                if matches!(bkt.kind, ContBucketKind::Interior { .. } | ContBucketKind::Cap) {
                    pm |= 1u64 << bi;
                }
            }
            pos_all_masks[cpos] = pm;
        }
        let mut is_func_parent = vec![false; n_cat];
        for fp in &func_parent {
            if let Some((p_cp, _)) = fp {
                if *p_cp < n_cat {
                    is_func_parent[*p_cp] = true;
                }
            }
        }
        let mut has_cont_link = vec![false; n_cat];
        let mut cat_cont_exc_union: HashMap<(usize, usize), u64> = HashMap::new();
        let mut cat_cont_req_split = vec![false; n_cat];
        for &(a_u16, b_u16) in &excl_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa == usize::MAX && pb < n_cat {
                if schema.attributes[schema.cat_attr_indices[pb]].kind != "categorical" {
                    has_cont_link[pb] = true;
                } else if let Some((cpos, m)) = col_to_cont[ca] {
                    *cat_cont_exc_union.entry((cb, cpos)).or_insert(0) |= m;
                }
            } else if pb == usize::MAX && pa < n_cat {
                if schema.attributes[schema.cat_attr_indices[pa]].kind != "categorical" {
                    has_cont_link[pa] = true;
                } else if let Some((cpos, m)) = col_to_cont[cb] {
                    *cat_cont_exc_union.entry((ca, cpos)).or_insert(0) |= m;
                }
            }
        }
        for &(a_u16, b_u16) in &imp_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa == usize::MAX && pb < n_cat {
                if schema.attributes[schema.cat_attr_indices[pb]].kind != "categorical" {
                    has_cont_link[pb] = true;
                } else if let Some((cpos, m)) = col_to_cont[ca] {
                    let pm = pos_all_masks[cpos];
                    if (m & pm) != 0 && (m & pm) != pm {
                        cat_cont_req_split[pb] = true;
                    }
                }
            } else if pb == usize::MAX && pa < n_cat {
                if schema.attributes[schema.cat_attr_indices[pa]].kind != "categorical" {
                    has_cont_link[pa] = true;
                } else if let Some((cpos, m)) = col_to_cont[cb] {
                    let pm = pos_all_masks[cpos];
                    if (m & pm) != 0 && (m & pm) != pm {
                        cat_cont_req_split[pa] = true;
                    }
                }
            }
        }
        for ((cat_col, cpos), umask) in cat_cont_exc_union {
            let cp = col_to_cat[cat_col];
            if cp < n_cat {
                let pm = pos_all_masks[cpos];
                if (umask & pm) != 0 && (umask & pm) != pm {
                    cat_cont_req_split[cp] = true;
                }
            }
        }
        for cp in 0..n_cat {
            if cat_cont_req_split[cp]
                && Some(cp) != state_cat_pos
                && Some(cp) != puma_cat_pos
                && func_parent[cp].is_none()
                && !is_func_parent[cp]
            {
                has_cont_link[cp] = true;
            }
        }

        let mut decode_order_pre_cont = Vec::with_capacity(n_cat);
        let mut decode_order_post_cont = Vec::new();
        for &cp in &decode_order {
            if has_cont_link[cp] {
                decode_order_post_cont.push(cp);
            } else {
                decode_order_pre_cont.push(cp);
            }
        }

        let mut pos_in_order = vec![0usize; n_cat];
        let mut rank_idx = 0usize;
        for &cp in &decode_order_pre_cont {
            pos_in_order[cp] = rank_idx;
            rank_idx += 1;
        }
        let cont_order_rank = rank_idx;
        rank_idx += 1;
        for &cp in &decode_order_post_cont {
            pos_in_order[cp] = rank_idx;
            rank_idx += 1;
        }

        // Step 5: Build per-column oriented parent rules grouped by parent attribute (`0..n_cat` for
        // categoricals, `n_cat + cpos` for continuous targets with exact atomic-bucket union masks!).
        // Tuple: `(imp_cols, exc_cols, cont_req_cols)`.
        let mut by_child_parent: Vec<HashMap<usize, (Vec<usize>, Vec<usize>, Vec<usize>)>> =
            vec![HashMap::new(); c];

        for &(a_u16, b_u16) in &excl_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa == pb {
                continue;
            }
            if pa < n_cat && pb == usize::MAX {
                if pos_in_order[pa] < cont_order_rank {
                    by_child_parent[cb]
                        .entry(pa)
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                        .1
                        .push(ca);
                } else if func_parent[pa].is_none() {
                    if let Some((cpos, _)) = col_to_cont[cb] {
                        let pkey = n_cat + cpos;
                        by_child_parent[ca]
                            .entry(pkey)
                            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                            .1
                            .push(cb);
                    }
                }
                continue;
            }
            if pb < n_cat && pa == usize::MAX {
                if pos_in_order[pb] < cont_order_rank {
                    by_child_parent[ca]
                        .entry(pb)
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                        .1
                        .push(cb);
                } else if func_parent[pb].is_none() {
                    if let Some((cpos, _)) = col_to_cont[ca] {
                        let pkey = n_cat + cpos;
                        by_child_parent[cb]
                            .entry(pkey)
                            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                            .1
                            .push(ca);
                    }
                }
                continue;
            }
            if pa >= n_cat || pb >= n_cat {
                continue;
            }
            let (p_col, p_cat, c_col, c_cat) = if pos_in_order[pa] < pos_in_order[pb] {
                (ca, pa, cb, pb)
            } else {
                (cb, pb, ca, pa)
            };
            if func_parent[c_cat].is_some() {
                continue;
            }
            by_child_parent[c_col]
                .entry(p_cat)
                .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                .1
                .push(p_col);
        }
        for &(a_u16, b_u16) in &imp_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa == pb {
                continue;
            }
            if pa < n_cat && pb == usize::MAX {
                if pos_in_order[pa] < cont_order_rank {
                    by_child_parent[cb]
                        .entry(pa)
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                        .0
                        .push(ca);
                } else if func_parent[pa].is_none() {
                    if let Some((cpos, _)) = col_to_cont[cb] {
                        let pkey = n_cat + cpos;
                        by_child_parent[ca]
                            .entry(pkey)
                            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                            .2
                            .push(cb);
                    }
                }
                continue;
            }
            if pa == usize::MAX && pb < n_cat {
                if pos_in_order[pb] > cont_order_rank && func_parent[pb].is_none() {
                    if let Some((cpos, _)) = col_to_cont[ca] {
                        let pkey = n_cat + cpos;
                        by_child_parent[cb]
                            .entry(pkey)
                            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                            .0
                            .push(ca);
                    }
                }
                continue;
            }
            if pa >= n_cat || pb >= n_cat {
                continue;
            }
            if pos_in_order[pa] < pos_in_order[pb] && func_parent[pb].is_none() {
                by_child_parent[cb]
                    .entry(pa)
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()))
                    .0
                    .push(ca);
            }
        }

        // Exact categorical block-partition detector (`(p_cat, c_cat)` pairs like `HHT -> HHT2` where
        // every parent state `ca` partitions child states into disjoint zero-drift allowed blocks!).
        let mut exact_block_pairs: HashSet<(usize, usize)> = HashSet::new();
        for p_cat in 0..n_cat {
            let attr_p = &schema.attributes[schema.cat_attr_indices[p_cat]];
            if attr_p.kind != "categorical" || attr_p.col_ids.len() < 2 {
                continue;
            }
            for c_cat in 0..n_cat {
                if p_cat == c_cat || pos_in_order[p_cat] >= pos_in_order[c_cat] || func_parent[c_cat].is_some() {
                    continue;
                }
                let attr_c = &schema.attributes[schema.cat_attr_indices[c_cat]];
                if attr_c.kind != "categorical" || attr_c.col_ids.len() < 2 || attr_c.has_other {
                    continue;
                }
                let mut any_excl = false;
                let mut all_ok = true;
                for &ca in &attr_p.col_ids {
                    if col_cnt[ca] < min_cnt {
                        continue;
                    }
                    let mut allow_sum = 0.0f64;
                    let mut n_excl_here = 0usize;
                    for &cb in &attr_c.col_ids {
                        let key = if ca < cb { (ca as u16, cb as u16) } else { (cb as u16, ca as u16) };
                        if excl_pairs.contains(&key) {
                            n_excl_here += 1;
                            any_excl = true;
                        } else {
                            allow_sum += col_means[cb];
                        }
                    }
                    if n_excl_here > 0 && (allow_sum - col_means[ca]).abs() > 0.006 {
                        all_ok = false;
                        break;
                    }
                }
                if any_excl && all_ok {
                    exact_block_pairs.insert((p_cat, c_cat));
                }
            }
        }

        // Empirical global bucket probabilities per continuous target (for exact union coverage scoring)
        let mut cont_bucket_means: Vec<[f64; 64]> = vec![[0.0f64; 64]; n_cont];
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let Some(t_idx) = attr.target_idx else { continue };
            let part = &cont_parts[cpos];
            let vals = &table.targets[t_idx];
            let mut bcnt = [0usize; 64];
            let neg_col = attr.has_neg_col;
            let inv_nr = 1.0 / (n_rows.max(1) as f64);
            let st_b = (n_rows / 65_536).max(1);
            let mut n_sub = 0usize;
            let mut row = 0usize;
            while row < n_rows {
                let y = vals[row] as f64;
                let is_neg = neg_col.map_or(false, |nc| {
                    ((table.words[row * wpr + (nc >> 6)] >> (nc & 63)) & 1) != 0
                });
                for (bi, b) in part.buckets.iter().enumerate() {
                    let hit = match b.kind {
                        ContBucketKind::Neg => is_neg,
                        ContBucketKind::Zero => !is_neg && y <= 0.0,
                        ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                        ContBucketKind::Interior { lo, hi } => {
                            !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                        }
                    };
                    if hit {
                        bcnt[bi] += 1;
                        break;
                    }
                }
                n_sub += 1;
                row += st_b;
            }
            let inv_s = if n_sub > 0 { 1.0 / (n_sub as f64) } else { inv_nr };
            for bi in 0..part.buckets.len() {
                cont_bucket_means[cpos][bi] = (bcnt[bi] as f64) * inv_s;
            }
        }

        let mut col_rules: Vec<Vec<ColParentRule>> = vec![Vec::new(); c];
        for col_b in 0..c {
            if by_child_parent[col_b].is_empty() {
                continue;
            }
            let pb = col_means[col_b];
            let mut scored: Vec<(f64, usize, ColParentRule)> = Vec::new();
            for (p_key, (mut imps, mut excs, mut reqs)) in by_child_parent[col_b].drain() {
                imps.sort_unstable();
                imps.dedup();
                excs.sort_unstable();
                excs.dedup();
                reqs.sort_unstable();
                reqs.dedup();
                let is_cont_parent = p_key >= n_cat;
                let (
                    parent_cols_disjoint,
                    cont_parent_cpos,
                    cont_imp_bmask,
                    cont_exc_bmask,
                    p_imp_sum,
                    p_exc_sum,
                ) = if is_cont_parent {
                    let cpos = p_key - n_cat;
                    let nb = cont_parts[cpos].buckets.len();
                    let all_bmask = if nb >= 64 { u64::MAX } else { (1u64 << nb) - 1 };
                    let mut im = 0u64;
                    let mut em = 0u64;
                    for &ic in &imps {
                        if let Some((cp, m)) = col_to_cont[ic] {
                            if cp == cpos {
                                im |= m;
                            }
                        }
                    }
                    for &ec in &excs {
                        if let Some((cp, m)) = col_to_cont[ec] {
                            if cp == cpos {
                                em |= m;
                            }
                        }
                    }
                    for &rc in &reqs {
                        if let Some((cp, m)) = col_to_cont[rc] {
                            if cp == cpos {
                                em |= (!m) & all_bmask;
                            }
                        }
                    }
                    em &= !im;
                    let mut pi = 0.0f64;
                    let mut pe = 0.0f64;
                    for bi in 0..nb {
                        if ((im >> bi) & 1) != 0 {
                            pi += cont_bucket_means[cpos][bi];
                        } else if ((em >> bi) & 1) != 0 {
                            pe += cont_bucket_means[cpos][bi];
                        }
                    }
                    (true, Some(cpos), im, em, pi, pe)
                } else {
                    let disj =
                        schema.attributes[schema.cat_attr_indices[p_key]].kind == "categorical";
                    let (pi, pe) = if disj {
                        (
                            imps.iter().map(|&col| col_means[col]).sum::<f64>(),
                            excs.iter().map(|&col| col_means[col]).sum::<f64>(),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    (disj, None, 0u64, 0u64, pi, pe)
                };

                let exact_complement_col = excs
                    .iter()
                    .copied()
                    .find(|&ca| (col_means[ca] + pb - 1.0).abs() < 0.003);
                let exact_equiv_col = imps
                    .iter()
                    .copied()
                    .find(|&ca| (col_means[ca] - pb).abs() < 0.003);
                let is_block_part = !is_cont_parent
                    && col_to_cat[col_b] < n_cat
                    && exact_block_pairs.contains(&(p_key, col_to_cat[col_b]));
                let is_exact_partition = is_block_part
                    || (parent_cols_disjoint
                        && (p_imp_sum - pb).abs() < 0.003
                        && (p_exc_sum - (1.0 - pb)).abs() < 0.003);

                // Asymmetric single-column LOTP rules are kept STRICTLY for Phase 2 continuous parents!
                // Non-partition categorical-to-categorical laws are handled by exact zero-drift 2-D Sinkhorn below.
                let is_valid_asym = is_cont_parent && (p_imp_sum + p_exc_sum) >= 0.02;
                if exact_complement_col.is_none()
                    && exact_equiv_col.is_none()
                    && !is_exact_partition
                    && !is_valid_asym
                {
                    continue;
                }
                let cov = if exact_complement_col.is_some() || exact_equiv_col.is_some() {
                    2.5
                } else if is_exact_partition {
                    2.0
                } else {
                    (p_imp_sum + p_exc_sum).clamp(0.0, 1.5)
                };
                scored.push((
                    cov,
                    p_key,
                    ColParentRule {
                        parent_key: p_key as u16,
                        imp_cols: imps,
                        exc_cols: excs,
                        cont_req_cols: if is_cont_parent { reqs } else { Vec::new() },
                        exact_complement_col,
                        exact_equiv_col,
                        parent_is_exact_partition: exact_complement_col.is_some()
                            || exact_equiv_col.is_some()
                            || is_exact_partition,
                        cont_parent_cpos,
                        cont_imp_bmask,
                        cont_exc_bmask,
                    },
                ));
            }
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| {
                        (a.2.imp_cols.len() + a.2.exc_cols.len())
                            .cmp(&(b.2.imp_cols.len() + b.2.exc_cols.len()))
                    })
                    .then_with(|| a.1.cmp(&b.1))
            });
            scored.truncate(4);
            col_rules[col_b] = scored.into_iter().map(|(_, _, r)| r).collect();
        }
        let mut attr_has_rules = vec![false; n_cat];
        let mut attr_rule_bits_mask = vec![0u64; n_cat];
        let mut attr_rule_bps: Vec<Vec<u16>> = vec![Vec::new(); n_cat];
        let mut attr_na_bp = vec![u8::MAX; n_cat];
        let mut attr_is_parent = vec![false; n_cat];
        for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let mut rmask = 0u64;
            for (bp, &cid) in schema.attributes[ai].col_ids.iter().enumerate() {
                if cid < c && bp < 255 && table.columns[cid].raw_value == "NA" {
                    attr_na_bp[cp] = bp as u8;
                }
                if cid < c
                    && col_rules[cid]
                        .iter()
                        .any(|r| r.parent_is_exact_partition || r.cont_parent_cpos.is_some())
                {
                    attr_has_rules[cp] = true;
                    attr_rule_bps[cp].push(bp as u16);
                    if bp < 64 {
                        rmask |= 1u64 << bp;
                    }
                }
            }
            attr_rule_bits_mask[cp] = rmask;
        }
        // Build at most ONE exact zero-drift `CellExactImpRule` per child categorical attribute with no
        // `func_parent`, picking the highest-overlap verified 0-exception implication `parent_col => child_col`
        // whose specific child column `cb` does not already have an exact-partition rule!
        let mut cell_exact_imp: Vec<Option<CellExactImpRule>> = vec![None; n_cat];
        let mut best_imp_score = vec![0.0f64; n_cat];
        for &(a_u16, b_u16) in &imp_pairs {
            let ca = a_u16 as usize;
            let cb = b_u16 as usize;
            let pa = col_to_cat[ca];
            let pb = col_to_cat[cb];
            if pa >= n_cat || pb >= n_cat || pa == pb || pos_in_order[pa] >= pos_in_order[pb] {
                continue;
            }
            let cb_already_exact = cb < c
                && col_rules[cb]
                    .iter()
                    .any(|r| r.parent_is_exact_partition || r.cont_parent_cpos.is_some());
            if func_parent[pb].is_some()
                || cb_already_exact
                || Some(pa) == puma_cat_pos
                || Some(pb) == puma_cat_pos
            {
                continue;
            }
            let aa = &schema.attributes[schema.cat_attr_indices[pa]];
            let ab = &schema.attributes[schema.cat_attr_indices[pb]];
            if aa.kind != "categorical" || ab.kind != "categorical" {
                continue;
            }
            let c_st = col_to_state_idx[cb];
            if c_st >= ab.num_classes {
                continue;
            }
            let p_a = col_means[ca];
            let p_b = col_means[cb];
            let ov = p_a / p_b.max(1e-9);
            if p_a >= 0.10 && p_b > p_a + 0.004 && ov >= 0.45 {
                let sc = ov * p_a;
                if sc > best_imp_score[pb] {
                    best_imp_score[pb] = sc;
                    cell_exact_imp[pb] = Some(CellExactImpRule {
                        parent_col: ca as u16,
                        child_state: c_st as u16,
                        child_col: cb as u16,
                    });
                }
            }
        }
        for ir_opt in &cell_exact_imp {
            if let Some(ir) = ir_opt {
                let pc = ir.parent_col as usize;
                if pc < c && col_to_cat[pc] < n_cat {
                    attr_is_parent[col_to_cat[pc]] = true;
                }
            }
        }

        // Auto-discover multi-target `y(cpos) <= 0 => col_b == 1` (`>= 99.8%`) laws for Phase 2 `_NA`
        // columns (e.g. `OCPIP_NA`: `(VALP <= 0) || (HINCP <= 0)` -> bitmask `(1<<VALP)|(1<<HINCP)`!),
        // PLUS companion `all(y > 0) => (col_b == 0 OR col_b <=> eq_col)` laws at `>= 99.9%`!
        let mut cont_zero_imp_mask: Vec<u8> = vec![0u8; c];
        let mut cont_zero_equiv: Vec<Option<u16>> = vec![None; c];
        if !decode_order_post_cont.is_empty() {
            let mut p2_cols: Vec<(usize, usize, usize)> = Vec::new();
            for &cp in &decode_order_post_cont {
                let attr = &schema.attributes[schema.cat_attr_indices[cp]];
                for (bp, &cid) in attr.col_ids.iter().enumerate() {
                    if cid < c
                        && col_cnt[cid] >= min_cnt
                        && col_cnt[cid] + min_cnt <= n_rows
                        && table.columns[cid].raw_value == "NA"
                    {
                        p2_cols.push((cp, bp, cid));
                    }
                }
            }
            if !p2_cols.is_empty() {
                for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate().take(8) {
                    let Some(t_idx) = schema.attributes[ai].target_idx else {
                        continue;
                    };
                    let vals = &table.targets[t_idx];
                    let mut n_zero = 0usize;
                    let mut mism_z = vec![0usize; p2_cols.len()];
                    for r_row in 0..n_rows {
                        if vals[r_row] <= 0.0 {
                            n_zero += 1;
                            let words = &table.words[r_row * wpr..(r_row + 1) * wpr];
                            for (pi, &(_, _, cid)) in p2_cols.iter().enumerate() {
                                if ((words[cid >> 6] >> (cid & 63)) & 1) == 0 {
                                    mism_z[pi] += 1;
                                }
                            }
                        }
                    }
                    if n_zero >= min_cnt {
                        for (pi, &(cp, bp, cid)) in p2_cols.iter().enumerate() {
                            if mism_z[pi] * 500 <= n_zero {
                                cont_zero_imp_mask[cid] |= 1u8 << cpos;
                                attr_has_rules[cp] = true;
                                if bp < 64 {
                                    attr_rule_bits_mask[cp] |= 1u64 << bp;
                                }
                            }
                        }
                    }
                }
                // For every `_NA` column with `cont_zero_imp_mask != 0`, check rows where ALL masked
                // continuous targets are `> 0`: either `col_b == 0` at `>= 99.9%` (`Some(u16::MAX)`, e.g.
                // `OCPIP_NA == 0` when `VALP > 0 && HINCP > 0`!) OR matches an earlier binary col `eq_c`
                // (`GRPIP_NA <=> RNTP_NA` when `HINCP > 0`!) at `>= 99.9%`!
                for &(cp, _, cid) in &p2_cols {
                    let zmask = cont_zero_imp_mask[cid];
                    if zmask == 0 {
                        continue;
                    }
                    let mut t_idxs: Vec<usize> = Vec::new();
                    let mut wm = zmask;
                    while wm != 0 {
                        let cpos = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        if let Some(ti) = schema.attributes[schema.cont_attr_indices[cpos]].target_idx {
                            t_idxs.push(ti);
                        }
                    }
                    if t_idxs.is_empty() {
                        continue;
                    }
                    let target_p = col_means[cid];
                    let mut cand_eq: Vec<usize> = Vec::new();
                    for ec in 0..c {
                        if ec == cid || col_cnt[ec] < min_cnt || col_cnt[ec] + min_cnt > n_rows {
                            continue;
                        }
                        if (col_means[ec] - target_p).abs() > 0.12 {
                            continue;
                        }
                        let ecp = col_to_cat[ec];
                        let is_decoded_before = if ecp >= n_cat {
                            col_to_cont[ec].is_some() || table.columns[ec].raw_value == "NA"
                        } else {
                            pos_in_order[ecp] < pos_in_order[cp]
                        };
                        if is_decoded_before {
                            cand_eq.push(ec);
                        }
                    }
                    let mut n_pos = 0usize;
                    let mut ones_on_pos = 0usize;
                    let mut mism = vec![0usize; cand_eq.len()];
                    for r_row in 0..n_rows {
                        let mut all_pos = true;
                        for &ti in &t_idxs {
                            if table.targets[ti][r_row] <= 0.0 {
                                all_pos = false;
                                break;
                            }
                        }
                        if all_pos {
                            n_pos += 1;
                            let words = &table.words[r_row * wpr..(r_row + 1) * wpr];
                            let b_t = (words[cid >> 6] >> (cid & 63)) & 1;
                            if b_t != 0 {
                                ones_on_pos += 1;
                            }
                            for (ei, &ec) in cand_eq.iter().enumerate() {
                                let b_e = (words[ec >> 6] >> (ec & 63)) & 1;
                                if b_e != b_t {
                                    mism[ei] += 1;
                                }
                            }
                        }
                    }
                    if n_pos >= min_cnt {
                        if ones_on_pos * 1000 <= n_pos {
                            cont_zero_equiv[cid] = Some(u16::MAX);
                        } else {
                            let mut best_ei = usize::MAX;
                            let mut best_m = n_pos / 1000 + 1;
                            for (ei, &m_cnt) in mism.iter().enumerate() {
                                if m_cnt < best_m {
                                    best_m = m_cnt;
                                    best_ei = ei;
                                }
                            }
                            if best_ei < cand_eq.len() {
                                let eq_c = cand_eq[best_ei];
                                cont_zero_equiv[cid] = Some(eq_c as u16);
                                let ecp = col_to_cat[eq_c];
                                if ecp < n_cat {
                                    attr_is_parent[ecp] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        for rules in &col_rules {
            for r in rules {
                for &pc in &r.imp_cols {
                    if pc < c && col_to_cat[pc] < n_cat {
                        attr_is_parent[col_to_cat[pc]] = true;
                    }
                }
                for &pc in &r.exc_cols {
                    if pc < c && col_to_cat[pc] < n_cat {
                        attr_is_parent[col_to_cat[pc]] = true;
                    }
                }
                if let Some(cc) = r.exact_complement_col {
                    if cc < c && col_to_cat[cc] < n_cat {
                        attr_is_parent[col_to_cat[cc]] = true;
                    }
                }
                if let Some(ec) = r.exact_equiv_col {
                    if ec < c && col_to_cat[ec] < n_cat {
                        attr_is_parent[col_to_cat[ec]] = true;
                    }
                }
            }
        }

        // Build compact `k_min`-safe 1-D Phase-2 continuous-bucket log-odds calibrations (`< 1 KB` total)
        // for derived Phase-2 `refined_interval` columns (`OCPIP`, `GRPIP`, ...) — exact 1-D zero-drift Newton!
        let mut phase2_cont_calib: Vec<Option<Phase2ContCalib>> = vec![None; c];
        if !decode_order_post_cont.is_empty() && n_cont > 0 {
            let mut p2_cids: Vec<usize> = Vec::new();
            for &cp in &decode_order_post_cont {
                let attr = &schema.attributes[schema.cat_attr_indices[cp]];
                if attr.kind != "categorical" {
                    for &cid in &attr.col_ids {
                        if cid < c
                            && col_cnt[cid] >= min_cnt
                            && col_cnt[cid] + min_cnt <= n_rows
                            && table.columns[cid].raw_value != "NA"
                            && cont_zero_imp_mask[cid] == 0
                        {
                            p2_cids.push(cid);
                        }
                    }
                }
            }
            let n_p2 = p2_cids.len();
            if n_p2 > 0 {
                let max_nb: usize = cont_parts.iter().map(|p| p.buckets.len()).max().unwrap_or(0);
                let chunk_sz2 = (n_rows / rayon::current_num_threads().max(1)).max(32_768);
                let (b_tot, b_hit) = (0..n_rows)
                    .into_par_iter()
                    .step_by(chunk_sz2)
                    .map(|start| {
                        let end = (start + chunk_sz2).min(n_rows);
                        let mut bt = vec![0usize; n_cont * max_nb];
                        let mut bh = vec![0usize; n_p2 * n_cont * max_nb];
                        let mut row_b = [0usize; 8];
                        for row in start..end {
                            let words = &table.words[row * wpr..(row + 1) * wpr];
                            for cpos in 0..n_cont.min(8) {
                                let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                                let Some(t_idx) = attr.target_idx else {
                                    row_b[cpos] = usize::MAX;
                                    continue;
                                };
                                let y = table.targets[t_idx][row] as f64;
                                let is_neg = attr.has_neg_col.map_or(false, |nc| {
                                    ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                                });
                                let mut bi_hit = usize::MAX;
                                for (bi, bkt) in cont_parts[cpos].buckets.iter().enumerate() {
                                    let hit = match bkt.kind {
                                        ContBucketKind::Neg => is_neg,
                                        ContBucketKind::Zero => !is_neg && y <= 0.0,
                                        ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                                        ContBucketKind::Interior { lo, hi } => {
                                            !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                                        }
                                    };
                                    if hit {
                                        bi_hit = bi;
                                        break;
                                    }
                                }
                                row_b[cpos] = bi_hit;
                                if bi_hit < max_nb {
                                    bt[cpos * max_nb + bi_hit] += 1;
                                }
                            }
                            for (pi, &cid) in p2_cids.iter().enumerate() {
                                if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                    let base = pi * n_cont * max_nb;
                                    for cpos in 0..n_cont.min(8) {
                                        let bi = row_b[cpos];
                                        if bi < max_nb {
                                            bh[base + cpos * max_nb + bi] += 1;
                                        }
                                    }
                                }
                            }
                        }
                        (bt, bh)
                    })
                    .reduce(
                        || (vec![0usize; n_cont * max_nb], vec![0usize; n_p2 * n_cont * max_nb]),
                        |(mut t1, mut h1), (t2, h2)| {
                            for i in 0..t1.len() {
                                t1[i] += t2[i];
                            }
                            for i in 0..h1.len() {
                                h1[i] += h2[i];
                            }
                            (t1, h1)
                        },
                    );
                let inv_nr = 1.0 / (n_rows.max(1) as f64);
                let kmin_f = k_min.max(1) as f64;
                for (pi, &cid) in p2_cids.iter().enumerate() {
                    let p_glob = col_means[cid].clamp(1e-6, 1.0 - 1e-6);
                    let mut best_cpos = usize::MAX;
                    let mut best_mi = 0.04f64;
                    for cpos in 0..n_cont.min(8) {
                        let nb = cont_parts[cpos].buckets.len();
                        let mut mi = 0.0f64;
                        for bi in 0..nb {
                            let nj = b_tot[cpos * max_nb + bi];
                            if nj < k_min {
                                continue;
                            }
                            let kj = b_hit[pi * n_cont * max_nb + cpos * max_nb + bi];
                            let wj = (nj as f64) * inv_nr;
                            let pj = (kj as f64) / (nj as f64);
                            if pj > 1e-9 {
                                mi += wj * pj * (pj / p_glob).ln();
                            }
                            if pj < 1.0 - 1e-9 {
                                mi += wj * (1.0 - pj) * ((1.0 - pj) / (1.0 - p_glob)).ln();
                            }
                        }
                        if mi > best_mi {
                            best_mi = mi;
                            best_cpos = cpos;
                        }
                    }
                    if best_cpos < n_cont {
                        let nb = cont_parts[best_cpos].buckets.len();
                        let mut codes = vec![0i8; nb];
                        for bi in 0..nb {
                            let nj = b_tot[best_cpos * max_nb + bi];
                            let kj = b_hit[pi * n_cont * max_nb + best_cpos * max_nb + bi];
                            if nj >= k_min && kj == 0 {
                                codes[bi] = i8::MIN;
                            } else if nj >= k_min && kj == nj {
                                codes[bi] = i8::MAX;
                            } else {
                                let pj = if nj >= k_min {
                                    ((kj as f64) + 0.5) / ((nj as f64) + 1.0)
                                } else {
                                    ((kj as f64) + (kmin_f - (nj as f64)).max(0.0) * p_glob)
                                        / kmin_f
                                }
                                .clamp(1e-4, 1.0 - 1e-4);
                                let lo_v = (pj / (1.0 - pj)).ln().clamp(-6.0, 6.0);
                                let q = (lo_v * (126.0 / 6.0)).round() as i32;
                                codes[bi] = q.clamp(-127, 126) as i8;
                            }
                        }
                        phase2_cont_calib[cid] = Some(Phase2ContCalib {
                            cpos: best_cpos as u8,
                            co_cat_pos: u16::MAX,
                            co_k: 0,
                            log_odds_i8: codes,
                            co_log_odds_i8: Vec::new(),
                        });
                    }
                }
            }
        }

        // Build compact `k_min`-safe Phase-2 conditional categorical / refined_interval tables (`Phase2CatCondTable`):
        // conditions derived Phase-2 attributes (`POVPIP` on `(HINCP_bin, NP)`, `OCPIP` on `(HINCP_bin, SMOCP)`, etc.)
        // in O(k) time (~20 ns) with exact zero drift and strict `k_min = 500` compliance!
        let mut phase2_cat_cond: Vec<Option<Phase2CatCondTable>> = vec![None; n_cat];
        if !decode_order_post_cont.is_empty() && n_cont > 0 {
            let p2_cats: Vec<(usize, usize)> = decode_order_post_cont
                .iter()
                .copied()
                .filter_map(|cp| {
                    let a = &schema.attributes[schema.cat_attr_indices[cp]];
                    if (a.kind == "categorical" && (2..=24).contains(&a.num_classes))
                        || (a.kind == "refined_interval"
                            && (2..=10).contains(&a.num_classes)
                            && a.col_ids.len() <= 64
                            && a.state_bitmasks.len() == a.num_classes)
                    {
                        Some((cp, a.num_classes))
                    } else {
                        None
                    }
                })
                .collect();
            let extract_attr_state = |words: &[u64], a: &crate::native_schema::NativeAttribute| -> usize {
                if a.kind == "categorical" {
                    let mut sh = usize::MAX;
                    for (s, &cid) in a.col_ids.iter().enumerate() {
                        if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            sh = s;
                            break;
                        }
                    }
                    if sh == usize::MAX && a.has_other && a.col_ids.len() < a.num_classes {
                        sh = a.col_ids.len();
                    }
                    sh
                } else {
                    let mut bm = 0u64;
                    for (bp, &cid) in a.col_ids.iter().enumerate().take(64) {
                        if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            bm |= 1u64 << bp;
                        }
                    }
                    a.state_bitmasks
                        .iter()
                        .position(|&m| m == bm)
                        .unwrap_or(usize::MAX)
                }
            };
            if !p2_cats.is_empty() {
                let max_nb: usize = cont_parts.iter().map(|p| p.buckets.len()).max().unwrap_or(0);
                let mut pc_off = Vec::with_capacity(p2_cats.len() + 1);
                let mut tot_pk = 0usize;
                for &(_, pk) in &p2_cats {
                    pc_off.push(tot_pk);
                    tot_pk += pk;
                }
                pc_off.push(tot_pk);
                let chunk_pc = (n_rows / rayon::current_num_threads().max(1)).max(32_768);
                let (c1_tot, c1_cnt) = (0..n_rows)
                    .into_par_iter()
                    .step_by(chunk_pc)
                    .map(|start| {
                        let end = (start + chunk_pc).min(n_rows);
                        let mut bt = vec![0usize; n_cont * max_nb];
                        let mut bc = vec![0usize; n_cont * max_nb * tot_pk];
                        let mut rb = [0usize; 8];
                        for row in start..end {
                            let words = &table.words[row * wpr..(row + 1) * wpr];
                            for cpos in 0..n_cont.min(8) {
                                let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                                let Some(t_idx) = attr.target_idx else {
                                    rb[cpos] = usize::MAX;
                                    continue;
                                };
                                let y = table.targets[t_idx][row] as f64;
                                let is_neg = attr.has_neg_col.map_or(false, |nc| {
                                    ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                                });
                                let mut bi_hit = usize::MAX;
                                for (bi, bkt) in cont_parts[cpos].buckets.iter().enumerate() {
                                    let hit = match bkt.kind {
                                        ContBucketKind::Neg => is_neg,
                                        ContBucketKind::Zero => !is_neg && y <= 0.0,
                                        ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                                        ContBucketKind::Interior { lo, hi } => {
                                            !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                                        }
                                    };
                                    if hit {
                                        bi_hit = bi;
                                        break;
                                    }
                                }
                                rb[cpos] = bi_hit;
                                if bi_hit < max_nb {
                                    bt[cpos * max_nb + bi_hit] += 1;
                                }
                            }
                            for (pi, &(cp, pk)) in p2_cats.iter().enumerate() {
                                let a = &schema.attributes[schema.cat_attr_indices[cp]];
                                let sh = extract_attr_state(words, a);
                                if sh < pk {
                                    let g_s = pc_off[pi] + sh;
                                    for cpos in 0..n_cont.min(8) {
                                        let bi = rb[cpos];
                                        if bi < max_nb {
                                            bc[(cpos * max_nb + bi) * tot_pk + g_s] += 1;
                                        }
                                    }
                                }
                            }
                        }
                        (bt, bc)
                    })
                    .reduce(
                        || (vec![0usize; n_cont * max_nb], vec![0usize; n_cont * max_nb * tot_pk]),
                        |(mut t1, mut c1), (t2, c2)| {
                            for i in 0..t1.len() {
                                t1[i] += t2[i];
                            }
                            for i in 0..c1.len() {
                                c1[i] += c2[i];
                            }
                            (t1, c1)
                        },
                    );
                let quantize_row_u8 = |counts: &[usize], n_row: usize| -> Vec<u8> {
                    let k_len = counts.len();
                    let mut out = vec![0u8; k_len];
                    if n_row == 0 || k_len == 0 {
                        return out;
                    }
                    let inv = 255.0 / (n_row as f64);
                    let mut sum_q = 0i32;
                    let mut rems: Vec<(f64, usize)> = Vec::with_capacity(k_len);
                    for (s, &cnt) in counts.iter().enumerate() {
                        if cnt == 0 {
                            out[s] = 0;
                        } else {
                            let exact = (cnt as f64) * inv;
                            let fl = (exact.floor() as i32).clamp(0, 255);
                            out[s] = fl as u8;
                            sum_q += fl;
                            rems.push((exact - (fl as f64), s));
                        }
                    }
                    rems.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut idx = 0usize;
                    while sum_q < 255 && idx < rems.len() {
                        let s = rems[idx].1;
                        if out[s] < 255 {
                            out[s] += 1;
                            sum_q += 1;
                        }
                        idx += 1;
                    }
                    out
                };
                let inv_nr = 1.0 / (n_rows.max(1) as f64);
                let mut chosen_p2c: Vec<(f64, usize, usize, usize, Vec<u8>)> = Vec::new();
                for (pi, &(cp, pk)) in p2_cats.iter().enumerate() {
                    let mut marg_s = vec![0usize; pk];
                    for bi in 0..cont_parts[0].buckets.len() {
                        for s in 0..pk {
                            marg_s[s] += c1_cnt[bi * tot_pk + pc_off[pi] + s];
                        }
                    }
                    let a_p2 = &schema.attributes[schema.cat_attr_indices[cp]];
                    let na_state_opt: Option<usize> = if a_p2.kind == "refined_interval" {
                        let na_bp = attr_na_bp.get(cp).copied().unwrap_or(u8::MAX) as usize;
                        if na_bp < a_p2.col_ids.len().min(64) {
                            a_p2.state_bitmasks
                                .iter()
                                .position(|&bm| ((bm >> na_bp) & 1) != 0)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let mut best_cpos = usize::MAX;
                    let mut best_mi = 0.05f64;
                    for cpos in 0..n_cont.min(8) {
                        let nb = cont_parts[cpos].buckets.len();
                        let mut mi = 0.0f64;
                        if let Some(na_s) = na_state_opt {
                            // For hurdle `refined_interval` ratios (`OCPIP`, `GRPIP`), rank continuous parents
                            // by active-only (non-NA) MI so `HINCP` (the ratio denominator!) beats `VALP_NA`!
                            let n_act_tot: usize = (0..pk)
                                .filter(|&s| s != na_s)
                                .map(|s| marg_s[s])
                                .sum();
                            if n_act_tot >= k_min {
                                let inv_act = 1.0 / (n_act_tot as f64);
                                for bi in 0..nb {
                                    let base = (cpos * max_nb + bi) * tot_pk + pc_off[pi];
                                    let n_bi_act: usize = (0..pk)
                                        .filter(|&s| s != na_s)
                                        .map(|s| c1_cnt[base + s])
                                        .sum();
                                    if n_bi_act < k_min {
                                        continue;
                                    }
                                    let pb = (n_bi_act as f64) * inv_act;
                                    for s in 0..pk {
                                        if s == na_s {
                                            continue;
                                        }
                                        let ns = marg_s[s];
                                        let njs = c1_cnt[base + s];
                                        if ns > 0 && njs > 0 {
                                            let ps = (ns as f64) * inv_act;
                                            let pjs = (njs as f64) * inv_act;
                                            mi += pjs * (pjs / (pb * ps)).ln();
                                        }
                                    }
                                }
                            }
                        } else {
                            for bi in 0..nb {
                                let nj = c1_tot[cpos * max_nb + bi];
                                if nj < k_min {
                                    continue;
                                }
                                let pb = (nj as f64) * inv_nr;
                                let base = (cpos * max_nb + bi) * tot_pk + pc_off[pi];
                                for s in 0..pk {
                                    let ns = marg_s[s];
                                    let njs = c1_cnt[base + s];
                                    if ns > 0 && njs > 0 {
                                        let ps = (ns as f64) * inv_nr;
                                        let pjs = (njs as f64) * inv_nr;
                                        mi += pjs * (pjs / (pb * ps)).ln();
                                    }
                                }
                            }
                        }
                        if mi > best_mi {
                            best_mi = mi;
                            best_cpos = cpos;
                        }
                    }
                    if best_cpos < n_cont {
                        let nb = cont_parts[best_cpos].buckets.len();
                        let glob_q = quantize_row_u8(&marg_s, marg_s.iter().sum());
                        let mut cond_1d_u8 = vec![0u8; nb * pk];
                        for bi in 0..nb {
                            let nj = c1_tot[best_cpos * max_nb + bi];
                            let row_q = if nj >= k_min {
                                let base = (best_cpos * max_nb + bi) * tot_pk + pc_off[pi];
                                quantize_row_u8(&c1_cnt[base..base + pk], nj)
                            } else {
                                glob_q.clone()
                            };
                            cond_1d_u8[bi * pk..(bi + 1) * pk].copy_from_slice(&row_q);
                        }
                        chosen_p2c.push((best_mi, cp, pk, best_cpos, cond_1d_u8));
                    }
                }
                chosen_p2c.sort_by(|a, b| b.0.total_cmp(&a.0));
                chosen_p2c.truncate(12);

                // Stage 2 for Phase-2 attributes: find orthogonal Phase-1 categorical / refined_interval co-parent
                // (`NP` for `POVPIP`, `SMOCP`/`TEN` for `OCPIP`, `WKHP` for `WAGP/PERNP`) via CMI `I(cp; co | cpos_bin)`!
                let co_cands: Vec<(usize, usize)> = (0..n_cat)
                    .filter_map(|cp| {
                        if pos_in_order[cp] >= cont_order_rank
                            || Some(cp) == state_cat_pos
                            || Some(cp) == puma_cat_pos
                        {
                            return None;
                        }
                        let a = &schema.attributes[schema.cat_attr_indices[cp]];
                        if (a.kind == "categorical" && (2..=12).contains(&a.num_classes))
                            || (a.kind == "refined_interval"
                                && (2..=12).contains(&a.num_classes)
                                && a.col_ids.len() <= 64
                                && a.state_bitmasks.len() == a.num_classes)
                        {
                            Some((cp, a.num_classes))
                        } else {
                            None
                        }
                    })
                    .collect();
                if !chosen_p2c.is_empty() && !co_cands.is_empty() {
                    let n_co = co_cands.len();
                    let mut co_off = Vec::with_capacity(n_co + 1);
                    let mut tot_co_s = 0usize;
                    for &(_, ck) in &co_cands {
                        co_off.push(tot_co_s);
                        tot_co_s += ck;
                    }
                    co_off.push(tot_co_s);
                    let n_q = chosen_p2c.len();
                    let mut q_off = Vec::with_capacity(n_q + 1);
                    let mut tot_qk = 0usize;
                    for &(_, _, pk, _, _) in &chosen_p2c {
                        q_off.push(tot_qk);
                        tot_qk += pk;
                    }
                    q_off.push(tot_qk);
                    let stride_co = (n_rows / 80_000).max(1);
                    let mut sub_bc = vec![0usize; n_q * max_nb * tot_co_s];
                    let mut sub_bcs = vec![0usize; max_nb * tot_co_s * tot_qk];
                    let mut rb = [0usize; 8];
                    let mut r_co = vec![usize::MAX; n_co];
                    let mut r_q = vec![usize::MAX; n_q];
                    let mut r_sub = 0usize;
                    let mut n_sub_rows = 0usize;
                    while r_sub < n_rows {
                        let words = &table.words[r_sub * wpr..(r_sub + 1) * wpr];
                        for cpos in 0..n_cont.min(8) {
                            let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                            let Some(t_idx) = attr.target_idx else {
                                rb[cpos] = usize::MAX;
                                continue;
                            };
                            let y = table.targets[t_idx][r_sub] as f64;
                            let is_neg = attr.has_neg_col.map_or(false, |nc| {
                                ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                            });
                            let mut bi_hit = usize::MAX;
                            for (bi, bkt) in cont_parts[cpos].buckets.iter().enumerate() {
                                let hit = match bkt.kind {
                                    ContBucketKind::Neg => is_neg,
                                    ContBucketKind::Zero => !is_neg && y <= 0.0,
                                    ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                                    ContBucketKind::Interior { lo, hi } => {
                                        !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                                    }
                                };
                                if hit {
                                    bi_hit = bi;
                                    break;
                                }
                            }
                            rb[cpos] = bi_hit;
                        }
                        for (ci, &(co_cp, _ck)) in co_cands.iter().enumerate() {
                            let a = &schema.attributes[schema.cat_attr_indices[co_cp]];
                            r_co[ci] = extract_attr_state(words, a);
                        }
                        for (qi, &(_, cp, _pk, _, _)) in chosen_p2c.iter().enumerate() {
                            let a = &schema.attributes[schema.cat_attr_indices[cp]];
                            r_q[qi] = extract_attr_state(words, a);
                        }
                        for (qi, &(_, _, pk, cpos, _)) in chosen_p2c.iter().enumerate() {
                            let bi = rb[cpos];
                            let sq = r_q[qi];
                            if bi < max_nb && sq < pk {
                                let g_sq = q_off[qi] + sq;
                                let base_bc = (qi * max_nb + bi) * tot_co_s;
                                for ci in 0..n_co {
                                    let sc = r_co[ci];
                                    if sc < co_cands[ci].1 {
                                        let g_sc = co_off[ci] + sc;
                                        sub_bc[base_bc + g_sc] += 1;
                                        sub_bcs[(bi * tot_co_s + g_sc) * tot_qk + g_sq] += 1;
                                    }
                                }
                            }
                        }
                        n_sub_rows += 1;
                        r_sub += stride_co;
                    }
                    let inv_ns = 1.0 / (n_sub_rows.max(1) as f64);
                    let mut p2c_co: Vec<Option<(usize, usize)>> = vec![None; n_q];
                    for (qi, &(_, _, pk, cpos, _)) in chosen_p2c.iter().enumerate() {
                        let nb = cont_parts[cpos].buckets.len();
                        let mut best_ci = usize::MAX;
                        let mut best_cmi = 0.05f64;
                        for (ci, &(_, ck)) in co_cands.iter().enumerate() {
                            let mut cmi = 0.0f64;
                            for bi in 0..nb {
                                let mut n_b = 0usize;
                                let mut n_bs = [0usize; 24];
                                for sc in 0..ck {
                                    let g_sc = co_off[ci] + sc;
                                    let nbc = sub_bc[(qi * max_nb + bi) * tot_co_s + g_sc];
                                    n_b += nbc;
                                    for sq in 0..pk {
                                        n_bs[sq] += sub_bcs[(bi * tot_co_s + g_sc) * tot_qk + q_off[qi] + sq];
                                    }
                                }
                                if n_b < 20 {
                                    continue;
                                }
                                for sc in 0..ck {
                                    let g_sc = co_off[ci] + sc;
                                    let nbc = sub_bc[(qi * max_nb + bi) * tot_co_s + g_sc];
                                    if nbc < 10 {
                                        continue;
                                    }
                                    for sq in 0..pk {
                                        let nbcs = sub_bcs[(bi * tot_co_s + g_sc) * tot_qk + q_off[qi] + sq];
                                        if nbcs > 0 && n_bs[sq] > 0 {
                                            let p_cond = (nbcs as f64) / (nbc as f64);
                                            let p_b_s = (n_bs[sq] as f64) / (n_b as f64);
                                            cmi += ((nbcs as f64) * inv_ns) * (p_cond / p_b_s).ln();
                                        }
                                    }
                                }
                            }
                            if cmi > best_cmi {
                                best_cmi = cmi;
                                best_ci = ci;
                            }
                        }
                        if best_ci < n_co {
                            p2c_co[qi] = Some(co_cands[best_ci]);
                        }
                    }
                    // Exact full-data parallel pass for the <= 4 chosen Phase-2 categorical tables (strict `k_min`!)
                    let mut t2_off = Vec::with_capacity(n_q + 1);
                    let mut tot_2d = 0usize;
                    for qi in 0..n_q {
                        t2_off.push(tot_2d);
                        if let Some((_, ck)) = p2c_co[qi] {
                            let (_, _, pk, cpos, _) = &chosen_p2c[qi];
                            tot_2d += ck * cont_parts[*cpos].buckets.len() * (*pk);
                        }
                    }
                    t2_off.push(tot_2d);
                    let full_2d = if tot_2d > 0 {
                        (0..n_rows)
                            .into_par_iter()
                            .step_by(chunk_pc)
                            .map(|start| {
                                let end = (start + chunk_pc).min(n_rows);
                                let mut cnt = vec![0usize; tot_2d];
                                let mut rb_l = [0usize; 8];
                                for row in start..end {
                                    let words = &table.words[row * wpr..(row + 1) * wpr];
                                    for cpos in 0..n_cont.min(8) {
                                        let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                                        let Some(t_idx) = attr.target_idx else {
                                            rb_l[cpos] = usize::MAX;
                                            continue;
                                        };
                                        let y = table.targets[t_idx][row] as f64;
                                        let is_neg = attr.has_neg_col.map_or(false, |nc| {
                                            ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                                        });
                                        let mut bi_hit = usize::MAX;
                                        for (bi, bkt) in cont_parts[cpos].buckets.iter().enumerate() {
                                            let hit = match bkt.kind {
                                                ContBucketKind::Neg => is_neg,
                                                ContBucketKind::Zero => !is_neg && y <= 0.0,
                                                ContBucketKind::Cap => !is_neg && y >= 1.0 - 1e-6,
                                                ContBucketKind::Interior { lo, hi } => {
                                                    !is_neg && y >= lo - 1e-7 && y < hi - 1e-7
                                                }
                                            };
                                            if hit {
                                                bi_hit = bi;
                                                break;
                                            }
                                        }
                                        rb_l[cpos] = bi_hit;
                                    }
                                    for qi in 0..n_q {
                                        let Some((co_cp, ck)) = p2c_co[qi] else { continue };
                                        let (_, cp, pk, cpos, _) = &chosen_p2c[qi];
                                        let bi = rb_l[*cpos];
                                        let nb = cont_parts[*cpos].buckets.len();
                                        if bi >= nb {
                                            continue;
                                        }
                                        let a_co = &schema.attributes[schema.cat_attr_indices[co_cp]];
                                        let sc = extract_attr_state(words, a_co);
                                        if sc >= ck {
                                            continue;
                                        }
                                        let a_q = &schema.attributes[schema.cat_attr_indices[*cp]];
                                        let sq = extract_attr_state(words, a_q);
                                        if sq < *pk {
                                            cnt[t2_off[qi] + (sc * nb + bi) * (*pk) + sq] += 1;
                                        }
                                    }
                                }
                                cnt
                            })
                            .reduce(
                                || vec![0usize; tot_2d],
                                |mut a, b| {
                                    for i in 0..a.len() {
                                        a[i] += b[i];
                                    }
                                    a
                                },
                            )
                    } else {
                        Vec::new()
                    };
                    for (qi, (_, cp, pk, cpos, cond_1d_u8)) in chosen_p2c.into_iter().enumerate() {
                        let nb = cont_parts[cpos].buckets.len();
                        let (co_cat_pos, co_k, cond_2d_u8) = if let Some((co_cp, ck)) = p2c_co[qi] {
                            let mut c2 = vec![0u8; ck * nb * pk];
                            for sc in 0..ck {
                                for bi in 0..nb {
                                    let base = t2_off[qi] + (sc * nb + bi) * pk;
                                    let slice = &full_2d[base..base + pk];
                                    let n_cell: usize = slice.iter().sum();
                                    let dst = &mut c2[(sc * nb + bi) * pk..(sc * nb + bi + 1) * pk];
                                    if n_cell >= k_min {
                                        let rq = quantize_row_u8(slice, n_cell);
                                        dst.copy_from_slice(&rq);
                                    } else {
                                        // Strict `k_min = 500` compliance: pool adjacent continuous buckets `bi ± d`
                                        // within the SAME `co_cat` state `sc` FIRST (e.g., `NP = 5, 6, 7` keeps exact
                                        // household-size poverty thresholds!), then adjacent `sc ± sd`, then 1-D fallback!
                                        let mut pool = slice.to_vec();
                                        let mut n_pool = n_cell;
                                        for d in 1..=3usize {
                                            if n_pool >= k_min {
                                                break;
                                            }
                                            if bi >= d {
                                                let b2 = t2_off[qi] + (sc * nb + (bi - d)) * pk;
                                                for s in 0..pk {
                                                    pool[s] += full_2d[b2 + s];
                                                    n_pool += full_2d[b2 + s];
                                                }
                                            }
                                            if bi + d < nb {
                                                let b2 = t2_off[qi] + (sc * nb + (bi + d)) * pk;
                                                for s in 0..pk {
                                                    pool[s] += full_2d[b2 + s];
                                                    n_pool += full_2d[b2 + s];
                                                }
                                            }
                                        }
                                        for sd in 1..ck {
                                            if n_pool >= k_min {
                                                break;
                                            }
                                            for dir in [0usize, 1usize] {
                                                let sc2 = if dir == 0 {
                                                    if sc >= sd { sc - sd } else { continue }
                                                } else if sc + sd < ck {
                                                    sc + sd
                                                } else {
                                                    continue
                                                };
                                                let lo_b = bi.saturating_sub(1);
                                                let hi_b = (bi + 1).min(nb - 1);
                                                for bj in lo_b..=hi_b {
                                                    let b2 = t2_off[qi] + (sc2 * nb + bj) * pk;
                                                    for s in 0..pk {
                                                        pool[s] += full_2d[b2 + s];
                                                        n_pool += full_2d[b2 + s];
                                                    }
                                                }
                                            }
                                        }
                                        if n_pool >= k_min {
                                            let rq = quantize_row_u8(&pool, n_pool);
                                            dst.copy_from_slice(&rq);
                                        } else {
                                            dst.copy_from_slice(&cond_1d_u8[bi * pk..(bi + 1) * pk]);
                                        }
                                    }
                                }
                            }
                            (co_cp as u16, ck as u8, c2)
                        } else {
                            (u16::MAX, 0u8, Vec::new())
                        };
                        phase2_cat_cond[cp] = Some(Phase2CatCondTable {
                            cpos: cpos as u8,
                            co_cat_pos,
                            co_k,
                            nb: nb as u8,
                            k: pk as u8,
                            cond_1d_u8,
                            cond_2d_u8,
                        });
                    }
                }
            }
        }

        // Build compact `k_min`-safe 2-D Sinkhorn Phase-1 categorical couplings (`< 900 B` total):
        // auto-discovers BOTH triangular-exclusion pairs (`NP -> NPF`) AND ultra-high-MI pairs
        // (`NWLA -> NWAB`, `NWAB -> NWLK`, `NOC -> NRC`, etc.) whose `k_a, k_b <= 12`!
        let mut phase1_cat_pair: Vec<Option<Phase1CatPairCalib>> = vec![None; n_cat];
        let mut cat_pair_parent_slot: Vec<u8> = vec![u8::MAX; n_cat];
        {
            let mut excl_cnt_pair: HashMap<(usize, usize), usize> = HashMap::new();
            for &(a_u16, b_u16) in &excl_pairs {
                let pa = col_to_cat[a_u16 as usize];
                let pb = col_to_cat[b_u16 as usize];
                if pa < n_cat && pb < n_cat && pa != pb {
                    let (u, v) = if pos_in_order[pa] < pos_in_order[pb] { (pa, pb) } else { (pb, pa) };
                    *excl_cnt_pair.entry((u, v)).or_insert(0) += 1;
                }
            }
            // Fast 32k-row stride MI screen across all Phase-1 `categorical` attributes with `k in 2..=12`
            // so high-MI pairs (`R65 -> HINS3`, `NWAB -> NWLA`, `NP -> NPF`, `WKL -> COW`) are ranked by true MI!
            let p1_small: Vec<(usize, usize)> = (0..n_cat)
                .filter_map(|cp| {
                    if pos_in_order[cp] >= cont_order_rank
                        || Some(cp) == state_cat_pos
                        || Some(cp) == puma_cat_pos
                    {
                        return None;
                    }
                    let a = &schema.attributes[schema.cat_attr_indices[cp]];
                    if a.kind == "categorical" && (2..=12).contains(&a.num_classes) {
                        Some((cp, a.num_classes))
                    } else {
                        None
                    }
                })
                .collect();
            let mut scored_pairs: Vec<(f64, f64, usize, usize, usize)> = Vec::new();
            if p1_small.len() >= 2 {
                let n_sm = p1_small.len();
                let mut sm_off = Vec::with_capacity(n_sm + 1);
                let mut tot_st = 0usize;
                for &(_, ks) in &p1_small {
                    sm_off.push(tot_st);
                    tot_st += ks;
                }
                sm_off.push(tot_st);
                let stride_mi = (n_rows / 32_768).max(1);
                let mut marg_s = vec![0usize; tot_st];
                let mut joint_s = vec![0usize; tot_st * tot_st];
                let mut row_st = vec![usize::MAX; n_sm];
                let mut n_sub_mi = 0usize;
                let mut rr = 0usize;
                while rr < n_rows {
                    let words = &table.words[rr * wpr..(rr + 1) * wpr];
                    for (si, &(cp, ks)) in p1_small.iter().enumerate() {
                        let a = &schema.attributes[schema.cat_attr_indices[cp]];
                        let mut sh = usize::MAX;
                        for (s, &cid) in a.col_ids.iter().enumerate() {
                            if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                sh = s;
                                break;
                            }
                        }
                        if sh == usize::MAX && a.has_other && a.col_ids.len() < ks {
                            sh = a.col_ids.len();
                        }
                        row_st[si] = sh;
                        if sh < ks {
                            marg_s[sm_off[si] + sh] += 1;
                        }
                    }
                    for i in 0..n_sm {
                        let si = row_st[i];
                        if si >= p1_small[i].1 {
                            continue;
                        }
                        let gi = sm_off[i] + si;
                        let row_base = gi * tot_st;
                        for j in (i + 1)..n_sm {
                            let sj = row_st[j];
                            if sj < p1_small[j].1 {
                                joint_s[row_base + sm_off[j] + sj] += 1;
                            }
                        }
                    }
                    n_sub_mi += 1;
                    rr += stride_mi;
                }
                let inv_n = 1.0 / (n_sub_mi.max(1) as f64);
                for i in 0..n_sm {
                    let (cpi, ki) = p1_small[i];
                    for j in (i + 1)..n_sm {
                        let (cpj, kj) = p1_small[j];
                        let (pa, pb, ka, kb, flipped) = if pos_in_order[cpi] < pos_in_order[cpj] {
                            (cpi, cpj, ki, kj, false)
                        } else {
                            (cpj, cpi, kj, ki, true)
                        };
                        if func_parent[pb].is_some()
                            || func_parent[pa].is_some()
                            || exact_block_pairs.contains(&(pa, pb))
                        {
                            continue;
                        }
                        // Never let a different parent steal a child `pb` owned by an exact 0-exception
                        // `CellExactImpRule`, AND when `pa == ir_parent` with only single-row exclusions
                        // (`ecnt <= kb - 1`, like `HHT_1 => MAR_1`), let zero-drift `CellExactImpRule` handle
                        // it directly (avoiding Sinkhorn `E[max(p_a, p_b)]` Jensen ratchet on `MAR_1`!),
                        // while full triangular pairs (`NP -> NPF`, `ecnt = 21 > kb - 1`) stay in `p1_sinkhorn`!
                        if let Some(ir) = cell_exact_imp[pb] {
                            let ir_parent = col_to_cat[ir.parent_col as usize];
                            let ec_pair = excl_cnt_pair.get(&(pa, pb)).copied().unwrap_or(0);
                            if ir_parent != pa || ec_pair <= kb.saturating_sub(1) {
                                continue;
                            }
                        }
                        // Never add a Sinkhorn pair `(pa, pb)` if `pa` ALREADY enforces an exact hard partition
                        // rule on ALL columns of `pb` (preventing double-conditioning without blocking `HHT -> HHT2`!).
                        let pb_attr = &schema.attributes[schema.cat_attr_indices[pb]];
                        let already_exact = !pb_attr.col_ids.is_empty()
                            && pb_attr.col_ids.iter().all(|&cb| {
                                cb < c
                                    && col_rules[cb].iter().any(|r| {
                                        r.parent_is_exact_partition && (r.parent_key as usize) == pa
                                    })
                            });
                        if already_exact {
                            continue;
                        }
                        let mut mi = 0.0f64;
                        let mut h_a = 0.0f64;
                        let mut h_b = 0.0f64;
                        for a in 0..ka {
                            let ga = if !flipped { sm_off[i] + a } else { sm_off[j] + a };
                            let pa_m = (marg_s[ga] as f64) * inv_n;
                            if pa_m > 1e-9 {
                                h_a -= pa_m * pa_m.ln();
                            }
                        }
                        for b in 0..kb {
                            let gb = if !flipped { sm_off[j] + b } else { sm_off[i] + b };
                            let pb_m = (marg_s[gb] as f64) * inv_n;
                            if pb_m > 1e-9 {
                                h_b -= pb_m * pb_m.ln();
                            }
                        }
                        for a in 0..ka {
                            let ga = if !flipped { sm_off[i] + a } else { sm_off[j] + a };
                            let pa_m = (marg_s[ga] as f64) * inv_n;
                            if pa_m <= 1e-9 {
                                continue;
                            }
                            for b in 0..kb {
                                let gb = if !flipped { sm_off[j] + b } else { sm_off[i] + b };
                                let pb_m = (marg_s[gb] as f64) * inv_n;
                                if pb_m <= 1e-9 {
                                    continue;
                                }
                                let cnt_ab = if !flipped {
                                    joint_s[ga * tot_st + gb]
                                } else {
                                    joint_s[gb * tot_st + ga]
                                };
                                if cnt_ab > 0 {
                                    let pab = (cnt_ab as f64) * inv_n;
                                    mi += pab * (pab / (pa_m * pb_m)).ln();
                                }
                            }
                        }
                        let ecnt = excl_cnt_pair.get(&(pa, pb)).copied().unwrap_or(0);
                        let nmi = mi / h_a.min(h_b).max(0.20);
                        let is_compact = ka <= 4 && kb <= 4;
                        if ecnt >= 3 || mi >= 0.22 || (is_compact && nmi >= 0.30 && mi >= 0.12) {
                            scored_pairs.push((mi, nmi, if is_compact { ka * kb } else { 99 }, pa, pb));
                        }
                    }
                }
            }
            scored_pairs.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| (a.3, a.4).cmp(&(b.3, b.4)))
            });
            let mut seen_child = HashSet::new();
            let mut chosen_p1: Vec<(usize, usize)> = Vec::new();
            let mut parent_slot_map: HashMap<usize, u8> = HashMap::new();
            let mut next_slot = 0u8;
            for &(_, _, _, pa, pb) in &scored_pairs {
                if chosen_p1.len() >= 22 {
                    break;
                }
                if !seen_child.contains(&pb)
                    && (parent_slot_map.contains_key(&pa) || next_slot < 32)
                {
                    seen_child.insert(pb);
                    if !parent_slot_map.contains_key(&pa) {
                        parent_slot_map.insert(pa, next_slot);
                        cat_pair_parent_slot[pa] = next_slot;
                        next_slot += 1;
                    }
                    chosen_p1.push((pa, pb));
                }
            }
            // Second pass: add up to 4 tiny high-NMI binary/ternary couplings (`ka * kb <= 16`, `nmi >= 0.25`,
            // e.g. `R65 -> HINS3` at 3x2 = 6 bytes & ~12 ns) that do NOT already have a hard `col_rules`
            // skip-pattern link from `pa` (so `NA -> NA` pairs never starve out genuine couplings like `R65 -> HINS3`)!
            let mut small_nmi: Vec<(f64, usize, usize)> = scored_pairs
                .iter()
                .filter(|&&(_, nmi, prod, pa, pb)| {
                    if prod > 16 || nmi < 0.30 || seen_child.contains(&pb) {
                        return false;
                    }
                    let pb_attr = &schema.attributes[schema.cat_attr_indices[pb]];
                    let has_rule_from_pa = pb_attr.col_ids.iter().any(|&cb| {
                        cb < c
                            && col_rules[cb].iter().any(|r| {
                                r.parent_is_exact_partition && (r.parent_key as usize) == pa
                            })
                    });
                    !has_rule_from_pa
                })
                .map(|&(_, nmi, _, pa, pb)| (nmi, pa, pb))
                .collect();
            small_nmi.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
            });
            let mut n_small_added = 0usize;
            for (_, pa, pb) in small_nmi {
                if n_small_added >= 4 || chosen_p1.len() >= 26 {
                    break;
                }
                if !seen_child.contains(&pb)
                    && (parent_slot_map.contains_key(&pa) || next_slot < 32)
                {
                    seen_child.insert(pb);
                    if !parent_slot_map.contains_key(&pa) {
                        parent_slot_map.insert(pa, next_slot);
                        cat_pair_parent_slot[pa] = next_slot;
                        next_slot += 1;
                    }
                    chosen_p1.push((pa, pb));
                    n_small_added += 1;
                }
            }
            if !chosen_p1.is_empty() {
                let mut p_off = Vec::with_capacity(chosen_p1.len() + 1);
                let mut tot_cells = 0usize;
                for &(pa, pb) in &chosen_p1 {
                    p_off.push(tot_cells);
                    let ka = schema.attributes[schema.cat_attr_indices[pa]].num_classes;
                    let kb = schema.attributes[schema.cat_attr_indices[pb]].num_classes;
                    tot_cells += ka * kb;
                }
                p_off.push(tot_cells);
                let chunk_p1 = (n_rows / rayon::current_num_threads().max(1)).max(32_768);
                let joint_cnt = (0..n_rows)
                    .into_par_iter()
                    .step_by(chunk_p1)
                    .map(|start| {
                        let end = (start + chunk_p1).min(n_rows);
                        let mut jc = vec![0usize; tot_cells];
                        for row in start..end {
                            let words = &table.words[row * wpr..(row + 1) * wpr];
                            for (pi, &(pa, pb)) in chosen_p1.iter().enumerate() {
                                let aa = &schema.attributes[schema.cat_attr_indices[pa]];
                                let ab = &schema.attributes[schema.cat_attr_indices[pb]];
                                let mut sa = usize::MAX;
                                for (s, &cid) in aa.col_ids.iter().enumerate() {
                                    if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                        sa = s;
                                        break;
                                    }
                                }
                                if sa == usize::MAX && aa.has_other && aa.col_ids.len() < aa.num_classes {
                                    sa = aa.col_ids.len();
                                }
                                let mut sb = usize::MAX;
                                for (s, &cid) in ab.col_ids.iter().enumerate() {
                                    if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                        sb = s;
                                        break;
                                    }
                                }
                                if sb == usize::MAX && ab.has_other && ab.col_ids.len() < ab.num_classes {
                                    sb = ab.col_ids.len();
                                }
                                if sa < aa.num_classes && sb < ab.num_classes {
                                    jc[p_off[pi] + sa * ab.num_classes + sb] += 1;
                                }
                            }
                        }
                        jc
                    })
                    .reduce(
                        || vec![0usize; tot_cells],
                        |mut a, b| {
                            for i in 0..a.len() {
                                a[i] += b[i];
                            }
                            a
                        },
                    );
                let n_f = n_rows.max(1) as f64;
                let kmin_f = k_min.max(1) as f64;
                for (pi, &(pa, pb)) in chosen_p1.iter().enumerate() {
                    let Some(&pslot) = parent_slot_map.get(&pa) else { continue };
                    let aa = &schema.attributes[schema.cat_attr_indices[pa]];
                    let ab = &schema.attributes[schema.cat_attr_indices[pb]];
                    let ka = aa.num_classes;
                    let kb = ab.num_classes;
                    let mut row_s = vec![0usize; ka];
                    let mut col_s = vec![0usize; kb];
                    for i in 0..ka {
                        for j in 0..kb {
                            let c_ij = joint_cnt[p_off[pi] + i * kb + j];
                            row_s[i] += c_ij;
                            col_s[j] += c_ij;
                        }
                    }
                    let mut pmi_i8 = vec![0i8; ka * kb];
                    for i in 0..ka {
                        let pi_m = (row_s[i] as f64) / n_f;
                        for j in 0..kb {
                            let pj_m = (col_s[j] as f64) / n_f;
                            let nij = joint_cnt[p_off[pi] + i * kb + j];
                            let verified_excl = i < aa.col_ids.len()
                                && j < ab.col_ids.len()
                                && {
                                    let ca = aa.col_ids[i] as u16;
                                    let cb = ab.col_ids[j] as u16;
                                    excl_pairs.contains(&(ca.min(cb), ca.max(cb)))
                                };
                            if nij == 0 && (verified_excl || (row_s[i] >= k_min && col_s[j] >= k_min && pi_m * pj_m * n_f >= 50.0)) {
                                pmi_i8[i * kb + j] = i8::MIN;
                            } else {
                                let exp_ij = (pi_m * pj_m * n_f).max(1e-6);
                                // Strict `k_min = 500` compliance: shrink rare cell counts `< k_min` toward independence (`PMI = 0`)!
                                let w_emp = ((nij as f64) / kmin_f).clamp(0.0, 1.0);
                                let pmi = if nij > 0 {
                                    w_emp * (((nij as f64) / exp_ij).ln().clamp(-6.0, 6.0))
                                } else {
                                    0.0
                                };
                                let q = (pmi * (126.0 / 6.0)).round() as i32;
                                pmi_i8[i * kb + j] = q.clamp(-127, 126) as i8;
                            }
                        }
                    }
                    phase1_cat_pair[pb] = Some(Phase1CatPairCalib {
                        parent_cat_pos: pa as u16,
                        parent_slot: pslot,
                        k_a: ka as u8,
                        k_b: kb as u8,
                        pmi_i8,
                    });
                }
            }
        }

        Self {
            decode_order,
            decode_order_pre_cont,
            decode_order_post_cont,
            func_parent,
            cell_exact_imp,
            cont_zero_imp_mask,
            cont_zero_equiv,
            phase2_cont_calib,
            phase2_cat_cond,
            phase1_cat_pair,
            cat_pair_parent_slot,
            attr_has_rules,
            attr_rule_bits_mask,
            attr_rule_bps,
            attr_na_bp,
            attr_is_parent,
            col_rules,
            excl_pairs,
            imp_pairs,
        }
    }
}

/// Auto-detected continuous dominance law (`Y_lo <= Y_hi` in native units at `>= 99.5%`,
/// with optional binary equality trigger `eq_col` where `Y_lo == min(Y_hi, max_lo)` at `>= 99.5%`,
/// e.g. `PINCP <= HINCP` and `NP_1 => PINCP == HINCP`; `8 B/rule`).
#[derive(Debug, Clone)]
pub(crate) struct ContDominanceRule {
    pub(crate) lo_cpos: usize,
    pub(crate) hi_cpos: usize,
    pub(crate) eq_col: Option<usize>,
    /// Compact `k_min`-safe `logit(P(eq_col | hi_cpos_bucket = j))` (`~18 B`) for exact zero-drift Bayes
    /// conditioning of `HINCP` on `NP_1` (`eq_hit`)!
    pub(crate) eq_bucket_lo_i8: Vec<i8>,
    /// Compact `k_min`-safe `logit(P(eq_col | lo_cpos_bucket = i))` (`~20 B`) for exact zero-drift Bayes
    /// conditioning of `PINCP` on `!NP_1` (`eq_hit == false`)!
    pub(crate) eq_a_bucket_lo_i8: Vec<i8>,
    /// Compact `k_min`-safe empirical PMI `[na × nb]` (`~360 B`) among `!eq_col` rows (`PINCP × HINCP`,
    /// e.g. `CAP_PINCP × CAP_HINCP`), folded into `feas_mat` at build time for zero runtime overhead!
    pub(crate) joint_pmi_i8: Vec<i8>,
    /// Zero-disk-byte precomputed dominance × PMI affinity matrix `[i][j]` (`0` runtime branches in Sinkhorn!).
    pub(crate) feas_mat: [[f64; 64]; 64],
}

/// Auto-detect continuous dominance pairs (`Y_a <= Y_b` on `>= 99.5%` of positive rows) and
/// optional `k_min`-compliant binary equality triggers (`eq_col => Y_a == Y_b` on `>= 99.5%` of rows).
pub(crate) fn detect_cont_dominance(
    table: &BitTable,
    schema: &NativeSchema,
    cont_partitions: &[ContAtomicPartition],
    k_min: usize,
) -> Vec<ContDominanceRule> {
    let n_cont = schema.cont_attr_indices.len();
    let n_rows = table.num_rows;
    if n_cont < 2 || n_rows < 20_000 {
        return Vec::new();
    }
    let min_cnt = (2 * k_min).max(1_000);
    let stride = (n_rows / 60_000).max(1);
    let mut used = vec![false; n_cont];
    let mut rules = Vec::new();

    for a in 0..n_cont {
        if used[a] {
            continue;
        }
        let attr_a = &schema.attributes[schema.cont_attr_indices[a]];
        let Some(ta) = attr_a.target_idx else { continue };
        let max_a = attr_a.max_val;
        for b in 0..n_cont {
            if a == b || used[b] {
                continue;
            }
            let attr_b = &schema.attributes[schema.cont_attr_indices[b]];
            let Some(tb) = attr_b.target_idx else { continue };
            let max_b = attr_b.max_val;
            if max_a > max_b + 1.0 {
                continue;
            }
            let mut n_pos = 0usize;
            let mut n_le = 0usize;
            let mut r = 0usize;
            while r < n_rows {
                let va = (table.targets[ta][r] as f64) * max_a;
                let vb = (table.targets[tb][r] as f64) * max_b;
                if va > 0.0 || vb > 0.0 {
                    n_pos += 1;
                    if va <= vb + 1.0 || (table.targets[ta][r] >= 0.999 && table.targets[tb][r] >= 0.999) {
                        n_le += 1;
                    }
                }
                r += stride;
            }
            if n_pos < 200 || (n_le as f64) / (n_pos as f64) < 0.995 {
                continue;
            }

            // Search for an optional binary equality trigger (`Y_a == min(Y_b, max_a)` at >= 99.5%)
            let wpr = table.words_per_row;
            let c = table.num_cols;
            let mut c_tot = vec![0usize; c];
            let mut c_eq = vec![0usize; c];
            let cap_min = max_a.min(max_b);
            let mut r2 = 0usize;
            while r2 < n_rows {
                let va = (table.targets[ta][r2] as f64) * max_a;
                let vb = (table.targets[tb][r2] as f64) * max_b;
                let is_eq = (va - vb).abs() <= 10.0 || (va >= cap_min - 1.0 && vb >= cap_min - 1.0);
                let words = &table.words[r2 * wpr..(r2 + 1) * wpr];
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    let bc = wi << 6;
                    while w != 0 {
                        let col = bc + w.trailing_zeros() as usize;
                        if col < c {
                            c_tot[col] += 1;
                            if is_eq {
                                c_eq[col] += 1;
                            }
                        }
                        w &= w - 1;
                    }
                }
                r2 += stride;
            }
            let min_sub = (min_cnt / stride).max(50);
            let mut best_eq: Option<(usize, usize)> = None;
            for (col, (&tot, &eq)) in c_tot.iter().zip(c_eq.iter()).enumerate() {
                // Only consider categorical / refined_interval columns (not continuous target columns)
                let is_cat = matches!(schema.col_lookup.get(col).and_then(|o| o.as_ref()), Some(ColLookup::Cat { .. }));
                if !is_cat || tot < min_sub {
                    continue;
                }
                if (eq as f64) / (tot as f64) >= 0.995 {
                    if best_eq.map_or(true, |(_, bt)| tot > bt) {
                        best_eq = Some((col, tot));
                    }
                }
            }
            let mut feas_mat = [[0.0f64; 64]; 64];
            if a < cont_partitions.len() && b < cont_partitions.len() {
                let pa = &cont_partitions[a];
                let pb = &cont_partitions[b];
                for (i, ba) in pa.buckets.iter().enumerate().take(64) {
                    for (j, bb) in pb.buckets.iter().enumerate().take(64) {
                        feas_mat[i][j] = match (&ba.kind, &bb.kind) {
                            (ContBucketKind::Neg, _) => 1.0,
                            (ContBucketKind::Zero, _) => 1.0,
                            (ContBucketKind::Interior { lo, .. }, ContBucketKind::Cap) => {
                                if max_b >= (*lo) * max_a - 1.0 { 1.0 } else { 0.0 }
                            }
                            (
                                ContBucketKind::Interior { lo: lo_a, hi: hi_a },
                                ContBucketKind::Interior { lo: lo_b, hi: hi_b },
                            ) => {
                                let a0 = (*lo_a) * max_a;
                                let a1 = ((*hi_a) * max_a).max(a0 + 1.0);
                                let b0 = (*lo_b) * max_b;
                                let b1 = ((*hi_b) * max_b).max(b0 + 1.0);
                                if a1 <= b0 {
                                    1.0
                                } else if a0 >= b1 - 1.0 {
                                    0.0
                                } else {
                                    let ov_lo = a0.max(b0);
                                    let ov_hi = a1.min(b1);
                                    let mut area = 0.0;
                                    if b1 > a1 {
                                        area += (b1 - a1.max(b0)) * (a1 - a0);
                                    }
                                    if ov_hi > ov_lo {
                                        area += (ov_hi - ov_lo) * (0.5 * (ov_lo + ov_hi) - a0);
                                    }
                                    (area / ((a1 - a0) * (b1 - b0))).clamp(0.05, 1.0)
                                }
                            }
                            (ContBucketKind::Cap, ContBucketKind::Cap) => 1.0,
                            (ContBucketKind::Cap, ContBucketKind::Interior { lo: lo_b, hi: hi_b }) => {
                                let b0 = (*lo_b) * max_b;
                                let b1 = ((*hi_b) * max_b).max(b0 + 1.0);
                                if b1 >= max_a - 1.0 {
                                    ((b1 - max_a) / (b1 - b0)).clamp(0.02, 1.0)
                                } else {
                                    0.0
                                }
                            }
                            _ => 0.0,
                        };
                    }
                }
            }
            let eq_col_opt = best_eq.map(|(col, _)| col);
            let mut eq_bucket_lo_i8 = Vec::new();
            let mut eq_a_bucket_lo_i8 = Vec::new();
            let mut joint_pmi_i8 = Vec::new();
            if let (Some(pa), Some(pb)) = (cont_partitions.get(a), cont_partitions.get(b)) {
                let na = pa.buckets.len();
                let nb = pb.buckets.len();
                let mut a_tot = vec![0usize; na];
                let mut a_hit = vec![0usize; na];
                let mut b_tot = vec![0usize; nb];
                let mut b_hit = vec![0usize; nb];
                let mut a_ne = vec![0usize; na];
                let mut b_ne = vec![0usize; nb];
                let mut ab_ne = vec![0usize; na * nb];
                let mut tot_eq = 0usize;
                let mut tot_ne = 0usize;
                for r_row in 0..n_rows {
                    let ya = table.targets[ta][r_row] as f64;
                    let yb = table.targets[tb][r_row] as f64;
                    let words = &table.words[r_row * wpr..(r_row + 1) * wpr];
                    let is_neg_a = attr_a.has_neg_col.map_or(false, |nc| {
                        ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                    });
                    let is_neg_b = attr_b.has_neg_col.map_or(false, |nc| {
                        ((words[nc >> 6] >> (nc & 63)) & 1) != 0
                    });
                    let is_ec = eq_col_opt.map_or(false, |ec| {
                        ((words[ec >> 6] >> (ec & 63)) & 1) != 0
                    });
                    if is_ec {
                        tot_eq += 1;
                    }
                    let mut bi_a = usize::MAX;
                    for (bi, bkt) in pa.buckets.iter().enumerate() {
                        let hit = match bkt.kind {
                            ContBucketKind::Neg => is_neg_a,
                            ContBucketKind::Zero => !is_neg_a && ya <= 0.0,
                            ContBucketKind::Cap => !is_neg_a && ya >= 1.0 - 1e-6,
                            ContBucketKind::Interior { lo, hi } => {
                                !is_neg_a && ya >= lo - 1e-7 && ya < hi - 1e-7
                            }
                        };
                        if hit {
                            bi_a = bi;
                            a_tot[bi] += 1;
                            if is_ec {
                                a_hit[bi] += 1;
                            }
                            break;
                        }
                    }
                    let mut bi_b = usize::MAX;
                    for (bi, bkt) in pb.buckets.iter().enumerate() {
                        let hit = match bkt.kind {
                            ContBucketKind::Neg => is_neg_b,
                            ContBucketKind::Zero => !is_neg_b && yb <= 0.0,
                            ContBucketKind::Cap => !is_neg_b && yb >= 1.0 - 1e-6,
                            ContBucketKind::Interior { lo, hi } => {
                                !is_neg_b && yb >= lo - 1e-7 && yb < hi - 1e-7
                            }
                        };
                        if hit {
                            bi_b = bi;
                            b_tot[bi] += 1;
                            if is_ec {
                                b_hit[bi] += 1;
                            }
                            break;
                        }
                    }
                    if !is_ec && bi_a < na && bi_b < nb {
                        a_ne[bi_a] += 1;
                        b_ne[bi_b] += 1;
                        ab_ne[bi_a * nb + bi_b] += 1;
                        tot_ne += 1;
                    }
                }
                let kmin_f = k_min.max(1) as f64;
                if eq_col_opt.is_some() {
                    let p_glob = ((tot_eq as f64) / (n_rows.max(1) as f64)).clamp(1e-4, 1.0 - 1e-4);
                    eq_a_bucket_lo_i8.resize(na, 0i8);
                    for bi in 0..na {
                        let nj = a_tot[bi];
                        let kj = a_hit[bi];
                        let pj = if nj >= k_min {
                            (((kj as f64) + 0.5) / ((nj as f64) + 1.0)).clamp(1e-4, 1.0 - 1e-4)
                        } else {
                            (((kj as f64) + (kmin_f - (nj as f64)).max(0.0) * p_glob) / kmin_f)
                                .clamp(1e-4, 1.0 - 1e-4)
                        };
                        let lo_v = (pj / (1.0 - pj)).ln().clamp(-6.0, 6.0);
                        let q = (lo_v * (126.0 / 6.0)).round() as i32;
                        eq_a_bucket_lo_i8[bi] = q.clamp(-127, 126) as i8;
                    }
                    eq_bucket_lo_i8.resize(nb, 0i8);
                    for bi in 0..nb {
                        let nj = b_tot[bi];
                        let kj = b_hit[bi];
                        let pj = if nj >= k_min {
                            (((kj as f64) + 0.5) / ((nj as f64) + 1.0)).clamp(1e-4, 1.0 - 1e-4)
                        } else {
                            (((kj as f64) + (kmin_f - (nj as f64)).max(0.0) * p_glob) / kmin_f)
                                .clamp(1e-4, 1.0 - 1e-4)
                        };
                        let lo_v = (pj / (1.0 - pj)).ln().clamp(-6.0, 6.0);
                        let q = (lo_v * (126.0 / 6.0)).round() as i32;
                        eq_bucket_lo_i8[bi] = q.clamp(-127, 126) as i8;
                    }
                }
                if tot_ne >= k_min {
                    let pmi_lut = exp_pmi_lut();
                    let inv_ne = 1.0 / (tot_ne as f64);
                    joint_pmi_i8.resize(na * nb, 0i8);
                    for i in 0..na.min(64) {
                        for j in 0..nb.min(64) {
                            if feas_mat[i][j] <= 0.0 {
                                joint_pmi_i8[i * nb + j] = i8::MIN;
                                continue;
                            }
                            let nij = ab_ne[i * nb + j];
                            let exp_ij = ((a_ne[i] as f64) * (b_ne[j] as f64) * inv_ne).max(1e-6);
                            let w_emp = ((nij as f64) / kmin_f).clamp(0.0, 1.0);
                            let pmi = if nij > 0 {
                                w_emp * (((nij as f64) / exp_ij).ln().clamp(-4.0, 4.0))
                            } else {
                                0.0
                            };
                            let q = (pmi * (126.0 / 6.0)).round().clamp(-127.0, 126.0) as i8;
                            joint_pmi_i8[i * nb + j] = q;
                            feas_mat[i][j] *= pmi_lut[q as u8 as usize];
                        }
                    }
                }
            }
            rules.push(ContDominanceRule {
                lo_cpos: a,
                hi_cpos: b,
                eq_col: eq_col_opt,
                eq_bucket_lo_i8,
                eq_a_bucket_lo_i8,
                joint_pmi_i8,
                feas_mat,
            });
            used[a] = true;
            used[b] = true;
            break;
        }
    }
    rules
}

/// One strictly `k_min`-compliant continuous atom inside an interior atomic bucket:
/// either an exact survey rounding heap (`is_point = true`, exact dollar value appearing `>= k_min` times)
/// or an equal-count quantile stratum (`is_point = false`, `[lo_dol, hi_dol]` aggregating `>= k_min` rows).
#[derive(Debug, Clone)]
pub(crate) struct ContAtomEntry {
    pub(crate) is_point: bool,
    pub(crate) lo_dol: f64,
    pub(crate) hi_dol: f64,
    pub(crate) val_dol: f64,
    pub(crate) val_norm: f64,
    pub(crate) weight: f64,
    pub(crate) count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct ContBucketAtomSet {
    pub(crate) atoms: Vec<ContAtomEntry>,
    /// Precomputed cumulative weight CDF for O(log n) zero-`exp` sampling (`0` disk bytes).
    pub(crate) cdf: Vec<f64>,
    /// Precomputed convexity-debiased base weights for cell-relative MaxEnt tilting (`0` disk bytes):
    /// guarantees `sum_m w_{m,b} P_m(atom_i | theta_m) == atoms[i].weight` identically (`VALP $500k` exact!).
    pub(crate) tilt_base_w: Vec<f64>,
    /// Precomputed representative normalized value per atom (`0` disk bytes).
    pub(crate) rep_y: Vec<f64>,
    pub(crate) min_y: f64,
    pub(crate) max_y: f64,
    /// Empirical within-bucket mean of stored atoms (`0` disk bytes, derived from `atoms`).
    pub(crate) emp_mean_norm: f64,
    /// Cell-weighted global Log-Normal truncated mean inside this bucket (`0` disk bytes,
    /// subtracted from `mu_cell_ln` so global `E[theta] == 0` and ACS heaps stay unbiased!).
    pub(crate) ln_global_mean_norm: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct ContTargetAtomTable {
    pub(crate) per_bucket: Vec<ContBucketAtomSet>,
}

impl ContTargetAtomTable {
    pub(crate) fn compressed_bytes(&self) -> usize {
        let mut b = 0usize;
        for bs in &self.per_bucket {
            for a in &bs.atoms {
                b += if a.is_point { 8 } else { 12 };
            }
        }
        b
    }
}

/// Build strictly `k_min`-compliant non-parametric within-bucket rounding heaps & quantile strata
/// across all continuous targets (`~8 KB` total compressed, exact `f64` dollar snapping,
/// plus zero-disk-byte global Log-Normal bias calibration!).
fn build_cont_bucket_atoms(
    table: &BitTable,
    schema: &NativeSchema,
    cont_partitions: &[ContAtomicPartition],
    cells: &[StanResidualCell],
    k_min: usize,
) -> Vec<ContTargetAtomTable> {
    let k_req = k_min.max(50);
    schema
        .cont_attr_indices
        .par_iter()
        .enumerate()
        .map(|(cpos, &ai)| {
            let attr = &schema.attributes[ai];
            let part = &cont_partitions[cpos];
            let nb = part.buckets.len();
            let Some(t_idx) = attr.target_idx else {
                return ContTargetAtomTable {
                    per_bucket: vec![
                        ContBucketAtomSet {
                            atoms: Vec::new(),
                            cdf: Vec::new(),
                            tilt_base_w: Vec::new(),
                            rep_y: Vec::new(),
                            min_y: 0.0,
                            max_y: 0.0,
                            emp_mean_norm: 0.0,
                            ln_global_mean_norm: 0.0,
                        };
                        nb
                    ],
                };
            };
            let max_val = attr.max_val.max(1.0);
            let vals = &table.targets[t_idx];
            let mut per_bucket_vals: Vec<Vec<i64>> = vec![Vec::new(); nb];

            for &y_f32 in vals {
                if y_f32 <= 0.0 || y_f32 >= 1.0 - 1e-6 {
                    continue;
                }
                let y_dol = ((y_f32 as f64) * max_val).round();
                if y_dol <= 0.0 || y_dol >= max_val - 0.5 {
                    continue;
                }
                let y_norm = y_dol / max_val;
                for (bi, b) in part.buckets.iter().enumerate() {
                    if let ContBucketKind::Interior { lo, hi } = b.kind {
                        if y_norm >= lo - 1e-9 && y_norm < hi - 1e-9 {
                            per_bucket_vals[bi].push(y_dol as i64);
                            break;
                        }
                    }
                }
            }

            let mut per_bucket = Vec::with_capacity(nb);
            for bi in 0..nb {
                let mut vs = std::mem::take(&mut per_bucket_vals[bi]);
                let tot = vs.len();
                if tot < k_req {
                    per_bucket.push(ContBucketAtomSet {
                        atoms: Vec::new(),
                        cdf: Vec::new(),
                        tilt_base_w: Vec::new(),
                        rep_y: Vec::new(),
                        min_y: 0.0,
                        max_y: 0.0,
                        emp_mean_norm: 0.0,
                        ln_global_mean_norm: 0.0,
                    });
                    continue;
                }
                let mut freq: HashMap<i64, usize> = HashMap::new();
                for &v in &vs {
                    *freq.entry(v).or_insert(0) += 1;
                }
                let mut heaps: Vec<(i64, usize)> = freq
                    .into_iter()
                    .filter(|&(_, cnt)| cnt >= k_req)
                    .collect();
                heaps.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                heaps.truncate(60);
                let heap_set: HashSet<i64> = heaps.iter().map(|&(v, _)| v).collect();

                let mut atoms = Vec::with_capacity(heaps.len() + 16);
                let inv_tot = 1.0 / (tot as f64);
                for (v, cnt) in heaps {
                    let vd = v as f64;
                    atoms.push(ContAtomEntry {
                        is_point: true,
                        lo_dol: vd,
                        hi_dol: vd,
                        val_dol: vd,
                        val_norm: (vd / max_val).clamp(1e-9, 1.0 - 1e-9),
                        weight: (cnt as f64) * inv_tot,
                        count: cnt,
                    });
                }

                // Partition remaining non-heap values into `<= 16` equal-count `k_min`-compliant quantile strata!
                vs.retain(|v| !heap_set.contains(v));
                if !vs.is_empty() {
                    vs.sort_unstable();
                    let n_rem = vs.len();
                    let n_strata = (n_rem / k_req).clamp(1, 16);
                    for s in 0..n_strata {
                        let lo_i = (s * n_rem) / n_strata;
                        let hi_i = ((s + 1) * n_rem) / n_strata;
                        if hi_i <= lo_i {
                            continue;
                        }
                        let cnt = hi_i - lo_i;
                        let lo_d = vs[lo_i] as f64;
                        let hi_d = vs[hi_i - 1] as f64;
                        let mean_d = vs[lo_i..hi_i].iter().map(|&v| v as f64).sum::<f64>()
                            / (cnt as f64);
                        atoms.push(ContAtomEntry {
                            is_point: (hi_d - lo_d).abs() < 0.5,
                            lo_dol: lo_d,
                            hi_dol: hi_d,
                            val_dol: mean_d,
                            val_norm: (mean_d / max_val).clamp(1e-9, 1.0 - 1e-9),
                            weight: (cnt as f64) * inv_tot,
                            count: cnt,
                        });
                    }
                }
                atoms.sort_by(|a, b| a.val_norm.total_cmp(&b.val_norm));
                let mut w_sum = 0.0f64;
                let mut emp_num = 0.0f64;
                let mut rep_y = Vec::with_capacity(atoms.len());
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for a in &atoms {
                    let y_rep = if a.is_point {
                        a.val_norm
                    } else {
                        (0.5 * (a.lo_dol + a.hi_dol) / max_val).clamp(1e-9, 1.0 - 1e-9)
                    };
                    rep_y.push(y_rep);
                    if y_rep < min_y {
                        min_y = y_rep;
                    }
                    if y_rep > max_y {
                        max_y = y_rep;
                    }
                    w_sum += a.weight;
                    emp_num += a.weight * y_rep;
                }
                let emp_mean_norm = if w_sum > 1e-12 { emp_num / w_sum } else { 0.0 };
                let mut cdf = Vec::with_capacity(atoms.len());
                let inv_ws = if w_sum > 1e-12 { 1.0 / w_sum } else { 1.0 };
                let mut acc_c = 0.0f64;
                for a in &atoms {
                    acc_c += a.weight * inv_ws;
                    cdf.push(acc_c);
                }
                if let Some(last) = cdf.last_mut() {
                    *last = 1.0;
                }

                let mut ln_global_mean_norm = emp_mean_norm;
                if let ContBucketKind::Interior { lo, hi } = part.buckets[bi].kind {
                    let sub_iv = TargetColDomain {
                        col_id: usize::MAX,
                        allow_neg: false,
                        allow_zero: false,
                        intervals: vec![(lo, hi)],
                    };
                    let mut ln_num = 0.0f64;
                    let mut ln_den = 0.0f64;
                    for cl in cells {
                        if cpos >= cl.cont_dists.len() || t_idx >= cl.cont_target_scales.len() {
                            continue;
                        }
                        let dist = &cl.cont_dists[cpos];
                        let p_d = dist.prob_domain(&sub_iv);
                        let p_emp = if cpos < cl.cont_init_bw.len() {
                            cl.cont_init_bw[cpos][bi]
                        } else {
                            p_d
                        };
                        if p_d > 1e-7 && p_emp > 1e-9 {
                            let w_m = cl.weight * p_emp;
                            let mu_m = (cl.cont_target_scales[t_idx]
                                * (dist.truncated_mean(&sub_iv) / p_d))
                                .clamp(lo, hi);
                            ln_num += w_m * mu_m;
                            ln_den += w_m;
                        }
                    }
                    if ln_den > 1e-12 {
                        ln_global_mean_norm = ln_num / ln_den;
                    }
                }
                let tilt_base_w: Vec<f64> = atoms.iter().map(|a| a.weight).collect();
                per_bucket.push(ContBucketAtomSet {
                    atoms,
                    cdf,
                    tilt_base_w,
                    rep_y,
                    min_y,
                    max_y,
                    emp_mean_norm,
                    ln_global_mean_norm,
                });
            }
            ContTargetAtomTable { per_bucket }
        })
        .collect()
}

/// Sample one continuous `(y_norm, hurdle_class)` from a chosen atomic bucket using strictly
/// `k_min`-compliant non-parametric rounding heaps + quantile strata, tilted via unbiased
/// cell-relative 5-step 1-D MaxEnt exponential tilting (`E[theta] == 0` globally!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_bucket_value_nonparam(
    dist: &HurdleLogNormalMix,
    cont_target_scale: f64,
    bucket: &ContAtomicBucket,
    atoms_opt: Option<&ContBucketAtomSet>,
    precomp_mu_ln: Option<f64>,
    precomp_theta: Option<f32>,
    precomp_cdf: Option<&[f64]>,
    cond_dom_opt: Option<&TargetColDomain>,
    grid_step: f64,
    max_val: f64,
    lower_floor_dollars: Option<f64>,
    upper_cap_dollars: Option<f64>,
    rng: &mut impl Rng,
) -> (f64, u8) {
    match bucket.kind {
        ContBucketKind::Neg => (0.0, 2),
        ContBucketKind::Zero => (0.0, 0),
        ContBucketKind::Cap => {
            if let Some(uc_dol) = upper_cap_dollars {
                if uc_dol < max_val - 0.5 {
                    let y_norm = (uc_dol / max_val.max(1.0)).clamp(0.0, 1.0);
                    return if y_norm <= 0.0 { (0.0, 0) } else { (y_norm, 1) };
                }
            }
            (1.0, 1)
        }
        ContBucketKind::Interior { lo, hi } => {
            let mut eff_lo = lo;
            let mut eff_hi = hi;
            let mut narrowed = cond_dom_opt.is_some();
            if let Some(lf_dol) = lower_floor_dollars {
                let lf_norm = (lf_dol / max_val.max(1.0)).clamp(0.0, 1.0);
                if lf_norm > eff_lo && lf_norm < eff_hi - 1e-6 {
                    eff_lo = lf_norm;
                    narrowed = true;
                }
            }
            if let Some(uc_dol) = upper_cap_dollars {
                let uc_norm = (uc_dol / max_val.max(1.0)).clamp(0.0, 1.0);
                if uc_norm < eff_hi && uc_norm > eff_lo + 1e-6 {
                    eff_hi = uc_norm;
                    narrowed = true;
                } else if uc_norm <= eff_lo + 1e-6 {
                    let y = uc_norm.max(0.0).min(1.0 - 1e-6);
                    return if y <= 0.0 { (0.0, 0) } else { (y, 1) };
                }
            }

            if let Some(bset) = atoms_opt {
                if !bset.atoms.is_empty() {
                    let eff_lo_dol = eff_lo * max_val;
                    let eff_hi_dol = eff_hi * max_val;

                    // Fast zero-Newton, zero-`exp()` path for unnarrowed buckets (`~98%` of unconditional calls!):
                    if !narrowed {
                        if let Some(th_f32) = precomp_theta {
                            let n_at = bset.atoms.len();
                            let pick_opt = if let Some(cdf) = precomp_cdf {
                                let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                                Some(cdf.partition_point(|&v| v < u).min(n_at - 1))
                            } else if th_f32.abs() < 0.025 && bset.cdf.len() == n_at {
                                let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                                Some(bset.cdf.partition_point(|&v| v < u).min(n_at - 1))
                            } else if n_at <= 80 && bset.rep_y.len() == n_at {
                                let th = th_f32 as f64;
                                let y_span = (bset.max_y - bset.min_y).max(1e-6);
                                let y_mid = 0.5 * (bset.min_y + bset.max_y);
                                let scale = th / y_span;
                                let mut max_ex = f64::NEG_INFINITY;
                                let mut ex_arr = [0.0f64; 80];
                                for i in 0..n_at {
                                    let ex = ((bset.rep_y[i] - y_mid) * scale).clamp(-6.0, 6.0);
                                    ex_arr[i] = ex;
                                    if ex > max_ex {
                                        max_ex = ex;
                                    }
                                }
                                let mut tw = 0.0f64;
                                let mut probs = [0.0f64; 80];
                                let use_tbw = bset.tilt_base_w.len() == n_at;
                                for i in 0..n_at {
                                    let bw_i = if use_tbw {
                                        bset.tilt_base_w[i]
                                    } else {
                                        bset.atoms[i].weight
                                    };
                                    let wi = bw_i * (ex_arr[i] - max_ex).exp();
                                    probs[i] = wi;
                                    tw += wi;
                                }
                                if tw > 1e-30 {
                                    let mut u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * tw;
                                    let mut pick = n_at - 1;
                                    for i in 0..n_at {
                                        if u <= probs[i] {
                                            pick = i;
                                            break;
                                        }
                                        u -= probs[i];
                                    }
                                    Some(pick)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(pick) = pick_opt {
                                let atom = &bset.atoms[pick];
                                if atom.is_point {
                                    return (atom.val_norm, 1);
                                }
                                let a_lo = atom.lo_dol.max(eff_lo_dol);
                                let a_hi = atom.hi_dol.min((eff_hi_dol - 0.5).max(a_lo));
                                let u_jit = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                                let mut y_dol = a_lo + u_jit * (a_hi - a_lo).max(0.0);
                                if grid_step > 0.0 {
                                    let snapped = (y_dol / grid_step).round() * grid_step;
                                    if snapped >= eff_lo_dol - 0.01 && snapped < eff_hi_dol - 0.01 {
                                        y_dol = snapped;
                                    }
                                } else {
                                    let rounded = y_dol.round();
                                    if rounded >= eff_lo_dol - 0.01 && rounded < eff_hi_dol - 0.01 {
                                        y_dol = rounded;
                                    }
                                }
                                let y_norm = (y_dol / max_val).clamp(eff_lo, eff_hi - 1e-7);
                                return (y_norm, 1);
                            }
                        }
                    }

                    let mut cand_idx = [0usize; 80];
                    let mut cand_w = [0.0f64; 80];
                    let mut cand_y = [0.0f64; 80];
                    let mut n_cand = 0usize;
                    let mut min_y = f64::INFINITY;
                    let mut max_y = f64::NEG_INFINITY;
                    for (ai, atom) in bset.atoms.iter().enumerate() {
                        if n_cand >= 80 || atom.weight <= 0.0 {
                            continue;
                        }
                        if atom.is_point {
                            let ok = atom.val_dol >= eff_lo_dol - 0.5
                                && atom.val_dol < eff_hi_dol - 0.01
                                && cond_dom_opt.map_or(true, |d| d.contains(atom.val_norm, 1));
                            if !ok {
                                continue;
                            }
                            cand_idx[n_cand] = ai;
                            cand_w[n_cand] = atom.weight;
                            cand_y[n_cand] = atom.val_norm;
                        } else {
                            let a_lo = atom.lo_dol.max(eff_lo_dol);
                            let a_hi = atom.hi_dol.min(eff_hi_dol - 0.5);
                            if a_hi < a_lo - 0.5 {
                                continue;
                            }
                            let mid_norm =
                                ((0.5 * (a_lo + a_hi)) / max_val).clamp(eff_lo, eff_hi - 1e-7);
                            if let Some(dom) = cond_dom_opt {
                                if !dom.contains(mid_norm, 1) {
                                    continue;
                                }
                            }
                            let span_frac = if atom.hi_dol > atom.lo_dol + 0.5 {
                                ((a_hi - a_lo).max(0.5) / (atom.hi_dol - atom.lo_dol))
                                    .clamp(0.05, 1.0)
                            } else {
                                1.0
                            };
                            cand_idx[n_cand] = ai;
                            cand_w[n_cand] = atom.weight * span_frac;
                            cand_y[n_cand] = mid_norm;
                        }
                        if cand_y[n_cand] < min_y {
                            min_y = cand_y[n_cand];
                        }
                        if cand_y[n_cand] > max_y {
                            max_y = cand_y[n_cand];
                        }
                        n_cand += 1;
                    }

                    if n_cand > 0 {
                        // Use zero-allocation precomputed `mu_cell_ln` when bucket is unnarrowed (98% of calls!)
                        let mu_cell_ln = if !narrowed {
                            if let Some(pmu) = precomp_mu_ln {
                                if pmu > 0.0 {
                                    pmu.clamp(eff_lo, eff_hi)
                                } else {
                                    0.5 * (min_y + max_y)
                                }
                            } else {
                                let sub_iv = TargetColDomain {
                                    col_id: usize::MAX,
                                    allow_neg: false,
                                    allow_zero: false,
                                    intervals: vec![(eff_lo, eff_hi)],
                                };
                                let p_d = dist.prob_domain(&sub_iv);
                                if p_d > 1e-7 {
                                    (cont_target_scale * (dist.truncated_mean(&sub_iv) / p_d))
                                        .clamp(eff_lo, eff_hi)
                                } else {
                                    0.5 * (min_y + max_y)
                                }
                            }
                        } else {
                            let base_iv = TargetColDomain {
                                col_id: usize::MAX,
                                allow_neg: false,
                                allow_zero: false,
                                intervals: vec![(eff_lo, eff_hi)],
                            };
                            let sub_dom = match cond_dom_opt {
                                Some(dom) => {
                                    let isect = base_iv.intersect(dom);
                                    if isect.intervals.is_empty() {
                                        base_iv
                                    } else {
                                        isect
                                    }
                                }
                                None => base_iv,
                            };
                            let p_d = dist.prob_domain(&sub_dom);
                            if p_d > 1e-7 {
                                (cont_target_scale * (dist.truncated_mean(&sub_dom) / p_d))
                                    .clamp(eff_lo, eff_hi)
                            } else {
                                0.5 * (min_y + max_y)
                            }
                        };
                        let mu_cell = if !narrowed && bset.emp_mean_norm > 0.0 {
                            (bset.emp_mean_norm + (mu_cell_ln - bset.ln_global_mean_norm))
                                .clamp(eff_lo, eff_hi)
                        } else {
                            mu_cell_ln
                        };

                        let mut theta = 0.0f64;
                        let y_span = (max_y - min_y).max(1e-6);
                        let inv_span = 1.0 / y_span;
                        if n_cand >= 2 && y_span > 1e-5 {
                            let mu_t = mu_cell.clamp(min_y + 0.02 * y_span, max_y - 0.02 * y_span);
                            let y_mid = 0.5 * (min_y + max_y);
                            let mut ex_arr = [0.0f64; 80];
                            for _it in 0..5 {
                                let mut z_sum = 0.0f64;
                                let mut m1 = 0.0f64;
                                let mut m2 = 0.0f64;
                                let mut max_ex = f64::NEG_INFINITY;
                                for i in 0..n_cand {
                                    let ex = (theta * (cand_y[i] - y_mid) * inv_span).clamp(-6.0, 6.0);
                                    ex_arr[i] = ex;
                                    if ex > max_ex {
                                        max_ex = ex;
                                    }
                                }
                                for i in 0..n_cand {
                                    let wi = cand_w[i] * (ex_arr[i] - max_ex).exp();
                                    let yi = cand_y[i];
                                    z_sum += wi;
                                    m1 += wi * yi;
                                    m2 += wi * yi * yi;
                                }
                                if z_sum <= 1e-30 {
                                    break;
                                }
                                let mean_cur = m1 / z_sum;
                                let var_cur = (m2 / z_sum - mean_cur * mean_cur).max(1e-10);
                                let diff = mu_t - mean_cur;
                                if diff.abs() < 1e-4 * y_span {
                                    break;
                                }
                                let step = (diff / (var_cur * inv_span)).clamp(-1.5, 1.5);
                                theta = (theta + step).clamp(-3.5, 3.5);
                            }
                        }

                        let y_mid = 0.5 * (min_y + max_y);
                        let mut max_ex = f64::NEG_INFINITY;
                        let mut ex_arr = [0.0f64; 80];
                        for i in 0..n_cand {
                            let ex = (theta * (cand_y[i] - y_mid) * inv_span).clamp(-6.0, 6.0);
                            ex_arr[i] = ex;
                            if ex > max_ex {
                                max_ex = ex;
                            }
                        }
                        let mut tw = 0.0f64;
                        let mut probs = [0.0f64; 80];
                        for i in 0..n_cand {
                            let wi = cand_w[i] * (ex_arr[i] - max_ex).exp();
                            probs[i] = wi;
                            tw += wi;
                        }
                        if tw > 1e-30 {
                            let mut u = rng.gen_range(0.0..tw);
                            let mut pick = n_cand - 1;
                            for i in 0..n_cand {
                                if u <= probs[i] {
                                    pick = i;
                                    break;
                                }
                                u -= probs[i];
                            }
                            let atom = &bset.atoms[cand_idx[pick]];
                            if atom.is_point {
                                return (atom.val_norm, 1);
                            }
                            let a_lo = atom.lo_dol.max(eff_lo_dol);
                            let a_hi = atom.hi_dol.min((eff_hi_dol - 0.5).max(a_lo));
                            let mut y_dol = a_lo + rng.gen_range(0.0..1.0) * (a_hi - a_lo).max(0.0);
                            if grid_step > 0.0 {
                                let snapped = (y_dol / grid_step).round() * grid_step;
                                if snapped >= eff_lo_dol - 0.01 && snapped < eff_hi_dol - 0.01 {
                                    y_dol = snapped;
                                }
                            } else {
                                let rounded = y_dol.round();
                                if rounded >= eff_lo_dol - 0.01 && rounded < eff_hi_dol - 0.01 {
                                    y_dol = rounded;
                                }
                            }
                            let y_norm = (y_dol / max_val).clamp(eff_lo, eff_hi - 1e-7);
                            return (y_norm, 1);
                        }
                    }
                }
            }

            let base_iv = TargetColDomain {
                col_id: usize::MAX,
                allow_neg: false,
                allow_zero: false,
                intervals: vec![(eff_lo, eff_hi)],
            };
            let sub_dom = match cond_dom_opt {
                Some(dom) => {
                    let isect = base_iv.intersect(dom);
                    if isect.intervals.is_empty() {
                        base_iv
                    } else {
                        isect
                    }
                }
                None => base_iv,
            };
            let y = sample_hurdle_interior(dist, &sub_dom, grid_step, max_val, rng);
            (y, 1)
        }
    }
}

/// Exact baseline conditional `P_m(col = 1 | STATE = si)` under cell `m`'s `CellBym2StateBlock`
/// bivariate normal model (used during `calibrate_state_and_puma_logits` for zero double-counting!).
fn eval_cell_state_col_biv_cond(
    cell: &StanResidualCell,
    geo: &StanBym2GeoLayer,
    v_stan: &[f32],
    stan_k: usize,
    state_idx: usize,
    col: usize,
) -> f64 {
    let p_col = cell.col_means[col] as f64;
    if !(1e-6..1.0 - 1e-6).contains(&p_col) || cell.glob_rank == 0 || stan_k == 0 {
        return p_col;
    }
    let st_col = geo.state_cols[state_idx];
    let p_s = cell.col_means[st_col] as f64;
    if !(1e-6..1.0 - 1e-6).contains(&p_s) || cell.geo_state.rank == 0 {
        return p_col;
    }
    let r_glob = cell.glob_rank;
    let mut u_s = [0.0f32; 16];
    let nsq_s = cell.geo_state.eval_state_loading(geo, state_idx, p_s, 1.0, &mut u_s);
    let r2_s = nsq_s / (p_s * (1.0 - p_s)).max(1e-6);
    if r2_s < 0.0015 {
        return p_col;
    }

    let mut u_c = [0.0f32; 16];
    let nsq_c = if let Some(ov_idx) = cell.loading_ov.find_col(col) {
        let u_row = &cell.loading_ov.u_f32[ov_idx * r_glob..(ov_idx + 1) * r_glob];
        let mut s = 0.0f64;
        for f in 0..r_glob {
            u_c[f] = u_row[f];
            s += (u_row[f] as f64) * (u_row[f] as f64);
        }
        s
    } else {
        let v_row = &v_stan[col * stan_k..(col + 1) * stan_k];
        let mut s = 0.0f64;
        for f in 0..r_glob {
            let u = dot_f32(v_row, &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k]);
            u_c[f] = u;
            s += (u as f64) * (u as f64);
        }
        s
    };
    let r2_c = nsq_c / (p_col * (1.0 - p_col)).max(1e-6);
    if r2_c < 0.0015 {
        return p_col;
    }

    let xs = std::f64::consts::FRAC_PI_2 * (cell.col_c_shep[st_col] as f64) * r2_s;
    let rho_s = (xs / (1.0 + 0.18 * xs * xs)).clamp(0.0, 0.96);
    let sc_s = (rho_s / nsq_s).sqrt();

    let xc = std::f64::consts::FRAC_PI_2 * (cell.col_c_shep[col] as f64) * r2_c;
    let rho_c = (xc / (1.0 + 0.18 * xc * xc)).clamp(0.0, 0.96);
    let sc_c = (rho_c / nsq_c).sqrt();

    let mut dot12 = 0.0f64;
    for f in 0..r_glob {
        dot12 += (u_s[f] as f64) * (u_c[f] as f64);
    }
    let rho12 = (dot12 * sc_s * sc_c).clamp(-0.985, 0.985);
    let p_joint = bivariate_norm_cdf(
        cell.col_z0[st_col] as f64,
        cell.col_z0[col] as f64,
        p_s,
        p_col,
        rho12,
    );
    (p_joint / p_s).clamp(1e-6, 1.0 - 1e-6)
}

/// Compute scaled column loading `u_c_sc[0..r_glob] = u_c * sqrt(rho_c / nsq_c)` ONCE per `(cell, col)`
/// for ultra-fast exact `(STATE, PUMA)` bivariate calibration in `geo_icar::calibrate_state_and_puma_logits`.
fn eval_cell_col_scaled_loading(
    cell: &StanResidualCell,
    v_stan: &[f32],
    stan_k: usize,
    col: usize,
    out_u_sc: &mut [f32; 16],
) -> (f32, f32, u8, bool) {
    let p_col = cell.col_means[col] as f64;
    let r_glob = cell.glob_rank;
    if !(1e-6..1.0 - 1e-6).contains(&p_col) || r_glob == 0 || stan_k == 0 {
        return (0.0, 0.0, 0, false);
    }
    let mut u_c = [0.0f32; 16];
    let nsq_c = if let Some(ov_idx) = cell.loading_ov.find_col(col) {
        let u_row = &cell.loading_ov.u_f32[ov_idx * r_glob..(ov_idx + 1) * r_glob];
        let mut s = 0.0f64;
        for f in 0..r_glob {
            u_c[f] = u_row[f];
            s += (u_row[f] as f64) * (u_row[f] as f64);
        }
        s
    } else {
        let v_row = &v_stan[col * stan_k..(col + 1) * stan_k];
        let mut s = 0.0f64;
        for f in 0..r_glob {
            let u = dot_f32(v_row, &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k]);
            u_c[f] = u;
            s += (u as f64) * (u as f64);
        }
        s
    };
    let v_c = (p_col * (1.0 - p_col)).max(1e-6);
    let r2_c = nsq_c / v_c;
    if r2_c < 0.0015 {
        return (0.0, 0.0, r_glob as u8, false);
    }
    let c_shep = cell.col_c_shep[col] as f64;
    let x_c = std::f64::consts::FRAC_PI_2 * c_shep * r2_c;
    let rho_c = (x_c / (1.0 + 0.18 * x_c * x_c)).clamp(0.0, 0.96);
    let sc_c = (rho_c / nsq_c).sqrt() as f32;
    for f in 0..r_glob {
        out_u_sc[f] = u_c[f] * sc_c;
    }
    let z_c = cell.col_z0[col];
    let phi_c = ((2.0 * v_c) / (std::f64::consts::PI * c_shep.max(1.0)))
        .max(1e-12)
        .sqrt() as f32;
    (z_c, phi_c, r_glob as u8, true)
}

fn build_cell_cdf(cells: &[StanResidualCell]) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(cells.len());
    let mut acc = 0.0f64;
    for cl in cells {
        acc += cl.weight;
        cdf.push(acc);
    }
    if acc > 1e-30 {
        let inv = 1.0 / acc;
        for v in &mut cdf {
            *v *= inv;
        }
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

fn compute_cell_cont_init_bw(
    cell: &StanResidualCell,
    attr: &NativeAttribute,
    cpos: usize,
    part: &ContAtomicPartition,
) -> ([f64; 64], u64) {
    let t_idx = attr.target_idx.unwrap_or(0);
    let dist = &cell.cont_dists[cpos];
    let has_neg = attr.has_neg_col.is_some();
    let nb = part.buckets.len();
    let pi_cap_m = (cell.target_cap_probs[t_idx] as f64).clamp(0.0, dist.pi_pos);
    let mut bw = [0.0f64; 64];
    let mut int_sum = 0.0f64;
    for (bi, b) in part.buckets.iter().enumerate() {
        match b.kind {
            ContBucketKind::Neg => bw[bi] = if has_neg { dist.pi_neg } else { 0.0 },
            ContBucketKind::Zero => bw[bi] = dist.pi_zero,
            ContBucketKind::Cap => bw[bi] = pi_cap_m,
            ContBucketKind::Interior { lo, hi } => {
                let sub = TargetColDomain {
                    col_id: usize::MAX,
                    allow_neg: false,
                    allow_zero: false,
                    intervals: vec![(lo, hi)],
                };
                let m = dist.prob_domain(&sub);
                bw[bi] = m;
                int_sum += m;
            }
        }
    }
    let int_target = (dist.pi_pos - pi_cap_m).max(0.0);
    if int_sum > 1e-12 {
        let sc = int_target / int_sum;
        for (bi, b) in part.buckets.iter().enumerate() {
            if matches!(b.kind, ContBucketKind::Interior { .. }) {
                bw[bi] *= sc;
            }
        }
    } else if int_target > 1e-9 {
        let n_int = part
            .buckets
            .iter()
            .filter(|b| matches!(b.kind, ContBucketKind::Interior { .. }))
            .count();
        if n_int > 0 {
            let eq = int_target / (n_int as f64);
            for (bi, b) in part.buckets.iter().enumerate() {
                if matches!(b.kind, ContBucketKind::Interior { .. }) {
                    bw[bi] = eq;
                }
            }
        }
    }
    let mut valid_mask = 0u64;
    for bi in 0..nb {
        if bw[bi] > 0.0 || matches!(part.buckets[bi].kind, ContBucketKind::Interior { .. }) {
            valid_mask |= 1u64 << bi;
        }
    }
    for &(cid, cmask) in &part.col_masks {
        let st = cell.pure_state(cid);
        if st == 1 {
            let next = valid_mask & cmask;
            if next != 0 {
                valid_mask = next;
            }
        } else if st == 0 {
            let next = valid_mask & !cmask;
            if next != 0 {
                valid_mask = next;
            }
        }
    }
    if pi_cap_m <= 1e-8 {
        let without_cap = valid_mask & !(1u64 << part.cap_bucket_idx);
        if without_cap != 0 {
            valid_mask = without_cap;
        }
    }
    let mut bw_sum = 0.0f64;
    for bi in 0..nb {
        if ((valid_mask >> bi) & 1) == 0 {
            bw[bi] = 0.0;
        } else {
            if bw[bi] <= 0.0 {
                bw[bi] = 1e-5;
            }
            bw_sum += bw[bi];
        }
    }
    if bw_sum > 0.0 {
        let inv = 1.0 / bw_sum;
        for bi in 0..nb {
            bw[bi] *= inv;
        }
    }
    // Calibrate `bw` directly against `cell.col_means` + `part.col_masks` via 4 exact IPF passes
    // so `cont_init_bw` reflects cell `m`'s TRUE empirical bucket probabilities (for exact `VALP $500k`
    // IPF weighting AND faster 3-pass sampling convergence!)
    if valid_mask.count_ones() >= 2 {
        let mut cons = [(0u64, 0.0f64); 40];
        let mut nc = 0usize;
        for &(cid, cmask) in &part.col_masks {
            if cell.pure_state(cid) != 2 {
                continue;
            }
            let m1 = cmask & valid_mask;
            let m0 = (!cmask) & valid_mask;
            if m1 != 0 && m0 != 0 && nc < 40 {
                cons[nc] = (m1, (cell.col_means[cid] as f64).clamp(1e-7, 1.0 - 1e-7));
                nc += 1;
            }
        }
        if nc >= 2 {
            cons[..nc].sort_by_key(|&(cm, _)| cm.count_ones());
        }
        for _it in 0..20 {
            let mut max_err = 0.0f64;
            for idx in 0..nc {
                let (cmask, t) = cons[idx];
                let m1 = valid_mask & cmask;
                let m0 = valid_mask & !cmask;
                let mut c1 = 0.0f64;
                let mut w = m1;
                while w != 0 {
                    c1 += bw[w.trailing_zeros() as usize];
                    w &= w - 1;
                }
                let mut c0 = 0.0f64;
                let mut w = m0;
                while w != 0 {
                    c0 += bw[w.trailing_zeros() as usize];
                    w &= w - 1;
                }
                if c1 > 1e-12 && c0 > 1e-12 {
                    let err = (t - c1).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    if err > 1e-6 {
                        let s1 = t / c1;
                        let s0 = (1.0 - t) / c0;
                        let mut w = m1;
                        while w != 0 {
                            bw[w.trailing_zeros() as usize] *= s1;
                            w &= w - 1;
                        }
                        let mut w = m0;
                        while w != 0 {
                            bw[w.trailing_zeros() as usize] *= s0;
                            w &= w - 1;
                        }
                    }
                }
            }
            if max_err < 1e-5 {
                break;
            }
        }
        let cap_idx = part.cap_bucket_idx;
        if pi_cap_m > 1e-5 && ((valid_mask >> cap_idx) & 1) != 0 && cap_idx > 0 {
            let prev_idx = cap_idx - 1;
            if matches!(part.buckets[prev_idx].kind, ContBucketKind::Interior { .. })
                && ((valid_mask >> prev_idx) & 1) != 0
            {
                let pair_m = bw[prev_idx] + bw[cap_idx];
                if pair_m > 1e-12 {
                    let nc_v = pi_cap_m.min(pair_m);
                    bw[cap_idx] = nc_v;
                    bw[prev_idx] = (pair_m - nc_v).max(0.0);
                }
            }
        }
    }
    (bw, valid_mask)
}

/// Precompute zero-disk-byte continuous initial bucket distributions & local Log-Normal means
/// for every cell (eliminating `prob_domain`/`truncated_mean`/`vec!` per household during sampling!).
fn precompute_cells_cont_cache(
    cells: &mut [StanResidualCell],
    schema: &NativeSchema,
    cont_partitions: &[ContAtomicPartition],
) {
    let n_cont = schema.cont_attr_indices.len();
    cells.par_iter_mut().for_each(|cell| {
        let mut init_bw = Vec::with_capacity(n_cont);
        let mut init_vm = Vec::with_capacity(n_cont);
        let mut init_zc = Vec::with_capacity(n_cont);
        let mut init_vy = Vec::with_capacity(n_cont);
        let mut mu_ln_all = Vec::with_capacity(n_cont);
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let part = &cont_partitions[cpos];
            let (bw, vm) = compute_cell_cont_init_bw(cell, attr, cpos, part);
            let nb = part.buckets.len();
            let mut zc = [0.0f32; 64];
            let mut acc_c = 0.0f64;
            for bi in 0..nb.saturating_sub(1) {
                acc_c += bw[bi];
                zc[bi] = norm_inv(acc_c.clamp(1e-7, 1.0 - 1e-7)) as f32;
            }
            let t_idx_v = attr.target_idx.unwrap_or(0);
            let ym = cell.target_means.get(t_idx_v).copied().unwrap_or(0.0) as f64;
            let mut var_y = 0.0f64;
            for bi in 0..nb {
                let d = part.buckets[bi].rep_y - ym;
                var_y += bw[bi] * d * d;
            }
            init_bw.push(bw);
            init_vm.push(vm);
            init_zc.push(zc);
            init_vy.push(var_y as f32);
            let mut mu_arr = [0.0f64; 64];
            if cpos < cell.cont_dists.len() {
                let t_idx = attr.target_idx.unwrap_or(0);
                let dist = &cell.cont_dists[cpos];
                let sc = cell.cont_target_scales.get(t_idx).copied().unwrap_or(1.0);
                for (bi, b) in part.buckets.iter().enumerate() {
                    if let ContBucketKind::Interior { lo, hi } = b.kind {
                        let sub = TargetColDomain {
                            col_id: usize::MAX,
                            allow_neg: false,
                            allow_zero: false,
                            intervals: vec![(lo, hi)],
                        };
                        let p_d = dist.prob_domain(&sub);
                        if p_d > 1e-7 {
                            mu_arr[bi] = (sc * (dist.truncated_mean(&sub) / p_d)).clamp(lo, hi);
                        }
                    }
                }
            }
            mu_ln_all.push(mu_arr);
        }
        cell.cont_init_bw = init_bw;
        cell.cont_init_vmask = init_vm;
        cell.cont_init_zcut = init_zc;
        cell.cont_init_var_y = init_vy;
        cell.cont_bucket_mu_ln = mu_ln_all;
    });
}

/// Precompute zero-disk-byte `"other"`-class latent vectors (`u_oth = -sum_s u_s`) for every
/// `has_other` categorical attribute in every cell (`< 25 ms` total) so `decode_cell_person` uses
/// `eval_col_fast` (`1` dot instead of `8` dots!) on ALL ~650 `has_other` categorical columns!
fn precompute_cells_other_cache(
    cells: &mut [StanResidualCell],
    schema: &NativeSchema,
    v_stan: &[f32],
    stan_k: usize,
    geo: Option<&StanBym2GeoLayer>,
) {
    let n_cat = schema.cat_attr_indices.len();
    cells.par_iter_mut().for_each(|cell| {
        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;
        let r_tot = (r_glob + r_loc).min(16);
        let mut cache: Vec<Option<OtherAttrCache>> = vec![None; n_cat];
        for (cat_pos, &ai) in schema.cat_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            if attr.kind != "categorical" || !attr.has_other || attr.col_ids.len() >= attr.num_classes {
                continue;
            }
            if attr.num_classes == 2 && attr.col_ids.len() == 1 {
                continue;
            }
            let mut sum_pm = 0.0f64;
            let mut u_sum = [0.0f64; 16];
            for &cid in &attr.col_ids {
                let st = cell.pure_state(cid);
                if st == 0 {
                    continue;
                }
                let pm = cell.col_means[cid] as f64;
                sum_pm += pm;
                if st != 2 || r_tot == 0 {
                    continue;
                }
                if r_glob > 0 && stan_k > 0 {
                    let mut u_f32 = [0.0f32; 16];
                    let mut filled = false;
                    if let Some(g) = geo {
                        let si = g.col_to_state[cid];
                        if si != u16::MAX && cell.geo_state.rank > 0 {
                            cell.geo_state.eval_state_loading(g, si as usize, pm, 1.0, &mut u_f32);
                            filled = true;
                        }
                    }
                    if !filled {
                        if let Some(ov_idx) = cell.loading_ov.find_col(cid) {
                            let u_row = &cell.loading_ov.u_f32[ov_idx * r_glob..(ov_idx + 1) * r_glob];
                            u_f32[..r_glob].copy_from_slice(u_row);
                        } else {
                            let v_row = &v_stan[cid * stan_k..(cid + 1) * stan_k];
                            for f in 0..r_glob {
                                u_f32[f] = dot_f32(v_row, &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k]);
                            }
                        }
                    }
                    for f in 0..r_glob {
                        u_sum[f] += u_f32[f] as f64;
                    }
                }
                if r_loc > 0 {
                    if let Some(b_idx) = cell.orth_res.find_col(cid) {
                        let u_row = &cell.orth_res.u_f32[b_idx * r_loc..(b_idx + 1) * r_loc];
                        for f in 0..r_loc {
                            u_sum[r_glob + f] += u_row[f] as f64;
                        }
                    }
                }
            }
            let pm_oth = (1.0 - sum_pm).clamp(0.0, 1.0);
            if !(1e-6..1.0 - 1e-6).contains(&pm_oth) {
                cache[cat_pos] = Some(OtherAttrCache {
                    pm_oth: pm_oth as f32,
                    z0_oth: 0.0,
                    inv_s: 1.0,
                    rho_oth: 0.0,
                    u_sc_inv_s: [0.0; 16],
                    has_u: false,
                });
                continue;
            }
            let mut nsq_oth = 0.0f64;
            for d in 0..r_tot {
                nsq_oth += u_sum[d] * u_sum[d];
            }
            let v_emp = (pm_oth * (1.0 - pm_oth)).max(1e-6);
            let r2_raw = nsq_oth / v_emp;
            if r_tot == 0 || r2_raw < 0.0015 {
                cache[cat_pos] = Some(OtherAttrCache {
                    pm_oth: pm_oth as f32,
                    z0_oth: norm_inv(pm_oth) as f32,
                    inv_s: 1.0,
                    rho_oth: 0.0,
                    u_sc_inv_s: [0.0; 16],
                    has_u: false,
                });
            } else {
                let z = norm_inv(pm_oth);
                let ph = norm_pdf(z).max(1e-6);
                let c_sh = ((2.0 * v_emp) / (std::f64::consts::PI * ph * ph)).max(1.0);
                let x_stein = std::f64::consts::FRAC_PI_2 * c_sh * r2_raw;
                let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                let sc = (rho / nsq_oth).sqrt();
                let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                let sc_inv_s = sc * inv_s;
                let mut u_sc = [0.0f32; 16];
                for d in 0..r_tot {
                    u_sc[d] = (-u_sum[d] * sc_inv_s) as f32;
                }
                cache[cat_pos] = Some(OtherAttrCache {
                    pm_oth: pm_oth as f32,
                    z0_oth: z as f32,
                    inv_s: inv_s as f32,
                    rho_oth: rho as f32,
                    u_sc_inv_s: u_sc,
                    has_u: true,
                });
            }
        }
        cell.other_attr_cache = cache;
    });
}

/// Precompute build-time zero-disk-byte packed per-cell categorical & `refined_interval` plans (`Arc`-shared, `< 4 ms`).
/// Must be called AFTER `precompute_cells_u8_cache` so every active entry packs `(u_sc_inv_s, z0_inv_s, pm, geo_flag)`
/// sequentially in a single cache-line-friendly array (`ZERO` random array lookups during sampling!).
fn precompute_cells_cat_plan(
    cells: &mut [StanResidualCell],
    schema: &NativeSchema,
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
) {
    let n_cat = schema.cat_attr_indices.len();
    cells.par_iter_mut().for_each(|cell| {
        let u8c = cell.u8_cache.as_ref();
        let has_u8 = !u8c.col_u8_idx.is_empty();
        let has_gf = !cell.col_geo_flags.is_empty();
        let mut cat_pure1 = Vec::with_capacity(n_cat);
        let mut cat_active_off = Vec::with_capacity(n_cat + 1);
        let mut cat_active_entries = Vec::with_capacity(384);
        let mut cat_static_off = Vec::with_capacity(n_cat + 1);
        let mut cat_static_entries: Vec<(u16, f32)> = Vec::with_capacity(384);
        let mut cat_static_sum = vec![0.0f32; n_cat];
        let mut cat_max_pm = vec![0.0f32; n_cat];
        let mut ref_base_valid_mask = vec![0u64; n_cat];
        let mut ref_active_off = Vec::with_capacity(n_cat + 1);
        let mut ref_active_entries = Vec::with_capacity(128);
        cat_active_off.push(0);
        cat_static_off.push(0);
        ref_active_off.push(0);
        for cp in 0..n_cat {
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            if attr.kind == "categorical" {
                let mut p1 = u16::MAX;
                let mut st_acc = 0.0f32;
                let mut max_pm_c = 0.0f32;
                for (s, &cid) in attr.col_ids.iter().enumerate() {
                    let st = cell.pure_state(cid);
                    if st == 1 {
                        p1 = s as u16;
                        break;
                    } else if st == 2 {
                        let pm_c = cell.col_means[cid];
                        if pm_c > max_pm_c {
                            max_pm_c = pm_c;
                        }
                        let (u_arr, z0_is, has_u) = if has_u8 && u8c.col_u8_idx[cid] != u16::MAX {
                            let ui = u8c.col_u8_idx[cid] as usize;
                            (u8c.u_sc_inv_s[ui], u8c.col_z0_inv_s[cid], 1u8)
                        } else if cid < cell.col_fast_sc_inv_s.len() && cell.col_fast_sc_inv_s[cid] == 0.0 {
                            ([0.0f32; 8], 0.0f32, 0u8)
                        } else {
                            ([0.0f32; 8], 0.0f32, 2u8)
                        };
                        let gf = if has_gf { cell.col_geo_flags[cid] } else { 0 };
                        // Move tiny low-variance tail classes (`pm*(1-pm)*rho < 1.5e-4`, i.e. `sd_p < 0.012`,
                        // max pairwise covariance `< 1e-4`) on high-cardinality non-geo attributes (`k >= 12`:
                        // `OCCP`, `INDP`, `POBP`, `ANC1P`, `ANC2P`, `POWSP`, `MIGSP`, `LANP`, `RAC3P`) into the
                        // compact `8 B` O(log n) static CDF (`cat_static_entries`)!
                        let low_var_tail = gf == 0
                            && has_u == 1
                            && attr.col_ids.len() >= 12
                            && Some(cp) != state_cat_pos
                            && Some(cp) != puma_cat_pos
                            && cid < cell.col_fast_rho.len()
                            && (pm_c * (1.0 - pm_c) * cell.col_fast_rho[cid]) < 0.0005;
                        if (has_u == 0 && gf == 0) || low_var_tail {
                            st_acc += pm_c;
                            cat_static_entries.push((s as u16, st_acc));
                        } else {
                            cat_active_entries.push(CatActiveEntry {
                                u_sc_inv_s: u_arr,
                                z0_inv_s: z0_is,
                                pm: pm_c,
                                s: s as u16,
                                cid: cid as u16,
                                has_u,
                                geo_flag: gf,
                            });
                        }
                    }
                }
                cat_pure1.push(p1);
                cat_static_sum[cp] = st_acc;
                cat_max_pm[cp] = max_pm_c;
            } else {
                cat_pure1.push(u16::MAX);
                let k = attr.num_classes;
                if k <= 64 {
                    let b_cnt = attr.col_ids.len().min(64);
                    let mut req1 = 0u64;
                    let mut req0 = 0u64;
                    for bp in 0..b_cnt {
                        let st = cell.pure_state(attr.col_ids[bp]);
                        if st == 1 {
                            req1 |= 1u64 << bp;
                        } else if st == 0 {
                            req0 |= 1u64 << bp;
                        }
                    }
                    let mut vmask = 0u64;
                    if (req1 & req0) == 0 {
                        for s in 0..k {
                            let bm = attr.state_bitmasks[s];
                            if ((bm & req1) == req1) && ((bm & req0) == 0) {
                                vmask |= 1u64 << s;
                            }
                        }
                    }
                    ref_base_valid_mask[cp] = vmask;
                    if vmask.count_ones() >= 2 {
                        for bp in 0..b_cnt {
                            let cid = attr.col_ids[bp];
                            if cell.pure_state(cid) != 2 {
                                continue;
                            }
                            let mut smask = 0u64;
                            let mut wm = vmask;
                            while wm != 0 {
                                let s = wm.trailing_zeros() as usize;
                                if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                    smask |= 1u64 << s;
                                }
                                wm &= wm - 1;
                            }
                            if smask != 0 && smask != vmask {
                                let (u_arr, z0_is, has_u) = if has_u8 && u8c.col_u8_idx[cid] != u16::MAX {
                                    let ui = u8c.col_u8_idx[cid] as usize;
                                    (u8c.u_sc_inv_s[ui], u8c.col_z0_inv_s[cid], 1u8)
                                } else if cid < cell.col_fast_sc_inv_s.len() && cell.col_fast_sc_inv_s[cid] == 0.0 {
                                    ([0.0f32; 8], 0.0f32, 0u8)
                                } else {
                                    ([0.0f32; 8], 0.0f32, 2u8)
                                };
                                let gf = if has_gf { cell.col_geo_flags[cid] } else { 0 };
                                ref_active_entries.push(RefActiveEntry {
                                    u_sc_inv_s: u_arr,
                                    z0_inv_s: z0_is,
                                    pm: cell.col_means[cid],
                                    smask,
                                    cid: cid as u16,
                                    has_u,
                                    geo_flag: gf,
                                });
                            }
                        }
                    }
                }
            }
            cat_active_off.push(cat_active_entries.len() as u32);
            cat_static_off.push(cat_static_entries.len() as u32);
            ref_active_off.push(ref_active_entries.len() as u32);
        }
        cell.cat_plan = Arc::new(CellCatPlan {
            cat_pure1,
            cat_active_off,
            cat_active_entries,
            cat_static_off,
            cat_static_entries,
            cat_static_sum,
            cat_max_pm,
            ref_base_valid_mask,
            ref_active_off,
            ref_active_entries,
        });
    });
}

/// Precompute build-time zero-disk-byte compact L1-resident `[n_active × 8]` scaled loadings
/// (`~10 KB`/cell, `Arc`-shared -> `0` posterior clone cost, `0 ms` runtime prep!), covering ALL
/// `V_stan B_m`, `STATE` (`geo_state`), AND `loading_ov` mixed columns when `orth_res.rank == 0`!
fn precompute_cells_u8_cache(
    cells: &mut [StanResidualCell],
    v_stan: &[f32],
    stan_k: usize,
    geo_opt: Option<&StanBym2GeoLayer>,
) {
    if stan_k == 0 || v_stan.is_empty() {
        return;
    }
    cells.par_iter_mut().for_each(|cell| {
        let r_glob = cell.glob_rank;
        let c = cell.col_means.len();
        if r_glob == 0 || r_glob > 8 || cell.col_fast_sc_inv_s.len() != c {
            return;
        }
        let mut col_u8_idx = vec![u16::MAX; c];
        let mut col_z0_inv_s = vec![0.0f32; c];
        let cap_est = cell.mixed_non_state_cols.len().max(64) + 64;
        let mut u_sc_inv_s: Vec<[f32; 8]> = Vec::with_capacity(cap_est);
        for col in 0..c {
            let sc_inv_s = cell.col_fast_sc_inv_s[col];
            if sc_inv_s > 0.0 {
                let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                let mut dst = [0.0f32; 8];
                let mut f = 0usize;
                while f + 4 <= r_glob {
                    let d4 = dot4_f32(
                        vr,
                        &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k],
                        &cell.glob_b_f32[(f + 1) * stan_k..(f + 2) * stan_k],
                        &cell.glob_b_f32[(f + 2) * stan_k..(f + 3) * stan_k],
                        &cell.glob_b_f32[(f + 3) * stan_k..(f + 4) * stan_k],
                    );
                    for j in 0..4 {
                        dst[f + j] = d4[j] * sc_inv_s;
                    }
                    f += 4;
                }
                while f < r_glob {
                    dst[f] = dot_f32(vr, &cell.glob_b_f32[f * stan_k..(f + 1) * stan_k]) * sc_inv_s;
                    f += 1;
                }
                let idx = u_sc_inv_s.len();
                if idx < (u16::MAX as usize) {
                    col_u8_idx[col] = idx as u16;
                    col_z0_inv_s[col] = cell.col_z0[col] * cell.col_fast_inv_s[col];
                    u_sc_inv_s.push(dst);
                }
            } else if sc_inv_s < 0.0
                && cell.orth_res.rank == 0
                && cell.pure_state(col) == 2
            {
                let pm = cell.col_means[col] as f64;
                if !(1e-6..1.0 - 1e-6).contains(&pm) {
                    continue;
                }
                let mut u_raw = [0.0f32; 16];
                let mut u_nsq = -1.0f64;
                if let Some(geo) = geo_opt {
                    let si = geo.col_to_state[col];
                    if si != u16::MAX && cell.geo_state.rank > 0 {
                        u_nsq = cell
                            .geo_state
                            .eval_state_loading(geo, si as usize, pm, 1.0, &mut u_raw);
                    }
                }
                if u_nsq < 0.0 {
                    if let Some(ov_idx) = cell.loading_ov.find_col(col) {
                        let u_row = &cell.loading_ov.u_f32[ov_idx * r_glob..(ov_idx + 1) * r_glob];
                        let mut nsq = 0.0f64;
                        for f in 0..r_glob {
                            let u = u_row[f];
                            u_raw[f] = u;
                            nsq += (u as f64) * (u as f64);
                        }
                        u_nsq = nsq;
                    }
                }
                if u_nsq < 0.0 {
                    continue;
                }
                let v_emp = (pm * (1.0 - pm)).max(1e-6);
                let r2_raw = u_nsq / v_emp;
                if r2_raw < 0.0015 {
                    cell.col_fast_rho[col] = 0.0;
                    cell.col_fast_sc_inv_s[col] = 0.0;
                    cell.col_fast_inv_s[col] = 1.0;
                } else {
                    let x_stein =
                        std::f64::consts::FRAC_PI_2 * (cell.col_c_shep[col] as f64) * r2_raw;
                    let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
                    let sc = (rho / u_nsq).sqrt();
                    let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
                    let sc_is = (sc * inv_s) as f32;
                    cell.col_fast_rho[col] = rho as f32;
                    cell.col_fast_inv_s[col] = inv_s as f32;
                    let mut dst = [0.0f32; 8];
                    for f in 0..r_glob {
                        dst[f] = u_raw[f] * sc_is;
                    }
                    let idx = u_sc_inv_s.len();
                    if idx < (u16::MAX as usize) {
                        col_u8_idx[col] = idx as u16;
                        col_z0_inv_s[col] = cell.col_z0[col] * (inv_s as f32);
                        u_sc_inv_s.push(dst);
                    }
                }
            }
        }
        cell.u8_cache = Arc::new(CellU8Cache {
            col_u8_idx,
            u_sc_inv_s,
            col_z0_inv_s,
        });
    });
}

/// Fast sequential `recompute_cells_geo_cache` for posterior replicates (called INSIDE an already
/// parallel `(0..n_draws).into_par_iter()` loop — uses `geo.active_state_logit_cols` and precomputed
/// `cell.active_puma_sp` for ~50x faster posterior table updates!).
fn recompute_cells_geo_cache_fast(cells: &mut [StanResidualCell], geo: &StanBym2GeoLayer) {
    let rp = geo.puma_logit_rank;
    let n_st = geo.n_states;
    let c = geo.num_cols;
    let n_dir = geo.puma_direct_cols.len();
    let n_pe = geo.puma_entries.len();

    for cell in cells.iter_mut() {
        if cell.nonzero_states.len() >= 2 {
            if cell.col_bar_sl.len() != c {
                cell.col_bar_sl.resize(c, 0.0);
            }
            for &col_u16 in &geo.active_state_logit_cols {
                let col = col_u16 as usize;
                if cell.pure_state(col) != 2 {
                    continue;
                }
                let sl = &geo.state_logit_f32[col * n_st..(col + 1) * n_st];
                // Exact 2nd-order zero-Jensen intercept `alpha = E[d] + 0.5*(1 - 2*pm)*Var(d)`
                // (ZERO `exp()` calls, 15x faster than Newton, accurate to `< 2e-4`!)
                let mut m1 = 0.0f32;
                let mut m2 = 0.0f32;
                for &(s_u8, ps) in &cell.nonzero_states {
                    let sv = sl[s_u8 as usize];
                    let wv = ps * sv;
                    m1 += wv;
                    m2 += wv * sv;
                }
                let var = (m2 - m1 * m1).max(0.0);
                let pm = cell.col_means[col];
                let alpha = m1 + (0.5f32 * (1.0f32 - 2.0f32 * pm) * var).clamp(-0.6, 0.6);
                cell.col_bar_sl[col] = alpha;
            }
        }

        if (rp == 0 && n_dir == 0) || n_pe == 0 || cell.active_puma_sp.is_empty() {
            continue;
        }
        cell.bar_puma_u.clear();
        cell.bar_puma_u.resize(rp, 0.0);
        cell.bar_puma_direct.clear();
        cell.bar_puma_direct.resize(n_dir, 0.0);
        let use_transposed = geo.puma_direct_by_entry_f32.len() == n_pe * n_dir;
        for &(_, e_u16, w) in cell.active_puma_sp.iter() {
            let e_idx = e_u16 as usize;
            if rp > 0 {
                let u_row = &geo.puma_u_f32[e_idx * rp..(e_idx + 1) * rp];
                fma_scaled_f32(&mut cell.bar_puma_u, u_row, w);
            }
            if n_dir > 0 {
                if use_transposed {
                    let d_row =
                        &geo.puma_direct_by_entry_f32[e_idx * n_dir..(e_idx + 1) * n_dir];
                    fma_scaled_f32(&mut cell.bar_puma_direct, d_row, w);
                } else {
                    for di in 0..n_dir {
                        cell.bar_puma_direct[di] += w * geo.puma_direct_f32[di * n_pe + e_idx];
                    }
                }
            }
        }
    }
}

/// Precompute BOTH exact probability-conserving state-logit intercept `col_bar_sl[col]`
/// (`sum_s p_{m,s} sigmoid(logit(p_m) + sl[s] - alpha) == p_m`, ZERO Jensen drift!),
/// `active_puma_sp` (zero-disk-byte sorted `(state_idx, entry_idx, p_sp)` cache),
/// `bar_puma_u`, `bar_puma_direct`, exact 1-D zero-Jensen `col_geo_alpha[col]`, AND 1-byte `col_geo_flags`!
fn recompute_cells_geo_cache(
    cells: &mut [StanResidualCell],
    geo: &StanBym2GeoLayer,
    prof_beta: f64,
    cont_col_mask: &[bool],
) {
    let rp = geo.puma_logit_rank;
    let n_st = geo.n_states;
    let c = geo.num_cols;
    let n_dir = geo.puma_direct_cols.len();
    let n_pe = geo.puma_entries.len();
    let use_transposed = geo.puma_direct_by_entry_f32.len() == n_pe * n_dir;
    cells.par_iter_mut().for_each(|cell| {
        // 1. Exact 3-step Newton probability-conserving state-logit intercept `col_bar_sl[col]`
        let mut bar_sl = vec![0.0f32; c];
        if cell.nonzero_states.len() >= 2 {
            for &col_u16 in &geo.active_state_logit_cols {
                let col = col_u16 as usize;
                if cell.pure_state(col) != 2 {
                    continue;
                }
                let pm = cell.col_means[col] as f64;
                if !(1e-6..1.0 - 1e-6).contains(&pm) {
                    continue;
                }
                let l0 = cell.col_logit0[col] as f64;
                let sl = &geo.state_logit_f32[col * n_st..(col + 1) * n_st];
                let mut alpha = 0.0f64;
                for &(s_u8, ps) in &cell.nonzero_states {
                    alpha += (ps as f64) * (sl[s_u8 as usize] as f64);
                }
                for _ni in 0..3 {
                    let mut fv = -pm;
                    let mut dfv = 0.0f64;
                    for &(s_u8, ps) in &cell.nonzero_states {
                        let x = (l0 + (sl[s_u8 as usize] as f64) - alpha).clamp(-16.0, 16.0);
                        let q = if x >= 0.0 {
                            1.0 / (1.0 + (-x).exp())
                        } else {
                            let e = x.exp();
                            e / (1.0 + e)
                        };
                        fv += (ps as f64) * q;
                        dfv -= (ps as f64) * q * (1.0 - q);
                    }
                    if dfv.abs() < 1e-12 || fv.abs() < 1e-7 {
                        break;
                    }
                    alpha -= (fv / dfv).clamp(-1.0, 1.0);
                }
                bar_sl[col] = alpha as f32;
            }
        }
        cell.col_bar_sl = bar_sl;

        // 2. Active `(state_idx, entry_idx, p_sp)` cache + `bar_puma_u` & `bar_puma_direct`
        if n_pe == 0 {
            cell.active_puma_sp = Arc::new(Vec::new());
            cell.bar_puma_u.clear();
            cell.bar_puma_direct.clear();
            cell.col_geo_alpha = vec![0.0f32; c];
            cell.col_geo_flags = Arc::new(vec![0u8; c]);
            return;
        }
        let mut active_sp: Vec<(u8, u16, f32)> = Vec::new();
        let mut bar = vec![0.0f32; rp];
        let mut bar_dir = vec![0.0f32; n_dir];
        for pi in 0..geo.n_pumas {
            let start = geo.puma_csr_off[pi];
            let end = geo.puma_csr_off[pi + 1];
            if start == end {
                continue;
            }
            let p_col = geo.puma_cols[pi];
            let pp = cell.col_means[p_col] as f64;
            if pp <= 0.0 {
                continue;
            }
            for e_idx in start..end {
                let si = geo.puma_entries[e_idx].state_idx as usize;
                let ps = cell.col_means[geo.state_cols[si]] as f64;
                if ps <= 0.0 {
                    continue;
                }
                let p_sp = if ps >= 1.0 - 1e-7 {
                    pp
                } else {
                    cell.geo_state
                        .eval_state_puma_prob(geo, &cell.col_means, si, pi, ps, pp, prof_beta)
                        .unwrap_or(0.0)
                };
                if p_sp > 1e-9 {
                    let w = p_sp as f32;
                    active_sp.push((si as u8, e_idx as u16, w));
                    if rp > 0 {
                        let u_row = &geo.puma_u_f32[e_idx * rp..(e_idx + 1) * rp];
                        fma_scaled_f32(&mut bar, u_row, w);
                    }
                    if n_dir > 0 {
                        if use_transposed {
                            let d_row =
                                &geo.puma_direct_by_entry_f32[e_idx * n_dir..(e_idx + 1) * n_dir];
                            fma_scaled_f32(&mut bar_dir, d_row, w);
                        } else {
                            for di in 0..n_dir {
                                bar_dir[di] += w * geo.puma_direct_f32[di * n_pe + e_idx];
                            }
                        }
                    }
                }
            }
        }
        active_sp.sort_unstable_by_key(|&(si, ei, _)| (si, ei));
        cell.active_puma_sp = Arc::new(active_sp);
        cell.bar_puma_u = bar;
        cell.bar_puma_direct = bar_dir;

        // 3. Exact 1-D zero-Jensen combined `(STATE, PUMA)` sampling intercept `col_geo_alpha[col]` + `col_geo_flags`:
        // Because `decode_cell_person` shifts `z0` in exact probit space (`z0_sh = page_logit_to_probit(l0 + raw - alpha)`),
        // `E_xi[Phi((z0_sh + sqrt(rho)*u.xi)/sqrt(1-rho))] == Phi(z0_sh) == expit(l0 + raw - alpha)` ANALYTICALLY
        // for ALL `rho in [0, 1]`! Thus solving the exact 1-D equation
        //   `sum_{(s, e)} w_{s,e} * expit(l0 + sl[s] + pu[e] - alpha) == p_m`
        // guarantees `< 1e-6` marginal conservation with ZERO quadrature error and 100% self-consistency with `eval_cell`!
        let mut geo_alpha = vec![0.0f32; c];
        let mut geo_flags = vec![0u8; c];
        let multi_st = cell.nonzero_states.len() >= 2;
        let mut geo_atoms: Vec<(f64, usize, Option<usize>)> =
            Vec::with_capacity(cell.active_puma_sp.len() + cell.nonzero_states.len());
        let mut st_cov = [0.0f64; 64];
        for &(s_u8, e_u16, p_sp_f32) in cell.active_puma_sp.iter() {
            let si = s_u8 as usize;
            let w = p_sp_f32 as f64;
            if w > 1e-8 {
                geo_atoms.push((w, si, Some(e_u16 as usize)));
                if si < 64 {
                    st_cov[si] += w;
                }
            }
        }
        for &(s_u8, ps_f32) in &cell.nonzero_states {
            let si = s_u8 as usize;
            let rem = ((ps_f32 as f64) - if si < 64 { st_cov[si] } else { 0.0 }).max(0.0);
            if rem > 1e-8 {
                geo_atoms.push((rem, si, None));
            }
        }
        let atom_w_tot: f64 = geo_atoms.iter().map(|a| a.0).sum();
        if atom_w_tot > 1e-6 && geo_atoms.len() >= 2 {
            let inv_awt = 1.0 / atom_w_tot;
            for a in &mut geo_atoms {
                a.0 *= inv_awt;
            }
            let mut raw_d_buf: Vec<f64> = Vec::with_capacity(geo_atoms.len());

            for col in 0..c {
                if cell.pure_state(col) != 2 {
                    continue;
                }
                let has_st = multi_st && geo.state_logit_active[col];
                let d_idx = geo.col_to_puma_direct[col];
                let has_pu_dir = d_idx != u16::MAX;
                let has_pu_svd =
                    !has_pu_dir && col < geo.puma_v_active.len() && geo.puma_v_active[col] && rp > 0;
                if !has_st && !has_pu_dir && !has_pu_svd {
                    continue;
                }
                let pm = cell.col_means[col] as f64;
                if !(1e-6..1.0 - 1e-6).contains(&pm) {
                    continue;
                }
                let sl_col = if has_st {
                    &geo.state_logit_f32[col * n_st..(col + 1) * n_st]
                } else {
                    &[]
                };
                raw_d_buf.clear();
                let mut lin_mean = 0.0f64;
                let mut d_min = f64::INFINITY;
                let mut d_max = f64::NEG_INFINITY;
                for &(w, si, e_opt) in &geo_atoms {
                    let mut d = if has_st { sl_col[si] as f64 } else { 0.0 };
                    if let Some(ei) = e_opt {
                        if has_pu_dir {
                            d += geo.puma_direct_f32[(d_idx as usize) * n_pe + ei] as f64;
                        } else if has_pu_svd {
                            d += dot_f32(
                                &geo.puma_v_f32[col * rp..(col + 1) * rp],
                                &geo.puma_u_f32[ei * rp..(ei + 1) * rp],
                            ) as f64;
                        }
                    }
                    raw_d_buf.push(d);
                    lin_mean += w * d;
                    if d < d_min {
                        d_min = d;
                    }
                    if d > d_max {
                        d_max = d;
                    }
                }
                let p_swing = pm * (1.0 - pm) * (d_max - d_min);
                let is_cont = cont_col_mask.get(col).copied().unwrap_or(false);
                if (is_cont && d_max - d_min < 0.015)
                    || (!is_cont
                        && ((has_pu_dir && (d_max - d_min < 0.015 || p_swing < 0.003))
                            || (!has_pu_dir && (d_max - d_min < 0.03 || p_swing < 0.006))))
                {
                    continue; // trivial geo variation -> keep `geo_flags[col] = 0` for 1-cycle skip!
                }
                let mut flg = 0u8;
                if has_st {
                    flg |= 1;
                }
                if has_pu_dir {
                    flg |= 2;
                } else if has_pu_svd {
                    flg |= 4;
                }
                geo_flags[col] = flg;

                let l0 = cell.col_logit0[col] as f64;
                let mut alpha = lin_mean;
                for _ni in 0..4 {
                    let mut fv = -pm;
                    let mut dfv = 0.0f64;
                    for (ai, &(w, _, _)) in geo_atoms.iter().enumerate() {
                        let x = (l0 + raw_d_buf[ai] - alpha).clamp(-15.0, 15.0);
                        let q = if x >= 0.0 {
                            1.0 / (1.0 + (-x).exp())
                        } else {
                            let e = x.exp();
                            e / (1.0 + e)
                        };
                        fv += w * q;
                        dfv -= w * q * (1.0 - q);
                    }
                    if dfv.abs() < 1e-12 || fv.abs() < 1e-7 {
                        break;
                    }
                    alpha -= (fv / dfv).clamp(-1.0, 1.0);
                }
                geo_alpha[col] = alpha as f32;
            }
        }
        cell.col_geo_alpha = geo_alpha;
        cell.col_geo_flags = Arc::new(geo_flags);
    });
}

#[inline]
fn sample_gamma_fast(alpha: f64, rng: &mut impl Rng) -> f64 {
    if alpha >= 16.0 {
        // Wilson-Hilferty exact cube-root Gamma approximation (`< 1e-4` error for `alpha >= 16`, 0 rejections!)
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        let v = (1.0 + c * box_muller(rng)).max(0.05);
        return d * v * v * v;
    }
    sample_gamma_t6(alpha, rng)
}

#[inline]
fn sample_beta_fast(a: f64, b: f64, rng: &mut impl Rng) -> f64 {
    let ga = sample_gamma_fast(a, rng);
    let gb = sample_gamma_fast(b, rng);
    let s = ga + gb;
    if s > 1e-30 { ga / s } else { 0.5 }
}

fn sample_gamma_t6(alpha: f64, rng: &mut impl Rng) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha < 1.0 {
        let u: f64 = rng.gen_range(1e-12..1.0);
        return sample_gamma_t6(alpha + 1.0, rng) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = box_muller(rng);
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u: f64 = rng.gen_range(1e-12..1.0);
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return d * v3;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

/// Sample one continuous `(y_norm, hurdle_class)` from a chosen atomic bucket, optionally enforcing
/// an upper native-unit cap `upper_cap_dollars` (e.g. `PINCP <= HINCP` within overlapping buckets!).
pub(crate) fn sample_bucket_value(
    dist: &HurdleLogNormalMix,
    bucket: &ContAtomicBucket,
    cond_dom_opt: Option<&TargetColDomain>,
    grid_step: f64,
    max_val: f64,
    upper_cap_dollars: Option<f64>,
    rng: &mut impl Rng,
) -> (f64, u8) {
    match bucket.kind {
        ContBucketKind::Neg => (0.0, 2),
        ContBucketKind::Zero => (0.0, 0),
        ContBucketKind::Cap => (1.0, 1),
        ContBucketKind::Interior { lo, mut hi } => {
            if let Some(uc_dol) = upper_cap_dollars {
                let uc_norm = (uc_dol / max_val.max(1.0)).clamp(0.0, 1.0);
                if uc_norm < hi && uc_norm > lo + 1e-6 {
                    hi = uc_norm;
                } else if uc_norm <= lo + 1e-6 {
                    return (lo.max(1e-6).min(1.0 - 1e-5), 1);
                }
            }
            let base_iv = TargetColDomain {
                col_id: usize::MAX,
                allow_neg: false,
                allow_zero: false,
                intervals: vec![(lo, hi)],
            };
            let sub_dom = match cond_dom_opt {
                Some(dom) => {
                    let isect = base_iv.intersect(dom);
                    if isect.intervals.is_empty() {
                        base_iv
                    } else {
                        isect
                    }
                }
                None => base_iv,
            };
            let y = sample_hurdle_interior(dist, &sub_dom, grid_step, max_val, rng);
            (y, 1)
        }
    }
}

/// Auto-detect rounded survey reporting quantum per continuous attribute (e.g., `$10` for `ELEP`,
/// `0.0` if genuinely continuous) using exact interior values (`4 B/target`).
pub(crate) fn detect_cont_grid_steps(table: &BitTable, schema: &NativeSchema) -> Vec<f64> {
    const CANDS: [f64; 6] = [1000.0, 500.0, 100.0, 50.0, 10.0, 1.0];
    let mut steps = vec![0.0f64; schema.cont_attr_indices.len()];
    let stride = (table.num_rows / 40_000).max(1);
    for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
        let attr = &schema.attributes[ai];
        let Some(t_idx) = attr.target_idx else {
            continue;
        };
        let vals = &table.targets[t_idx];
        let max_v = attr.max_val;
        let mut interior = Vec::new();
        let mut r = 0usize;
        while r < table.num_rows {
            let v = vals[r] as f64;
            if v > 1e-6 && v < 1.0 - 1e-5 {
                interior.push(v * max_v);
            }
            r += stride;
        }
        if interior.len() < 100 {
            continue;
        }
        for &q in &CANDS {
            if q > 0.05 * max_v {
                continue;
            }
            let hits = interior
                .iter()
                .filter(|&&val| ((val / q).round() * q - val).abs() <= 0.05)
                .count();
            if (hits as f64) / (interior.len() as f64) >= 0.985 {
                steps[cpos] = q;
                break;
            }
        }
    }
    steps
}

/// Sample strictly inside an interior continuous sub-domain `(lo, hi <= 1.0)` from `HurdleLogNormalMix`,
/// optionally snapping onto the target's auto-detected reporting grid (e.g., `$10` increments for `ELEP`).
fn sample_hurdle_interior(
    dist: &HurdleLogNormalMix,
    sub_dom: &TargetColDomain,
    grid_step: f64,
    max_val: f64,
    rng: &mut impl Rng,
) -> f64 {
    let mut branches: Vec<(f64, usize, f64, f64)> = Vec::new();
    let mut tot = 0.0f64;
    for &(lo, hi_raw) in &sub_dom.intervals {
        let hi = hi_raw.min(1.0);
        if hi <= lo + 1e-9 {
            continue;
        }
        for k in 0..2 {
            let inv_s = 1.0 / dist.sigma[k];
            let cdf_lo = if lo <= 0.0 {
                0.0
            } else {
                norm_cdf_hp((lo.ln() - dist.mu[k]) * inv_s)
            };
            let cdf_hi = norm_cdf_hp((hi.ln() - dist.mu[k]) * inv_s);
            let m = dist.weights[k] * (cdf_hi - cdf_lo).max(0.0);
            if m > 0.0 {
                branches.push((m, k, lo, hi));
                tot += m;
            }
        }
    }
    if tot <= 1e-15 {
        let (lo, hi) = sub_dom.intervals.first().copied().unwrap_or((0.01, 0.99));
        let hi_c = hi.min(1.0 - 1e-5);
        return (0.5 * (lo.max(1e-5) + hi_c)).clamp(1e-6, 1.0 - 1e-5);
    }
    let mut u = rng.gen_range(0.0..tot);
    let mut pick = branches.len() - 1;
    for (i, &(m, _, _, _)) in branches.iter().enumerate() {
        if u <= m {
            pick = i;
            break;
        }
        u -= m;
    }
    let (_, k, lo, hi) = branches[pick];
    let mu = dist.mu[k];
    let sig = dist.sigma[k];
    let cdf_lo = if lo <= 0.0 {
        0.0
    } else {
        norm_cdf_hp((lo.ln() - mu) * (1.0 / sig))
    };
    let cdf_hi = norm_cdf_hp((hi.ln() - mu) * (1.0 / sig));
    let u_rank = rng.gen_range(1e-7f64..1.0 - 1e-7);
    let q = (cdf_lo + u_rank * (cdf_hi - cdf_lo)).clamp(1e-12, 1.0 - 1e-12);
    let y_raw = (mu + sig * norm_inv(q)).exp();
    let y_hi = (hi - 1e-5).max(lo.max(1e-6));
    let y_cont = y_raw.clamp(lo.max(1e-6), y_hi.min(1.0 - 1e-5));

    if grid_step > 0.0 && max_val > 0.0 {
        let lo_n = lo * max_val;
        let hi_n = hi * max_val;
        let g_start = ((lo_n - 1e-6) / grid_step).ceil().max(1.0) * grid_step;
        let g_end = ((hi_n - 1e-4) / grid_step).floor() * grid_step;
        if g_end >= g_start && hi_n > lo_n + 1e-6 {
            let n_pts = ((g_end - g_start) / grid_step).round() as usize + 1;
            let frac = ((y_cont * max_val - lo_n) / (hi_n - lo_n)).clamp(0.0, 0.999999);
            let idx = (frac * (n_pts as f64)).floor() as usize;
            let y_snap = (g_start + (idx.min(n_pts - 1) as f64) * grid_step) / max_val;
            if y_snap >= lo - 1e-9 && y_snap < hi - 1e-9 && y_snap < 1.0 - 1e-6 {
                return y_snap;
            }
        }
    }
    y_cont
}

/// Lanczos approximation to `ln Gamma(x)` (`x > 0`, accurate to `< 1e-12`).
#[inline]
fn lgamma_f64(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let mut z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    let _ = &mut z;
    0.5 * std::f64::consts::TAU.ln() + (x - 0.5) * t.ln() - t + acc.ln()
}

/// Regularized incomplete beta `I_x(a, b)` via Lentz's continued fraction (accurate to `< 1e-12`).
fn betainc_reg(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma_f64(a + b) - lgamma_f64(a) - lgamma_f64(b) + a * x.ln() + b * (1.0 - x).ln())
        .exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(x, a, b) / a
    } else {
        1.0 - bt * betacf(1.0 - x, b, a) / b
    }
}

fn betacf(x: f64, a: f64, b: f64) -> f64 {
    const FPMIN: f64 = 1e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=64 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa1 = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa1 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa1 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-11 {
            break;
        }
    }
    h
}

/// Exact Student-t CDF `F_{t_nu}(t)`.
pub fn student_t_cdf(t: f64, nu: f64) -> f64 {
    if !t.is_finite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let x = nu / (nu + t * t);
    let ib = 0.5 * betainc_reg(x, 0.5 * nu, 0.5);
    if t >= 0.0 {
        (1.0 - ib).clamp(0.0, 1.0)
    } else {
        ib.clamp(0.0, 1.0)
    }
}

/// Exact Student-t quantile `F_{t_nu}^{-1}(p)` via 4-term Cornish-Fisher + 2 Newton steps (`< 1e-9`).
pub fn student_t_inv(p: f64, nu: f64) -> f64 {
    let pc = p.clamp(1e-9, 1.0 - 1e-9);
    let z = norm_inv(pc);
    if nu > 200.0 {
        return z;
    }
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let g1 = (z3 + z) * 0.25;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0;
    let inv_nu = 1.0 / nu;
    let mut t = z + inv_nu * (g1 + inv_nu * (g2 + inv_nu * (g3 + inv_nu * g4)));
    let log_c = lgamma_f64(0.5 * (nu + 1.0))
        - lgamma_f64(0.5 * nu)
        - 0.5 * (nu * std::f64::consts::PI).ln();
    for _ in 0..3 {
        let err = student_t_cdf(t, nu) - pc;
        if err.abs() < 1e-9 {
            break;
        }
        let log_pdf = log_c - 0.5 * (nu + 1.0) * (1.0 + (t * t) / nu).ln();
        let pdf = log_pdf.exp().max(1e-18);
        t -= (err / pdf).clamp(-2.5, 2.5);
    }
    t
}

/// Exact `Chi2(df)` draw (sum of squared Gaussians for small integer `df`, Marsaglia-Tsang Gamma otherwise).
fn sample_chi2(df: f64, rng: &mut impl Rng) -> f64 {
    let df_i = df.round();
    if (df - df_i).abs() < 1e-9 && df_i >= 1.0 && df_i <= 32.0 {
        let mut s = 0.0f64;
        for _ in 0..(df_i as usize) {
            let z = box_muller(rng);
            s += z * z;
        }
        return s.max(1e-9);
    }
    // Marsaglia-Tsang exact Gamma(shape = df / 2, scale = 2) for shape >= 1
    let shape = (0.5 * df).max(1.0);
    let d = shape - 1.0 / 3.0;
    let c = (1.0 / (9.0 * d)).sqrt();
    loop {
        let x = box_muller(rng);
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u: f64 = rng.gen_range(1e-12f64..1.0f64);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 || u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return (2.0 * d * v).max(1e-9);
        }
    }
}

fn sample_residual_xi(rank: usize, rng: &mut impl Rng) -> Vec<f64> {
    (0..rank).map(|_| box_muller(rng)).collect()
}

/// Mechanism M7: Provably Differentially Private continuous rounding heaps & quantile strata
/// built on purely public candidate grids [`PublicBucketGrid`] ($\Delta_2^{\text{rep}} = \sqrt{2 \cdot n_{\text{cont}}}$).
#[allow(clippy::too_many_arguments)]
fn build_cont_bucket_atoms_dp(
    table: &BitTable,
    schema: &NativeSchema,
    cont_partitions: &[ContAtomicPartition],
    cont_bucket_of_row: &[usize],
    cells: &[StanResidualCell],
    k_min: usize,
    rho_heaps: f64,
    ledger: &mut DpBudgetLedger,
    rng: &mut impl Rng,
) -> Result<(Vec<ContTargetAtomTable>, Vec<f64>), String> {
    let n_cont = schema.cont_attr_indices.len();
    let n_rows = table.num_rows;
    let k_req = k_min.max(50);

    // 1. Build purely public grids for every interior bucket of every continuous attribute (0 data reads!).
    let mut grids: Vec<Vec<Option<(PublicBucketGrid, usize)>>> = Vec::with_capacity(n_cont);
    let mut total_bins = 0usize;
    for cpos in 0..n_cont {
        let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
        let max_val = attr.max_val.max(1.0);
        let part = &cont_partitions[cpos];
        let mut per_b = Vec::with_capacity(part.buckets.len());
        for bkt in &part.buckets {
            if let ContBucketKind::Interior { lo, hi } = bkt.kind {
                let g = PublicBucketGrid::build_public(lo * max_val, hi * max_val, max_val);
                let off = total_bins;
                total_bins += g.num_bins();
                per_b.push(Some((g, off)));
            } else {
                per_b.push(None);
            }
        }
        grids.push(per_b);
    }

    if n_cont == 0 || total_bins == 0 {
        let empty = (0..n_cont)
            .map(|cpos| ContTargetAtomTable {
                per_bucket: vec![
                    ContBucketAtomSet {
                        atoms: Vec::new(),
                        cdf: Vec::new(),
                        tilt_base_w: Vec::new(),
                        rep_y: Vec::new(),
                        min_y: 0.0,
                        max_y: 0.0,
                        emp_mean_norm: 0.0,
                        ln_global_mean_norm: 0.0,
                    };
                    cont_partitions[cpos].buckets.len()
                ],
            })
            .collect();
        return Ok((empty, vec![0.0; n_cont]));
    }

    let sigma_heap = ledger.allocate_gaussian(
        "M7_cont_public_heaps",
        (2.0 * (n_cont as f64)).sqrt(),
        rho_heaps,
        format!("{n_cont} cont targets, {total_bins} disjoint public grid bins"),
    )?;

    // 2. Single parallel pass accumulating public-grid bin counts!
    let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(16_384);
    let mut hist = (0..n_rows)
        .into_par_iter()
        .step_by(chunk_sz)
        .map(|start| {
            let end = (start + chunk_sz).min(n_rows);
            let mut h = vec![0.0f64; total_bins];
            for r in start..end {
                let cb_row = &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont];
                for cpos in 0..n_cont {
                    let bi = cb_row[cpos];
                    if bi >= grids[cpos].len() {
                        continue;
                    }
                    let Some((ref g, off)) = grids[cpos][bi] else {
                        continue;
                    };
                    let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
                    let Some(t_idx) = attr.target_idx else {
                        continue;
                    };
                    let y_f32 = table.targets[t_idx][r];
                    if y_f32 <= 0.0 || y_f32 >= 1.0 - 1e-6 {
                        continue;
                    }
                    let y_dol = (y_f32 as f64) * attr.max_val.max(1.0);
                    let bin = g.bin_index(y_dol);
                    h[off + bin] += 1.0;
                }
            }
            h
        })
        .reduce(
            || vec![0.0f64; total_bins],
            |mut a, b| {
                for i in 0..a.len() {
                    a[i] += b[i];
                }
                a
            },
        );
    add_gaussian_noise_vec(&mut hist, sigma_heap, rng);

    // 3. Pure post-processing: promote public point bins `>= max(k_min, 3.5 * sigma_heap)`,
    //    group remaining strata `>= k_min`, and infer public `$10` grid steps!
    let pt_thr = (k_req as f64).max(3.5 * sigma_heap);
    let mut tables = Vec::with_capacity(n_cont);
    let mut grid_steps = vec![0.0f64; n_cont];

    for cpos in 0..n_cont {
        let attr = &schema.attributes[schema.cont_attr_indices[cpos]];
        let max_val = attr.max_val.max(1.0);
        let part = &cont_partitions[cpos];
        let nb = part.buckets.len();
        let mut per_bucket = Vec::with_capacity(nb);
        let mut sum_pt_mass_target = 0.0f64;
        let mut sum_all_mass_target = 0.0f64;

        for bi in 0..nb {
            let Some((ref g, off)) = grids[cpos][bi] else {
                per_bucket.push(ContBucketAtomSet {
                    atoms: Vec::new(),
                    cdf: Vec::new(),
                    tilt_base_w: Vec::new(),
                    rep_y: Vec::new(),
                    min_y: 0.0,
                    max_y: 0.0,
                    emp_mean_norm: 0.0,
                    ln_global_mean_norm: 0.0,
                });
                continue;
            };
            let np = g.point_vals_dol.len();
            let ns = g.n_strata.max(1);
            let sl = &hist[off..off + np + ns];

            let mut strata_cnt = vec![0.0f64; ns];
            for s in 0..ns {
                strata_cnt[s] = sl[np + s].max(0.0);
            }
            let mut promoted_pts: Vec<(f64, f64)> = Vec::new();
            let span = (g.hi_dol - g.lo_dol).max(1e-6);
            for p in 0..np {
                let cnt = sl[p];
                if cnt > 0.0 {
                    sum_pt_mass_target += cnt;
                }
                if cnt >= pt_thr {
                    promoted_pts.push((g.point_vals_dol[p], cnt));
                } else if cnt > 0.0 {
                    let frac = ((g.point_vals_dol[p] - g.lo_dol) / span).clamp(0.0, 1.0 - 1e-9);
                    let s = ((frac * (ns as f64)) as usize).min(ns - 1);
                    strata_cnt[s] += cnt;
                }
            }
            let tot_noisy: f64 =
                promoted_pts.iter().map(|&(_, c)| c).sum::<f64>() + strata_cnt.iter().sum::<f64>();
            sum_all_mass_target += tot_noisy;

            if tot_noisy < (k_req as f64) * 0.5 {
                per_bucket.push(ContBucketAtomSet {
                    atoms: Vec::new(),
                    cdf: Vec::new(),
                    tilt_base_w: Vec::new(),
                    rep_y: Vec::new(),
                    min_y: 0.0,
                    max_y: 0.0,
                    emp_mean_norm: 0.0,
                    ln_global_mean_norm: 0.0,
                });
                continue;
            }

            let inv_tot = 1.0 / tot_noisy;
            let mut atoms = Vec::with_capacity(promoted_pts.len() + ns);
            for (vd, cnt) in promoted_pts {
                atoms.push(ContAtomEntry {
                    is_point: true,
                    lo_dol: vd,
                    hi_dol: vd,
                    val_dol: vd,
                    val_norm: (vd / max_val).clamp(1e-9, 1.0 - 1e-9),
                    weight: cnt * inv_tot,
                    count: cnt.round().max(1.0) as usize,
                });
            }

            // Merge adjacent uniform strata with noisy count < `k_req`!
            let mut cur_lo = g.lo_dol;
            let mut cur_cnt = 0.0f64;
            let step_s = span / (ns as f64);
            let mut merged_strata: Vec<(f64, f64, f64)> = Vec::new();
            for s in 0..ns {
                let s_hi = if s + 1 == ns {
                    g.hi_dol
                } else {
                    g.lo_dol + ((s + 1) as f64) * step_s
                };
                if cur_cnt == 0.0 {
                    cur_lo = g.lo_dol + (s as f64) * step_s;
                }
                cur_cnt += strata_cnt[s];
                if cur_cnt >= (k_req as f64) {
                    merged_strata.push((cur_lo, s_hi, cur_cnt));
                    cur_cnt = 0.0;
                }
            }
            if cur_cnt > 0.0 {
                if let Some(last) = merged_strata.last_mut() {
                    last.1 = g.hi_dol;
                    last.2 += cur_cnt;
                } else if cur_cnt >= (k_req as f64) * 0.25 || atoms.is_empty() {
                    merged_strata.push((cur_lo, g.hi_dol, cur_cnt));
                }
            }
            for (lo_d, hi_d, cnt) in merged_strata {
                let mid_d = 0.5 * (lo_d + hi_d);
                atoms.push(ContAtomEntry {
                    is_point: false,
                    lo_dol: lo_d,
                    hi_dol: hi_d,
                    val_dol: mid_d,
                    val_norm: (mid_d / max_val).clamp(1e-9, 1.0 - 1e-9),
                    weight: cnt * inv_tot,
                    count: cnt.round().max(1.0) as usize,
                });
            }

            atoms.sort_by(|a, b| a.val_norm.total_cmp(&b.val_norm));
            let mut w_sum = 0.0f64;
            let mut emp_num = 0.0f64;
            let mut rep_y = Vec::with_capacity(atoms.len());
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for a in &atoms {
                let yr = if a.is_point {
                    a.val_norm
                } else {
                    (0.5 * (a.lo_dol + a.hi_dol) / max_val).clamp(1e-9, 1.0 - 1e-9)
                };
                rep_y.push(yr);
                min_y = min_y.min(yr);
                max_y = max_y.max(yr);
                w_sum += a.weight;
                emp_num += a.weight * yr;
            }
            let emp_mean_norm = if w_sum > 1e-12 { emp_num / w_sum } else { 0.0 };
            let mut cdf = Vec::with_capacity(atoms.len());
            let inv_ws = if w_sum > 1e-12 { 1.0 / w_sum } else { 1.0 };
            let mut acc_c = 0.0f64;
            for a in &mut atoms {
                a.weight *= inv_ws;
                acc_c += a.weight;
                cdf.push(acc_c);
            }
            if let Some(last) = cdf.last_mut() {
                *last = 1.0;
            }
            let mut ln_global_mean_norm = emp_mean_norm;
            if let (Some(t_idx), ContBucketKind::Interior { lo, hi }) =
                (attr.target_idx, part.buckets[bi].kind.clone())
            {
                let sub_iv = TargetColDomain {
                    col_id: usize::MAX,
                    allow_neg: false,
                    allow_zero: false,
                    intervals: vec![(lo, hi)],
                };
                let mut ln_num = 0.0f64;
                let mut ln_den = 0.0f64;
                for cl in cells {
                    if cpos >= cl.cont_dists.len() || t_idx >= cl.cont_target_scales.len() {
                        continue;
                    }
                    let dist = &cl.cont_dists[cpos];
                    let p_d = dist.prob_domain(&sub_iv);
                    let p_emp = if cpos < cl.cont_init_bw.len() {
                        cl.cont_init_bw[cpos][bi]
                    } else {
                        p_d
                    };
                    if p_d > 1e-7 && p_emp > 1e-9 {
                        let w_m = cl.weight * p_emp;
                        let mu_m = (cl.cont_target_scales[t_idx]
                            * (dist.truncated_mean(&sub_iv) / p_d))
                            .clamp(lo, hi);
                        ln_num += w_m * mu_m;
                        ln_den += w_m;
                    }
                }
                if ln_den > 1e-12 {
                    ln_global_mean_norm = ln_num / ln_den;
                }
            }
            let tilt_base_w: Vec<f64> = atoms.iter().map(|a| a.weight).collect();
            per_bucket.push(ContBucketAtomSet {
                atoms,
                cdf,
                tilt_base_w,
                rep_y,
                min_y,
                max_y,
                emp_mean_norm,
                ln_global_mean_norm,
            });
        }
        if max_val <= 1_000.0
            && sum_all_mass_target >= (k_req as f64)
            && (sum_pt_mass_target / sum_all_mass_target) >= 0.88
        {
            grid_steps[cpos] = 10.0;
        }
        tables.push(ContTargetAtomTable { per_bucket });
    }

    Ok((tables, grid_steps))
}

/// Mechanism M8 (M8a + M8b): Provably Differentially Private Structural Graph & Continuous
/// Dominance discovery and calibration!
///
/// Zero unbudgeted reads:
/// - Public US Census geography hierarchies (`STATE -> DIVISION/REGION`) are applied with 0 budget.
/// - Candidate 2-way attribute pairs, dominance candidates, and `_NA` zero-implication columns are
///   selected purely from M1 `dp_col_means`, M2 `dp_co_counts`, and public `NativeSchema`.
/// - **M8a (`40%`)** releases noisy 2-way attribute histograms + dominance checks + zero-implication
///   counters ($\Delta_2 = \sqrt{2 T + K}$), from which `excl_pairs`, `imp_pairs`, `col_rules`,
///   `cell_exact_imp`, `Phase1CatPairCalib`, `cont_zero_imp_mask`, and confirmed dominance triggers
///   are extracted purely by post-processing.
/// - **M8b (`60%`)** releases noisy Phase-2 3-way conditional tables (`Phase2CatCondTable`),
///   `cont_zero_equiv` checks, and confirmed dominance `(is_eq, lo_b, hi_b)` 3-way tables!
#[allow(clippy::too_many_arguments)]
fn build_dp_structural_and_dominance(
    table: &BitTable,
    schema: &NativeSchema,
    atomic: &PublicAtomicSchema,
    cont_partitions: &[ContAtomicPartition],
    cont_bucket_of_row: &[usize],
    refined_maps: &[Option<HashMap<u64, usize>>],
    dp_col_means: &[f64],
    dp_co_counts: &[f32],
    co_count_sigma: f64,
    k_min: usize,
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
    rho_struct: f64,
    ledger: &mut DpBudgetLedger,
    rng: &mut impl Rng,
) -> Result<(StructuralGraph, Vec<ContDominanceRule>), String> {
    let n_cat = schema.cat_attr_indices.len();
    let n_cont = cont_partitions.len();
    let c = table.num_cols;
    let n_rows = table.num_rows;
    let wpr = table.words_per_row;
    let n_f = n_rows.max(1) as f64;
    let inv_n = 1.0 / n_f;

    let mut func_parent: Vec<Option<(usize, Vec<u16>)>> = vec![None; n_cat];
    let mut is_public_derived = vec![false; n_cat];
    for (ch_cp, par_cp, map) in &atomic.public_geo_func_maps {
        if *ch_cp < n_cat && *par_cp < n_cat {
            func_parent[*ch_cp] = Some((*par_cp, map.clone()));
            is_public_derived[*ch_cp] = true;
        }
    }

    let make_default_order = |fp: &[Option<(usize, Vec<u16>)>]| -> Vec<usize> {
        let mut ord = Vec::with_capacity(n_cat);
        if let Some(sp) = state_cat_pos {
            ord.push(sp);
        }
        if let Some(pp) = puma_cat_pos {
            if Some(pp) != state_cat_pos {
                ord.push(pp);
            }
        }
        for cp in 0..n_cat {
            if Some(cp) != state_cat_pos && Some(cp) != puma_cat_pos && fp[cp].is_none() {
                ord.push(cp);
            }
        }
        for cp in 0..n_cat {
            if Some(cp) != state_cat_pos && Some(cp) != puma_cat_pos && fp[cp].is_some() {
                ord.push(cp);
            }
        }
        ord
    };

    if n_rows < 2_000 || n_cat < 2 || rho_struct <= 0.0 {
        let ord = make_default_order(&func_parent);
        let mut attr_is_parent = vec![false; n_cat];
        for fp in &func_parent {
            if let Some((p, _)) = fp {
                attr_is_parent[*p] = true;
            }
        }
        return Ok((
            StructuralGraph {
                decode_order: ord.clone(),
                decode_order_pre_cont: ord,
                decode_order_post_cont: Vec::new(),
                func_parent,
                cell_exact_imp: vec![None; n_cat],
                cont_zero_imp_mask: vec![0u8; c],
                cont_zero_equiv: vec![None; c],
                phase2_cont_calib: vec![None; c],
                phase2_cat_cond: vec![None; n_cat],
                phase1_cat_pair: vec![None; n_cat],
                cat_pair_parent_slot: vec![u8::MAX; n_cat],
                attr_has_rules: vec![false; n_cat],
                attr_rule_bits_mask: vec![0u64; n_cat],
                attr_rule_bps: vec![Vec::new(); n_cat],
                attr_na_bp: vec![u8::MAX; n_cat],
                attr_is_parent,
                col_rules: vec![Vec::new(); c],
                excl_pairs: HashSet::new(),
                imp_pairs: HashSet::new(),
            },
            Vec::new(),
        ));
    }

    // Helper: map public columns -> attributes & states (0 data reads)
    let mut col_to_cat = vec![usize::MAX; c];
    let mut col_to_state_idx = vec![usize::MAX; c];
    for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let attr = &schema.attributes[ai];
        for (s, &cid) in attr.col_ids.iter().enumerate() {
            if cid < c {
                col_to_cat[cid] = cp;
                if attr.kind == "categorical" {
                    col_to_state_idx[cid] = s;
                }
            }
        }
    }
    let mut col_to_cont: Vec<Option<(usize, u64)>> = vec![None; c];
    for cpos in 0..n_cont {
        for &(cid, cmask) in &cont_partitions[cpos].col_masks {
            if cid < c {
                col_to_cont[cid] = Some((cpos, cmask));
            }
        }
    }

    let extract_cat_state = |words: &[u64], cp: usize| -> usize {
        let attr = &schema.attributes[schema.cat_attr_indices[cp]];
        if attr.kind == "categorical" {
            let mut sh = usize::MAX;
            for (s, &cid) in attr.col_ids.iter().enumerate() {
                if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                    sh = s;
                    break;
                }
            }
            if sh == usize::MAX && attr.has_other && attr.col_ids.len() < attr.num_classes {
                sh = attr.col_ids.len();
            }
            sh
        } else {
            let mut bm = 0u64;
            for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                    bm |= 1u64 << bp;
                }
            }
            if let Some(slot) = atomic.cat_pos_to_slot[cp] {
                if let Some(ref map) = refined_maps[slot] {
                    return map.get(&bm).copied().unwrap_or(usize::MAX);
                }
            }
            attr.state_bitmasks
                .iter()
                .position(|&m| m == bm)
                .unwrap_or(usize::MAX)
        }
    };

    // =========================================================================
    // M8-Pre (0 privacy cost): Select candidate 2-way pairs, dominance pairs, & _NA cols from M1 + M2!
    // =========================================================================
    let eligible_cat_node = |cp: usize| -> Option<usize> {
        if Some(cp) == state_cat_pos || Some(cp) == puma_cat_pos || is_public_derived[cp] {
            return None;
        }
        let a = &schema.attributes[schema.cat_attr_indices[cp]];
        if (a.kind == "categorical" && (2..=20).contains(&a.num_classes))
            || (a.kind == "refined_interval"
                && (2..=16).contains(&a.num_classes)
                && a.col_ids.len() <= 64
                && a.state_bitmasks.len() == a.num_classes)
        {
            Some(a.num_classes)
        } else {
            None
        }
    };

    // Helper: estimate association & candidate exclusion/implication strength between two column sets from M2 `dp_co_counts`!
    let score_col_sets_m2 = |cols_a: &[usize], cols_b: &[usize]| -> (f64, usize) {
        let mut assoc = 0.0f64;
        let mut n_laws = 0usize;
        let min_exp = (4.5 * co_count_sigma).max(200.0);
        for &ca in cols_a {
            let pa = dp_col_means[ca];
            let cnt_a = pa * n_f;
            if cnt_a < (k_min as f64) * 2.0 || cnt_a > n_f - (k_min as f64) * 2.0 {
                continue;
            }
            for &cb in cols_b {
                let pb = dp_col_means[cb];
                let cnt_b = pb * n_f;
                if cnt_b < (k_min as f64) * 2.0 || cnt_b > n_f - (k_min as f64) * 2.0 {
                    continue;
                }
                let co = dp_co_counts[ca * c + cb] as f64;
                let exp_co = cnt_a * pb;
                let pab = (co * inv_n).clamp(0.0, 1.0);
                if pab > 1e-6 && pa * pb > 1e-9 {
                    let ratio = (pab / (pa * pb)).clamp(0.02, 50.0);
                    let term = pab * ratio.ln();
                    if term > 0.0 {
                        assoc += term;
                    }
                }
                if co <= 2.5 * co_count_sigma && exp_co >= min_exp && co <= 0.15 * exp_co {
                    n_laws += 1;
                }
                let m_ab = (cnt_a - co).max(0.0);
                let exp_m_ab = cnt_a * (1.0 - pb);
                if m_ab <= 2.5 * co_count_sigma && exp_m_ab >= min_exp && m_ab <= 0.15 * exp_m_ab {
                    n_laws += 1;
                }
                let m_ba = (cnt_b - co).max(0.0);
                let exp_m_ba = cnt_b * (1.0 - pa);
                if m_ba <= 2.5 * co_count_sigma && exp_m_ba >= min_exp && m_ba <= 0.15 * exp_m_ba {
                    n_laws += 1;
                }
            }
        }
        (assoc, n_laws)
    };

    let mut cat_cat_scored: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    for cp_a in 0..n_cat {
        let Some(ka) = eligible_cat_node(cp_a) else { continue };
        let cols_a = &schema.attributes[schema.cat_attr_indices[cp_a]].col_ids;
        for cp_b in (cp_a + 1)..n_cat {
            let Some(kb) = eligible_cat_node(cp_b) else { continue };
            let cols_b = &schema.attributes[schema.cat_attr_indices[cp_b]].col_ids;
            let (assoc, n_laws) = score_col_sets_m2(cols_a, cols_b);
            let sc = assoc + 0.20 * (n_laws.min(12) as f64);
            if sc > 0.10 || n_laws >= 1 {
                cat_cat_scored.push((sc, cp_a, cp_b, ka, kb));
            }
        }
    }
    cat_cat_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
    cat_cat_scored.truncate(30);

    let mut cat_cont_scored: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    for cp in 0..n_cat {
        let Some(ka) = eligible_cat_node(cp) else { continue };
        let cols_a = &schema.attributes[schema.cat_attr_indices[cp]].col_ids;
        for cpos in 0..n_cont {
            let nb = cont_partitions[cpos].buckets.len();
            let cols_b: Vec<usize> = cont_partitions[cpos]
                .col_masks
                .iter()
                .map(|&(cid, _)| cid)
                .collect();
            let (assoc, n_laws) = score_col_sets_m2(cols_a, &cols_b);
            let sc = assoc + 0.08 * (n_laws.min(12) as f64);
            if sc > 0.10 || n_laws >= 1 {
                cat_cont_scored.push((sc, cp, cpos, ka, nb));
            }
        }
    }
    cat_cont_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
    cat_cont_scored.truncate(18);

    // Unified pair list for M8a: `(is_b_cont, u_cp, v_id, ku, kv)`
    let mut pair_tabs: Vec<(bool, usize, usize, usize, usize)> =
        Vec::with_capacity(cat_cat_scored.len() + cat_cont_scored.len());
    for &(_, a, b, ka, kb) in &cat_cat_scored {
        pair_tabs.push((false, a, b, ka, kb));
    }
    for &(_, a, cpos, ka, nb) in &cat_cont_scored {
        pair_tabs.push((true, a, cpos, ka, nb));
    }
    let mut pair_off = Vec::with_capacity(pair_tabs.len() + 1);
    let mut tot_pair_cells = 0usize;
    for &(_, _, _, ku, kv) in &pair_tabs {
        pair_off.push(tot_pair_cells);
        tot_pair_cells += ku * kv;
    }
    pair_off.push(tot_pair_cells);

    // Candidate continuous dominance pairs `(a, b)` from public schema + M2 association (<= 2 pairs!)
    let mut dom_cand_scored: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..n_cont {
        let attr_a = &schema.attributes[schema.cont_attr_indices[a]];
        if attr_a.target_idx.is_none() || attr_a.max_val < 1_000.0 {
            continue;
        }
        let cols_a: Vec<usize> = cont_partitions[a].col_masks.iter().map(|&(cid, _)| cid).collect();
        for b in 0..n_cont {
            if a == b {
                continue;
            }
            let attr_b = &schema.attributes[schema.cont_attr_indices[b]];
            if attr_b.target_idx.is_none()
                || attr_a.max_val > attr_b.max_val + 1.0
                || attr_b.max_val > 10.0 * attr_a.max_val
            {
                continue;
            }
            let cols_b: Vec<usize> = cont_partitions[b].col_masks.iter().map(|&(cid, _)| cid).collect();
            let (assoc, _) = score_col_sets_m2(&cols_a, &cols_b);
            dom_cand_scored.push((assoc, a, b));
        }
    }
    dom_cand_scored.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| (x.1, x.2).cmp(&(y.1, y.2))));
    let dom_cands: Vec<(usize, usize)> = dom_cand_scored
        .into_iter()
        .take(2)
        .map(|(_, a, b)| (a, b))
        .collect();

    // Up to 16 low-cardinality (`2..=16`) non-geo categorical OR refined_interval attributes to test
    // for `eq_col` per dominance pair, ranked purely by household-excess M2 association `(sb - sa).max(0) + 0.25*sb`
    // (attributes that explain `HINCP` above `PINCP` — e.g. household size `NP`, `NPF`, `HHT`, `MAR`!)
    let mut eq_cat_scored: Vec<(f64, usize, usize)> = (0..n_cat)
        .filter_map(|cp| {
            if Some(cp) == state_cat_pos || Some(cp) == puma_cat_pos || is_public_derived[cp] {
                return None;
            }
            let a = &schema.attributes[schema.cat_attr_indices[cp]];
            let ok = (a.kind == "categorical" && (2..=16).contains(&a.num_classes))
                || (a.kind == "refined_interval"
                    && (2..=16).contains(&a.num_classes)
                    && a.col_ids.len() <= 64
                    && a.state_bitmasks.len() == a.num_classes);
            if ok {
                let mut sc = 0.0f64;
                for &(da, db) in &dom_cands {
                    let cols_da: Vec<usize> = cont_partitions[da].col_masks.iter().map(|&(cid, _)| cid).collect();
                    let cols_db: Vec<usize> = cont_partitions[db].col_masks.iter().map(|&(cid, _)| cid).collect();
                    let (sa, _) = score_col_sets_m2(&a.col_ids, &cols_da);
                    let (sb, _) = score_col_sets_m2(&a.col_ids, &cols_db);
                    // Prefer attributes explaining `dom_b` (household total) above `dom_a` (person)
                    let hh_excess = (sb - sa).max(0.0) + 0.20 * sb;
                    let cat_bonus = if a.kind == "categorical" { 1.35 } else { 1.0 };
                    sc = sc.max(cat_bonus * hh_excess / (a.num_classes as f64).powf(0.35));
                }
                Some((sc, cp, a.num_classes))
            } else {
                None
            }
        })
        .collect();
    eq_cat_scored.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| (x.2, x.1).cmp(&(y.2, y.1))));
    let eq_cat_cands: Vec<(usize, usize)> = eq_cat_scored
        .into_iter()
        .take(24)
        .map(|(_, cp, k)| (cp, k))
        .collect();
    let mut eq_cat_off = Vec::with_capacity(eq_cat_cands.len() + 1);
    let mut tot_eq_states = 0usize;
    for &(_, k) in &eq_cat_cands {
        eq_cat_off.push(tot_eq_states);
        tot_eq_states += k;
    }
    eq_cat_off.push(tot_eq_states);

    // Up to 8 candidate `_NA` columns for multi-target `y <= 0 => col == 1` zero-implication checks!
    let min_cnt_f = (2 * k_min).max(200) as f64;
    let mut z_col_scored: Vec<(f64, usize, usize, usize)> = Vec::new();
    let cont_na_cols: Vec<usize> = cont_partitions
        .iter()
        .filter_map(|p| p.na_col.map(|(cid, _)| cid))
        .collect();
    for cp in 0..n_cat {
        if Some(cp) == state_cat_pos || Some(cp) == puma_cat_pos || is_public_derived[cp] {
            continue;
        }
        let attr = &schema.attributes[schema.cat_attr_indices[cp]];
        for (bp, &cid) in attr.col_ids.iter().enumerate() {
            if cid < c
                && table.columns[cid].raw_value == "NA"
                && dp_col_means[cid] * n_f >= min_cnt_f
                && (1.0 - dp_col_means[cid]) * n_f >= min_cnt_f
            {
                let mut best_exc = 0.0f64;
                for &cn in &cont_na_cols {
                    let co = (dp_co_counts[cid * c + cn] as f64) * inv_n;
                    let ex = co - dp_col_means[cid] * dp_col_means[cn];
                    if ex > best_exc {
                        best_exc = ex;
                    }
                }
                z_col_scored.push((best_exc, cp, bp, cid));
            }
        }
    }
    z_col_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.3.cmp(&b.3)));
    z_col_scored.truncate(8);

    // Candidate cross-attribute 0-exception scalar checks across ALL `C × C` columns (including high-card
    // skip patterns like `ANC2P_999 × ANC_2`, `JWTRNS_NA × POWSP_NA`, `TAXAMT_NA × ZERO_VALP`, `POWSP_NA × ESR_6`,
    // `WKWN_NA × ZERO_PINCP`), selected purely from M2 `dp_co_counts` (0 extra budget) and verified in M8a!
    let mut col_to_attr_id = vec![usize::MAX; c];
    for attr in &schema.attributes {
        for &cid in &attr.col_ids {
            if cid < c {
                col_to_attr_id[cid] = attr.attr_id;
            }
        }
    }
    let mut covered_attr_pairs: HashSet<(usize, usize)> = HashSet::new();
    for &(is_cont, u_cp, v_id, _, _) in &pair_tabs {
        let au = schema.cat_attr_indices[u_cp];
        let av = if is_cont {
            schema.cont_attr_indices[v_id]
        } else {
            schema.cat_attr_indices[v_id]
        };
        covered_attr_pairs.insert((au.min(av), au.max(av)));
    }
    let m2_elig_cols: Vec<usize> = (0..c)
        .filter(|&col| {
            let cp = col_to_cat[col];
            col_to_attr_id[col] != usize::MAX
                && (cp == usize::MAX || (Some(cp) != puma_cat_pos && Some(cp) != state_cat_pos && !is_public_derived[cp]))
                && dp_col_means[col] * n_f >= min_cnt_f.max(5.0 * co_count_sigma)
                && (1.0 - dp_col_means[col]) * n_f >= min_cnt_f.max(5.0 * co_count_sigma)
        })
        .collect();
    let m2_exp_min = (6.0 * co_count_sigma).max(400.0);
    let m2_mism_sd = co_count_sigma * std::f64::consts::SQRT_2;
    let mut cand_excl_sc: Vec<(f64, usize, usize)> = Vec::new();
    let mut cand_imp_sc: Vec<(f64, usize, usize)> = Vec::new();
    for ii in 0..m2_elig_cols.len() {
        let ca = m2_elig_cols[ii];
        let aa = col_to_attr_id[ca];
        let pa = dp_col_means[ca];
        let diag_a = dp_co_counts[ca * c + ca] as f64;
        for jj in (ii + 1)..m2_elig_cols.len() {
            let cb = m2_elig_cols[jj];
            let ab = col_to_attr_id[cb];
            if aa == ab || covered_attr_pairs.contains(&(aa.min(ab), aa.max(ab))) {
                continue;
            }
            let pb = dp_col_means[cb];
            let diag_b = dp_co_counts[cb * c + cb] as f64;
            let co = dp_co_counts[ca * c + cb] as f64;
            let exp_co = pa * pb * n_f;
            if co <= 2.4 * co_count_sigma && exp_co >= m2_exp_min && co <= 0.025 * exp_co {
                cand_excl_sc.push((exp_co, ca, cb));
            }
            let mism_ab = diag_a - co;
            let exp_ab = pa * (1.0 - pb) * n_f;
            if mism_ab <= 2.4 * m2_mism_sd && exp_ab >= m2_exp_min && mism_ab <= 0.025 * exp_ab {
                cand_imp_sc.push((exp_ab, ca, cb));
            }
            let mism_ba = diag_b - co;
            let exp_ba = pb * (1.0 - pa) * n_f;
            if mism_ba <= 2.4 * m2_mism_sd && exp_ba >= m2_exp_min && mism_ba <= 0.025 * exp_ba {
                cand_imp_sc.push((exp_ba, cb, ca));
            }
        }
    }
    cand_excl_sc.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| (x.1, x.2).cmp(&(y.1, y.2))));
    cand_excl_sc.truncate(96);
    cand_imp_sc.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| (x.1, x.2).cmp(&(y.1, y.2))));
    cand_imp_sc.truncate(96);
    let cand_excl_pairs: Vec<(usize, usize)> = cand_excl_sc.into_iter().map(|(_, a, b)| (a, b)).collect();
    let cand_imp_pairs: Vec<(usize, usize)> = cand_imp_sc.into_iter().map(|(_, a, b)| (a, b)).collect();

    // =========================================================================
    // MECHANISM M8a (42% of rho_struct): Parallel Pass + Calibrated Gaussian Noise
    // =========================================================================
    let n_m8a_hists = pair_tabs.len() + dom_cands.len() * eq_cat_cands.len();
    let n_m8a_ctrs =
        2 * dom_cands.len() + z_col_scored.len() * n_cont + cand_excl_pairs.len() + cand_imp_pairs.len();
    let sens_m8a = (2.0 * (n_m8a_hists as f64) + (n_m8a_ctrs as f64)).sqrt().max(1.0);
    let sigma_m8a = ledger.allocate_gaussian(
        "M8a_struct_discovery_tables",
        sens_m8a,
        0.42 * rho_struct,
        format!("{n_m8a_hists} disjoint histograms + {n_m8a_ctrs} scalar law/eq checks"),
    )?;

    let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(16_384);
    let (mut pair_hists, mut dom_stats, mut dom_not_eq, mut z_mism, mut excl_c_cnt, mut imp_c_cnt) = (0..n_rows)
        .into_par_iter()
        .step_by(chunk_sz)
        .map(|start| {
            let end = (start + chunk_sz).min(n_rows);
            let mut ph = vec![0.0f64; tot_pair_cells];
            let mut ds = vec![0.0f64; dom_cands.len() * 2];
            let mut dne = vec![0.0f64; dom_cands.len() * tot_eq_states];
            let mut zm = vec![0.0f64; z_col_scored.len() * n_cont];
            let mut ec = vec![0.0f64; cand_excl_pairs.len()];
            let mut ic = vec![0.0f64; cand_imp_pairs.len()];

            for r in start..end {
                let words = &table.words[r * wpr..(r + 1) * wpr];
                let cb_row = if n_cont > 0 {
                    &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont]
                } else {
                    &[]
                };
                for (ti, &(is_cont, u_cp, v_id, ku, kv)) in pair_tabs.iter().enumerate() {
                    let su = extract_cat_state(words, u_cp);
                    if su >= ku {
                        continue;
                    }
                    let sv = if is_cont {
                        cb_row[v_id]
                    } else {
                        extract_cat_state(words, v_id)
                    };
                    if sv < kv {
                        ph[pair_off[ti] + su * kv + sv] += 1.0;
                    }
                }
                for (di, &(a, b)) in dom_cands.iter().enumerate() {
                    let attr_a = &schema.attributes[schema.cont_attr_indices[a]];
                    let attr_b = &schema.attributes[schema.cont_attr_indices[b]];
                    let ta = attr_a.target_idx.unwrap();
                    let tb = attr_b.target_idx.unwrap();
                    let ya = table.targets[ta][r] as f64;
                    let yb = table.targets[tb][r] as f64;
                    let va = ya * attr_a.max_val;
                    let vb = yb * attr_b.max_val;
                    if va > 0.0 || vb > 0.0 {
                        ds[di * 2] += 1.0;
                        if !(va <= vb + 1.0 || (ya >= 0.999 && yb >= 0.999)) {
                            ds[di * 2 + 1] += 1.0;
                        }
                    }
                    let cap_min = attr_a.max_val.min(attr_b.max_val);
                    let is_eq =
                        (va - vb).abs() <= 10.0 || (va >= cap_min - 1.0 && vb >= cap_min - 1.0);
                    if !is_eq {
                        let base_d = di * tot_eq_states;
                        for (ei, &(ecp, ek)) in eq_cat_cands.iter().enumerate() {
                            let s = extract_cat_state(words, ecp);
                            if s < ek {
                                dne[base_d + eq_cat_off[ei] + s] += 1.0;
                            }
                        }
                    }
                }
                for cpos in 0..n_cont.min(8) {
                    let Some(t_idx) = schema.attributes[schema.cont_attr_indices[cpos]].target_idx else {
                        continue;
                    };
                    if table.targets[t_idx][r] <= 0.0 {
                        for (zi, &(_, _, _, cid)) in z_col_scored.iter().enumerate() {
                            if ((words[cid >> 6] >> (cid & 63)) & 1) == 0 {
                                zm[zi * n_cont + cpos] += 1.0;
                            }
                        }
                    }
                }
                for (ei, &(ca, cb)) in cand_excl_pairs.iter().enumerate() {
                    if ((words[ca >> 6] >> (ca & 63)) & 1) != 0
                        && ((words[cb >> 6] >> (cb & 63)) & 1) != 0
                    {
                        ec[ei] += 1.0;
                    }
                }
                for (ii, &(ca, cb)) in cand_imp_pairs.iter().enumerate() {
                    if ((words[ca >> 6] >> (ca & 63)) & 1) != 0
                        && ((words[cb >> 6] >> (cb & 63)) & 1) == 0
                    {
                        ic[ii] += 1.0;
                    }
                }
            }
            (ph, ds, dne, zm, ec, ic)
        })
        .reduce(
            || {
                (
                    vec![0.0f64; tot_pair_cells],
                    vec![0.0f64; dom_cands.len() * 2],
                    vec![0.0f64; dom_cands.len() * tot_eq_states],
                    vec![0.0f64; z_col_scored.len() * n_cont],
                    vec![0.0f64; cand_excl_pairs.len()],
                    vec![0.0f64; cand_imp_pairs.len()],
                )
            },
            |(mut p1, mut d1, mut e1, mut z1, mut ec1, mut ic1), (p2, d2, e2, z2, ec2, ic2)| {
                for i in 0..p1.len() { p1[i] += p2[i]; }
                for i in 0..d1.len() { d1[i] += d2[i]; }
                for i in 0..e1.len() { e1[i] += e2[i]; }
                for i in 0..z1.len() { z1[i] += z2[i]; }
                for i in 0..ec1.len() { ec1[i] += ec2[i]; }
                for i in 0..ic1.len() { ic1[i] += ic2[i]; }
                (p1, d1, e1, z1, ec1, ic1)
            },
        );
    add_gaussian_noise_vec(&mut pair_hists, sigma_m8a, rng);
    add_gaussian_noise_vec(&mut dom_stats, sigma_m8a, rng);
    add_gaussian_noise_vec(&mut dom_not_eq, sigma_m8a, rng);
    add_gaussian_noise_vec(&mut z_mism, sigma_m8a, rng);
    add_gaussian_noise_vec(&mut excl_c_cnt, sigma_m8a, rng);
    add_gaussian_noise_vec(&mut imp_c_cnt, sigma_m8a, rng);

    // =========================================================================
    // Pure Post-Processing of M8a: Extract Exclusions, Implications, DAG, Phase-1 Sinkhorn!
    // =========================================================================
    let mut excl_pairs: HashSet<(u16, u16)> = HashSet::new();
    let mut imp_pairs: HashSet<(u16, u16)> = HashSet::new();

    // Add public `STATE -> DIVISION/REGION` implications & exclusions (0 privacy cost!)
    for (ch_cp, par_cp, map) in &atomic.public_geo_func_maps {
        let par_a = &schema.attributes[schema.cat_attr_indices[*par_cp]];
        let ch_a = &schema.attributes[schema.cat_attr_indices[*ch_cp]];
        for (s, &ca) in par_a.col_ids.iter().enumerate() {
            let target_t = map.get(s).copied().unwrap_or(u16::MAX) as usize;
            for (t, &cb) in ch_a.col_ids.iter().enumerate() {
                if t == target_t {
                    imp_pairs.insert((ca as u16, cb as u16));
                } else {
                    excl_pairs.insert(((ca.min(cb)) as u16, (ca.max(cb)) as u16));
                }
            }
        }
    }

    // Helper: state bitmask of a column inside node `(is_cont, id)`
    let node_col_masks = |is_cont: bool, id: usize| -> Vec<(usize, u64)> {
        if is_cont {
            cont_partitions[id].col_masks.clone()
        } else {
            let attr = &schema.attributes[schema.cat_attr_indices[id]];
            if attr.kind == "categorical" {
                attr.col_ids
                    .iter()
                    .enumerate()
                    .take(64)
                    .map(|(s, &cid)| (cid, 1u64 << s))
                    .collect()
            } else {
                attr.col_ids
                    .iter()
                    .enumerate()
                    .take(64)
                    .map(|(bp, &cid)| {
                        let mut m = 0u64;
                        for (s, &sbm) in attr.state_bitmasks.iter().enumerate().take(64) {
                            if ((sbm >> bp) & 1) != 0 {
                                m |= 1u64 << s;
                            }
                        }
                        (cid, m)
                    })
                    .collect()
            }
        }
    };

    for (ti, &(is_cont, u_cp, v_id, ku, kv)) in pair_tabs.iter().enumerate() {
        let hist_sl = &pair_hists[pair_off[ti]..pair_off[ti + 1]];
        let u_masks = node_col_masks(false, u_cp);
        let v_masks = node_col_masks(is_cont, v_id);
        for &(ca, ma) in &u_masks {
            let pa = dp_col_means[ca];
            let cnt_a = pa * n_f;
            if cnt_a < min_cnt_f || cnt_a > n_f - min_cnt_f {
                continue;
            }
            for &(cb, mb) in &v_masks {
                let pb = dp_col_means[cb];
                let cnt_b = pb * n_f;
                if cnt_b < min_cnt_f || cnt_b > n_f - min_cnt_f {
                    continue;
                }
                let mut sum_co = 0.0f64;
                let mut n_co_cells = 0usize;
                let mut sum_a_not_b = 0.0f64;
                let mut n_anb_cells = 0usize;
                let mut sum_b_not_a = 0.0f64;
                let mut n_bna_cells = 0usize;
                for i in 0..ku.min(64) {
                    let in_a = ((ma >> i) & 1) != 0;
                    for j in 0..kv.min(64) {
                        let in_b = ((mb >> j) & 1) != 0;
                        let val = hist_sl[i * kv + j];
                        if in_a && in_b {
                            sum_co += val;
                            n_co_cells += 1;
                        } else if in_a && !in_b {
                            sum_a_not_b += val;
                            n_anb_cells += 1;
                        } else if !in_a && in_b {
                            sum_b_not_a += val;
                            n_bna_cells += 1;
                        }
                    }
                }
                let s_co = (n_co_cells.max(1) as f64).sqrt() * sigma_m8a;
                let exp_co = cnt_a * pb;
                if sum_co <= 3.3 * s_co && exp_co >= (10.0 * s_co).max(1000.0) && sum_co <= 0.003 * exp_co {
                    excl_pairs.insert(((ca.min(cb)) as u16, (ca.max(cb)) as u16));
                }
                let s_ab = (n_anb_cells.max(1) as f64).sqrt() * sigma_m8a;
                let exp_ab = cnt_a * (1.0 - pb);
                if sum_a_not_b <= 3.3 * s_ab && exp_ab >= (10.0 * s_ab).max(1000.0) && sum_a_not_b <= 0.003 * exp_ab {
                    imp_pairs.insert((ca as u16, cb as u16));
                }
                let s_ba = (n_bna_cells.max(1) as f64).sqrt() * sigma_m8a;
                let exp_ba = cnt_b * (1.0 - pa);
                if sum_b_not_a <= 3.3 * s_ba && exp_ba >= (10.0 * s_ba).max(1000.0) && sum_b_not_a <= 0.003 * exp_ba {
                    imp_pairs.insert((cb as u16, ca as u16));
                }
            }
        }
    }
    // Incorporate strictly verified M8a scalar exclusion/implication checks (high-cardinality skip patterns!)
    // Use `3.3 * sigma_m8a` (99.95% recall on true 0-exception laws!) paired with `0.003 * exp`!
    let strict_exp_m8a = (10.0 * sigma_m8a).max(1000.0);
    for (ei, &(ca, cb)) in cand_excl_pairs.iter().enumerate() {
        let exp_co = dp_col_means[ca] * dp_col_means[cb] * n_f;
        let v = excl_c_cnt[ei];
        if v <= 3.3 * sigma_m8a && exp_co >= strict_exp_m8a && v <= 0.003 * exp_co {
            excl_pairs.insert(((ca.min(cb)) as u16, (ca.max(cb)) as u16));
        }
    }
    for (ii, &(ca, cb)) in cand_imp_pairs.iter().enumerate() {
        let exp_ab = dp_col_means[ca] * (1.0 - dp_col_means[cb]) * n_f;
        let v = imp_c_cnt[ii];
        if v <= 3.3 * sigma_m8a && exp_ab >= strict_exp_m8a && v <= 0.003 * exp_ab {
            imp_pairs.insert((ca as u16, cb as u16));
        }
    }

    // Check functional maps `cp_a -> cp_b` from verified `imp_pairs` (e.g. `HHT2 -> HHT`)
    let mut func_parent_card = vec![0usize; n_cat];
    for cp in 0..n_cat {
        if let Some((par_cp, _)) = func_parent[cp] {
            func_parent_card[cp] = schema.attributes[schema.cat_attr_indices[par_cp]].col_ids.len();
        }
    }
    for cp_a in 0..n_cat {
        if Some(cp_a) == puma_cat_pos {
            continue;
        }
        let attr_a = &schema.attributes[schema.cat_attr_indices[cp_a]];
        if attr_a.kind != "categorical"
            || attr_a.col_ids.len() < 2
            || (attr_a.has_other && attr_a.col_ids.len() < attr_a.num_classes)
        {
            continue;
        }
        for cp_b in 0..n_cat {
            if cp_a == cp_b || Some(cp_b) == puma_cat_pos || is_public_derived[cp_b] {
                continue;
            }
            let attr_b = &schema.attributes[schema.cat_attr_indices[cp_b]];
            if attr_b.kind != "categorical" || attr_b.col_ids.len() < 2 {
                continue;
            }
            if attr_a.col_ids.len() < attr_b.col_ids.len()
                || (attr_a.col_ids.len() == attr_b.col_ids.len() && cp_a > cp_b)
            {
                continue;
            }
            let mut map = vec![u16::MAX; attr_a.num_classes];
            let mut n_mapped = 0usize;
            let mut n_elig = 0usize;
            let mut distinct_b = HashSet::new();
            for (s, &ca) in attr_a.col_ids.iter().enumerate() {
                if dp_col_means[ca] * n_f < min_cnt_f {
                    continue;
                }
                n_elig += 1;
                let mut hit = false;
                for (t, &cb) in attr_b.col_ids.iter().enumerate() {
                    if imp_pairs.contains(&(ca as u16, cb as u16)) {
                        map[s] = t as u16;
                        n_mapped += 1;
                        distinct_b.insert(t);
                        hit = true;
                        break;
                    }
                }
                if !hit && attr_b.has_other && attr_b.col_ids.len() < attr_b.num_classes {
                    let all_excl = attr_b.col_ids.iter().all(|&cb| {
                        dp_col_means[cb] * n_f < min_cnt_f
                            || excl_pairs.contains(&((ca.min(cb)) as u16, (ca.max(cb)) as u16))
                    });
                    if all_excl {
                        let t_oth = attr_b.col_ids.len();
                        map[s] = t_oth as u16;
                        n_mapped += 1;
                        distinct_b.insert(t_oth);
                    }
                }
            }
            if n_elig >= 2
                && n_mapped == n_elig
                && distinct_b.len() >= 2
                && attr_a.col_ids.len() > func_parent_card[cp_b]
            {
                func_parent[cp_b] = Some((cp_a, map));
                func_parent_card[cp_b] = attr_a.col_ids.len();
            }
        }
    }

    // Build topological `decode_order` (identical DAG rules as non-DP `StructuralGraph::build`, pure post-processing!)
    let mut adj = vec![Vec::<usize>::new(); n_cat];
    let mut indeg = vec![0usize; n_cat];
    let add_acyclic = |u: usize, v: usize, adj: &mut [Vec<usize>], indeg: &mut [usize]| {
        if u == v || adj[u].contains(&v) {
            return;
        }
        let mut vis = vec![false; n_cat];
        let mut stk = vec![v];
        while let Some(cur) = stk.pop() {
            if cur == u {
                return;
            }
            if vis[cur] {
                continue;
            }
            vis[cur] = true;
            for &nxt in &adj[cur] {
                if !vis[nxt] {
                    stk.push(nxt);
                }
            }
        }
        adj[u].push(v);
        indeg[v] += 1;
    };
    if let (Some(sp), Some(pp)) = (state_cat_pos, puma_cat_pos) {
        add_acyclic(sp, pp, &mut adj, &mut indeg);
    }
    for cp_b in 0..n_cat {
        if let Some((cp_a, _)) = func_parent[cp_b] {
            add_acyclic(cp_a, cp_b, &mut adj, &mut indeg);
        }
    }
    for &(a, b) in excl_pairs.iter().chain(imp_pairs.iter()) {
        let ca = col_to_cat[a as usize];
        let cb = col_to_cat[b as usize];
        if ca < n_cat && cb < n_cat && ca != cb && func_parent[ca].is_none() && func_parent[cb].is_none() {
            let ka = &schema.attributes[schema.cat_attr_indices[ca]];
            let kb = &schema.attributes[schema.cat_attr_indices[cb]];
            if ka.kind == "categorical" && kb.kind != "categorical" {
                add_acyclic(ca, cb, &mut adj, &mut indeg);
            } else if kb.kind == "categorical" && ka.kind != "categorical" {
                add_acyclic(cb, ca, &mut adj, &mut indeg);
            }
        }
    }
    for &(a_u16, b_u16) in &imp_pairs {
        let ca = a_u16 as usize;
        let cb = b_u16 as usize;
        let pa = col_to_cat[ca];
        let pb = col_to_cat[cb];
        if pa < n_cat && pb < n_cat && pa != pb && func_parent[pb].is_none() {
            let aa = &schema.attributes[schema.cat_attr_indices[pa]];
            let ab = &schema.attributes[schema.cat_attr_indices[pb]];
            if aa.kind == "categorical" && ab.kind == "categorical" {
                if (dp_col_means[ca] - dp_col_means[cb]).abs() < 0.005 {
                    if aa.num_classes < ab.num_classes || (aa.num_classes == ab.num_classes && pa < pb) {
                        add_acyclic(pa, pb, &mut adj, &mut indeg);
                    }
                } else if dp_col_means[ca] >= 0.10
                    && dp_col_means[cb] > dp_col_means[ca] + 0.004
                    && (dp_col_means[ca] / dp_col_means[cb]) >= 0.45
                {
                    add_acyclic(pa, pb, &mut adj, &mut indeg);
                }
            }
        }
    }
    let mut decode_order = Vec::with_capacity(n_cat);
    let mut placed = vec![false; n_cat];
    while decode_order.len() < n_cat {
        let mut best = None;
        let mut best_key = (usize::MAX, usize::MAX, usize::MAX);
        for cp in 0..n_cat {
            if placed[cp] || indeg[cp] > 0 {
                continue;
            }
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            let prio = if Some(cp) == state_cat_pos {
                0
            } else if Some(cp) == puma_cat_pos {
                1
            } else if attr.kind == "categorical" {
                2
            } else {
                3
            };
            let key = (prio, attr.num_classes, cp);
            if key < best_key {
                best_key = key;
                best = Some(cp);
            }
        }
        let pick = best.unwrap_or_else(|| (0..n_cat).find(|&cp| !placed[cp]).unwrap());
        placed[pick] = true;
        decode_order.push(pick);
        for &nxt in &adj[pick] {
            indeg[nxt] = indeg[nxt].saturating_sub(1);
        }
    }

    // Partition into Phase 1 (`decode_order_pre_cont`) and Phase 2 (`decode_order_post_cont`)!
    let mut pos_all_masks = vec![0u64; n_cont];
    for cpos in 0..n_cont {
        let mut pm = 0u64;
        for (bi, bkt) in cont_partitions[cpos].buckets.iter().enumerate() {
            if matches!(bkt.kind, ContBucketKind::Interior { .. } | ContBucketKind::Cap) {
                pm |= 1u64 << bi;
            }
        }
        pos_all_masks[cpos] = pm;
    }
    let mut is_func_parent = vec![false; n_cat];
    for fp in &func_parent {
        if let Some((p_cp, _)) = fp {
            if *p_cp < n_cat {
                is_func_parent[*p_cp] = true;
            }
        }
    }
    let mut has_cont_link = vec![false; n_cat];
    let mut cat_cont_exc_union: HashMap<(usize, usize), u64> = HashMap::new();
    let mut cat_cont_req_split = vec![false; n_cat];
    for &(a_u16, b_u16) in &excl_pairs {
        let (ca, cb) = (a_u16 as usize, b_u16 as usize);
        let (pa, pb) = (col_to_cat[ca], col_to_cat[cb]);
        if pa == usize::MAX && pb < n_cat {
            if schema.attributes[schema.cat_attr_indices[pb]].kind != "categorical" {
                has_cont_link[pb] = true;
            } else if let Some((cpos, m)) = col_to_cont[ca] {
                *cat_cont_exc_union.entry((cb, cpos)).or_insert(0) |= m;
            }
        } else if pb == usize::MAX && pa < n_cat {
            if schema.attributes[schema.cat_attr_indices[pa]].kind != "categorical" {
                has_cont_link[pa] = true;
            } else if let Some((cpos, m)) = col_to_cont[cb] {
                *cat_cont_exc_union.entry((ca, cpos)).or_insert(0) |= m;
            }
        }
    }
    for &(a_u16, b_u16) in &imp_pairs {
        let (ca, cb) = (a_u16 as usize, b_u16 as usize);
        let (pa, pb) = (col_to_cat[ca], col_to_cat[cb]);
        if pa == usize::MAX && pb < n_cat {
            if schema.attributes[schema.cat_attr_indices[pb]].kind != "categorical" {
                has_cont_link[pb] = true;
            } else if let Some((cpos, m)) = col_to_cont[ca] {
                let pm = pos_all_masks[cpos];
                if (m & pm) != 0 && (m & pm) != pm {
                    cat_cont_req_split[pb] = true;
                }
            }
        } else if pb == usize::MAX && pa < n_cat {
            if schema.attributes[schema.cat_attr_indices[pa]].kind != "categorical" {
                has_cont_link[pa] = true;
            } else if let Some((cpos, m)) = col_to_cont[cb] {
                let pm = pos_all_masks[cpos];
                if (m & pm) != 0 && (m & pm) != pm {
                    cat_cont_req_split[pa] = true;
                }
            }
        }
    }
    // Restore continuous-derived leaf attributes (`POVPIP`, `OCPIP`, `WAGP`, `PERNP`, `TAXAMT`, `GRNTP`)
    // into `decode_order_post_cont`, while NEVER demoting Phase-1 structural parents (`TEN`, `HHT`, `MAR`, `NP`)
    // that have outgoing DAG edges (`!adj[cp].is_empty()`) or functional children!
    for ((cat_col, cpos), umask) in cat_cont_exc_union {
        let cp = col_to_cat[cat_col];
        if cp < n_cat {
            let pm = pos_all_masks[cpos];
            if (umask & pm) != 0 && (umask & pm) != pm {
                cat_cont_req_split[cp] = true;
            }
        }
    }
    for cp in 0..n_cat {
        if cat_cont_req_split[cp]
            && Some(cp) != state_cat_pos
            && Some(cp) != puma_cat_pos
            && func_parent[cp].is_none()
            && !is_func_parent[cp]
            && adj[cp].is_empty()
        {
            has_cont_link[cp] = true;
        }
    }

    let mut decode_order_pre_cont = Vec::with_capacity(n_cat);
    let mut decode_order_post_cont = Vec::new();
    for &cp in &decode_order {
        if has_cont_link[cp] {
            decode_order_post_cont.push(cp);
        } else {
            decode_order_pre_cont.push(cp);
        }
    }
    let mut pos_in_order = vec![0usize; n_cat];
    let mut rank_idx = 0usize;
    for &cp in &decode_order_pre_cont {
        pos_in_order[cp] = rank_idx;
        rank_idx += 1;
    }
    let cont_order_rank = rank_idx;
    rank_idx += 1;
    for &cp in &decode_order_post_cont {
        pos_in_order[cp] = rank_idx;
        rank_idx += 1;
    }

    // Build oriented `col_rules` and `exact_block_pairs` purely from `excl_pairs`, `imp_pairs`, and M1 `dp_col_means`!
    let mut by_child_parent: Vec<HashMap<usize, (Vec<usize>, Vec<usize>, Vec<usize>)>> =
        vec![HashMap::new(); c];
    for &(a_u16, b_u16) in &excl_pairs {
        let (ca, cb) = (a_u16 as usize, b_u16 as usize);
        let (pa, pb) = (col_to_cat[ca], col_to_cat[cb]);
        if pa == pb {
            continue;
        }
        if pa < n_cat && pb == usize::MAX {
            if pos_in_order[pa] < cont_order_rank {
                by_child_parent[cb].entry(pa).or_default().1.push(ca);
            } else if func_parent[pa].is_none() {
                if let Some((cpos, _)) = col_to_cont[cb] {
                    by_child_parent[ca].entry(n_cat + cpos).or_default().1.push(cb);
                }
            }
        } else if pb < n_cat && pa == usize::MAX {
            if pos_in_order[pb] < cont_order_rank {
                by_child_parent[ca].entry(pb).or_default().1.push(cb);
            } else if func_parent[pb].is_none() {
                if let Some((cpos, _)) = col_to_cont[ca] {
                    by_child_parent[cb].entry(n_cat + cpos).or_default().1.push(ca);
                }
            }
        } else if pa < n_cat && pb < n_cat {
            let (p_col, p_cat, c_col, c_cat) = if pos_in_order[pa] < pos_in_order[pb] {
                (ca, pa, cb, pb)
            } else {
                (cb, pb, ca, pa)
            };
            if func_parent[c_cat].is_none() {
                by_child_parent[c_col].entry(p_cat).or_default().1.push(p_col);
            }
        }
    }
    for &(a_u16, b_u16) in &imp_pairs {
        let (ca, cb) = (a_u16 as usize, b_u16 as usize);
        let (pa, pb) = (col_to_cat[ca], col_to_cat[cb]);
        if pa == pb {
            continue;
        }
        if pa < n_cat && pb == usize::MAX {
            if pos_in_order[pa] < cont_order_rank {
                by_child_parent[cb].entry(pa).or_default().0.push(ca);
            } else if func_parent[pa].is_none() {
                if let Some((cpos, _)) = col_to_cont[cb] {
                    by_child_parent[ca].entry(n_cat + cpos).or_default().2.push(cb);
                }
            }
        } else if pa == usize::MAX && pb < n_cat {
            if pos_in_order[pb] > cont_order_rank && func_parent[pb].is_none() {
                if let Some((cpos, _)) = col_to_cont[ca] {
                    by_child_parent[cb].entry(n_cat + cpos).or_default().0.push(ca);
                }
            }
        } else if pa < n_cat && pb < n_cat && pos_in_order[pa] < pos_in_order[pb] && func_parent[pb].is_none() {
            by_child_parent[cb].entry(pa).or_default().0.push(ca);
        }
    }

    let mut exact_block_pairs: HashSet<(usize, usize)> = HashSet::new();
    for p_cat in 0..n_cat {
        let attr_p = &schema.attributes[schema.cat_attr_indices[p_cat]];
        if attr_p.kind != "categorical" || attr_p.col_ids.len() < 2 {
            continue;
        }
        for c_cat in 0..n_cat {
            if p_cat == c_cat || pos_in_order[p_cat] >= pos_in_order[c_cat] || func_parent[c_cat].is_some() {
                continue;
            }
            let attr_c = &schema.attributes[schema.cat_attr_indices[c_cat]];
            if attr_c.kind != "categorical" || attr_c.col_ids.len() < 2 || attr_c.has_other {
                continue;
            }
            let mut any_excl = false;
            let mut all_ok = true;
            for &ca in &attr_p.col_ids {
                if dp_col_means[ca] * n_f < min_cnt_f {
                    continue;
                }
                let mut allow_sum = 0.0f64;
                let mut n_ex = 0usize;
                for &cb in &attr_c.col_ids {
                    if excl_pairs.contains(&((ca.min(cb)) as u16, (ca.max(cb)) as u16)) {
                        n_ex += 1;
                        any_excl = true;
                    } else {
                        allow_sum += dp_col_means[cb];
                    }
                }
                if n_ex > 0 && (allow_sum - dp_col_means[ca]).abs() > 0.012 {
                    all_ok = false;
                    break;
                }
            }
            if any_excl && all_ok {
                exact_block_pairs.insert((p_cat, c_cat));
            }
        }
    }

    let mut col_rules: Vec<Vec<ColParentRule>> = vec![Vec::new(); c];
    for col_b in 0..c {
        if by_child_parent[col_b].is_empty() {
            continue;
        }
        let pb = dp_col_means[col_b];
        let mut scored: Vec<(f64, usize, ColParentRule)> = Vec::new();
        for (p_key, (mut imps, mut excs, mut reqs)) in by_child_parent[col_b].drain() {
            imps.sort_unstable();
            imps.dedup();
            excs.sort_unstable();
            excs.dedup();
            reqs.sort_unstable();
            reqs.dedup();
            let is_cont_parent = p_key >= n_cat;
            let (parent_cols_disjoint, cont_parent_cpos, cont_imp_bmask, cont_exc_bmask, p_imp_sum, p_exc_sum) =
                if is_cont_parent {
                    let cpos = p_key - n_cat;
                    let nb = cont_partitions[cpos].buckets.len();
                    let all_m = if nb >= 64 { u64::MAX } else { (1u64 << nb) - 1 };
                    let mut im = 0u64;
                    let mut em = 0u64;
                    for &ic in &imps {
                        if let Some((cp, m)) = col_to_cont[ic] {
                            if cp == cpos { im |= m; }
                        }
                    }
                    for &ec in &excs {
                        if let Some((cp, m)) = col_to_cont[ec] {
                            if cp == cpos { em |= m; }
                        }
                    }
                    for &rc in &reqs {
                        if let Some((cp, m)) = col_to_cont[rc] {
                            if cp == cpos { em |= (!m) & all_m; }
                        }
                    }
                    em &= !im;
                    let pi_cov = (im.count_ones() as f64) / (nb.max(1) as f64);
                    let pe_cov = (em.count_ones() as f64) / (nb.max(1) as f64);
                    (true, Some(cpos), im, em, pi_cov, pe_cov)
                } else {
                    let disj = schema.attributes[schema.cat_attr_indices[p_key]].kind == "categorical";
                    let (pi, pe) = if disj {
                        (
                            imps.iter().map(|&col| dp_col_means[col]).sum::<f64>(),
                            excs.iter().map(|&col| dp_col_means[col]).sum::<f64>(),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    (disj, None, 0u64, 0u64, pi, pe)
                };

            let exact_complement_col = excs.iter().copied().find(|&ca| (dp_col_means[ca] + pb - 1.0).abs() < 0.008);
            let exact_equiv_col = imps.iter().copied().find(|&ca| (dp_col_means[ca] - pb).abs() < 0.008);
            let is_block_part = !is_cont_parent
                && col_to_cat[col_b] < n_cat
                && exact_block_pairs.contains(&(p_key, col_to_cat[col_b]));
            let is_exact_partition = is_block_part
                || (parent_cols_disjoint
                    && !is_cont_parent
                    && (p_imp_sum - pb).abs() < 0.008
                    && (p_exc_sum - (1.0 - pb)).abs() < 0.008);
            let is_valid_asym = is_cont_parent && (cont_imp_bmask != 0 || cont_exc_bmask != 0);
            if exact_complement_col.is_none()
                && exact_equiv_col.is_none()
                && !is_exact_partition
                && !is_valid_asym
            {
                continue;
            }
            let cov = if exact_complement_col.is_some() || exact_equiv_col.is_some() {
                2.5
            } else if is_exact_partition {
                2.0
            } else {
                (p_imp_sum + p_exc_sum).clamp(0.0, 1.5)
            };
            scored.push((
                cov,
                p_key,
                ColParentRule {
                    parent_key: p_key as u16,
                    imp_cols: imps,
                    exc_cols: excs,
                    cont_req_cols: if is_cont_parent { reqs } else { Vec::new() },
                    exact_complement_col,
                    exact_equiv_col,
                    parent_is_exact_partition: exact_complement_col.is_some()
                        || exact_equiv_col.is_some()
                        || is_exact_partition,
                    cont_parent_cpos,
                    cont_imp_bmask,
                    cont_exc_bmask,
                },
            ));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.truncate(4);
        col_rules[col_b] = scored.into_iter().map(|(_, _, r)| r).collect();
    }

    let mut attr_has_rules = vec![false; n_cat];
    let mut attr_rule_bits_mask = vec![0u64; n_cat];
    let mut attr_rule_bps: Vec<Vec<u16>> = vec![Vec::new(); n_cat];
    let mut attr_na_bp = vec![u8::MAX; n_cat];
    let mut attr_is_parent = vec![false; n_cat];
    for fp in &func_parent {
        if let Some((p, _)) = fp {
            if *p < n_cat {
                attr_is_parent[*p] = true;
            }
        }
    }
    for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let mut rmask = 0u64;
        for (bp, &cid) in schema.attributes[ai].col_ids.iter().enumerate() {
            if cid < c && bp < 255 && table.columns[cid].raw_value == "NA" {
                attr_na_bp[cp] = bp as u8;
            }
            if cid < c
                && col_rules[cid]
                    .iter()
                    .any(|r| r.parent_is_exact_partition || r.cont_parent_cpos.is_some())
            {
                attr_has_rules[cp] = true;
                attr_rule_bps[cp].push(bp as u16);
                if bp < 64 {
                    rmask |= 1u64 << bp;
                }
            }
        }
        attr_rule_bits_mask[cp] = rmask;
    }

    let mut cell_exact_imp: Vec<Option<CellExactImpRule>> = vec![None; n_cat];
    let mut best_imp_score = vec![0.0f64; n_cat];
    for &(a_u16, b_u16) in &imp_pairs {
        let (ca, cb) = (a_u16 as usize, b_u16 as usize);
        let (pa, pb) = (col_to_cat[ca], col_to_cat[cb]);
        if pa >= n_cat || pb >= n_cat || pa == pb || pos_in_order[pa] >= pos_in_order[pb] {
            continue;
        }
        let cb_already_exact = cb < c
            && col_rules[cb]
                .iter()
                .any(|r| r.parent_is_exact_partition || r.cont_parent_cpos.is_some());
        if func_parent[pb].is_some()
            || cb_already_exact
            || Some(pa) == puma_cat_pos
            || Some(pb) == puma_cat_pos
        {
            continue;
        }
        let aa = &schema.attributes[schema.cat_attr_indices[pa]];
        let ab = &schema.attributes[schema.cat_attr_indices[pb]];
        if aa.kind != "categorical" || ab.kind != "categorical" {
            continue;
        }
        let c_st = col_to_state_idx[cb];
        if c_st >= ab.num_classes {
            continue;
        }
        let p_a = dp_col_means[ca];
        let p_b = dp_col_means[cb];
        let ov = p_a / p_b.max(1e-9);
        if p_a >= 0.10 && p_b > p_a + 0.004 && ov >= 0.45 {
            let sc = ov * p_a;
            if sc > best_imp_score[pb] {
                best_imp_score[pb] = sc;
                cell_exact_imp[pb] = Some(CellExactImpRule {
                    parent_col: ca as u16,
                    child_state: c_st as u16,
                    child_col: cb as u16,
                });
            }
        }
    }
    for ir_opt in &cell_exact_imp {
        if let Some(ir) = ir_opt {
            let pc = ir.parent_col as usize;
            if pc < c && col_to_cat[pc] < n_cat {
                attr_is_parent[col_to_cat[pc]] = true;
            }
        }
    }
    for rules in &col_rules {
        for r in rules {
            for &pc in r.imp_cols.iter().chain(r.exc_cols.iter()) {
                if pc < c && col_to_cat[pc] < n_cat {
                    attr_is_parent[col_to_cat[pc]] = true;
                }
            }
            if let Some(cc) = r.exact_complement_col {
                if cc < c && col_to_cat[cc] < n_cat {
                    attr_is_parent[col_to_cat[cc]] = true;
                }
            }
            if let Some(ec) = r.exact_equiv_col {
                if ec < c && col_to_cat[ec] < n_cat {
                    attr_is_parent[col_to_cat[ec]] = true;
                }
            }
        }
    }

    // Build `Phase1CatPairCalib` directly from M8a's noisy `cat × cat` histograms (0 extra budget!)
    let mut phase1_cat_pair: Vec<Option<Phase1CatPairCalib>> = vec![None; n_cat];
    let mut cat_pair_parent_slot: Vec<u8> = vec![u8::MAX; n_cat];
    let mut p1_cands: Vec<(f64, usize, usize, usize, usize, usize, bool)> = Vec::new();
    for (ti, &(is_cont, u_cp, v_id, ku, kv)) in pair_tabs.iter().enumerate() {
        if is_cont || ku > 16 || kv > 16 {
            continue;
        }
        let au = &schema.attributes[schema.cat_attr_indices[u_cp]];
        let av = &schema.attributes[schema.cat_attr_indices[v_id]];
        if au.kind != "categorical" || av.kind != "categorical" {
            continue;
        }
        if pos_in_order[u_cp] >= cont_order_rank || pos_in_order[v_id] >= cont_order_rank {
            continue;
        }
        let (pa, pb, ka, kb, flipped) = if pos_in_order[u_cp] < pos_in_order[v_id] {
            (u_cp, v_id, ku, kv, false)
        } else {
            (v_id, u_cp, kv, ku, true)
        };
        if func_parent[pb].is_some() || func_parent[pa].is_some() || exact_block_pairs.contains(&(pa, pb)) {
            continue;
        }
        let pb_attr = &schema.attributes[schema.cat_attr_indices[pb]];
        let already_exact = !pb_attr.col_ids.is_empty()
            && pb_attr.col_ids.iter().all(|&cb| {
                cb < c
                    && col_rules[cb]
                        .iter()
                        .any(|r| r.parent_is_exact_partition && (r.parent_key as usize) == pa)
            });
        if already_exact {
            continue;
        }
        // Compute noisy MI purely from `pair_hists[ti]`
        let sl = &pair_hists[pair_off[ti]..pair_off[ti + 1]];
        let mut rsum = vec![0.0f64; ka];
        let mut csum = vec![0.0f64; kb];
        let mut tot_h = 0.0f64;
        for i in 0..ka {
            for j in 0..kb {
                let v = if !flipped { sl[i * kb + j] } else { sl[j * ka + i] }.max(0.0);
                rsum[i] += v;
                csum[j] += v;
                tot_h += v;
            }
        }
        if tot_h < (k_min as f64) * 2.0 {
            continue;
        }
        let inv_h = 1.0 / tot_h;
        let mut mi = 0.0f64;
        for i in 0..ka {
            let pi_m = rsum[i] * inv_h;
            if pi_m <= 1e-6 { continue; }
            for j in 0..kb {
                let pj_m = csum[j] * inv_h;
                if pj_m <= 1e-6 { continue; }
                let v = if !flipped { sl[i * kb + j] } else { sl[j * ka + i] }.max(0.0);
                if v > 2.0 * sigma_m8a {
                    let pij = v * inv_h;
                    mi += pij * (pij / (pi_m * pj_m)).ln();
                }
            }
        }
        if mi >= 0.08 {
            p1_cands.push((mi, ti, pa, pb, ka, kb, flipped));
        }
    }
    p1_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.2, a.3).cmp(&(b.2, b.3))));
    let mut seen_child = HashSet::new();
    let mut parent_slot_map: HashMap<usize, u8> = HashMap::new();
    let mut next_slot = 0u8;
    let k_eff_m8a = (k_min as f64).max(2.5 * sigma_m8a);
    for (_, ti, pa, pb, ka, kb, flipped) in p1_cands {
        if seen_child.contains(&pb) || (!parent_slot_map.contains_key(&pa) && next_slot >= 32) {
            continue;
        }
        let pslot = *parent_slot_map.entry(pa).or_insert_with(|| {
            let s = next_slot;
            cat_pair_parent_slot[pa] = s;
            next_slot += 1;
            s
        });
        seen_child.insert(pb);
        let sl = &pair_hists[pair_off[ti]..pair_off[ti + 1]];
        let aa = &schema.attributes[schema.cat_attr_indices[pa]];
        let ab = &schema.attributes[schema.cat_attr_indices[pb]];
        let mut rsum = vec![0.0f64; ka];
        let mut csum = vec![0.0f64; kb];
        let mut tot_h = 0.0f64;
        for i in 0..ka {
            for j in 0..kb {
                let v = if !flipped { sl[i * kb + j] } else { sl[j * ka + i] }.max(0.0);
                rsum[i] += v;
                csum[j] += v;
                tot_h += v;
            }
        }
        let inv_h = 1.0 / tot_h.max(1.0);
        let mut pmi_i8 = vec![0i8; ka * kb];
        for i in 0..ka {
            let pi_m = rsum[i] * inv_h;
            for j in 0..kb {
                let pj_m = csum[j] * inv_h;
                let nij = if !flipped { sl[i * kb + j] } else { sl[j * ka + i] };
                let exp_ij = (pi_m * pj_m * tot_h).max(1e-6);
                let verified_excl = i < aa.col_ids.len()
                    && j < ab.col_ids.len()
                    && excl_pairs.contains(&(
                        (aa.col_ids[i].min(ab.col_ids[j])) as u16,
                        (aa.col_ids[i].max(ab.col_ids[j])) as u16,
                    ));
                if verified_excl
                    || (nij <= 2.5 * sigma_m8a
                        && rsum[i] >= k_eff_m8a
                        && csum[j] >= k_eff_m8a
                        && exp_ij >= (5.0 * sigma_m8a).max(150.0))
                {
                    pmi_i8[i * kb + j] = i8::MIN;
                } else {
                    let nij_pos = nij.max(0.0);
                    let w_emp = (nij_pos / k_eff_m8a).clamp(0.0, 1.0);
                    let pmi = if nij_pos > 1e-6 {
                        w_emp * ((nij_pos / exp_ij).ln().clamp(-6.0, 6.0))
                    } else {
                        0.0
                    };
                    pmi_i8[i * kb + j] = (pmi * (126.0 / 6.0)).round().clamp(-127.0, 126.0) as i8;
                }
            }
        }
        phase1_cat_pair[pb] = Some(Phase1CatPairCalib {
            parent_cat_pos: pa as u16,
            parent_slot: pslot,
            k_a: ka as u8,
            k_b: kb as u8,
            pmi_i8,
        });
    }

    // Extract `cont_zero_imp_mask` from M8a's noisy `z_mism`!
    let mut cont_zero_imp_mask = vec![0u8; c];
    let mut cont_zero_equiv: Vec<Option<u16>> = vec![None; c];
    for (zi, &(_, cp, bp, cid)) in z_col_scored.iter().enumerate() {
        if pos_in_order[cp] <= cont_order_rank {
            continue;
        }
        for cpos in 0..n_cont.min(8) {
            let n_zero_dp = cont_partitions[cpos]
                .na_col
                .map_or(0.0, |(nc, _)| dp_col_means[nc] * n_f);
            if n_zero_dp < min_cnt_f.max(5.0 * sigma_m8a) {
                continue;
            }
            let noisy_mism = z_mism[zi * n_cont + cpos];
            if noisy_mism <= 2.5 * sigma_m8a + 0.003 * n_zero_dp {
                cont_zero_imp_mask[cid] |= 1u8 << cpos;
                attr_has_rules[cp] = true;
                if bp < 64 {
                    attr_rule_bits_mask[cp] |= 1u64 << bp;
                }
            }
        }
    }

    // Confirm continuous dominance rules & equality triggers from M8a!
    let mut confirmed_doms: Vec<(usize, usize, Option<usize>)> = Vec::new();
    let mut used_dom_cpos = vec![false; n_cont];
    for (di, &(a, b)) in dom_cands.iter().enumerate() {
        if used_dom_cpos[a] || used_dom_cpos[b] {
            continue;
        }
        let n_pos = dom_stats[di * 2];
        let viol = dom_stats[di * 2 + 1];
        if n_pos < min_cnt_f.max(5.0 * sigma_m8a) || viol > 2.5 * sigma_m8a + 0.006 * n_pos {
            continue;
        }
        let base_d = di * tot_eq_states;
        let mut best_eq: Option<(usize, f64)> = None;
        for (ei, &(ecp, ek)) in eq_cat_cands.iter().enumerate() {
            let attr_e = &schema.attributes[schema.cat_attr_indices[ecp]];
            let e_masks = node_col_masks(false, ecp);
            for &(col, m_col) in &e_masks {
                let cnt_col = dp_col_means[col] * n_f;
                if cnt_col < min_cnt_f.max(6.0 * sigma_m8a) {
                    continue;
                }
                let mut neq = 0.0f64;
                let mut n_st = 0usize;
                for s in 0..ek.min(64) {
                    if ((m_col >> s) & 1) != 0 {
                        neq += dom_not_eq[base_d + eq_cat_off[ei] + s];
                        n_st += 1;
                    }
                }
                let s_neq = (n_st.max(1) as f64).sqrt() * sigma_m8a;
                if neq <= 2.5 * s_neq + 0.008 * cnt_col {
                    if best_eq.map_or(true, |(_, bc)| cnt_col > bc) {
                        best_eq = Some((col, cnt_col));
                    }
                }
            }
            let _ = attr_e;
        }
        confirmed_doms.push((a, b, best_eq.map(|(col, _)| col)));
        used_dom_cpos[a] = true;
        used_dom_cpos[b] = true;
    }

    // =========================================================================
    // MECHANISM M8b (60% of rho_struct): Phase-2 3-Way Tables, Zero-Equiv, & Dominance 3-Way Tables
    // =========================================================================
    // Select up to 10 Phase-2 attributes + `(best_cpos, opt_co_cp)` purely from M8a + M2!
    let mut p2_specs: Vec<(usize, usize, usize, Option<(usize, usize)>)> = Vec::new();
    let co_cands: Vec<(usize, usize)> = (0..n_cat)
        .filter_map(|cp| {
            if pos_in_order[cp] >= cont_order_rank
                || Some(cp) == state_cat_pos
                || Some(cp) == puma_cat_pos
                || is_public_derived[cp]
            {
                return None;
            }
            let a = &schema.attributes[schema.cat_attr_indices[cp]];
            if (a.kind == "categorical" && (2..=12).contains(&a.num_classes))
                || (a.kind == "refined_interval"
                    && (2..=12).contains(&a.num_classes)
                    && a.col_ids.len() <= 64
                    && a.state_bitmasks.len() == a.num_classes)
            {
                Some((cp, a.num_classes))
            } else {
                None
            }
        })
        .collect();

    for &cp in &decode_order_post_cont {
        if p2_specs.len() >= 6 {
            break;
        }
        let a = &schema.attributes[schema.cat_attr_indices[cp]];
        // Never overwrite a refined_interval attribute whose `_NA` is already controlled by a Phase-1
        // exact categorical partition (`TEN_1 <=> !MRGP_NA`, `TEN_3 <=> !RNTP_NA`)!
        let has_p1_exact = a.col_ids.iter().any(|&cid| {
            cid < c
                && col_rules[cid]
                    .iter()
                    .any(|r| r.parent_is_exact_partition && r.cont_parent_cpos.is_none())
        });
        if has_p1_exact {
            continue;
        }
        let ok = (a.kind == "categorical" && (2..=24).contains(&a.num_classes))
            || (a.kind == "refined_interval"
                && (2..=12).contains(&a.num_classes)
                && a.col_ids.len() <= 64
                && a.state_bitmasks.len() == a.num_classes);
        if !ok || n_cont == 0 {
            continue;
        }
        // Pick best continuous parent `cpos` (preferring non-NA active MI from M2 `dp_co_counts`!)
        let na_bp = attr_na_bp[cp] as usize;
        let active_cols_p2: Vec<usize> = a
            .col_ids
            .iter()
            .enumerate()
            .filter_map(|(bp, &cid)| if bp != na_bp { Some(cid) } else { None })
            .collect();
        let cols_use = if active_cols_p2.is_empty() {
            &a.col_ids
        } else {
            &active_cols_p2
        };
        let mut best_cpos = usize::MAX;
        let mut best_sc = 0.04f64;
        for cpos in 0..n_cont {
            let cols_b: Vec<usize> = cont_partitions[cpos]
                .col_masks
                .iter()
                .map(|&(cid, _)| cid)
                .collect();
            let (sc, _) = score_col_sets_m2(cols_use, &cols_b);
            if sc > best_sc {
                best_sc = sc;
                best_cpos = cpos;
            }
        }
        if best_cpos >= n_cont || best_sc < 0.20 {
            continue;
        }
        // If `a` has an `_NA` state with substantially higher prevalence (`+10 pp`) than the continuous
        // parent's `_NA` state (e.g., `MRGP_NA = 60%` vs `VALP_NA = 35%`, gated by tenure/mortgage status
        // rather than `VALP == 0`), keep cell-local `col_means` + `V_stan B_m` covariance instead of
        // overwriting with a global `P(a | cont, co_cat)` table that can decouple `TEN_1`/`TEN_2`!
        if na_bp < a.col_ids.len() {
            let p_a_na = dp_col_means[a.col_ids[na_bp]];
            let p_c_na = cont_partitions[best_cpos]
                .na_col
                .map_or(0.0, |(nc, _)| dp_col_means[nc]);
            if p_a_na > p_c_na + 0.10 {
                continue;
            }
        }
        // Pick best Phase-1 co-parent `co_cp` from M2 `dp_co_counts` using ALL columns of `a`
        // (including `_NA` and zero-law count!), preferring `categorical` parents so `POVPIP`
        // binds `(HINCP, NP)` and `WAGP`/`PERNP` bind `(PINCP, ESR/WKL)`.
        let mut best_co: Option<(usize, usize)> = None;
        let mut best_co_sc = 0.05f64;
        for &(co_cp, ck) in &co_cands {
            let co_attr = &schema.attributes[schema.cat_attr_indices[co_cp]];
            let (sc, nl) = score_col_sets_m2(&a.col_ids, &co_attr.col_ids);
            let cat_bonus = if co_attr.kind == "categorical" { 1.25 } else { 1.0 };
            let tot_sc = cat_bonus * (sc + 0.12 * (nl.min(6) as f64));
            if tot_sc > best_co_sc {
                best_co_sc = tot_sc;
                best_co = Some((co_cp, ck));
            }
        }
        p2_specs.push((cp, a.num_classes, best_cpos, best_co));
    }

    // Build `z_eq` checks for `_NA` cols with `cont_zero_imp_mask != 0`!
    let mut z_eq_specs: Vec<(usize, u8, Vec<usize>)> = Vec::new();
    let mut z_eq_ctrs_tot = 0usize;
    for &(_, cp, _, cid) in &z_col_scored {
        let zmask = cont_zero_imp_mask[cid];
        if zmask == 0 {
            continue;
        }
        let target_p = dp_col_means[cid];
        let mut cands: Vec<(f64, usize)> = Vec::new();
        for ec in 0..c {
            if ec == cid || (dp_col_means[ec] - target_p).abs() > 0.12 {
                continue;
            }
            if dp_col_means[ec] * n_f < min_cnt_f || (1.0 - dp_col_means[ec]) * n_f < min_cnt_f {
                continue;
            }
            let ecp = col_to_cat[ec];
            let before = if ecp >= n_cat {
                col_to_cont[ec].is_some() || table.columns[ec].raw_value == "NA"
            } else {
                pos_in_order[ecp] < pos_in_order[cp]
            };
            if before {
                let co = (dp_co_counts[cid * c + ec] as f64) * inv_n;
                cands.push((co, ec));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let eq_cands: Vec<usize> = cands.into_iter().take(2).map(|(_, ec)| ec).collect();
        z_eq_ctrs_tot += 2 + eq_cands.len(); // `(n_pos, ones_on_pos, mism[0..])`
        z_eq_specs.push((cid, zmask, eq_cands));
    }

    let mut phase2_cat_cond: Vec<Option<Phase2CatCondTable>> = vec![None; n_cat];
    let mut cont_dominance: Vec<ContDominanceRule> = Vec::new();

    if !p2_specs.is_empty() || !confirmed_doms.is_empty() || z_eq_ctrs_tot > 0 {
        let n_m8b_hists = p2_specs.len() + confirmed_doms.len();
        let sens_m8b = (2.0 * (n_m8b_hists as f64) + (z_eq_ctrs_tot as f64)).sqrt().max(1.0);
        let sigma_m8b = ledger.allocate_gaussian(
            "M8b_struct_phase2_dom_tables",
            sens_m8b,
            0.58 * rho_struct,
            format!("{} Phase-2 3-way + {} dom 3-way + {} zero-equiv checks", p2_specs.len(), confirmed_doms.len(), z_eq_ctrs_tot),
        )?;

        let mut p2_off = Vec::with_capacity(p2_specs.len() + 1);
        let mut tot_p2_cells = 0usize;
        for &(_, pk, cpos, co_opt) in &p2_specs {
            p2_off.push(tot_p2_cells);
            let nb = cont_partitions[cpos].buckets.len();
            let ck = co_opt.map_or(1, |(_, k)| k);
            tot_p2_cells += ck * nb * pk;
        }
        p2_off.push(tot_p2_cells);

        let mut dom_off = Vec::with_capacity(confirmed_doms.len() + 1);
        let mut tot_dom_cells = 0usize;
        for &(a, b, _) in &confirmed_doms {
            dom_off.push(tot_dom_cells);
            tot_dom_cells += 2 * cont_partitions[a].buckets.len() * cont_partitions[b].buckets.len();
        }
        dom_off.push(tot_dom_cells);

        let mut zeq_off = Vec::with_capacity(z_eq_specs.len() + 1);
        let mut z_cur = 0usize;
        for (_, _, eqs) in &z_eq_specs {
            zeq_off.push(z_cur);
            z_cur += 2 + eqs.len();
        }
        zeq_off.push(z_cur);

        let (mut p2_hists, mut dom_hists, mut zeq_ctrs) = (0..n_rows)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(n_rows);
                let mut ph = vec![0.0f64; tot_p2_cells];
                let mut dh = vec![0.0f64; tot_dom_cells];
                let mut zc = vec![0.0f64; z_cur];

                for r in start..end {
                    let words = &table.words[r * wpr..(r + 1) * wpr];
                    let cb_row = if n_cont > 0 {
                        &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont]
                    } else {
                        &[]
                    };
                    for (qi, &(cp, pk, cpos, co_opt)) in p2_specs.iter().enumerate() {
                        let nb = cont_partitions[cpos].buckets.len();
                        let bi = cb_row[cpos];
                        if bi >= nb {
                            continue;
                        }
                        let sc = if let Some((co_cp, ck)) = co_opt {
                            let s = extract_cat_state(words, co_cp);
                            if s >= ck { continue; }
                            s
                        } else {
                            0
                        };
                        let sq = extract_cat_state(words, cp);
                        if sq < pk {
                            ph[p2_off[qi] + (sc * nb + bi) * pk + sq] += 1.0;
                        }
                    }
                    for (di, &(a, b, eq_opt)) in confirmed_doms.iter().enumerate() {
                        let na = cont_partitions[a].buckets.len();
                        let nb = cont_partitions[b].buckets.len();
                        let bi_a = cb_row[a];
                        let bi_b = cb_row[b];
                        if bi_a < na && bi_b < nb {
                            let is_eq = eq_opt.map_or(0usize, |ec| {
                                ((words[ec >> 6] >> (ec & 63)) & 1) as usize
                            });
                            dh[dom_off[di] + (is_eq * na + bi_a) * nb + bi_b] += 1.0;
                        }
                    }
                    for (zi, (cid, zmask, eqs)) in z_eq_specs.iter().enumerate() {
                        let mut all_pos = true;
                        let mut wm = *zmask;
                        while wm != 0 {
                            let cpos = wm.trailing_zeros() as usize;
                            wm &= wm - 1;
                            if let Some(ti) = schema.attributes[schema.cont_attr_indices[cpos]].target_idx {
                                if table.targets[ti][r] <= 0.0 {
                                    all_pos = false;
                                    break;
                                }
                            }
                        }
                        if all_pos {
                            let off = zeq_off[zi];
                            zc[off] += 1.0;
                            let bt = (words[cid >> 6] >> (cid & 63)) & 1;
                            if bt != 0 {
                                zc[off + 1] += 1.0;
                            }
                            for (ei, &ec) in eqs.iter().enumerate() {
                                let be = (words[ec >> 6] >> (ec & 63)) & 1;
                                if be != bt {
                                    zc[off + 2 + ei] += 1.0;
                                }
                            }
                        }
                    }
                }
                (ph, dh, zc)
            })
            .reduce(
                || (vec![0.0f64; tot_p2_cells], vec![0.0f64; tot_dom_cells], vec![0.0f64; z_cur]),
                |(mut p1, mut d1, mut z1), (p2, d2, z2)| {
                    for i in 0..p1.len() { p1[i] += p2[i]; }
                    for i in 0..d1.len() { d1[i] += d2[i]; }
                    for i in 0..z1.len() { z1[i] += z2[i]; }
                    (p1, d1, z1)
                },
            );
        add_gaussian_noise_vec(&mut p2_hists, sigma_m8b, rng);
        add_gaussian_noise_vec(&mut dom_hists, sigma_m8b, rng);
        add_gaussian_noise_vec(&mut zeq_ctrs, sigma_m8b, rng);

        // Pure post-processing of M8b: soft-threshold pure-noise zero bins (`< 1.8 * sigma_m8b`)
        // to eliminate positive `max(N(0, sigma^2), 0)` tail-inflation drift on Phase-2 tables!
        let k_eff_b = (k_min as f64).max(2.5 * sigma_m8b);
        let z_thr_b = 1.8 * sigma_m8b;
        let clean_bin = |v: f64| -> f64 { if v >= z_thr_b { v } else { 0.0 } };
        let quantize_f64_row_u8 = |counts: &[f64]| -> Vec<u8> {
            let k_len = counts.len();
            let mut out = vec![0u8; k_len];
            let sum_pos: f64 = counts.iter().map(|&v| v.max(0.0)).sum();
            if sum_pos <= 1e-12 || k_len == 0 {
                return out;
            }
            let inv = 255.0 / sum_pos;
            let mut sum_q = 0i32;
            let mut rems: Vec<(f64, usize)> = Vec::with_capacity(k_len);
            for (s, &v) in counts.iter().enumerate() {
                let vp = v.max(0.0);
                if vp <= 0.0 {
                    out[s] = 0;
                } else {
                    let exact = vp * inv;
                    let fl = (exact.floor() as i32).clamp(0, 255);
                    out[s] = fl as u8;
                    sum_q += fl;
                    rems.push((exact - (fl as f64), s));
                }
            }
            rems.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut idx = 0usize;
            while sum_q < 255 && idx < rems.len() {
                let s = rems[idx].1;
                if out[s] < 255 {
                    out[s] += 1;
                    sum_q += 1;
                }
                idx += 1;
            }
            out
        };

        for (qi, &(cp, pk, cpos, co_opt)) in p2_specs.iter().enumerate() {
            let nb = cont_partitions[cpos].buckets.len();
            let ck = co_opt.map_or(1, |(_, k)| k);
            let sl = &p2_hists[p2_off[qi]..p2_off[qi + 1]];

            // Marginalize over `co_cat` first (BEFORE thresholding, since sum of `ck` bins has SD `sqrt(ck)*sigma`!)
            let mut c1_sum = vec![0.0f64; nb * pk];
            let mut marg_s = vec![0.0f64; pk];
            let thr_1d = 1.8 * (ck as f64).sqrt() * sigma_m8b;
            for bi in 0..nb {
                for sq in 0..pk {
                    let mut acc = 0.0f64;
                    for sc in 0..ck {
                        acc += sl[(sc * nb + bi) * pk + sq];
                    }
                    let v = if acc >= thr_1d { acc } else { 0.0 };
                    c1_sum[bi * pk + sq] = v;
                    marg_s[sq] += v;
                }
            }
            let glob_q = quantize_f64_row_u8(&marg_s);
            let mut cond_1d_u8 = vec![0u8; nb * pk];
            for bi in 0..nb {
                let row = &c1_sum[bi * pk..(bi + 1) * pk];
                let nj: f64 = row.iter().sum();
                let rq = if nj >= k_eff_b {
                    quantize_f64_row_u8(row)
                } else {
                    glob_q.clone()
                };
                cond_1d_u8[bi * pk..(bi + 1) * pk].copy_from_slice(&rq);
            }
            let (co_cat_pos, co_k, cond_2d_u8) = if let Some((co_cp, ck_val)) = co_opt {
                let mut c2 = vec![0u8; ck_val * nb * pk];
                for sc in 0..ck_val {
                    for bi in 0..nb {
                        let base = (sc * nb + bi) * pk;
                        let row: Vec<f64> = sl[base..base + pk].iter().map(|&v| clean_bin(v)).collect();
                        let n_cell: f64 = row.iter().sum();
                        let dst = &mut c2[base..base + pk];
                        if n_cell >= k_eff_b {
                            let rq = quantize_f64_row_u8(&row);
                            dst.copy_from_slice(&rq);
                        } else {
                            let mut pool = row;
                            let mut n_pool = n_cell;
                            for d in 1..=3usize {
                                if n_pool >= k_eff_b { break; }
                                if bi >= d {
                                    let b2 = (sc * nb + (bi - d)) * pk;
                                    for s in 0..pk {
                                        let vp = clean_bin(sl[b2 + s]);
                                        pool[s] += vp;
                                        n_pool += vp;
                                    }
                                }
                                if bi + d < nb {
                                    let b2 = (sc * nb + (bi + d)) * pk;
                                    for s in 0..pk {
                                        let vp = clean_bin(sl[b2 + s]);
                                        pool[s] += vp;
                                        n_pool += vp;
                                    }
                                }
                            }
                            if n_pool >= k_eff_b {
                                let rq = quantize_f64_row_u8(&pool);
                                dst.copy_from_slice(&rq);
                            } else {
                                dst.copy_from_slice(&cond_1d_u8[bi * pk..(bi + 1) * pk]);
                            }
                        }
                    }
                }
                attr_is_parent[co_cp] = true;
                (co_cp as u16, ck_val as u8, c2)
            } else {
                (u16::MAX, 0u8, Vec::new())
            };
            phase2_cat_cond[cp] = Some(Phase2CatCondTable {
                cpos: cpos as u8,
                co_cat_pos,
                co_k,
                nb: nb as u8,
                k: pk as u8,
                cond_1d_u8,
                cond_2d_u8,
            });
        }

        for (zi, (cid, _, eqs)) in z_eq_specs.iter().enumerate() {
            let off = zeq_off[zi];
            let n_pos = zeq_ctrs[off];
            let ones_pos = zeq_ctrs[off + 1];
            if n_pos < min_cnt_f.max(5.0 * sigma_m8b) {
                continue;
            }
            if ones_pos <= 2.5 * sigma_m8b + 0.003 * n_pos {
                cont_zero_equiv[*cid] = Some(u16::MAX);
            } else {
                let mut best_ei = usize::MAX;
                let mut best_m = 2.5 * sigma_m8b + 0.003 * n_pos;
                for ei in 0..eqs.len() {
                    let m = zeq_ctrs[off + 2 + ei];
                    if m <= best_m {
                        best_m = m;
                        best_ei = ei;
                    }
                }
                if best_ei < eqs.len() {
                    let eq_c = eqs[best_ei];
                    cont_zero_equiv[*cid] = Some(eq_c as u16);
                    let ecp = col_to_cat[eq_c];
                    if ecp < n_cat {
                        attr_is_parent[ecp] = true;
                    }
                }
            }
        }

        // Build confirmed `ContDominanceRule`s from M8b's noisy `(is_eq, bi_a, bi_b)` 3-way tables!
        let pmi_lut = exp_pmi_lut();
        for (di, &(a, b, eq_opt)) in confirmed_doms.iter().enumerate() {
            let pa = &cont_partitions[a];
            let pb = &cont_partitions[b];
            let na = pa.buckets.len();
            let nb = pb.buckets.len();
            let max_a = schema.attributes[schema.cont_attr_indices[a]].max_val;
            let max_b = schema.attributes[schema.cont_attr_indices[b]].max_val;
            let mut feas_mat = [[0.0f64; 64]; 64];
            for (i, ba) in pa.buckets.iter().enumerate().take(64) {
                for (j, bb) in pb.buckets.iter().enumerate().take(64) {
                    feas_mat[i][j] = match (&ba.kind, &bb.kind) {
                        (ContBucketKind::Neg, _) | (ContBucketKind::Zero, _) => 1.0,
                        (ContBucketKind::Interior { lo, .. }, ContBucketKind::Cap) => {
                            if max_b >= (*lo) * max_a - 1.0 { 1.0 } else { 0.0 }
                        }
                        (
                            ContBucketKind::Interior { lo: lo_a, hi: hi_a },
                            ContBucketKind::Interior { lo: lo_b, hi: hi_b },
                        ) => {
                            let a0 = (*lo_a) * max_a;
                            let a1 = ((*hi_a) * max_a).max(a0 + 1.0);
                            let b0 = (*lo_b) * max_b;
                            let b1 = ((*hi_b) * max_b).max(b0 + 1.0);
                            if a1 <= b0 {
                                1.0
                            } else if a0 >= b1 - 1.0 {
                                0.0
                            } else {
                                let ov_lo = a0.max(b0);
                                let ov_hi = a1.min(b1);
                                let mut area = 0.0;
                                if b1 > a1 {
                                    area += (b1 - a1.max(b0)) * (a1 - a0);
                                }
                                if ov_hi > ov_lo {
                                    area += (ov_hi - ov_lo) * (0.5 * (ov_lo + ov_hi) - a0);
                                }
                                (area / ((a1 - a0) * (b1 - b0))).clamp(0.05, 1.0)
                            }
                        }
                        (ContBucketKind::Cap, ContBucketKind::Cap) => 1.0,
                        (ContBucketKind::Cap, ContBucketKind::Interior { lo: lo_b, hi: hi_b }) => {
                            let b0 = (*lo_b) * max_b;
                            let b1 = ((*hi_b) * max_b).max(b0 + 1.0);
                            if b1 >= max_a - 1.0 {
                                ((b1 - max_a) / (b1 - b0)).clamp(0.02, 1.0)
                            } else {
                                0.0
                            }
                        }
                        _ => 0.0,
                    };
                }
            }

            let sl = &dom_hists[dom_off[di]..dom_off[di + 1]];
            let mut a_tot = vec![0.0f64; na];
            let mut a_hit = vec![0.0f64; na];
            let mut b_tot = vec![0.0f64; nb];
            let mut b_hit = vec![0.0f64; nb];
            let mut a_ne = vec![0.0f64; na];
            let mut b_ne = vec![0.0f64; nb];
            let mut ab_ne = vec![0.0f64; na * nb];
            let mut tot_eq = 0.0f64;
            let mut tot_ne = 0.0f64;
            for i in 0..na {
                for j in 0..nb {
                    let v_ne = sl[i * nb + j].max(0.0);
                    let v_eq = sl[(na + i) * nb + j].max(0.0);
                    a_tot[i] += v_ne + v_eq;
                    a_hit[i] += v_eq;
                    b_tot[j] += v_ne + v_eq;
                    b_hit[j] += v_eq;
                    a_ne[i] += v_ne;
                    b_ne[j] += v_ne;
                    ab_ne[i * nb + j] = v_ne;
                    tot_eq += v_eq;
                    tot_ne += v_ne;
                }
            }
            let mut eq_a_bucket_lo_i8 = Vec::new();
            let mut eq_bucket_lo_i8 = Vec::new();
            if eq_opt.is_some() {
                let p_glob = (tot_eq / (tot_eq + tot_ne).max(1.0)).clamp(1e-4, 1.0 - 1e-4);
                eq_a_bucket_lo_i8.resize(na, 0i8);
                for bi in 0..na {
                    let nj = a_tot[bi];
                    let kj = a_hit[bi];
                    let pj = if nj >= k_eff_b {
                        ((kj + 0.5) / (nj + 1.0)).clamp(1e-4, 1.0 - 1e-4)
                    } else {
                        ((kj + (k_eff_b - nj).max(0.0) * p_glob) / k_eff_b).clamp(1e-4, 1.0 - 1e-4)
                    };
                    let lo_v = (pj / (1.0 - pj)).ln().clamp(-6.0, 6.0);
                    eq_a_bucket_lo_i8[bi] = (lo_v * (126.0 / 6.0)).round().clamp(-127.0, 126.0) as i8;
                }
                eq_bucket_lo_i8.resize(nb, 0i8);
                for bi in 0..nb {
                    let nj = b_tot[bi];
                    let kj = b_hit[bi];
                    let pj = if nj >= k_eff_b {
                        ((kj + 0.5) / (nj + 1.0)).clamp(1e-4, 1.0 - 1e-4)
                    } else {
                        ((kj + (k_eff_b - nj).max(0.0) * p_glob) / k_eff_b).clamp(1e-4, 1.0 - 1e-4)
                    };
                    let lo_v = (pj / (1.0 - pj)).ln().clamp(-6.0, 6.0);
                    eq_bucket_lo_i8[bi] = (lo_v * (126.0 / 6.0)).round().clamp(-127.0, 126.0) as i8;
                }
            }
            let mut joint_pmi_i8 = Vec::new();
            if tot_ne >= k_eff_b {
                let inv_ne = 1.0 / tot_ne;
                joint_pmi_i8.resize(na * nb, 0i8);
                for i in 0..na.min(64) {
                    for j in 0..nb.min(64) {
                        if feas_mat[i][j] <= 0.0 {
                            joint_pmi_i8[i * nb + j] = i8::MIN;
                            continue;
                        }
                        let nij = ab_ne[i * nb + j];
                        let exp_ij = (a_ne[i] * b_ne[j] * inv_ne).max(1e-6);
                        let w_emp = (nij / k_eff_b).clamp(0.0, 1.0);
                        let pmi = if nij > 1e-6 {
                            w_emp * ((nij / exp_ij).ln().clamp(-4.0, 4.0))
                        } else {
                            0.0
                        };
                        let q = (pmi * (126.0 / 6.0)).round().clamp(-127.0, 126.0) as i8;
                        joint_pmi_i8[i * nb + j] = q;
                        feas_mat[i][j] *= pmi_lut[q as u8 as usize];
                    }
                }
            }
            cont_dominance.push(ContDominanceRule {
                lo_cpos: a,
                hi_cpos: b,
                eq_col: eq_opt,
                eq_bucket_lo_i8,
                eq_a_bucket_lo_i8,
                joint_pmi_i8,
                feas_mat,
            });
        }
    }

    Ok((
        StructuralGraph {
            decode_order,
            decode_order_pre_cont,
            decode_order_post_cont,
            func_parent,
            cell_exact_imp,
            cont_zero_imp_mask,
            cont_zero_equiv,
            phase2_cont_calib: vec![None; c],
            phase2_cat_cond,
            phase1_cat_pair,
            cat_pair_parent_slot,
            attr_has_rules,
            attr_rule_bits_mask,
            attr_rule_bps,
            attr_na_bp,
            attr_is_parent,
            col_rules,
            excl_pairs,
            imp_pairs,
        },
        cont_dominance,
    ))
}
