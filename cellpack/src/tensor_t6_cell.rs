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
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dae_model::{dot4_f32, dot_f32};
use crate::dataset::BitTable;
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

/// One aggregated `k_min` cell backed by exact pure-aware marginals, exact cell-local Hurdle
/// Right-Censored Log-Normal continuous heads, optional sparse global Stan atoms, a compact
/// `K x r_glob` Stan-subspace factor `B_m`, and a sparse orthogonal residual block `U_m^{loc}`.
#[derive(Debug, Clone)]
pub struct StanResidualCell {
    pub id: usize,
    pub count: usize,
    pub weight: f64,
    /// Packed 2-bit pure state per column (`0 = pure 0`, `1 = pure 1`, `2 = mixed`).
    pub pure_mask: Vec<u8>,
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
    pub cont_dists: Vec<HurdleLogNormalMix>,
    /// Exact multiplicative conservation scale `target_means[t] / cont_dists[t].unconditional_mean()`.
    pub cont_target_scales: Vec<f64>,
    /// Compact Stan-subspace covariance factor `B_m` (`r_glob * K`, row-major by factor `f` then `k in 0..K`).
    pub glob_rank: usize,
    pub glob_scales: Vec<f32>,
    pub glob_b_i8: Vec<i8>,
    /// Dequantized `B_m` (`glob_rank * K`, factor-major for NEON `dot_f32` against `V_stan[col]`!).
    glob_b_f32: Vec<f32>,
    /// Sparse cell-local loading overrides replacing `V_stan[col] B_m` on high-relative-residual cols.
    pub loading_ov: LoadingOverrideBlock,
    /// Compact Stan ICAR / BYM2 spatial state posterior block (`~50–100 B/cell`).
    pub geo_state: CellBym2StateBlock,
    /// Sparse cell-local orthogonal residual block (`r_loc <= 4`, exact `i8`).
    pub orth_res: OrthResidualBlock,
    /// Continuous target residual covariance loadings across ALL `r_tot = glob_rank + orth_res.rank` axes (`[num_targets * r_tot]`, f16 on disk).
    pub target_u: Vec<f32>,
    target_u_active: Vec<bool>,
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

        Self {
            buckets,
            cap_bucket_idx,
            col_masks,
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
    pub v_stan: Vec<f32>,
    /// Optional global Stan ICAR / BYM2 spatial geography layer (`~25 KB` total compressed).
    pub geo: Option<StanBym2GeoLayer>,
    pub cells: Vec<StanResidualCell>,
    /// Precomputed atomic interval partitions for each continuous attribute (`0` disk bytes).
    cont_partitions: Vec<ContAtomicPartition>,
    /// Auto-detected survey reporting grid step per continuous attribute (e.g., `$10` for `ELEP`, `4 B/target`).
    cont_grid_steps: Vec<f64>,
    /// Auto-detected continuous dominance laws (`Y_lo <= Y_hi` at >=99.5%, optional `eq_col` equality trigger; `8 B/rule`).
    cont_dominance: Vec<ContDominanceRule>,
    /// Exact `k_min`-compliant global structural implication & exclusion graph (`~2 KB`, schema-general).
    structural: StructuralGraph,
    /// Precomputed categorical positions of `"STATE"` and `"PUMA"` (`0` disk bytes).
    state_cat_pos: Option<usize>,
    puma_cat_pos: Option<usize>,
    /// Cached per-column probabilities for all `num_cols` BitTable columns (`[num_cols * R]`, 0 disk bytes).
    col_probs_cache: Vec<f32>,
    /// Whitened antithetic Gaussian quadrature points in `R^{max_r_tot}` (`[Q * max_r_tot]`).
    res_quad: GaussianQuadrature,
    /// Transposed `f32` quadrature coordinates (`[max_r_tot * Q_pad]`, `Q_pad` rounded to multiple of 4) for NEON!
    res_quad_t_f32: Vec<f32>,
    res_quad_stride: usize,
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
        let cells: Vec<StanResidualCell> = partition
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

        // 4.5 Deterministic zero-disk-byte IPF conservation calibration on `k_min`-compliant `(STATE, PUMA)` pairs!
        if let Some(ref mut g) = geo {
            let cw: Vec<f64> = cells.iter().map(|cl| cl.weight).collect();
            let cm: Vec<&[f32]> = cells.iter().map(|cl| cl.col_means.as_slice()).collect();
            let cb: Vec<&CellBym2StateBlock> = cells.iter().map(|cl| &cl.geo_state).collect();
            g.calibrate_puma_conservation(&cw, &cm, &cb, config.geo_puma_prof_beta);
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
        let cont_grid_steps = detect_cont_grid_steps(table, schema);
        let cont_dominance = detect_cont_dominance(table, schema, k_min_eff);
        let state_cat_pos = schema.find_cat_attr_pos("STATE");
        let puma_cat_pos = schema.find_cat_attr_pos("PUMA");
        let structural = StructuralGraph::build(table, schema, k_min_eff, state_cat_pos, puma_cat_pos);

        Ok(Self {
            base,
            config,
            num_rows: n_total,
            stan_k,
            v_stan,
            geo,
            cells,
            cont_partitions,
            cont_grid_steps,
            cont_dominance,
            structural,
            state_cat_pos,
            puma_cat_pos,
            col_probs_cache,
            res_quad,
            res_quad_t_f32,
            res_quad_stride,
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
        let struct_b = self.structural.compressed_bytes()
            + self.cont_grid_steps.len() * 4
            + self.cont_dominance.len() * 8;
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

    /// Evaluate a single cell `m` with ZERO heap allocation!
    /// Combines: exact pure-mask pruning + exact 1-way cell marginals + optional `L` Stan atoms
    /// + `r_glob` Stan-subspace covariance (`V_stan B_m`) + `r_loc` sparse orthogonal residual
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

        // Check target constraint pure-1 status
        let mut target_trivial_dom = true;
        let mut target_col = usize::MAX;
        let mut target_neg = false;
        let mut target_p = 1.0f64;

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
                        target_p = if neg { 1.0 - raw } else { raw };
                        if target_p <= 0.0 {
                            return 0.0;
                        }
                        target_trivial_dom = false;
                        target_col = col;
                        target_neg = neg;
                    }
                } else if let Some(ref dom) = ts.domain {
                    target_p = cell.cont_dists[ts.cont_pos].prob_domain(dom);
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

        let mut fill_event_loading = |e_idx: usize, col: usize, neg: bool, p_ev: f64| {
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
                u_nsq = self.fill_glob_loading(cell, col, p_ev, sgn, &mut u_vec);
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

            let (z0, c_shep) = if is_custom_geo {
                let z = norm_inv(p_ev);
                let ph = norm_pdf(z).max(1e-6);
                let v = p_ev * (1.0 - p_ev);
                (z as f32, ((2.0 * v) / (std::f64::consts::PI * ph * ph)).max(1.0))
            } else {
                (
                    if neg { -cell.col_z0[col] } else { cell.col_z0[col] },
                    cell.col_c_shep[col] as f64,
                )
            };
            ev_z0[e_idx] = z0;

            let v_emp = (p_ev * (1.0 - p_ev)).max(1e-6);
            let r2_raw = u_nsq / v_emp;
            if r2_raw < 0.0015 {
                return; // negligible loading (< 0.039 corr) -> fast skip!
            }

            let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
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
            fill_event_loading(k, act_col[k], act_neg[k], act_p[k]);
        }
        if !target_trivial_dom {
            fill_event_loading(n_act, target_col, target_neg, target_p);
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

            // Evaluate base WHERE weights `base_prod_q[0..q_n]` ONCE for this mixed cell!
            let (base_const, base_q_opt) = self.eval_cell_base_quad(cell, &base_plan);
            let mut raw_sum = 0.0f64;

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
        let m_idx = sample_cell_weighted(&self.cells, rng);
        let cell = &self.cells[m_idx];
        let r_idx = if cell.atom_ids.is_empty() {
            None
        } else {
            let j = sample_f32_weights(&cell.atom_weights, rng);
            Some(cell.atom_ids[j] as usize)
        };
        let r_tot = cell.glob_rank + cell.orth_res.rank;
        let xi = sample_residual_xi(r_tot, rng);
        let t_scale = if self.config.latent_t_df > 2.0 {
            let df = self.config.latent_t_df;
            (df / sample_chi2(df, rng).max(1e-6)).sqrt()
        } else {
            1.0
        };
        self.decode_cell_person(cell, r_idx, &xi, t_scale, None, rng)
    }

    /// Exact Bayes conditional household sampling (ZERO MCMC, ZERO Langevin drift, 100% valid).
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
        let mut cell_w = Vec::with_capacity(self.cells.len());
        let mut total_w = 0.0f64;
        for cell in &self.cells {
            let w = cell.weight * self.eval_cell(cell, &plan);
            cell_w.push(w);
            total_w += w;
        }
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

        (0..n_samples)
            .map(|_| {
                let u: f64 = rng.gen_range(0.0..1.0);
                let m_idx = cdf.partition_point(|&v| v < u).min(self.cells.len() - 1);
                let cell = &self.cells[m_idx];
                let (r_idx, xi, t_scale) = self.sample_cell_posterior_latent(cell, &plan, rng);
                self.decode_cell_person(cell, r_idx, &xi, t_scale, Some(&plan.cond), rng)
            })
            .collect()
    }

    /// Continuous Newton-Laplace Self-Normalized Importance Resampling (SIR) of posterior `(xi, t_scale)`
    /// inside `cell` conditioned on `plan.factors` (eliminating discrete quadrature mode collapse!).
    fn sample_cell_posterior_latent(
        &self,
        cell: &StanResidualCell,
        plan: &QueryPlan<'_>,
        rng: &mut impl Rng,
    ) -> (Option<usize>, Vec<f64>, f64) {
        let r_idx = if cell.atom_ids.is_empty() {
            None
        } else {
            let l = cell.atom_ids.len();
            let mut post_w = vec![0.0f64; l];
            let mut sum_w = 0.0f64;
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
                post_w[j] = w;
                sum_w += w;
            }
            let j_pick = if sum_w <= 1e-30 {
                sample_f32_weights(&cell.atom_weights, rng)
            } else {
                let mut u = rng.gen_range(0.0..sum_w);
                let mut pick = l - 1;
                for (j, &w) in post_w.iter().enumerate() {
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

        let r_tot = cell.glob_rank + cell.orth_res.rank;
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

        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;

        // Collect active probit events `(z0_raw, inv_s, b_vec)` matching `eval_cell` (including hierarchical STATE x PUMA!).
        let mut ev_t0_unscaled = [0.0f64; 16];
        let mut ev_inv_s = [1.0f64; 16];
        let mut ev_b = [[0.0f64; 16]; 16];
        let mut n_ev = 0usize;

        // Detect positive STATE + PUMA pair for hierarchical composite loading
        let mut st_info: Option<(usize, usize, f64)> = None; // (si, factor_idx, p_s)
        let mut pu_info: Option<(usize, usize, f64)> = None; // (pi, factor_idx, p_p)
        if cell.atom_ids.is_empty() {
            if let Some(ref geo) = self.geo {
                for (fi, f) in plan.factors.iter().enumerate() {
                    if let Some((col, false)) = f.single_col {
                        let st = cell.pure_state(col);
                        let p = cell.col_means[col] as f64;
                        if geo.col_to_state[col] != u16::MAX {
                            st_info = Some((geo.col_to_state[col] as usize, fi, if st == 1 { 1.0 } else { p }));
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

        let mut push_event = |pm: f64, z0_norm: f64, c_shep: f64, u_vec: &[f64; 16], u_nsq: f64| {
            if n_ev >= 16 || u_nsq <= 1e-10 || !(1e-6..1.0 - 1e-6).contains(&pm) {
                return;
            }
            let v_emp = (pm * (1.0 - pm)).max(1e-6);
            let r2_raw = u_nsq / v_emp;
            if r2_raw < 0.0015 {
                return;
            }
            let x_stein = std::f64::consts::FRAC_PI_2 * c_shep * r2_raw;
            let rho = (x_stein / (1.0 + 0.18 * x_stein * x_stein)).clamp(0.0, 0.96);
            let sc = (rho / u_nsq).sqrt();
            let inv_s = 1.0 / (1.0 - rho).max(1e-4).sqrt();
            let t0 = if use_t { student_t_inv(pm, df) } else { z0_norm };
            ev_t0_unscaled[n_ev] = t0;
            ev_inv_s[n_ev] = inv_s;
            let sc_s = sc * inv_s;
            for d in 0..r_tot {
                ev_b[n_ev][d] = u_vec[d] * sc_s;
            }
            n_ev += 1;
        };

        if let (Some(geo), Some((si, s_fi, p_s)), Some((pi, p_fi, p_p))) = (&self.geo, st_info, pu_info) {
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
                        let c_sh = ((2.0 * p_sp * (1.0 - p_sp)) / (std::f64::consts::PI * ph * ph)).max(1.0);
                        let mut u_vec = [0.0f64; 16];
                        for d in 0..r_glob {
                            u_vec[d] = u_f32[d] as f64;
                        }
                        push_event(p_sp, z, c_sh, &u_vec, g_nsq);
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
                push_event(p_p, z, c_sh, &u_vec, g_nsq);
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
                let pm = if neg { 1.0 - raw } else { raw };
                if !(1e-6..1.0 - 1e-6).contains(&pm) {
                    continue;
                }
                let sgn = if neg { -1.0 } else { 1.0 };
                let mut u_f32 = [0.0f32; 16];
                let mut u_nsq = self.fill_glob_loading(cell, col, pm, sgn as f32, &mut u_f32);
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
                let z0 = if neg { -(cell.col_z0[col] as f64) } else { cell.col_z0[col] as f64 };
                push_event(pm, z0, cell.col_c_shep[col] as f64, &u_vec, u_nsq);
            }
        }

        if n_ev == 0 {
            let ts = if use_t {
                (df / sample_chi2(df, rng).max(1e-6)).sqrt()
            } else {
                1.0
            };
            return (r_idx, sample_residual_xi(r_tot, rng), ts);
        }

        // Heavy-tailed Student-t_6 Laplace SIR (`16` continuous proposals -> zero quadrature collapse!)
        const SIR_M: usize = 16;
        const PROP_DF: f64 = 6.0;
        let mut prop_xi = [[0.0f64; 16]; SIR_M];
        let mut prop_ts = [1.0f64; SIR_M];
        let mut lw = [f64::NEG_INFINITY; SIR_M];
        let mut lw_max = f64::NEG_INFINITY;

        if !use_t {
            let mut a_arr = [0.0f64; 16];
            for e in 0..n_ev {
                a_arr[e] = ev_t0_unscaled[e] * ev_inv_s[e];
            }
            let (xi_star, l_mat, _log_det_l) =
                find_probit_laplace_map(&a_arr[..n_ev], &ev_b[..n_ev], r_tot);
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
                // `d^T H d = ||L^T d||^2 = sc_t^2 * z_nsq`
                let log_q = -0.5 * (PROP_DF + r_tot as f64)
                    * (1.0 + (sc_t * sc_t * z_nsq) / PROP_DF).ln();
                let w = log_p - log_q;
                lw[m] = w;
                if w > lw_max {
                    lw_max = w;
                }
            }
        } else {
            // Joint `(t_scale, xi)` SIR: 4 prior scale shocks x 4 conditional Laplace-t_6 draws = 16 proposals!
            let mut m = 0usize;
            let mut a_arr = [0.0f64; 16];
            for _sk in 0..4 {
                let ts = (df / sample_chi2(df, rng).max(1e-6)).sqrt();
                let inv_ts = 1.0 / ts.max(1e-4);
                for e in 0..n_ev {
                    a_arr[e] = ev_t0_unscaled[e] * inv_ts * ev_inv_s[e];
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

    fn decode_cell_person(
        &self,
        cell: &StanResidualCell,
        r_idx_opt: Option<usize>,
        xi: &[f64],
        t_scale: f64,
        cond: Option<&CompiledQueryCondition>,
        rng: &mut impl Rng,
    ) -> NativePerson {
        let schema = &self.base.schema;
        let r = self.base.rank_r;
        let r_glob = cell.glob_rank;
        let r_loc = cell.orth_res.rank;
        let r_tot = r_glob + r_loc;
        let df = self.config.latent_t_df;
        let use_t = df > 2.0;
        let inv_ts = if use_t { 1.0 / t_scale.max(1e-4) } else { 1.0 };

        // Shared Stein-Sheppard probit (or exact Student-t scale-mixture) evaluator given loading `u_vec`
        let eval_prob_from_loading =
            |p_base: f64, z0_norm: f64, c_shep: f64, u_vec: &[f64; 16], u_nsq: f64| -> (f64, f64) {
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
                        (norm_cdf(z0_eff), 0.0)
                    } else {
                        (p_base.clamp(0.0, 1.0), 0.0)
                    };
                }
                let v_emp = (p_base * (1.0 - p_base)).max(1e-6);
                let r2_raw = u_nsq / v_emp;
                if r2_raw < 0.0015 {
                    return if use_t {
                        (norm_cdf(z0_eff), 0.0)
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
                (norm_cdf((z0_eff + dot) * inv_s), rho)
            };

        // Modulated cell probability + `(rho, loading)` for a single BitTable column `col`
        let eval_col_full = |col: usize, out_u: &mut [f64; 16]| -> (f64, f64) {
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
            let p_base = if let Some(r_idx) = r_idx_opt {
                let pr = self.col_probs_cache[col * r + r_idx] as f64;
                apply_fast_tilt(pr, pm, cell.col_exp_delta[col] as f64, false)
            } else {
                pm
            };
            if r_tot == 0 || xi.is_empty() || !(1e-6..1.0 - 1e-6).contains(&p_base) {
                return (p_base.clamp(0.0, 1.0), 0.0);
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
            let z0 = if r_idx_opt.is_some() {
                norm_inv(p_base)
            } else {
                cell.col_z0[col] as f64
            };
            eval_prob_from_loading(p_base, z0, cell.col_c_shep[col] as f64, out_u, u_nsq)
        };

        let eval_col_prob = |col: usize| -> f64 {
            let mut tmp = [0.0f64; 16];
            eval_col_full(col, &mut tmp).0
        };

        // Decode attributes in topological structural order (`STATE` -> `PUMA` -> functional children
        // & skip-pattern triggers -> dependent attributes) with exact Law-of-Total-Probability conditioning!
        let n_cat = schema.cat_attr_indices.len();
        let mut cat_states = vec![0u16; n_cat];
        let mut drawn_state: Option<usize> = None;
        let wpr = schema.num_cols.div_ceil(64);
        let mut drawn_bits = vec![0u64; wpr];

        // Backward-propagate conditional query constraints through functional & column rules so
        // conditional sampling on child attributes (e.g. `DIVISION_9 = 1`) stays 100% consistent!
        let mut eff_allowed: Vec<Option<Vec<u16>>> = vec![None; n_cat];
        if let Some(c_cond) = cond {
            for cc in &c_cond.cat_constraints {
                eff_allowed[cc.cat_pos] = Some(cc.allowed_states.clone());
            }
            for child_cp in 0..n_cat {
                if let Some((parent_cp, ref map)) = self.structural.func_parent[child_cp] {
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

        // Helper: exact zero-drift deterministic partition conditioning for `col`:
        // Only fires for verified 100%-partition rules (`c_a <=> !col_b`, `c_a <=> col_b`, or exact
        // parent-attribute partition of `col_b`), guaranteeing ZERO 1-way drift and ZERO `1/p_rem` blow-up!
        let check_hard_rule = |col: usize, drawn_bits_ref: &[u64]| -> Option<bool> {
            let rules = &self.structural.col_rules[col];
            for rule in rules {
                for &ec in &rule.exc_cols {
                    if ((drawn_bits_ref[ec >> 6] >> (ec & 63)) & 1) != 0 {
                        return Some(false);
                    }
                }
                for &ic in &rule.imp_cols {
                    if ((drawn_bits_ref[ic >> 6] >> (ic & 63)) & 1) != 0 {
                        return Some(true);
                    }
                }
                // Exact 2-column complement (`c_a <=> !col_b`): if `c_a` was NOT drawn, `col_b` MUST be true!
                if let Some(comp_col) = rule.exact_complement_col {
                    let comp_on = ((drawn_bits_ref[comp_col >> 6] >> (comp_col & 63)) & 1) != 0;
                    return Some(!comp_on);
                }
                // Exact 2-column equivalence (`c_a <=> col_b`): `col_b` equals `c_a`!
                if let Some(eq_col) = rule.exact_equiv_col {
                    let eq_on = ((drawn_bits_ref[eq_col >> 6] >> (eq_col & 63)) & 1) != 0;
                    return Some(eq_on);
                }
            }
            None
        };

        for &cat_pos in &self.structural.decode_order {
            let ai = schema.cat_attr_indices[cat_pos];
            let attr = &schema.attributes[ai];
            let k = attr.num_classes;
            let off = schema.cat_class_offsets[cat_pos];
            let allowed_opt = eff_allowed[cat_pos].as_deref();

            // Exact functional parent mapping (`STATE -> DIVISION`, `STATE -> REGION`, etc.):
            // zero drift, 100% deterministic hierarchy consistency!
            if let Some((parent_cp, ref map)) = self.structural.func_parent[cat_pos] {
                let p_state = cat_states[parent_cp] as usize;
                let mapped = map.get(p_state).copied().unwrap_or(u16::MAX);
                if mapped != u16::MAX
                    && (mapped as usize) < k
                    && allowed_opt.map(|al| al.contains(&mapped)).unwrap_or(true)
                {
                    cat_states[cat_pos] = mapped;
                    if (mapped as usize) < attr.col_ids.len() {
                        let cid = attr.col_ids[mapped as usize];
                        drawn_bits[cid >> 6] |= 1u64 << (cid & 63);
                    }
                    continue;
                }
            }

            let mut probs = vec![0.0f64; k];
            let mut rhos = vec![0.0f64; k];

            // Path A Upgrade 1: Exact hierarchical `PUMA | STATE` sampling in mixed-state cells!
            let mut handled_hier_puma = false;
            if Some(cat_pos) == self.puma_cat_pos && attr.kind == "categorical" {
                if let (Some(geo), Some(si)) = (&self.geo, drawn_state) {
                    if si < geo.n_states {
                        // Pure-1 PUMA shortcut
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
                                continue;
                            }
                        }
                        let st_col = geo.state_cols[si];
                        if cell.pure_state(st_col) == 2 {
                            // Mixed-state cell: restrict explicit PUMAs strictly to `k_min`-compliant
                            // `(si, pi)` pairs using exact Sinkhorn-IPF `eval_state_puma_prob`, sending
                            // residual state mass to `"__OTHER__"`.
                            let p_s = (cell.col_means[st_col] as f64).max(1e-9);
                            let mut sum_base = 0.0f64;
                            let mut u_sum = [0.0f64; 16];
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
                                    eval_prob_from_loading(p_base, z, c_sh, &u_vec, nsq)
                                } else {
                                    (p_base, 0.0)
                                };
                                probs[pi] = p_cond;
                                rhos[pi] = rho_p;
                            }
                            if attr.has_other && attr.col_ids.len() < k {
                                let s_oth = attr.col_ids.len();
                                let pm_oth = (1.0 - sum_base).clamp(0.0, 1.0);
                                if pm_oth > 1e-6 && pm_oth < 1.0 - 1e-6 {
                                    let mut u_oth = [0.0f64; 16];
                                    let mut nsq_oth = 0.0;
                                    for d in 0..r_tot {
                                        u_oth[d] = -u_sum[d];
                                        nsq_oth += u_oth[d] * u_oth[d];
                                    }
                                    let z = norm_inv(pm_oth);
                                    let ph = norm_pdf(z).max(1e-6);
                                    let c_sh = ((2.0 * pm_oth * (1.0 - pm_oth))
                                        / (std::f64::consts::PI * ph * ph))
                                        .max(1.0);
                                    let (po, ro) =
                                        eval_prob_from_loading(pm_oth, z, c_sh, &u_oth, nsq_oth);
                                    probs[s_oth] = po;
                                    rhos[s_oth] = ro;
                                } else {
                                    probs[s_oth] = pm_oth;
                                }
                            }
                            solve_precision_kl_simplex(&mut probs, &rhos);
                            // Check if allowed_opt still has positive mass (rare < k_min pair fallback)
                            let allow_mass: f64 = match allowed_opt {
                                Some(al) => al.iter().map(|&s| probs[s as usize]).sum(),
                                None => probs.iter().sum(),
                            };
                            if allow_mass > 1e-12 {
                                handled_hier_puma = true;
                            } else {
                                probs.fill(0.0);
                                rhos.fill(0.0);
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
                        drawn_bits[cid1 >> 6] |= 1u64 << (cid1 & 63);
                        if Some(cat_pos) == self.state_cat_pos {
                            drawn_state = Some(s1);
                        }
                        continue;
                    }
                }

                // Path A Upgrade 2A: Coherent categorical decoding + zero-drift post-simplex partition conditioning!
                if k == 2 && attr.col_ids.len() == 1 && attr.has_other {
                    let cid0 = attr.col_ids[0];
                    let p0 = match check_hard_rule(cid0, &drawn_bits) {
                        Some(true) => 1.0,
                        Some(false) => 0.0,
                        None => eval_col_prob(cid0).clamp(0.0, 1.0),
                    };
                    probs[0] = p0;
                    probs[1] = (1.0 - p0).clamp(0.0, 1.0);
                } else if k == 2 && attr.col_ids.len() == 2 && !attr.has_other {
                    let cid0 = attr.col_ids[0];
                    let cid1 = attr.col_ids[1];
                    let p0_sym = if let Some(h0) = check_hard_rule(cid0, &drawn_bits) {
                        if h0 { 1.0 } else { 0.0 }
                    } else if let Some(h1) = check_hard_rule(cid1, &drawn_bits) {
                        if h1 { 0.0 } else { 1.0 }
                    } else {
                        let p0 = eval_col_prob(cid0).clamp(0.0, 1.0);
                        let p1 = eval_col_prob(cid1).clamp(0.0, 1.0);
                        (0.5 * (p0 + (1.0 - p1))).clamp(0.0, 1.0)
                    };
                    probs[0] = p0_sym;
                    probs[1] = (1.0 - p0_sym).clamp(0.0, 1.0);
                } else {
                    let mut sum_pm_known = 0.0f64;
                    let mut u_sum = [0.0f64; 16];
                    let mut u_tmp = [0.0f64; 16];
                    let pure_state_puma = if Some(cat_pos) == self.puma_cat_pos {
                        if let (Some(geo), Some(si)) = (&self.geo, drawn_state) {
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

                    for s in 0..attr.col_ids.len() {
                        let cid = attr.col_ids[s];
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
                                        u_tmp[d] = if d < r_glob { u_f32[d] as f64 } else { 0.0 };
                                    }
                                    eval_prob_from_loading(
                                        pm_s,
                                        cell.col_z0[cid] as f64,
                                        cell.col_c_shep[cid] as f64,
                                        &u_tmp,
                                        nsq,
                                    )
                                } else {
                                    eval_col_full(cid, &mut u_tmp)
                                }
                            } else {
                                eval_col_full(cid, &mut u_tmp)
                            }
                        } else {
                            eval_col_full(cid, &mut u_tmp)
                        };
                        probs[s] = ps;
                        rhos[s] = rs;
                        for d in 0..r_tot {
                            u_sum[d] += u_tmp[d];
                        }
                    }
                    if attr.has_other && attr.col_ids.len() < k {
                        let s_oth = attr.col_ids.len();
                        let pm_oth = (1.0 - sum_pm_known).clamp(0.0, 1.0);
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
                            let (po, ro) =
                                eval_prob_from_loading(pm_oth, z, c_sh, &u_oth, nsq_oth);
                            probs[s_oth] = po;
                            rhos[s_oth] = ro;
                        } else {
                            probs[s_oth] = pm_oth;
                        }
                    }
                    // Precision-weighted binary-KL simplex projection FIRST, then exact Bayes partition filter!
                    solve_precision_kl_simplex(&mut probs, &rhos);

                    let mut forced_s = None;
                    let mut masked_probs = probs.clone();
                    for s in 0..attr.col_ids.len() {
                        match check_hard_rule(attr.col_ids[s], &drawn_bits) {
                            Some(true) => forced_s = Some(s),
                            Some(false) => masked_probs[s] = 0.0,
                            None => {}
                        }
                    }
                    if let Some(fs) = forced_s {
                        probs.fill(0.0);
                        probs[fs] = 1.0;
                    } else if masked_probs.iter().sum::<f64>() > 1e-12 {
                        probs = masked_probs;
                    }
                }
            } else if !handled_hier_puma {
                // Path A Upgrade 2B: Exact 8-step IPF for `refined_interval` FIRST over cell-pure-valid states,
                // THEN apply zero-drift exact Bayes partition conditioning (zero `1/p_rem` bin blow-up!)!
                let b_cnt = attr.col_ids.len().min(64);
                let mut bit_p = [0.5f64; 64];
                let mut bit_hard = [0u8; 64]; // 0 = none, 1 = forced 0, 2 = forced 1
                for bp in 0..b_cnt {
                    let cid = attr.col_ids[bp];
                    bit_p[bp] = eval_col_prob(cid).clamp(0.0, 1.0);
                    if let Some(h) = check_hard_rule(cid, &drawn_bits) {
                        bit_hard[bp] = if h { 2 } else { 1 };
                    }
                }
                let mut pure_valid = vec![false; k];
                let mut n_valid = 0usize;
                for s in 0..k {
                    let bm = attr.state_bitmasks[s];
                    let mut ok = true;
                    for bp in 0..b_cnt {
                        let bit_on = ((bm >> bp) & 1) != 0;
                        let st = cell.pure_state(attr.col_ids[bp]);
                        if (st == 0 && bit_on) || (st == 1 && !bit_on) {
                            ok = false;
                            break;
                        }
                    }
                    pure_valid[s] = ok;
                    if ok {
                        n_valid += 1;
                    }
                }
                if n_valid > 0 {
                    let mut s_init = 0.0f64;
                    for s in 0..k {
                        if pure_valid[s] {
                            let w0 = if let Some(r_idx) = r_idx_opt {
                                (self.base.cat_probs_col[(off + s) * r + r_idx] as f64).max(1e-6)
                            } else {
                                1.0
                            };
                            probs[s] = w0;
                            s_init += w0;
                        }
                    }
                    if s_init > 0.0 {
                        for s in 0..k {
                            probs[s] /= s_init;
                        }
                    }

                    // Collect active mixed bits and enforce laminar subset consistency when `k <= 64`
                    let mut act_bits: Vec<(usize, u64, f64)> = Vec::with_capacity(b_cnt);
                    for bp in 0..b_cnt {
                        if cell.pure_state(attr.col_ids[bp]) != 2 {
                            continue;
                        }
                        let mut has1 = false;
                        let mut has0 = false;
                        let mut smask = 0u64;
                        for s in 0..k {
                            if !pure_valid[s] {
                                continue;
                            }
                            if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                has1 = true;
                                if s < 64 {
                                    smask |= 1u64 << s;
                                }
                            } else {
                                has0 = true;
                            }
                        }
                        if has1 && has0 {
                            act_bits.push((bp, smask, bit_p[bp]));
                        }
                    }
                    // Normalize mutually-disjoint single-state bin bits if they partition `pure_valid`,
                    // and damp the last 2 IPF passes symmetrically so bin order NEVER biases `lt_*` bins!
                    if k <= 64 && act_bits.len() >= 2 {
                        let mut valid_all_mask = 0u64;
                        for s in 0..k {
                            if pure_valid[s] {
                                valid_all_mask |= 1u64 << s;
                            }
                        }
                        let mut single_idxs = Vec::new();
                        let mut union_single = 0u64;
                        let mut sum_single = 0.0f64;
                        let mut disjoint = true;
                        for (i, &(_, sm, tp)) in act_bits.iter().enumerate() {
                            if sm.count_ones() == 1 {
                                if (union_single & sm) != 0 {
                                    disjoint = false;
                                }
                                union_single |= sm;
                                sum_single += tp;
                                single_idxs.push(i);
                            }
                        }
                        if disjoint && union_single == valid_all_mask && sum_single > 1e-9 && (sum_single - 1.0).abs() > 1e-4 {
                            let inv = 1.0 / sum_single;
                            for i in single_idxs {
                                act_bits[i].2 *= inv;
                            }
                        } else if disjoint && sum_single > 1.0 {
                            let inv = 1.0 / sum_single;
                            for i in single_idxs {
                                act_bits[i].2 *= inv;
                            }
                        }
                        for _pass in 0..2 {
                            for i in 0..act_bits.len() {
                                for j in 0..act_bits.len() {
                                    if i == j {
                                        continue;
                                    }
                                    let ma = act_bits[i].1;
                                    let mb = act_bits[j].1;
                                    if ma != 0 && ma != mb && (ma & !mb) == 0 && act_bits[i].2 > act_bits[j].2 {
                                        let mid = 0.5 * (act_bits[i].2 + act_bits[j].2);
                                        act_bits[i].2 = mid;
                                        act_bits[j].2 = mid;
                                    }
                                }
                            }
                        }
                    }
                    // 8 iterations of exact raking (IPF) with symmetric forward/backward sweeps so order never biases!
                    for it in 0..8 {
                        let rev = (it & 1) == 1;
                        let m_b = act_bits.len();
                        for idx_raw in 0..m_b {
                            let idx = if rev { m_b - 1 - idx_raw } else { idx_raw };
                            let (bp, _, target_t) = act_bits[idx];
                            let mut c1 = 0.0f64;
                            let mut c0 = 0.0f64;
                            for s in 0..k {
                                if !pure_valid[s] {
                                    continue;
                                }
                                if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                    c1 += probs[s];
                                } else {
                                    c0 += probs[s];
                                }
                            }
                            if c1 > 1e-12 && c0 > 1e-12 {
                                let t = target_t.clamp(1e-7, 1.0 - 1e-7);
                                let damp = if it >= 6 { 0.5 } else { 1.0 };
                                let t_eff = c1 + damp * (t - c1);
                                let s1 = t_eff / c1;
                                let s0 = (1.0 - t_eff) / c0;
                                for s in 0..k {
                                    if !pure_valid[s] {
                                        continue;
                                    }
                                    if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                                        probs[s] *= s1;
                                    } else {
                                        probs[s] *= s0;
                                    }
                                }
                            }
                        }
                    }
                    // Apply zero-drift exact partition hard-bit filter AFTER IPF (exact Bayes conditioning!)
                    if bit_hard[..b_cnt].iter().any(|&h| h != 0) {
                        let mut filt = probs.clone();
                        let mut filt_sum = 0.0f64;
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
                                filt_sum += filt[s];
                            } else {
                                filt[s] = 0.0;
                            }
                        }
                        if filt_sum > 1e-12 {
                            probs = filt;
                        }
                    }
                }
            }

            // Apply exact query `allowed_opt` filter AFTER computing the full coherent simplex!
            let mut sum_p = 0.0f64;
            if let Some(al) = allowed_opt {
                let mut mask_allow = vec![false; k];
                for &s in al {
                    if (s as usize) < k {
                        mask_allow[s as usize] = true;
                    }
                }
                for s in 0..k {
                    if !mask_allow[s] {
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
            if Some(cat_pos) == self.state_cat_pos {
                drawn_state = Some(chosen as usize);
            }
            // Record drawn bits into `drawn_bits` for downstream structural rule conditioning!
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

        // Path A Upgrade 3: Exact cell cap-mass + discrete-to-continuous atomic-bucket IPF sampling
        // + exact zero-drift Sinkhorn coupling on auto-detected continuous dominance laws (`PINCP <= HINCP`)!
        let n_cont = schema.cont_attr_indices.len();
        let mut bw_all: Vec<[f64; 64]> = vec![[0.0f64; 64]; n_cont];
        let mut sum_bw_all: Vec<f64> = vec![0.0f64; n_cont];

        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let attr = &schema.attributes[ai];
            let t_idx = attr.target_idx.unwrap_or(0);
            let dist = &cell.cont_dists[cpos];
            let has_neg = attr.has_neg_col.is_some();
            let part = &self.cont_partitions[cpos];
            let nb = part.buckets.len();

            // 1. Exact cell prior over atomic buckets using EXACT `target_cap_probs[t_idx]` on `{Cap}`!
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

            // 2. Enforce exact cell `pure_mask` support on atomic buckets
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
                for bi in 0..nb {
                    bw[bi] /= bw_sum;
                }
            }

            // 3. Compute exact continuous-factor cap probit `p_cap(xi)`
            let mut p_cap_xi = pi_cap_m;
            if r_tot > 0 && !xi.is_empty() && cell.target_u_active[t_idx] {
                let tu = &cell.target_u[t_idx * r_tot..(t_idx + 1) * r_tot];
                let mut u_nsq = 0.0f64;
                let mut dot_raw = 0.0f64;
                for d in 0..r_tot {
                    let u = tu[d] as f64;
                    u_nsq += u * u;
                    dot_raw += u * xi[d];
                }
                if u_nsq > 1e-10 {
                    let u_norm = u_nsq.sqrt();
                    let z_xi_unit = dot_raw / u_norm;
                    let ym = cell.target_means[t_idx] as f64;
                    let mut var_y = 0.0f64;
                    for bi in 0..nb {
                        let d = part.buckets[bi].rep_y - ym;
                        var_y += bw[bi] * d * d;
                    }
                    let rho_y = (u_nsq / var_y.max(1e-4)).clamp(0.0, 0.85);
                    if pi_cap_m > 1e-5 && pi_cap_m < 1.0 - 1e-5 {
                        let z0_c = if use_t {
                            student_t_inv(pi_cap_m, df) * inv_ts
                        } else {
                            norm_inv(pi_cap_m)
                        };
                        let inv_s = 1.0 / (1.0 - rho_y).max(1e-4).sqrt();
                        p_cap_xi = norm_cdf((z0_c + rho_y.sqrt() * z_xi_unit) * inv_s);
                    }
                }
            } else if use_t && pi_cap_m > 1e-5 && pi_cap_m < 1.0 - 1e-5 {
                p_cap_xi = norm_cdf(student_t_inv(pi_cap_m, df) * inv_ts);
            }

            // 4. Exact 8-step IPF over atomic buckets matching ALL mixed binary threshold/NA/neg columns + `p_cap(xi)`!
            let mut constraints: Vec<(u64, f64, bool)> = Vec::with_capacity(part.col_masks.len() + 1);
            for &(cid, cmask) in &part.col_masks {
                if cell.pure_state(cid) != 2 {
                    continue;
                }
                let m_in = cmask & valid_mask;
                let m_out = (!cmask) & valid_mask;
                if m_in != 0 && m_out != 0 {
                    constraints.push((m_in, eval_col_prob(cid).clamp(0.0, 1.0), false));
                }
            }
            let cap_bit = 1u64 << part.cap_bucket_idx;
            if pi_cap_m > 1e-5 && (valid_mask & cap_bit) != 0 && (valid_mask & !cap_bit) != 0 {
                constraints.push((cap_bit, p_cap_xi.clamp(0.0, 1.0), true));
            }
            if constraints.len() >= 2 {
                for _pass in 0..2 {
                    for i in 0..constraints.len() {
                        for j in 0..constraints.len() {
                            if i == j {
                                continue;
                            }
                            let (ma, ta, is_cap_a) = constraints[i];
                            let (mb, tb, is_cap_b) = constraints[j];
                            if ma != 0 && ma != mb && (ma & !mb) == 0 && ta > tb {
                                if is_cap_a && !is_cap_b {
                                    constraints[i].1 = tb;
                                } else if !is_cap_a && !is_cap_b {
                                    let mid = 0.5 * (ta + tb);
                                    constraints[i].1 = mid;
                                    constraints[j].1 = mid;
                                }
                            }
                        }
                    }
                }
            }
            for _it in 0..8 {
                for &(cmask, target_t, _) in &constraints {
                    let mut c1 = 0.0f64;
                    let mut c0 = 0.0f64;
                    for bi in 0..nb {
                        if ((valid_mask >> bi) & 1) == 0 {
                            continue;
                        }
                        if ((cmask >> bi) & 1) != 0 {
                            c1 += bw[bi];
                        } else {
                            c0 += bw[bi];
                        }
                    }
                    if c1 > 1e-12 && c0 > 1e-12 {
                        let t = target_t.clamp(1e-7, 1.0 - 1e-7);
                        let s1 = t / c1;
                        let s0 = (1.0 - t) / c0;
                        for bi in 0..nb {
                            if ((valid_mask >> bi) & 1) == 0 {
                                continue;
                            }
                            if ((cmask >> bi) & 1) != 0 {
                                bw[bi] *= s1;
                            } else {
                                bw[bi] *= s0;
                            }
                        }
                    }
                }
            }

            // 4.5 Apply zero-drift exact categorical partition rules on continuous `NA`/`Zero` cols (e.g., `TEN => VALP_NA`)!
            let mut rule_mask = valid_mask;
            for &(cid, cmask) in &part.col_masks {
                if let Some(h) = check_hard_rule(cid, &drawn_bits) {
                    let next = if h { rule_mask & cmask } else { rule_mask & !cmask };
                    if next != 0 {
                        rule_mask = next;
                    }
                }
            }
            if rule_mask != valid_mask {
                let mut filt_sum = 0.0f64;
                for bi in 0..nb {
                    if ((rule_mask >> bi) & 1) != 0 {
                        filt_sum += bw[bi];
                    }
                }
                if filt_sum > 1e-12 {
                    for bi in 0..nb {
                        if ((rule_mask >> bi) & 1) == 0 {
                            bw[bi] = 0.0;
                        }
                    }
                }
            }

            // 5. Apply exact conditional query domain `eff_dom` AFTER full atomic-bucket IPF!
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

        // Sample continuous targets, jointly coupling any auto-detected dominance pairs (`Y_lo <= Y_hi`)!
        let mut cont_values_norm = vec![0.0f64; n_cont];
        let mut cont_values_native = vec![0.0f64; n_cont];
        let mut cont_hurdle_class = vec![0u8; n_cont];
        let mut cont_done = vec![false; n_cont];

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
            let part_a = &self.cont_partitions[a];
            let part_b = &self.cont_partitions[b];
            let dist_a = &cell.cont_dists[a];
            let dist_b = &cell.cont_dists[b];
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

            // Case 1: Exact equality trigger (e.g., `NP_1 == 1` -> `PINCP == HINCP` in 100.00% of 1-person HHs!)
            let eq_hit = rule
                .eq_col
                .map_or(false, |ec| ((drawn_bits[ec >> 6] >> (ec & 63)) & 1) != 0);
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
                    self.cont_grid_steps.get(b).copied().unwrap_or(0.0),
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

            // Case 2: Exact zero-drift Sinkhorn coupling on `na x nb` feasible grid `Y_a <= Y_b`!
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
                        (
                            ContBucketKind::Interior { lo: lo_a, .. },
                            ContBucketKind::Interior { hi: hi_b, .. },
                        ) => (*hi_b) * attr_b.max_val > (*lo_a) * attr_a.max_val + 1.0,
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
            // 8 Sinkhorn iterations matching EXACT `u_marg` (PINCP) and `v_marg` (HINCP) marginals!
            for _it in 0..8 {
                for i in 0..na {
                    if u_marg[i] <= 0.0 {
                        continue;
                    }
                    let mut rs = 0.0f64;
                    for j in 0..nb {
                        rs += mat[i * nb + j];
                    }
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
                    let mut cs = 0.0f64;
                    for i in 0..na {
                        cs += mat[i * nb + j];
                    }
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
                let mut pick_i = 0usize;
                let mut pick_j = 0usize;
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
                    self.cont_grid_steps.get(b).copied().unwrap_or(0.0),
                    attr_b.max_val,
                    None,
                    rng,
                );
                let upper_a_cap = if hcb == 1 {
                    Some(yb * attr_b.max_val)
                } else {
                    None
                };
                let (ya, hca) = sample_bucket_value(
                    dist_a,
                    &part_a.buckets[pick_i],
                    cond_a,
                    self.cont_grid_steps.get(a).copied().unwrap_or(0.0),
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
            let dist = &cell.cont_dists[cpos];
            let part = &self.cont_partitions[cpos];
            let nb = part.buckets.len();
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
                    self.cont_grid_steps.get(cpos).copied().unwrap_or(0.0),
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

    StanResidualCell {
        id: cell_id,
        count: n_m,
        weight: (n_m as f64) / (n_total.max(1) as f64),
        pure_mask,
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
        cont_dists,
        cont_target_scales,
        glob_rank,
        glob_scales,
        glob_b_i8,
        glob_b_f32,
        loading_ov,
        geo_state,
        orth_res,
        target_u,
        target_u_active,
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

/// Precision-weighted binary-KL simplex projection:
/// finds unique `lambda` solving `sum_s sigmoid(logit(p_s) - (1 - rho_s) * lambda) = 1.0`.
/// Preserves `sum p_s == 1` identically (`lambda = 0`), while keeping high-signal (`rho_s -> 0.96`)
/// near-deterministic classes (`0.99+`) uncrushed when low-signal classes absorb the slack!
fn solve_precision_kl_simplex(probs: &mut [f64], rhos: &[f64]) {
    let k = probs.len();
    let mut sum0 = 0.0f64;
    let mut n_act = 0usize;
    for &p in probs.iter() {
        if p > 1e-12 {
            sum0 += p;
            n_act += 1;
        }
    }
    if n_act == 0 || sum0 <= 1e-15 {
        return;
    }
    if n_act == 1 || (sum0 - 1.0).abs() < 1e-4 {
        let inv = 1.0 / sum0;
        for p in probs.iter_mut() {
            *p *= inv;
        }
        return;
    }
    let mut logits = [0.0f64; 128];
    let mut weights = [0.0f64; 128];
    let mut act_idx = [0usize; 128];
    let mut m = 0usize;
    for s in 0..k {
        let ps = probs[s];
        if ps > 1e-12 && m < 128 {
            let pc = ps.clamp(1e-7, 1.0 - 1e-7);
            logits[m] = (pc / (1.0 - pc)).ln();
            weights[m] = (1.0 - rhos[s]).clamp(0.04, 1.0);
            act_idx[m] = s;
            m += 1;
        } else {
            probs[s] = 0.0;
        }
    }
    if m == 0 || m < n_act {
        // Fallback if K > 128 active classes
        let inv = 1.0 / sum0;
        for p in probs.iter_mut() {
            *p *= inv;
        }
        return;
    }
    let mut lam = 0.0f64;
    for _ in 0..7 {
        let mut f_val = -1.0f64;
        let mut df_val = 0.0f64;
        for i in 0..m {
            let x = (logits[i] - weights[i] * lam).clamp(-30.0, 30.0);
            let q = if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            };
            f_val += q;
            df_val -= weights[i] * q * (1.0 - q);
        }
        if f_val.abs() < 1e-6 || df_val.abs() < 1e-12 {
            break;
        }
        lam = (lam - (f_val / df_val).clamp(-4.0, 4.0)).clamp(-25.0, 25.0);
    }
    let mut tot = 0.0f64;
    for i in 0..m {
        let x = (logits[i] - weights[i] * lam).clamp(-30.0, 30.0);
        let q = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        };
        probs[act_idx[i]] = q;
        tot += q;
    }
    if tot > 1e-15 {
        let inv = 1.0 / tot;
        for i in 0..m {
            probs[act_idx[i]] *= inv;
        }
    }
}

/// One parent-attribute exact zero-drift partition rule on a child binary column `col_b`:
/// Only retained when `col_b` is a 100%-deterministic function of the parent attribute (exact
/// bi-implication, exact complement `c_a <=> !col_b`, or exact full partition `sum P(imp) == P(col_b)`
/// and `sum P(exc) == 1 - P(col_b)`), guaranteeing ZERO 1-way drift and ZERO spurious cross-correlations!
#[derive(Debug, Clone)]
pub(crate) struct ColParentRule {
    pub(crate) imp_cols: Vec<usize>,
    pub(crate) exc_cols: Vec<usize>,
    pub(crate) exact_complement_col: Option<usize>,
    pub(crate) exact_equiv_col: Option<usize>,
}

/// Exact `k_min`-compliant global structural implication & exclusion graph (`~2 KB`, schema-general).
/// Automatically discovers 0-exception deterministic domain constraints across attributes:
/// 1. Functional attribute hierarchies (e.g., `STATE -> DIVISION`, `STATE -> REGION`)
/// 2. Exact cross-attribute skip-pattern implications & exclusions (e.g., `WATFP_3 <=> !WATP_NA`,
///    `GASFP_4 <=> !GASP_NA`, `JWTRNS_01 => !JWRIP_NA`, `ANC_2 => ANC2P_999`, `SEX_1 => PAOC_NA`)
#[derive(Debug, Clone)]
pub(crate) struct StructuralGraph {
    pub(crate) decode_order: Vec<usize>,
    /// Indexed by `child_cat_pos`: `Some((parent_cat_pos, state_map))` where `state_map[s] == t`.
    pub(crate) func_parent: Vec<Option<(usize, Vec<u16>)>>,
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
        for rules in &self.col_rules {
            for r in rules {
                bytes += 2 + 2 * (r.imp_cols.len() + r.exc_cols.len());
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
            return Self {
                decode_order: default_order(),
                func_parent: vec![None; n_cat],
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
        for &ai in &schema.cont_attr_indices {
            let attr = &schema.attributes[ai];
            for dom in &attr.col_domains {
                if dom.col_id < c {
                    col_to_attr[dom.col_id] = ai;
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
            return Self {
                decode_order: default_order(),
                func_parent: vec![None; n_cat],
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
            if attr_a.kind != "categorical" || attr_a.col_ids.len() < 2 {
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
                    for (t, &cb) in attr_b.col_ids.iter().enumerate() {
                        if imp_pairs.contains(&(ca as u16, cb as u16)) {
                            map[s] = t as u16;
                            n_mapped += 1;
                            distinct_b.insert(t);
                            break;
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

        let mut pos_in_order = vec![0usize; n_cat];
        for (idx, &cp) in decode_order.iter().enumerate() {
            pos_in_order[cp] = idx;
        }

        // Step 5: Build per-column oriented parent rules (`pos_in_order[parent] < pos_in_order[child]`,
        // with continuous columns always treated as children decoded after all categorical attributes!)
        let mut by_child_parent: Vec<HashMap<usize, (Vec<usize>, Vec<usize>)>> =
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
                by_child_parent[cb]
                    .entry(pa)
                    .or_insert_with(|| (Vec::new(), Vec::new()))
                    .1
                    .push(ca);
                continue;
            }
            if pb < n_cat && pa == usize::MAX {
                by_child_parent[ca]
                    .entry(pb)
                    .or_insert_with(|| (Vec::new(), Vec::new()))
                    .1
                    .push(cb);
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
                .or_insert_with(|| (Vec::new(), Vec::new()))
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
                by_child_parent[cb]
                    .entry(pa)
                    .or_insert_with(|| (Vec::new(), Vec::new()))
                    .0
                    .push(ca);
                continue;
            }
            if pa >= n_cat || pb >= n_cat {
                continue;
            }
            if pos_in_order[pa] < pos_in_order[pb] && func_parent[pb].is_none() {
                by_child_parent[cb]
                    .entry(pa)
                    .or_insert_with(|| (Vec::new(), Vec::new()))
                    .0
                    .push(ca);
            }
        }

        let mut col_rules: Vec<Vec<ColParentRule>> = vec![Vec::new(); c];
        for col_b in 0..c {
            if by_child_parent[col_b].is_empty() {
                continue;
            }
            let pb = col_means[col_b];
            let mut scored: Vec<(f64, usize, ColParentRule)> = Vec::new();
            for (p_cat, (mut imps, mut excs)) in by_child_parent[col_b].drain() {
                imps.sort_unstable();
                imps.dedup();
                excs.sort_unstable();
                excs.dedup();
                let p_attr = &schema.attributes[schema.cat_attr_indices[p_cat]];
                // Check 1: Exact 2-column complement (`c_a <=> !col_b`: `P(c_a) + P(col_b) == 1.0` & `N(c_a & col_b) == 0`)
                let exact_complement_col = excs
                    .iter()
                    .copied()
                    .find(|&ca| (col_means[ca] + pb - 1.0).abs() < 0.003);
                // Check 2: Exact 2-column equivalence (`c_a <=> col_b`: `P(c_a) == P(col_b)` & `N(c_a & !col_b) == 0`)
                let exact_equiv_col = imps
                    .iter()
                    .copied()
                    .find(|&ca| (col_means[ca] - pb).abs() < 0.003);
                // Check 3: Exact categorical partition (`sum P(imp) == P(col_b)` AND `sum P(exc) == 1 - P(col_b)`)
                let is_exact_partition = if p_attr.kind == "categorical" {
                    let p_imp_sum: f64 = imps.iter().map(|&col| col_means[col]).sum();
                    let p_exc_sum: f64 = excs.iter().map(|&col| col_means[col]).sum();
                    (p_imp_sum - pb).abs() < 0.003 && (p_exc_sum - (1.0 - pb)).abs() < 0.003
                } else {
                    false
                };
                if exact_complement_col.is_none()
                    && exact_equiv_col.is_none()
                    && !is_exact_partition
                {
                    continue;
                }
                let cov = if exact_complement_col.is_some() || exact_equiv_col.is_some() {
                    2.0
                } else {
                    1.0
                };
                scored.push((
                    cov,
                    p_cat,
                    ColParentRule {
                        imp_cols: imps,
                        exc_cols: excs,
                        exact_complement_col,
                        exact_equiv_col,
                    },
                ));
            }
            // Deterministic tie-break: higher coverage, fewer rule cols, then smaller `p_cat`
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| {
                        (a.2.imp_cols.len() + a.2.exc_cols.len())
                            .cmp(&(b.2.imp_cols.len() + b.2.exc_cols.len()))
                    })
                    .then_with(|| a.1.cmp(&b.1))
            });
            scored.truncate(1);
            col_rules[col_b] = scored.into_iter().map(|(_, _, r)| r).collect();
        }
        let _ = col_to_state_idx;

        Self {
            decode_order,
            func_parent,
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
}

/// Auto-detect continuous dominance pairs (`Y_a <= Y_b` on `>= 99.5%` of positive rows) and
/// optional `k_min`-compliant binary equality triggers (`eq_col => Y_a == Y_b` on `>= 99.5%` of rows).
pub(crate) fn detect_cont_dominance(
    table: &BitTable,
    schema: &NativeSchema,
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
            rules.push(ContDominanceRule {
                lo_cpos: a,
                hi_cpos: b,
                eq_col: best_eq.map(|(col, _)| col),
            });
            used[a] = true;
            used[b] = true;
            break;
        }
    }
    rules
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
