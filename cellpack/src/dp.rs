//! Provable End-to-End Differential Privacy (Replace-One $\mu$-GDP / $\rho$-zCDP) for CellPack Tier 6C.
//!
//! Every data-touching step in `DP-Tier6C` goes exclusively through [`DpBudgetLedger`], which
//! registers pure Gaussian mechanisms with proved replace-one $L_2$ sensitivities $\Delta_2$
//! and enforces $\sum_k \rho_k \le \rho_{\text{target}}$ with zero unbudgeted reads:
//!
//! - **Exact adaptive composition of Gaussian mechanisms (Dong, Roth & Su 2022, Theorem 2.7):**
//!   If mechanism $k$ adds $\mathcal{N}(0, \sigma_k^2 I)$ to a query with replace-one $L_2$
//!   sensitivity $\Delta_{2, k}$, it satisfies $\mu_k$-GDP with $\mu_k = \Delta_{2, k} / \sigma_k$
//!   and $\rho_k$-zCDP with $\rho_k = \mu_k^2 / 2$. Adaptive composition across $J$ mechanisms is
//!   **exact** $\mu$-GDP with $\mu = \sqrt{\sum_k \mu_k^2} = \sqrt{2 \sum_k \rho_k}$, converting
//!   tightly to $(\varepsilon, \delta)$-DP via $\delta_{\text{GDP}}(\mu, \varepsilon) =
//!   \Phi(-\varepsilon/\mu + \mu/2) - e^\varepsilon \Phi(-\varepsilon/\mu - \mu/2)$ (and we also
//!   report the conservative Bun-Steinke / Canonne-Kamath-Steinke zCDP $(\varepsilon, \delta)$ bound).
//! - **Exact replace-one parallel composition lemmas:**
//!   1. *Non-negative bounded vectors* $g(x) \in \mathbb{R}_{\ge 0}^d$, $\|g(x)\|_2 \le R$:
//!      across any disjoint partition $S_1, \dots, S_M$, replacing one record changes at most two
//!      cells (or two entries within one cell) with $\|v - v'\|_2 \le \sqrt{2} R$.
//!   2. *Signed bounded vectors* $u(x) \in \mathbb{R}^d$, $\|u(x)\|_2 \le R$:
//!      replacing one record within one cell gives $\|u - u'\|_2 \le 2 R$.
//!   3. *Analyze-Gauss symmetric outer products (GOE isometry)* $u(x) u(x)^T$, $\|u(x)\|_2 \le R$:
//!      for any $u, v$ with $\|u\|_2, \|v\|_2 \le R$,
//!      $\|u u^T - v v^T\|_F^2 = \|u\|_2^4 + \|v\|_2^4 - 2 (u^T v)^2 \le 2 R^4$ (and cross-cell
//!      $\|u u^T\|_F^2 + \|v v^T\|_F^2 \le 2 R^4$). Adding $\mathcal{N}(0, \sigma^2)$ to diagonals
//!      and $\mathcal{N}(0, \sigma^2/2)$ to mirrored off-diagonals $i < j$ is isometric to
//!      $\mathcal{N}(0, \sigma^2 I)$ in $\mathrm{vec}_{\text{upper}}$ with exact replace-one
//!      $\Delta_2 = \sqrt{2} R^2$ ($\sigma = R^2 / \sqrt{\rho}$).

use std::collections::HashMap;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dataset::BitTable;
use crate::native_schema::{NativeSchema, box_muller, erfcx_f64};
use crate::sketch::jacobi_symmetric_eigen;

/// Exact Dong-Roth-Su (2022) Gaussian DP privacy curve $\delta(\mu, \varepsilon)$ evaluated without
/// overflow or cancellation via `erfcx_f64`.
#[inline]
pub fn gdp_delta(mu: f64, eps: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    if eps < 0.0 {
        return 1.0;
    }
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let a = eps / mu - 0.5 * mu;
    let b = eps / mu + 0.5 * mu;
    if a >= 0.0 {
        let ea = (-0.5 * a * a).exp();
        let diff = (erfcx_f64(a * inv_s2) - erfcx_f64(b * inv_s2)).max(0.0);
        (0.5 * ea * diff).clamp(0.0, 1.0)
    } else {
        let ea = (-0.5 * a * a).exp();
        let sum = erfcx_f64((-a) * inv_s2) + erfcx_f64(b * inv_s2);
        (1.0 - 0.5 * ea * sum).clamp(0.0, 1.0)
    }
}

/// Invert `gdp_delta(mu, eps) == delta` to machine precision (`< 1e-12`) to get the exact largest
/// $\mu$-GDP budget achieving $(\varepsilon, \delta)$-DP.
pub fn mu_for_eps_delta(eps: f64, delta: f64) -> f64 {
    assert!(eps > 0.0 && delta > 0.0 && delta < 1.0, "invalid (eps={eps}, delta={delta})");
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    while gdp_delta(hi, eps) < delta && hi < 1e4 {
        hi *= 2.0;
    }
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if gdp_delta(mid, eps) <= delta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Invert `gdp_delta(mu, eps) == delta` for $\varepsilon$ given fixed $\mu$ and $\delta$.
pub fn gdp_eps_for_mu_delta(mu: f64, delta: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    let mut lo = 0.0f64;
    let mut hi = mu * mu + 2.0 * mu * (1.0 / delta).ln().sqrt() + 2.0;
    while gdp_delta(mu, hi) > delta && hi < 1e6 {
        hi *= 2.0;
    }
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if gdp_delta(mu, mid) > delta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Classic Bun & Steinke (2016) Lemma 3.5 conversion from $\rho$-zCDP to $(\varepsilon, \delta)$-DP.
#[inline]
pub fn zcdp_eps_bun_steinke(rho: f64, delta: f64) -> f64 {
    if rho <= 0.0 {
        return 0.0;
    }
    rho + 2.0 * (rho * (1.0 / delta).ln()).sqrt()
}

/// Exact inverse of Bun-Steinke: largest $\rho$-zCDP budget whose Bun-Steinke bound is $\le \varepsilon$.
#[inline]
pub fn rho_for_zcdp_bun_steinke(eps: f64, delta: f64) -> f64 {
    let l = (1.0 / delta).ln();
    let s = (eps + l).sqrt() - l.sqrt();
    s * s
}

/// Tight Canonne-Kamath-Steinke (2020) Proposition 12 conversion from $\rho$-zCDP to $(\varepsilon, \delta)$-DP
/// via exact 1-D convex optimization over $\alpha > 1$.
pub fn zcdp_eps_cks2020(rho: f64, delta: f64) -> f64 {
    if rho <= 0.0 {
        return 0.0;
    }
    let bs_eps = zcdp_eps_bun_steinke(rho, delta);
    let ln_d = delta.ln();
    let eval_bound = |alpha: f64| -> f64 {
        let am1 = alpha - 1.0;
        let term = (am1.ln() - alpha * (1.0 - 1.0 / alpha).ln() + ln_d) / am1;
        alpha * rho - term
    };
    // Ternary / golden-section search in log(alpha - 1) over [-10, 14]
    let mut lo = -10.0f64;
    let mut hi = 14.0f64;
    let phi = 0.618_033_988_749_894_9f64;
    for _ in 0..80 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        let v1 = eval_bound(1.0 + m1.exp());
        let v2 = eval_bound(1.0 + m2.exp());
        if v1 < v2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let best = eval_bound(1.0 + (0.5 * (lo + hi)).exp());
    best.min(bs_eps).max(0.0)
}

/// Choice of accounting curve used to calibrate total $\rho = \mu^2 / 2$ from $(\varepsilon, \delta)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpAccountingMode {
    /// Exact $\mu$-GDP (Dong, Roth & Su 2022) — strictly exact because every ledger entry is pure Gaussian.
    ExactGaussianDp,
    /// Conservative Bun-Steinke zCDP bound $\rho + 2\sqrt{\rho \ln(1/\delta)} \le \varepsilon$.
    ConservativeZcdp,
}

/// Budget allocation shares across the 8 end-to-end DP mechanisms (must sum to `1.0`).
#[derive(Debug, Clone, Copy)]
pub struct DpBudgetSplit {
    pub global_1way: f64,
    pub global_gram: f64,
    pub tree_partition: f64,
    pub cell_1way_coarse: f64,
    pub cell_1way_leaf: f64,
    pub cell_cov_cont: f64,
    pub geo_layer: f64,
    pub cont_heaps: f64,
    pub structural_tables: f64,
}

impl Default for DpBudgetSplit {
    fn default() -> Self {
        Self {
            global_1way: 0.04,
            global_gram: 0.13,
            tree_partition: 0.07,
            cell_1way_coarse: 0.08,
            cell_1way_leaf: 0.23,
            cell_cov_cont: 0.17,
            geo_layer: 0.17,
            cont_heaps: 0.03,
            structural_tables: 0.08,
        }
    }
}

impl DpBudgetSplit {
    pub fn normalized(self) -> Self {
        let s = self.global_1way
            + self.global_gram
            + self.tree_partition
            + self.cell_1way_coarse
            + self.cell_1way_leaf
            + self.cell_cov_cont
            + self.geo_layer
            + self.cont_heaps
            + self.structural_tables;
        assert!(s > 0.0, "DpBudgetSplit sum must be positive");
        let inv = 1.0 / s;
        Self {
            global_1way: self.global_1way * inv,
            global_gram: self.global_gram * inv,
            tree_partition: self.tree_partition * inv,
            cell_1way_coarse: self.cell_1way_coarse * inv,
            cell_1way_leaf: self.cell_1way_leaf * inv,
            cell_cov_cont: self.cell_cov_cont * inv,
            geo_layer: self.geo_layer * inv,
            cont_heaps: self.cont_heaps * inv,
            structural_tables: self.structural_tables * inv,
        }
    }
}

/// Top-level configuration for Provably Differentially Private Tier 6C (`DP-Tier6C`).
#[derive(Debug, Clone, Copy)]
pub struct DpTier6Config {
    /// Target $(\varepsilon, \delta)$ privacy parameter $\varepsilon > 0$ (replace-one DP).
    pub epsilon: f64,
    /// Target failure probability $\delta$ (default `1e-6`).
    pub delta: f64,
    /// Accounting curve used to map $(\varepsilon, \delta) \to \rho_{\text{target}}$.
    pub accounting: DpAccountingMode,
    /// Minimum noisy cell / PUMA / heap count floor (enforced `>= 50`).
    pub k_min: usize,
    /// Maximum DP tree depth (`2^max_depth` upper bound on leaf count, default `12` -> up to `4,096` cells).
    pub max_tree_depth: usize,
    /// Depth of the intermediate coarse-parent level used for James-Stein shrinkage (`0` = auto).
    pub coarse_parent_depth: usize,
    /// Global subspace dimension $K$ extracted from DP Analyze-Gauss Gram matrix (`64..=128`).
    pub stan_subspace_dim: usize,
    /// Per-cell latent factor rank $r_{\text{glob}}$ (`6..=8`).
    pub glob_res_rank: usize,
    /// Projected cell covariance dimension $K_c \le K$ (smaller $K_c$ reduces GOE spectral noise!).
    pub cell_cov_dim: usize,
    /// Maximum number of direct `(STATE, PUMA)` columns in DP geography layer (`0..=480`).
    pub geo_puma_logit_rank: usize,
    /// Enable DP Stan BYM2/ICAR geography layer.
    pub enable_bym2_geo: bool,
    /// Budget split across mechanisms.
    pub split: DpBudgetSplit,
    /// Deterministic PRNG seed for reproducible DP noise generation.
    pub seed: u64,
}

impl Default for DpTier6Config {
    fn default() -> Self {
        Self {
            epsilon: 4.0,
            delta: 1e-6,
            accounting: DpAccountingMode::ExactGaussianDp,
            k_min: 50,
            max_tree_depth: 10,
            coarse_parent_depth: 6,
            stan_subspace_dim: 128,
            glob_res_rank: 12,
            cell_cov_dim: 32,
            geo_puma_logit_rank: 8,
            enable_bym2_geo: true,
            split: DpBudgetSplit::default(),
            seed: 2026_0501,
        }
    }
}

/// Single audited Gaussian mechanism entry in [`DpBudgetLedger`].
#[derive(Debug, Clone)]
pub struct DpLedgerEntry {
    pub name: String,
    pub sensitivity_l2: f64,
    pub sigma: f64,
    pub rho: f64,
    pub mu: f64,
    pub note: String,
}

/// Immutable post-build DP privacy certificate attached to a DP Tier 6C table.
#[derive(Debug, Clone)]
pub struct DpAuditSummary {
    pub target_epsilon: f64,
    pub delta: f64,
    pub accounting: DpAccountingMode,
    pub k_min_floor: usize,
    pub total_rho: f64,
    pub total_mu: f64,
    pub certified_eps_gdp: f64,
    pub certified_eps_zcdp_cks: f64,
    pub certified_eps_zcdp_bs: f64,
    pub leaf_count_sigma: f64,
    pub leaf_1way_sigma: f64,
    pub geo_state_sigma: f64,
    pub geo_puma_sigma: f64,
    pub entries: Vec<DpLedgerEntry>,
}

/// Strict replace-one $\mu$-GDP / $\rho$-zCDP budget ledger.
/// Refuses any allocation that would exceed `target_rho`, guaranteeing zero budget overspend.
#[derive(Debug, Clone)]
pub struct DpBudgetLedger {
    pub target_epsilon: f64,
    pub delta: f64,
    pub accounting: DpAccountingMode,
    pub target_rho: f64,
    pub spent_rho: f64,
    pub entries: Vec<DpLedgerEntry>,
}

impl DpBudgetLedger {
    pub fn new(epsilon: f64, delta: f64, accounting: DpAccountingMode) -> Result<Self, String> {
        if !(epsilon > 0.0 && epsilon.is_finite()) {
            return Err(format!("DP epsilon must be positive and finite, got {epsilon}"));
        }
        if !(delta > 0.0 && delta < 1.0 && delta.is_finite()) {
            return Err(format!("DP delta must be in (0, 1), got {delta}"));
        }
        let target_rho = match accounting {
            DpAccountingMode::ExactGaussianDp => {
                let mu = mu_for_eps_delta(epsilon, delta);
                0.5 * mu * mu
            }
            DpAccountingMode::ConservativeZcdp => rho_for_zcdp_bun_steinke(epsilon, delta),
        };
        Ok(Self {
            target_epsilon: epsilon,
            delta,
            accounting,
            target_rho,
            spent_rho: 0.0,
            entries: Vec::new(),
        })
    }

    /// Allocate a Gaussian mechanism with exact replace-one $L_2$ sensitivity `sensitivity_l2`
    /// consuming `rho_alloc` zCDP budget, returning the exact required noise standard deviation
    /// $\sigma = \Delta_2 / \sqrt{2 \rho_{\text{alloc}}}$.
    pub fn allocate_gaussian(
        &mut self,
        name: impl Into<String>,
        sensitivity_l2: f64,
        rho_alloc: f64,
        note: impl Into<String>,
    ) -> Result<f64, String> {
        if !(sensitivity_l2 > 0.0 && sensitivity_l2.is_finite()) {
            return Err(format!("invalid sensitivity_l2={sensitivity_l2}"));
        }
        if !(rho_alloc > 0.0 && rho_alloc.is_finite()) {
            return Err(format!("invalid rho_alloc={rho_alloc}"));
        }
        let next_rho = self.spent_rho + rho_alloc;
        if next_rho > self.target_rho * (1.0 + 1e-9) {
            return Err(format!(
                "DP budget exceeded: spent {:.8} + alloc {:.8} > target {:.8}",
                self.spent_rho, rho_alloc, self.target_rho
            ));
        }
        let sigma = sensitivity_l2 / (2.0 * rho_alloc).sqrt();
        let actual_rho = (sensitivity_l2 * sensitivity_l2) / (2.0 * sigma * sigma);
        self.spent_rho += actual_rho;
        self.entries.push(DpLedgerEntry {
            name: name.into(),
            sensitivity_l2,
            sigma,
            rho: actual_rho,
            mu: (2.0 * actual_rho).sqrt(),
            note: note.into(),
        });
        Ok(sigma)
    }

    pub fn finalize(
        &self,
        k_min_floor: usize,
        leaf_count_sigma: f64,
        leaf_1way_sigma: f64,
        geo_state_sigma: f64,
        geo_puma_sigma: f64,
    ) -> DpAuditSummary {
        let total_rho = self.spent_rho;
        let total_mu = (2.0 * total_rho).sqrt();
        DpAuditSummary {
            target_epsilon: self.target_epsilon,
            delta: self.delta,
            accounting: self.accounting,
            k_min_floor,
            total_rho,
            total_mu,
            certified_eps_gdp: gdp_eps_for_mu_delta(total_mu, self.delta),
            certified_eps_zcdp_cks: zcdp_eps_cks2020(total_rho, self.delta),
            certified_eps_zcdp_bs: zcdp_eps_bun_steinke(total_rho, self.delta),
            leaf_count_sigma,
            leaf_1way_sigma,
            geo_state_sigma,
            geo_puma_sigma,
            entries: self.entries.clone(),
        }
    }
}

/// Add i.i.d. $\mathcal{N}(0, \sigma^2)$ noise to every element of `vals`.
#[inline]
pub fn add_gaussian_noise_vec(vals: &mut [f64], sigma: f64, rng: &mut impl Rng) {
    if sigma <= 0.0 {
        return;
    }
    for v in vals.iter_mut() {
        *v += sigma * box_muller(rng);
    }
}

/// Add exact isometric GOE Gaussian noise to a symmetric `dim × dim` matrix stored row-major:
/// diagonal entries get $\mathcal{N}(0, \sigma^2)$, and each mirrored off-diagonal pair `(i, j)` / `(j, i)`
/// ($i < j$) gets $\mathcal{N}(0, \sigma^2 / 2)$.
///
/// Exact replace-one DP guarantee: for any outer-product sum $\sum_i u_i u_i^T$ with $\|u_i\|_2 \le R$,
/// $\|\mathrm{vec}_{\text{upper}}(G(D)) - \mathrm{vec}_{\text{upper}}(G(D'))\|_2 = \|G(D) - G(D')\|_F \le \sqrt{2} R^2$,
/// so `sigma = (sqrt(2) * R^2) / sqrt(2 * rho) = R^2 / sqrt(rho)` gives exact $\rho$-zCDP / $\mu$-GDP!
pub fn add_goe_noise_sym(mat: &mut [f64], dim: usize, sigma_diag: f64, rng: &mut impl Rng) {
    assert_eq!(mat.len(), dim * dim);
    if sigma_diag <= 0.0 {
        return;
    }
    let sigma_off = sigma_diag * std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..dim {
        mat[i * dim + i] += sigma_diag * box_muller(rng);
        for j in (i + 1)..dim {
            let z = sigma_off * box_muller(rng);
            mat[i * dim + j] += z;
            mat[j * dim + i] += z;
        }
    }
}

/// Exact empirical-Bayes / James-Stein shrinkage of a noisy leaf proportion toward a lower-noise
/// parent proportion given known DP Gaussian noise variance `noise_var` and estimated excess signal
/// variance `signal_var`. Pure post-processing (zero privacy cost).
#[inline]
pub fn james_stein_shrink(leaf_p: f64, parent_p: f64, noise_var: f64, signal_var: f64) -> f64 {
    let denom = signal_var.max(0.0) + noise_var.max(1e-12);
    let w = (signal_var.max(0.0) / denom).clamp(0.0, 1.0);
    (parent_p + w * (leaf_p - parent_p)).clamp(0.0, 1.0)
}

/// Public US Census Bureau FIPS -> (DIVISION, REGION) lookup (`1..=9` division, `1..=4` region).
/// 100% public government geography (zero privacy cost!).
pub fn public_us_state_to_div_reg(fips: &str) -> Option<(&'static str, &'static str)> {
    match fips {
        // Division 1 (New England), Region 1 (Northeast)
        "09" | "23" | "25" | "33" | "44" | "50" => Some(("1", "1")),
        // Division 2 (Middle Atlantic), Region 1 (Northeast)
        "34" | "36" | "42" => Some(("2", "1")),
        // Division 3 (East North Central), Region 2 (Midwest)
        "17" | "18" | "26" | "39" | "55" => Some(("3", "2")),
        // Division 4 (West North Central), Region 2 (Midwest)
        "19" | "20" | "27" | "29" | "31" | "38" | "46" => Some(("4", "2")),
        // Division 5 (South Atlantic), Region 3 (South)
        "10" | "11" | "12" | "13" | "24" | "37" | "45" | "51" | "54" => Some(("5", "3")),
        // Division 6 (East South Central), Region 3 (South)
        "01" | "21" | "28" | "47" => Some(("6", "3")),
        // Division 7 (West South Central), Region 3 (South)
        "05" | "22" | "40" | "48" => Some(("7", "3")),
        // Division 8 (Mountain), Region 4 (West)
        "04" | "08" | "16" | "30" | "32" | "35" | "49" | "56" => Some(("8", "4")),
        // Division 9 (Pacific), Region 4 (West)
        "02" | "06" | "15" | "41" | "53" => Some(("9", "4")),
        _ => None,
    }
}

/// Public disjoint atomic attribute decomposition derived purely from `NativeSchema` (zero data reads).
/// Every record belongs to at most ONE atomic state per measured attribute, cutting replace-one $L_2$
/// sensitivity from overlapping binary columns (`~160+`) down to exact weighted atomic attributes!
#[derive(Debug, Clone)]
pub struct PublicAtomicSchema {
    /// Measured categorical/refined_interval `cat_pos` indices (excludes public deterministic `DIVISION`/`REGION` when `STATE` exists).
    pub measured_cat_pos: Vec<usize>,
    /// Offset of each measured categorical attribute in the flat atomic count vector.
    pub cat_offsets: Vec<usize>,
    /// Number of atomic states for each measured categorical attribute.
    pub cat_ks: Vec<usize>,
    /// Per-attribute sensitivity weight $w_a > 0$ for cell-level 1-way measurements (`1.0` for uniform).
    pub cat_weights: Vec<f64>,
    /// Continuous attribute bucket offsets (appended after measured categoricals).
    pub cont_offsets: Vec<usize>,
    pub cont_nbs: Vec<usize>,
    pub cont_weights: Vec<f64>,
    /// Total length of the flat atomic count vector.
    pub total_states: usize,
    /// Exact replace-one $L_2$ sensitivity $\sqrt{2 \sum_a w_a^2}$ for weighted atomic counts.
    pub weighted_l2_sens: f64,
    /// Exact replace-one $L_2$ sensitivity $\sqrt{2 A_{\text{measured}}}$ for unweighted atomic counts.
    pub uniform_l2_sens: f64,
    /// Public `STATE -> DIVISION` and `STATE -> REGION` deterministic maps (`(child_cat_pos, parent_cat_pos, map)`).
    pub public_geo_func_maps: Vec<(usize, usize, Vec<u16>)>,
    /// Fast lookup: for each `cat_pos` in `0..n_cat`, `Some(slot)` in `measured_cat_pos` or `None` if derived.
    pub cat_pos_to_slot: Vec<Option<usize>>,
}

impl PublicAtomicSchema {
    /// Construct purely from public `NativeSchema` and public `cont_nbs` (bucket counts per continuous target).
    pub fn build(schema: &NativeSchema, cont_nbs: &[usize]) -> Self {
        let n_cat = schema.cat_attr_indices.len();
        let state_cp = schema.find_cat_attr_pos("STATE");
        let mut public_geo_func_maps: Vec<(usize, usize, Vec<u16>)> = Vec::new();
        let mut derived_cat = vec![false; n_cat];

        if let Some(sp) = state_cp {
            let s_attr = &schema.attributes[schema.cat_attr_indices[sp]];
            for (target_name, want_div) in [("DIVISION", true), ("REGION", false)] {
                if let Some(ch_cp) = schema.find_cat_attr_pos(target_name) {
                    let ch_attr = &schema.attributes[schema.cat_attr_indices[ch_cp]];
                    if ch_attr.kind == "categorical" {
                        let mut map = vec![u16::MAX; s_attr.num_classes];
                        let mut all_mapped = true;
                        for (s_idx, lbl) in s_attr.value_labels.iter().enumerate() {
                            if let Some((div_v, reg_v)) = public_us_state_to_div_reg(lbl.as_str()) {
                                let want = if want_div { div_v } else { reg_v };
                                if let Some(ch_s) =
                                    ch_attr.value_labels.iter().position(|v| v == want)
                                {
                                    map[s_idx] = ch_s as u16;
                                } else {
                                    all_mapped = false;
                                }
                            } else {
                                all_mapped = false;
                            }
                        }
                        if all_mapped && !s_attr.value_labels.is_empty() {
                            public_geo_func_maps.push((ch_cp, sp, map));
                            derived_cat[ch_cp] = true;
                        }
                    }
                }
            }
        }

        let mut measured_cat_pos = Vec::with_capacity(n_cat);
        let mut cat_offsets = Vec::with_capacity(n_cat);
        let mut cat_ks = Vec::with_capacity(n_cat);
        let mut cat_weights = Vec::with_capacity(n_cat);
        let mut cat_pos_to_slot = vec![None; n_cat];
        let mut total_states = 0usize;

        // Public schema-only importance weights (higher precision for core demographic/housing/geo
        // attributes, lower cell-level weight for ultra-high-cardinality tail codes like PUMA/ANC1P/OCCP
        // whose fine structure is already captured by DP global marginals & BYM2 geography!).
        for cp in 0..n_cat {
            if derived_cat[cp] {
                continue;
            }
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            let k = attr.num_classes.max(1);
            let slot = measured_cat_pos.len();
            cat_pos_to_slot[cp] = Some(slot);
            measured_cat_pos.push(cp);
            cat_offsets.push(total_states);
            cat_ks.push(k);
            let w = if attr.name == "PUMA" {
                0.20
            } else if attr.name == "STATE" {
                1.35
            } else if k <= 8 {
                1.10
            } else if k <= 20 {
                0.90
            } else {
                0.55
            };
            cat_weights.push(w);
            total_states += k;
        }

        let n_cont = cont_nbs.len();
        let mut cont_offsets = Vec::with_capacity(n_cont);
        let mut cont_weights = Vec::with_capacity(n_cont);
        for &nb in cont_nbs {
            cont_offsets.push(total_states);
            cont_weights.push(1.40);
            total_states += nb.max(1);
        }

        let sum_w2: f64 = cat_weights.iter().map(|w| w * w).sum::<f64>()
            + cont_weights.iter().map(|w| w * w).sum::<f64>();
        let n_attrs_meas = measured_cat_pos.len() + n_cont;

        Self {
            measured_cat_pos,
            cat_offsets,
            cat_ks,
            cat_weights,
            cont_offsets,
            cont_nbs: cont_nbs.to_vec(),
            cont_weights,
            total_states,
            weighted_l2_sens: (2.0 * sum_w2).sqrt(),
            uniform_l2_sens: (2.0 * (n_attrs_meas.max(1) as f64)).sqrt(),
            public_geo_func_maps,
            cat_pos_to_slot,
        }
    }

    /// Reconstruct ALL `C = schema.num_cols` binary column probabilities from normalized atomic state
    /// probabilities (`len == total_states`) via pure post-processing (exact conservation!).
    pub fn atomic_probs_to_col_means(
        &self,
        schema: &NativeSchema,
        cont_col_masks: &[Vec<(usize, u64)>],
        atomic_p: &[f64],
        out_col_means: &mut [f32],
    ) {
        let c = schema.num_cols;
        out_col_means.fill(0.0);

        for (slot, &cp) in self.measured_cat_pos.iter().enumerate() {
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            let off = self.cat_offsets[slot];
            let k = self.cat_ks[slot];
            let p_sl = &atomic_p[off..off + k];
            if attr.kind == "categorical" {
                for (s, &cid) in attr.col_ids.iter().enumerate() {
                    if cid < c && s < k {
                        out_col_means[cid] = p_sl[s].clamp(0.0, 1.0) as f32;
                    }
                }
            } else {
                for (bp, &cid) in attr.col_ids.iter().enumerate().take(64) {
                    if cid >= c {
                        continue;
                    }
                    let mut sum_p = 0.0f64;
                    for s in 0..k.min(attr.state_bitmasks.len()) {
                        if ((attr.state_bitmasks[s] >> bp) & 1) != 0 {
                            sum_p += p_sl[s];
                        }
                    }
                    out_col_means[cid] = sum_p.clamp(0.0, 1.0) as f32;
                }
            }
        }

        // Deterministically derive public geography children (`DIVISION`, `REGION`) from `STATE`!
        for (ch_cp, par_cp, map) in &self.public_geo_func_maps {
            if let Some(par_slot) = self.cat_pos_to_slot[*par_cp] {
                let par_off = self.cat_offsets[par_slot];
                let par_k = self.cat_ks[par_slot];
                let ch_attr = &schema.attributes[schema.cat_attr_indices[*ch_cp]];
                let mut ch_p = vec![0.0f64; ch_attr.num_classes];
                for s in 0..par_k.min(map.len()) {
                    let cs = map[s] as usize;
                    if cs < ch_p.len() {
                        ch_p[cs] += atomic_p[par_off + s];
                    }
                }
                for (cs, &cid) in ch_attr.col_ids.iter().enumerate() {
                    if cid < c && cs < ch_p.len() {
                        out_col_means[cid] = ch_p[cs].clamp(0.0, 1.0) as f32;
                    }
                }
            }
        }

        // Reconstruct all continuous indicator columns from disjoint atomic bucket probabilities!
        for cpos in 0..self.cont_nbs.len().min(cont_col_masks.len()) {
            let off = self.cont_offsets[cpos];
            let nb = self.cont_nbs[cpos];
            let p_sl = &atomic_p[off..off + nb];
            for &(cid, cmask) in &cont_col_masks[cpos] {
                if cid >= c {
                    continue;
                }
                let mut sum_p = 0.0f64;
                let mut w = cmask;
                while w != 0 {
                    let bi = w.trailing_zeros() as usize;
                    w &= w - 1;
                    if bi < nb {
                        sum_p += p_sl[bi];
                    }
                }
                out_col_means[cid] = sum_p.clamp(0.0, 1.0) as f32;
            }
        }
    }
}

/// Public candidate continuous rounding-heap grid per interior bucket (zero access to private data!).
#[derive(Debug, Clone)]
pub struct PublicBucketGrid {
    /// Candidate public point-mass dollar values (sorted ascending) strictly inside `[lo_dol, hi_dol)`.
    pub point_vals_dol: Vec<f64>,
    /// Number of uniform fallback sub-interval strata covering non-point values in `[lo_dol, hi_dol)`.
    pub n_strata: usize,
    pub lo_dol: f64,
    pub hi_dol: f64,
    /// Public matching tolerance around a candidate point value (e.g., `0.5` for exact integer dollars).
    pub point_tol_dol: f64,
}

impl PublicBucketGrid {
    /// Build a purely public candidate rounding grid from `[lo_dol, hi_dol)` and `max_val`.
    pub fn build_public(lo_dol: f64, hi_dol: f64, max_val: f64) -> Self {
        let span = (hi_dol - lo_dol).max(1.0);
        let mut pts = Vec::new();
        if max_val <= 1_000.0 {
            // Utility-bill scale (e.g. ELEP $0..$600): exact public $10 grid!
            let step = 10.0f64;
            let k0 = ((lo_dol / step).ceil() as i64).max(1);
            let k1 = ((hi_dol / step).floor() as i64).max(k0);
            for k in k0..=k1 {
                let v = (k as f64) * step;
                if v >= lo_dol - 1e-6 && v < hi_dol - 1e-6 {
                    pts.push(v);
                }
            }
            return Self {
                point_vals_dol: pts,
                n_strata: 4,
                lo_dol,
                hi_dol,
                point_tol_dol: 0.5,
            };
        }

        // Dollar-income / home-value scale: choose public round-number step from bucket width!
        let step = if hi_dol <= 10_000.0 {
            1_000.0
        } else if span <= 25_000.0 {
            5_000.0
        } else if span <= 100_000.0 {
            10_000.0
        } else if span <= 300_000.0 {
            25_000.0
        } else {
            50_000.0
        };
        let k0 = ((lo_dol / step).ceil() as i64).max(1);
        let k1 = ((hi_dol / step).floor() as i64).max(k0);
        for k in k0..=k1 {
            let v = (k as f64) * step;
            if v >= lo_dol - 1e-6 && v < hi_dol - 1e-6 {
                pts.push(v);
            }
        }
        // Always include classic major milestones (`$500k`, `$1.0M`, `$750k`, `$250k`, `$100k`) if in range!
        for &m in &[
            50_000.0, 100_000.0, 150_000.0, 200_000.0, 250_000.0, 300_000.0, 350_000.0, 400_000.0,
            450_000.0, 500_000.0, 600_000.0, 700_000.0, 750_000.0, 800_000.0, 900_000.0,
            1_000_000.0, 1_200_000.0, 1_250_000.0,
        ] {
            if m >= lo_dol - 1e-6 && m < hi_dol - 1e-6 {
                if !pts.iter().any(|&p| (p - m).abs() < 1.0) {
                    pts.push(m);
                }
            }
        }
        pts.sort_by(|a, b| a.total_cmp(b));
        Self {
            point_vals_dol: pts,
            n_strata: 8,
            lo_dol,
            hi_dol,
            point_tol_dol: 25.0,
        }
    }

    #[inline]
    pub fn num_bins(&self) -> usize {
        self.point_vals_dol.len() + self.n_strata
    }

    /// Map a dollar value inside `[lo_dol, hi_dol)` to its unique disjoint public bin in `0..num_bins()`.
    #[inline]
    pub fn bin_index(&self, y_dol: f64) -> usize {
        let np = self.point_vals_dol.len();
        if np > 0 {
            let pos = self.point_vals_dol.partition_point(|&v| v < y_dol);
            if pos < np && (self.point_vals_dol[pos] - y_dol).abs() <= self.point_tol_dol {
                return pos;
            }
            if pos > 0 && (self.point_vals_dol[pos - 1] - y_dol).abs() <= self.point_tol_dol {
                return pos - 1;
            }
        }
        let span = (self.hi_dol - self.lo_dol).max(1e-6);
        let frac = ((y_dol - self.lo_dol) / span).clamp(0.0, 1.0 - 1e-9);
        np + ((frac * (self.n_strata as f64)) as usize).min(self.n_strata - 1)
    }
}

/// Output of Step M2: DP Analyze-Gauss Gram matrix + post-processed global subspace `V_dp` and
/// PCA axes for the DP recursive partition tree.
#[derive(Debug, Clone)]
pub struct DpGlobalSubspace {
    pub num_cols: usize,
    pub stan_k: usize,
    /// Orthonormalized variance-tempered global subspace `[C × stan_k]` row-major (`V_dp`).
    pub v_dp: Vec<f32>,
    /// Top PCA eigenvectors `[C × pca_d]` row-major (`pca_d <= 32`) for the DP recursive tree.
    pub pca_d: usize,
    pub pca_vecs: Vec<f32>,
    /// Public row-norm scaling constant `b_ones` (`G_dp * b_ones ≈ X^T X` unbiased for rows with `<= b_ones` ones).
    pub b_ones: f64,
    /// Noisy DP 2-way co-occurrence count matrix `[C × C]` (`f32`, post-processed from `G_dp * b_ones`).
    pub dp_co_counts: Vec<f32>,
    /// Exact Gaussian SD on off-diagonal entries of `dp_co_counts` (for statistically calibrated thresholding!).
    pub co_count_sigma: f64,
}

/// Step M2: Compute DP Analyze-Gauss `C × C` Gram matrix (`G = sum_i \tilde{x}_i \tilde{x}_i^T + W_GOE`)
/// where every row is L2-clipped to `||\tilde{x}_i||_2 <= 1.0` (`scale = 1 / sqrt(max(popcnt, b_ones))`).
///
/// Exact replace-one DP guarantee:
/// - For EVERY possible row vector $x \in \{0,1\}^C$, $\|\tilde{x}\|_2 \le 1.0$.
/// - By GOE isometric sensitivity Lemma, $\|G(D) - G(D')\|_F \le \sqrt{2}$.
/// - Charges `rho_gram` to `ledger`, then extracts `V_dp` and `pca_vecs` purely by post-processing!
pub fn build_dp_global_subspace(
    table: &BitTable,
    dp_col_means: &[f64],
    stan_k_req: usize,
    pca_d_req: usize,
    temp_alpha: f64,
    rho_gram: f64,
    ledger: &mut DpBudgetLedger,
    rng: &mut impl Rng,
) -> Result<DpGlobalSubspace, String> {
    let c = table.num_cols;
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let b_ones: f64 = 200.0; // Public constant >= max row popcount (~195) for zero clipping bias!

    // Exact replace-one Frobenius / upper-tri sensitivity of sum_i x_i x_i^T with ||x_i||_2 <= 1 is sqrt(2)!
    let sigma_diag = ledger.allocate_gaussian(
        "M2_global_analyze_gauss_gram",
        std::f64::consts::SQRT_2,
        rho_gram,
        format!("C={c}x{c} GOE Gram, L2-clipped <= 1.0 (b_ones={b_ones:.0})"),
    )?;

    // Parallel block accumulation of upper-triangle normalized outer product `sum_i \tilde{x}_i \tilde{x}_i^T`.
    let chunk_sz = (n / rayon::current_num_threads().max(1)).max(32_768);
    let mut gram = (0..n)
        .into_par_iter()
        .step_by(chunk_sz)
        .map(|start| {
            let end = (start + chunk_sz).min(n);
            let mut g_loc = vec![0.0f64; c * c];
            let mut ones = Vec::with_capacity(256);
            for row in start..end {
                ones.clear();
                let words = &table.words[row * wpr..(row + 1) * wpr];
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    let bc = wi << 6;
                    while w != 0 {
                        let col = bc + w.trailing_zeros() as usize;
                        if col < c {
                            ones.push(col);
                        }
                        w &= w - 1;
                    }
                }
                if ones.is_empty() {
                    continue;
                }
                let denom = (ones.len() as f64).max(b_ones);
                let w_row = 1.0 / denom;
                for i in 0..ones.len() {
                    let ci = ones[i];
                    let base = ci * c;
                    g_loc[base + ci] += w_row;
                    for &cj in &ones[(i + 1)..] {
                        g_loc[base + cj] += w_row;
                    }
                }
            }
            g_loc
        })
        .reduce(
            || vec![0.0f64; c * c],
            |mut a, b| {
                for i in 0..a.len() {
                    a[i] += b[i];
                }
                a
            },
        );

    // Mirror exact upper triangle to lower triangle, then add exact GOE Gaussian noise!
    for i in 0..c {
        for j in (i + 1)..c {
            gram[j * c + i] = gram[i * c + j];
        }
    }
    add_goe_noise_sym(&mut gram, c, sigma_diag, rng);

    // Post-processing 1: Unbiased DP 2-way co-occurrence matrix `G_dp * b_ones`!
    let n_f = n.max(1) as f64;
    let mut dp_co_counts = vec![0.0f32; c * c];
    for i in 0..c {
        for j in 0..c {
            dp_co_counts[i * c + j] = (gram[i * c + j] * b_ones).clamp(0.0, n_f) as f32;
        }
    }
    let co_count_sigma = b_ones * sigma_diag * std::f64::consts::FRAC_1_SQRT_2;

    // Post-processing 2: Centered covariance matrix `Cov_dp = (G_dp * b_ones / N) - mu * mu^T`
    // with variance-tempering `D^{-alpha} Cov_dp D^{-alpha}` (for `V_dp`) and untempered `Cov_dp` (for PCA tree)!
    let inv_n = 1.0 / n_f;
    let mut cov_raw = vec![0.0f64; c * c];
    let mut cov_temp = vec![0.0f64; c * c];
    let inv_sd_a: Vec<f64> = (0..c)
        .map(|j| {
            let p = dp_col_means[j].clamp(0.0, 1.0);
            let v = (p * (1.0 - p)).max(1e-4);
            v.powf(-temp_alpha)
        })
        .collect();
    for i in 0..c {
        let mi = dp_col_means[i];
        let si = inv_sd_a[i];
        for j in i..c {
            let mj = dp_col_means[j];
            let cv = (gram[i * c + j] * b_ones * inv_n) - mi * mj;
            cov_raw[i * c + j] = cv;
            cov_raw[j * c + i] = cv;
            let cv_t = cv * si * inv_sd_a[j];
            cov_temp[i * c + j] = cv_t;
            cov_temp[j * c + i] = cv_t;
        }
    }

    let stan_k = stan_k_req.min(c);
    let pca_d = pca_d_req.min(c).min(32);

    // Deterministic randomized symmetric eigen-decomposition (pure post-processing!).
    let v_dp = randomized_sym_top_k(&cov_temp, c, stan_k, 0xD9_57A0_0001u64);
    let pca_vecs = randomized_sym_top_k(&cov_raw, c, pca_d, 0xD9_9CA0_0002u64);

    Ok(DpGlobalSubspace {
        num_cols: c,
        stan_k,
        v_dp,
        pca_d,
        pca_vecs,
        b_ones,
        dp_co_counts,
        co_count_sigma,
    })
}

/// Fast randomized symmetric top-`k` eigenvectors of a `c × c` symmetric matrix (pure post-processing!).
/// Returns row-major `[c × k]` orthonormal basis `V` (`f32`).
pub fn randomized_sym_top_k(sym: &[f64], c: usize, k: usize, seed: u64) -> Vec<f32> {
    if k == 0 || c == 0 {
        return Vec::new();
    }
    let m = (k + 16).min(c);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // Random test matrix `Y` (`c × m`, column-major for cache-friendly orthonormalization).
    let mut y = vec![0.0f64; c * m];
    for v in &mut y {
        *v = box_muller(&mut rng);
    }

    let mut q = vec![0.0f64; c * m];
    let matmul_sym = |src: &[f64], dst: &mut [f64]| {
        // dst[:, j] = sym * src[:, j], parallelized across columns `j in 0..m`
        dst.par_chunks_mut(c).enumerate().for_each(|(j, dcol)| {
            let scol = &src[j * c..(j + 1) * c];
            for i in 0..c {
                let row = &sym[i * c..(i + 1) * c];
                let mut acc = 0.0f64;
                for l in 0..c {
                    acc += row[l] * scol[l];
                }
                dcol[i] = acc;
            }
        });
    };
    let gram_schmidt = |cols: &mut [f64]| {
        for j in 0..m {
            for prev in 0..j {
                let mut dot = 0.0f64;
                for i in 0..c {
                    dot += cols[prev * c + i] * cols[j * c + i];
                }
                for i in 0..c {
                    cols[j * c + i] -= dot * cols[prev * c + i];
                }
            }
            let mut nsq = 0.0f64;
            for i in 0..c {
                nsq += cols[j * c + i] * cols[j * c + i];
            }
            if nsq > 1e-24 {
                let inv = 1.0 / nsq.sqrt();
                for i in 0..c {
                    cols[j * c + i] *= inv;
                }
            } else {
                for i in 0..c {
                    cols[j * c + i] = 0.0;
                }
            }
        }
    };

    // 3 power iterations for sharp spectral separation
    for _ in 0..3 {
        matmul_sym(&y, &mut q);
        gram_schmidt(&mut q);
        std::mem::swap(&mut y, &mut q);
    }
    // Now `y` holds orthonormal `Q` (`c × m`, column-major). Form `B = Q^T * sym * Q` (`m × m`).
    matmul_sym(&y, &mut q); // q = sym * Q
    let mut b_mat = vec![0.0f64; m * m];
    for a in 0..m {
        for b in a..m {
            let mut dot = 0.0f64;
            for i in 0..c {
                dot += y[a * c + i] * q[b * c + i];
            }
            b_mat[a * m + b] = dot;
            b_mat[b * m + a] = dot;
        }
    }
    let (evals, evecs_col_major) = jacobi_symmetric_eigen(&b_mat, m);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));

    // Map top `k` eigenvectors back: `V[i, d] = sum_a Q[i, a] * U[a, order[d]]` (row-major `[c × k]`)
    let mut v_out = vec![0.0f32; c * k];
    for (d, &ord) in order.iter().take(k).enumerate() {
        // Column `ord` of `evecs_col_major`: in `jacobi_symmetric_eigen`, `evecs` is row-major `[row * m + col]`
        // Let's check: jacobi_symmetric_eigen returns `evecs[row * dim + col]` (eigenvector `col` is column `col`).
        let mut nsq = 0.0f64;
        let mut col_v = vec![0.0f64; c];
        for a in 0..m {
            let u_ao = evecs_col_major[a * m + ord];
            if u_ao.abs() < 1e-15 {
                continue;
            }
            for i in 0..c {
                col_v[i] += y[a * c + i] * u_ao;
            }
        }
        for i in 0..c {
            nsq += col_v[i] * col_v[i];
        }
        let inv = if nsq > 1e-24 { 1.0 / nsq.sqrt() } else { 0.0 };
        for i in 0..c {
            v_out[i * k + d] = (col_v[i] * inv) as f32;
        }
    }
    v_out
}

/// Output of Step M3: Provably DP top-down recursive partition tree with noisy cell count floor
/// `>= k_min` (`k_min >= 50`) AND intermediate coarse-parent grouping for James-Stein shrinkage!
#[derive(Debug, Clone)]
pub struct DpTreePartition {
    /// Disjoint leaf cell row lists (`cells[m]`).
    pub cells: Vec<Vec<usize>>,
    /// DP noisy count `tilde_N_m >= k_min` for each leaf cell `m`.
    pub noisy_leaf_counts: Vec<f64>,
    /// Exact DP Gaussian SD on `noisy_leaf_counts`.
    pub leaf_count_sigma: f64,
    /// Disjoint coarse-parent row lists (`coarse_cells[g]`) at intermediate depth for James-Stein shrinkage.
    pub coarse_cells: Vec<Vec<usize>>,
    /// DP noisy count `tilde_N_g` for each coarse parent `g`.
    pub noisy_coarse_counts: Vec<f64>,
    /// Exact DP Gaussian SD on `noisy_coarse_counts`.
    pub coarse_count_sigma: f64,
    /// Parent coarse-cell index `leaf_to_coarse[m]` for every leaf `m`.
    pub leaf_to_coarse: Vec<usize>,
    /// Actual minimum raw cell size (diagnostic only — never released in model bytes!).
    pub diag_min_raw_cell: usize,
    pub diag_median_raw_cell: usize,
}

/// Step M3: Provably DP top-down recursive binary tree partition along the already-DP PCA axes `pca_vecs`.
///
/// Exact replace-one DP guarantee:
/// - At every depth `d = 0..max_depth`, all active nodes are strictly disjoint!
/// - Splitting threshold for node `v` uses DP noisy clipped projection mean along public/DP axis `d % pca_d`:
///   projection $z_i = \mathrm{clip}(\tilde{x}_i \cdot p_d, [-B_z, B_z])$ with exact signed replace-one
///   $L_2$ sensitivity $\Delta_2 = 2 B_z$ across all disjoint nodes at depth `d`.
/// - Child counts `(N_left, N_right)` are disjoint across ALL nodes at depth `d`, with exact replace-one
///   $L_2$ sensitivity $\Delta_2 = \sqrt{2}$ for the entire depth `d`!
/// - Split decision (`tilde_N_left >= split_floor && tilde_N_right >= split_floor`) is 100% pure
///   post-processing of DP noisy counts — ZERO privacy leakage from tree topology or `k_min` floor!
/// - Finally, a dedicated final noisy count release on leaves and coarse parents provides clean,
///   independent DP counts for unbiased weights and James-Stein shrinkage!
pub fn build_dp_recursive_tree_partition(
    table: &BitTable,
    dp_col_means: &[f64],
    subspace: &DpGlobalSubspace,
    k_min_req: usize,
    max_depth_req: usize,
    coarse_depth_req: usize,
    rho_tree: f64,
    ledger: &mut DpBudgetLedger,
    rng: &mut impl Rng,
) -> Result<DpTreePartition, String> {
    let n = table.num_rows;
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let k_min = k_min_req.max(50);
    let max_depth = max_depth_req.clamp(1, 14);
    let pca_d = subspace.pca_d.clamp(1, 24);
    let b_z_axis = 2.0f64; // Per-axis clip for fast tree init
    let b_z_vec = 5.0f64;  // Joint L2-ball clip in `PCA-24` for DP Lloyd K-Means (`||z_i||_2 <= b_z_vec`!)

    // Precompute centered, L2-clipped DP-PCA row embeddings `[n × pca_d]` (`f32`) in parallel!
    let mean_proj: Vec<f64> = (0..pca_d)
        .map(|d| {
            let mut s = 0.0f64;
            for j in 0..c {
                s += dp_col_means[j] * (subspace.pca_vecs[j * subspace.pca_d + d] as f64);
            }
            s
        })
        .collect();
    let proj_flat: Vec<f32> = (0..n)
        .into_par_iter()
        .flat_map_iter(|row| {
            let words = &table.words[row * wpr..(row + 1) * wpr];
            let mut z = [0.0f64; 24];
            for (wi, &word) in words.iter().enumerate() {
                let mut w = word;
                let bc = wi << 6;
                while w != 0 {
                    let col = bc + w.trailing_zeros() as usize;
                    if col < c {
                        let pv = &subspace.pca_vecs[col * subspace.pca_d..col * subspace.pca_d + pca_d];
                        for d in 0..pca_d {
                            z[d] += pv[d] as f64;
                        }
                    }
                    w &= w - 1;
                }
            }
            let mut nsq = 0.0f64;
            for d in 0..pca_d {
                z[d] -= mean_proj[d];
                nsq += z[d] * z[d];
            }
            let sc = if nsq > b_z_vec * b_z_vec {
                b_z_vec / nsq.sqrt()
            } else {
                1.0
            };
            let mut out = [0.0f32; 24];
            for d in 0..pca_d {
                out[d] = (z[d] * sc) as f32;
            }
            (0..pca_d).map(move |d| out[d])
        })
        .collect();

    // 2-Level Hierarchical DP K-Means budget split inside M3 (sums strictly to `1.0 * rho_tree`):
    // - 25%: Fast DP tree init (coarse + fine)
    // - 15%: 2 iterations of Coarse DP Lloyd K-Means in `PCA-24` (`K_coarse <= 64`)
    // - 25%: 2 iterations of Local Fine DP Lloyd K-Means inside each coarse cluster (`PCA-24`)
    // - 10%: Final coarse-parent noisy counts
    // - 25%: Final leaf noisy counts
    let coarse_depth = if coarse_depth_req > 0 {
        coarse_depth_req.min(max_depth)
    } else {
        (max_depth.saturating_sub(4)).clamp(4.min(max_depth), 6.min(max_depth))
    };
    let use_kmeans = n >= 4 * k_min && pca_d >= 4;
    let (rho_splits_tot, rho_km_coarse, rho_km_fine, rho_coarse_cnt, rho_leaf_cnt) = if use_kmeans {
        (0.25 * rho_tree, 0.15 * rho_tree, 0.25 * rho_tree, 0.10 * rho_tree, 0.25 * rho_tree)
    } else {
        (0.55 * rho_tree, 0.0, 0.0, 0.15 * rho_tree, 0.30 * rho_tree)
    };

    let depth_weights: Vec<f64> = (0..max_depth).map(|d| 1.0 + 0.35 * (d as f64)).collect();
    let dw_sum: f64 = depth_weights.iter().sum();

    // Stage 1a: Fast DP median-tree init up to `coarse_depth` (`<= 64` macro-clusters)
    let mut active_coarse: Vec<(Vec<usize>, f64)> = vec![((0..n).collect(), n as f64)];
    let mut frozen_coarse: Vec<Vec<usize>> = Vec::new();
    for depth in 0..coarse_depth {
        if active_coarse.is_empty() {
            break;
        }
        let rho_d = rho_splits_tot * (depth_weights[depth] / dw_sum);
        let sigma_mean = ledger.allocate_gaussian(
            format!("M3_coarse_init_d{depth}_mean"),
            2.0 * b_z_axis,
            0.30 * rho_d,
            format!("coarse init depth={depth} clipped z in [-{b_z_axis},{b_z_axis}]"),
        )?;
        let sigma_cnt = ledger.allocate_gaussian(
            format!("M3_coarse_init_d{depth}_counts"),
            std::f64::consts::SQRT_2,
            0.70 * rho_d,
            format!("coarse init depth={depth} child counts"),
        )?;
        let split_floor = ((2 * k_min) as f64) + 1.25 * sigma_cnt;
        let axis = depth % pca_d;
        let mut next_active = Vec::with_capacity(active_coarse.len() * 2);
        for (rows, noisy_n) in active_coarse {
            let mut sum_z = 0.0f64;
            for &r in &rows {
                sum_z += (proj_flat[r * pca_d + axis] as f64).clamp(-b_z_axis, b_z_axis);
            }
            let thr = ((sum_z + sigma_mean * box_muller(rng)) / noisy_n.max(k_min as f64))
                .clamp(-b_z_axis, b_z_axis);
            let mut left = Vec::with_capacity(rows.len() / 2 + 1);
            let mut right = Vec::with_capacity(rows.len() / 2 + 1);
            for r in rows {
                if (proj_flat[r * pca_d + axis] as f64) <= thr {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            let nl = (left.len() as f64) + sigma_cnt * box_muller(rng);
            let nr = (right.len() as f64) + sigma_cnt * box_muller(rng);
            if nl >= split_floor && nr >= split_floor {
                next_active.push((left, nl));
                next_active.push((right, nr));
            } else {
                left.extend(right);
                frozen_coarse.push(left);
            }
        }
        active_coarse = next_active;
    }
    let mut coarse_cells: Vec<Vec<usize>> = frozen_coarse;
    for (rows, _) in active_coarse {
        coarse_cells.push(rows);
    }

    // Stage 1b: 2 iterations of Coarse DP Lloyd K-Means in `PCA-24`!
    if use_kmeans && coarse_cells.len() >= 2 && rho_km_coarse > 0.0 {
        let n_km_it = 2usize;
        for it in 0..n_km_it {
            let k_cur = coarse_cells.len();
            let rho_it = rho_km_coarse / (n_km_it as f64);
            let sigma_sum = ledger.allocate_gaussian(
                format!("M3_km_coarse_it{it}_sums"),
                2.0 * b_z_vec,
                0.75 * rho_it,
                format!("K_coarse={k_cur} disjoint cluster sums in PCA-{pca_d} (||z||<={b_z_vec})"),
            )?;
            let sigma_cnt = ledger.allocate_gaussian(
                format!("M3_km_coarse_it{it}_counts"),
                std::f64::consts::SQRT_2,
                0.25 * rho_it,
                format!("K_coarse={k_cur} disjoint cluster counts"),
            )?;
            let mut cents: Vec<Vec<f32>> = coarse_cells
                .par_iter()
                .map(|rows| {
                    let mut s = vec![0.0f64; pca_d];
                    for &r in rows {
                        let zr = &proj_flat[r * pca_d..(r + 1) * pca_d];
                        for d in 0..pca_d {
                            s[d] += zr[d] as f64;
                        }
                    }
                    s.into_iter().map(|v| v as f32).collect()
                })
                .collect();
            let mut keep_cents: Vec<Vec<f32>> = Vec::with_capacity(k_cur);
            for (g, rows) in coarse_cells.iter().enumerate() {
                let nc = (rows.len() as f64) + sigma_cnt * box_muller(rng);
                if nc >= (k_min as f64) {
                    let inv = 1.0 / nc;
                    let mut mu = vec![0.0f32; pca_d];
                    for d in 0..pca_d {
                        let ns = (cents[g][d] as f64) + sigma_sum * box_muller(rng);
                        mu[d] = (ns * inv).clamp(-b_z_vec, b_z_vec) as f32;
                    }
                    keep_cents.push(mu);
                } else {
                    // Consume same RNG draws cleanly
                    for _ in 0..pca_d {
                        let _ = box_muller(rng);
                    }
                }
            }
            if keep_cents.len() >= 2 {
                let k_new = keep_cents.len();
                let assign: Vec<u16> = (0..n)
                    .into_par_iter()
                    .map(|r| {
                        let zr = &proj_flat[r * pca_d..(r + 1) * pca_d];
                        let mut best_g = 0usize;
                        let mut best_d2 = f32::INFINITY;
                        for (g, mu) in keep_cents.iter().enumerate() {
                            let mut d2 = 0.0f32;
                            for d in 0..pca_d {
                                let diff = zr[d] - mu[d];
                                d2 += diff * diff;
                            }
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_g = g;
                            }
                        }
                        best_g as u16
                    })
                    .collect();
                let mut new_coarse = vec![Vec::new(); k_new];
                for (r, &g) in assign.iter().enumerate() {
                    new_coarse[g as usize].push(r);
                }
                coarse_cells = new_coarse;
            }
            let _ = &mut cents;
        }
    }

    // Dedicated DP coarse-parent count release!
    let coarse_count_sigma = ledger.allocate_gaussian(
        "M3_coarse_counts",
        std::f64::consts::SQRT_2,
        rho_coarse_cnt,
        format!("M_coarse={} disjoint coarse K-Means counts", coarse_cells.len()),
    )?;
    let mut noisy_coarse_counts: Vec<f64> = coarse_cells
        .iter()
        .map(|rows| ((rows.len() as f64) + coarse_count_sigma * box_muller(rng)).max(k_min as f64))
        .collect();
    let sum_cc: f64 = noisy_coarse_counts.iter().sum();
    if sum_cc > 0.0 {
        let sc = (n as f64) / sum_cc;
        for v in &mut noisy_coarse_counts {
            *v *= sc;
        }
    }

    // Stage 2a: Fine DP tree init inside each coarse cluster (`coarse_depth..max_depth`)!
    let mut active: Vec<(Vec<usize>, f64, usize)> = coarse_cells
        .iter()
        .enumerate()
        .map(|(cid, rows)| (rows.clone(), noisy_coarse_counts[cid], cid))
        .collect();
    let mut frozen_leaves: Vec<(Vec<usize>, usize)> = Vec::new();
    for depth in coarse_depth..max_depth {
        if active.is_empty() {
            break;
        }
        let rho_d = rho_splits_tot * (depth_weights[depth] / dw_sum);
        let sigma_mean = ledger.allocate_gaussian(
            format!("M3_fine_init_d{depth}_mean"),
            2.0 * b_z_axis,
            0.30 * rho_d,
            format!("fine init depth={depth} clipped z in [-{b_z_axis},{b_z_axis}]"),
        )?;
        let sigma_cnt = ledger.allocate_gaussian(
            format!("M3_fine_init_d{depth}_counts"),
            std::f64::consts::SQRT_2,
            0.70 * rho_d,
            format!("fine init depth={depth} child counts"),
        )?;
        let split_floor = (k_min as f64) + 1.25 * sigma_cnt;
        let axis = depth % pca_d;
        let mut next_active = Vec::with_capacity(active.len() * 2);
        for (rows, noisy_n, cid) in active {
            let mut sum_z = 0.0f64;
            for &r in &rows {
                sum_z += (proj_flat[r * pca_d + axis] as f64).clamp(-b_z_axis, b_z_axis);
            }
            let thr = ((sum_z + sigma_mean * box_muller(rng)) / noisy_n.max(k_min as f64))
                .clamp(-b_z_axis, b_z_axis);
            let mut left = Vec::with_capacity(rows.len() / 2 + 1);
            let mut right = Vec::with_capacity(rows.len() / 2 + 1);
            for r in rows {
                if (proj_flat[r * pca_d + axis] as f64) <= thr {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            let nl = (left.len() as f64) + sigma_cnt * box_muller(rng);
            let nr = (right.len() as f64) + sigma_cnt * box_muller(rng);
            if nl >= split_floor && nr >= split_floor {
                next_active.push((left, nl, cid));
                next_active.push((right, nr, cid));
            } else {
                left.extend(right);
                frozen_leaves.push((left, cid));
            }
        }
        active = next_active;
    }
    for (rows, _, cid) in active {
        frozen_leaves.push((rows, cid));
    }

    // Group leaves by coarse parent for fast local DP Lloyd K-Means in `PCA-24`!
    let n_coarse = coarse_cells.len();
    let mut by_coarse: Vec<Vec<Vec<usize>>> = vec![Vec::new(); n_coarse];
    for (rows, cid) in frozen_leaves {
        if cid < n_coarse {
            by_coarse[cid].push(rows);
        }
    }

    // Stage 2b: 2 iterations of Local Fine DP Lloyd K-Means strictly inside each coarse cluster!
    let mut leaf_cents_by_coarse: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_coarse];
    if use_kmeans && rho_km_fine > 0.0 {
        let n_km_it = 2usize;
        for it in 0..n_km_it {
            let tot_l: usize = by_coarse.iter().map(|v| v.len()).sum();
            let rho_it = rho_km_fine / (n_km_it as f64);
            let sigma_sum = ledger.allocate_gaussian(
                format!("M3_km_fine_it{it}_sums"),
                2.0 * b_z_vec,
                0.75 * rho_it,
                format!("M_leaf={tot_l} disjoint local K-Means sums in PCA-{pca_d}"),
            )?;
            let sigma_cnt = ledger.allocate_gaussian(
                format!("M3_km_fine_it{it}_counts"),
                std::f64::consts::SQRT_2,
                0.25 * rho_it,
                format!("M_leaf={tot_l} disjoint local K-Means counts"),
            )?;

            // Compute exact sums in parallel, then add DP noise deterministically!
            let raw_sums: Vec<Vec<Vec<f64>>> = by_coarse
                .par_iter()
                .map(|subs| {
                    subs.iter()
                        .map(|rows| {
                            let mut s = vec![0.0f64; pca_d];
                            for &r in rows {
                                let zr = &proj_flat[r * pca_d..(r + 1) * pca_d];
                                for d in 0..pca_d {
                                    s[d] += zr[d] as f64;
                                }
                            }
                            s
                        })
                        .collect()
                })
                .collect();

            let mut next_cents: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_coarse];
            for g in 0..n_coarse {
                let subs = &by_coarse[g];
                if subs.len() < 2 {
                    continue;
                }
                let mut kc = Vec::with_capacity(subs.len());
                for (li, rows) in subs.iter().enumerate() {
                    let nc = (rows.len() as f64) + sigma_cnt * box_muller(rng);
                    if nc >= (k_min as f64) {
                        let inv = 1.0 / nc;
                        let mut mu = vec![0.0f32; pca_d];
                        for d in 0..pca_d {
                            let ns = raw_sums[g][li][d] + sigma_sum * box_muller(rng);
                            mu[d] = (ns * inv).clamp(-b_z_vec, b_z_vec) as f32;
                        }
                        kc.push(mu);
                    } else {
                        for _ in 0..pca_d {
                            let _ = box_muller(rng);
                        }
                    }
                }
                next_cents[g] = kc;
            }

            // Reassign rows inside each coarse cluster to their nearest DP sub-centroid in parallel!
            by_coarse = (0..n_coarse)
                .into_par_iter()
                .map(|g| {
                    let kc = &next_cents[g];
                    if kc.len() < 2 {
                        return vec![coarse_cells[g].clone()];
                    }
                    let mut buckets = vec![Vec::new(); kc.len()];
                    for &r in &coarse_cells[g] {
                        let zr = &proj_flat[r * pca_d..(r + 1) * pca_d];
                        let mut best_l = 0usize;
                        let mut best_d2 = f32::INFINITY;
                        for (li, mu) in kc.iter().enumerate() {
                            let mut d2 = 0.0f32;
                            for d in 0..pca_d {
                                let diff = zr[d] - mu[d];
                                d2 += diff * diff;
                            }
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_l = li;
                            }
                        }
                        buckets[best_l].push(r);
                    }
                    buckets
                })
                .collect();
            leaf_cents_by_coarse = next_cents;
        }
    }

    // Final dedicated DP leaf count release + pure post-processing sibling merge for any leaf `< k_min`!
    let tot_raw_leaves: usize = by_coarse.iter().map(|v| v.len()).sum();
    let leaf_count_sigma = ledger.allocate_gaussian(
        "M3_leaf_counts",
        std::f64::consts::SQRT_2,
        rho_leaf_cnt,
        format!("M_leaf={tot_raw_leaves} disjoint final K-Means leaf counts"),
    )?;

    let mut cells = Vec::with_capacity(tot_raw_leaves);
    let mut leaf_to_coarse = Vec::with_capacity(tot_raw_leaves);
    let mut noisy_leaf_counts = Vec::with_capacity(tot_raw_leaves);
    let mut leaf_cents_flat: Vec<Vec<f32>> = Vec::with_capacity(tot_raw_leaves);
    let mut raw_sizes = Vec::with_capacity(tot_raw_leaves);

    for g in 0..n_coarse {
        let mut subs = std::mem::take(&mut by_coarse[g]);
        if subs.is_empty() {
            continue;
        }
        let mut ncs: Vec<f64> = subs
            .iter()
            .map(|rows| (rows.len() as f64) + leaf_count_sigma * box_muller(rng))
            .collect();
        let cents = &leaf_cents_by_coarse[g];
        // Pure post-processing: merge any sibling with noisy count `< k_min` into its nearest sibling centroid!
        let mut alive = vec![true; subs.len()];
        let n_sub = subs.len();
        if n_sub >= 2 {
            for li in 0..n_sub {
                if !alive[li] || ncs[li] >= (k_min as f64) {
                    continue;
                }
                let mut target = usize::MAX;
                let mut best_d2 = f64::INFINITY;
                for lj in 0..n_sub {
                    if lj == li || !alive[lj] {
                        continue;
                    }
                    let d2 = if li < cents.len() && lj < cents.len() {
                        cents[li]
                            .iter()
                            .zip(cents[lj].iter())
                            .map(|(&a, &b)| ((a - b) as f64).powi(2))
                            .sum::<f64>()
                    } else {
                        (li as f64 - lj as f64).abs()
                    };
                    if d2 < best_d2 {
                        best_d2 = d2;
                        target = lj;
                    }
                }
                if target < n_sub {
                    let moved = std::mem::take(&mut subs[li]);
                    subs[target].extend(moved);
                    ncs[target] += ncs[li];
                    alive[li] = false;
                }
            }
        }
        for li in 0..n_sub {
            if !alive[li] {
                continue;
            }
            let rows = std::mem::take(&mut subs[li]);
            cells.push(rows);
            leaf_to_coarse.push(g);
            noisy_leaf_counts.push(ncs[li]);
            leaf_cents_flat.push(cents.get(li).cloned().unwrap_or_default());
        }
    }
    // Pure post-processing global fallback: if any surviving leaf still has noisy count `< k_min`
    // (e.g., a singleton coarse cluster on a small dataset at tight `eps`), merge it into the
    // nearest other surviving leaf (using DP leaf centroids) so every leaf satisfies `>= k_min`.
    while cells.len() > 1 {
        let Some((small_idx, &small_nc)) = noisy_leaf_counts
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
        else {
            break;
        };
        if small_nc >= (k_min as f64) && cells.len() * k_min <= n {
            break;
        }
        let g_s = leaf_to_coarse[small_idx];
        let c_s = &leaf_cents_flat[small_idx];
        let mut best_j = usize::MAX;
        let mut best_d2 = f64::INFINITY;
        for j in 0..cells.len() {
            if j == small_idx {
                continue;
            }
            let c_j = &leaf_cents_flat[j];
            let d2 = if !c_s.is_empty() && c_s.len() == c_j.len() {
                c_s.iter()
                    .zip(c_j.iter())
                    .map(|(&a, &b)| ((a - b) as f64).powi(2))
                    .sum::<f64>()
            } else if leaf_to_coarse[j] == g_s {
                0.0
            } else {
                (leaf_to_coarse[j] as f64 - g_s as f64).abs() + 1.0
            };
            if d2 < best_d2 {
                best_d2 = d2;
                best_j = j;
            }
        }
        if best_j == usize::MAX {
            break;
        }
        let moved_rows = std::mem::take(&mut cells[small_idx]);
        cells[best_j].extend(moved_rows);
        noisy_leaf_counts[best_j] += noisy_leaf_counts[small_idx];
        cells.swap_remove(small_idx);
        leaf_to_coarse.swap_remove(small_idx);
        noisy_leaf_counts.swap_remove(small_idx);
        leaf_cents_flat.swap_remove(small_idx);
    }

    // Floor-preserving normalization onto `{ v_m >= k_min, sum_m v_m = N }` (pure post-processing!).
    let m_final = noisy_leaf_counts.len();
    let floor_f = (k_min as f64).min((n as f64) / (m_final.max(1) as f64));
    for v in &mut noisy_leaf_counts {
        if *v < floor_f {
            *v = floor_f;
        }
    }
    let rem_n = ((n as f64) - (m_final as f64) * floor_f).max(0.0);
    let sum_exc: f64 = noisy_leaf_counts.iter().map(|&v| (v - floor_f).max(0.0)).sum();
    if sum_exc > 1e-12 {
        let sc = rem_n / sum_exc;
        for v in &mut noisy_leaf_counts {
            *v = floor_f + (*v - floor_f).max(0.0) * sc;
        }
    } else if m_final > 0 {
        let eq = rem_n / (m_final as f64);
        for v in &mut noisy_leaf_counts {
            *v = floor_f + eq;
        }
    }

    for rows in &cells {
        raw_sizes.push(rows.len());
    }

    raw_sizes.sort_unstable();
    let diag_min_raw_cell = raw_sizes.first().copied().unwrap_or(0);
    let diag_median_raw_cell = raw_sizes.get(raw_sizes.len() / 2).copied().unwrap_or(0);

    Ok(DpTreePartition {
        cells,
        noisy_leaf_counts,
        leaf_count_sigma,
        coarse_cells,
        noisy_coarse_counts,
        coarse_count_sigma,
        leaf_to_coarse,
        diag_min_raw_cell,
        diag_median_raw_cell,
    })
}

/// Extract atomic state indices (`cat` + `cont`) for a single row in `O(A)` time.
#[inline]
pub fn extract_row_atomic_states(
    table: &BitTable,
    schema: &NativeSchema,
    atomic: &PublicAtomicSchema,
    cont_bucket_of_row: &[usize],
    row: usize,
    out_states: &mut [usize],
) {
    let wpr = table.words_per_row;
    let words = &table.words[row * wpr..(row + 1) * wpr];
    let n_mc = atomic.measured_cat_pos.len();
    for slot in 0..n_mc {
        let cp = atomic.measured_cat_pos[slot];
        let attr = &schema.attributes[schema.cat_attr_indices[cp]];
        let k = atomic.cat_ks[slot];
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
            attr.state_bitmasks
                .iter()
                .position(|&m| m == bm)
                .unwrap_or(usize::MAX)
        };
        out_states[slot] = sh;
    }
    for (cpos, &bi) in cont_bucket_of_row.iter().enumerate() {
        out_states[n_mc + cpos] = bi;
    }
}

/// Normalize a noisy count slice into a valid probability simplex (`sum == 1`, all `>= 0`) via
/// L2 Euclidean projection onto the probability simplex (Duchi et al. 2008) — pure post-processing
/// with optimal MSE under Gaussian noise!
pub fn project_simplex_l2(raw: &[f64], out: &mut [f64]) {
    let k = raw.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        out[0] = 1.0;
        return;
    }
    let mut u: Vec<f64> = raw.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0f64;
    let mut rho = 0usize;
    for i in 0..k {
        cssv += u[i];
        let t = (cssv - 1.0) / ((i + 1) as f64);
        if u[i] > t {
            rho = i;
        }
    }
    let mut sum_rho = 0.0f64;
    for i in 0..=rho {
        sum_rho += u[i];
    }
    let theta = (sum_rho - 1.0) / ((rho + 1) as f64);
    let mut s = 0.0f64;
    for i in 0..k {
        let v = (raw[i] - theta).max(0.0);
        out[i] = v;
        s += v;
    }
    if s > 1e-15 {
        let inv = 1.0 / s;
        for v in out.iter_mut() {
            *v *= inv;
        }
    } else {
        let eq = 1.0 / (k as f64);
        out.fill(eq);
    }
}

/// Build a small HashMap from `state_bitmask -> state_idx` for O(1) `refined_interval` state lookup!
pub fn build_refined_bitmask_maps(
    schema: &NativeSchema,
    atomic: &PublicAtomicSchema,
) -> Vec<Option<HashMap<u64, usize>>> {
    atomic
        .measured_cat_pos
        .iter()
        .map(|&cp| {
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            if attr.kind != "categorical" && attr.col_ids.len() <= 64 {
                let mut m = HashMap::with_capacity(attr.state_bitmasks.len() * 2);
                for (s, &bm) in attr.state_bitmasks.iter().enumerate() {
                    m.insert(bm, s);
                }
                Some(m)
            } else {
                None
            }
        })
        .collect()
}
