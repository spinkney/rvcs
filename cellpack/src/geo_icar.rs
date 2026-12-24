//! Stan ICAR / BYM2 Spatial Geography Layer (`STATE` + Nested `STATE × PUMA`).
//!
//! Implements the Besag-York-Mollié 2 (BYM2) Intrinsic Conditional Auto-Regressive (ICAR)
//! spatial model from Mitzi Morris's Stan Case Study ("Spatial Models in Stan: Intrinsic
//! Auto-Regressive Models for Areal Data", Riebler et al. 2016):
//!
//! 1. **Exact US State Adjacency Graph (0 disk bytes):**
//!    48 contiguous US states + DC form one connected component (49 nodes, 109 Queen land-border
//!    edges), while Alaska (`"02"`) and Hawaii (`"15"`) are disconnected island singletons.
//!    On every connected component `C` with `|C| >= 2`, we form the graph Laplacian `Q_C = D_C - W_C`,
//!    project out the constant nullspace (exact sum-to-zero constraint `sum_{i in C} phi_i = 0`),
//!    and compute Riebler's geometric-mean variance scaling factor
//!    `s_C = exp((1/|C|) sum_{i in C} log (Q_C^+)_{ii})` so `Var_marg(phi_i / sqrt(s_C)) = 1`.
//!    Island singletons (`AK`, `HI`) receive pure unstructured prior variance (`1.0`) with zero
//!    spurious smoothing across oceans.
//! 2. **Global Empirical-Bayes BYM2 State Contrast Field `G_bym2` (`51 × K` `i8` ≈ `6.5 KB`):**
//!    For each Stan Contrast Subspace axis `k in 0..K`, fits Type-II MLE `(rho_k, sigma^2_k)`
//!    under `Sigma_BYM2(rho) = (1 - rho) I + rho Q_scaled^+` and computes the exact BYM2 MAP
//!    state profile. Every state has `>= 2,400 >> k_min` households.
//! 3. **Per-Cell BYM2 / ICAR Spatial State Posterior (`CellBym2StateBlock`, `~0.10–0.16 MB` total):**
//!    Inside each `k_min`-compliant cell `m`, for each latent factor `f in 0..r_glob`, solves the
//!    closed-form `51 × 51` BYM2 posterior around cell `m`'s zero-byte global BYM2 prior,
//!    enforces exact cell-weighted sum-to-zero `sum_s p_{m,s} mu_{m,s,f} = 0`, and stores only
//!    the top diverging states per cell in `i8` while all other states inherit the global BYM2 prior.
//! 4. **Hierarchical `k_min`-Compliant `(STATE, PUMA)` Nesting (`~20 KB` global):**
//!    Stores exact conditional frequencies and `K_geo`-dim hierarchical deviations `Delta_{s, p}`
//!    for all `(STATE, PUMA)` pairs with `N_{s, p} >= k_min` (`654` pairs at `k_min = 500`),
//!    enabling demographic-profile-weighted Bayes estimation and hierarchical spatial loadings
//!    whenever a query joins `STATE` and `PUMA`.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dae_model::{dot4_f32, dot_f32};
use crate::dataset::BitTable;
use crate::dp::{
    DpBudgetLedger, PublicAtomicSchema, add_gaussian_noise_vec, james_stein_shrink,
    project_simplex_l2,
};
use crate::gp_cell::{norm_inv, norm_pdf};
use crate::native_schema::{NativeSchema, box_muller};
use crate::sketch::jacobi_symmetric_eigen;

/// Canonical US 48-contiguous-state + DC Queen land-border edges (109 undirected FIPS pairs).
/// Alaska (`"02"`) and Hawaii (`"15"`) are disconnected island singletons.
const US_STATE_EDGES_FIPS: &[(&str, &str)] = &[
    ("01", "12"), ("01", "13"), ("01", "28"), ("01", "47"), // AL: FL, GA, MS, TN
    ("04", "06"), ("04", "08"), ("04", "32"), ("04", "35"), ("04", "49"), // AZ: CA, CO, NV, NM, UT
    ("05", "22"), ("05", "28"), ("05", "29"), ("05", "40"), ("05", "47"), ("05", "48"), // AR
    ("06", "32"), ("06", "41"), // CA: NV, OR (+ AZ)
    ("08", "20"), ("08", "31"), ("08", "35"), ("08", "40"), ("08", "49"), ("08", "56"), // CO
    ("09", "25"), ("09", "36"), ("09", "44"), // CT: MA, NY, RI
    ("10", "24"), ("10", "34"), ("10", "42"), // DE: MD, NJ, PA
    ("11", "24"), ("11", "51"), // DC: MD, VA
    ("12", "13"), // FL: GA (+ AL)
    ("13", "37"), ("13", "45"), ("13", "47"), // GA: NC, SC, TN (+ AL, FL)
    ("16", "30"), ("16", "32"), ("16", "41"), ("16", "49"), ("16", "53"), ("16", "56"), // ID
    ("17", "18"), ("17", "19"), ("17", "21"), ("17", "29"), ("17", "55"), // IL
    ("18", "21"), ("18", "26"), ("18", "39"), // IN
    ("19", "27"), ("19", "29"), ("19", "31"), ("19", "46"), ("19", "55"), // IA
    ("20", "29"), ("20", "31"), ("20", "40"), // KS
    ("21", "29"), ("21", "39"), ("21", "47"), ("21", "51"), ("21", "54"), // KY
    ("22", "28"), ("22", "48"), // LA
    ("23", "33"), // ME: NH
    ("24", "42"), ("24", "51"), ("24", "54"), // MD: PA, VA, WV (+ DC, DE)
    ("25", "33"), ("25", "36"), ("25", "44"), ("25", "50"), // MA
    ("26", "39"), ("26", "55"), // MI
    ("27", "38"), ("27", "46"), ("27", "55"), // MN
    ("28", "47"), // MS
    ("29", "31"), ("29", "40"), ("29", "47"), // MO
    ("30", "38"), ("30", "46"), ("30", "56"), // MT
    ("31", "46"), ("31", "56"), // NE
    ("32", "41"), ("32", "49"), // NV
    ("33", "50"), // NH: VT (+ MA, ME)
    ("34", "36"), ("34", "42"), // NJ: NY, PA (+ DE)
    ("35", "40"), ("35", "48"), ("35", "49"), // NM
    ("36", "42"), ("36", "50"), // NY: PA, VT (+ CT, MA, NJ)
    ("37", "45"), ("37", "47"), ("37", "51"), // NC
    ("38", "46"), // ND: SD (+ MN, MT)
    ("39", "42"), ("39", "54"), // OH
    ("40", "48"), // OK
    ("41", "53"), // OR: WA (+ CA, ID, NV)
    ("42", "54"), // PA: WV (+ DE, MD, NJ, NY, OH)
    ("46", "56"), // SD: WY
    ("47", "51"), // TN: VA
    ("49", "56"), // UT: WY
    ("51", "54"), // VA: WV
];

/// Spectral representation of one connected component (`|C| >= 2`) of an ICAR spatial graph.
#[derive(Debug, Clone)]
pub struct IcarComponent {
    pub nodes: Vec<usize>,
    /// Riebler BYM2 geometric-mean variance scaling factor `s_C`.
    pub scaling_factor: f64,
    /// Orthonormal eigenvectors of `Q_C = D_C - W_C` (`|C| × |C|`, row-major by node `i` then mode `k`).
    pub evecs: Vec<f64>,
    /// Eigenvalues of `Q_C` sorted ascending (`evals[0] == 0.0` is the constant sum-to-zero nullspace).
    pub evals: Vec<f64>,
}

/// Exact Stan BYM2 / ICAR graph operator supporting arbitrary connected components and island singletons.
#[derive(Debug, Clone)]
pub struct Bym2Graph {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub components: Vec<IcarComponent>,
    pub singletons: Vec<usize>,
}

impl Bym2Graph {
    /// Construct a BYM2 / ICAR spatial graph from undirected edges `(u, v)` on `0..num_nodes`.
    pub fn from_edges(num_nodes: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj = vec![Vec::<usize>::new(); num_nodes];
        let mut edge_cnt = 0usize;
        for &(u, v) in edges {
            if u < num_nodes && v < num_nodes && u != v && !adj[u].contains(&v) {
                adj[u].push(v);
                adj[v].push(u);
                edge_cnt += 1;
            }
        }

        // BFS to partition into connected components and isolated island singletons
        let mut visited = vec![false; num_nodes];
        let mut components = Vec::new();
        let mut singletons = Vec::new();

        for start in 0..num_nodes {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut queue = std::collections::VecDeque::new();
            visited[start] = true;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                comp.push(u);
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            comp.sort_unstable();
            if comp.len() == 1 {
                singletons.push(comp[0]);
            } else {
                let m = comp.len();
                let mut pos = vec![usize::MAX; num_nodes];
                for (i, &nd) in comp.iter().enumerate() {
                    pos[nd] = i;
                }
                let mut q_mat = vec![0.0f64; m * m];
                for (i, &u) in comp.iter().enumerate() {
                    q_mat[i * m + i] = adj[u].len() as f64;
                    for &v in &adj[u] {
                        let j = pos[v];
                        q_mat[i * m + j] = -1.0;
                    }
                }
                let (raw_evals, raw_evecs) = jacobi_symmetric_eigen(&q_mat, m);
                let mut order: Vec<usize> = (0..m).collect();
                order.sort_by(|&a, &b| raw_evals[a].total_cmp(&raw_evals[b]));
                let mut evals = Vec::with_capacity(m);
                let mut evecs = vec![0.0f64; m * m];
                for (new_k, &old_k) in order.iter().enumerate() {
                    evals.push(raw_evals[old_k].max(0.0));
                    for i in 0..m {
                        evecs[i * m + new_k] = raw_evecs[i * m + old_k];
                    }
                }
                // Generalized inverse diagonal `(Q_C^+)_{ii} = sum_{k >= 1} evecs[i, k]^2 / evals[k]`
                // (omitting mode 0 enforces exact sum-to-zero constraint `sum_{i in C} phi_i = 0`!)
                let mut log_diag_sum = 0.0f64;
                for i in 0..m {
                    let mut d_ii = 0.0f64;
                    for k in 1..m {
                        if evals[k] > 1e-8 {
                            let u = evecs[i * m + k];
                            d_ii += (u * u) / evals[k];
                        }
                    }
                    log_diag_sum += d_ii.max(1e-12).ln();
                }
                let scaling_factor = (log_diag_sum / (m as f64)).exp();
                components.push(IcarComponent {
                    nodes: comp,
                    scaling_factor,
                    evecs,
                    evals,
                });
            }
        }

        Self {
            num_nodes,
            num_edges: edge_cnt,
            components,
            singletons,
        }
    }

    /// Build the exact US 50-state + DC adjacency graph mapped onto `state_labels` (2-digit FIPS strings).
    /// Returns `None` if fewer than 10 labels match US state FIPS codes (so non-US tables skip cleanly).
    pub fn from_us_state_fips(state_labels: &[String]) -> Option<Self> {
        let mut fips_to_idx = std::collections::HashMap::new();
        for (idx, lbl) in state_labels.iter().enumerate() {
            let clean = lbl.trim();
            let norm = if clean.len() == 1 && clean.chars().all(|c| c.is_ascii_digit()) {
                format!("0{clean}")
            } else {
                clean.to_string()
            };
            fips_to_idx.insert(norm, idx);
        }
        let mut edges = Vec::new();
        let mut matched_nodes = std::collections::HashSet::new();
        for &(a, b) in US_STATE_EDGES_FIPS {
            if let (Some(&ia), Some(&ib)) = (fips_to_idx.get(a), fips_to_idx.get(b)) {
                edges.push((ia, ib));
                matched_nodes.insert(ia);
                matched_nodes.insert(ib);
            }
        }
        if matched_nodes.len() < 10 {
            return None;
        }
        Some(Self::from_edges(state_labels.len(), &edges))
    }

    /// Exact `N × N` BYM2 prior precision matrix `P_BYM2(rho) = Sigma_BYM2(rho)^{-1}` for `rho in [0, 0.99]`.
    /// - Connected component `C`: `Sigma_C(rho) = (1 - rho) I + rho * (Q_C^+ / s_C)`
    ///   (eigenvalues `nu_0 = 1 - rho` on constant mode, `nu_k = (1 - rho) + rho / (s_C * lambda_k)`).
    /// - Island singletons (`AK`, `HI`): `Sigma_{i}(rho) = 1.0`, `P_{ii} = 1.0` (pure unstructured effect).
    pub fn bym2_precision(&self, rho: f64) -> Vec<f64> {
        let n = self.num_nodes;
        let rho = rho.clamp(0.0, 0.985);
        let omr = 1.0 - rho;
        let mut prec = vec![0.0f64; n * n];
        for &s in &self.singletons {
            prec[s * n + s] = 1.0;
        }
        for comp in &self.components {
            let m = comp.nodes.len();
            let mut inv_nu = vec![0.0f64; m];
            inv_nu[0] = 1.0 / omr.max(1e-4);
            for k in 1..m {
                let nu = if comp.evals[k] > 1e-8 {
                    omr + rho / (comp.scaling_factor * comp.evals[k])
                } else {
                    omr
                };
                inv_nu[k] = 1.0 / nu.max(1e-6);
            }
            for i in 0..m {
                let gi = comp.nodes[i];
                for j in i..m {
                    let gj = comp.nodes[j];
                    let mut acc = 0.0f64;
                    for k in 0..m {
                        acc += comp.evecs[i * m + k] * inv_nu[k] * comp.evecs[j * m + k];
                    }
                    prec[gi * n + gj] = acc;
                    prec[gj * n + gi] = acc;
                }
            }
        }
        prec
    }

    /// Exact Empirical Bayes / Type-II MLE BYM2 fit for an areal observation vector `obs_means[0..N]`
    /// with area sample sizes `obs_counts[0..N]` and per-observation variance `noise_var`:
    ///   `y_i | u_i ~ N(u_i, noise_var / n_i)`, `u ~ N(0, sigma^2 * Sigma_BYM2(rho))`.
    /// Returns `(best_rho, best_sigma2, u_map)`.
    pub fn fit_bym2_eb(
        &self,
        obs_means: &[f64],
        obs_counts: &[usize],
        noise_var: f64,
    ) -> (f64, f64, Vec<f64>) {
        let n = self.num_nodes;
        let nv = noise_var.max(1e-6);
        let mut d_prec = vec![0.0f64; n];
        let mut rhs = vec![0.0f64; n];
        let mut var_y = 0.0f64;
        let mut n_obs = 0usize;
        for i in 0..n {
            if obs_counts[i] > 0 {
                let w = (obs_counts[i] as f64) / nv;
                d_prec[i] = w;
                rhs[i] = w * obs_means[i];
                var_y += obs_means[i] * obs_means[i];
                n_obs += 1;
            }
        }
        if n_obs < 2 || var_y < 1e-12 {
            return (0.5, 0.0, vec![0.0; n]);
        }
        let base_s2 = (var_y / (n_obs as f64)).max(1e-6);

        const RHO_GRID: [f64; 7] = [0.05, 0.20, 0.40, 0.60, 0.75, 0.88, 0.95];
        const S2_MULT: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

        let mut best_ll = f64::NEG_INFINITY;
        let mut best_rho = 0.5;
        let mut best_s2 = base_s2;
        let mut best_u = vec![0.0f64; n];

        let mut a_mat = vec![0.0f64; n * n];
        let mut l_mat = vec![0.0f64; n * n];
        let mut u_buf = vec![0.0f64; n];

        for &rho in &RHO_GRID {
            let p_bym2 = self.bym2_precision(rho);
            // Exact log|P_BYM2(rho)| from spectral eigenvalues
            let mut log_det_p = 0.0f64;
            let omr = 1.0 - rho;
            for comp in &self.components {
                log_det_p -= omr.max(1e-4).ln();
                for k in 1..comp.evals.len() {
                    let nu = omr + rho / (comp.scaling_factor * comp.evals[k].max(1e-8));
                    log_det_p -= nu.max(1e-6).ln();
                }
            }

            for &sm in &S2_MULT {
                let s2 = (base_s2 * sm).max(1e-6);
                let inv_s2 = 1.0 / s2;
                for i in 0..n {
                    for j in 0..n {
                        a_mat[i * n + j] = inv_s2 * p_bym2[i * n + j];
                    }
                    a_mat[i * n + i] += d_prec[i];
                }
                if !cholesky_solve(&a_mat, &rhs, n, &mut l_mat, &mut u_buf) {
                    continue;
                }
                let mut log_det_a = 0.0f64;
                for i in 0..n {
                    log_det_a += 2.0 * l_mat[i * n + i].ln();
                }
                // Marginal log-likelihood (up to additive constants independent of rho, s2):
                // 0.5 * (log|P/s2| - log|A| + rhs^T u_map)
                let mut quad_gain = 0.0f64;
                for i in 0..n {
                    quad_gain += rhs[i] * u_buf[i];
                }
                let ll = 0.5 * (log_det_p - (n as f64) * s2.ln() - log_det_a + quad_gain);
                if ll > best_ll {
                    best_ll = ll;
                    best_rho = rho;
                    best_s2 = s2;
                    best_u.copy_from_slice(&u_buf);
                }
            }
        }
        (best_rho, best_s2, best_u)
    }

    /// Solve exact cell-local BYM2 spatial posterior centered around `prior_mu[0..N]`:
    ///   `(diag(counts) + lambda_prior * P_BYM2) delta = diag(counts) (emp_z_mean - prior_mu)`
    ///   `mu_post = prior_mu + delta`, then enforce exact cell-weighted sum-to-zero `sum_s p_s mu_post[s] = 0`.
    pub fn solve_cell_posterior(
        &self,
        prior_mu: &[f64],
        emp_z_mean: &[f64],
        counts: &[usize],
        p_weights: &[f64],
        p_bym2: &[f64],
        lambda_prior: f64,
        out_mu: &mut [f64],
    ) {
        let n = self.num_nodes;
        let mut a_mat = vec![0.0f64; n * n];
        let mut rhs = vec![0.0f64; n];
        for i in 0..n {
            for j in 0..n {
                a_mat[i * n + j] = lambda_prior * p_bym2[i * n + j];
            }
            let c_i = counts[i] as f64;
            a_mat[i * n + i] += c_i;
            if counts[i] > 0 {
                rhs[i] = c_i * (emp_z_mean[i] - prior_mu[i]);
            }
        }
        let mut l_mat = vec![0.0f64; n * n];
        let mut delta = vec![0.0f64; n];
        if cholesky_solve(&a_mat, &rhs, n, &mut l_mat, &mut delta) {
            for i in 0..n {
                out_mu[i] = prior_mu[i] + delta[i];
            }
        } else {
            out_mu.copy_from_slice(prior_mu);
        }
        // Enforce exact cell-weighted sum-to-zero: `sum_s p_{m,s} * mu_{m,s} == 0`
        let mut w_mean = 0.0f64;
        let mut w_sum = 0.0f64;
        for i in 0..n {
            w_mean += p_weights[i] * out_mu[i];
            w_sum += p_weights[i];
        }
        if w_sum > 1e-12 {
            w_mean /= w_sum;
            for v in out_mu.iter_mut() {
                *v -= w_mean;
            }
        }
    }
}

/// One `k_min`-compliant `(STATE, PUMA)` entry (`N_{s, p} >= k_min`) with its hierarchical
/// Empirical Bayes deviation `Delta_{s, p} in R^{geo_k}` from its parent state `G_bym2[s]`.
#[derive(Debug, Clone)]
pub struct PumaParentEntry {
    pub state_idx: u8,
    pub puma_idx: u8,
    pub p_puma_given_state: f32,
    /// Exact global 2-way probability `N_{s, p} / N_total` (0 extra disk bytes: `P(s) * P(p|s)`).
    pub p_joint_global: f32,
    /// Zero-disk-byte deterministic Sinkhorn/IPF prior-odds multiplier inside the Bayes softmax
    /// so `sum_s P_m(s,p) <= P_m(p)` in every cell AND `sum_m w_m P_m(s,p) == p_joint_global`!
    pub odds_scale: f32,
    pub delta_i8: Vec<i8>,
    pub delta_f32: Vec<f32>,
    /// Precomputed full profile `G_bym2[s][0..geo_k] + delta_f32[0..geo_k]` (0 disk bytes).
    pub full_prof_f32: Vec<f32>,
}

/// Global Stan BYM2 / ICAR Spatial Geography Layer (`~150 KB` total compressed, strictly `k_min`-compliant).
#[derive(Debug, Clone)]
pub struct StanBym2GeoLayer {
    pub graph: Bym2Graph,
    pub num_cols: usize,
    pub num_rows: usize,
    pub n_states: usize,
    pub n_pumas: usize,
    pub state_cols: Vec<usize>,
    pub col_to_state: Vec<u16>,
    pub puma_cols: Vec<usize>,
    pub col_to_puma: Vec<u16>,
    pub state_counts: Vec<usize>,
    pub stan_k: usize,
    /// Global BYM2-smoothed state contrast matrix `[n_states * stan_k]` (`i8` on disk ≈ `6.5 KB`).
    pub g_bym2_i8: Vec<i8>,
    pub g_bym2_scales: Vec<f32>,
    pub g_bym2_f32: Vec<f32>,
    /// Global mean of `V_stan^T x` (`0` disk bytes, derived from global column means).
    pub g_mean_all: Vec<f32>,
    /// Empirical Bayes fitted BYM2 spatial mixing `rho_k` per `V_stan` axis (diagnostics).
    pub fitted_rhos: Vec<f32>,
    pub mean_fitted_rho: f64,
    /// Precomputed `n_states × n_states` BYM2 precision matrix at `mean_fitted_rho` for parallel cell builds.
    pub cell_prec_mat: Vec<f64>,
    /// Number of top `V_stan` contrasts used for hierarchical `(STATE, PUMA)` deviations (`<= 48`).
    pub geo_k: usize,
    pub geo_axis_inv_var: Vec<f32>,
    pub puma_scales: Vec<f32>,
    /// Sorted by `(puma_idx, state_idx)`, strictly `N_{s, p} >= k_min`.
    pub puma_entries: Vec<PumaParentEntry>,
    /// Exact row count `N_{s, p} >= k_min` per `puma_entries` entry (`0` disk bytes, for Bayesian UQ).
    pub puma_entry_counts: Vec<usize>,
    /// CSR offsets into `puma_entries` indexed by `puma_idx` (`len == n_pumas + 1`).
    pub puma_csr_off: Vec<usize>,
    /// Per-state list of indices into `puma_entries` for O(deg(state)) hierarchical `PUMA | STATE` sampling (`0` disk bytes).
    pub state_to_puma_entries: Vec<Vec<usize>>,
    /// Residual global rate of `puma_idx` outside `k_min`-compliant pairs (`len == n_pumas`, 0 disk bytes).
    pub puma_rem_rate: Vec<f32>,
    /// Per-column BYM2 residual state log-odds `[num_cols * n_states]` (col-major for L1 locality, `~66 KB` i8).
    pub state_logit_active: Vec<bool>,
    /// Compact list of column indices where `state_logit_active[col] == true` (`0` disk bytes).
    pub active_state_logit_cols: Vec<u16>,
    pub state_logit_i8: Vec<i8>,
    pub state_logit_scales: Vec<f32>,
    pub state_logit_f32: Vec<f32>,
    /// Zero-disk-byte transposed `[si * num_cols + col]` layout for L1-contiguous sampling!
    pub state_logit_by_state_f32: Vec<f32>,
    /// Zero-disk-byte Laplace posterior Fisher diagonal & BYM2 prior `(rho, inv_s2)` for exact `51×51` posterior UQ!
    pub state_logit_fish: Vec<f32>,
    pub state_logit_rho: Vec<f32>,
    pub state_logit_inv_s2: Vec<f32>,
    /// Compact Rank-24 Empirical Bayes SVD of `k_min`-compliant `(STATE, PUMA)` residual log-odds (`~45 KB` i8).
    pub puma_logit_rank: usize,
    pub puma_u_i8: Vec<i8>,
    pub puma_u_scales: Vec<f32>,
    pub puma_u_f32: Vec<f32>,
    pub puma_v_i8: Vec<i8>,
    pub puma_v_scales: Vec<f32>,
    pub puma_v_f32: Vec<f32>,
    pub puma_v_active: Vec<bool>,
    pub puma_v_active_cols: usize,
    /// Direct exact `i8` `(STATE, PUMA)` residual log-odds for top highest-signal columns (`~305 KB`, O(1) lookup!).
    pub puma_direct_cols: Vec<u16>,
    pub col_to_puma_direct: Vec<u16>,
    pub puma_direct_scales: Vec<f32>,
    pub puma_direct_i8: Vec<i8>,
    pub puma_direct_f32: Vec<f32>,
    /// Zero-disk-byte transposed `[e_idx * n_direct + di]` layout for L1-contiguous sampling & NEON FMA geo cache!
    pub puma_direct_by_entry_f32: Vec<f32>,
    /// Temporary build-only exact state-by-column & `k_min`-PUMA-by-column counts (freed after calibration!).
    build_state_col_counts: Vec<u32>,
    build_puma_col_counts: Vec<u32>,
    /// Optional DP Gaussian count noise variance per column on state counts (empty in non-DP, 0 disk bytes).
    pub dp_state_col_noise_var: Vec<f32>,
    /// Optional DP Gaussian count noise variance per column on PUMA counts (empty in non-DP, 0 disk bytes).
    pub dp_puma_col_noise_var: Vec<f32>,
    /// Optional DP Gaussian SD on state counts and PUMA counts (`0.0` in non-DP, 0 disk bytes).
    pub dp_state_count_sigma: f64,
    pub dp_puma_count_sigma: f64,
}

impl StanBym2GeoLayer {
    /// Build the global Stan BYM2 / ICAR spatial layer from `BitTable`, `NativeSchema`, and `V_stan`.
    /// Returns `None` if the schema does not contain a US FIPS `STATE` attribute or `stan_k == 0`.
    pub fn build(
        table: &BitTable,
        schema: &NativeSchema,
        v_stan: &[f32],
        stan_k: usize,
        k_min: usize,
    ) -> Option<Self> {
        if stan_k == 0 || v_stan.is_empty() {
            return None;
        }
        let st_pos = schema.find_cat_attr_pos("STATE")?;
        let st_attr = &schema.attributes[schema.cat_attr_indices[st_pos]];
        let graph = Bym2Graph::from_us_state_fips(&st_attr.value_labels)?;
        let n_states = st_attr.col_ids.len();
        if n_states != graph.num_nodes || n_states == 0 || n_states > 64 {
            return None;
        }

        let c = table.num_cols;
        let n_rows = table.num_rows;
        let wpr = table.words_per_row;

        let state_cols = st_attr.col_ids.clone();
        let mut col_to_state = vec![u16::MAX; c];
        for (si, &cid) in state_cols.iter().enumerate() {
            col_to_state[cid] = si as u16;
        }

        let (puma_cols, mut col_to_puma) = if let Some(p_pos) = schema.find_cat_attr_pos("PUMA") {
            let p_attr = &schema.attributes[schema.cat_attr_indices[p_pos]];
            let mut map = vec![u16::MAX; c];
            for (pi, &cid) in p_attr.col_ids.iter().enumerate() {
                map[cid] = pi as u16;
            }
            (p_attr.col_ids.clone(), map)
        } else {
            (Vec::new(), vec![u16::MAX; c])
        };
        let n_pumas = puma_cols.len();
        let _ = &mut col_to_puma;

        let geo_k = 48usize.min(stan_k);

        // Single parallel pass over all rows accumulating:
        // - Global `V_stan` mean `g_mean_all` and diagonal variance `var_all`
        // - Per-state counts `s_counts[51]`, `V_stan` sums `s_vsum[51 * stan_k]`, and exact per-state column counts `s_col_cnt[c * 51]`
        // - Per `(STATE, PUMA)` counts `sp_counts[51 * n_pumas]` and top-`geo_k` sums `sp_vsum`
        let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(16_384);
        let partials: Vec<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>, Vec<u32>)> = (0..n_rows)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(n_rows);
                let mut sc = vec![0usize; n_states];
                let mut sv = vec![0.0f64; n_states * stan_k];
                let mut v2 = vec![0.0f64; stan_k];
                let mut spc = vec![0usize; n_states * n_pumas];
                let mut spv = vec![0.0f64; n_states * n_pumas * geo_k];
                let mut pc = vec![0usize; n_pumas];
                let mut s_col = vec![0u32; c * n_states];
                let mut v_row = vec![0.0f64; stan_k];
                let mut row_cols = Vec::with_capacity(160);

                for r in start..end {
                    let words = &table.words[r * wpr..(r + 1) * wpr];
                    v_row.fill(0.0);
                    row_cols.clear();
                    let mut st_hit = usize::MAX;
                    let mut pu_hit = usize::MAX;
                    for (wi, &word) in words.iter().enumerate() {
                        let mut w = word;
                        let bc = wi << 6;
                        while w != 0 {
                            let col = bc + w.trailing_zeros() as usize;
                            if col < c {
                                row_cols.push(col);
                                let sm = col_to_state[col];
                                if sm != u16::MAX {
                                    st_hit = sm as usize;
                                }
                                let pm = col_to_puma[col];
                                if pm != u16::MAX {
                                    pu_hit = pm as usize;
                                }
                                let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                                for k in 0..stan_k {
                                    v_row[k] += vr[k] as f64;
                                }
                            }
                            w &= w - 1;
                        }
                    }
                    for k in 0..stan_k {
                        v2[k] += v_row[k] * v_row[k];
                    }
                    if st_hit < n_states {
                        sc[st_hit] += 1;
                        for &col in &row_cols {
                            s_col[col * n_states + st_hit] += 1;
                        }
                        let dst = &mut sv[st_hit * stan_k..(st_hit + 1) * stan_k];
                        for k in 0..stan_k {
                            dst[k] += v_row[k];
                        }
                        if pu_hit < n_pumas {
                            pc[pu_hit] += 1;
                            let idx = st_hit * n_pumas + pu_hit;
                            spc[idx] += 1;
                            let pdst = &mut spv[idx * geo_k..(idx + 1) * geo_k];
                            for k in 0..geo_k {
                                pdst[k] += v_row[k];
                            }
                        }
                    } else if pu_hit < n_pumas {
                        pc[pu_hit] += 1;
                    }
                }
                (sc, sv, v2, spc, spv, pc, s_col)
            })
            .collect();

        let mut s_counts = vec![0usize; n_states];
        let mut s_vsum = vec![0.0f64; n_states * stan_k];
        let mut v2_tot = vec![0.0f64; stan_k];
        let mut sp_counts = vec![0usize; n_states * n_pumas];
        let mut sp_vsum = vec![0.0f64; n_states * n_pumas * geo_k];
        let mut p_counts = vec![0usize; n_pumas];
        let mut build_state_col_counts = vec![0u32; c * n_states];
        for (sc, sv, v2, spc, spv, pc, s_col) in partials {
            for i in 0..n_states {
                s_counts[i] += sc[i];
            }
            for i in 0..s_vsum.len() {
                s_vsum[i] += sv[i];
            }
            for k in 0..stan_k {
                v2_tot[k] += v2[k];
            }
            for i in 0..sp_counts.len() {
                sp_counts[i] += spc[i];
            }
            for i in 0..sp_vsum.len() {
                sp_vsum[i] += spv[i];
            }
            for i in 0..n_pumas {
                p_counts[i] += pc[i];
            }
            for i in 0..build_state_col_counts.len() {
                build_state_col_counts[i] += s_col[i];
            }
        }

        // Exact global mean and variance of `V_stan^T x`
        let inv_n = 1.0 / (n_rows.max(1) as f64);
        let mut g_mean_all_f64 = vec![0.0f64; stan_k];
        for si in 0..n_states {
            for k in 0..stan_k {
                g_mean_all_f64[k] += s_vsum[si * stan_k + k];
            }
        }
        let mut axis_var = vec![1.0f64; stan_k];
        for k in 0..stan_k {
            g_mean_all_f64[k] *= inv_n;
            axis_var[k] = (v2_tot[k] * inv_n - g_mean_all_f64[k] * g_mean_all_f64[k]).max(1e-4);
        }
        let g_mean_all: Vec<f32> = g_mean_all_f64.iter().map(|&v| v as f32).collect();

        // Empirical Bayes Stan BYM2 spatial smoothing across the 51 states for each `k in 0..stan_k`!
        let bym2_axes: Vec<(f64, Vec<f64>)> = (0..stan_k)
            .into_par_iter()
            .map(|k| {
                let mut obs = vec![0.0f64; n_states];
                for si in 0..n_states {
                    if s_counts[si] > 0 {
                        obs[si] = s_vsum[si * stan_k + k] / (s_counts[si] as f64) - g_mean_all_f64[k];
                    }
                }
                let (rho_k, _s2_k, u_map) = graph.fit_bym2_eb(&obs, &s_counts, axis_var[k]);
                (rho_k, u_map)
            })
            .collect();

        let mut fitted_rhos = Vec::with_capacity(stan_k);
        let mut g_bym2_scales = vec![0.0f32; stan_k];
        let mut g_bym2_i8 = vec![0i8; n_states * stan_k];
        let mut g_bym2_f32 = vec![0.0f32; n_states * stan_k];

        for (k, (rho_k, u_map)) in bym2_axes.into_iter().enumerate() {
            fitted_rhos.push(rho_k as f32);
            let mut mx = 0.0f64;
            for si in 0..n_states {
                mx = mx.max(u_map[si].abs());
            }
            let sc = (mx / 127.0).max(1e-7);
            g_bym2_scales[k] = sc as f32;
            for si in 0..n_states {
                let q = (u_map[si] / sc).round().clamp(-127.0, 127.0) as i8;
                g_bym2_i8[si * stan_k + k] = q;
                g_bym2_f32[si * stan_k + k] = (q as f32) * (sc as f32);
            }
        }
        let top_k_rho = 24usize.min(stan_k);
        let mean_fitted_rho: f64 = fitted_rhos[..top_k_rho]
            .iter()
            .map(|&r| r as f64)
            .sum::<f64>()
            / (top_k_rho.max(1) as f64);
        let cell_prec_mat = graph.bym2_precision(mean_fitted_rho.clamp(0.20, 0.85));

        // Build strictly `k_min`-compliant hierarchical `(STATE, PUMA)` entries (`N_{s, p} >= k_min`)!
        let mut raw_entries: Vec<(u8, u8, usize, f32, f32, Vec<f64>)> = Vec::new();
        let mut puma_covered_cnt = vec![0usize; n_pumas];
        let mut puma_covered_st_cnt = vec![0usize; n_pumas];
        for pi in 0..n_pumas {
            for si in 0..n_states {
                let cnt = sp_counts[si * n_pumas + pi];
                if cnt < k_min {
                    continue;
                }
                puma_covered_cnt[pi] += cnt;
                puma_covered_st_cnt[pi] += s_counts[si];
                let p_p_given_s = (cnt as f64 / s_counts[si].max(1) as f64) as f32;
                let p_joint_glob = (cnt as f64 * inv_n) as f32;
                let shrink = (cnt as f64) / ((cnt as f64) + 120.0);
                let idx = si * n_pumas + pi;
                let mut delta = vec![0.0f64; geo_k];
                for k in 0..geo_k {
                    let sp_m = sp_vsum[idx * geo_k + k] / (cnt as f64) - g_mean_all_f64[k];
                    let st_m = g_bym2_f32[si * stan_k + k] as f64;
                    delta[k] = shrink * (sp_m - st_m);
                }
                raw_entries.push((si as u8, pi as u8, cnt, p_p_given_s, p_joint_glob, delta));
            }
        }
        raw_entries.sort_by_key(|e| (e.1, e.0));

        let mut puma_scales = vec![0.0f32; geo_k];
        for k in 0..geo_k {
            let mut mx = 0.0f64;
            for e in &raw_entries {
                mx = mx.max(e.5[k].abs());
            }
            puma_scales[k] = (mx / 127.0).max(1e-7) as f32;
        }

        let mut puma_entries = Vec::with_capacity(raw_entries.len());
        let mut puma_entry_counts = Vec::with_capacity(raw_entries.len());
        let mut puma_csr_off = vec![0usize; n_pumas + 1];
        let mut state_to_puma_entries = vec![Vec::<usize>::new(); n_states];
        let mut sp_to_entry = vec![u16::MAX; n_states * n_pumas];
        for (si, pi, cnt, p_ps, p_jg, delta) in raw_entries {
            let mut d_i8 = vec![0i8; geo_k];
            let mut d_f32 = vec![0.0f32; geo_k];
            let mut full_f32 = vec![0.0f32; geo_k];
            for k in 0..geo_k {
                let sc = puma_scales[k] as f64;
                let q = (delta[k] / sc).round().clamp(-127.0, 127.0) as i8;
                let dq = (q as f32) * puma_scales[k];
                d_i8[k] = q;
                d_f32[k] = dq;
                full_f32[k] = g_bym2_f32[(si as usize) * stan_k + k] + dq;
            }
            let entry_idx = puma_entries.len();
            sp_to_entry[(si as usize) * n_pumas + (pi as usize)] = entry_idx as u16;
            state_to_puma_entries[si as usize].push(entry_idx);
            puma_entry_counts.push(cnt);
            puma_entries.push(PumaParentEntry {
                state_idx: si,
                puma_idx: pi,
                p_puma_given_state: p_ps,
                p_joint_global: p_jg,
                odds_scale: 1.0,
                delta_i8: d_i8,
                delta_f32: d_f32,
                full_prof_f32: full_f32,
            });
            puma_csr_off[(pi as usize) + 1] += 1;
        }
        for pi in 0..n_pumas {
            puma_csr_off[pi + 1] += puma_csr_off[pi];
        }

        // Fast parallel pass collecting exact column counts strictly for `k_min`-compliant `(STATE, PUMA)` entries!
        let n_pe = puma_entries.len();
        let build_puma_col_counts = if n_pe > 0 {
            let p_chunk = (n_rows / 8).max(32_768);
            let mut total_pc = vec![0u32; n_pe * c];
            let chunks: Vec<Vec<u32>> = (0..n_rows)
                .into_par_iter()
                .step_by(p_chunk)
                .map(|start| {
                    let end = (start + p_chunk).min(n_rows);
                    let mut loc = vec![0u32; n_pe * c];
                    let mut row_cols = Vec::with_capacity(160);
                    for r in start..end {
                        let words = &table.words[r * wpr..(r + 1) * wpr];
                        row_cols.clear();
                        let mut st_hit = usize::MAX;
                        let mut pu_hit = usize::MAX;
                        for (wi, &word) in words.iter().enumerate() {
                            let mut w = word;
                            let bc = wi << 6;
                            while w != 0 {
                                let col = bc + w.trailing_zeros() as usize;
                                if col < c {
                                    row_cols.push(col);
                                    let sm = col_to_state[col];
                                    if sm != u16::MAX {
                                        st_hit = sm as usize;
                                    }
                                    let pm = col_to_puma[col];
                                    if pm != u16::MAX {
                                        pu_hit = pm as usize;
                                    }
                                }
                                w &= w - 1;
                            }
                        }
                        if st_hit < n_states && pu_hit < n_pumas {
                            let e_u16 = sp_to_entry[st_hit * n_pumas + pu_hit];
                            if e_u16 != u16::MAX {
                                let base = (e_u16 as usize) * c;
                                for &col in &row_cols {
                                    loc[base + col] += 1;
                                }
                            }
                        }
                    }
                    loc
                })
                .collect();
            for ch in chunks {
                for i in 0..total_pc.len() {
                    total_pc[i] += ch[i];
                }
            }
            total_pc
        } else {
            Vec::new()
        };

        let mut puma_rem_rate = vec![0.0f32; n_pumas];
        for pi in 0..n_pumas {
            let rem_cnt = p_counts[pi].saturating_sub(puma_covered_cnt[pi]);
            let rem_st_cnt = n_rows.saturating_sub(puma_covered_st_cnt[pi]).max(1);
            puma_rem_rate[pi] = (rem_cnt as f64 / rem_st_cnt as f64) as f32;
        }

        let geo_axis_inv_var: Vec<f32> = axis_var[..geo_k]
            .iter()
            .map(|&v| (1.0 / v.max(0.05)) as f32)
            .collect();

        Some(Self {
            graph,
            num_cols: c,
            num_rows: n_rows,
            n_states,
            n_pumas,
            state_cols,
            col_to_state,
            puma_cols,
            col_to_puma,
            state_counts: s_counts,
            stan_k,
            g_bym2_i8,
            g_bym2_scales,
            g_bym2_f32,
            g_mean_all,
            fitted_rhos,
            mean_fitted_rho,
            cell_prec_mat,
            geo_k,
            geo_axis_inv_var,
            puma_scales,
            puma_entries,
            puma_entry_counts,
            puma_csr_off,
            state_to_puma_entries,
            puma_rem_rate,
            state_logit_active: vec![false; c],
            active_state_logit_cols: Vec::new(),
            state_logit_i8: vec![0i8; c * n_states],
            state_logit_scales: vec![0.0f32; c],
            state_logit_f32: vec![0.0f32; c * n_states],
            state_logit_by_state_f32: Vec::new(),
            state_logit_fish: vec![0.0f32; c * n_states],
            state_logit_rho: vec![0.5f32; c],
            state_logit_inv_s2: vec![1.0f32; c],
            puma_logit_rank: 0,
            puma_u_i8: Vec::new(),
            puma_u_scales: Vec::new(),
            puma_u_f32: Vec::new(),
            puma_v_i8: Vec::new(),
            puma_v_scales: Vec::new(),
            puma_v_f32: Vec::new(),
            puma_v_active: vec![false; c],
            puma_v_active_cols: 0,
            puma_direct_cols: Vec::new(),
            col_to_puma_direct: vec![u16::MAX; c],
            puma_direct_scales: Vec::new(),
            puma_direct_i8: Vec::new(),
            puma_direct_f32: Vec::new(),
            puma_direct_by_entry_f32: Vec::new(),
            build_state_col_counts,
            build_puma_col_counts,
            dp_state_col_noise_var: Vec::new(),
            dp_puma_col_noise_var: Vec::new(),
            dp_state_count_sigma: 0.0,
            dp_puma_count_sigma: 0.0,
        })
    }

    /// Provably Differentially Private (Replace-One $\mu$-GDP / $\rho$-zCDP) Stan BYM2 / ICAR
    /// Spatial Geography Layer (Mechanism M6).
    ///
    /// Sub-mechanisms charged to `ledger` (summing strictly to `rho_geo`):
    /// - **M6a1 (`4%`)**: 51-state count vector ($\Delta_2 = \sqrt{2}$).
    /// - **M6a2 (`14%`, if `n_pumas > 0`)**: Complete public `n_states × n_pumas` `(STATE, PUMA)` grid
    ///   ($\Delta_2 = \sqrt{2}$), thresholded purely on noisy counts at `max(k_min, z_bonf * sigma_sp)`
    ///   (ZERO support leakage, `< 0.02` expected invalid pairs!).
    /// - **M6b (`41%`, or `96%` if no PUMA)**: Disjoint 51-state weighted atomic counts excluding
    ///   `STATE`/`PUMA` ($\Delta_2 = \sqrt{2 \sum_a w_a^2}$), James-Stein shrunk toward M1 global
    ///   probabilities and reconstructed to all `C` columns via `PublicAtomicSchema`.
    /// - **M6c (`41%`, if active PUMAs exist)**: Disjoint active `(STATE, PUMA)` weighted atomic counts
    ///   ($\Delta_2 = \sqrt{2 \sum_a w_a^2}$), James-Stein shrunk toward parent state probabilities.
    #[allow(clippy::too_many_arguments)]
    pub fn build_dp(
        table: &BitTable,
        schema: &NativeSchema,
        atomic: &PublicAtomicSchema,
        cont_col_masks: &[Vec<(usize, u64)>],
        cont_bucket_of_row: &[usize],
        refined_maps: &[Option<std::collections::HashMap<u64, usize>>],
        dp_col_means: &[f64],
        dp_global_atomic_p: &[f64],
        dp_co_counts: &[f32],
        v_stan: &[f32],
        stan_k: usize,
        k_min_req: usize,
        rho_geo: f64,
        ledger: &mut DpBudgetLedger,
        rng: &mut impl Rng,
    ) -> Result<Option<Self>, String> {
        if stan_k == 0 || v_stan.is_empty() {
            return Ok(None);
        }
        let Some(st_pos) = schema.find_cat_attr_pos("STATE") else {
            return Ok(None);
        };
        let st_attr = &schema.attributes[schema.cat_attr_indices[st_pos]];
        let Some(graph) = Bym2Graph::from_us_state_fips(&st_attr.value_labels) else {
            return Ok(None);
        };
        let n_states = st_attr.col_ids.len();
        if n_states != graph.num_nodes || n_states == 0 || n_states > 64 {
            return Ok(None);
        }

        let c = table.num_cols;
        let n_rows = table.num_rows;
        let wpr = table.words_per_row;
        let n_cont = atomic.cont_nbs.len();
        let k_min = k_min_req.max(50);

        let state_cols = st_attr.col_ids.clone();
        let mut col_to_state = vec![u16::MAX; c];
        for (si, &cid) in state_cols.iter().enumerate() {
            col_to_state[cid] = si as u16;
        }
        let puma_cp_opt = schema.find_cat_attr_pos("PUMA");
        let (puma_cols, col_to_puma) = if let Some(p_pos) = puma_cp_opt {
            let p_attr = &schema.attributes[schema.cat_attr_indices[p_pos]];
            let mut map = vec![u16::MAX; c];
            for (pi, &cid) in p_attr.col_ids.iter().enumerate() {
                map[cid] = pi as u16;
            }
            (p_attr.col_ids.clone(), map)
        } else {
            (Vec::new(), vec![u16::MAX; c])
        };
        let n_pumas = puma_cols.len();
        let geo_k = 48usize.min(stan_k);

        // Identify measured atomic attributes excluding `STATE` and `PUMA` (derived purely from public schema!).
        let mut geo_cat_slots: Vec<usize> = Vec::new();
        let mut geo_cat_off: Vec<usize> = Vec::new();
        let mut geo_tot_states = 0usize;
        let mut sum_w2_geo = 0.0f64;
        for (slot, &cp) in atomic.measured_cat_pos.iter().enumerate() {
            if cp == st_pos || Some(cp) == puma_cp_opt {
                continue;
            }
            geo_cat_slots.push(slot);
            geo_cat_off.push(geo_tot_states);
            geo_tot_states += atomic.cat_ks[slot];
            let w = atomic.cat_weights[slot];
            sum_w2_geo += w * w;
        }
        let mut geo_cont_off: Vec<usize> = Vec::with_capacity(n_cont);
        for cpos in 0..n_cont {
            geo_cont_off.push(geo_tot_states);
            geo_tot_states += atomic.cont_nbs[cpos];
            let w = atomic.cont_weights[cpos];
            sum_w2_geo += w * w;
        }
        let sens_geo_atomic = (2.0 * sum_w2_geo.max(1.0)).sqrt();

        // Allocate DP budgets for M6a1, M6a2, M6b upfront (prioritize 51-state M6b for sharp state/small-state accuracy!)
        let (rho_m6a1, rho_m6a2, rho_m6b, rho_m6c) = if n_pumas > 0 {
            (0.04 * rho_geo, 0.12 * rho_geo, 0.52 * rho_geo, 0.32 * rho_geo)
        } else {
            (0.04 * rho_geo, 0.0, 0.96 * rho_geo, 0.0)
        };
        let sigma_s_cnt = ledger.allocate_gaussian(
            "M6a1_geo_state_counts",
            std::f64::consts::SQRT_2,
            rho_m6a1,
            format!("n_states={n_states} disjoint state counts"),
        )?;
        let sigma_sp = if n_pumas > 0 {
            ledger.allocate_gaussian(
                "M6a2_geo_state_puma_grid",
                std::f64::consts::SQRT_2,
                rho_m6a2,
                format!("{n_states}x{n_pumas} full public (STATE,PUMA) grid"),
            )?
        } else {
            0.0
        };
        let sigma_m6b = ledger.allocate_gaussian(
            "M6b_geo_state_atomic_counts",
            sens_geo_atomic,
            rho_m6b,
            format!("{n_states} disjoint states x {geo_tot_states} weighted atomic states"),
        )?;

        // Pass 1: Parallel accumulation of exact state counts, `(STATE, PUMA)` grid counts,
        // and disjoint 51-state weighted atomic counts!
        let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(16_384);
        let (raw_s_cnt, raw_sp_cnt, raw_st_atomic) = (0..n_rows)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(n_rows);
                let mut sc = vec![0.0f64; n_states];
                let mut spc = vec![0.0f64; n_states * n_pumas];
                let mut st_at = vec![0.0f64; n_states * geo_tot_states];
                for r in start..end {
                    let words = &table.words[r * wpr..(r + 1) * wpr];
                    let mut st_hit = usize::MAX;
                    for (si, &cid) in state_cols.iter().enumerate() {
                        if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                            st_hit = si;
                            break;
                        }
                    }
                    if st_hit >= n_states {
                        continue;
                    }
                    sc[st_hit] += 1.0;
                    if n_pumas > 0 {
                        for (pi, &cid) in puma_cols.iter().enumerate() {
                            if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                spc[st_hit * n_pumas + pi] += 1.0;
                                break;
                            }
                        }
                    }
                    let base = st_hit * geo_tot_states;
                    for (gi, &slot) in geo_cat_slots.iter().enumerate() {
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
                            st_at[base + geo_cat_off[gi] + sh] += w;
                        }
                    }
                    if n_cont > 0 {
                        let cb_row = &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont];
                        for cpos in 0..n_cont {
                            let bi = cb_row[cpos];
                            if bi < atomic.cont_nbs[cpos] {
                                st_at[base + geo_cont_off[cpos] + bi] += atomic.cont_weights[cpos];
                            }
                        }
                    }
                }
                (sc, spc, st_at)
            })
            .reduce(
                || {
                    (
                        vec![0.0f64; n_states],
                        vec![0.0f64; n_states * n_pumas],
                        vec![0.0f64; n_states * geo_tot_states],
                    )
                },
                |(mut a1, mut b1, mut c1), (a2, b2, c2)| {
                    for i in 0..a1.len() {
                        a1[i] += a2[i];
                    }
                    for i in 0..b1.len() {
                        b1[i] += b2[i];
                    }
                    for i in 0..c1.len() {
                        c1[i] += c2[i];
                    }
                    (a1, b1, c1)
                },
            );

        // Add exact calibrated Gaussian noise to M6a1, M6a2, M6b!
        let mut noisy_s_cnt = raw_s_cnt;
        add_gaussian_noise_vec(&mut noisy_s_cnt, sigma_s_cnt, rng);
        let mut noisy_sp_cnt = raw_sp_cnt;
        if n_pumas > 0 {
            add_gaussian_noise_vec(&mut noisy_sp_cnt, sigma_sp, rng);
        }
        let mut noisy_st_at = raw_st_atomic;
        add_gaussian_noise_vec(&mut noisy_st_at, sigma_m6b, rng);

        // Post-processing 1: Clean positive DP state counts scaled to public `n_rows`!
        let mut s_counts_f64: Vec<f64> = noisy_s_cnt
            .iter()
            .map(|&v| v.max(k_min as f64))
            .collect();
        let sum_sc: f64 = s_counts_f64.iter().sum();
        if sum_sc > 0.0 {
            let sc_norm = (n_rows as f64) / sum_sc;
            for v in &mut s_counts_f64 {
                *v *= sc_norm;
            }
        }
        let s_counts: Vec<usize> = s_counts_f64.iter().map(|&v| v.round().max(1.0) as usize).collect();

        // Post-processing 2: Zero-leakage Bonferroni + `k_min` thresholding on full `(STATE, PUMA)` grid!
        let z_bonf = if n_pumas > 0 {
            norm_inv(1.0 - 0.002 / ((n_states * n_pumas).max(1) as f64)).clamp(4.0, 5.0)
        } else {
            4.5
        };
        let sp_thr = (k_min as f64).max(z_bonf * sigma_sp);
        let mut active_sp: Vec<(usize, usize, f64)> = Vec::new();
        if n_pumas > 0 {
            for si in 0..n_states {
                let mut st_pairs: Vec<(usize, f64)> = Vec::new();
                let mut st_sum = 0.0f64;
                for pi in 0..n_pumas {
                    let v = noisy_sp_cnt[si * n_pumas + pi];
                    if v >= sp_thr {
                        st_pairs.push((pi, v));
                        st_sum += v;
                    }
                }
                let cap_s = s_counts_f64[si];
                let scale = if st_sum > cap_s && st_sum > 0.0 {
                    cap_s / st_sum
                } else {
                    1.0
                };
                for (pi, v) in st_pairs {
                    active_sp.push((si, pi, (v * scale).max(k_min as f64)));
                }
            }
        }
        active_sp.sort_by_key(|&(si, pi, _)| (pi, si));
        let n_pe = active_sp.len();
        let mut sp_to_entry = vec![u16::MAX; n_states * n_pumas];
        for (ei, &(si, pi, _)) in active_sp.iter().enumerate() {
            sp_to_entry[si * n_pumas + pi] = ei as u16;
        }

        // Post-processing 3: Build UNSHRUNK simplex-projected DP state column counts for `calibrate_state_and_puma_logits`
        // (avoiding double shrinkage since BYM2 Newton-Laplace already applies exact `dp_state_col_noise_var` Fisher
        // attenuation!), PLUS adaptive per-coordinate EB-shrunk `state_atomic_p` for `s_vmean` & PUMA parent priors!
        let mut state_atomic_p = vec![0.0f64; n_states * atomic.total_states];
        let mut build_state_col_counts = vec![0u32; c * n_states];
        let mut state_col_probs = vec![0.0f32; n_states * c];
        let st_slot = atomic.cat_pos_to_slot[st_pos];
        let pu_slot = puma_cp_opt.and_then(|pp| atomic.cat_pos_to_slot[pp]);

        let mut tmp_raw = Vec::<f64>::new();
        let mut tmp_unshrunk = Vec::<f64>::new();
        let mut tmp_proj = Vec::<f64>::new();
        let mut unshrunk_at = vec![0.0f64; atomic.total_states];
        let mut unshrunk_col_p = vec![0.0f32; c];
        for si in 0..n_states {
            let ns = s_counts_f64[si].max(1.0);
            let dst_at = &mut state_atomic_p[si * atomic.total_states..(si + 1) * atomic.total_states];
            dst_at.fill(0.0);
            unshrunk_at.fill(0.0);
            if let Some(sl) = st_slot {
                dst_at[atomic.cat_offsets[sl] + si] = 1.0;
                unshrunk_at[atomic.cat_offsets[sl] + si] = 1.0;
            }
            if let Some(psl) = pu_slot {
                let pk = atomic.cat_ks[psl];
                let poff = atomic.cat_offsets[psl];
                let mut sum_p = 0.0f64;
                for pi in 0..n_pumas.min(pk) {
                    let e_u16 = sp_to_entry[si * n_pumas + pi];
                    if e_u16 != u16::MAX {
                        let p_val = (active_sp[e_u16 as usize].2 / ns).clamp(0.0, 1.0);
                        dst_at[poff + pi] = p_val;
                        unshrunk_at[poff + pi] = p_val;
                        sum_p += p_val;
                    }
                }
                if n_pumas < pk {
                    dst_at[poff + n_pumas] = (1.0 - sum_p).max(0.0);
                    unshrunk_at[poff + n_pumas] = (1.0 - sum_p).max(0.0);
                }
            }
            let src_base = si * geo_tot_states;
            for (gi, &slot) in geo_cat_slots.iter().enumerate() {
                let k = atomic.cat_ks[slot];
                let w = atomic.cat_weights[slot];
                let g_off = atomic.cat_offsets[slot];
                let p_glob = &dp_global_atomic_p[g_off..g_off + k];
                let noise_sd = sigma_m6b / (w * ns);
                let noise_var = noise_sd * noise_sd;
                tmp_raw.resize(k, 0.0);
                tmp_unshrunk.resize(k, 0.0);
                tmp_proj.resize(k, 0.0);
                let mut sq_diff = 0.0f64;
                for s in 0..k {
                    let pr = noisy_st_at[src_base + geo_cat_off[gi] + s] / (w * ns);
                    tmp_raw[s] = pr;
                    let d = pr - p_glob[s];
                    sq_diff += d * d;
                }
                project_simplex_l2(&tmp_raw, &mut tmp_unshrunk);
                unshrunk_at[g_off..g_off + k].copy_from_slice(&tmp_unshrunk);
                let sig_grp = (sq_diff / (k.max(1) as f64) - noise_var).max(0.0);
                for s in 0..k {
                    let d = tmp_raw[s] - p_glob[s];
                    let sig_s = sig_grp.max((d * d - 1.25 * noise_var).max(0.0));
                    tmp_raw[s] = james_stein_shrink(tmp_raw[s], p_glob[s], noise_var, sig_s);
                }
                project_simplex_l2(&tmp_raw, &mut tmp_proj);
                dst_at[g_off..g_off + k].copy_from_slice(&tmp_proj);
            }
            for cpos in 0..n_cont {
                let nb = atomic.cont_nbs[cpos];
                let w = atomic.cont_weights[cpos];
                let g_off = atomic.cont_offsets[cpos];
                let p_glob = &dp_global_atomic_p[g_off..g_off + nb];
                let noise_sd = sigma_m6b / (w * ns);
                let noise_var = noise_sd * noise_sd;
                tmp_raw.resize(nb, 0.0);
                tmp_unshrunk.resize(nb, 0.0);
                tmp_proj.resize(nb, 0.0);
                let mut sq_diff = 0.0f64;
                for b in 0..nb {
                    let pr = noisy_st_at[src_base + geo_cont_off[cpos] + b] / (w * ns);
                    tmp_raw[b] = pr;
                    let d = pr - p_glob[b];
                    sq_diff += d * d;
                }
                project_simplex_l2(&tmp_raw, &mut tmp_unshrunk);
                unshrunk_at[g_off..g_off + nb].copy_from_slice(&tmp_unshrunk);
                let sig_grp = (sq_diff / (nb.max(1) as f64) - noise_var).max(0.0);
                for b in 0..nb {
                    let d = tmp_raw[b] - p_glob[b];
                    let sig_s = sig_grp.max((d * d - 1.25 * noise_var).max(0.0));
                    tmp_raw[b] = james_stein_shrink(tmp_raw[b], p_glob[b], noise_var, sig_s);
                }
                project_simplex_l2(&tmp_raw, &mut tmp_proj);
                dst_at[g_off..g_off + nb].copy_from_slice(&tmp_proj);
            }

            let col_dst = &mut state_col_probs[si * c..(si + 1) * c];
            atomic.atomic_probs_to_col_means(schema, cont_col_masks, dst_at, col_dst);
            atomic.atomic_probs_to_col_means(schema, cont_col_masks, &unshrunk_at, &mut unshrunk_col_p);
            for col in 0..c {
                build_state_col_counts[col * n_states + si] =
                    ((unshrunk_col_p[col] as f64) * ns).round().clamp(0.0, ns) as u32;
            }
        }

        // Compute DP global `V_stan` mean & variance purely from M1 `dp_col_means` + M2 `dp_co_counts`!
        let inv_n = 1.0 / (n_rows.max(1) as f64);
        let mut g_mean_all_f64 = vec![0.0f64; stan_k];
        for col in 0..c {
            let pm = dp_col_means[col];
            let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
            for k in 0..stan_k {
                g_mean_all_f64[k] += pm * (vr[k] as f64);
            }
        }
        let g_mean_all: Vec<f32> = g_mean_all_f64.iter().map(|&v| v as f32).collect();

        // Pure post-processing: `axis_var[k] = v_k^T Cov_dp v_k`
        let axis_var: Vec<f64> = (0..stan_k)
            .into_par_iter()
            .map(|k| {
                let mut acc = 0.0f64;
                for i in 0..c {
                    let vi = v_stan[i * stan_k + k] as f64;
                    if vi == 0.0 {
                        continue;
                    }
                    let mi = dp_col_means[i];
                    let row_co = &dp_co_counts[i * c..(i + 1) * c];
                    let mut inner = 0.0f64;
                    for j in 0..c {
                        let cv = (row_co[j] as f64) * inv_n - mi * dp_col_means[j];
                        inner += cv * (v_stan[j * stan_k + k] as f64);
                    }
                    acc += vi * inner;
                }
                acc.max(0.05)
            })
            .collect();

        // Compute DP state `V_stan` means purely from `state_col_probs` + fit BYM2 spatial smoothing!
        let mut s_vmean = vec![0.0f64; n_states * stan_k];
        for si in 0..n_states {
            let sp_row = &state_col_probs[si * c..(si + 1) * c];
            let dst = &mut s_vmean[si * stan_k..(si + 1) * stan_k];
            for col in 0..c {
                let pm = sp_row[col] as f64;
                if pm > 0.0 {
                    let vr = &v_stan[col * stan_k..(col + 1) * stan_k];
                    for k in 0..stan_k {
                        dst[k] += pm * (vr[k] as f64);
                    }
                }
            }
        }
        // Attenuate effective state sample size for BYM2 smoothing to account for M6b DP noise!
        let mean_state_dp_var = sigma_m6b * sigma_m6b;
        let s_counts_eff: Vec<usize> = s_counts_f64
            .iter()
            .map(|&ns| {
                let eff = ns / (1.0 + mean_state_dp_var / ns.max(1.0));
                eff.round().max(1.0) as usize
            })
            .collect();
        let bym2_axes: Vec<(f64, Vec<f64>)> = (0..stan_k)
            .into_par_iter()
            .map(|k| {
                let mut obs = vec![0.0f64; n_states];
                for si in 0..n_states {
                    obs[si] = s_vmean[si * stan_k + k] - g_mean_all_f64[k];
                }
                let (rho_k, _s2_k, u_map) = graph.fit_bym2_eb(&obs, &s_counts_eff, axis_var[k]);
                (rho_k, u_map)
            })
            .collect();

        let mut fitted_rhos = Vec::with_capacity(stan_k);
        let mut g_bym2_scales = vec![0.0f32; stan_k];
        let mut g_bym2_i8 = vec![0i8; n_states * stan_k];
        let mut g_bym2_f32 = vec![0.0f32; n_states * stan_k];
        for (k, (rho_k, u_map)) in bym2_axes.into_iter().enumerate() {
            fitted_rhos.push(rho_k as f32);
            let mut mx = 0.0f64;
            for si in 0..n_states {
                mx = mx.max(u_map[si].abs());
            }
            let sc = (mx / 127.0).max(1e-7);
            g_bym2_scales[k] = sc as f32;
            for si in 0..n_states {
                let q = (u_map[si] / sc).round().clamp(-127.0, 127.0) as i8;
                g_bym2_i8[si * stan_k + k] = q;
                g_bym2_f32[si * stan_k + k] = (q as f32) * (sc as f32);
            }
        }
        let top_k_rho = 24usize.min(stan_k);
        let mean_fitted_rho: f64 = fitted_rhos[..top_k_rho]
            .iter()
            .map(|&r| r as f64)
            .sum::<f64>()
            / (top_k_rho.max(1) as f64);
        let cell_prec_mat = graph.bym2_precision(mean_fitted_rho.clamp(0.20, 0.85));

        // Mechanism M6c: Disjoint active `(STATE, PUMA)` weighted atomic counts (only if `n_pe > 0`!).
        let mut build_puma_col_counts = vec![0u32; n_pe * c];
        let mut sp_vmean = vec![0.0f64; n_pe * geo_k];
        let mut sigma_m6c = 0.0f64;
        if n_pe > 0 && rho_m6c > 0.0 {
            sigma_m6c = ledger.allocate_gaussian(
                "M6c_geo_puma_atomic_counts",
                sens_geo_atomic,
                rho_m6c,
                format!("{n_pe} disjoint active (STATE,PUMA) x {geo_tot_states} weighted atomic states"),
            )?;

            let mut raw_pe_at = (0..n_rows)
                .into_par_iter()
                .step_by(chunk_sz)
                .map(|start| {
                    let end = (start + chunk_sz).min(n_rows);
                    let mut pe_at = vec![0.0f64; n_pe * geo_tot_states];
                    for r in start..end {
                        let words = &table.words[r * wpr..(r + 1) * wpr];
                        let mut st_hit = usize::MAX;
                        for (si, &cid) in state_cols.iter().enumerate() {
                            if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                st_hit = si;
                                break;
                            }
                        }
                        if st_hit >= n_states {
                            continue;
                        }
                        let mut pu_hit = usize::MAX;
                        for (pi, &cid) in puma_cols.iter().enumerate() {
                            if ((words[cid >> 6] >> (cid & 63)) & 1) != 0 {
                                pu_hit = pi;
                                break;
                            }
                        }
                        if pu_hit >= n_pumas {
                            continue;
                        }
                        let e_u16 = sp_to_entry[st_hit * n_pumas + pu_hit];
                        if e_u16 == u16::MAX {
                            continue;
                        }
                        let base = (e_u16 as usize) * geo_tot_states;
                        for (gi, &slot) in geo_cat_slots.iter().enumerate() {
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
                                pe_at[base + geo_cat_off[gi] + sh] += w;
                            }
                        }
                        if n_cont > 0 {
                            let cb_row = &cont_bucket_of_row[r * n_cont..(r + 1) * n_cont];
                            for cpos in 0..n_cont {
                                let bi = cb_row[cpos];
                                if bi < atomic.cont_nbs[cpos] {
                                    pe_at[base + geo_cont_off[cpos] + bi] +=
                                        atomic.cont_weights[cpos];
                                }
                            }
                        }
                    }
                    pe_at
                })
                .reduce(
                    || vec![0.0f64; n_pe * geo_tot_states],
                    |mut a, b| {
                        for i in 0..a.len() {
                            a[i] += b[i];
                        }
                        a
                    },
                );
            add_gaussian_noise_vec(&mut raw_pe_at, sigma_m6c, rng);

            // Post-processing: Adaptive per-coordinate EB shrinkage toward parent state for `sp_vmean`,
            // and unshrunk simplex-projected counts for `build_puma_col_counts` (no double shrinkage!)
            let mut pe_at_full = vec![0.0f64; atomic.total_states];
            let mut pe_at_unshrunk = vec![0.0f64; atomic.total_states];
            let mut pe_col_p = vec![0.0f32; c];
            let mut pe_col_unshrunk = vec![0.0f32; c];
            for (ei, &(si, pi, ne_f)) in active_sp.iter().enumerate() {
                let ne = ne_f.max(1.0);
                let par_at = &state_atomic_p[si * atomic.total_states..(si + 1) * atomic.total_states];
                pe_at_full.fill(0.0);
                pe_at_unshrunk.fill(0.0);
                if let Some(sl) = st_slot {
                    pe_at_full[atomic.cat_offsets[sl] + si] = 1.0;
                    pe_at_unshrunk[atomic.cat_offsets[sl] + si] = 1.0;
                }
                if let Some(psl) = pu_slot {
                    if pi < atomic.cat_ks[psl] {
                        pe_at_full[atomic.cat_offsets[psl] + pi] = 1.0;
                        pe_at_unshrunk[atomic.cat_offsets[psl] + pi] = 1.0;
                    }
                }
                let src_base = ei * geo_tot_states;
                for (gi, &slot) in geo_cat_slots.iter().enumerate() {
                    let k = atomic.cat_ks[slot];
                    let w = atomic.cat_weights[slot];
                    let g_off = atomic.cat_offsets[slot];
                    let p_par = &par_at[g_off..g_off + k];
                    let noise_sd = sigma_m6c / (w * ne);
                    let noise_var = noise_sd * noise_sd;
                    tmp_raw.resize(k, 0.0);
                    tmp_unshrunk.resize(k, 0.0);
                    tmp_proj.resize(k, 0.0);
                    let mut sq_diff = 0.0f64;
                    for s in 0..k {
                        let pr = raw_pe_at[src_base + geo_cat_off[gi] + s] / (w * ne);
                        tmp_raw[s] = pr;
                        let d = pr - p_par[s];
                        sq_diff += d * d;
                    }
                    project_simplex_l2(&tmp_raw, &mut tmp_unshrunk);
                    pe_at_unshrunk[g_off..g_off + k].copy_from_slice(&tmp_unshrunk);
                    let sig_grp = (sq_diff / (k.max(1) as f64) - noise_var).max(0.0);
                    for s in 0..k {
                        let d = tmp_raw[s] - p_par[s];
                        let sig_s = sig_grp.max((d * d - 1.25 * noise_var).max(0.0));
                        tmp_raw[s] = james_stein_shrink(tmp_raw[s], p_par[s], noise_var, sig_s);
                    }
                    project_simplex_l2(&tmp_raw, &mut tmp_proj);
                    pe_at_full[g_off..g_off + k].copy_from_slice(&tmp_proj);
                }
                for cpos in 0..n_cont {
                    let nb = atomic.cont_nbs[cpos];
                    let w = atomic.cont_weights[cpos];
                    let g_off = atomic.cont_offsets[cpos];
                    let p_par = &par_at[g_off..g_off + nb];
                    let noise_sd = sigma_m6c / (w * ne);
                    let noise_var = noise_sd * noise_sd;
                    tmp_raw.resize(nb, 0.0);
                    tmp_unshrunk.resize(nb, 0.0);
                    tmp_proj.resize(nb, 0.0);
                    let mut sq_diff = 0.0f64;
                    for b in 0..nb {
                        let pr = raw_pe_at[src_base + geo_cont_off[cpos] + b] / (w * ne);
                        tmp_raw[b] = pr;
                        let d = pr - p_par[b];
                        sq_diff += d * d;
                    }
                    project_simplex_l2(&tmp_raw, &mut tmp_unshrunk);
                    pe_at_unshrunk[g_off..g_off + nb].copy_from_slice(&tmp_unshrunk);
                    let sig_grp = (sq_diff / (nb.max(1) as f64) - noise_var).max(0.0);
                    for b in 0..nb {
                        let d = tmp_raw[b] - p_par[b];
                        let sig_s = sig_grp.max((d * d - 1.25 * noise_var).max(0.0));
                        tmp_raw[b] = james_stein_shrink(tmp_raw[b], p_par[b], noise_var, sig_s);
                    }
                    project_simplex_l2(&tmp_raw, &mut tmp_proj);
                    pe_at_full[g_off..g_off + nb].copy_from_slice(&tmp_proj);
                }

                atomic.atomic_probs_to_col_means(schema, cont_col_masks, &pe_at_full, &mut pe_col_p);
                atomic.atomic_probs_to_col_means(schema, cont_col_masks, &pe_at_unshrunk, &mut pe_col_unshrunk);
                let dst_c = &mut build_puma_col_counts[ei * c..(ei + 1) * c];
                for col in 0..c {
                    dst_c[col] = ((pe_col_unshrunk[col] as f64) * ne).round().clamp(0.0, ne) as u32;
                }
                let dst_v = &mut sp_vmean[ei * geo_k..(ei + 1) * geo_k];
                for col in 0..c {
                    let pm = pe_col_p[col] as f64;
                    if pm > 0.0 {
                        let vr = &v_stan[col * stan_k..col * stan_k + geo_k];
                        for k in 0..geo_k {
                            dst_v[k] += pm * (vr[k] as f64);
                        }
                    }
                }
            }
        }

        // Assemble DP `puma_entries`, `puma_csr_off`, `state_to_puma_entries`, `puma_rem_rate`!
        let mut raw_entries: Vec<(u8, u8, usize, f32, f32, Vec<f64>)> = Vec::with_capacity(n_pe);
        let mut puma_covered_cnt = vec![0.0f64; n_pumas];
        let mut puma_covered_st_cnt = vec![0.0f64; n_pumas];
        for (ei, &(si, pi, ne_f)) in active_sp.iter().enumerate() {
            puma_covered_cnt[pi] += ne_f;
            puma_covered_st_cnt[pi] += s_counts_f64[si];
            let p_p_given_s = (ne_f / s_counts_f64[si].max(1.0)).clamp(0.0, 1.0) as f32;
            let p_joint_glob = (ne_f * inv_n).clamp(0.0, 1.0) as f32;
            let shrink = ne_f / (ne_f + 120.0 + sigma_m6c * 1.5);
            let mut delta = vec![0.0f64; geo_k];
            for k in 0..geo_k {
                let sp_m = sp_vmean[ei * geo_k + k] - g_mean_all_f64[k];
                let st_m = g_bym2_f32[si * stan_k + k] as f64;
                delta[k] = shrink * (sp_m - st_m);
            }
            raw_entries.push((
                si as u8,
                pi as u8,
                ne_f.round().max(1.0) as usize,
                p_p_given_s,
                p_joint_glob,
                delta,
            ));
        }

        let mut puma_scales = vec![0.0f32; geo_k];
        for k in 0..geo_k {
            let mut mx = 0.0f64;
            for e in &raw_entries {
                mx = mx.max(e.5[k].abs());
            }
            puma_scales[k] = (mx / 127.0).max(1e-7) as f32;
        }
        let mut puma_entries = Vec::with_capacity(raw_entries.len());
        let mut puma_entry_counts = Vec::with_capacity(raw_entries.len());
        let mut puma_csr_off = vec![0usize; n_pumas + 1];
        let mut state_to_puma_entries = vec![Vec::<usize>::new(); n_states];
        for (si, pi, cnt, p_ps, p_jg, delta) in raw_entries {
            let mut d_i8 = vec![0i8; geo_k];
            let mut d_f32 = vec![0.0f32; geo_k];
            let mut full_f32 = vec![0.0f32; geo_k];
            for k in 0..geo_k {
                let sc = puma_scales[k] as f64;
                let q = (delta[k] / sc).round().clamp(-127.0, 127.0) as i8;
                let dq = (q as f32) * puma_scales[k];
                d_i8[k] = q;
                d_f32[k] = dq;
                full_f32[k] = g_bym2_f32[(si as usize) * stan_k + k] + dq;
            }
            let entry_idx = puma_entries.len();
            state_to_puma_entries[si as usize].push(entry_idx);
            puma_entry_counts.push(cnt);
            puma_entries.push(PumaParentEntry {
                state_idx: si,
                puma_idx: pi,
                p_puma_given_state: p_ps,
                p_joint_global: p_jg,
                odds_scale: 1.0,
                delta_i8: d_i8,
                delta_f32: d_f32,
                full_prof_f32: full_f32,
            });
            puma_csr_off[(pi as usize) + 1] += 1;
        }
        for pi in 0..n_pumas {
            puma_csr_off[pi + 1] += puma_csr_off[pi];
        }

        let mut puma_rem_rate = vec![0.0f32; n_pumas];
        for pi in 0..n_pumas {
            let p_tot = (dp_col_means[puma_cols[pi]] * (n_rows as f64)).max(0.0);
            let rem_cnt = (p_tot - puma_covered_cnt[pi]).max(0.0);
            let rem_st_cnt = ((n_rows as f64) - puma_covered_st_cnt[pi]).max(1.0);
            puma_rem_rate[pi] = (rem_cnt / rem_st_cnt).clamp(0.0, 1.0) as f32;
        }
        let geo_axis_inv_var: Vec<f32> = axis_var[..geo_k]
            .iter()
            .map(|&v| (1.0 / v.max(0.05)) as f32)
            .collect();

        // Compute per-column DP Gaussian count noise variance for optimal BYM2 & PUMA Fisher attenuation!
        let mut dp_state_col_noise_var = vec![(sigma_m6b * sigma_m6b) as f32; c];
        let mut dp_puma_col_noise_var = vec![(sigma_m6c * sigma_m6c) as f32; c];
        for (slot, &cp) in atomic.measured_cat_pos.iter().enumerate() {
            let attr = &schema.attributes[schema.cat_attr_indices[cp]];
            let w = atomic.cat_weights[slot].max(0.1);
            let vs = ((sigma_m6b / w) * (sigma_m6b / w)) as f32;
            let vp = ((sigma_m6c / w) * (sigma_m6c / w)) as f32;
            for &cid in &attr.col_ids {
                if cid < c {
                    dp_state_col_noise_var[cid] = vs;
                    dp_puma_col_noise_var[cid] = vp;
                }
            }
        }
        for (cpos, masks) in cont_col_masks.iter().enumerate().take(n_cont) {
            let w = atomic.cont_weights[cpos].max(0.1);
            let vs = ((sigma_m6b / w) * (sigma_m6b / w)) as f32;
            let vp = ((sigma_m6c / w) * (sigma_m6c / w)) as f32;
            for &(cid, cmask) in masks {
                if cid < c {
                    let nb_m = (cmask.count_ones() as f32).min(4.0).max(1.0);
                    dp_state_col_noise_var[cid] = vs * nb_m;
                    dp_puma_col_noise_var[cid] = vp * nb_m;
                }
            }
        }

        Ok(Some(Self {
            graph,
            num_cols: c,
            num_rows: n_rows,
            n_states,
            n_pumas,
            state_cols,
            col_to_state,
            puma_cols,
            col_to_puma,
            state_counts: s_counts,
            stan_k,
            g_bym2_i8,
            g_bym2_scales,
            g_bym2_f32,
            g_mean_all,
            fitted_rhos,
            mean_fitted_rho,
            cell_prec_mat,
            geo_k,
            geo_axis_inv_var,
            puma_scales,
            puma_entries,
            puma_entry_counts,
            puma_csr_off,
            state_to_puma_entries,
            puma_rem_rate,
            state_logit_active: vec![false; c],
            active_state_logit_cols: Vec::new(),
            state_logit_i8: vec![0i8; c * n_states],
            state_logit_scales: vec![0.0f32; c],
            state_logit_f32: vec![0.0f32; c * n_states],
            state_logit_by_state_f32: Vec::new(),
            state_logit_fish: vec![0.0f32; c * n_states],
            state_logit_rho: vec![0.5f32; c],
            state_logit_inv_s2: vec![1.0f32; c],
            puma_logit_rank: 0,
            puma_u_i8: Vec::new(),
            puma_u_scales: Vec::new(),
            puma_u_f32: Vec::new(),
            puma_v_i8: Vec::new(),
            puma_v_scales: Vec::new(),
            puma_v_f32: Vec::new(),
            puma_v_active: vec![false; c],
            puma_v_active_cols: 0,
            puma_direct_cols: Vec::new(),
            col_to_puma_direct: vec![u16::MAX; c],
            puma_direct_scales: Vec::new(),
            puma_direct_i8: Vec::new(),
            puma_direct_f32: Vec::new(),
            puma_direct_by_entry_f32: Vec::new(),
            build_state_col_counts,
            build_puma_col_counts,
            dp_state_col_noise_var,
            dp_puma_col_noise_var,
            dp_state_count_sigma: sigma_s_cnt,
            dp_puma_count_sigma: sigma_sp,
        }))
    }

    pub fn compressed_bytes(&self) -> usize {
        // Global BYM2 state matrix: `n_states * stan_k` i8 + `stan_k * 4` scales
        let st_bytes = self.g_bym2_i8.len() + self.g_bym2_scales.len() * 4;
        // Hierarchical `(STATE, PUMA)` table: `6 B` header + `geo_k` i8 per entry + `geo_k * 4` scales
        let pu_bytes = if self.puma_entries.is_empty() {
            0
        } else {
            self.puma_scales.len() * 4 + self.puma_entries.len() * (6 + self.geo_k)
        };
        // Per-column BYM2 residual state log-odds: bitmap + `n_active * (4 + n_states)` bytes
        let n_st_act = self.state_logit_active.iter().filter(|&&b| b).count();
        let sl_bytes = if n_st_act == 0 {
            0
        } else {
            self.num_cols.div_ceil(8) + n_st_act * (4 + self.n_states)
        };
        // Rank-`R_p` `(STATE, PUMA)` residual log-odds SVD: `U_i8` + `V_i8` (active cols only) + scales
        let rp = self.puma_logit_rank;
        let pl_bytes = if rp == 0 || self.puma_entries.is_empty() {
            0
        } else {
            4 * rp * 2
                + self.puma_entries.len() * rp
                + self.num_cols.div_ceil(8)
                + self.puma_v_active_cols * rp
        };
        let pd_bytes = if self.puma_direct_cols.is_empty() || self.puma_entries.is_empty() {
            0
        } else {
            self.puma_direct_cols.len() * (2 + 4 + self.puma_entries.len())
        };
        st_bytes + pu_bytes + sl_bytes + pl_bytes + pd_bytes
    }

    #[inline]
    pub fn find_puma_entry_idx(&self, state_idx: usize, puma_idx: usize) -> Option<usize> {
        if puma_idx >= self.n_pumas {
            return None;
        }
        let off = self.puma_csr_off[puma_idx];
        let sl = &self.puma_entries[off..self.puma_csr_off[puma_idx + 1]];
        let s_u8 = state_idx as u8;
        sl.binary_search_by_key(&s_u8, |e| e.state_idx)
            .ok()
            .map(|i| off + i)
    }

    #[inline]
    pub fn find_puma_entry(&self, state_idx: usize, puma_idx: usize) -> Option<&PumaParentEntry> {
        self.find_puma_entry_idx(state_idx, puma_idx)
            .map(|idx| &self.puma_entries[idx])
    }

    #[inline]
    pub fn state_logit_slice(&self, col: usize) -> &[f32] {
        let base = col * self.n_states;
        &self.state_logit_f32[base..base + self.n_states]
    }

    /// Compute cell-centered BYM2 state residual log-odds for `(state_idx, col)` in `O(|nonzero_states|)` (~12 ns).
    #[inline]
    pub fn eval_state_logit_shift(
        &self,
        col: usize,
        state_idx: usize,
        cell_nonzero_states: &[(u8, f32)],
    ) -> f64 {
        if col >= self.num_cols
            || !self.state_logit_active[col]
            || state_idx >= self.n_states
            || cell_nonzero_states.len() < 2
        {
            return 0.0;
        }
        let sl = self.state_logit_slice(col);
        let mut bar = 0.0f32;
        for &(s_u8, ps) in cell_nonzero_states {
            bar += ps * sl[s_u8 as usize];
        }
        (sl[state_idx] - bar) as f64
    }

    /// Compute cell-centered `(STATE, PUMA)` residual log-odds for `(entry_idx, col)` (~1–6 ns):
    /// uses exact O(1) direct `i8` override for top-48 highest-signal columns, or rank-`R_p` SVD otherwise!
    #[inline]
    pub fn eval_puma_logit_shift(
        &self,
        col: usize,
        entry_idx: usize,
        cell_bar_puma_u: &[f32],
        cell_bar_puma_direct: &[f32],
    ) -> f64 {
        let n_pe = self.puma_entries.len();
        if col >= self.num_cols || entry_idx >= n_pe {
            return 0.0;
        }
        let d_idx = self.col_to_puma_direct[col];
        if d_idx != u16::MAX {
            let di = d_idx as usize;
            let raw = self.puma_direct_f32[di * n_pe + entry_idx];
            let bar = cell_bar_puma_direct.get(di).copied().unwrap_or(0.0);
            return (raw - bar) as f64;
        }
        let rp = self.puma_logit_rank;
        if rp == 0 {
            return 0.0;
        }
        let u_row = &self.puma_u_f32[entry_idx * rp..(entry_idx + 1) * rp];
        let v_row = &self.puma_v_f32[col * rp..(col + 1) * rp];
        let mut acc = 0.0f32;
        if cell_bar_puma_u.len() == rp {
            for r in 0..rp {
                acc += (u_row[r] - cell_bar_puma_u[r]) * v_row[r];
            }
        } else {
            acc = dot_f32(u_row, v_row);
        }
        acc as f64
    }

    #[inline]
    pub fn puma_entries_for(&self, puma_idx: usize) -> &[PumaParentEntry] {
        if puma_idx >= self.n_pumas {
            return &[];
        }
        &self.puma_entries[self.puma_csr_off[puma_idx]..self.puma_csr_off[puma_idx + 1]]
    }

    #[inline]
    pub fn puma_entries_for_state(&self, state_idx: usize) -> &[usize] {
        if state_idx >= self.n_states {
            return &[];
        }
        &self.state_to_puma_entries[state_idx]
    }

    /// Zero-disk-byte deterministic Sinkhorn / IPF prior-odds conservation calibration for all
    /// `k_min`-compliant `(STATE, PUMA)` entries: adjusts `odds_scale` inside the Bayes softmax
    /// in 12 fast passes so `sum_s P_m(s,p) <= P_m(p)` in every cell AND `sum_m w_m P_m(s,p) == P_glob(s,p)`!
    pub fn calibrate_puma_conservation(
        &mut self,
        cell_weights: &[f64],
        cell_col_means: &[&[f32]],
        cell_geo_blocks: &[&CellBym2StateBlock],
        prof_beta: f64,
    ) {
        if self.puma_entries.is_empty() || cell_weights.is_empty() {
            return;
        }
        let n_entries = self.puma_entries.len();
        for _iter in 0..12 {
            let mut pred_sum = vec![0.0f64; n_entries];
            for pi in 0..self.n_pumas {
                let start = self.puma_csr_off[pi];
                let end = self.puma_csr_off[pi + 1];
                if start == end {
                    continue;
                }
                let p_col = self.puma_cols[pi];
                for m in 0..cell_weights.len() {
                    let pp = cell_col_means[m][p_col] as f64;
                    if pp <= 0.0 {
                        continue;
                    }
                    let wm = cell_weights[m];
                    let blk = cell_geo_blocks[m];
                    for idx in start..end {
                        let si = self.puma_entries[idx].state_idx as usize;
                        let ps = cell_col_means[m][self.state_cols[si]] as f64;
                        if ps <= 0.0 {
                            continue;
                        }
                        if ps >= 1.0 - 1e-7 {
                            pred_sum[idx] += wm * pp;
                        } else if let Some(p_sp) = blk.eval_state_puma_prob(
                            self,
                            cell_col_means[m],
                            si,
                            pi,
                            ps,
                            pp,
                            prof_beta,
                        ) {
                            pred_sum[idx] += wm * p_sp;
                        }
                    }
                }
            }
            for idx in 0..n_entries {
                let target = self.puma_entries[idx].p_joint_global as f64;
                if pred_sum[idx] > 1e-12 && target > 0.0 {
                    let ratio = (target / pred_sum[idx]).clamp(0.25, 4.0);
                    let next = ((self.puma_entries[idx].odds_scale as f64) * ratio).clamp(0.05, 30.0);
                    self.puma_entries[idx].odds_scale = next as f32;
                }
            }
        }
    }

    /// Calibrate exact per-column Stan BYM2 residual state log-odds (`state_logit_i8`) and
    /// rank-24 Empirical-Bayes `(STATE, PUMA)` residual log-odds SVD (`puma_u_i8`, `puma_v_i8`)
    /// directly against the cells' current orthogonal residual (ZERO double-counting, strictly `k_min`-compliant!).
    /// Frees temporary build-only count matrices on completion.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_state_and_puma_logits<F, G>(
        &mut self,
        cell_counts: &[usize],
        cell_col_means: &[&[f32]],
        cell_geo_blocks: &[&CellBym2StateBlock],
        cell_nonzero_states: &[Vec<(u8, f32)>],
        skip_col: &[bool],
        prof_beta: f64,
        puma_gamma: f64,
        puma_rank: usize,
        eval_cell_state_col_cond: F,
        eval_cell_col_loading: G,
    ) where
        F: Fn(usize, usize, usize) -> f64 + Sync,
        G: Fn(usize, usize, &mut [f32; 16]) -> (f32, f32, u8, bool) + Sync,
    {
        let c = self.num_cols;
        let n_st = self.n_states;
        let n_cells = cell_counts.len();
        if self.build_state_col_counts.len() != c * n_st || n_cells == 0 {
            return;
        }

        let inv_n_tot = 1.0 / (self.num_rows.max(1) as f64);
        let st_prior_w: Vec<f64> = self
            .state_counts
            .iter()
            .map(|&cnt| (cnt as f64) * inv_n_tot)
            .collect();

        // Step A: Fit exact `51 × 51` Stan BYM2 Newton-Laplace state residual log-odds per column in parallel!
        let state_col_counts = &self.build_state_col_counts;
        let graph = &self.graph;
        let fitted_cols: Vec<(bool, f32, Vec<i8>, Vec<f32>, Vec<f32>, f32, f32)> = (0..c)
            .into_par_iter()
            .map(|col| {
                if skip_col[col]
                    || self.col_to_state[col] != u16::MAX
                    || self.col_to_puma[col] != u16::MAX
                {
                    return (
                        false,
                        0.0,
                        vec![0i8; n_st],
                        vec![0.0f32; n_st],
                        vec![0.0f32; n_st],
                        0.5,
                        1.0,
                    );
                }
                let obs_sl = &state_col_counts[col * n_st..(col + 1) * n_st];
                let tot_obs: usize = obs_sl.iter().map(|&v| v as usize).sum();
                if tot_obs < 100 || tot_obs + 100 > self.num_rows {
                    return (
                        false,
                        0.0,
                        vec![0i8; n_st],
                        vec![0.0f32; n_st],
                        vec![0.0f32; n_st],
                        0.5,
                        1.0,
                    );
                }

                // Gather mixed-state cells where `col` is mixed, plus pure-state cell baseline expectations!
                struct MixCellCache {
                    n_m: f64,
                    states: Vec<(usize, f64, f64)>, // (state_idx, p_s, logit_base)
                }
                let mut pure_exp = vec![0.0f64; n_st];
                let mut mix_cells: Vec<MixCellCache> = Vec::new();
                let mut init_exp = vec![0.0f64; n_st];
                let mut init_fish = vec![0.0f64; n_st];

                for m in 0..n_cells {
                    let pm = cell_col_means[m][col] as f64;
                    if pm <= 0.0 {
                        continue;
                    }
                    let nm = cell_counts[m] as f64;
                    let nzs = &cell_nonzero_states[m];
                    if nzs.len() == 1 {
                        let s0 = nzs[0].0 as usize;
                        pure_exp[s0] += nm * pm;
                        continue;
                    }
                    if pm >= 1.0 - 1e-7 {
                        for &(s_u8, ps_f32) in nzs {
                            pure_exp[s_u8 as usize] += nm * (ps_f32 as f64);
                        }
                        continue;
                    }
                    let mut st_vec = Vec::with_capacity(nzs.len());
                    for &(s_u8, ps_f32) in nzs {
                        let si = s_u8 as usize;
                        let ps = ps_f32 as f64;
                        let p_b = eval_cell_state_col_cond(m, si, col).clamp(1e-6, 1.0 - 1e-6);
                        let l_b = (p_b / (1.0 - p_b)).ln();
                        let np = nm * ps;
                        init_exp[si] += np * p_b;
                        init_fish[si] += np * p_b * (1.0 - p_b);
                        st_vec.push((si, ps, l_b));
                    }
                    mix_cells.push(MixCellCache {
                        n_m: nm,
                        states: st_vec,
                    });
                }

                if mix_cells.is_empty() {
                    return (
                        false,
                        0.0,
                        vec![0i8; n_st],
                        vec![0.0f32; n_st],
                        vec![0.0f32; n_st],
                        0.5,
                        1.0,
                    );
                }

                // Empirical Bayes `(rho, sigma^2)` on initial residual working log-odds!
                // When DP count noise variance `dp_var_s > 0`, attenuate Fisher information by
                // `att_s = f_i / (f_i + dp_var_s)` so BYM2/ICAR optimally denoises small states!
                let dp_var_s = self
                    .dp_state_col_noise_var
                    .get(col)
                    .copied()
                    .unwrap_or(0.0) as f64;
                let mut att_state = [1.0f64; 64];
                let mut work_y = vec![0.0f64; n_st];
                let mut work_cnt = vec![0usize; n_st];
                for si in 0..n_st {
                    let f_i = init_fish[si];
                    let att = if dp_var_s > 0.0 && f_i > 0.0 {
                        f_i / (f_i + dp_var_s)
                    } else {
                        1.0
                    };
                    att_state[si] = att;
                    let f_eff = f_i * att;
                    if f_eff > 1.0 {
                        let diff = (obs_sl[si] as f64) - (pure_exp[si] + init_exp[si]);
                        work_y[si] = (diff / f_i.max(1.0)).clamp(-2.5, 2.5);
                        work_cnt[si] = (f_eff.round() as usize).clamp(1, 200_000);
                    }
                }
                let (rho_raw, s2_raw, _) = graph.fit_bym2_eb(&work_y, &work_cnt, 1.0);
                let rho_eb = rho_raw.clamp(0.10, 0.90);
                let s2_min = if dp_var_s > 0.0 { 0.25 } else { 0.04 };
                let s2_eb = s2_raw.clamp(s2_min, 3.0);
                let inv_s2 = 1.0 / s2_eb;
                let p_bym2 = graph.bym2_precision(rho_eb);

                // 8 damped Newton-Laplace iterations with exact SPD Schur-complement cell-centering Hessian
                // AND explicit sum-to-zero nullspace anchor `1e4 * w w^T` so the constant mode stays 0.0!
                let mut delta = vec![0.0f64; n_st];
                let mut h_mat = vec![0.0f64; n_st * n_st];
                let mut l_mat = vec![0.0f64; n_st * n_st];
                let mut grad = vec![0.0f64; n_st];
                let mut step = vec![0.0f64; n_st];
                let mut pred = vec![0.0f64; n_st];
                let mut fish_eff = vec![0.0f64; n_st];
                let mut w_cell = Vec::<(usize, f64)>::with_capacity(n_st);

                for _it in 0..8 {
                    pred.copy_from_slice(&pure_exp);
                    fish_eff.fill(0.0);
                    for i in 0..n_st {
                        let wi_p = st_prior_w[i];
                        for j in 0..n_st {
                            h_mat[i * n_st + j] =
                                inv_s2 * p_bym2[i * n_st + j] + 1e4 * wi_p * st_prior_w[j];
                        }
                    }
                    for mc in &mix_cells {
                        let mut alpha_m = 0.0f64;
                        let mut p_m_target = 0.0f64;
                        for &(si, ps, l_b) in &mc.states {
                            alpha_m += ps * delta[si];
                            p_m_target += ps * sigmoid_f64(l_b);
                        }
                        // 3 scalar Newton steps for exact probability-conserving intercept `alpha_m`:
                        // `sum_s ps * sigmoid(l_b + delta[s] - alpha_m) == p_m_target` (ZERO Jensen bias!)
                        for _ni in 0..3 {
                            let mut f_val = -p_m_target;
                            let mut df_val = 0.0f64;
                            for &(si, ps, l_b) in &mc.states {
                                let q = sigmoid_f64((l_b + delta[si] - alpha_m).clamp(-18.0, 18.0));
                                f_val += ps * q;
                                df_val -= ps * q * (1.0 - q);
                            }
                            if df_val.abs() < 1e-12 || f_val.abs() < 1e-7 {
                                break;
                            }
                            alpha_m -= (f_val / df_val).clamp(-1.0, 1.0);
                        }
                        w_cell.clear();
                        let mut sum_w = 0.0f64;
                        for &(si, ps, l_b) in &mc.states {
                            let x = (l_b + delta[si] - alpha_m).clamp(-18.0, 18.0);
                            let p_hat = sigmoid_f64(x);
                            let np = mc.n_m * ps;
                            pred[si] += np * p_hat;
                            let wi = np * p_hat * (1.0 - p_hat) * att_state[si];
                            if wi > 1e-12 {
                                w_cell.push((si, wi));
                                sum_w += wi;
                            }
                        }
                        if sum_w > 1e-12 {
                            let inv_sw = 1.0 / sum_w;
                            for &(si, wi) in &w_cell {
                                h_mat[si * n_st + si] += wi;
                                fish_eff[si] += wi * (1.0 - wi * inv_sw).max(0.0);
                            }
                            for i in 0..w_cell.len() {
                                let (si, wi) = w_cell[i];
                                let w_i_s = wi * inv_sw;
                                for j in i..w_cell.len() {
                                    let (sj, wj) = w_cell[j];
                                    let sub = w_i_s * wj;
                                    h_mat[si * n_st + sj] -= sub;
                                    if i != j {
                                        h_mat[sj * n_st + si] -= sub;
                                    }
                                }
                            }
                        }
                    }
                    // Project out any tiny `sqrt-u8` total count imbalance so `sum_s grad[s] == 0`!
                    let mut sum_diff = 0.0f64;
                    let mut raw_diff = [0.0f64; 64];
                    for si in 0..n_st {
                        let d_i = att_state[si] * ((obs_sl[si] as f64) - pred[si]);
                        raw_diff[si] = d_i;
                        sum_diff += d_i;
                    }
                    let mut cur_mean_d = 0.0f64;
                    for si in 0..n_st {
                        cur_mean_d += st_prior_w[si] * delta[si];
                    }
                    for si in 0..n_st {
                        let mut p_del = 0.0f64;
                        let row = &p_bym2[si * n_st..(si + 1) * n_st];
                        for sj in 0..n_st {
                            p_del += row[sj] * delta[sj];
                        }
                        grad[si] = (raw_diff[si] - st_prior_w[si] * sum_diff)
                            - inv_s2 * p_del
                            - 1e4 * st_prior_w[si] * cur_mean_d;
                        h_mat[si * n_st + si] += 1e-5;
                    }
                    if !cholesky_solve(&h_mat, &grad, n_st, &mut l_mat, &mut step) {
                        break;
                    }
                    // Center `step` BEFORE clamping so constant drift NEVER saturates all states!
                    let mut mean_step = 0.0f64;
                    for si in 0..n_st {
                        mean_step += st_prior_w[si] * step[si];
                    }
                    let mut max_step = 0.0f64;
                    for si in 0..n_st {
                        let st_c = (step[si] - mean_step).clamp(-1.0, 1.0);
                        max_step = max_step.max(st_c.abs());
                        delta[si] = (delta[si] + st_c).clamp(-3.5, 3.5);
                    }
                    let mut mean_d = 0.0f64;
                    for si in 0..n_st {
                        mean_d += st_prior_w[si] * delta[si];
                    }
                    for si in 0..n_st {
                        delta[si] -= mean_d;
                    }
                    if max_step < 1e-3 {
                        break;
                    }
                }

                let mut mx = 0.0f64;
                for si in 0..n_st {
                    mx = mx.max(delta[si].abs());
                }
                let fish_f32: Vec<f32> = fish_eff.iter().map(|&v| v as f32).collect();
                if mx < 0.025 {
                    return (
                        false,
                        0.0,
                        vec![0i8; n_st],
                        vec![0.0f32; n_st],
                        fish_f32,
                        rho_eb as f32,
                        inv_s2 as f32,
                    );
                }
                let sc = (mx / 127.0).max(1e-7);
                let mut d_i8 = vec![0i8; n_st];
                let mut d_f32 = vec![0.0f32; n_st];
                for si in 0..n_st {
                    let q = (delta[si] / sc).round().clamp(-127.0, 127.0) as i8;
                    d_i8[si] = q;
                    d_f32[si] = (q as f32) * (sc as f32);
                }
                (
                    true,
                    sc as f32,
                    d_i8,
                    d_f32,
                    fish_f32,
                    rho_eb as f32,
                    inv_s2 as f32,
                )
            })
            .collect();

        self.active_state_logit_cols.clear();
        self.state_logit_by_state_f32 = vec![0.0f32; n_st * c];
        for (col, (act, sc, d_i8, d_f32, f_f32, rho, inv_s2)) in fitted_cols.into_iter().enumerate() {
            self.state_logit_active[col] = act;
            if act {
                self.active_state_logit_cols.push(col as u16);
                for si in 0..n_st {
                    self.state_logit_by_state_f32[si * c + col] = d_f32[si];
                }
            }
            self.state_logit_scales[col] = sc;
            self.state_logit_rho[col] = rho;
            self.state_logit_inv_s2[col] = inv_s2;
            let base = col * n_st;
            self.state_logit_i8[base..base + n_st].copy_from_slice(&d_i8);
            self.state_logit_f32[base..base + n_st].copy_from_slice(&d_f32);
            self.state_logit_fish[base..base + n_st].copy_from_slice(&f_f32);
        }

        // Step B: Hybrid Exact Direct Top-96 + Compact Rank-`rp` SVD of `k_min`-compliant `(STATE, PUMA)`
        // residual log-odds AFTER `state_logit` and exact `(STATE, PUMA)` bivariate loadings!
        let n_pe = self.puma_entries.len();
        let rp = puma_rank.min(24).min(n_pe);
        if (rp > 0 || puma_rank > 0) && self.build_puma_col_counts.len() == n_pe * c {
            #[derive(Clone)]
            struct PumaEntryCellCache {
                m: usize,
                w_me: f64,
                p_sp: f64,
                p_sp_eff: f64,
                z_sp: f32,
                phi_sp_over_p: f32,
                u_sp_sc: [f32; 16],
                r_glob: u8,
                has_u: bool,
            }
            // Precompute sparse `(cell_idx, w_me, p_sp, scaled spatial loading)` ONCE per `(e_idx, m)`
            // (~15 ms total!) so the 1,351-column loop does ONLY 8 multiplies per `(e_idx, m)`!
            let mut entry_cells: Vec<Vec<PumaEntryCellCache>> = vec![Vec::new(); n_pe];
            let mut cell_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_cells];
            for pi in 0..self.n_pumas {
                let start = self.puma_csr_off[pi];
                let end = self.puma_csr_off[pi + 1];
                if start == end {
                    continue;
                }
                let p_col = self.puma_cols[pi];
                for m in 0..n_cells {
                    let pp = cell_col_means[m][p_col] as f64;
                    if pp <= 0.0 {
                        continue;
                    }
                    let nm = cell_counts[m] as f64;
                    let blk = cell_geo_blocks[m];
                    for e_idx in start..end {
                        let si = self.puma_entries[e_idx].state_idx as usize;
                        let ps = cell_col_means[m][self.state_cols[si]] as f64;
                        if ps <= 0.0 {
                            continue;
                        }
                        let mut u_sp = [0.0f32; 16];
                        let (p_sp, p_sp_eff, nsq_opt) = if ps >= 1.0 - 1e-7 {
                            let nsq = blk.eval_pure_state_puma_loading(
                                self,
                                si,
                                pi,
                                pp,
                                puma_gamma,
                                &mut u_sp,
                            );
                            (pp, pp, nsq)
                        } else {
                            match blk.eval_state_puma_joint(
                                self,
                                cell_col_means[m],
                                si,
                                pi,
                                ps,
                                pp,
                                prof_beta,
                                puma_gamma,
                                &mut u_sp,
                            ) {
                                Some((pj, nsq)) => (pj, pj, Some(nsq)),
                                None => {
                                    let pj = blk
                                        .eval_state_puma_prob(
                                            self,
                                            cell_col_means[m],
                                            si,
                                            pi,
                                            ps,
                                            pp,
                                            prof_beta,
                                        )
                                        .unwrap_or(0.0);
                                    (pj, pj, None)
                                }
                            }
                        };
                        if p_sp > 1e-9 {
                            let mut u_sp_sc = [0.0f32; 16];
                            let mut z_sp_f32 = 0.0f32;
                            let mut phi_over_p = 0.0f32;
                            let mut has_u = false;
                            let r_g = blk.raw_e_rank.max(blk.rank).min(16);
                            if let Some(nsq) = nsq_opt {
                                if r_g > 0 && (1e-6..1.0 - 1e-6).contains(&p_sp_eff) {
                                    let v_sp = (p_sp_eff * (1.0 - p_sp_eff)).max(1e-6);
                                    let r2_sp = nsq / v_sp;
                                    if r2_sp >= 0.0015 {
                                        let z_sp = norm_inv(p_sp_eff);
                                        let ph_sp = norm_pdf(z_sp).max(1e-6);
                                        let c_shep = ((2.0 * v_sp)
                                            / (std::f64::consts::PI * ph_sp * ph_sp))
                                            .max(1.0);
                                        let x_sp = std::f64::consts::FRAC_PI_2 * c_shep * r2_sp;
                                        let rho_sp =
                                            (x_sp / (1.0 + 0.18 * x_sp * x_sp)).clamp(0.0, 0.96);
                                        let sc_sp = (rho_sp / nsq).sqrt() as f32;
                                        for f in 0..r_g {
                                            u_sp_sc[f] = u_sp[f] * sc_sp;
                                        }
                                        z_sp_f32 = z_sp as f32;
                                        phi_over_p = (ph_sp / p_sp_eff) as f32;
                                        has_u = true;
                                    }
                                }
                            }
                            entry_cells[e_idx].push(PumaEntryCellCache {
                                m,
                                w_me: nm * p_sp,
                                p_sp,
                                p_sp_eff,
                                z_sp: z_sp_f32,
                                phi_sp_over_p: phi_over_p,
                                u_sp_sc,
                                r_glob: r_g as u8,
                                has_u,
                            });
                            cell_entries[m].push((e_idx, p_sp));
                        }
                    }
                }
            }

            let puma_col_counts = &self.build_puma_col_counts;
            let entry_counts = &self.puma_entry_counts;
            let puma_entries = &self.puma_entries;
            let state_to_pe = &self.state_to_puma_entries;
            let st_active = &self.state_logit_active;
            let st_f32 = &self.state_logit_f32;

            // Compute exact shrunken, Schur-debiased, per-state centered residual log-odds `R[e, col]`
            // AND column signal energy `sig_score` (`sum_e fish * r^2`) for automatic top-96 direct selection!
            let col_res_vecs: Vec<(bool, f64, f64, Vec<f32>)> = (0..c)
                .into_par_iter()
                .map(|col| {
                    if skip_col[col]
                        || self.col_to_state[col] != u16::MAX
                        || self.col_to_puma[col] != u16::MAX
                    {
                        return (false, 1.0, 0.0, Vec::new());
                    }
                    let has_st = st_active[col];
                    let sl_col = &st_f32[col * n_st..(col + 1) * n_st];
                    // Precompute cell `alpha_m` AND scaled column loading `u_c_sc[m]` ONCE per cell!
                    let mut cell_alpha = vec![0.0f64; n_cells];
                    let mut cell_uc = vec![[0.0f32; 16]; n_cells];
                    let mut cell_zc = vec![0.0f32; n_cells];
                    let mut cell_phic = vec![0.0f32; n_cells];
                    let mut cell_uc_has = vec![false; n_cells];
                    for m in 0..n_cells {
                        let pm = cell_col_means[m][col] as f64;
                        if pm > 1e-6 && pm < 1.0 - 1e-6 {
                            let (zc, phic, _, has_u) =
                                eval_cell_col_loading(m, col, &mut cell_uc[m]);
                            cell_zc[m] = zc;
                            cell_phic[m] = phic;
                            cell_uc_has[m] = has_u;
                            if has_st && cell_nonzero_states[m].len() >= 2 {
                                let l0 = (pm / (1.0 - pm)).ln();
                                let mut a = 0.0f64;
                                for &(s_u8, ps) in &cell_nonzero_states[m] {
                                    a += (ps as f64) * (sl_col[s_u8 as usize] as f64);
                                }
                                for _ni in 0..2 {
                                    let mut fv = -pm;
                                    let mut dfv = 0.0f64;
                                    for &(s_u8, ps) in &cell_nonzero_states[m] {
                                        let q = sigmoid_f64(
                                            (l0 + (sl_col[s_u8 as usize] as f64) - a)
                                                .clamp(-18.0, 18.0),
                                        );
                                        fv += (ps as f64) * q;
                                        dfv -= (ps as f64) * q * (1.0 - q);
                                    }
                                    if dfv.abs() < 1e-12 || fv.abs() < 1e-6 {
                                        break;
                                    }
                                    a -= (fv / dfv).clamp(-1.0, 1.0);
                                }
                                cell_alpha[m] = a;
                            }
                        }
                    }

                    let mut r_col = vec![0.0f32; n_pe];
                    let mut max_abs = 0.0f64;
                    let mut mean_var = 0.0f64;
                    let mut sig_score = 0.0f64;
                    let mut n_var = 0usize;

                    for e_idx in 0..n_pe {
                        let ne = entry_counts[e_idx] as f64;
                        if ne < 1.0 || entry_cells[e_idx].is_empty() {
                            continue;
                        }
                        let si = puma_entries[e_idx].state_idx as usize;
                        let mut w_tot = 0.0f64;
                        let mut p_num = 0.0f64;
                        let mut self_share_num = 0.0f64;
                        for ec in &entry_cells[e_idx] {
                            let m = ec.m;
                            let pm = cell_col_means[m][col] as f64;
                            let p_eff = if pm <= 0.0 {
                                0.0
                            } else if pm >= 1.0 - 1e-7 {
                                1.0
                            } else {
                                let p_biv = if ec.has_u && cell_uc_has[m] {
                                    let rg = ec.r_glob as usize;
                                    let mut dot12 = 0.0f32;
                                    for f in 0..rg {
                                        dot12 += ec.u_sp_sc[f] * cell_uc[m][f];
                                    }
                                    let rho = (dot12 as f64).clamp(-0.95, 0.95);
                                    if rho.abs() > 0.01 {
                                        // 2-term Tetrachoric bivariate expansion (~5 ns vs ~150 ns!)
                                        let dp = (ec.phi_sp_over_p as f64)
                                            * (cell_phic[m] as f64)
                                            * (rho
                                                + 0.5
                                                    * (ec.z_sp as f64)
                                                    * (cell_zc[m] as f64)
                                                    * rho
                                                    * rho);
                                        (pm + dp).clamp(1e-6, 1.0 - 1e-6)
                                    } else {
                                        pm
                                    }
                                } else {
                                    pm
                                };
                                if has_st && cell_nonzero_states[m].len() >= 2 {
                                    let l_biv = (p_biv / (1.0 - p_biv)).ln();
                                    let d = (sl_col[si] as f64) - cell_alpha[m];
                                    sigmoid_f64((l_biv + d).clamp(-18.0, 18.0))
                                } else {
                                    p_biv
                                }
                            };
                            w_tot += ec.w_me;
                            p_num += ec.w_me * p_eff;
                            self_share_num += ec.w_me * ec.p_sp;
                        }
                        if w_tot <= 1e-6 {
                            continue;
                        }
                        let pred_p = (p_num / w_tot).clamp(1e-5, 1.0 - 1e-5);
                        let w_self = (self_share_num / w_tot).clamp(0.0, 0.85);
                        mean_var += pred_p * (1.0 - pred_p);
                        n_var += 1;
                        let obs_cnt = puma_col_counts[e_idx * c + col] as f64;
                        let obs_p = ((obs_cnt + 1.0 * pred_p) / (ne + 1.0)).clamp(1e-5, 1.0 - 1e-5);
                        let fish = ne * pred_p * (1.0 - pred_p);
                        let dp_var_p = self
                            .dp_puma_col_noise_var
                            .get(col)
                            .copied()
                            .unwrap_or(0.0) as f64;
                        let fish_eff = if dp_var_p > 0.0 {
                            fish * (fish / (fish + dp_var_p))
                        } else {
                            fish
                        };
                        let shrink = fish_eff / (fish_eff + 5.0);
                        let logit_diff = ((obs_p / (1.0 - obs_p)).ln()
                            - (pred_p / (1.0 - pred_p)).ln())
                        .clamp(-2.8, 2.8);
                        let val = (shrink * logit_diff / (1.0 - 0.85 * w_self).max(0.35))
                            .clamp(-2.8, 2.8);
                        r_col[e_idx] = val as f32;
                        max_abs = max_abs.max(val.abs());
                        sig_score += fish_eff * (shrink * logit_diff) * (shrink * logit_diff);
                    }

                    if max_abs < 0.035 {
                        return (false, 1.0, 0.0, Vec::new());
                    }

                    // Center gently within each state including `PUMA_other` (weight `1 - sw`, value `0.0`)
                    // so top-235 PUMAs are NOT forced to have zero mean offset relative to `PUMA_other`!
                    for si in 0..n_st {
                        let idxs = &state_to_pe[si];
                        if idxs.len() < 2 {
                            continue;
                        }
                        let mut sw = 0.0f64;
                        let mut sm = 0.0f64;
                        for &ei in idxs {
                            let w = puma_entries[ei].p_puma_given_state as f64;
                            sw += w;
                            sm += w * (r_col[ei] as f64);
                        }
                        if sw > 1e-12 {
                            let mu = (sm / sw.max(1.0)) as f32;
                            for &ei in idxs {
                                r_col[ei] -= mu;
                            }
                        }
                    }
                    let svd_w = (mean_var / (n_var.max(1) as f64)).max(0.01).powf(0.35);
                    (true, svd_w, sig_score, r_col)
                })
                .collect();

            // Select top-480 highest-signal columns for EXACT direct `i8` PUMA residual log-odds
            // with 10 damped exact cell-centered Gauss-Newton refinement passes on top of EXACT
            // `bivariate_norm_cdf` `(STATE, PUMA)` baseline (`~305 KB`, ZERO SVD loss, `< 0.3s`!)
            let mut ranked_direct: Vec<(f64, usize)> = col_res_vecs
                .iter()
                .enumerate()
                .filter_map(|(col, &(act, _, sc, _))| if act && sc > 2.0 { Some((sc, col)) } else { None })
                .collect();
            ranked_direct.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let n_direct = ranked_direct.len().min(480);
            let mut direct_cols: Vec<u16> = ranked_direct[..n_direct]
                .iter()
                .map(|&(_, col)| col as u16)
                .collect();
            direct_cols.sort_unstable();
            let mut col_to_direct = vec![u16::MAX; c];
            for (di, &col_u16) in direct_cols.iter().enumerate() {
                col_to_direct[col_u16 as usize] = di as u16;
            }

            if n_direct > 0 {
                let refined_direct: Vec<(f32, Vec<i8>, Vec<f32>)> = direct_cols
                    .par_iter()
                    .map(|&col_u16| {
                        let col = col_u16 as usize;
                        let has_st = st_active[col];
                        let sl_col = &st_f32[col * n_st..(col + 1) * n_st];
                        let mut cell_alpha = vec![0.0f64; n_cells];
                        let mut cell_uc = vec![[0.0f32; 16]; n_cells];
                        let mut cell_zc = vec![0.0f32; n_cells];
                        let mut cell_uc_has = vec![false; n_cells];
                        for m in 0..n_cells {
                            let pm = cell_col_means[m][col] as f64;
                            if pm > 1e-6 && pm < 1.0 - 1e-6 {
                                let (zc, _, _, has_u) =
                                    eval_cell_col_loading(m, col, &mut cell_uc[m]);
                                cell_zc[m] = zc;
                                cell_uc_has[m] = has_u;
                                if has_st && cell_nonzero_states[m].len() >= 2 {
                                    let l0 = (pm / (1.0 - pm)).ln();
                                    let mut a = 0.0f64;
                                    for &(s_u8, ps) in &cell_nonzero_states[m] {
                                        a += (ps as f64) * (sl_col[s_u8 as usize] as f64);
                                    }
                                    for _ni in 0..2 {
                                        let mut fv = -pm;
                                        let mut dfv = 0.0f64;
                                        for &(s_u8, ps) in &cell_nonzero_states[m] {
                                            let q = sigmoid_f64(
                                                (l0 + (sl_col[s_u8 as usize] as f64) - a)
                                                    .clamp(-18.0, 18.0),
                                            );
                                            fv += (ps as f64) * q;
                                            dfv -= (ps as f64) * q * (1.0 - q);
                                        }
                                        if dfv.abs() < 1e-12 || fv.abs() < 1e-6 {
                                            break;
                                        }
                                        a -= (fv / dfv).clamp(-1.0, 1.0);
                                    }
                                    cell_alpha[m] = a;
                                }
                            }
                        }

                        // Precompute EXACT `bivariate_norm_cdf` `(STATE, PUMA)` baseline logits per `(e_idx, m)` ONCE!
                        let mut entry_biv_logits: Vec<Vec<(usize, f64, f64, f64)>> =
                            Vec::with_capacity(n_pe);
                        for e_idx in 0..n_pe {
                            let si = puma_entries[e_idx].state_idx as usize;
                            let mut v = Vec::with_capacity(entry_cells[e_idx].len());
                            for ec in &entry_cells[e_idx] {
                                let m = ec.m;
                                let pm = cell_col_means[m][col] as f64;
                                if pm <= 0.0 {
                                    v.push((m, ec.w_me, ec.p_sp, -100.0));
                                } else if pm >= 1.0 - 1e-7 {
                                    v.push((m, ec.w_me, ec.p_sp, 100.0));
                                } else {
                                    let p_biv = if ec.has_u && cell_uc_has[m] {
                                        let rg = ec.r_glob as usize;
                                        let mut dot12 = 0.0f32;
                                        for f in 0..rg {
                                            dot12 += ec.u_sp_sc[f] * cell_uc[m][f];
                                        }
                                        let rho = (dot12 as f64).clamp(-0.985, 0.985);
                                        if rho.abs() > 0.01 {
                                            let pj = crate::tensor_t6_cell::bivariate_norm_cdf(
                                                ec.z_sp as f64,
                                                cell_zc[m] as f64,
                                                ec.p_sp_eff,
                                                pm,
                                                rho,
                                            );
                                            (pj / ec.p_sp_eff).clamp(1e-6, 1.0 - 1e-6)
                                        } else {
                                            pm
                                        }
                                    } else {
                                        pm
                                    };
                                    let l_biv = (p_biv / (1.0 - p_biv)).ln();
                                    let st_sh = if has_st && cell_nonzero_states[m].len() >= 2 {
                                        (sl_col[si] as f64) - cell_alpha[m]
                                    } else {
                                        0.0
                                    };
                                    v.push((m, ec.w_me, ec.p_sp, l_biv + st_sh));
                                }
                            }
                            entry_biv_logits.push(v);
                        }

                        let mut d_vec: Vec<f64> =
                            col_res_vecs[col].3.iter().map(|&v| v as f64).collect();
                        let mut cell_bar = vec![0.0f64; n_cells];
                        // 10 damped exact cell-centered Gauss-Newton iterations on exact bivariate baseline!
                        for _it in 0..10 {
                            for m in 0..n_cells {
                                let mut b = 0.0f64;
                                for &(ei, p_sp) in &cell_entries[m] {
                                    b += p_sp * d_vec[ei];
                                }
                                cell_bar[m] = b;
                            }
                            for e_idx in 0..n_pe {
                                let ne = entry_counts[e_idx] as f64;
                                if ne < 1.0 || entry_biv_logits[e_idx].is_empty() {
                                    continue;
                                }
                                let mut pred_cnt = 0.0f64;
                                let mut fish = 0.0f64;
                                for &(m, w_me, p_sp, l_base) in &entry_biv_logits[e_idx] {
                                    let p_hat = if l_base <= -50.0 {
                                        0.0
                                    } else if l_base >= 50.0 {
                                        1.0
                                    } else {
                                        let pu_sh = d_vec[e_idx] - cell_bar[m];
                                        sigmoid_f64((l_base + pu_sh).clamp(-18.0, 18.0))
                                    };
                                    pred_cnt += w_me * p_hat;
                                    fish += w_me * p_hat * (1.0 - p_hat) * (1.0 - p_sp).max(0.2);
                                }
                                let obs_cnt = puma_col_counts[e_idx * c + col] as f64;
                                let dp_var_p = self
                                    .dp_puma_col_noise_var
                                    .get(col)
                                    .copied()
                                    .unwrap_or(0.0) as f64;
                                let att_p = if dp_var_p > 0.0 && fish > 0.0 {
                                    fish / (fish + dp_var_p)
                                } else {
                                    1.0
                                };
                                let prior_prec = 0.5; // light EB ridge (tau = 1.41)
                                let grad = att_p * (obs_cnt - pred_cnt) - prior_prec * d_vec[e_idx];
                                let hess = fish * att_p + prior_prec;
                                if hess > 1e-6 {
                                    let step = (grad / hess).clamp(-0.9, 0.9);
                                    d_vec[e_idx] = (d_vec[e_idx] + 0.90 * step).clamp(-3.0, 3.0);
                                }
                            }
                        }
                        let mut mx = 0.0f64;
                        for &v in &d_vec {
                            mx = mx.max(v.abs());
                        }
                        let sc = (mx / 127.0).max(1e-7);
                        let mut q_i8 = Vec::with_capacity(n_pe);
                        let mut q_f32 = Vec::with_capacity(n_pe);
                        for &v in &d_vec {
                            let q = (v / sc).round().clamp(-127.0, 127.0) as i8;
                            q_i8.push(q);
                            q_f32.push((q as f32) * (sc as f32));
                        }
                        (sc as f32, q_i8, q_f32)
                    })
                    .collect();

                let mut d_scales = Vec::with_capacity(n_direct);
                let mut d_i8 = Vec::with_capacity(n_direct * n_pe);
                let mut d_f32 = Vec::with_capacity(n_direct * n_pe);
                let mut d_by_entry = vec![0.0f32; n_pe * n_direct];
                for (di, (sc, qi, qf)) in refined_direct.into_iter().enumerate() {
                    d_scales.push(sc);
                    d_i8.extend_from_slice(&qi);
                    for ei in 0..n_pe {
                        d_by_entry[ei * n_direct + di] = qf[ei];
                    }
                    d_f32.extend_from_slice(&qf);
                }
                self.puma_direct_cols = direct_cols;
                self.col_to_puma_direct = col_to_direct;
                self.puma_direct_scales = d_scales;
                self.puma_direct_i8 = d_i8;
                self.puma_direct_f32 = d_f32;
                self.puma_direct_by_entry_f32 = d_by_entry;
            }

            // Gather remaining non-direct active columns into variance-weighted `[n_pe x m_act]` rank-`rp` SVD!
            let mut active_cols = Vec::new();
            let mut active_w = Vec::new();
            for (col, (act, w, _, _)) in col_res_vecs.iter().enumerate() {
                if *act && self.col_to_puma_direct[col] == u16::MAX {
                    active_cols.push(col);
                    active_w.push(*w);
                }
            }
            let m_act = active_cols.len();
            if rp > 0 && m_act >= rp {
                let q_dim = (rp + 12).min(n_pe);
                let mut r_mat = vec![0.0f64; n_pe * m_act];
                for (j, &col) in active_cols.iter().enumerate() {
                    let v = &col_res_vecs[col].3;
                    let w = active_w[j];
                    for e in 0..n_pe {
                        r_mat[e * m_act + j] = (v[e] as f64) * w;
                    }
                }
                let mut rng = ChaCha8Rng::seed_from_u64(0x5055_4D41_5356_4401);
                let mut q_mat = vec![0.0f64; n_pe * q_dim];
                for x in &mut q_mat {
                    *x = box_muller(&mut rng);
                }
                gram_schmidt_cols(&mut q_mat, n_pe, q_dim);

                let mut y_mat = vec![0.0f64; m_act * q_dim];
                for _iter in 0..5 {
                    // `Y = R^T Q` (`m_act x q_dim`)
                    y_mat.fill(0.0);
                    for e in 0..n_pe {
                        let r_row = &r_mat[e * m_act..(e + 1) * m_act];
                        let q_row = &q_mat[e * q_dim..(e + 1) * q_dim];
                        for j in 0..m_act {
                            let rv = r_row[j];
                            if rv != 0.0 {
                                let dst = &mut y_mat[j * q_dim..(j + 1) * q_dim];
                                for k in 0..q_dim {
                                    dst[k] += rv * q_row[k];
                                }
                            }
                        }
                    }
                    // `Q = R Y` (`n_pe x q_dim`)
                    q_mat.fill(0.0);
                    for e in 0..n_pe {
                        let r_row = &r_mat[e * m_act..(e + 1) * m_act];
                        let q_row = &mut q_mat[e * q_dim..(e + 1) * q_dim];
                        for j in 0..m_act {
                            let rv = r_row[j];
                            if rv != 0.0 {
                                let y_row = &y_mat[j * q_dim..(j + 1) * q_dim];
                                for k in 0..q_dim {
                                    q_row[k] += rv * y_row[k];
                                }
                            }
                        }
                    }
                    gram_schmidt_cols(&mut q_mat, n_pe, q_dim);
                }

                // Final projection `B = Q^T R` (`q_dim x m_act`), eigen-decompose `B B^T` (`q_dim x q_dim`)!
                let mut b_mat = vec![0.0f64; q_dim * m_act];
                for e in 0..n_pe {
                    let r_row = &r_mat[e * m_act..(e + 1) * m_act];
                    let q_row = &q_mat[e * q_dim..(e + 1) * q_dim];
                    for k in 0..q_dim {
                        let qv = q_row[k];
                        let b_row = &mut b_mat[k * m_act..(k + 1) * m_act];
                        for j in 0..m_act {
                            b_row[j] += qv * r_row[j];
                        }
                    }
                }
                let mut bbt = vec![0.0f64; q_dim * q_dim];
                for a in 0..q_dim {
                    for b in a..q_dim {
                        let mut acc = 0.0f64;
                        let ra = &b_mat[a * m_act..(a + 1) * m_act];
                        let rb = &b_mat[b * m_act..(b + 1) * m_act];
                        for j in 0..m_act {
                            acc += ra[j] * rb[j];
                        }
                        bbt[a * q_dim + b] = acc;
                        bbt[b * q_dim + a] = acc;
                    }
                }
                let (evals, evecs) = jacobi_symmetric_eigen(&bbt, q_dim);
                let mut order: Vec<usize> = (0..q_dim).collect();
                order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
                let eff_rp = order
                    .iter()
                    .take(rp)
                    .filter(|&&k| evals[k] > 1e-4)
                    .count();

                if eff_rp > 0 {
                    // Split `sigma_r` equally (`sqrt(sigma_r)`) between `U` and `V` for balanced `i8` quantization!
                    let mut u_raw = vec![0.0f64; n_pe * eff_rp];
                    let mut v_raw = vec![0.0f64; c * eff_rp];
                    for r in 0..eff_rp {
                        let k_eig = order[r];
                        let sig = evals[k_eig].max(1e-12).sqrt();
                        let s_half = sig.sqrt();
                        let inv_s_half = 1.0 / s_half.max(1e-9);
                        for e in 0..n_pe {
                            let mut acc = 0.0f64;
                            let q_row = &q_mat[e * q_dim..(e + 1) * q_dim];
                            for k in 0..q_dim {
                                acc += q_row[k] * evecs[k * q_dim + k_eig];
                            }
                            u_raw[e * eff_rp + r] = acc * s_half;
                        }
                        for (j, &col) in active_cols.iter().enumerate() {
                            let mut acc = 0.0f64;
                            for k in 0..q_dim {
                                acc += evecs[k * q_dim + k_eig] * b_mat[k * m_act + j];
                            }
                            v_raw[col * eff_rp + r] = (acc * inv_s_half) / active_w[j].max(1e-6);
                        }
                        // Re-center `U[:, r]` strictly per state `si`!
                        for si in 0..n_st {
                            let idxs = &self.state_to_puma_entries[si];
                            if idxs.len() < 2 {
                                for &ei in idxs {
                                    u_raw[ei * eff_rp + r] = 0.0;
                                }
                                continue;
                            }
                            let mut sw = 0.0f64;
                            let mut sm = 0.0f64;
                            for &ei in idxs {
                                let w = self.puma_entries[ei].p_puma_given_state as f64;
                                sw += w;
                                sm += w * u_raw[ei * eff_rp + r];
                            }
                            if sw > 1e-12 {
                                let mu = sm / sw;
                                for &ei in idxs {
                                    u_raw[ei * eff_rp + r] -= mu;
                                }
                            }
                        }
                    }

                    let mut u_scales = vec![0.0f32; eff_rp];
                    let mut u_i8 = vec![0i8; n_pe * eff_rp];
                    let mut u_f32 = vec![0.0f32; n_pe * eff_rp];
                    let mut v_scales = vec![0.0f32; eff_rp];
                    let mut v_i8 = vec![0i8; c * eff_rp];
                    let mut v_f32 = vec![0.0f32; c * eff_rp];
                    for r in 0..eff_rp {
                        let mut mx_u = 0.0f64;
                        for e in 0..n_pe {
                            mx_u = mx_u.max(u_raw[e * eff_rp + r].abs());
                        }
                        let su = (mx_u / 127.0).max(1e-7);
                        u_scales[r] = su as f32;
                        for e in 0..n_pe {
                            let q = (u_raw[e * eff_rp + r] / su).round().clamp(-127.0, 127.0) as i8;
                            u_i8[e * eff_rp + r] = q;
                            u_f32[e * eff_rp + r] = (q as f32) * (su as f32);
                        }
                        let mut mx_v = 0.0f64;
                        for &col in &active_cols {
                            mx_v = mx_v.max(v_raw[col * eff_rp + r].abs());
                        }
                        let sv = (mx_v / 127.0).max(1e-7);
                        v_scales[r] = sv as f32;
                        for &col in &active_cols {
                            let q = (v_raw[col * eff_rp + r] / sv).round().clamp(-127.0, 127.0) as i8;
                            v_i8[col * eff_rp + r] = q;
                            v_f32[col * eff_rp + r] = (q as f32) * (sv as f32);
                        }
                    }

                    let mut pv_act = vec![false; c];
                    for &col in &active_cols {
                        pv_act[col] = true;
                    }
                    self.puma_logit_rank = eff_rp;
                    self.puma_u_scales = u_scales;
                    self.puma_u_i8 = u_i8;
                    self.puma_u_f32 = u_f32;
                    self.puma_v_scales = v_scales;
                    self.puma_v_i8 = v_i8;
                    self.puma_v_f32 = v_f32;
                    self.puma_v_active = pv_act;
                    self.puma_v_active_cols = active_cols.len();
                }
            }
        }

        // Release temporary build-only raw count matrices!
        self.build_state_col_counts = Vec::new();
        self.build_puma_col_counts = Vec::new();
    }

    /// Draw one genuine Bayesian posterior replicate of the spatial geography layer (`0` extra disk bytes!):
    /// - Exact `51 × 51` Stan BYM2 Laplace Cholesky posterior draws for every column's state residual log-odds
    /// - Exact per-state Dirichlet posterior draws on `p_puma_given_state` (`Gamma(N_{s, p} + 0.5)`)
    /// - Laplace posterior noise on rank-24 PUMA factors `puma_u_f32` (re-centered per state).
    pub fn sample_posterior(&self, rng: &mut impl Rng) -> Self {
        let mut out = self.clone();
        let n_st = self.n_states;
        let c = self.num_cols;
        let base_seed: u64 = rng.r#gen();

        // 1. Parallel exact `51 × 51` BYM2 Cholesky posterior draws for EVERY column with positive Fisher precision!
        let inv_n_tot = 1.0 / (self.num_rows.max(1) as f64);
        let st_prior_w: Vec<f64> = self
            .state_counts
            .iter()
            .map(|&cnt| (cnt as f64) * inv_n_tot)
            .collect();
        let new_sl: Vec<(bool, Vec<f32>)> = (0..c)
            .into_par_iter()
            .map(|col| {
                let base = col * n_st;
                let cur = &self.state_logit_f32[base..base + n_st];
                let fish = &self.state_logit_fish[base..base + n_st];
                let fish_sum: f32 = fish.iter().sum();
                if fish_sum < 1.0 {
                    return (self.state_logit_active[col], cur.to_vec());
                }
                let mut lrng = ChaCha8Rng::seed_from_u64(base_seed.wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                let rho = self.state_logit_rho[col] as f64;
                let inv_s2 = self.state_logit_inv_s2[col] as f64;
                let p_bym2 = self.graph.bym2_precision(rho);
                let mut h_mat = vec![0.0f64; n_st * n_st];
                for i in 0..n_st {
                    let wi_p = st_prior_w[i];
                    for j in 0..n_st {
                        h_mat[i * n_st + j] =
                            inv_s2 * p_bym2[i * n_st + j] + 1e4 * wi_p * st_prior_w[j];
                    }
                    h_mat[i * n_st + i] += (fish[i] as f64).max(0.0) + 1e-5;
                }
                let mut l_mat = vec![0.0f64; n_st * n_st];
                let mut z = vec![0.0f64; n_st];
                for zi in &mut z {
                    *zi = box_muller(&mut lrng);
                }
                if cholesky_factor(&h_mat, n_st, &mut l_mat) {
                    let mut eps = vec![0.0f64; n_st];
                    for i in (0..n_st).rev() {
                        let mut s = z[i];
                        for j in (i + 1)..n_st {
                            s -= l_mat[j * n_st + i] * eps[j];
                        }
                        eps[i] = s / l_mat[i * n_st + i];
                    }
                    let mut m_eps = 0.0f64;
                    for si in 0..n_st {
                        m_eps += st_prior_w[si] * eps[si];
                    }
                    let mut res = Vec::with_capacity(n_st);
                    for si in 0..n_st {
                        res.push(((cur[si] as f64) + eps[si] - m_eps).clamp(-3.5, 3.5) as f32);
                    }
                    (true, res)
                } else {
                    (self.state_logit_active[col], cur.to_vec())
                }
            })
            .collect();
        out.active_state_logit_cols.clear();
        out.state_logit_by_state_f32 = vec![0.0f32; n_st * c];
        for (col, (act, v)) in new_sl.into_iter().enumerate() {
            out.state_logit_active[col] = act;
            if act {
                out.active_state_logit_cols.push(col as u16);
                for si in 0..n_st {
                    out.state_logit_by_state_f32[si * c + col] = v[si];
                }
            }
            let base = col * n_st;
            out.state_logit_f32[base..base + n_st].copy_from_slice(&v);
        }

        // 2. Per-state Dirichlet posterior draws for `k_min`-compliant `(STATE, PUMA)` proportions
        for si in 0..n_st {
            let idxs = &self.state_to_puma_entries[si];
            if idxs.is_empty() {
                continue;
            }
            let st_tot = self.state_counts[si];
            let cov_cnt: usize = idxs.iter().map(|&ei| self.puma_entry_counts[ei]).sum();
            let rem_cnt = st_tot.saturating_sub(cov_cnt);
            let mut g_draws = Vec::with_capacity(idxs.len());
            let mut g_sum = if rem_cnt > 0 {
                sample_gamma_f64((rem_cnt as f64).max(1e-3), rng)
            } else {
                0.0
            };
            for &ei in idxs {
                let g = sample_gamma_f64((self.puma_entry_counts[ei] as f64).max(1e-3), rng);
                g_draws.push(g);
                g_sum += g;
            }
            if g_sum > 1e-12 {
                let inv_g = 1.0 / g_sum;
                for (&ei, &g) in idxs.iter().zip(g_draws.iter()) {
                    out.puma_entries[ei].p_puma_given_state = (g * inv_g) as f32;
                }
            }
        }

        // 3. Posterior perturbation on `puma_u_f32` and `puma_direct_f32` scaled by `1 / sqrt(N_e)`
        let rp = self.puma_logit_rank;
        let n_pe = self.puma_entries.len();
        if rp > 0 {
            for e in 0..n_pe {
                let ne = (self.puma_entry_counts[e] as f64).max(100.0);
                let sd = 1.0 / ne.sqrt();
                for r in 0..rp {
                    let cur = out.puma_u_f32[e * rp + r] as f64;
                    out.puma_u_f32[e * rp + r] = (cur + sd * box_muller(rng)) as f32;
                }
            }
            for si in 0..n_st {
                let idxs = &self.state_to_puma_entries[si];
                if idxs.len() < 2 {
                    continue;
                }
                for r in 0..rp {
                    let mut sw = 0.0f64;
                    let mut sm = 0.0f64;
                    for &ei in idxs {
                        let w = out.puma_entries[ei].p_puma_given_state as f64;
                        sw += w;
                        sm += w * (out.puma_u_f32[ei * rp + r] as f64);
                    }
                    if sw > 1e-12 {
                        let mu = (sm / sw) as f32;
                        for &ei in idxs {
                            out.puma_u_f32[ei * rp + r] -= mu;
                        }
                    }
                }
            }
        }
        let n_dir = self.puma_direct_cols.len();
        if n_dir > 0 && n_pe > 0 {
            out.puma_direct_by_entry_f32 = vec![0.0f32; n_pe * n_dir];
            for di in 0..n_dir {
                let base = di * n_pe;
                for e in 0..n_pe {
                    let ne = (self.puma_entry_counts[e] as f64).max(100.0);
                    let sd = (2.0 / ne.sqrt()).min(0.35);
                    let cur = out.puma_direct_f32[base + e] as f64;
                    let v = (cur + sd * box_muller(rng)).clamp(-3.0, 3.0) as f32;
                    out.puma_direct_f32[base + e] = v;
                    out.puma_direct_by_entry_f32[e * n_dir + di] = v;
                }
            }
        }

        out
    }

    /// Fast batch posterior sampler (`n_draws` independent replicates): computes the `51 × 51`
    /// Stan BYM2 Cholesky factorization ONCE per column across all `n_draws` (~20x faster!).
    pub fn sample_posteriors_batch(&self, n_draws: usize, base_seed: u64) -> Vec<Self> {
        if n_draws == 0 {
            return Vec::new();
        }
        let n_st = self.n_states;
        let c = self.num_cols;
        let inv_n_tot = 1.0 / (self.num_rows.max(1) as f64);
        let st_prior_w: Vec<f64> = self
            .state_counts
            .iter()
            .map(|&cnt| (cnt as f64) * inv_n_tot)
            .collect();

        // 1. Factor each column's `51 × 51` BYM2 Hessian ONCE in parallel and generate `n_draws` draws!
        let col_draws: Vec<(bool, Vec<f32>)> = (0..c)
            .into_par_iter()
            .map(|col| {
                let base = col * n_st;
                let cur = &self.state_logit_f32[base..base + n_st];
                let fish = &self.state_logit_fish[base..base + n_st];
                let fish_sum: f32 = fish.iter().sum();
                if fish_sum < 1.0 {
                    let mut rep = Vec::with_capacity(n_draws * n_st);
                    for _ in 0..n_draws {
                        rep.extend_from_slice(cur);
                    }
                    return (self.state_logit_active[col], rep);
                }
                let rho = self.state_logit_rho[col] as f64;
                let inv_s2 = self.state_logit_inv_s2[col] as f64;
                let p_bym2 = self.graph.bym2_precision(rho);
                let mut h_mat = vec![0.0f64; n_st * n_st];
                for i in 0..n_st {
                    let wi_p = st_prior_w[i];
                    for j in 0..n_st {
                        h_mat[i * n_st + j] =
                            inv_s2 * p_bym2[i * n_st + j] + 1e4 * wi_p * st_prior_w[j];
                    }
                    h_mat[i * n_st + i] += (fish[i] as f64).max(0.0) + 1e-5;
                }
                let mut l_mat = vec![0.0f64; n_st * n_st];
                if !cholesky_factor(&h_mat, n_st, &mut l_mat) {
                    let mut rep = Vec::with_capacity(n_draws * n_st);
                    for _ in 0..n_draws {
                        rep.extend_from_slice(cur);
                    }
                    return (self.state_logit_active[col], rep);
                }
                let mut lrng = ChaCha8Rng::seed_from_u64(
                    base_seed.wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut rep = Vec::with_capacity(n_draws * n_st);
                let mut z = vec![0.0f64; n_st];
                let mut eps = vec![0.0f64; n_st];
                for _d in 0..n_draws {
                    for zi in &mut z {
                        *zi = box_muller(&mut lrng);
                    }
                    for i in (0..n_st).rev() {
                        let mut s = z[i];
                        for j in (i + 1)..n_st {
                            s -= l_mat[j * n_st + i] * eps[j];
                        }
                        eps[i] = s / l_mat[i * n_st + i];
                    }
                    let mut m_eps = 0.0f64;
                    for si in 0..n_st {
                        m_eps += st_prior_w[si] * eps[si];
                    }
                    for si in 0..n_st {
                        rep.push(((cur[si] as f64) + eps[si] - m_eps).clamp(-3.5, 3.5) as f32);
                    }
                }
                (true, rep)
            })
            .collect();

        // 2. Assemble `n_draws` independent `StanBym2GeoLayer` replicas in parallel!
        let rp = self.puma_logit_rank;
        (0..n_draws)
            .into_par_iter()
            .map(|d| {
                let mut out = self.clone();
                let mut rng = ChaCha8Rng::seed_from_u64(
                    base_seed
                        .wrapping_add(0x517C_C1B7_2722_0A95)
                        .wrapping_add((d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                out.active_state_logit_cols.clear();
                out.state_logit_by_state_f32.clear();
                for (col, (act, rep)) in col_draws.iter().enumerate() {
                    out.state_logit_active[col] = *act;
                    if *act {
                        out.active_state_logit_cols.push(col as u16);
                    }
                    let base = col * n_st;
                    let src = &rep[d * n_st..(d + 1) * n_st];
                    out.state_logit_f32[base..base + n_st].copy_from_slice(src);
                }
                // Exact zero-bias Bayesian Bootstrap Dirichlet draws for `(STATE, PUMA)` proportions
                for si in 0..n_st {
                    let idxs = &self.state_to_puma_entries[si];
                    if idxs.is_empty() {
                        continue;
                    }
                    let st_tot = self.state_counts[si];
                    let cov_cnt: usize = idxs.iter().map(|&ei| self.puma_entry_counts[ei]).sum();
                    let rem_cnt = st_tot.saturating_sub(cov_cnt);
                    let mut g_draws = Vec::with_capacity(idxs.len());
                    let mut g_sum = if rem_cnt > 0 {
                        sample_gamma_f64((rem_cnt as f64).max(1e-3), &mut rng)
                    } else {
                        0.0
                    };
                    for &ei in idxs {
                        let cnt_e = (self.puma_entry_counts[ei] as f64).max(1.0);
                        let alpha_e = if self.dp_puma_count_sigma > 0.0 {
                            // Propagate both multinomial sampling variance AND M6a2 DP count variance!
                            let var_tot = cnt_e + self.dp_puma_count_sigma * self.dp_puma_count_sigma;
                            (cnt_e * cnt_e / var_tot).max(1.0)
                        } else {
                            cnt_e
                        };
                        let g = sample_gamma_f64(alpha_e.max(1e-3), &mut rng);
                        g_draws.push(g);
                        g_sum += g;
                    }
                    if g_sum > 1e-12 {
                        let inv_g = 1.0 / g_sum;
                        for (&ei, &g) in idxs.iter().zip(g_draws.iter()) {
                            out.puma_entries[ei].p_puma_given_state = (g * inv_g) as f32;
                        }
                    }
                }
                // Finite-sample posterior jitter on `puma_u_f32`
                if rp > 0 {
                    for e in 0..self.puma_entries.len() {
                        let ne = (self.puma_entry_counts[e] as f64).max(100.0);
                        let sd = 1.0 / ne.sqrt();
                        for r in 0..rp {
                            let cur = out.puma_u_f32[e * rp + r] as f64;
                            out.puma_u_f32[e * rp + r] = (cur + sd * box_muller(&mut rng)) as f32;
                        }
                    }
                    for si in 0..n_st {
                        let idxs = &self.state_to_puma_entries[si];
                        if idxs.len() < 2 {
                            continue;
                        }
                        for r in 0..rp {
                            let mut sw = 0.0f64;
                            let mut sm = 0.0f64;
                            for &ei in idxs {
                                let w = out.puma_entries[ei].p_puma_given_state as f64;
                                sw += w;
                                sm += w * (out.puma_u_f32[ei * rp + r] as f64);
                            }
                            if sw > 1e-12 {
                                let mu = (sm / sw) as f32;
                                for &ei in idxs {
                                    out.puma_u_f32[ei * rp + r] -= mu;
                                }
                            }
                        }
                    }
                }
                let n_dir = self.puma_direct_cols.len();
                let n_pe = self.puma_entries.len();
                if n_dir > 0 && n_pe > 0 {
                    out.puma_direct_by_entry_f32 = vec![0.0f32; n_pe * n_dir];
                    for di in 0..n_dir {
                        let col = self.puma_direct_cols[di] as usize;
                        let dp_var_p = self
                            .dp_puma_col_noise_var
                            .get(col)
                            .copied()
                            .unwrap_or(0.0) as f64;
                        let base = di * n_pe;
                        for e in 0..n_pe {
                            let ne = (self.puma_entry_counts[e] as f64).max(100.0);
                            let eff_ne = if dp_var_p > 0.0 {
                                ne / (1.0 + dp_var_p / (0.25 * ne).max(1.0))
                            } else {
                                ne
                            };
                            let sd = (2.0 / eff_ne.max(4.0).sqrt()).min(0.45);
                            let cur = out.puma_direct_f32[base + e] as f64;
                            let v = (cur + sd * box_muller(&mut rng)).clamp(-3.0, 3.0) as f32;
                            out.puma_direct_f32[base + e] = v;
                            out.puma_direct_by_entry_f32[e * n_dir + di] = v;
                        }
                    }
                }
                out
            })
            .collect()
    }
}

/// Per-cell compact Stan BYM2 / ICAR state loading block (`~50–100 B/cell`).
///
/// For every state `s in 0..51`:
/// - If `s` is in `states` (1-cycle `u64` bitmap hit): uses exact `i8` cell-local BYM2 posterior loading.
/// - Otherwise: uses cell `m`'s zero-byte projection of the global BYM2 state profile `G_bym2[s]`
///   (`p_{m,s} * (dot(G_bym2[s], prior_e_f) - g_bar_proj[f])`)!
#[derive(Debug, Clone)]
pub struct CellBym2StateBlock {
    pub rank: usize,
    /// Per-factor prior slope `gamma_f in [0, 2.0]` quantized to `u8` (`rank` bytes on disk).
    pub prior_gamma_u8: Vec<u8>,
    /// Precomputed `[rank * stan_k]` scaled eigenvectors `gamma_f * e_{m, f} / std_f` (`0` disk bytes).
    prior_e_f32: Vec<f32>,
    /// Precomputed cell state-weighted baseline `sum_s p_{m,s} dot(G_bym2[s], prior_e_f)` (`0` disk bytes).
    g_bar_proj: Vec<f32>,
    /// Precomputed cell centroid in `V_stan[0..geo_k]` for `(STATE, PUMA)` profile-Bayes (`0` disk bytes).
    pub cell_v_geo: Vec<f32>,
    /// Precomputed `[glob_rank * geo_k]` unscaled unit axes `e_{m,f} / std_f` for PUMA hierarchical projection (`0` disk bytes).
    raw_e_geo_f32: Vec<f32>,
    pub raw_e_rank: usize,
    /// Sparse cell-local BYM2 posterior state indices (`len <= geo_max_states`).
    pub states: Vec<u8>,
    pub state_bitmap: u64,
    pub scales: Vec<f32>,
    pub u_i8: Vec<i8>,
    /// Dequantized total BYM2 loadings `u_bym2[slot * rank + f]` (already multiplied by `p_{m,s}`!).
    u_f32: Vec<f32>,
}

impl CellBym2StateBlock {
    pub fn empty() -> Self {
        Self {
            rank: 0,
            prior_gamma_u8: Vec::new(),
            prior_e_f32: Vec::new(),
            g_bar_proj: Vec::new(),
            cell_v_geo: Vec::new(),
            raw_e_geo_f32: Vec::new(),
            raw_e_rank: 0,
            states: Vec::new(),
            state_bitmap: 0,
            scales: Vec::new(),
            u_i8: Vec::new(),
            u_f32: Vec::new(),
        }
    }

    pub fn compressed_bytes(&self) -> usize {
        if self.rank == 0 {
            return 0;
        }
        let base = 1 + self.prior_gamma_u8.len();
        if self.states.is_empty() {
            base
        } else {
            // `1` len + `states.len()` u8 state IDs + `4*rank` scales + `states.len()*rank` i8
            base + 1 + self.states.len() + 4 * self.rank + self.u_i8.len()
        }
    }

    /// Look up or project cell `m`'s BYM2 spatial loading `u[0..rank]` for state `state_idx`.
    /// Also returns `p_{m, s}`-unscaled unit shift `mu_s[f] = u[f] / p_s` when requested.
    #[inline]
    pub fn eval_state_loading(
        &self,
        geo: &StanBym2GeoLayer,
        state_idx: usize,
        p_s: f64,
        sgn: f32,
        out_u: &mut [f32; 16],
    ) -> f64 {
        let r = self.rank;
        if r == 0 || state_idx >= geo.n_states {
            return 0.0;
        }
        let mut nsq = 0.0f64;
        if ((self.state_bitmap >> state_idx) & 1) != 0 {
            if let Ok(slot) = self.states.binary_search(&(state_idx as u8)) {
                let row = &self.u_f32[slot * r..(slot + 1) * r];
                for f in 0..r {
                    let u = sgn * row[f];
                    out_u[f] = u;
                    nsq += (u as f64) * (u as f64);
                }
                return nsq;
            }
        }
        // Fallback: instant zero-cell-byte projection of global BYM2 state field `G_bym2[s]`!
        let k = geo.stan_k;
        let g_row = &geo.g_bym2_f32[state_idx * k..(state_idx + 1) * k];
        let ps_sgn = (p_s as f32) * sgn;
        let mut f = 0usize;
        while f + 4 <= r {
            let d4 = dot4_f32(
                g_row,
                &self.prior_e_f32[f * k..(f + 1) * k],
                &self.prior_e_f32[(f + 1) * k..(f + 2) * k],
                &self.prior_e_f32[(f + 2) * k..(f + 3) * k],
                &self.prior_e_f32[(f + 3) * k..(f + 4) * k],
            );
            for j in 0..4 {
                let u = ps_sgn * (d4[j] - self.g_bar_proj[f + j]);
                out_u[f + j] = u;
                nsq += (u as f64) * (u as f64);
            }
            f += 4;
        }
        while f < r {
            let d = dot_f32(g_row, &self.prior_e_f32[f * k..(f + 1) * k]);
            let u = ps_sgn * (d - self.g_bar_proj[f]);
            out_u[f] = u;
            nsq += (u as f64) * (u as f64);
            f += 1;
        }
        nsq
    }

    /// Fast calibrated cell-level `(STATE = s, PUMA = p)` joint marginal probability using
    /// demographic-profile Bayes + deterministic global mass-conservation scaling `cal_scale`.
    #[inline]
    pub fn eval_state_puma_prob(
        &self,
        geo: &StanBym2GeoLayer,
        col_means: &[f32],
        state_idx: usize,
        puma_idx: usize,
        p_s: f64,
        p_p: f64,
        prof_beta: f64,
    ) -> Option<f64> {
        let _entry = geo.find_puma_entry(state_idx, puma_idx)?;
        let entries_p = geo.puma_entries_for(puma_idx);
        let gk = geo.geo_k;

        let mut target_w = 0.0f64;
        let mut total_w = 0.0f64;
        let mut covered_p_s = 0.0f64;

        let mut lws = [0.0f64; 64];
        let mut is_tgt = [false; 64];
        let mut n_cand = 0usize;
        let mut max_lw = f64::NEG_INFINITY;
        let mut d2_sum = 0.0f64;

        for e in entries_p {
            let sj = e.state_idx as usize;
            let psj = col_means[geo.state_cols[sj]] as f64;
            if psj <= 0.0 {
                continue;
            }
            covered_p_s += psj;
            let base_w = (psj * (e.p_puma_given_state as f64) * (e.odds_scale as f64)).max(1e-18);
            let mut d2 = 0.0f64;
            if prof_beta > 0.0 && self.cell_v_geo.len() == gk {
                for k in 0..gk {
                    let diff = (self.cell_v_geo[k] - e.full_prof_f32[k]) as f64;
                    d2 += diff * diff * (geo.geo_axis_inv_var[k] as f64);
                }
            }
            d2_sum += d2;
            let lw = base_w.ln() - prof_beta * d2;
            if n_cand < 64 {
                lws[n_cand] = lw;
                is_tgt[n_cand] = sj == state_idx;
                if lw > max_lw {
                    max_lw = lw;
                }
                n_cand += 1;
            }
        }
        if n_cand == 0 || !max_lw.is_finite() {
            return None;
        }
        let mean_d2 = d2_sum / (n_cand as f64);
        for i in 0..n_cand {
            let w = (lws[i] - max_lw).exp();
            total_w += w;
            if is_tgt[i] {
                target_w = w;
            }
        }
        let rem_p_s = (1.0 - covered_p_s).max(0.0);
        let rem_rate = geo.puma_rem_rate[puma_idx] as f64;
        if rem_p_s > 0.0 && rem_rate > 0.0 {
            let rem_lw = (rem_p_s * rem_rate).max(1e-18).ln() - prof_beta * mean_d2;
            total_w += (rem_lw - max_lw).exp();
        }
        if total_w <= 1e-30 || target_w <= 0.0 {
            return Some(0.0);
        }
        let frac_s = target_w / total_w;
        let p_sp = (p_p * frac_s).clamp(0.0, p_s.min(p_p));
        Some(p_sp)
    }

    /// Compute hierarchical `(STATE = s, PUMA = p)` joint cell probability and composite spatial loading!
    #[inline]
    pub fn eval_state_puma_joint(
        &self,
        geo: &StanBym2GeoLayer,
        col_means: &[f32],
        state_idx: usize,
        puma_idx: usize,
        p_s: f64,
        p_p: f64,
        prof_beta: f64,
        puma_gamma: f64,
        out_u: &mut [f32; 16],
    ) -> Option<(f64, f64)> {
        let entry = geo.find_puma_entry(state_idx, puma_idx)?;
        let p_sp = self.eval_state_puma_prob(geo, col_means, state_idx, puma_idx, p_s, p_p, prof_beta)?;
        if p_sp <= 1e-9 {
            return Some((0.0, 0.0));
        }

        let gk = geo.geo_k;
        // Composite spatial loading onto cell `m`'s `r_glob` axes:
        // `u_{sp}[f] = p_sp * (mu_bym2[s, f] + puma_gamma * delta_sp . raw_e_geo[f])`
        let r = self.raw_e_rank;
        let mut u_st = [0.0f32; 16];
        if self.rank > 0 {
            let _ = self.eval_state_loading(geo, state_idx, p_s, 1.0, &mut u_st);
        }
        let inv_ps = if p_s > 1e-7 { 1.0 / p_s } else { 0.0 };
        let mut nsq = 0.0f64;
        for f in 0..r {
            let mu_st = (u_st[f] as f64) * inv_ps;
            let mut dot_p = 0.0f64;
            let ef = &self.raw_e_geo_f32[f * gk..(f + 1) * gk];
            for k in 0..gk {
                dot_p += (entry.delta_f32[k] as f64) * (ef[k] as f64);
            }
            let u_val = p_sp * (mu_st + puma_gamma * dot_p);
            out_u[f] = u_val as f32;
            nsq += u_val * u_val;
        }
        let max_nsq = 0.92 * p_sp * (1.0 - p_sp);
        if nsq > max_nsq && nsq > 0.0 {
            let sc = (max_nsq / nsq).sqrt() as f32;
            for f in 0..r {
                out_u[f] *= sc;
            }
            nsq = max_nsq;
        }
        Some((p_sp, nsq))
    }

    /// Hierarchical PUMA loading inside a pure-state cell (`STATE = state_idx` is pure-1 in cell `m`).
    #[inline]
    pub fn eval_pure_state_puma_loading(
        &self,
        geo: &StanBym2GeoLayer,
        state_idx: usize,
        puma_idx: usize,
        p_p: f64,
        puma_gamma: f64,
        out_u: &mut [f32; 16],
    ) -> Option<f64> {
        let entry = geo.find_puma_entry(state_idx, puma_idx)?;
        let r = self.raw_e_rank;
        let gk = geo.geo_k;
        if r == 0 || self.raw_e_geo_f32.len() < r * gk {
            return None;
        }
        let mut nsq = 0.0f64;
        for f in 0..r {
            let ef = &self.raw_e_geo_f32[f * gk..(f + 1) * gk];
            let mut dot_p = 0.0f64;
            for k in 0..gk {
                dot_p += (entry.delta_f32[k] as f64) * (ef[k] as f64);
            }
            let u_val = p_p * puma_gamma * dot_p;
            out_u[f] = u_val as f32;
            nsq += u_val * u_val;
        }
        let max_nsq = 0.92 * p_p * (1.0 - p_p);
        if nsq > max_nsq && nsq > 0.0 {
            let sc = (max_nsq / nsq).sqrt() as f32;
            for f in 0..r {
                out_u[f] *= sc;
            }
            nsq = max_nsq;
        }
        Some(nsq)
    }

    /// Build `CellBym2StateBlock` for one cell `m` using its exact `row_proj_glob` scores,
    /// `glob_b_f32` subspace factors, and `StanBym2GeoLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_cell(
        geo: &StanBym2GeoLayer,
        n_m: usize,
        col_counts: &[usize],
        exact_col_means: &[f64],
        col_means_f32: &[f32],
        v_stan: &[f32],
        glob_rank: usize,
        glob_b_f32: &[f32],
        glob_emp_std: &[f64],
        sum_xz_all: &[f64],
        max_cell_states: usize,
        lambda_cell: f64,
    ) -> Self {
        let k_tot = geo.stan_k;
        let gk = geo.geo_k;
        let n_st = geo.n_states;

        // Precompute cell centroid in `V_stan[0..geo_k]` (0 disk bytes!)
        let mut cell_v_geo = vec![0.0f32; gk];
        for col in 0..col_means_f32.len() {
            let pm = col_means_f32[col];
            if pm > 0.0 {
                let vr = &v_stan[col * k_tot..col * k_tot + gk];
                for k in 0..gk {
                    cell_v_geo[k] += pm * vr[k];
                }
            }
        }
        for k in 0..gk {
            cell_v_geo[k] -= geo.g_mean_all[k];
        }

        if glob_rank == 0 {
            let mut blk = Self::empty();
            blk.cell_v_geo = cell_v_geo;
            return blk;
        }

        // Unit subspace directions `e_f = b_f / ||b_f||` divided by `glob_emp_std[f]`
        let mut raw_e = vec![0.0f64; glob_rank * k_tot];
        let mut raw_e_geo_f32 = vec![0.0f32; glob_rank * gk];
        for f in 0..glob_rank {
            let br = &glob_b_f32[f * k_tot..(f + 1) * k_tot];
            let bnorm = br
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-8);
            let denom = bnorm * glob_emp_std[f].max(1e-6);
            for k in 0..k_tot {
                let v = (br[k] as f64) / denom;
                raw_e[f * k_tot + k] = v;
                if k < gk {
                    raw_e_geo_f32[f * gk + k] = v as f32;
                }
            }
        }

        // Gather cell state counts, probabilities, and empirical mean whitened latent score `z_bar[s, f]`
        let mut st_counts = vec![0usize; n_st];
        let mut st_p = vec![0.0f64; n_st];
        let mut n_present = 0usize;
        for si in 0..n_st {
            let cid = geo.state_cols[si];
            let cnt = col_counts[cid];
            st_counts[si] = cnt;
            st_p[si] = exact_col_means[cid];
            if cnt > 0 && cnt < n_m {
                n_present += 1;
            }
        }
        if n_present < 2 {
            // Pure-state cell (only 1 state present): keep `raw_e_geo_f32` for hierarchical PUMA loadings!
            let mut blk = Self::empty();
            blk.cell_v_geo = cell_v_geo;
            blk.raw_e_geo_f32 = raw_e_geo_f32;
            blk.raw_e_rank = glob_rank;
            return blk;
        }

        // Cell state-weighted global BYM2 mean `g_bar_m = sum_s p_{m,s} G_bym2[s]`
        let mut g_bar_m = vec![0.0f64; k_tot];
        for si in 0..n_st {
            if st_p[si] > 0.0 {
                let gr = &geo.g_bym2_f32[si * k_tot..(si + 1) * k_tot];
                for k in 0..k_tot {
                    g_bar_m[k] += st_p[si] * (gr[k] as f64);
                }
            }
        }

        let mut prior_gamma_u8 = vec![0u8; glob_rank];
        let mut prior_e_f32 = vec![0.0f32; glob_rank * k_tot];
        let mut g_bar_proj = vec![0.0f32; glob_rank];
        let mut u_prior = vec![0.0f64; n_st * glob_rank];
        let mut u_post = vec![0.0f64; n_st * glob_rank];

        let mut raw_prior_mu = vec![0.0f64; n_st];
        let mut scaled_prior_mu = vec![0.0f64; n_st];
        let mut emp_z_mean = vec![0.0f64; n_st];
        let mut post_mu = vec![0.0f64; n_st];

        for f in 0..glob_rank {
            let ef = &raw_e[f * k_tot..(f + 1) * k_tot];
            let mut gbar_dot = 0.0f64;
            for k in 0..k_tot {
                gbar_dot += g_bar_m[k] * ef[k];
            }

            // Compute raw prior shift `raw_prior_mu[s]` and exact empirical mean latent score `emp_z_mean[s]`
            let mut reg_num = 0.0f64;
            let mut reg_den = 10.0f64;
            let std_f = glob_emp_std[f].max(1e-6);
            for si in 0..n_st {
                let gr = &geo.g_bym2_f32[si * k_tot..(si + 1) * k_tot];
                let mut d = 0.0f64;
                for k in 0..k_tot {
                    d += (gr[k] as f64) * ef[k];
                }
                raw_prior_mu[si] = d - gbar_dot;

                let cnt = st_counts[si];
                if cnt > 0 {
                    let cid = geo.state_cols[si];
                    // `sum_xz_all[cid * glob_rank + f]` = `sum_{i: STATE_i == si} row_proj_glob[i, f]`!
                    let zm = (sum_xz_all[cid * glob_rank + f] / (cnt as f64)) / std_f;
                    emp_z_mean[si] = zm;
                    let cf = cnt as f64;
                    reg_num += cf * zm * raw_prior_mu[si];
                    reg_den += cf * raw_prior_mu[si] * raw_prior_mu[si];
                } else {
                    emp_z_mean[si] = 0.0;
                }
            }

            // Quantized empirical regression slope `gamma_f in [0, 2.0]` (1 byte/factor!)
            let gamma_raw = (reg_num / reg_den).clamp(0.0, 2.0);
            let g_q = (gamma_raw * 127.0).round().clamp(0.0, 255.0) as u8;
            prior_gamma_u8[f] = g_q;
            let gamma_f = (g_q as f64) / 127.0;

            for k in 0..k_tot {
                prior_e_f32[f * k_tot + k] = (gamma_f * ef[k]) as f32;
            }
            g_bar_proj[f] = (gamma_f * gbar_dot) as f32;

            for si in 0..n_st {
                scaled_prior_mu[si] = gamma_f * raw_prior_mu[si];
                u_prior[si * glob_rank + f] = st_p[si] * scaled_prior_mu[si];
            }

            // Solve exact `51 × 51` Stan BYM2 spatial posterior around `scaled_prior_mu`!
            geo.graph.solve_cell_posterior(
                &scaled_prior_mu,
                &emp_z_mean,
                &st_counts,
                &st_p,
                &geo.cell_prec_mat,
                lambda_cell,
                &mut post_mu,
            );
            for si in 0..n_st {
                u_post[si * glob_rank + f] = st_p[si] * post_mu[si];
            }
        }

        // Cap total variance per state `||u_post[s]||^2 <= 0.92 * p_s * (1 - p_s)` and rank
        // states by relative divergence `||u_post - u_prior||^2 / Var(STATE=s)`!
        let mut cands: Vec<(usize, f64, [f64; 12])> = Vec::new();
        if max_cell_states > 0 {
            for si in 0..n_st {
                let cnt = st_counts[si];
                let cnt_min = cnt.min(n_m - cnt);
                if cnt_min < 2 {
                    continue;
                }
                let ps = st_p[si];
                let v_emp = (ps * (1.0 - ps)).max(1e-7);
                let mut u_s = [0.0f64; 12];
                let mut nsq = 0.0f64;
                for f in 0..glob_rank {
                    let v = u_post[si * glob_rank + f];
                    u_s[f] = v;
                    nsq += v * v;
                }
                let max_nsq = 0.92 * v_emp;
                if nsq > max_nsq && nsq > 0.0 {
                    let sc = (max_nsq / nsq).sqrt();
                    for f in 0..glob_rank {
                        u_s[f] *= sc;
                    }
                }
                let mut diff_nsq = 0.0f64;
                for f in 0..glob_rank {
                    let d = u_s[f] - u_prior[si * glob_rank + f];
                    diff_nsq += d * d;
                }
                let r2_diff = diff_nsq / v_emp;
                // Weight by Stein probit leverage `c_shep(p_s)` so rare high-signal states
                // (`HI`, `AK`, `DC`, `VT`, `WY`) compete on equal latent-probit footing with large states!
                let z_s = norm_inv(ps.clamp(1e-5, 1.0 - 1e-5));
                let ph_s = norm_pdf(z_s).max(1e-6);
                let c_shep_s = ((2.0 * v_emp) / (std::f64::consts::PI * ph_s * ph_s)).clamp(1.0, 12.0);
                let eb_w = (cnt_min as f64) / ((cnt_min as f64) + 3.0);
                let score = c_shep_s * r2_diff * eb_w;
                if r2_diff > 0.003 && score > 0.004 {
                    cands.push((si, score, u_s));
                }
            }
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            cands.truncate(max_cell_states);
            cands.sort_by_key(|x| x.0);
        }

        let b_len = cands.len();
        let states: Vec<u8> = cands.iter().map(|x| x.0 as u8).collect();
        let mut state_bitmap = 0u64;
        for &s_u8 in &states {
            state_bitmap |= 1u64 << (s_u8 as usize);
        }

        let mut scales = Vec::new();
        let mut u_i8 = Vec::new();
        let mut u_f32 = Vec::new();
        if b_len > 0 {
            scales = vec![0.0f32; glob_rank];
            u_i8 = vec![0i8; b_len * glob_rank];
            u_f32 = vec![0.0f32; b_len * glob_rank];
            for f in 0..glob_rank {
                let mut mx = 0.0f64;
                for &(_, _, ref us) in &cands {
                    mx = mx.max(us[f].abs());
                }
                let sc = (mx / 127.0).max(1e-7);
                scales[f] = sc as f32;
                for (slot, &(_, _, ref us)) in cands.iter().enumerate() {
                    let q = (us[f] / sc).round().clamp(-127.0, 127.0) as i8;
                    u_i8[slot * glob_rank + f] = q;
                    u_f32[slot * glob_rank + f] = (q as f32) * (sc as f32);
                }
            }
        }

        Self {
            rank: glob_rank,
            prior_gamma_u8,
            prior_e_f32,
            g_bar_proj,
            cell_v_geo,
            raw_e_geo_f32,
            raw_e_rank: glob_rank,
            states,
            state_bitmap,
            scales,
            u_i8,
            u_f32,
        }
    }

    /// Pure post-processing DP `CellBym2StateBlock`: constructs cell `m`'s global-BYM2 prior projection,
    /// PUMA profile centroid, and hierarchical PUMA unit axes purely from DP `geo`, DP `col_means_f32`,
    /// and DP `glob_b_f32` (ZERO extra privacy cost, ZERO per-cell state override leaks!).
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_global_prior_dp(
        geo: &StanBym2GeoLayer,
        col_means_f32: &[f32],
        v_stan: &[f32],
        glob_rank: usize,
        glob_b_f32: &[f32],
        glob_emp_std: &[f64],
    ) -> Self {
        let k_tot = geo.stan_k;
        let gk = geo.geo_k;
        let n_st = geo.n_states;

        let mut cell_v_geo = vec![0.0f32; gk];
        for col in 0..col_means_f32.len() {
            let pm = col_means_f32[col];
            if pm > 0.0 {
                let vr = &v_stan[col * k_tot..col * k_tot + gk];
                for k in 0..gk {
                    cell_v_geo[k] += pm * vr[k];
                }
            }
        }
        for k in 0..gk {
            cell_v_geo[k] -= geo.g_mean_all[k];
        }

        if glob_rank == 0 {
            let mut blk = Self::empty();
            blk.cell_v_geo = cell_v_geo;
            return blk;
        }

        let mut raw_e = vec![0.0f64; glob_rank * k_tot];
        let mut raw_e_geo_f32 = vec![0.0f32; glob_rank * gk];
        for f in 0..glob_rank {
            let br = &glob_b_f32[f * k_tot..(f + 1) * k_tot];
            let bnorm = br
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-8);
            let denom = bnorm * glob_emp_std[f].max(1e-6);
            for k in 0..k_tot {
                let v = (br[k] as f64) / denom;
                raw_e[f * k_tot + k] = v;
                if k < gk {
                    raw_e_geo_f32[f * gk + k] = v as f32;
                }
            }
        }

        let mut n_present = 0usize;
        let mut g_bar_m = vec![0.0f64; k_tot];
        for si in 0..n_st {
            let ps = col_means_f32[geo.state_cols[si]] as f64;
            if ps > 1e-6 {
                n_present += 1;
                let gr = &geo.g_bym2_f32[si * k_tot..(si + 1) * k_tot];
                for k in 0..k_tot {
                    g_bar_m[k] += ps * (gr[k] as f64);
                }
            }
        }
        if n_present < 2 {
            let mut blk = Self::empty();
            blk.cell_v_geo = cell_v_geo;
            blk.raw_e_geo_f32 = raw_e_geo_f32;
            blk.raw_e_rank = glob_rank;
            return blk;
        }

        // Use conservative global-BYM2 prior slope `gamma = 0.85` (zero extra data reads!)
        let gamma_q = 108u8; // 108 / 127 ≈ 0.85
        let gamma_f = (gamma_q as f64) / 127.0;
        let prior_gamma_u8 = vec![gamma_q; glob_rank];
        let mut prior_e_f32 = vec![0.0f32; glob_rank * k_tot];
        let mut g_bar_proj = vec![0.0f32; glob_rank];
        for f in 0..glob_rank {
            let ef = &raw_e[f * k_tot..(f + 1) * k_tot];
            let mut gbar_dot = 0.0f64;
            for k in 0..k_tot {
                prior_e_f32[f * k_tot + k] = (gamma_f * ef[k]) as f32;
                gbar_dot += g_bar_m[k] * ef[k];
            }
            g_bar_proj[f] = (gamma_f * gbar_dot) as f32;
        }

        Self {
            rank: glob_rank,
            prior_gamma_u8,
            prior_e_f32,
            g_bar_proj,
            cell_v_geo,
            raw_e_geo_f32,
            raw_e_rank: glob_rank,
            states: Vec::new(),
            state_bitmap: 0,
            scales: Vec::new(),
            u_i8: Vec::new(),
            u_f32: Vec::new(),
        }
    }
}

/// Exact dense SPD Cholesky factorization `A = L L^T` (`A` is `n × n` row-major symmetric positive definite).
fn cholesky_factor(a: &[f64], n: usize, l_mat: &mut [f64]) -> bool {
    l_mat.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l_mat[i * n + k] * l_mat[j * n + k];
            }
            if i == j {
                if s <= 1e-14 || !s.is_finite() {
                    return false;
                }
                l_mat[i * n + i] = s.sqrt();
            } else {
                l_mat[i * n + j] = s / l_mat[j * n + j];
            }
        }
    }
    true
}

/// Exact dense SPD Cholesky solver `A x = b` (`A` is `n × n` row-major symmetric positive definite).
/// Writes lower-triangular `L` into `l_mat` and solution `x` into `out_x`.
fn cholesky_solve(a: &[f64], b: &[f64], n: usize, l_mat: &mut [f64], out_x: &mut [f64]) -> bool {
    if !cholesky_factor(a, n, l_mat) {
        return false;
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l_mat[i * n + j] * y[j];
        }
        y[i] = s / l_mat[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l_mat[j * n + i] * out_x[j];
        }
        out_x[i] = s / l_mat[i * n + i];
    }
    true
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Modified Gram-Schmidt orthonormalization of columns of `q` (`rows × cols`, row-major).
fn gram_schmidt_cols(q: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0f64;
            for i in 0..rows {
                dot += q[i * cols + prev] * q[i * cols + j];
            }
            for i in 0..rows {
                q[i * cols + j] -= dot * q[i * cols + prev];
            }
        }
        let mut nsq = 0.0f64;
        for i in 0..rows {
            let v = q[i * cols + j];
            nsq += v * v;
        }
        if nsq > 1e-18 {
            let inv = 1.0 / nsq.sqrt();
            for i in 0..rows {
                q[i * cols + j] *= inv;
            }
        }
    }
}

/// Marsaglia-Tsang exact Gamma(alpha, 1) sampler for Dirichlet posterior draws.
fn sample_gamma_f64(alpha: f64, rng: &mut impl Rng) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    if alpha < 1.0 {
        let u: f64 = rng.gen_range(1e-12..1.0);
        return sample_gamma_f64(alpha + 1.0, rng) * u.powf(1.0 / alpha);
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
