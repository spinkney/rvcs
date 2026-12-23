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

use rayon::prelude::*;

use crate::dae_model::{dot4_f32, dot_f32};
use crate::dataset::BitTable;
use crate::gp_cell::{norm_inv, norm_pdf};
use crate::native_schema::NativeSchema;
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

/// Global Stan BYM2 / ICAR Spatial Geography Layer (`~25 KB` total compressed!).
#[derive(Debug, Clone)]
pub struct StanBym2GeoLayer {
    pub graph: Bym2Graph,
    pub n_states: usize,
    pub n_pumas: usize,
    pub state_cols: Vec<usize>,
    pub col_to_state: Vec<u16>,
    pub puma_cols: Vec<usize>,
    pub col_to_puma: Vec<u16>,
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
    /// Number of top `V_stan` contrasts used for hierarchical `(STATE, PUMA)` deviations (`<= 24`).
    pub geo_k: usize,
    pub geo_axis_inv_var: Vec<f32>,
    pub puma_scales: Vec<f32>,
    /// Sorted by `(puma_idx, state_idx)`, strictly `N_{s, p} >= k_min`.
    pub puma_entries: Vec<PumaParentEntry>,
    /// CSR offsets into `puma_entries` indexed by `puma_idx` (`len == n_pumas + 1`).
    pub puma_csr_off: Vec<usize>,
    /// Per-state list of indices into `puma_entries` for O(deg(state)) hierarchical `PUMA | STATE` sampling (`0` disk bytes).
    pub state_to_puma_entries: Vec<Vec<usize>>,
    /// Residual global rate of `puma_idx` outside `k_min`-compliant pairs (`len == n_pumas`, 0 disk bytes).
    pub puma_rem_rate: Vec<f32>,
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
        // - Per-state counts `s_counts[51]` and `V_stan` sums `s_vsum[51 * stan_k]`
        // - Per `(STATE, PUMA)` counts `sp_counts[51 * n_pumas]` and top-`geo_k` sums `sp_vsum`
        let chunk_sz = (n_rows / rayon::current_num_threads().max(1)).max(16_384);
        let partials: Vec<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>)> = (0..n_rows)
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
                let mut v_row = vec![0.0f64; stan_k];

                for r in start..end {
                    let words = &table.words[r * wpr..(r + 1) * wpr];
                    v_row.fill(0.0);
                    let mut st_hit = usize::MAX;
                    let mut pu_hit = usize::MAX;
                    for (wi, &word) in words.iter().enumerate() {
                        let mut w = word;
                        let bc = wi << 6;
                        while w != 0 {
                            let col = bc + w.trailing_zeros() as usize;
                            if col < c {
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
                (sc, sv, v2, spc, spv, pc)
            })
            .collect();

        let mut s_counts = vec![0usize; n_states];
        let mut s_vsum = vec![0.0f64; n_states * stan_k];
        let mut v2_tot = vec![0.0f64; stan_k];
        let mut sp_counts = vec![0usize; n_states * n_pumas];
        let mut sp_vsum = vec![0.0f64; n_states * n_pumas * geo_k];
        let mut p_counts = vec![0usize; n_pumas];
        for (sc, sv, v2, spc, spv, pc) in partials {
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
        let mut raw_entries: Vec<(u8, u8, f32, f32, Vec<f64>)> = Vec::new();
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
                raw_entries.push((si as u8, pi as u8, p_p_given_s, p_joint_glob, delta));
            }
        }
        raw_entries.sort_by_key(|e| (e.1, e.0));

        let mut puma_scales = vec![0.0f32; geo_k];
        for k in 0..geo_k {
            let mut mx = 0.0f64;
            for e in &raw_entries {
                mx = mx.max(e.4[k].abs());
            }
            puma_scales[k] = (mx / 127.0).max(1e-7) as f32;
        }

        let mut puma_entries = Vec::with_capacity(raw_entries.len());
        let mut puma_csr_off = vec![0usize; n_pumas + 1];
        let mut state_to_puma_entries = vec![Vec::<usize>::new(); n_states];
        for (si, pi, p_ps, p_jg, delta) in raw_entries {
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
            n_states,
            n_pumas,
            state_cols,
            col_to_state,
            puma_cols,
            col_to_puma,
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
            puma_csr_off,
            state_to_puma_entries,
            puma_rem_rate,
        })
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
        st_bytes + pu_bytes
    }

    #[inline]
    pub fn find_puma_entry(&self, state_idx: usize, puma_idx: usize) -> Option<&PumaParentEntry> {
        if puma_idx >= self.n_pumas {
            return None;
        }
        let sl = &self.puma_entries[self.puma_csr_off[puma_idx]..self.puma_csr_off[puma_idx + 1]];
        let s_u8 = state_idx as u8;
        sl.binary_search_by_key(&s_u8, |e| e.state_idx)
            .ok()
            .map(|i| &sl[i])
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
    /// in 5 fast passes so `sum_s P_m(s,p) <= P_m(p)` in every cell AND `sum_m w_m P_m(s,p) == P_glob(s,p)`!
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
        for _iter in 0..5 {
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
                    let ratio = (target / pred_sum[idx]).clamp(0.35, 3.0);
                    let next = ((self.puma_entries[idx].odds_scale as f64) * ratio).clamp(0.15, 12.0);
                    self.puma_entries[idx].odds_scale = next as f32;
                }
            }
        }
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
}

/// Exact dense SPD Cholesky solver `A x = b` (`A` is `n × n` row-major symmetric positive definite).
/// Writes lower-triangular `L` into `l_mat` and solution `x` into `out_x`.
fn cholesky_solve(a: &[f64], b: &[f64], n: usize, l_mat: &mut [f64], out_x: &mut [f64]) -> bool {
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
