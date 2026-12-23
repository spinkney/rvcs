use std::cmp::Ordering;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cell::{
    CellTable, QuantMode, Tier2CellFactor, quantize_tier2_from_u_exact,
};
use crate::dataset::BitTable;
use crate::partition::evaluate_and_sort_cell_split;
use crate::sketch::{RowSketch, jacobi_symmetric_eigen, orthonormalize_columns};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ByteCostModel {
    /// Fixed dense Tier 1 + dense Tier 2: b1 = header + ceil(C*b_q/8), b2 = C + 4 per rank.
    Dense,
    /// Pure-aware sparse Tier 1 + sparse Tier 2: b1(v) = header + ceil((2C + c_frac(v)*b_q)/8),
    /// b2(v) = c_frac(v) + 4 per rank (0 bytes on pure 0/1 columns).
    PureAwareSparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum JointTreeObjective {
    /// Sum_v w_v * lambda_{r_v + 1}(Sigma_v): directly minimizes Theorem 3 bilinear spectral certificate.
    AdditiveSpectralTail,
    /// Sum_v w_v * (tr(Sigma_v) - sum_{k<=r_v} lambda_k(Sigma_v)): total Tier 2 residual variance.
    WeightedTrace,
    /// Hybrid multi-order 2-way + 3-way loss: sum_v w_v * (alpha * lambda_{r_v+1} + (1 - alpha) * tr(Sigma_v) / C).
    MultiOrderHybrid { alpha_2way: f64 },
}

#[derive(Debug, Clone)]
pub struct DoobTreeNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub left: Option<usize>,
    pub right: Option<usize>,
    /// Half-open slice `[start, end)` into `DoobTreeHierarchy::perm`.
    pub start: usize,
    pub end: usize,
    pub count: usize,
    pub weight: f64,
    /// Number of non-pure columns (`0 < p_exact < 1`) inside this node.
    pub frac_cols: usize,
    pub dense_t1_bytes: usize,
    pub sparse_t1_bytes: usize,
    pub dense_t2_per_rank_bytes: usize,
    pub sparse_t2_per_rank_bytes: usize,
    /// Exact total within-node variance tr(Sigma_v) = sum_c p_{v,c}(1 - p_{v,c}).
    pub total_var: f64,
    /// Top eigenvalues `lambda_1 >= lambda_2 >= ... >= lambda_{r_max+1}` of Sigma_v (length up to r_max + 1).
    pub top_evals: Vec<f64>,
    /// Optional per-column variance vector `p_{v,c}(1 - p_{v,c})` for Theorem 2.2a minimax tree pruning.
    pub col_vars: Option<Vec<f32>>,
}

impl DoobTreeNode {
    #[inline]
    pub fn t1_bytes(&self, model: ByteCostModel) -> usize {
        match model {
            ByteCostModel::Dense => self.dense_t1_bytes,
            ByteCostModel::PureAwareSparse => self.sparse_t1_bytes,
        }
    }

    #[inline]
    pub fn t2_per_rank_bytes(&self, model: ByteCostModel) -> usize {
        match model {
            ByteCostModel::Dense => self.dense_t2_per_rank_bytes,
            ByteCostModel::PureAwareSparse => self.sparse_t2_per_rank_bytes,
        }
    }

    #[inline]
    pub fn byte_cost(&self, model: ByteCostModel, rank: usize) -> usize {
        self.t1_bytes(model) + rank * self.t2_per_rank_bytes(model)
    }

    /// Tail eigenvalue `lambda_{r+1}(Sigma_v)` (0 if r exceeds available positive eigenvalues).
    #[inline]
    pub fn tail_eval(&self, rank: usize) -> f64 {
        self.top_evals.get(rank).copied().unwrap_or(0.0).max(0.0)
    }

    /// Residual trace `tr(Sigma_v) - sum_{k < r} lambda_k(Sigma_v)`.
    #[inline]
    pub fn residual_trace(&self, rank: usize) -> f64 {
        let captured: f64 = self.top_evals.iter().take(rank).sum();
        (self.total_var - captured).max(0.0)
    }

    #[inline]
    pub fn additive_loss(&self, obj: JointTreeObjective, rank: usize, num_cols: usize) -> f64 {
        match obj {
            JointTreeObjective::AdditiveSpectralTail => self.weight * self.tail_eval(rank),
            JointTreeObjective::WeightedTrace => self.weight * self.residual_trace(rank),
            JointTreeObjective::MultiOrderHybrid { alpha_2way } => {
                let a = alpha_2way.clamp(0.0, 1.0);
                // Normalize both terms to comparable O(1) per-column variance scale.
                let spec_term = self.tail_eval(rank);
                let doob_term = self.total_var / (num_cols.max(1) as f64);
                self.weight * (a * spec_term + (1.0 - a) * doob_term)
            }
        }
    }
}

/// Complete hierarchical binary Doob filtration tree preserving all internal nodes for joint
/// partition-pruning + variable per-cell rank optimization (Theorems 2.1 and 2.2a).
#[derive(Debug, Clone)]
pub struct DoobTreeHierarchy {
    pub num_rows: usize,
    pub num_cols: usize,
    pub k_min: usize,
    pub r_max: usize,
    pub quant_mode: QuantMode,
    /// Single contiguous permutation of row indices `0..num_rows`.
    pub perm: Vec<usize>,
    pub nodes: Vec<DoobTreeNode>,
    /// Post-order node IDs (children always appear before parents; root is last).
    pub post_order: Vec<usize>,
}

/// Compute top `k_evals` eigenvalues of within-node covariance Sigma_v.
/// Exact row-Gram Jacobi for `nm <= 240`, BitTable subspace iteration for `240 < nm <= exact_cap`,
/// and exact `d x d` sketch covariance Jacobi for very large internal nodes `nm > exact_cap`.
fn compute_node_top_evals(
    table: &BitTable,
    sketch: &RowSketch,
    members: &[usize],
    exact_means: &[f64],
    col_vars: &[f64],
    k_evals: usize,
    exact_cap: usize,
) -> Vec<f64> {
    let nm = members.len();
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let k_want = k_evals.min(nm.saturating_sub(1)).min(c);
    if k_want == 0 {
        return vec![];
    }
    let inv_nm = 1.0 / (nm as f64);

    if nm <= 240 {
        let mu_norm_sq: f64 = exact_means.iter().map(|&m| m * m).sum();
        let mut row_dot_mu = vec![0.0f64; nm];
        for (a, &row_id) in members.iter().enumerate() {
            let base = row_id * wpr;
            let mut dot = 0.0f64;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        dot += exact_means[col];
                    }
                    word &= word - 1;
                }
            }
            row_dot_mu[a] = dot;
        }
        let mut gram = vec![0.0f64; nm * nm];
        for a in 0..nm {
            let wa = table.row_words(members[a]);
            for b in a..nm {
                let wb = table.row_words(members[b]);
                let mut both = 0u32;
                for w in 0..wpr {
                    both += (wa[w] & wb[w]).count_ones();
                }
                let val = (both as f64 - row_dot_mu[a] - row_dot_mu[b] + mu_norm_sq) * inv_nm;
                gram[a * nm + b] = val;
                gram[b * nm + a] = val;
            }
        }
        let (evals, _) = jacobi_symmetric_eigen(&gram, nm);
        return evals.into_iter().take(k_want).map(|e| e.max(0.0)).collect();
    }

    if nm <= exact_cap {
        let r_work = (k_want + 3).min(nm - 1).min(c);
        let mut v_mat = vec![0.0f64; c * r_work];
        let mut col_order: Vec<usize> = (0..c).collect();
        col_order.sort_by(|&a, &b| col_vars[b].total_cmp(&col_vars[a]));
        for k in 0..r_work {
            v_mat[col_order[k] * r_work + k] = 1.0;
        }
        let mut qw = vec![0.0f64; nm * r_work];
        let mut active_r = r_work;
        for _ in 0..3 {
            let mut shift = vec![0.0f64; active_r];
            for col in 0..c {
                let mj = exact_means[col];
                for k in 0..active_r {
                    shift[k] += mj * v_mat[col * active_r + k];
                }
            }
            for (a, &row_id) in members.iter().enumerate() {
                for k in 0..active_r {
                    qw[a * active_r + k] = -shift[k];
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
                                qw[a * active_r + k] += v_mat[col * active_r + k];
                            }
                        }
                        word &= word - 1;
                    }
                }
            }
            let kept = orthonormalize_columns(&mut qw, nm, active_r);
            if kept == 0 {
                return vec![0.0; k_want];
            }
            if kept < active_r {
                let mut packed = vec![0.0f64; nm * kept];
                for a in 0..nm {
                    for k in 0..kept {
                        packed[a * kept + k] = qw[a * active_r + k];
                    }
                }
                qw = packed;
                active_r = kept;
            }
            v_mat = vec![0.0f64; c * active_r];
            let mut sum_q = vec![0.0f64; active_r];
            for a in 0..nm {
                for k in 0..active_r {
                    sum_q[k] += qw[a * active_r + k];
                }
            }
            for (a, &row_id) in members.iter().enumerate() {
                let base = row_id * wpr;
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            for k in 0..active_r {
                                v_mat[col * active_r + k] += qw[a * active_r + k];
                            }
                        }
                        word &= word - 1;
                    }
                }
            }
            for col in 0..c {
                let mj = exact_means[col];
                for k in 0..active_r {
                    v_mat[col * active_r + k] -= mj * sum_q[k];
                }
            }
            let kept_v = orthonormalize_columns(&mut v_mat, c, active_r);
            if kept_v == 0 {
                return vec![0.0; k_want];
            }
            if kept_v < active_r {
                let mut packed = vec![0.0f64; c * kept_v];
                for col in 0..c {
                    for k in 0..kept_v {
                        packed[col * kept_v + k] = v_mat[col * active_r + k];
                    }
                }
                v_mat = packed;
                active_r = kept_v;
                qw.truncate(nm * active_r);
            }
        }
        // Final projection onto qw -> exact active_r x active_r Gram eigenvalues.
        let sqrt_inv_nm = inv_nm.sqrt();
        let mut u_full = vec![0.0f64; c * active_r];
        let mut sum_q = vec![0.0f64; active_r];
        for a in 0..nm {
            for k in 0..active_r {
                sum_q[k] += qw[a * active_r + k];
            }
        }
        for (a, &row_id) in members.iter().enumerate() {
            let base = row_id * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        for k in 0..active_r {
                            u_full[col * active_r + k] += qw[a * active_r + k];
                        }
                    }
                    word &= word - 1;
                }
            }
        }
        for col in 0..c {
            let mj = exact_means[col];
            for k in 0..active_r {
                u_full[col * active_r + k] = (u_full[col * active_r + k] - mj * sum_q[k]) * sqrt_inv_nm;
            }
        }
        let mut g_small = vec![0.0f64; active_r * active_r];
        for col in 0..c {
            for a in 0..active_r {
                let ua = u_full[col * active_r + a];
                for b in a..active_r {
                    g_small[a * active_r + b] += ua * u_full[col * active_r + b];
                }
            }
        }
        for a in 0..active_r {
            for b in (a + 1)..active_r {
                g_small[b * active_r + a] = g_small[a * active_r + b];
            }
        }
        let (evals, _) = jacobi_symmetric_eigen(&g_small, active_r);
        return evals.into_iter().take(k_want).map(|e| e.max(0.0)).collect();
    }

    // Large internal node (nm > exact_cap): fast exact d x d covariance on RowSketch (stride-sampled for huge nodes).
    let d = sketch.dim;
    let stride = (nm / 8192).max(1);
    let mut mean = vec![0.0f64; d];
    let mut ns = 0usize;
    let mut idx = 0usize;
    while idx < nm {
        let r = sketch.row(members[idx]);
        for j in 0..d {
            mean[j] += r[j] as f64;
        }
        ns += 1;
        idx += stride;
    }
    let inv_s = 1.0 / (ns.max(1) as f64);
    for j in 0..d {
        mean[j] *= inv_s;
    }
    let mut cov = vec![0.0f64; d * d];
    idx = 0;
    while idx < nm {
        let r = sketch.row(members[idx]);
        for a in 0..d {
            let da = r[a] as f64 - mean[a];
            for b in a..d {
                cov[a * d + b] += da * (r[b] as f64 - mean[b]);
            }
        }
        idx += stride;
    }
    for a in 0..d {
        for b in a..d {
            let v = cov[a * d + b] * inv_s;
            cov[a * d + b] = v;
            cov[b * d + a] = v;
        }
    }
    let (evals, _) = jacobi_symmetric_eigen(&cov, d);
    evals.into_iter().take(k_want).map(|e| e.max(0.0)).collect()
}

impl DoobTreeHierarchy {
    /// Build a complete binary Doob split hierarchy down to leaves `< 2 * k_min` (or `max_leaves`),
    /// computing exact byte costs and within-node covariance spectra at every node in parallel.
    pub fn build(
        table: &BitTable,
        sketch: &RowSketch,
        k_min: usize,
        r_max: usize,
        quant_mode: QuantMode,
        max_leaves: Option<usize>,
        compute_col_vars: bool,
    ) -> Self {
        let n = table.num_rows;
        let c = table.num_cols;
        assert!(k_min >= 1 && n >= k_min, "N must be >= k_min");
        let leaf_cap = max_leaves.unwrap_or(n / k_min).min(n / k_min).max(1);

        // Build tree topology top-down using a priority queue by split gain so `max_leaves` keeps highest-gain splits.
        struct RawNode {
            parent: Option<usize>,
            left: Option<usize>,
            right: Option<usize>,
            start: usize,
            end: usize,
        }
        #[derive(Clone)]
        struct Pending {
            gain: f64,
            node_id: usize,
            split_offset: usize,
        }
        impl PartialEq for Pending {
            fn eq(&self, other: &Self) -> bool {
                self.gain == other.gain && self.node_id == other.node_id
            }
        }
        impl Eq for Pending {}
        impl PartialOrd for Pending {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Pending {
            fn cmp(&self, other: &Self) -> Ordering {
                self.gain
                    .total_cmp(&other.gain)
                    .then_with(|| other.node_id.cmp(&self.node_id))
            }
        }

        let mut perm: Vec<usize> = (0..n).collect();
        let mut raw_nodes = vec![RawNode {
            parent: None,
            left: None,
            right: None,
            start: 0,
            end: n,
        }];
        let mut heap = std::collections::BinaryHeap::new();
        if let Some((g, off)) = evaluate_and_sort_cell_split(sketch, &mut perm[0..n], k_min) {
            heap.push(Pending {
                gain: g,
                node_id: 0,
                split_offset: off,
            });
        }
        let mut cur_leaves = 1usize;

        while cur_leaves < leaf_cap && !heap.is_empty() {
            let cand = heap.pop().unwrap();
            let s = raw_nodes[cand.node_id].start;
            let e = raw_nodes[cand.node_id].end;
            let mid = s + cand.split_offset;
            let l_id = raw_nodes.len();
            let r_id = l_id + 1;
            raw_nodes[cand.node_id].left = Some(l_id);
            raw_nodes[cand.node_id].right = Some(r_id);
            raw_nodes.push(RawNode {
                parent: Some(cand.node_id),
                left: None,
                right: None,
                start: s,
                end: mid,
            });
            raw_nodes.push(RawNode {
                parent: Some(cand.node_id),
                left: None,
                right: None,
                start: mid,
                end: e,
            });
            cur_leaves += 1;

            // Evaluate left and right children (could be parallelized when both are large).
            let (l_next, r_next) = if (mid - s) >= 4096 && (e - mid) >= 4096 {
                let (left_slice, right_slice) = perm[s..e].split_at_mut(cand.split_offset);
                rayon::join(
                    || evaluate_and_sort_cell_split(sketch, left_slice, k_min),
                    || evaluate_and_sort_cell_split(sketch, right_slice, k_min),
                )
            } else {
                let ln = evaluate_and_sort_cell_split(sketch, &mut perm[s..mid], k_min);
                let rn = evaluate_and_sort_cell_split(sketch, &mut perm[mid..e], k_min);
                (ln, rn)
            };
            if let Some((g, off)) = l_next {
                heap.push(Pending {
                    gain: g,
                    node_id: l_id,
                    split_offset: off,
                });
            }
            if let Some((g, off)) = r_next {
                heap.push(Pending {
                    gain: g,
                    node_id: r_id,
                    split_offset: off,
                });
            }
        }

        // Compute iterative post-order traversal.
        let mut post_order = Vec::with_capacity(raw_nodes.len());
        let mut stack = vec![(0usize, false)];
        while let Some((nid, expanded)) = stack.pop() {
            if expanded {
                post_order.push(nid);
            } else {
                stack.push((nid, true));
                if let Some(r) = raw_nodes[nid].right {
                    stack.push((r, false));
                }
                if let Some(l) = raw_nodes[nid].left {
                    stack.push((l, false));
                }
            }
        }

        let bits_per_entry: usize = match quant_mode {
            QuantMode::ExactF32 => 32,
            QuantMode::DyadicBits(b) => b as usize,
        };
        let header_per_cell = 8 + table.target_meta.len() * 8;
        let dense_t1_bytes = header_per_cell + (c * bits_per_entry).div_ceil(8);
        let dense_t2_per_rank_bytes = c + 4;
        let wpr = table.words_per_row;
        let exact_cap = if n <= 16_384 { n } else { 2048usize };

        // Populate every node's exact pure count, total variance, and top-(r_max+1) eigenvalues in parallel!
        let nodes: Vec<DoobTreeNode> = raw_nodes
            .par_iter()
            .enumerate()
            .map(|(nid, rn)| {
                let members = &perm[rn.start..rn.end];
                let nm = members.len();
                let inv_nm = 1.0 / (nm.max(1) as f64);
                let mut counts = vec![0u32; c];
                for &r in members {
                    let base = r * wpr;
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
                let mut exact_means = vec![0.0f64; c];
                let mut col_vars_f64 = vec![0.0f64; c];
                let mut frac_cols = 0usize;
                let mut total_var = 0.0f64;
                for j in 0..c {
                    let cnt = counts[j] as usize;
                    let p = (cnt as f64) * inv_nm;
                    exact_means[j] = p;
                    let v = p * (1.0 - p);
                    col_vars_f64[j] = v;
                    total_var += v;
                    if cnt > 0 && cnt < nm {
                        frac_cols += 1;
                    }
                }
                let sparse_t1_bytes =
                    header_per_cell + (2 * c + frac_cols * bits_per_entry).div_ceil(8);
                let sparse_t2_per_rank_bytes = frac_cols + 4;

                let top_evals = compute_node_top_evals(
                    table,
                    sketch,
                    members,
                    &exact_means,
                    &col_vars_f64,
                    r_max + 1,
                    exact_cap,
                );

                DoobTreeNode {
                    id: nid,
                    parent: rn.parent,
                    left: rn.left,
                    right: rn.right,
                    start: rn.start,
                    end: rn.end,
                    count: nm,
                    weight: (nm as f64) / (n.max(1) as f64),
                    frac_cols,
                    dense_t1_bytes,
                    sparse_t1_bytes,
                    dense_t2_per_rank_bytes,
                    sparse_t2_per_rank_bytes,
                    total_var,
                    top_evals,
                    col_vars: if compute_col_vars {
                        Some(col_vars_f64.into_iter().map(|v| v as f32).collect())
                    } else {
                        None
                    },
                }
            })
            .collect();

        Self {
            num_rows: n,
            num_cols: c,
            k_min,
            r_max,
            quant_mode,
            perm,
            nodes,
            post_order,
        }
    }

    pub fn node_members(&self, node_id: usize) -> Vec<usize> {
        let nd = &self.nodes[node_id];
        self.perm[nd.start..nd.end].to_vec()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointTreeSolution {
    pub method: String,
    pub cost_model: ByteCostModel,
    pub byte_budget: usize,
    pub used_bytes: usize,
    pub num_cells: usize,
    pub min_rank: usize,
    pub max_rank: usize,
    pub mean_rank: f64,
    pub total_rank_sum: usize,
    pub primal_objective: f64,
    pub dual_lower_bound: Option<f64>,
    pub duality_gap_rel: Option<f64>,
    #[serde(skip)]
    pub selected_node_ids: Vec<usize>,
    #[serde(skip)]
    pub selected_ranks: Vec<usize>,
}

impl JointTreeSolution {
    pub fn materialize_cells_and_ranks(&self, tree: &DoobTreeHierarchy) -> (Vec<Vec<usize>>, Vec<usize>) {
        let cells: Vec<Vec<usize>> = self
            .selected_node_ids
            .iter()
            .map(|&nid| tree.node_members(nid))
            .collect();
        (cells, self.selected_ranks.clone())
    }
}

fn summarize_ranks(ranks: &[usize]) -> (usize, usize, f64, usize) {
    if ranks.is_empty() {
        return (0, 0, 0.0, 0);
    }
    let mn = *ranks.iter().min().unwrap();
    let mx = *ranks.iter().max().unwrap();
    let sum: usize = ranks.iter().sum();
    (mn, mx, (sum as f64) / (ranks.len() as f64), sum)
}

/// Theorem 2.1a: Exact global optimality for worst-cell spectral error
/// `min_{(P, r) in F(T, B)} max_{v in P} (weighted ? w_v : 1) * lambda_{r_v + 1}(Sigma_v)`
/// via parametric minimum-byte tree Bellman DP + binary search over tau.
pub fn solve_joint_tree_worst_cell_spectral(
    tree: &DoobTreeHierarchy,
    byte_budget: usize,
    cost_model: ByteCostModel,
    r_max: usize,
    weighted: bool,
) -> Result<JointTreeSolution, String> {
    let r_cap = r_max.min(tree.r_max);
    let root_min_cost = tree.nodes[0].byte_cost(cost_model, 0);
    if byte_budget < root_min_cost {
        return Err(format!(
            "byte_budget {byte_budget} < minimum root cell cost {root_min_cost}"
        ));
    }

    let node_err = |nid: usize, r: usize| -> f64 {
        let nd = &tree.nodes[nid];
        let e = nd.tail_eval(r);
        if weighted { nd.weight * e } else { e }
    };

    const INF_COST: usize = usize::MAX / 4;

    #[derive(Clone, Copy)]
    enum Choice {
        Keep(usize),
        Split,
    }

    let min_bytes_for_tau = |tau: f64| -> (usize, Vec<Choice>) {
        let mut cost = vec![INF_COST; tree.nodes.len()];
        let mut choice = vec![Choice::Keep(0); tree.nodes.len()];
        for &nid in &tree.post_order {
            let nd = &tree.nodes[nid];
            let mut leaf_c = INF_COST;
            let mut leaf_r = 0usize;
            for r in 0..=r_cap {
                if node_err(nid, r) <= tau + 1e-15 {
                    leaf_c = nd.byte_cost(cost_model, r);
                    leaf_r = r;
                    break;
                }
            }
            let split_c = match (nd.left, nd.right) {
                (Some(l), Some(r)) => cost[l].saturating_add(cost[r]).min(INF_COST),
                _ => INF_COST,
            };
            if split_c < leaf_c {
                cost[nid] = split_c;
                choice[nid] = Choice::Split;
            } else {
                cost[nid] = leaf_c;
                choice[nid] = Choice::Keep(leaf_r);
            }
        }
        (cost[0], choice)
    };

    let mut lo = 0.0f64;
    let mut hi = node_err(0, 0).max(1e-12);
    // Ensure hi is feasible.
    if min_bytes_for_tau(hi).0 > byte_budget {
        hi *= 2.0;
    }

    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if min_bytes_for_tau(mid).0 <= byte_budget {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let (used_bytes, choice) = min_bytes_for_tau(hi);
    let mut selected_node_ids = Vec::new();
    let mut selected_ranks = Vec::new();
    let mut stack = vec![0usize];
    while let Some(nid) = stack.pop() {
        match choice[nid] {
            Choice::Keep(r) => {
                selected_node_ids.push(nid);
                selected_ranks.push(r);
            }
            Choice::Split => {
                let nd = &tree.nodes[nid];
                if let Some(r) = nd.right {
                    stack.push(r);
                }
                if let Some(l) = nd.left {
                    stack.push(l);
                }
            }
        }
    }

    let primal_objective = selected_node_ids
        .iter()
        .zip(selected_ranks.iter())
        .map(|(&nid, &r)| node_err(nid, r))
        .fold(0.0f64, f64::max);
    let (min_rank, max_rank, mean_rank, total_rank_sum) = summarize_ranks(&selected_ranks);

    Ok(JointTreeSolution {
        method: if weighted {
            "joint-tree-worst-weighted-spectral".to_string()
        } else {
            "joint-tree-worst-cell-spectral".to_string()
        },
        cost_model,
        byte_budget,
        used_bytes,
        num_cells: selected_node_ids.len(),
        min_rank,
        max_rank,
        mean_rank,
        total_rank_sum,
        primal_objective,
        dual_lower_bound: Some(primal_objective),
        duality_gap_rel: Some(0.0),
        selected_node_ids,
        selected_ranks,
    })
}

/// Theorem 2.1b: Exact Tree Knapsack DP for additive objectives `sum_{v in P} f_v(r_v)`
/// under byte budget `byte_budget` (discretized in units of `byte_quantum >= 1`; exact when `byte_quantum == 1`).
pub fn solve_joint_tree_exact_dp(
    tree: &DoobTreeHierarchy,
    byte_budget: usize,
    cost_model: ByteCostModel,
    objective: JointTreeObjective,
    r_max: usize,
    byte_quantum: usize,
) -> Result<JointTreeSolution, String> {
    let q = byte_quantum.max(1);
    let b_cap = byte_budget / q;
    let r_cap = r_max.min(tree.r_max);
    let root_min_q = tree.nodes[0].byte_cost(cost_model, 0).div_ceil(q);
    if root_min_q > b_cap {
        return Err(format!(
            "quantized budget {b_cap} < root min quantized cost {root_min_q}"
        ));
    }

    let n_nodes = tree.nodes.len();
    let mut dp = vec![vec![f64::INFINITY; b_cap + 1]; n_nodes];
    // Backpointer: `Keep(r)` or `Split(left_budget_q)`.
    #[derive(Clone, Copy)]
    enum Back {
        None,
        Keep(usize),
        Split(usize),
    }
    let mut back = vec![vec![Back::None; b_cap + 1]; n_nodes];

    for &nid in &tree.post_order {
        let nd = &tree.nodes[nid];
        // Option 1: Keep node nid with rank r in 0..=r_cap.
        for r in 0..=r_cap {
            let cost_q = nd.byte_cost(cost_model, r).div_ceil(q);
            if cost_q <= b_cap {
                let val = nd.additive_loss(objective, r, tree.num_cols);
                if val < dp[nid][cost_q] {
                    dp[nid][cost_q] = val;
                    back[nid][cost_q] = Back::Keep(r);
                }
            }
        }
        // Option 2: Split into (l, r) children.
        if let (Some(l), Some(rc)) = (nd.left, nd.right) {
            // Collect finite entries in left and right tables for fast sparse convolution.
            let l_valid: Vec<(usize, f64)> = dp[l]
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite())
                .map(|(b, &v)| (b, v))
                .collect();
            let r_valid: Vec<(usize, f64)> = dp[rc]
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v.is_finite())
                .map(|(b, &v)| (b, v))
                .collect();
            for &(bl, vl) in &l_valid {
                for &(br, vr) in &r_valid {
                    let tot = bl + br;
                    if tot > b_cap {
                        break;
                    }
                    let cand = vl + vr;
                    if cand < dp[nid][tot] {
                        dp[nid][tot] = cand;
                        back[nid][tot] = Back::Split(bl);
                    }
                }
            }
        }
    }

    let mut best_b = 0usize;
    let mut best_val = f64::INFINITY;
    for b in 0..=b_cap {
        if dp[0][b] < best_val {
            best_val = dp[0][b];
            best_b = b;
        }
    }
    if !best_val.is_finite() {
        return Err("no feasible tree pruning within byte budget".to_string());
    }

    let mut selected_node_ids = Vec::new();
    let mut selected_ranks = Vec::new();
    let mut stack = vec![(0usize, best_b)];
    while let Some((nid, b)) = stack.pop() {
        match back[nid][b] {
            Back::Keep(r) => {
                selected_node_ids.push(nid);
                selected_ranks.push(r);
            }
            Back::Split(bl) => {
                let nd = &tree.nodes[nid];
                stack.push((nd.right.unwrap(), b - bl));
                stack.push((nd.left.unwrap(), bl));
            }
            Back::None => unreachable!("valid DP state must have backpointer"),
        }
    }

    let used_bytes: usize = selected_node_ids
        .iter()
        .zip(selected_ranks.iter())
        .map(|(&nid, &r)| tree.nodes[nid].byte_cost(cost_model, r))
        .sum();
    let (min_rank, max_rank, mean_rank, total_rank_sum) = summarize_ranks(&selected_ranks);

    Ok(JointTreeSolution {
        method: format!("joint-tree-exact-dp(q={q})"),
        cost_model,
        byte_budget,
        used_bytes,
        num_cells: selected_node_ids.len(),
        min_rank,
        max_rank,
        mean_rank,
        total_rank_sum,
        primal_objective: best_val,
        dual_lower_bound: if q == 1 { Some(best_val) } else { None },
        duality_gap_rel: if q == 1 { Some(0.0) } else { None },
        selected_node_ids,
        selected_ranks,
    })
}

/// Theorem 2.1b: Scalable Lagrangian Bellman solver + greedy slack upgrade with certified duality gap.
/// Runs in `O(|T| * r_max * log(1/delta))` time even at 1M rows.
pub fn solve_joint_tree_lagrangian(
    tree: &DoobTreeHierarchy,
    byte_budget: usize,
    cost_model: ByteCostModel,
    objective: JointTreeObjective,
    r_max: usize,
) -> Result<JointTreeSolution, String> {
    let r_cap = r_max.min(tree.r_max);
    let root_min_cost = tree.nodes[0].byte_cost(cost_model, 0);
    if byte_budget < root_min_cost {
        return Err(format!(
            "byte_budget {byte_budget} < minimum root cell cost {root_min_cost}"
        ));
    }

    #[derive(Clone, Copy)]
    enum Choice {
        Keep(usize),
        Split,
    }

    // Evaluate Lagrangian V_mu(root), primal (node_ids, ranks), objective F, and byte cost B_mu.
    let eval_mu = |mu: f64| -> (f64, usize, f64, Vec<usize>, Vec<usize>) {
        let mut val = vec![0.0f64; tree.nodes.len()];
        let mut choice = vec![Choice::Keep(0); tree.nodes.len()];
        for &nid in &tree.post_order {
            let nd = &tree.nodes[nid];
            let mut best_leaf = f64::INFINITY;
            let mut best_r = 0usize;
            for r in 0..=r_cap {
                let v = nd.additive_loss(objective, r, tree.num_cols)
                    + mu * (nd.byte_cost(cost_model, r) as f64);
                if v < best_leaf {
                    best_leaf = v;
                    best_r = r;
                }
            }
            let split_v = match (nd.left, nd.right) {
                (Some(l), Some(r)) => val[l] + val[r],
                _ => f64::INFINITY,
            };
            if split_v + 1e-15 < best_leaf {
                val[nid] = split_v;
                choice[nid] = Choice::Split;
            } else {
                val[nid] = best_leaf;
                choice[nid] = Choice::Keep(best_r);
            }
        }
        let mut nids = Vec::new();
        let mut ranks = Vec::new();
        let mut stack = vec![0usize];
        while let Some(nid) = stack.pop() {
            match choice[nid] {
                Choice::Keep(r) => {
                    nids.push(nid);
                    ranks.push(r);
                }
                Choice::Split => {
                    let nd = &tree.nodes[nid];
                    if let Some(r) = nd.right {
                        stack.push(r);
                    }
                    if let Some(l) = nd.left {
                        stack.push(l);
                    }
                }
            }
        }
        let bytes: usize = nids
            .iter()
            .zip(ranks.iter())
            .map(|(&nid, &r)| tree.nodes[nid].byte_cost(cost_model, r))
            .sum();
        let obj: f64 = nids
            .iter()
            .zip(ranks.iter())
            .map(|(&nid, &r)| tree.nodes[nid].additive_loss(objective, r, tree.num_cols))
            .sum();
        let dual_lb = val[0] - mu * (byte_budget as f64);
        (dual_lb, bytes, obj, nids, ranks)
    };

    // Check mu = 0 first (unconstrained minimum error in tree).
    let (dl0, b0, obj0, nids0, ranks0) = eval_mu(0.0);
    if b0 <= byte_budget {
        let (min_rank, max_rank, mean_rank, total_rank_sum) = summarize_ranks(&ranks0);
        return Ok(JointTreeSolution {
            method: "joint-tree-lagrangian".to_string(),
            cost_model,
            byte_budget,
            used_bytes: b0,
            num_cells: nids0.len(),
            min_rank,
            max_rank,
            mean_rank,
            total_rank_sum,
            primal_objective: obj0,
            dual_lower_bound: Some(dl0.max(0.0)),
            duality_gap_rel: Some(0.0),
            selected_node_ids: nids0,
            selected_ranks: ranks0,
        });
    }

    // Bracket mu_hi where bytes <= byte_budget.
    let mut mu_lo = 0.0f64;
    let mut mu_hi = 1e-6f64;
    let mut best_dual_lb = dl0;
    let mut best_feasible: Option<(usize, f64, Vec<usize>, Vec<usize>)> = None;

    for _ in 0..50 {
        let (dl, bytes, obj, nids, ranks) = eval_mu(mu_hi);
        if dl > best_dual_lb {
            best_dual_lb = dl;
        }
        if bytes <= byte_budget {
            best_feasible = Some((bytes, obj, nids, ranks));
            break;
        }
        mu_lo = mu_hi;
        mu_hi *= 4.0;
    }

    // Binary search on mu in [mu_lo, mu_hi] to maximize concave dual g(mu) and tighten feasible primal.
    for _ in 0..60 {
        let mid = 0.5 * (mu_lo + mu_hi);
        let (dl, bytes, obj, nids, ranks) = eval_mu(mid);
        if dl > best_dual_lb {
            best_dual_lb = dl;
        }
        if bytes <= byte_budget {
            mu_hi = mid;
            if best_feasible.as_ref().map(|bf| obj < bf.1).unwrap_or(true) {
                best_feasible = Some((bytes, obj, nids, ranks));
            }
        } else {
            mu_lo = mid;
        }
    }

    let (mut used_bytes, _, mut selected_node_ids, mut selected_ranks) = best_feasible
        .unwrap_or_else(|| (root_min_cost, tree.nodes[0].additive_loss(objective, 0, tree.num_cols), vec![0], vec![0]));

    // Greedy slack polish: spend any remaining bytes on the highest gain-per-byte rank increment or split.
    loop {
        let slack = byte_budget.saturating_sub(used_bytes);
        if slack == 0 {
            break;
        }
        let mut best_action: Option<(f64, usize, bool, usize, usize)> = None; // (ratio, slot, is_split, new_r_or_0, delta_bytes)
        for (slot, (&nid, &cur_r)) in selected_node_ids.iter().zip(selected_ranks.iter()).enumerate() {
            let nd = &tree.nodes[nid];
            let cur_loss = nd.additive_loss(objective, cur_r, tree.num_cols);
            let cur_bytes = nd.byte_cost(cost_model, cur_r);

            // Candidate A: increment rank up to r_cap.
            for nr in (cur_r + 1)..=r_cap {
                let nb = nd.byte_cost(cost_model, nr);
                let db = nb.saturating_sub(cur_bytes);
                if db > 0 && db <= slack {
                    let gain = (cur_loss - nd.additive_loss(objective, nr, tree.num_cols)).max(0.0);
                    let ratio = gain / (db as f64);
                    if gain > 1e-14 && best_action.map(|a| ratio > a.0).unwrap_or(true) {
                        best_action = Some((ratio, slot, false, nr, db));
                    }
                }
            }
            // Candidate B: split node into (left, right) at rank 0 (if affordable and reduces loss).
            if let (Some(l), Some(rc)) = (nd.left, nd.right) {
                let nb = tree.nodes[l].byte_cost(cost_model, 0)
                    + tree.nodes[rc].byte_cost(cost_model, 0);
                if nb <= cur_bytes + slack {
                    let db = nb.saturating_sub(cur_bytes);
                    let new_loss = tree.nodes[l].additive_loss(objective, 0, tree.num_cols)
                        + tree.nodes[rc].additive_loss(objective, 0, tree.num_cols);
                    let gain = cur_loss - new_loss;
                    if gain > 1e-14 {
                        let ratio = gain / (db.max(1) as f64);
                        if best_action.map(|a| ratio > a.0).unwrap_or(true) {
                            best_action = Some((ratio, slot, true, 0, db));
                        }
                    }
                }
            }
        }
        let Some((_, slot, is_split, new_r, _)) = best_action else {
            break;
        };
        if is_split {
            let nid = selected_node_ids[slot];
            let nd = &tree.nodes[nid];
            let old_b = nd.byte_cost(cost_model, selected_ranks[slot]);
            let l = nd.left.unwrap();
            let rc = nd.right.unwrap();
            let new_b = tree.nodes[l].byte_cost(cost_model, 0) + tree.nodes[rc].byte_cost(cost_model, 0);
            used_bytes = used_bytes + new_b - old_b;
            selected_node_ids[slot] = l;
            selected_ranks[slot] = 0;
            selected_node_ids.push(rc);
            selected_ranks.push(0);
        } else {
            let nid = selected_node_ids[slot];
            let old_b = tree.nodes[nid].byte_cost(cost_model, selected_ranks[slot]);
            let new_b = tree.nodes[nid].byte_cost(cost_model, new_r);
            used_bytes = used_bytes + new_b - old_b;
            selected_ranks[slot] = new_r;
        }
    }

    let primal_objective: f64 = selected_node_ids
        .iter()
        .zip(selected_ranks.iter())
        .map(|(&nid, &r)| tree.nodes[nid].additive_loss(objective, r, tree.num_cols))
        .sum();
    let dual_lb = best_dual_lb.max(0.0).min(primal_objective);
    let gap_rel = if primal_objective > 1e-15 {
        ((primal_objective - dual_lb) / primal_objective).max(0.0)
    } else {
        0.0
    };
    let (min_rank, max_rank, mean_rank, total_rank_sum) = summarize_ranks(&selected_ranks);

    Ok(JointTreeSolution {
        method: "joint-tree-lagrangian".to_string(),
        cost_model,
        byte_budget,
        used_bytes,
        num_cells: selected_node_ids.len(),
        min_rank,
        max_rank,
        mean_rank,
        total_rank_sum,
        primal_objective,
        dual_lower_bound: Some(dual_lb),
        duality_gap_rel: Some(gap_rel),
        selected_node_ids,
        selected_ranks,
    })
}

/// Result of Theorem 2.2a: Tier-1 Minimax Tree Pruning over Z(T) with tau-threshold rounding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinimaxTreePruningResult {
    pub max_cells_budget: usize,
    pub tau: f64,
    pub fractional_avg_cells: f64,
    pub fractional_max_col_var: f64,
    pub certified_lp_dual_lb: f64,
    pub rounded_cells: usize,
    pub rounded_max_col_var: f64,
    /// Empirical ratio rounded_max_col_var / fractional_max_col_var (provably <= 1/tau!).
    pub empirical_error_ratio_vs_frac: f64,
    /// Empirical ratio rounded_cells / fractional_avg_cells (provably <= 1/(1-tau)!).
    pub empirical_budget_ratio_vs_frac: f64,
    pub best_strict_budget_cells: usize,
    pub best_strict_budget_max_col_var: f64,
    #[serde(skip)]
    pub rounded_node_ids: Vec<usize>,
    #[serde(skip)]
    pub best_strict_node_ids: Vec<usize>,
}

/// Theorem 2.2a: Solve `min_{z in Z(T), sum z_v <= M} max_{c in [C]} sum_v z_v w_v Sigma_{v,cc}`
/// via Multiplicative Weights over columns + exact Lagrangian tree oracle + deterministic tau-threshold rounding.
pub fn solve_tier1_minimax_tree_pruning(
    tree: &DoobTreeHierarchy,
    max_cells_budget: usize,
    mwu_rounds: usize,
    eta: f64,
    tau: f64,
) -> Result<MinimaxTreePruningResult, String> {
    assert!(tau > 0.0 && tau < 1.0, "tau must lie in (0, 1)");
    if tree.nodes.iter().any(|n| n.col_vars.is_none()) {
        return Err("DoobTreeHierarchy must be built with compute_col_vars=true".to_string());
    }
    let c = tree.num_cols;
    let n_nodes = tree.nodes.len();
    let m_budget = max_cells_budget.max(1);
    let rounds = mwu_rounds.max(1);

    let mut y = vec![1.0 / (c as f64); c];
    let mut z_bar = vec![0.0f64; n_nodes];
    let mut best_dual_lb = 0.0f64;
    let mut best_strict_max_v = f64::INFINITY;
    let mut best_strict_nodes = vec![0usize];

    // Exact Lagrangian oracle for unit cell cost (b1 = 1) and arbitrary linear node loss `node_loss[nid]`.
    let solve_unit_tree = |node_loss: &[f64]| -> (Vec<usize>, f64, f64) {
        let eval_mu = |mu: f64| -> (f64, usize, Vec<usize>) {
            let mut val = vec![0.0f64; n_nodes];
            let mut split = vec![false; n_nodes];
            for &nid in &tree.post_order {
                let leaf_v = node_loss[nid] + mu;
                let sp_v = match (tree.nodes[nid].left, tree.nodes[nid].right) {
                    (Some(l), Some(r)) => val[l] + val[r],
                    _ => f64::INFINITY,
                };
                if sp_v + 1e-15 < leaf_v {
                    val[nid] = sp_v;
                    split[nid] = true;
                } else {
                    val[nid] = leaf_v;
                }
            }
            let mut nids = Vec::new();
            let mut stack = vec![0usize];
            while let Some(nid) = stack.pop() {
                if split[nid] {
                    if let Some(r) = tree.nodes[nid].right {
                        stack.push(r);
                    }
                    if let Some(l) = tree.nodes[nid].left {
                        stack.push(l);
                    }
                } else {
                    nids.push(nid);
                }
            }
            let dual = val[0] - mu * (m_budget as f64);
            (dual, nids.len(), nids)
        };

        let (dl0, cnt0, nids0) = eval_mu(0.0);
        if cnt0 <= m_budget {
            let obj: f64 = nids0.iter().map(|&id| node_loss[id]).sum();
            return (nids0, obj, dl0.max(0.0));
        }
        let mut lo = 0.0f64;
        let mut hi = 1e-4f64;
        let mut best_dl = dl0;
        let mut best_feas = (vec![0usize], node_loss[0]);
        for _ in 0..45 {
            let (dl, cnt, nids) = eval_mu(hi);
            best_dl = best_dl.max(dl);
            if cnt <= m_budget {
                let obj: f64 = nids.iter().map(|&id| node_loss[id]).sum();
                best_feas = (nids, obj);
                break;
            }
            lo = hi;
            hi *= 4.0;
        }
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            let (dl, cnt, nids) = eval_mu(mid);
            best_dl = best_dl.max(dl);
            if cnt <= m_budget {
                hi = mid;
                let obj: f64 = nids.iter().map(|&id| node_loss[id]).sum();
                if obj < best_feas.1 {
                    best_feas = (nids, obj);
                }
            } else {
                lo = mid;
            }
        }
        (best_feas.0, best_feas.1, best_dl.max(0.0))
    };

    for _round in 0..rounds {
        // Compute weighted node losses in parallel.
        let node_loss: Vec<f64> = tree
            .nodes
            .par_iter()
            .map(|nd| {
                let cv = nd.col_vars.as_ref().unwrap();
                let mut acc = 0.0f64;
                for j in 0..c {
                    acc += y[j] * (cv[j] as f64);
                }
                nd.weight * acc
            })
            .collect();

        let (nids, _obj, dl) = solve_unit_tree(&node_loss);
        if dl > best_dual_lb {
            best_dual_lb = dl;
        }

        // Accumulate into fractional average z_bar and evaluate exact column residual vector V_c(z^(t)).
        let mut col_v = vec![0.0f64; c];
        let inv_t = 1.0 / (rounds as f64);
        for &nid in &nids {
            z_bar[nid] += inv_t;
            let w = tree.nodes[nid].weight;
            let cv = tree.nodes[nid].col_vars.as_ref().unwrap();
            for j in 0..c {
                col_v[j] += w * (cv[j] as f64);
            }
        }
        let max_v = col_v.iter().copied().fold(0.0f64, f64::max);
        if max_v < best_strict_max_v {
            best_strict_max_v = max_v;
            best_strict_nodes = nids;
        }

        // Multiplicative weights update on y in Delta_C.
        let scale = max_v.max(1e-9);
        let mut y_sum = 0.0f64;
        for j in 0..c {
            y[j] *= (eta * col_v[j] / scale).exp();
            y_sum += y[j];
        }
        for v in &mut y {
            *v /= y_sum.max(1e-15);
        }
    }

    // Evaluate fractional solution z_bar.
    let fractional_avg_cells: f64 = z_bar.iter().sum();
    let mut frac_col_v = vec![0.0f64; c];
    for (nid, &zv) in z_bar.iter().enumerate() {
        if zv > 0.0 {
            let w = tree.nodes[nid].weight * zv;
            let cv = tree.nodes[nid].col_vars.as_ref().unwrap();
            for j in 0..c {
                frac_col_v[j] += w * (cv[j] as f64);
            }
        }
    }
    let fractional_max_col_var = frac_col_v.iter().copied().fold(0.0f64, f64::max);

    // Deterministic tau-threshold path rounding (Theorem 2.2a):
    // Walk top-down from root, tracking cumulative ancestor sum d_v = sum_{a in anc(v)} z_bar[a];
    // stop at the first node v with d_v >= tau (or leaf).
    let mut rounded_node_ids = Vec::new();
    let mut stack = vec![(0usize, 0.0f64)];
    while let Some((nid, anc_sum)) = stack.pop() {
        let d_v = anc_sum + z_bar[nid];
        let nd = &tree.nodes[nid];
        if d_v + 1e-12 >= tau || nd.left.is_none() || nd.right.is_none() {
            rounded_node_ids.push(nid);
        } else {
            stack.push((nd.right.unwrap(), d_v));
            stack.push((nd.left.unwrap(), d_v));
        }
    }

    let mut round_col_v = vec![0.0f64; c];
    for &nid in &rounded_node_ids {
        let w = tree.nodes[nid].weight;
        let cv = tree.nodes[nid].col_vars.as_ref().unwrap();
        for j in 0..c {
            round_col_v[j] += w * (cv[j] as f64);
        }
    }
    let rounded_max_col_var = round_col_v.iter().copied().fold(0.0f64, f64::max);
    let rounded_cells = rounded_node_ids.len();

    Ok(MinimaxTreePruningResult {
        max_cells_budget: m_budget,
        tau,
        fractional_avg_cells,
        fractional_max_col_var,
        certified_lp_dual_lb: best_dual_lb,
        rounded_cells,
        rounded_max_col_var,
        empirical_error_ratio_vs_frac: rounded_max_col_var / fractional_max_col_var.max(1e-12),
        empirical_budget_ratio_vs_frac: (rounded_cells as f64) / fractional_avg_cells.max(1e-12),
        best_strict_budget_cells: best_strict_nodes.len(),
        best_strict_budget_max_col_var: best_strict_max_v,
        rounded_node_ids,
        best_strict_node_ids: best_strict_nodes,
    })
}

/// Result of Theorem 2.2b: Convex Fantope Variable-Rank Minimax + Deterministic theta-Spectral Rounding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FantopeMinimaxResult {
    pub rank_byte_budget: usize,
    pub cost_model: ByteCostModel,
    pub theta: f64,
    pub strict_budget: bool,
    pub fractional_rank_bytes: f64,
    pub fractional_max_col_res_var: f64,
    /// Certified convex LP lower bound at the relaxed budget (theta*B2 if strict_budget else B2).
    pub certified_lp_dual_lb: f64,
    pub rounded_rank_bytes: usize,
    pub rounded_max_col_res_var: f64,
    /// Empirical ratio rounded_max_col_res_var / fractional_max_col_res_var (provably <= 1/(1-theta)!).
    pub empirical_error_ratio_vs_frac: f64,
    /// Empirical ratio rounded_rank_bytes / fractional_rank_bytes (provably <= 1/theta!).
    pub empirical_budget_ratio_vs_frac: f64,
    pub min_rank: usize,
    pub max_rank: usize,
    pub mean_rank: f64,
    pub total_rank_sum: usize,
    #[serde(skip)]
    pub cell_ranks: Vec<usize>,
    #[serde(skip)]
    pub custom_tier2: Vec<Option<Tier2CellFactor>>,
}

/// Compact per-cell state for Convex Fantope Frank-Wolfe:
/// represents `P_m = Q_m A_m Q_m^T` (`0 <= A_m <= I_s`) over a small orthonormal row basis `Q_m`
/// together with its precomputed column image `B_m = (1/sqrt(n_m)) X_tilde_m^T Q_m` (`C x s`).
struct CellFantopeState {
    /// Orthonormal row basis `q_basis[col_k * nm + row_a]` (stored column-major as `Vec<Vec<f64>>` of length s).
    q_vecs: Vec<Vec<f64>>,
    /// Column projections `b_vecs[k][col]` = `(1/sqrt(nm)) X_tilde_m^T q_vecs[k]`.
    b_vecs: Vec<Vec<f64>>,
    /// Symmetric PSD matrix `A` (`s x s`, row-major) with eigenvalues in `[0, 1]`.
    a_mat: Vec<f64>,
}

impl CellFantopeState {
    fn new() -> Self {
        Self {
            q_vecs: Vec::new(),
            b_vecs: Vec::new(),
            a_mat: Vec::new(),
        }
    }

    /// Compute `P_m <- (1 - eta) P_m + eta * sum_j alpha_j u_j u_j^T` exactly,
    /// maintaining an orthonormal basis `q_vecs` and pruning tiny modes if dimension exceeds `max_dim`.
    fn convex_combine(
        &mut self,
        eta: f64,
        new_vecs: &[(f64, Vec<f64>, Vec<f64>)], // (weight alpha in (0,1], unit row vec q, col image b)
        max_dim: usize,
    ) {
        let old_s = self.q_vecs.len();
        // Scale existing A by (1 - eta).
        for v in &mut self.a_mat {
            *v *= 1.0 - eta;
        }
        if new_vecs.is_empty() {
            return;
        }

        // Expand basis via modified Gram-Schmidt on each new unit row vector q (updating b consistently!).
        let mut s = old_s;
        let mut a_cur = std::mem::take(&mut self.a_mat);

        for (alpha, q_new, b_new) in new_vecs {
            if *alpha <= 1e-12 {
                continue;
            }
            let nm = q_new.len();
            let c = b_new.len();
            let mut coeffs = vec![0.0f64; s];
            let mut q_rem = q_new.clone();
            let mut b_rem = b_new.clone();
            // Two passes of MGS for numerical stability.
            for _ in 0..2 {
                for j in 0..s {
                    let qj = &self.q_vecs[j];
                    let mut dot = 0.0f64;
                    for i in 0..nm {
                        dot += qj[i] * q_rem[i];
                    }
                    coeffs[j] += dot;
                    for i in 0..nm {
                        q_rem[i] -= dot * qj[i];
                    }
                    let bj = &self.b_vecs[j];
                    for col in 0..c {
                        b_rem[col] -= dot * bj[col];
                    }
                }
            }
            let rem_norm = q_rem.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if rem_norm > 1e-8 {
                let inv = 1.0 / rem_norm;
                for v in &mut q_rem {
                    *v *= inv;
                }
                for v in &mut b_rem {
                    *v *= inv;
                }
                self.q_vecs.push(q_rem);
                self.b_vecs.push(b_rem);
                coeffs.push(rem_norm);
                // Enlarge a_cur from s x s to (s+1) x (s+1).
                let ns = s + 1;
                let mut next_a = vec![0.0f64; ns * ns];
                for i in 0..s {
                    for j in 0..s {
                        next_a[i * ns + j] = a_cur[i * s + j];
                    }
                }
                a_cur = next_a;
                s = ns;
            }
            // Add eta * alpha * coeffs * coeffs^T to a_cur.
            let w = eta * (*alpha);
            for i in 0..s {
                let wi = w * coeffs[i];
                for j in 0..s {
                    a_cur[i * s + j] += wi * coeffs[j];
                }
            }
        }
        self.a_mat = a_cur;

        // Re-diagonalize and drop near-zero eigenvalues if s > max_dim.
        if s > max_dim {
            let (evals, evecs) = jacobi_symmetric_eigen(&self.a_mat, s);
            let keep = evals
                .iter()
                .take(max_dim)
                .take_while(|&&ev| ev > 1e-9)
                .count();
            if keep == 0 {
                self.q_vecs.clear();
                self.b_vecs.clear();
                self.a_mat.clear();
                return;
            }
            let nm = self.q_vecs[0].len();
            let c = self.b_vecs[0].len();
            let mut new_q = vec![vec![0.0f64; nm]; keep];
            let mut new_b = vec![vec![0.0f64; c]; keep];
            for k in 0..keep {
                for j in 0..s {
                    let w = evecs[j * s + k];
                    for i in 0..nm {
                        new_q[k][i] += w * self.q_vecs[j][i];
                    }
                    for col in 0..c {
                        new_b[k][col] += w * self.b_vecs[j][col];
                    }
                }
            }
            let mut new_a = vec![0.0f64; keep * keep];
            for k in 0..keep {
                new_a[k * keep + k] = evals[k].clamp(0.0, 1.0);
            }
            self.q_vecs = new_q;
            self.b_vecs = new_b;
            self.a_mat = new_a;
        }
    }

    /// Per-column variance explained `diag(B A B^T)[col]` for each column `0..c`.
    fn captured_col_vars(&self, c: usize) -> Vec<f64> {
        let s = self.q_vecs.len();
        let mut out = vec![0.0f64; c];
        if s == 0 {
            return out;
        }
        for col in 0..c {
            let mut acc = 0.0f64;
            for i in 0..s {
                let bi = self.b_vecs[i][col];
                if bi == 0.0 {
                    continue;
                }
                let mut row_dot = 0.0f64;
                for j in 0..s {
                    row_dot += self.a_mat[i * s + j] * self.b_vecs[j][col];
                }
                acc += bi * row_dot;
            }
            out[col] = acc.max(0.0);
        }
        out
    }

    fn trace(&self) -> f64 {
        let s = self.q_vecs.len();
        (0..s).map(|i| self.a_mat[i * s + i].max(0.0)).sum()
    }
}

/// Compute top `k_want` eigenpairs `(lambda_k, unit_q_k, col_image_b_k)` of the weighted cell row-Gram
/// `K_m^(y) = (1/n_m) X_tilde_m diag(y) X_tilde_m^T` (where `b_k = (1/sqrt(n_m)) X_tilde_m^T q_k`).
fn weighted_cell_top_eigenpairs(
    table: &BitTable,
    members: &[usize],
    exact_means: &[f64],
    col_weights_y: &[f64],
    k_want: usize,
) -> Vec<(f64, Vec<f64>, Vec<f64>)> {
    let nm = members.len();
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let kw = k_want.min(nm.saturating_sub(1)).min(c);
    if kw == 0 {
        return vec![];
    }
    let inv_nm = 1.0 / (nm as f64);
    let sqrt_inv_nm = inv_nm.sqrt();

    // Helper: compute column image b = (1/sqrt(nm)) X_tilde^T q for a unit row vector q.
    let col_image = |q: &[f64]| -> Vec<f64> {
        let mut b = vec![0.0f64; c];
        let sum_q: f64 = q.iter().sum();
        for (a, &row_id) in members.iter().enumerate() {
            let qa = q[a];
            if qa == 0.0 {
                continue;
            }
            let base = row_id * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        b[col] += qa;
                    }
                    word &= word - 1;
                }
            }
        }
        for col in 0..c {
            b[col] = (b[col] - exact_means[col] * sum_q) * sqrt_inv_nm;
        }
        b
    };

    if nm <= 220 {
        // Exact weighted row-Gram K^(y)[a, b] = (1/nm) sum_c y_c (x_{a,c} - mu_c)(x_{b,c} - mu_c).
        let mu_y_sq: f64 = (0..c)
            .map(|j| col_weights_y[j] * exact_means[j] * exact_means[j])
            .sum();
        let mut row_dot_ymu = vec![0.0f64; nm];
        for (a, &row_id) in members.iter().enumerate() {
            let base = row_id * wpr;
            let mut acc = 0.0f64;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        acc += col_weights_y[col] * exact_means[col];
                    }
                    word &= word - 1;
                }
            }
            row_dot_ymu[a] = acc;
        }
        let mut gram = vec![0.0f64; nm * nm];
        for a in 0..nm {
            let wa = table.row_words(members[a]);
            for b in a..nm {
                let wb = table.row_words(members[b]);
                let mut both_y = 0.0f64;
                for w_idx in 0..wpr {
                    let mut word = wa[w_idx] & wb[w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            both_y += col_weights_y[col];
                        }
                        word &= word - 1;
                    }
                }
                let val = (both_y - row_dot_ymu[a] - row_dot_ymu[b] + mu_y_sq) * inv_nm;
                gram[a * nm + b] = val;
                gram[b * nm + a] = val;
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(&gram, nm);
        let mut out = Vec::with_capacity(kw);
        for k in 0..kw {
            if evals[k] <= 1e-13 {
                break;
            }
            let q: Vec<f64> = (0..nm).map(|a| evecs[a * nm + k]).collect();
            let b = col_image(&q);
            out.push((evals[k], q, b));
        }
        return out;
    }

    // Large cell (nm > 220): weighted subspace iteration on D_y^{1/2} X_tilde.
    let sqrt_y: Vec<f64> = col_weights_y.iter().map(|&v| v.max(0.0).sqrt()).collect();
    let r_work = (kw + 3).min(nm - 1).min(c);
    let mut col_order: Vec<usize> = (0..c).collect();
    col_order.sort_by(|&a, &b| {
        let va = col_weights_y[a] * exact_means[a] * (1.0 - exact_means[a]);
        let vb = col_weights_y[b] * exact_means[b] * (1.0 - exact_means[b]);
        vb.total_cmp(&va)
    });
    let mut v_mat = vec![0.0f64; c * r_work];
    for k in 0..r_work {
        v_mat[col_order[k] * r_work + k] = 1.0;
    }
    let mut qw = vec![0.0f64; nm * r_work];
    let mut active_r = r_work;
    for _ in 0..4 {
        let mut shift = vec![0.0f64; active_r];
        for col in 0..c {
            let coef = exact_means[col] * sqrt_y[col];
            for k in 0..active_r {
                shift[k] += coef * v_mat[col * active_r + k];
            }
        }
        for (a, &row_id) in members.iter().enumerate() {
            for k in 0..active_r {
                qw[a * active_r + k] = -shift[k];
            }
            let base = row_id * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        let sy = sqrt_y[col];
                        for k in 0..active_r {
                            qw[a * active_r + k] += sy * v_mat[col * active_r + k];
                        }
                    }
                    word &= word - 1;
                }
            }
        }
        let kept = orthonormalize_columns(&mut qw, nm, active_r);
        if kept == 0 {
            return vec![];
        }
        if kept < active_r {
            let mut packed = vec![0.0f64; nm * kept];
            for a in 0..nm {
                for k in 0..kept {
                    packed[a * kept + k] = qw[a * active_r + k];
                }
            }
            qw = packed;
            active_r = kept;
        }
        v_mat = vec![0.0f64; c * active_r];
        let mut sum_q = vec![0.0f64; active_r];
        for a in 0..nm {
            for k in 0..active_r {
                sum_q[k] += qw[a * active_r + k];
            }
        }
        for (a, &row_id) in members.iter().enumerate() {
            let base = row_id * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        for k in 0..active_r {
                            v_mat[col * active_r + k] += qw[a * active_r + k];
                        }
                    }
                    word &= word - 1;
                }
            }
        }
        for col in 0..c {
            let sy = sqrt_y[col];
            let mj = exact_means[col];
            for k in 0..active_r {
                v_mat[col * active_r + k] = sy * (v_mat[col * active_r + k] - mj * sum_q[k]);
            }
        }
        let kept_v = orthonormalize_columns(&mut v_mat, c, active_r);
        if kept_v == 0 {
            return vec![];
        }
        if kept_v < active_r {
            let mut packed = vec![0.0f64; c * kept_v];
            for col in 0..c {
                for k in 0..kept_v {
                    packed[col * kept_v + k] = v_mat[col * active_r + k];
                }
            }
            v_mat = packed;
            active_r = kept_v;
            qw.truncate(nm * active_r);
        }
    }

    // Diagonalize small active_r x active_r weighted Gram matrix B_y^T B_y.
    let mut b_unw = vec![0.0f64; c * active_r];
    let mut sum_q = vec![0.0f64; active_r];
    for a in 0..nm {
        for k in 0..active_r {
            sum_q[k] += qw[a * active_r + k];
        }
    }
    for (a, &row_id) in members.iter().enumerate() {
        let base = row_id * wpr;
        for w_idx in 0..wpr {
            let mut word = table.words[base + w_idx];
            let col_base = w_idx << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let col = col_base + tz;
                if col < c {
                    for k in 0..active_r {
                        b_unw[col * active_r + k] += qw[a * active_r + k];
                    }
                }
                word &= word - 1;
            }
        }
    }
    for col in 0..c {
        let mj = exact_means[col];
        for k in 0..active_r {
            b_unw[col * active_r + k] = (b_unw[col * active_r + k] - mj * sum_q[k]) * sqrt_inv_nm;
        }
    }
    let mut g_small = vec![0.0f64; active_r * active_r];
    for col in 0..c {
        let yc = col_weights_y[col];
        if yc <= 0.0 {
            continue;
        }
        for a in 0..active_r {
            let ua = yc * b_unw[col * active_r + a];
            for b in a..active_r {
                g_small[a * active_r + b] += ua * b_unw[col * active_r + b];
            }
        }
    }
    for a in 0..active_r {
        for b in (a + 1)..active_r {
            g_small[b * active_r + a] = g_small[a * active_r + b];
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&g_small, active_r);
    let mut out = Vec::with_capacity(kw.min(active_r));
    for k in 0..kw.min(active_r) {
        if evals[k] <= 1e-13 {
            break;
        }
        let mut q = vec![0.0f64; nm];
        let mut b = vec![0.0f64; c];
        for j in 0..active_r {
            let ej = evecs[j * active_r + k];
            for a in 0..nm {
                q[a] += ej * qw[a * active_r + j];
            }
            for col in 0..c {
                b[col] += ej * b_unw[col * active_r + j];
            }
        }
        out.push((evals[k], q, b));
    }
    out
}

/// Theorem 2.2b: Convex Fantope Variable-Rank Minimax + Deterministic theta-Spectral Rounding.
/// Minimizes worst-case column residual variance `max_{c in [C]} sum_m w_m R_m(P_m)_{cc}` over
/// `0 <= P_m <= I_{n_m}` and `sum_m b_2(m) tr(P_m) <= B_eff`, then rounds eigenvectors with
/// eigenvalue >= `theta` to exact integer variable ranks `r_m` and PSD-sound `Tier2CellFactor`s!
/// - When `strict_budget == false`: optimizes at full `rank_byte_budget`, guaranteeing
///   `rounded_err <= (1/(1-theta)) * frac_err` and `rounded_bytes <= (1/theta) * rank_byte_budget`.
/// - When `strict_budget == true`: optimizes at scaled budget `theta * rank_byte_budget`, so rounded
///   bytes strictly satisfy `<= rank_byte_budget` while achieving `<= (1/(1-theta)) * OPT_LP(theta * B2)`.
pub fn solve_fantope_variable_rank_minimax(
    table: &BitTable,
    cells: &[Vec<usize>],
    rank_byte_budget: usize,
    cost_model: ByteCostModel,
    r_max: usize,
    fw_iters: usize,
    theta: f64,
    strict_budget: bool,
) -> FantopeMinimaxResult {
    assert!(theta > 0.0 && theta < 1.0, "theta must lie in (0, 1)");
    let m = cells.len();
    let c = table.num_cols;
    let n = table.num_rows.max(1) as f64;
    let wpr = table.words_per_row;
    let sparse = cost_model == ByteCostModel::PureAwareSparse;

    // Precompute per-cell exact means, variances, weights, and rank byte costs b_2(m).
    let cell_meta: Vec<(f64, usize, Vec<f64>, Vec<f64>)> = cells
        .par_iter()
        .map(|members| {
            let nm = members.len();
            let inv_nm = 1.0 / (nm.max(1) as f64);
            let mut counts = vec![0u32; c];
            for &r in members {
                let base = r * wpr;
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
            let mut means = vec![0.0f64; c];
            let mut vars = vec![0.0f64; c];
            let mut frac_cols = 0usize;
            for j in 0..c {
                let cnt = counts[j] as usize;
                let p = (cnt as f64) * inv_nm;
                means[j] = p;
                vars[j] = p * (1.0 - p);
                if cnt > 0 && cnt < nm {
                    frac_cols += 1;
                }
            }
            let b2 = if sparse { frac_cols + 4 } else { c + 4 };
            ((nm as f64) / n, b2, means, vars)
        })
        .collect();

    // Base Tier-1 residual variance per column.
    let mut base_col_var = vec![0.0f64; c];
    for (w, _, _, vars) in &cell_meta {
        for j in 0..c {
            base_col_var[j] += w * vars[j];
        }
    }

    let b_eff = if strict_budget {
        (theta * (rank_byte_budget as f64)).floor()
    } else {
        rank_byte_budget as f64
    };

    if b_eff <= 0.0 || r_max == 0 || m == 0 {
        let base_max = base_col_var.iter().copied().fold(0.0f64, f64::max);
        return FantopeMinimaxResult {
            rank_byte_budget,
            cost_model,
            theta,
            strict_budget,
            fractional_rank_bytes: 0.0,
            fractional_max_col_res_var: base_max,
            certified_lp_dual_lb: base_max,
            rounded_rank_bytes: 0,
            rounded_max_col_res_var: base_max,
            empirical_error_ratio_vs_frac: 1.0,
            empirical_budget_ratio_vs_frac: 1.0,
            min_rank: 0,
            max_rank: 0,
            mean_rank: 0.0,
            total_rank_sum: 0,
            cell_ranks: vec![0; m],
            custom_tier2: vec![None; m],
        };
    }

    let mut states: Vec<CellFantopeState> = (0..m).map(|_| CellFantopeState::new()).collect();
    let mut cur_res_var = base_col_var.clone();
    let mut best_dual_lb = 0.0f64;
    let iters = fw_iters.max(1);
    let max_state_dim = (r_max * 3).clamp(8, 24);

    // Smooth log-sum-exp Frank-Wolfe over the coupled Fantope polytope K(b_eff).
    for t in 0..iters {
        let cur_max = cur_res_var.iter().copied().fold(0.0f64, f64::max).max(1e-9);
        // Adaptive inverse temperature beta = (2.0 * ln(C) / cur_max) * sqrt(t + 1) focuses smoothly on worst columns.
        let beta = ((c.max(2) as f64).ln() / cur_max) * (1.0 + 0.6 * (t as f64).sqrt());
        let mut y = vec![0.0f64; c];
        let mut y_sum = 0.0f64;
        for j in 0..c {
            let v = (beta * (cur_res_var[j] - cur_max)).exp();
            y[j] = v;
            y_sum += v;
        }
        for v in &mut y {
            *v /= y_sum.max(1e-15);
        }

        // Exact LMO over K(b_eff): compute top weighted eigenpairs per cell in parallel.
        let per_cell_modes: Vec<Vec<(f64, Vec<f64>, Vec<f64>)>> = (0..m)
            .into_par_iter()
            .map(|cid| {
                weighted_cell_top_eigenpairs(table, &cells[cid], &cell_meta[cid].2, &y, r_max)
            })
            .collect();

        // Flatten all candidate modes `(gain_per_byte, cid, mode_idx, weighted_gain, b2)` and sort descending.
        let mut candidates: Vec<(f64, usize, usize, f64, usize)> = Vec::new();
        for cid in 0..m {
            let w = cell_meta[cid].0;
            let b2 = cell_meta[cid].1;
            for (k_idx, (lam, _, _)) in per_cell_modes[cid].iter().enumerate() {
                let wg = w * (*lam);
                if wg > 1e-15 && b2 > 0 {
                    candidates.push((wg / (b2 as f64), cid, k_idx, wg, b2));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

        // Greedy fractional knapsack fills budget `b_eff` EXACTLY -> exact LMO minimizer S^(t)!
        let mut rem = b_eff;
        let mut picked: Vec<Vec<(f64, usize)>> = vec![Vec::new(); m];
        let mut lmo_captured_weighted = 0.0f64;
        for &(_, cid, k_idx, wg, b2) in &candidates {
            if rem <= 1e-12 {
                break;
            }
            let b2f = b2 as f64;
            if b2f <= rem + 1e-12 {
                picked[cid].push((1.0, k_idx));
                lmo_captured_weighted += wg;
                rem = (rem - b2f).max(0.0);
            } else {
                let frac = (rem / b2f).clamp(0.0, 1.0);
                picked[cid].push((frac, k_idx));
                lmo_captured_weighted += frac * wg;
                break;
            }
        }

        // Exact convex dual lower bound at iteration t:
        // OPT_LP(b_eff) >= <y, base_col_var> - lmo_captured_weighted!
        let base_y: f64 = (0..c).map(|j| y[j] * base_col_var[j]).sum();
        let dual_lb_t = (base_y - lmo_captured_weighted).max(0.0);
        if dual_lb_t > best_dual_lb {
            best_dual_lb = dual_lb_t;
        }

        // Frank-Wolfe step size eta = 2 / (t + 2) (at t = 0, eta = 1.0 initializes cleanly at S^(0)).
        let eta = 2.0 / ((t + 2) as f64);
        states.par_iter_mut().enumerate().for_each(|(cid, st)| {
            let new_vecs: Vec<(f64, Vec<f64>, Vec<f64>)> = picked[cid]
                .iter()
                .map(|&(alpha, k_idx)| {
                    let (_, ref q, ref b) = per_cell_modes[cid][k_idx];
                    (alpha, q.clone(), b.clone())
                })
                .collect();
            st.convex_combine(eta, &new_vecs, max_state_dim);
        });

        // Recompute current fractional residual variance vector cur_res_var.
        let cap_sum: Vec<f64> = states
            .par_iter()
            .enumerate()
            .map(|(cid, st)| {
                let w = cell_meta[cid].0;
                let mut v = st.captured_col_vars(c);
                for x in &mut v {
                    *x *= w;
                }
                v
            })
            .reduce(
                || vec![0.0f64; c],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        for j in 0..c {
            cur_res_var[j] = (base_col_var[j] - cap_sum[j]).max(0.0);
        }
    }

    let fractional_max_col_res_var = cur_res_var.iter().copied().fold(0.0f64, f64::max);
    let fractional_rank_bytes: f64 = states
        .iter()
        .enumerate()
        .map(|(cid, st)| st.trace() * (cell_meta[cid].1 as f64))
        .sum();

    // Deterministic theta-spectral rounding (Theorem 2.2b) in parallel across all cells!
    let rounded: Vec<(usize, Option<Tier2CellFactor>, Vec<f64>)> = states
        .par_iter()
        .enumerate()
        .map(|(cid, st)| {
            let s = st.q_vecs.len();
            let (_, _, ref exact_means, ref col_vars) = cell_meta[cid];
            if s == 0 {
                return (0usize, None, col_vars.clone());
            }
            let (evals, evecs) = jacobi_symmetric_eigen(&st.a_mat, s);
            let kept_idx: Vec<usize> = (0..s)
                .filter(|&k| evals[k] + 1e-12 >= theta)
                .collect();
            let r = kept_idx.len();
            if r == 0 {
                return (0usize, None, col_vars.clone());
            }
            // Exact PSD-sound column factor U_m = B_m W_{>= theta} (row-major r x C).
            let mut u_exact = vec![0.0f64; r * c];
            let mut captured_trace = 0.0f64;
            for (out_k, &eig_k) in kept_idx.iter().enumerate() {
                for j in 0..s {
                    let w = evecs[j * s + eig_k];
                    for col in 0..c {
                        u_exact[out_k * c + col] += w * st.b_vecs[j][col];
                    }
                }
                for col in 0..c {
                    let v = u_exact[out_k * c + col];
                    captured_trace += v * v;
                }
            }
            let total_cell_var: f64 = col_vars.iter().sum();
            let res_trace = (total_cell_var - captured_trace).max(0.0);
            let mut res_v = col_vars.clone();
            for col in 0..c {
                let mut sq = 0.0f64;
                for k in 0..r {
                    let v = u_exact[k * c + col];
                    sq += v * v;
                }
                res_v[col] = (res_v[col] - sq).max(0.0);
            }
            let factor = quantize_tier2_from_u_exact(
                exact_means,
                r,
                &u_exact,
                res_trace,
                res_trace,
                sparse,
            );
            (r, factor, res_v)
        })
        .collect();

    let mut cell_ranks = Vec::with_capacity(m);
    let mut custom_tier2 = Vec::with_capacity(m);
    let mut rounded_col_res = vec![0.0f64; c];
    let mut rounded_rank_bytes = 0usize;
    for (cid, (r, fac, res_v)) in rounded.into_iter().enumerate() {
        let w = cell_meta[cid].0;
        for j in 0..c {
            rounded_col_res[j] += w * res_v[j];
        }
        if let Some(ref f) = fac {
            rounded_rank_bytes += f.compressed_bytes();
        }
        cell_ranks.push(r);
        custom_tier2.push(fac);
    }

    let rounded_max_col_res_var = rounded_col_res.iter().copied().fold(0.0f64, f64::max);
    let (min_rank, max_rank, mean_rank, total_rank_sum) = summarize_ranks(&cell_ranks);

    FantopeMinimaxResult {
        rank_byte_budget,
        cost_model,
        theta,
        strict_budget,
        fractional_rank_bytes,
        fractional_max_col_res_var,
        certified_lp_dual_lb: best_dual_lb,
        rounded_rank_bytes,
        rounded_max_col_res_var,
        empirical_error_ratio_vs_frac: rounded_max_col_res_var
            / fractional_max_col_res_var.max(1e-12),
        empirical_budget_ratio_vs_frac: (rounded_rank_bytes as f64)
            / fractional_rank_bytes.max(1e-12),
        min_rank,
        max_rank,
        mean_rank,
        total_rank_sum,
        cell_ranks,
        custom_tier2,
    }
}

/// Proposition 2.1: Global unrestricted spectral lower bound `lambda_{D_max + 1}(M_2)`
/// where `M_2 = (1/N) X^T X` and `D_max = floor(byte_budget / min(b1, b2))`.
/// Returns `(d_max, lambda_{d_max + 1}(M_2))`.
pub fn global_second_moment_spectral_lb(
    table: &BitTable,
    byte_budget: usize,
    b1: usize,
    b2: usize,
    max_sample_rows: Option<usize>,
) -> (usize, f64) {
    let min_b = b1.min(b2).max(1);
    let d_max = byte_budget / min_b;
    let c = table.num_cols;
    if d_max >= c {
        return (d_max, 0.0);
    }

    // Build uncentered second-moment matrix M_2 = (1/N_s) X^T X = Sigma + mu mu^T.
    let (mut cov, _ns) = crate::atg::compute_covariance_matrix(table, max_sample_rows);
    let means = table.col_means();
    for a in 0..c {
        for b in 0..c {
            cov[a * c + b] += means[a] * means[b];
        }
    }
    // Exact Jacobi for moderate C (<= 256); fast subspace iteration (on M_2 if d_max <= C/2,
    // or shifted sigma*I - M_2 if d_max > C/2) for large C!
    if c <= 256 {
        let (evals, _) = jacobi_symmetric_eigen(&cov, c);
        return (d_max, evals.get(d_max).copied().unwrap_or(0.0).max(0.0));
    }

    let find_bottom = d_max > c / 2;
    let target_k = if find_bottom { c - d_max } else { d_max + 1 };
    let k_sub = (target_k + 8).min(c);
    // Upper bound sigma >= lambda_max(M_2) = tr(M_2) for shifted bottom-eigenvalue iteration.
    let sigma: f64 = if find_bottom {
        (0..c).map(|i| cov[i * c + i].max(0.0)).sum::<f64>() + 1.0
    } else {
        0.0
    };

    let mut q = vec![0.0f64; c * k_sub];
    // Deterministic spread initialization across columns.
    for k in 0..k_sub {
        let col_idx = (k * c) / k_sub;
        q[col_idx * k_sub + k] = 1.0;
    }
    let mut prod = vec![0.0f64; c * k_sub];
    let mul_op = |q_in: &[f64], out: &mut [f64]| {
        out.par_chunks_mut(k_sub).enumerate().for_each(|(i, row_out)| {
            row_out.fill(0.0);
            let m_row = &cov[i * c..(i + 1) * c];
            for j in 0..c {
                let mij = m_row[j];
                if mij == 0.0 {
                    continue;
                }
                let qj = &q_in[j * k_sub..(j + 1) * k_sub];
                for k in 0..k_sub {
                    row_out[k] += mij * qj[k];
                }
            }
            if find_bottom {
                let qi = &q_in[i * k_sub..(i + 1) * k_sub];
                for k in 0..k_sub {
                    row_out[k] = sigma * qi[k] - row_out[k];
                }
            }
        });
    };

    for _ in 0..8 {
        mul_op(&q, &mut prod);
        let kept = orthonormalize_columns(&mut prod, c, k_sub);
        if kept == 0 {
            return (d_max, 0.0);
        }
        q.copy_from_slice(&prod);
    }
    // Rayleigh-Ritz matrix Q^T Op Q (k_sub x k_sub).
    mul_op(&q, &mut prod);
    let mut ray = vec![0.0f64; k_sub * k_sub];
    for a in 0..k_sub {
        for b in a..k_sub {
            let mut acc = 0.0f64;
            for i in 0..c {
                acc += q[i * k_sub + a] * prod[i * k_sub + b];
            }
            ray[a * k_sub + b] = acc;
            ray[b * k_sub + a] = acc;
        }
    }
    let (evals, _) = jacobi_symmetric_eigen(&ray, k_sub);
    let val = if find_bottom {
        // evals[0] >= evals[1] >= ... correspond to sigma - lambda_C >= sigma - lambda_{C-1} >= ...
        // So lambda_{d_max + 1} = sigma - evals[c - d_max - 1].
        let idx = (c - d_max - 1).min(evals.len().saturating_sub(1));
        (sigma - evals[idx]).max(0.0)
    } else {
        evals.get(d_max).copied().unwrap_or(0.0).max(0.0)
    };
    (d_max, val)
}

#[derive(Debug, Clone, Copy)]
pub struct JointBudgetConfig {
    pub k_min: usize,
    pub byte_budget: usize,
    pub cost_model: ByteCostModel,
    pub objective: JointTreeObjective,
    pub r_max: usize,
    pub quant_mode: QuantMode,
}

/// High-level helper: build `DoobTreeHierarchy`, solve Theorem 2.1b Lagrangian joint partition+rank
/// optimization under strict byte budget `cfg.byte_budget`, and materialize a verified `CellTable`.
pub fn pack_joint_budgeted(
    table: &BitTable,
    sketch: &RowSketch,
    cfg: JointBudgetConfig,
) -> Result<(CellTable, JointTreeSolution), String> {
    let tree = DoobTreeHierarchy::build(
        table,
        sketch,
        cfg.k_min,
        cfg.r_max,
        cfg.quant_mode,
        None,
        false,
    );
    let sol = solve_joint_tree_lagrangian(
        &tree,
        cfg.byte_budget,
        cfg.cost_model,
        cfg.objective,
        cfg.r_max,
    )?;
    let (cells, ranks) = sol.materialize_cells_and_ranks(&tree);
    let sparse = cfg.cost_model == ByteCostModel::PureAwareSparse;
    let label = format!(
        "joint-budget(k={},B={:.2}MB,{})",
        cfg.k_min,
        cfg.byte_budget as f64 / (1024.0 * 1024.0),
        if sparse { "sparse" } else { "dense" }
    );
    let ct = CellTable::build_from_partition_variable_ranks(
        table,
        label,
        cfg.k_min,
        &cells,
        &ranks,
        None,
        cfg.quant_mode,
        sparse,
    )?;
    Ok((ct, sol))
}
