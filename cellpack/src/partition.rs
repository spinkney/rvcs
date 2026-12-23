use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dataset::BitTable;
use crate::sketch::{RowSketch, compute_weighted_pca_sketch, jacobi_symmetric_eigen};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionDiagnostics {
    pub method: String,
    pub num_cells: usize,
    pub min_cell_size: usize,
    pub max_cell_size: usize,
    pub sketch_primal_sse: f64,
    pub sketch_dual_lb: Option<f64>,
    pub duality_gap_abs: Option<f64>,
    pub duality_gap_rel: Option<f64>,
    pub max_cell_radius: f64,
    pub mwu_rounds_max_bound: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct PartitionResult {
    /// `cells[m]` contains the row indices assigned to cell `m` (every cell has len >= k_min).
    pub cells: Vec<Vec<usize>>,
    pub diagnostics: PartitionDiagnostics,
}

#[derive(Debug, Clone, Copy)]
pub struct DoobTreeConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    /// Optional stopping threshold on sketch mean squared residual per row (for adaptive cell sizes).
    pub target_sketch_mse: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct OtAvgConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    pub lloyd_iters: usize,
    pub dual_iters: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct MinimaxConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    pub mwu_rounds: usize,
    pub eta: f64,
    pub sketch_dim: usize,
    pub ot_refine_iters: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct CapKCenterConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    pub power_p: f64,
    pub outer_iters: usize,
    pub dual_iters: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct WorkloadQConfig {
    pub k_min: usize,
    pub max_cells: Option<usize>,
    /// Trade-off weight in [0, 1]; higher prioritizes Q over other attributes.
    pub gamma: f64,
    /// If true, first build exact feasible Doob strata on Q predicates before subdividing on base attributes.
    pub stratified: bool,
    pub ot_refine_iters: usize,
    pub seed: u64,
}

#[derive(Debug, Clone)]
struct SplitCandidate {
    gain: f64,
    cell_idx: usize,
    split_offset: usize,
}

impl PartialEq for SplitCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.gain == other.gain && self.cell_idx == other.cell_idx
    }
}
impl Eq for SplitCandidate {}
impl PartialOrd for SplitCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SplitCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .partial_cmp(&other.gain)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.cell_idx.cmp(&self.cell_idx))
    }
}

/// Evaluate optimal split for a single cell slice `indices` (sorted in place along its top PC).
/// Returns `Some((split_gain, split_offset))` with `k_min <= split_offset <= indices.len() - k_min`.
pub(crate) fn evaluate_and_sort_cell_split(
    sketch: &RowSketch,
    indices: &mut [usize],
    k_min: usize,
) -> Option<(f64, usize)> {
    let n = indices.len();
    if n < 2 * k_min {
        return None;
    }
    let d = sketch.dim;
    if d == 0 {
        return Some((0.0, n / 2));
    }

    // Step 1: Compute cell mean and leading principal direction using stride-sampled rows for huge cells.
    let sample_cap = 4096usize;
    let stride = (n / sample_cap).max(1);
    let mut mean = vec![0.0f64; d];
    let mut samp_cnt = 0usize;
    let mut idx = 0usize;
    while idx < n {
        let r = sketch.row(indices[idx]);
        for j in 0..d {
            mean[j] += r[j] as f64;
        }
        samp_cnt += 1;
        idx += stride;
    }
    let inv_s = 1.0 / (samp_cnt.max(1) as f64);
    for j in 0..d {
        mean[j] *= inv_s;
    }

    // Pick initial direction = highest-variance coordinate in sample.
    let mut coord_var = vec![0.0f64; d];
    idx = 0;
    while idx < n {
        let r = sketch.row(indices[idx]);
        for j in 0..d {
            let diff = r[j] as f64 - mean[j];
            coord_var[j] += diff * diff;
        }
        idx += stride;
    }
    let best_coord = coord_var
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .map(|(j, _)| j)
        .unwrap_or(0);
    if coord_var[best_coord] <= 1e-14 {
        return None;
    }

    let mut dir = vec![0.0f64; d];
    dir[best_coord] = 1.0;

    // 4 power iterations on sample covariance: dir <- X_c^T (X_c dir)
    let mut next_dir = vec![0.0f64; d];
    for _ in 0..4 {
        next_dir.fill(0.0);
        idx = 0;
        while idx < n {
            let r = sketch.row(indices[idx]);
            let mut proj = 0.0f64;
            for j in 0..d {
                proj += (r[j] as f64 - mean[j]) * dir[j];
            }
            for j in 0..d {
                next_dir[j] += proj * (r[j] as f64 - mean[j]);
            }
            idx += stride;
        }
        let norm: f64 = next_dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm <= 1e-14 {
            break;
        }
        let inv = 1.0 / norm;
        for j in 0..d {
            dir[j] = next_dir[j] * inv;
        }
    }

    // Step 2: Project all rows in cell onto `dir` and sort by projection.
    let dir_f32: Vec<f32> = dir.iter().map(|&v| v as f32).collect();
    let mut keyed: Vec<(f32, usize)> = if n >= 16_384 {
        indices
            .par_iter()
            .map(|&row_id| {
                let r = sketch.row(row_id);
                let mut s = 0.0f32;
                for j in 0..d {
                    s += r[j] * dir_f32[j];
                }
                (s, row_id)
            })
            .collect()
    } else {
        indices
            .iter()
            .map(|&row_id| {
                let r = sketch.row(row_id);
                let mut s = 0.0f32;
                for j in 0..d {
                    s += r[j] * dir_f32[j];
                }
                (s, row_id)
            })
            .collect()
    };

    if n >= 16_384 {
        keyed.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    } else {
        keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }
    for (slot, &(_, row_id)) in keyed.iter().enumerate() {
        indices[slot] = row_id;
    }

    // Step 3: Exact Doob split-energy scan over feasible cuts in [k_min, n - k_min].
    // Uses exact prefix sums; for very large cells, evaluates at 256 evenly spaced candidate cuts
    // inside [k_min, n - k_min] to keep scan O(n * d) with minimal overhead.
    let mut total_sum = vec![0.0f64; d];
    if n >= 32_768 {
        total_sum = indices
            .par_chunks(4096)
            .map(|chunk| {
                let mut loc = vec![0.0f64; d];
                for &row_id in chunk {
                    let r = sketch.row(row_id);
                    for j in 0..d {
                        loc[j] += r[j] as f64;
                    }
                }
                loc
            })
            .reduce(
                || vec![0.0f64; d],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
    } else {
        for &row_id in indices.iter() {
            let r = sketch.row(row_id);
            for j in 0..d {
                total_sum[j] += r[j] as f64;
            }
        }
    }
    let total_norm_sq: f64 = total_sum.iter().map(|&v| v * v).sum();
    let base_term = total_norm_sq / (n as f64);

    let lo_cut = k_min;
    let hi_cut = n - k_min;
    let step = ((hi_cut - lo_cut) / 128).max(1);

    let mut left_sum = vec![0.0f64; d];
    for &row_id in &indices[..lo_cut] {
        let r = sketch.row(row_id);
        for j in 0..d {
            left_sum[j] += r[j] as f64;
        }
    }

    let mut best_gain = -1.0f64;
    let mut best_cut = lo_cut;

    let mut pos = lo_cut;
    loop {
        let nl = pos as f64;
        let nr = (n - pos) as f64;
        let mut l_sq = 0.0f64;
        let mut r_sq = 0.0f64;
        for j in 0..d {
            let ls = left_sum[j];
            let rs = total_sum[j] - ls;
            l_sq += ls * ls;
            r_sq += rs * rs;
        }
        let gain = (l_sq / nl + r_sq / nr - base_term).max(0.0);
        if gain > best_gain {
            best_gain = gain;
            best_cut = pos;
        }
        if pos >= hi_cut {
            break;
        }
        let next_pos = (pos + step).min(hi_cut);
        for &row_id in &indices[pos..next_pos] {
            let r = sketch.row(row_id);
            for j in 0..d {
                left_sum[j] += r[j] as f64;
            }
        }
        pos = next_pos;
    }

    Some((best_gain, best_cut))
}

/// Compute sketch primal SSE and max cell radius for any partition.
pub fn evaluate_partition_sketch_metrics(
    sketch: &RowSketch,
    cells: &[Vec<usize>],
) -> (f64, f64) {
    let d = sketch.dim;
    let per_cell: Vec<(f64, f64)> = cells
        .par_iter()
        .map(|members| {
            let nm = members.len().max(1) as f64;
            let mut mean = vec![0.0f64; d];
            for &r in members {
                let row = sketch.row(r);
                for j in 0..d {
                    mean[j] += row[j] as f64;
                }
            }
            for j in 0..d {
                mean[j] /= nm;
            }
            let mut sse = 0.0f64;
            let mut max_r2 = 0.0f64;
            for &r in members {
                let row = sketch.row(r);
                let mut dist2 = 0.0f64;
                for j in 0..d {
                    let diff = row[j] as f64 - mean[j];
                    dist2 += diff * diff;
                }
                sse += dist2;
                if dist2 > max_r2 {
                    max_r2 = dist2;
                }
            }
            (sse, max_r2.sqrt())
        })
        .collect();

    let total_sse: f64 = per_cell.iter().map(|&(s, _)| s).sum();
    let max_radius: f64 = per_cell.iter().map(|&(_, r)| r).fold(0.0f64, f64::max);
    (total_sse, max_radius)
}

/// Algorithm 1: Hierarchical Doob-Filtration Splitting (`doob-tree`).
/// Monotonically reduces residual Doob energy while strictly preserving |P_m| >= k_min.
pub fn partition_doob_tree(sketch: &RowSketch, cfg: DoobTreeConfig) -> PartitionResult {
    let n = sketch.num_rows;
    assert!(cfg.k_min >= 1 && n >= cfg.k_min, "N must be >= k_min");
    let max_cells = cfg
        .max_cells
        .unwrap_or(n / cfg.k_min)
        .min(n / cfg.k_min)
        .max(1);

    let mut cells: Vec<Vec<usize>> = vec![(0..n).collect()];
    let (mut current_sse, _) = evaluate_partition_sketch_metrics(sketch, &cells);

    let mut heap: BinaryHeap<SplitCandidate> = BinaryHeap::new();
    if let Some((gain, offset)) = evaluate_and_sort_cell_split(sketch, &mut cells[0], cfg.k_min) {
        heap.push(SplitCandidate {
            gain,
            cell_idx: 0,
            split_offset: offset,
        });
    }

    // Batch-parallel splitting: pop up to 32 top-gain leaves per round so all 10 cores stay busy.
    while cells.len() < max_cells && !heap.is_empty() {
        if let Some(target_mse) = cfg.target_sketch_mse {
            if current_sse / (n as f64) <= target_mse {
                break;
            }
        }
        let budget = max_cells - cells.len();
        let batch_size = budget.min(32).min(heap.len());
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if let Some(cand) = heap.pop() {
                if cand.gain <= 1e-14 && cfg.max_cells.is_none() {
                    continue;
                }
                batch.push(cand);
            }
        }
        if batch.is_empty() {
            break;
        }

        // Perform the splits and collect the newly formed children to evaluate in parallel.
        let mut child_slices: Vec<(usize, Vec<usize>)> = Vec::with_capacity(batch.len() * 2);
        for cand in batch {
            current_sse = (current_sse - cand.gain).max(0.0);
            let right = cells[cand.cell_idx].split_off(cand.split_offset);
            let left = std::mem::take(&mut cells[cand.cell_idx]);
            let right_idx = cells.len();
            cells.push(Vec::new());
            child_slices.push((cand.cell_idx, left));
            child_slices.push((right_idx, right));
        }

        let evaluated: Vec<(usize, Vec<usize>, Option<(f64, usize)>)> = child_slices
            .into_par_iter()
            .map(|(cidx, mut members)| {
                let next = evaluate_and_sort_cell_split(sketch, &mut members, cfg.k_min);
                (cidx, members, next)
            })
            .collect();

        for (cidx, members, next) in evaluated {
            cells[cidx] = members;
            if let Some((gain, offset)) = next {
                heap.push(SplitCandidate {
                    gain,
                    cell_idx: cidx,
                    split_offset: offset,
                });
            }
        }
    }

    let (sse, max_radius) = evaluate_partition_sketch_metrics(sketch, &cells);
    let min_sz = cells.iter().map(|c| c.len()).min().unwrap_or(0);
    let max_sz = cells.iter().map(|c| c.len()).max().unwrap_or(0);

    PartitionResult {
        diagnostics: PartitionDiagnostics {
            method: "doob-tree".to_string(),
            num_cells: cells.len(),
            min_cell_size: min_sz,
            max_cell_size: max_sz,
            sketch_primal_sse: sse,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: max_radius,
            mwu_rounds_max_bound: vec![],
        },
        cells,
    }
}

/// Macro-cluster triangle-inequality index over `M` centroids in `R^d` for 100% exact Laguerre pruning.
struct MacroIndex {
    dim: usize,
    /// `M` centroids flattened `M * d`
    centroids: Vec<f32>,
    /// Squared norms of centroids (not required, kept clean via direct distance)
    num_macros: usize,
    macro_centers: Vec<f32>,
    macro_radii: Vec<f32>,
    /// Members of each macro-cluster: `(cell_id, dist_to_macro_center)`
    macro_members: Vec<Vec<(usize, f32)>>,
}

impl MacroIndex {
    fn build(centroids: Vec<f32>, m: usize, d: usize, seed: u64) -> Self {
        let num_macros = ((m as f64).sqrt().ceil() as usize).clamp(1, m.min(128));
        if num_macros <= 1 || m <= 32 {
            let mut center = vec![0.0f32; d];
            for c in 0..m {
                for j in 0..d {
                    center[j] += centroids[c * d + j];
                }
            }
            for j in 0..d {
                center[j] /= m.max(1) as f32;
            }
            let mut max_r = 0.0f32;
            let mut members = Vec::with_capacity(m);
            for c in 0..m {
                let dist = l2_dist(&centroids[c * d..(c + 1) * d], &center);
                if dist > max_r {
                    max_r = dist;
                }
                members.push((c, dist));
            }
            return Self {
                dim: d,
                centroids,
                num_macros: 1,
                macro_centers: center,
                macro_radii: vec![max_r],
                macro_members: vec![members],
            };
        }

        // Fast deterministic k-means on the M centroids (takes < 5 ms for M <= 10,000).
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut macro_centers = vec![0.0f32; num_macros * d];
        for g in 0..num_macros {
            let pick = (g * m / num_macros + rng.gen_range(0..(m / num_macros).max(1))) % m;
            macro_centers[g * d..(g + 1) * d].copy_from_slice(&centroids[pick * d..(pick + 1) * d]);
        }

        let mut assign = vec![0usize; m];
        for _ in 0..6 {
            for c in 0..m {
                let cv = &centroids[c * d..(c + 1) * d];
                let mut best_g = 0;
                let mut best_d2 = f32::INFINITY;
                for g in 0..num_macros {
                    let d2 = l2_dist_sq(cv, &macro_centers[g * d..(g + 1) * d]);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_g = g;
                    }
                }
                assign[c] = best_g;
            }
            let mut sums = vec![0.0f64; num_macros * d];
            let mut cnts = vec![0usize; num_macros];
            for c in 0..m {
                let g = assign[c];
                cnts[g] += 1;
                for j in 0..d {
                    sums[g * d + j] += centroids[c * d + j] as f64;
                }
            }
            for g in 0..num_macros {
                if cnts[g] > 0 {
                    let inv = 1.0 / (cnts[g] as f64);
                    for j in 0..d {
                        macro_centers[g * d + j] = (sums[g * d + j] * inv) as f32;
                    }
                }
            }
        }

        let mut macro_members: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_macros];
        let mut macro_radii = vec![0.0f32; num_macros];
        for c in 0..m {
            let g = assign[c];
            let dist = l2_dist(
                &centroids[c * d..(c + 1) * d],
                &macro_centers[g * d..(g + 1) * d],
            );
            if dist > macro_radii[g] {
                macro_radii[g] = dist;
            }
            macro_members[g].push((c, dist));
        }

        // Drop empty macro-clusters cleanly.
        let mut final_centers = Vec::new();
        let mut final_radii = Vec::new();
        let mut final_members = Vec::new();
        for g in 0..num_macros {
            if !macro_members[g].is_empty() {
                final_centers.extend_from_slice(&macro_centers[g * d..(g + 1) * d]);
                final_radii.push(macro_radii[g]);
                final_members.push(std::mem::take(&mut macro_members[g]));
            }
        }
        let active = final_radii.len();
        Self {
            dim: d,
            centroids,
            num_macros: active,
            macro_centers: final_centers,
            macro_radii: final_radii,
            macro_members: final_members,
        }
    }

    /// Exact global argmin_m (dist(z, mu_m)^p - lambda_m) using triangle-inequality macro-pruning.
    /// Returns `(best_cell, best_laguerre_val, raw_cost_of_best_cell)`.
    #[inline]
    fn exact_laguerre_argmin(
        &self,
        z: &[f32],
        lambda: &[f64],
        macro_max_lambda: &[f64],
        hint_cell: usize,
        power_p: f64,
    ) -> (usize, f64, f64) {
        let d = self.dim;
        let eval_cost = |dist2: f64| -> f64 {
            if (power_p - 2.0).abs() < 1e-9 {
                dist2
            } else {
                dist2.powf(0.5 * power_p)
            }
        };

        let mut best_cell = hint_cell;
        let hint_d2 = l2_dist_sq(z, &self.centroids[hint_cell * d..(hint_cell + 1) * d]) as f64;
        let mut best_raw = eval_cost(hint_d2);
        let mut best_val = best_raw - lambda[hint_cell];

        // Compute macro lower bounds and scan in increasing lower-bound order.
        let mut macro_order: Vec<(f64, f32, usize)> = Vec::with_capacity(self.num_macros);
        for g in 0..self.num_macros {
            let d_g = l2_dist(z, &self.macro_centers[g * d..(g + 1) * d]);
            let min_d = (d_g - self.macro_radii[g]).max(0.0) as f64;
            let lb = eval_cost(min_d * min_d) - macro_max_lambda[g];
            if lb < best_val {
                macro_order.push((lb, d_g, g));
            }
        }
        macro_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        for (lb, d_g, g) in macro_order {
            if lb >= best_val {
                break;
            }
            for &(cell_id, r_c) in &self.macro_members[g] {
                if cell_id == hint_cell {
                    continue;
                }
                let cell_min_d = (d_g - r_c).max(0.0) as f64;
                let cell_lb = eval_cost(cell_min_d * cell_min_d) - lambda[cell_id];
                if cell_lb >= best_val {
                    continue;
                }
                let d2 = l2_dist_sq(z, &self.centroids[cell_id * d..(cell_id + 1) * d]) as f64;
                let raw = eval_cost(d2);
                let val = raw - lambda[cell_id];
                if val < best_val {
                    best_val = val;
                    best_raw = raw;
                    best_cell = cell_id;
                }
            }
        }

        (best_cell, best_val, best_raw)
    }
}

#[inline]
fn l2_dist_sq(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline]
fn l2_dist(a: &[f32], b: &[f32]) -> f32 {
    l2_dist_sq(a, b).sqrt()
}

fn compute_centroids_from_cells(sketch: &RowSketch, cells: &[Vec<usize>]) -> Vec<f32> {
    let d = sketch.dim;
    let m = cells.len();
    let mut centroids = vec![0.0f32; m * d];
    let per_cell: Vec<Vec<f32>> = cells
        .par_iter()
        .map(|members| {
            let mut sum = vec![0.0f64; d];
            for &r in members {
                let row = sketch.row(r);
                for j in 0..d {
                    sum[j] += row[j] as f64;
                }
            }
            let inv = 1.0 / (members.len().max(1) as f64);
            sum.into_iter().map(|v| (v * inv) as f32).collect()
        })
        .collect();
    for (c, vec) in per_cell.into_iter().enumerate() {
        centroids[c * d..(c + 1) * d].copy_from_slice(&vec);
    }
    centroids
}

/// Core exact-duality Laguerre optimal transport solver for fixed centroids and `|P_m| >= k_min`.
/// Returns `(feasible_cells, primal_cost, certified_dual_lb, final_lambda)`.
fn solve_laguerre_assignment(
    sketch: &RowSketch,
    centroids: Vec<f32>,
    m: usize,
    k_min: usize,
    power_p: f64,
    dual_iters: usize,
    init_assign: &mut [usize],
    init_lambda: &[f64],
    seed: u64,
) -> (Vec<Vec<usize>>, f64, f64, Vec<f64>) {
    let n = sketch.num_rows;
    let d = sketch.dim;
    let index = MacroIndex::build(centroids, m, d, seed);
    let mut lambda = init_lambda.to_vec();
    let mut best_dual_lb = f64::NEG_INFINITY;
    let mut best_lambda = lambda.clone();
    let mut best_assign = init_assign.to_vec();

    // Scale step sizes to typical per-row cost so dual ascent is scale-invariant.
    let init_cost_scale: f64 = (0..n.min(4096))
        .map(|i| {
            let c = init_assign[i];
            let d2 = l2_dist_sq(sketch.row(i), &index.centroids[c * d..(c + 1) * d]) as f64;
            if (power_p - 2.0).abs() < 1e-9 {
                d2
            } else {
                d2.powf(0.5 * power_p)
            }
        })
        .sum::<f64>()
        / (n.min(4096).max(1) as f64);
    let base_step = (init_cost_scale * 0.45).max(1e-4);

    let mut cell_steps = vec![base_step; m];
    let mut prev_sign = vec![0i8; m];

    let mut macro_max_lambda = vec![0.0f64; index.num_macros];

    for it in 0..dual_iters.max(1) {
        for g in 0..index.num_macros {
            let mut mx = 0.0f64;
            for &(cid, _) in &index.macro_members[g] {
                if lambda[cid] > mx {
                    mx = lambda[cid];
                }
            }
            macro_max_lambda[g] = mx;
        }

        let chunk = 4096usize;
        let num_chunks = n.div_ceil(chunk);
        let chunk_res: Vec<(usize, Vec<usize>, Vec<usize>, f64)> = (0..num_chunks)
            .into_par_iter()
            .map(|cidx| {
                let s = cidx * chunk;
                let e = ((cidx + 1) * chunk).min(n);
                let mut local_assign = Vec::with_capacity(e - s);
                let mut local_cnt = vec![0usize; m];
                let mut local_lag_sum = 0.0f64;
                for i in s..e {
                    let hint = init_assign[i].min(m - 1);
                    let (best_c, best_val, _) = index.exact_laguerre_argmin(
                        sketch.row(i),
                        &lambda,
                        &macro_max_lambda,
                        hint,
                        power_p,
                    );
                    local_assign.push(best_c);
                    local_cnt[best_c] += 1;
                    local_lag_sum += best_val;
                }
                (s, local_assign, local_cnt, local_lag_sum)
            })
            .collect();

        let mut counts = vec![0usize; m];
        let mut sum_min_lag = 0.0f64;
        for (s, loc_a, loc_c, loc_sum) in chunk_res {
            init_assign[s..s + loc_a.len()].copy_from_slice(&loc_a);
            for c in 0..m {
                counts[c] += loc_c[c];
            }
            sum_min_lag += loc_sum;
        }

        let dual_lb = sum_min_lag + (k_min as f64) * lambda.iter().sum::<f64>();
        if dual_lb > best_dual_lb {
            best_dual_lb = dual_lb;
            best_lambda.clone_from(&lambda);
            best_assign.clone_from_slice(init_assign);
        }

        // Check KKT feasibility: all cells >= k_min AND any cell with lambda > 0 has count == k_min (or small violation).
        let underfull: usize = counts.iter().filter(|&&c| c < k_min).count();
        let active_surplus: usize = counts
            .iter()
            .enumerate()
            .filter(|&(c, &cnt)| cnt > k_min && lambda[c] > 1e-12)
            .count();
        if underfull == 0 && active_surplus == 0 {
            break;
        }
        if it + 1 == dual_iters {
            break;
        }

        // Per-cell damped coordinate subgradient update on lambda >= 0.
        let global_decay = 1.0 / (1.0 + 0.12 * (it as f64));
        for c in 0..m {
            let deficit = (k_min as f64) - (counts[c] as f64);
            let sgn = if deficit > 0.0 {
                1i8
            } else if deficit < 0.0 && lambda[c] > 0.0 {
                -1i8
            } else {
                0i8
            };
            if sgn != 0 && prev_sign[c] != 0 && sgn != prev_sign[c] {
                cell_steps[c] *= 0.6;
            }
            if sgn != 0 {
                prev_sign[c] = sgn;
            }
            let frac = (deficit / (k_min as f64)).clamp(-1.0, 1.5);
            lambda[c] = (lambda[c] + cell_steps[c] * global_decay * frac).max(0.0);
        }
    }

    // Reconstruct cells from best_lambda's assignment and run exact greedy min-cost donor repair
    // for any remaining underfull cells so |P_m| >= k_min holds strictly.
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (row_id, &cid) in best_assign.iter().enumerate() {
        cells[cid].push(row_id);
    }

    let underfull_cells: Vec<usize> = (0..m).filter(|&c| cells[c].len() < k_min).collect();
    if !underfull_cells.is_empty() {
        // Compute current assignment cost per row so we can pull lowest marginal-cost donors from surplus cells.
        let eval_cost_row = |row_id: usize, cid: usize| -> f64 {
            let d2 = l2_dist_sq(
                sketch.row(row_id),
                &index.centroids[cid * d..(cid + 1) * d],
            ) as f64;
            if (power_p - 2.0).abs() < 1e-9 {
                d2
            } else {
                d2.powf(0.5 * power_p)
            }
        };

        // Collect all rows currently sitting in surplus cells (cells with len > k_min).
        let mut assign_cur = best_assign.clone();
        let mut cell_sizes: Vec<usize> = cells.iter().map(|v| v.len()).collect();
        let mut row_cur_cost: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| eval_cost_row(i, assign_cur[i]))
            .collect();

        // Process underfull cells in order of largest deficit first.
        let mut under_sorted = underfull_cells;
        under_sorted.sort_by(|&a, &b| cell_sizes[a].cmp(&cell_sizes[b]));

        for u in under_sorted {
            let need = k_min.saturating_sub(cell_sizes[u]);
            if need == 0 {
                continue;
            }
            // Find candidate donors from surplus cells in parallel, keeping top `need * 4` per chunk.
            let chunk = 8192usize;
            let num_chunks = n.div_ceil(chunk);
            let mut candidates: Vec<(f64, usize)> = (0..num_chunks)
                .into_par_iter()
                .flat_map(|cidx| {
                    let s = cidx * chunk;
                    let e = ((cidx + 1) * chunk).min(n);
                    let mut loc: Vec<(f64, usize)> = Vec::new();
                    for i in s..e {
                        let cur = assign_cur[i];
                        if cell_sizes[cur] > k_min {
                            let new_c = eval_cost_row(i, u);
                            let delta = new_c - row_cur_cost[i];
                            loc.push((delta, i));
                        }
                    }
                    let keep = (need * 3).min(loc.len());
                    if keep < loc.len() {
                        loc.select_nth_unstable_by(keep, |a, b| a.0.total_cmp(&b.0));
                        loc.truncate(keep);
                    }
                    loc
                })
                .collect();

            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut moved = 0usize;
            for &(_, row_id) in &candidates {
                if moved >= need {
                    break;
                }
                let cur = assign_cur[row_id];
                if cell_sizes[cur] > k_min {
                    cell_sizes[cur] -= 1;
                    cell_sizes[u] += 1;
                    assign_cur[row_id] = u;
                    row_cur_cost[row_id] = eval_cost_row(row_id, u);
                    moved += 1;
                }
            }
        }

        cells = vec![Vec::new(); m];
        for (row_id, &cid) in assign_cur.iter().enumerate() {
            cells[cid].push(row_id);
        }
        init_assign.copy_from_slice(&assign_cur);
    } else {
        init_assign.copy_from_slice(&best_assign);
    }

    // Exact primal cost of the strictly feasible partition under the same centroids and power_p.
    let primal_cost: f64 = cells
        .par_iter()
        .enumerate()
        .map(|(c, members)| {
            let cv = &index.centroids[c * d..(c + 1) * d];
            let mut s = 0.0f64;
            for &row_id in members {
                let d2 = l2_dist_sq(sketch.row(row_id), cv) as f64;
                s += if (power_p - 2.0).abs() < 1e-9 {
                    d2
                } else {
                    d2.powf(0.5 * power_p)
                };
            }
            s
        })
        .sum();

    (cells, primal_cost, best_dual_lb, best_lambda)
}

/// Algorithm 2: Optimal Average-Error Allocation via Dual Capacity-Constrained OT (`ot-avg`).
/// Warm-started from `doob-tree` and alternating exact-pruned Laguerre dual OT + centroid updates.
pub fn partition_ot_avg(sketch: &RowSketch, cfg: OtAvgConfig) -> PartitionResult {
    let warm = partition_doob_tree(
        sketch,
        DoobTreeConfig {
            k_min: cfg.k_min,
            max_cells: cfg.max_cells,
            target_sketch_mse: None,
        },
    );
    let m = warm.cells.len();
    if m <= 1 {
        return warm;
    }

    let n = sketch.num_rows;
    let mut assign = vec![0usize; n];
    for (cid, members) in warm.cells.iter().enumerate() {
        for &r in members {
            assign[r] = cid;
        }
    }

    let mut best_cells = warm.cells;
    let mut best_sse = warm.diagnostics.sketch_primal_sse;
    let mut last_dual_lb = 0.0f64;
    let mut last_primal_for_dual = best_sse;
    let mut lambda = vec![0.0f64; m];

    for iter in 0..cfg.lloyd_iters.max(1) {
        let centroids = compute_centroids_from_cells(sketch, &best_cells);
        let (cand_cells, primal_at_fixed_c, dual_lb, next_lambda) = solve_laguerre_assignment(
            sketch,
            centroids,
            m,
            cfg.k_min,
            2.0,
            cfg.dual_iters,
            &mut assign,
            &lambda,
            cfg.seed.wrapping_add(iter as u64 * 97),
        );
        lambda = next_lambda;
        last_dual_lb = dual_lb;
        last_primal_for_dual = primal_at_fixed_c;

        // M-step automatically lowers SSE further when evaluated around the new cell centroids.
        let (new_sse, _) = evaluate_partition_sketch_metrics(sketch, &cand_cells);
        if new_sse <= best_sse {
            let rel_improv = (best_sse - new_sse) / best_sse.max(1e-12);
            best_sse = new_sse;
            best_cells = cand_cells;
            if iter >= 1 && rel_improv < 1e-4 {
                break;
            }
        } else {
            break;
        }
    }

    let (final_sse, max_radius) = evaluate_partition_sketch_metrics(sketch, &best_cells);
    let min_sz = best_cells.iter().map(|c| c.len()).min().unwrap_or(0);
    let max_sz = best_cells.iter().map(|c| c.len()).max().unwrap_or(0);
    let gap_abs = (last_primal_for_dual - last_dual_lb).max(0.0);
    let gap_rel = gap_abs / last_primal_for_dual.max(1e-12);

    PartitionResult {
        diagnostics: PartitionDiagnostics {
            method: "ot-avg".to_string(),
            num_cells: best_cells.len(),
            min_cell_size: min_sz,
            max_cell_size: max_sz,
            sketch_primal_sse: final_sse,
            sketch_dual_lb: Some(last_dual_lb),
            duality_gap_abs: Some(gap_abs),
            duality_gap_rel: Some(gap_rel),
            max_cell_radius: max_radius,
            mwu_rounds_max_bound: vec![],
        },
        cells: best_cells,
    }
}

/// Algorithm 3a: Worst-Case Query/Column Minimax Allocation via Multiplicative Weights (`minimax-mwu`).
/// Iteratively reweights columns by exact residual Doob variance V_c on the full `BitTable`
/// to drive down `max_c V_c` and the universal worst-case bound `sqrt(V_(1) * V_(2))`.
pub fn partition_minimax_mwu(table: &BitTable, cfg: MinimaxConfig) -> PartitionResult {
    let c = table.num_cols;
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let mut weights = vec![1.0f64; c];

    let mut best_result: Option<PartitionResult> = None;
    let mut best_u2 = f64::INFINITY;
    let mut round_bounds = Vec::with_capacity(cfg.mwu_rounds.max(1));

    for round in 0..cfg.mwu_rounds.max(1) {
        let sketch = compute_weighted_pca_sketch(
            table,
            cfg.sketch_dim,
            Some(&weights),
            2,
            cfg.seed.wrapping_add(round as u64 * 1009),
        );
        let cand = if cfg.ot_refine_iters > 0 {
            partition_ot_avg(
                &sketch,
                OtAvgConfig {
                    k_min: cfg.k_min,
                    max_cells: cfg.max_cells,
                    lloyd_iters: cfg.ot_refine_iters,
                    dual_iters: 12,
                    seed: cfg.seed.wrapping_add(round as u64 * 37),
                },
            )
        } else {
            partition_doob_tree(
                &sketch,
                DoobTreeConfig {
                    k_min: cfg.k_min,
                    max_cells: cfg.max_cells,
                    target_sketch_mse: None,
                },
            )
        };

        // Compute exact per-column residual Doob variance V_c on the full BitTable in parallel.
        let col_vars: Vec<f64> = cand
            .cells
            .par_iter()
            .map(|members| {
                let nm = members.len() as f64;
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
                let weight_m = nm / (n as f64);
                counts
                    .into_iter()
                    .map(|cnt| {
                        let p = (cnt as f64) / nm;
                        weight_m * p * (1.0 - p)
                    })
                    .collect::<Vec<f64>>()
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

        let mut sorted = col_vars.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
        let v1 = sorted.first().copied().unwrap_or(0.0);
        let v2 = sorted.get(1).copied().unwrap_or(0.0);
        let u2 = (v1 * v2).sqrt();
        round_bounds.push(u2);

        if u2 < best_u2 {
            best_u2 = u2;
            best_result = Some(cand);
        }

        // Multiplicative weights update emphasizing worst residual-variance columns.
        let vmax = v1.max(1e-9);
        let mut w_sum = 0.0f64;
        for j in 0..c {
            weights[j] *= (cfg.eta * (col_vars[j] / vmax)).exp();
            w_sum += weights[j];
        }
        let scale = (c as f64) / w_sum.max(1e-12);
        for w in &mut weights {
            *w = (*w * scale).clamp(1e-4, 1e4);
        }
    }

    let mut res = best_result.expect("at least one MWU round");
    res.diagnostics.method = "minimax-mwu".to_string();
    res.diagnostics.mwu_rounds_max_bound = round_bounds;
    res
}

/// Algorithm 3b: Worst-Case Cell Radius Minimization (`cap-kcenter`).
/// Uses high-exponent p-norm (default p=4) Laguerre OT + Chebyshev-shifted center updates
/// to shrink the worst-case cell radius subject to |P_m| >= k_min.
pub fn partition_cap_kcenter(sketch: &RowSketch, cfg: CapKCenterConfig) -> PartitionResult {
    let warm = partition_doob_tree(
        sketch,
        DoobTreeConfig {
            k_min: cfg.k_min,
            max_cells: cfg.max_cells,
            target_sketch_mse: None,
        },
    );
    let m = warm.cells.len();
    if m <= 1 {
        return warm;
    }

    let n = sketch.num_rows;
    let d = sketch.dim;
    let p = cfg.power_p.max(2.0);
    let mut assign = vec![0usize; n];
    for (cid, members) in warm.cells.iter().enumerate() {
        for &r in members {
            assign[r] = cid;
        }
    }

    let mut best_cells = warm.cells;
    let (_, mut best_max_rad) = evaluate_partition_sketch_metrics(sketch, &best_cells);
    let mut centroids = compute_centroids_from_cells(sketch, &best_cells);
    let mut lambda = vec![0.0f64; m];
    let mut last_dual_lb = 0.0f64;
    let mut last_primal = 0.0f64;

    for iter in 0..cfg.outer_iters.max(1) {
        let (cand_cells, primal_p, dual_lb, next_lambda) = solve_laguerre_assignment(
            sketch,
            centroids.clone(),
            m,
            cfg.k_min,
            p,
            cfg.dual_iters,
            &mut assign,
            &lambda,
            cfg.seed.wrapping_add(iter as u64 * 131),
        );
        lambda = next_lambda;
        last_dual_lb = dual_lb;
        last_primal = primal_p;

        // Power-weighted center update (approximates Chebyshev center by weighting distant points more heavily).
        let updated_centroids: Vec<Vec<f32>> = cand_cells
            .par_iter()
            .enumerate()
            .map(|(cid, members)| {
                let prev_c = &centroids[cid * d..(cid + 1) * d];
                let mut num = vec![0.0f64; d];
                let mut den = 0.0f64;
                for &r in members {
                    let row = sketch.row(r);
                    let dist = l2_dist(row, prev_c) as f64;
                    let w = (dist + 1e-4).powf(p - 2.0);
                    den += w;
                    for j in 0..d {
                        num[j] += w * (row[j] as f64);
                    }
                }
                let inv = 1.0 / den.max(1e-12);
                num.into_iter().map(|v| (v * inv) as f32).collect()
            })
            .collect();
        for (cid, cv) in updated_centroids.into_iter().enumerate() {
            centroids[cid * d..(cid + 1) * d].copy_from_slice(&cv);
        }

        let (_, cand_rad) = evaluate_partition_sketch_metrics(sketch, &cand_cells);
        if cand_rad <= best_max_rad {
            best_max_rad = cand_rad;
            best_cells = cand_cells;
        }
    }

    let (sse, max_radius) = evaluate_partition_sketch_metrics(sketch, &best_cells);
    let min_sz = best_cells.iter().map(|c| c.len()).min().unwrap_or(0);
    let max_sz = best_cells.iter().map(|c| c.len()).max().unwrap_or(0);
    let gap_abs = (last_primal - last_dual_lb).max(0.0);
    let gap_rel = gap_abs / last_primal.max(1e-12);

    PartitionResult {
        diagnostics: PartitionDiagnostics {
            method: "cap-kcenter".to_string(),
            num_cells: best_cells.len(),
            min_cell_size: min_sz,
            max_cell_size: max_sz,
            sketch_primal_sse: sse,
            sketch_dual_lb: Some(last_dual_lb),
            duality_gap_abs: Some(gap_abs),
            duality_gap_rel: Some(gap_rel),
            max_cell_radius: max_radius,
            mwu_rounds_max_bound: vec![],
        },
        cells: best_cells,
    }
}

/// Build the denoised Mahalanobis Q-regression sketch `Z_gamma = Z * M(gamma)^{1/2}` in O(N * d * L).
/// Because `M(gamma)` transforms the orthogonal denoised PCA sketch `Z` onto the exact least-squares
/// predictors `Y_hat_Q = Z B_Q` of Q's columns (rather than cutting on raw idiosyncratic column noise),
/// it focuses cell splits onto the latent directions driving Q with zero collider bias.
fn build_mahalanobis_q_sketch(
    base_sketch: &RowSketch,
    q_responses: &[Vec<u8>],
    q_weights: &[f64],
    gamma: f64,
) -> RowSketch {
    let n = base_sketch.num_rows;
    let d = base_sketch.dim;
    let l = q_responses.len();
    if d == 0 || l == 0 || gamma <= 0.0 {
        return base_sketch.clone();
    }
    let gamma = gamma.clamp(0.0, 1.0);

    // 1. Compute exact Gram Z^T Z (d x d) and cross-moment Z^T Y_Q (d x L) in parallel.
    let q_means: Vec<f64> = q_responses
        .par_iter()
        .map(|qv| qv.iter().map(|&b| b as u64).sum::<u64>() as f64 / (n.max(1) as f64))
        .collect();

    let chunk = 4096usize;
    let num_chunks = n.div_ceil(chunk);
    let (mut ztz, zty) = (0..num_chunks)
        .into_par_iter()
        .map(|cidx| {
            let s = cidx * chunk;
            let e = ((cidx + 1) * chunk).min(n);
            let mut loc_g = vec![0.0f64; d * d];
            let mut loc_c = vec![0.0f64; d * l];
            for i in s..e {
                let zr = base_sketch.row(i);
                for a in 0..d {
                    let za = zr[a] as f64;
                    let g_row = &mut loc_g[a * d..(a + 1) * d];
                    for b in a..d {
                        g_row[b] += za * (zr[b] as f64);
                    }
                    let c_row = &mut loc_c[a * l..(a + 1) * l];
                    for q in 0..l {
                        c_row[q] += za * (q_responses[q][i] as f64 - q_means[q]);
                    }
                }
            }
            (loc_g, loc_c)
        })
        .reduce(
            || (vec![0.0f64; d * d], vec![0.0f64; d * l]),
            |(mut g1, mut c1), (g2, c2)| {
                for (x, y) in g1.iter_mut().zip(g2.iter()) {
                    *x += *y;
                }
                for (x, y) in c1.iter_mut().zip(c2.iter()) {
                    *x += *y;
                }
                (g1, c1)
            },
        );
    for a in 0..d {
        for b in (a + 1)..d {
            ztz[b * d + a] = ztz[a * d + b];
        }
    }

    // Eigendecompose Z^T Z = V diag(ev) V^T and apply strong ridge shrinkage so small noise PCs
    // cannot be inverted to overfit idiosyncratic column noise (zero collider bias!).
    let (z_evals, z_evecs) = jacobi_symmetric_eigen(&ztz, d);
    let total_z_var: f64 = z_evals.iter().map(|&ev| ev.max(0.0)).sum::<f64>().max(1e-12);
    let ridge = 0.5 * (total_z_var / (d as f64));

    // Compute B_Q (d x L) = V * diag(1/(ev + ridge)) * V^T * zty
    let mut vt_zty = vec![0.0f64; d * l];
    for a in 0..d {
        let inv_ev = 1.0 / (z_evals[a].max(0.0) + ridge);
        for q in 0..l {
            let mut acc = 0.0f64;
            for r in 0..d {
                acc += z_evecs[r * d + a] * zty[r * l + q];
            }
            vt_zty[a * l + q] = acc * inv_ev;
        }
    }
    let mut b_q = vec![0.0f64; d * l];
    for r in 0..d {
        for q in 0..l {
            let mut acc = 0.0f64;
            for a in 0..d {
                acc += z_evecs[r * d + a] * vt_zty[a * l + q];
            }
            b_q[r * l + q] = acc;
        }
    }

    // Form G_Q = B_Q diag(w_q) B_Q^T (d x d PSD) and normalize by tr(Z^T Z * G_Q).
    let mut g_q = vec![0.0f64; d * d];
    for a in 0..d {
        for b in a..d {
            let mut acc = 0.0f64;
            for q in 0..l {
                acc += q_weights[q] * b_q[a * l + q] * b_q[b * l + q];
            }
            g_q[a * d + b] = acc;
            g_q[b * d + a] = acc;
        }
    }
    let mut tr_gq = 0.0f64;
    for a in 0..d {
        for b in 0..d {
            tr_gq += ztz[a * d + b] * g_q[b * d + a];
        }
    }
    let tr_gq = tr_gq.max(1e-12);

    // Blended metric M(gamma) = gamma * (G_Q / tr_gq) + (1 - gamma) * (I_d / total_z_var).
    let mut m_mat = vec![0.0f64; d * d];
    let base_coef = (1.0 - gamma) / total_z_var;
    let q_coef = gamma / tr_gq;
    for a in 0..d {
        for b in 0..d {
            let mut val = q_coef * g_q[a * d + b];
            if a == b {
                val += base_coef;
            }
            m_mat[a * d + b] = val;
        }
    }

    // Symmetric square root T = M(gamma)^{1/2} = U diag(sqrt(lam)) U^T (size d x d).
    let (m_evals, m_evecs) = jacobi_symmetric_eigen(&m_mat, d);
    let mut t_mat = vec![0.0f32; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut acc = 0.0f64;
            for k in 0..d {
                let s = m_evals[k].max(0.0).sqrt();
                acc += m_evecs[a * d + k] * s * m_evecs[b * d + k];
            }
            t_mat[a * d + b] = acc as f32;
        }
    }

    // Transform Z -> Z * T in parallel.
    let mut data = vec![0.0f32; n * d];
    data.par_chunks_mut(d).enumerate().for_each(|(i, out)| {
        let zr = base_sketch.row(i);
        for b in 0..d {
            let mut acc = 0.0f32;
            for a in 0..d {
                acc += zr[a] * t_mat[a * d + b];
            }
            out[b] = acc;
        }
    });

    RowSketch {
        num_rows: n,
        dim: d,
        data,
        singular_values: base_sketch.singular_values.clone(),
        captured_variance_ratio: base_sketch.captured_variance_ratio,
    }
}

/// Algorithm 4: Frequent-Workload Q Prioritized Allocation (`workload-q`).
/// - Continuous `gamma in [0, 1]` (`stratified == false`): transforms the denoised PCA sketch `Z`
///   via the exact Mahalanobis Q-regression metric `M(gamma) = gamma G_Q / tr(Z^T Z G_Q) + (1-gamma) I / tr(Z^T Z)`
///   so splits focus on latent directions predicting Q with zero collider bias.
/// - Stratified mode (`stratified == true`): first purifies atomic columns `c in S_Q` via feasible
///   axis-aligned Doob splits (`|P_L|, |P_R| >= k_min`), driving both Tier 1 error and Fréchet certificates
///   on Q toward zero, then subdivides remaining cells >= 2*k_min on the Q-aligned Mahalanobis sketch.
pub fn partition_workload_q(
    base_sketch: &RowSketch,
    q_responses: &[Vec<u8>],
    q_weights: &[f64],
    cfg: WorkloadQConfig,
) -> PartitionResult {
    let n = base_sketch.num_rows;
    let max_cells = cfg
        .max_cells
        .unwrap_or(n / cfg.k_min)
        .min(n / cfg.k_min)
        .max(1);

    if q_responses.is_empty() || (!cfg.stratified && cfg.gamma <= 0.0) {
        let mut res = partition_doob_tree(
            base_sketch,
            DoobTreeConfig {
                k_min: cfg.k_min,
                max_cells: Some(max_cells),
                target_sketch_mse: None,
            },
        );
        res.diagnostics.method = format!("workload-q(gamma={:.2})", cfg.gamma);
        return res;
    }

    if !cfg.stratified {
        let m_sketch = build_mahalanobis_q_sketch(base_sketch, q_responses, q_weights, cfg.gamma);
        let mut res = if cfg.ot_refine_iters > 0 {
            partition_ot_avg(
                &m_sketch,
                OtAvgConfig {
                    k_min: cfg.k_min,
                    max_cells: Some(max_cells),
                    lloyd_iters: cfg.ot_refine_iters,
                    dual_iters: 12,
                    seed: cfg.seed,
                },
            )
        } else {
            partition_doob_tree(
                &m_sketch,
                DoobTreeConfig {
                    k_min: cfg.k_min,
                    max_cells: Some(max_cells),
                    target_sketch_mse: None,
                },
            )
        };
        res.diagnostics.method = format!("workload-q(gamma={:.2})", cfg.gamma);
        return res;
    }

    // Stratified mode: Stage 1 purifies atomic columns of S_Q via feasible axis-aligned Doob splits
    // (zero collider bias, zero Fréchet width on split columns); Stage 2 subdivides remaining cells
    // of size >= 2 * k_min on the Q-aligned Mahalanobis sketch.
    let l = q_responses.len();
    let q_aligned_sketch = build_mahalanobis_q_sketch(base_sketch, q_responses, q_weights, 0.85);
    let q_total_sse: f64 = (0..l)
        .into_par_iter()
        .map(|q| {
            let ones: usize = q_responses[q].iter().map(|&b| b as usize).sum();
            let p = (ones as f64) / (n.max(1) as f64);
            q_weights[q] * (n as f64) * p * (1.0 - p)
        })
        .sum();
    let q_norm = q_total_sse.max(1e-12);
    let (base_total_sse, _) =
        evaluate_partition_sketch_metrics(&q_aligned_sketch, &[(0..n).collect()]);
    let base_norm = base_total_sse.max(1e-12);

    #[derive(Debug, Clone)]
    struct StratCand {
        score: f64,
        cell_idx: usize,
        atomic_q: Option<usize>,
        split_offset: usize,
    }
    impl PartialEq for StratCand {
        fn eq(&self, other: &Self) -> bool {
            self.score == other.score && self.cell_idx == other.cell_idx
        }
    }
    impl Eq for StratCand {}
    impl PartialOrd for StratCand {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for StratCand {
        fn cmp(&self, other: &Self) -> Ordering {
            self.score
                .total_cmp(&other.score)
                .then_with(|| other.cell_idx.cmp(&self.cell_idx))
        }
    }

    let eval_cell = |cell_idx: usize, members: &mut [usize]| -> Option<StratCand> {
        let nm = members.len();
        if nm < 2 * cfg.k_min {
            return None;
        }
        let best_atomic: Option<(f64, usize)> = if nm >= 16_384 {
            (0..l)
                .into_par_iter()
                .filter_map(|q| {
                    let qv = &q_responses[q];
                    let mut ones = 0usize;
                    for &r in members.iter() {
                        ones += qv[r] as usize;
                    }
                    let zeros = nm - ones;
                    if ones >= cfg.k_min && zeros >= cfg.k_min {
                        let p = (ones as f64) / (nm as f64);
                        let norm_g = (q_weights[q] * (nm as f64) * p * (1.0 - p)) / q_norm;
                        if norm_g > 1e-12 {
                            return Some((norm_g, q));
                        }
                    }
                    None
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
        } else {
            let mut best_loc = (0.0f64, usize::MAX);
            for q in 0..l {
                let qv = &q_responses[q];
                let mut ones = 0usize;
                for &r in members.iter() {
                    ones += qv[r] as usize;
                }
                let zeros = nm - ones;
                if ones >= cfg.k_min && zeros >= cfg.k_min {
                    let p = (ones as f64) / (nm as f64);
                    let norm_g = (q_weights[q] * (nm as f64) * p * (1.0 - p)) / q_norm;
                    if norm_g > best_loc.0 {
                        best_loc = (norm_g, q);
                    }
                }
            }
            if best_loc.1 != usize::MAX && best_loc.0 > 1e-12 {
                Some(best_loc)
            } else {
                None
            }
        };

        if let Some((q_gain, q_idx)) = best_atomic {
            return Some(StratCand {
                score: 10.0 + q_gain,
                cell_idx,
                atomic_q: Some(q_idx),
                split_offset: 0,
            });
        }
        evaluate_and_sort_cell_split(&q_aligned_sketch, members, cfg.k_min).map(|(b_gain, off)| {
            StratCand {
                score: b_gain / base_norm,
                cell_idx,
                atomic_q: None,
                split_offset: off,
            }
        })
    };

    let mut cells: Vec<Vec<usize>> = vec![(0..n).collect()];
    let mut heap: BinaryHeap<StratCand> = BinaryHeap::new();
    if let Some(c) = eval_cell(0, &mut cells[0]) {
        heap.push(c);
    }

    while cells.len() < max_cells && !heap.is_empty() {
        let budget = max_cells - cells.len();
        let batch_size = budget.min(32).min(heap.len());
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if let Some(cand) = heap.pop() {
                batch.push(cand);
            }
        }
        if batch.is_empty() {
            break;
        }
        let mut child_slices: Vec<(usize, Vec<usize>)> = Vec::with_capacity(batch.len() * 2);
        for cand in batch {
            let members = std::mem::take(&mut cells[cand.cell_idx]);
            let (left, right) = match cand.atomic_q {
                Some(q_idx) => {
                    let qv = &q_responses[q_idx];
                    let mut l_vec = Vec::with_capacity(members.len() / 2);
                    let mut r_vec = Vec::with_capacity(members.len() / 2);
                    for r in members {
                        if qv[r] == 0 {
                            l_vec.push(r);
                        } else {
                            r_vec.push(r);
                        }
                    }
                    (l_vec, r_vec)
                }
                None => {
                    let mut l_vec = members;
                    let r_vec = l_vec.split_off(cand.split_offset);
                    (l_vec, r_vec)
                }
            };
            let right_idx = cells.len();
            cells.push(Vec::new());
            child_slices.push((cand.cell_idx, left));
            child_slices.push((right_idx, right));
        }

        let evaluated: Vec<(usize, Vec<usize>, Option<StratCand>)> = child_slices
            .into_par_iter()
            .map(|(cidx, mut members)| {
                let next = eval_cell(cidx, &mut members);
                (cidx, members, next)
            })
            .collect();

        for (cidx, members, next) in evaluated {
            cells[cidx] = members;
            if let Some(c) = next {
                heap.push(c);
            }
        }
    }

    let (sse, max_radius) = evaluate_partition_sketch_metrics(base_sketch, &cells);
    let min_sz = cells.iter().map(|c| c.len()).min().unwrap_or(0);
    let max_sz = cells.iter().map(|c| c.len()).max().unwrap_or(0);

    PartitionResult {
        diagnostics: PartitionDiagnostics {
            method: "workload-q-stratified".to_string(),
            num_cells: cells.len(),
            min_cell_size: min_sz,
            max_cell_size: max_sz,
            sketch_primal_sse: sse,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: max_radius,
            mwu_rounds_max_bound: vec![],
        },
        cells,
    }
}

/// Adaptive cell merger: greedily merges closest adjacent cell pairs (producing variable cell sizes > k_min)
/// down to `target_num_cells` or until sketch SSE increase exceeds `max_sse_increase`.
pub fn merge_cells_for_compression(
    sketch: &RowSketch,
    mut cells: Vec<Vec<usize>>,
    target_num_cells: usize,
    max_sse_increase: Option<f64>,
) -> Vec<Vec<usize>> {
    if cells.len() <= target_num_cells || cells.len() <= 1 {
        return cells;
    }
    let d = sketch.dim;
    let m = cells.len();
    let mut means: Vec<Vec<f64>> = cells
        .par_iter()
        .map(|members| {
            let mut sum = vec![0.0f64; d];
            for &r in members {
                let row = sketch.row(r);
                for j in 0..d {
                    sum[j] += row[j] as f64;
                }
            }
            let inv = 1.0 / (members.len().max(1) as f64);
            for v in &mut sum {
                *v *= inv;
            }
            sum
        })
        .collect();
    let mut active = vec![true; m];
    let mut active_count = m;
    let mut added_sse = 0.0f64;

    // For each active cell find its nearest neighbor's Ward merge cost: (n_a n_b)/(n_a + n_b) ||mu_a - mu_b||^2.
    while active_count > target_num_cells {
        let active_ids: Vec<usize> = (0..m).filter(|&i| active[i]).collect();
        let best_pair = active_ids
            .par_iter()
            .filter_map(|&a| {
                let na = cells[a].len() as f64;
                let ma = &means[a];
                let mut best_cost = f64::INFINITY;
                let mut best_b = usize::MAX;
                for &b in &active_ids {
                    if b <= a {
                        continue;
                    }
                    let nb = cells[b].len() as f64;
                    let mb = &means[b];
                    let mut d2 = 0.0f64;
                    for j in 0..d {
                        let diff = ma[j] - mb[j];
                        d2 += diff * diff;
                    }
                    let cost = (na * nb / (na + nb)) * d2;
                    if cost < best_cost {
                        best_cost = cost;
                        best_b = b;
                    }
                }
                if best_b != usize::MAX {
                    Some((best_cost, a, best_b))
                } else {
                    None
                }
            })
            .min_by(|x, y| x.0.total_cmp(&y.0));

        let Some((cost, a, b)) = best_pair else {
            break;
        };
        if let Some(limit) = max_sse_increase {
            if added_sse + cost > limit {
                break;
            }
        }
        added_sse += cost;
        let na = cells[a].len() as f64;
        let nb = cells[b].len() as f64;
        let inv = 1.0 / (na + nb);
        for j in 0..d {
            means[a][j] = (na * means[a][j] + nb * means[b][j]) * inv;
        }
        let mut rhs = std::mem::take(&mut cells[b]);
        cells[a].append(&mut rhs);
        active[b] = false;
        active_count -= 1;
    }

    cells
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| if active[i] { Some(c) } else { None })
        .collect()
}
