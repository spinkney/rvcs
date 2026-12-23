use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::dataset::BitTable;

/// Low-dimensional row embedding used to accelerate geometric partitioning and OT assignment.
/// Exact bounds and query statistics are always computed on the full `BitTable`.
#[derive(Debug, Clone)]
pub struct RowSketch {
    pub num_rows: usize,
    pub dim: usize,
    /// Row-major `num_rows * dim` coordinates.
    pub data: Vec<f32>,
    /// Singular values corresponding to the retained principal directions.
    pub singular_values: Vec<f64>,
    /// Total weighted variance of the original table vs. variance captured by this sketch.
    pub captured_variance_ratio: f64,
}

impl RowSketch {
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let s = i * self.dim;
        &self.data[s..s + self.dim]
    }
}

/// Classical cyclic Jacobi eigensolver for a real symmetric `n x n` matrix `a` (row-major).
/// Returns `(eigenvalues_desc, eigenvectors_row_major)` where eigenvector `k` is column `k`
/// (`evecs[row * n + k]`).
pub fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(a_in.len(), n * n);
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![a_in[0]], vec![1.0]);
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 60usize;
    let eps = 1e-13f64;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= eps {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= eps {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (new_k, &old_k) in order.iter().enumerate() {
        evals.push(a[old_k * n + old_k]);
        for r in 0..n {
            evecs[r * n + new_k] = v[r * n + old_k];
        }
    }
    (evals, evecs)
}

/// Modified Gram-Schmidt orthonormalization on columns of a `rows x cols` row-major matrix.
/// Returns the number of numerically independent columns kept.
pub fn orthonormalize_columns(mat: &mut [f64], rows: usize, cols: usize) -> usize {
    let mut kept = 0usize;
    for j in 0..cols {
        // Two passes of MGS for numerical stability.
        for _ in 0..2 {
            for k in 0..kept {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += mat[r * cols + k] * mat[r * cols + j];
                }
                for r in 0..rows {
                    mat[r * cols + j] -= dot * mat[r * cols + k];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let val = mat[r * cols + j];
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-11 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                mat[r * cols + kept] = mat[r * cols + j] * inv;
            }
            kept += 1;
        }
    }
    if kept < cols {
        for j in kept..cols {
            for r in 0..rows {
                mat[r * cols + j] = 0.0;
            }
        }
    }
    kept
}

/// Compute `B = X_tilde^T (X_tilde * Q)` where `X_tilde[i, j] = sqrt(w_j) * (X[i, j] - mean_j)`
/// and `Q` is `C x k` (row-major). Also returns the `k x k` Gram matrix `(X_tilde * Q)^T (X_tilde * Q)`.
fn xt_x_mul_and_gram(
    table: &BitTable,
    means: &[f64],
    sqrt_w: &[f64],
    q_mat: &[f64],
    k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let c = table.num_cols;
    let wpr = table.words_per_row;
    // Scaled loading matrix S[j, a] = sqrt_w[j] * Q[j, a]
    let mut s_mat = vec![0.0f64; c * k];
    let mut shift = vec![0.0f64; k];
    for j in 0..c {
        let sw = sqrt_w[j];
        let mj = means[j];
        for a in 0..k {
            let val = sw * q_mat[j * k + a];
            s_mat[j * k + a] = val;
            shift[a] += mj * val;
        }
    }

    let chunk_rows = 4096usize;
    let num_chunks = table.num_rows.div_ceil(chunk_rows);

    let (mut b_raw, gram, sum_y) = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let r_start = chunk_idx * chunk_rows;
            let r_end = ((chunk_idx + 1) * chunk_rows).min(table.num_rows);
            let mut local_b = vec![0.0f64; c * k];
            let mut local_g = vec![0.0f64; k * k];
            let mut local_sum_y = vec![0.0f64; k];
            let mut y = vec![0.0f64; k];

            for r in r_start..r_end {
                for a in 0..k {
                    y[a] = -shift[a];
                }
                let base = r * wpr;
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            let s_row = &s_mat[col * k..(col + 1) * k];
                            for a in 0..k {
                                y[a] += s_row[a];
                            }
                        }
                        word &= word - 1;
                    }
                }
                for a in 0..k {
                    local_sum_y[a] += y[a];
                }
                // Update Gram (upper triangle)
                for a in 0..k {
                    let ya = y[a];
                    let g_row = &mut local_g[a * k..(a + 1) * k];
                    for b in a..k {
                        g_row[b] += ya * y[b];
                    }
                }
                // Accumulate X^T * y (sparse set bits only)
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            let b_row = &mut local_b[col * k..(col + 1) * k];
                            for a in 0..k {
                                b_row[a] += y[a];
                            }
                        }
                        word &= word - 1;
                    }
                }
            }
            (local_b, local_g, local_sum_y)
        })
        .reduce(
            || (vec![0.0f64; c * k], vec![0.0f64; k * k], vec![0.0f64; k]),
            |(mut b1, mut g1, mut sy1), (b2, g2, sy2)| {
                for (x, y) in b1.iter_mut().zip(b2.iter()) {
                    *x += *y;
                }
                for (x, y) in g1.iter_mut().zip(g2.iter()) {
                    *x += *y;
                }
                for (x, y) in sy1.iter_mut().zip(sy2.iter()) {
                    *x += *y;
                }
                (b1, g1, sy1)
            },
        );

    // Symmetrize Gram and finish centering + sqrt_w scaling on B:
    // X_tilde^T y = diag(sqrt_w) * (X^T y - mean * sum(y)^T)
    let mut gram_sym = gram;
    for a in 0..k {
        for b in (a + 1)..k {
            gram_sym[b * k + a] = gram_sym[a * k + b];
        }
    }
    for j in 0..c {
        let sw = sqrt_w[j];
        let mj = means[j];
        let row = &mut b_raw[j * k..(j + 1) * k];
        for a in 0..k {
            row[a] = sw * (row[a] - mj * sum_y[a]);
        }
    }
    (b_raw, gram_sym)
}

/// Build a parallel randomized SVD / weighted PCA sketch `Z in R^{N x dim}` of `table`.
/// Preserves weighted Euclidean distances `||z_i - z_j||_2 ~ ||W^{1/2}(x_i - x_j)||_2`.
pub fn compute_weighted_pca_sketch(
    table: &BitTable,
    target_dim: usize,
    col_weights: Option<&[f64]>,
    power_iters: usize,
    seed: u64,
) -> RowSketch {
    let n = table.num_rows;
    let c = table.num_cols;
    let means = table.col_means();
    let sqrt_w: Vec<f64> = match col_weights {
        Some(w) => {
            assert_eq!(w.len(), c);
            w.iter().map(|&v| v.max(0.0).sqrt()).collect()
        }
        None => vec![1.0f64; c],
    };

    let total_weighted_var: f64 = means
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&p, &sw)| sw * sw * p * (1.0 - p))
        .sum();

    // Direct exact representation when num_cols <= target_dim (zero sketch loss).
    if c <= target_dim {
        let wpr = table.words_per_row;
        let data: Vec<f32> = (0..n)
            .into_par_iter()
            .flat_map_iter(|r| {
                let mut row = Vec::with_capacity(c);
                let base = r * wpr;
                for j in 0..c {
                    let bit = ((table.words[base + (j >> 6)] >> (j & 63)) & 1) as f64;
                    row.push((sqrt_w[j] * (bit - means[j])) as f32);
                }
                row
            })
            .collect();
        return RowSketch {
            num_rows: n,
            dim: c,
            data,
            singular_values: vec![],
            captured_variance_ratio: 1.0,
        };
    }

    let dim = target_dim.min(c);
    let oversample = 8usize;
    let k = (dim + oversample).min(c);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut q_mat = vec![0.0f64; c * k];
    for val in &mut q_mat {
        let u1: f64 = rng.gen_range(1e-9..1.0);
        let u2: f64 = rng.gen_range(0.0..1.0);
        *val = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    }
    let mut active_k = orthonormalize_columns(&mut q_mat, c, k);
    if active_k < k {
        // Pack to active_k columns
        let mut packed = vec![0.0f64; c * active_k];
        for r in 0..c {
            for a in 0..active_k {
                packed[r * active_k + a] = q_mat[r * k + a];
            }
        }
        q_mat = packed;
    }

    // Power iterations: Q <- orth(X_tilde^T X_tilde Q)
    let iters = power_iters.max(1);
    let mut gram = vec![0.0f64; active_k * active_k];
    for it in 0..iters {
        let (mut b_mat, g) = xt_x_mul_and_gram(table, &means, &sqrt_w, &q_mat, active_k);
        gram = g;
        if it + 1 < iters {
            let kept = orthonormalize_columns(&mut b_mat, c, active_k);
            if kept < active_k {
                let mut packed = vec![0.0f64; c * kept];
                for r in 0..c {
                    for a in 0..kept {
                        packed[r * kept + a] = b_mat[r * active_k + a];
                    }
                }
                q_mat = packed;
                active_k = kept;
            } else {
                q_mat = b_mat;
            }
        } else {
            // Re-orthonormalize final B once more and recompute exact Gram for tight eigenvalues.
            let kept = orthonormalize_columns(&mut b_mat, c, active_k);
            if kept > 0 {
                let mut packed = vec![0.0f64; c * kept];
                for r in 0..c {
                    for a in 0..kept {
                        packed[r * kept + a] = b_mat[r * active_k + a];
                    }
                }
                q_mat = packed;
                active_k = kept;
                let (_, g_final) = xt_x_mul_and_gram(table, &means, &sqrt_w, &q_mat, active_k);
                gram = g_final;
            }
        }
    }

    let (evals, evecs) = jacobi_symmetric_eigen(&gram, active_k);
    let out_dim = dim.min(active_k);

    // Final basis V_d = Q * evecs[:, :out_dim] (size C x out_dim), pre-multiplied by sqrt_w.
    let mut s_proj = vec![0.0f32; c * out_dim];
    let mut shift = vec![0.0f32; out_dim];
    for j in 0..c {
        let sw = sqrt_w[j];
        let mj = means[j];
        for a in 0..out_dim {
            let mut v = 0.0f64;
            for b in 0..active_k {
                v += q_mat[j * active_k + b] * evecs[b * active_k + a];
            }
            let sv = sw * v;
            s_proj[j * out_dim + a] = sv as f32;
            shift[a] += (mj * sv) as f32;
        }
    }

    let wpr = table.words_per_row;
    let data: Vec<f32> = (0..n)
        .into_par_iter()
        .flat_map_iter(|r| {
            let mut z = shift.iter().map(|&s| -s).collect::<Vec<f32>>();
            let base = r * wpr;
            for w_idx in 0..wpr {
                let mut word = table.words[base + w_idx];
                let col_base = w_idx << 6;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let col = col_base + tz;
                    if col < c {
                        let p = &s_proj[col * out_dim..(col + 1) * out_dim];
                        for a in 0..out_dim {
                            z[a] += p[a];
                        }
                    }
                    word &= word - 1;
                }
            }
            z
        })
        .collect();

    let singular_values: Vec<f64> = evals
        .iter()
        .take(out_dim)
        .map(|&ev| ev.max(0.0).sqrt())
        .collect();
    let captured_var: f64 = evals.iter().take(out_dim).map(|&ev| ev.max(0.0)).sum::<f64>()
        / (n.max(1) as f64);
    let ratio = if total_weighted_var > 1e-12 {
        (captured_var / total_weighted_var).clamp(0.0, 1.0)
    } else {
        1.0
    };

    RowSketch {
        num_rows: n,
        dim: out_dim,
        data,
        singular_values,
        captured_variance_ratio: ratio,
    }
}

/// Augment a base row sketch with centered, gamma-weighted workload-Q responses.
/// `q_bits[q][row]` is 0 or 1 for each frequent query `q in Q`.
/// Resulting geometry balances `gamma` variance weight on Q and `(1 - gamma)` on base attributes.
pub fn build_workload_augmented_sketch(
    base: &RowSketch,
    q_responses: &[Vec<u8>],
    q_weights: &[f64],
    gamma: f64,
    max_q_dims: usize,
) -> RowSketch {
    let n = base.num_rows;
    let l = q_responses.len();
    assert_eq!(l, q_weights.len());
    if l == 0 || gamma <= 0.0 {
        return base.clone();
    }
    let gamma = gamma.clamp(0.0, 1.0);

    // Normalize both blocks to unit total variance before applying sqrt(gamma) and sqrt(1-gamma).
    let base_var: f64 = (0..n)
        .into_par_iter()
        .map(|i| base.row(i).iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>())
        .sum::<f64>()
        / (n.max(1) as f64);

    let q_means: Vec<f64> = q_responses
        .par_iter()
        .map(|qv| {
            let sum: u64 = qv.iter().map(|&b| b as u64).sum();
            (sum as f64) / (n.max(1) as f64)
        })
        .collect();

    let q_var: f64 = q_means
        .iter()
        .zip(q_weights.iter())
        .map(|(&p, &w)| w * p * (1.0 - p))
        .sum();

    let base_scale = if gamma >= 1.0 || base_var <= 1e-12 {
        0.0f32
    } else {
        ((1.0 - gamma) / base_var).sqrt() as f32
    };
    let q_scale_global = if q_var <= 1e-12 {
        0.0f64
    } else {
        (gamma / q_var).sqrt()
    };

    // If L <= max_q_dims, concatenate weighted centered Q directly; otherwise PCA-compress Q via L x L Gram.
    let (q_dim, q_proj): (usize, Vec<f32>) = if l <= max_q_dims {
        let mut flat = vec![0.0f32; n * l];
        let scales: Vec<f32> = q_weights
            .iter()
            .map(|&w| (q_scale_global * w.max(0.0).sqrt()) as f32)
            .collect();
        flat.par_chunks_mut(l).enumerate().for_each(|(i, row)| {
            for j in 0..l {
                row[j] = scales[j] * (q_responses[j][i] as f32 - q_means[j] as f32);
            }
        });
        (l, flat)
    } else {
        // Compute exact L x L weighted covariance of Q in parallel and project to top max_q_dims.
        let scales: Vec<f64> = q_weights
            .iter()
            .map(|&w| q_scale_global * w.max(0.0).sqrt())
            .collect();
        let chunk = 4096usize;
        let num_chunks = n.div_ceil(chunk);
        let mut cov = (0..num_chunks)
            .into_par_iter()
            .map(|cidx| {
                let s = cidx * chunk;
                let e = ((cidx + 1) * chunk).min(n);
                let mut local = vec![0.0f64; l * l];
                let mut row_v = vec![0.0f64; l];
                for i in s..e {
                    for j in 0..l {
                        row_v[j] = scales[j] * (q_responses[j][i] as f64 - q_means[j]);
                    }
                    for a in 0..l {
                        let va = row_v[a];
                        for b in a..l {
                            local[a * l + b] += va * row_v[b];
                        }
                    }
                }
                local
            })
            .reduce(
                || vec![0.0f64; l * l],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        for a in 0..l {
            for b in (a + 1)..l {
                cov[b * l + a] = cov[a * l + b];
            }
        }
        let (_, evecs) = jacobi_symmetric_eigen(&cov, l);
        let qd = max_q_dims.min(l);
        let mut flat = vec![0.0f32; n * qd];
        flat.par_chunks_mut(qd).enumerate().for_each(|(i, out)| {
            for a in 0..qd {
                let mut acc = 0.0f64;
                for j in 0..l {
                    let v = scales[j] * (q_responses[j][i] as f64 - q_means[j]);
                    acc += v * evecs[j * l + a];
                }
                out[a] = acc as f32;
            }
        });
        (qd, flat)
    };

    let out_dim = if base_scale == 0.0 {
        q_dim
    } else {
        base.dim + q_dim
    };
    let mut data = vec![0.0f32; n * out_dim];
    data.par_chunks_mut(out_dim).enumerate().for_each(|(i, out)| {
        let qr = &q_proj[i * q_dim..(i + 1) * q_dim];
        out[..q_dim].copy_from_slice(qr);
        if base_scale > 0.0 {
            let br = base.row(i);
            for d in 0..base.dim {
                out[q_dim + d] = base_scale * br[d];
            }
        }
    });

    RowSketch {
        num_rows: n,
        dim: out_dim,
        data,
        singular_values: base.singular_values.clone(),
        captured_variance_ratio: base.captured_variance_ratio,
    }
}
