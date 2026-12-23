use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dataset::BitTable;
use crate::sketch::jacobi_symmetric_eigen;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutSpectrum {
    pub mask: u64,
    pub side_a: Vec<String>,
    pub side_b: Vec<String>,
    pub frobenius_norm: f64,
    pub exact_rank: usize,
    pub eff_rank_eps01: usize,
    pub eff_rank_eps05: usize,
    pub eff_rank_eps10: usize,
    pub top_singular_values: Vec<f64>,
    /// ATG Theorem 2.1 dyadic lower bound R >= (1 - eps^2) r * (q - log2(1 + eps/sqrt(1-eps^2))) / (q + b)
    /// evaluated at eps=0.05, b=8, q=64.
    pub atg_dyadic_rank_lb_eps05_b8: f64,
    /// Relative Frobenius tail error if flattening rank is capped at budget_rank (e.g. max cells M = N/k_min).
    pub rel_frob_floor_by_kmin: Vec<(usize, usize, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsetPlacement {
    pub subset_id: usize,
    pub name: String,
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireRecommendation {
    pub subset_a: String,
    pub subset_b: String,
    pub coupling_frob: f64,
    pub eff_rank_eps05: usize,
    pub geometric_distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtgReport {
    pub dataset_name: String,
    pub num_subsets: usize,
    pub sampled_rows: usize,
    pub placements_2d: Vec<SubsetPlacement>,
    /// Empirical Gaussian cut integral H(T; x) = (sqrt(2*pi)/2) E_g \int log2 r_eps(cut) dt (ATG Theorem 16.1).
    pub gaussian_cut_integral_exact_rank: f64,
    pub gaussian_cut_integral_eps05: f64,
    pub gaussian_cut_integral_eps10: f64,
    /// Pairwise sum of wire capacities vs. integrated cut cost (flags multi-way >2 triangle perimeter excess).
    pub max_cut_eff_rank_eps05: usize,
    pub max_cut_exact_rank: usize,
    pub bottleneck_cut_a: Vec<String>,
    pub bottleneck_cut_b: Vec<String>,
    pub cuts: Vec<CutSpectrum>,
    pub top_wire_recommendations: Vec<WireRecommendation>,
}

/// Exact ATG Theorem 2.1 (`thm:robust-cut-rank`) lower bound on flattening rank R under
/// relative Frobenius error `eps in [0, 1)`, dyadic fractional bits `b >= 0`, and congruence bits `q >= 1`.
pub fn atg_robust_cut_rank_lb(r: f64, eps: f64, b: u32, q: u32) -> f64 {
    if eps >= 1.0 || r <= 0.0 {
        return 0.0;
    }
    let one_m_e2 = (1.0 - eps * eps).max(0.0);
    if one_m_e2 <= 1e-12 {
        return 0.0;
    }
    let penalty = (1.0 + eps / one_m_e2.sqrt()).log2();
    let num = (q as f64) - penalty;
    if num <= 0.0 {
        return 0.0;
    }
    one_m_e2 * r * (num / ((q + b) as f64))
}

/// Compute exact or stride-sampled `C x C` empirical cross-covariance matrix `Sigma = (1/N) X_c^T X_c`.
pub fn compute_covariance_matrix(table: &BitTable, max_sample_rows: Option<usize>) -> (Vec<f64>, usize) {
    let n = table.num_rows;
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let stride = match max_sample_rows {
        Some(cap) if cap > 0 && n > cap => n / cap,
        _ => 1,
    };

    let sampled_indices: Vec<usize> = (0..n).step_by(stride).collect();
    let ns = sampled_indices.len();
    let chunk = 2048usize;
    let num_chunks = ns.div_ceil(chunk);

    let (counts, cooc) = (0..num_chunks)
        .into_par_iter()
        .map(|cidx| {
            let s = cidx * chunk;
            let e = ((cidx + 1) * chunk).min(ns);
            let mut local_cnt = vec![0u64; c];
            let mut local_co = vec![0u64; c * c];
            let mut active = Vec::with_capacity(256);

            for &row_id in &sampled_indices[s..e] {
                active.clear();
                let base = row_id * wpr;
                for w_idx in 0..wpr {
                    let mut word = table.words[base + w_idx];
                    let col_base = w_idx << 6;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let col = col_base + tz;
                        if col < c {
                            active.push(col);
                            local_cnt[col] += 1;
                        }
                        word &= word - 1;
                    }
                }
                for a_idx in 0..active.len() {
                    let a = active[a_idx];
                    let row_off = a * c;
                    for &b in &active[a_idx..] {
                        local_co[row_off + b] += 1;
                    }
                }
            }
            (local_cnt, local_co)
        })
        .reduce(
            || (vec![0u64; c], vec![0u64; c * c]),
            |(mut cnt1, mut co1), (cnt2, co2)| {
                for (x, y) in cnt1.iter_mut().zip(cnt2.iter()) {
                    *x += *y;
                }
                for (x, y) in co1.iter_mut().zip(co2.iter()) {
                    *x += *y;
                }
                (cnt1, co1)
            },
        );

    let inv_n = 1.0 / (ns.max(1) as f64);
    let means: Vec<f64> = counts.iter().map(|&v| (v as f64) * inv_n).collect();
    let mut cov = vec![0.0f64; c * c];
    for a in 0..c {
        for b in a..c {
            let val = (cooc[a * c + b] as f64) * inv_n - means[a] * means[b];
            cov[a * c + b] = val;
            cov[b * c + a] = val;
        }
    }
    (cov, ns)
}

/// Singular values of submatrix `A = cov[cols_a, cols_b]` via exact Jacobi on the smaller Gram matrix.
pub fn submatrix_singular_values_for_cols(
    cov: &[f64],
    num_cols: usize,
    cols_a: &[usize],
    cols_b: &[usize],
) -> Vec<f64> {
    submatrix_singular_values(cov, num_cols, cols_a, cols_b)
}

/// Singular values of submatrix `A = cov[cols_a, cols_b]` via exact Jacobi on the smaller Gram matrix.
fn submatrix_singular_values(
    cov: &[f64],
    num_cols: usize,
    cols_a: &[usize],
    cols_b: &[usize],
) -> Vec<f64> {
    if cols_a.is_empty() || cols_b.is_empty() {
        return vec![];
    }
    let (small, large, transpose) = if cols_a.len() <= cols_b.len() {
        (cols_a, cols_b, false)
    } else {
        (cols_b, cols_a, true)
    };
    let m = small.len();

    // Form m x m Gram matrix G[p, q] = sum_{l in large} A[p, l] * A[q, l]
    let mut gram = vec![0.0f64; m * m];
    for p in 0..m {
        let sp = small[p];
        for q in p..m {
            let sq = small[q];
            let mut acc = 0.0f64;
            if !transpose {
                for &l in large {
                    acc += cov[sp * num_cols + l] * cov[sq * num_cols + l];
                }
            } else {
                for &l in large {
                    acc += cov[l * num_cols + sp] * cov[l * num_cols + sq];
                }
            }
            gram[p * m + q] = acc;
            gram[q * m + p] = acc;
        }
    }
    let (evals, _) = jacobi_symmetric_eigen(&gram, m);
    evals.into_iter().map(|ev| ev.max(0.0).sqrt()).collect()
}

fn effective_rank(svals: &[f64], eps: f64) -> usize {
    let total_sq: f64 = svals.iter().map(|&s| s * s).sum();
    if total_sq <= 1e-18 {
        return 1;
    }
    let thresh_sq = (eps * eps) * total_sq;
    let mut cum = 0.0f64;
    for (i, &s) in svals.iter().enumerate() {
        cum += s * s;
        if (total_sq - cum).max(0.0) <= thresh_sq {
            return (i + 1).max(1);
        }
    }
    svals.len().max(1)
}

/// Classical 2D MDS embedding of K subsets from a symmetric `K x K` dissimilarity matrix.
fn mds_embed_2d(dist: &[f64], k: usize) -> Vec<(f64, f64)> {
    if k == 0 {
        return vec![];
    }
    if k == 1 {
        return vec![(0.0, 0.0)];
    }
    if k == 2 {
        let d = dist[1].max(1e-6);
        return vec![(-0.5 * d, 0.0), (0.5 * d, 0.0)];
    }

    // Double-centered squared distance matrix B = -0.5 * J * D^2 * J
    let mut d2 = vec![0.0f64; k * k];
    let mut row_mean = vec![0.0f64; k];
    let mut grand_mean = 0.0f64;
    for i in 0..k {
        for j in 0..k {
            let v = dist[i * k + j] * dist[i * k + j];
            d2[i * k + j] = v;
            row_mean[i] += v;
            grand_mean += v;
        }
        row_mean[i] /= k as f64;
    }
    grand_mean /= (k * k) as f64;

    let mut b = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            b[i * k + j] = -0.5 * (d2[i * k + j] - row_mean[i] - row_mean[j] + grand_mean);
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&b, k);
    let s0 = evals[0].max(0.0).sqrt();
    let s1 = evals.get(1).copied().unwrap_or(0.0).max(0.0).sqrt();
    let mut pts: Vec<(f64, f64)> = (0..k)
        .map(|i| (evecs[i * k] * s0, evecs[i * k + 1] * s1))
        .collect();

    // Normalize mean pairwise Euclidean distance to 1.0 for clean dimensionless comparison.
    let mut sum_d = 0.0f64;
    let mut pairs = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            let dx = pts[i].0 - pts[j].0;
            let dy = pts[i].1 - pts[j].1;
            sum_d += (dx * dx + dy * dy).sqrt();
            pairs += 1;
        }
    }
    let mean_d = sum_d / (pairs.max(1) as f64);
    if mean_d > 1e-9 {
        for p in &mut pts {
            p.0 /= mean_d;
            p.1 /= mean_d;
        }
    }
    pts
}

/// Evaluate the ATG Gaussian cut formula (Theorem 16.1, eq:cut) for an explicit 2D placement `pts`
/// and a function `cut_rank(mask)` giving the rank across subset bipartition `mask | (~mask)`.
pub fn gaussian_cut_integral<F>(pts: &[(f64, f64)], cut_rank: F, num_samples: usize, seed: u64) -> f64
where
    F: Fn(u64) -> f64,
{
    let k = pts.len();
    if k <= 1 {
        return 0.0;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sum = 0.0f64;
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(k);

    for _ in 0..num_samples {
        let u1: f64 = rng.gen_range(1e-12..1.0);
        let u2: f64 = rng.gen_range(0.0..1.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let gx = r * (std::f64::consts::TAU * u2).cos();
        let gy = r * (std::f64::consts::TAU * u2).sin();

        order.clear();
        for (i, &(x, y)) in pts.iter().enumerate() {
            order.push((gx * x + gy * y, i));
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut mask = 0u64;
        let mut integral = 0.0f64;
        for m in 0..(k - 1) {
            mask |= 1u64 << order[m].1;
            let dt = (order[m].0 - order[m + 1].0).max(0.0);
            let rank = cut_rank(mask).max(1.0);
            integral += dt * rank.log2();
        }
        sum += integral;
    }

    let prefactor = (std::f64::consts::TAU).sqrt() * 0.5; // sqrt(2*pi) / 2
    prefactor * (sum / (num_samples.max(1) as f64))
}

/// Full Arithmetic Tensor Geometry cut-rank and Gaussian-cut analysis over the column subsets of `table`.
pub fn analyze_table_atg(
    table: &BitTable,
    k_mins_for_floor: &[usize],
    max_sample_rows: Option<usize>,
    seed: u64,
) -> AtgReport {
    let k = table.subsets.len();
    assert!(k <= 12, "ATG bipartition enumeration supports up to 12 column subsets");
    let (cov, sampled_rows) = compute_covariance_matrix(table, max_sample_rows);

    // Build all nontrivial canonical bipartitions (bit 0 fixed to side A to avoid duplicates).
    let total_masks: u64 = 1u64 << k;
    let mut cut_masks = Vec::new();
    for mask in 1..(total_masks - 1) {
        if (mask & 1) != 0 {
            cut_masks.push(mask);
        }
    }

    let cuts: Vec<CutSpectrum> = cut_masks
        .par_iter()
        .map(|&mask| {
            let mut cols_a = Vec::new();
            let mut cols_b = Vec::new();
            let mut side_a = Vec::new();
            let mut side_b = Vec::new();
            for s in 0..k {
                let sub = &table.subsets[s];
                if (mask & (1u64 << s)) != 0 {
                    side_a.push(sub.name.clone());
                    cols_a.extend(sub.col_start..sub.col_end);
                } else {
                    side_b.push(sub.name.clone());
                    cols_b.extend(sub.col_start..sub.col_end);
                }
            }
            let svals = submatrix_singular_values(&cov, table.num_cols, &cols_a, &cols_b);
            let frob_sq: f64 = svals.iter().map(|&s| s * s).sum();
            let frob = frob_sq.sqrt();
            let exact_rank = svals
                .iter()
                .filter(|&&s| s > 1e-6 * svals.first().copied().unwrap_or(0.0).max(1e-12))
                .count()
                .max(1);
            let r01 = effective_rank(&svals, 0.01);
            let r05 = effective_rank(&svals, 0.05);
            let r10 = effective_rank(&svals, 0.10);
            let dyadic_lb = atg_robust_cut_rank_lb(r05 as f64, 0.05, 8, 64);

            // Eckart-Young Frobenius floor at rank M = N / k_min (and also rank M_eff for low-rank cuts).
            let rel_frob_floor_by_kmin: Vec<(usize, usize, f64)> = k_mins_for_floor
                .iter()
                .map(|&km| {
                    let max_m = (table.num_rows / km.max(1)).max(1);
                    let tail_sq: f64 = svals.iter().skip(max_m).map(|&s| s * s).sum();
                    let rel = if frob_sq > 1e-18 {
                        (tail_sq / frob_sq).sqrt()
                    } else {
                        0.0
                    };
                    (km, max_m, rel)
                })
                .collect();

            CutSpectrum {
                mask,
                side_a,
                side_b,
                frobenius_norm: frob,
                exact_rank,
                eff_rank_eps01: r01,
                eff_rank_eps05: r05,
                eff_rank_eps10: r10,
                top_singular_values: svals.into_iter().take(12).collect(),
                atg_dyadic_rank_lb_eps05_b8: dyadic_lb,
                rel_frob_floor_by_kmin,
            }
        })
        .collect();

    // Pairwise coupling matrix between individual subsets (B_a, B_b) for 2D MDS placement and wire recommendations.
    let mut pair_frob = vec![0.0f64; k * k];
    let mut pair_r05 = vec![1usize; k * k];
    let mut max_pair = 0.0f64;
    for a in 0..k {
        let ca: Vec<usize> = (table.subsets[a].col_start..table.subsets[a].col_end).collect();
        for b in (a + 1)..k {
            let cb: Vec<usize> = (table.subsets[b].col_start..table.subsets[b].col_end).collect();
            let svals = submatrix_singular_values(&cov, table.num_cols, &ca, &cb);
            let f: f64 = svals.iter().map(|&s| s * s).sum::<f64>().sqrt();
            let r05 = effective_rank(&svals, 0.05);
            pair_frob[a * k + b] = f;
            pair_frob[b * k + a] = f;
            pair_r05[a * k + b] = r05;
            pair_r05[b * k + a] = r05;
            if f > max_pair {
                max_pair = f;
            }
        }
    }

    // Dissimilarity d_{ab} = 1 / (0.1 + coupling / max_coupling) so strongly coupled subsets sit close together.
    let mut dist = vec![0.0f64; k * k];
    for a in 0..k {
        for b in (a + 1)..k {
            let norm_c = if max_pair > 1e-12 {
                pair_frob[a * k + b] / max_pair
            } else {
                0.0
            };
            let d = 1.0 / (0.15 + norm_c);
            dist[a * k + b] = d;
            dist[b * k + a] = d;
        }
    }
    let pts = mds_embed_2d(&dist, k);
    let placements_2d: Vec<SubsetPlacement> = pts
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| SubsetPlacement {
            subset_id: i,
            name: table.subsets[i].name.clone(),
            x,
            y,
        })
        .collect();

    // Lookup table from canonical mask -> CutSpectrum index.
    let full_mask = (1u64 << k) - 1;
    let lookup_cut = |mask: u64| -> Option<&CutSpectrum> {
        let canon = if (mask & 1) != 0 { mask } else { full_mask ^ mask };
        cuts.iter().find(|c| c.mask == canon)
    };

    let h_exact = gaussian_cut_integral(
        &pts,
        |m| lookup_cut(m).map(|c| c.exact_rank as f64).unwrap_or(1.0),
        4000,
        seed,
    );
    let h_eps05 = gaussian_cut_integral(
        &pts,
        |m| lookup_cut(m).map(|c| c.eff_rank_eps05 as f64).unwrap_or(1.0),
        4000,
        seed ^ 17,
    );
    let h_eps10 = gaussian_cut_integral(
        &pts,
        |m| lookup_cut(m).map(|c| c.eff_rank_eps10 as f64).unwrap_or(1.0),
        4000,
        seed ^ 31,
    );

    let bottleneck = cuts
        .iter()
        .max_by(|a, b| {
            a.eff_rank_eps05
                .cmp(&b.eff_rank_eps05)
                .then_with(|| a.frobenius_norm.total_cmp(&b.frobenius_norm))
        });

    let mut recs = Vec::new();
    for a in 0..k {
        for b in (a + 1)..k {
            let dx = pts[a].0 - pts[b].0;
            let dy = pts[a].1 - pts[b].1;
            recs.push(WireRecommendation {
                subset_a: table.subsets[a].name.clone(),
                subset_b: table.subsets[b].name.clone(),
                coupling_frob: pair_frob[a * k + b],
                eff_rank_eps05: pair_r05[a * k + b],
                geometric_distance: (dx * dx + dy * dy).sqrt(),
            });
        }
    }
    recs.sort_by(|a, b| b.coupling_frob.total_cmp(&a.coupling_frob));

    AtgReport {
        dataset_name: table.name.clone(),
        num_subsets: k,
        sampled_rows,
        placements_2d,
        gaussian_cut_integral_exact_rank: h_exact,
        gaussian_cut_integral_eps05: h_eps05,
        gaussian_cut_integral_eps10: h_eps10,
        max_cut_eff_rank_eps05: bottleneck.map(|b| b.eff_rank_eps05).unwrap_or(1),
        max_cut_exact_rank: bottleneck.map(|b| b.exact_rank).unwrap_or(1),
        bottleneck_cut_a: bottleneck.map(|b| b.side_a.clone()).unwrap_or_default(),
        bottleneck_cut_b: bottleneck.map(|b| b.side_b.clone()).unwrap_or_default(),
        cuts,
        top_wire_recommendations: recs,
    }
}
