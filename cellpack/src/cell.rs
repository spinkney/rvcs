use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};
use crate::sketch::{jacobi_symmetric_eigen, orthonormalize_columns};

const CELL_MAGIC: &[u8; 8] = b"CPKCEL01";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMode {
    ExactF32,
    DyadicBits(u8),
}

impl QuantMode {
    /// Maximum entrywise rounding error |q(p) - p| for a fractional entry p in (0, 1).
    #[inline]
    pub fn max_entry_error(self) -> f64 {
        match self {
            QuantMode::ExactF32 => f32::EPSILON as f64,
            QuantMode::DyadicBits(b) => {
                let levels = (1u64 << (b.min(24) as u32)) as f64;
                // Because interior values 0 < p < 1 clamp into [1/L, (L-1)/L], worst-case boundary shift is 1/L.
                1.0 / levels
            }
        }
    }

    /// Exact sound interval `[lo, hi]` containing the true unquantized `p_exact in [0, 1]`
    /// given stored value `q`. Preserves exact `[0, 0]` and `[1, 1]` for pure cells!
    #[inline]
    pub fn entry_interval(self, q: f64) -> (f64, f64) {
        if q <= 0.0 {
            return (0.0, 0.0);
        }
        if q >= 1.0 {
            return (1.0, 1.0);
        }
        match self {
            QuantMode::ExactF32 => {
                let dq = f32::EPSILON as f64;
                ((q - dq).max(0.0), (q + dq).min(1.0))
            }
            QuantMode::DyadicBits(b) => {
                let levels = (1u64 << (b.min(24) as u32)) as f64;
                let step = 1.0 / levels;
                let half = 0.5 * step;
                let lo = if q <= step + 1e-12 {
                    0.0
                } else {
                    (q - half).max(0.0)
                };
                let hi = if q >= 1.0 - step - 1e-12 {
                    1.0
                } else {
                    (q + half).min(1.0)
                };
                (lo, hi)
            }
        }
    }

    /// Quantize `p in [0, 1]` while strictly preserving exact `0.0` and `1.0` exclusively for pure entries
    /// (interior `0 < p < 1` clamps to `[1/2^b, (2^b - 1)/2^b]`).
    #[inline]
    pub fn quantize(self, p: f64) -> f32 {
        if p <= 0.0 {
            return 0.0f32;
        }
        if p >= 1.0 {
            return 1.0f32;
        }
        match self {
            QuantMode::ExactF32 => {
                let v = p as f32;
                if v == 0.0 {
                    f32::MIN_POSITIVE
                } else if v >= 1.0 {
                    1.0 - f32::EPSILON
                } else {
                    v
                }
            }
            QuantMode::DyadicBits(b) => {
                let levels = (1u64 << (b.min(24) as u32)) as f64;
                let k = (p * levels).round().clamp(1.0, levels - 1.0);
                (k / levels) as f32
            }
        }
    }
}

/// Optional Tier 2 centered low-rank covariance factor for a single cell.
/// Approximates within-cell covariance Sigma_m ~ U_m U_m^T where U_m is `num_cols x rank`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2CellFactor {
    pub rank: usize,
    /// Per-component quantization scales (`length == rank`).
    pub scales: Vec<f32>,
    /// Quantized factors (`rank * active_width`, row-major by component k then active col index).
    /// When `active_cols` is `None`, `active_width == num_cols` (dense); when `Some(cols)`,
    /// only non-pure columns (`0 < p_exact < 1`) are stored, costing 0 bytes on pure 0/1 columns.
    pub factors_i8: Vec<i8>,
    /// Optional pure-aware active column indices (identical to Tier 1's non-pure 2-bit tag set).
    #[serde(default)]
    pub active_cols: Option<Vec<u32>>,
    /// Dequantized factors `u_hat[k * num_cols + c]` kept ready for fast O(rank) queries.
    #[serde(skip)]
    pub factors_f32: Vec<f32>,
    /// Exact PSD residual variance r_{m,c} = Sigma_{m,cc} - ||u_{m,c}||_2^2 >= 0 (unquantized).
    pub residual_col_var: Vec<f32>,
    /// Per-column factor norm ||u_{m,c}||_2 and quantization error ||u_hat_{m,c} - u_{m,c}||_2
    /// so Theorem 3 stays 100% sound even after i8 quantization.
    pub u_norm: Vec<f32>,
    pub u_quant_err: Vec<f32>,
    /// Certified upper bound on largest eigenvalue of PSD residual R_m = Sigma_m - U_m U_m^T.
    pub tail_eigenvalue_ub: f64,
    /// Empirical largest eigenvalue estimate of R_m (exact whenever cell size <= 300).
    pub tail_eigenvalue_est: f64,
    /// Certified upper bound on spectral perturbation ||U_hat U_hat^T - U U^T||_2 from i8 quantization.
    pub quant_spectral_slack: f64,
}

impl Tier2CellFactor {
    pub fn rebuild_f32(&mut self, num_cols: usize) {
        self.factors_f32 = vec![0.0f32; self.rank * num_cols];
        match self.active_cols {
            Some(ref cols) => {
                let width = cols.len();
                for k in 0..self.rank {
                    let sc = self.scales[k];
                    let src_base = k * width;
                    let dst_base = k * num_cols;
                    for (pos, &col_u32) in cols.iter().enumerate() {
                        self.factors_f32[dst_base + (col_u32 as usize)] =
                            (self.factors_i8[src_base + pos] as f32) * sc;
                    }
                }
            }
            None => {
                for k in 0..self.rank {
                    let sc = self.scales[k];
                    for c in 0..num_cols {
                        self.factors_f32[k * num_cols + c] =
                            (self.factors_i8[k * num_cols + c] as f32) * sc;
                    }
                }
            }
        }
    }

    /// Approximate off-diagonal covariance contribution hat{Sigma}_{m, ab} = sum_k u_hat[k,a] u_hat[k,b].
    #[inline]
    pub fn cov_approx(&self, num_cols: usize, a: usize, b: usize) -> f64 {
        let mut s = 0.0f64;
        for k in 0..self.rank {
            let base = k * num_cols;
            s += (self.factors_f32[base + a] as f64) * (self.factors_f32[base + b] as f64);
        }
        s
    }

    /// Sound upper bound on |Sigma_{m, ab} - hat{Sigma}_{m, ab}| for cell m (Theorem 3).
    #[inline]
    pub fn pair_error_bound(&self, a: usize, b: usize) -> f64 {
        let psd_part = ((self.residual_col_var[a] as f64) * (self.residual_col_var[b] as f64))
            .max(0.0)
            .sqrt()
            .min(self.tail_eigenvalue_ub);
        let ea = self.u_quant_err[a] as f64;
        let eb = self.u_quant_err[b] as f64;
        let na = self.u_norm[a] as f64;
        let nb = self.u_norm[b] as f64;
        let quant_part = ea * nb + na * eb + ea * eb;
        psd_part + quant_part
    }

    /// Compact serialized byte footprint of this Tier 2 factor (scales + i8 entries).
    pub fn compressed_bytes(&self) -> usize {
        self.scales.len() * 4 + self.factors_i8.len()
    }
}

/// Summary-only representation of a cell of at least `k_min` individuals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellSummary {
    pub id: usize,
    pub count: usize,
    /// Per-column marginal means (exact or dyadic quantized).
    pub means: Vec<f32>,
    /// Optional continuous target means and variances per cell.
    pub target_means: Vec<f32>,
    pub target_vars: Vec<f32>,
    /// Optional Tier 2 centered low-rank covariance factor.
    pub tier2: Option<Tier2CellFactor>,
}

/// Complete compressed summary-only cell table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellTable {
    pub dataset_name: String,
    pub method_name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub k_min: usize,
    pub quant_mode: QuantMode,
    pub subsets: Vec<SubsetMeta>,
    pub columns: Vec<ColumnMeta>,
    pub target_meta: Vec<TargetMeta>,
    pub cells: Vec<CellSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageAccounting {
    pub raw_bitpacked_bytes: usize,
    pub raw_byte_table_bytes: usize,
    pub num_cells: usize,
    pub min_cell_size: usize,
    pub median_cell_size: usize,
    pub max_cell_size: usize,
    pub mean_cell_size: f64,
    pub pure_entry_fraction: f64,
    pub tier1_dense_bytes: usize,
    pub tier1_pure_compressed_bytes: usize,
    pub tier2_cells: usize,
    pub tier2_factor_bytes: usize,
    pub total_compressed_bytes: usize,
    pub ratio_vs_bitpacked: f64,
    pub ratio_vs_byte_table: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Tier2Config {
    /// Maximum rank per cell (0 disables Tier 2).
    pub max_rank: usize,
    /// Only attach Tier 2 factors to cells whose residual variance or spectral norm exceeds this threshold.
    /// Setting 0.0 attaches rank `max_rank` to every cell.
    pub spectral_trigger: f64,
}

impl Default for Tier2Config {
    fn default() -> Self {
        Self {
            max_rank: 0,
            spectral_trigger: 0.0,
        }
    }
}

impl CellTable {
    /// Build a summary-only `CellTable` from a verified partition `cell_members[m] = Vec<row_id>`.
    pub fn build_from_partition(
        table: &BitTable,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        quant_mode: QuantMode,
        tier2_cfg: Tier2Config,
    ) -> Result<Self, String> {
        let mut total_assigned = 0usize;
        for (m, members) in cell_members.iter().enumerate() {
            if members.len() < k_min {
                return Err(format!(
                    "cell {m} has size {} < k_min={k_min}",
                    members.len()
                ));
            }
            total_assigned += members.len();
        }
        if total_assigned != table.num_rows {
            return Err(format!(
                "partition covers {total_assigned} rows, expected {}",
                table.num_rows
            ));
        }

        let c = table.num_cols;
        let wpr = table.words_per_row;
        let n_targets = table.targets.len();

        let cells: Vec<CellSummary> = cell_members
            .par_iter()
            .enumerate()
            .map(|(m, members)| {
                let nm = members.len();
                let inv_nm = 1.0 / (nm as f64);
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
                let exact_means: Vec<f64> = counts
                    .iter()
                    .map(|&cnt| {
                        if cnt == 0 {
                            0.0
                        } else if cnt as usize == nm {
                            1.0
                        } else {
                            (cnt as f64) / (nm as f64)
                        }
                    })
                    .collect();
                let means: Vec<f32> = exact_means
                    .iter()
                    .map(|&p| quant_mode.quantize(p))
                    .collect();

                let mut target_means = Vec::with_capacity(n_targets);
                let mut target_vars = Vec::with_capacity(n_targets);
                for t in 0..n_targets {
                    let mut sum = 0.0f64;
                    let mut sum_sq = 0.0f64;
                    let tv = &table.targets[t];
                    for &r in members {
                        let v = tv[r] as f64;
                        sum += v;
                        sum_sq += v * v;
                    }
                    let mu = sum * inv_nm;
                    let var = (sum_sq * inv_nm - mu * mu).max(0.0);
                    target_means.push(quant_mode.quantize(mu));
                    target_vars.push(var as f32);
                }

                let tier2 = if tier2_cfg.max_rank > 0 {
                    build_tier2_factor(table, members, &exact_means, tier2_cfg)
                } else {
                    None
                };

                CellSummary {
                    id: m,
                    count: nm,
                    means,
                    target_means,
                    target_vars,
                    tier2,
                }
            })
            .collect();

        Ok(Self {
            dataset_name: table.name.clone(),
            method_name: method_name.into(),
            num_rows: table.num_rows,
            num_cols: c,
            k_min,
            quant_mode,
            subsets: table.subsets.clone(),
            columns: table.columns.clone(),
            target_meta: table.target_meta.clone(),
            cells,
        })
    }

    /// Build a summary-only `CellTable` with variable per-cell Tier 2 ranks `cell_ranks[m]`
    /// (and optional custom precomputed PSD-sound `Tier2CellFactor`s, e.g. from Fantope minimax).
    /// When `sparse_tier2` is true, pure 0/1 columns cost 0 bytes in Tier 2.
    pub fn build_from_partition_variable_ranks(
        table: &BitTable,
        method_name: impl Into<String>,
        k_min: usize,
        cell_members: &[Vec<usize>],
        cell_ranks: &[usize],
        custom_tier2: Option<Vec<Option<Tier2CellFactor>>>,
        quant_mode: QuantMode,
        sparse_tier2: bool,
    ) -> Result<Self, String> {
        if cell_members.len() != cell_ranks.len() {
            return Err(format!(
                "cell_members len {} != cell_ranks len {}",
                cell_members.len(),
                cell_ranks.len()
            ));
        }
        let mut total_assigned = 0usize;
        for (m, members) in cell_members.iter().enumerate() {
            if members.len() < k_min {
                return Err(format!(
                    "cell {m} has size {} < k_min={k_min}",
                    members.len()
                ));
            }
            total_assigned += members.len();
        }
        if total_assigned != table.num_rows {
            return Err(format!(
                "partition covers {total_assigned} rows, expected {}",
                table.num_rows
            ));
        }

        let c = table.num_cols;
        let wpr = table.words_per_row;
        let n_targets = table.targets.len();

        let mut cells: Vec<CellSummary> = cell_members
            .par_iter()
            .enumerate()
            .map(|(m, members)| {
                let nm = members.len();
                let inv_nm = 1.0 / (nm as f64);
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
                let exact_means: Vec<f64> = counts
                    .iter()
                    .map(|&cnt| (cnt as f64) / (nm as f64))
                    .collect();
                let means: Vec<f32> = exact_means
                    .iter()
                    .map(|&p| quant_mode.quantize(p))
                    .collect();

                let mut target_means = Vec::with_capacity(n_targets);
                let mut target_vars = Vec::with_capacity(n_targets);
                for t in 0..n_targets {
                    let mut sum = 0.0f64;
                    let mut sum_sq = 0.0f64;
                    let tv = &table.targets[t];
                    for &r in members {
                        let v = tv[r] as f64;
                        sum += v;
                        sum_sq += v * v;
                    }
                    let mu = sum * inv_nm;
                    let var = (sum_sq * inv_nm - mu * mu).max(0.0);
                    target_means.push(quant_mode.quantize(mu));
                    target_vars.push(var as f32);
                }

                let tier2 = if custom_tier2.is_none() && cell_ranks[m] > 0 {
                    build_tier2_factor_with_sparsity(
                        table,
                        members,
                        &exact_means,
                        Tier2Config {
                            max_rank: cell_ranks[m],
                            spectral_trigger: 0.0,
                        },
                        sparse_tier2,
                    )
                } else {
                    None
                };

                CellSummary {
                    id: m,
                    count: nm,
                    means,
                    target_means,
                    target_vars,
                    tier2,
                }
            })
            .collect();

        if let Some(custom_vec) = custom_tier2 {
            if custom_vec.len() != cells.len() {
                return Err(format!(
                    "custom_tier2 len {} != num cells {}",
                    custom_vec.len(),
                    cells.len()
                ));
            }
            for (cell, t2) in cells.iter_mut().zip(custom_vec.into_iter()) {
                cell.tier2 = t2;
            }
        }

        Ok(Self {
            dataset_name: table.name.clone(),
            method_name: method_name.into(),
            num_rows: table.num_rows,
            num_cols: c,
            k_min,
            quant_mode,
            subsets: table.subsets.clone(),
            columns: table.columns.clone(),
            target_meta: table.target_meta.clone(),
            cells,
        })
    }

    pub fn storage_accounting(&self, raw_bitpacked_bytes: usize, raw_byte_table_bytes: usize) -> StorageAccounting {
        let mut sizes: Vec<usize> = self.cells.iter().map(|c| c.count).collect();
        sizes.sort_unstable();
        let m = sizes.len();
        let min_cell_size = sizes.first().copied().unwrap_or(0);
        let max_cell_size = sizes.last().copied().unwrap_or(0);
        let median_cell_size = if m == 0 { 0 } else { sizes[m / 2] };
        let mean_cell_size = if m == 0 {
            0.0
        } else {
            self.num_rows as f64 / m as f64
        };

        let mut pure_entries = 0usize;
        let total_entries = m * self.num_cols;
        let mut tier2_cells = 0usize;
        let mut tier2_factor_bytes = 0usize;
        for cell in &self.cells {
            for &p in &cell.means {
                if p == 0.0 || p == 1.0 {
                    pure_entries += 1;
                }
            }
            if let Some(ref t2) = cell.tier2 {
                tier2_cells += 1;
                tier2_factor_bytes += t2.compressed_bytes();
            }
        }
        let frac_entries = total_entries - pure_entries;
        let pure_entry_fraction = if total_entries == 0 {
            0.0
        } else {
            pure_entries as f64 / total_entries as f64
        };

        let bits_per_entry: usize = match self.quant_mode {
            QuantMode::ExactF32 => 32,
            QuantMode::DyadicBits(b) => b as usize,
        };
        let header_per_cell = 8 + self.target_meta.len() * 8;
        let tier1_dense_bytes =
            m * header_per_cell + (total_entries * bits_per_entry).div_ceil(8);
        // Pure-aware encoding: 2-bit tag per entry (00=zero, 01=one, 10=fractional) + b bits only for fractional entries.
        let tier1_pure_compressed_bytes =
            m * header_per_cell + (total_entries * 2 + frac_entries * bits_per_entry).div_ceil(8);

        let total_compressed_bytes = tier1_pure_compressed_bytes + tier2_factor_bytes;
        let ratio_vs_bitpacked = raw_bitpacked_bytes as f64 / total_compressed_bytes.max(1) as f64;
        let ratio_vs_byte_table = raw_byte_table_bytes as f64 / total_compressed_bytes.max(1) as f64;

        StorageAccounting {
            raw_bitpacked_bytes,
            raw_byte_table_bytes,
            num_cells: m,
            min_cell_size,
            median_cell_size,
            max_cell_size,
            mean_cell_size,
            pure_entry_fraction,
            tier1_dense_bytes,
            tier1_pure_compressed_bytes,
            tier2_cells,
            tier2_factor_bytes,
            total_compressed_bytes,
            ratio_vs_bitpacked,
            ratio_vs_byte_table,
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(CELL_MAGIC)
            .map_err(|e| format!("write magic: {e}"))?;
        let payload = serde_json::to_vec(self).map_err(|e| format!("serialize cells: {e}"))?;
        w.write_all(&(payload.len() as u64).to_le_bytes())
            .map_err(|e| format!("write len: {e}"))?;
        w.write_all(&payload)
            .map_err(|e| format!("write payload: {e}"))?;
        w.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        if &magic != CELL_MAGIC {
            return Err(format!("invalid .cells magic in {}", path.display()));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf)
            .map_err(|e| format!("read len: {e}"))?;
        let len = u64::from_le_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len];
        r.read_exact(&mut payload)
            .map_err(|e| format!("read payload: {e}"))?;
        let mut ct: CellTable =
            serde_json::from_slice(&payload).map_err(|e| format!("parse cells: {e}"))?;
        let c = ct.num_cols;
        for cell in &mut ct.cells {
            if let Some(ref mut t2) = cell.tier2 {
                t2.rebuild_f32(c);
            }
        }
        Ok(ct)
    }
}

/// Package an arbitrary PSD-sound exact centered factor `u_exact` (`rank * num_cols`, row-major)
/// into a quantized `Tier2CellFactor`, supporting both dense and pure-aware sparse encoding.
pub fn quantize_tier2_from_u_exact(
    exact_means: &[f64],
    rank: usize,
    u_exact: &[f64],
    tail_est: f64,
    tail_ub: f64,
    sparse_tier2: bool,
) -> Option<Tier2CellFactor> {
    if rank == 0 {
        return None;
    }
    let c = exact_means.len();
    assert_eq!(u_exact.len(), rank * c);
    let col_vars: Vec<f64> = exact_means.iter().map(|&p| p * (1.0 - p)).collect();

    let active_cols: Option<Vec<u32>> = if sparse_tier2 {
        let cols: Vec<u32> = (0..c)
            .filter(|&col| exact_means[col] > 1e-12 && exact_means[col] < 1.0 - 1e-12)
            .map(|col| col as u32)
            .collect();
        if cols.is_empty() {
            return None;
        }
        Some(cols)
    } else {
        None
    };

    let width = active_cols.as_ref().map(|v| v.len()).unwrap_or(c);
    let mut scales = vec![0.0f32; rank];
    let mut factors_i8 = vec![0i8; rank * width];
    let mut factors_f32 = vec![0.0f32; rank * c];

    let mut u_frob_sq = 0.0f64;
    let mut du_frob_sq = 0.0f64;
    for k in 0..rank {
        let row = &u_exact[k * c..(k + 1) * c];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let scale = if max_abs > 0.0 {
            (max_abs / 127.0) as f32
        } else {
            1.0f32
        };
        scales[k] = scale;
        match active_cols {
            Some(ref cols) => {
                for (pos, &col_u32) in cols.iter().enumerate() {
                    let col = col_u32 as usize;
                    let exact_v = row[col];
                    let q = if max_abs > 0.0 {
                        (exact_v / (scale as f64)).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0i8
                    };
                    let dq = (q as f32) * scale;
                    factors_i8[k * width + pos] = q;
                    factors_f32[k * c + col] = dq;
                    let diff = (dq as f64) - exact_v;
                    u_frob_sq += exact_v * exact_v;
                    du_frob_sq += diff * diff;
                }
            }
            None => {
                for col in 0..c {
                    let exact_v = row[col];
                    let q = if max_abs > 0.0 {
                        (exact_v / (scale as f64)).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0i8
                    };
                    let dq = (q as f32) * scale;
                    factors_i8[k * c + col] = q;
                    factors_f32[k * c + col] = dq;
                    let diff = (dq as f64) - exact_v;
                    u_frob_sq += exact_v * exact_v;
                    du_frob_sq += diff * diff;
                }
            }
        }
    }

    let mut residual_col_var = vec![0.0f32; c];
    let mut u_norm = vec![0.0f32; c];
    let mut u_quant_err = vec![0.0f32; c];
    for col in 0..c {
        let mut norm_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        for k in 0..rank {
            let exact_v = u_exact[k * c + col];
            let dq = factors_f32[k * c + col] as f64;
            norm_sq += exact_v * exact_v;
            err_sq += (dq - exact_v) * (dq - exact_v);
        }
        residual_col_var[col] = (col_vars[col] - norm_sq).max(0.0) as f32;
        u_norm[col] = norm_sq.sqrt() as f32;
        u_quant_err[col] = err_sq.sqrt() as f32;
    }

    let quant_spectral_slack = 2.0 * u_frob_sq.sqrt() * du_frob_sq.sqrt() + du_frob_sq;

    Some(Tier2CellFactor {
        rank,
        scales,
        factors_i8,
        active_cols,
        factors_f32,
        residual_col_var,
        u_norm,
        u_quant_err,
        tail_eigenvalue_ub: tail_ub,
        tail_eigenvalue_est: tail_est,
        quant_spectral_slack,
    })
}

/// Build an exact PSD-sound Tier 2 centered covariance factor for a single cell (dense format).
fn build_tier2_factor(
    table: &BitTable,
    members: &[usize],
    exact_means: &[f64],
    cfg: Tier2Config,
) -> Option<Tier2CellFactor> {
    build_tier2_factor_with_sparsity(table, members, exact_means, cfg, false)
}

/// Build an exact PSD-sound Tier 2 centered covariance factor for a single cell.
/// Uses exact `n_m x n_m` row-Gram Jacobi eigendecomposition when `n_m <= 260` (typical at k_min=100),
/// and orthonormalized subspace projection `Q_W` (still guaranteeing `R_m = Sigma_m - U_m U_m^T >= 0`!)
/// when `n_m > 260`.
fn build_tier2_factor_with_sparsity(
    table: &BitTable,
    members: &[usize],
    exact_means: &[f64],
    cfg: Tier2Config,
    sparse_tier2: bool,
) -> Option<Tier2CellFactor> {
    let nm = members.len();
    let c = table.num_cols;
    let wpr = table.words_per_row;
    let inv_nm = 1.0 / (nm as f64);

    // Quick total variance check: if total cell variance is already below trigger, skip Tier 2.
    let col_vars: Vec<f64> = exact_means.iter().map(|&p| p * (1.0 - p)).collect();
    let total_cell_var: f64 = col_vars.iter().sum();
    if total_cell_var <= cfg.spectral_trigger {
        return None;
    }

    let max_r = cfg.max_rank.min(nm.saturating_sub(1)).min(c);
    if max_r == 0 {
        return None;
    }

    let (rank, u_exact, tail_est, tail_ub) = if nm <= 260 {
        // Exact row Gram matrix K_m[a, b] = (1/n_m) * (x_a - mu) . (x_b - mu)
        // = (1/n_m) * (popcount(x_a & x_b) - row_dot_mu[a] - row_dot_mu[b] + ||mu||^2)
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

        let (evals, evecs) = jacobi_symmetric_eigen(&gram, nm);
        if evals[0] <= cfg.spectral_trigger {
            return None;
        }
        // Choose minimal rank up to max_r that brings lambda_{r+1} <= spectral_trigger (or max_r if trigger==0).
        let mut chosen_r = max_r;
        if cfg.spectral_trigger > 0.0 {
            chosen_r = 1;
            while chosen_r < max_r && evals[chosen_r] > cfg.spectral_trigger {
                chosen_r += 1;
            }
        }
        // Keep only positive eigenvalues.
        while chosen_r > 0 && evals[chosen_r - 1] <= 1e-12 {
            chosen_r -= 1;
        }
        if chosen_r == 0 {
            return None;
        }

        // Exact factor U_m = (1 / sqrt(n_m)) * X_tilde^T * Q_W, where Q_W[:, k] = evecs[:, k].
        // Verify: U_m U_m^T = (1/n_m) X_tilde^T Q_W Q_W^T X_tilde = sum_{k=0}^{r-1} lambda_k v_k v_k^T!
        let sqrt_inv_nm = inv_nm.sqrt();
        let mut u_mat = vec![0.0f64; chosen_r * c];
        let mut sum_q = vec![0.0f64; chosen_r];
        for k in 0..chosen_r {
            for a in 0..nm {
                sum_q[k] += evecs[a * nm + k];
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
                        for k in 0..chosen_r {
                            u_mat[k * c + col] += evecs[a * nm + k];
                        }
                    }
                    word &= word - 1;
                }
            }
        }
        for k in 0..chosen_r {
            let sq = sum_q[k];
            for col in 0..c {
                u_mat[k * c + col] = (u_mat[k * c + col] - exact_means[col] * sq) * sqrt_inv_nm;
            }
        }
        let tail = evals.get(chosen_r).copied().unwrap_or(0.0).max(0.0);
        (chosen_r, u_mat, tail, tail)
    } else {
        // Large cell (nm > 260): subspace iteration on X_tilde to get orthonormal Q_W in R^{nm x r}.
        // Setting U_m = (1/sqrt(nm)) X_tilde^T Q_W guarantees R_m = Sigma_m - U_m U_m^T >= 0 identically.
        let r_work = (max_r + 2).min(nm - 1).min(c);
        let mut v_mat = vec![0.0f64; c * r_work];
        // Deterministic initialization seeded by top-variance columns.
        let mut col_order: Vec<usize> = (0..c).collect();
        col_order.sort_by(|&a, &b| col_vars[b].partial_cmp(&col_vars[a]).unwrap());
        for k in 0..r_work {
            v_mat[col_order[k] * r_work + k] = 1.0;
        }

        let mut qw = vec![0.0f64; nm * r_work];
        let mut active_r = r_work;
        for _ in 0..4 {
            // qw = X_tilde * v_mat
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
                return None;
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
            // v_mat = X_tilde^T * qw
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
                return None;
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

        // Exact factor from orthonormal qw: U_full = (1/sqrt(nm)) X_tilde^T qw (size C x active_r).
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

        // Diagonalize tiny active_r x active_r Gram matrix U_full^T U_full to sort by descending eigenvalue.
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
        let (evals, evecs) = jacobi_symmetric_eigen(&g_small, active_r);
        let chosen_r = max_r.min(active_r);
        let mut u_mat = vec![0.0f64; chosen_r * c];
        for col in 0..c {
            for k in 0..chosen_r {
                let mut acc = 0.0f64;
                for b in 0..active_r {
                    acc += u_full[col * active_r + b] * evecs[b * active_r + k];
                }
                u_mat[k * c + col] = acc;
            }
        }
        let captured_trace: f64 = evals.iter().take(chosen_r).map(|&e| e.max(0.0)).sum();
        let residual_trace = (total_cell_var - captured_trace).max(0.0);
        let tail_est = evals.get(chosen_r).copied().unwrap_or(0.0).max(0.0);
        // Trace of PSD residual R_m is an unconditional upper bound on lambda_max(R_m).
        (chosen_r, u_mat, tail_est, residual_trace)
    };

    quantize_tier2_from_u_exact(exact_means, rank, &u_exact, tail_est, tail_ub, sparse_tier2)
}
