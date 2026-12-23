use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 8] = b"CPKBIN01";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsetMeta {
    pub id: usize,
    pub name: String,
    pub description: String,
    pub col_start: usize,
    pub col_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnMeta {
    pub id: usize,
    pub name: String,
    pub subset_id: usize,
    pub raw_attribute: String,
    pub raw_value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetMeta {
    pub id: usize,
    pub name: String,
    pub min_val: f64,
    pub max_val: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinHeader {
    name: String,
    num_rows: usize,
    num_cols: usize,
    words_per_row: usize,
    columns: Vec<ColumnMeta>,
    subsets: Vec<SubsetMeta>,
    excluded_identifiers: Vec<String>,
    target_meta: Vec<TargetMeta>,
}

/// Bit-packed row-major binary attribute table with optional normalized continuous targets.
#[derive(Debug, Clone)]
pub struct BitTable {
    pub name: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub words_per_row: usize,
    pub words: Vec<u64>,
    pub columns: Vec<ColumnMeta>,
    pub subsets: Vec<SubsetMeta>,
    pub excluded_identifiers: Vec<String>,
    pub target_meta: Vec<TargetMeta>,
    pub targets: Vec<Vec<f32>>,
}

impl BitTable {
    pub fn new(
        name: impl Into<String>,
        num_rows: usize,
        columns: Vec<ColumnMeta>,
        subsets: Vec<SubsetMeta>,
        excluded_identifiers: Vec<String>,
        target_meta: Vec<TargetMeta>,
    ) -> Self {
        let num_cols = columns.len();
        let words_per_row = num_cols.div_ceil(64);
        let words = vec![0u64; num_rows * words_per_row];
        let targets = target_meta.iter().map(|_| vec![0.0f32; num_rows]).collect();
        Self {
            name: name.into(),
            num_rows,
            num_cols,
            words_per_row,
            words,
            columns,
            subsets,
            excluded_identifiers,
            target_meta,
            targets,
        }
    }

    #[inline]
    pub fn row_words(&self, row: usize) -> &[u64] {
        let start = row * self.words_per_row;
        &self.words[start..start + self.words_per_row]
    }

    #[inline]
    pub fn row_words_mut(&mut self, row: usize) -> &mut [u64] {
        let start = row * self.words_per_row;
        &mut self.words[start..start + self.words_per_row]
    }

    #[inline]
    pub fn get_bit(&self, row: usize, col: usize) -> bool {
        let w = self.words[row * self.words_per_row + (col >> 6)];
        ((w >> (col & 63)) & 1) != 0
    }

    #[inline]
    pub fn set_bit(&mut self, row: usize, col: usize) {
        let idx = row * self.words_per_row + (col >> 6);
        self.words[idx] |= 1u64 << (col & 63);
    }

    pub fn subset_range(&self, subset_id: usize) -> Range<usize> {
        let s = &self.subsets[subset_id];
        s.col_start..s.col_end
    }

    /// Raw bit-packed size in bytes (attribute bits + continuous targets).
    pub fn raw_bitpacked_bytes(&self) -> usize {
        let bit_bytes = self.words.len() * std::mem::size_of::<u64>();
        let target_bytes: usize = self
            .targets
            .iter()
            .map(|t| t.len() * std::mem::size_of::<f32>())
            .sum();
        bit_bytes + target_bytes
    }

    /// Equivalent dense 1-byte-per-entry tabular size (e.g., uncompressed uint8 matrix).
    pub fn raw_byte_table_bytes(&self) -> usize {
        self.num_rows * self.num_cols
            + self
                .targets
                .iter()
                .map(|t| t.len() * std::mem::size_of::<f32>())
                .sum::<usize>()
    }

    /// Compute exact per-column marginal means in parallel.
    pub fn col_means(&self) -> Vec<f64> {
        let counts = self.col_counts();
        let inv_n = 1.0 / (self.num_rows.max(1) as f64);
        counts.into_iter().map(|c| (c as f64) * inv_n).collect()
    }

    /// Compute exact per-column positive counts in parallel.
    pub fn col_counts(&self) -> Vec<u64> {
        let c = self.num_cols;
        let wpr = self.words_per_row;
        let chunk_rows = 4096usize;
        let num_chunks = self.num_rows.div_ceil(chunk_rows);

        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let r_start = chunk_idx * chunk_rows;
                let r_end = ((chunk_idx + 1) * chunk_rows).min(self.num_rows);
                let mut local = vec![0u64; c];
                for r in r_start..r_end {
                    let base = r * wpr;
                    for w_idx in 0..wpr {
                        let mut word = self.words[base + w_idx];
                        let col_base = w_idx << 6;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let col = col_base + tz;
                            if col < c {
                                local[col] += 1;
                            }
                            word &= word - 1;
                        }
                    }
                }
                local
            })
            .reduce(
                || vec![0u64; c],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            )
    }

    /// Exact total binary variance sum_c p_c (1 - p_c).
    pub fn total_variance(&self) -> f64 {
        self.col_means().into_iter().map(|p| p * (1.0 - p)).sum()
    }

    /// Save table in fast binary `.cpkbin` format.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        let file =
            File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let header = BinHeader {
            name: self.name.clone(),
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            words_per_row: self.words_per_row,
            columns: self.columns.clone(),
            subsets: self.subsets.clone(),
            excluded_identifiers: self.excluded_identifiers.clone(),
            target_meta: self.target_meta.clone(),
        };
        let header_bytes =
            serde_json::to_vec(&header).map_err(|e| format!("serialize header: {e}"))?;
        w.write_all(MAGIC).map_err(|e| format!("write magic: {e}"))?;
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("write header len: {e}"))?;
        w.write_all(&header_bytes)
            .map_err(|e| format!("write header: {e}"))?;

        let mut buf = Vec::with_capacity(65536 * 8);
        for chunk in self.words.chunks(65536) {
            buf.clear();
            for &word in chunk {
                buf.extend_from_slice(&word.to_le_bytes());
            }
            w.write_all(&buf).map_err(|e| format!("write words: {e}"))?;
        }
        for target in &self.targets {
            for chunk in target.chunks(65536) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&buf)
                    .map_err(|e| format!("write target: {e}"))?;
            }
        }
        w.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(())
    }

    /// Load table from `.cpkbin` format.
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        if &magic != MAGIC {
            return Err(format!("invalid .cpkbin magic in {}", path.display()));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        r.read_exact(&mut header_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let header: BinHeader =
            serde_json::from_slice(&header_bytes).map_err(|e| format!("parse header: {e}"))?;

        let total_words = header.num_rows * header.words_per_row;
        let mut words = Vec::with_capacity(total_words);
        let mut buf = vec![0u8; 65536 * 8];
        let mut remaining = total_words;
        while remaining > 0 {
            let take = remaining.min(65536);
            let bytes = &mut buf[..take * 8];
            r.read_exact(bytes).map_err(|e| format!("read words: {e}"))?;
            for b in bytes.chunks_exact(8) {
                words.push(u64::from_le_bytes(b.try_into().unwrap()));
            }
            remaining -= take;
        }

        let mut targets = Vec::with_capacity(header.target_meta.len());
        let mut fbuf = vec![0u8; 65536 * 4];
        for _ in 0..header.target_meta.len() {
            let mut tv = Vec::with_capacity(header.num_rows);
            let mut rem = header.num_rows;
            while rem > 0 {
                let take = rem.min(65536);
                let bytes = &mut fbuf[..take * 4];
                r.read_exact(bytes)
                    .map_err(|e| format!("read target: {e}"))?;
                for b in bytes.chunks_exact(4) {
                    tv.push(f32::from_le_bytes(b.try_into().unwrap()));
                }
                rem -= take;
            }
            targets.push(tv);
        }

        Ok(Self {
            name: header.name,
            num_rows: header.num_rows,
            num_cols: header.num_cols,
            words_per_row: header.words_per_row,
            words,
            columns: header.columns,
            subsets: header.subsets,
            excluded_identifiers: header.excluded_identifiers,
            target_meta: header.target_meta,
            targets,
        })
    }
}
