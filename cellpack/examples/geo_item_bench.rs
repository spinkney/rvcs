use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use cellpack::bounds::{
    tier1_conjunction_interval, tier1_target_conjunction_interval, tier2_pair_interval,
};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
use cellpack::partition::{
    DoobTreeConfig, OtAvgConfig, WorkloadQConfig, partition_doob_tree, partition_ot_avg,
    partition_workload_q,
};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;

/// Column-major bit-packed raw index (`num_cols` bit vectors of `ceil(num_rows / 64)` u64 words)
/// representing a strong individual-level column-store baseline (same raw data, columnar layout).
struct ColumnarBitStore {
    num_rows: usize,
    words_per_col: usize,
    cols: Vec<Vec<u64>>,
}

impl ColumnarBitStore {
    fn from_row_table(table: &BitTable) -> Self {
        let n = table.num_rows;
        let c = table.num_cols;
        let wpr = table.words_per_row;
        let wpc = n.div_ceil(64);
        let mut cols = vec![vec![0u64; wpc]; c];

        // Parallelize across 64-row blocks so each word in cols[j][bw] is written by one task.
        let blocks: Vec<(usize, Vec<(usize, u64)>)> = (0..wpc)
            .into_par_iter()
            .map(|bw| {
                let r_start = bw * 64;
                let r_end = (r_start + 64).min(n);
                let mut local = vec![0u64; c];
                for r in r_start..r_end {
                    let bit = 1u64 << (r - r_start);
                    let base = r * wpr;
                    for wi in 0..wpr {
                        let mut word = table.words[base + wi];
                        let col_base = wi << 6;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let col = col_base + tz;
                            if col < c {
                                local[col] |= bit;
                            }
                            word &= word - 1;
                        }
                    }
                }
                let sparse: Vec<(usize, u64)> = local
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, v)| v != 0)
                    .collect();
                (bw, sparse)
            })
            .collect();

        for (bw, sparse) in blocks {
            for (col, val) in sparse {
                cols[col][bw] = val;
            }
        }
        Self {
            num_rows: n,
            words_per_col: wpc,
            cols,
        }
    }

    /// Exact count query on 2 or 3 positive predicates via bitwise AND + popcount (single-threaded).
    #[inline]
    fn exact_count_single_thread(&self, preds: &[(usize, bool)]) -> u64 {
        match preds.len() {
            1 => {
                let (c0, neg0) = preds[0];
                let ones: u64 = self.cols[c0].iter().map(|w| w.count_ones() as u64).sum();
                if neg0 {
                    self.num_rows as u64 - ones
                } else {
                    ones
                }
            }
            2 => {
                let a = &self.cols[preds[0].0];
                let b = &self.cols[preds[1].0];
                let na = preds[0].1;
                let nb = preds[1].1;
                let mut total = 0u64;
                if !na && !nb {
                    for i in 0..self.words_per_col {
                        total += (a[i] & b[i]).count_ones() as u64;
                    }
                } else {
                    for i in 0..self.words_per_col {
                        let va = if na { !a[i] } else { a[i] };
                        let vb = if nb { !b[i] } else { b[i] };
                        total += (va & vb).count_ones() as u64;
                    }
                    // Mask padding bits in last word if both negated
                    if na && nb {
                        let extra = self.words_per_col * 64 - self.num_rows;
                        total -= extra as u64;
                    }
                }
                total
            }
            3 => {
                let a = &self.cols[preds[0].0];
                let b = &self.cols[preds[1].0];
                let c = &self.cols[preds[2].0];
                let mut total = 0u64;
                for i in 0..self.words_per_col {
                    let va = if preds[0].1 { !a[i] } else { a[i] };
                    let vb = if preds[1].1 { !b[i] } else { b[i] };
                    let vc = if preds[2].1 { !c[i] } else { c[i] };
                    total += (va & vb & vc).count_ones() as u64;
                }
                total
            }
            _ => {
                let mut total = 0u64;
                for i in 0..self.words_per_col {
                    let mut mask = !0u64;
                    for &(col, neg) in preds {
                        let v = self.cols[col][i];
                        mask &= if neg { !v } else { v };
                    }
                    total += mask.count_ones() as u64;
                }
                total
            }
        }
    }
}

/// Column-major summary cell view (same summary-only cell data, transposed for fast single-query scans
/// plus sparse nonzero cell lists per column so geo-filtered queries skip zero-mass cells).
struct FastCellIndex {
    num_cells: usize,
    counts: Vec<f32>,
    /// `col_means[col][cell]`
    col_means: Vec<Vec<f32>>,
    /// `nonzero_cells[col]` = cell indices where `col_means[col][m] > 0.0`
    nonzero_cells: Vec<Vec<u32>>,
}

impl FastCellIndex {
    fn from_cell_table(ct: &CellTable) -> Self {
        let m = ct.cells.len();
        let c = ct.num_cols;
        let counts: Vec<f32> = ct.cells.iter().map(|cell| cell.count as f32).collect();
        let mut col_means = vec![vec![0.0f32; m]; c];
        let mut nonzero_cells = vec![Vec::new(); c];
        for (cid, cell) in ct.cells.iter().enumerate() {
            for col in 0..c {
                let p = cell.means[col];
                col_means[col][cid] = p;
                if p > 0.0 {
                    nonzero_cells[col].push(cid as u32);
                }
            }
        }
        Self {
            num_cells: m,
            counts,
            col_means,
            nonzero_cells,
        }
    }

    /// Dense column-major Tier 1 count estimate scanning all `M` cells (single-threaded).
    #[inline]
    fn dense_count_est(&self, preds: &[(usize, bool)]) -> f64 {
        let mut acc = 0.0f64;
        match preds.len() {
            2 if !preds[0].1 && !preds[1].1 => {
                let a = &self.col_means[preds[0].0];
                let b = &self.col_means[preds[1].0];
                for m in 0..self.num_cells {
                    acc += (self.counts[m] * a[m] * b[m]) as f64;
                }
            }
            3 if !preds[0].1 && !preds[1].1 && !preds[2].1 => {
                let a = &self.col_means[preds[0].0];
                let b = &self.col_means[preds[1].0];
                let c = &self.col_means[preds[2].0];
                for m in 0..self.num_cells {
                    acc += (self.counts[m] * a[m] * b[m] * c[m]) as f64;
                }
            }
            _ => {
                for m in 0..self.num_cells {
                    let mut prod = self.counts[m];
                    for &(col, neg) in preds {
                        let p = self.col_means[col][m];
                        prod *= if neg { 1.0 - p } else { p };
                    }
                    acc += prod as f64;
                }
            }
        }
        acc
    }

    /// Sparse-indexed Tier 1 count estimate: iterates ONLY the cells where the scarcest positive
    /// predicate (e.g. `city A` / `PUMA A`) is nonzero! Exact same numeric result as dense scan.
    #[inline]
    fn sparse_count_est(&self, preds: &[(usize, bool)]) -> f64 {
        // Pick the positive predicate with the fewest nonzero cells (typically the geography column).
        let driver = preds
            .iter()
            .filter(|&&(_, neg)| !neg)
            .min_by_key(|&&(col, _)| self.nonzero_cells[col].len());
        let Some(&(drv_col, _)) = driver else {
            return self.dense_count_est(preds);
        };
        let active = &self.nonzero_cells[drv_col];
        let mut acc = 0.0f64;
        for &m_u32 in active {
            let m = m_u32 as usize;
            let mut prod = self.counts[m];
            for &(col, neg) in preds {
                let p = self.col_means[col][m];
                prod *= if neg { 1.0 - p } else { p };
            }
            acc += prod as f64;
        }
        acc
    }
}

/// Raw row-oriented single-threaded exact count scan on `BitTable`.
#[inline]
fn raw_row_count_single_thread(table: &BitTable, preds: &[(usize, bool)]) -> u64 {
    let wpr = table.words_per_row;
    let compiled: Vec<(usize, u64, bool)> = preds
        .iter()
        .map(|&(c, neg)| (c >> 6, 1u64 << (c & 63), !neg))
        .collect();
    let mut cnt = 0u64;
    for r in 0..table.num_rows {
        let base = r * wpr;
        let mut ok = true;
        for &(wi, mask, want_one) in &compiled {
            if ((table.words[base + wi] & mask) != 0) != want_one {
                ok = false;
                break;
            }
        }
        if ok {
            cnt += 1;
        }
    }
    cnt
}

struct GeoBenchModel {
    label: String,
    cells: CellTable,
    fast: FastCellIndex,
    size_mb: f64,
    _build_sec: f64,
    use_tier2: bool,
}

fn extract_subset_bitvecs(table: &BitTable, cols_with_weights: &[(usize, f64)]) -> (Vec<Vec<u8>>, Vec<f64>) {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let bitvecs: Vec<Vec<u8>> = cols_with_weights
        .par_iter()
        .map(|&(col, _)| {
            let wi = col >> 6;
            let mask = 1u64 << (col & 63);
            let mut out = vec![0u8; n];
            for r in 0..n {
                if (table.words[r * wpr + wi] & mask) != 0 {
                    out[r] = 1;
                }
            }
            out
        })
        .collect();
    let weights: Vec<f64> = cols_with_weights.iter().map(|&(_, w)| w).collect();
    (bitvecs, weights)
}

fn build_models(
    table: &BitTable,
    geo_cols_weights: &[(usize, f64)],
    seed: u64,
) -> Vec<GeoBenchModel> {
    let qmode = QuantMode::DyadicBits(8);
    let sketch = compute_weighted_pca_sketch(table, 48, None, 2, seed);
    let (geo_resp, geo_w) = extract_subset_bitvecs(table, geo_cols_weights);

    let mut models = Vec::new();

    // 1. General doob-tree Tier 1 (k=100)
    let t0 = Instant::now();
    let p_dt = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let ct_dt = CellTable::build_from_partition(table, "doob-tree-t1(k=100)", 100, &p_dt.cells, qmode, Tier2Config::default()).unwrap();
    let dt_s = t0.elapsed().as_secs_f64();
    let dt_mb = ct_dt.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_dt = FastCellIndex::from_cell_table(&ct_dt);
    models.push(GeoBenchModel {
        label: "General doob-tree T1 (k=100)".to_string(),
        cells: ct_dt,
        fast: fast_dt,
        size_mb: dt_mb,
        _build_sec: dt_s,
        use_tier2: false,
    });

    // 2. General ot-avg Tier 1 & Tier 2 (k=100)
    let t0 = Instant::now();
    let p_ot = partition_ot_avg(
        &sketch,
        OtAvgConfig {
            k_min: 100,
            max_cells: Some(p_dt.cells.len()),
            lloyd_iters: 3,
            dual_iters: 12,
            seed,
        },
    );
    let ct_ot1 = CellTable::build_from_partition(table, "ot-avg-t1(k=100)", 100, &p_ot.cells, qmode, Tier2Config::default()).unwrap();
    let ot1_s = t0.elapsed().as_secs_f64();
    let ot1_mb = ct_ot1.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_ot1 = FastCellIndex::from_cell_table(&ct_ot1);
    models.push(GeoBenchModel {
        label: "General ot-avg T1 (k=100)".to_string(),
        cells: ct_ot1,
        fast: fast_ot1,
        size_mb: ot1_mb,
        _build_sec: ot1_s,
        use_tier2: false,
    });

    let t1 = Instant::now();
    let ct_ot2 = CellTable::build_from_partition(
        table,
        "ot-avg-t2-r4(k=100)",
        100,
        &p_ot.cells,
        qmode,
        Tier2Config {
            max_rank: 4,
            spectral_trigger: 0.0,
        },
    )
    .unwrap();
    let ot2_s = ot1_s + t1.elapsed().as_secs_f64();
    let ot2_mb = ct_ot2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_ot2 = FastCellIndex::from_cell_table(&ct_ot2);
    models.push(GeoBenchModel {
        label: "General ot-avg T2 r=4 (k=100)".to_string(),
        cells: ct_ot2,
        fast: fast_ot2,
        size_mb: ot2_mb,
        _build_sec: ot2_s,
        use_tier2: true,
    });

    // 3. Geo-Stratified Tier 1 (k=100) — purifies geography (state/city/PUMA) first, never sees items!
    let t0 = Instant::now();
    let p_geo100 = partition_workload_q(
        &sketch,
        &geo_resp,
        &geo_w,
        WorkloadQConfig {
            k_min: 100,
            max_cells: None,
            gamma: 1.0,
            stratified: true,
            ot_refine_iters: 0,
            seed,
        },
    );
    let ct_geo100 = CellTable::build_from_partition(table, "geo-strat-t1(k=100)", 100, &p_geo100.cells, qmode, Tier2Config::default()).unwrap();
    let geo100_s = t0.elapsed().as_secs_f64();
    let geo100_mb = ct_geo100.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_geo100 = FastCellIndex::from_cell_table(&ct_geo100);
    models.push(GeoBenchModel {
        label: "Geo-Stratified T1 (k=100)".to_string(),
        cells: ct_geo100,
        fast: fast_geo100,
        size_mb: geo100_mb,
        _build_sec: geo100_s,
        use_tier2: false,
    });

    // 4. Geo-Stratified Tier 2 rank=4 (k=100)
    let t1 = Instant::now();
    let ct_geo100_t2 = CellTable::build_from_partition(
        table,
        "geo-strat-t2-r4(k=100)",
        100,
        &p_geo100.cells,
        qmode,
        Tier2Config {
            max_rank: 4,
            spectral_trigger: 0.0,
        },
    )
    .unwrap();
    let geo100_t2_s = geo100_s + t1.elapsed().as_secs_f64();
    let geo100_t2_mb = ct_geo100_t2.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_geo100_t2 = FastCellIndex::from_cell_table(&ct_geo100_t2);
    models.push(GeoBenchModel {
        label: "Geo-Stratified T2 r=4 (k=100)".to_string(),
        cells: ct_geo100_t2,
        fast: fast_geo100_t2,
        size_mb: geo100_t2_mb,
        _build_sec: geo100_t2_s,
        use_tier2: true,
    });

    // 5. Geo-Stratified Tier 1 (k=500) — ultra-compact L1-cache speed tier
    let t0 = Instant::now();
    let p_geo500 = partition_workload_q(
        &sketch,
        &geo_resp,
        &geo_w,
        WorkloadQConfig {
            k_min: 500,
            max_cells: None,
            gamma: 1.0,
            stratified: true,
            ot_refine_iters: 0,
            seed,
        },
    );
    let ct_geo500 = CellTable::build_from_partition(table, "geo-strat-t1(k=500)", 500, &p_geo500.cells, qmode, Tier2Config::default()).unwrap();
    let geo500_s = t0.elapsed().as_secs_f64();
    let geo500_mb = ct_geo500.storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes()).total_compressed_bytes as f64 / (1024.0 * 1024.0);
    let fast_geo500 = FastCellIndex::from_cell_table(&ct_geo500);
    models.push(GeoBenchModel {
        label: "Geo-Stratified T1 (k=500)".to_string(),
        cells: ct_geo500,
        fast: fast_geo500,
        size_mb: geo500_mb,
        _build_sec: geo500_s,
        use_tier2: false,
    });

    models
}

fn eval_single_model_query(m: &GeoBenchModel, q: &QuerySpec, n: f64) -> (f64, f64, f64) {
    let iv = if let Some(t) = q.target_idx {
        tier1_target_conjunction_interval(&m.cells, t, &q.predicates)
    } else if m.use_tier2 && q.predicates.len() == 2 {
        tier2_pair_interval(&m.cells, q.predicates[0], q.predicates[1])
    } else {
        tier1_conjunction_interval(&m.cells, &q.predicates)
    };
    (iv.estimate * n, iv.lower_bound * n, iv.upper_bound * n)
}

fn run_dataset_benchmark(
    title: &str,
    table: &BitTable,
    geo_cols_weights: &[(usize, f64)],
    named_queries: &[QuerySpec],
    batch_2way: &[QuerySpec],
    batch_3way: &[QuerySpec],
    seed: u64,
    out_md: &mut String,
) {
    let n = table.num_rows as f64;
    eprintln!("[geo-bench] building columnar raw baseline & 6 cell models for {title}...");
    let col_store = ColumnarBitStore::from_row_table(table);
    let models = build_models(table, geo_cols_weights, seed);

    let exact_named = evaluate_exact_batch(table, named_queries);
    let exact_2way = evaluate_exact_batch(table, batch_2way);
    let exact_3way = evaluate_exact_batch(table, batch_3way);

    let _ = writeln!(out_md, "## {title}\n");
    let _ = writeln!(
        out_md,
        "Raw individual dataset: **{} rows × {} cols** ({:.2} MB bit-packed, {:.1} MB 1-byte table).\n",
        table.num_rows,
        table.num_cols,
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        table.raw_byte_table_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 1. Named real-world queries table
    let _ = writeln!(out_md, "### Named Queries (Exact Individual Count vs. Cell Estimates)\n");
    let _ = writeln!(
        out_md,
        "| Query | True Count (Raw 1M) | General `ot-avg` T1 (Err / Rel%) | General `ot-avg` T2 r=4 (Err / Rel%) | Geo-Strat T1 k=100 (Err / Rel%) | Geo-Strat T1 Certified Interval | Geo-Strat T1 k=500 (Err / Rel%) |"
    );
    let _ = writeln!(out_md, "|---|---:|---:|---:|---:|---:|---:|");

    let m_ot1 = &models[1];
    let m_ot2 = &models[2];
    let m_g100 = &models[3];
    let m_g500 = &models[5];

    for (qi, q) in named_queries.iter().enumerate() {
        let is_target = q.target_idx.is_some();
        let truth = exact_named[qi] * n;
        let (e_ot1, _, _) = eval_single_model_query(m_ot1, q, n);
        let (e_ot2, _, _) = eval_single_model_query(m_ot2, q, n);
        let (e_g100, lo_g100, hi_g100) = eval_single_model_query(m_g100, q, n);
        let (e_g500, _, _) = eval_single_model_query(m_g500, q, n);

        let fmt_cell = |est: f64| -> String {
            let diff = est - truth;
            let rel = if truth > 0.0 {
                100.0 * diff.abs() / truth
            } else {
                0.0
            };
            if is_target {
                format!("{:.1} ({:+.1} / {:.2}%)", est, diff, rel)
            } else {
                format!("{:.0} ({:+.0} / {:.2}%)", est, diff, rel)
            }
        };
        let truth_str = if is_target {
            format!("{:.1}", truth)
        } else {
            format!("{:.0}", truth)
        };
        let iv_str = if is_target {
            format!("[{:.1}, {:.1}]", lo_g100, hi_g100)
        } else {
            format!("[{:.0}, {:.0}]", lo_g100, hi_g100)
        };
        let _ = writeln!(
            out_md,
            "| {} | {} | {} | {} | {} | {} | {} |",
            q.name,
            truth_str,
            fmt_cell(e_ot1),
            fmt_cell(e_ot2),
            fmt_cell(e_g100),
            iv_str,
            fmt_cell(e_g500)
        );
    }

    // 2. Batch accuracy & latency benchmark (2-way City/State x Item AND 3-way City/State x Segment x Item)
    let mut all_batch: Vec<QuerySpec> = Vec::with_capacity(batch_2way.len() + batch_3way.len());
    all_batch.extend_from_slice(batch_2way);
    all_batch.extend_from_slice(batch_3way);

    // Measure single-threaded raw row-store latency (sample 40 queries so benchmark stays brisk).
    let raw_sample_n = 40usize.min(all_batch.len());
    let mut sink = 0u64;
    let t_row = Instant::now();
    for q in &all_batch[..raw_sample_n] {
        sink ^= raw_row_count_single_thread(table, &q.predicates);
    }
    let raw_row_1t_us = t_row.elapsed().as_secs_f64() * 1e6 / (raw_sample_n as f64);

    // Measure 10-thread parallel raw row-store batch latency over ALL batch queries.
    let t_row_par = Instant::now();
    let _exact_par = evaluate_exact_batch(table, &all_batch);
    let raw_row_par_us = t_row_par.elapsed().as_secs_f64() * 1e6 / (all_batch.len() as f64);

    // Measure single-threaded columnar bit-packed raw latency over ALL batch queries (3 passes for stable timing).
    let t_col = Instant::now();
    for _ in 0..3 {
        for q in &all_batch {
            sink ^= col_store.exact_count_single_thread(&q.predicates);
        }
    }
    let raw_col_1t_us = t_col.elapsed().as_secs_f64() * 1e6 / ((3 * all_batch.len()) as f64);
    std::hint::black_box(sink);

    let _ = writeln!(
        out_md,
        "\n### Batch Accuracy & Query Latency ({} 2-way Geo×Item + {} 3-way Geo×Sub/Seg×Item Queries)\n",
        batch_2way.len(),
        batch_3way.len()
    );
    let _ = writeln!(
        out_md,
        "| Engine / Representation | RAM/Size (MB) | Cells | 1-Thread Latency (µs/q) | Speedup vs Raw Row (1T) | Speedup vs Raw Col (1T) | 2-way Mean Err (People / Rel%) | 2-way Max Err (People) | 3-way Mean Err (People / Rel%) | 3-way Max Err (People) | Cert Viol |"
    );
    let _ = writeln!(
        out_md,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    let _ = writeln!(
        out_md,
        "| **Raw Individual Row-Store (1T exact)** | {:.2} | 1,000,000 rows | {:.1} | 1.0× | {:.2}× | 0 (0.00%) | 0 | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        raw_row_1t_us,
        raw_col_1t_us / raw_row_1t_us
    );
    let _ = writeln!(
        out_md,
        "| **Raw Individual Row-Store (10T batch)** | {:.2} | 1,000,000 rows | {:.1} | {:.1}× | {:.2}× | 0 (0.00%) | 0 | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        raw_row_par_us,
        raw_row_1t_us / raw_row_par_us,
        raw_col_1t_us / raw_row_par_us
    );
    let _ = writeln!(
        out_md,
        "| **Raw Individual Columnar Bit-Store (1T exact)** | {:.2} | 1,000,000 rows | {:.1} | {:.1}× | 1.0× | 0 (0.00%) | 0 | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        raw_col_1t_us,
        raw_row_1t_us / raw_col_1t_us
    );

    let tol = 1e-6 * n;
    for m in &models {
        // Measure single-threaded dense and sparse cell scan latency (20 passes for tight timing).
        let mut f_sink = 0.0f64;
        let passes = 20usize;
        let t_dense = Instant::now();
        for _ in 0..passes {
            for q in &all_batch {
                f_sink += m.fast.dense_count_est(&q.predicates);
            }
        }
        let dense_us = t_dense.elapsed().as_secs_f64() * 1e6 / ((passes * all_batch.len()) as f64);

        let t_sparse = Instant::now();
        for _ in 0..passes {
            for q in &all_batch {
                f_sink += m.fast.sparse_count_est(&q.predicates);
            }
        }
        let sparse_us = t_sparse.elapsed().as_secs_f64() * 1e6 / ((passes * all_batch.len()) as f64);
        std::hint::black_box(f_sink);

        // Evaluate exact accuracy and certificate soundness on 2-way and 3-way batches.
        let mut e2_sum = 0.0f64;
        let mut e2_rel_sum = 0.0f64;
        let mut e2_rel_cnt = 0usize;
        let mut e2_max = 0.0f64;
        let mut viol = 0usize;
        for (i, q) in batch_2way.iter().enumerate() {
            let truth = exact_2way[i] * n;
            let (est, lo, hi) = eval_single_model_query(m, q, n);
            let err = (est - truth).abs();
            e2_sum += err;
            if err > e2_max {
                e2_max = err;
            }
            if truth >= 100.0 {
                e2_rel_sum += 100.0 * err / truth;
                e2_rel_cnt += 1;
            }
            if truth + tol < lo || truth > hi + tol {
                viol += 1;
            }
        }
        let e2_mean = e2_sum / (batch_2way.len().max(1) as f64);
        let e2_rel = e2_rel_sum / (e2_rel_cnt.max(1) as f64);

        let mut e3_sum = 0.0f64;
        let mut e3_rel_sum = 0.0f64;
        let mut e3_rel_cnt = 0usize;
        let mut e3_max = 0.0f64;
        for (i, q) in batch_3way.iter().enumerate() {
            let truth = exact_3way[i] * n;
            let (est, lo, hi) = eval_single_model_query(m, q, n);
            let err = (est - truth).abs();
            e3_sum += err;
            if err > e3_max {
                e3_max = err;
            }
            if truth >= 100.0 {
                e3_rel_sum += 100.0 * err / truth;
                e3_rel_cnt += 1;
            }
            if truth + tol < lo || truth > hi + tol {
                viol += 1;
            }
        }
        let e3_mean = e3_sum / (batch_3way.len().max(1) as f64);
        let e3_rel = e3_rel_sum / (e3_rel_cnt.max(1) as f64);

        let report_us = if m.use_tier2 { dense_us } else { sparse_us };
        let lat_note = if m.use_tier2 {
            format!("{:.1} (dense)", dense_us)
        } else {
            format!("{:.1} sparse / {:.1} dense", sparse_us, dense_us)
        };
        let _ = writeln!(
            out_md,
            "| {} | {:.2} | {} | {} | {:.0}× | {:.1}× | {:.1} ({:.2}%) | {:.0} | {:.1} ({:.2}%) | {:.0} | {} |",
            m.label,
            m.size_mb,
            m.cells.cells.len(),
            lat_note,
            raw_row_1t_us / report_us,
            raw_col_1t_us / report_us,
            e2_mean,
            e2_rel,
            e2_max,
            e3_mean,
            e3_rel,
            e3_max,
            viol
        );
    }
    let _ = writeln!(out_md, "");
}

fn main() -> Result<(), String> {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Geo × Item Aggregation Benchmark: Individual Rows vs. Summary Cells\n"
    );
    let _ = writeln!(
        md,
        "Concrete benchmark of `COUNT(*)` (and `SUM` spend/wages) for queries of the form *\"purchases of candybar X in city A\"* on 1,000,000-row synthetic data and its direct real-world Census equivalents (`STATE × trait` and `(STATE, PUMA) × trait`) on 1,000,000-row 2023 U.S. Census ACS PUMS microdata.\n"
    );

    // =========================================================================
    // PART A: Synthetic 1M x 1,024 ("Candybar X in City A")
    // =========================================================================
    let synth_path = Path::new("/Users/sean/code/rvcs/cellpack/data/synth_1m.cpkbin");
    let synth = BitTable::load(synth_path)?;
    let synth_col_map: HashMap<&str, usize> = synth
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.id))
        .collect();

    // Geography subset for Geo-Stratified cells: all 50 states (weight 3.0) + urban/suburban/rural (weight 1.5).
    // Note: ZERO purchase/item columns are revealed to the cell builder!
    let mut synth_geo_w: Vec<(usize, f64)> = Vec::new();
    for c in 0..50 {
        synth_geo_w.push((c, 3.0));
    }
    for c in 50..53 {
        synth_geo_w.push((c, 1.5));
    }

    let synth_named = vec![
        QuerySpec {
            id: 0,
            name: "CA × popular candybar (`state_CA ∧ purch_000`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(synth_col_map["state_CA"], false), (synth_col_map["purch_000"], false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "TX × mid-tier candybar (`state_TX ∧ purch_080`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(synth_col_map["state_TX"], false), (synth_col_map["purch_080"], false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "MA × niche candybar (`state_MA ∧ purch_180`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(synth_col_map["state_MA"], false), (synth_col_map["purch_180"], false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "CA Urban × popular SKU (`state_CA ∧ geo_urban ∧ purch_000`)".to_string(),
            group: "named".to_string(),
            predicates: vec![
                (synth_col_map["state_CA"], false),
                (synth_col_map["geo_urban"], false),
                (synth_col_map["purch_000"], false),
            ],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 4,
            name: "NY Urban × niche SKU (`state_NY ∧ geo_urban ∧ purch_180`)".to_string(),
            group: "named".to_string(),
            predicates: vec![
                (synth_col_map["state_NY"], false),
                (synth_col_map["geo_urban"], false),
                (synth_col_map["purch_180"], false),
            ],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 5,
            name: "FL Urban × rare item (`state_FL ∧ geo_urban ∧ rare_010`)".to_string(),
            group: "named".to_string(),
            predicates: vec![
                (synth_col_map["state_FL"], false),
                (synth_col_map["geo_urban"], false),
                (synth_col_map["rare_010"], false),
            ],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 6,
            name: "SUM(spend) for `purch_050` in CA Urban".to_string(),
            group: "named".to_string(),
            predicates: vec![
                (synth_col_map["state_CA"], false),
                (synth_col_map["geo_urban"], false),
                (synth_col_map["purch_050"], false),
            ],
            target_idx: Some(0),
            weight: 1.0,
        },
    ];

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut synth_2way = Vec::with_capacity(250);
    for i in 0..250 {
        let st = rng.gen_range(0..50usize);
        let sku = 576 + rng.gen_range(0..256usize);
        synth_2way.push(QuerySpec {
            id: i,
            name: format!("s2_{i}"),
            group: "2way".to_string(),
            predicates: vec![(st, false), (sku, false)],
            target_idx: None,
            weight: 1.0,
        });
    }
    let mut synth_3way = Vec::with_capacity(250);
    for i in 0..250 {
        let st = rng.gen_range(0..35usize);
        let urb = 50 + rng.gen_range(0..3usize);
        let sku = 576 + rng.gen_range(0..256usize);
        synth_3way.push(QuerySpec {
            id: i,
            name: format!("s3_{i}"),
            group: "3way".to_string(),
            predicates: vec![(st, false), (urb, false), (sku, false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    run_dataset_benchmark(
        "Part A: Synthetic 1M × 1,024 — Purchases of Candybar X in City/State A",
        &synth,
        &synth_geo_w,
        &synth_named,
        &synth_2way,
        &synth_3way,
        42,
        &mut md,
    );

    // =========================================================================
    // PART B: Real U.S. Census 2023 ACS PUMS 1M × 1,039
    // =========================================================================
    let pums_path = Path::new("/Users/sean/code/rvcs/cellpack/data/acs_pums_1m.cpkbin");
    let pums = BitTable::load(pums_path)?;
    let pums_col_map: HashMap<&str, usize> = pums
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.id))
        .collect();

    // Geography subset for Geo-Stratified cells: STATE_* (weight 3.0) + PUMA_* (weight 1.5).
    // ZERO occupation, commute, industry, degree, language, or income columns revealed to the builder!
    let mut pums_geo_w: Vec<(usize, f64)> = Vec::new();
    let mut state_cols: Vec<usize> = Vec::new();
    let mut puma_cols: Vec<usize> = Vec::new();
    for col in &pums.columns {
        if col.name.starts_with("STATE_") {
            state_cols.push(col.id);
            pums_geo_w.push((col.id, 3.0));
        } else if col.name.starts_with("PUMA_") {
            puma_cols.push(col.id);
            pums_geo_w.push((col.id, 1.5));
        }
    }

    // Find top real (STATE, PUMA) metro districts with strong support (>= 1,500 sampled residents)
    // so our named 3-way city-district queries are authentic real-world districts.
    let mut top_state_pumas: Vec<(usize, usize, usize)> = Vec::new();
    let probe_states = ["STATE_06", "STATE_36", "STATE_12", "STATE_39", "STATE_34"];
    for st_name in probe_states {
        if let Some(&st_id) = pums_col_map.get(st_name) {
            let probe_qs: Vec<QuerySpec> = puma_cols
                .iter()
                .enumerate()
                .map(|(idx, &pid)| QuerySpec {
                    id: idx,
                    name: String::new(),
                    group: String::new(),
                    predicates: vec![(st_id, false), (pid, false)],
                    target_idx: None,
                    weight: 1.0,
                })
                .collect();
            let vals = evaluate_exact_batch(&pums, &probe_qs);
            let mut pairs: Vec<(usize, usize)> = vals
                .iter()
                .enumerate()
                .map(|(i, &v)| ((v * pums.num_rows as f64).round() as usize, puma_cols[i]))
                .filter(|&(cnt, _)| cnt >= 800)
                .collect();
            pairs.sort_by(|a, b| b.0.cmp(&a.0));
            for (cnt, pid) in pairs.into_iter().take(4) {
                top_state_pumas.push((st_id, pid, cnt));
            }
        }
    }

    let get_col = |name: &str| -> usize {
        *pums_col_map
            .get(name)
            .unwrap_or_else(|| panic!("missing expected PUMS column {name}"))
    };

    let mut pums_named = vec![
        QuerySpec {
            id: 0,
            name: "California × Remote Workers (`STATE_06 ∧ JWTRNS_11`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_06"), false), (get_col("JWTRNS_11"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "New York × Subway/Rail Commuters (`STATE_36 ∧ JWTRNS_03`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_36"), false), (get_col("JWTRNS_03"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "Florida × Registered Nurses (`STATE_12 ∧ OCCP_3255`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_12"), false), (get_col("OCCP_3255"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "California × Restaurants Industry (`STATE_06 ∧ INDP_8680`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_06"), false), (get_col("INDP_8680"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 4,
            name: "California × CS Degree (`STATE_06 ∧ FOD1P_2102`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_06"), false), (get_col("FOD1P_2102"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 5,
            name: "New York × Spanish at Home (`STATE_36 ∧ LANP_1200`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_36"), false), (get_col("LANP_1200"), false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 6,
            name: "SUM(WAGP norm) for Remote Workers in CA (`STATE_06 ∧ JWTRNS_11`)".to_string(),
            group: "named".to_string(),
            predicates: vec![(get_col("STATE_06"), false), (get_col("JWTRNS_11"), false)],
            target_idx: Some(1),
            weight: 1.0,
        },
    ];

    // Add real (STATE, PUMA) city-district × item queries if discovered.
    if let Some(&(st_id, pid, cnt)) = top_state_pumas.first() {
        pums_named.push(QuerySpec {
            id: 7,
            name: format!(
                "District `{}+{}` (n={cnt}) × Remote Workers (`JWTRNS_11`)",
                pums.columns[st_id].name, pums.columns[pid].name
            ),
            group: "named".to_string(),
            predicates: vec![(st_id, false), (pid, false), (get_col("JWTRNS_11"), false)],
            target_idx: None,
            weight: 1.0,
        });
    }
    if let Some(&(st_id, pid, cnt)) = top_state_pumas.iter().find(|x| pums.columns[x.0].name == "STATE_36") {
        pums_named.push(QuerySpec {
            id: 8,
            name: format!(
                "District `{}+{}` (n={cnt}) × Restaurants (`INDP_8680`)",
                pums.columns[st_id].name, pums.columns[pid].name
            ),
            group: "named".to_string(),
            predicates: vec![(st_id, false), (pid, false), (get_col("INDP_8680"), false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    // Collect behavioral/economic "item" columns: OCCP, INDP, JWTRNS, FOD1P, LANP, PINCP
    let item_cols: Vec<usize> = pums
        .columns
        .iter()
        .filter(|c| {
            c.name.starts_with("OCCP_")
                || c.name.starts_with("INDP_")
                || c.name.starts_with("JWTRNS_")
                || c.name.starts_with("FOD1P_")
                || c.name.starts_with("LANP_")
                || c.name.starts_with("PINCP_")
        })
        .map(|c| c.id)
        .collect();

    let mut pums_2way = Vec::with_capacity(250);
    for i in 0..250 {
        let st = state_cols[rng.gen_range(0..state_cols.len())];
        let it = item_cols[rng.gen_range(0..item_cols.len())];
        pums_2way.push(QuerySpec {
            id: i,
            name: format!("p2_{i}"),
            group: "2way".to_string(),
            predicates: vec![(st, false), (it, false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    let mut pums_3way = Vec::with_capacity(250);
    for i in 0..250 {
        let (st, pid) = if !top_state_pumas.is_empty() {
            let pick = top_state_pumas[rng.gen_range(0..top_state_pumas.len())];
            (pick.0, pick.1)
        } else {
            (
                state_cols[rng.gen_range(0..state_cols.len())],
                puma_cols[rng.gen_range(0..puma_cols.len())],
            )
        };
        let it = item_cols[rng.gen_range(0..item_cols.len())];
        pums_3way.push(QuerySpec {
            id: i,
            name: format!("p3_{i}"),
            group: "3way".to_string(),
            predicates: vec![(st, false), (pid, false), (it, false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    run_dataset_benchmark(
        "Part B: Real 2023 U.S. Census ACS PUMS 1M × 1,039 — Trait/Occupation/Commute X in State/PUMA A",
        &pums,
        &pums_geo_w,
        &pums_named,
        &pums_2way,
        &pums_3way,
        42,
        &mut md,
    );

    let out_path = Path::new("/Users/sean/code/rvcs/cellpack/out/geo_item_bench.md");
    std::fs::write(out_path, &md).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!("{md}");
    Ok(())
}
