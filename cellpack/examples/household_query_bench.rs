use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use cellpack::bounds::{tier1_conjunction_interval, tier1_target_conjunction_interval};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
use cellpack::partition::{
    DoobTreeConfig, OtAvgConfig, WorkloadQConfig, partition_doob_tree, partition_ot_avg,
    partition_workload_q,
};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;

struct ColumnarBitStore {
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
                (
                    bw,
                    local
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, v)| v != 0)
                        .collect(),
                )
            })
            .collect();

        for (bw, sparse) in blocks {
            for (col, val) in sparse {
                cols[col][bw] = val;
            }
        }
        Self {
            words_per_col: wpc,
            cols,
        }
    }

    #[inline]
    fn exact_count_1t(&self, preds: &[(usize, bool)]) -> u64 {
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

struct FastCellIndex {
    num_cells: usize,
    counts: Vec<f32>,
    col_means: Vec<Vec<f32>>,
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

    #[inline]
    fn dense_count_est(&self, preds: &[(usize, bool)]) -> f64 {
        let mut acc = 0.0f64;
        for m in 0..self.num_cells {
            let mut prod = self.counts[m];
            for &(col, neg) in preds {
                let p = self.col_means[col][m];
                prod *= if neg { 1.0 - p } else { p };
            }
            acc += prod as f64;
        }
        acc
    }

    #[inline]
    fn sparse_count_est(&self, preds: &[(usize, bool)]) -> f64 {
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

#[inline]
fn raw_row_count_1t(table: &BitTable, preds: &[(usize, bool)]) -> u64 {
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

fn extract_cols(table: &BitTable, cols_w: &[(usize, f64)]) -> (Vec<Vec<u8>>, Vec<f64>) {
    let n = table.num_rows;
    let wpr = table.words_per_row;
    let bitvecs: Vec<Vec<u8>> = cols_w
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
    let weights: Vec<f64> = cols_w.iter().map(|&(_, w)| w).collect();
    (bitvecs, weights)
}

struct Model {
    label: String,
    cells: CellTable,
    fast: FastCellIndex,
    size_mb: f64,
}

fn main() -> Result<(), String> {
    let path = Path::new("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let table = BitTable::load(path)?;
    let n = table.num_rows as f64;
    let col_map: HashMap<&str, usize> = table
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.id))
        .collect();
    let get = |name: &str| -> usize {
        *col_map
            .get(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
    };

    let veh2 = get("VEH_2");
    let elep200 = get("ELEP_ge_200");
    let mar1 = get("MAR_1");
    let hht1 = get("HHT_1");
    let st_ca = get("STATE_06");
    let st_tx = get("STATE_48");
    let st_fl = get("STATE_12");
    let st_ny = get("STATE_36");
    let ten1 = get("TEN_1"); // Owned with mortgage
    let hfl3 = get("HFL_3"); // Electric heating
    let hincp100k = get("HINCP_ge_100000");

    // Pick a real California PUMA with strong household count for a 5-way city-district check.
    let puma_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| c.name.starts_with("PUMA_"))
        .map(|c| c.id)
        .collect();
    let probe: Vec<QuerySpec> = puma_cols
        .iter()
        .enumerate()
        .map(|(i, &pid)| QuerySpec {
            id: i,
            name: String::new(),
            group: String::new(),
            predicates: vec![(st_ca, false), (pid, false)],
            target_idx: None,
            weight: 1.0,
        })
        .collect();
    let probe_vals = evaluate_exact_batch(&table, &probe);
    let (top_ca_puma, top_ca_puma_cnt) = probe_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| (puma_cols[i], (v * n).round() as usize))
        .max_by_key(|x| x.1)
        .unwrap();

    let named_queries = vec![
        QuerySpec {
            id: 0,
            name: "2 cars ∧ ELEP≥$200/mo ∧ Married householder (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`)".to_string(),
            group: "core".to_string(),
            predicates: vec![(veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "2 cars ∧ ELEP≥$200/mo ∧ Married-couple household (`VEH_2 ∧ ELEP_ge_200 ∧ HHT_1`)".to_string(),
            group: "core".to_string(),
            predicates: vec![(veh2, false), (elep200, false), (hht1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "California: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`)".to_string(),
            group: "geo4".to_string(),
            predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "Texas: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`)".to_string(),
            group: "geo4".to_string(),
            predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 4,
            name: "Florida: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_12 ∧ ...`)".to_string(),
            group: "geo4".to_string(),
            predicates: vec![(st_fl, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 5,
            name: "New York: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_36 ∧ ...`)".to_string(),
            group: "geo4".to_string(),
            predicates: vec![(st_ny, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 6,
            name: format!(
                "CA district `{}` (n={top_ca_puma_cnt}): 2 cars ∧ ELEP≥$200 ∧ Married",
                table.columns[top_ca_puma].name
            ),
            group: "geo5".to_string(),
            predicates: vec![
                (st_ca, false),
                (top_ca_puma, false),
                (veh2, false),
                (elep200, false),
                (mar1, false),
            ],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 7,
            name: "Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".to_string(),
            group: "seg4".to_string(),
            predicates: vec![(ten1, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 8,
            name: "Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".to_string(),
            group: "seg4".to_string(),
            predicates: vec![(hfl3, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 9,
            name: "HH Income ≥$100k (`HINCP_ge_100000`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".to_string(),
            group: "seg4".to_string(),
            predicates: vec![(hincp100k, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 10,
            name: "SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married households".to_string(),
            group: "sum_elep".to_string(),
            predicates: vec![(veh2, false), (elep200, false), (mar1, false)],
            target_idx: Some(2), // elep_norm = ELEP / 600.0
            weight: 1.0,
        },
    ];

    // Batch of 300 realistic cross-file 3-way queries: (Vehicle/Housing/Utility col) ∧ (Household/Family col) ∧ (Person/Geo col)
    let mut rng = ChaCha8Rng::seed_from_u64(20261222);
    let veh_util_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| c.subset_id == 8 || c.name.starts_with("VEH_") || c.name.starts_with("TEN_"))
        .map(|c| c.id)
        .collect();
    let fam_inc_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| {
            c.name.starts_with("MAR_")
                || c.name.starts_with("HHT_")
                || c.name.starts_with("HINCP_ge_")
                || c.name.starts_with("FS_")
                || c.name.starts_with("BROADBND_")
        })
        .map(|c| c.id)
        .collect();
    let state_cols: Vec<usize> = table
        .columns
        .iter()
        .filter(|c| c.name.starts_with("STATE_"))
        .map(|c| c.id)
        .collect();

    let mut batch_3way = Vec::with_capacity(300);
    for i in 0..300 {
        let a = veh_util_cols[rng.gen_range(0..veh_util_cols.len())];
        let b = fam_inc_cols[rng.gen_range(0..fam_inc_cols.len())];
        let c = state_cols[rng.gen_range(0..state_cols.len())];
        batch_3way.push(QuerySpec {
            id: i,
            name: format!("b3_{i}"),
            group: "batch3".to_string(),
            predicates: vec![(a, false), (b, false), (c, false)],
            target_idx: None,
            weight: 1.0,
        });
    }

    eprintln!(
        "[hh-bench] loaded {} ({} unique households x {} cols, {} subsets)",
        table.name,
        table.num_rows,
        table.num_cols,
        table.subsets.len()
    );
    let col_store = ColumnarBitStore::from_row_table(&table);
    let sketch = compute_weighted_pca_sketch(&table, 48, None, 2, 42);
    let qmode = QuantMode::DyadicBits(8);

    let mut models: Vec<Model> = Vec::new();

    // 1. General doob-tree T1 (k=100)
    eprintln!("[hh-bench] building General doob-tree T1 (k=100)...");
    let p_dt = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let ct_dt = CellTable::build_from_partition(
        &table,
        "doob-tree-t1",
        100,
        &p_dt.cells,
        qmode,
        Tier2Config::default(),
    )?;
    let mb_dt = ct_dt
        .storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes())
        .total_compressed_bytes as f64
        / (1024.0 * 1024.0);
    let fast_dt = FastCellIndex::from_cell_table(&ct_dt);
    models.push(Model {
        label: "General doob-tree T1 (k=100)".to_string(),
        cells: ct_dt,
        fast: fast_dt,
        size_mb: mb_dt,
    });

    // 2. General ot-avg T1 (k=100)
    eprintln!("[hh-bench] building General ot-avg T1 (k=100)...");
    let p_ot = partition_ot_avg(
        &sketch,
        OtAvgConfig {
            k_min: 100,
            max_cells: Some(p_dt.cells.len()),
            lloyd_iters: 3,
            dual_iters: 12,
            seed: 42,
        },
    );
    let ct_ot = CellTable::build_from_partition(
        &table,
        "ot-avg-t1",
        100,
        &p_ot.cells,
        qmode,
        Tier2Config::default(),
    )?;
    let mb_ot = ct_ot
        .storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes())
        .total_compressed_bytes as f64
        / (1024.0 * 1024.0);
    let fast_ot = FastCellIndex::from_cell_table(&ct_ot);
    models.push(Model {
        label: "General ot-avg T1 (k=100)".to_string(),
        cells: ct_ot,
        fast: fast_ot,
        size_mb: mb_ot,
    });

    // 3. Workload-Q Stratified (k=100) prioritizing key household-analytics axes:
    //    MAR_1, HHT_1, VEH_*, ELEP_ge_200, TEN_1, HFL_3, HINCP_ge_100000, and top states.
    eprintln!("[hh-bench] building Workload-Q Stratified T1 (k=100 & k=500)...");
    let mut wq_cols: Vec<(usize, f64)> = vec![
        (veh2, 4.0),
        (elep200, 4.0),
        (mar1, 4.0),
        (hht1, 2.5),
        (ten1, 2.0),
        (hfl3, 2.0),
        (hincp100k, 2.0),
    ];
    for &st in &state_cols {
        wq_cols.push((st, 1.5));
    }
    let (wq_resp, wq_w) = extract_cols(&table, &wq_cols);

    for km in [100usize, 500usize] {
        let p_wq = partition_workload_q(
            &sketch,
            &wq_resp,
            &wq_w,
            WorkloadQConfig {
                k_min: km,
                max_cells: None,
                gamma: 1.0,
                stratified: true,
                ot_refine_iters: 0,
                seed: 42,
            },
        );
        let ct_wq = CellTable::build_from_partition(
            &table,
            format!("workload-q-strat(k={km})"),
            km,
            &p_wq.cells,
            qmode,
            Tier2Config::default(),
        )?;
        let mb_wq = ct_wq
            .storage_accounting(table.raw_bitpacked_bytes(), table.raw_byte_table_bytes())
            .total_compressed_bytes as f64
            / (1024.0 * 1024.0);
        let fast_wq = FastCellIndex::from_cell_table(&ct_wq);
        models.push(Model {
            label: format!("Workload-Q Stratified T1 (k={km})"),
            cells: ct_wq,
            fast: fast_wq,
            size_mb: mb_wq,
        });
    }

    // Evaluate exact ground truth on raw 1.2M+ household table
    let exact_named = evaluate_exact_batch(&table, &named_queries);
    let exact_batch = evaluate_exact_batch(&table, &batch_3way);

    // Measure latencies on the named count queries (and batch)
    let count_named: Vec<&QuerySpec> = named_queries
        .iter()
        .filter(|q| q.target_idx.is_none())
        .collect();

    let mut sink = 0u64;
    let t0 = Instant::now();
    for q in &count_named {
        sink ^= raw_row_count_1t(&table, &q.predicates);
    }
    let raw_row_1t_us = t0.elapsed().as_secs_f64() * 1e6 / (count_named.len() as f64);

    let t0 = Instant::now();
    let _ = evaluate_exact_batch(&table, &batch_3way);
    let raw_row_10t_us = t0.elapsed().as_secs_f64() * 1e6 / (batch_3way.len() as f64);

    let t0 = Instant::now();
    for _ in 0..5 {
        for q in &batch_3way {
            sink ^= col_store.exact_count_1t(&q.predicates);
        }
    }
    let raw_col_1t_us = t0.elapsed().as_secs_f64() * 1e6 / ((5 * batch_3way.len()) as f64);
    std::hint::black_box(sink);

    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Joined 2023 ACS PUMS Household Benchmark (`csv_pus.zip` ⋈ `csv_hus.zip`)\n"
    );
    let _ = writeln!(
        md,
        "- Dataset: **{} unique occupied U.S. households × {} binary attributes** across **{} semantic subsets** (all 50 states + DC)",
        table.num_rows,
        table.num_cols,
        table.subsets.len()
    );
    let _ = writeln!(
        md,
        "- Raw size: **{:.2} MB bit-packed** ({:.1} MB 1-byte uncompressed table)\n",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        table.raw_byte_table_bytes() as f64 / (1024.0 * 1024.0)
    );

    let _ = writeln!(
        md,
        "## 1. Exact Household Counts vs. Summary Cells (`VEH=2 ∧ ELEP≥$200/mo ∧ Married` & Slices)\n"
    );
    let _ = writeln!(
        md,
        "| Query | True Count (Raw {:.2}M HHs) | General `doob-tree` T1 k=100 (Err / Rel%) | General `ot-avg` T1 k=100 (Err / Rel%) | Workload-Q Strat T1 k=100 (Err / Rel%) | Workload-Q Certified Interval | Workload-Q Strat T1 k=500 (Err / Rel%) |",
        n / 1e6
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");

    for (qi, q) in named_queries.iter().enumerate() {
        let is_sum_elep = q.target_idx == Some(2);
        let scale = if is_sum_elep { n * 600.0 } else { n };
        let truth = exact_named[qi] * scale;

        let eval_m = |m: &Model| -> (f64, f64, f64) {
            let iv = match q.target_idx {
                Some(t) => tier1_target_conjunction_interval(&m.cells, t, &q.predicates),
                None => tier1_conjunction_interval(&m.cells, &q.predicates),
            };
            (iv.estimate * scale, iv.lower_bound * scale, iv.upper_bound * scale)
        };

        let (e_dt, _, _) = eval_m(&models[0]);
        let (e_ot, _, _) = eval_m(&models[1]);
        let (e_wq100, lo_wq, hi_wq) = eval_m(&models[2]);
        let (e_wq500, _, _) = eval_m(&models[3]);

        let fmt = |est: f64| -> String {
            let d = est - truth;
            let rel = if truth > 0.0 { 100.0 * d.abs() / truth } else { 0.0 };
            if is_sum_elep {
                format!("${:.2}M ({:+.2}M / {:.2}%)", est / 1e6, d / 1e6, rel)
            } else {
                format!("{:.0} ({:+.0} / {:.2}%)", est, d, rel)
            }
        };
        let truth_s = if is_sum_elep {
            format!("${:.2}M", truth / 1e6)
        } else {
            format!("{:.0}", truth)
        };
        let iv_s = if is_sum_elep {
            format!("[${:.2}M, ${:.2}M]", lo_wq / 1e6, hi_wq / 1e6)
        } else {
            format!("[{:.0}, {:.0}]", lo_wq, hi_wq)
        };

        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} |",
            q.name,
            truth_s,
            fmt(e_dt),
            fmt(e_ot),
            fmt(e_wq100),
            iv_s,
            fmt(e_wq500)
        );
    }

    let _ = writeln!(
        md,
        "\n## 2. Query Latency & 300-Query Cross-File Batch Accuracy (Household × Family × State)\n"
    );
    let _ = writeln!(
        md,
        "| Engine / Representation | Size (MB) | Cells / Rows | 1T Latency (µs/q) | Speedup vs Raw Row (1T) | Speedup vs Raw Col (1T) | 300-Query Mean Err (HHs / Rel%) | Max Err (HHs) | Cert Viol |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| **Raw Individual Row-Store (1T exact)** | {:.2} | {} rows | {:.1} | 1.0× | {:.2}× | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        table.num_rows,
        raw_row_1t_us,
        raw_col_1t_us / raw_row_1t_us
    );
    let _ = writeln!(
        md,
        "| **Raw Individual Row-Store (10T batch)** | {:.2} | {} rows | {:.1} | {:.1}× | {:.2}× | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        table.num_rows,
        raw_row_10t_us,
        raw_row_1t_us / raw_row_10t_us,
        raw_col_1t_us / raw_row_10t_us
    );
    let _ = writeln!(
        md,
        "| **Raw Individual Columnar Bit-Store (1T exact)** | {:.2} | {} rows | {:.1} | {:.1}× | 1.0× | 0 (0.00%) | 0 | 0 |",
        table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0),
        table.num_rows,
        raw_col_1t_us,
        raw_row_1t_us / raw_col_1t_us
    );

    let tol = 1e-6 * n;
    for m in &models {
        let mut f_sink = 0.0f64;
        let passes = 20usize;
        let t_d = Instant::now();
        for _ in 0..passes {
            for q in &batch_3way {
                f_sink += m.fast.dense_count_est(&q.predicates);
            }
        }
        let dense_us = t_d.elapsed().as_secs_f64() * 1e6 / ((passes * batch_3way.len()) as f64);

        let t_s = Instant::now();
        for _ in 0..passes {
            for q in &batch_3way {
                f_sink += m.fast.sparse_count_est(&q.predicates);
            }
        }
        let sparse_us = t_s.elapsed().as_secs_f64() * 1e6 / ((passes * batch_3way.len()) as f64);
        std::hint::black_box(f_sink);

        let mut err_sum = 0.0f64;
        let mut rel_sum = 0.0f64;
        let mut rel_cnt = 0usize;
        let mut err_max = 0.0f64;
        let mut viol = 0usize;
        for (i, q) in batch_3way.iter().enumerate() {
            let truth = exact_batch[i] * n;
            let iv = tier1_conjunction_interval(&m.cells, &q.predicates);
            let est = iv.estimate * n;
            let lo = iv.lower_bound * n;
            let hi = iv.upper_bound * n;
            let err = (est - truth).abs();
            err_sum += err;
            if err > err_max {
                err_max = err;
            }
            if truth >= 100.0 {
                rel_sum += 100.0 * err / truth;
                rel_cnt += 1;
            }
            if truth + tol < lo || truth > hi + tol {
                viol += 1;
            }
        }
        let _ = writeln!(
            md,
            "| {} | {:.2} | {} | {:.1} sparse / {:.1} dense | {:.0}× | {:.1}× | {:.1} ({:.2}%) | {:.0} | {} |",
            m.label,
            m.size_mb,
            m.cells.cells.len(),
            sparse_us,
            dense_us,
            raw_row_1t_us / sparse_us,
            raw_col_1t_us / sparse_us,
            err_sum / (batch_3way.len() as f64),
            rel_sum / (rel_cnt.max(1) as f64),
            err_max,
            viol
        );
    }

    let out_path = Path::new("/Users/sean/code/rvcs/cellpack/out/household_query_bench.md");
    std::fs::write(out_path, &md).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!("{md}");
    Ok(())
}
