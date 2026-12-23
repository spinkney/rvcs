use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use zip::ZipArchive;

use crate::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};

#[derive(Debug, Clone)]
pub struct PumsConfig {
    pub max_rows: usize,
    pub target_min_cols: usize,
    pub scan_sample_rows: usize,
}

impl Default for PumsConfig {
    fn default() -> Self {
        Self {
            max_rows: 1_000_000,
            target_min_cols: 1_024,
            scan_sample_rows: 120_000,
        }
    }
}

#[derive(Debug, Clone)]
enum VarEncoding {
    Categorical { max_top_values: usize },
    NumericQuantiles { num_bins: usize },
}

#[derive(Debug, Clone)]
struct VarSpec {
    col_name: &'static str,
    subset_id: usize,
    encoding: VarEncoding,
}

const SUBSET_SPECS: [(&str, &str); 7] = [
    ("geography", "State, division, region, and PUMA geography indicators"),
    (
        "demographics",
        "Age, sex, marital status, household relationship, citizenship, nativity, race/ethnicity",
    ),
    (
        "education_language",
        "Educational attainment, field of degree, enrollment, English proficiency, home language",
    ),
    (
        "employment_occupation",
        "Employment status, worker class, NAICS industry, SOC occupation, hours and weeks worked",
    ),
    (
        "income_poverty",
        "Personal income, wages, self-employment, retirement, investment, assistance, poverty ratio",
    ),
    (
        "commuting_migration",
        "Commute mode, travel time, departure/arrival time, migration state, place of work",
    ),
    (
        "health_insurance_disability",
        "Health coverage sources, disability indicators, military service, ancestry/birthplace",
    ),
];

fn var_specs() -> Vec<VarSpec> {
    use VarEncoding::*;
    vec![
        // 0: geography (~180 cols)
        VarSpec { col_name: "ST", subset_id: 0, encoding: Categorical { max_top_values: 52 } },
        VarSpec { col_name: "STATE", subset_id: 0, encoding: Categorical { max_top_values: 52 } },
        VarSpec { col_name: "REGION", subset_id: 0, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "DIVISION", subset_id: 0, encoding: Categorical { max_top_values: 10 } },
        VarSpec { col_name: "PUMA", subset_id: 0, encoding: Categorical { max_top_values: 120 } },
        // 1: demographics (~180 cols)
        VarSpec { col_name: "AGEP", subset_id: 1, encoding: NumericQuantiles { num_bins: 16 } },
        VarSpec { col_name: "SEX", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "MAR", subset_id: 1, encoding: Categorical { max_top_values: 6 } },
        VarSpec { col_name: "MARHT", subset_id: 1, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "MARHM", subset_id: 1, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "MARHD", subset_id: 1, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "MARHW", subset_id: 1, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "MARHYP", subset_id: 1, encoding: NumericQuantiles { num_bins: 10 } },
        VarSpec { col_name: "RELSHIPP", subset_id: 1, encoding: Categorical { max_top_values: 20 } },
        VarSpec { col_name: "CIT", subset_id: 1, encoding: Categorical { max_top_values: 6 } },
        VarSpec { col_name: "NATIVITY", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "RAC1P", subset_id: 1, encoding: Categorical { max_top_values: 10 } },
        VarSpec { col_name: "RAC2P", subset_id: 1, encoding: Categorical { max_top_values: 40 } },
        VarSpec { col_name: "RAC3P", subset_id: 1, encoding: Categorical { max_top_values: 30 } },
        VarSpec { col_name: "HISP", subset_id: 1, encoding: Categorical { max_top_values: 25 } },
        VarSpec { col_name: "RACWHT", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "RACBLK", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "RACASN", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "RACAIAN", subset_id: 1, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "RACNUM", subset_id: 1, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "WAOB", subset_id: 1, encoding: Categorical { max_top_values: 10 } },
        // 2: education_language (~170 cols)
        VarSpec { col_name: "SCH", subset_id: 2, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "SCHG", subset_id: 2, encoding: Categorical { max_top_values: 18 } },
        VarSpec { col_name: "SCHL", subset_id: 2, encoding: Categorical { max_top_values: 25 } },
        VarSpec { col_name: "FOD1P", subset_id: 2, encoding: Categorical { max_top_values: 60 } },
        VarSpec { col_name: "FOD2P", subset_id: 2, encoding: Categorical { max_top_values: 20 } },
        VarSpec { col_name: "SCIENGP", subset_id: 2, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "SCIENGRLP", subset_id: 2, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "LANX", subset_id: 2, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "ENG", subset_id: 2, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "LANP", subset_id: 2, encoding: Categorical { max_top_values: 45 } },
        // 3: employment_occupation (~240 cols)
        VarSpec { col_name: "ESR", subset_id: 3, encoding: Categorical { max_top_values: 8 } },
        VarSpec { col_name: "COW", subset_id: 3, encoding: Categorical { max_top_values: 10 } },
        VarSpec { col_name: "ESP", subset_id: 3, encoding: Categorical { max_top_values: 10 } },
        VarSpec { col_name: "WKL", subset_id: 3, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "WKHP", subset_id: 3, encoding: NumericQuantiles { num_bins: 12 } },
        VarSpec { col_name: "WKWN", subset_id: 3, encoding: NumericQuantiles { num_bins: 8 } },
        VarSpec { col_name: "WRK", subset_id: 3, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "NWAB", subset_id: 3, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "NWAV", subset_id: 3, encoding: Categorical { max_top_values: 6 } },
        VarSpec { col_name: "NWLA", subset_id: 3, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "NWLK", subset_id: 3, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "OCCP", subset_id: 3, encoding: Categorical { max_top_values: 110 } },
        VarSpec { col_name: "INDP", subset_id: 3, encoding: Categorical { max_top_values: 80 } },
        // 4: income_poverty (~140 cols)
        VarSpec { col_name: "PINCP", subset_id: 4, encoding: NumericQuantiles { num_bins: 20 } },
        VarSpec { col_name: "WAGP", subset_id: 4, encoding: NumericQuantiles { num_bins: 16 } },
        VarSpec { col_name: "PERNP", subset_id: 4, encoding: NumericQuantiles { num_bins: 16 } },
        VarSpec { col_name: "POVPIP", subset_id: 4, encoding: NumericQuantiles { num_bins: 16 } },
        VarSpec { col_name: "SEMP", subset_id: 4, encoding: NumericQuantiles { num_bins: 8 } },
        VarSpec { col_name: "RETP", subset_id: 4, encoding: NumericQuantiles { num_bins: 8 } },
        VarSpec { col_name: "INTP", subset_id: 4, encoding: NumericQuantiles { num_bins: 10 } },
        VarSpec { col_name: "SSP", subset_id: 4, encoding: NumericQuantiles { num_bins: 8 } },
        VarSpec { col_name: "SSIP", subset_id: 4, encoding: NumericQuantiles { num_bins: 6 } },
        VarSpec { col_name: "OIP", subset_id: 4, encoding: NumericQuantiles { num_bins: 8 } },
        VarSpec { col_name: "PAP", subset_id: 4, encoding: NumericQuantiles { num_bins: 4 } },
        VarSpec { col_name: "PWGTP", subset_id: 4, encoding: NumericQuantiles { num_bins: 10 } },
        VarSpec { col_name: "PAOC", subset_id: 4, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "OC", subset_id: 4, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "RC", subset_id: 4, encoding: Categorical { max_top_values: 3 } },
        // 5: commuting_migration (~160 cols)
        VarSpec { col_name: "JWTRNS", subset_id: 5, encoding: Categorical { max_top_values: 14 } },
        VarSpec { col_name: "JWMNP", subset_id: 5, encoding: NumericQuantiles { num_bins: 12 } },
        VarSpec { col_name: "JWRIP", subset_id: 5, encoding: Categorical { max_top_values: 8 } },
        VarSpec { col_name: "JWDP", subset_id: 5, encoding: NumericQuantiles { num_bins: 12 } },
        VarSpec { col_name: "JWAP", subset_id: 5, encoding: NumericQuantiles { num_bins: 12 } },
        VarSpec { col_name: "MIG", subset_id: 5, encoding: Categorical { max_top_values: 4 } },
        VarSpec { col_name: "MIGSP", subset_id: 5, encoding: Categorical { max_top_values: 40 } },
        VarSpec { col_name: "POWSP", subset_id: 5, encoding: Categorical { max_top_values: 45 } },
        VarSpec { col_name: "YOEP", subset_id: 5, encoding: NumericQuantiles { num_bins: 10 } },
        VarSpec { col_name: "DECADE", subset_id: 5, encoding: Categorical { max_top_values: 10 } },
        VarSpec { col_name: "DRIVESP", subset_id: 5, encoding: Categorical { max_top_values: 6 } },
        // 6: health_insurance_disability & ancestry (~180 cols)
        VarSpec { col_name: "HICOV", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "PRIVCOV", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "PUBCOV", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS1", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS2", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS3", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS4", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS5", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS6", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "HINS7", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "DIS", subset_id: 6, encoding: Categorical { max_top_values: 2 } },
        VarSpec { col_name: "DDRS", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DEAR", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DEYE", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DOUT", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DPHY", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DREM", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "DRAT", subset_id: 6, encoding: Categorical { max_top_values: 6 } },
        VarSpec { col_name: "DRATX", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "MIL", subset_id: 6, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "VPS", subset_id: 6, encoding: Categorical { max_top_values: 14 } },
        VarSpec { col_name: "FER", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "GCL", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "GCR", subset_id: 6, encoding: Categorical { max_top_values: 3 } },
        VarSpec { col_name: "ANC", subset_id: 6, encoding: Categorical { max_top_values: 5 } },
        VarSpec { col_name: "ANC1P", subset_id: 6, encoding: Categorical { max_top_values: 55 } },
        VarSpec { col_name: "ANC2P", subset_id: 6, encoding: Categorical { max_top_values: 30 } },
        VarSpec { col_name: "POBP", subset_id: 6, encoding: Categorical { max_top_values: 65 } },
    ]
}

enum CompiledVar {
    Cat {
        csv_idx: usize,
        value_to_col: HashMap<String, usize>,
        missing_col: Option<usize>,
    },
    Num {
        csv_idx: usize,
        /// Sorted cutpoints; bin k matches value in [cut[k-1], cut[k]) with k=0..=cuts.len()
        cuts: Vec<f64>,
        col_ids: Vec<usize>,
        missing_col: Option<usize>,
    },
}

/// Stream U.S. Census ACS PUMS `csv_pus.zip` (containing psam_pusa.csv / psam_pusb.csv)
/// into a `BitTable` with >= 1,024 binary columns grouped into 7 semantic subsets.
pub fn ingest_pums_zip(zip_path: &Path, cfg: &PumsConfig) -> Result<BitTable, String> {
    let file = File::open(zip_path)
        .map_err(|e| format!("open PUMS zip {}: {e}", zip_path.display()))?;
    let mut archive =
        ZipArchive::new(BufReader::new(file)).map_err(|e| format!("read zip archive: {e}"))?;

    let mut csv_names: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| format!("zip entry {i}: {e}"))?;
        let name = entry.name().to_string();
        if name.to_ascii_lowercase().ends_with(".csv") && !name.contains("__MACOSX") {
            csv_names.push(name);
        }
    }
    csv_names.sort();
    if csv_names.is_empty() {
        return Err("no CSV files found inside PUMS zip".to_string());
    }

    let specs = var_specs();

    // Pass 1: Discover active CSV columns, top categorical values, and numeric quantile cutpoints
    // by sampling evenly across every CSV part in the ZIP (so states across pusa + pusb are covered).
    let mut header_map: HashMap<String, usize> = HashMap::new();
    let mut active_specs: Vec<(usize, &VarSpec)> = Vec::new();
    let mut cat_counts: Vec<HashMap<String, usize>> = Vec::new();
    let mut num_samples: Vec<Vec<f64>> = Vec::new();
    let mut missing_counts: Vec<usize> = Vec::new();
    let mut sampled_rows = 0usize;
    let per_file_scan = (cfg.scan_sample_rows / csv_names.len()).max(1);

    for (file_idx, csv_name) in csv_names.iter().enumerate() {
        let entry = archive
            .by_name(csv_name)
            .map_err(|e| format!("open {csv_name}: {e}"))?;
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
        let headers = rdr
            .headers()
            .map_err(|e| format!("read CSV headers {csv_name}: {e}"))?
            .clone();
        if file_idx == 0 {
            for (idx, h) in headers.iter().enumerate() {
                header_map.insert(h.trim().to_ascii_uppercase(), idx);
            }
            let has_st = header_map.contains_key("ST");
            for spec in &specs {
                if spec.col_name == "STATE" && has_st {
                    continue;
                }
                if let Some(&csv_idx) = header_map.get(spec.col_name) {
                    active_specs.push((csv_idx, spec));
                    cat_counts.push(HashMap::new());
                    num_samples.push(Vec::new());
                    missing_counts.push(0);
                }
            }
        }

        let mut rec = csv::StringRecord::new();
        let mut local_seen = 0usize;
        let mut local_taken = 0usize;
        // Stride by 13 so we traverse a broad geographic range inside each file.
        while local_taken < per_file_scan
            && rdr
                .read_record(&mut rec)
                .map_err(|e| format!("scan CSV row in {csv_name}: {e}"))?
        {
            local_seen += 1;
            if local_seen % 13 != 1 {
                continue;
            }
            for (slot, &(csv_idx, spec)) in active_specs.iter().enumerate() {
                let raw = rec.get(csv_idx).unwrap_or("").trim();
                if raw.is_empty() {
                    missing_counts[slot] += 1;
                    continue;
                }
                match spec.encoding {
                    VarEncoding::Categorical { .. } => {
                        *cat_counts[slot].entry(raw.to_string()).or_insert(0) += 1;
                    }
                    VarEncoding::NumericQuantiles { .. } => {
                        if let Ok(v) = raw.parse::<f64>() {
                            num_samples[slot].push(v);
                        } else {
                            missing_counts[slot] += 1;
                        }
                    }
                }
            }
            local_taken += 1;
            sampled_rows += 1;
        }
    }

    if sampled_rows == 0 {
        return Err("PUMS CSV contains zero rows".to_string());
    }

    // Build compiled column layout grouped by subset_id (0..7) so columns of each subset are contiguous.
    let mut columns: Vec<ColumnMeta> = Vec::new();
    let mut subsets: Vec<SubsetMeta> = Vec::with_capacity(SUBSET_SPECS.len());
    let mut compiled: Vec<CompiledVar> = Vec::new();
    let min_support = (sampled_rows / 500).max(5); // >= 0.2% prevalence

    for (sid, &(sname, sdesc)) in SUBSET_SPECS.iter().enumerate() {
        let col_start = columns.len();
        for (slot, &(csv_idx, spec)) in active_specs.iter().enumerate() {
            if spec.subset_id != sid {
                continue;
            }
            match spec.encoding {
                VarEncoding::Categorical { max_top_values } => {
                    let mut pairs: Vec<(String, usize)> = cat_counts[slot]
                        .iter()
                        .filter(|&(_, &cnt)| cnt >= min_support && cnt <= sampled_rows - min_support)
                        .map(|(k, &v)| (k.clone(), v))
                        .collect();
                    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    // For binary variables (2 distinct values), keep both indicators so positive/negated lookups are uniform.
                    pairs.truncate(max_top_values);
                    let mut map = HashMap::new();
                    for (val, _) in pairs {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_{}", spec.col_name, val),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: val.clone(),
                        });
                        map.insert(val, col_id);
                    }
                    let missing_col = if missing_counts[slot] >= min_support
                        && missing_counts[slot] <= sampled_rows - min_support
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    if !map.is_empty() || missing_col.is_some() {
                        compiled.push(CompiledVar::Cat {
                            csv_idx,
                            value_to_col: map,
                            missing_col,
                        });
                    }
                }
                VarEncoding::NumericQuantiles { num_bins } => {
                    let vals = &mut num_samples[slot];
                    if vals.len() < min_support * 2 {
                        continue;
                    }
                    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let mut cuts: Vec<f64> = Vec::new();
                    for b in 1..num_bins {
                        let idx = (vals.len() * b) / num_bins;
                        let v = vals[idx.min(vals.len() - 1)];
                        if cuts.last().is_none_or(|&prev| v > prev) {
                            cuts.push(v);
                        }
                    }
                    if cuts.is_empty() {
                        continue;
                    }
                    let mut col_ids = Vec::with_capacity(cuts.len() + 1);
                    for bin in 0..=cuts.len() {
                        let label = if bin == 0 {
                            format!("lt_{:.0}", cuts[0])
                        } else if bin == cuts.len() {
                            format!("ge_{:.0}", cuts[bin - 1])
                        } else {
                            format!("{:.0}_to_{:.0}", cuts[bin - 1], cuts[bin])
                        };
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_{}", spec.col_name, label),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: label,
                        });
                        col_ids.push(col_id);
                    }
                    let missing_col = if missing_counts[slot] >= min_support
                        && missing_counts[slot] <= sampled_rows - min_support
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    compiled.push(CompiledVar::Num {
                        csv_idx,
                        cuts,
                        col_ids,
                        missing_col,
                    });
                }
            }
        }
        subsets.push(SubsetMeta {
            id: sid,
            name: sname.to_string(),
            description: sdesc.to_string(),
            col_start,
            col_end: columns.len(),
        });
    }

    let num_cols = columns.len();
    if num_cols < cfg.target_min_cols {
        return Err(format!(
            "encoded only {num_cols} PUMS columns, below target_min_cols={}",
            cfg.target_min_cols
        ));
    }

    let pincp_idx = header_map.get("PINCP").copied();
    let wagp_idx = header_map.get("WAGP").copied();
    let target_meta = vec![
        TargetMeta {
            id: 0,
            name: "pincp_norm".to_string(),
            min_val: 0.0,
            max_val: 250_000.0,
        },
        TargetMeta {
            id: 1,
            name: "wagp_norm".to_string(),
            min_val: 0.0,
            max_val: 250_000.0,
        },
    ];

    // Pass 2: Stream balanced slices from every CSV file in the ZIP up to cfg.max_rows
    // (using stride 3 when taking a 1M slice from ~3.4M rows so every state is represented).
    let wpr = num_cols.div_ceil(64);
    let mut words: Vec<u64> = Vec::with_capacity(cfg.max_rows.min(1_000_000) * wpr);
    let mut t_pincp: Vec<f32> = Vec::with_capacity(cfg.max_rows.min(1_000_000));
    let mut t_wagp: Vec<f32> = Vec::with_capacity(cfg.max_rows.min(1_000_000));
    let mut row_count = 0usize;
    let mut row_buf = vec![0u64; wpr];
    let stride = if cfg.max_rows <= 1_100_000 { 3usize } else { 1usize };

    for (file_idx, csv_name) in csv_names.iter().enumerate() {
        if row_count >= cfg.max_rows {
            break;
        }
        let remaining_files = csv_names.len() - file_idx;
        let remaining_target = cfg.max_rows - row_count;
        let file_cap = remaining_target.div_ceil(remaining_files);
        let mut file_taken = 0usize;
        let mut file_seen = 0usize;

        let entry = archive
            .by_name(csv_name)
            .map_err(|e| format!("open {csv_name}: {e}"))?;
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
        let _ = rdr.headers().map_err(|e| format!("headers {csv_name}: {e}"))?;
        let mut rec = csv::StringRecord::new();

        while file_taken < file_cap
            && row_count < cfg.max_rows
            && rdr
                .read_record(&mut rec)
                .map_err(|e| format!("read {csv_name} row {row_count}: {e}"))?
        {
            file_seen += 1;
            if stride > 1 && (file_seen % stride) != 1 {
                continue;
            }
            file_taken += 1;
            row_buf.fill(0);
            for cv in &compiled {
                match cv {
                    CompiledVar::Cat {
                        csv_idx,
                        value_to_col,
                        missing_col,
                    } => {
                        let raw = rec.get(*csv_idx).unwrap_or("").trim();
                        if raw.is_empty() {
                            if let Some(c_id) = *missing_col {
                                row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                            }
                        } else if let Some(&c_id) = value_to_col.get(raw) {
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        }
                    }
                    CompiledVar::Num {
                        csv_idx,
                        cuts,
                        col_ids,
                        missing_col,
                    } => {
                        let raw = rec.get(*csv_idx).unwrap_or("").trim();
                        if raw.is_empty() {
                            if let Some(c_id) = *missing_col {
                                row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                            }
                        } else if let Ok(v) = raw.parse::<f64>() {
                            let bin = cuts.partition_point(|&c| c <= v);
                            let c_id = col_ids[bin];
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        } else if let Some(c_id) = *missing_col {
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        }
                    }
                }
            }
            words.extend_from_slice(&row_buf);

            let pincp = pincp_idx
                .and_then(|i| rec.get(i))
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 250_000.0)
                / 250_000.0;
            let wagp = wagp_idx
                .and_then(|i| rec.get(i))
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 250_000.0)
                / 250_000.0;
            t_pincp.push(pincp as f32);
            t_wagp.push(wagp as f32);
            row_count += 1;
        }
    }

    Ok(BitTable {
        name: format!("acs_pums_2023_{}x{}", row_count, num_cols),
        num_rows: row_count,
        num_cols,
        words_per_row: wpr,
        words,
        columns,
        subsets,
        excluded_identifiers: vec!["SERIALNO".to_string(), "SPORDER".to_string()],
        target_meta,
        targets: vec![t_pincp, t_wagp],
    })
}

const HUS_SUBSET_SPECS: [(&str, &str); 3] = [
    (
        "housing_tenure_value",
        "Home ownership/mortgage tenure, building type, year built, rooms/bedrooms, property value, rent, mortgage, taxes",
    ),
    (
        "utilities_costs",
        "Monthly electricity cost (with explicit $100/$200/$300/$400 thresholds), gas, water, heating fuel",
    ),
    (
        "vehicles_tech_family",
        "Vehicles available (VEH_0..VEH_6), household/family type (HHT_1 married couple), household income, SNAP, broadband/devices",
    ),
];

#[derive(Debug, Clone)]
enum HusVarEncoding {
    Categorical { max_top_values: usize },
    NumericQuantiles { num_bins: usize, explicit_ge: &'static [f64] },
}

#[derive(Debug, Clone)]
struct HusVarSpec {
    col_name: &'static str,
    subset_offset: usize, // 0..3 -> mapped to subset_id 7..10
    encoding: HusVarEncoding,
}

fn hus_var_specs() -> Vec<HusVarSpec> {
    use HusVarEncoding::*;
    vec![
        // 7: housing_tenure_value
        HusVarSpec { col_name: "TEN", subset_offset: 0, encoding: Categorical { max_top_values: 4 } },
        HusVarSpec { col_name: "BLD", subset_offset: 0, encoding: Categorical { max_top_values: 10 } },
        HusVarSpec { col_name: "YRBLT", subset_offset: 0, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[2000.0, 2015.0] } },
        HusVarSpec { col_name: "RMSP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 8, explicit_ge: &[] } },
        HusVarSpec { col_name: "BDSP", subset_offset: 0, encoding: Categorical { max_top_values: 7 } },
        HusVarSpec { col_name: "VALP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 12, explicit_ge: &[300_000.0, 500_000.0, 1_000_000.0] } },
        HusVarSpec { col_name: "RNTP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[1_500.0, 2_500.0] } },
        HusVarSpec { col_name: "GRNTP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[] } },
        HusVarSpec { col_name: "MRGP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[2_000.0, 3_000.0] } },
        HusVarSpec { col_name: "SMOCP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[] } },
        HusVarSpec { col_name: "TAXAMT", subset_offset: 0, encoding: NumericQuantiles { num_bins: 8, explicit_ge: &[] } },
        HusVarSpec { col_name: "INSP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 6, explicit_ge: &[] } },
        HusVarSpec { col_name: "OCPIP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 8, explicit_ge: &[30.0] } },
        HusVarSpec { col_name: "GRPIP", subset_offset: 0, encoding: NumericQuantiles { num_bins: 8, explicit_ge: &[30.0] } },
        HusVarSpec { col_name: "ACR", subset_offset: 0, encoding: Categorical { max_top_values: 3 } },
        HusVarSpec { col_name: "MV", subset_offset: 0, encoding: Categorical { max_top_values: 7 } },
        // 8: utilities_costs
        HusVarSpec { col_name: "ELEFP", subset_offset: 1, encoding: Categorical { max_top_values: 3 } },
        HusVarSpec { col_name: "ELEP", subset_offset: 1, encoding: NumericQuantiles { num_bins: 12, explicit_ge: &[100.0, 150.0, 200.0, 250.0, 300.0, 400.0] } },
        HusVarSpec { col_name: "GASFP", subset_offset: 1, encoding: Categorical { max_top_values: 4 } },
        HusVarSpec { col_name: "GASP", subset_offset: 1, encoding: NumericQuantiles { num_bins: 10, explicit_ge: &[100.0, 200.0] } },
        HusVarSpec { col_name: "WATFP", subset_offset: 1, encoding: Categorical { max_top_values: 3 } },
        HusVarSpec { col_name: "WATP", subset_offset: 1, encoding: NumericQuantiles { num_bins: 8, explicit_ge: &[500.0, 1_000.0] } },
        HusVarSpec { col_name: "HFL", subset_offset: 1, encoding: Categorical { max_top_values: 9 } },
        // 9: vehicles_tech_family
        HusVarSpec { col_name: "VEH", subset_offset: 2, encoding: Categorical { max_top_values: 7 } },
        HusVarSpec { col_name: "HHT", subset_offset: 2, encoding: Categorical { max_top_values: 7 } },
        HusVarSpec { col_name: "HHT2", subset_offset: 2, encoding: Categorical { max_top_values: 12 } },
        HusVarSpec { col_name: "NP", subset_offset: 2, encoding: Categorical { max_top_values: 8 } },
        HusVarSpec { col_name: "NPF", subset_offset: 2, encoding: Categorical { max_top_values: 7 } },
        HusVarSpec { col_name: "NOC", subset_offset: 2, encoding: Categorical { max_top_values: 6 } },
        HusVarSpec { col_name: "WIF", subset_offset: 2, encoding: Categorical { max_top_values: 4 } },
        HusVarSpec { col_name: "R18", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "R65", subset_offset: 2, encoding: Categorical { max_top_values: 3 } },
        HusVarSpec { col_name: "MULTG", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "PARTNER", subset_offset: 2, encoding: Categorical { max_top_values: 5 } },
        HusVarSpec { col_name: "HINCP", subset_offset: 2, encoding: NumericQuantiles { num_bins: 14, explicit_ge: &[50_000.0, 100_000.0, 150_000.0, 200_000.0] } },
        HusVarSpec { col_name: "FS", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "ACCESSINET", subset_offset: 2, encoding: Categorical { max_top_values: 3 } },
        HusVarSpec { col_name: "BROADBND", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "HISPEED", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "SATELLITE", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "SMARTPHONE", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "LAPTOP", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "TABLET", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
        HusVarSpec { col_name: "COMPOTHX", subset_offset: 2, encoding: Categorical { max_top_values: 2 } },
    ]
}

enum CompiledHusVar {
    Cat {
        csv_idx: usize,
        value_to_col: HashMap<String, usize>,
        missing_col: Option<usize>,
    },
    Num {
        csv_idx: usize,
        cuts: Vec<f64>,
        col_ids: Vec<usize>,
        explicit_ge: Vec<(f64, usize)>,
        missing_col: Option<usize>,
    },
}

/// Join 2023 U.S. Census ACS PUMS person (`csv_pus.zip`) and housing (`csv_hus.zip`) files on `SERIALNO`
/// at the unique occupied household level (`TYPEHUGQ == "1"`, `NP >= 1`, joined to householder `SPORDER == "01"`).
/// Covers all 50 states + DC and encodes 10 semantic subsets (7 householder + 3 household, ~1,300+ attributes)
/// plus 4 continuous targets (`pincp_norm`, `hincp_norm`, `elep_norm`, `valp_norm`).
pub fn ingest_pums_joined_households(
    pus_zip: &Path,
    hus_zip: &Path,
    cfg: &PumsConfig,
) -> Result<BitTable, String> {
    let mut pus_arch = ZipArchive::new(BufReader::new(
        File::open(pus_zip).map_err(|e| format!("open {}: {e}", pus_zip.display()))?,
    ))
    .map_err(|e| format!("read pus zip: {e}"))?;
    let mut hus_arch = ZipArchive::new(BufReader::new(
        File::open(hus_zip).map_err(|e| format!("open {}: {e}", hus_zip.display()))?,
    ))
    .map_err(|e| format!("read hus zip: {e}"))?;

    let list_csvs = |arch: &mut ZipArchive<BufReader<File>>| -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for i in 0..arch.len() {
            let entry = arch.by_index(i).map_err(|e| format!("zip entry {i}: {e}"))?;
            let n = entry.name().to_string();
            if n.to_ascii_lowercase().ends_with(".csv") && !n.contains("__MACOSX") {
                names.push(n);
            }
        }
        names.sort();
        Ok(names)
    };
    let pus_csvs = list_csvs(&mut pus_arch)?;
    let hus_csvs = list_csvs(&mut hus_arch)?;
    if pus_csvs.is_empty() || pus_csvs.len() != hus_csvs.len() {
        return Err(format!(
            "expected matching CSV parts in pus ({:?}) and hus ({:?})",
            pus_csvs, hus_csvs
        ));
    }

    let p_specs = var_specs();
    let h_specs = hus_var_specs();

    // Pass 1A: Scan person CSVs across the ENTIRE files (stride 29 on SPORDER=="01") so all 50 states + DC are covered.
    let mut p_header_map: HashMap<String, usize> = HashMap::new();
    let mut p_active: Vec<(usize, &VarSpec)> = Vec::new();
    let mut p_cat_counts: Vec<HashMap<String, usize>> = Vec::new();
    let mut p_num_samples: Vec<Vec<f64>> = Vec::new();
    let mut p_missing: Vec<usize> = Vec::new();
    let mut p_sampled = 0usize;

    for (fidx, csv_name) in pus_csvs.iter().enumerate() {
        let entry = pus_arch
            .by_name(csv_name)
            .map_err(|e| format!("open {csv_name}: {e}"))?;
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
        let headers = rdr.headers().map_err(|e| format!("headers: {e}"))?.clone();
        if fidx == 0 {
            for (idx, h) in headers.iter().enumerate() {
                p_header_map.insert(h.trim().to_ascii_uppercase(), idx);
            }
            let has_st = p_header_map.contains_key("ST");
            for spec in &p_specs {
                if spec.col_name == "STATE" && has_st {
                    continue;
                }
                if let Some(&csv_idx) = p_header_map.get(spec.col_name) {
                    p_active.push((csv_idx, spec));
                    p_cat_counts.push(HashMap::new());
                    p_num_samples.push(Vec::new());
                    p_missing.push(0);
                }
            }
        }
        let sporder_idx = *p_header_map
            .get("SPORDER")
            .ok_or_else(|| "missing SPORDER in pus CSV".to_string())?;
        let mut rec = csv::StringRecord::new();
        let mut hh_seen = 0usize;
        while rdr
            .read_record(&mut rec)
            .map_err(|e| format!("scan pus: {e}"))?
        {
            if rec.get(sporder_idx).unwrap_or("").trim().parse::<u32>().ok() != Some(1) {
                continue;
            }
            hh_seen += 1;
            if hh_seen % 15 != 1 {
                continue;
            }
            for (slot, &(csv_idx, spec)) in p_active.iter().enumerate() {
                let raw = rec.get(csv_idx).unwrap_or("").trim();
                if raw.is_empty() {
                    p_missing[slot] += 1;
                    continue;
                }
                match spec.encoding {
                    VarEncoding::Categorical { .. } => {
                        *p_cat_counts[slot].entry(raw.to_string()).or_insert(0) += 1;
                    }
                    VarEncoding::NumericQuantiles { .. } => {
                        if let Ok(v) = raw.parse::<f64>() {
                            p_num_samples[slot].push(v);
                        } else {
                            p_missing[slot] += 1;
                        }
                    }
                }
            }
            p_sampled += 1;
        }
    }

    // Pass 1B: Scan housing CSVs across the ENTIRE files (occupied units only, stride 15).
    let mut h_header_map: HashMap<String, usize> = HashMap::new();
    let mut h_active: Vec<(usize, &HusVarSpec)> = Vec::new();
    let mut h_cat_counts: Vec<HashMap<String, usize>> = Vec::new();
    let mut h_num_samples: Vec<Vec<f64>> = Vec::new();
    let mut h_missing: Vec<usize> = Vec::new();
    let mut h_sampled = 0usize;

    for (fidx, csv_name) in hus_csvs.iter().enumerate() {
        let entry = hus_arch
            .by_name(csv_name)
            .map_err(|e| format!("open {csv_name}: {e}"))?;
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
        let headers = rdr.headers().map_err(|e| format!("headers: {e}"))?.clone();
        if fidx == 0 {
            for (idx, h) in headers.iter().enumerate() {
                h_header_map.insert(h.trim().to_ascii_uppercase(), idx);
            }
            for spec in &h_specs {
                if let Some(&csv_idx) = h_header_map.get(spec.col_name) {
                    h_active.push((csv_idx, spec));
                    h_cat_counts.push(HashMap::new());
                    h_num_samples.push(Vec::new());
                    h_missing.push(0);
                }
            }
        }
        let type_idx = *h_header_map
            .get("TYPEHUGQ")
            .ok_or_else(|| "missing TYPEHUGQ in hus CSV".to_string())?;
        let np_idx = *h_header_map
            .get("NP")
            .ok_or_else(|| "missing NP in hus CSV".to_string())?;
        let mut rec = csv::StringRecord::new();
        let mut occ_seen = 0usize;
        while rdr
            .read_record(&mut rec)
            .map_err(|e| format!("scan hus: {e}"))?
        {
            if rec.get(type_idx).unwrap_or("").trim() != "1" {
                continue;
            }
            if rec.get(np_idx).unwrap_or("").trim().parse::<u32>().unwrap_or(0) == 0 {
                continue;
            }
            occ_seen += 1;
            if occ_seen % 15 != 1 {
                continue;
            }
            for (slot, &(csv_idx, spec)) in h_active.iter().enumerate() {
                let raw = rec.get(csv_idx).unwrap_or("").trim();
                if raw.is_empty() {
                    h_missing[slot] += 1;
                    continue;
                }
                match spec.encoding {
                    HusVarEncoding::Categorical { .. } => {
                        *h_cat_counts[slot].entry(raw.to_string()).or_insert(0) += 1;
                    }
                    HusVarEncoding::NumericQuantiles { .. } => {
                        if let Ok(v) = raw.parse::<f64>() {
                            h_num_samples[slot].push(v);
                        } else {
                            h_missing[slot] += 1;
                        }
                    }
                }
            }
            h_sampled += 1;
        }
    }

    // Compile columns grouped by subset (0..7 person subsets, 7..10 household subsets).
    let mut columns: Vec<ColumnMeta> = Vec::new();
    let mut subsets: Vec<SubsetMeta> = Vec::with_capacity(SUBSET_SPECS.len() + HUS_SUBSET_SPECS.len());
    let mut p_compiled: Vec<CompiledVar> = Vec::new();
    let mut h_compiled: Vec<CompiledHusVar> = Vec::new();
    let p_min_sup = (p_sampled / 500).max(10);
    let h_min_sup = (h_sampled / 500).max(10);

    for (sid, &(sname, sdesc)) in SUBSET_SPECS.iter().enumerate() {
        let col_start = columns.len();
        for (slot, &(csv_idx, spec)) in p_active.iter().enumerate() {
            if spec.subset_id != sid {
                continue;
            }
            // Keep all 50 states + DC (lower support floor for STATE/ST so small states like WY/VT are preserved).
            let sup_floor = if spec.col_name == "STATE" || spec.col_name == "ST" {
                20
            } else {
                p_min_sup
            };
            match spec.encoding {
                VarEncoding::Categorical { max_top_values } => {
                    let mut pairs: Vec<(String, usize)> = p_cat_counts[slot]
                        .iter()
                        .filter(|&(_, &cnt)| cnt >= sup_floor && cnt <= p_sampled - sup_floor)
                        .map(|(k, &v)| (k.clone(), v))
                        .collect();
                    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    pairs.truncate(max_top_values);
                    let mut map = HashMap::new();
                    for (val, _) in pairs {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_{}", spec.col_name, val),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: val.clone(),
                        });
                        map.insert(val, col_id);
                    }
                    let missing_col = if p_missing[slot] >= sup_floor
                        && p_missing[slot] <= p_sampled - sup_floor
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    if !map.is_empty() || missing_col.is_some() {
                        p_compiled.push(CompiledVar::Cat {
                            csv_idx,
                            value_to_col: map,
                            missing_col,
                        });
                    }
                }
                VarEncoding::NumericQuantiles { num_bins } => {
                    let vals = &mut p_num_samples[slot];
                    if vals.len() < p_min_sup * 2 {
                        continue;
                    }
                    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let mut cuts: Vec<f64> = Vec::new();
                    for b in 1..num_bins {
                        let idx = (vals.len() * b) / num_bins;
                        let v = vals[idx.min(vals.len() - 1)];
                        if cuts.last().is_none_or(|&prev| v > prev) {
                            cuts.push(v);
                        }
                    }
                    if cuts.is_empty() {
                        continue;
                    }
                    let mut col_ids = Vec::with_capacity(cuts.len() + 1);
                    for bin in 0..=cuts.len() {
                        let label = if bin == 0 {
                            format!("lt_{:.0}", cuts[0])
                        } else if bin == cuts.len() {
                            format!("ge_{:.0}", cuts[bin - 1])
                        } else {
                            format!("{:.0}_to_{:.0}", cuts[bin - 1], cuts[bin])
                        };
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_{}", spec.col_name, label),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: label,
                        });
                        col_ids.push(col_id);
                    }
                    let missing_col = if p_missing[slot] >= p_min_sup
                        && p_missing[slot] <= p_sampled - p_min_sup
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    p_compiled.push(CompiledVar::Num {
                        csv_idx,
                        cuts,
                        col_ids,
                        missing_col,
                    });
                }
            }
        }
        subsets.push(SubsetMeta {
            id: sid,
            name: sname.to_string(),
            description: sdesc.to_string(),
            col_start,
            col_end: columns.len(),
        });
    }

    for (hoff, &(sname, sdesc)) in HUS_SUBSET_SPECS.iter().enumerate() {
        let sid = SUBSET_SPECS.len() + hoff;
        let col_start = columns.len();
        for (slot, &(csv_idx, spec)) in h_active.iter().enumerate() {
            if spec.subset_offset != hoff {
                continue;
            }
            match spec.encoding {
                HusVarEncoding::Categorical { max_top_values } => {
                    let mut pairs: Vec<(String, usize)> = h_cat_counts[slot]
                        .iter()
                        .filter(|&(_, &cnt)| cnt >= h_min_sup && cnt <= h_sampled - h_min_sup)
                        .map(|(k, &v)| (k.clone(), v))
                        .collect();
                    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    pairs.truncate(max_top_values);
                    let mut map = HashMap::new();
                    for (val, _) in pairs {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_{}", spec.col_name, val),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: val.clone(),
                        });
                        map.insert(val, col_id);
                    }
                    let missing_col = if h_missing[slot] >= h_min_sup
                        && h_missing[slot] <= h_sampled - h_min_sup
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    if !map.is_empty() || missing_col.is_some() {
                        h_compiled.push(CompiledHusVar::Cat {
                            csv_idx,
                            value_to_col: map,
                            missing_col,
                        });
                    }
                }
                HusVarEncoding::NumericQuantiles {
                    num_bins,
                    explicit_ge,
                } => {
                    let vals = &mut h_num_samples[slot];
                    if vals.len() < h_min_sup * 2 {
                        continue;
                    }
                    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let mut cuts: Vec<f64> = Vec::new();
                    for b in 1..num_bins {
                        let idx = (vals.len() * b) / num_bins;
                        let v = vals[idx.min(vals.len() - 1)];
                        if cuts.last().is_none_or(|&prev| v > prev) {
                            cuts.push(v);
                        }
                    }
                    if cuts.is_empty() {
                        continue;
                    }
                    let mut col_ids = Vec::with_capacity(cuts.len() + 1);
                    for bin in 0..=cuts.len() {
                        let label = if bin == 0 {
                            format!("lt_{:.0}", cuts[0])
                        } else if bin == cuts.len() {
                            format!("ge_{:.0}", cuts[bin - 1])
                        } else {
                            format!("{:.0}_to_{:.0}", cuts[bin - 1], cuts[bin])
                        };
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_bin_{}", spec.col_name, label),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: label,
                        });
                        col_ids.push(col_id);
                    }
                    let mut exp_cols = Vec::with_capacity(explicit_ge.len());
                    for &thresh in explicit_ge {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_ge_{:.0}", spec.col_name, thresh),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: format!(">={:.0}", thresh),
                        });
                        exp_cols.push((thresh, col_id));
                    }
                    let missing_col = if h_missing[slot] >= h_min_sup
                        && h_missing[slot] <= h_sampled - h_min_sup
                    {
                        let col_id = columns.len();
                        columns.push(ColumnMeta {
                            id: col_id,
                            name: format!("{}_NA", spec.col_name),
                            subset_id: sid,
                            raw_attribute: spec.col_name.to_string(),
                            raw_value: "NA".to_string(),
                        });
                        Some(col_id)
                    } else {
                        None
                    };
                    h_compiled.push(CompiledHusVar::Num {
                        csv_idx,
                        cuts,
                        col_ids,
                        explicit_ge: exp_cols,
                        missing_col,
                    });
                }
            }
        }
        subsets.push(SubsetMeta {
            id: sid,
            name: sname.to_string(),
            description: sdesc.to_string(),
            col_start,
            col_end: columns.len(),
        });
    }

    let num_cols = columns.len();
    if num_cols < cfg.target_min_cols {
        return Err(format!(
            "encoded only {num_cols} joined PUMS columns, below target_min_cols={}",
            cfg.target_min_cols
        ));
    }

    let target_meta = vec![
        TargetMeta { id: 0, name: "pincp_norm".to_string(), min_val: 0.0, max_val: 250_000.0 },
        TargetMeta { id: 1, name: "hincp_norm".to_string(), min_val: 0.0, max_val: 350_000.0 },
        TargetMeta { id: 2, name: "elep_norm".to_string(), min_val: 0.0, max_val: 600.0 },
        TargetMeta { id: 3, name: "valp_norm".to_string(), min_val: 0.0, max_val: 1_500_000.0 },
    ];

    let p_serial_idx = *p_header_map.get("SERIALNO").ok_or("missing SERIALNO in pus")?;
    let p_sporder_idx = *p_header_map.get("SPORDER").ok_or("missing SPORDER in pus")?;
    let p_pincp_idx = p_header_map.get("PINCP").copied();

    let h_serial_idx = *h_header_map.get("SERIALNO").ok_or("missing SERIALNO in hus")?;
    let h_type_idx = *h_header_map.get("TYPEHUGQ").ok_or("missing TYPEHUGQ in hus")?;
    let h_np_idx = *h_header_map.get("NP").ok_or("missing NP in hus")?;
    let h_hincp_idx = h_header_map.get("HINCP").copied();
    let h_elep_idx = h_header_map.get("ELEP").copied();
    let h_valp_idx = h_header_map.get("VALP").copied();

    // Pass 2: Pair each hus part with its matching pus part (husa<->pusa, husb<->pusb) on SERIALNO.
    let wpr = num_cols.div_ceil(64);
    let hus_col_start = subsets[SUBSET_SPECS.len()].col_start;
    let hus_word_start = hus_col_start >> 6;
    let hus_words_len = wpr - hus_word_start;

    let mut words: Vec<u64> = Vec::with_capacity(cfg.max_rows.min(1_300_000) * wpr);
    let mut t_pincp: Vec<f32> = Vec::new();
    let mut t_hincp: Vec<f32> = Vec::new();
    let mut t_elep: Vec<f32> = Vec::new();
    let mut t_valp: Vec<f32> = Vec::new();
    let mut row_count = 0usize;

    for part_idx in 0..pus_csvs.len() {
        if row_count >= cfg.max_rows {
            break;
        }
        // Load occupied housing units for this part into a compact map SERIALNO -> (hus_words, hincp, elep, valp).
        let mut hus_map: HashMap<String, (Vec<u64>, f32, f32, f32)> = HashMap::with_capacity(700_000);
        {
            let entry = hus_arch
                .by_name(&hus_csvs[part_idx])
                .map_err(|e| format!("open {}: {e}", hus_csvs[part_idx]))?;
            let mut rdr = csv::ReaderBuilder::new()
                .has_headers(true)
                .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
            let _ = rdr.headers().map_err(|e| format!("hus headers: {e}"))?;
            let mut rec = csv::StringRecord::new();
            while rdr
                .read_record(&mut rec)
                .map_err(|e| format!("read hus: {e}"))?
            {
                if rec.get(h_type_idx).unwrap_or("").trim() != "1" {
                    continue;
                }
                if rec.get(h_np_idx).unwrap_or("").trim().parse::<u32>().unwrap_or(0) == 0 {
                    continue;
                }
                let serial = rec.get(h_serial_idx).unwrap_or("").trim().to_string();
                let mut hw = vec![0u64; hus_words_len];
                for cv in &h_compiled {
                    match cv {
                        CompiledHusVar::Cat {
                            csv_idx,
                            value_to_col,
                            missing_col,
                        } => {
                            let raw = rec.get(*csv_idx).unwrap_or("").trim();
                            let col_opt = if raw.is_empty() {
                                *missing_col
                            } else {
                                value_to_col.get(raw).copied()
                            };
                            if let Some(c_id) = col_opt {
                                hw[(c_id >> 6) - hus_word_start] |= 1u64 << (c_id & 63);
                            }
                        }
                        CompiledHusVar::Num {
                            csv_idx,
                            cuts,
                            col_ids,
                            explicit_ge,
                            missing_col,
                        } => {
                            let raw = rec.get(*csv_idx).unwrap_or("").trim();
                            if raw.is_empty() {
                                if let Some(c_id) = *missing_col {
                                    hw[(c_id >> 6) - hus_word_start] |= 1u64 << (c_id & 63);
                                }
                            } else if let Ok(v) = raw.parse::<f64>() {
                                let bin = cuts.partition_point(|&c| c <= v);
                                let c_id = col_ids[bin];
                                hw[(c_id >> 6) - hus_word_start] |= 1u64 << (c_id & 63);
                                for &(thresh, ec_id) in explicit_ge {
                                    if v >= thresh {
                                        hw[(ec_id >> 6) - hus_word_start] |= 1u64 << (ec_id & 63);
                                    }
                                }
                            } else if let Some(c_id) = *missing_col {
                                hw[(c_id >> 6) - hus_word_start] |= 1u64 << (c_id & 63);
                            }
                        }
                    }
                }
                let hincp = h_hincp_idx
                    .and_then(|i| rec.get(i))
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, 350_000.0)
                    / 350_000.0;
                let elep = h_elep_idx
                    .and_then(|i| rec.get(i))
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, 600.0)
                    / 600.0;
                let valp = h_valp_idx
                    .and_then(|i| rec.get(i))
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.0)
                    .clamp(0.0, 1_500_000.0)
                    / 1_500_000.0;
                hus_map.insert(serial, (hw, hincp as f32, elep as f32, valp as f32));
            }
        }

        // Stream matching pus CSV and join every householder (SPORDER == 1) with its household record.
        let entry = pus_arch
            .by_name(&pus_csvs[part_idx])
            .map_err(|e| format!("open {}: {e}", pus_csvs[part_idx]))?;
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(BufReader::with_capacity(2 * 1024 * 1024, entry));
        let _ = rdr.headers().map_err(|e| format!("pus headers: {e}"))?;
        let mut rec = csv::StringRecord::new();
        let mut row_buf = vec![0u64; wpr];

        while row_count < cfg.max_rows
            && rdr
                .read_record(&mut rec)
                .map_err(|e| format!("read pus: {e}"))?
        {
            if rec.get(p_sporder_idx).unwrap_or("").trim().parse::<u32>().ok() != Some(1) {
                continue;
            }
            let serial = rec.get(p_serial_idx).unwrap_or("").trim();
            let Some((hw, hincp, elep, valp)) = hus_map.remove(serial) else {
                continue;
            };

            row_buf.fill(0);
            for cv in &p_compiled {
                match cv {
                    CompiledVar::Cat {
                        csv_idx,
                        value_to_col,
                        missing_col,
                    } => {
                        let raw = rec.get(*csv_idx).unwrap_or("").trim();
                        let col_opt = if raw.is_empty() {
                            *missing_col
                        } else {
                            value_to_col.get(raw).copied()
                        };
                        if let Some(c_id) = col_opt {
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        }
                    }
                    CompiledVar::Num {
                        csv_idx,
                        cuts,
                        col_ids,
                        missing_col,
                    } => {
                        let raw = rec.get(*csv_idx).unwrap_or("").trim();
                        if raw.is_empty() {
                            if let Some(c_id) = *missing_col {
                                row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                            }
                        } else if let Ok(v) = raw.parse::<f64>() {
                            let bin = cuts.partition_point(|&c| c <= v);
                            let c_id = col_ids[bin];
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        } else if let Some(c_id) = *missing_col {
                            row_buf[c_id >> 6] |= 1u64 << (c_id & 63);
                        }
                    }
                }
            }
            // Merge household bit words into row_buf.
            for (k, &w) in hw.iter().enumerate() {
                row_buf[hus_word_start + k] |= w;
            }
            words.extend_from_slice(&row_buf);

            let pincp = p_pincp_idx
                .and_then(|i| rec.get(i))
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 250_000.0)
                / 250_000.0;
            t_pincp.push(pincp as f32);
            t_hincp.push(hincp);
            t_elep.push(elep);
            t_valp.push(valp);
            row_count += 1;
        }
    }

    Ok(BitTable {
        name: format!("acs_pums_2023_households_{}x{}", row_count, num_cols),
        num_rows: row_count,
        num_cols,
        words_per_row: wpr,
        words,
        columns,
        subsets,
        excluded_identifiers: vec!["SERIALNO".to_string(), "SPORDER".to_string()],
        target_meta,
        targets: vec![t_pincp, t_hincp, t_elep, t_valp],
    })
}
