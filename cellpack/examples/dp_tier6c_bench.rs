use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::BitTable;
use cellpack::dp::{DpAccountingMode, DpTier6Config};
use cellpack::native_schema::{NativePerson, NativeSchema};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::synth_audit::{AuditContext, SynthBiasReport};
use cellpack::tensor_t6_cell::StanResidualCellTable;

fn eval_batch(
    queries: &[QuerySpec],
    exact: &[f64],
    scale: f64,
    eval_fn: impl Fn(&QuerySpec) -> f64,
) -> (f64, f64, f64) {
    if let Some(q0) = queries.first() {
        let _ = eval_fn(q0);
    }
    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let t0 = Instant::now();
    for (i, q) in queries.iter().enumerate() {
        let est = eval_fn(q) * scale;
        let truth = exact[i] * scale;
        let err = (est - truth).abs();
        abs_sum += err;
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
    }
    let us_per_q = t0.elapsed().as_secs_f64() * 1e6 / (queries.len().max(1) as f64);
    (
        abs_sum / (queries.len().max(1) as f64),
        rel_sum / (rel_cnt.max(1) as f64),
        us_per_q,
    )
}

struct HeapAndStructureStats {
    valp_heap_pct: f64,
    valp_500k_pct: f64,
    valp_1m_pct: f64,
    elep_10grid_pct: f64,
    pincp_le_hincp_pct: f64,
    np1_eq_pct: f64,
}

fn measure_heaps_real(table: &BitTable, schema: &NativeSchema) -> HeapAndStructureStats {
    let col_map: HashMap<&str, usize> =
        table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let c_np1 = col_map["NP_1"];
    let c_vna = col_map["VALP_NA"];
    let c_ena = col_map["ELEP_NA"];
    let p_max =
        schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[0].unwrap()]].max_val;
    let h_max =
        schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[1].unwrap()]].max_val;
    let e_max =
        schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[2].unwrap()]].max_val;
    let v_max =
        schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[3].unwrap()]].max_val;
    let heaps = [
        200_000.0, 250_000.0, 300_000.0, 400_000.0, 500_000.0, 600_000.0, 750_000.0, 1_000_000.0,
    ];

    let (mut n_v, mut hit_vh, mut hit_500, mut hit_1m) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_e, mut hit_e10) = (0usize, 0usize);
    let (mut n_ph, mut hit_le, mut n_np1, mut hit_np1) = (0usize, 0usize, 0usize, 0usize);

    let stride = (table.num_rows / 100_000).max(1);
    for r in (0..table.num_rows).step_by(stride) {
        let p = (table.targets[0][r] as f64) * p_max;
        let h = (table.targets[1][r] as f64) * h_max;
        let e = (table.targets[2][r] as f64) * e_max;
        let v = (table.targets[3][r] as f64) * v_max;

        if !table.get_bit(r, c_vna) && v > 0.0 && v < v_max - 1.0 {
            n_v += 1;
            if heaps.iter().any(|&hp| (v - hp).abs() <= 200.0) {
                hit_vh += 1;
            }
            if (v - 500_000.0).abs() <= 200.0 {
                hit_500 += 1;
            }
            if (v - 1_000_000.0).abs() <= 200.0 {
                hit_1m += 1;
            }
        }
        if !table.get_bit(r, c_ena) && e > 0.0 && e < e_max - 0.5 {
            n_e += 1;
            let nearest10 = (e / 10.0).round() * 10.0;
            if (e - nearest10).abs() <= 0.5 {
                hit_e10 += 1;
            }
        }
        if p > 0.0 || h > 0.0 {
            n_ph += 1;
            if p <= h + 10.0 || (p >= p_max - 1.0 && h >= h_max - 1.0) {
                hit_le += 1;
            }
        }
        if table.get_bit(r, c_np1) && p < p_max - 1.0 {
            n_np1 += 1;
            if (p - h).abs() <= 10.0 {
                hit_np1 += 1;
            }
        }
    }
    HeapAndStructureStats {
        valp_heap_pct: 100.0 * hit_vh as f64 / n_v.max(1) as f64,
        valp_500k_pct: 100.0 * hit_500 as f64 / n_v.max(1) as f64,
        valp_1m_pct: 100.0 * hit_1m as f64 / n_v.max(1) as f64,
        elep_10grid_pct: 100.0 * hit_e10 as f64 / n_e.max(1) as f64,
        pincp_le_hincp_pct: 100.0 * hit_le as f64 / n_ph.max(1) as f64,
        np1_eq_pct: 100.0 * hit_np1 as f64 / n_np1.max(1) as f64,
    }
}

fn measure_heaps_samples(
    table: &BitTable,
    schema: &NativeSchema,
    samples: &[NativePerson],
) -> HeapAndStructureStats {
    let col_map: HashMap<&str, usize> =
        table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let c_np1 = col_map["NP_1"];
    let cp_p = schema.target_to_cont_pos[0].unwrap();
    let cp_h = schema.target_to_cont_pos[1].unwrap();
    let cp_e = schema.target_to_cont_pos[2].unwrap();
    let cp_v = schema.target_to_cont_pos[3].unwrap();
    let p_max = schema.attributes[schema.cont_attr_indices[cp_p]].max_val;
    let h_max = schema.attributes[schema.cont_attr_indices[cp_h]].max_val;
    let e_max = schema.attributes[schema.cont_attr_indices[cp_e]].max_val;
    let v_max = schema.attributes[schema.cont_attr_indices[cp_v]].max_val;
    let heaps = [
        200_000.0, 250_000.0, 300_000.0, 400_000.0, 500_000.0, 600_000.0, 750_000.0, 1_000_000.0,
    ];

    let (mut n_v, mut hit_vh, mut hit_500, mut hit_1m) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_e, mut hit_e10) = (0usize, 0usize);
    let (mut n_ph, mut hit_le, mut n_np1, mut hit_np1) = (0usize, 0usize, 0usize, 0usize);

    for s in samples {
        let bw = s.to_bit_words(schema);
        let is_np1 = ((bw[c_np1 >> 6] >> (c_np1 & 63)) & 1) != 0;
        let p = s.cont_values_native[cp_p];
        let h = s.cont_values_native[cp_h];
        let e = s.cont_values_native[cp_e];
        let v = s.cont_values_native[cp_v];

        if s.cont_hurdle_class[cp_v] == 1 && v > 0.0 && v < v_max - 1.0 {
            n_v += 1;
            if heaps.iter().any(|&hp| (v - hp).abs() <= 200.0) {
                hit_vh += 1;
            }
            if (v - 500_000.0).abs() <= 200.0 {
                hit_500 += 1;
            }
            if (v - 1_000_000.0).abs() <= 200.0 {
                hit_1m += 1;
            }
        }
        if s.cont_hurdle_class[cp_e] == 1 && e > 0.0 && e < e_max - 0.5 {
            n_e += 1;
            let nearest10 = (e / 10.0).round() * 10.0;
            if (e - nearest10).abs() <= 0.5 {
                hit_e10 += 1;
            }
        }
        if p > 0.0 || h > 0.0 {
            n_ph += 1;
            if p <= h + 10.0 || (p >= p_max - 1.0 && h >= h_max - 1.0) {
                hit_le += 1;
            }
        }
        if is_np1 && p < p_max - 1.0 {
            n_np1 += 1;
            if (p - h).abs() <= 10.0 {
                hit_np1 += 1;
            }
        }
    }
    HeapAndStructureStats {
        valp_heap_pct: 100.0 * hit_vh as f64 / n_v.max(1) as f64,
        valp_500k_pct: 100.0 * hit_500 as f64 / n_v.max(1) as f64,
        valp_1m_pct: 100.0 * hit_1m as f64 / n_v.max(1) as f64,
        elep_10grid_pct: 100.0 * hit_e10 as f64 / n_e.max(1) as f64,
        pincp_le_hincp_pct: 100.0 * hit_le as f64 / n_ph.max(1) as f64,
        np1_eq_pct: 100.0 * hit_np1 as f64 / n_np1.max(1) as f64,
    }
}

fn slice_bittable(table: &BitTable, row_indices: &[usize]) -> BitTable {
    let n = row_indices.len();
    let wpr = table.words_per_row;
    let mut words = Vec::with_capacity(n * wpr);
    let mut targets: Vec<Vec<f32>> = table.targets.iter().map(|_| Vec::with_capacity(n)).collect();
    for &r in row_indices {
        words.extend_from_slice(&table.words[r * wpr..(r + 1) * wpr]);
        for t in 0..table.targets.len() {
            targets[t].push(table.targets[t][r]);
        }
    }
    BitTable {
        name: format!("{}_sub", table.name),
        num_rows: n,
        num_cols: table.num_cols,
        words_per_row: wpr,
        words,
        columns: table.columns.clone(),
        subsets: table.subsets.clone(),
        excluded_identifiers: table.excluded_identifiers.clone(),
        target_meta: table.target_meta.clone(),
        targets,
    }
}

fn w1_1d_sorted(a: &[f64], b: &[f64]) -> f64 {
    let m = 2_000usize;
    let mut s = 0.0f64;
    for q in 0..m {
        let f = (q as f64 + 0.5) / (m as f64);
        let ia = ((f * (a.len() as f64)) as usize).min(a.len() - 1);
        let ib = ((f * (b.len() as f64)) as usize).min(b.len() - 1);
        s += (a[ia] - b[ib]).abs();
    }
    s / (m as f64)
}

fn measure_pop_w1_samples(
    full_sorted: &[Vec<f64>; 4],
    schema: &NativeSchema,
    samples: &[NativePerson],
) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for t in 0..4 {
        let cpos = schema.target_to_cont_pos[t].unwrap();
        let max_v = schema.attributes[schema.cont_attr_indices[cpos]].max_val;
        let mut sv: Vec<f64> = samples
            .iter()
            .map(|p| (p.cont_values_norm[cpos].clamp(0.0, 1.0)) * max_v)
            .collect();
        sv.sort_by(|a, b| a.total_cmp(b));
        out[t] = w1_1d_sorted(&sv, &full_sorted[t]);
    }
    out
}

struct DpRunMetrics {
    label: String,
    k_min: usize,
    cert_eps_gdp: f64,
    cert_eps_cks: f64,
    cert_eps_bs: f64,
    num_cells: usize,
    active_pumas: usize,
    size_mb: f64,
    build_secs: f64,
    s20k_ms: f64,
    c1k_ms: f64,
    m2_rel: f64,
    m3_rel: f64,
    m4_rel: f64,
    ms_rel: f64,
    q_us: f64,
    gb_mae: f64,
    rare_rels: Vec<f64>,
    rare_mean_rel: f64,
    bias_rep: SynthBiasReport,
    heaps: HeapAndStructureStats,
    pop_w1: [f64; 4],
    valid_pct: f64,
}

fn main() -> Result<(), String> {
    let quick = std::env::args().any(|a| a == "--quick");
    let diag_nl = std::env::args().any(|a| a == "--diag-nl");
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let out_md = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/dp_tier6c_bench.md");

    eprintln!("[dp-t6c] loading BitTable & NativeSchema (ZERO non-private checkpoints touched)...");
    let table = BitTable::load(&data_path)?;
    let schema = NativeSchema::from_bittable(&table)?;
    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);

    let col_map: HashMap<&str, usize> =
        table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let get = |name: &str| -> usize { *col_map.get(name).unwrap_or_else(|| panic!("missing {name}")) };
    let st_ca = get("STATE_06");
    let st_tx = get("STATE_48");
    let st_fl = get("STATE_12");
    let st_ny = get("STATE_36");
    let st_hi = get("STATE_15");
    let st_ak = get("STATE_02");
    let veh2 = get("VEH_2");
    let veh3 = get("VEH_3");
    let veh4 = get("VEH_4");
    let elep200 = get("ELEP_ge_200");
    let elep400 = get("ELEP_ge_400");
    let mar1 = get("MAR_1");
    let hht1 = get("HHT_1");
    let ten1 = get("TEN_1");
    let hfl3 = get("HFL_3");
    let hincp100k = get("HINCP_ge_100000");
    let hincp200k = get("HINCP_ge_200000");
    let valp1m = get("VALP_ge_1000000");
    let puma_00700 = get("PUMA_00700");
    let puma_00100 = get("PUMA_00100");
    let ca_preds = [(st_ca, false), (veh2, false), (elep200, false), (mar1, false)];

    let n_uncond = 20_000usize;
    let n_cond = 1_000usize;
    eprintln!("[dp-t6c] building Path C ground-truth AuditContext & exact Seed 202612 SQL targets...");
    let ctx = AuditContext::build(&table, &schema, n_uncond);
    let rep_real = ctx.audit_real_reference(
        "Real Held-Out Reference (MC floor)",
        &table,
        n_uncond,
        n_cond,
        &ca_preds,
    );
    let h_real = measure_heaps_real(&table, &schema);
    let full_sorted: [Vec<f64>; 4] = std::array::from_fn(|t| {
        let cpos = schema.target_to_cont_pos[t].unwrap();
        let max_v = schema.attributes[schema.cont_attr_indices[cpos]].max_val;
        let mut v: Vec<f64> = table.targets[t]
            .iter()
            .map(|&x| (x as f64).clamp(0.0, 1.0) * max_v)
            .collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v
    });

    // Exact Seed 202612 SQL query suite (identical to bayes_seq_bench.rs & tier6c_bench.rs!)
    let means = table.col_means();
    let mut q_rng = ChaCha8Rng::seed_from_u64(202612);
    let active_cols: Vec<usize> = means
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (0.05..=0.90).contains(&p))
        .map(|(c, _)| c)
        .collect();
    let core_q_cols = [veh2, elep200, mar1, hht1, ten1, hfl3, hincp100k];
    let top_states = [st_ca, st_tx, st_fl, st_ny];

    let (n_2w, n_3w, n_4w, n_sum) = (120usize, 120usize, 80usize, 60usize);
    let mut q_2way = Vec::with_capacity(n_2w);
    let mut q_3way = Vec::with_capacity(n_3w);
    let mut q_4way = Vec::with_capacity(n_4w);
    let mut q_sum = Vec::with_capacity(n_sum);
    for i in 0..n_2w {
        let mut c2 = Vec::new();
        while c2.len() < 2 {
            let x = active_cols[q_rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) { c2.push(x); }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_3w {
        let mut c3 = Vec::new();
        if i < n_3w / 3 {
            let a = core_q_cols[q_rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[q_rng.gen_range(0..core_q_cols.len())];
            while b == a { b = core_q_cols[q_rng.gen_range(0..core_q_cols.len())]; }
            c3 = vec![top_states[q_rng.gen_range(0..top_states.len())], a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[q_rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) { c3.push(x); }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_4w {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[q_rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) { c4.push(x); }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_sum {
        let mut c2 = Vec::new();
        if i < n_sum / 2 {
            c2.push(elep200);
            let mut b = core_q_cols[q_rng.gen_range(0..core_q_cols.len())];
            while b == elep200 { b = core_q_cols[q_rng.gen_range(0..core_q_cols.len())]; }
            c2.push(b);
        } else {
            while c2.len() < 2 {
                let x = active_cols[q_rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) { c2.push(x); }
            }
        }
        q_sum.push(QuerySpec { id: i, name: format!("qs_{i}"), group: "sum".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: Some(2), weight: 1.0 });
    }
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    let state_pos = schema.find_cat_attr_pos("STATE").unwrap();
    let state_attr = &schema.attributes[schema.cat_attr_indices[state_pos]];
    let g_preds = [(veh2, false), (elep200, false), (mar1, false)];
    let state_queries: Vec<QuerySpec> = state_attr
        .col_ids
        .iter()
        .enumerate()
        .map(|(s, &cid)| QuerySpec {
            id: s,
            name: format!("st_{s}"),
            group: "gb".into(),
            predicates: vec![(cid, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        })
        .collect();
    let ex_st = evaluate_exact_batch(&table, &state_queries);

    let rare_specs: Vec<(&str, Vec<(usize, bool)>)> = vec![
        ("CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1", vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)]),
        ("HI ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)]),
        ("AK ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)]),
    ];
    let rare_qs: Vec<QuerySpec> = rare_specs
        .iter()
        .enumerate()
        .map(|(idx, (nm, p))| QuerySpec {
            id: idx, name: (*nm).into(), group: "rare".into(), predicates: p.clone(), target_idx: None, weight: 1.0,
        })
        .collect();
    let ex_rare = evaluate_exact_batch(&table, &rare_qs);

    let elep_scale = n * schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[2].unwrap()]].max_val;

    // Frontier grid: `(label, k_min, epsilon, max_tree_depth)`
    let grid: Vec<(String, usize, f64, usize)> = if diag_nl {
        vec![
            ("DP-Tier6C (k=250, ε=4.0)".to_string(), 250, 4.0, 10),
            ("DP-Tier6C (k=50, ε=8.0)".to_string(), 50, 8.0, 10),
        ]
    } else if quick {
        vec![("DP-Tier6C (k=50, ε=4.0)".to_string(), 50, 4.0, 10)]
    } else {
        vec![
            ("DP-Tier6C (k=50, ε=1.0)".to_string(), 50, 1.0, 10),
            ("DP-Tier6C (k=50, ε=2.0)".to_string(), 50, 2.0, 10),
            ("DP-Tier6C (k=50, ε=4.0)".to_string(), 50, 4.0, 10),
            ("DP-Tier6C (k=50, ε=8.0)".to_string(), 50, 8.0, 10),
            ("DP-Tier6C (k=100, ε=4.0)".to_string(), 100, 4.0, 10),
            ("DP-Tier6C (k=250, ε=4.0)".to_string(), 250, 4.0, 10),
            ("DP-Tier6C (k=500, ε=4.0)".to_string(), 500, 4.0, 10),
            ("DP-Tier6C (k=50, ε=4.0, d=11)".to_string(), 50, 4.0, 11),
            ("DP-Tier6C (k=250, ε=2.0)".to_string(), 250, 2.0, 10),
            ("DP-Tier6C (k=500, ε=1.0)".to_string(), 500, 1.0, 10),
        ]
    };

    let mut runs: Vec<DpRunMetrics> = Vec::new();
    let mut default_ledger_md = String::new();

    for (gi, (label, k_min, eps, max_depth)) in grid.iter().enumerate() {
        let cfg = DpTier6Config {
            epsilon: *eps,
            delta: 1e-6,
            accounting: DpAccountingMode::ExactGaussianDp,
            k_min: *k_min,
            max_tree_depth: *max_depth,
            seed: 2026_0501 + (gi as u64) * 17,
            ..DpTier6Config::default()
        };
        eprintln!("\n[dp-t6c] building {label}...");
        let t0 = Instant::now();
        let mdl = StanResidualCellTable::build_dp(&table, &schema, cfg)?;
        let build_secs = t0.elapsed().as_secs_f64();
        let aud = mdl.dp_audit.as_ref().expect("dp_audit missing");
        let size_mb = mdl.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
        let active_pumas = mdl.geo.as_ref().map_or(0, |g| g.puma_entries.len());

        // Evaluate Seed 202612 SQL suite
        let (_, m2_rel, u2) = eval_batch(&q_2way, &ex_2, n, |q| mdl.evaluate_query(&q.predicates, None));
        let (_, m3_rel, u3) = eval_batch(&q_3way, &ex_3, n, |q| mdl.evaluate_query(&q.predicates, None));
        let (_, m4_rel, u4) = eval_batch(&q_4way, &ex_4, n, |q| mdl.evaluate_query(&q.predicates, None));
        let (_, ms_rel, _) = eval_batch(&q_sum, &ex_s, elep_scale, |q| mdl.evaluate_query(&q.predicates, q.target_idx));
        let q_us = (u2 + u3 + u4) / 3.0;

        let (_, grp) = mdl.evaluate_group_by(&g_preds, None, state_pos);
        let gb_mae = ex_st.iter().enumerate().map(|(s, &e)| ((grp[s] - e) * n).abs()).sum::<f64>()
            / (ex_st.len() as f64);

        let mut rare_rels = Vec::new();
        for (ri, rq) in rare_qs.iter().enumerate() {
            let tr = ex_rare[ri] * n;
            let est = mdl.evaluate_query(&rq.predicates, None) * n;
            let rel = if tr > 0.0 { 100.0 * (est - tr).abs() / tr } else { 0.0 };
            rare_rels.push(rel);
        }
        let rare_mean_rel = rare_rels.iter().sum::<f64>() / (rare_rels.len().max(1) as f64);

        // Sampling + Path C audit + Heaps + Pop W1
        let t0_s = Instant::now();
        let samples = mdl.sample_unconditional_batch(n_uncond, 2026_7700 + gi as u64);
        let s20k_ms = t0_s.elapsed().as_secs_f64() * 1e3;
        let valid_cnt = samples.iter().filter(|p| p.verify_encoding_invariants(&schema)).count();
        let valid_pct = 100.0 * (valid_cnt as f64) / (samples.len().max(1) as f64);

        let mut crng = ChaCha8Rng::seed_from_u64(2026_8800 + gi as u64);
        let t0_c = Instant::now();
        let c_samps = mdl.sample_conditional(&ca_preds, n_cond, &mut crng);
        let c1k_ms = t0_c.elapsed().as_secs_f64() * 1e3;

        let bias_rep = ctx.audit_model(label, &table, &schema, &samples, &c_samps, |p| {
            mdl.evaluate_query(p, None)
        });
        let heaps = measure_heaps_samples(&table, &schema, &samples);
        let pop_w1 = measure_pop_w1_samples(&full_sorted, &schema, &samples);

        eprintln!(
            "  DONE in {build_secs:.1}s | eps_GDP={:.4} (CKS={:.2}, BS={:.2}, rho={:.5}) | M={} cells | PUMAs={} | {size_mb:.2} MB | valid={valid_pct:.2}%",
            aud.certified_eps_gdp, aud.certified_eps_zcdp_cks, aud.certified_eps_zcdp_bs, aud.total_rho,
            mdl.num_cells(), active_pumas
        );
        eprintln!(
            "  SQL: 2w={m2_rel:.2}% | 3w={m3_rel:.2}% | 4w={m4_rel:.2}% | SUM(ELEP)={ms_rel:.2}% | GB={gb_mae:.1} HHs | Rare={:.1}/{:.1}/{:.1}/{:.1}/{:.1}% (avg={rare_mean_rel:.1}%)",
            rare_rels[0], rare_rels[1], rare_rels[2], rare_rels[3], rare_rels[4]
        );
        eprintln!(
            "  Path C: Lin pMSE={:.5} (AUC={:.4}) | NL pMSE={:.5} (AUC={:.4}) | InvST-PUMA={:.2}% | 1-Way={:.5} | PairCov={:.5} | SelfCons={:.2}σ | 10-Sm-St={:.2}/{:.2}pp | Top20PUMA={:.1}%",
            bias_rep.lin_pmse, bias_rep.lin_auc, bias_rep.nl_pmse, bias_rep.nl_auc, bias_rep.invalid_sp_pct,
            bias_rep.mean_1way_err, bias_rep.pair_cov_rmse, bias_rep.self_cons_mean_z,
            bias_rep.small_state_analytic_mae_pp, bias_rep.small_state_sample_mae_pp, bias_rep.sp_2way_sample_rel_pct
        );
        if quick || diag_nl || bias_rep.nl_pmse > 0.012 {
            eprintln!("  Top NL splits: {:?}", &bias_rep.top_nl_splits[..bias_rep.top_nl_splits.len().min(6)]);
        }
        if quick {
            eprintln!("  Top Lin leaks: {:?}", &bias_rep.top_lin_features[..bias_rep.top_lin_features.len().min(6)]);
            let avg_gr: f64 = mdl.cells.iter().map(|c| c.glob_rank as f64).sum::<f64>() / mdl.cells.len().max(1) as f64;
            eprintln!("  Cell diag: avg_glob_rank={avg_gr:.2} | min_cell={} | med_cell={}", mdl.min_cell_size(), {
                let mut sz: Vec<usize> = mdl.cells.iter().map(|c| c.count).collect();
                sz.sort_unstable();
                sz[sz.len() / 2]
            });
            let mut w2: Vec<(f64, usize, f64, f64)> = q_2way.iter().enumerate().map(|(i, q)| {
                let tr = ex_2[i] * n;
                let es = mdl.evaluate_query(&q.predicates, None) * n;
                let rel = if tr >= 100.0 { 100.0 * (es - tr).abs() / tr } else { 0.0 };
                (rel, i, tr, es)
            }).collect();
            w2.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!("  Worst 6 q_2way:");
            for &(rel, i, tr, es) in w2.iter().take(6) {
                let p = &q_2way[i].predicates;
                eprintln!("    {:22} & {:22} | true={tr:8.0} est={es:8.0} ({rel:.1}%)",
                    table.columns[p[0].0].name, table.columns[p[1].0].name);
            }
            let mut ws: Vec<(f64, usize, f64, f64)> = q_sum.iter().enumerate().map(|(i, q)| {
                let tr = ex_s[i] * elep_scale;
                let es = mdl.evaluate_query(&q.predicates, q.target_idx) * elep_scale;
                let rel = if tr >= 100.0 { 100.0 * (es - tr).abs() / tr } else { 0.0 };
                (rel, i, tr, es)
            }).collect();
            ws.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!("  Worst 6 q_sum:");
            for &(rel, i, tr, es) in ws.iter().take(6) {
                let p = &q_sum[i].predicates;
                eprintln!("    SUM(ELEP) {:18} & {:18} | true={tr:10.0} est={es:10.0} ({rel:.1}%)",
                    table.columns[p[0].0].name, table.columns[p[1].0].name);
            }
        }
        eprintln!(
            "  Heaps/W1: VALP_heap={:.1}% ($500k={:.2}%, $1M={:.2}%) | ELEP_$10={:.1}% | PINCP<=HINCP={:.2}% | NP1_eq={:.2}% | PopW1=${:.0}/${:.0}/${:.1}/${:.0}",
            heaps.valp_heap_pct, heaps.valp_500k_pct, heaps.valp_1m_pct, heaps.elep_10grid_pct,
            heaps.pincp_le_hincp_pct, heaps.np1_eq_pct, pop_w1[0], pop_w1[1], pop_w1[2], pop_w1[3]
        );

        if *k_min == 50 && (*eps - 4.0).abs() < 1e-6 && *max_depth == 10 {
            let _ = writeln!(default_ledger_md, "| Mechanism | Replace-One $\\Delta_2$ | Noise $\\sigma$ | $\\rho_k$ (zCDP) | $\\mu_k$ (GDP) | Share | Details |");
            let _ = writeln!(default_ledger_md, "|---|---:|---:|---:|---:|---:|---|");
            for e in &aud.entries {
                let pct = 100.0 * e.rho / aud.total_rho.max(1e-12);
                let _ = writeln!(
                    default_ledger_md,
                    "| `{}` | `{:.3}` | `{:.2}` | `{:.6}` | `{:.4}` | `{:.1}%` | {} |",
                    e.name, e.sensitivity_l2, e.sigma, e.rho, e.mu, pct, e.note
                );
            }
            let _ = writeln!(
                default_ledger_md,
                "| **TOTAL CERTIFIED** | — | — | **`{:.6}`** | **`{:.4}`** | **`100.0%`** | **Exact $\\mu$-GDP $\\varepsilon={:.4}$ ($\\delta=10^{{-6}}$), CKS2020 $\\varepsilon={:.2}$, BS $\\varepsilon={:.2}$** |",
                aud.total_rho, aud.total_mu, aud.certified_eps_gdp, aud.certified_eps_zcdp_cks, aud.certified_eps_zcdp_bs
            );
        }

        runs.push(DpRunMetrics {
            label: label.clone(),
            k_min: *k_min,
            cert_eps_gdp: aud.certified_eps_gdp,
            cert_eps_cks: aud.certified_eps_zcdp_cks,
            cert_eps_bs: aud.certified_eps_zcdp_bs,
            num_cells: mdl.num_cells(),
            active_pumas,
            size_mb,
            build_secs,
            s20k_ms,
            c1k_ms,
            m2_rel,
            m3_rel,
            m4_rel,
            ms_rel,
            q_us,
            gb_mae,
            rare_rels,
            rare_mean_rel,
            bias_rep,
            heaps,
            pop_w1,
            valid_pct,
        });
    }

    if quick || diag_nl {
        eprintln!("\n[dp-t6c] --quick/--diag-nl mode complete.");
        if quick {
            eprintln!("Budget Ledger:\n{default_ledger_md}");
        }
        return Ok(());
    }

    // =========================================================================
    // Part B: 50/50 Split Out-of-Sample DP Posterior UQ Calibration (`M = 20`)
    // =========================================================================
    eprintln!("\n[dp-t6c] running 50/50 split Out-of-Sample DP Posterior UQ Calibration (M=20 draws, 45 targets)...");
    let train_idx: Vec<usize> = (0..table.num_rows).step_by(2).collect();
    let test_idx: Vec<usize> = (1..table.num_rows).step_by(2).collect();
    let train_tbl = slice_bittable(&table, &train_idx);
    let test_tbl = slice_bittable(&table, &test_idx);
    let n_test = test_tbl.num_rows as f64;

    let mut st_counts: Vec<(usize, usize)> = state_attr
        .col_ids
        .iter()
        .enumerate()
        .map(|(si, &cid)| {
            let c = (0..test_tbl.num_rows).filter(|&r| test_tbl.get_bit(r, cid)).count();
            (si, c)
        })
        .collect();
    st_counts.sort_by_key(|x| x.1);
    let probes = [valp1m, elep400, hincp200k, veh2];
    let mut uq_queries: Vec<(String, Vec<(usize, bool)>)> = Vec::new();
    for &(si, _) in st_counts.iter().take(10) {
        let scid = state_attr.col_ids[si];
        let slbl = &state_attr.value_labels[si];
        for &pc in &probes {
            uq_queries.push((
                format!("SmallSt_{slbl} ∧ {}", table.columns[pc].name),
                vec![(scid, false), (pc, false)],
            ));
        }
    }
    for (nm, preds) in &rare_specs {
        uq_queries.push((format!("Rare: {nm}"), preds.clone()));
    }
    let uq_specs: Vec<QuerySpec> = uq_queries
        .iter()
        .enumerate()
        .map(|(i, (nm, p))| QuerySpec {
            id: i, name: nm.clone(), group: "uq".into(), predicates: p.clone(), target_idx: None, weight: 1.0,
        })
        .collect();
    let test_exact = evaluate_exact_batch(&test_tbl, &uq_specs);
    let n_uq = uq_specs.len();

    let uq_configs = [
        ("DP-Tier6C (k=50, ε=4.0)", 50usize, 4.0f64),
        ("DP-Tier6C (k=50, ε=1.0)", 50usize, 1.0f64),
        ("DP-Tier6C (k=250, ε=4.0)", 250usize, 4.0f64),
    ];
    let mut uq_summary_rows: Vec<(String, f64, f64, usize, usize, usize)> = Vec::new();
    for (ui, &(lbl, km, eps)) in uq_configs.iter().enumerate() {
        let cfg_h = DpTier6Config {
            epsilon: eps,
            delta: 1e-6,
            accounting: DpAccountingMode::ExactGaussianDp,
            k_min: km,
            seed: 950_100 + ui as u64,
            ..DpTier6Config::default()
        };
        let dp_half = StanResidualCellTable::build_dp(&train_tbl, &schema, cfg_h)?;
        let t0_d = Instant::now();
        let posts = dp_half.sample_posterior_tables(20, 960_000 + (ui as u64) * 100);
        let draw_ms = t0_d.elapsed().as_secs_f64() * 1e3;

        let (mut cov_p90, mut cov_pr90, mut cov_pr95) = (0usize, 0usize, 0usize);
        let mut mean_sd_rel = 0.0f64;
        for (qi, q) in uq_specs.iter().enumerate() {
            let truth_p = test_exact[qi];
            let draws: Vec<f64> = posts
                .iter()
                .map(|pt| pt.evaluate_query(&q.predicates, None))
                .collect();
            let mean_p = draws.iter().sum::<f64>() / (draws.len() as f64);
            let var_p = draws.iter().map(|v| (v - mean_p).powi(2)).sum::<f64>()
                / ((draws.len() - 1).max(1) as f64);
            let sd_p = var_p.sqrt();
            let sd_t = (mean_p * (1.0 - mean_p) / n_test).sqrt();
            let sd_pred = (var_p + sd_t * sd_t).sqrt();
            if mean_p > 1e-6 {
                mean_sd_rel += 100.0 * sd_p / mean_p;
            }
            if truth_p >= mean_p - 1.645 * sd_p && truth_p <= mean_p + 1.645 * sd_p {
                cov_p90 += 1;
            }
            if truth_p >= mean_p - 1.645 * sd_pred && truth_p <= mean_p + 1.645 * sd_pred {
                cov_pr90 += 1;
            }
            if truth_p >= mean_p - 1.960 * sd_pred && truth_p <= mean_p + 1.960 * sd_pred {
                cov_pr95 += 1;
            }
        }
        mean_sd_rel /= n_uq as f64;
        eprintln!(
            "  UQ {lbl}: draw={draw_ms:.0} ms | mean_param_SD={mean_sd_rel:.2}% | param90={cov_p90}/{n_uq} | pred90={cov_pr90}/{n_uq} | pred95={cov_pr95}/{n_uq}"
        );
        uq_summary_rows.push((lbl.to_string(), draw_ms, mean_sd_rel, cov_p90, cov_pr90, cov_pr95));
    }

    // Write comprehensive benchmark report to `out/dp_tier6c_bench.md`
    let mut md = String::new();
    let _ = writeln!(md, "# Provably Differentially Private Tier 6C (`DP-Tier6C`) Benchmark Report (`1,343,045 × 145` ACS PUMS)\n");
    let _ = writeln!(md, "## Privacy Guarantee & Architecture\n");
    let _ = writeln!(md, "- **End-to-end pure DP from scratch:** Zero non-private checkpoints or cached partitions touched (`StanResidualCellTable::build_dp(&table, &schema, cfg)` reads ONLY raw `BitTable` through [`DpBudgetLedger`] + public `NativeSchema` + public US Census FIPS graph + public continuous rounding grids).");
    let _ = writeln!(md, "- **Bounded (replace-one) exact $\\mu$-GDP / $\\rho$-zCDP:** Every data-touching step (`M1..M8b`) is a pure Gaussian mechanism with proved replace-one $L_2$ sensitivity; exact adaptive composition certifies $\\varepsilon_{{\\text{{GDP}}}}(\\delta=10^{{-6}}) \\le \\varepsilon_{{\\text{{target}}}}$ alongside conservative Canonne–Kamath–Steinke (2020) and Bun–Steinke (2016) zCDP bounds.");
    let _ = writeln!(md, "- **Minimum noisy cell/PUMA/heap floor:** Strictly enforced `k_min >= 50` on noisy counts only (zero support leakage!).");
    let _ = writeln!(md, "- Raw bit-packed dataset: **{raw_mb:.2} MB** (`1,343,045` rows × `1,351` binary cols + `4` continuous targets).\n");

    let _ = writeln!(md, "## 1. Privacy–Floor Frontier (`k_min` × `ε`, δ = 10⁻⁶): SQL Query Accuracy & Size\n");
    let _ = writeln!(md, "| Model | `k_min` | $\\varepsilon_{{\\text{{GDP}}}}$ | $\\varepsilon_{{\\text{{CKS}}}}$ | $\\varepsilon_{{\\text{{BS}}}}$ | Cells | Active PUMAs | Size (MB) | Build (s) | 2-Way Rel% | 3-Way Rel% | 4-Way Rel% | SUM(ELEP) Rel% | GROUP BY ST (HHs) | Rare 5/6-Way Avg% | Query (µs) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &runs {
        let _ = writeln!(
            md,
            "| {} | `{}` | `{:.3}` | `{:.2}` | `{:.2}` | `{}` | `{}` | `{:.2}` | `{:.1}` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.1}` | `{:.1}%` | `{:.0}` |",
            r.label, r.k_min, r.cert_eps_gdp, r.cert_eps_cks, r.cert_eps_bs, r.num_cells, r.active_pumas,
            r.size_mb, r.build_secs, r.m2_rel, r.m3_rel, r.m4_rel, r.ms_rel, r.gb_mae, r.rare_mean_rel, r.q_us
        );
    }
    let _ = writeln!(md, "| *Non-DP Tier 6C-High (ref)* | `500` | `∞` | `∞` | `∞` | `2,016` | `654` | `6.06` | `29.4` | `5.35%` | `5.66%` | `6.73%` | `5.05%` | `94.3` | `7.1%` | `582` |");
    let _ = writeln!(md, "| *Non-DP Path B BayesSeq SIS (ref)* | `—` | `∞` | `∞` | `∞` | `—` | `1,008` | `14.98` | `57.9` | `9.94%` | `15.73%` | `16.00%` | `8.14%` | `112.5` | `11.4%` | `4,113` |\n");

    let _ = writeln!(md, "## 2. Path C Synthetic-Data Bias & Adversarial Discriminator Audit (`20,000` Uncond + `1,000` Cond CA)\n");
    let _ = writeln!(md, "| Model | Valid% | Lin pMSE | Lin AUC | NL GBDT pMSE | NL AUC | Inv (ST,PUMA)% | 1-Way MAE | Pair Cov RMSE | Self-Cons (z) | 10-Sm-St An/Sam (pp) | Top-20 (ST,PUMA) Rel% | 20k/1k Sample (ms) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| **Real Held-Out Reference** | `100.0%` | `{:.5}` | `{:.4}` | `{:.5}` | `{:.4}` | `{:.2}%` | `{:.5}` | `{:.5}` | `—` | `{:.2} / {:.2}` | `{:.1}%` | `—` |",
        rep_real.lin_pmse, rep_real.lin_auc, rep_real.nl_pmse, rep_real.nl_auc,
        rep_real.invalid_sp_pct, rep_real.mean_1way_err, rep_real.pair_cov_rmse,
        rep_real.small_state_analytic_mae_pp, rep_real.small_state_sample_mae_pp, rep_real.sp_2way_sample_rel_pct
    );
    for r in &runs {
        let b = &r.bias_rep;
        let _ = writeln!(
            md,
            "| {} | `{:.1}%` | `{:.5}` | `{:.4}` | `{:.5}` | `{:.4}` | `{:.2}%` | `{:.5}` | `{:.5}` | `{:.2}σ` | `{:.2} / {:.2}` | `{:.1}%` | `{:.0} / {:.0}` |",
            r.label, r.valid_pct, b.lin_pmse, b.lin_auc, b.nl_pmse, b.nl_auc, b.invalid_sp_pct,
            b.mean_1way_err, b.pair_cov_rmse, b.self_cons_mean_z,
            b.small_state_analytic_mae_pp, b.small_state_sample_mae_pp, b.sp_2way_sample_rel_pct,
            r.s20k_ms, r.c1k_ms
        );
    }
    let _ = writeln!(md, "| *Non-DP Tier 6C-High (ref)* | `100.0%` | `0.01415` | `0.5477` | `0.00043` | `0.5199` | `0.00%` | `0.00114` | `0.00086` | `0.77σ` | `0.28 / 3.93` | `12.9%` | `75 / 8` |");
    let _ = writeln!(md, "| *Non-DP Path B BayesSeq (ref)* | `100.0%` | `0.01454` | `0.5410` | `0.00124` | `0.5618` | `0.00%` | `0.00163` | `0.00089` | `0.79σ` | `0.57 / 4.07` | `16.4%` | `73 / 17` |\n");

    let _ = writeln!(md, "## 3. Continuous Rounding Heaps, Dominance Invariants, & Full-1.34M Population W1\n");
    let _ = writeln!(md, "| Model | VALP Heaps% | VALP $500k% | VALP $1M% | ELEP $10-Grid% | PINCP ≤ HINCP% | NP_1 ⇒ PINCP==HINCP% | Pop W1 PINCP / HINCP / ELEP / VALP |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---|");
    let _ = writeln!(
        md,
        "| **Real ACS PUMS** | `{:.1}%` | `{:.2}%` | `{:.2}%` | `{:.1}%` | `{:.2}%` | `{:.2}%` | *(ground truth)* |",
        h_real.valp_heap_pct, h_real.valp_500k_pct, h_real.valp_1m_pct, h_real.elep_10grid_pct,
        h_real.pincp_le_hincp_pct, h_real.np1_eq_pct
    );
    for r in &runs {
        let h = &r.heaps;
        let _ = writeln!(
            md,
            "| {} | `{:.1}%` | `{:.2}%` | `{:.2}%` | `{:.1}%` | `{:.2}%` | `{:.2}%` | `${:.0} / ${:.0} / ${:.1} / ${:.0}` |",
            r.label, h.valp_heap_pct, h.valp_500k_pct, h.valp_1m_pct, h.elep_10grid_pct,
            h.pincp_le_hincp_pct, h.np1_eq_pct, r.pop_w1[0], r.pop_w1[1], r.pop_w1[2], r.pop_w1[3]
        );
    }
    let _ = writeln!(md, "| *Non-DP Tier 6C-High (ref)* | `28.7%` | `4.14%` | `1.79%` | `99.8%` | `100.00%` | `100.00%` | `$478 / $722 / $1.0 / $1,905` |");
    let _ = writeln!(md, "| *Non-DP Path B BayesSeq (ref)* | `27.4%` | `3.73%` | `1.67%` | `99.8%` | `99.34%` | `99.91%` | `$1,110 / $1,904 / $1.3 / $3,472` |\n");

    let _ = writeln!(md, "## 4. Rare 5/6-Way Slice Errors (Relative % Error vs Exact ACS)\n");
    let _ = writeln!(md, "| Model | CA PUMA_00700 | TX PUMA_00100 | CA 6-Way $1M | HI 5-Way $1M | AK 5-Way | Mean Rel% |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    for r in &runs {
        let _ = writeln!(
            md,
            "| {} | `{:.1}%` | `{:.1}%` | `{:.1}%` | `{:.1}%` | `{:.1}%` | `{:.1}%` |",
            r.label, r.rare_rels[0], r.rare_rels[1], r.rare_rels[2], r.rare_rels[3], r.rare_rels[4], r.rare_mean_rel
        );
    }
    let _ = writeln!(md, "| *Non-DP Tier 6C-High (ref)* | `3.0%` | `6.2%` | `3.1%` | `3.5%` | `19.6%` | `7.1%` |");
    let _ = writeln!(md, "| *Non-DP Path B BayesSeq SIS (ref)* | `5.5%` | `7.8%` | `13.9%` | `9.3%` | `20.5%` | `11.4%` |\n");

    let _ = writeln!(md, "## 5. 50/50 Split Out-of-Sample DP Posterior Credible Interval Calibration (`M = 20`, 45 Targets)\n");
    let _ = writeln!(md, "| Model | 20-Draw UQ Time (ms) | Mean Param SD% | Param 90% Cov | Pred 90% Cov | Pred 95% Cov |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|");
    for (lbl, ms, sd, p90, pr90, pr95) in &uq_summary_rows {
        let _ = writeln!(
            md,
            "| {} | `{:.0}` | `{:.2}%` | `{}/{n_uq}` ({:.0}%) | `{}/{n_uq}` ({:.0}%) | `{}/{n_uq}` ({:.0}%) |",
            lbl, ms, sd, p90, 100.0 * (*p90 as f64) / (n_uq as f64),
            pr90, 100.0 * (*pr90 as f64) / (n_uq as f64),
            pr95, 100.0 * (*pr95 as f64) / (n_uq as f64)
        );
    }
    let _ = writeln!(md, "| *Non-DP Tier 6C-High (ref)* | `732` | `8.01%` | `32/45` (71%) | `41/45` (91%) | `44/45` (98%) |");
    let _ = writeln!(md, "| *Non-DP Path B BayesSeq (ref)* | `640` | `13.79%` | `38/45` (84%) | `41/45` (91%) | `43/45` (96%) |\n");

    let _ = writeln!(md, "## 6. Audited Privacy Budget Ledger (`DP-Tier6C`, `k_min = 50`, `ε = 4.0`, `δ = 10⁻⁶`)\n");
    let _ = writeln!(md, "{default_ledger_md}");

    std::fs::create_dir_all(out_md.parent().unwrap()).map_err(|e| format!("mkdir: {e}"))?;
    std::fs::write(&out_md, &md).map_err(|e| format!("write {}: {e}", out_md.display()))?;
    eprintln!("\n[dp-t6c] saved full report -> {}", out_md.display());
    Ok(())
}
