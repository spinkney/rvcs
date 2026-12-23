//! Benchmark for CV-Inspired Tier 6 Flow Upgrades:
//!   1. Inference-side 3D-Gaussian-Splatting-style Tiled Super-Resolution Bank (`R = 32,768`,
//!      per-tile exact upper-bound culling) on Legacy Tier 6B (`neural_flow_stan_tensor`).
//!   2. Generator-side Coarse-to-Fine VQ-Codebook + 1-Step Conditional Residual Flow
//!      (`ctf_flow_stan_tensor`, `K ≈ 510` pure-state prototypes × `M_sub = 64` = `32,640` native
//!      tiles) + Query-Time Foveated Local Zoom + Path C Synthetic-Bias Audit.

use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::BitTable;
use cellpack::flow_superres::{TileEvalStats, TiledFlowBank};
use cellpack::native_schema::NativePerson;
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::synth_audit::AuditContext;
use cellpack::tensor_t6::StanTensorTable;

enum Engine<'a> {
    Flat(&'a StanTensorTable),
    Tiled(&'a TiledFlowBank),
    MipmapLod(&'a TiledFlowBank, f64, f64, usize, Option<(f64, usize, usize)>),
}

impl<'a> Engine<'a> {
    fn eval(&self, q: &QuerySpec) -> (f64, Option<TileEvalStats>) {
        match self {
            Engine::Flat(t) => (t.evaluate_query(&q.predicates, q.target_idx), None),
            Engine::Tiled(b) => {
                let (v, st) = b.evaluate_query_tiled_with_stats(&q.predicates, q.target_idx);
                (v, Some(st))
            }
            Engine::MipmapLod(b, hi_c, mid_c, m1, fov) => {
                let (v, st) = b.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, *hi_c, *mid_c, *m1, *fov);
                (v, Some(st))
            }
        }
    }
}

struct BatchRes {
    abs_err: f64,
    rel_err: f64,
    us_per_q: f64,
    mean_atom_pct: f64,
}

fn eval_batch(engine: &Engine<'_>, queries: &[QuerySpec], exact: &[f64], scale: f64) -> BatchRes {
    if let Some(q0) = queries.first() {
        let _ = engine.eval(q0);
    }
    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let mut atom_pct_sum = 0.0f64;
    let mut stat_cnt = 0usize;

    let t0 = Instant::now();
    for (i, q) in queries.iter().enumerate() {
        let (est_raw, st_opt) = engine.eval(q);
        let est = est_raw * scale;
        let truth = exact[i] * scale;
        let err = (est - truth).abs();
        abs_sum += err;
        if truth >= 100.0 {
            rel_sum += 100.0 * err / truth;
            rel_cnt += 1;
        }
        if let Some(st) = st_opt {
            atom_pct_sum += 100.0 * (st.evaluated_atoms as f64) / (st.total_atoms.max(1) as f64);
            stat_cnt += 1;
        }
    }
    let us_per_q = t0.elapsed().as_secs_f64() * 1e6 / (queries.len().max(1) as f64);
    BatchRes {
        abs_err: abs_sum / (queries.len().max(1) as f64),
        rel_err: rel_sum / (rel_cnt.max(1) as f64),
        us_per_q,
        mean_atom_pct: if stat_cnt > 0 {
            atom_pct_sum / (stat_cnt as f64)
        } else {
            100.0
        },
    }
}

fn main() -> Result<(), String> {
    let legacy_only = std::env::args().any(|a| a == "--legacy-only");
    let run_audit = std::env::args().any(|a| a == "--audit");
    let ctf_path = PathBuf::from(
        std::env::args()
            .skip_while(|a| a != "--ctf")
            .nth(1)
            .unwrap_or_else(|| "/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow/model.cpkt6".into()),
    );
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let legacy_flow_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_flow/model.cpkt6");
    let out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/flow_superres_bench.md");

    eprintln!("[flow-superres] loading BitTable...");
    let table = BitTable::load(&data_path)?;
    let n = table.num_rows as f64;
    let means = table.col_means();

    // Build IDENTICAL Seed 202612 query suite as `tier6c_bench.rs`
    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let get = |name: &str| -> usize { *col_map.get(name).unwrap_or_else(|| panic!("missing {name}")) };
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
    let st_ca = get("STATE_06");
    let st_tx = get("STATE_48");
    let st_fl = get("STATE_12");
    let st_ny = get("STATE_36");
    let st_hi = get("STATE_15");
    let st_ak = get("STATE_02");
    let puma_00700 = get("PUMA_00700");
    let puma_00100 = get("PUMA_00100");

    let named = vec![
        QuerySpec { id: 0, name: "VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "CA ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "TX ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 3, name: "TEN_1 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(ten1, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 4, name: "HFL_3 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(hfl3, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 5, name: "HINCP≥$100k ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "named".into(), predicates: vec![(hincp100k, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 6, name: "SUM(ELEP $/mo) VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "sum_elep".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(2), weight: 1.0 },
        QuerySpec { id: 7, name: "SUM(HINCP $/yr) VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "sum_hincp".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(1), weight: 1.0 },
    ];

    let rare = vec![
        QuerySpec { id: 0, name: "CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "rare".into(), predicates: vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(), group: "rare".into(), predicates: vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1".into(), group: "rare".into(), predicates: vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 3, name: "HI ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1".into(), group: "rare".into(), predicates: vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 4, name: "AK ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1".into(), group: "rare".into(), predicates: vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)], target_idx: None, weight: 1.0 },
    ];

    let mut rng = ChaCha8Rng::seed_from_u64(202612);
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
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) { c2.push(x); }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_3w {
        let mut c3 = Vec::new();
        if i < n_3w / 3 {
            let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == a { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            c3 = vec![top_states[rng.gen_range(0..top_states.len())], a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) { c3.push(x); }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_4w {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) { c4.push(x); }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_sum {
        let mut c2 = Vec::new();
        if i < n_sum / 2 {
            c2.push(elep200);
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == elep200 { b = core_q_cols[rng.gen_range(0..core_q_cols.len())]; }
            c2.push(b);
        } else {
            while c2.len() < 2 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) { c2.push(x); }
            }
        }
        q_sum.push(QuerySpec { id: i, name: format!("qs_{i}"), group: "sum".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: Some(2), weight: 1.0 });
    }

    eprintln!("[flow-superres] computing exact ground truth...");
    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_rare = evaluate_exact_batch(&table, &rare);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);

    // Exact GROUP BY STATE for `VEH_2 ∧ ELEP≥$200 ∧ MAR_1`
    let t0_fl4 = Instant::now();
    let fl_4k = StanTensorTable::load(&legacy_flow_path, 4096)?;
    let ms_fl4 = t0_fl4.elapsed().as_secs_f64() * 1e3;

    let schema = &fl_4k.schema;
    let state_cat_pos = schema
        .cat_attr_indices
        .iter()
        .position(|&ai| schema.attributes[ai].name == "STATE")
        .unwrap();
    let state_ai = schema.cat_attr_indices[state_cat_pos];
    let n_states = schema.attributes[state_ai].num_classes;
    let mut exact_gb_state = vec![0.0f64; n_states];
    for s in 0..n_states {
        let col_s = schema.attributes[state_ai].col_ids[s];
        let q = QuerySpec {
            id: s,
            name: format!("gb_{s}"),
            group: "gb".into(),
            predicates: vec![(col_s, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        };
        exact_gb_state[s] = evaluate_exact_batch(&table, &[q])[0] * n;
    }

    eprintln!("[flow-superres] loading Legacy Tier 6B 32k bank + 256-tile clustering...");
    let t0_fl32 = Instant::now();
    let (fl_32k_raw, zs_32k) = StanTensorTable::load_with_latents(&legacy_flow_path, 32_768)?;
    let ms_fl32_mat = t0_fl32.elapsed().as_secs_f64() * 1e3;

    let t0_tile = Instant::now();
    let fl_32k_tiled = TiledFlowBank::from_stan_table(fl_32k_raw, zs_32k.as_deref(), 256, 0.002);
    let ms_fl32_tile = t0_tile.elapsed().as_secs_f64() * 1e3;

    let mut fl_32k_tiled_e05 = fl_32k_tiled.clone();
    fl_32k_tiled_e05.cull_eps = 0.005;

    // Verify exact culling truncation error against unculled 32k scan!
    let mut max_cull_rel_02 = 0.0f64;
    for q in q_2way.iter().chain(q_3way.iter()).chain(q_4way.iter()).chain(rare.iter()) {
        let ex_scan = fl_32k_tiled.table.evaluate_query(&q.predicates, q.target_idx);
        let tiled_v = fl_32k_tiled.evaluate_query_tiled(&q.predicates, q.target_idx);
        if ex_scan > 1e-6 {
            max_cull_rel_02 = max_cull_rel_02.max((tiled_v - ex_scan).abs() / ex_scan);
        }
    }
    eprintln!(
        "[flow-superres] Legacy 32k: mat={ms_fl32_mat:.0}ms, tile+idx={ms_fl32_tile:.0}ms, max_cull_rel_diff(eps=0.002)={:.4}%",
        max_cull_rel_02 * 100.0
    );

    // Optional Part 2: Coarse-to-Fine 1-Step Flow checkpoint (both pure neural AND +2KB zero-cell structural rules!)
    let mut ctf_rules_opt = None;
    let ctf_bank_opt = if !legacy_only && ctf_path.exists() {
        eprintln!("[flow-superres] loading CTF 1-Step Flow from {}...", ctf_path.display());
        let t0_c = Instant::now();
        let bank = TiledFlowBank::load_ctf_flow(&ctf_path, 64, 0.002)?;
        let ms_c = t0_c.elapsed().as_secs_f64() * 1e3;
        let mut bank_rules = bank.clone();
        bank_rules.attach_structural_rules(&table, 500);
        let rb = bank_rules.structural_rules_bytes();
        eprintln!(
            "  loaded CTF flow: K={} native tiles, R={} atoms, {:.2} MB (+{} B structural rules), materialized+indexed in {:.0}ms",
            bank.num_tiles,
            bank.table.rank_r,
            bank.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            rb,
            ms_c
        );
        ctf_rules_opt = Some(bank_rules);
        Some((bank, ms_c))
    } else {
        None
    };

    let mut md = String::new();
    writeln!(&mut md, "# CV-Inspired Flow Bank Super-Resolution & Coarse-to-Fine 1-Step Flow Benchmark").unwrap();
    writeln!(&mut md).unwrap();
    writeln!(
        &mut md,
        "- Legacy Tier 6B (`tier6_flow/model.cpkt6`, `{:.2} MB`): 4k load = `{ms_fl4:.0} ms`; 32k mat = `{ms_fl32_mat:.0} ms` + 256-tile cluster/index = `{ms_fl32_tile:.0} ms` (max culling rel diff vs full 32k scan = `{:.4}%`).",
        fl_4k.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
        max_cull_rel_02 * 100.0
    ).unwrap();
    if let Some((ref ctf, ms_c)) = ctf_bank_opt {
        writeln!(
            &mut md,
            "- **Tier 6B-CV Coarse-to-Fine 1-Step Flow** (`{}`, `{:.2} MB`): `K = {}` native pure-state tiles × `64` particles = `R = {}` atoms, 1-step materialize + index = `{ms_c:.0} ms`.",
            ctf_path.display(),
            ctf.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            ctf.num_tiles,
            ctf.table.rank_r
        ).unwrap();
    }
    writeln!(&mut md).unwrap();

    let mut rows: Vec<(String, f64, Engine<'_>)> = vec![
        (
            "Tier 6B Legacy (flat 4k)".into(),
            fl_4k.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            Engine::Flat(&fl_4k),
        ),
        (
            "Tier 6B Legacy (flat 32k unculled)".into(),
            fl_32k_tiled.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            Engine::Flat(&fl_32k_tiled.table),
        ),
        (
            "Tier 6B Legacy (tiled 32k, eps=0.2%)".into(),
            fl_32k_tiled.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            Engine::Tiled(&fl_32k_tiled),
        ),
        (
            "Tier 6B Legacy (Mipmap LOD 32k)".into(),
            fl_32k_tiled.total_compressed_bytes() as f64 / (1024.0 * 1024.0),
            Engine::MipmapLod(&fl_32k_tiled, 0.45, 1.0, 24, None),
        ),
    ];
    let _ = &fl_32k_tiled_e05;
    if let Some((ref ctf, _)) = ctf_bank_opt {
        let mb = ctf.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
        rows.push(("Tier 6B-CV 1-Step (flat 32k unculled)".into(), mb, Engine::Flat(&ctf.table)));
        rows.push(("Tier 6B-CV 1-Step (tiled 32k, eps=0.2%)".into(), mb, Engine::Tiled(ctf)));
        rows.push((
            "Tier 6B-CV 1-Step (Mipmap LOD 32k)".into(),
            mb,
            Engine::MipmapLod(ctf, 0.45, 1.0, 24, None),
        ));
        if let Some(ref ctf_r) = ctf_rules_opt {
            let mb_r = ctf_r.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
            rows.push((
                "Tier 6B-CV 1-Step (+2KB struct, Mipmap LOD 33k)".into(),
                mb_r,
                Engine::MipmapLod(ctf_r, 0.45, 1.0, 24, None),
            ));
        }
        rows.push((
            "Tier 6B-CV 1-Step (Mipmap LOD + Foveated Zoom)".into(),
            mb,
            Engine::MipmapLod(ctf, 0.45, 1.0, 24, Some((48.0, 256, 12))),
        ));
    }

    writeln!(&mut md, "## 1. Batch SQL Aggregation Benchmark (Seed `202612`)").unwrap();
    writeln!(&mut md).unwrap();
    writeln!(&mut md, "| Model | Size (MB) | 2-way (HHs / Rel%) | 3-way (HHs / Rel%) | 4-way (HHs / Rel%) | `SUM(ELEP)` Rel% | 3-way Latency (µs/q) | 3-way Atoms Scanned |").unwrap();
    writeln!(&mut md, "|---|---:|---:|---:|---:|---:|---:|---:|").unwrap();

    for (label, mb, eng) in &rows {
        let r2 = eval_batch(eng, &q_2way, &ex_2, n);
        let r3 = eval_batch(eng, &q_3way, &ex_3, n);
        let r4 = eval_batch(eng, &q_4way, &ex_4, n);
        let rs = eval_batch(eng, &q_sum, &ex_s, n * 600.0);
        let line = format!(
            "| {label} | {mb:.2} | {:.1} ({:.2}%) | {:.1} ({:.2}%) | {:.1} ({:.2}%) | {:.2}% | {:.1} | {:.1}% |",
            r2.abs_err, r2.rel_err, r3.abs_err, r3.rel_err, r4.abs_err, r4.rel_err, rs.rel_err, r3.us_per_q, r3.mean_atom_pct
        );
        eprintln!("{line}");
        writeln!(&mut md, "{line}").unwrap();
    }

    // Rare 5-way / 6-way stress test + per-query latency & atoms scanned
    writeln!(&mut md).unwrap();
    writeln!(&mut md, "## 2. Rare 5-Way / 6-Way Query Stress Test").unwrap();
    writeln!(&mut md).unwrap();
    write!(&mut md, "| Rare Query | True |").unwrap();
    for (label, _, _) in &rows {
        if label.contains("flat 32k") || label.contains("tiled 32k") {
            continue;
        }
        write!(&mut md, " {label} |").unwrap();
    }
    writeln!(&mut md).unwrap();
    write!(&mut md, "|---|---:|").unwrap();
    for (label, _, _) in &rows {
        if label.contains("flat 32k") || label.contains("tiled 32k") {
            continue;
        }
        write!(&mut md, "---:|").unwrap();
    }
    writeln!(&mut md).unwrap();
    for (i, q) in rare.iter().enumerate() {
        let truth = ex_rare[i] * n;
        write!(&mut md, "| {} | {:.0} |", q.name, truth).unwrap();
        for (label, _, eng) in &rows {
            if label.contains("flat 32k") || label.contains("tiled 32k") {
                continue;
            }
            let t0 = Instant::now();
            let (est_raw, st_opt) = eng.eval(q);
            let us = t0.elapsed().as_secs_f64() * 1e6;
            let est = est_raw * n;
            let rel = 100.0 * (est - truth).abs() / truth.max(1.0);
            if let Some(st) = st_opt {
                write!(
                    &mut md,
                    " {:.1} ({:.1}%, {:.0}µs, {:.1}% atoms{}) |",
                    est,
                    rel,
                    us,
                    100.0 * (st.evaluated_atoms as f64) / (st.total_atoms.max(1) as f64),
                    if st.zoomed_tiles > 0 {
                        format!(", +{}z", st.zoomed_atoms)
                    } else {
                        String::new()
                    }
                ).unwrap();
            } else {
                write!(&mut md, " {:.1} ({:.1}%, {:.0}µs) |", est, rel, us).unwrap();
            }
        }
        writeln!(&mut md).unwrap();
    }

    // Named 8 queries
    writeln!(&mut md).unwrap();
    writeln!(&mut md, "## 3. Named Queries & `GROUP BY STATE`").unwrap();
    writeln!(&mut md).unwrap();
    let gb_preds = [(veh2, false), (elep200, false), (mar1, false)];
    let gb_check = |name: &str, est_tot: f64, est_g: &[f64], us: f64| -> String {
        let mae: f64 = est_g
            .iter()
            .zip(exact_gb_state.iter())
            .map(|(&e, &t)| (e * n - t).abs())
            .sum::<f64>()
            / (n_states as f64);
        let sum_g: f64 = est_g.iter().sum();
        format!("- **{name}:** `GROUP BY STATE` MAE = `{mae:.1} HHs` (`{us:.1} µs`, sum gap `{:.2e}`)", (sum_g - est_tot).abs())
    };
    {
        let t0 = Instant::now();
        let (tot, g) = fl_4k.evaluate_group_by(&gb_preds, None, state_cat_pos);
        let s = gb_check("Tier 6B Legacy (4k)", tot, &g, t0.elapsed().as_secs_f64() * 1e6);
        eprintln!("{s}");
        writeln!(&mut md, "{s}").unwrap();
    }
    {
        let t0 = Instant::now();
        let (tot, g) = fl_32k_tiled.evaluate_group_by_tiled(&gb_preds, None, state_cat_pos);
        let s = gb_check("Tier 6B Legacy (tiled 32k)", tot, &g, t0.elapsed().as_secs_f64() * 1e6);
        eprintln!("{s}");
        writeln!(&mut md, "{s}").unwrap();
    }
    if let Some((ref ctf, _)) = ctf_bank_opt {
        let t0 = Instant::now();
        let (tot, g) = ctf.evaluate_group_by_tiled(&gb_preds, None, state_cat_pos);
        let s = gb_check("Tier 6B-CV 1-Step (tiled 32k)", tot, &g, t0.elapsed().as_secs_f64() * 1e6);
        eprintln!("{s}");
        writeln!(&mut md, "{s}").unwrap();
    }

    writeln!(&mut md).unwrap();
    write!(&mut md, "| Named Query | True |").unwrap();
    write!(&mut md, " Legacy 4k | Legacy tiled 32k |").unwrap();
    if ctf_bank_opt.is_some() {
        write!(&mut md, " **Tier 6B-CV 1-Step (tiled 32k)** |").unwrap();
    }
    writeln!(&mut md).unwrap();
    write!(&mut md, "|---|---:|---:|---:|").unwrap();
    if ctf_bank_opt.is_some() {
        write!(&mut md, "---:|").unwrap();
    }
    writeln!(&mut md).unwrap();
    for (i, q) in named.iter().enumerate() {
        let sc = match q.target_idx {
            Some(2) => n * 600.0,
            Some(1) => n * 350_000.0,
            _ => n,
        };
        let truth = ex_named[i] * sc;
        let e4 = fl_4k.evaluate_query(&q.predicates, q.target_idx) * sc;
        let e32 = fl_32k_tiled.evaluate_query_tiled(&q.predicates, q.target_idx) * sc;
        let fmt_v = |v: f64| -> String {
            match q.target_idx {
                Some(2) => format!("${:.2}M", v / 1e6),
                Some(1) => format!("${:.2}B", v / 1e9),
                _ => format!("{:.0}", v),
            }
        };
        write!(
            &mut md,
            "| {} | {} | {} ({:.2}%) | {} ({:.2}%) |",
            q.name,
            fmt_v(truth),
            fmt_v(e4),
            100.0 * (e4 - truth).abs() / truth.max(1.0),
            fmt_v(e32),
            100.0 * (e32 - truth).abs() / truth.max(1.0)
        ).unwrap();
        if let Some((ref ctf, _)) = ctf_bank_opt {
            let ec = ctf.evaluate_query_tiled(&q.predicates, q.target_idx) * sc;
            write!(
                &mut md,
                " {} ({:.2}%) |",
                fmt_v(ec),
                100.0 * (ec - truth).abs() / truth.max(1.0)
            ).unwrap();
        }
        writeln!(&mut md).unwrap();
    }

    // Optional Path C Synthetic-Bias Audit
    if run_audit {
        eprintln!("[flow-superres] running Path C Synthetic-Bias Audit (20k uncond + 1k CA cond)...");
        let ca_preds = [(st_ca, false), (veh2, false), (elep200, false), (mar1, false)];
        let (n_uncond, n_cond) = (20_000usize, 1_000usize);
        let ctx = AuditContext::build(&table, schema, n_uncond);
        let mut arng = ChaCha8Rng::seed_from_u64(20261223);
        let mut reports = Vec::new();

        reports.push(ctx.audit_real_reference("Real Held-Out Reference (MC floor)", &table, n_uncond, n_cond, &ca_preds));
        {
            let s: Vec<NativePerson> = (0..n_uncond).map(|_| fl_4k.sample_unconditional(&mut arng)).collect();
            let c = fl_4k.sample_conditional(&ca_preds, n_cond, &mut arng);
            reports.push(ctx.audit_model("Tier 6B Legacy (4k)", &table, schema, &s, &c, |p| fl_4k.evaluate_query(p, None)));
        }
        {
            let s: Vec<NativePerson> = (0..n_uncond).map(|_| fl_32k_tiled.sample_unconditional(&mut arng)).collect();
            let c = fl_32k_tiled.sample_conditional_tiled(&ca_preds, n_cond, &mut arng);
            reports.push(ctx.audit_model("Tier 6B Legacy (tiled 32k)", &table, schema, &s, &c, |p| fl_32k_tiled.evaluate_query_tiled(p, None)));
        }
        if let Some((ref ctf, _)) = ctf_bank_opt {
            let s: Vec<NativePerson> = (0..n_uncond).map(|_| ctf.sample_unconditional(&mut arng)).collect();
            let c = ctf.sample_conditional_tiled(&ca_preds, n_cond, &mut arng);
            reports.push(ctx.audit_model("Tier 6B-CV 1-Step (pure neural, 33k)", &table, schema, &s, &c, |p| ctf.evaluate_query_tiled(p, None)));
        }
        if let Some(ref ctf_r) = ctf_rules_opt {
            if std::env::args().any(|a| a == "--diag-rules") {
                if let Some(ref rules) = ctf_r.structural_rules {
                    let s_pure: Vec<NativePerson> = (0..n_uncond).map(|_| ctf_bank_opt.as_ref().unwrap().0.sample_unconditional(&mut arng)).collect();
                    let s_rule: Vec<NativePerson> = (0..n_uncond).map(|_| ctf_r.sample_unconditional(&mut arng)).collect();
                    let wpr = table.words_per_row;
                    let check_pair = |na: &str, nb: &str| {
                        let ca = get(na);
                        let cb = get(nb);
                        let mut r_tab = [0usize; 4];
                        for row in (0..table.num_rows).step_by(20) {
                            let w = &table.words[row * wpr..(row + 1) * wpr];
                            let a = ((w[ca >> 6] >> (ca & 63)) & 1) as usize;
                            let b = ((w[cb >> 6] >> (cb & 63)) & 1) as usize;
                            r_tab[a * 2 + b] += 1;
                        }
                        let mut p_tab = [0usize; 4];
                        for p in &s_pure {
                            let w = p.to_bit_words(schema);
                            let a = ((w[ca >> 6] >> (ca & 63)) & 1) as usize;
                            let b = ((w[cb >> 6] >> (cb & 63)) & 1) as usize;
                            p_tab[a * 2 + b] += 1;
                        }
                        let mut u_tab = [0usize; 4];
                        for p in &s_rule {
                            let w = p.to_bit_words(schema);
                            let a = ((w[ca >> 6] >> (ca & 63)) & 1) as usize;
                            let b = ((w[cb >> 6] >> (cb & 63)) & 1) as usize;
                            u_tab[a * 2 + b] += 1;
                        }
                        let fmt4 = |t: [usize; 4]| {
                            let s = (t[0] + t[1] + t[2] + t[3]).max(1) as f64;
                            format!("[00:{:.3} 01:{:.3} 10:{:.3} 11:{:.3}]", t[0] as f64 / s, t[1] as f64 / s, t[2] as f64 / s, t[3] as f64 / s)
                        };
                        eprintln!("PAIR {na}({ca}) x {nb}({cb}):\n  real: {}\n  pure: {}\n  rule: {}", fmt4(r_tab), fmt4(p_tab), fmt4(u_tab));
                    };
                    check_pair("ANC2P_999", "ANC_2");
                    check_pair("MAR_1", "HHT_1");
                    check_pair("WATP_NA", "WATFP_3");
                    check_pair("NP_2", "NPF_2");
                    check_pair("HINS1_2", "PRIVCOV_2");
                    let _ = rules;
                }
            }
            let s: Vec<NativePerson> = (0..n_uncond).map(|_| ctf_r.sample_unconditional(&mut arng)).collect();
            let c = ctf_r.sample_conditional_tiled(&ca_preds, n_cond, &mut arng);
            reports.push(ctx.audit_model("Tier 6B-CV 1-Step (+2KB struct rules, 0 cells)", &table, schema, &s, &c, |p| ctf_r.evaluate_query_tiled(p, None)));
        }

        writeln!(&mut md).unwrap();
        writeln!(&mut md, "## 4. Path C Synthetic-Bias Audit (20k Uncond + 1k CA Cond)").unwrap();
        writeln!(&mut md).unwrap();
        writeln!(&mut md, "| Model | Lin AUC | NL GBDT pMSE | NL GBDT AUC | Invalid `(ST,PUMA)`% | 1-Way Err | Pair Cov RMSE | Self-Cons (`z`) | 10-Sm-St An/Sam (pp) | Top-20 `(ST,PUMA)` | Cond CA Mean Err (`H/E/V`) | Tail-Dep pp |").unwrap();
        writeln!(&mut md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|").unwrap();
        for r in &reports {
            let line = format!(
                "| {} | {:.4} | {:.5} | {:.4} | {:.2}% | {:.5} | {:.5} | {:.2}σ | {:.2}/{:.2} | {:.1}% | {:+.0}/{:+.1}/{:+.0} | {:+.1}/{:+.1}/{:+.1} |",
                r.model_name,
                r.lin_auc,
                r.nl_pmse,
                r.nl_auc,
                r.invalid_sp_pct,
                r.mean_1way_err,
                r.pair_cov_rmse,
                r.self_cons_mean_z,
                r.small_state_analytic_mae_pp,
                r.small_state_sample_mae_pp,
                r.sp_2way_sample_rel_pct,
                r.cond_ca_hincp_mean_err,
                r.cond_ca_elep_mean_err,
                r.cond_ca_valp_mean_err,
                r.tail_dep_err_pp[0],
                r.tail_dep_err_pp[1],
                r.tail_dep_err_pp[2],
            );
            eprintln!("{line}");
            writeln!(&mut md, "{line}").unwrap();
        }
        writeln!(&mut md).unwrap();
        for r in &reports {
            let nl_str: Vec<String> = r.top_nl_splits.iter().take(5).map(|(k, v)| format!("`{k}` ({v:.0})")).collect();
            writeln!(&mut md, "- **{}** top GBDT leaks: {}", r.model_name, nl_str.join(", ")).unwrap();
        }
    }

    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    eprintln!("[flow-superres] wrote {}", out_md_path.display());
    Ok(())
}
