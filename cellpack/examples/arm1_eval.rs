use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dae_global::{GlobalAggConfig, GlobalDiffusionLatent};
use cellpack::dae_model::LoadedDaeModel;
use cellpack::dataset::BitTable;
use cellpack::query::{QuerySpec, evaluate_exact_batch};

struct BatchDiag {
    impossible_cnt: usize,
    direct_cnt: usize,
    rare_smc_cnt: usize,
    mean_ess_feasible: f64,
    min_ess_feasible: f64,
    direct_mean_us: f64,
    direct_median_us: f64,
    rare_mean_ms: f64,
}

fn eval_batch_diag(engine: &GlobalDiffusionLatent, queries: &[QuerySpec]) -> BatchDiag {
    let mut impossible_cnt = 0usize;
    let mut direct_cnt = 0usize;
    let mut rare_smc_cnt = 0usize;
    let mut ess_sum = 0.0f64;
    let mut min_ess = f64::INFINITY;
    let mut direct_us = Vec::new();
    let mut rare_ms = Vec::new();

    for q in queries {
        let cond = engine.model.schema.compile_query(&q.predicates, q.target_idx);
        if cond.is_impossible {
            impossible_cnt += 1;
            continue;
        }
        let dir = engine.evaluate_prior_bank_direct(&q.predicates, q.target_idx);
        ess_sum += dir.ess;
        if dir.ess < min_ess {
            min_ess = dir.ess;
        }
        let t0 = Instant::now();
        let _ = engine.evaluate_query(&q.predicates, q.target_idx);
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        if dir.ess >= engine.ess_rejuv_threshold {
            direct_cnt += 1;
            direct_us.push(dt_us);
        } else {
            rare_smc_cnt += 1;
            rare_ms.push(dt_us / 1000.0);
        }
    }
    let feas = (direct_cnt + rare_smc_cnt).max(1) as f64;
    let direct_mean_us = if direct_us.is_empty() {
        0.0
    } else {
        direct_us.iter().sum::<f64>() / (direct_us.len() as f64)
    };
    let direct_median_us = median_f64(&mut direct_us);
    let rare_mean_ms = if rare_ms.is_empty() {
        0.0
    } else {
        rare_ms.iter().sum::<f64>() / (rare_ms.len() as f64)
    };
    BatchDiag {
        impossible_cnt,
        direct_cnt,
        rare_smc_cnt,
        mean_ess_feasible: ess_sum / feas,
        min_ess_feasible: if min_ess.is_finite() { min_ess } else { 0.0 },
        direct_mean_us,
        direct_median_us,
        rare_mean_ms,
    }
}

fn eval_batch_timing(
    engine: &GlobalDiffusionLatent,
    queries: &[QuerySpec],
    exact: &[f64],
    scale: f64,
) -> (f64, f64, f64) {
    let mut abs_sum = 0.0f64;
    let mut rel_sum = 0.0f64;
    let mut rel_cnt = 0usize;
    let t0 = Instant::now();
    for (i, q) in queries.iter().enumerate() {
        let est = engine.evaluate_query(&q.predicates, q.target_idx) * scale;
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

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn main() -> Result<(), String> {
    let mut model_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/dae_full/model.cpkdae");
    let mut data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let mut out_md_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/arm1_inference_bench.md");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                data_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_md_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    eprintln!("[arm1-eval] loading BitTable from {}...", data_path.display());
    let mut table = BitTable::load(&data_path)?;
    eprintln!("[arm1-eval] loading model from {}...", model_path.display());
    let loaded = LoadedDaeModel::load(&model_path)?;

    if loaded.schema.num_rows < table.num_rows {
        let keep = loaded.schema.num_rows;
        table.num_rows = keep;
        table.words.truncate(keep * table.words_per_row);
        for t in &mut table.targets {
            t.truncate(keep);
        }
    }

    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);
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
    let means = table.col_means();

    // Identical 8 named queries to dae_bench.rs
    let named = vec![
        QuerySpec { id: 0, name: "2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`)".into(), group: "named".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`)".into(), group: "named".into(), predicates: vec![(st_ca, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`)".into(), group: "named".into(), predicates: vec![(st_tx, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 3, name: "Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(ten1, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 4, name: "Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(hfl3, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 5, name: "HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "named".into(), predicates: vec![(hincp100k, false), (veh2, false), (elep200, false), (mar1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 6, name: "SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "sum_elep".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(2), weight: 1.0 },
        QuerySpec { id: 7, name: "SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married".into(), group: "sum_hincp".into(), predicates: vec![(veh2, false), (elep200, false), (mar1, false)], target_idx: Some(1), weight: 1.0 },
    ];

    // Identical batch query suite & RNG seed (202612) to dae_bench.rs
    let mut rng = ChaCha8Rng::seed_from_u64(202612);
    let active_cols: Vec<usize> = means
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (0.05..=0.90).contains(&p))
        .map(|(c, _)| c)
        .collect();
    let core_q_cols = [veh2, elep200, mar1, hht1, ten1, hfl3, hincp100k];
    let top_states = [st_ca, st_tx, st_fl, st_ny];

    let n_2w = 120usize;
    let n_3w = 120usize;
    let n_4w = 80usize;
    let n_sum = 60usize;

    let mut q_2way = Vec::with_capacity(n_2w);
    let mut q_3way = Vec::with_capacity(n_3w);
    let mut q_4way = Vec::with_capacity(n_4w);
    let mut q_sum = Vec::with_capacity(n_sum);

    for i in 0..n_2w {
        let mut c2 = Vec::new();
        while c2.len() < 2 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c2.contains(&x) {
                c2.push(x);
            }
        }
        q_2way.push(QuerySpec { id: i, name: format!("q2_{i}"), group: "2way".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_3w {
        let mut c3 = Vec::new();
        if i < n_3w / 3 {
            let a = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == a {
                b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            }
            let st = top_states[rng.gen_range(0..top_states.len())];
            c3 = vec![st, a, b];
        } else {
            while c3.len() < 3 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c3.contains(&x) {
                    c3.push(x);
                }
            }
        }
        q_3way.push(QuerySpec { id: i, name: format!("q3_{i}"), group: "3way".into(), predicates: c3.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_4w {
        let mut c4 = Vec::new();
        while c4.len() < 4 {
            let x = active_cols[rng.gen_range(0..active_cols.len())];
            if !c4.contains(&x) {
                c4.push(x);
            }
        }
        q_4way.push(QuerySpec { id: i, name: format!("q4_{i}"), group: "4way".into(), predicates: c4.into_iter().map(|c| (c, false)).collect(), target_idx: None, weight: 1.0 });
    }
    for i in 0..n_sum {
        let mut c2 = Vec::new();
        if i < n_sum / 2 {
            c2.push(elep200);
            let mut b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            while b == elep200 {
                b = core_q_cols[rng.gen_range(0..core_q_cols.len())];
            }
            c2.push(b);
        } else {
            while c2.len() < 2 {
                let x = active_cols[rng.gen_range(0..active_cols.len())];
                if !c2.contains(&x) {
                    c2.push(x);
                }
            }
        }
        q_sum.push(QuerySpec { id: i, name: format!("qs_{i}"), group: "sum".into(), predicates: c2.into_iter().map(|c| (c, false)).collect(), target_idx: Some(2), weight: 1.0 });
    }

    // Rare-query stress suite: includes CA PUMA_00700 (125 HHs) + ultra-rare multi-tail queries
    // that trigger ESS < 32.0 automatically, plus forced FB-DMH cross-check on every query!
    let rare_queries = vec![
        QuerySpec {
            id: 0,
            name: "CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(),
            group: "rare".into(),
            predicates: vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(),
            group: "rare".into(),
            predicates: vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "SUM(HINCP $/yr) for CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1".into(),
            group: "rare_sum".into(),
            predicates: vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)],
            target_idx: Some(1),
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1".into(),
            group: "rare".into(),
            predicates: vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 4,
            name: "HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1".into(),
            group: "rare".into(),
            predicates: vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 5,
            name: "AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1".into(),
            group: "rare".into(),
            predicates: vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)],
            target_idx: None,
            weight: 1.0,
        },
    ];

    eprintln!("[arm1-eval] computing exact ground truth on {} rows...", table.num_rows);
    let ex_named = evaluate_exact_batch(&table, &named);
    let ex_2 = evaluate_exact_batch(&table, &q_2way);
    let ex_3 = evaluate_exact_batch(&table, &q_3way);
    let ex_4 = evaluate_exact_batch(&table, &q_4way);
    let ex_s = evaluate_exact_batch(&table, &q_sum);
    let ex_rare = evaluate_exact_batch(&table, &rare_queries);

    // Build Tier 5A-v2 (16,384 quasi-random prior bank, 0 disk bytes) + calibrated/uncalibrated clones
    eprintln!("[arm1-eval] initializing Tier 5A-v2 GlobalDiffusionLatent (16,384 QMC prior bank + global 1-way calibration)...");
    let t0_init = Instant::now();
    let t5a_cal = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 16_384,
            smc_particles: 96,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 32,
            pf_ode_steps: loaded.config.pf_ode_steps,
            seed: 202612,
        },
    );
    let init_s = t0_init.elapsed().as_secs_f64();
    let t5a_uncal = t5a_cal.clone_with_anchor(false);
    let t5a_forced_fb_cal = t5a_cal.clone().with_ess_rejuv_threshold(1e9);

    let mb_uncal = t5a_uncal.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_cal = t5a_cal.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let anchor_kb = (t5a_cal.total_compressed_bytes() - t5a_uncal.total_compressed_bytes()) as f64 / 1024.0;
    eprintln!(
        "[arm1-eval] ready in {:.2}s (uncal={:.2} MB, cal={:.2} MB, 1-way anchors={:.2} KB)",
        init_s, mb_uncal, mb_cal, anchor_kb
    );

    // 1. Check 1-way calibration accuracy across all active columns (0.002 < p < 0.998)
    let mut sum_err_uncal = 0.0;
    let mut max_err_uncal = 0.0f64;
    let mut sum_err_cal = 0.0;
    let mut max_err_cal = 0.0f64;
    let mut n_active_1w = 0usize;
    for col in 0..table.num_cols {
        let p_true = loaded.global_col_means[col] as f64;
        if !(0.002..0.998).contains(&p_true) {
            continue;
        }
        let e_u = (t5a_uncal.evaluate_prior_bank_direct(&[(col, false)], None).estimate - p_true).abs();
        let e_c = (t5a_cal.evaluate_prior_bank_direct(&[(col, false)], None).estimate - p_true).abs();
        sum_err_uncal += e_u;
        max_err_uncal = max_err_uncal.max(e_u);
        sum_err_cal += e_c;
        max_err_cal = max_err_cal.max(e_c);
        n_active_1w += 1;
    }
    let mean_1w_uncal = sum_err_uncal / (n_active_1w.max(1) as f64);
    let mean_1w_cal = sum_err_cal / (n_active_1w.max(1) as f64);
    eprintln!(
        "[arm1-eval] 1-way audit ({n_active_1w} active cols): uncal mean={mean_1w_uncal:.5} max={max_err_uncal:.5} | cal mean={mean_1w_cal:.2e} max={max_err_cal:.2e}"
    );

    // 2. Evaluate batch query suites (pure timing pass + routing/ESS diagnostic pass)
    eprintln!("[arm1-eval] evaluating batch query suites (2-way, 3-way, 4-way, SUM(ELEP))...");
    let (u_e2, u_r2, u_l2) = eval_batch_timing(&t5a_uncal, &q_2way, &ex_2, n);
    let (u_e3, u_r3, u_l3) = eval_batch_timing(&t5a_uncal, &q_3way, &ex_3, n);
    let (u_e4, u_r4, u_l4) = eval_batch_timing(&t5a_uncal, &q_4way, &ex_4, n);
    let (_, u_rs, u_ls) = eval_batch_timing(&t5a_uncal, &q_sum, &ex_s, n * 600.0);

    let (c_e2, c_r2, c_l2) = eval_batch_timing(&t5a_cal, &q_2way, &ex_2, n);
    let (c_e3, c_r3, c_l3) = eval_batch_timing(&t5a_cal, &q_3way, &ex_3, n);
    let (c_e4, c_r4, c_l4) = eval_batch_timing(&t5a_cal, &q_4way, &ex_4, n);
    let (_, c_rs, c_ls) = eval_batch_timing(&t5a_cal, &q_sum, &ex_s, n * 600.0);

    let diag_2 = eval_batch_diag(&t5a_cal, &q_2way);
    let diag_3 = eval_batch_diag(&t5a_cal, &q_3way);
    let diag_4 = eval_batch_diag(&t5a_cal, &q_4way);
    let diag_s = eval_batch_diag(&t5a_cal, &q_sum);

    // 3. Named 8 queries: Direct+FB-DMH (Uncal & Cal) + PF-ODE IS (32 samples, Uncal & Cal)
    eprintln!("[arm1-eval] evaluating 8 named queries (Direct/SMC + PF-ODE IS 32 samples)...");
    let named_uncal: Vec<_> = named
        .iter()
        .enumerate()
        .map(|(qi, q)| t5a_uncal.evaluate_query_smc(&q.predicates, q.target_idx, 1000 + qi as u64))
        .collect();
    let named_cal: Vec<_> = named
        .iter()
        .enumerate()
        .map(|(qi, q)| t5a_cal.evaluate_query_smc(&q.predicates, q.target_idx, 1000 + qi as u64))
        .collect();
    let named_is_uncal: Vec<_> = named
        .iter()
        .enumerate()
        .map(|(qi, q)| t5a_uncal.evaluate_query_pf_ode_is(&q.predicates, q.target_idx, 5000 + qi as u64))
        .collect();
    let named_is_cal: Vec<_> = named
        .iter()
        .enumerate()
        .map(|(qi, q)| t5a_cal.evaluate_query_pf_ode_is(&q.predicates, q.target_idx, 5000 + qi as u64))
        .collect();

    // 4. GROUP BY STATE (`VEH_2 & ELEP_ge_200 & MAR_1`, 51 states)
    eprintln!("[arm1-eval] evaluating GROUP BY STATE...");
    let state_pos = loaded.schema.find_cat_attr_pos("STATE").unwrap();
    let state_attr = &loaded.schema.attributes[loaded.schema.cat_attr_indices[state_pos]];
    let g_preds = [(veh2, false), (elep200, false), (mar1, false)];
    let t_gb = Instant::now();
    let (tot_u, grp_u) = t5a_uncal.evaluate_group_by_smc(&g_preds, None, state_pos, 777);
    let (tot_c, grp_c) = t5a_cal.evaluate_group_by_smc(&g_preds, None, state_pos, 777);
    let gb_ms = t_gb.elapsed().as_secs_f64() * 500.0;
    let gap_u = (tot_u - grp_u.iter().sum::<f64>()).abs();
    let gap_c = (tot_c - grp_c.iter().sum::<f64>()).abs();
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
    let mae_st_u: f64 = ex_st
        .iter()
        .enumerate()
        .map(|(s, &e)| ((grp_u[s] - e) * n).abs())
        .sum::<f64>()
        / (ex_st.len() as f64);
    let mae_st_c: f64 = ex_st
        .iter()
        .enumerate()
        .map(|(s, &e)| ((grp_c[s] - e) * n).abs())
        .sum::<f64>()
        / (ex_st.len() as f64);

    // 5. Rare-query stress test (Direct 16k ESS + Automatic/Forced Tempered FB-DMH SMC + PF-ODE IS!)
    eprintln!("[arm1-eval] running rare-query FB-DMH stress tests...");
    struct RareRow {
        name: String,
        is_sum_hincp: bool,
        truth: f64,
        direct_est: f64,
        direct_ess: f64,
        auto_fb_triggered: bool,
        fb_cal_mean: f64,
        fb_cal_std: f64,
        fb_ms: f64,
        is_cal_est: f64,
        is_cal_ess: f64,
    }
    let mut rare_rows = Vec::new();
    for (ri, q) in rare_queries.iter().enumerate() {
        let scale = match q.target_idx {
            Some(1) => n * 350_000.0,
            Some(2) => n * 600.0,
            _ => n,
        };
        let truth = ex_rare[ri] * scale;
        let dir = t5a_cal.evaluate_prior_bank_direct(&q.predicates, q.target_idx);
        let auto_fb_triggered = dir.ess < t5a_cal.ess_rejuv_threshold;

        // Always exercise the tempered FB-DMH SMC path (naturally if ESS < 32, forced otherwise)
        let fb_engine = if auto_fb_triggered {
            &t5a_cal
        } else {
            &t5a_forced_fb_cal
        };
        let t_r = Instant::now();
        let mut fb_vals = Vec::new();
        for rep in 0..3u64 {
            let sd = 9000 + (ri as u64) * 100 + rep;
            fb_vals.push(fb_engine.evaluate_query_smc(&q.predicates, q.target_idx, sd).estimate * scale);
        }
        let fb_ms = t_r.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let fb_mean = fb_vals.iter().sum::<f64>() / 3.0;
        let fb_var = fb_vals.iter().map(|&v| (v - fb_mean).powi(2)).sum::<f64>() / 3.0;

        let is_res = t5a_cal.evaluate_query_pf_ode_is(&q.predicates, q.target_idx, 9500 + ri as u64);
        rare_rows.push(RareRow {
            name: q.name.clone(),
            is_sum_hincp: q.target_idx == Some(1),
            truth,
            direct_est: dir.estimate * scale,
            direct_ess: dir.ess,
            auto_fb_triggered,
            fb_cal_mean: fb_mean,
            fb_cal_std: fb_var.sqrt(),
            fb_ms,
            is_cal_est: is_res.estimate * scale,
            is_cal_ess: is_res.ess,
        });
    }

    // 6. Conditional Synthetic Household Audit (`STATE=06 & VEH=2 & ELEP>=200 & MAR=1`)
    eprintln!("[arm1-eval] auditing 500 conditional synthetic CA households vs ground truth...");
    let ca_preds = [(st_ca, false), (veh2, false), (elep200, false), (mar1, false)];
    let mut gen_rng = ChaCha8Rng::seed_from_u64(8888);
    let cond_samples = t5a_cal.sample_conditional(&ca_preds, 500, &mut gen_rng);

    let mut true_hincp = Vec::new();
    let mut true_elep = Vec::new();
    let mut true_valp = Vec::new();
    for r in 0..table.num_rows {
        if table.get_bit(r, st_ca)
            && table.get_bit(r, veh2)
            && table.get_bit(r, elep200)
            && table.get_bit(r, mar1)
        {
            true_hincp.push((table.targets[1][r] as f64) * 350_000.0);
            true_elep.push((table.targets[2][r] as f64) * 600.0);
            true_valp.push((table.targets[3][r] as f64) * 1_500_000.0);
        }
    }
    let cpos_hincp = loaded.schema.target_to_cont_pos[1].unwrap();
    let cpos_elep = loaded.schema.target_to_cont_pos[2].unwrap();
    let cpos_valp = loaded.schema.target_to_cont_pos[3].unwrap();

    let mut valid_cnt = 0usize;
    let mut sat_cnt = 0usize;
    let mut sam_hincp = Vec::with_capacity(cond_samples.len());
    let mut sam_elep = Vec::with_capacity(cond_samples.len());
    let mut sam_valp = Vec::with_capacity(cond_samples.len());
    for p in &cond_samples {
        if p.verify_encoding_invariants(&loaded.schema) {
            valid_cnt += 1;
        }
        let w = p.to_bit_words(&loaded.schema);
        let ok = ca_preds
            .iter()
            .all(|&(c, _)| ((w[c >> 6] >> (c & 63)) & 1) != 0);
        if ok {
            sat_cnt += 1;
        }
        sam_hincp.push(p.cont_values_native[cpos_hincp]);
        sam_elep.push(p.cont_values_native[cpos_elep]);
        sam_valp.push(p.cont_values_native[cpos_valp]);
    }

    let stats_vec = |vals: &[f64], cap: f64| -> (f64, f64, f64) {
        let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
        let mut sorted = vals.to_vec();
        let med = median_f64(&mut sorted);
        let cap_pct = 100.0 * vals.iter().filter(|&&v| v >= cap - 1.0).count() as f64
            / (vals.len().max(1) as f64);
        (mean, med, cap_pct)
    };
    let (th_m, th_med, th_cap) = stats_vec(&true_hincp, 350_000.0);
    let (te_m, te_med, te_cap) = stats_vec(&true_elep, 600.0);
    let (tv_m, tv_med, tv_cap) = stats_vec(&true_valp, 1_500_000.0);
    let (sh_m, sh_med, sh_cap) = stats_vec(&sam_hincp, 350_000.0);
    let (se_m, se_med, se_cap) = stats_vec(&sam_elep, 600.0);
    let (sv_m, sv_med, sv_cap) = stats_vec(&sam_valp, 1_500_000.0);

    // Format Markdown Report
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Research Arm 1 — Tier 5A-v2 Zero-Cell Global Latent Diffusion Benchmark (`{} × {}` ACS PUMS Households)\n",
        table.num_rows, table.num_cols
    );
    let _ = writeln!(
        md,
        "- Model: `{}` (`trunk={}`, `D_Z={}`, `gamma={}`, `pf_ode_steps={}`, raw bit-packed table **{:.2} MB**, **0 cells**).",
        model_path.display(),
        loaded.trunk_kind(),
        loaded.config.latent_dim,
        loaded.config.gamma,
        loaded.config.pf_ode_steps,
        raw_mb
    );
    let _ = writeln!(
        md,
        "- Prior bank: `16,384` stratified antithetic LHS quasi-random draws (`0` disk bytes, initialized in **{:.2}s** across all CPU cores).",
        init_s
    );
    let _ = writeln!(
        md,
        "- Compressed footprint: **{:.2} MB** uncalibrated (`{:.1}x` vs bitpacked) | **{:.2} MB** with `{:.2} KB` global 1-way + target anchors (`{:.1}x` vs bitpacked).",
        mb_uncal,
        raw_mb / mb_uncal,
        mb_cal,
        anchor_kb,
        raw_mb / mb_cal
    );
    let _ = writeln!(
        md,
        "- Global 1-way marginal audit across `{}` active columns (`0.002 < p < 0.998`): uncalibrated mean abs err `{:.5}` (max `{:.5}`) -> calibrated mean abs err **`{:.2e}`** (max **`{:.2e}`**).",
        n_active_1w, mean_1w_uncal, max_err_uncal, mean_1w_cal, max_err_cal
    );
    let _ = writeln!(
        md,
        "- Continuous target conservation scales `[PINCP, HINCP, ELEP, VALP]`: `[{:.4}, {:.4}, {:.4}, {:.4}]`.\n",
        t5a_cal.global_target_cal[0],
        t5a_cal.global_target_cal[1],
        t5a_cal.global_target_cal[2],
        t5a_cal.global_target_cal[3]
    );

    let _ = writeln!(md, "## Batch Query Benchmark (Exact `dae_bench.rs` Suite, Seed `202612`)\n");
    let _ = writeln!(
        md,
        "| Representation | Size (MB) | Ratio | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| Baseline Tier 5A SMC (`dae_bench.md`, 4k bank + noisy Langevin) | 3.73 | 66.0x | 7739.7 (24.98%) | 3660.9 (37.12%) | 1084.1 (42.56%) | 26.38% | 39590.0 |"
    );
    let _ = writeln!(
        md,
        "| **Tier 5A-v2 Uncalibrated** (16k QMC + Direct/FB-DMH, 0 cells) | {mb_uncal:.2} | {:.1}x | {u_e2:.1} ({u_r2:.2}%) | {u_e3:.1} ({u_r3:.2}%) | {u_e4:.1} ({u_r4:.2}%) | {u_rs:.2}% | {u_l3:.1} |",
        raw_mb / mb_uncal
    );
    let _ = writeln!(
        md,
        "| **Tier 5A-v2 Global-1Way Calibrated** (+5.3 KB anchors, 0 cells) | {mb_cal:.2} | {:.1}x | {c_e2:.1} ({c_r2:.2}%) | {c_e3:.1} ({c_r3:.2}%) | {c_e4:.1} ({c_r4:.2}%) | {c_rs:.2}% | {c_l3:.1} |",
        raw_mb / mb_cal
    );

    let _ = writeln!(md, "\n### ESS-Gated Routing & Latency Diagnostics (Tier 5A-v2 Calibrated, `ess_rejuv_threshold = 32.0`)\n");
    let _ = writeln!(md, "| Workload | Total | Impossible | Direct (`ESS ≥ 32`) | Rare FB-DMH (`ESS < 32`) | Feasible Mean / Min ESS | Direct Mean / Median (µs/q) | Rare FB-DMH Mean (ms/q) | Overall Uncal / Cal (µs/q) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (lbl, tot, d, ul, cl) in [
        ("2-way COUNT", n_2w, &diag_2, u_l2, c_l2),
        ("3-way COUNT", n_3w, &diag_3, u_l3, c_l3),
        ("4-way COUNT", n_4w, &diag_4, u_l4, c_l4),
        ("2-way `SUM(ELEP)`", n_sum, &diag_s, u_ls, c_ls),
    ] {
        let _ = writeln!(
            md,
            "| {lbl} | {tot} | {} | {} | {} | {:.1} / {:.1} | {:.0} / {:.0} | {:.1} | {ul:.0} / {cl:.0} |",
            d.impossible_cnt,
            d.direct_cnt,
            d.rare_smc_cnt,
            d.mean_ess_feasible,
            d.min_ess_feasible,
            d.direct_mean_us,
            d.direct_median_us,
            d.rare_mean_ms,
        );
    }

    let _ = writeln!(md, "\n## Named Household Queries (8 Benchmark Queries)\n");
    let _ = writeln!(
        md,
        "| Query | True | Baseline T5A-SMC | **T5A-v2 Uncal [ESS]** | **T5A-v2 Cal (+5.3KB) [ESS]** | **T5A-v2 PF-ODE IS Uncal (32) [ESS]** | **T5A-v2 PF-ODE IS Cal (32) [ESS]** |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    let baseline_named = [
        "96285 (34.18%)",
        "8817 (40.54%)",
        "9940 (43.68%)",
        "55417 (34.85%)",
        "35972 (41.63%)",
        "28594 (67.30%)",
        "$40.71M (7.88%)",
        "$15.22B (27.52%)",
    ];
    for (qi, q) in named.iter().enumerate() {
        let scale = match q.target_idx {
            Some(2) => n * 600.0,
            Some(1) => n * 350_000.0,
            _ => n,
        };
        let truth = ex_named[qi] * scale;
        let fmt_val = |val: f64| -> String {
            let rel = if truth > 0.0 {
                100.0 * (val - truth).abs() / truth
            } else {
                0.0
            };
            match q.target_idx {
                Some(2) => format!("${:.2}M ({:.2}%)", val / 1e6, rel),
                Some(1) => format!("${:.2}B ({:.2}%)", val / 1e9, rel),
                _ => format!("{:.0} ({:.2}%)", val, rel),
            }
        };
        let t_str = match q.target_idx {
            Some(2) => format!("${:.2}M", truth / 1e6),
            Some(1) => format!("${:.2}B", truth / 1e9),
            _ => format!("{:.0}", truth),
        };
        let ru = &named_uncal[qi];
        let rc = &named_cal[qi];
        let isu = &named_is_uncal[qi];
        let isc = &named_is_cal[qi];
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} [{:.0}] | {} [{:.0}] | {} [{:.1}] | {} [{:.1}] |",
            q.name,
            t_str,
            baseline_named[qi],
            fmt_val(ru.estimate * scale),
            ru.ess,
            fmt_val(rc.estimate * scale),
            rc.ess,
            fmt_val(isu.estimate * scale),
            isu.ess,
            fmt_val(isc.estimate * scale),
            isc.ess,
        );
    }

    let _ = writeln!(
        md,
        "\n**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states, ~{gb_ms:.1} ms):** Baseline T5A-SMC MAE = `1449.7 HHs` -> **T5A-v2 Uncal MAE = `{mae_st_u:.1} HHs`** (sum gap `{gap_u:.2e}`), **T5A-v2 Cal MAE = `{mae_st_c:.1} HHs`** (sum gap `{gap_c:.2e}`).\n"
    );

    let _ = writeln!(md, "## Rare-Query Stress Test (Direct 16k Rao-Blackwellized vs Tempered FB-DMH SMC vs PF-ODE IS)\n");
    let _ = writeln!(
        md,
        "Note: Rao-Blackwellization over smooth conditional probabilities `P_psi(E | z)` lifts ESS dramatically on moderate rare events (e.g., `CA PUMA_00700` has `125 HHs` = `1.5` naive raw hits in 16k samples, yet Rao-Blackwellized `ESS = 673.5`). Queries with `ESS < 32` trigger FB-DMH SMC automatically (`auto`); queries with `ESS ≥ 32` are also cross-checked with forced FB-DMH (`forced`, `ess_rejuv_threshold = 1e9`).\n"
    );
    let _ = writeln!(
        md,
        "| Rare Query | True | Direct 16k Cal [ESS] | FB-DMH Mode | **Tempered FB-DMH Cal (3-seed mean ± std)** | PF-ODE IS Cal (32) [ESS] | FB-DMH Latency (ms) |"
    );
    let _ = writeln!(md, "|---|---:|---:|---|---:|---:|---:|");
    for rr in &rare_rows {
        let fmt = |v: f64| -> String {
            let rel = if rr.truth > 0.0 {
                100.0 * (v - rr.truth).abs() / rr.truth
            } else {
                0.0
            };
            if rr.is_sum_hincp {
                format!("${:.2}M ({:.1}%)", v / 1e6, rel)
            } else {
                format!("{:.1} ({:.1}%)", v, rel)
            }
        };
        let t_s = if rr.is_sum_hincp {
            format!("${:.2}M", rr.truth / 1e6)
        } else {
            format!("{:.0}", rr.truth)
        };
        let std_s = if rr.is_sum_hincp {
            format!("±${:.2}M", rr.fb_cal_std / 1e6)
        } else {
            format!("±{:.1}", rr.fb_cal_std)
        };
        let mode = if rr.auto_fb_triggered {
            "**auto** (`ESS<32`)"
        } else {
            "forced cross-check"
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} [{:.1}] | {} | {} ({}) | {} [{:.1}] | {:.1} |",
            rr.name,
            t_s,
            fmt(rr.direct_est),
            rr.direct_ess,
            mode,
            fmt(rr.fb_cal_mean),
            std_s,
            fmt(rr.is_cal_est),
            rr.is_cal_ess,
            rr.fb_ms,
        );
    }

    let _ = writeln!(
        md,
        "\n## Conditional Synthetic Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs {} True HHs)\n",
        true_hincp.len()
    );
    let _ = writeln!(
        md,
        "- Structural native-encoding validity: **{:.2}%** (`{}/500`); exact predicate satisfaction: **{:.2}%** (`{}/500`).\n",
        100.0 * valid_cnt as f64 / cond_samples.len() as f64,
        valid_cnt,
        100.0 * sat_cnt as f64 / cond_samples.len() as f64,
        sat_cnt,
    );
    let _ = writeln!(md, "| Continuous Target | Ground-Truth Mean / Median | T5A-v2 Mean / Median | Ground-Truth Cap Hit% | T5A-v2 Cap Hit% |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|");
    let _ = writeln!(md, "| `HINCP` ($/yr, cap $350k) | ${th_m:.0} / ${th_med:.0} | ${sh_m:.0} / ${sh_med:.0} | {th_cap:.1}% | {sh_cap:.1}% |");
    let _ = writeln!(md, "| `ELEP` ($/mo, cap $600) | ${te_m:.1} / ${te_med:.1} | ${se_m:.1} / ${se_med:.1} | {te_cap:.1}% | {se_cap:.1}% |");
    let _ = writeln!(md, "| `VALP` ($, cap $1.5M) | ${tv_m:.0} / ${tv_med:.0} | ${sv_m:.0} / ${sv_med:.0} | {tv_cap:.1}% | {sv_cap:.1}% |");

    let show_attrs = ["STATE", "VEH", "MAR", "TEN", "HFL", "AGEP", "ELEP", "HINCP", "VALP"];
    let _ = writeln!(md, "\n### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)\n");
    for (idx, p) in cond_samples.iter().take(5).enumerate() {
        let _ = writeln!(md, "- **Tier 5A-v2 #{idx}:** {}", p.describe(&loaded.schema, &show_attrs));
    }

    if let Some(parent) = out_md_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md_path, &md).map_err(|e| format!("write {}: {e}", out_md_path.display()))?;
    println!("{md}");
    Ok(())
}
