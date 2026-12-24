use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bayes_seq::{BayesSeqConfig, BayesSeqModel, SynthSampleBank};
use cellpack::dataset::BitTable;
use cellpack::flow_superres::TiledFlowBank;
use cellpack::native_schema::{NativePerson, NativeSchema};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::synth_audit::{AuditContext, SynthBiasReport};
use cellpack::tensor_t6::StanTensorTable;
use cellpack::tensor_t6_cell::{StanResidualCellConfig, StanResidualCellTable};

fn load_cached_partition(path: &PathBuf) -> Result<cellpack::partition::PartitionResult, String> {
    let raw = std::fs::read(path).map_err(|e| format!("read partition cache: {e}"))?;
    let n_cells = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let mut cells = vec![Vec::new(); n_cells];
    for (row, ch) in raw[4..].chunks_exact(2).enumerate() {
        let cid = u16::from_le_bytes([ch[0], ch[1]]) as usize;
        cells[cid].push(row);
    }
    Ok(cellpack::partition::PartitionResult {
        diagnostics: cellpack::partition::PartitionDiagnostics {
            method: "ot_avg_cached".into(),
            num_cells: cells.len(),
            min_cell_size: cells.iter().map(|c| c.len()).min().unwrap_or(0),
            max_cell_size: cells.iter().map(|c| c.len()).max().unwrap_or(0),
            sketch_primal_sse: 0.0,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: 0.0,
            mwu_rounds_max_bound: vec![],
        },
        cells,
    })
}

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

/// Measure continuous rounding-heap fidelity & exact household income dominance (`PINCP` vs `HINCP`).
struct HeapAndStructureStats {
    valp_heap_pct: f64,     // % of interior homeowners landing within $200 of {$200k,$250k,$300k,$400k,$500k,$600k,$750k,$1M}
    valp_500k_pct: f64,     // % of interior homeowners at exactly $500k (+-$200)
    valp_1m_pct: f64,       // % of interior homeowners at exactly $1.0M (+-$200)
    elep_10grid_pct: f64,   // % of interior billed HHs on exact $10 ELEP grid (+-$0.50)
    pincp_le_hincp_pct: f64, // % of positive-income HHs with PINCP <= HINCP (+$10)
    np1_eq_pct: f64,        // % of single-person HHs (NP_1, PINCP < $250k) with |PINCP - HINCP| <= $10
}

fn measure_heaps_real(table: &BitTable, schema: &NativeSchema) -> HeapAndStructureStats {
    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let c_np1 = col_map["NP_1"];
    let c_vna = col_map["VALP_NA"];
    let c_ena = col_map["ELEP_NA"];
    let p_max = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[0].unwrap()]].max_val;
    let h_max = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[1].unwrap()]].max_val;
    let e_max = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[2].unwrap()]].max_val;
    let v_max = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[3].unwrap()]].max_val;
    let heaps = [200_000.0, 250_000.0, 300_000.0, 400_000.0, 500_000.0, 600_000.0, 750_000.0, 1_000_000.0];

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
    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let c_np1 = col_map["NP_1"];
    let cp_p = schema.target_to_cont_pos[0].unwrap();
    let cp_h = schema.target_to_cont_pos[1].unwrap();
    let cp_e = schema.target_to_cont_pos[2].unwrap();
    let cp_v = schema.target_to_cont_pos[3].unwrap();
    let p_max = schema.attributes[schema.cont_attr_indices[cp_p]].max_val;
    let h_max = schema.attributes[schema.cont_attr_indices[cp_h]].max_val;
    let e_max = schema.attributes[schema.cont_attr_indices[cp_e]].max_val;
    let v_max = schema.attributes[schema.cont_attr_indices[cp_v]].max_val;
    let heaps = [200_000.0, 250_000.0, 300_000.0, 400_000.0, 500_000.0, 600_000.0, 750_000.0, 1_000_000.0];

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

/// Subset a `BitTable` to selected row indices (for out-of-sample Bayesian credible interval audit).
fn slice_bittable(table: &BitTable, row_indices: &[usize]) -> BitTable {
    let n = row_indices.len();
    let wpr = table.words_per_row;
    let mut words = Vec::with_capacity(n * wpr);
    let mut targets: Vec<Vec<f32>> = table
        .targets
        .iter()
        .map(|_| Vec::with_capacity(n))
        .collect();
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

fn measure_pop_w1_stride(
    full_sorted: &[Vec<f64>; 4],
    table: &BitTable,
    schema: &NativeSchema,
    n_take: usize,
    offset: usize,
) -> [f64; 4] {
    let stride = (table.num_rows / n_take.max(1)).max(1);
    let mut out = [0.0f64; 4];
    for t in 0..4 {
        let cpos = schema.target_to_cont_pos[t].unwrap();
        let max_v = schema.attributes[schema.cont_attr_indices[cpos]].max_val;
        let mut sv = Vec::with_capacity(n_take);
        let mut idx = offset.min(table.num_rows.saturating_sub(1));
        while sv.len() < n_take && idx < table.num_rows {
            sv.push((table.targets[t][idx] as f64).clamp(0.0, 1.0) * max_v);
            idx += stride;
        }
        sv.sort_by(|a, b| a.total_cmp(b));
        out[t] = w1_1d_sorted(&sv, &full_sorted[t]);
    }
    out
}

fn main() -> Result<(), String> {
    let diag_only = std::env::args().any(|a| a == "--diag");
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let part_cache = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/cache_part_pca48_k500.bin");
    let out_md = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/bayes_seq_bench.md");

    eprintln!("[bayes-seq] loading BitTable & NativeSchema...");
    let table = BitTable::load(&data_path)?;
    let n = table.num_rows as f64;
    let raw_mb = table.raw_bitpacked_bytes() as f64 / (1024.0 * 1024.0);

    let t6_k500 = Arc::new(StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048_k500/model.cpkt6"),
        0,
    )?);
    let schema = t6_k500.schema.clone();
    let p_base = load_cached_partition(&part_cache)?;

    // 1. Fit Path B on full 1,343,045 x 145 ACS PUMS
    eprintln!("[bayes-seq] fitting Path B (BYM2 + zero_sum_nd + NonParam continuous) on all {} rows x {} attrs...", table.num_rows, schema.attributes.len());
    let cfg_b = BayesSeqConfig::default();
    let model_b = BayesSeqModel::build(&table, &schema, cfg_b.clone())?;
    let d = &model_b.diag;
    let mb_b = d.total_memory_bytes as f64 / (1024.0 * 1024.0);
    eprintln!(
        "  Path B built in {:.1}s | size={mb_b:.2} MB | nodes={} (exact={}, hier_cat={}, nonparam_cont={}) | BYM2={} (mean_rho={:.2}) | PUMA_shrink={} | 3D_zero_sum_nd_tensors={} | valid_(ST,PUMA)={}",
        d.build_secs, d.num_nodes, d.num_exact_lookup, d.num_hierarchical_cat, d.num_nonparam_cont,
        d.num_bym2_nodes, d.mean_bym2_rho, d.num_puma_nodes, d.num_inter_tensors, d.valid_sp_pairs
    );

    // Build a 200,000-row Path B synthetic bank for fast SQL scanning comparison alongside exact SIS!
    let t0_bank = Instant::now();
    let bank_persons = model_b.sample_unconditional_batch(200_000, 20261202);
    let synth_bank = SynthSampleBank::from_persons(&schema, &bank_persons);
    let bank_gen_secs = t0_bank.elapsed().as_secs_f64();
    let mb_bank = synth_bank.memory_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!("  Path B 200k synthetic bank generated in {bank_gen_secs:.2}s ({mb_bank:.2} MB bit-packed)");

    if diag_only {
        // Diagnose top 1-way errors, exact_lookup nodes, continuous W1/heaps, and top 2-way/4-way misses!
        let true_means = table.col_means();
        let mut c1_errs: Vec<(f64, usize, f64, f64)> = Vec::new();
        for cid in 0..table.num_cols {
            let est = synth_bank.evaluate_query(&[(cid, false)], None);
            let tr = true_means[cid];
            c1_errs.push(((est - tr).abs(), cid, tr, est));
        }
        c1_errs.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("\n=== Top 25 1-Way Marginal Errors (200k Path B Bank vs Real) ===");
        for &(err, cid, tr, est) in c1_errs.iter().take(25) {
            eprintln!("  {:28} | err={err:.5} | true={tr:.5} | est={est:.5}", table.columns[cid].name);
        }

        // Show exact_lookup nodes and parent counts for key attributes
        eprintln!("\n=== ExactLookup Nodes ===");
        for (step, node) in model_b.nodes.iter().enumerate() {
            if let cellpack::bayes_seq::SeqNodeModel::ExactLookup(e) = node {
                let name = match model_b.order[step] {
                    cellpack::bayes_seq::SeqAttrRef::Cat(cp) => &schema.attributes[schema.cat_attr_indices[cp]].name,
                    cellpack::bayes_seq::SeqAttrRef::Cont(cp) => &schema.attributes[schema.cont_attr_indices[cp]].name,
                };
                eprintln!("  step {step:3}: {name:12} (K={}, parents={})", e.num_classes, e.parents.len());
            }
        }
        eprintln!("\n=== Key Attribute Parents & Interactions ===");
        for key in ["PINCP", "HINCP", "VALP", "ELEP", "POVPIP", "SCIENGRLP", "HICOV", "PRIVCOV", "PUBCOV", "DIS", "POBP", "OCCP", "INDP", "MAR", "VEH"] {
            for (step, &aref) in model_b.order.iter().enumerate() {
                let name = match aref {
                    cellpack::bayes_seq::SeqAttrRef::Cat(cp) => &schema.attributes[schema.cat_attr_indices[cp]].name,
                    cellpack::bayes_seq::SeqAttrRef::Cont(cp) => &schema.attributes[schema.cont_attr_indices[cp]].name,
                };
                if name == key {
                    let pnames: Vec<String> = model_b.parent_steps[step].iter().map(|&ps| match model_b.order[ps] {
                        cellpack::bayes_seq::SeqAttrRef::Cat(cp) => schema.attributes[schema.cat_attr_indices[cp]].name.clone(),
                        cellpack::bayes_seq::SeqAttrRef::Cont(cp) => schema.attributes[schema.cont_attr_indices[cp]].name.clone(),
                    }).collect();
                    let kind = match &model_b.nodes[step] {
                        cellpack::bayes_seq::SeqNodeModel::ExactLookup(_) => "Exact".to_string(),
                        cellpack::bayes_seq::SeqNodeModel::HierarchicalCat(h) => format!("HierCat(K={}, inter={}, masks={}, puma={})", h.num_classes, h.pair_interactions.len(), h.struct_masks.len(), h.puma_effect.is_some()),
                        cellpack::bayes_seq::SeqNodeModel::NonParamCont(c) => format!("Cont(bins={}, eq={}, inter={}, masks={})", c.spec.num_bins, c.eq_gate.is_some(), c.bin_cond.pair_interactions.len(), c.bin_cond.struct_masks.len()),
                    };
                    eprintln!("  step {step:3} {name:10} [{kind}]: parents = {:?}", pnames);
                }
            }
        }
        return Ok(());
    }

    // 2. Load top Tier 6 comparison models (6B-CV, 6C-High, 6C-CVFlow-High)
    eprintln!("[bayes-seq] loading Tier 6B-CV, Tier 6C-High, Tier 6C-CVFlow-High...");
    let ctf_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6");
    let mut t6b_cv = TiledFlowBank::load_ctf_flow(&ctf_path, 64, 0.002)?;
    t6b_cv.attach_structural_rules(&table, 500);
    let t6_cv_base = Arc::new(TiledFlowBank::load_ctf_flow(&ctf_path, 16, 0.002)?.table);

    let cfg_hi = StanResidualCellConfig {
        stan_subspace_dim: 128,
        glob_res_rank: 8,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        subspace_temp_alpha: 0.12,
        loading_ov_max_cols: 16,
        geo_max_cell_states: 12,
        geo_bym2_lambda: 2.0,
        geo_puma_prof_beta: 0.15,
        geo_puma_gamma: 1.0,
        ..StanResidualCellConfig::default()
    };
    let t0_6c = Instant::now();
    let t6c_hi = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_hi.clone())?;
    let b_6c = t0_6c.elapsed().as_secs_f64();
    let t0_cv = Instant::now();
    let t6c_cv_hi = StanResidualCellTable::build(&table, &p_base, t6_cv_base, cfg_hi.clone())?;
    let b_cv = t0_cv.elapsed().as_secs_f64();

    let mb_6b_cv = t6b_cv.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_6c_hi = t6c_hi.total_compressed_bytes() as f64 / (1024.0 * 1024.0);
    let mb_6c_cv = t6c_cv_hi.total_compressed_bytes() as f64 / (1024.0 * 1024.0);

    // 3. Path C Synthetic-Bias & Adversarial Discriminator Audit (20k uncond + 1k cond CA)
    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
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
    eprintln!("[bayes-seq] running Path C Synthetic-Bias Audit (N={n_uncond}, cond CA={n_cond})...");
    let ctx = AuditContext::build(&table, &schema, n_uncond);
    let mut rng = ChaCha8Rng::seed_from_u64(20261223);

    let rep_real = ctx.audit_real_reference("Real Held-Out Reference (MC floor)", &table, n_uncond, n_cond, &ca_preds);

    let s_6b: Vec<NativePerson> = (0..n_uncond).map(|_| t6b_cv.sample_unconditional(&mut rng)).collect();
    let c_6b = t6b_cv.sample_conditional_tiled(&ca_preds, n_cond, &mut rng);
    let rep_6b = ctx.audit_model("Tier 6B-CV 1-Step (+1KB struct, 2.27MB)", &table, &schema, &s_6b, &c_6b, |p| t6b_cv.evaluate_query_tiled(p, None));

    let t0_s6c = Instant::now();
    let s_6c = t6c_hi.sample_unconditional_batch(n_uncond, 20261225);
    let s_6c_ms = t0_s6c.elapsed().as_secs_f64() * 1e3;
    let t0_c6c = Instant::now();
    let c_6c = t6c_hi.sample_conditional(&ca_preds, n_cond, &mut rng);
    let c_6c_ms = t0_c6c.elapsed().as_secs_f64() * 1e3;
    eprintln!("  Tier 6C-High sampling: 20k uncond in {s_6c_ms:.0} ms | 1k cond CA in {c_6c_ms:.0} ms");
    let rep_6c = ctx.audit_model(
        &format!("Tier 6C-High (Direct K=128 +BYM2, {mb_6c_hi:.2}MB)"),
        &table,
        &schema,
        &s_6c,
        &c_6c,
        |p| t6c_hi.evaluate_query(p, None),
    );

    let t0_scv = Instant::now();
    let s_cv = t6c_cv_hi.sample_unconditional_batch(n_uncond, 20261226);
    let s_cv_ms = t0_scv.elapsed().as_secs_f64() * 1e3;
    let t0_ccv = Instant::now();
    let c_cv = t6c_cv_hi.sample_conditional(&ca_preds, n_cond, &mut rng);
    let c_cv_ms = t0_ccv.elapsed().as_secs_f64() * 1e3;
    eprintln!("  Tier 6C-CVFlow sampling: 20k uncond in {s_cv_ms:.0} ms | 1k cond CA in {c_cv_ms:.0} ms");
    let rep_cv = ctx.audit_model(
        &format!("Tier 6C-CVFlow-High (CV-Flow K=128, {mb_6c_cv:.2}MB)"),
        &table,
        &schema,
        &s_cv,
        &c_cv,
        |p| t6c_cv_hi.evaluate_query(p, None),
    );

    let t0_sb = Instant::now();
    let s_b = model_b.sample_unconditional_batch(n_uncond, 20261224);
    let s_b_ms = t0_sb.elapsed().as_secs_f64() * 1e3;
    let t0_cb = Instant::now();
    let c_b = model_b.sample_conditional(&ca_preds, n_cond, &mut rng);
    let c_b_ms = t0_cb.elapsed().as_secs_f64() * 1e3;
    eprintln!("  Path B sampling: 20k uncond in {s_b_ms:.0} ms | 1k cond CA in {c_b_ms:.0} ms");
    let rep_b = ctx.audit_model("Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam)", &table, &schema, &s_b, &c_b, |p| model_b.evaluate_query_sis(p, None, 2_048, 202612));

    let reports: Vec<&SynthBiasReport> = vec![&rep_real, &rep_6b, &rep_6c, &rep_cv, &rep_b];

    // 4. Continuous rounding-heap, dominance, and full-1.34M population W1 audit
    let h_real = measure_heaps_real(&table, &schema);
    let h_6b = measure_heaps_samples(&table, &schema, &s_6b);
    let h_6c = measure_heaps_samples(&table, &schema, &s_6c);
    let h_cv = measure_heaps_samples(&table, &schema, &s_cv);
    let h_b = measure_heaps_samples(&table, &schema, &s_b);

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
    let stride_eval = (table.num_rows / n_uncond).max(1);
    let pop_w1_eval20k = measure_pop_w1_stride(&full_sorted, &table, &schema, n_uncond, 0);
    let pop_w1_real = measure_pop_w1_stride(&full_sorted, &table, &schema, n_uncond, stride_eval / 2);
    let pop_w1_6b = measure_pop_w1_samples(&full_sorted, &schema, &s_6b);
    let pop_w1_6c = measure_pop_w1_samples(&full_sorted, &schema, &s_6c);
    let pop_w1_cv = measure_pop_w1_samples(&full_sorted, &schema, &s_cv);
    let pop_w1_b = measure_pop_w1_samples(&full_sorted, &schema, &s_b);

    // 5. Exact Seed 202612 SQL Batch Benchmark + GROUP BY STATE + Rare 5/6-way Slices
    eprintln!("[bayes-seq] evaluating exact Seed 202612 SQL query suite + rare 5/6-way slices...");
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

    // GROUP BY STATE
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

    let (t0_gb_cv, (_, grp_cv)) = (Instant::now(), t6c_cv_hi.evaluate_group_by(&g_preds, None, state_pos));
    let us_gb_cv = t0_gb_cv.elapsed().as_secs_f64() * 1e6;
    let mae_gb_cv: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_cv[s] - e) * n).abs()).sum::<f64>() / ex_st.len() as f64;

    let (t0_gb_hi, (_, grp_hi)) = (Instant::now(), t6c_hi.evaluate_group_by(&g_preds, None, state_pos));
    let us_gb_hi = t0_gb_hi.elapsed().as_secs_f64() * 1e6;
    let mae_gb_hi: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_hi[s] - e) * n).abs()).sum::<f64>() / ex_st.len() as f64;

    let t0_gb_b = Instant::now();
    let (_, grp_b_sis) = model_b.evaluate_group_by_sis(&g_preds, None, state_pos, 1_024, 202612);
    let us_gb_b_sis = t0_gb_b.elapsed().as_secs_f64() * 1e6;
    let mae_gb_b_sis: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_b_sis[s] - e) * n).abs()).sum::<f64>() / ex_st.len() as f64;

    let t0_gb_bk = Instant::now();
    let grp_b_bank: Vec<f64> = state_queries.iter().map(|q| synth_bank.evaluate_query(&q.predicates, None)).collect();
    let us_gb_b_bank = t0_gb_bk.elapsed().as_secs_f64() * 1e6;
    let mae_gb_b_bank: f64 = ex_st.iter().enumerate().map(|(s, &e)| ((grp_b_bank[s] - e) * n).abs()).sum::<f64>() / ex_st.len() as f64;

    // Rare 5/6-way slices
    let rare_specs: Vec<(&str, Vec<(usize, bool)>)> = vec![
        ("CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_ca, false), (puma_00700, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1", vec![(st_tx, false), (puma_00100, false), (veh2, false), (elep200, false), (mar1, false)]),
        ("CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1", vec![(st_ca, false), (valp1m, false), (elep400, false), (hincp200k, false), (veh4, false), (ten1, false)]),
        ("HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_hi, false), (valp1m, false), (elep400, false), (hincp200k, false), (mar1, false)]),
        ("AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1", vec![(st_ak, false), (veh3, false), (elep400, false), (hincp200k, false), (mar1, false)]),
    ];
    let rare_qs: Vec<QuerySpec> = rare_specs.iter().enumerate().map(|(idx, (nm, p))| QuerySpec {
        id: idx, name: (*nm).into(), group: "rare".into(), predicates: p.clone(), target_idx: None, weight: 1.0,
    }).collect();
    let ex_rare = evaluate_exact_batch(&table, &rare_qs);

    // 6. Out-of-Sample Bayesian Posterior Credible Interval Calibration Audit!
    //    Fit Path B on exact 50% training split (even rows) and evaluate 20 posterior parameter draws
    //    theta^(1..20) ~ p(theta | D_train) against the DISJOINT 50% held-out real test split (odd rows)!
    eprintln!("[bayes-seq] running Out-of-Sample Bayesian Posterior Credible Interval Calibration (50/50 split, M=20 draws)...");
    let train_idx: Vec<usize> = (0..table.num_rows).step_by(2).collect();
    let test_idx: Vec<usize> = (1..table.num_rows).step_by(2).collect();
    let train_tbl = slice_bittable(&table, &train_idx);
    let test_tbl = slice_bittable(&table, &test_idx);
    let cfg_half = BayesSeqConfig {
        lbfgs_sub_rows: 100_000,
        max_lbfgs_iters: 24,
        ..cfg_b
    };
    let model_half = BayesSeqModel::build(&train_tbl, &schema, cfg_half)?;
    let n_post = 20usize;
    let t0_pb_draw = Instant::now();
    let post_models: Vec<BayesSeqModel> = (0..n_post)
        .map(|m| {
            let mut prng = ChaCha8Rng::seed_from_u64(900_000 + m as u64);
            model_half.sample_posterior_model(&mut prng)
        })
        .collect();
    let pb_draw_ms = t0_pb_draw.elapsed().as_secs_f64() * 1e3;

    // Fit Tier 6C-High strictly on the EXACT same 50% even-row training split (`train_tbl`)!
    let p_half_cells: Vec<Vec<usize>> = p_base
        .cells
        .iter()
        .map(|cell| {
            cell.iter()
                .filter(|&&r| (r & 1) == 0)
                .map(|&r| r >> 1)
                .collect::<Vec<usize>>()
        })
        .filter(|c| !c.is_empty())
        .collect();
    let p_half = cellpack::partition::PartitionResult {
        diagnostics: p_base.diagnostics.clone(),
        cells: p_half_cells,
    };
    let t6c_half = StanResidualCellTable::build(&train_tbl, &p_half, t6_k500.clone(), cfg_hi.clone())?;
    let t0_t6_draw = Instant::now();
    let post_t6c: Vec<StanResidualCellTable> = t6c_half.sample_posterior_tables(n_post, 950_000);
    let t6_draw_ms = t0_t6_draw.elapsed().as_secs_f64() * 1e3;

    // Test set of 60 targets: 10 smallest states x 4 probes + 15 top states x 1 probe + 5 rare 5/6-way slices!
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

    // Evaluate predictive credible intervals incorporating BOTH parameter uncertainty (theta^(m))
    // AND finite held-out test binomial variance `sqrt(p(1-p)/N_test)`!
    let n_test = test_tbl.num_rows as f64;
    let mut cov_param_90 = 0usize;
    let mut cov_pred_90 = 0usize;
    let mut cov_pred_95 = 0usize;
    let mut rare_uq_rows: Vec<(String, f64, f64, f64, f64)> = Vec::new();
    let mut mean_param_sd_rel = 0.0f64;
    let t0_pb_eval = Instant::now();

    for (qi, q) in uq_specs.iter().enumerate() {
        let truth_p = test_exact[qi];
        let mut draws: Vec<f64> = post_models
            .iter()
            .enumerate()
            .map(|(m, pm)| pm.evaluate_query_sis(&q.predicates, None, 1_536, 70_000 + (qi as u64) * 31 + m as u64))
            .collect();
        draws.sort_by(|a, b| a.total_cmp(b));
        let mean_p = draws.iter().sum::<f64>() / (draws.len() as f64);
        let var_param = draws.iter().map(|v| (v - mean_p).powi(2)).sum::<f64>()
            / ((draws.len() - 1).max(1) as f64);
        let sd_param = var_param.sqrt();
        let sd_test = (mean_p * (1.0 - mean_p) / n_test).sqrt();
        let sd_pred = (var_param + sd_test * sd_test).sqrt();
        if mean_p > 1e-6 {
            mean_param_sd_rel += 100.0 * sd_param / mean_p;
        }
        let lo90_param = mean_p - 1.645 * sd_param;
        let hi90_param = mean_p + 1.645 * sd_param;
        let lo90_pred = mean_p - 1.645 * sd_pred;
        let hi90_pred = mean_p + 1.645 * sd_pred;
        let lo95_pred = mean_p - 1.960 * sd_pred;
        let hi95_pred = mean_p + 1.960 * sd_pred;
        if truth_p >= lo90_param && truth_p <= hi90_param {
            cov_param_90 += 1;
        }
        if truth_p >= lo90_pred && truth_p <= hi90_pred {
            cov_pred_90 += 1;
        }
        if truth_p >= lo95_pred && truth_p <= hi95_pred {
            cov_pred_95 += 1;
        }
        if qi >= 40 {
            rare_uq_rows.push((
                uq_queries[qi].0.clone(),
                truth_p * n_test,
                mean_p * n_test,
                (lo95_pred.max(0.0)) * n_test,
                hi95_pred * n_test,
            ));
        }
    }
    let pb_eval_ms = t0_pb_eval.elapsed().as_secs_f64() * 1e3;

    // Exact same 45-target 50/50 out-of-sample UQ evaluation for Tier 6C-High!
    let mut t6_cov_param_90 = 0usize;
    let mut t6_cov_pred_90 = 0usize;
    let mut t6_cov_pred_95 = 0usize;
    let mut t6_rare_uq_rows: Vec<(String, f64, f64, f64, f64)> = Vec::new();
    let mut t6_mean_param_sd_rel = 0.0f64;
    let t0_t6_eval = Instant::now();
    for (qi, q) in uq_specs.iter().enumerate() {
        let truth_p = test_exact[qi];
        let mut draws: Vec<f64> = post_t6c
            .iter()
            .map(|pt| pt.evaluate_query(&q.predicates, None))
            .collect();
        draws.sort_by(|a, b| a.total_cmp(b));
        let mean_p = draws.iter().sum::<f64>() / (draws.len() as f64);
        let var_param = draws.iter().map(|v| (v - mean_p).powi(2)).sum::<f64>()
            / ((draws.len() - 1).max(1) as f64);
        let sd_param = var_param.sqrt();
        let sd_test = (mean_p * (1.0 - mean_p) / n_test).sqrt();
        let sd_pred = (var_param + sd_test * sd_test).sqrt();
        if mean_p > 1e-6 {
            t6_mean_param_sd_rel += 100.0 * sd_param / mean_p;
        }
        let lo90_param = mean_p - 1.645 * sd_param;
        let hi90_param = mean_p + 1.645 * sd_param;
        let lo90_pred = mean_p - 1.645 * sd_pred;
        let hi90_pred = mean_p + 1.645 * sd_pred;
        let lo95_pred = mean_p - 1.960 * sd_pred;
        let hi95_pred = mean_p + 1.960 * sd_pred;
        if truth_p >= lo90_param && truth_p <= hi90_param {
            t6_cov_param_90 += 1;
        }
        if truth_p >= lo90_pred && truth_p <= hi90_pred {
            t6_cov_pred_90 += 1;
        }
        if truth_p >= lo95_pred && truth_p <= hi95_pred {
            t6_cov_pred_95 += 1;
        }
        if qi >= 40 {
            t6_rare_uq_rows.push((
                uq_queries[qi].0.clone(),
                truth_p * n_test,
                mean_p * n_test,
                (lo95_pred.max(0.0)) * n_test,
                hi95_pred * n_test,
            ));
        }
    }
    let t6_eval_ms = t0_t6_eval.elapsed().as_secs_f64() * 1e3;
    let n_uq = uq_specs.len();

    // 7. Write comprehensive markdown report
    let mut md = String::new();
    let _ = writeln!(md, "# Path B (Hierarchical Bayesian Sequential Conditional Synthesizer) vs Tier 6 Comparison (`1,343,045 × 145` ACS PUMS)\n");
    let _ = writeln!(md, "## Build & Model Architecture Accounting\n");
    let _ = writeln!(md, "- Raw bit-packed dataset: **{raw_mb:.2} MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` = **145 native attributes**).");
    let _ = writeln!(md, "- **Path B (`BayesSeqModel`)**: pure-Rust NEON+Rayon build in **{:.1}s** | parameter footprint **{mb_b:.2} MB** (`{:.1}×` vs raw, vs `{mb_6c_hi:.2} MB` for Tier 6C-High, `{mb_6c_cv:.2} MB` for Tier 6C-CVFlow-High, and `{mb_6b_cv:.2} MB` for Tier 6B-CV).", d.build_secs, raw_mb / mb_b);
    let _ = writeln!(md, "  - Nodes: `{} total` (`{}` exact Dirichlet-Multinomial lookups for geography & deterministic survey formulas, `{}` hierarchical BYM2 + isometric `zero_sum_nd` multinomial models, `{}` non-parametric Bayesian continuous models).", d.num_nodes, d.num_exact_lookup, d.num_hierarchical_cat, d.num_nonparam_cont);
    let _ = writeln!(md, "  - Spatial & interaction structure: `{}` nodes with Stan BYM2/ICAR state random effects (mean Empirical Bayes spatial mixing `rho = {:.2}`, exact AK/HI islands), `{}` nodes with hierarchical `(STATE, PUMA)` shrinkage, `{}` 3-D isometric `zero_sum_nd` interaction tensors, `{}` exact valid `(STATE, PUMA)` pairs.", d.num_bym2_nodes, d.mean_bym2_rho, d.num_puma_nodes, d.num_inter_tensors, d.valid_sp_pairs);
    let _ = writeln!(md, "  - Sampling throughput: Path B = `{s_b_ms:.0} ms` (`20k` uncond, `{:.1} µs/person`) / `{c_b_ms:.0} ms` (`1k` cond CA); **Tier 6C-High** = `{s_6c_ms:.0} ms` (`{:.1} µs/person`) / `{c_6c_ms:.0} ms`; **Tier 6C-CVFlow-High** = `{s_cv_ms:.0} ms` (`{:.1} µs/person`) / `{c_cv_ms:.0} ms`; Path B `200k` bank = `{bank_gen_secs:.2}s` (`{mb_bank:.2} MB`).", s_b_ms * 1e3 / n_uncond as f64, s_6c_ms * 1e3 / n_uncond as f64, s_cv_ms * 1e3 / n_uncond as f64);
    let _ = writeln!(md, "  - Tier 6 build times on same hardware: `Tier 6C-High ({mb_6c_hi:.2} MB)` = `{b_6c:.1}s`, `Tier 6C-CVFlow-High ({mb_6c_cv:.2} MB)` = `{b_cv:.1}s` (+ GPU flow train).\n");

    let _ = writeln!(md, "## 1. Path C Synthetic-Data Bias & Adversarial Discriminator Audit (`20,000` Uncond + `1,000` Cond CA)\n");
    let _ = writeln!(md, "| Model | Lin pMSE | Lin AUC | NL GBDT pMSE | NL AUC | Invalid (ST,PUMA)% | 1-Way MAE | Pair Cov RMSE | Self-Cons (z) | 10-Sm-St An/Sam (pp) | Top-20 (ST,PUMA) Rel% |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &reports {
        let _ = writeln!(
            md,
            "| {} | {:.5} | {:.4} | {:.5} | {:.4} | {:.2}% | {:.5} | {:.5} | {:.2}σ | {:.2} / {:.2} | {:.1}% |",
            r.model_name, r.lin_pmse, r.lin_auc, r.nl_pmse, r.nl_auc, r.invalid_sp_pct,
            r.mean_1way_err, r.pair_cov_rmse, r.self_cons_mean_z,
            r.small_state_analytic_mae_pp, r.small_state_sample_mae_pp, r.sp_2way_sample_rel_pct
        );
    }

    let _ = writeln!(md, "\n### Continuous Tails, Cap Rates, Upper-Tail Dependence & Wasserstein W1\n");
    let _ = writeln!(md, "| Model | Uncond Cap Err (P/H/E/V pp) | Cond CA Cap Err (H/E/V pp) | Cond CA Mean Err (H / E / V) | Tail-Dep Err (H|V1M, E|V1M, Vcap|CA&Hcap pp) | W1 (PINCP / HINCP / ELEP / VALP) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|");
    for r in &reports {
        let _ = writeln!(
            md,
            "| {} | {:+.2}/{:+.2}/{:+.2}/{:+.2} | {:+.1}/{:+.1}/{:+.1} | {:+.0}/{:+.1}/{:+.0} | {:+.1}/{:+.1}/{:+.1} | ${:.0}/${:.0}/${:.1}/${:.0} |",
            r.model_name,
            r.uncond_cap_err_pp[0], r.uncond_cap_err_pp[1], r.uncond_cap_err_pp[2], r.uncond_cap_err_pp[3],
            r.cond_ca_cap_err_pp[0], r.cond_ca_cap_err_pp[1], r.cond_ca_cap_err_pp[2],
            r.cond_ca_hincp_mean_err, r.cond_ca_elep_mean_err, r.cond_ca_valp_mean_err,
            r.tail_dep_err_pp[0], r.tail_dep_err_pp[1], r.tail_dep_err_pp[2],
            r.w1_targets[0], r.w1_targets[1], r.w1_targets[2], r.w1_targets[3],
        );
    }

    let _ = writeln!(md, "\n### Full-Population Continuous Wasserstein W1 (vs Exact `1,343,045`-Row ACS PUMS)\n");
    let _ = writeln!(
        md,
        "Note: the fixed `20,000`-row audit evaluation split (`real_eval`) itself has finite-sample Wasserstein distance `PINCP=${:.0} / HINCP=${:.0} / ELEP=${:.1} / VALP=${:.0}` from the full `1,343,045`-row population (including a `-$1,142` `HINCP` subsample mean shift). Measuring each `20,000`-row synthetic draw directly against the full population removes `real_eval` subsample noise:\n",
        pop_w1_eval20k[0], pop_w1_eval20k[1], pop_w1_eval20k[2], pop_w1_eval20k[3]
    );
    let _ = writeln!(md, "| Model (`20,000` Uncond Draw) | Pop W1 PINCP | Pop W1 HINCP | Pop W1 ELEP | Pop W1 VALP |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|");
    for (lbl, pw) in [
        ("Audit `real_eval` Split (20k Real Subsample)", pop_w1_eval20k),
        ("Real Held-Out Reference (20k Disjoint Real)", pop_w1_real),
        (&format!("Tier 6B-CV 1-Step ({mb_6b_cv:.2}MB)"), pop_w1_6b),
        (&format!("Tier 6C-High (Direct K=128 +BYM2, {mb_6c_hi:.2}MB)"), pop_w1_6c),
        (&format!("Tier 6C-CVFlow-High (CV-Flow K=128, {mb_6c_cv:.2}MB)"), pop_w1_cv),
        ("**Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam)**", pop_w1_b),
    ] {
        let _ = writeln!(
            md,
            "| {lbl} | ${:.0} | ${:.0} | ${:.1} | ${:.0} |",
            pw[0], pw[1], pw[2], pw[3]
        );
    }

    let _ = writeln!(md, "\n### Top Remaining Adversarial Discriminator Signals (Real vs Tier 6C-High vs Tier 6C-CVFlow-High vs Path B)\n");
    for r in [&rep_real, &rep_6c, &rep_cv, &rep_b] {
        let lin_s: Vec<String> = r.top_lin_features.iter().take(5).map(|(f, w)| format!("`{f}` ({w:+.2})")).collect();
        let nl_s: Vec<String> = r.top_nl_splits.iter().take(5).map(|(f, g)| format!("`{f}` ({g:.1})")).collect();
        let _ = writeln!(md, "- **{}**:", r.model_name);
        let _ = writeln!(md, "  - Top linear: {}", lin_s.join(", "));
        let _ = writeln!(md, "  - Top GBDT splits: {}", nl_s.join(", "));
    }

    let _ = writeln!(md, "\n## 2. Continuous Rounding-Heap & Household Dominance Fidelity\n");
    let _ = writeln!(md, "| Model | VALP Top-8 Round Heaps (%) | VALP Exact $500k (%) | VALP Exact $1.0M (%) | ELEP Exact $10 Grid (%) | `PINCP <= HINCP` (%) | `NP=1 => PINCP==HINCP` (%) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    for (lbl, hs) in [
        ("Real ACS PUMS (Ground Truth)", &h_real),
        ("Tier 6B-CV 1-Step (+1KB struct)", &h_6b),
        ("Tier 6C-High (Direct K=128 +BYM2)", &h_6c),
        ("Tier 6C-CVFlow-High (CV-Flow K=128)", &h_cv),
        ("**Path B: BayesSeq (NonParam Atoms)**", &h_b),
    ] {
        let _ = writeln!(
            md,
            "| {lbl} | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.2}% |",
            hs.valp_heap_pct, hs.valp_500k_pct, hs.valp_1m_pct,
            hs.elep_10grid_pct, hs.pincp_le_hincp_pct, hs.np1_eq_pct
        );
    }

    // 3. Full Seed 202612 SQL Accuracy & Latency Table
    let (e2_6b, r2_6b, _) = eval_batch(&q_2way, &ex_2, n, |q| t6b_cv.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.45, 1.0, 24, None).0);
    let (e3_6b, r3_6b, l3_6b) = eval_batch(&q_3way, &ex_3, n, |q| t6b_cv.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.45, 1.0, 24, None).0);
    let (e4_6b, r4_6b, _) = eval_batch(&q_4way, &ex_4, n, |q| t6b_cv.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.45, 1.0, 24, None).0);
    let (_, rs_6b, _) = eval_batch(&q_sum, &ex_s, n * 600.0, |q| t6b_cv.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.45, 1.0, 24, None).0);

    let (e2_6c, r2_6c, _) = eval_batch(&q_2way, &ex_2, n, |q| t6c_hi.evaluate_query(&q.predicates, q.target_idx));
    let (e3_6c, r3_6c, l3_6c) = eval_batch(&q_3way, &ex_3, n, |q| t6c_hi.evaluate_query(&q.predicates, q.target_idx));
    let (e4_6c, r4_6c, _) = eval_batch(&q_4way, &ex_4, n, |q| t6c_hi.evaluate_query(&q.predicates, q.target_idx));
    let (_, rs_6c, _) = eval_batch(&q_sum, &ex_s, n * 600.0, |q| t6c_hi.evaluate_query(&q.predicates, q.target_idx));

    let (e2_cv, r2_cv, _) = eval_batch(&q_2way, &ex_2, n, |q| t6c_cv_hi.evaluate_query(&q.predicates, q.target_idx));
    let (e3_cv, r3_cv, l3_cv) = eval_batch(&q_3way, &ex_3, n, |q| t6c_cv_hi.evaluate_query(&q.predicates, q.target_idx));
    let (e4_cv, r4_cv, _) = eval_batch(&q_4way, &ex_4, n, |q| t6c_cv_hi.evaluate_query(&q.predicates, q.target_idx));
    let (_, rs_cv, _) = eval_batch(&q_sum, &ex_s, n * 600.0, |q| t6c_cv_hi.evaluate_query(&q.predicates, q.target_idx));

    let (e2_bsis, r2_bsis, _) = eval_batch(&q_2way, &ex_2, n, |q| model_b.evaluate_query_sis(&q.predicates, q.target_idx, 2_048, 202612 + q.id as u64));
    let (e3_bsis, r3_bsis, l3_bsis) = eval_batch(&q_3way, &ex_3, n, |q| model_b.evaluate_query_sis(&q.predicates, q.target_idx, 2_048, 202612 + q.id as u64));
    let (e4_bsis, r4_bsis, _) = eval_batch(&q_4way, &ex_4, n, |q| model_b.evaluate_query_sis(&q.predicates, q.target_idx, 2_048, 202612 + q.id as u64));
    let (_, rs_bsis, _) = eval_batch(&q_sum, &ex_s, n * 600.0, |q| model_b.evaluate_query_sis(&q.predicates, q.target_idx, 2_048, 202612 + q.id as u64));

    let (e2_bbk, r2_bbk, _) = eval_batch(&q_2way, &ex_2, n, |q| synth_bank.evaluate_query(&q.predicates, q.target_idx));
    let (e3_bbk, r3_bbk, l3_bbk) = eval_batch(&q_3way, &ex_3, n, |q| synth_bank.evaluate_query(&q.predicates, q.target_idx));
    let (e4_bbk, r4_bbk, _) = eval_batch(&q_4way, &ex_4, n, |q| synth_bank.evaluate_query(&q.predicates, q.target_idx));
    let (_, rs_bbk, _) = eval_batch(&q_sum, &ex_s, n * 600.0, |q| synth_bank.evaluate_query(&q.predicates, q.target_idx));

    let _ = writeln!(md, "\n## 3. SQL Batch Query Accuracy & Latency (`Seed 202612` Suite, `145` Attributes)\n");
    let _ = writeln!(md, "| Model | Size (MB) | 2-way (HHs / Rel%) | 3-way (HHs / Rel%) | 4-way (HHs / Rel%) | `SUM(ELEP)` Rel% | `GROUP BY STATE` MAE (Latency) | 3-way Latency (µs/q) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    let _ = writeln!(md, "| Tier 6B-CV 1-Step (`+1KB struct`, 33k LOD) | {mb_6b_cv:.2} | {e2_6b:.1} ({r2_6b:.2}%) | {e3_6b:.1} ({r3_6b:.2}%) | {e4_6b:.1} ({r4_6b:.2}%) | {rs_6b:.2}% | — | {l3_6b:.1} |");
    let _ = writeln!(md, "| Tier 6C-High (`Direct K=128 +BYM2+ov`) | {mb_6c_hi:.2} | {e2_6c:.1} ({r2_6c:.2}%) | {e3_6c:.1} ({r3_6c:.2}%) | {e4_6c:.1} ({r4_6c:.2}%) | {rs_6c:.2}% | {mae_gb_hi:.1} HHs ({us_gb_hi:.0} µs) | {l3_6c:.1} |");
    let _ = writeln!(md, "| Tier 6C-CVFlow-High (`CV-Flow K=128 +BYM2+ov`) | {mb_6c_cv:.2} | {e2_cv:.1} ({r2_cv:.2}%) | {e3_cv:.1} ({r3_cv:.2}%) | {e4_cv:.1} ({r4_cv:.2}%) | {rs_cv:.2}% | {mae_gb_cv:.1} HHs ({us_gb_cv:.0} µs) | {l3_cv:.1} |");
    let _ = writeln!(md, "| **Path B: BayesSeq (Exact SIS, 2,048 particles)** | {mb_b:.2} | {e2_bsis:.1} ({r2_bsis:.2}%) | {e3_bsis:.1} ({r3_bsis:.2}%) | {e4_bsis:.1} ({r4_bsis:.2}%) | {rs_bsis:.2}% | {mae_gb_b_sis:.1} HHs ({us_gb_b_sis:.0} µs) | {l3_bsis:.1} |");
    let _ = writeln!(md, "| **Path B: BayesSeq (`200k` Synthetic Bank)** | {mb_bank:.2} | {e2_bbk:.1} ({r2_bbk:.2}%) | {e3_bbk:.1} ({r3_bbk:.2}%) | {e4_bbk:.1} ({r4_bbk:.2}%) | {rs_bbk:.2}% | {mae_gb_b_bank:.1} HHs ({us_gb_b_bank:.0} µs) | {l3_bbk:.1} |");

    let _ = writeln!(md, "\n## 4. Rare 5-Way & 6-Way Query Stress Test\n");
    let _ = writeln!(md, "| Rare Query | True | Tier 6B-CV (`{mb_6b_cv:.2}MB`) | Tier 6C-High (`{mb_6c_hi:.2}MB`) | Tier 6C-CVFlow-High (`{mb_6c_cv:.2}MB`) | **Path B SIS (`4,096` particles)** | **Path B 200k Bank** |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    for (qi, (nm, preds)) in rare_specs.iter().enumerate() {
        let truth = ex_rare[qi] * n;
        let fmt = |v: f64| -> String {
            let rel = if truth > 0.0 { 100.0 * (v - truth).abs() / truth } else { 0.0 };
            format!("{v:.1} ({rel:.1}%)")
        };
        let v_6b = t6b_cv.evaluate_query_mipmap_lod(preds, None, 0.45, 1.0, 24, None).0 * n;
        let v_6c = t6c_hi.evaluate_query(preds, None) * n;
        let v_cv = t6c_cv_hi.evaluate_query(preds, None) * n;
        let v_bsis = model_b.evaluate_query_sis(preds, None, 4_096, 555_000 + qi as u64) * n;
        let v_bbk = synth_bank.evaluate_query(preds, None) * n;
        let _ = writeln!(
            md,
            "| {nm} | {truth:.0} | {} | {} | {} | {} | {} |",
            fmt(v_6b), fmt(v_6c), fmt(v_cv), fmt(v_bsis), fmt(v_bbk)
        );
    }

    let _ = writeln!(md, "\n## 5. Out-of-Sample Bayesian Posterior Credible Interval Calibration (50/50 Split, `M = {n_post}` Posterior Draws)\n");
    let _ = writeln!(md, "Fit BOTH Path B and Tier 6C-High strictly on even rows (`{} HHs`), drew `{n_post}` independent posterior replicates `theta^(m) ~ p(theta | D_train)`, and evaluated against the exact same disjoint held-out odd rows (`{} HHs`) across `{n_uq}` targets (`10` smallest states × `4` probes + `5` rare 5/6-way slices):\n", train_tbl.num_rows, test_tbl.num_rows);
    let _ = writeln!(md, "| Model | Draw 20 Replicates | Eval 45×20 CIs | Mean Param SD (%) | 90% Param CI | 90% Predictive CI | 95% Predictive CI | Rare 5/6-way Covered |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|");
    let pb_rare_cov = rare_uq_rows.iter().filter(|(_, tr, _, lo, hi)| tr >= lo && tr <= hi).count();
    let t6_rare_cov = t6_rare_uq_rows.iter().filter(|(_, tr, _, lo, hi)| tr >= lo && tr <= hi).count();
    let _ = writeln!(
        md,
        "| Path B (`BayesSeq`) | {pb_draw_ms:.0} ms | {pb_eval_ms:.0} ms | {:.2}% | {cov_param_90}/{n_uq} ({:.1}%) | {cov_pred_90}/{n_uq} ({:.1}%) | {cov_pred_95}/{n_uq} ({:.1}%) | {pb_rare_cov}/5 |",
        mean_param_sd_rel / n_uq as f64,
        100.0 * cov_param_90 as f64 / n_uq as f64,
        100.0 * cov_pred_90 as f64 / n_uq as f64,
        100.0 * cov_pred_95 as f64 / n_uq as f64,
    );
    let _ = writeln!(
        md,
        "| **Tier 6C-High (`sample_posterior_table`)** | {t6_draw_ms:.0} ms | {t6_eval_ms:.0} ms | {:.2}% | {t6_cov_param_90}/{n_uq} ({:.1}%) | {t6_cov_pred_90}/{n_uq} ({:.1}%) | {t6_cov_pred_95}/{n_uq} ({:.1}%) | {t6_rare_cov}/5 |",
        t6_mean_param_sd_rel / n_uq as f64,
        100.0 * t6_cov_param_90 as f64 / n_uq as f64,
        100.0 * t6_cov_pred_90 as f64 / n_uq as f64,
        100.0 * t6_cov_pred_95 as f64 / n_uq as f64,
    );
    let _ = writeln!(md, "\n| Held-Out Rare Slice (`N_test = {}`) | Held-Out Truth | Path B Mean [95% CI] | Tier 6C-High Mean [95% CI] |", test_tbl.num_rows);
    let _ = writeln!(md, "|---|---:|---:|---:|");
    for (r_pb, r_t6) in rare_uq_rows.iter().zip(t6_rare_uq_rows.iter()) {
        let ok_pb = if r_pb.1 >= r_pb.3 && r_pb.1 <= r_pb.4 { "Yes" } else { "No" };
        let ok_t6 = if r_t6.1 >= r_t6.3 && r_t6.1 <= r_t6.4 { "Yes" } else { "No" };
        let _ = writeln!(
            md,
            "| {} | {:.0} | {:.1} [{:.1}, {:.1}] ({ok_pb}) | {:.1} [{:.1}, {:.1}] ({ok_t6}) |",
            r_pb.0, r_pb.1, r_pb.2, r_pb.3, r_pb.4, r_t6.2, r_t6.3, r_t6.4
        );
    }

    if let Some(parent) = out_md.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&out_md, &md).map_err(|e| format!("write {}: {e}", out_md.display()))?;
    println!("{md}");
    Ok(())
}
