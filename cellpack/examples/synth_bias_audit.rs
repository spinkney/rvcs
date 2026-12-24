use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dae_cell::DiffusionEncoderCellTable;
use cellpack::dae_global::{GlobalAggConfig, GlobalDiffusionLatent};
use cellpack::dae_model::{LoadedDaeModel, PosteriorLatentDraws};
use cellpack::dataset::BitTable;
use cellpack::flow_superres::TiledFlowBank;
use cellpack::native_schema::NativePerson;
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

fn main() -> Result<(), String> {
    let t6c_only = std::env::args().any(|a| a == "--t6c-only");
    let ablate_t = std::env::args().any(|a| a == "--ablate-t");
    let diag_leaks = std::env::args().any(|a| a == "--diag-leaks");
    let data_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin");
    let part_cache = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/cache_part_pca48_k500.bin");
    let out_md = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/synth_bias_audit.md");

    eprintln!("[synth-audit] loading BitTable & cached k_min=500 partition...");
    let table = BitTable::load(&data_path)?;
    let p_base = load_cached_partition(&part_cache)?;

    let t6_k500 = Arc::new(StanTensorTable::load(
        &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_direct_r2048_k500/model.cpkt6"),
        0,
    )?);
    let schema = &t6_k500.schema;

    let col_map: HashMap<&str, usize> = table.columns.iter().map(|c| (c.name.as_str(), c.id)).collect();
    let get = |name: &str| -> usize { *col_map.get(name).unwrap_or_else(|| panic!("missing {name}")) };
    let ca_preds = [
        (get("STATE_06"), false),
        (get("VEH_2"), false),
        (get("ELEP_ge_200"), false),
        (get("MAR_1"), false),
    ];

    let n_uncond = 20_000usize;
    let n_cond = 1_000usize;

    eprintln!("[synth-audit] building Path C ground-truth audit context (N_eval={n_uncond})...");
    let ctx = AuditContext::build(&table, schema, n_uncond);

    let mut reports: Vec<SynthBiasReport> = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(20261223);

    // 0. Disjoint Held-Out Real Reference (exact finite-sample Monte Carlo floor!)
    {
        let t0 = Instant::now();
        reports.push(ctx.audit_real_reference(
            "Real Held-Out Reference (MC floor)",
            &table,
            n_uncond,
            n_cond,
            &ca_preds,
        ));
        eprintln!("  Real Reference done in {:.1}s", t0.elapsed().as_secs_f64());
    }

    if !t6c_only && !ablate_t && !diag_leaks {
        // 1. Tier 5A-Unified & Tier 5B-Unified
        eprintln!("[synth-audit] auditing Tier 5A-Unified & Tier 5B-Unified...");
        let t5_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier5_unified");
        let loaded_t5 = LoadedDaeModel::load(&t5_dir.join("model.cpkdae"))?;
        let posteriors_t5 = PosteriorLatentDraws::load(&t5_dir.join("posteriors.cpklat"))?;
        let t5a = GlobalDiffusionLatent::new(loaded_t5.clone(), GlobalAggConfig::default());
        let t5b = DiffusionEncoderCellTable::build_from_posteriors_v2(
            &table,
            loaded_t5.schema.clone(),
            loaded_t5.decoder.clone(),
            &posteriors_t5,
            "t5u-r12-rel",
            500,
            &p_base.cells,
            12,
            16,
            Some(0.04),
            Some(0.25),
            true,
        )?;

        let t0 = Instant::now();
        let s5a: Vec<NativePerson> = (0..n_uncond).map(|_| t5a.sample_unconditional(&mut rng)).collect();
        let c5a = t5a.sample_conditional(&ca_preds, n_cond, &mut rng);
        reports.push(ctx.audit_model("Tier 5A-Unified (0 cells)", &table, schema, &s5a, &c5a, |p| t5a.evaluate_query(p, None)));
        eprintln!("  Tier 5A done in {:.1}s", t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let s5b: Vec<NativePerson> = (0..n_uncond).map(|_| t5b.sample_unconditional(&mut rng)).collect();
        let c5b = t5b.sample_conditional(&ca_preds, n_cond, &mut rng);
        reports.push(ctx.audit_model("Tier 5B-Unified (k500, r=12)", &table, schema, &s5b, &c5b, |p| t5b.evaluate_query(p, None)));
        eprintln!("  Tier 5B done in {:.1}s", t0.elapsed().as_secs_f64());

        // 2. Tier 6A-k500 & Tier 6B Flow
        eprintln!("[synth-audit] auditing Tier 6A-k500 & Tier 6B Neural Flow...");
        let t6_flow = Arc::new(StanTensorTable::load(
            &PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_flow/model.cpkt6"),
            4096,
        )?);

        let t0 = Instant::now();
        let s6a: Vec<NativePerson> = (0..n_uncond).map(|_| t6_k500.sample_unconditional(&mut rng)).collect();
        let c6a = t6_k500.sample_conditional(&ca_preds, n_cond, &mut rng);
        reports.push(ctx.audit_model("Tier 6A-k500 (Direct R=2048)", &table, schema, &s6a, &c6a, |p| t6_k500.evaluate_query(p, None)));
        eprintln!("  Tier 6A-k500 done in {:.1}s", t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let s6b: Vec<NativePerson> = (0..n_uncond).map(|_| t6_flow.sample_unconditional(&mut rng)).collect();
        let c6b = t6_flow.sample_conditional(&ca_preds, n_cond, &mut rng);
        reports.push(ctx.audit_model("Tier 6B Flow (4k bank)", &table, schema, &s6b, &c6b, |p| t6_flow.evaluate_query(p, None)));
        eprintln!("  Tier 6B Flow done in {:.1}s", t0.elapsed().as_secs_f64());

        // 2b. Tier 6B-CV 1-Step CTF Flow (pure neural & +1KB zero-cell structural rules)
        let ctf_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6");
        if ctf_path.exists() {
            eprintln!("[synth-audit] auditing Tier 6B-CV 1-Step CTF Flow...");
            let t0 = Instant::now();
            let ctf_pure = TiledFlowBank::load_ctf_flow(&ctf_path, 64, 0.002)?;
            let s_cp: Vec<NativePerson> = (0..n_uncond).map(|_| ctf_pure.sample_unconditional(&mut rng)).collect();
            let c_cp = ctf_pure.sample_conditional_tiled(&ca_preds, n_cond, &mut rng);
            reports.push(ctx.audit_model("Tier 6B-CV 1-Step (pure, 33k)", &table, schema, &s_cp, &c_cp, |p| ctf_pure.evaluate_query_tiled(p, None)));
            eprintln!("  Tier 6B-CV pure done in {:.1}s", t0.elapsed().as_secs_f64());

            let t0 = Instant::now();
            let mut ctf_rules = ctf_pure;
            ctf_rules.attach_structural_rules(&table, 500);
            let s_cr: Vec<NativePerson> = (0..n_uncond).map(|_| ctf_rules.sample_unconditional(&mut rng)).collect();
            let c_cr = ctf_rules.sample_conditional_tiled(&ca_preds, n_cond, &mut rng);
            reports.push(ctx.audit_model("Tier 6B-CV 1-Step (+1KB struct, 0 cells)", &table, schema, &s_cr, &c_cr, |p| ctf_rules.evaluate_query_tiled(p, None)));
            eprintln!("  Tier 6B-CV +struct done in {:.1}s", t0.elapsed().as_secs_f64());
        }
    }

    // 3. Tier 6C-Balanced & Tier 6C-High (+BYM2)
    eprintln!("[synth-audit] building & auditing Tier 6C-Balanced & Tier 6C-High (+BYM2)...");
    let cfg_bal = StanResidualCellConfig {
        stan_subspace_dim: 96,
        glob_res_rank: 8,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        subspace_temp_alpha: 0.15,
        loading_ov_max_cols: 0,
        geo_max_cell_states: 12,
        geo_bym2_lambda: 2.0,
        geo_puma_prof_beta: 0.15,
        geo_puma_gamma: 1.0,
        ..StanResidualCellConfig::default()
    };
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

    if diag_leaks {
        eprintln!("[diag-leaks] inspecting remaining Pair Cov, WATP_NA x WATFP_3, ELEP, PINCP x HINCP...");
        let t6c = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_hi)?;
        let s: Vec<NativePerson> = (0..n_uncond).map(|_| t6c.sample_unconditional(&mut rng)).collect();
        let c = t6c.sample_conditional(&ca_preds, n_cond, &mut rng);
        reports.push(ctx.audit_model("Tier 6C-High (mono-SS, rho_in=0)", &table, schema, &s, &c, |p| t6c.evaluate_query(p, None)));

        let true_means = table.col_means();
        let act: Vec<usize> = true_means
            .iter()
            .enumerate()
            .filter(|&(_, &p)| (0.05..=0.90).contains(&p))
            .map(|(col, _)| col)
            .take(32)
            .collect();
        let syn_words: Vec<Vec<u64>> = s.iter().map(|p| p.to_bit_words(schema)).collect();
        let s_bit = |r: usize, col: usize| ((syn_words[r][col >> 6] >> (col & 63)) & 1) != 0;
        let mut diffs = Vec::new();
        for i in 0..act.len() {
            let ca = act[i];
            let pa_s = (0..s.len()).filter(|&r| s_bit(r, ca)).count() as f64 / s.len() as f64;
            for j in (i + 1)..act.len() {
                let cb = act[j];
                let pb_s = (0..s.len()).filter(|&r| s_bit(r, cb)).count() as f64 / s.len() as f64;
                let pab_s = (0..s.len()).filter(|&r| s_bit(r, ca) && s_bit(r, cb)).count() as f64 / s.len() as f64;
                let cov_s = pab_s - pa_s * pb_s;
                let wpr = table.words_per_row;
                let mut tr_ab = 0usize;
                for r in 0..table.num_rows {
                    let w = &table.words[r * wpr..(r + 1) * wpr];
                    if ((w[ca >> 6] >> (ca & 63)) & 1) != 0 && ((w[cb >> 6] >> (cb & 63)) & 1) != 0 {
                        tr_ab += 1;
                    }
                }
                let pab_t = tr_ab as f64 / table.num_rows as f64;
                let cov_t = pab_t - true_means[ca] * true_means[cb];
                let pab_an = t6c.evaluate_query(&[(ca, false), (cb, false)], None);
                let cov_an = pab_an - true_means[ca] * true_means[cb];
                diffs.push(((cov_s - cov_t).abs(), ca, cb, cov_t, cov_an, cov_s));
            }
        }
        diffs.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("\nTop 10 Pair Cov discrepancies (colA, colB | true_cov, analytic_cov, synth_cov):");
        for &(err, ca, cb, ct, can, cs) in diffs.iter().take(10) {
            eprintln!(
                "  {:22} x {:22} | err={:.5} | true={:+.5} | an={:+.5} | syn={:+.5}",
                table.columns[ca].name, table.columns[cb].name, err, ct, can, cs
            );
        }

        let c_wna = get("WATP_NA");
        let c_wf3 = get("WATFP_3");
        let p_an_w = t6c.evaluate_query(&[(c_wna, false), (c_wf3, false)], None);
        let p_s_w = (0..s.len()).filter(|&r| s_bit(r, c_wna) && s_bit(r, c_wf3)).count() as f64 / s.len() as f64;
        let wpr = table.words_per_row;
        let p_t_w = (0..table.num_rows)
            .filter(|&r| {
                let w = &table.words[r * wpr..(r + 1) * wpr];
                ((w[c_wna >> 6] >> (c_wna & 63)) & 1) != 0 && ((w[c_wf3 >> 6] >> (c_wf3 & 63)) & 1) != 0
            })
            .count() as f64 / table.num_rows as f64;
        let mut r2_wna_sum = 0.0;
        let mut r2_wf3_sum = 0.0;
        let mut w_mix = 0.0;
        for cl in &t6c.cells {
            if cl.pure_state(c_wna) == 2 && cl.pure_state(c_wf3) == 2 {
                r2_wna_sum += cl.weight * t6c.cell_col_glob_r2(cl, c_wna).0;
                r2_wf3_sum += cl.weight * t6c.cell_col_glob_r2(cl, c_wf3).0;
                w_mix += cl.weight;
            }
        }
        eprintln!(
            "\nWATP_NA x WATFP_3: true={:.5} (P_wna={:.5}, P_wf3={:.5}), analytic={:.5}, synth={:.5} | mix_w={:.3}, avg_r2(WATP_NA)={:.3}, avg_r2(WATFP_3)={:.3}",
            p_t_w, true_means[c_wna], true_means[c_wf3], p_an_w, p_s_w, w_mix,
            r2_wna_sum / w_mix.max(1e-9), r2_wf3_sum / w_mix.max(1e-9)
        );

        let cpos_e = schema.target_to_cont_pos[2].unwrap();
        let ths = [0.001, 0.15, 0.25, 0.30, 0.3333, 0.45, 0.50, 0.60, 0.6667, 0.75, 0.90, 0.995];
        eprintln!("\nCONT_ELEP CDF (Real vs Synth):");
        for &th in &ths {
            let r_cdf = table.targets[2].iter().filter(|&&v| (v as f64) <= th).count() as f64 / table.num_rows as f64;
            let s_cdf = s.iter().filter(|p| p.cont_values_norm[cpos_e] <= th).count() as f64 / s.len() as f64;
            eprintln!("  <= {:6.4} (${:5.1}): real={:.4}, synth={:.4}, diff={:+.4}", th, th * 600.0, r_cdf, s_cdf, s_cdf - r_cdf);
        }

        // Check PINCP vs HINCP ordering & NP_1 equality in NATIVE DOLLARS on real BitTable!
        let c_np1 = get("NP_1");
        let max_pincp = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[0].unwrap()]].max_val;
        let max_hincp = schema.attributes[schema.cont_attr_indices[schema.target_to_cont_pos[1].unwrap()]].max_val;
        let (mut n_pos_ph, mut n_le_ph, mut n_np1, mut n_np1_eq) = (0usize, 0usize, 0usize, 0usize);
        for r in 0..table.num_rows {
            let p_d = (table.targets[0][r] as f64) * max_pincp;
            let h_d = (table.targets[1][r] as f64) * max_hincp;
            if p_d > 0.0 || h_d > 0.0 {
                n_pos_ph += 1;
                if p_d <= h_d + 1.0 || (table.targets[0][r] >= 0.999 && table.targets[1][r] >= 0.999) {
                    n_le_ph += 1;
                }
            }
            let w = &table.words[r * wpr..(r + 1) * wpr];
            if ((w[c_np1 >> 6] >> (c_np1 & 63)) & 1) != 0 {
                n_np1 += 1;
                if (p_d - h_d).abs() < 10.0 || (p_d >= max_pincp - 1.0 && h_d >= max_pincp - 1.0) {
                    n_np1_eq += 1;
                }
            }
        }
        eprintln!(
            "\nReal PINCP (max={max_pincp:.0}) vs HINCP (max={max_hincp:.0}): P(PINCP<=HINCP | pos)={:.4} ({}/{}), P(PINCP==HINCP | NP_1)={:.4} ({}/{})",
            n_le_ph as f64 / n_pos_ph.max(1) as f64, n_le_ph, n_pos_ph,
            n_np1_eq as f64 / n_np1.max(1) as f64, n_np1_eq, n_np1
        );
    } else if ablate_t {
        eprintln!("[synth-audit] ablating Student-t latent_t_df on Tier 6C-High (+BYM2+ov)...");
        let t6c_base = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg_hi)?;
        for df in [0.0f64, 16.0, 10.0, 6.0] {
            let t0 = Instant::now();
            let mut t6c = t6c_base.clone();
            t6c.config.latent_t_df = df;
            let lbl = if df <= 2.0 {
                "Tier 6C-High (Gaussian)".to_string()
            } else {
                format!("Tier 6C-High (Student-t df={df:.0})")
            };
            let s: Vec<NativePerson> = (0..n_uncond).map(|_| t6c.sample_unconditional(&mut rng)).collect();
            let c = t6c.sample_conditional(&ca_preds, n_cond, &mut rng);
            reports.push(ctx.audit_model(&lbl, &table, schema, &s, &c, |p| t6c.evaluate_query(p, None)));
            eprintln!("  {lbl} done in {:.1}s", t0.elapsed().as_secs_f64());
        }
    } else {
        for (lbl, cfg, seed) in [
            ("Tier 6C-Balanced (+BYM2)", cfg_bal, 20261231u64),
            ("Tier 6C-High (+BYM2+ov)", cfg_hi, 20261232u64),
        ] {
            let t0 = Instant::now();
            let t6c = StanResidualCellTable::build(&table, &p_base, t6_k500.clone(), cfg)?;
            let s = t6c.sample_unconditional_batch(n_uncond, seed);
            let c = t6c.sample_conditional(&ca_preds, n_cond, &mut rng);
            reports.push(ctx.audit_model(lbl, &table, schema, &s, &c, |p| t6c.evaluate_query(p, None)));
            eprintln!("  {lbl} done in {:.1}s", t0.elapsed().as_secs_f64());
        }
        let ctf_path = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6");
        if ctf_path.exists() {
            let t6_cv_base = Arc::new(TiledFlowBank::load_ctf_flow(&ctf_path, 16, 0.002)?.table);
            for (lbl, cfg, seed) in [
                ("Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2)", cfg_bal, 20261233u64),
                ("Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov)", cfg_hi, 20261234u64),
            ] {
                let t0 = Instant::now();
                let t6c = StanResidualCellTable::build(&table, &p_base, t6_cv_base.clone(), cfg)?;
                let s = t6c.sample_unconditional_batch(n_uncond, seed);
                let c = t6c.sample_conditional(&ca_preds, n_cond, &mut rng);
                reports.push(ctx.audit_model(lbl, &table, schema, &s, &c, |p| t6c.evaluate_query(p, None)));
                eprintln!("  {lbl} done in {:.1}s", t0.elapsed().as_secs_f64());
            }
        }
    }

    // Format comprehensive Path C Markdown Report
    let mut md = String::new();
    let _ = writeln!(md, "# Path C Synthetic-Bias & Small-Cell Audit (`20,000` Unconditional + `1,000` Conditional CA Samples)\n");
    let _ = writeln!(md, "Held-out adversarial propensity discriminators (`50/50` split, `0.0000` pMSE / `0.500` AUC = indistinguishable), impossible `(STATE, PUMA)` rate, 10-smallest-state calibration, upper-tail dependence, exact cap-rate fidelity, and analytical-vs-sampler self-consistency.\n");

    let _ = writeln!(md, "## 1. Adversarial Propensity & Structural Integrity\n");
    let _ = writeln!(md, "| Model | Lin pMSE | Lin AUC | NL GBDT pMSE | NL GBDT AUC | Invalid `(ST,PUMA)`% | 1-Way Err | Pair Cov RMSE | Self-Cons Gap (Mean `z`) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &reports {
        let _ = writeln!(
            md,
            "| {} | {:.5} | {:.4} | {:.5} | {:.4} | {:.2}% | {:.5} | {:.5} | {:.5} ({:.2}σ) |",
            r.model_name, r.lin_pmse, r.lin_auc, r.nl_pmse, r.nl_auc, r.invalid_sp_pct,
            r.mean_1way_err, r.pair_cov_rmse, r.self_cons_mae, r.self_cons_mean_z
        );
    }

    let _ = writeln!(md, "\n## 2. Small-Subgroup Calibration, Upper-Tail Dependence & Exact Cap Rates\n");
    let _ = writeln!(md, "| Model | 10-Small-State MAE (An / Sam, pp) | Top-20 `(ST,PUMA)` Rel% | Uncond Cap Err pp (`P/H/E/V`) | Cond CA Cap Err pp (`H/E/V`) | Cond CA Mean Err (`HINCP / ELEP / VALP`) | Tail-Dep Err pp (`H|V1M`, `E|V1M`, `Vc|CA&Hc`) |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|");
    for r in &reports {
        let _ = writeln!(
            md,
            "| {} | {:.2} / {:.2} | {:.1}% | {:+.1}/{:+.1}/{:+.1}/{:+.1} | {:+.1}/{:+.1}/{:+.1} | {:+.0} / {:+.1} / {:+.0} | {:+.1} / {:+.1} / {:+.1} |",
            r.model_name,
            r.small_state_analytic_mae_pp, r.small_state_sample_mae_pp,
            r.sp_2way_sample_rel_pct,
            r.uncond_cap_err_pp[0], r.uncond_cap_err_pp[1], r.uncond_cap_err_pp[2], r.uncond_cap_err_pp[3],
            r.cond_ca_cap_err_pp[0], r.cond_ca_cap_err_pp[1], r.cond_ca_cap_err_pp[2],
            r.cond_ca_hincp_mean_err, r.cond_ca_elep_mean_err, r.cond_ca_valp_mean_err,
            r.tail_dep_err_pp[0], r.tail_dep_err_pp[1], r.tail_dep_err_pp[2],
        );
    }

    let _ = writeln!(md, "\n## 3. Top Discriminating Features & Interactions (What Leaks Synthetic Bias)\n");
    for r in &reports {
        let lin_str: Vec<String> = r.top_lin_features.iter().take(6).map(|(k, v)| format!("`{k}` ({v:.3})")).collect();
        let nl_str: Vec<String> = r.top_nl_splits.iter().take(6).map(|(k, v)| format!("`{k}` ({v:.1})")).collect();
        let _ = writeln!(md, "- **{}**", r.model_name);
        let _ = writeln!(md, "  - Linear top leaks: {}", lin_str.join(", "));
        let _ = writeln!(md, "  - Nonlinear GBDT top splits: {}", nl_str.join(", "));
    }

    println!("{md}");
    if !t6c_only && !ablate_t && !diag_leaks {
        std::fs::write(&out_md, &md).map_err(|e| format!("write {}: {e}", out_md.display()))?;
        eprintln!("[synth-audit] wrote {}", out_md.display());
    }
    Ok(())
}
