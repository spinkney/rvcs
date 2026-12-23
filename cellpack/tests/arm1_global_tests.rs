use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dae_global::{GlobalAggConfig, GlobalDiffusionLatent};
use cellpack::dae_model::LoadedDaeModel;
use cellpack::dataset::BitTable;
use cellpack::query::{QuerySpec, evaluate_exact_batch};

fn load_synth_fixture() -> Option<(BitTable, LoadedDaeModel)> {
    let fix_dir = Path::new("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture");
    let model_path = fix_dir.join("model.cpkdae");
    let bin_path = fix_dir.join("synth.cpkbin");
    if !model_path.exists() || !bin_path.exists() {
        return None;
    }
    let table = BitTable::load(&bin_path).expect("load synth.cpkbin");
    let loaded = LoadedDaeModel::load(&model_path).expect("load model.cpkdae");
    Some((table, loaded))
}

fn mean_sq_norm(zs: &[Vec<f64>]) -> f64 {
    zs.iter()
        .map(|z| z.iter().map(|&v| v * v).sum::<f64>())
        .sum::<f64>()
        / (zs.len().max(1) as f64)
}

#[test]
fn test_default_config_and_zero_cell_accounting() {
    let cfg = GlobalAggConfig::default();
    assert_eq!(cfg.prior_bank_size, 16_384);
    assert!(cfg.use_global_1way_anchor);

    let Some((_, loaded)) = load_synth_fixture() else {
        eprintln!("Skipping because out/dae_synth_fixture is missing");
        return;
    };
    let t5a_cal = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 512,
            smc_particles: 64,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 16,
            pf_ode_steps: 8,
            seed: 42,
        },
    );
    let t5a_uncal = t5a_cal.clone_with_anchor(false);
    assert_eq!(t5a_cal.prior_bank_z.len(), 512);
    assert_eq!(t5a_cal.prior_bank_phi.len(), 512);
    assert_eq!(t5a_cal.ess_rejuv_threshold, 32.0);
    let expected_anchor_bytes =
        (loaded.global_col_means.len() + loaded.global_target_means.len()) * 4;
    assert_eq!(
        t5a_cal.total_compressed_bytes() - t5a_uncal.total_compressed_bytes(),
        expected_anchor_bytes
    );
}

#[test]
fn test_fb_dmh_and_exact_mala_invariance_on_synth_fixture() {
    let Some((table, loaded)) = load_synth_fixture() else {
        eprintln!("Skipping because out/dae_synth_fixture is missing");
        return;
    };
    let col_idx = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a3_c3 = col_idx("A3_c3");
    let skew_ge200 = col_idx("SKEW_ge_200");

    let t5a = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 2048,
            smc_particles: 64,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: false,
            pf_is_samples: 16,
            pf_ode_steps: 8,
            seed: 12345,
        },
    );

    // 1. Unconditional FB-DMH stationarity: p_omega(z) must stay non-drifting over 20 steps
    let empty_cond = loaded.schema.compile_query(&[], None);
    let cond_e = loaded
        .schema
        .compile_query(&[(a3_c3, false), (skew_ge200, false)], Some(0));

    let n_init = 256usize;
    let mut uncond_particles: Vec<Vec<f64>> = (0..n_init)
        .map(|i| t5a.prior_bank_z[i * (t5a.prior_bank_z.len() / n_init)].clone())
        .collect();
    let init_norm2 = mean_sq_norm(&uncond_particles);
    let eval_mean_e = |zs: &[Vec<f64>]| -> (f64, f64) {
        let mut phi = vec![0.0; loaded.decoder.hidden_dim];
        let mut probs = Vec::new();
        let mut sp = 0.0;
        let mut sm = 0.0;
        for z in zs {
            loaded.decoder.eval_trunk(z, &mut phi);
            let (p, m) = loaded
                .decoder
                .eval_query_factors_from_phi(&loaded.schema, &cond_e, &phi, &mut probs);
            sp += p;
            sm += m;
        }
        (sp / zs.len() as f64, sm / zs.len() as f64)
    };
    let (init_pe, init_me) = eval_mean_e(&uncond_particles);

    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let mut uncond_acc = 0usize;
    let n_steps_uncond = 20usize;
    for z in &mut uncond_particles {
        for _ in 0..n_steps_uncond {
            let (acc, _) = t5a.fb_dmh_step(z, &empty_cond, 0.12, 4, 1.0, &mut rng);
            if acc {
                uncond_acc += 1;
            }
        }
    }
    let after_norm2 = mean_sq_norm(&uncond_particles);
    let (after_pe, after_me) = eval_mean_e(&uncond_particles);
    eprintln!(
        "Unconditional FB-DMH (20 steps): acc={:.2}, norm2 {:.3}->{:.3}, P(E) {:.4}->{:.4}, M(E) {:.4}->{:.4}",
        uncond_acc as f64 / (n_init * n_steps_uncond) as f64,
        init_norm2,
        after_norm2,
        init_pe,
        after_pe,
        init_me,
        after_me
    );
    assert_eq!(uncond_acc, n_init * n_steps_uncond);
    assert!(
        (after_norm2 - init_norm2).abs() / init_norm2 < 0.15,
        "Unconditional FB-DMH norm drifted: {init_norm2:.3} -> {after_norm2:.3}"
    );
    assert!(
        (after_pe - init_pe).abs() < 0.03,
        "Unconditional FB-DMH P(E) drifted: {init_pe:.4} -> {after_pe:.4}"
    );

    // 2. Conditional FB-DMH stationarity: targeting p(z | E) propto p_omega(z) * P_psi(E | z)
    let mut phi = vec![0.0; loaded.decoder.hidden_dim];
    let mut probs = Vec::new();
    let mut post_w = Vec::with_capacity(t5a.prior_bank_z.len());
    let mut w_sum = 0.0;
    let mut exact_post_norm2 = 0.0;
    let mut exact_post_cond_y = 0.0;
    let dom = &cond_e.cont_constraints[0].domain;
    for (z, phi_s) in t5a.prior_bank_z.iter().zip(t5a.prior_bank_phi.iter()) {
        let (p, m) = loaded
            .decoder
            .eval_query_factors_from_phi(&loaded.schema, &cond_e, phi_s, &mut probs);
        post_w.push(p);
        w_sum += p;
        let z2: f64 = z.iter().map(|&v| v * v).sum();
        exact_post_norm2 += p * z2;
        exact_post_cond_y += m;
    }
    exact_post_norm2 /= w_sum;
    exact_post_cond_y /= w_sum;

    // Resample 128 exact initial posterior particles from prior_bank_z
    let n_post = 128usize;
    let step = w_sum / (n_post as f64);
    let mut cum = post_w[0];
    let mut j = 0usize;
    let mut post_particles = Vec::with_capacity(n_post);
    for i in 0..n_post {
        let tgt = (i as f64 + 0.5) * step;
        while cum < tgt && j + 1 < post_w.len() {
            j += 1;
            cum += post_w[j];
        }
        post_particles.push(t5a.prior_bank_z[j].clone());
    }

    let mut post_acc = 0usize;
    let n_steps_post = 15usize;
    for z in &mut post_particles {
        for _ in 0..n_steps_post {
            let (acc, _) = t5a.fb_dmh_step(z, &cond_e, 0.12, 4, 1.0, &mut rng);
            if acc {
                post_acc += 1;
            }
        }
    }
    let post_acc_rate = post_acc as f64 / (n_post * n_steps_post) as f64;
    let fb_post_norm2 = mean_sq_norm(&post_particles);
    let mut fb_post_cond_y = 0.0;
    for z in &post_particles {
        loaded.decoder.eval_trunk(z, &mut phi);
        let dist = loaded.decoder.cont_heads[0].eval_dist(&phi);
        let p = dist.prob_domain(dom);
        fb_post_cond_y += if p > 1e-12 {
            dist.truncated_mean(dom) / p
        } else {
            dist.unconditional_mean()
        };
    }
    fb_post_cond_y /= n_post as f64;
    eprintln!(
        "Conditional FB-DMH (15 steps): acc={post_acc_rate:.2}, norm2 exact={exact_post_norm2:.3} fb={fb_post_norm2:.3}, E[Y|E] exact={exact_post_cond_y:.4} fb={fb_post_cond_y:.4}"
    );
    assert!(
        post_acc_rate > 0.15 && post_acc_rate < 0.99,
        "Conditional FB-DMH acceptance rate out of healthy band: {post_acc_rate:.3}"
    );
    assert!(
        (fb_post_norm2 - exact_post_norm2).abs() / exact_post_norm2 < 0.20,
        "Conditional FB-DMH norm drifted: exact={exact_post_norm2:.3} fb={fb_post_norm2:.3}"
    );
    assert!(
        (fb_post_cond_y - exact_post_cond_y).abs() / exact_post_cond_y < 0.15,
        "Conditional FB-DMH E[Y|E] drifted: exact={exact_post_cond_y:.4} fb={fb_post_cond_y:.4}"
    );

    // 3. Exact MALA invariance using exact batched-JVP PF-ODE log p_omega(z)
    let n_mala = 40usize;
    let mut mala_prior: Vec<Vec<f64>> = (0..n_mala)
        .map(|i| t5a.prior_bank_z[i * (t5a.prior_bank_z.len() / n_mala)].clone())
        .collect();
    let mala_init_norm2 = mean_sq_norm(&mala_prior);
    let mut mala_acc = 0usize;
    let mala_steps = 8usize;
    for z in &mut mala_prior {
        for _ in 0..mala_steps {
            let (acc, log_pi) = t5a.mala_step_exact_pf_ode(z, &empty_cond, 0.015, 12, &mut rng);
            assert!(log_pi.is_finite());
            if acc {
                mala_acc += 1;
            }
        }
    }
    let mala_acc_rate = mala_acc as f64 / (n_mala * mala_steps) as f64;
    let mala_after_norm2 = mean_sq_norm(&mala_prior);

    // Also test conditional MALA invariance on E = A3_c3 & SKEW_ge_200
    let mut mala_post: Vec<Vec<f64>> = post_particles[..n_mala].to_vec();
    let mut mala_post_acc = 0usize;
    for z in &mut mala_post {
        for _ in 0..mala_steps {
            let (acc, log_pi) = t5a.mala_step_exact_pf_ode(z, &cond_e, 0.015, 12, &mut rng);
            assert!(log_pi.is_finite());
            if acc {
                mala_post_acc += 1;
            }
        }
    }
    let mala_post_acc_rate = mala_post_acc as f64 / (n_mala * mala_steps) as f64;
    let mala_post_norm2 = mean_sq_norm(&mala_post);
    eprintln!(
        "Exact PF-ODE MALA (8 steps): prior acc={mala_acc_rate:.2} norm2 {mala_init_norm2:.3}->{mala_after_norm2:.3} | post acc={mala_post_acc_rate:.2} norm2 {exact_post_norm2:.3}->{mala_post_norm2:.3}"
    );
    assert!(
        mala_acc_rate > 0.25,
        "Prior MALA acceptance rate too low: {mala_acc_rate:.3}"
    );
    assert!(
        mala_post_acc_rate > 0.20,
        "Posterior MALA acceptance rate too low: {mala_post_acc_rate:.3}"
    );
    assert!(
        (mala_after_norm2 - mala_init_norm2).abs() / mala_init_norm2 < 0.20,
        "Exact MALA prior norm drifted: {mala_init_norm2:.3} -> {mala_after_norm2:.3}"
    );
    assert!(
        (mala_post_norm2 - exact_post_norm2).abs() / exact_post_norm2 < 0.20,
        "Exact MALA posterior norm drifted: {exact_post_norm2:.3} -> {mala_post_norm2:.3}"
    );
}

#[test]
fn test_ess_gated_direct_vs_rare_fb_dmh_smc_agreement_and_zero_cap_clipping() {
    let Some((table, loaded)) = load_synth_fixture() else {
        eprintln!("Skipping because out/dae_synth_fixture is missing");
        return;
    };
    let col_idx = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a0_1 = col_idx("A0_1");
    let a1_1 = col_idx("A1_1");
    let a2_1 = col_idx("A2_1");
    let a3_c3 = col_idx("A3_c3");
    let skew_ge200 = col_idx("SKEW_ge_200");

    let t5a_direct = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 4096,
            smc_particles: 96,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 32,
            pf_ode_steps: 8,
            seed: 2026,
        },
    );
    // Force every query down the rare-event tempered FB-DMH SMC path for direct cross-check
    let t5a_forced_smc = t5a_direct.clone().with_ess_rejuv_threshold(1e9);

    let queries = vec![
        QuerySpec {
            id: 0,
            name: "xor3".into(),
            group: "xor".into(),
            predicates: vec![(a0_1, false), (a1_1, false), (a2_1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "corr_2way".into(),
            group: "2way".into(),
            predicates: vec![(a3_c3, false), (skew_ge200, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "trunc_sum".into(),
            group: "sum".into(),
            predicates: vec![(a3_c3, false), (skew_ge200, false)],
            target_idx: Some(0),
            weight: 1.0,
        },
        QuerySpec {
            id: 3,
            name: "3way_corr".into(),
            group: "3way".into(),
            predicates: vec![(a0_1, false), (a3_c3, false), (skew_ge200, false)],
            target_idx: None,
            weight: 1.0,
        },
    ];
    let exact = evaluate_exact_batch(&table, &queries);

    for (qi, q) in queries.iter().enumerate() {
        let r_dir = t5a_direct.evaluate_query_smc(&q.predicates, q.target_idx, 900 + qi as u64);
        let mut smc_vals = Vec::new();
        for rep in 0..5u64 {
            smc_vals.push(
                t5a_forced_smc
                    .evaluate_query_smc(&q.predicates, q.target_idx, 900 + (qi as u64) * 31 + rep)
                    .estimate,
            );
        }
        let smc_mean = smc_vals.iter().sum::<f64>() / (smc_vals.len() as f64);
        let smc_std = (smc_vals
            .iter()
            .map(|&v| (v - smc_mean).powi(2))
            .sum::<f64>()
            / (smc_vals.len() as f64))
            .sqrt();
        eprintln!(
            "Query {}: exact={:.5} | direct={:.5} (ESS={:.1}) | forced-FB-DMH-SMC mean={:.5}±{:.5} {:?}",
            q.name, exact[qi], r_dir.estimate, r_dir.ess, smc_mean, smc_std, smc_vals
        );
        if exact[qi] < 1e-4 {
            assert!(r_dir.estimate < 0.05, "Direct XOR failed: {}", r_dir.estimate);
            assert!(smc_mean < 0.05, "FB-DMH SMC XOR failed: {}", smc_mean);
        } else {
            assert!(
                r_dir.ess >= 32.0,
                "Expected high ESS on direct query {}: {}",
                q.name,
                r_dir.ess
            );
            let rel_agree = (r_dir.estimate - smc_mean).abs() / r_dir.estimate.max(1e-9);
            assert!(
                rel_agree < 0.15,
                "Direct vs FB-DMH SMC diverged on {}: direct={:.5} smc_mean={:.5} rel={:.3}",
                q.name,
                r_dir.estimate,
                smc_mean,
                rel_agree
            );
            let rel_err_dir = (r_dir.estimate - exact[qi]).abs() / exact[qi];
            assert!(
                rel_err_dir < 0.15,
                "Direct accuracy failed on {}: est={:.5} exact={:.5}",
                q.name,
                r_dir.estimate,
                exact[qi]
            );
        }
    }

    // Zero cap-clipping check on conditional synthetic samples
    let mut true_cond_vals = Vec::new();
    let max_val = loaded.schema.attributes[loaded.schema.cont_attr_indices[0]].max_val;
    for r in 0..table.num_rows {
        if table.get_bit(r, a3_c3) && table.get_bit(r, skew_ge200) {
            true_cond_vals.push(table.targets[0][r] as f64);
        }
    }
    let true_cond_mean = true_cond_vals.iter().sum::<f64>() / true_cond_vals.len() as f64;
    let true_cap_frac = true_cond_vals.iter().filter(|&&v| v >= 0.999).count() as f64
        / true_cond_vals.len() as f64;

    let mut rng = ChaCha8Rng::seed_from_u64(314159);
    for (label, engine) in [("direct", &t5a_direct), ("fb-dmh-smc", &t5a_forced_smc)] {
        let samples = engine.sample_conditional(&[(a3_c3, false), (skew_ge200, false)], 160, &mut rng);
        assert_eq!(samples.len(), 160);
        for p in &samples {
            assert!(p.verify_encoding_invariants(&loaded.schema));
            let w = p.to_bit_words(&loaded.schema);
            assert_ne!((w[a3_c3 >> 6] >> (a3_c3 & 63)) & 1, 0);
            assert_ne!((w[skew_ge200 >> 6] >> (skew_ge200 & 63)) & 1, 0);
            assert!(p.cont_values_native[0] >= 199.9);
        }
        let sam_mean =
            samples.iter().map(|p| p.cont_values_norm[0]).sum::<f64>() / samples.len() as f64;
        let sam_cap_frac = samples
            .iter()
            .filter(|p| p.cont_values_norm[0] >= 0.999)
            .count() as f64
            / samples.len() as f64;
        eprintln!(
            "Conditional samples ({label}): mean={:.4} (true={:.4}, native ${:.1} vs ${:.1}), cap_frac={:.3} (true={:.3})",
            sam_mean,
            true_cond_mean,
            sam_mean * max_val,
            true_cond_mean * max_val,
            sam_cap_frac,
            true_cap_frac
        );
        assert!(
            (sam_mean - true_cond_mean).abs() / true_cond_mean < 0.20,
            "{label} conditional mean drifted: {sam_mean:.4} vs {true_cond_mean:.4}"
        );
        assert!(
            (sam_cap_frac - true_cap_frac).abs() < 0.15,
            "{label} cap-clipping drift detected: {sam_cap_frac:.3} vs true {true_cap_frac:.3}"
        );
    }
}

#[test]
fn test_group_by_sum_conservation_and_global_1way_calibration() {
    let Some((table, loaded)) = load_synth_fixture() else {
        eprintln!("Skipping because out/dae_synth_fixture is missing");
        return;
    };
    let col_idx = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a3_c3 = col_idx("A3_c3");
    let skew_ge200 = col_idx("SKEW_ge_200");

    let t5a_cal = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 4096,
            smc_particles: 64,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 16,
            pf_ode_steps: 8,
            seed: 555,
        },
    );
    let t5a_uncal = t5a_cal.clone_with_anchor(false);
    let t5a_rare = t5a_cal.clone().with_ess_rejuv_threshold(1e9);

    // 1. Verify calibration parameter safety bounds
    for &d in &t5a_cal.global_col_logit_cal {
        assert!(d.is_finite() && (-2.5..=2.5).contains(&d), "logit cal out of bounds: {d}");
    }
    for &b in &t5a_cal.cat_class_logit_cal {
        assert!(b.is_finite() && (-2.5..=2.5).contains(&b), "cat cal out of bounds: {b}");
    }
    for &s in &t5a_cal.global_target_cal {
        assert!(s.is_finite() && (0.5..=2.0).contains(&s), "target cal out of bounds: {s}");
    }

    // 2. Verify global 1-way marginal calibration accuracy < 1e-3 across EVERY active column (0.002 < p < 0.998)
    let mut max_cal_err = 0.0f64;
    let mut max_uncal_err = 0.0f64;
    let mut checked = 0usize;
    for col in 0..table.num_cols {
        let truth = loaded.global_col_means[col] as f64;
        if !(0.002..0.998).contains(&truth) {
            continue;
        }
        let est_cal = t5a_cal.evaluate_prior_bank_direct(&[(col, false)], None).estimate;
        let est_neg = t5a_cal.evaluate_prior_bank_direct(&[(col, true)], None).estimate;
        let est_uncal = t5a_uncal.evaluate_prior_bank_direct(&[(col, false)], None).estimate;
        let err_cal = (est_cal - truth).abs();
        let err_uncal = (est_uncal - truth).abs();
        max_cal_err = max_cal_err.max(err_cal);
        max_uncal_err = max_uncal_err.max(err_uncal);
        checked += 1;
        assert!(
            err_cal < 1e-3,
            "1-way calibration error >= 1e-3 on col {col} ({}): est={est_cal:.6} truth={truth:.6}",
            table.columns[col].name
        );
        assert!(
            (est_cal + est_neg - 1.0).abs() < 1e-12,
            "Complement symmetry violated on col {col}: pos={est_cal} neg={est_neg}"
        );
    }
    assert!(checked > 0);
    eprintln!(
        "Global 1-way calibration across {checked} active cols: max_cal_err={max_cal_err:.2e} (uncal max={max_uncal_err:.4})"
    );

    // 3. Verify unconditional continuous target mean calibration
    for t in 0..loaded.global_target_means.len() {
        let truth = loaded.global_target_means[t] as f64;
        let est = t5a_cal.evaluate_query_smc(&[], Some(t), 1).estimate;
        assert!(
            (est - truth).abs() < 1e-6,
            "Target {t} conservation failed: est={est} truth={truth}"
        );
    }

    // 4. Verify exact GROUP BY sum conservation (< 1e-12) across direct, uncalibrated, rare SMC, and self-filtered cases
    let a3_pos = loaded.schema.find_cat_attr_pos("A3").unwrap();
    for (lbl, engine) in [
        ("direct-cal", &t5a_cal),
        ("direct-uncal", &t5a_uncal),
        ("rare-smc-cal", &t5a_rare),
    ] {
        for (preds, target) in [
            (vec![], None),
            (vec![(skew_ge200, false)], None),
            (vec![(skew_ge200, false)], Some(0)),
            (vec![(a3_c3, false), (skew_ge200, false)], Some(0)),
        ] {
            let (tot, grp) = engine.evaluate_group_by_smc(&preds, target, a3_pos, 404);
            let sum_g: f64 = grp.iter().sum();
            let gap = (tot - sum_g).abs();
            assert!(
                gap < 1e-12,
                "GROUP BY sum conservation failed ({lbl}, preds={preds:?}, target={target:?}): tot={tot} sum_g={sum_g} gap={gap:.2e}"
            );
            // If A3_c3 was filtered in WHERE, all other classes must be identically 0.0
            if preds.iter().any(|&(c, _)| c == a3_c3) {
                let c3_state = loaded.schema.attributes[loaded.schema.cat_attr_indices[a3_pos]]
                    .col_ids
                    .iter()
                    .position(|&cid| cid == a3_c3)
                    .unwrap();
                for (s, &v) in grp.iter().enumerate() {
                    if s != c3_state {
                        assert_eq!(v, 0.0, "Filtered GROUP BY leaked mass into state {s}: {v}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_fast_null_encoder_f32_exact_parity_with_f64() {
    use rand::Rng;
    let fixture_paths = [
        "/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture/model.cpkdae",
        "/Users/sean/code/rvcs/cellpack/out/arm2_synth_fixture/model.cpkdae",
    ];
    let mut tested = 0usize;
    for path_str in fixture_paths {
        let p = Path::new(path_str);
        if !p.exists() {
            continue;
        }
        let loaded = LoadedDaeModel::load(p).unwrap();
        let null_cache = loaded.encoder.precompute_null_tokens();
        let fast = loaded.encoder.build_fast_null_f32(&null_cache);
        let sched = cellpack::dae_model::NullFilmScheduleF32::new(
            &loaded.encoder,
            &null_cache,
            1.0,
            loaded.config.pf_ode_steps,
        );
        let dz = loaded.config.latent_dim;
        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let z0s: Vec<Vec<f64>> = (0..9)
            .map(|_| (0..dz).map(|_| rng.gen_range(-2.0f64..2.0f64)).collect())
            .collect();

        let batch_out = fast.heun_pf_ode_batch4(&z0s, &sched);
        let mut max_err_single = 0.0f64;
        let mut max_err_batch = 0.0f64;
        for (i, z0) in z0s.iter().enumerate() {
            let (ref_z, _) = loaded.encoder.heun_pf_ode(
                z0,
                &null_cache,
                true,
                loaded.config.pf_ode_steps,
                false,
            );
            let single_z = fast.heun_pf_ode_single(z0, &sched);
            for k in 0..dz {
                max_err_single = max_err_single.max((ref_z[k] - single_z[k]).abs());
                max_err_batch = max_err_batch.max((ref_z[k] - batch_out[i][k]).abs());
            }
        }
        eprintln!(
            "FastNullEncoderF32 parity ({path_str}, trunk={}): single_max_err={max_err_single:.2e}, batch4_max_err={max_err_batch:.2e}",
            loaded.trunk_kind()
        );
        assert!(
            max_err_single < 1e-4,
            "FastNullEncoderF32 single drift too high: {max_err_single:.2e}"
        );
        assert!(
            max_err_batch < 1e-4,
            "FastNullEncoderF32 batch4 drift too high: {max_err_batch:.2e}"
        );
        tested += 1;
    }
    assert!(tested > 0, "no synthetic fixture models found for FastNullEncoderF32 parity test");
}
