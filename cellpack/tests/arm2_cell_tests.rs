use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dae_cell::DiffusionEncoderCellTable;
use cellpack::dae_model::{LoadedDaeModel, PosteriorLatentDraws, axpy_f32, dot4_f32, dot_f32, fma_vec_f32};
use cellpack::dataset::BitTable;
use cellpack::gp_cell::GaussianQuadrature;
use cellpack::native_schema::NativeSchema;
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{QuerySpec, evaluate_exact_batch};

#[test]
fn neon_f32_math_primitives_match_scalar_reference() {
    let n = 71usize;
    let w: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.27).cos()).collect();
    let x1: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19 - 0.3).sin()).collect();
    let x2: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.41 + 0.5).cos()).collect();
    let x3: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07 - 1.1).sin()).collect();

    let ref_dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum()
    };
    let d0 = dot_f32(&w, &x0) as f64;
    assert!((d0 - ref_dot(&w, &x0)).abs() < 1e-5);

    let d4 = dot4_f32(&w, &x0, &x1, &x2, &x3);
    assert!((d4[0] as f64 - ref_dot(&w, &x0)).abs() < 1e-5);
    assert!((d4[1] as f64 - ref_dot(&w, &x1)).abs() < 1e-5);
    assert!((d4[2] as f64 - ref_dot(&w, &x2)).abs() < 1e-5);
    assert!((d4[3] as f64 - ref_dot(&w, &x3)).abs() < 1e-5);

    let mut y = x0.clone();
    axpy_f32(-1.75, &x1, &mut y);
    for i in 0..n {
        assert!((y[i] - (x0[i] - 1.75 * x1[i])).abs() < 1e-5);
    }

    let mut y2 = x2.clone();
    fma_vec_f32(&w, &x3, &mut y2);
    for i in 0..n {
        assert!((y2[i] - (x2[i] + w[i] * x3[i])).abs() < 1e-5);
    }
}

#[test]
fn cov_rank_12_quadrature_is_exact_mean_zero_and_identity_cov() {
    let r = 12usize;
    let quad = GaussianQuadrature::build(r, 16);
    assert_eq!(quad.rank, r);
    assert_eq!(quad.num_points, 32);

    let inv_s = 1.0 / (quad.num_points as f64);
    for k in 0..r {
        let mean: f64 = (0..quad.num_points)
            .map(|s| quad.points[s * r + k])
            .sum::<f64>()
            * inv_s;
        assert!(mean.abs() < 1e-12, "quad mean[{k}] = {mean}");
    }
    for a in 0..r {
        for b in 0..r {
            let cov: f64 = (0..quad.num_points)
                .map(|s| quad.points[s * r + a] * quad.points[s * r + b])
                .sum::<f64>()
                * inv_s;
            let target = if a == b { 1.0 } else { 0.0 };
            assert!(
                (cov - target).abs() < 1e-10,
                "quad cov[{a},{b}] = {cov} != {target}"
            );
        }
    }
}

#[test]
fn fast_skip_1layer_parity_grad_overrides_and_rank12() {
    let fix_dir = Path::new("/Users/sean/code/rvcs/cellpack/out/arm2_synth_fixture");
    let model_path = fix_dir.join("model.cpkdae");
    let lat_path = fix_dir.join("posteriors.cpklat");
    let bin_path = fix_dir.join("synth.cpkbin");
    let ref_path = fix_dir.join("ref_checks.json");

    if !model_path.exists() {
        panic!(
            "Arm 2 synthetic fixture missing at {} — generate it before running tests",
            model_path.display()
        );
    }

    let table = BitTable::load(&bin_path).expect("load synth.cpkbin");
    let rust_schema = NativeSchema::from_bittable(&table).expect("compile rust NativeSchema");
    let loaded = LoadedDaeModel::load(&model_path).expect("load arm2 model.cpkdae");
    let posteriors = PosteriorLatentDraws::load(&lat_path).expect("load arm2 posteriors.cpklat");

    assert_eq!(loaded.trunk_kind(), "fast_skip_1layer");
    assert_eq!(loaded.decoder.trunk_kind(), "fast_skip_1layer");
    assert_eq!(
        loaded.decoder.hidden_dim,
        loaded.config.latent_dim + loaded.config.dec_hidden
    );
    assert_eq!(rust_schema.schema_hash, loaded.schema.schema_hash);

    // 1. Python-vs-Rust numerical parity (f64 AND SIMD f32 batched paths!)
    let ref_txt = std::fs::read_to_string(&ref_path).expect("read ref_checks.json");
    let ref_json: serde_json::Value = serde_json::from_str(&ref_txt).unwrap();
    let z_refs = ref_json["z_ref"].as_array().unwrap();
    let s_refs = ref_json["s_ref"].as_array().unwrap();
    let cat_refs = ref_json["cat_logits_ref"].as_array().unwrap();
    let cont_refs = ref_json["cont_out_ref"].as_array().unwrap();
    let enc_refs = ref_json["e_null_ref"].as_array().unwrap();
    let null_cache = loaded.encoder.precompute_null_tokens();

    let n_ref = z_refs.len();
    let d = loaded.config.latent_dim;
    let h_dim = loaded.decoder.hidden_dim;
    let mut z_batch_f32 = vec![0.0f32; n_ref * d];
    let mut phis_f32 = vec![0.0f32; n_ref * h_dim];
    for i in 0..n_ref {
        for j in 0..d {
            z_batch_f32[i * d + j] = z_refs[i].as_array().unwrap()[j].as_f64().unwrap() as f32;
        }
    }
    loaded
        .decoder
        .eval_trunk_f32_batch(&z_batch_f32, &mut phis_f32, n_ref);

    let mut max_cat_diff = 0.0f64;
    let mut max_cont_diff = 0.0f64;
    let mut max_enc_diff = 0.0f64;
    let mut max_f32_vs_f64_phi = 0.0f64;
    let mut max_f32_vs_f64_prob = 0.0f64;

    for i in 0..n_ref {
        let z: Vec<f64> = z_refs[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let s = s_refs[i].as_f64().unwrap();
        let mut phi64 = vec![0.0; h_dim];
        loaded.decoder.eval_trunk(&z, &mut phi64);
        let phi32 = &phis_f32[i * h_dim..(i + 1) * h_dim];
        for j in 0..h_dim {
            max_f32_vs_f64_phi = max_f32_vs_f64_phi.max((phi64[j] - phi32[j] as f64).abs());
        }

        let mut flat_logits = Vec::new();
        let mut p64 = Vec::new();
        let mut p32 = [0.0f64; 128];
        for cat_pos in 0..loaded.schema.cat_attr_indices.len() {
            flat_logits.extend(loaded.decoder.eval_cat_logits(&loaded.schema, cat_pos, &phi64));
            loaded.decoder.eval_cat_probs(&loaded.schema, cat_pos, &phi64, &mut p64);
            let k = loaded
                .decoder
                .eval_cat_probs_f32(&loaded.schema, cat_pos, phi32, &mut p32);
            assert_eq!(k, p64.len());
            for c in 0..k {
                max_f32_vs_f64_prob = max_f32_vs_f64_prob.max((p64[c] - p32[c]).abs());
            }
        }
        let py_cat = cat_refs[i].as_array().unwrap();
        for j in 0..flat_logits.len() {
            max_cat_diff = max_cat_diff.max((flat_logits[j] - py_cat[j].as_f64().unwrap()).abs());
        }

        let cont_out = loaded.decoder.cont_heads[0].eval_raw(&phi64);
        let cont_out_f32 = loaded.decoder.cont_heads[0].eval_raw_f32(phi32);
        let py_cont = cont_refs[i].as_array().unwrap();
        for j in 0..7 {
            max_cont_diff = max_cont_diff.max((cont_out[j] - py_cont[j].as_f64().unwrap()).abs());
            assert!(
                (cont_out[j] - cont_out_f32[j]).abs() < 1e-4,
                "cont f32 vs f64 mismatch at j={j}: {} vs {}",
                cont_out[j],
                cont_out_f32[j]
            );
        }

        let e_out = loaded.encoder.eval(&z, s, &null_cache);
        let py_enc = enc_refs[i].as_array().unwrap();
        for j in 0..e_out.len() {
            max_enc_diff = max_enc_diff.max((e_out[j] - py_enc[j].as_f64().unwrap()).abs());
        }
    }
    eprintln!(
        "[arm2] FastSkip1Layer parity: cat_logits={max_cat_diff:.4}, cont_out={max_cont_diff:.5}, enc_null={max_enc_diff:.5}, f32_vs_f64_phi={max_f32_vs_f64_phi:.2e}, prob={max_f32_vs_f64_prob:.2e}"
    );
    assert!(max_cat_diff < 0.08, "cat_logits drift {max_cat_diff}");
    assert!(max_cont_diff < 0.02, "cont_out drift {max_cont_diff}");
    assert!(max_enc_diff < 0.02, "enc_null drift {max_enc_diff}");
    assert!(max_f32_vs_f64_phi < 1e-5, "f32 vs f64 trunk drift {max_f32_vs_f64_phi}");
    assert!(max_f32_vs_f64_prob < 1e-5, "f32 vs f64 cat_prob drift {max_f32_vs_f64_prob}");

    // Also verify batched eval_cat_event_probs_f32_batch matches per-point eval_cat_probs
    let mut batch_ev = vec![0.0f64; n_ref];
    loaded.decoder.eval_cat_event_probs_f32_batch(
        &loaded.schema,
        3, // A3 (4-class)
        &[1, 3],
        &phis_f32,
        n_ref,
        &mut batch_ev,
    );
    for i in 0..n_ref {
        let mut p32 = [0.0f64; 128];
        loaded.decoder.eval_cat_probs_f32(
            &loaded.schema,
            3,
            &phis_f32[i * h_dim..(i + 1) * h_dim],
            &mut p32,
        );
        assert!(
            (batch_ev[i] - (p32[1] + p32[3])).abs() < 1e-6,
            "batch_ev[{i}]={} vs {}",
            batch_ev[i],
            p32[1] + p32[3]
        );
    }

    // 2. Exact finite-difference check on FastSkip1Layer log_likelihood_and_grad_z (mixed Cat + Cont!)
    let col_idx = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a0_1 = col_idx("A0_1");
    let a1_1 = col_idx("A1_1");
    let a2_1 = col_idx("A2_1");
    let a3_c3 = col_idx("A3_c3");
    let skew_ge200 = col_idx("SKEW_ge_200");

    let cond_fd = loaded
        .schema
        .compile_query(&[(a0_1, false), (a3_c3, false), (skew_ge200, false)], Some(0));
    let z0: Vec<f64> = (0..d).map(|k| 0.12 * (k as f64 - 0.5 * d as f64)).collect();
    let (lp0, gz) = loaded
        .decoder
        .log_likelihood_and_grad_z(&loaded.schema, &cond_fd, &z0);
    let eps = 1e-6;
    for k in 0..d {
        let mut zp = z0.clone();
        let mut zm = z0.clone();
        zp[k] += eps;
        zm[k] -= eps;
        let (lpp, _) = loaded
            .decoder
            .log_likelihood_and_grad_z(&loaded.schema, &cond_fd, &zp);
        let (lpm, _) = loaded
            .decoder
            .log_likelihood_and_grad_z(&loaded.schema, &cond_fd, &zm);
        let fd = (lpp - lpm) / (2.0 * eps);
        assert!(
            (gz[k] - fd).abs() < 1e-5,
            "FastSkip1Layer grad_z[{k}] mismatch: analytic={} fd={} lp0={lp0}",
            gz[k],
            fd
        );
    }

    // 3. Build Tier 5B with cov_rank=6 vs cov_rank=12 & relative-aware overrides (eps_abs=0.04, eps_rel=0.25)
    let dae_sketch = posteriors.row_mean_sketch();
    let part = partition_doob_tree(
        &dae_sketch,
        DoobTreeConfig {
            k_min: 200,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let cell_members = part.cells;

    let t5b_r6 = DiffusionEncoderCellTable::build_from_posteriors_v2(
        &table,
        loaded.schema.clone(),
        loaded.decoder.clone(),
        &posteriors,
        "arm2-r6",
        200,
        &cell_members,
        6,
        12,
        Some(0.04),
        Some(0.25),
        true,
    )
    .expect("build r=6");

    let t5b_r12 = DiffusionEncoderCellTable::build_from_posteriors_v2(
        &table,
        loaded.schema.clone(),
        loaded.decoder.clone(),
        &posteriors,
        "arm2-r12",
        200,
        &cell_members,
        12,
        16,
        Some(0.04),
        Some(0.25),
        true,
    )
    .expect("build r=12");

    eprintln!(
        "[arm2] Latent variance captured: r=6 -> {:.1}%, r=12 -> {:.1}% (ov_frac={:.2}%)",
        t5b_r6.mean_latent_var_captured * 100.0,
        t5b_r12.mean_latent_var_captured * 100.0,
        t5b_r12.override_fraction * 100.0
    );
    assert!(
        t5b_r12.mean_latent_var_captured > t5b_r6.mean_latent_var_captured,
        "r=12 must capture strictly more latent variance than r=6"
    );
    assert!(
        t5b_r12.mean_latent_var_captured > 0.70,
        "r=12 captured unexpectedly low variance on D_Z=16: {}",
        t5b_r12.mean_latent_var_captured
    );

    // 4. Verify deterministic relative-aware 1-way override soundness across EVERY cell and column!
    let eps_abs = 0.04;
    let eps_rel = 0.25;
    let quant_slack = 0.5 / 255.0 + 1e-4;
    for (m, members) in cell_members.iter().enumerate() {
        let nm = members.len() as f64;
        for col in 0..table.num_cols {
            let exact_p = members.iter().filter(|&&r| table.get_bit(r, col)).count() as f64 / nm;
            let est_p = t5b_r12.cells[m].eval_query(
                &t5b_r12.schema,
                &t5b_r12.decoder,
                &[(col, false)],
                None,
                &t5b_r12.quad,
                &t5b_r12.diag_jitter,
                false,
            );
            let err = (est_p - exact_p).abs();
            // Absolute bound always holds
            assert!(
                err <= eps_abs + quant_slack,
                "abs override bound violated cell={m} col={col}: est={est_p:.4} exact={exact_p:.4}"
            );
            // Relative bound holds whenever exact_p >= 0.015
            if exact_p >= 0.015 {
                let rel_bound = (eps_rel * exact_p).max(quant_slack) + quant_slack;
                assert!(
                    err <= rel_bound,
                    "rel override bound violated cell={m} col={col}: est={est_p:.4} exact={exact_p:.4} err={err:.4} > {rel_bound:.4}"
                );
            }
        }
    }

    // 5. Verify XOR, truncated SUM, Mixture Linearity, GROUP BY exact conservation, and 100% encoding validity!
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
            name: "trunc_sum".into(),
            group: "sum".into(),
            predicates: vec![(a3_c3, false), (skew_ge200, false)],
            target_idx: Some(0),
            weight: 1.0,
        },
    ];
    let exact = evaluate_exact_batch(&table, &queries);
    let xor_est = t5b_r12.evaluate_query(&queries[0].predicates, None);
    let sum_est = t5b_r12.evaluate_query(&queries[1].predicates, Some(0));
    eprintln!(
        "[arm2] Synth XOR exact={:.4} est={:.4} | Truncated SUM exact={:.4} est={:.4}",
        exact[0], xor_est, exact[1], sum_est
    );
    assert!(xor_est < 0.05, "FastSkip1Layer XOR failed: {xor_est}");
    assert!(
        (sum_est - exact[1]).abs() / exact[1] < 0.12,
        "FastSkip1Layer truncated SUM error > 12%: est={sum_est} exact={}",
        exact[1]
    );

    // Exact mixture linearity (precompiled evaluate_query == manual per-cell eval_query)
    let manual_sum: f64 = t5b_r12
        .cells
        .iter()
        .map(|cell| {
            (cell.count as f64 / table.num_rows as f64)
                * cell.eval_query(
                    &t5b_r12.schema,
                    &t5b_r12.decoder,
                    &queries[1].predicates,
                    Some(0),
                    &t5b_r12.quad,
                    &t5b_r12.diag_jitter,
                    t5b_r12.enable_laplace_tilt,
                )
        })
        .sum();
    assert!(
        (sum_est - manual_sum).abs() < 1e-12,
        "Precompiled evaluate_query ({sum_est}) diverged from manual cell loop ({manual_sum})"
    );

    let a3_pos = loaded.schema.find_cat_attr_pos("A3").unwrap();
    let (tot_b, grp_b) = t5b_r12.evaluate_group_by(&[(skew_ge200, false)], Some(0), a3_pos);
    assert!(
        (tot_b - grp_b.iter().sum::<f64>()).abs() < 1e-12,
        "GROUP BY sum conservation violated"
    );

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    for _ in 0..32 {
        let p = t5b_r12.sample_unconditional(&mut rng);
        assert!(p.verify_encoding_invariants(&loaded.schema));
    }
}
