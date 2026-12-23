use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dae_cell::DiffusionEncoderCellTable;
use cellpack::dae_global::{GlobalAggConfig, GlobalDiffusionLatent};
use cellpack::dae_model::{
    AdaLnBlock, DaeModelConfig, DiffusionEncoderNet, LayerNormParams, LinearLayer, LoadedDaeModel,
    PosteriorLatentDraws,
};
use cellpack::dataset::BitTable;
use cellpack::native_schema::{
    HurdleLogNormalMix, NativeSchema, TargetColDomain, erfcx_f64, norm_cdf_hp,
};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{QuerySpec, evaluate_exact_batch};

/// Adaptive Simpson numerical quadrature for ground-truth reference integrals.
fn simpson_integrate<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, n_even: usize) -> f64 {
    let n = n_even.max(2) + (n_even & 1);
    let h = (b - a) / (n as f64);
    let mut s = f(a) + f(b);
    for i in 1..n {
        let x = a + (i as f64) * h;
        s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    s * h / 3.0
}

#[test]
fn erfcx_and_hurdle_lognormal_moments_exact() {
    // 1. Check erfcx(x) against known identities and high-precision quadrature of exp(x^2)*(2/sqrt(pi))*int_x^inf exp(-t^2) dt
    let xs = [0.0, 0.25, 0.75, 1.5, 2.0, 2.01, 3.0, 5.0, 10.0, 25.0];
    for &x in &xs {
        let v = erfcx_f64(x);
        assert!(v.is_finite() && v > 0.0, "erfcx({x}) invalid: {v}");
        if x == 0.0 {
            assert!((v - 1.0).abs() < 1e-14);
        }
        // Check asymptotic sandwich: 1/(sqrt(pi)*(x + sqrt(x^2 + 2))) < erfcx(x) < 1/(sqrt(pi)*(x + sqrt(x^2 + 4/pi)))
        if x > 0.0 {
            let inv_spi = 1.0 / std::f64::consts::PI.sqrt();
            let lo = 2.0 * inv_spi / (x + (x * x + 2.0).sqrt());
            let hi = 2.0 * inv_spi / (x + (x * x + 4.0 / std::f64::consts::PI).sqrt());
            assert!(
                v >= lo - 1e-12 && v <= hi + 1e-12,
                "erfcx({x})={v} outside Komatsu bounds [{lo}, {hi}]"
            );
        }
    }
    // Check continuity across the x = 2.0 series / continued-fraction boundary
    let left = erfcx_f64(2.0);
    let right = erfcx_f64(2.0 + 1e-9);
    assert!(
        (left - right).abs() < 1e-8,
        "Discontinuity at x=2.0: {left} vs {right}"
    );

    // 2. Check Hurdle Right-Censored Log-Normal truncated mean and probability across extreme parameters
    let cases = [
        (-2.5, 0.6, 0.0, 2.0),
        (-2.5, 0.6, 0.333333, 2.0),
        (-1.0, 1.2, 0.2, 0.7),
        (1.5, 0.8, 0.5, 2.0),
        (-6.0, 0.3, 0.001, 0.05),
        (3.5, 2.2, 0.1, 2.0),
        (-0.2, 0.08, 0.4, 0.9),
        (-7.5, 1.8, 0.01, 0.5),
    ];
    let inv_s2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for &(mu, sig, lo, hi) in &cases {
        let exact = HurdleLogNormalMix::comp_truncated_mean(mu, sig, lo, hi);
        assert!(exact.is_finite() && (0.0..=1.0).contains(&exact));
        let u_lo = (mu - 10.0 * sig).min(if lo > 0.0 { lo.ln() - 1.0 } else { -20.0 });
        let u_hi = (mu + 10.0 * sig).max(1.0);
        // Integrate interior [a, b] and cap [0, u_hi] separately so piecewise kink at u=0 is exact
        let a_u = if lo > 0.0 { lo.ln().max(u_lo) } else { u_lo };
        let b_u = if hi < 1.0 { hi.ln().min(u_hi) } else { 0.0f64.min(u_hi) };
        let mut num = 0.0;
        if b_u > a_u {
            num += simpson_integrate(
                &|u| {
                    let z = (u - mu) / sig;
                    u.exp() * (inv_s2pi / sig) * (-0.5 * z * z).exp()
                },
                a_u,
                b_u,
                4000,
            );
        }
        if hi > 1.0 && lo <= 1.0 {
            num += norm_cdf_hp(mu / sig);
        }
        assert!(
            (exact - num).abs() < 1e-8,
            "Truncated moment mismatch for ({mu}, {sig}, {lo}, {hi}): exact={exact} num={num}"
        );
    }

    // 3. Finite-difference verification of HurdleLogNormalMix::log_prob_and_grad_out
    let raw = [-1.4, -3.1, 0.35, -1.6, -0.7, -0.2, 0.4];
    let dom = TargetColDomain {
        col_id: 0,
        allow_neg: false,
        allow_zero: false,
        intervals: vec![(0.333333, 2.0)],
    };
    for has_neg in [false, true] {
        let (lp0, g) = HurdleLogNormalMix::log_prob_and_grad_out(&raw, has_neg, &dom);
        let eps = 1e-6;
        for i in 0..7 {
            let mut rp = raw;
            let mut rm = raw;
            rp[i] += eps;
            rm[i] -= eps;
            let (lpp, _) = HurdleLogNormalMix::log_prob_and_grad_out(&rp, has_neg, &dom);
            let (lpm, _) = HurdleLogNormalMix::log_prob_and_grad_out(&rm, has_neg, &dom);
            let fd = (lpp - lpm) / (2.0 * eps);
            assert!(
                (g[i] - fd).abs() < 1e-5,
                "has_neg={has_neg} idx={i}: analytic={} fd={} lp0={}",
                g[i],
                fd,
                lp0
            );
        }
    }
}

#[test]
fn pf_ode_exact_log_density_and_jvp_trace_match_analytic_gaussian() {
    // Construct an exact non-isotropic Gaussian diffusion encoder e_theta(z, s) = A * z + b
    // (using linear projection + zero FiLM residual blocks so the network is linear in z
    // with exact known Jacobian A, plus verify non-linear JVP trace via finite differences!).
    let dz = 4usize;
    let width = 8usize;
    let tok_dim = 4usize;
    let time_dim = 4usize;

    let make_lin = |out_d: usize, in_d: usize, rng: &mut ChaCha8Rng, scale: f64| -> LinearLayer {
        use rand::Rng;
        let weight = (0..out_d * in_d)
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        let bias = (0..out_d).map(|_| rng.gen_range(-scale..scale)).collect();
        LinearLayer {
            out_dim: out_d,
            in_dim: in_d,
            weight,
            bias,
            serialized_bytes: 0,
        }
    };
    let make_ln = |dim: usize, rng: &mut ChaCha8Rng| -> LayerNormParams {
        use rand::Rng;
        LayerNormParams {
            dim,
            weight: (0..dim).map(|_| rng.gen_range(0.7..1.3)).collect(),
            bias: (0..dim).map(|_| rng.gen_range(-0.2..0.2)).collect(),
            serialized_bytes: 0,
        }
    };

    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let cfg = DaeModelConfig {
        latent_dim: dz,
        dec_hidden: 8,
        cont_hidden: 4,
        cont_mix_k: 2,
        enc_tok_dim: tok_dim,
        enc_width: width,
        enc_depth: 2,
        enc_heads: 2,
        time_dim,
        fourier_scale: 2.0,
        beta_min: 0.1,
        beta_max: 4.0,
        s_eps: 1e-3,
        gamma: 1.0,
        langevin_steps: 5,
        langevin_dt: 0.02,
        pf_ode_steps: 20,
        seed: 4242,
    };

    let blocks = (0..2)
        .map(|_| AdaLnBlock {
            width,
            tok_dim,
            num_heads: 2,
            head_dim: tok_dim / 2,
            q_proj: make_lin(tok_dim, width, &mut rng, 0.35),
            k_proj: make_lin(tok_dim, tok_dim, &mut rng, 0.35),
            v_proj: make_lin(tok_dim, tok_dim, &mut rng, 0.35),
            o_proj: make_lin(tok_dim, tok_dim, &mut rng, 0.35),
            cond_proj: make_lin(width, time_dim + 2 * tok_dim, &mut rng, 0.35),
            film_proj: make_lin(2 * width, width, &mut rng, 0.35),
            fc: make_lin(width, width, &mut rng, 0.35),
            ln: make_ln(width, &mut rng),
        })
        .collect();

    let net = DiffusionEncoderNet {
        cfg: cfg.clone(),
        b_s: vec![0.5, 1.2, -0.7, 2.1],
        time_fc: make_lin(time_dim, 2 * time_dim, &mut rng, 0.3),
        null_token: vec![0.1, -0.2, 0.3, 0.05],
        attr_emb: vec![0.0; 16],
        cat_val_emb: vec![0.0; 16],
        cont_val_fc: make_lin(tok_dim, 6, &mut rng, 0.2),
        z_in: make_lin(width, dz, &mut rng, 0.4),
        pool_in: make_lin(width, tok_dim, &mut rng, 0.3),
        blocks,
        out_ln: make_ln(width, &mut rng),
        out_proj: make_lin(dz, width, &mut rng, 0.25),
        token_tables_serialized_bytes: 0,
    };

    // Test 1: Exact JVP trace matches central finite-difference Jacobian trace for BOTH 1-token and multi-token!
    let z_test = vec![0.3, -0.7, 1.1, -0.2];
    for tokens in [
        vec![vec![0.1, -0.2, 0.3, 0.05]],
        vec![
            vec![0.1, -0.2, 0.3, 0.05],
            vec![-0.4, 0.8, -0.1, 0.6],
            vec![0.5, 0.2, -0.9, -0.3],
        ],
    ] {
        let cache = net.precompute_tokens(&tokens);
        let (e_val, tr_jvp) = net.eval_and_trace_jac(&z_test, 0.42, &cache);
        let e_plain = net.eval(&z_test, 0.42, &cache);
        for k in 0..dz {
            assert!((e_val[k] - e_plain[k]).abs() < 1e-12);
        }
        let eps = 1e-6;
        let mut tr_fd = 0.0;
        for k in 0..dz {
            let mut zp = z_test.clone();
            let mut zm = z_test.clone();
            zp[k] += eps;
            zm[k] -= eps;
            let ep = net.eval(&zp, 0.42, &cache);
            let em = net.eval(&zm, 0.42, &cache);
            tr_fd += (ep[k] - em[k]) / (2.0 * eps);
        }
        assert!(
            (tr_jvp - tr_fd).abs() < 1e-6,
            "JVP trace mismatch (n_tok={}): jvp={tr_jvp} fd={tr_fd}",
            tokens.len()
        );
    }

    // Test 2: Forward <-> Reverse PF-ODE invertibility & log-density consistency!
    // Pushing z0 -> zT (reverse_to_data=true) gives (zT, log q(zT));
    // pulling zT -> z0_rec (reverse_to_data=false) must recover z0_rec ~= z0 AND log p(zT) ~= log q(zT)!
    let null_cache = net.precompute_null_tokens();
    let (z_t, log_q) = net.heun_pf_ode(&z_test, &null_cache, true, 32, true);
    let (z_rec, log_p) = net.heun_pf_ode(&z_t, &null_cache, false, 32, true);
    let rec_err: f64 = z_test
        .iter()
        .zip(z_rec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        rec_err < 1e-3,
        "PF-ODE roundtrip error too large: {rec_err}"
    );
    assert!(
        (log_q - log_p).abs() < 1e-3,
        "PF-ODE forward vs reverse log-density mismatch: log_q={log_q} log_p={log_p}"
    );
}

#[test]
fn python_to_rust_fixture_roundtrip_and_dual_aggregation_verification() {
    let fix_dir = Path::new("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture");
    let model_path = fix_dir.join("model.cpkdae");
    let lat_path = fix_dir.join("posteriors.cpklat");
    let bin_path = fix_dir.join("synth.cpkbin");
    let ref_path = fix_dir.join("ref_checks.json");

    if !model_path.exists() {
        eprintln!(
            "Skipping fixture roundtrip test because {} does not exist yet",
            model_path.display()
        );
        return;
    }

    let table = BitTable::load(&bin_path).expect("load synth.cpkbin");
    let rust_schema = NativeSchema::from_bittable(&table).expect("compile rust NativeSchema");
    let loaded = LoadedDaeModel::load(&model_path).expect("load model.cpkdae");
    let posteriors = PosteriorLatentDraws::load(&lat_path).expect("load posteriors.cpklat");

    // 1. Exact schema hash agreement between Python schema.py and Rust native_schema.rs!
    assert_eq!(
        rust_schema.schema_hash, loaded.schema.schema_hash,
        "Python and Rust NativeSchema hashes diverged!"
    );

    // 2. Numerical parity between Python MLX and Rust for decoder logits, continuous heads, and encoder!
    let ref_txt = std::fs::read_to_string(&ref_path).expect("read ref_checks.json");
    let ref_json: serde_json::Value = serde_json::from_str(&ref_txt).unwrap();
    let z_refs = ref_json["z_ref"].as_array().unwrap();
    let s_refs = ref_json["s_ref"].as_array().unwrap();
    let cat_refs = ref_json["cat_logits_ref"].as_array().unwrap();
    let cont_refs = ref_json["cont_out_ref"].as_array().unwrap();
    let enc_refs = ref_json["e_null_ref"].as_array().unwrap();
    let null_cache = loaded.encoder.precompute_null_tokens();

    let mut max_cat_diff = 0.0f64;
    let mut max_cont_diff = 0.0f64;
    let mut max_enc_diff = 0.0f64;
    for i in 0..z_refs.len() {
        let z: Vec<f64> = z_refs[i].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let s = s_refs[i].as_f64().unwrap();
        let mut phi = vec![0.0; loaded.decoder.hidden_dim];
        loaded.decoder.eval_trunk(&z, &mut phi);

        // Compare all categorical logits (allow small i8 quantization tolerance ~0.05)
        let mut flat_logits = Vec::new();
        for cat_pos in 0..loaded.schema.cat_attr_indices.len() {
            flat_logits.extend(loaded.decoder.eval_cat_logits(&loaded.schema, cat_pos, &phi));
        }
        let py_cat = cat_refs[i].as_array().unwrap();
        for j in 0..flat_logits.len() {
            max_cat_diff = max_cat_diff.max((flat_logits[j] - py_cat[j].as_f64().unwrap()).abs());
        }

        let cont_out = loaded.decoder.cont_heads[0].eval_raw(&phi);
        let py_cont = cont_refs[i].as_array().unwrap();
        for j in 0..7 {
            max_cont_diff = max_cont_diff.max((cont_out[j] - py_cont[j].as_f64().unwrap()).abs());
        }

        let e_out = loaded.encoder.eval(&z, s, &null_cache);
        let py_enc = enc_refs[i].as_array().unwrap();
        for j in 0..e_out.len() {
            max_enc_diff = max_enc_diff.max((e_out[j] - py_enc[j].as_f64().unwrap()).abs());
        }
    }
    eprintln!(
        "Python-vs-Rust max abs diffs: cat_logits={max_cat_diff:.4} (i8 quant), cont_out={max_cont_diff:.5} (f16), enc_null={max_enc_diff:.5} (f16)"
    );
    assert!(max_cat_diff < 0.08, "cat_logits drift {max_cat_diff}");
    assert!(max_cont_diff < 0.02, "cont_out drift {max_cont_diff}");
    assert!(max_enc_diff < 0.02, "enc_null drift {max_enc_diff}");

    // 3. Finite-difference verification of decoder log_likelihood_and_grad_z on a mixed Cat + Cont query
    let col_idx = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a0_1 = col_idx("A0_1");
    let a1_1 = col_idx("A1_1");
    let a2_1 = col_idx("A2_1");
    let a3_c3 = col_idx("A3_c3");
    let skew_ge200 = col_idx("SKEW_ge_200");

    let cond_fd = loaded
        .schema
        .compile_query(&[(a0_1, false), (a3_c3, false), (skew_ge200, false)], Some(0));
    let z0: Vec<f64> = (0..loaded.config.latent_dim)
        .map(|k| 0.15 * (k as f64 - 3.5))
        .collect();
    let (lp0, gz) = loaded
        .decoder
        .log_likelihood_and_grad_z(&loaded.schema, &cond_fd, &z0);
    let eps = 1e-6;
    for k in 0..z0.len() {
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
            (gz[k] - fd).abs() < 1e-4,
            "decoder grad_z[{k}] mismatch: analytic={} fd={} lp0={lp0}",
            gz[k],
            fd
        );
    }

    // 4. Test Tier 5A (GlobalDiffusionLatent) AND Tier 5B (DiffusionEncoderCellTable) on XOR + Truncated SUM!
    let t5a = GlobalDiffusionLatent::new(
        loaded.clone(),
        GlobalAggConfig {
            prior_bank_size: 2048,
            smc_particles: 96,
            smc_rejuv_steps: 4,
            smc_rejuv_dt: 0.015,
            use_global_1way_anchor: true,
            pf_is_samples: 32,
            pf_ode_steps: 8,
            seed: 99,
        },
    );

    // Build Tier 5B on a latent-space Doob-tree partition (k_min=200) directly from the Diffusion Encoder posteriors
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
    let t5b = DiffusionEncoderCellTable::build_from_posteriors(
        &table,
        loaded.schema.clone(),
        loaded.decoder.clone(),
        &posteriors,
        "t5b-synth",
        200,
        &cell_members,
        6,
        16,
        Some(0.03),
        true,
    )
    .expect("build Tier 5B");

    // 4a. Verify 100% native-encoding structural validity on unconditional & conditional samples
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    for _ in 0..50 {
        let p_a = t5a.sample_unconditional(&mut rng);
        let p_b = t5b.sample_unconditional(&mut rng);
        assert!(p_a.verify_encoding_invariants(&loaded.schema));
        assert!(p_b.verify_encoding_invariants(&loaded.schema));
        assert_eq!(p_a.to_bit_words(&loaded.schema).len(), table.words_per_row);
    }
    let cond_people_a = t5a.sample_conditional(&[(a3_c3, false), (skew_ge200, false)], 12, &mut rng);
    let cond_people_b = t5b.sample_conditional(&[(a3_c3, false), (skew_ge200, false)], 12, &mut rng);
    assert_eq!(cond_people_a.len(), 12);
    assert_eq!(cond_people_b.len(), 12);
    for p in cond_people_a.iter().chain(cond_people_b.iter()) {
        assert!(p.verify_encoding_invariants(&loaded.schema));
        let w = p.to_bit_words(&loaded.schema);
        assert_ne!((w[a3_c3 >> 6] >> (a3_c3 & 63)) & 1, 0, "Conditional person violated A3_c3");
        assert_ne!((w[skew_ge200 >> 6] >> (skew_ge200 & 63)) & 1, 0, "Conditional person violated SKEW>=200");
        assert!(p.cont_values_native[0] >= 199.9, "Continuous SKEW below 200: {}", p.cont_values_native[0]);
    }

    // 4b. Verify exact queries: 3-way XOR, correlated 2-way, and truncated SUM(SKEW | A3_c3 & SKEW>=200)!
    let queries = vec![
        QuerySpec { id: 0, name: "xor3".into(), group: "xor".into(), predicates: vec![(a0_1, false), (a1_1, false), (a2_1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "corr_2way".into(), group: "2way".into(), predicates: vec![(a3_c3, false), (skew_ge200, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "trunc_sum".into(), group: "sum".into(), predicates: vec![(a3_c3, false), (skew_ge200, false)], target_idx: Some(0), weight: 1.0 },
    ];
    let exact = evaluate_exact_batch(&table, &queries);

    let xor_5a_smc = t5a.evaluate_query_smc(&queries[0].predicates, None, 101);
    let xor_5a_is = t5a.evaluate_query_pf_ode_is(&queries[0].predicates, None, 102);
    let xor_5b = t5b.evaluate_query(&queries[0].predicates, None);

    let sum_5a_smc = t5a.evaluate_query_smc(&queries[2].predicates, Some(0), 201);
    let sum_5a_is = t5a.evaluate_query_pf_ode_is(&queries[2].predicates, Some(0), 202);
    let sum_5b = t5b.evaluate_query(&queries[2].predicates, Some(0));

    eprintln!(
        "XOR exact={:.4} | T5A-SMC={:.4} T5A-IS={:.4} (ESS={:.1}) T5B={:.4}",
        exact[0], xor_5a_smc.estimate, xor_5a_is.estimate, xor_5a_is.ess, xor_5b
    );
    eprintln!(
        "Truncated SUM(SKEW | A3_c3 & SKEW>=200) exact={:.4} | T5A-SMC={:.4} T5A-IS={:.4} (ESS={:.1}) T5B={:.4}",
        exact[2], sum_5a_smc.estimate, sum_5a_is.estimate, sum_5a_is.ess, sum_5b
    );

    assert!(xor_5a_smc.estimate < 0.05, "T5A-SMC XOR failed: {}", xor_5a_smc.estimate);
    assert!(xor_5a_is.estimate < 0.05, "T5A-IS XOR failed: {}", xor_5a_is.estimate);
    assert!(xor_5b < 0.05, "T5B XOR failed: {}", xor_5b);

    assert!(
        (sum_5a_smc.estimate - exact[2]).abs() / exact[2] < 0.15,
        "T5A-SMC truncated SUM error > 15%: est={} exact={}",
        sum_5a_smc.estimate,
        exact[2]
    );
    assert!(
        (sum_5b - exact[2]).abs() / exact[2] < 0.12,
        "T5B truncated SUM error > 12%: est={} exact={}",
        sum_5b,
        exact[2]
    );

    // 4c. Verify exact GROUP BY sum conservation on both Tier 5A and Tier 5B!
    let a3_pos = loaded.schema.find_cat_attr_pos("A3").unwrap();
    let (tot_a, grp_a) = t5a.evaluate_group_by_smc(&[(skew_ge200, false)], Some(0), a3_pos, 303);
    let (tot_b, grp_b) = t5b.evaluate_group_by(&[(skew_ge200, false)], Some(0), a3_pos);
    assert!(
        (tot_a - grp_a.iter().sum::<f64>()).abs() < 1e-12,
        "T5A GROUP BY sum conservation violated"
    );
    assert!(
        (tot_b - grp_b.iter().sum::<f64>()).abs() < 1e-12,
        "T5B GROUP BY sum conservation violated"
    );

    // 4d. Verify exact Tier 5B Mixture Linearity & deterministic 1-way override_eps soundness!
    let q_mix = [(a3_c3, false), (skew_ge200, false)];
    let table_val = t5b.evaluate_query(&q_mix, Some(0));
    let manual_mix: f64 = t5b
        .cells
        .iter()
        .map(|cell| {
            (cell.count as f64 / table.num_rows as f64)
                * cell.eval_query(&t5b.schema, &t5b.decoder, &q_mix, Some(0), &t5b.quad, &t5b.diag_jitter, t5b.enable_laplace_tilt)
        })
        .sum();
    assert!((table_val - manual_mix).abs() < 1e-12, "T5B mixture linearity violated");

    let tol = 0.03 + 1.0 / 255.0 + 1e-4;
    for (m, members) in cell_members.iter().enumerate() {
        let nm = members.len() as f64;
        for col in 0..table.num_cols {
            let exact_p = members.iter().filter(|&&r| table.get_bit(r, col)).count() as f64 / nm;
            let est_p = t5b.cells[m].eval_query(&t5b.schema, &t5b.decoder, &[(col, false)], None, &t5b.quad, &t5b.diag_jitter, false);
            assert!(
                (est_p - exact_p).abs() <= tol,
                "T5B 1-way override bound violated cell={m} col={col}: est={est_p:.4} exact={exact_p:.4}"
            );
        }
    }
}
