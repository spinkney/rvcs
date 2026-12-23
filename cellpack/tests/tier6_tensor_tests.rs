use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::BitTable;
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::tensor_t6::{StanTensorTable, add_slice_f32, mul_one_minus_f32, mul_slice_f32};

#[test]
fn neon_tensor_t6_slice_primitives_match_scalar_reference() {
    let n = 131usize; // non-multiple of 16 to exercise tail paths
    let a: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) / (n as f32 + 2.0)).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % n) as f32 / (n as f32)).collect();

    let mut d_mul = a.clone();
    mul_slice_f32(&mut d_mul, &b);
    let mut d_add = a.clone();
    add_slice_f32(&mut d_add, &b);
    let mut d_om = a.clone();
    mul_one_minus_f32(&mut d_om, &b);

    for i in 0..n {
        assert!((d_mul[i] - a[i] * b[i]).abs() < 1e-6);
        assert!((d_add[i] - (a[i] + b[i])).abs() < 1e-6);
        assert!((d_om[i] - a[i] * (1.0 - b[i]).max(0.0)).abs() < 1e-6);
    }
}

#[test]
fn tier6_direct_and_flow_python_parity_xor_trunc_sum_groupby_and_kmin_floor() {
    let dir = Path::new("/Users/sean/code/rvcs/cellpack/out/tier6_synth_fixture");
    let direct_path = dir.join("direct.cpkt6");
    let flow_path = dir.join("flow.cpkt6");
    let ref_path = dir.join("ref_checks.json");
    let cpkbin_path = Path::new("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture/synth.cpkbin");
    if !direct_path.exists() || !flow_path.exists() || !ref_path.exists() {
        eprintln!("Skipping tier6 fixture test because {} is missing", dir.display());
        return;
    }

    let table = BitTable::load(cpkbin_path).unwrap();
    let t6_dir = StanTensorTable::load(&direct_path, 0).unwrap();
    let t6_fl = StanTensorTable::load(&flow_path, 2048).unwrap();
    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();

    // 1. Check k_min=25 component mass floor on direct fixture!
    let n = table.num_rows as f64;
    let min_hhs = t6_dir
        .weights_f64
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        * n;
    assert!(
        min_hhs >= 24.99,
        "k_min=25 floor violated: min component mass = {min_hhs:.3}"
    );

    // 2. Python-vs-Rust parity on sqrt-u8 DirectStanTensor probabilities
    let ref_p0: Vec<f64> = ref_json["direct_p0"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut max_p_diff = 0.0f64;
    for (c, &rp) in ref_p0.iter().enumerate() {
        let rust_p = t6_dir.cat_probs_col[c * t6_dir.rank_r] as f64;
        max_p_diff = max_p_diff.max((rust_p - rp).abs());
    }
    eprintln!("Direct sqrt-u8 parity max_p_diff = {max_p_diff:.5}");
    assert!(
        max_p_diff < 0.015,
        "Direct sqrt-u8 dequantization drift too high: {max_p_diff:.5}"
    );

    // 3. Python-vs-Rust exact parity on NeuralFlowGenerator (4-step Heun ODE + decoder!)
    let flow = t6_fl.flow_generator.as_ref().unwrap();
    let z0_arr = ref_json["z0"].as_array().unwrap();
    let z_ref_arr = ref_json["z_out"].as_array().unwrap();
    let cat_ref_arr = ref_json["cat_logits"].as_array().unwrap();
    let cont_ref_arr = ref_json["cont_raw"].as_array().unwrap();
    let z0s: Vec<Vec<f32>> = z0_arr
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect();
    let z_rust_batch = flow.sample_z_batch(&z0s);
    let mut max_z_err = 0.0f64;
    let mut max_cat_err = 0.0f64;
    let mut max_cont_err = 0.0f64;
    for i in 0..z0s.len() {
        let z_single = flow.sample_z_single(&z0s[i]);
        let z_ref: Vec<f64> = z_ref_arr[i].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for k in 0..z_ref.len() {
            max_z_err = max_z_err.max((z_rust_batch[i][k] as f64 - z_ref[k]).abs());
            max_z_err = max_z_err.max((z_single[k] as f64 - z_ref[k]).abs());
        }
        let (cl, co) = flow.decode_z(&z_rust_batch[i]);
        let cl_ref: Vec<f64> = cat_ref_arr[i].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for c in 0..cl.len() {
            max_cat_err = max_cat_err.max((cl[c] as f64 - cl_ref[c]).abs());
        }
        if !co.is_empty() {
            let co_ref = cont_ref_arr[i][0].as_array().unwrap();
            for k in 0..7 {
                max_cont_err = max_cont_err.max((co[0][k] - co_ref[k].as_f64().unwrap()).abs());
            }
        }
    }
    eprintln!(
        "NeuralFlow Python-vs-Rust parity: z_err={max_z_err:.2e}, cat_logits_err={max_cat_err:.4}, cont_raw_err={max_cont_err:.4}"
    );
    assert!(max_z_err < 1e-2, "flow z mismatch: {max_z_err}");
    assert!(max_cat_err < 0.15, "flow cat_logits mismatch: {max_cat_err}");
    assert!(max_cont_err < 0.05, "flow cont_raw mismatch: {max_cont_err}");

    // 4. Verify XOR, 2-way, 3-way, truncated SUM, exact GROUP BY conservation & 100% valid conditional sampling!
    let col_id = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a0_1 = col_id("A0_1");
    let a1_1 = col_id("A1_1");
    let a2_1 = col_id("A2_1");
    let a3_c3 = col_id("A3_c3");
    let skew_ge200 = col_id("SKEW_ge_200");

    let qs = vec![
        QuerySpec { id: 0, name: "xor3".into(), group: "t".into(), predicates: vec![(a0_1, false), (a1_1, false), (a2_1, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "corr2".into(), group: "t".into(), predicates: vec![(a3_c3, false), (skew_ge200, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "trunc_sum".into(), group: "t".into(), predicates: vec![(a3_c3, false), (skew_ge200, false)], target_idx: Some(0), weight: 1.0 },
    ];
    let exact = evaluate_exact_batch(&table, &qs);
    let a3_pos = t6_dir.schema.find_cat_attr_pos("A3").unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(42);

    for (lbl, eng) in [("DirectT6", &t6_dir), ("FlowT6", &t6_fl)] {
        let xor_est = eng.evaluate_query(&qs[0].predicates, None);
        let c2_est = eng.evaluate_query(&qs[1].predicates, None);
        let sum_est = eng.evaluate_query(&qs[2].predicates, Some(0));
        eprintln!(
            "{lbl}: xor3={xor_est:.4} (true={:.4}) | corr2={c2_est:.4} (true={:.4}) | trunc_sum={sum_est:.4} (true={:.4})",
            exact[0], exact[1], exact[2]
        );
        // Must clearly beat independent 0.125 on pure 3-way XOR!
        assert!(xor_est < 0.05, "{lbl} failed pure 3-way XOR: {xor_est:.4}");
        assert!((c2_est - exact[1]).abs() < 0.03, "{lbl} corr2 error too large: {c2_est:.4} vs {:.4}", exact[1]);
        assert!((sum_est - exact[2]).abs() < 0.025, "{lbl} trunc_sum error too large: {sum_est:.4} vs {:.4}", exact[2]);

        // Exact GROUP BY conservation (< 1e-12)
        for target in [None, Some(0)] {
            let (tot, grp) = eng.evaluate_group_by(&[(skew_ge200, false)], target, a3_pos);
            let direct = eng.evaluate_query(&[(skew_ge200, false)], target);
            let sum_g: f64 = grp.iter().sum();
            assert!((tot - sum_g).abs() < 1e-12, "{lbl} GROUP BY internal sum gap: {}", (tot - sum_g).abs());
            assert!((tot - direct).abs() < 1e-5, "{lbl} GROUP BY vs direct mismatch: {tot} vs {direct}");
        }

        // 100% valid unconditional & conditional native-encoding samples
        for _ in 0..50 {
            let p = eng.sample_unconditional(&mut rng);
            assert!(p.verify_encoding_invariants(&eng.schema));
        }
        let cond_samples = eng.sample_conditional(&[(a3_c3, false), (skew_ge200, false)], 100, &mut rng);
        assert_eq!(cond_samples.len(), 100);
        for p in &cond_samples {
            assert!(p.verify_encoding_invariants(&eng.schema));
            let w = p.to_bit_words(&eng.schema);
            assert_ne!((w[a3_c3 >> 6] >> (a3_c3 & 63)) & 1, 0);
            assert_ne!((w[skew_ge200 >> 6] >> (skew_ge200 & 63)) & 1, 0);
        }
    }

    // Also test continuous flow direct generation beyond fixed cache
    for _ in 0..20 {
        let p = flow.sample_person_continuous(&t6_fl.schema, &mut rng);
        assert!(p.verify_encoding_invariants(&t6_fl.schema));
    }
}
