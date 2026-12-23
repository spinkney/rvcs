use std::path::Path;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::BitTable;
use cellpack::flow_superres::TiledFlowBank;
use cellpack::query::{QuerySpec, evaluate_exact_batch};

#[test]
fn ctf_1step_flow_python_parity_and_tiled_culling_soundness() {
    let dir = Path::new("/Users/sean/code/rvcs/cellpack/out/tier6_synth_fixture");
    let ctf_path = dir.join("ctf_flow.cpkt6");
    let ref_path = dir.join("ctf_ref_checks.json");
    let legacy_path = dir.join("flow.cpkt6");
    let cpkbin_path = Path::new("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture/synth.cpkbin");
    if !ctf_path.exists() || !ref_path.exists() || !cpkbin_path.exists() {
        eprintln!("Skipping CTF fixture test because {} is missing", dir.display());
        return;
    }

    let table = BitTable::load(cpkbin_path).unwrap();
    let ctf_bank = TiledFlowBank::load_ctf_flow(&ctf_path, 32, 0.002).unwrap();
    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();

    // 1. Exact Python-vs-Rust parity on 1-step conditional flow + residual decoder!
    let gen_ref = ctf_bank.ctf_generator.as_ref().unwrap();
    let pids: Vec<usize> = ref_json["proto_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let z0_arr = ref_json["z0"].as_array().unwrap();
    let z_ref_arr = ref_json["z_out"].as_array().unwrap();
    let cat_ref_arr = ref_json["cat_logits"].as_array().unwrap();
    let cont_ref_arr = ref_json["cont_raw"].as_array().unwrap();

    let mut max_z_err = 0.0f64;
    let mut max_cat_err = 0.0f64;
    let mut max_cont_err = 0.0f64;
    for i in 0..pids.len() {
        let p = pids[i];
        let z0: Vec<f32> = z0_arr[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let z_single = gen_ref.sample_z_single(p, &z0);
        let z_batch = gen_ref.sample_z_proto_batch(p, &[z0.clone(), z0.clone(), z0.clone(), z0.clone()]);
        let z_ref: Vec<f64> = z_ref_arr[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        for k in 0..z_ref.len() {
            max_z_err = max_z_err.max((z_single[k] as f64 - z_ref[k]).abs());
            max_z_err = max_z_err.max((z_batch[0][k] as f64 - z_ref[k]).abs());
        }
        let (cl, co) = gen_ref.decode_raw(p, &z_single);
        let cl_ref: Vec<f64> = cat_ref_arr[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        for c in 0..cl.len() {
            // Note base_cat_probs is sqrt-u8 quantized, so ignore extreme low-prob log tail (-10 vs -13)
            if cl_ref[c] > -8.0 {
                max_cat_err = max_cat_err.max((cl[c] as f64 - cl_ref[c]).abs());
            }
        }
        if !co.is_empty() {
            let co_ref = cont_ref_arr[i][0].as_array().unwrap();
            for k in 0..7 {
                max_cont_err = max_cont_err.max((co[0][k] - co_ref[k].as_f64().unwrap()).abs());
            }
        }
    }
    eprintln!(
        "CTF 1-Step Flow Python-vs-Rust parity: z_err={max_z_err:.2e}, cat_logits_err={max_cat_err:.4}, cont_raw_err={max_cont_err:.4}"
    );
    assert!(max_z_err < 1e-2, "CTF flow z mismatch: {max_z_err}");
    assert!(max_cat_err < 0.20, "CTF flow cat_logits mismatch: {max_cat_err}");
    assert!(max_cont_err < 0.05, "CTF flow cont_raw mismatch: {max_cont_err}");

    // 2. Verify tile-culling & Mipmap LOD soundness on BOTH CTF native tiles AND Legacy tiled bank!
    let col_id = |name: &str| table.columns.iter().find(|c| c.name == name).unwrap().id;
    let a0_1 = col_id("A0_1");
    let a1_1 = col_id("A1_1");
    let a2_1 = col_id("A2_1");
    let a3_c3 = col_id("A3_c3");
    let skew_ge200 = col_id("SKEW_ge_200");
    let queries = vec![
        QuerySpec {
            id: 0,
            name: "xor3".into(),
            group: "g".into(),
            predicates: vec![(a0_1, false), (a1_1, false), (a2_1, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 1,
            name: "corr2".into(),
            group: "g".into(),
            predicates: vec![(a3_c3, false), (skew_ge200, false)],
            target_idx: None,
            weight: 1.0,
        },
        QuerySpec {
            id: 2,
            name: "trunc_sum".into(),
            group: "g".into(),
            predicates: vec![(a3_c3, false), (skew_ge200, false)],
            target_idx: Some(0),
            weight: 1.0,
        },
    ];
    let exact_gt = evaluate_exact_batch(&table, &queries);

    for (qi, q) in queries.iter().enumerate() {
        let full_scan = ctf_bank.table.evaluate_query(&q.predicates, q.target_idx);
        let (tiled, st) = ctf_bank.evaluate_query_tiled_with_stats(&q.predicates, q.target_idx);
        let (lod, _) = ctf_bank.evaluate_query_mipmap_lod(&q.predicates, q.target_idx, 0.80, 0.98, 8, None);
        let (fov, _) = ctf_bank.evaluate_query_foveated(&q.predicates, q.target_idx, 10_000.0, 64, 16);
        let rel_diff = if full_scan > 1e-6 {
            (tiled - full_scan).abs() / full_scan
        } else {
            (tiled - full_scan).abs()
        };
        assert!(
            rel_diff <= ctf_bank.cull_eps + 2e-4,
            "CTF tile culling exceeded eps bound on {}: full={full_scan:.6}, tiled={tiled:.6}, rel={rel_diff:.6}, rem_ub={:.6}",
            q.name,
            st.remaining_ub
        );
        assert!(
            (lod - full_scan).abs() < 0.025,
            "Mipmap LOD drifted too far on {}: full={full_scan:.5}, lod={lod:.5}",
            q.name
        );
        // Foveated zoom should agree closely with full scan on the same distribution
        assert!(
            (fov - full_scan).abs() < 0.03,
            "Foveated zoom drifted too far on {}: full={full_scan:.5}, fov={fov:.5}",
            q.name
        );
        // Accuracy against true synthetic table
        eprintln!(
            "CTF synth {}: true={:.4}, tiled={tiled:.4}, lod={lod:.4}, fov={fov:.4}",
            q.name, exact_gt[qi]
        );
        assert!(
            (tiled - exact_gt[qi]).abs() < 0.04,
            "CTF accuracy gap on {}: true={:.5}, est={tiled:.5}",
            q.name,
            exact_gt[qi]
        );
    }

    // Also test legacy tiled clustering soundness
    if legacy_path.exists() {
        let leg_tiled = TiledFlowBank::load_tiled_legacy(&legacy_path, 2048, 32, 0.002).unwrap();
        for q in &queries {
            let full_scan = leg_tiled.table.evaluate_query(&q.predicates, q.target_idx);
            let tiled = leg_tiled.evaluate_query_tiled(&q.predicates, q.target_idx);
            let rel_diff = if full_scan > 1e-6 {
                (tiled - full_scan).abs() / full_scan
            } else {
                (tiled - full_scan).abs()
            };
            assert!(
                rel_diff <= leg_tiled.cull_eps + 2e-4,
                "Legacy tile culling exceeded eps on {}: full={full_scan:.6}, tiled={tiled:.6}, rel={rel_diff:.6}",
                q.name
            );
        }
    }

    // 3. Exact GROUP BY conservation + 100% encoding validity on tiled conditional & unconditional samples
    let a3_pos = ctf_bank.table.schema.find_cat_attr_pos("A3").unwrap();
    let (tot_gb, groups) = ctf_bank.evaluate_group_by_tiled(&[(skew_ge200, false)], None, a3_pos);
    let sum_g: f64 = groups.iter().sum();
    assert!((tot_gb - sum_g).abs() < 1e-12, "GROUP BY conservation gap: {}", (tot_gb - sum_g).abs());

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for _ in 0..200 {
        let p = ctf_bank.sample_unconditional(&mut rng);
        assert!(p.verify_encoding_invariants(&ctf_bank.table.schema));
    }
    let cond_p = ctf_bank.sample_conditional_tiled(&[(a3_c3, false), (skew_ge200, false)], 100, &mut rng);
    assert_eq!(cond_p.len(), 100);
    for p in &cond_p {
        assert!(p.verify_encoding_invariants(&ctf_bank.table.schema));
        let w = p.to_bit_words(&ctf_bank.table.schema);
        assert_ne!((w[a3_c3 >> 6] >> (a3_c3 & 63)) & 1, 0);
        assert_ne!((w[skew_ge200 >> 6] >> (skew_ge200 & 63)) & 1, 0);
    }
    // Direct 1-step continuous sampling without bank
    for _ in 0..50 {
        let p = gen_ref.sample_person_continuous(&ctf_bank.table.schema, &mut rng);
        assert!(p.verify_encoding_invariants(&ctf_bank.table.schema));
    }
}
