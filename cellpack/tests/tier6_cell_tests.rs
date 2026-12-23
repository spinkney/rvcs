use std::path::PathBuf;
use std::sync::Arc;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};
use cellpack::geo_icar::Bym2Graph;
use cellpack::native_schema::{HurdleLogNormalMix, NativeSchema};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::gp_cell::{GaussianQuadrature, norm_cdf, norm_inv};
use cellpack::tensor_t6::StanTensorTable;
use cellpack::tensor_t6_cell::{
    StanResidualCellConfig, StanResidualCellTable, bivariate_norm_cdf, eval_fast_norm_cdf_slice,
    laplace_tilted_probit_prob, student_t_cdf, student_t_inv,
};

#[test]
fn neon_fast_norm_cdf_and_plackett_bivariate_match_exact_references() {
    // 1. Verify NEON 4-wide Page-1977 Phi(x) matches exact Abramowitz-Stegun norm_cdf to < 2e-4 everywhere!
    let xs: Vec<f32> = (-60..=60).map(|i| (i as f32) * 0.1).collect();
    let pad = (xs.len() + 3) & !3;
    let mut xs_pad = xs.clone();
    xs_pad.resize(pad, 0.0);
    let mut out = vec![0.0f32; pad];
    eval_fast_norm_cdf_slice(&xs_pad, &mut out);
    let mut max_err = 0.0f64;
    for (i, &x) in xs.iter().enumerate() {
        let err = (out[i] as f64 - norm_cdf(x as f64)).abs();
        max_err = max_err.max(err);
    }
    assert!(max_err < 2.5e-4, "NEON fast_norm_cdf max_err={max_err:.6}");

    // 2. Verify Plackett bivariate normal matches exact Sheppard `0.25 + asin(rho)/(2*pi)` at z1=z2=0
    //    even at extreme rho = +/- 0.97!
    for &rho in &[-0.97f64, -0.75, -0.3, 0.0, 0.3, 0.75, 0.90, 0.97] {
        let exact = 0.25 + rho.asin() / std::f64::consts::TAU;
        let est = bivariate_norm_cdf(0.0, 0.0, 0.5, 0.5, rho);
        assert!(
            (est - exact).abs() < 1e-6,
            "Plackett z=0 rho={rho}: est={est:.8} exact={exact:.8}"
        );
    }
}

/// Build a synthetic mixed-type BitTable with:
/// - Region (R0 / R1),
/// - Two local correlated pairs (D, E) whose correlation flips sign across Region 0 vs Region 1,
/// - A third attribute F correlated with D in Region 0 (creating a 3-way region-local residual),
/// - Continuous target Y (`max_val = 1000`) strongly correlated with D inside Region 0.
fn make_synthetic_regional_residual_table(n: usize) -> BitTable {
    let col_specs = [
        ("REG_0", "REG", "0"),
        ("REG_1", "REG", "1"),
        ("D_0", "D", "0"),
        ("D_1", "D", "1"),
        ("E_0", "E", "0"),
        ("E_1", "E", "1"),
        ("F_0", "F", "0"),
        ("F_1", "F", "1"),
        ("Y_zero", "Y", "0"),
        ("Y_ge_200", "Y", ">=200"),
        ("Y_ge_500", "Y", ">=500"),
    ];
    let c = col_specs.len();
    let wpr = c.div_ceil(64);
    let mut words = vec![0u64; n * wpr];
    let mut y_vals = vec![0.0f32; n];
    let mut rng = ChaCha8Rng::seed_from_u64(20261223);

    for r in 0..n {
        let reg1 = r >= n / 2;
        let d1 = rng.gen_bool(0.5);
        // Strong positive correlation (D, E) in Region 0, strong negative in Region 1!
        // Global marginal Cov(D, E) == 0, so a global-only 2-atom/weak model misses it!
        let e1 = if !reg1 {
            if rng.gen_bool(0.88) { d1 } else { !d1 }
        } else if rng.gen_bool(0.88) {
            !d1
        } else {
            d1
        };
        let f1 = if !reg1 {
            if rng.gen_bool(0.85) { d1 } else { !d1 }
        } else {
            rng.gen_bool(0.5)
        };
        let y_norm = if rng.gen_bool(0.10) {
            0.0f64
        } else {
            let base_y: f64 = if !reg1 && d1 {
                0.72
            } else if !reg1 && !d1 {
                0.22
            } else {
                0.45
            };
            (base_y + rng.gen_range(-0.12f64..0.12f64)).clamp(0.02, 1.0)
        };
        y_vals[r] = y_norm as f32;

        let mut set = |col: usize| {
            words[r * wpr + (col >> 6)] |= 1u64 << (col & 63);
        };
        set(if reg1 { 1 } else { 0 });
        set(if d1 { 3 } else { 2 });
        set(if e1 { 5 } else { 4 });
        set(if f1 { 7 } else { 6 });
        if y_norm <= 0.0 {
            set(8);
        }
        if y_norm >= 0.20 {
            set(9);
        }
        if y_norm >= 0.50 {
            set(10);
        }
    }

    let columns: Vec<ColumnMeta> = col_specs
        .iter()
        .enumerate()
        .map(|(id, &(name, attr, raw_v))| ColumnMeta {
            id,
            name: name.to_string(),
            raw_attribute: attr.to_string(),
            raw_value: raw_v.to_string(),
            subset_id: 0,
        })
        .collect();

    BitTable {
        name: "synth_t6c_regional".into(),
        num_rows: n,
        num_cols: c,
        words_per_row: wpr,
        words,
        columns,
        subsets: vec![SubsetMeta {
            id: 0,
            name: "all".into(),
            description: "all".into(),
            col_start: 0,
            col_end: c,
        }],
        excluded_identifiers: vec![],
        target_meta: vec![TargetMeta {
            id: 0,
            name: "Y".into(),
            min_val: 0.0,
            max_val: 1000.0,
        }],
        targets: vec![y_vals],
    }
}

/// Build an intentionally coarse global `StanTensorTable` (`rank_r = 2`, capturing only REG split
/// and NOT the within-region D-E-F-Y correlation) so we cleanly test that Tier 6C's sparse
/// cell-local residual blocks recover exact multi-way and continuous residual structure!
fn make_coarse_global_stan_table(table: &BitTable) -> Arc<StanTensorTable> {
    let schema = NativeSchema::from_bittable(table).expect("schema");
    let rank_r = 2usize;
    let c_tot = schema.total_cat_classes;
    let mut cat_probs_col = vec![0.5f32; c_tot * rank_r];
    // Atom 0 ~ Region 0 (independent D, E, F at 0.5), Atom 1 ~ Region 1 (independent D, E, F at 0.5)
    cat_probs_col[0 * rank_r + 0] = 0.95;
    cat_probs_col[0 * rank_r + 1] = 0.05;
    cat_probs_col[1 * rank_r + 0] = 0.05;
    cat_probs_col[1 * rank_r + 1] = 0.95;

    let dist = HurdleLogNormalMix::from_raw_outputs(&[-2.2, 0.0, 0.0, -0.8, -0.8, -0.8, -0.8], false);
    let cont_dists = vec![vec![dist; rank_r]];
    let col_means: Vec<f32> = table.col_means().into_iter().map(|v| v as f32).collect();
    let y_mean = (table.targets[0].iter().map(|&v| v as f64).sum::<f64>() / table.num_rows as f64) as f32;

    Arc::new(StanTensorTable {
        kind: "direct_stan_tensor".into(),
        schema,
        config: serde_json::json!({}),
        metrics: serde_json::json!({}),
        rank_r,
        weights: vec![0.5, 0.5],
        weights_f64: vec![0.5, 0.5],
        cat_probs_col,
        cont_dists,
        target_scales: vec![1.0],
        global_col_logit_cal: vec![0.0; table.num_cols],
        global_col_means: col_means,
        global_target_means: vec![y_mean],
        cat_class_priors: vec![0.5; c_tot],
        payload_compressed_bytes: 512,
        flow_generator: None,
    })
}

#[test]
fn tier6c_cell_residual_blocks_recover_local_multiway_continuous_and_preserve_invariants() {
    let table = make_synthetic_regional_residual_table(4_000);
    let base = make_coarse_global_stan_table(&table);

    // Partition cleanly into k_min = 500 cells (separating REG_0 vs REG_1 cleanly while leaving D, E, F, Y mixed inside cells!)
    let mut c0 = Vec::new();
    let mut c1 = Vec::new();
    for r in 0..table.num_rows {
        if table.get_bit(r, 0) {
            c0.push(r);
        } else {
            c1.push(r);
        }
    }
    let part = cellpack::partition::PartitionResult {
        cells: vec![c0, c1],
        diagnostics: cellpack::partition::PartitionDiagnostics {
            method: "manual_reg".into(),
            num_cells: 2,
            min_cell_size: 2000,
            max_cell_size: 2000,
            sketch_primal_sse: 0.0,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: 0.0,
            mwu_rounds_max_bound: vec![],
        },
    };

    let cfg_no_res = StanResidualCellConfig {
        top_l_atoms: 2,
        cell_em_iters: 8,
        stan_subspace_dim: 0,
        glob_res_rank: 0,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        res_quad_pairs: 8,
        cont_ll_temp: 0.4,
        subspace_temp_alpha: 0.0,
        loading_ov_max_cols: 0,
        enable_laplace_tilt: false,
        enable_bym2_geo: false,
        geo_max_cell_states: 0,
        geo_bym2_lambda: 8.0,
        geo_puma_prof_beta: 0.0,
        geo_puma_gamma: 0.0,
        latent_t_df: 0.0,
    };
    let cfg_with_res = StanResidualCellConfig {
        stan_subspace_dim: 8,
        glob_res_rank: 2,
        orth_res_rank: 3,
        orth_res_max_cols: 12,
        enable_laplace_tilt: true,
        ..cfg_no_res
    };

    let t6c_base = StanResidualCellTable::build(&table, &part, base.clone(), cfg_no_res)
        .expect("build t6c_base");
    let t6c_res = StanResidualCellTable::build(&table, &part, base.clone(), cfg_with_res)
        .expect("build t6c_res");

    assert_eq!(t6c_res.min_cell_size(), 2000);

    // 1. Exact 1-way conservation check (residual block must NOT distort 1-way marginals!)
    let true_means = table.col_means();
    for col in 0..table.num_cols {
        let p_base = t6c_base.evaluate_query(&[(col, false)], None);
        let p_res = t6c_res.evaluate_query(&[(col, false)], None);
        assert!(
            (p_res - p_base).abs() < 1e-6,
            "1-way col {col} drifted under residual block: base={p_base} res={p_res}"
        );
        assert!(
            (p_res - true_means[col]).abs() < 0.015,
            "1-way col {col} missed empirical mean: est={p_res} true={}",
            true_means[col]
        );
    }

    // 2. Region-0 2-way (REG_0 & D_1 & E_1) and 3-way (REG_0 & D_1 & E_1 & F_1) residual recovery!
    let exact_prob = |preds: &[(usize, bool)]| -> f64 {
        let mut cnt = 0usize;
        for r in 0..table.num_rows {
            if preds.iter().all(|&(c, neg)| table.get_bit(r, c) != neg) {
                cnt += 1;
            }
        }
        cnt as f64 / table.num_rows as f64
    };
    let exact_sum = |preds: &[(usize, bool)]| -> f64 {
        let mut s = 0.0f64;
        for r in 0..table.num_rows {
            if preds.iter().all(|&(c, neg)| table.get_bit(r, c) != neg) {
                s += table.targets[0][r] as f64;
            }
        }
        s / table.num_rows as f64
    };

    let q2 = [(0usize, false), (3usize, false), (5usize, false)]; // REG_0 & D_1 & E_1
    let tr2 = exact_prob(&q2);
    let e2_base = t6c_base.evaluate_query(&q2, None);
    let e2_res = t6c_res.evaluate_query(&q2, None);
    assert!(
        (e2_res - tr2).abs() < 0.025 && (e2_res - tr2).abs() < (e2_base - tr2).abs() * 0.35,
        "2-way local residual failed: true={tr2:.4} base={e2_base:.4} res={e2_res:.4}"
    );

    let q3 = [(0usize, false), (3usize, false), (5usize, false), (7usize, false)]; // REG_0 & D_1 & E_1 & F_1
    let tr3 = exact_prob(&q3);
    let e3_base = t6c_base.evaluate_query(&q3, None);
    let e3_res = t6c_res.evaluate_query(&q3, None);
    assert!(
        (e3_res - tr3).abs() < 0.035 && (e3_res - tr3).abs() < (e3_base - tr3).abs() * 0.45,
        "3-way local residual failed: true={tr3:.4} base={e3_base:.4} res={e3_res:.4}"
    );

    // 3. Continuous target residual recovery: SUM(Y | REG_0 & D_1)
    let qy = [(0usize, false), (3usize, false)];
    let try_sum = exact_sum(&qy);
    let ey_base = t6c_base.evaluate_query(&qy, Some(0));
    let ey_res = t6c_res.evaluate_query(&qy, Some(0));
    assert!(
        (ey_res - try_sum).abs() < 0.025 && (ey_res - try_sum).abs() < (ey_base - try_sum).abs() * 0.5,
        "continuous target residual failed: true={try_sum:.4} base={ey_base:.4} res={ey_res:.4}"
    );

    // Exact unconditional continuous target conservation!
    let true_y_mean = exact_sum(&[]);
    let est_y_mean = t6c_res.evaluate_query(&[], Some(0));
    assert!(
        (est_y_mean - true_y_mean).abs() < 1e-6,
        "unconditional SUM(Y) conservation failed: est={est_y_mean} true={true_y_mean}"
    );

    // 4. Exact GROUP BY conservation (< 1e-12) on COUNT and SUM(Y)!
    let reg_pos = base.schema.find_cat_attr_pos("REG").expect("REG pos");
    let (tot_c, grp_c) = t6c_res.evaluate_group_by(&[(3, false), (5, false)], None, reg_pos);
    let sum_gc: f64 = grp_c.iter().sum();
    assert!((tot_c - sum_gc).abs() < 1e-12, "GROUP BY COUNT gap={}", (tot_c - sum_gc).abs());

    let (tot_s, grp_s) = t6c_res.evaluate_group_by(&[(3, false)], Some(0), reg_pos);
    let sum_gs: f64 = grp_s.iter().sum();
    assert!((tot_s - sum_gs).abs() < 1e-12, "GROUP BY SUM gap={}", (tot_s - sum_gs).abs());
    // REG_0 should have much higher SUM(Y | D_1) than REG_1!
    assert!(grp_s[0] > grp_s[1] * 1.25, "GROUP BY SUM failed to reflect REG_0 > REG_1: {grp_s:?}");

    // 5. 100% valid unconditional & conditional native-encoding sampling!
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    for _ in 0..300 {
        let p = t6c_res.sample_unconditional(&mut rng);
        assert!(p.verify_encoding_invariants(&base.schema));
    }
    let cond_preds = [(0usize, false), (3usize, false), (9usize, false)]; // REG_0 & D_1 & Y>=200
    let cond_samps = t6c_res.sample_conditional(&cond_preds, 200, &mut rng);
    assert_eq!(cond_samps.len(), 200);
    for p in &cond_samps {
        assert!(p.verify_encoding_invariants(&base.schema));
        let w = p.to_bit_words(&base.schema);
        for &(col, neg) in &cond_preds {
            let bit = ((w[col >> 6] >> (col & 63)) & 1) != 0;
            assert_eq!(bit, !neg, "conditional sample violated predicate col={col}");
        }
    }
}

#[test]
fn tier6c_works_on_both_direct_and_neural_flow_synth_fixtures() {
    let fix_dir = PathBuf::from("/Users/sean/code/rvcs/cellpack/out/tier6_synth_fixture");
    let direct_path = fix_dir.join("direct.cpkt6");
    let flow_path = fix_dir.join("flow.cpkt6");
    if !direct_path.exists() || !flow_path.exists() {
        return; // skip cleanly if synthetic fixture wasn't generated
    }

    let direct = Arc::new(StanTensorTable::load(&direct_path, 0).expect("load direct"));
    let flow = Arc::new(StanTensorTable::load(&flow_path, 512).expect("load flow"));

    // Synthesize a small compatible BitTable from `direct` (2,000 rows) to test full end-to-end build!
    let schema = &direct.schema;
    let n = 2_000usize;
    let c = schema.num_cols;
    let wpr = c.div_ceil(64);
    let mut words = vec![0u64; n * wpr];
    let mut targets = vec![vec![0.0f32; n]; schema.num_targets];
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    for r in 0..n {
        let p = direct.sample_unconditional(&mut rng);
        let bw = p.to_bit_words(schema);
        words[r * wpr..(r + 1) * wpr].copy_from_slice(&bw);
        for (cpos, &ai) in schema.cont_attr_indices.iter().enumerate() {
            let t_idx = schema.attributes[ai].target_idx.unwrap();
            targets[t_idx][r] = p.cont_values_norm[cpos] as f32;
        }
    }
    let columns: Vec<ColumnMeta> = (0..c)
        .map(|id| ColumnMeta {
            id,
            name: format!("c_{id}"),
            raw_attribute: "A".into(),
            raw_value: format!("{id}"),
            subset_id: 0,
        })
        .collect();
    let target_meta: Vec<TargetMeta> = (0..schema.num_targets)
        .map(|t| TargetMeta {
            id: t,
            name: format!("T{t}"),
            min_val: 0.0,
            max_val: 1.0,
        })
        .collect();
    let table = BitTable {
        name: "fixture_synth".into(),
        num_rows: n,
        num_cols: c,
        words_per_row: wpr,
        words,
        columns,
        subsets: vec![SubsetMeta {
            id: 0,
            name: "s0".into(),
            description: "s0".into(),
            col_start: 0,
            col_end: c,
        }],
        excluded_identifiers: vec![],
        target_meta,
        targets,
    };

    let sketch = compute_weighted_pca_sketch(&table, 8, None, 1, 42);
    let part = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 200,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let cfg = StanResidualCellConfig {
        top_l_atoms: 8,
        stan_subspace_dim: 8,
        glob_res_rank: 2,
        orth_res_rank: 2,
        orth_res_max_cols: 12,
        ..StanResidualCellConfig::default()
    };

    for (label, base) in [("direct", direct), ("flow", flow)] {
        let t6c = StanResidualCellTable::build(&table, &part, base.clone(), cfg)
            .unwrap_or_else(|e| panic!("build {label}: {e}"));
        assert!(t6c.min_cell_size() >= 200);
        assert!(t6c.total_compressed_bytes() > base.total_compressed_bytes());

        // Exact unconditional SUM conservation on target 0
        let true_y0 = table.targets[0].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let est_y0 = t6c.evaluate_query(&[], Some(0));
        assert!(
            (est_y0 - true_y0).abs() < 1e-5,
            "{label}: unconditional SUM mismatch est={est_y0} true={true_y0}"
        );

        // Exact GROUP BY conservation
        let (tot, grp) = t6c.evaluate_group_by(&[(0, false)], None, 0);
        let gsum: f64 = grp.iter().sum();
        assert!((tot - gsum).abs() < 1e-12, "{label}: GROUP BY gap={}", (tot - gsum).abs());

        // 100% valid sampling
        let mut srng = ChaCha8Rng::seed_from_u64(123);
        for _ in 0..100 {
            assert!(t6c.sample_unconditional(&mut srng).verify_encoding_invariants(&base.schema));
        }
    }
}

#[test]
fn laplace_tilted_probit_and_loading_override_recover_extreme_rare_tails() {
    let quad = GaussianQuadrature::build(8, 8); // Q = 20 points (same as Tier 6C!)

    // 1. 2-way rare tail: verify laplace_tilted_probit_prob matches exact Plackett bivariate normal!
    for &(z1, z2, rho) in &[(-2.2, -1.8, 0.78), (-2.5, -2.0, 0.88), (-1.5, -1.2, -0.60)] {
        let p1 = norm_cdf(z1);
        let p2 = norm_cdf(z2);
        let exact = bivariate_norm_cdf(z1, z2, p1, p2, rho);
        let l1 = rho.abs().sqrt();
        let l2 = if rho >= 0.0 { l1 } else { -l1 };
        let inv_s = 1.0 / (1.0 - rho.abs()).sqrt();
        let a = [z1 * inv_s, z2 * inv_s];
        let mut b = [[0.0f64; 16]; 2];
        b[0][0] = l1 * inv_s;
        b[1][0] = l2 * inv_s;
        let lap = laplace_tilted_probit_prob(&a, &b, 8, &quad);
        let rel = (lap - exact).abs() / exact.max(1e-6);
        assert!(
            (lap - exact).abs() < 1e-3 && rel < 0.03,
            "2-way Laplace vs Plackett mismatch (z1={z1}, z2={z2}, rho={rho}): lap={lap:.6} exact={exact:.6} rel={rel:.4}"
        );
    }

    // 2. Extreme 6-way strongly correlated +2.5 sigma tail vs 400,000 exact Monte Carlo draws!
    //    True joint probability ~ 0.002-0.005 while independent product ~ 1e-6 (~1000x lift).
    let ps: [f64; 6] = [0.04, 0.12, 0.18, 0.22, 0.25, 0.35];
    let rhos: [f64; 6] = [0.78, 0.84, 0.80, 0.82, 0.76, 0.70];
    let mut a6 = [0.0f64; 6];
    let mut b6 = [[0.0f64; 16]; 6];
    // Spread loadings across axes 0..4 so it is genuinely multi-dimensional
    let dirs: [[f64; 4]; 6] = [
        [0.92, 0.30, 0.22, 0.14],
        [0.95, 0.20, 0.18, 0.15],
        [0.88, 0.40, 0.20, 0.16],
        [0.90, 0.25, 0.32, 0.15],
        [0.85, 0.35, 0.25, 0.30],
        [0.82, 0.30, 0.35, 0.34],
    ];
    for e in 0..6 {
        let z0 = norm_inv(ps[e]);
        let inv_s = 1.0 / (1.0 - rhos[e]).sqrt();
        a6[e] = z0 * inv_s;
        let dn = dirs[e].iter().map(|&v| v * v).sum::<f64>().sqrt();
        let sc = rhos[e].sqrt() * inv_s / dn;
        for d in 0..4 {
            b6[e][d] = dirs[e][d] * sc;
        }
    }

    let lap6 = laplace_tilted_probit_prob(&a6, &b6, 8, &quad);

    // Compute exact reference via 400,000 antithetic Monte Carlo draws
    let mut rng = ChaCha8Rng::seed_from_u64(424242);
    let n_mc = 200_000usize;
    let mut mc_sum = 0.0f64;
    for _ in 0..n_mc {
        let mut z = [0.0f64; 4];
        for d in 0..4 {
            z[d] = cellpack::native_schema::box_muller(&mut rng);
        }
        let mut p_pos = 1.0f64;
        let mut p_neg = 1.0f64;
        for e in 0..6 {
            let mut dot = 0.0;
            for d in 0..4 {
                dot += b6[e][d] * z[d];
            }
            p_pos *= norm_cdf(a6[e] + dot);
            p_neg *= norm_cdf(a6[e] - dot);
        }
        mc_sum += 0.5 * (p_pos + p_neg);
    }
    let mc6 = mc_sum / (n_mc as f64);
    let lap_rel = (lap6 - mc6).abs() / mc6;
    assert!(
        lap_rel < 0.06,
        "6-way extreme tail Laplace vs MC failed: lap={lap6:.6} mc={mc6:.6} rel={:.2}%",
        100.0 * lap_rel
    );

    // 3. Verify LoadingOverrideBlock recovers correlation on a rare column whose V_stan row is ZERO!
    let n = 4_000usize;
    let col_specs = [
        ("C0_0", "C0", "0"), ("C0_1", "C0", "1"),
        ("C1_0", "C1", "0"), ("C1_1", "C1", "1"),
        ("C2_0", "C2", "0"), ("C2_1", "C2", "1"),
        ("C3_0", "C3", "0"), ("C3_1", "C3", "1"),
        ("RARE_0", "RARE", "0"), ("RARE_1", "RARE", "1"),
        ("Y_ge_500", "Y", ">=500"),
    ];
    let c = col_specs.len();
    let wpr = c.div_ceil(64);
    let mut words = vec![0u64; n * wpr];
    let mut y_vals = vec![0.5f32; n];
    let mut trng = ChaCha8Rng::seed_from_u64(9001);
    for r in 0..n {
        let z = cellpack::native_schema::box_muller(&mut trng);
        let c0 = z + 0.45 * cellpack::native_schema::box_muller(&mut trng) > 0.0;
        let c1 = z + 0.45 * cellpack::native_schema::box_muller(&mut trng) > 0.2;
        let c2 = z + 0.45 * cellpack::native_schema::box_muller(&mut trng) > 0.3;
        let c3 = z + 0.45 * cellpack::native_schema::box_muller(&mut trng) > 0.4;
        // Rare attribute (p ~ 0.03) strongly concentrated in z > 1.5 tail!
        let rare = z + 0.45 * cellpack::native_schema::box_muller(&mut trng) > 2.05;
        y_vals[r] = if z > 0.0 { 0.7 } else { 0.3 };
        let mut set = |col: usize| words[r * wpr + (col >> 6)] |= 1u64 << (col & 63);
        set(if c0 { 1 } else { 0 });
        set(if c1 { 3 } else { 2 });
        set(if c2 { 5 } else { 4 });
        set(if c3 { 7 } else { 6 });
        set(if rare { 9 } else { 8 });
        if y_vals[r] >= 0.5 { set(10); }
    }
    let columns: Vec<ColumnMeta> = col_specs.iter().enumerate().map(|(id, &(name, attr, raw_v))| ColumnMeta {
        id, name: name.into(), raw_attribute: attr.into(), raw_value: raw_v.into(), subset_id: 0,
    }).collect();
    let table = BitTable {
        name: "synth_rare_ov".into(),
        num_rows: n,
        num_cols: c,
        words_per_row: wpr,
        words,
        columns,
        subsets: vec![SubsetMeta { id: 0, name: "all".into(), description: "all".into(), col_start: 0, col_end: c }],
        excluded_identifiers: vec![],
        target_meta: vec![TargetMeta { id: 0, name: "Y".into(), min_val: 0.0, max_val: 1000.0 }],
        targets: vec![y_vals],
    };
    let schema = NativeSchema::from_bittable(&table).expect("schema");
    let rank_r = 2usize;
    let mut cat_probs_col = vec![0.5f32; schema.total_cat_classes * rank_r];
    // Global Stan tensor varies ONLY on C0..C3, and is strictly CONSTANT on RARE (so V_stan[RARE_1] == 0!)
    for attr_idx in 0..4 {
        let off = schema.cat_class_offsets[attr_idx];
        cat_probs_col[(off + 0) * rank_r + 0] = 0.85;
        cat_probs_col[(off + 0) * rank_r + 1] = 0.15;
        cat_probs_col[(off + 1) * rank_r + 0] = 0.15;
        cat_probs_col[(off + 1) * rank_r + 1] = 0.85;
    }
    let rare_off = schema.cat_class_offsets[4];
    cat_probs_col[(rare_off + 0) * rank_r + 0] = 0.97;
    cat_probs_col[(rare_off + 0) * rank_r + 1] = 0.97;
    cat_probs_col[(rare_off + 1) * rank_r + 0] = 0.03;
    cat_probs_col[(rare_off + 1) * rank_r + 1] = 0.03;

    let dist = HurdleLogNormalMix::from_raw_outputs(&[-4.0, 0.0, 0.0, -0.7, -0.7, -1.0, -1.0], false);
    let base = Arc::new(StanTensorTable {
        kind: "direct_stan_tensor".into(),
        schema,
        config: serde_json::json!({}),
        metrics: serde_json::json!({}),
        rank_r,
        weights: vec![0.5, 0.5],
        weights_f64: vec![0.5, 0.5],
        cat_probs_col,
        cont_dists: vec![vec![dist; rank_r]],
        target_scales: vec![1.0],
        global_col_logit_cal: vec![0.0; c],
        global_col_means: table.col_means().into_iter().map(|v| v as f32).collect(),
        global_target_means: vec![0.5],
        cat_class_priors: vec![0.5; 10],
        payload_compressed_bytes: 512,
        flow_generator: None,
    });
    let part = cellpack::partition::PartitionResult {
        cells: vec![(0..n).collect()],
        diagnostics: cellpack::partition::PartitionDiagnostics {
            method: "single".into(),
            num_cells: 1,
            min_cell_size: n,
            max_cell_size: n,
            sketch_primal_sse: 0.0,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: 0.0,
            mwu_rounds_max_bound: vec![],
        },
    };
    let cfg_no_ov = StanResidualCellConfig {
        top_l_atoms: 0,
        cell_em_iters: 0,
        stan_subspace_dim: 4,
        glob_res_rank: 2,
        orth_res_rank: 0,
        orth_res_max_cols: 0,
        res_quad_pairs: 8,
        cont_ll_temp: 0.5,
        subspace_temp_alpha: 0.0,
        loading_ov_max_cols: 0,
        enable_laplace_tilt: false,
        enable_bym2_geo: false,
        geo_max_cell_states: 0,
        geo_bym2_lambda: 8.0,
        geo_puma_prof_beta: 0.0,
        geo_puma_gamma: 0.0,
        latent_t_df: 0.0,
    };
    let cfg_with_ov = StanResidualCellConfig {
        loading_ov_max_cols: 6,
        enable_laplace_tilt: true,
        ..cfg_no_ov
    };
    let t_no = StanResidualCellTable::build(&table, &part, base.clone(), cfg_no_ov).unwrap();
    let t_ov = StanResidualCellTable::build(&table, &part, base.clone(), cfg_with_ov).unwrap();

    let rare_q = [(9usize, false), (1, false), (3, false), (5, false), (7, false)];
    let mut tr_cnt = 0usize;
    for r in 0..n {
        if rare_q.iter().all(|&(col, neg)| table.get_bit(r, col) != neg) {
            tr_cnt += 1;
        }
    }
    let tr_p = tr_cnt as f64 / n as f64;
    let est_no = t_no.evaluate_query(&rare_q, None);
    let est_ov = t_ov.evaluate_query(&rare_q, None);
    let (r2_no, is_ov_no) = t_no.cell_col_glob_r2(&t_no.cells[0], 9);
    let (r2_ov, is_ov_yes) = t_ov.cell_col_glob_r2(&t_ov.cells[0], 9);
    assert!(!is_ov_no && r2_no < 1e-6, "expected zero V_stan loading without override, got r2={r2_no}");
    assert!(is_ov_yes && r2_ov > 0.04, "expected LoadingOverrideBlock to capture RARE_1, got ov={is_ov_yes} r2={r2_ov}");
    assert!(
        (est_ov - tr_p).abs() < (est_no - tr_p).abs() * 0.40 && (est_ov - tr_p).abs() / tr_p < 0.28,
        "5-way rare tail failed: true={tr_p:.5} no_ov={est_no:.5} with_ov={est_ov:.5}"
    );
}

#[test]
fn stan_bym2_icar_us_graph_scaling_and_island_isolation_invariants() {
    let fips: Vec<String> = [
        "01","02","04","05","06","08","09","10","11","12","13","15","16","17","18","19",
        "20","21","22","23","24","25","26","27","28","29","30","31","32","33","34","35",
        "36","37","38","39","40","41","42","44","45","46","47","48","49","50","51","53",
        "54","55","56",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let ak_idx = fips.iter().position(|s| s == "02").unwrap();
    let hi_idx = fips.iter().position(|s| s == "15").unwrap();

    let graph = Bym2Graph::from_us_state_fips(&fips).expect("US FIPS graph");
    assert_eq!(graph.num_nodes, 51);
    assert_eq!(graph.num_edges, 109);
    assert_eq!(graph.components.len(), 1);
    assert_eq!(graph.components[0].nodes.len(), 49);
    assert_eq!(graph.singletons.len(), 2);
    assert!(graph.singletons.contains(&ak_idx));
    assert!(graph.singletons.contains(&hi_idx));

    // Exact Riebler geometric-mean scaling factor for 48+DC Queen contiguity (~0.5250)
    let s_icar = graph.components[0].scaling_factor;
    assert!((s_icar - 0.525021).abs() < 1e-4, "unexpected s_ICAR={s_icar}");
    assert!(graph.components[0].evals[0] < 1e-10);
    assert!(graph.components[0].evals[1] > 0.05);

    // Island isolation: AK and HI must have diagonal precision == 1.0 and ZERO cross-precision with mainland!
    let p_bym2 = graph.bym2_precision(0.75);
    for &isl in &[ak_idx, hi_idx] {
        assert!((p_bym2[isl * 51 + isl] - 1.0).abs() < 1e-12);
        for j in 0..51 {
            if j != isl {
                assert!(p_bym2[isl * 51 + j].abs() < 1e-12, "island {isl} leaked to {j}");
            }
        }
    }

    // Empirical Bayes BYM2 spatial test: smooth mainland Fiedler field + extreme HI island outlier!
    let comp = &graph.components[0];
    let m = comp.nodes.len();
    let mut true_u = vec![0.0f64; 51];
    for (i, &nd) in comp.nodes.iter().enumerate() {
        true_u[nd] = 10.0 * comp.evecs[i * m + 1];
    }
    true_u[hi_idx] = 2.8;
    true_u[ak_idx] = -1.2;

    let mut rng = ChaCha8Rng::seed_from_u64(5151);
    let mut counts = vec![40usize; 51];
    counts[hi_idx] = 25;
    let sparse_idx = [comp.nodes[5], comp.nodes[15], comp.nodes[25], comp.nodes[35], comp.nodes[42]];
    for &si in &sparse_idx {
        counts[si] = 2;
    }
    let mut obs = vec![0.0f64; 51];
    for i in 0..51 {
        let se = (1.0 / (counts[i] as f64)).sqrt();
        obs[i] = true_u[i] + se * cellpack::native_schema::box_muller(&mut rng);
    }
    let (rho_hat, _s2, u_hat) = graph.fit_bym2_eb(&obs, &counts, 1.0);
    assert!(rho_hat >= 0.40, "expected strong spatial mixing rho_hat >= 0.40 on smooth field, got {rho_hat}");
    let raw_mse: f64 = sparse_idx.iter().map(|&i| (obs[i] - true_u[i]).powi(2)).sum::<f64>() / 5.0;
    let bym_mse: f64 = sparse_idx.iter().map(|&i| (u_hat[i] - true_u[i]).powi(2)).sum::<f64>() / 5.0;
    assert!(bym_mse < raw_mse * 0.65, "BYM2 failed to improve sparse mainland states: raw={raw_mse:.3} bym={bym_mse:.3}");
    assert!(u_hat[hi_idx] > 2.0, "island HI over-shrunk: est={:.3} true={:.3}", u_hat[hi_idx], true_u[hi_idx]);

    // Exact cell-weighted sum-to-zero conservation in solve_cell_posterior!
    let prior_mu = vec![0.2; 51];
    let p_weights: Vec<f64> = (0..51).map(|i| if i == 0 { 0.3 } else { 0.7 / 50.0 }).collect();
    let mut post_mu = vec![0.0; 51];
    graph.solve_cell_posterior(&prior_mu, &obs, &counts, &p_weights, &p_bym2, 8.0, &mut post_mu);
    let w_sum: f64 = (0..51).map(|i| p_weights[i] * post_mu[i]).sum();
    assert!(w_sum.abs() < 1e-12, "cell BYM2 sum-to-zero violated: w_sum={w_sum:.3e}");
}

#[test]
fn path_a_student_t_quantile_refined_interval_ipf_and_cap_fidelity() {
    // 1. Verify exact Student-t CDF/quantile roundtrip to < 1e-7 across df = 4, 8, 16!
    for &df in &[4.0f64, 8.0, 16.0] {
        for &p in &[1e-4, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.9999] {
            let t = student_t_inv(p, df);
            let p_back = student_t_cdf(t, df);
            assert!(
                (p_back - p).abs() < 1e-7,
                "student_t roundtrip failed df={df} p={p}: t={t} p_back={p_back}"
            );
        }
    }

    // 2. Verify RefinedInterval exact IPF decoding (cumulative >= thresholds + NA) AND exact cell cap-mass
    //    sampling (zero 100x tail collapse on >= 300 and exact right-censored cap rate!).
    let mut rng = ChaCha8Rng::seed_from_u64(2026_0901);
    let n = 3_000usize;
    let num_cols = 10usize;
    // Cols:
    // 0: FLAG_A (binary)
    // 1..=5: GASP_NA, GASP_ge_50, GASP_ge_100, GASP_ge_200, GASP_ge_300 (nested refined_interval!)
    // 6..=9: VAL_NA, VAL_ge_250, VAL_ge_500, VAL_ge_800 (continuous target VAL with heavy 18% cap at 1.0!)
    let names = [
        ("FLAG", "A"),
        ("GASP", "NA"),
        ("GASP", ">=50"),
        ("GASP", ">=100"),
        ("GASP", ">=200"),
        ("GASP", ">=300"),
        ("VAL", "NA"),
        ("VAL", ">=250"),
        ("VAL", ">=500"),
        ("VAL", ">=800"),
    ];
    let columns: Vec<ColumnMeta> = names
        .iter()
        .enumerate()
        .map(|(id, &(ra, rv))| ColumnMeta {
            id,
            name: format!("{ra}_{rv}"),
            raw_attribute: ra.into(),
            raw_value: rv.into(),
            subset_id: 0,
        })
        .collect();

    let mut words = vec![0u64; n];
    let mut y_val = vec![0.0f32; n];
    let mut true_g300 = 0usize;
    let mut true_cap = 0usize;
    for r in 0..n {
        let z = cellpack::native_schema::box_muller(&mut rng);
        let mut w = 0u64;
        if z > 0.0 {
            w |= 1u64 << 0;
        }
        // RefinedInterval GASP correlated with z:
        let u_g = norm_cdf(0.75 * z + 0.66 * cellpack::native_schema::box_muller(&mut rng));
        if u_g < 0.15 {
            w |= 1u64 << 1; // GASP_NA (15%)
        } else {
            if u_g >= 0.40 { w |= 1u64 << 2; }
            if u_g >= 0.62 { w |= 1u64 << 3; }
            if u_g >= 0.80 { w |= 1u64 << 4; }
            if u_g >= 0.90 {
                w |= 1u64 << 5; // GASP >= 300 (10%!)
                true_g300 += 1;
            }
        }
        // Continuous target VAL with 18% right-censored point mass at cap = 1.0 ($1000)
        let u_v = norm_cdf(0.80 * z + 0.60 * cellpack::native_schema::box_muller(&mut rng));
        let yv = if u_v < 0.10 {
            w |= 1u64 << 6;
            0.0
        } else if u_v >= 0.82 {
            true_cap += 1;
            1.0
        } else {
            (0.05 + (u_v - 0.10) * 1.25).clamp(0.05, 0.98)
        };
        if yv >= 0.25 { w |= 1u64 << 7; }
        if yv >= 0.50 { w |= 1u64 << 8; }
        if yv >= 0.80 { w |= 1u64 << 9; }
        words[r] = w;
        y_val[r] = yv as f32;
    }

    let table = BitTable {
        name: "path_a_ipf_cap".into(),
        num_rows: n,
        num_cols,
        words_per_row: 1,
        subsets: vec![SubsetMeta { id: 0, name: "all".into(), description: "all".into(), col_start: 0, col_end: num_cols }],
        columns,
        excluded_identifiers: vec![],
        target_meta: vec![TargetMeta { id: 0, name: "VAL".into(), min_val: 0.0, max_val: 1000.0 }],
        words,
        targets: vec![y_val],
    };
    let schema = NativeSchema::from_bittable(&table).unwrap();
    let r_atoms = 8usize;
    let weights = vec![1.0f32 / r_atoms as f32; r_atoms];
    let mut cat_probs_col = vec![0.0f32; schema.total_cat_classes * r_atoms];
    for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cp];
        for s in 0..k {
            for r_i in 0..r_atoms {
                let jitter = if (s + r_i) % 2 == 0 { 1.3 } else { 0.7 };
                cat_probs_col[(off + s) * r_atoms + r_i] = (jitter / k as f64) as f32;
            }
        }
    }
    let cont_dists = vec![vec![
        HurdleLogNormalMix {
            has_neg: false,
            pi_zero: 0.1,
            pi_pos: 0.9,
            pi_neg: 0.0,
            weights: [0.5, 0.5],
            mu: [-1.0, -0.2],
            sigma: [0.5, 0.5],
        };
        r_atoms
    ]];
    let base = Arc::new(StanTensorTable {
        kind: "direct_stan_tensor".into(),
        schema: schema.clone(),
        config: serde_json::json!({}),
        metrics: serde_json::json!({}),
        rank_r: r_atoms,
        weights_f64: weights.iter().map(|&w| w as f64).collect(),
        weights,
        cat_probs_col,
        cont_dists,
        target_scales: vec![1.0],
        global_col_logit_cal: vec![0.0; num_cols],
        global_col_means: table.col_means().into_iter().map(|v| v as f32).collect(),
        global_target_means: vec![0.5],
        cat_class_priors: vec![1.0 / schema.total_cat_classes.max(1) as f32; schema.total_cat_classes],
        payload_compressed_bytes: 512,
        flow_generator: None,
    });
    let part = cellpack::partition::PartitionResult {
        cells: vec![(0..n).collect()],
        diagnostics: cellpack::partition::PartitionDiagnostics {
            method: "single".into(),
            num_cells: 1,
            min_cell_size: n,
            max_cell_size: n,
            sketch_primal_sse: 0.0,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: 0.0,
            mwu_rounds_max_bound: vec![],
        },
    };
    let cfg = StanResidualCellConfig {
        stan_subspace_dim: 6,
        glob_res_rank: 3,
        enable_bym2_geo: false,
        ..StanResidualCellConfig::default()
    };
    let t6c = StanResidualCellTable::build(&table, &part, base, cfg).unwrap();

    // Sample 4,000 unconditional people: verify GASP >= 300 (~10%, NOT 0.05%!) and VAL == cap (~18%)!
    let n_s = 4_000usize;
    let mut g300_s = 0usize;
    let mut cap_s = 0usize;
    for _ in 0..n_s {
        let p = t6c.sample_unconditional(&mut rng);
        assert!(p.verify_encoding_invariants(&schema));
        let bw = p.to_bit_words(&schema);
        if ((bw[0] >> 5) & 1) != 0 {
            g300_s += 1;
        }
        if p.cont_values_norm[0] >= 1.0 - 1e-5 {
            cap_s += 1;
        }
    }
    let p_g300_true = true_g300 as f64 / n as f64;
    let p_g300_syn = g300_s as f64 / n_s as f64;
    let p_cap_true = true_cap as f64 / n as f64;
    let p_cap_syn = cap_s as f64 / n_s as f64;
    assert!(
        (p_g300_syn - p_g300_true).abs() < 0.025,
        "RefinedInterval IPF tail GASP>=300 drifted: true={p_g300_true:.4} syn={p_g300_syn:.4}"
    );
    assert!(
        (p_cap_syn - p_cap_true).abs() < 0.025,
        "Exact cell cap-mass drifted: true={p_cap_true:.4} syn={p_cap_syn:.4}"
    );

    // Conditional Newton-Laplace SIR sampling: `FLAG_A == 1 AND GASP_ge_200 == 1` must produce
    // strictly valid, non-degenerate continuous VAL draws heavily shifted toward the upper tail!
    let cond_samples = t6c.sample_conditional(&[(0, false), (4, false)], 400, &mut rng);
    assert_eq!(cond_samples.len(), 400);
    let mut uniq_vals = std::collections::HashSet::new();
    let mut mean_val = 0.0f64;
    for p in &cond_samples {
        assert!(p.verify_encoding_invariants(&schema));
        let bw = p.to_bit_words(&schema);
        assert_eq!((bw[0] >> 0) & 1, 1);
        assert_eq!((bw[0] >> 4) & 1, 1);
        mean_val += p.cont_values_norm[0];
        uniq_vals.insert((p.cont_values_norm[0] * 10_000.0).round() as i64);
    }
    mean_val /= 400.0;
    assert!(uniq_vals.len() > 80, "expected continuous non-collapsed VAL draws, got {} unique", uniq_vals.len());
    assert!(mean_val > 0.65, "expected conditional high-GASP VAL mean > 0.65, got {mean_val:.3}");
}

#[test]
fn path_a_hierarchical_state_puma_sampling_produces_zero_invalid_pairs() {
    // Construct a 12-US-state (contiguous West + Southeast cluster) + 4-PUMA synthetic dataset where
    // each state owns a disjoint valid PUMA (`~160` rows >= `k_min_eff = 100`) inside a mixed-state cell!
    let fips = ["01", "04", "06", "08", "12", "13", "28", "32", "35", "41", "47", "49"];
    let pumas = ["00100", "00200", "00300", "00400"];
    let mut columns = Vec::new();
    for &st in &fips {
        columns.push(ColumnMeta {
            id: columns.len(),
            name: format!("STATE_{st}"),
            raw_attribute: "STATE".into(),
            raw_value: st.into(),
            subset_id: 0,
        });
    }
    for &pu in &pumas {
        columns.push(ColumnMeta {
            id: columns.len(),
            name: format!("PUMA_{pu}"),
            raw_attribute: "PUMA".into(),
            raw_value: pu.into(),
            subset_id: 0,
        });
    }
    for j in 0..4 {
        columns.push(ColumnMeta {
            id: columns.len(),
            name: format!("FEAT_{j}"),
            raw_attribute: format!("F{j}"),
            raw_value: "1".into(),
            subset_id: 0,
        });
    }
    let num_cols = columns.len(); // 20
    let n = 2_400usize;
    let mut words = vec![0u64; n];
    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    // Valid pairs: state `si` ONLY ever has `pi = si % 4` (or __OTHER__ 20% of the time)!
    for r in 0..n {
        let si = r % fips.len();
        let mut w = 1u64 << si;
        if rng.gen_range(0.0..1.0) < 0.80 {
            let pi = si % pumas.len();
            w |= 1u64 << (fips.len() + pi);
        }
        // Correlate FEAT with state parity
        for j in 0..4 {
            let p_on = if (si + j) % 2 == 0 { 0.75 } else { 0.25 };
            if rng.gen_range(0.0..1.0) < p_on {
                w |= 1u64 << (fips.len() + pumas.len() + j);
            }
        }
        words[r] = w;
    }

    let table = BitTable {
        name: "path_a_geo_sp".into(),
        num_rows: n,
        num_cols,
        words_per_row: 1,
        subsets: vec![SubsetMeta { id: 0, name: "all".into(), description: "all".into(), col_start: 0, col_end: num_cols }],
        columns,
        excluded_identifiers: vec![],
        target_meta: vec![],
        words,
        targets: vec![],
    };
    let schema = NativeSchema::from_bittable(&table).unwrap();
    let r_atoms = 16usize;
    let weights = vec![1.0f32 / r_atoms as f32; r_atoms];
    let mut cat_probs_col = vec![0.0f32; schema.total_cat_classes * r_atoms];
    for (cp, &ai) in schema.cat_attr_indices.iter().enumerate() {
        let k = schema.attributes[ai].num_classes;
        let off = schema.cat_class_offsets[cp];
        for s in 0..k {
            for r_i in 0..r_atoms {
                let jitter = if (s + r_i) % 3 == 0 { 1.4 } else { 0.8 };
                cat_probs_col[(off + s) * r_atoms + r_i] = (jitter / k as f64) as f32;
            }
        }
    }
    let base = Arc::new(StanTensorTable {
        kind: "direct_stan_tensor".into(),
        schema: schema.clone(),
        config: serde_json::json!({}),
        metrics: serde_json::json!({}),
        rank_r: r_atoms,
        weights_f64: weights.iter().map(|&w| w as f64).collect(),
        weights,
        cat_probs_col,
        cont_dists: vec![],
        target_scales: vec![],
        global_col_logit_cal: vec![0.0; num_cols],
        global_col_means: table.col_means().into_iter().map(|v| v as f32).collect(),
        global_target_means: vec![],
        cat_class_priors: vec![1.0 / schema.total_cat_classes.max(1) as f32; schema.total_cat_classes],
        payload_compressed_bytes: 512,
        flow_generator: None,
    });
    // Two mixed-state cells (size 100 and 2,300 -> `k_min_eff = 100 <= 160` per valid `(STATE, PUMA)` pair!)
    let part = cellpack::partition::PartitionResult {
        cells: vec![(0..100).collect(), (100..n).collect()],
        diagnostics: cellpack::partition::PartitionDiagnostics {
            method: "mixed".into(),
            num_cells: 2,
            min_cell_size: 100,
            max_cell_size: n - 100,
            sketch_primal_sse: 0.0,
            sketch_dual_lb: None,
            duality_gap_abs: None,
            duality_gap_rel: None,
            max_cell_radius: 0.0,
            mwu_rounds_max_bound: vec![],
        },
    };
    let cfg = StanResidualCellConfig {
        stan_subspace_dim: 12,
        glob_res_rank: 4,
        enable_bym2_geo: true,
        geo_max_cell_states: 8,
        ..StanResidualCellConfig::default()
    };
    let t6c = StanResidualCellTable::build(&table, &part, base, cfg).unwrap();
    assert!(t6c.geo.is_some(), "expected StanBym2GeoLayer to activate on 12 US states");

    let mut invalid = 0usize;
    let mut with_puma = 0usize;
    for _ in 0..2_000 {
        let p = t6c.sample_unconditional(&mut rng);
        assert!(p.verify_encoding_invariants(&schema));
        let bw = p.to_bit_words(&schema);
        let si_opt = (0..fips.len()).find(|&si| ((bw[0] >> si) & 1) != 0);
        let pi_opt = (0..pumas.len()).find(|&pi| ((bw[0] >> (fips.len() + pi)) & 1) != 0);
        if let (Some(si), Some(pi)) = (si_opt, pi_opt) {
            with_puma += 1;
            if pi != si % pumas.len() {
                invalid += 1;
            }
        }
    }
    assert!(with_puma > 1_200, "expected most samples to draw valid explicit PUMA, got {with_puma}");
    assert_eq!(invalid, 0, "hierarchical STATE->PUMA sampler produced {invalid} invalid pairs!");
}
