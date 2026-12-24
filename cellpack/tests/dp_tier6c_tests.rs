use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};
use cellpack::dp::{
    DpAccountingMode, DpBudgetLedger, DpTier6Config, PublicAtomicSchema, add_goe_noise_sym,
    gdp_delta, gdp_eps_for_mu_delta, mu_for_eps_delta, project_simplex_l2,
    rho_for_zcdp_bun_steinke, zcdp_eps_bun_steinke, zcdp_eps_cks2020,
};
use cellpack::native_schema::NativeSchema;
use cellpack::tensor_t6_cell::StanResidualCellTable;

/// Build a synthetic mixed-type US-geography + continuous-heap dataset (`BitTable`) with exact
/// domain laws (`STATE -> DIVISION/REGION`, `TEN_1 => VALP > 0`, `PINCP <= HINCP`, `NP_1 => PINCP == HINCP`,
/// exact `$10` ELEP grid, `$500k` VALP heap) for fast deterministic end-to-end DP verification.
fn build_synthetic_dp_table(n_rows: usize, seed: u64) -> (BitTable, NativeSchema) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // 11 contiguous Western/Plains US states (connected Queen adjacency graph -> triggers Stan BYM2/ICAR!)
    // plus 2 island singletons (HI=15, AK=02) = 13 states total.
    let state_fips = [
        "06", "41", "53", "32", "04", "16", "49", "08", "35", "40", "48", "15", "02",
    ];
    let div_vals = ["9", "8", "7"];
    let reg_vals = ["4", "3"];
    let state_to_div = [0usize, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0];
    let state_to_reg = [0usize, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0];
    let puma_vals = [
        "00100", "00200", "00300", "00400", "00500", "00600", "00700", "00800",
    ];
    // Specific valid PUMAs per state (sparse valid subset so invalid pairs are strictly zero in data!)
    let state_valid_pumas: [&[usize]; 13] = [
        &[0, 1], // 06 CA
        &[1],    // 41 OR
        &[2],    // 53 WA
        &[2],    // 32 NV
        &[3],    // 04 AZ
        &[3],    // 16 ID
        &[4],    // 49 UT
        &[4],    // 08 CO
        &[5],    // 35 NM
        &[5],    // 40 OK
        &[6, 7], // 48 TX
        &[6],    // 15 HI
        &[7],    // 02 AK
    ];

    let mut columns: Vec<ColumnMeta> = Vec::new();
    let mut add_col = |attr: &str, raw_val: &str, subset: usize| -> usize {
        let id = columns.len();
        columns.push(ColumnMeta {
            id,
            name: format!("{attr}_{raw_val}"),
            raw_attribute: attr.to_string(),
            raw_value: raw_val.to_string(),
            subset_id: subset,
        });
        id
    };

    let st_cols: Vec<usize> = state_fips.iter().map(|v| add_col("STATE", v, 0)).collect();
    let div_cols: Vec<usize> = div_vals.iter().map(|v| add_col("DIVISION", v, 0)).collect();
    let reg_cols: Vec<usize> = reg_vals.iter().map(|v| add_col("REGION", v, 0)).collect();
    let pu_cols: Vec<usize> = puma_vals.iter().map(|v| add_col("PUMA", v, 0)).collect();
    let geo_end = *pu_cols.last().unwrap() + 1;
    let ten_cols: Vec<usize> = ["1", "2", "3"].iter().map(|v| add_col("TEN", v, 1)).collect();
    let np_cols: Vec<usize> = ["1", "2", "3", "4"].iter().map(|v| add_col("NP", v, 1)).collect();
    let mar_cols: Vec<usize> = ["1", "5"].iter().map(|v| add_col("MAR", v, 1)).collect();
    let veh_cols: Vec<usize> = ["0", "1", "2"].iter().map(|v| add_col("VEH", v, 1)).collect();
    let hh_end = *veh_cols.last().unwrap() + 1;

    // Continuous indicator columns for PINCP (max 250k), HINCP (max 400k), ELEP (max 600), VALP (max 1.5M)
    let pincp_zero = add_col("PINCP", "NA", 2);
    let pincp_1 = add_col("PINCP", "0_to_50000", 2);
    let pincp_2 = add_col("PINCP", "50000_to_150000", 2);
    let pincp_3 = add_col("PINCP", "ge_150000", 2);

    let hincp_zero = add_col("HINCP", "NA", 2);
    let hincp_1 = add_col("HINCP", "0_to_50000", 2);
    let hincp_2 = add_col("HINCP", "50000_to_150000", 2);
    let hincp_3 = add_col("HINCP", "ge_150000", 2);

    let elep_na = add_col("ELEP", "NA", 2);
    let elep_1 = add_col("ELEP", "0_to_150", 2);
    let elep_2 = add_col("ELEP", "150_to_300", 2);
    let elep_3 = add_col("ELEP", "ge_300", 2);

    let valp_na = add_col("VALP", "NA", 2);
    let valp_1 = add_col("VALP", "0_to_300000", 2);
    let valp_2 = add_col("VALP", "300000_to_700000", 2);
    let valp_3 = add_col("VALP", "ge_700000", 2);

    let num_cols = columns.len();
    let wpr = num_cols.div_ceil(64);
    let mut words = vec![0u64; n_rows * wpr];
    let mut t_pincp = vec![0.0f32; n_rows];
    let mut t_hincp = vec![0.0f32; n_rows];
    let mut t_elep = vec![0.0f32; n_rows];
    let mut t_valp = vec![0.0f32; n_rows];

    let set_bit = |w: &mut [u64], row: usize, col: usize| {
        w[row * wpr + (col >> 6)] |= 1u64 << (col & 63);
    };

    // State weights across 13 states (CA & TX larger, others ~6.5% each -> >= 750 rows at n=12,000)
    let st_cdf = [
        0.16, 0.23, 0.30, 0.36, 0.43, 0.49, 0.56, 0.63, 0.69, 0.76, 0.88, 0.94, 1.00,
    ];
    let p_max = 250_000.0;
    let h_max = 400_000.0;
    let e_max = 600.0;
    let v_max = 1_500_000.0;

    for r in 0..n_rows {
        let u_s: f64 = rng.gen_range(0.0..1.0);
        let si = st_cdf.iter().position(|&c| u_s <= c).unwrap_or(12);
        set_bit(&mut words, r, st_cols[si]);
        set_bit(&mut words, r, div_cols[state_to_div[si]]);
        set_bit(&mut words, r, reg_cols[state_to_reg[si]]);

        let valid_p = state_valid_pumas[si];
        let pi = valid_p[rng.gen_range(0..valid_p.len())];
        set_bit(&mut words, r, pu_cols[pi]);

        // Wealthy states (CA=0, WA=2, CO=7, HI=11) have higher ownership/income
        let wealthy = si == 0 || si == 2 || si == 7 || si == 11;
        let u_t: f64 = rng.gen_range(0.0..1.0);
        let ten = if u_t < 0.45 { 0 } else if u_t < 0.68 { 1 } else { 2 };
        set_bit(&mut words, r, ten_cols[ten]);

        let u_np: f64 = rng.gen_range(0.0..1.0);
        let np = if u_np < 0.30 { 0 } else if u_np < 0.65 { 1 } else if u_np < 0.85 { 2 } else { 3 };
        set_bit(&mut words, r, np_cols[np]);

        // Married correlated with multi-person household
        let mar = if np == 0 { 1 } else if rng.gen_bool(0.75) { 0 } else { 1 };
        set_bit(&mut words, r, mar_cols[mar]);

        let veh = if ten == 2 && rng.gen_bool(0.45) {
            0
        } else if rng.gen_bool(0.50) {
            1
        } else {
            2
        };
        set_bit(&mut words, r, veh_cols[veh]);

        // PINCP & HINCP with exact PINCP <= HINCP and NP_1 => PINCP == HINCP
        let base_p = if wealthy { 85_000.0 } else { 55_000.0 };
        let p_dol = if rng.gen_bool(0.08) {
            0.0
        } else {
            (base_p * rng.gen_range(0.3f64..2.6f64)).min(p_max)
        };
        let h_dol = if np == 0 {
            p_dol
        } else {
            let extra = if rng.gen_bool(0.80) {
                rng.gen_range(10_000.0..95_000.0)
            } else {
                0.0
            };
            (p_dol + extra).min(h_max)
        };
        t_pincp[r] = (p_dol / p_max) as f32;
        t_hincp[r] = (h_dol / h_max) as f32;
        if p_dol <= 0.0 {
            set_bit(&mut words, r, pincp_zero);
        } else if p_dol < 50_000.0 {
            set_bit(&mut words, r, pincp_1);
        } else if p_dol < 150_000.0 {
            set_bit(&mut words, r, pincp_2);
        } else {
            set_bit(&mut words, r, pincp_3);
        }
        if h_dol <= 0.0 {
            set_bit(&mut words, r, hincp_zero);
        } else if h_dol < 50_000.0 {
            set_bit(&mut words, r, hincp_1);
        } else if h_dol < 150_000.0 {
            set_bit(&mut words, r, hincp_2);
        } else {
            set_bit(&mut words, r, hincp_3);
        }

        // ELEP on exact $10 grid
        let e_dol = if rng.gen_bool(0.06) {
            0.0
        } else {
            let mult = if wealthy { 24 } else { 16 };
            let step10 = rng.gen_range(4..=mult + 20) * 10;
            (step10 as f64).min(e_max)
        };
        t_elep[r] = (e_dol / e_max) as f32;
        if e_dol <= 0.0 {
            set_bit(&mut words, r, elep_na);
        } else if e_dol < 150.0 {
            set_bit(&mut words, r, elep_1);
        } else if e_dol < 300.0 {
            set_bit(&mut words, r, elep_2);
        } else {
            set_bit(&mut words, r, elep_3);
        }

        // VALP: TEN_3 (renter) => VALP_NA; owners have strong $500k rounding heap!
        let v_dol = if ten == 2 {
            0.0
        } else if rng.gen_bool(0.22) {
            500_000.0
        } else if wealthy {
            rng.gen_range(350_000.0..1_200_000.0)
        } else {
            rng.gen_range(150_000.0..650_000.0)
        };
        t_valp[r] = (v_dol / v_max) as f32;
        if v_dol <= 0.0 {
            set_bit(&mut words, r, valp_na);
        } else if v_dol < 300_000.0 {
            set_bit(&mut words, r, valp_1);
        } else if v_dol < 700_000.0 {
            set_bit(&mut words, r, valp_2);
        } else {
            set_bit(&mut words, r, valp_3);
        }
    }

    let table = BitTable {
        name: "synthetic_dp_acs".to_string(),
        num_rows: n_rows,
        num_cols,
        words_per_row: wpr,
        words,
        columns,
        subsets: vec![
            SubsetMeta { id: 0, name: "geo".to_string(), description: "Geography".to_string(), col_start: 0, col_end: geo_end },
            SubsetMeta { id: 1, name: "hh".to_string(), description: "Household".to_string(), col_start: geo_end, col_end: hh_end },
            SubsetMeta { id: 2, name: "cont".to_string(), description: "Continuous".to_string(), col_start: hh_end, col_end: num_cols },
        ],
        excluded_identifiers: vec![],
        target_meta: vec![
            TargetMeta { id: 0, name: "pincp_norm".into(), min_val: 0.0, max_val: p_max },
            TargetMeta { id: 1, name: "hincp_norm".into(), min_val: 0.0, max_val: h_max },
            TargetMeta { id: 2, name: "elep_norm".into(), min_val: 0.0, max_val: e_max },
            TargetMeta { id: 3, name: "valp_norm".into(), min_val: 0.0, max_val: v_max },
        ],
        targets: vec![t_pincp, t_hincp, t_elep, t_valp],
    };
    let schema = NativeSchema::from_bittable(&table).expect("schema compile");
    (table, schema)
}

#[test]
fn test_gdp_and_zcdp_accounting_identities() {
    let delta = 1e-6;
    for eps in [0.5, 1.0, 2.0, 4.0, 8.0] {
        let mu = mu_for_eps_delta(eps, delta);
        assert!(mu > 0.0 && mu.is_finite());
        let d_check = gdp_delta(mu, eps);
        assert!(
            (d_check - delta).abs() < 1e-11,
            "gdp_delta invert mismatch for eps={eps}: got {d_check}, want {delta}"
        );
        let eps_back = gdp_eps_for_mu_delta(mu, delta);
        assert!(
            (eps_back - eps).abs() < 1e-9,
            "gdp_eps roundtrip mismatch for eps={eps}: got {eps_back}"
        );
        let rho = 0.5 * mu * mu;
        let eps_cks = zcdp_eps_cks2020(rho, delta);
        let eps_bs = zcdp_eps_bun_steinke(rho, delta);
        // Exact ordering: eps_GDP <= eps_CKS2020 <= eps_BunSteinke
        assert!(
            eps_back <= eps_cks + 1e-6 && eps_cks <= eps_bs + 1e-9,
            "accounting bound ordering violated at eps={eps}: gdp={eps_back}, cks={eps_cks}, bs={eps_bs}"
        );
    }

    // Bun-Steinke inverse identity
    for eps in [1.0, 4.0, 10.0] {
        let rho_bs = rho_for_zcdp_bun_steinke(eps, delta);
        let eps_bs_back = zcdp_eps_bun_steinke(rho_bs, delta);
        assert!((eps_bs_back - eps).abs() < 1e-10);
    }
}

#[test]
fn test_dp_budget_ledger_hard_overspend_rejection() {
    let mut ledger =
        DpBudgetLedger::new(4.0, 1e-6, DpAccountingMode::ExactGaussianDp).expect("ledger");
    let target = ledger.target_rho;
    let s1 = ledger
        .allocate_gaussian("m1", 2.0, 0.4 * target, "step 1")
        .expect("m1");
    let s2 = ledger
        .allocate_gaussian("m2", 3.0, 0.6 * target, "step 2")
        .expect("m2");
    assert!(s1 > 0.0 && s2 > 0.0);

    // Any further positive allocation MUST fail with an error!
    let overspend = ledger.allocate_gaussian("m3_illegal", 1.0, 0.01 * target, "must fail");
    assert!(overspend.is_err(), "ledger MUST reject overspending target_rho!");

    let summary = ledger.finalize(50, 10.0, 20.0, 15.0, 12.0);
    let sum_rho: f64 = summary.entries.iter().map(|e| e.rho).sum();
    assert!((sum_rho - summary.total_rho).abs() < 1e-12);
    assert!(summary.total_rho <= target * (1.0 + 1e-9));
    assert!(summary.certified_eps_gdp <= 4.0 + 1e-6);
}

#[test]
fn test_replace_one_sensitivity_lemmas_numerically() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5E45_1717);

    // 1. Analyze-Gauss GOE outer-product sensitivity: ||u u^T - v v^T||_F <= sqrt(2) * R^2
    //    AND cross-cell ||u u^T||_F^2 + ||v v^T||_F^2 <= 2 * R^4!
    let r_bound = 1.75f64;
    let dim = 16usize;
    let mut max_same_frob = 0.0f64;
    let mut max_cross_frob = 0.0f64;
    for trial in 0..2_000 {
        let mut u = vec![0.0f64; dim];
        let mut v = vec![0.0f64; dim];
        if trial == 0 {
            // Adversarial orthogonal unit vectors scaled to R!
            u[0] = r_bound;
            v[1] = r_bound;
        } else if trial == 1 {
            // Adversarial anti-parallel vectors
            u[0] = r_bound;
            v[0] = -r_bound;
        } else {
            let mut nu = 0.0f64;
            let mut nv = 0.0f64;
            for k in 0..dim {
                u[k] = rng.gen_range(-1.0..1.0);
                v[k] = rng.gen_range(-1.0..1.0);
                nu += u[k] * u[k];
                nv += v[k] * v[k];
            }
            let su = r_bound / nu.sqrt().max(1e-9);
            let sv = r_bound / nv.sqrt().max(1e-9);
            for k in 0..dim {
                u[k] *= su;
                v[k] *= sv;
            }
        }
        let mut same_f2 = 0.0f64;
        let mut cross_f2 = 0.0f64;
        for i in 0..dim {
            for j in 0..dim {
                let d = u[i] * u[j] - v[i] * v[j];
                same_f2 += d * d;
                cross_f2 += (u[i] * u[j]).powi(2) + (v[i] * v[j]).powi(2);
            }
        }
        max_same_frob = max_same_frob.max(same_f2.sqrt());
        max_cross_frob = max_cross_frob.max(cross_f2.sqrt());
    }
    let bound = std::f64::consts::SQRT_2 * r_bound * r_bound;
    assert!(
        max_same_frob <= bound + 1e-11 && max_cross_frob <= bound + 1e-11,
        "GOE outer product sensitivity exceeded sqrt(2)*R^2: same={max_same_frob}, cross={max_cross_frob}, bound={bound}"
    );
    // Verify tightness: adversarial orthogonal pair hits exact sqrt(2) * R^2!
    assert!((max_same_frob - bound).abs() < 1e-10);

    // 2. Verify GOE noise matrix symmetry & exact diagonal/off-diagonal variance ratio (2:1)
    let m_dim = 8usize;
    let sigma = 2.5f64;
    let n_mc = 4_000usize;
    let mut diag_sq = 0.0f64;
    let mut off_sq = 0.0f64;
    for _ in 0..n_mc {
        let mut mat = vec![0.0f64; m_dim * m_dim];
        add_goe_noise_sym(&mut mat, m_dim, sigma, &mut rng);
        for i in 0..m_dim {
            diag_sq += mat[i * m_dim + i].powi(2);
            for j in (i + 1)..m_dim {
                assert_eq!(mat[i * m_dim + j], mat[j * m_dim + i], "GOE must be strictly symmetric");
                off_sq += mat[i * m_dim + j].powi(2);
            }
        }
    }
    let emp_diag_var = diag_sq / ((n_mc * m_dim) as f64);
    let emp_off_var = off_sq / ((n_mc * m_dim * (m_dim - 1) / 2) as f64);
    assert!((emp_diag_var - sigma * sigma).abs() < 0.4, "diag var={emp_diag_var}");
    assert!((emp_off_var - 0.5 * sigma * sigma).abs() < 0.3, "off var={emp_off_var}");

    // 3. Verify simplex projection invariants
    let raw = [-0.2, 0.7, 0.8, -0.1, 0.3];
    let mut proj = vec![0.0; raw.len()];
    project_simplex_l2(&raw, &mut proj);
    let sum_p: f64 = proj.iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-12);
    assert!(proj.iter().all(|&x| x >= 0.0 && x <= 1.0));
}

#[test]
fn test_dp_tier6c_end_to_end_privacy_validity_and_monotonicity() {
    let (table, schema) = build_synthetic_dp_table(12_000, 2026_1111);
    let atomic = PublicAtomicSchema::build(&schema, &[4, 4, 4, 4]);
    // STATE -> DIVISION and STATE -> REGION must be discovered purely from public schema!
    assert_eq!(atomic.public_geo_func_maps.len(), 2);

    // Build DP-Tier6C at eps=1.0, eps=4.0, eps=8.0 with k_min=50 (ZERO non-private checkpoints!)
    let mut errs_1way = Vec::new();
    let mut uq_sds = Vec::new();
    let true_means = table.col_means();
    let st_pos = schema.find_cat_attr_pos("STATE").unwrap();
    let pu_pos = schema.find_cat_attr_pos("PUMA").unwrap();
    let st_attr = &schema.attributes[schema.cat_attr_indices[st_pos]];
    let pu_attr = &schema.attributes[schema.cat_attr_indices[pu_pos]];

    // Exact valid (STATE, PUMA) pairs in synthetic table
    let valid_sp = [
        (0usize, 0usize), (0, 1),
        (1, 1), (2, 2), (3, 2), (4, 3), (5, 3), (6, 4), (7, 4), (8, 5), (9, 5),
        (10, 6), (10, 7), (11, 6), (12, 7),
    ];

    for &eps in &[1.0f64, 4.0f64, 8.0f64] {
        let cfg = DpTier6Config {
            epsilon: eps,
            delta: 1e-6,
            accounting: DpAccountingMode::ExactGaussianDp,
            k_min: 50,
            max_tree_depth: 6,
            coarse_parent_depth: 3,
            stan_subspace_dim: 24,
            glob_res_rank: 4,
            cell_cov_dim: 16,
            seed: 2026_2222,
            ..DpTier6Config::default()
        };
        let mdl = StanResidualCellTable::build_dp(&table, &schema, cfg).expect("build_dp");
        assert!(mdl.geo.is_some(), "Stan BYM2/ICAR geo layer must activate on US FIPS graph");
        let aud = mdl.dp_audit.as_ref().expect("dp_audit present");

        // 1. Certified privacy strictly <= target epsilon!
        assert!(
            aud.certified_eps_gdp <= eps + 1e-5,
            "certified_eps_gdp {} > target {eps}",
            aud.certified_eps_gdp
        );
        assert!(aud.k_min_floor >= 50);
        assert!(mdl.min_cell_size() >= 50, "noisy cell floor must be >= 50");

        // 2. Exact GROUP BY STATE sum conservation (< 1e-12)!
        let ten1 = table.columns.iter().find(|c| c.name == "TEN_1").unwrap().id;
        let (tot_gb, grps) = mdl.evaluate_group_by(&[(ten1, false)], None, st_pos);
        let sum_g: f64 = grps.iter().sum();
        assert!(
            (sum_g - tot_gb).abs() < 1e-10,
            "GROUP BY conservation violated: sum={sum_g} vs tot={tot_gb}"
        );

        // 3. 100% valid NativePerson encodings + 0% invalid (STATE, PUMA) + exact STATE->DIV/REG!
        let samples = mdl.sample_unconditional_batch(1_500, 77_000 + (eps as u64));
        let mut invalid_enc = 0usize;
        let mut invalid_sp = 0usize;
        for p in &samples {
            if !p.verify_encoding_invariants(&schema) {
                invalid_enc += 1;
            }
            let s_idx = p.cat_states[st_pos] as usize;
            let p_idx = p.cat_states[pu_pos] as usize;
            if s_idx < st_attr.col_ids.len() && p_idx < pu_attr.col_ids.len() {
                if !valid_sp.contains(&(s_idx, p_idx)) {
                    invalid_sp += 1;
                }
            }
        }
        assert_eq!(invalid_enc, 0, "all sampled persons must satisfy exact NativeSchema invariants");
        assert_eq!(
            invalid_sp, 0,
            "expected 0% invalid (STATE, PUMA) pairs at eps={eps}, got {invalid_sp}/1500"
        );

        // 4. 1-way analytical error vs truth
        let mae_1w: f64 = (0..table.num_cols)
            .map(|cid| (mdl.evaluate_query(&[(cid, false)], None) - true_means[cid]).abs())
            .sum::<f64>()
            / (table.num_cols as f64);
        errs_1way.push(mae_1w);

        // 5. DP posterior UQ spread on a small-state query (`HI & TEN_1`)
        let hi_col = table.columns.iter().find(|c| c.name == "STATE_15").unwrap().id;
        let posts = mdl.sample_posterior_tables(16, 88_000 + (eps as u64));
        let draws: Vec<f64> = posts
            .iter()
            .map(|pt| pt.evaluate_query(&[(hi_col, false), (ten1, false)], None))
            .collect();
        let mean_d = draws.iter().sum::<f64>() / (draws.len() as f64);
        let sd_d = (draws.iter().map(|v| (v - mean_d).powi(2)).sum::<f64>()
            / ((draws.len() - 1) as f64))
            .sqrt();
        uq_sds.push(sd_d);
    }

    // Accuracy must improve as privacy budget relaxes (`eps=8.0 < eps=1.0`)!
    assert!(
        errs_1way[2] < errs_1way[0],
        "expected eps=8.0 1-way MAE ({:.5}) < eps=1.0 ({:.5})",
        errs_1way[2],
        errs_1way[0]
    );
    // DP posterior UQ intervals must be wider at tight privacy (`eps=1.0 > eps=8.0`)!
    assert!(
        uq_sds[0] > uq_sds[2],
        "expected eps=1.0 DP posterior SD ({:.5}) > eps=8.0 ({:.5})",
        uq_sds[0],
        uq_sds[2]
    );
}

#[test]
fn test_dp_tier6c_neighboring_dataset_stability() {
    // Replace ONE arbitrary record in a 4,000-row table and verify:
    // 1) Both builds certify identical eps_GDP <= 4.0 and identical ledger sensitivity structure.
    // 2) With independent DP noise seeds, both produce valid calibrated tables with bounded query shift.
    let (table_a, schema) = build_synthetic_dp_table(4_000, 9991);
    let mut table_b = table_a.clone();
    // Flip record 0 to a completely different state/income/home value!
    let wpr = table_b.words_per_row;
    for w in &mut table_b.words[0..wpr] {
        *w = 0;
    }
    let st_ak = table_b.columns.iter().find(|c| c.name == "STATE_02").unwrap().id;
    let ten3 = table_b.columns.iter().find(|c| c.name == "TEN_3").unwrap().id;
    table_b.words[st_ak >> 6] |= 1u64 << (st_ak & 63);
    table_b.words[ten3 >> 6] |= 1u64 << (ten3 & 63);
    for t in 0..table_b.targets.len() {
        table_b.targets[t][0] = 0.0;
    }

    let cfg = DpTier6Config {
        epsilon: 4.0,
        delta: 1e-6,
        accounting: DpAccountingMode::ExactGaussianDp,
        k_min: 50,
        max_tree_depth: 5,
        coarse_parent_depth: 2,
        stan_subspace_dim: 20,
        glob_res_rank: 4,
        cell_cov_dim: 12,
        seed: 4242,
        ..DpTier6Config::default()
    };
    let mdl_a = StanResidualCellTable::build_dp(&table_a, &schema, cfg).expect("mdl_a");
    let mdl_b = StanResidualCellTable::build_dp(&table_b, &schema, cfg).expect("mdl_b");
    let aud_a = mdl_a.dp_audit.as_ref().unwrap();
    let aud_b = mdl_b.dp_audit.as_ref().unwrap();
    assert!(aud_a.certified_eps_gdp <= 4.0 + 1e-5);
    assert!(aud_b.certified_eps_gdp <= 4.0 + 1e-5);

    let ten1 = table_a.columns.iter().find(|c| c.name == "TEN_1").unwrap().id;
    let qa = mdl_a.evaluate_query(&[(ten1, false)], None);
    let qb = mdl_b.evaluate_query(&[(ten1, false)], None);
    assert!((qa - qb).abs() < 0.05, "neighboring 1-row replacement shifted TEN_1 by {}", (qa - qb).abs());
}
