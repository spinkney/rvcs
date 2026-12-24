use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bayes_seq::{
    BayesSeqConfig, BayesSeqModel, SynthSampleBank, zero_sum_constrain_1d,
    zero_sum_constrain_1d_transpose, zero_sum_nd_isometric, zero_sum_nd_isometric_transpose,
};
use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};
use cellpack::native_schema::{NativeSchema, box_muller};

#[test]
fn mode_by_mode_zero_sum_nd_isometric_exact_sums_isometry_and_adjoint() {
    // Sean's exact 4-D example dims_in = {5, 3, 2, 5} -> dims_out = {6, 4, 3, 6}
    let dims_in = [5usize, 3, 2, 5];
    let dims_out = [6usize, 4, 3, 6];
    let n_in: usize = dims_in.iter().product();
    let n_out: usize = dims_out.iter().product();

    let mut rng = ChaCha8Rng::seed_from_u64(2025);
    let x: Vec<f64> = (0..n_in).map(|_| box_muller(&mut rng)).collect();
    let v: Vec<f64> = (0..n_out).map(|_| box_muller(&mut rng)).collect();

    let z = zero_sum_nd_isometric(&x, &dims_in);
    assert_eq!(z.len(), n_out);

    // 1. Exact Frobenius isometry: ||Z||_F == ||x||_2
    let norm_x: f64 = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    let norm_z: f64 = z.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!(
        (norm_x - norm_z).abs() < 1e-12,
        "Frobenius isometry failed: ||x||={norm_x} vs ||Z||={norm_z}"
    );

    // 2. Exact adjoint identity: <H x, v> == <x, H^T v>
    let ht_v = zero_sum_nd_isometric_transpose(&v, &dims_in);
    let lhs: f64 = z.iter().zip(&v).map(|(a, b)| a * b).sum();
    let rhs: f64 = x.iter().zip(&ht_v).map(|(a, b)| a * b).sum();
    assert!(
        (lhs - rhs).abs() < 1e-11,
        "Adjoint identity failed: lhs={lhs} rhs={rhs}"
    );

    // 3. Exact zero sum along EVERY 1-D fiber in EVERY axis d in 0..4
    let mut strides = [1usize; 4];
    for d in (0..3).rev() {
        strides[d] = strides[d + 1] * dims_out[d + 1];
    }
    let mut max_fiber_sum = 0.0f64;
    for d_fix in 0..4 {
        let total_other = n_out / dims_out[d_fix];
        let mut idx = [0usize; 4];
        for o in 0..total_other {
            let mut rem = o;
            for d in (0..4).rev() {
                if d == d_fix {
                    continue;
                }
                idx[d] = rem % dims_out[d];
                rem /= dims_out[d];
            }
            let mut s = 0.0f64;
            for k in 0..dims_out[d_fix] {
                idx[d_fix] = k;
                let flat = idx[0] * strides[0]
                    + idx[1] * strides[1]
                    + idx[2] * strides[2]
                    + idx[3] * strides[3];
                s += z[flat];
            }
            max_fiber_sum = max_fiber_sum.max(s.abs());
        }
    }
    assert!(
        max_fiber_sum < 1e-13,
        "Every fiber along every axis must sum to 0 (max={max_fiber_sum:.3e})"
    );

    // 4. Exact exchangeable prior variance across ALL corners (no 30x inclusion-exclusion blow-up!)
    // Exact analytic variance of Z[idx] under x ~ N(0, I) is prod_d (d_in / d_out) = (5/6)*(3/4)*(2/3)*(5/6) = 25/72.
    let expected_var = (5.0 / 6.0) * (3.0 / 4.0) * (2.0 / 3.0) * (5.0 / 6.0);
    let mut col_sq = vec![0.0f64; n_out];
    for j in 0..n_in {
        let mut ej = vec![0.0f64; n_in];
        ej[j] = 1.0;
        let zj = zero_sum_nd_isometric(&ej, &dims_in);
        for i in 0..n_out {
            col_sq[i] += zj[i] * zj[i];
        }
    }
    let min_v = col_sq.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = col_sq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (min_v - expected_var).abs() < 1e-12 && (max_v - expected_var).abs() < 1e-12,
        "Exchangeable variance violated: expected={expected_var:.6}, min={min_v:.6}, max={max_v:.6}"
    );

    // 5. 1-D round-trip check: H^T H y == y
    let y1 = [0.7, -1.2, 2.3, -0.4, 0.9];
    let mut z1 = [0.0; 6];
    let mut back = [0.0; 5];
    zero_sum_constrain_1d(&y1, &mut z1);
    zero_sum_constrain_1d_transpose(&z1, &mut back);
    for i in 0..5 {
        assert!((y1[i] - back[i]).abs() < 1e-13);
    }
}

/// Build a synthetic mixed-type `BitTable` featuring:
/// - 12 US states (10 contiguous + AK & HI islands) with spatial correlation and valid `(STATE, PUMA)` nesting
/// - A pure 3-way XOR parity interaction `C = A XOR B` (zero 2-way marginals!)
/// - A right-censored continuous target `VALP` with sharp rounding heaps at `$250k, $500k, $1.0M`,
///   `NA` for renters (`TEN_2`), and right-censored cap at `$1.5M`!
fn make_synthetic_bayes_table(n: usize) -> BitTable {
    let mut rng = ChaCha8Rng::seed_from_u64(20261201);
    let state_fips = ["06", "32", "41", "04", "49", "08", "35", "48", "40", "20", "02", "15"];
    let mut columns = Vec::new();
    let mut add_col = |name: &str, attr: &str, val: &str, sid: usize| -> usize {
        let id = columns.len();
        columns.push(ColumnMeta {
            id,
            name: name.to_string(),
            subset_id: sid,
            raw_attribute: attr.to_string(),
            raw_value: val.to_string(),
        });
        id
    };

    let st_cols: Vec<usize> = state_fips
        .iter()
        .map(|f| add_col(&format!("STATE_{f}"), "STATE", f, 0))
        .collect();
    // 6 PUMAs; each state only uses 2 valid PUMAs so invalid (STATE, PUMA) is immediately detectable!
    let pu_cols: Vec<usize> = (0..6)
        .map(|p| add_col(&format!("PUMA_00{p}00"), "PUMA", &format!("00{p}00"), 0))
        .collect();
    let ten_cols = [
        add_col("TEN_1", "TEN", "1", 1), // own
        add_col("TEN_2", "TEN", "2", 1), // rent
    ];
    let a_cols = [add_col("A_0", "A", "0", 1), add_col("A_1", "A", "1", 1)];
    let b_cols = [add_col("B_0", "B", "0", 1), add_col("B_1", "B", "1", 1)];
    let c_cols = [add_col("C_0", "C", "0", 1), add_col("C_1", "C", "1", 1)];
    let valp_na = add_col("VALP_NA", "VALP", "NA", 2);
    let valp_500k = add_col("VALP_ge_500000", "VALP", "ge_500000", 2);
    let valp_1m = add_col("VALP_ge_1000000", "VALP", "ge_1000000", 2);

    let subsets = vec![
        SubsetMeta { id: 0, name: "geo".into(), description: "".into(), col_start: 0, col_end: st_cols.len() + pu_cols.len() },
        SubsetMeta { id: 1, name: "demo".into(), description: "".into(), col_start: st_cols.len() + pu_cols.len(), col_end: valp_na },
        SubsetMeta { id: 2, name: "valp".into(), description: "".into(), col_start: valp_na, col_end: columns.len() },
    ];
    let target_meta = vec![TargetMeta {
        id: 0,
        name: "valp_norm".into(),
        min_val: 0.0,
        max_val: 1_500_000.0,
    }];

    let mut table = BitTable::new("synth_bayes", n, columns, subsets, vec![], target_meta);

    // State-specific home-value shifts (CA=0 and HI=11 expensive; Midwest cheaper)
    let st_high_prob = [0.60, 0.30, 0.35, 0.25, 0.30, 0.35, 0.15, 0.20, 0.12, 0.10, 0.25, 0.72];

    for r in 0..n {
        let si = rng.gen_range(0..state_fips.len());
        table.set_bit(r, st_cols[si]);
        // Only 2 PUMAs valid per state!
        let pu = (si % 3) * 2 + usize::from(rng.gen_bool(0.5));
        table.set_bit(r, pu_cols[pu]);

        let is_owner = rng.gen_bool(0.65);
        table.set_bit(r, ten_cols[if is_owner { 0 } else { 1 }]);

        let a = usize::from(rng.gen_bool(0.5));
        let b = usize::from(rng.gen_bool(0.5));
        let c = a ^ b; // exact 3-way XOR!
        table.set_bit(r, a_cols[a]);
        table.set_bit(r, b_cols[b]);
        table.set_bit(r, c_cols[c]);

        if !is_owner {
            table.set_bit(r, valp_na);
            table.targets[0][r] = 0.0;
        } else {
            let u: f64 = rng.gen_range(0.0..1.0);
            let p_hi = st_high_prob[si];
            let dollars: f64 = if u < p_hi * 0.25 {
                1_500_000.0 // exact right-censored cap
            } else if u < p_hi * 0.65 {
                1_000_000.0 // sharp $1M rounding heap
            } else if u < p_hi + 0.25 {
                500_000.0 // sharp $500k rounding heap
            } else if u < 0.85 {
                250_000.0 // sharp $250k rounding heap
            } else {
                rng.gen_range(120_000.0..950_000.0)
            };
            let norm = (dollars / 1_500_000.0).min(1.0);
            table.targets[0][r] = norm as f32;
            if dollars >= 500_000.0 {
                table.set_bit(r, valp_500k);
            }
            if dollars >= 1_000_000.0 {
                table.set_bit(r, valp_1m);
            }
        }
    }
    table
}

#[test]
fn bayes_seq_end_to_end_xor_heaps_bym2_sis_and_posterior_uq() {
    let table = make_synthetic_bayes_table(12_000);
    let schema = NativeSchema::from_bittable(&table).expect("compile schema");

    let cfg = BayesSeqConfig {
        lbfgs_sub_rows: 12_000,
        max_lbfgs_iters: 30,
        cont_int_bins: 16,
        ..BayesSeqConfig::default()
    };
    let model = BayesSeqModel::build(&table, &schema, cfg).expect("build Path B");

    assert!(model.diag.num_bym2_nodes >= 1, "BYM2 spatial graph should attach to US state FIPS");
    assert_eq!(model.diag.valid_sp_pairs, 24, "12 states x 2 valid PUMAs = 24 valid pairs");

    // 1. Sample 8,000 synthetic persons and check encoding invariants, 0% invalid (STATE, PUMA),
    //    exact 3-way XOR recovery, and exact VALP rounding heaps!
    let samples = model.sample_unconditional_batch(8_000, 999);
    let mut valid_cnt = 0usize;
    let mut invalid_sp = 0usize;
    let mut xor_match = 0usize;
    let mut heap_500k = 0usize;
    let mut heap_1m = 0usize;
    let mut cap_15m = 0usize;
    let mut renter_nonzero_valp = 0usize;

    let st_pos = schema.find_cat_attr_pos("STATE").unwrap();
    let pu_pos = schema.find_cat_attr_pos("PUMA").unwrap();
    let ten_pos = schema.find_cat_attr_pos("TEN").unwrap();
    let a_pos = schema.find_cat_attr_pos("A").unwrap();
    let b_pos = schema.find_cat_attr_pos("B").unwrap();
    let c_pos = schema.find_cat_attr_pos("C").unwrap();

    for p in &samples {
        if p.verify_encoding_invariants(&schema) {
            valid_cnt += 1;
        }
        let si = p.cat_states[st_pos] as usize;
        let pu = p.cat_states[pu_pos] as usize;
        let expected_base = (si % 3) * 2;
        if pu != expected_base && pu != expected_base + 1 {
            invalid_sp += 1;
        }
        if (p.cat_states[a_pos] ^ p.cat_states[b_pos]) == p.cat_states[c_pos] {
            xor_match += 1;
        }
        let is_renter = p.cat_states[ten_pos] == 1;
        let v_d = p.cont_values_native[0];
        if is_renter && p.cont_hurdle_class[0] != 0 {
            renter_nonzero_valp += 1;
        }
        if (v_d - 500_000.0).abs() < 10.0 {
            heap_500k += 1;
        }
        if (v_d - 1_000_000.0).abs() < 10.0 {
            heap_1m += 1;
        }
        if (v_d - 1_500_000.0).abs() < 10.0 {
            cap_15m += 1;
        }
    }

    assert_eq!(valid_cnt, samples.len(), "100% encoding validity required");
    assert_eq!(invalid_sp, 0, "0.00% invalid (STATE, PUMA) pairs required");
    assert!(
        xor_match as f64 / samples.len() as f64 > 0.99,
        "Exact 3-way XOR must be recovered (>99%), got {:.2}%",
        100.0 * xor_match as f64 / samples.len() as f64
    );
    assert_eq!(
        renter_nonzero_valp, 0,
        "Structural skip pattern renter -> VALP=NA must hold 100%"
    );
    assert!(
        heap_500k > 1000 && heap_1m > 500 && cap_15m > 200,
        "Non-parametric rounding heaps ($500k={heap_500k}, $1M={heap_1m}, cap=$1.5M={cap_15m}) must be preserved!"
    );

    // 2. Check exact ancestor-pruned SIS query evaluation vs exact BitTable count (HI x VALP >= $1M)
    let col_hi = table.columns.iter().find(|c| c.name == "STATE_15").unwrap().id;
    let col_v1m = table.columns.iter().find(|c| c.name == "VALP_ge_1000000").unwrap().id;
    let true_hi_v1m = (0..table.num_rows)
        .filter(|&r| table.get_bit(r, col_hi) && table.get_bit(r, col_v1m))
        .count() as f64
        / (table.num_rows as f64);
    let est_sis = model.evaluate_query_sis(&[(col_hi, false), (col_v1m, false)], None, 2_048, 123);
    assert!(
        (est_sis - true_hi_v1m).abs() < 0.008,
        "HI & VALP>=1M SIS={est_sis:.4} vs true={true_hi_v1m:.4}"
    );

    // 3. Check conditional sampling satisfies 100% of predicates
    let mut rng = ChaCha8Rng::seed_from_u64(555);
    let cond = model.sample_conditional(&[(col_hi, false), (col_v1m, false)], 300, &mut rng);
    assert_eq!(cond.len(), 300);
    for p in &cond {
        let bw = p.to_bit_words(&schema);
        assert!(((bw[col_hi >> 6] >> (col_hi & 63)) & 1) != 0);
        assert!(((bw[col_v1m >> 6] >> (col_v1m & 63)) & 1) != 0);
    }

    // 4. Check Bayesian posterior parameter draws exhibit non-degenerate calibrated spread!
    let mut post_ests = Vec::new();
    for m in 0..8 {
        let mut prng = ChaCha8Rng::seed_from_u64(10_000 + m);
        let draw_m = model.sample_posterior_model(&mut prng);
        let est_m = draw_m.evaluate_query_sis(&[(col_hi, false), (col_v1m, false)], None, 1_024, 777 + m);
        post_ests.push(est_m);
    }
    let mean_p: f64 = post_ests.iter().sum::<f64>() / post_ests.len() as f64;
    let std_p: f64 = (post_ests.iter().map(|v| (v - mean_p).powi(2)).sum::<f64>() / post_ests.len() as f64).sqrt();
    assert!(std_p > 1e-4 && std_p < 0.03, "Posterior parameter uncertainty std should be non-zero & calibrated, got {std_p:.5}");

    // 5. Check SynthSampleBank consistency
    let bank = SynthSampleBank::from_persons(&schema, &samples);
    let bank_est = bank.evaluate_query(&[(col_hi, false), (col_v1m, false)], None);
    assert!((bank_est - true_hi_v1m).abs() < 0.015);
}
