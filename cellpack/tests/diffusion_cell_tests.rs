use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bounds::{tier1_conjunction_interval, tier1_target_conjunction_interval};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::{BitTable, ColumnMeta, SubsetMeta, TargetMeta};
use cellpack::diffusion_cell::{
    DiffusionLatentCellTable, DiffusionLatentConfig, DiffusionLatentModel,
};
use cellpack::gp_cell::LatentGaussianCellTable;
use cellpack::query::{QuerySpec, evaluate_exact_batch};

fn make_nonlinear_and_skewed_table(n: usize, seed: u64) -> BitTable {
    // 24 binary columns + 1 right-skewed positive target Y driven by 3 latent factors
    // plus an explicit nonlinear 3-way XOR relation on columns (0, 1, 2).
    let c = 24usize;
    let wpr = c.div_ceil(64);
    let mut words = vec![0u64; n * wpr];
    let mut target_y = vec![0.0f32; n];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    for r in 0..n {
        let mut set = |col: usize| {
            words[r * wpr + (col >> 6)] |= 1u64 << (col & 63);
        };
        // Two independent latent binary causes + nonlinear 3-way XOR (col 2 = col 0 ^ col 1)
        let b0 = rng.gen_bool(0.5);
        let b1 = rng.gen_bool(0.5);
        let b2 = b0 ^ b1;
        if b0 { set(0); }
        if b1 { set(1); }
        if b2 { set(2); }

        // Continuous skewed latent factor u ~ N(0, 1) driving thresholded indicators & heavy-tailed target Y
        let u1 = rng.gen_range(1e-7f64..1.0f64);
        let u2 = rng.gen_range(0.0f64..1.0f64);
        let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();

        let u3 = rng.gen_range(1e-7f64..1.0f64);
        let u4 = rng.gen_range(0.0f64..1.0f64);
        let g2 = (-2.0 * u3.ln()).sqrt() * (std::f64::consts::TAU * u4).cos();

        // Thresholded indicators coupled to multiplicative right-skewed target Y
        if g > 0.6 { set(3); }
        if g > 0.0 { set(4); }
        if g > -0.5 { set(5); }
        if g2 > 0.5 { set(6); }
        if g + 0.7 * g2 > 0.5 { set(7); }

        // Multiplicative right-skewed positive target (like ELEP/HINCP interacting across factors)
        let y_val = (0.04 + 0.08 * (0.95 * g + 0.95 * g2).exp()).min(2.5) as f32;
        target_y[r] = y_val;

        // Additional redundant/correlated columns driven by (b0, b1, g, g2)
        for col in 8..c {
            let p = match col % 4 {
                0 => if b0 { 0.85 } else { 0.15 },
                1 => if b1 { 0.85 } else { 0.15 },
                2 => 1.0 / (1.0 + (-(1.8 * g)).exp()),
                _ => 1.0 / (1.0 + (-(1.5 * g2 + 0.5 * g)).exp()),
            };
            if rng.gen_bool(p) {
                set(col);
            }
        }
    }

    let columns: Vec<ColumnMeta> = (0..c)
        .map(|id| ColumnMeta {
            id,
            name: format!("col_{id}"),
            subset_id: 0,
            raw_attribute: format!("col_{id}"),
            raw_value: "1".into(),
        })
        .collect();
    BitTable {
        name: "synth_nonlinear_xor_skew".into(),
        num_rows: n,
        num_cols: c,
        words_per_row: wpr,
        words,
        subsets: vec![SubsetMeta {
            id: 0,
            name: "all".into(),
            description: "all".into(),
            col_start: 0,
            col_end: c,
        }],
        columns,
        excluded_identifiers: vec![],
        target_meta: vec![TargetMeta {
            id: 0,
            name: "skew_y".into(),
            min_val: 0.0,
            max_val: 2.5,
        }],
        targets: vec![target_y],
    }
}

#[test]
fn tier4_distribution_beats_mean_only_and_handles_skewed_target_and_bounds() {
    let table = make_nonlinear_and_skewed_table(4_000, 12345);
    // Deliberately coarse cells (10 cells of 400 rows each, unclustered) so all correlation is within-cell.
    let cell_members: Vec<Vec<usize>> = (0..10)
        .map(|m| (m * 400..(m + 1) * 400).collect())
        .collect();

    let cfg = DiffusionLatentConfig {
        latent_dim: 8,
        hidden_dim: 32,
        target_hidden_dim: 16,
        cov_rank: 4,
        quad_pairs: 16,
        train_steps: 450,
        batch_size: 256,
        learning_rate: 8e-3,
        latent_noise_std: 0.12,
        target_loss_weight: 12.0,
        override_eps: Some(0.03),
        seed: 77,
    };

    let model = DiffusionLatentModel::train(&table, &cfg);
    let sketch = model.encode_table(&table);

    let t4_mean_only = DiffusionLatentCellTable::build_from_encoded(
        &table,
        model.clone(),
        &sketch,
        "t4-mean-only",
        100,
        &cell_members,
        0,
        16,
        None,
    )
    .unwrap();

    let t4_dist = DiffusionLatentCellTable::build_from_encoded(
        &table,
        model.clone(),
        &sketch,
        "t4-dist",
        100,
        &cell_members,
        4,
        16,
        Some(0.03),
    )
    .unwrap();

    let ct1 = CellTable::build_from_partition(
        &table,
        "t1",
        100,
        &cell_members,
        QuantMode::DyadicBits(8),
        Tier2Config::default(),
    )
    .unwrap();
    let t3a = LatentGaussianCellTable::build_from_partition(
        &table,
        "t3a",
        100,
        &cell_members,
        QuantMode::DyadicBits(8),
        4,
        16,
    )
    .unwrap();

    // 1. Exact Mixture linearity check on Tier 4
    let q_mix = [(3usize, false), (4, false), (7, false)];
    let table_val = t4_dist.evaluate_query(&q_mix, Some(0));
    let manual_mix: f64 = t4_dist
        .cells
        .iter()
        .map(|cell| {
            (cell.count as f64 / table.num_rows as f64)
                * cell.eval_query(&t4_dist.model, &q_mix, Some(0), &t4_dist.quad)
        })
        .sum();
    assert!(
        (table_val - manual_mix).abs() < 1e-12,
        "Mixture linearity violated: {table_val} vs {manual_mix}"
    );

    // 2. Deterministic 1-way override_eps soundness across every single cell and column
    let tol = 0.03 + 1.0 / 255.0 + 1e-4;
    for (m, members) in cell_members.iter().enumerate() {
        let nm = members.len() as f64;
        for col in 0..table.num_cols {
            let exact_p = members
                .iter()
                .filter(|&&r| table.get_bit(r, col))
                .count() as f64
                / nm;
            let est_p = t4_dist.cells[m].eval_query(&t4_dist.model, &[(col, false)], None, &t4_dist.quad);
            assert!(
                (est_p - exact_p).abs() <= tol,
                "cell {m} col {col}: est={est_p:.4} exact={exact_p:.4} diff={:.4} > tol={tol:.4}",
                (est_p - exact_p).abs()
            );
        }
    }

    // 3. Compare on multi-way conjunctions AND skewed thresholded SUM(Y | col_3 & col_4)
    let queries = vec![
        QuerySpec { id: 0, name: "3way_corr".into(), group: "3way".into(), predicates: vec![(3, false), (4, false), (7, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 1, name: "3way_corr2".into(), group: "3way".into(), predicates: vec![(3, false), (5, false), (10, false)], target_idx: None, weight: 1.0 },
        QuerySpec { id: 2, name: "sum_skew_mult_tail".into(), group: "sum".into(), predicates: vec![(3, false), (6, false)], target_idx: Some(0), weight: 1.0 },
        QuerySpec { id: 3, name: "sum_skew_3way".into(), group: "sum".into(), predicates: vec![(3, false), (4, false), (7, false)], target_idx: Some(0), weight: 1.0 },
    ];
    let exact = evaluate_exact_batch(&table, &queries);

    let err_t1_3w = (tier1_conjunction_interval(&ct1, &queries[0].predicates).estimate - exact[0]).abs();
    let err_m0_3w = (t4_mean_only.evaluate_query(&queries[0].predicates, None) - exact[0]).abs();
    let err_t4_3w = (t4_dist.evaluate_query(&queries[0].predicates, None) - exact[0]).abs();

    let err_t1_sum = (tier1_target_conjunction_interval(&ct1, 0, &queries[2].predicates).estimate - exact[2]).abs();
    let err_m0_sum = (t4_mean_only.evaluate_query(&queries[2].predicates, Some(0)) - exact[2]).abs();
    let err_t3_sum = (t3a.evaluate_query(&queries[2].predicates, Some(0)) - exact[2]).abs();
    let err_t4_sum = (t4_dist.evaluate_query(&queries[2].predicates, Some(0)) - exact[2]).abs();

    eprintln!(
        "3way_corr exact={:.4} | T1_err={:.4} T4_mean_only_err={:.4} T4_dist_err={:.4}",
        exact[0], err_t1_3w, err_m0_3w, err_t4_3w
    );
    eprintln!(
        "sum_skew_tail exact={:.4} | T1_err={:.4} T4_mean_only_err={:.4} T3A_err={:.4} T4_dist_err={:.4}",
        exact[2], err_t1_sum, err_m0_sum, err_t3_sum, err_t4_sum
    );

    // Distribution aggregation (z_bar, L_m) must strongly beat BOTH Tier 1 AND mean-only D(z_bar)!
    assert!(
        err_t4_3w < 0.35 * err_t1_3w && err_t4_3w < 0.35 * err_m0_3w,
        "Tier 4 distribution should beat T1 and mean-only on 3-way: t4={err_t4_3w:.4} t1={err_t1_3w:.4} m0={err_m0_3w:.4}"
    );
    assert!(
        err_t4_sum < 0.35 * err_t1_sum && err_t4_sum < 0.35 * err_m0_sum,
        "Tier 4 distribution should beat T1 and mean-only on skewed SUM: t4={err_t4_sum:.4} t1={err_t1_sum:.4} m0={err_m0_sum:.4}"
    );
    // Nonlinear softplus head should also beat linear-Gaussian Tier 3A on the heavy right tail!
    assert!(
        err_t4_sum < err_t3_sum,
        "Tier 4 nonlinear target head should beat linear-Gaussian T3A on skewed tail: t4={err_t4_sum:.4} t3a={err_t3_sum:.4}"
    );
}

#[test]
fn tier4_bottleneck_solves_pure_3way_xor_where_gaussian_gp_cannot() {
    // Pure 3-way parity/XOR dataset generated by 2 latent independent bits + redundant noisy copies:
    // col 0 = b0, col 1 = b1, col 2 = b0 ^ b1; cols 3..8 = noisy copies of b0; cols 9..14 = noisy copies of b1.
    // All pairwise covariances among (0, 1, 2) are 0 -> Tier 1, Tier 2, and Tier 3A Probit GP ALL give 0.125 for E[X0 X1 X2],
    // while true E[X0 X1 X2] = 0.000!
    // A 2D nonlinear latent bottleneck encodes (b0, b1) into R^2 and decodes X2 = XOR(z0, z1) nonlinearly.
    let n = 4_000usize;
    let c = 15usize;
    let wpr = 1usize;
    let mut words = vec![0u64; n];
    let mut rng = ChaCha8Rng::seed_from_u64(999);

    for r in 0..n {
        let b0 = rng.gen_bool(0.5);
        let b1 = rng.gen_bool(0.5);
        let b2 = b0 ^ b1;
        let mut w = 0u64;
        if b0 { w |= 1 << 0; }
        if b1 { w |= 1 << 1; }
        if b2 { w |= 1 << 2; }
        for col in 3..9 {
            if rng.gen_bool(if b0 { 0.9 } else { 0.1 }) { w |= 1 << col; }
        }
        for col in 9..15 {
            if rng.gen_bool(if b1 { 0.9 } else { 0.1 }) { w |= 1 << col; }
        }
        words[r] = w;
    }

    let table = BitTable {
        name: "pure_xor_2d_manifold".into(),
        num_rows: n,
        num_cols: c,
        words_per_row: wpr,
        words,
        subsets: vec![SubsetMeta { id: 0, name: "all".into(), description: "all".into(), col_start: 0, col_end: c }],
        columns: (0..c).map(|id| ColumnMeta { id, name: format!("x{id}"), subset_id: 0, raw_attribute: format!("x{id}"), raw_value: "1".into() }).collect(),
        excluded_identifiers: vec![],
        target_meta: vec![],
        targets: vec![],
    };

    let cell_members: Vec<Vec<usize>> = (0..10)
        .map(|m| (m * 400..(m + 1) * 400).collect())
        .collect();

    let t3a = LatentGaussianCellTable::build_from_partition(
        &table, "t3a", 100, &cell_members, QuantMode::DyadicBits(8), 4, 16
    ).unwrap();

    let cfg = DiffusionLatentConfig {
        latent_dim: 2,
        hidden_dim: 24,
        target_hidden_dim: 8,
        cov_rank: 2,
        quad_pairs: 24,
        train_steps: 500,
        batch_size: 256,
        learning_rate: 1e-2,
        latent_noise_std: 0.10,
        target_loss_weight: 1.0,
        override_eps: None,
        seed: 2026,
    };
    let model = DiffusionLatentModel::train(&table, &cfg);
    let sketch = model.encode_table(&table);
    let t4 = DiffusionLatentCellTable::build_from_encoded(
        &table, model, &sketch, "t4-xor", 100, &cell_members, 2, 24, None
    ).unwrap();

    let p_t3a = t3a.evaluate_query(&[(0, false), (1, false), (2, false)], None);
    let p_t4 = t4.evaluate_query(&[(0, false), (1, false), (2, false)], None);
    eprintln!("Pure 3-way XOR E[X0 X1 X2]: exact=0.0000 | Tier 3A Probit GP={p_t3a:.4} | Tier 4 Diffusion-Latent={p_t4:.4}");

    // Tier 3A Probit GP is stuck near 0.125; Tier 4 nonlinear inverse slashes it below 0.05 (< 0.45x of Tier 3A)!
    assert!(p_t3a > 0.09, "Expected Tier 3A Probit GP near 0.125 on XOR, got {p_t3a:.4}");
    assert!(
        p_t4 < 0.05 && p_t4 < 0.45 * p_t3a,
        "Expected Tier 4 nonlinear decoder < 0.05 and < 0.45*T3A on XOR, got t4={p_t4:.4} t3a={p_t3a:.4}"
    );
}
