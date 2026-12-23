use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bounds::{tier1_conjunction_interval, tier1_target_conjunction_interval};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::gp_cell::{
    GaussianQuadrature, InducingGpCellTable, InducingGpConfig, LatentGaussianCellTable, norm_cdf,
    norm_inv,
};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{QuerySpec, evaluate_exact_batch};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

#[test]
fn norm_cdf_and_inv_roundtrip_and_symmetry() {
    for &p in &[1e-6, 1e-4, 0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 0.9999, 1.0 - 1e-6] {
        let z = norm_inv(p);
        let p_back = norm_cdf(z);
        assert!(
            (p_back - p).abs() < 1e-6,
            "roundtrip failed for p={p}: z={z}, p_back={p_back}"
        );
    }
    for &x in &[-4.5, -2.0, -0.7, 0.0, 0.7, 2.0, 4.5] {
        assert!((norm_cdf(x) + norm_cdf(-x) - 1.0).abs() < 1e-7);
    }
}

#[test]
fn whitened_quadrature_has_zero_mean_and_identity_covariance() {
    let r = 4;
    let quad = GaussianQuadrature::build(r, 16);
    assert_eq!(quad.num_points, 32);

    let mut mean = vec![0.0; r];
    let mut cov = vec![0.0; r * r];
    for q in 0..quad.num_points {
        let pt = quad.point(q);
        for a in 0..r {
            mean[a] += pt[a];
            for b in 0..r {
                cov[a * r + b] += pt[a] * pt[b];
            }
        }
    }
    for a in 0..r {
        assert!((mean[a] / quad.num_points as f64).abs() < 1e-12);
        for b in 0..r {
            let expected = if a == b { 1.0 } else { 0.0 };
            let actual = cov[a * r + b] / quad.num_points as f64;
            assert!(
                (actual - expected).abs() < 1e-10,
                "cov[{a},{b}]={actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn tier3a_and_tier3b_gp_improve_3way_4way_and_sum_and_compress_along_c() {
    let table = generate_population(&SynthConfig {
        num_rows: 4_000,
        num_cols: 64,
        seed: 202601,
        latent_rank: 6,
        noise_scale: 0.30,
        atg_triple_states: 8,
        high_rank_noise_cols: 4,
    });
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 17);
    // Coarse cells (k_min = 400 -> ~7 cells) leave substantial within-cell multi-way covariance
    // so Tier 3A/3B GP improvements over Tier 1 independence are clearly measurable.
    let part = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 400,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let qmode = QuantMode::DyadicBits(8);
    let ct1 = CellTable::build_from_partition(
        &table,
        "t1",
        400,
        &part.cells,
        qmode,
        Tier2Config::default(),
    )
    .unwrap();
    let t3a = LatentGaussianCellTable::build_from_partition(
        &table,
        "t3a",
        400,
        &part.cells,
        qmode,
        4,
        16,
    )
    .unwrap();
    let t3b = InducingGpCellTable::from_latent_gp(
        &t3a,
        InducingGpConfig {
            num_inducing_means: 16,
            num_inducing_cov: 16,
            gp_ridge: 1e-4,
            override_eps: Some(0.04),
        },
    );

    // 1. Check Tier 3B entrywise override guarantee and C-dimension compression (at realistic cell counts,
    //    check per-cell bytes: inducing cell bytes < full Tier 3A cell bytes).
    assert!(
        t3b.mean_recon_max_abs <= 0.04 + 1.0 / 255.0 + 1e-6,
        "Tier 3B max mean recon error {} exceeded override_eps=0.04",
        t3b.mean_recon_max_abs
    );
    let t3a_per_cell = t3a.total_compressed_bytes() / t3a.cells.len();
    let t3b_per_cell = t3b
        .cells
        .iter()
        .map(|c| {
            8 + c.inducing_means_q.len()
                + c.cov_core_scales.len() * 4
                + c.cov_core_i8.len()
                + c.overrides.len() * 3
                + c.target_means.len() * 4
                + c.target_loadings.len() * 4
        })
        .sum::<usize>()
        / t3b.cells.len();
    assert!(
        t3b_per_cell < t3a_per_cell,
        "Inducing-Point GP per-cell bytes ({t3b_per_cell}) should be strictly smaller than Tier 3A ({t3a_per_cell})"
    );

    // 2. Build 1-way, 3-way, 4-way, and SUM(target) queries across correlated attitude/purchase columns.
    let means = table.col_means();
    let active: Vec<usize> = means
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (0.15..=0.85).contains(&p))
        .map(|(c, _)| c)
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(999);
    let mut q3 = Vec::new();
    let mut q4 = Vec::new();
    let mut qsum = Vec::new();
    for i in 0..80 {
        let mut cols = Vec::new();
        while cols.len() < 3 {
            let c = active[rng.gen_range(0..active.len())];
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        q3.push(QuerySpec {
            id: i,
            name: format!("q3_{i}"),
            group: "3way".into(),
            predicates: cols.iter().map(|&c| (c, false)).collect(),
            target_idx: None,
            weight: 1.0,
        });
        qsum.push(QuerySpec {
            id: i,
            name: format!("qsum_{i}"),
            group: "sum".into(),
            predicates: cols.iter().take(2).map(|&c| (c, false)).collect(),
            target_idx: Some(0),
            weight: 1.0,
        });
        let mut c4 = cols;
        while c4.len() < 4 {
            let c = active[rng.gen_range(0..active.len())];
            if !c4.contains(&c) {
                c4.push(c);
            }
        }
        q4.push(QuerySpec {
            id: i,
            name: format!("q4_{i}"),
            group: "4way".into(),
            predicates: c4.iter().map(|&c| (c, false)).collect(),
            target_idx: None,
            weight: 1.0,
        });
    }

    let ex3 = evaluate_exact_batch(&table, &q3);
    let ex4 = evaluate_exact_batch(&table, &q4);
    let exs = evaluate_exact_batch(&table, &qsum);

    // Check Mixture-of-GPs exact linearity on q3[0]: sum_m w_m E_m[q] == evaluate_query(q).
    let mix_direct = t3a.evaluate_query(&q3[0].predicates, None);
    let mix_manual: f64 = t3a
        .cells
        .iter()
        .map(|cell| {
            (cell.count as f64 / table.num_rows as f64)
                * cell.eval_query(table.num_cols, &q3[0].predicates, None, &t3a.quad)
        })
        .sum();
    assert!((mix_direct - mix_manual).abs() < 1e-12);

    let mut t1_e3 = 0.0;
    let mut t3a_e3 = 0.0;
    let mut t3b_e3 = 0.0;
    for (i, q) in q3.iter().enumerate() {
        t1_e3 += (tier1_conjunction_interval(&ct1, &q.predicates).estimate - ex3[i]).abs();
        t3a_e3 += (t3a.evaluate_query(&q.predicates, None) - ex3[i]).abs();
        t3b_e3 += (t3b.evaluate_query(&q.predicates, None) - ex3[i]).abs();
    }
    let mut t1_e4 = 0.0;
    let mut t3a_e4 = 0.0;
    for (i, q) in q4.iter().enumerate() {
        t1_e4 += (tier1_conjunction_interval(&ct1, &q.predicates).estimate - ex4[i]).abs();
        t3a_e4 += (t3a.evaluate_query(&q.predicates, None) - ex4[i]).abs();
    }
    let mut t1_es = 0.0;
    let mut t3a_es = 0.0;
    for (i, q) in qsum.iter().enumerate() {
        t1_es += (tier1_target_conjunction_interval(&ct1, 0, &q.predicates).estimate - exs[i]).abs();
        t3a_es += (t3a.evaluate_query(&q.predicates, Some(0)) - exs[i]).abs();
    }

    assert!(
        t3a_e3 < 0.75 * t1_e3,
        "Tier 3A 3-way error ({:.5}) should substantially beat Tier 1 ({:.5})",
        t3a_e3 / 80.0,
        t1_e3 / 80.0
    );
    assert!(
        t3b_e3 < t1_e3,
        "Tier 3B inducing GP 3-way error ({:.5}) should beat Tier 1 ({:.5})",
        t3b_e3 / 80.0,
        t1_e3 / 80.0
    );
    assert!(
        t3a_e4 < 0.75 * t1_e4,
        "Tier 3A 4-way error ({:.5}) should substantially beat Tier 1 ({:.5})",
        t3a_e4 / 80.0,
        t1_e4 / 80.0
    );
    assert!(
        t3a_es < 0.80 * t1_es,
        "Tier 3A SUM(target) error ({:.5}) should beat Tier 1 ({:.5})",
        t3a_es / 80.0,
        t1_es / 80.0
    );
}
