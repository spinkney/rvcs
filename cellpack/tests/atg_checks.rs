use cellpack::atg::{analyze_table_atg, atg_robust_cut_rank_lb, gaussian_cut_integral};
use cellpack::synth::{SynthConfig, generate_population, generate_triple_shared_index_table};

#[test]
fn atg_equilateral_triangle_half_perimeter_is_three_halves_log_d() {
    // Place 3 subsets at vertices of a unit equilateral triangle and share a d=16 index (4 bits).
    // ATG Theorem 1.1 / Theorem 16.1 predicts H = Delta(triangle) * log2(d) = (3/2) * 4 = 6.0 bits!
    let pts = [
        (0.0f64, 0.0f64),
        (1.0f64, 0.0f64),
        (0.5f64, (3.0f64).sqrt() * 0.5),
    ];
    let d = 16.0f64;
    let h = gaussian_cut_integral(&pts, |_mask| d, 25_000, 12345);
    let expected = 1.5 * d.log2();
    assert!(
        (h - expected).abs() < 0.08,
        "Gaussian cut integral on unit equilateral triangle: got {h:.4}, expected {expected:.4}"
    );
}

#[test]
fn atg_exact_cut_rank_on_triple_shared_index_table() {
    let d = 16usize;
    let table = generate_triple_shared_index_table(d, 20);
    let rep = analyze_table_atg(&table, &[10, 50, 100], None, 42);
    assert_eq!(rep.num_subsets, 3);
    assert_eq!(rep.cuts.len(), 3);
    // Centered cross-covariance of a d-state uniform diagonal code has exact rank d - 1 = 15 on every cut.
    for cut in &rep.cuts {
        assert_eq!(
            cut.exact_rank,
            d - 1,
            "expected centered cut rank {} on triple shared index, got {}",
            d - 1,
            cut.exact_rank
        );
    }
    // Check Theorem 2.1 formula monotonicity and exact value at eps=0 (pure modular/dyadic).
    let lb_exact = atg_robust_cut_rank_lb(16.0, 0.0, 8, 64);
    assert!((lb_exact - 16.0 * (64.0 / 72.0)).abs() < 1e-9);
    let lb_noisy = atg_robust_cut_rank_lb(16.0, 0.1, 8, 64);
    assert!(lb_noisy < lb_exact && lb_noisy > 0.0);
}

#[test]
fn atg_eckart_young_floor_monotone_in_kmin() {
    let table = generate_population(&SynthConfig {
        num_rows: 1_000,
        num_cols: 64,
        seed: 77,
        latent_rank: 8,
        noise_scale: 0.45,
        atg_triple_states: 8,
        high_rank_noise_cols: 8,
    });
    let k_mins = [50usize, 100, 250, 500];
    let rep = analyze_table_atg(&table, &k_mins, None, 77);
    assert!(!rep.cuts.is_empty());
    for cut in &rep.cuts {
        let floors: Vec<f64> = cut.rel_frob_floor_by_kmin.iter().map(|x| x.2).collect();
        for w in floors.windows(2) {
            assert!(
                w[1] + 1e-12 >= w[0],
                "Eckart-Young floor should be non-decreasing in k_min: {:?}",
                floors
            );
        }
    }
}
