use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::bounds::compute_global_certificate;
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{QuerySpec, evaluate_exact_batch, evaluate_queries_against_cells};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

#[test]
fn deterministic_bounds_zero_violations_exhaustively() {
    let n = 2_000usize;
    let c = 32usize;
    let table = generate_population(&SynthConfig {
        num_rows: n,
        num_cols: c,
        seed: 777,
        latent_rank: 6,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 4,
    });
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 13);

    // Build exhaustive 1-way (32), exhaustive 2-way (496 positive + 200 mixed negation),
    // 400 3-way, 150 4-way, and 60 AVG(target) queries.
    let mut queries = Vec::new();
    let mut qid = 0usize;
    for j in 0..c {
        queries.push(QuerySpec {
            id: qid,
            name: format!("1way_{j}"),
            group: "1-way".to_string(),
            predicates: vec![(j, false)],
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }
    for a in 0..c {
        for b in (a + 1)..c {
            queries.push(QuerySpec {
                id: qid,
                name: format!("2way_{a}_{b}"),
                group: "2-way".to_string(),
                predicates: vec![(a, false), (b, false)],
                target_idx: None,
                weight: 1.0,
            });
            qid += 1;
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(888);
    for idx in 0..200 {
        let a = rng.gen_range(0..c);
        let mut b = rng.gen_range(0..c);
        while b == a {
            b = rng.gen_range(0..c);
        }
        queries.push(QuerySpec {
            id: qid,
            name: format!("2way_neg_{idx}"),
            group: "2-way-neg".to_string(),
            predicates: vec![(a, idx % 2 == 0), (b, idx % 3 == 0)],
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }
    for idx in 0..400 {
        let mut cols = Vec::new();
        while cols.len() < 3 {
            let x = rng.gen_range(0..c);
            if !cols.contains(&x) {
                cols.push(x);
            }
        }
        queries.push(QuerySpec {
            id: qid,
            name: format!("3way_{idx}"),
            group: "3-way".to_string(),
            predicates: cols.into_iter().map(|x| (x, rng.gen_bool(0.2))).collect(),
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }
    for idx in 0..150 {
        let mut cols = Vec::new();
        while cols.len() < 4 {
            let x = rng.gen_range(0..c);
            if !cols.contains(&x) {
                cols.push(x);
            }
        }
        queries.push(QuerySpec {
            id: qid,
            name: format!("4way_{idx}"),
            group: "4-way".to_string(),
            predicates: cols.into_iter().map(|x| (x, rng.gen_bool(0.15))).collect(),
            target_idx: None,
            weight: 1.0,
        });
        qid += 1;
    }
    for idx in 0..60 {
        let a = rng.gen_range(0..c);
        let mut b = rng.gen_range(0..c);
        while b == a {
            b = rng.gen_range(0..c);
        }
        queries.push(QuerySpec {
            id: qid,
            name: format!("avg_{idx}"),
            group: "avg-target".to_string(),
            predicates: vec![(a, false), (b, idx % 3 == 0)],
            target_idx: Some(idx % 2),
            weight: 1.0,
        });
        qid += 1;
    }

    let exact = evaluate_exact_batch(&table, &queries);

    // Test 4 regimes: Exact Tier 1, 8-bit Tier 1, 8-bit Tier 2 (small cells <=260),
    // and 8-bit Tier 2 (large cells >260 exercising subspace projection path).
    let configs = [
        ("exact_t1_k100", 100usize, QuantMode::ExactF32, Tier2Config::default()),
        ("q8_t1_k100", 100, QuantMode::DyadicBits(8), Tier2Config::default()),
        (
            "q8_t2_r4_k100",
            100,
            QuantMode::DyadicBits(8),
            Tier2Config {
                max_rank: 4,
                spectral_trigger: 0.0,
            },
        ),
        (
            "q8_t2_r4_k350_large",
            350,
            QuantMode::DyadicBits(8),
            Tier2Config {
                max_rank: 4,
                spectral_trigger: 0.0,
            },
        ),
    ];

    for (name, k_min, qmode, t2_cfg) in configs {
        let part = partition_doob_tree(
            &sketch,
            DoobTreeConfig {
                k_min,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        let ct = CellTable::build_from_partition(&table, name, k_min, &part.cells, qmode, t2_cfg)
            .expect("build cells");
        let cert = compute_global_certificate(&ct);

        if qmode == QuantMode::ExactF32 {
            assert!(
                cert.doob_conservation_err < 1e-6,
                "{name}: Doob variance conservation err {} too large",
                cert.doob_conservation_err
            );
        }

        let res = evaluate_queries_against_cells(&table, &ct, &queries, Some(&exact));
        let tol = 1e-6f64;

        for r in &res {
            assert!(
                r.tier1_interval_sound,
                "{name}: Tier 1 interval violated on {} (exact={}, est={}, bound={})",
                r.name, r.exact_val, r.tier1_est, r.tier1_cert_bound
            );
            assert!(
                r.tier1_abs_err <= r.tier1_cert_bound + tol,
                "{name}: Tier 1 abs bound violated on {}: {} > {}",
                r.name, r.tier1_abs_err, r.tier1_cert_bound
            );
            match r.group.as_str() {
                "1-way" => assert!(
                    r.tier1_abs_err <= cert.tier1_1way_bound + tol,
                    "{name}: Theorem 1 violated on {}: {} > {}",
                    r.name, r.tier1_abs_err, cert.tier1_1way_bound
                ),
                "2-way" | "2-way-neg" => {
                    assert!(
                        r.tier1_abs_err <= cert.tier1_universal_2way_bound + tol,
                        "{name}: Theorem 2 universal 2-way violated on {}: {} > {}",
                        r.name, r.tier1_abs_err, cert.tier1_universal_2way_bound
                    );
                    if let (Some(t2_err), Some(t2_ok), Some(t2_b)) =
                        (r.tier2_abs_err, r.tier2_interval_sound, r.tier2_cert_bound)
                    {
                        assert!(
                            t2_ok,
                            "{name}: Tier 2 interval violated on {} (err={}, bound={})",
                            r.name, t2_err, t2_b
                        );
                        if let Some(u2) = cert.tier2_universal_2way_bound {
                            assert!(
                                t2_err <= u2 + tol,
                                "{name}: Theorem 3 universal Tier 2 violated on {}: {} > {}",
                                r.name, t2_err, u2
                            );
                        }
                    }
                }
                "3-way" => assert!(
                    r.tier1_abs_err <= cert.tier1_universal_3way_bound + tol,
                    "{name}: Theorem 2 universal 3-way violated on {}: {} > {}",
                    r.name, r.tier1_abs_err, cert.tier1_universal_3way_bound
                ),
                "4-way" => assert!(
                    r.tier1_abs_err <= cert.tier1_universal_4way_bound + tol,
                    "{name}: Theorem 2 universal 4-way violated on {}: {} > {}",
                    r.name, r.tier1_abs_err, cert.tier1_universal_4way_bound
                ),
                _ => {}
            }
        }

        // Verify Theorem 3 bilinear spectral norm bound directly on 20 random unit vector pairs (u, v).
        if let Some(spec_ub) = cert.tier2_bilinear_spectral_ub {
            // Compute exact second moment M2 = (1/N) X^T X and Tier 2 approximation M2_hat.
            let mut m2_exact = vec![0.0f64; c * c];
            for row in 0..n {
                for a in 0..c {
                    if !table.get_bit(row, a) {
                        continue;
                    }
                    for b in a..c {
                        if table.get_bit(row, b) {
                            m2_exact[a * c + b] += 1.0;
                        }
                    }
                }
            }
            for a in 0..c {
                for b in a..c {
                    m2_exact[a * c + b] /= n as f64;
                    m2_exact[b * c + a] = m2_exact[a * c + b];
                }
            }
            let mut m2_hat = vec![0.0f64; c * c];
            for cell in &ct.cells {
                let w = cell.count as f64 / n as f64;
                for a in 0..c {
                    let pa = cell.means[a] as f64;
                    for b in a..c {
                        let pb = cell.means[b] as f64;
                        let cov = cell
                            .tier2
                            .as_ref()
                            .map(|t2| t2.cov_approx(c, a, b))
                            .unwrap_or(0.0);
                        let val = if a == b { pa } else { pa * pb + cov };
                        m2_hat[a * c + b] += w * val;
                    }
                }
            }
            for a in 0..c {
                for b in (a + 1)..c {
                    m2_hat[b * c + a] = m2_hat[a * c + b];
                }
            }

            // Test 20 random unit vectors u, v: |u^T (M2 - M2_hat) v| <= spec_ub + O(c * dq) for quantized means.
            // Use ExactF32 check or account for off-diagonal Frobenius mean quantization slack sqrt(c^2) * 2 * dq.
            let dq = qmode.max_entry_error();
            let bilinear_mean_quant_slack = (c as f64) * 2.0 * dq;
            for _ in 0..20 {
                let mut u: Vec<f64> = (0..c).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let mut v: Vec<f64> = (0..c).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let nu = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in &mut u {
                    *x /= nu;
                }
                for x in &mut v {
                    *x /= nv;
                }
                let mut diff = 0.0f64;
                for a in 0..c {
                    for b in 0..c {
                        diff += u[a] * (m2_exact[a * c + b] - m2_hat[a * c + b]) * v[b];
                    }
                }
                assert!(
                    diff.abs() <= spec_ub + bilinear_mean_quant_slack + 1e-4,
                    "{name}: bilinear error {} exceeded spectral bound {} + quant {}",
                    diff.abs(),
                    spec_ub,
                    bilinear_mean_quant_slack
                );
            }
        }
    }
}
