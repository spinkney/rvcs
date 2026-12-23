use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cellpack::atg::analyze_table_atg;
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::simplex_bounds::{
    analyze_simplex_multiway_bounds, evaluate_partition_kway_error,
    extract_kway_joint_from_subsets, greedy_max_weight_codim1_code,
    greedy_max_weight_kway_matching, parity_simplex_bounds, phi_alpha_vertex_overlap,
    simplex_linf_lower_bound, simplex_tv_lower_bounds, verify_uniform_diagonal_tightness,
};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{
    SynthConfig, generate_kway_parity_table, generate_nonuniform_kway_diagonal_table,
    generate_population,
};

/// Sample a random w_min-bounded simplex CP mixture hat{P} = sum_m w_m bigotimes_s mu_{m,s}
/// and compute exact TV(P, hat{P}), L_inf(P, hat{P}), and relative Frobenius error on {0,1}^K or [d]^K.
fn random_simplex_cp_errors(
    rng: &mut ChaCha8Rng,
    k_modes: usize,
    alphabets: &[usize],
    entries: &[(Vec<usize>, f64)],
    w_min: f64,
    biased_spiky: bool,
) -> (f64, f64, f64) {
    let max_m = ((1.0 / w_min + 1e-12).floor() as usize).max(1);
    let m = rng.gen_range(1..=max_m);
    // Construct valid weights w_m >= w_min summing to 1: w_m = w_min + slack_m.
    let slack = (1.0 - (m as f64) * w_min).max(0.0);
    let mut raw: Vec<f64> = (0..m).map(|_| rng.gen_range(0.01f64..1.0)).collect();
    let s: f64 = raw.iter().sum();
    let weights: Vec<f64> = raw.drain(..).map(|v| w_min + slack * (v / s)).collect();

    // Build factor marginals mu_{m, s} in Delta(Omega_s).
    let mut factors: Vec<Vec<Vec<f64>>> = Vec::with_capacity(m);
    for _ in 0..m {
        let mut cell_f = Vec::with_capacity(k_modes);
        // Optionally concentrate near a randomly selected support tuple (adversarial test!).
        let anchor = if biased_spiky && !entries.is_empty() && rng.gen_bool(0.7) {
            Some(&entries[rng.gen_range(0..entries.len())].0)
        } else {
            None
        };
        let conc = rng.gen_range(0.0f64..1.0);
        for s_idx in 0..k_modes {
            let d = alphabets[s_idx];
            let mut v = vec![0.0f64; d];
            if let Some(anc) = anchor {
                for j in 0..d {
                    v[j] = if j == anc[s_idx] {
                        conc + rng.gen_range(0.0..0.2)
                    } else {
                        (1.0 - conc) * rng.gen_range(0.0..1.0) / (d as f64)
                    };
                }
            } else {
                for j in 0..d {
                    let u: f64 = rng.gen_range(0.001..1.0);
                    v[j] = u.powf(rng.gen_range(0.5..4.0));
                }
            }
            let sum_v: f64 = v.iter().sum();
            for x in &mut v {
                *x /= sum_v;
            }
            cell_f.push(v);
        }
        factors.push(cell_f);
    }

    // Exact TV(P, hat{P}) = sum_{x in supp(P)} (P(x) - hat{P}(x))_+
    let mut tv = 0.0f64;
    let mut linf = 0.0f64;
    let mut p_norm_sq = 0.0f64;
    let mut inner = 0.0f64;
    for (tup, p_true_ref) in entries {
        let p_true = *p_true_ref;
        p_norm_sq += p_true * p_true;
        let mut p_hat = 0.0f64;
        for c in 0..m {
            let mut prod = weights[c];
            for s_idx in 0..k_modes {
                prod *= factors[c][s_idx][tup[s_idx]];
            }
            p_hat += prod;
        }
        inner += p_true * p_hat;
        if p_true > p_hat {
            tv += p_true - p_hat;
        }
        let d_abs = (p_true - p_hat).abs();
        if d_abs > linf {
            linf = d_abs;
        }
    }

    // Exact ||hat{P}||_F^2 = sum_{a,b} w_a w_b prod_s <mu_{a,s}, mu_{b,s}> (no need to enumerate Omega!).
    let mut phat_norm_sq = 0.0f64;
    for a in 0..m {
        for b in 0..m {
            let mut dot_prod = weights[a] * weights[b];
            for s_idx in 0..k_modes {
                let mut dot = 0.0f64;
                for j in 0..alphabets[s_idx] {
                    dot += factors[a][s_idx][j] * factors[b][s_idx][j];
                }
                dot_prod *= dot;
            }
            phat_norm_sq += dot_prod;
        }
    }
    let frob_sq = (p_norm_sq - 2.0 * inner + phat_norm_sq).max(0.0);
    let rel_frob = (frob_sq / p_norm_sq.max(1e-15)).sqrt();
    (tv, linf, rel_frob)
}

#[test]
fn theorem1_uniform_diagonal_exact_tightness_and_monotonicity_in_k() {
    // On uniform D_{1..K}(d) with r = d * w_min >= 1 and exact integer M = 1 / w_min,
    // our constructive simplex packing achieves TV == 1 - phi_{1/K}(r) to machine precision!
    for &(k_modes, d, w_min) in &[
        (2usize, 100usize, 0.02f64), // r = 2, M = 50
        (3, 100, 0.02),              // r = 2, M = 50
        (4, 100, 0.02),              // r = 2, M = 50
        (3, 120, 0.05),              // r = 6, M = 20
        (3, 160, 0.05),              // r = 8 = 2^3, M = 20 -> phi_1/3(8) = 2/8 = 0.25 exact!
        (4, 240, 0.05),              // r = 12, M = 20
    ] {
        let (achieved_tv, lb_tv) = verify_uniform_diagonal_tightness(k_modes, d, w_min);
        assert!(
            achieved_tv + 1e-12 >= lb_tv,
            "K={k_modes} d={d} w_min={w_min}: achieved {achieved_tv} < lower bound {lb_tv}"
        );
        assert!(
            (achieved_tv - lb_tv).abs() < 1e-11,
            "K={k_modes} d={d} w_min={w_min}: bound should be tight to equality (achieved={achieved_tv:.8}, lb={lb_tv:.8})"
        );
    }

    // Strict monotonicity in K >= 2: at fixed r = 3, TV lower bound strictly increases with K!
    let tv_k2 = 1.0 - phi_alpha_vertex_overlap(1.0 / 2.0, 3.0);
    let tv_k3 = 1.0 - phi_alpha_vertex_overlap(1.0 / 3.0, 3.0);
    let tv_k4 = 1.0 - phi_alpha_vertex_overlap(1.0 / 4.0, 3.0);
    let tv_k5 = 1.0 - phi_alpha_vertex_overlap(1.0 / 5.0, 3.0);
    assert!(
        tv_k2 < tv_k3 && tv_k3 < tv_k4 && tv_k4 < tv_k5,
        "TV lower bound must strictly sharpen with K: {tv_k2:.4} < {tv_k3:.4} < {tv_k4:.4} < {tv_k5:.4}"
    );
}

#[test]
fn theorem1_nonuniform_subthreshold_separation_where_all_rank_bounds_are_zero() {
    // d = 20 states, N = 1000 rows, k_min = 50 -> w_min = 0.05, max_cells M = 20 == d!
    // Unconstrained CP rank = 20 <= M, ATG cut-rank = 20 <= M, nonnegative CP rank = 20 <= M -> ALL give 0!
    // Yet 15 states have count 10 (p_j = 0.01 < w_min = 0.05), while 5 heavy states have count 170 (p_j = 0.17).
    let mut counts = vec![170usize; 5]; // 850 rows (5 heavy states)
    counts.extend(vec![10usize; 15]); // 150 rows (15 sub-threshold states, total 1000 rows)

    let table3 = generate_nonuniform_kway_diagonal_table(3, &counts);
    let table4 = generate_nonuniform_kway_diagonal_table(4, &counts);
    let rep3 = analyze_simplex_multiway_bounds(&table3, &[vec![0, 1, 2]], &[50], None);
    let rep4 = analyze_simplex_multiway_bounds(&table4, &[vec![0, 1, 2, 3]], &[50], None);

    let b3 = &rep3.tuple_analyses[0].bounds_by_kmin[0];
    let b4 = &rep4.tuple_analyses[0].bounds_by_kmin[0];

    // ATG cut-rank floor MUST be 0.0 because d = 20 <= M = 20!
    assert!(
        b3.atg_max_cut_frob_floor < 1e-12 && b4.atg_max_cut_frob_floor < 1e-12,
        "ATG floor must be 0 when d=20 <= M=20, got {} and {}",
        b3.atg_max_cut_frob_floor,
        b4.atg_max_cut_frob_floor
    );
    // Yet our Theorem 1.1 tail-dilution TV lower bound is strictly positive and sharper at K=4 than K=3!
    // Exact check: P(S_tail)=0.15, p_tail=0.01, w_min=0.05 -> 0.15 * (1 - 0.2^(1 - 1/K))
    let expected3 = 0.15 * (1.0 - 0.2f64.powf(2.0 / 3.0));
    let expected4 = 0.15 * (1.0 - 0.2f64.powf(3.0 / 4.0));
    assert!(
        (b3.tv_lb_tail_dilution - expected3).abs() < 1e-9,
        "K=3 tail dilution expected {expected3:.6}, got {:.6}",
        b3.tv_lb_tail_dilution
    );
    assert!(
        (b4.tv_lb_tail_dilution - expected4).abs() < 1e-9,
        "K=4 tail dilution expected {expected4:.6}, got {:.6}",
        b4.tv_lb_tail_dilution
    );
    assert!(b4.tv_lb_tail_dilution > b3.tv_lb_tail_dilution && b3.tv_lb_tail_dilution > 0.09);

    // Adversarial randomized stress-test: 400 random w_min=0.05 simplex CP mixtures MUST ALL satisfy TV >= lb!
    let dist4 = extract_kway_joint_from_subsets(&table4, &[0, 1, 2, 3], 6);
    let cert4 = greedy_max_weight_kway_matching(&dist4);
    let linf_lb4 = simplex_linf_lower_bound(&dist4, &cert4, 0.05);
    let mut rng = ChaCha8Rng::seed_from_u64(20261222);
    for trial in 0..400 {
        let (tv, linf, _) = random_simplex_cp_errors(
            &mut rng,
            4,
            &dist4.alphabet_sizes,
            &dist4.entries,
            0.05,
            trial % 2 == 0,
        );
        assert!(
            tv + 1e-9 >= b4.tv_lb_best,
            "trial {trial}: TV {tv:.6} violated Theorem 1.1 bound {:.6}",
            b4.tv_lb_best
        );
        assert!(
            linf + 1e-9 >= linf_lb4,
            "trial {trial}: L_inf {linf:.6} violated Theorem 1.1 L_inf bound {linf_lb4:.6}"
        );
    }
}

#[test]
fn theorem1_kway_parity_exponential_separation_vs_atg_and_random_stress_test() {
    for &(k_modes, w_min) in &[(3usize, 0.5f64), (4, 0.25), (4, 0.5), (5, 0.125), (5, 0.25)] {
        let table = generate_kway_parity_table(k_modes, 20);
        let atg = analyze_table_atg(&table, &[table.num_rows / 2], None, 42);
        // Every 2-way centered cross-covariance cut of P_par^(K) has rank 1 (uncentered rank 2)!
        // Because all marginals are uniform 0.5 and pairwise correlations are ZERO for K >= 3,
        // the centered 2-way covariance matrix between ANY two single modes is identically ZERO!
        // Across bipartitions, uncentered tensor cut rank is 2, so M >= 2 has ZERO ATG error floor.
        for cut in &atg.cuts {
            assert!(
                cut.exact_rank <= 2,
                "K={k_modes}: ATG cut exact rank {} exceeded 2!",
                cut.exact_rank
            );
        }

        let rec = parity_simplex_bounds(k_modes, w_min);
        assert_eq!(rec.unconstrained_cp_rank, 2);
        assert_eq!(rec.exact_simplex_rank, 1usize << (k_modes - 1));
        assert!(
            rec.atg_unconstrained_frob_floor == 0.0,
            "ATG floor must be 0 for M={} >= 2",
            rec.max_cells_m
        );
        assert!(
            rec.simplex_tv_lb > 0.25 && rec.simplex_rel_frob_lb > 0.30,
            "K={k_modes} w_min={w_min}: expected strong simplex TV ({:.4}) and Frob ({:.4}) lower bounds",
            rec.simplex_tv_lb,
            rec.simplex_rel_frob_lb
        );

        // Verify codimension-1 greedy code automatically discovers ALL 2^(K-1) even states with tau == 1!
        let sids: Vec<usize> = (0..k_modes).collect();
        let dist = extract_kway_joint_from_subsets(&table, &sids, 2);
        let codim1 = greedy_max_weight_codim1_code(&dist);
        assert_eq!(codim1.witness_size, 1usize << (k_modes - 1));
        assert!((codim1.tau - 1.0).abs() < 1e-12);
        let (_, _, v_lb) = simplex_tv_lower_bounds(&dist, &codim1, w_min);
        assert!((v_lb - rec.cover_codim1_tv_lb).abs() < 1e-12);

        // Stress-test against 300 random w_min-bounded simplex CP mixtures!
        let mut rng = ChaCha8Rng::seed_from_u64(999 + (k_modes as u64) * 31);
        for trial in 0..300 {
            let (tv, _, rel_frob) = random_simplex_cp_errors(
                &mut rng,
                k_modes,
                &dist.alphabet_sizes,
                &dist.entries,
                w_min,
                trial % 2 == 0,
            );
            assert!(
                tv + 1e-9 >= rec.simplex_tv_lb,
                "K={k_modes} w_min={w_min} trial {trial}: TV {tv:.6} < Thm 1.2 lb {:.6}",
                rec.simplex_tv_lb
            );
            assert!(
                tv + 1e-9 >= rec.cover_codim1_tv_lb,
                "K={k_modes} w_min={w_min} trial {trial}: TV {tv:.6} < Thm 1.1 codim1 lb {:.6}",
                rec.cover_codim1_tv_lb
            );
            assert!(
                rel_frob + 1e-7 >= rec.simplex_rel_frob_lb,
                "K={k_modes} w_min={w_min} trial {trial}: rel_frob {rel_frob:.6} < Thm 1.2 lb {:.6}",
                rec.simplex_rel_frob_lb
            );
        }
    }
}

#[test]
fn theorem1_empirical_soundness_against_actual_doob_tree_partitions() {
    let table = generate_population(&SynthConfig {
        num_rows: 4_000,
        num_cols: 96,
        seed: 7777,
        latent_rank: 8,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 8,
    });
    let sids = vec![0usize, 1, 4];
    let dist = extract_kway_joint_from_subsets(&table, &sids, 4);
    let k_mins = [100usize, 250, 500, 1000];
    let rep = analyze_simplex_multiway_bounds(&table, &[sids], &k_mins, None);
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 11);

    for (idx, &km) in k_mins.iter().enumerate() {
        let part = partition_doob_tree(
            &sketch,
            DoobTreeConfig {
                k_min: km,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        let (actual_tv, actual_linf) = evaluate_partition_kway_error(&dist, &part.cells);
        let b = &rep.tuple_analyses[0].bounds_by_kmin[idx];
        assert!(
            actual_tv + 1e-9 >= b.tv_lb_best,
            "k_min={km}: actual partition TV {actual_tv:.6} < Theorem 1.1 lower bound {:.6}",
            b.tv_lb_best
        );
        assert!(
            actual_linf + 1e-9 >= b.linf_lb,
            "k_min={km}: actual partition L_inf {actual_linf:.6} < Theorem 1.1 L_inf bound {:.6}",
            b.linf_lb
        );
    }

    // Verify monotonicity of TV lower bound in k_min.
    let lbs: Vec<f64> = rep.tuple_analyses[0]
        .bounds_by_kmin
        .iter()
        .map(|b| b.tv_lb_best)
        .collect();
    for w in lbs.windows(2) {
        assert!(
            w[1] + 1e-12 >= w[0],
            "TV lower bound must be non-decreasing in k_min: {:?}",
            lbs
        );
    }
}
