use cellpack::audit::{audit_mean_error_ucb, audit_query_exceedance};
use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::partition::{DoobTreeConfig, partition_doob_tree};
use cellpack::query::{build_standard_eval_suite, evaluate_queries_against_cells};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

#[test]
fn rvcs_martingale_audit_accepts_accurate_and_rejects_coarse_cells() {
    let table = generate_population(&SynthConfig {
        num_rows: 3_000,
        num_cols: 64,
        seed: 909,
        latent_rank: 6,
        noise_scale: 0.35,
        atg_triple_states: 8,
        high_rank_noise_cols: 4,
    });
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 17);
    let suite = build_standard_eval_suite(&table, 17);

    // Fine cells (k_min = 100) should easily pass eps=0.05 with violation tolerance 5% at alpha=5%.
    let fine = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let ct_fine = CellTable::build_from_partition(
        &table,
        "fine",
        100,
        &fine.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let res_fine = evaluate_queries_against_cells(&table, &ct_fine, &suite, None);
    let accept_rep = audit_query_exceedance(&res_fine, false, 0.05, 5, 100, 5, 100).unwrap();
    assert!(
        accept_rep.accepted_at.is_some(),
        "fine cells should be accepted by rvcs RiskTest: {:?}",
        accept_rep
    );
    let ucb = audit_mean_error_ucb(&res_fine, false, 0.05);
    assert!(
        ucb.anytime_valid_mean_ucb >= ucb.empirical_mean_error,
        "anytime-valid UCB ({}) must be >= empirical mean ({})",
        ucb.anytime_valid_mean_ucb,
        ucb.empirical_mean_error
    );
    assert!(
        ucb.anytime_valid_mean_ucb < 0.05,
        "anytime-valid UCB ({}) should be reasonably tight (< 0.05)",
        ucb.anytime_valid_mean_ucb
    );

    // Coarse single-cell table audited against ultra-strict eps=0.001 should reject early with witnesses!
    let coarse = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 3_000,
            max_cells: Some(1),
            target_sketch_mse: None,
        },
    );
    let ct_coarse = CellTable::build_from_partition(
        &table,
        "coarse",
        3_000,
        &coarse.cells,
        QuantMode::ExactF32,
        Tier2Config::default(),
    )
    .unwrap();
    let res_coarse = evaluate_queries_against_cells(&table, &ct_coarse, &suite, None);
    let reject_rep = audit_query_exceedance(&res_coarse, false, 0.001, 5, 100, 5, 100).unwrap();
    assert!(
        reject_rep.rejected_at.is_some(),
        "coarse 1-cell table should be rejected at eps=0.001: {:?}",
        reject_rep
    );
    assert!(
        !reject_rep.witness_query_names.is_empty(),
        "rejection should record witness query names"
    );
}
