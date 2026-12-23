use cellpack::partition::{DoobTreeConfig, OtAvgConfig, partition_doob_tree, partition_ot_avg};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

#[test]
fn ot_avg_improves_over_doob_tree_with_valid_duality_gap() {
    let table = generate_population(&SynthConfig {
        num_rows: 2_500,
        num_cols: 64,
        seed: 4242,
        latent_rank: 8,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 8,
    });
    let sketch = compute_weighted_pca_sketch(&table, 24, None, 2, 19);

    let dt = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let ot = partition_ot_avg(
        &sketch,
        OtAvgConfig {
            k_min: 100,
            max_cells: Some(dt.cells.len()),
            lloyd_iters: 5,
            dual_iters: 20,
            seed: 19,
        },
    );

    assert_eq!(ot.cells.len(), dt.cells.len());
    assert!(
        ot.diagnostics.sketch_primal_sse < dt.diagnostics.sketch_primal_sse,
        "ot-avg SSE ({}) should strictly beat doob-tree warm start ({})",
        ot.diagnostics.sketch_primal_sse,
        dt.diagnostics.sketch_primal_sse
    );

    let dual_lb = ot.diagnostics.sketch_dual_lb.expect("dual lower bound");
    let gap_abs = ot.diagnostics.duality_gap_abs.expect("duality gap abs");
    let gap_rel = ot.diagnostics.duality_gap_rel.expect("duality gap rel");
    assert!(dual_lb > 0.0, "dual lower bound should be positive");
    assert!(gap_abs >= 0.0, "duality gap must be nonnegative");
    assert!(
        gap_rel < 0.08,
        "relative LP duality gap {:.4} should be tight (< 8%)",
        gap_rel
    );
}
