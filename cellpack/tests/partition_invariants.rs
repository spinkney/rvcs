use std::collections::HashSet;

use cellpack::cell::{CellTable, QuantMode, Tier2Config};
use cellpack::dataset::BitTable;
use cellpack::partition::{
    CapKCenterConfig, DoobTreeConfig, MinimaxConfig, OtAvgConfig, WorkloadQConfig,
    merge_cells_for_compression, partition_cap_kcenter, partition_doob_tree, partition_minimax_mwu,
    partition_ot_avg, partition_workload_q,
};
use cellpack::query::{build_workload_q_experiment, evaluate_query_responses};
use cellpack::sketch::compute_weighted_pca_sketch;
use cellpack::synth::{SynthConfig, generate_population};

fn assert_valid_partition(cells: &[Vec<usize>], num_rows: usize, k_min: usize, label: &str) {
    assert!(!cells.is_empty(), "{label}: partition must be non-empty");
    let mut seen = HashSet::with_capacity(num_rows);
    for (cid, members) in cells.iter().enumerate() {
        assert!(
            members.len() >= k_min,
            "{label}: cell {cid} has size {} < k_min={k_min}",
            members.len()
        );
        for &r in members {
            assert!(r < num_rows, "{label}: row {r} out of range {num_rows}");
            assert!(seen.insert(r), "{label}: duplicate row {r}");
        }
    }
    assert_eq!(
        seen.len(),
        num_rows,
        "{label}: expected {num_rows} unique rows, got {}",
        seen.len()
    );
}

#[test]
fn all_allocators_preserve_strict_kmin_and_full_coverage() {
    for &(n, k_min) in &[(1037usize, 100usize), (523, 37), (100, 100)] {
        let table = generate_population(&SynthConfig {
            num_rows: n,
            num_cols: 32,
            seed: 101 + n as u64,
            latent_rank: 6,
            noise_scale: 0.4,
            atg_triple_states: 8,
            high_rank_noise_cols: 4,
        });
        let sketch = compute_weighted_pca_sketch(&table, 16, None, 2, 7);

        let dt = partition_doob_tree(
            &sketch,
            DoobTreeConfig {
                k_min,
                max_cells: None,
                target_sketch_mse: None,
            },
        );
        assert_valid_partition(&dt.cells, n, k_min, "doob-tree");

        let ot = partition_ot_avg(
            &sketch,
            OtAvgConfig {
                k_min,
                max_cells: None,
                lloyd_iters: 3,
                dual_iters: 12,
                seed: 7,
            },
        );
        assert_valid_partition(&ot.cells, n, k_min, "ot-avg");

        let mwu = partition_minimax_mwu(
            &table,
            MinimaxConfig {
                k_min,
                max_cells: None,
                mwu_rounds: 3,
                eta: 1.2,
                sketch_dim: 16,
                ot_refine_iters: 0,
                seed: 7,
            },
        );
        assert_valid_partition(&mwu.cells, n, k_min, "minimax-mwu");

        let kc = partition_cap_kcenter(
            &sketch,
            CapKCenterConfig {
                k_min,
                max_cells: None,
                power_p: 4.0,
                outer_iters: 2,
                dual_iters: 10,
                seed: 7,
            },
        );
        assert_valid_partition(&kc.cells, n, k_min, "cap-kcenter");

        let (q_freq, _, _) = build_workload_q_experiment(&table, 12, 12, 9);
        let q_resp = evaluate_query_responses(&table, &q_freq);
        let q_w: Vec<f64> = q_freq.iter().map(|q| q.weight).collect();

        let wq_cont = partition_workload_q(
            &sketch,
            &q_resp,
            &q_w,
            WorkloadQConfig {
                k_min,
                max_cells: None,
                gamma: 0.85,
                stratified: false,
                ot_refine_iters: 0,
                seed: 7,
            },
        );
        assert_valid_partition(&wq_cont.cells, n, k_min, "workload-q-cont");

        let wq_strat = partition_workload_q(
            &sketch,
            &q_resp,
            &q_w,
            WorkloadQConfig {
                k_min,
                max_cells: None,
                gamma: 1.0,
                stratified: true,
                ot_refine_iters: 0,
                seed: 7,
            },
        );
        assert_valid_partition(&wq_strat.cells, n, k_min, "workload-q-strat");

        if dt.cells.len() >= 3 {
            let merged = merge_cells_for_compression(&sketch, dt.cells.clone(), 2, None);
            assert_eq!(merged.len(), 2);
            assert_valid_partition(&merged, n, k_min, "merged");
        }
    }
}

#[test]
fn binary_roundtrip_table_and_cells() {
    let dir = std::env::temp_dir().join("cellpack_roundtrip_test");
    let _ = std::fs::create_dir_all(&dir);
    let tbl_path = dir.join("test.cpkbin");
    let cel_path = dir.join("test.cells");

    let table = generate_population(&SynthConfig {
        num_rows: 450,
        num_cols: 64,
        seed: 55,
        latent_rank: 6,
        noise_scale: 0.4,
        atg_triple_states: 8,
        high_rank_noise_cols: 8,
    });
    table.save(&tbl_path).expect("save cpkbin");
    let loaded = BitTable::load(&tbl_path).expect("load cpkbin");
    assert_eq!(table.num_rows, loaded.num_rows);
    assert_eq!(table.num_cols, loaded.num_cols);
    assert_eq!(table.words, loaded.words);
    assert_eq!(table.targets, loaded.targets);

    let sketch = compute_weighted_pca_sketch(&loaded, 20, None, 2, 11);
    let part = partition_doob_tree(
        &sketch,
        DoobTreeConfig {
            k_min: 100,
            max_cells: None,
            target_sketch_mse: None,
        },
    );
    let ct = CellTable::build_from_partition(
        &loaded,
        "doob-tree",
        100,
        &part.cells,
        QuantMode::DyadicBits(8),
        Tier2Config {
            max_rank: 3,
            spectral_trigger: 0.0,
        },
    )
    .expect("build cells");
    ct.save(&cel_path).expect("save cells");
    let ct2 = CellTable::load(&cel_path).expect("load cells");
    assert_eq!(ct.cells.len(), ct2.cells.len());
    assert_eq!(ct.cells[0].means, ct2.cells[0].means);
    assert_eq!(
        ct.cells[0].tier2.as_ref().unwrap().factors_f32,
        ct2.cells[0].tier2.as_ref().unwrap().factors_f32
    );

    let _ = std::fs::remove_dir_all(&dir);
}
