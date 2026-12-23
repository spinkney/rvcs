"""Clean i.i.d. 50k/50k Generalization Ablation + Full 1.34M Scaling Check for
Stan Sum-to-Zero Direct Rank-R & Continuous Neural Diffusion-Flow Tensors.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

import mlx.core as mx
import numpy as np

from proto_helmert_ablation import (
    load_cpkdae_prior_probs,
    sample_neural_flow_probs,
    train_direct_ablation,
    train_neural_flow_helmert,
)
from proto_helmert_tensor import (
    HelmertSchemaSpace,
    eval_categorical_queries,
    eval_multiway_helmert_frob,
    helmert_exact_center_probs,
)
from schema import NativeDataset, load_cpkbin_as_native


def make_query_suite(hspace: HelmertSchemaSpace, seed: int = 202612):
    rng = np.random.default_rng(seed)
    eligible = []
    for a in range(hspace.num_attrs):
        co = hspace.class_offsets[a]
        k = hspace.sizes[a]
        p = hspace.p0_np[co : co + k]
        good = [s for s in range(k) if 0.05 <= p[s] <= 0.90]
        if good:
            eligible.append((a, good))

    def mk_q(order: int, count: int):
        qs = []
        for _ in range(count):
            picks = rng.choice(len(eligible), size=order, replace=False)
            qs.append(
                [
                    (eligible[int(i)][0], int(eligible[int(i)][1][rng.integers(0, len(eligible[int(i)][1]))]))
                    for i in picks
                ]
            )
        return qs

    return mk_q(2, 120), mk_q(3, 120), mk_q(4, 80)


def main() -> None:
    data_path = "/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin"
    print("Loading FULL 1,343,045-row ACS PUMS dataset...", flush=True)
    ds_full = load_cpkbin_as_native(data_path, max_rows=None)
    n_full = ds_full.schema.num_rows
    hspace_full = HelmertSchemaSpace(ds_full.schema, ds_full.cat_class_priors)
    print(
        f"Loaded {n_full:,} rows: {hspace_full.num_attrs} cat attrs, "
        f"{hspace_full.total_classes} classes, D_H={hspace_full.total_helm_dim}.",
        flush=True,
    )

    # 1. Properly shuffled i.i.d. 50k train / 50k held-out test split from all 1.34M rows!
    rng_split = np.random.default_rng(42)
    perm = rng_split.choice(n_full, size=100_000, replace=False)
    tr_idx, te_idx = perm[:50_000], perm[50_000:]
    tr_states = ds_full.cat_states[tr_idx]
    te_states = ds_full.cat_states[te_idx]

    tr_priors = []
    for pos, ai in enumerate(ds_full.schema.cat_attr_indices):
        k = ds_full.schema.attributes[ai].num_classes
        cnt = np.bincount(tr_states[:, pos], minlength=k).astype(np.float32)
        tr_priors.extend((cnt / 50_000.0).tolist())
    tr_priors_arr = np.array(tr_priors, dtype=np.float32)
    tr_schema = deepcopy(ds_full.schema)
    tr_schema.num_rows = 50_000
    ds_tr = NativeDataset(
        schema=tr_schema,
        cat_states=tr_states,
        cont_values=ds_full.cont_values[tr_idx],
        cont_hurdle_class=ds_full.cont_hurdle_class[tr_idx],
        global_col_means=ds_full.global_col_means,
        global_target_means=ds_full.global_target_means,
        cat_class_priors=tr_priors_arr,
    )
    hspace_tr = HelmertSchemaSpace(tr_schema, tr_priors_arr)
    q2, q3, q4 = make_query_suite(hspace_full, seed=202612)

    name_to_pos = {ds_full.schema.attributes[ai].name: pos for pos, ai in enumerate(ds_full.schema.cat_attr_indices)}
    st_pos, veh_pos, mar_pos = name_to_pos["STATE"], name_to_pos["VEH"], name_to_pos["MAR"]
    q_gb = [[(st_pos, s), (veh_pos, 2), (mar_pos, 0)] for s in range(hspace_full.sizes[st_pos])]

    print("\n=== [PART A] Properly Shuffled i.i.d. 50k Train / 50k Held-Out Ablation ===", flush=True)
    p_t5u, t5u_mb = load_cpkdae_prior_probs(
        "/Users/sean/code/rvcs/cellpack/out/tier5_unified/model.cpkdae", ds_full, hspace_full, 4096
    )
    p_t5u_ctr = helmert_exact_center_probs(p_t5u, np.ones(len(p_t5u)), hspace_full)

    # Balanced NLL=1.0 vs NLL=1.0 + Stan Sum-to-Zero on Direct R=1024 AND Neural Flow-Helmert!
    p_r_nll, w_r_nll, t_r_nll = train_direct_ablation(
        ds_tr, hspace_tr, 1024, nll_weight=1.0, lambda_1234=(0, 0, 0, 0), steps=1000, lr=0.05, label="50k-R1024-NLL"
    )
    p_r_jnt, w_r_jnt, t_r_jnt = train_direct_ablation(
        ds_tr, hspace_tr, 1024, nll_weight=1.0, lambda_1234=(8, 15, 25, 35), steps=1000, lr=0.05, label="50k-R1024-NLL+Stan"
    )
    fl_nll, t_fn = train_neural_flow_helmert(
        ds_tr, hspace_tr, n_particles=512, steps=1000, batch_size=1024, lr=2e-3, nll_weight=1.0, lambda_1234=(0, 0, 0, 0), label="50k-Flow-NLL"
    )
    fl_jnt, t_fj = train_neural_flow_helmert(
        ds_tr, hspace_tr, n_particles=512, steps=1000, batch_size=1024, lr=2e-3, nll_weight=1.0, lambda_1234=(8, 15, 25, 35), label="50k-Flow-NLL+Stan"
    )
    p_fn = helmert_exact_center_probs(sample_neural_flow_probs(fl_nll, hspace_tr, 4096), np.ones(4096), hspace_tr)
    p_fj = helmert_exact_center_probs(sample_neural_flow_probs(fl_jnt, hspace_tr, 4096), np.ones(4096), hspace_tr)

    part_a_entries = [
        (f"Tier 5-Unified Zero-Cell ({t5u_mb:.2f}MB)", p_t5u_ctr, np.ones(4096), 846.0),
        ("Direct R=1024 NLL-Only (1.35MB)", helmert_exact_center_probs(p_r_nll, w_r_nll, hspace_tr), w_r_nll, t_r_nll),
        ("Direct R=1024 NLL+Stan (1.35MB)", helmert_exact_center_probs(p_r_jnt, w_r_jnt, hspace_tr), w_r_jnt, t_r_jnt),
        (f"Neural Flow NLL-Only ({fl_nll.compressed_mb():.2f}MB)", p_fn, np.ones(4096), t_fn),
        (f"Neural Flow NLL+Stan ({fl_jnt.compressed_mb():.2f}MB)", p_fj, np.ones(4096), t_fj),
    ]

    for split_lbl, gt_s in [("i.i.d. TRAIN (50k)", tr_states), ("i.i.d. HELD-OUT TEST (50k)", te_states)]:
        print(f"\n--- {split_lbl} ---")
        print(f"{'Model (Size)':<38} | {'Train':>6} | {'2wFrob%':>7} | {'2-way%':>6} | {'3-way%':>6} | {'4-way%':>6} | {'GB-St':>7}")
        for nm, pr, wr, ts in part_a_entries:
            r2 = eval_categorical_queries(pr, wr, gt_s, hspace_full, q2, min_true_prob=0.005)
            r3 = eval_categorical_queries(pr, wr, gt_s, hspace_full, q3, min_true_prob=0.003)
            r4 = eval_categorical_queries(pr, wr, gt_s, hspace_full, q4, min_true_prob=0.002)
            rgb = eval_categorical_queries(pr, wr, gt_s, hspace_full, q_gb, min_true_prob=0.0)
            f2 = eval_multiway_helmert_frob(pr, wr, gt_s, hspace_full)
            print(
                f"{nm:<38} | {ts:5.1f}s | {f2['frob2_rel_pct']:6.2f}% | {r2['mean_rel_pct']:5.2f}% | "
                f"{r3['mean_rel_pct']:5.2f}% | {r4['mean_rel_pct']:5.2f}% | {rgb['mean_abs_err']*len(gt_s):5.1f}HH"
            )

    # 2. FULL 1,343,045-row scaling test (zero cells, < 45 seconds each on M5 GPU!)
    print("\n=== [PART B] FULL 1,343,045-Row ACS PUMS Zero-Cell Benchmark (Exact Full Dataset!) ===", flush=True)
    p_full_r1024, w_full_r1024, t_fr1 = train_direct_ablation(
        ds_full, hspace_full, 1024, nll_weight=1.0, lambda_1234=(8, 15, 25, 35), steps=1500, lr=0.05, label="1.34M-R1024-NLL+Stan"
    )
    p_full_r2048, w_full_r2048, t_fr2 = train_direct_ablation(
        ds_full, hspace_full, 2048, nll_weight=1.0, lambda_1234=(8, 15, 25, 35), steps=1500, lr=0.05, label="1.34M-R2048-NLL+Stan"
    )
    fl_full, t_ff = train_neural_flow_helmert(
        ds_full, hspace_full, n_particles=512, steps=1500, batch_size=1024, lr=2e-3, nll_weight=1.0, lambda_1234=(8, 15, 25, 35), label="1.34M-Flow-NLL+Stan"
    )
    p_ff = helmert_exact_center_probs(sample_neural_flow_probs(fl_full, hspace_full, 4096), np.ones(4096), hspace_full)

    part_b_entries = [
        (f"Tier 5-Unified Zero-Cell ({t5u_mb:.2f}MB, 4k)", p_t5u_ctr, np.ones(4096), 846.0),
        (f"Neural Flow NLL+Stan ({fl_full.compressed_mb():.2f}MB, 4k)", p_ff, np.ones(4096), t_ff),
        ("Direct R=1024 NLL+Stan (1.35MB, 0 cell)", helmert_exact_center_probs(p_full_r1024, w_full_r1024, hspace_full), w_full_r1024, t_fr1),
        ("Direct R=2048 NLL+Stan (2.69MB, 0 cell)", helmert_exact_center_probs(p_full_r2048, w_full_r2048, hspace_full), w_full_r2048, t_fr2),
    ]

    # Evaluate on a 100k stratified sample for exact 2wFrob + FULL 1.34M rows for 2/3/4-way & GROUP BY!
    print(f"\n--- FULL 1,343,045-Row ACS PUMS Zero-Cell Results (Same Seed 202612 Queries) ---")
    print(f"{'Model (Size, Zero Cells)':<42} | {'Train':>6} | {'2wFrob%':>7} | {'2-way%':>6} | {'3-way%':>6} | {'4-way%':>6} | {'GB-St':>8} | {'4w µs':>6}")
    for nm, pr, wr, ts in part_b_entries:
        r2 = eval_categorical_queries(pr, wr, ds_full.cat_states, hspace_full, q2, min_true_prob=0.005)
        r3 = eval_categorical_queries(pr, wr, ds_full.cat_states, hspace_full, q3, min_true_prob=0.003)
        r4 = eval_categorical_queries(pr, wr, ds_full.cat_states, hspace_full, q4, min_true_prob=0.002)
        rgb = eval_categorical_queries(pr, wr, ds_full.cat_states, hspace_full, q_gb, min_true_prob=0.0)
        f2 = eval_multiway_helmert_frob(pr, wr, ds_full.cat_states[perm], hspace_full)
        print(
            f"{nm:<42} | {ts:5.1f}s | {f2['frob2_rel_pct']:6.2f}% | {r2['mean_rel_pct']:5.2f}% | "
            f"{r3['mean_rel_pct']:5.2f}% | {r4['mean_rel_pct']:5.2f}% | {rgb['mean_abs_err']*n_full:6.1f}HH | {r4['contract_us']:6.1f}"
        )


if __name__ == "__main__":
    main()
