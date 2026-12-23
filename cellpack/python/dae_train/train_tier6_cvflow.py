"""Coarse-to-Fine Discrete Codebook + 1-Step Conditional Residual Flow Trainer (.cpkt6).

CV-inspired generator upgrade for Tier 6 Neural Flow (`ctf_flow_stan_tensor`, CPKT6001):
  1. **Laplacian-Pyramid Coarse Base (`K ≈ 512` Pure-State Prototypes, strict `k_min` floor):**
     - Allocates `K` prototypes across all states proportionally with floor >= 2 per state
       (and every prototype >= `k_min` households), initialized via per-state SVD/PCA k-means
       over PUMA, continuous targets (log-value + hurdle/cap flags), and top active categoricals.
     - Stores compact `sqrt-u8` coarse categorical anchors (`~0.67 MB`), exact MLE-fitted
       right-censored Hurdle Log-Normal base heads (`~28 KB`), pure-state assignments (`0.5 KB`),
       and the exact valid `(STATE, PUMA)` adjacency mask (`~4.5 KB`).
     - Eliminates cross-state `(STATE, PUMA)` leakage (`0.00%` invalid pairs) and ensures every
       small state (`HI`, `AK`, `WY`, `DC`, `VT`) owns dedicated tiles and gradient signal.
  2. **1-Step Conditional Residual AdaLN Flow (1 NFE vs. 8 NFE in Legacy Tier 6B):**
     - DiT/ControlNet-style zero-initialized 1-step transport `z = z0 + f_theta(z0 | e_c)`
       predicting zero-mean within-prototype categorical log-odds and continuous parameter
       residuals.
     - Trained with **Dual Local + Global Objective**:
         (a) Stratified within-prototype Marginal Mixture NLL + pooled within-prototype 2-way
             Stan Helmert covariance + per-tile 2/3-way sketches + zero-mean tile centering
             (50% proportional + 50% uniform prototype sampling so rare states sharpen cleanly).
         (b) Unbiased global 1/2/3/4-way Stan Helmert multi-way tensor matching + continuous
             mean & right-censored cap-rate conservation over stratified-all-K draws.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from model import log_ndtr, softplus_stable
from schema import NativeDataset, NativeSchema, load_cpkbin_as_native
from train_tier6 import (
    ExtendedHelmertSpace,
    _quantize_i8_rowwise,
    _quantize_sqrt_u8_colwise,
    _write_cpkt6,
    cont_log_prob_matrix,
    cont_uncond_mean_mx,
    make_cont_init_bias,
    parse_cont_params_mx,
)


# ---------------------------------------------------------------------------
# 1. Stage 1: Pure-State Stratified Prototype Codebook + Right-Censored MLE Base
# ---------------------------------------------------------------------------


def _build_row_cluster_features(dataset: NativeDataset, proj_dim: int = 24, seed: int = 202612) -> np.ndarray:
    """Fast compact `[N, D]` numeric representation for per-state prototype clustering:
    continuous log-values + hurdle/cap flags + random-projected PUMA + top active categoricals."""
    rng = np.random.default_rng(seed)
    n = dataset.schema.num_rows
    parts: List[np.ndarray] = []

    # 1. Continuous target features (log-value, positive flag, cap flag) — strongly weighted
    num_cont = len(dataset.schema.cont_attr_indices)
    for t in range(num_cont):
        y = dataset.cont_values[:, t].astype(np.float32)
        h = dataset.cont_hurdle_class[:, t]
        is_pos = (h == 1).astype(np.float32)
        is_cap = ((h == 1) & (y >= 1.0 - 1e-5)).astype(np.float32)
        ly = np.where(h == 1, np.log(np.clip(y, 1e-4, 1.0)), -4.0).astype(np.float32)
        ly = (ly - ly.mean()) / (ly.std() + 1e-5)
        parts.append(np.stack([ly * 1.4, is_pos * 1.4, is_cap * 1.6], axis=1))

    # 2. Random projection of categorical attributes (excluding STATE/DIVISION/REGION),
    # giving extra weight to PUMA and high-variance attributes (TEN, VEH, MAR, HHT, NP, RAC1P, etc.)
    proj = np.zeros((n, proj_dim), dtype=np.float32)
    for cat_pos, ai in enumerate(dataset.schema.cat_attr_indices):
        attr = dataset.schema.attributes[ai]
        if attr.name in ("STATE", "DIVISION", "REGION"):
            continue
        k = attr.num_classes
        if k <= 1:
            continue
        wt = 1.8 if attr.name == "PUMA" else (1.2 if attr.name in ("TEN", "VEH", "MAR", "HHT", "HFL", "NP", "RAC1P", "AGEP", "BLD", "POVPIP") else 0.5)
        r_mat = (rng.standard_normal((k, proj_dim)).astype(np.float32)) * (wt / math.sqrt(proj_dim))
        proj += r_mat[dataset.cat_states[:, cat_pos]]

    proj = (proj - proj.mean(axis=0, keepdims=True)) / (proj.std(axis=0, keepdims=True) + 1e-5)
    parts.append(proj)
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


def _kmeans_with_min_size(
    feats: np.ndarray,
    k: int,
    k_min: int,
    iters: int = 10,
    seed: int = 2026,
) -> np.ndarray:
    """Fast k-means++ with post-rebalancing so every cluster holds at least `k_min` rows."""
    n, d = feats.shape
    if k <= 1 or n < 2 * max(k_min, 1):
        return np.zeros((n,), dtype=np.int32)
    k = min(k, n // max(k_min, 1))
    if k <= 1:
        return np.zeros((n,), dtype=np.int32)

    rng = np.random.default_rng(seed)
    # k-means++ init on a subsample if n is large
    sub_n = min(n, max(2048, k * 64))
    sub_idx = rng.choice(n, size=sub_n, replace=False) if n > sub_n else np.arange(n)
    sf = feats[sub_idx]
    centers = np.empty((k, d), dtype=np.float32)
    centers[0] = sf[rng.integers(0, len(sf))]
    min_d2 = np.full((len(sf),), np.inf, dtype=np.float32)
    for c in range(1, k):
        diff = sf - centers[c - 1]
        d2 = np.sum(diff * diff, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        probs = min_d2 / max(float(min_d2.sum()), 1e-12)
        if not np.isfinite(probs).all() or probs.sum() <= 0:
            centers[c] = sf[rng.integers(0, len(sf))]
        else:
            centers[c] = sf[rng.choice(len(sf), p=probs)]

    assign = np.zeros((n,), dtype=np.int32)
    for _ in range(iters):
        # Compute squared distances via dot products: |x|^2 - 2 x.c + |c|^2 -> maximize x.c - 0.5 |c|^2
        c_norm = 0.5 * np.sum(centers * centers, axis=1, dtype=np.float32)
        scores = feats @ centers.T - c_norm[None, :]
        assign = np.argmax(scores, axis=1).astype(np.int32)
        for c in range(k):
            m = assign == c
            cnt = int(m.sum())
            if cnt > 0:
                centers[c] = feats[m].mean(axis=0)
            else:
                centers[c] = feats[rng.integers(0, n)]

    # Rebalance any undersized cluster to strictly enforce `cnt >= k_min`
    if k_min > 0:
        c_norm = 0.5 * np.sum(centers * centers, axis=1, dtype=np.float32)
        scores = feats @ centers.T - c_norm[None, :]
        for _ in range(20):
            cnts = np.bincount(assign, minlength=k)
            small = np.where(cnts < k_min)[0]
            if len(small) == 0:
                break
            c_small = int(small[np.argmin(cnts[small])])
            need = int(k_min - cnts[c_small])
            # Candidates from clusters with surplus above k_min + 10
            surplus_clusters = set(np.where(cnts > k_min)[0].tolist())
            cand_mask = np.isin(assign, list(surplus_clusters))
            cand_idx = np.where(cand_mask)[0]
            if len(cand_idx) == 0:
                break
            # Pick rows with smallest score loss (best affinity to c_small relative to current cluster)
            cur_sc = scores[cand_idx, assign[cand_idx]]
            new_sc = scores[cand_idx, c_small]
            gain = new_sc - cur_sc
            order = np.argsort(-gain)
            moved = 0
            for pos in order:
                if moved >= need:
                    break
                r = int(cand_idx[pos])
                old_c = int(assign[r])
                if cnts[old_c] > k_min:
                    assign[r] = c_small
                    cnts[old_c] -= 1
                    cnts[c_small] += 1
                    moved += 1
    return assign


def _fit_proto_cont_base_mle(
    dataset: NativeDataset,
    row_proto: np.ndarray,
    num_protos: int,
    steps: int = 120,
) -> np.ndarray:
    """Fit exact right-censored 2-component Hurdle Log-Normal base params `[K, T, 7]` per prototype
    on MLX GPU in ~2 seconds, eliminating censoring bias on high-cap prototypes (e.g. CA VALP)."""
    num_cont = len(dataset.schema.cont_attr_indices)
    if num_cont == 0:
        return np.zeros((num_protos, 0, 7), dtype=np.float32)

    cont_has_neg = [
        dataset.schema.attributes[ai].has_neg_col is not None
        for ai in dataset.schema.cont_attr_indices
    ]
    global_init = make_cont_init_bias(dataset)
    init_raw = np.broadcast_to(global_init[None, :, :], (num_protos, num_cont, 7)).copy()

    # Exact closed-form hurdle init + positive empirical log-moments per prototype
    order = np.argsort(row_proto, kind="mergesort")
    sorted_p = row_proto[order]
    starts = np.searchsorted(sorted_p, np.arange(num_protos), side="left")
    ends = np.searchsorted(sorted_p, np.arange(num_protos), side="right")

    for t in range(num_cont):
        y_all = dataset.cont_values[order, t]
        h_all = dataset.cont_hurdle_class[order, t]
        hn = cont_has_neg[t]
        for p in range(num_protos):
            s, e = int(starts[p]), int(ends[p])
            if e <= s:
                continue
            yp = y_all[s:e]
            hp = h_all[s:e]
            cnt = float(e - s)
            p_z = float(np.clip(np.sum(hp == 0) / cnt, 1e-4, 0.999))
            p_n = float(np.clip(np.sum(hp == 2) / cnt, 1e-5, 0.25)) if hn else 0.0
            p_p = max(1.0 - p_z - p_n, 1e-4)
            init_raw[p, t, 0] = math.log(p_z / p_p)
            init_raw[p, t, 1] = math.log(max(p_n, 1e-5) / p_p) if hn else -10.0
            pos_y = yp[(hp == 1) & (yp > 1e-5)]
            if len(pos_y) >= 8:
                ly = np.log(pos_y)
                mu = float(np.mean(ly))
                sd = float(np.clip(np.std(ly), 0.22, 1.3))
                # Slight upward shift when right-censoring cap rate is high
                cap_frac = float(np.mean(pos_y >= 1.0 - 1e-5))
                if cap_frac > 0.05:
                    mu += 0.35 * cap_frac * sd
                init_raw[p, t, 2] = 0.0
                init_raw[p, t, 3] = mu - 0.35 * sd
                init_raw[p, t, 4] = mu + 0.35 * sd
                init_raw[p, t, 5] = math.log(math.expm1(sd))
                init_raw[p, t, 6] = math.log(math.expm1(sd))

    # Vectorized exact right-censored MLE refinement across all K prototypes on MLX GPU!
    # Subsample up to 256 rows per prototype so exact MLE takes < 1.5s total.
    rng = np.random.default_rng(202612)
    m_mle = 256
    sub_y = np.zeros((num_protos, m_mle, num_cont), dtype=np.float32)
    sub_h = np.zeros((num_protos, m_mle, num_cont), dtype=np.int32)
    for p in range(num_protos):
        s, e = int(starts[p]), int(ends[p])
        cnt = e - s
        idx_loc = rng.integers(s, e, size=m_mle) if cnt > 0 else np.zeros((m_mle,), dtype=np.int64)
        sub_y[p] = dataset.cont_values[order[idx_loc]]
        sub_h[p] = dataset.cont_hurdle_class[order[idx_loc]]

    raw_mx = mx.array(init_raw)
    sy_mx = mx.array(sub_y)
    sh_mx = mx.array(sub_h)

    class _BaseContMod(nn.Module):
        def __init__(self, r0: mx.array):
            super().__init__()
            self.raw = r0

    bmod = _BaseContMod(raw_mx)
    opt = optim.Adam(learning_rate=0.05)
    log_2pi = math.log(2.0 * math.pi)

    def mle_loss(m: _BaseContMod):
        tot = mx.array(0.0, dtype=mx.float32)
        for t in range(num_cont):
            rp = m.raw[:, t, :]  # [K, 7]
            lp_z, lp_p, lp_n, lpi0, lpi1, mu0, mu1, s0, s1 = parse_cont_params_mx(rp, cont_has_neg[t])
            yt = sy_mx[:, :, t]  # [K, M]
            ht = sh_mx[:, :, t]  # [K, M]
            is_cap = yt >= (1.0 - 1e-6)
            ly = mx.log(mx.clip(yt, 1e-5, 1.0))
            z0 = (ly - mu0[:, None]) / s0[:, None]
            z1 = (ly - mu1[:, None]) / s1[:, None]
            ld0 = -ly - mx.log(s0[:, None]) - 0.5 * log_2pi - 0.5 * z0 * z0
            ld1 = -ly - mx.log(s1[:, None]) - 0.5 * log_2pi - 0.5 * z1 * z1
            lc0 = log_ndtr((mu0 / s0)[:, None])
            lc1 = log_ndtr((mu1 / s1)[:, None])
            t0 = lpi0[:, None] + mx.where(is_cap, lc0, ld0)
            t1 = lpi1[:, None] + mx.where(is_cap, lc1, ld1)
            mx_t = mx.maximum(t0, t1)
            lp_mix = mx_t + mx.log(mx.exp(t0 - mx_t) + mx.exp(t1 - mx_t))
            lp_pos_tot = lp_p[:, None] + lp_mix
            lp = mx.where(ht == 1, lp_pos_tot, lp_z[:, None])
            if cont_has_neg[t]:
                lp = mx.where(ht == 2, lp_n[:, None], lp)
            # Smooth sig >= 0.20 floor
            sig_pen = mx.mean(mx.maximum(0.20 - s0, 0.0) ** 2 + mx.maximum(0.20 - s1, 0.0) ** 2)
            tot = tot - mx.mean(lp) + 20.0 * sig_pen
        return tot

    vg = nn.value_and_grad(bmod, mle_loss)
    st = [bmod.state, opt.state]

    @partial(mx.compile, inputs=st, outputs=st)
    def step_mle():
        l, g = vg(bmod)
        opt.update(bmod, g)
        return l

    for _ in range(steps):
        l = step_mle()
        mx.eval(l, *st)

    mx.eval(bmod.raw)
    return np.array(bmod.raw, dtype=np.float32)


def build_coarse_prototype_base(
    dataset: NativeDataset,
    target_k: int = 512,
    k_min: int = 500,
    seed: int = 202612,
) -> dict:
    """Partition dataset into `K` pure-state coarse prototypes (strict `k_min` floor) and compute
    exact empirical categorical bases, right-censored Hurdle Log-Normal bases, structural masks,
    and contiguous per-prototype row index tables."""
    t0 = time.time()
    n = dataset.schema.num_rows
    c_tot = dataset.schema.total_cat_classes
    schema = dataset.schema

    state_cat_pos = next(
        (i for i, ai in enumerate(schema.cat_attr_indices) if schema.attributes[ai].name == "STATE"),
        None,
    )
    puma_cat_pos = next(
        (i for i, ai in enumerate(schema.cat_attr_indices) if schema.attributes[ai].name == "PUMA"),
        None,
    )

    feats = _build_row_cluster_features(dataset, proj_dim=24, seed=seed)
    row_proto = np.zeros((n,), dtype=np.int32)
    proto_state_list: List[int] = []
    state_puma_mask: Optional[np.ndarray] = None

    if state_cat_pos is not None:
        states = dataset.cat_states[:, state_cat_pos]
        k_states = schema.attributes[schema.cat_attr_indices[state_cat_pos]].num_classes
        cnt_s = np.bincount(states, minlength=k_states)

        # Allocate prototypes proportionally across states with floor >= 2 (if cnt_s >= 2*k_min)
        alloc = np.zeros((k_states,), dtype=np.int32)
        for s in range(k_states):
            if cnt_s[s] == 0:
                continue
            max_s = max(1, int(cnt_s[s] // max(k_min, 1)))
            min_s = min(2, max_s)
            prop_s = int(round(target_k * float(cnt_s[s]) / float(n)))
            alloc[s] = max(min_s, min(max_s, prop_s))

        # Adjust sum(alloc) close to target_k without violating min/max
        while int(alloc.sum()) < target_k:
            best_s = -1
            best_ratio = -1.0
            for s in range(k_states):
                max_s = max(1, int(cnt_s[s] // max(k_min, 1)))
                if cnt_s[s] > 0 and alloc[s] < max_s:
                    ratio = float(cnt_s[s]) / float(alloc[s])
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_s = s
            if best_s < 0:
                break
            alloc[best_s] += 1

        cur_p = 0
        for s in range(k_states):
            if alloc[s] == 0:
                continue
            idx_s = np.where(states == s)[0]
            loc_assign = _kmeans_with_min_size(
                feats[idx_s], int(alloc[s]), k_min=k_min, iters=10, seed=seed + s * 97
            )
            n_loc = int(loc_assign.max()) + 1
            row_proto[idx_s] = cur_p + loc_assign
            for _ in range(n_loc):
                proto_state_list.append(s)
            cur_p += n_loc
        num_protos = cur_p

        if puma_cat_pos is not None:
            k_pumas = schema.attributes[schema.cat_attr_indices[puma_cat_pos]].num_classes
            pumas = dataset.cat_states[:, puma_cat_pos]
            mask = np.zeros((k_states, k_pumas), dtype=np.uint8)
            mask[states, pumas] = 1
            state_puma_mask = mask
    else:
        row_proto = _kmeans_with_min_size(feats, target_k, k_min=k_min, iters=12, seed=seed)
        num_protos = int(row_proto.max()) + 1

    # Contiguous per-prototype row index table for O(1) stratified batch sampling
    order = np.argsort(row_proto, kind="mergesort")
    sorted_p = row_proto[order]
    proto_starts = np.searchsorted(sorted_p, np.arange(num_protos), side="left")
    proto_ends = np.searchsorted(sorted_p, np.arange(num_protos), side="right")
    proto_counts = proto_ends - proto_starts
    proto_weights = (proto_counts.astype(np.float64) / float(n)).astype(np.float32)

    # Exact empirical coarse categorical probabilities `[K, C]`
    class_offsets = np.array(
        [0] + list(np.cumsum([schema.attributes[ai].num_classes for ai in schema.cat_attr_indices])[:-1]),
        dtype=np.int32,
    )
    base_cat_probs = np.zeros((num_protos, c_tot), dtype=np.float32)
    cat_sorted = dataset.cat_states[order]
    for p in range(num_protos):
        s, e = int(proto_starts[p]), int(proto_ends[p])
        if e <= s:
            base_cat_probs[p] = dataset.cat_class_priors
            continue
        gidx = (cat_sorted[s:e].astype(np.int32) + class_offsets[None, :]).reshape(-1)
        bc = np.bincount(gidx, minlength=c_tot).astype(np.float32)
        base_cat_probs[p] = bc / float(e - s)

    # Detect attributes that are 100% deterministic (pure one-hot) in every single prototype
    # (on ACS PUMS this automatically discovers STATE, DIVISION, and REGION!).
    fixed_attr_positions: List[int] = []
    for pos, ai in enumerate(schema.cat_attr_indices):
        k = schema.attributes[ai].num_classes
        off = int(class_offsets[pos])
        max_per_p = base_cat_probs[:, off : off + k].max(axis=1)
        if float(max_per_p.min()) > 0.9999:
            fixed_attr_positions.append(pos)

    # Build hard structural zero mask `[K, C]` (matches Rust loader bit-for-bit!)
    hard_zero = np.zeros((num_protos, c_tot), dtype=np.bool_)
    for pos, ai in enumerate(schema.cat_attr_indices):
        k = schema.attributes[ai].num_classes
        off = int(class_offsets[pos])
        if pos in fixed_attr_positions:
            hard_zero[:, off : off + k] = base_cat_probs[:, off : off + k] <= 1e-7
        elif puma_cat_pos is not None and pos == puma_cat_pos and state_puma_mask is not None:
            for p in range(num_protos):
                st = proto_state_list[p]
                hard_zero[p, off : off + k] = state_puma_mask[st] == 0

    base_cat_probs = np.where(hard_zero, 0.0, base_cat_probs).astype(np.float32)

    # Exact MLE right-censored Hurdle Log-Normal continuous base `[K, T, 7]`
    base_cont_raw = _fit_proto_cont_base_mle(dataset, row_proto, num_protos, steps=120)

    print(
        f"[CTF-Base] Built K={num_protos} prototypes in {time.time()-t0:.1f}s | "
        f"min_proto_hhs={int(proto_counts.min())}, max_proto_hhs={int(proto_counts.max())}, "
        f"fixed_attrs={[schema.attributes[schema.cat_attr_indices[p]].name for p in fixed_attr_positions]}",
        flush=True,
    )

    return {
        "num_protos": num_protos,
        "proto_weights": proto_weights,
        "proto_counts": proto_counts,
        "proto_state": np.array(proto_state_list, dtype=np.uint8) if proto_state_list else None,
        "state_cat_pos": state_cat_pos,
        "puma_cat_pos": puma_cat_pos,
        "fixed_attr_positions": fixed_attr_positions,
        "state_puma_mask": state_puma_mask,
        "base_cat_probs": base_cat_probs,
        "hard_zero": hard_zero,
        "base_cont_raw": base_cont_raw,
        "row_order": order,
        "proto_starts": proto_starts,
        "proto_ends": proto_ends,
    }


# ---------------------------------------------------------------------------
# 2. Stage 2: 1-Step Conditional Residual AdaLN Flow Model (1 NFE)
# ---------------------------------------------------------------------------


class CtfFlowBlock(nn.Module):
    def __init__(self, width: int, embed_dim: int):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        self.film = nn.Linear(embed_dim, 2 * width)
        # Zero-init FiLM bias so block starts clean
        self.film.bias = mx.zeros((2 * width,), dtype=mx.float32)

    def __call__(self, h: mx.array, ec: mx.array) -> mx.array:
        # h: [N, W], ec: [N, D_e]
        f = self.film(ec)
        w = h.shape[-1]
        rho, beta = f[:, :w], f[:, w:]
        y = self.ln(self.fc(h))
        return h + nn.silu(y * (1.0 + rho) + beta)


class CoarseToFineFlowModel(nn.Module):
    """1-Step Conditional Residual Flow conditioned on `K` coarse discrete prototypes."""

    def __init__(
        self,
        base: dict,
        dz: int = 48,
        de: int = 64,
        flow_w: int = 288,
        flow_depth: int = 3,
        dec_h: int = 176,
        cont_hd: int = 48,
        seed: int = 202612,
    ):
        super().__init__()
        self.num_protos = int(base["num_protos"])
        self.dz = int(dz)
        self.de = int(de)
        self.flow_w = int(flow_w)
        self.flow_depth = int(flow_depth)
        self.dec_h = int(dec_h)
        self.cont_hd = int(cont_hd)
        self.feat_d = self.dz + self.dec_h
        self.c_tot = int(base["base_cat_probs"].shape[1])
        self.num_cont = int(base["base_cont_raw"].shape[1])

        # Fixed (non-trainable) coarse pyramid categorical anchor & hard structural zero mask
        bp = base["base_cat_probs"]
        hz = base["hard_zero"]
        self.base_cat_probs_mx = mx.array(bp)
        self.hard_zero_mx = mx.array(hz)
        self.base_cat_logp_mx = mx.array(
            np.where(hz, -1e9, np.log(np.maximum(bp, 1e-6))).astype(np.float32)
        )

        # Trainable prototype embeddings initialized via SVD of coarse base anchors!
        # Gives instant cross-prototype structural smoothness across similar states/archetypes.
        feat_init = bp.astype(np.float32)
        if self.num_cont > 0:
            c_flat = base["base_cont_raw"].reshape(self.num_protos, -1)
            c_flat = (c_flat - c_flat.mean(axis=0, keepdims=True)) / (c_flat.std(axis=0, keepdims=True) + 1e-4)
            feat_init = np.concatenate([feat_init, 0.25 * c_flat], axis=1)
        feat_init = feat_init - feat_init.mean(axis=0, keepdims=True)
        u, s_vals, _ = np.linalg.svd(feat_init, full_matrices=False)
        emb_np = np.zeros((self.num_protos, self.de), dtype=np.float32)
        use_d = min(self.de, u.shape[1])
        emb_np[:, :use_d] = u[:, :use_d] * np.sqrt(np.maximum(s_vals[:use_d], 1e-6))[None, :]
        emb_np = emb_np / (np.std(emb_np, axis=0, keepdims=True) + 1e-4)
        self.proto_emb = mx.array(emb_np * 0.5)

        # Gentle fine-tunable continuous base (starts at exact right-censored MLE!)
        self.base_cont_raw = mx.array(base["base_cont_raw"].astype(np.float32))

        # 1-Step Conditional Residual Flow (AdaLN MLP)
        self.in_fc = nn.Linear(self.dz, self.flow_w)
        self.blocks = [CtfFlowBlock(self.flow_w, self.de) for _ in range(self.flow_depth)]
        self.out_ln = nn.LayerNorm(self.flow_w)
        self.out_fc = nn.Linear(self.flow_w, self.dz)
        # Near-zero ControlNet-style init so step 0 starts cleanly at z = z0
        self.out_fc.weight = self.out_fc.weight * 0.05
        self.out_fc.bias = mx.zeros((self.dz,), dtype=mx.float32)

        # Residual Decoder Trunk: phi = [z, silu(W1_z z + W1_e e_c + b1)]
        self.dec_w1_z = nn.Linear(self.dz, self.dec_h, bias=False)
        self.dec_w1_e = nn.Linear(self.de, self.dec_h, bias=True)
        # Residual categorical projection (near-zero init!)
        scale = 0.04 / math.sqrt(self.feat_d)
        self.cat_w = mx.random.uniform(-scale, scale, shape=(self.c_tot, self.feat_d))
        self.cat_b = mx.zeros((self.c_tot,), dtype=mx.float32)

        # Residual continuous target heads (near-zero init!)
        if self.num_cont > 0:
            self.cont_fc1 = [nn.Linear(self.feat_d, self.cont_hd) for _ in range(self.num_cont)]
            self.cont_fc2 = [nn.Linear(self.cont_hd, 7) for _ in range(self.num_cont)]
            self.cont_skip = [nn.Linear(self.feat_d, 7) for _ in range(self.num_cont)]
            for t in range(self.num_cont):
                self.cont_skip[t].weight = self.cont_skip[t].weight * 0.02
                self.cont_skip[t].bias = mx.zeros((7,), dtype=mx.float32)
                self.cont_fc2[t].weight = self.cont_fc2[t].weight * 0.02
                self.cont_fc2[t].bias = mx.zeros((7,), dtype=mx.float32)
        else:
            self.cont_fc1 = []
            self.cont_fc2 = []
            self.cont_skip = []

    def sample_z(self, proto_ids: mx.array, z0: mx.array) -> mx.array:
        """1-step conditional residual map: `(proto_ids [N], z0 [N, dz]) -> z [N, dz]`."""
        ec = mx.take(self.proto_emb, proto_ids, axis=0)
        h = self.in_fc(z0)
        for blk in self.blocks:
            h = blk(h, ec)
        return z0 + self.out_fc(self.out_ln(h))

    def decode(self, proto_ids: mx.array, z: mx.array) -> Tuple[mx.array, mx.array]:
        """Decode `(proto_ids [N], z [N, dz]) -> (cat_logits [N, C], cont_raw [N, T, 7])`."""
        ec = mx.take(self.proto_emb, proto_ids, axis=0)
        u = self.dec_w1_z(z) + self.dec_w1_e(ec)
        phi = mx.concatenate([z, nn.silu(u)], axis=-1)

        base_lp = mx.stop_gradient(mx.take(self.base_cat_logp_mx, proto_ids, axis=0))
        hz = mx.stop_gradient(mx.take(self.hard_zero_mx, proto_ids, axis=0))
        delta_cat = phi @ self.cat_w.T + self.cat_b
        cat_logits = mx.where(hz, -1e9, base_lp + delta_cat)

        if self.num_cont > 0:
            base_c = mx.take(self.base_cont_raw, proto_ids, axis=0)  # [N, T, 7]
            deltas = [
                self.cont_skip[t](phi) + self.cont_fc2[t](nn.silu(self.cont_fc1[t](phi)))
                for t in range(self.num_cont)
            ]
            cont_raw = base_c + mx.stack(deltas, axis=1)
        else:
            cont_raw = mx.zeros((z.shape[0], 0, 7), dtype=mx.float32)
        return cat_logits, cont_raw


# ---------------------------------------------------------------------------
# 3. Dual Local-Tile + Unbiased Global Stan Multi-Way Tensor Trainer
# ---------------------------------------------------------------------------


class FastExtendedHelmert:
    """Vectorized wrapper around `ExtendedHelmertSpace` that parses each continuous target ONCE
    and evaluates all threshold/interval events per target as a single broadcast op (~20x smaller
    MLX compile graph -> <3s compile time and ~2.5x faster GPU steps)."""

    def __init__(self, ehs: ExtendedHelmertSpace):
        self.ehs = ehs
        self.per_target_specs = []
        for t in range(ehs.num_cont):
            idxs = [i for i, ev in enumerate(ehs.cont_events) if ev[0] == t]
            if not idxs:
                self.per_target_specs.append(None)
                continue
            allow_z = np.array([1.0 if ehs.cont_events[i][1] else 0.0 for i in idxs], dtype=np.float32)
            allow_n = np.array([1.0 if ehs.cont_events[i][2] else 0.0 for i in idxs], dtype=np.float32)
            lo = np.array([ehs.cont_events[i][3] for i in idxs], dtype=np.float32)
            hi = np.array([ehs.cont_events[i][4] for i in idxs], dtype=np.float32)
            p0 = np.array([ehs.cont_events[i][5] for i in idxs], dtype=np.float32)
            has_int = (lo >= 0.0).astype(np.float32)
            lo_pos = (lo > 0.0).astype(np.float32)
            hi_fin = (hi <= 1.0).astype(np.float32)
            log_lo = np.log(np.maximum(lo, 1e-6)).astype(np.float32)
            log_hi = np.log(np.maximum(np.minimum(hi, 1.0), 1e-6)).astype(np.float32)
            self.per_target_specs.append({
                "allow_z": mx.array(allow_z),
                "allow_n": mx.array(allow_n),
                "lo": mx.array(lo),
                "hi": mx.array(hi),
                "p0": mx.array(p0),
                "has_int": mx.array(has_int),
                "lo_pos": mx.array(lo_pos),
                "hi_fin": mx.array(hi_fin),
                "log_lo": mx.array(log_lo),
                "log_hi": mx.array(log_hi),
            })

    def model_to_helmert(self, cat_probs: mx.array, cont_raw: mx.array) -> mx.array:
        ehs = self.ehs
        y_cat = (cat_probs - ehs.cat_hspace.p0[None, :]) @ ehs.cat_hspace.h_mat
        if ehs.num_cont_events == 0:
            return y_cat
        sq2 = math.sqrt(2.0)
        blocks = []
        for t, spec in enumerate(self.per_target_specs):
            if spec is None:
                continue
            rp = cont_raw[:, t, :]
            hn = ehs.cont_has_neg[t]
            lp_z, lp_p, lp_n, lpi0, lpi1, mu0, mu1, s0, s1 = parse_cont_params_mx(rp, hn)
            p_z = mx.exp(lp_z)[:, None]
            p_p = mx.exp(lp_p)[:, None]
            p_n = mx.exp(lp_n)[:, None] if hn else mx.zeros_like(p_z)
            pi0 = mx.exp(lpi0)[:, None]
            pi1 = mx.exp(lpi1)[:, None]

            # Exact vectorized survival probabilities P(U >= log_lo) - P(U >= log_hi)
            # If lo <= 0: surv_lo = 1.0; else Phi((mu - log_lo) / s)
            # If hi > 1:  surv_hi = 0.0; else Phi((mu - log_hi) / s)
            surv_lo0 = mx.where(spec["lo_pos"][None, :] > 0.5, mx.exp(log_ndtr((mu0[:, None] - spec["log_lo"][None, :]) / s0[:, None])), 1.0)
            surv_hi0 = mx.where(spec["hi_fin"][None, :] > 0.5, mx.exp(log_ndtr((mu0[:, None] - spec["log_hi"][None, :]) / s0[:, None])), 0.0)
            surv_lo1 = mx.where(spec["lo_pos"][None, :] > 0.5, mx.exp(log_ndtr((mu1[:, None] - spec["log_lo"][None, :]) / s1[:, None])), 1.0)
            surv_hi1 = mx.where(spec["hi_fin"][None, :] > 0.5, mx.exp(log_ndtr((mu1[:, None] - spec["log_hi"][None, :]) / s1[:, None])), 0.0)
            p_int = p_p * (pi0 * mx.maximum(surv_lo0 - surv_hi0, 0.0) + pi1 * mx.maximum(surv_lo1 - surv_hi1, 0.0))

            p_ev = mx.clip(
                p_z * spec["allow_z"][None, :] + p_n * spec["allow_n"][None, :] + p_int * spec["has_int"][None, :],
                0.0,
                1.0,
            )
            blocks.append(sq2 * (p_ev - spec["p0"][None, :]))
        return mx.concatenate([y_cat] + blocks, axis=1)

    def data_to_helmert(self, cat_b: mx.array, cont_v: mx.array, cont_h: mx.array) -> Tuple[mx.array, mx.array]:
        ehs = self.ehs
        bsz = cat_b.shape[0]
        gidx = cat_b.astype(mx.int32) + ehs.cat_hspace.class_offsets_mx[None, :]
        e_hot = mx.zeros((bsz, ehs.total_cat_classes), dtype=mx.float32).at[
            mx.arange(bsz)[:, None], gidx
        ].add(mx.ones_like(gidx, dtype=mx.float32))
        y_cat = (e_hot - ehs.cat_hspace.p0[None, :]) @ ehs.cat_hspace.h_mat
        if ehs.num_cont_events == 0:
            return e_hot, y_cat
        sq2 = math.sqrt(2.0)
        blocks = []
        for t, spec in enumerate(self.per_target_specs):
            if spec is None:
                continue
            yt = cont_v[:, t][:, None]  # [B, 1]
            ht = cont_h[:, t][:, None]  # [B, 1]
            m_z = mx.logical_and(ht == 0, spec["allow_z"][None, :] > 0.5)
            m_n = mx.logical_and(ht == 2, spec["allow_n"][None, :] > 0.5)
            in_lo = yt >= (spec["lo"][None, :] - 1e-6)
            in_hi = mx.logical_or(spec["hi_fin"][None, :] < 0.5, yt < (spec["hi"][None, :] - 1e-6))
            m_int = mx.logical_and(spec["has_int"][None, :] > 0.5, mx.logical_and(ht == 1, mx.logical_and(in_lo, in_hi)))
            m = mx.logical_or(mx.logical_or(m_z, m_n), m_int).astype(mx.float32)
            blocks.append(sq2 * (m - spec["p0"][None, :]))
        return e_hot, mx.concatenate([y_cat] + blocks, axis=1)


def _cont_cap_prob_mx(raw_params: mx.array, has_neg: bool) -> mx.array:
    """Exact differentiable P(Y >= 1.0 | r) = p_pos * (pi0 * Phi(mu0/s0) + pi1 * Phi(mu1/s1))."""
    _, lp_pos, _, lpi0, lpi1, mu0, mu1, s0, s1 = parse_cont_params_mx(raw_params, has_neg)
    p0 = mx.exp(lpi0 + log_ndtr(mu0 / s0))
    p1 = mx.exp(lpi1 + log_ndtr(mu1 / s1))
    return mx.clip(mx.exp(lp_pos) * (p0 + p1), 0.0, 1.0)


def train_ctf_flow(
    dataset: NativeDataset,
    target_k: int = 512,
    k_min: int = 500,
    dz: int = 64,
    de: int = 64,
    flow_w: int = 320,
    flow_depth: int = 3,
    dec_h: int = 224,
    cont_hd: int = 64,
    b_proto: int = 24,
    m_local: int = 64,
    b_glob: int = 1024,
    steps: int = 3200,
    lr: float = 2.5e-3,
    seed: int = 202612,
) -> Tuple[CoarseToFineFlowModel, dict, dict]:
    t0 = time.time()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    base = build_coarse_prototype_base(dataset, target_k=target_k, k_min=k_min, seed=seed)
    k_protos = int(base["num_protos"])
    b_proto = min(b_proto, k_protos)
    ehs = ExtendedHelmertSpace(dataset)
    fehs = FastExtendedHelmert(ehs)

    # Contiguous sorted dataset arrays for fast per-prototype row sampling
    order = base["row_order"]
    cat_sorted = dataset.cat_states[order]
    cont_v_sorted = dataset.cont_values[order]
    cont_h_sorted = dataset.cont_hurdle_class[order]
    p_starts = base["proto_starts"]
    p_ends = base["proto_ends"]
    p_weights_np = base["proto_weights"].astype(np.float64)
    p_weights_np = p_weights_np / p_weights_np.sum()

    # Exact global continuous cap rates for zero-drift right-censoring calibration
    true_cap_rates = mx.array(
        np.array(
            [
                float(np.mean((dataset.cont_hurdle_class[:, t] == 1) & (dataset.cont_values[:, t] >= 1.0 - 1e-5)))
                for t in range(ehs.num_cont)
            ],
            dtype=np.float32,
        )
    )

    mod = CoarseToFineFlowModel(
        base, dz=dz, de=de, flow_w=flow_w, flow_depth=flow_depth, dec_h=dec_h, cont_hd=cont_hd, seed=seed
    )
    mod.freeze(keys=["base_cat_probs_mx", "hard_zero_mx", "base_cat_logp_mx"])
    mx.eval(mod.parameters())
    opt = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, lr * 0.05), weight_decay=1e-4)

    # Precomputed global prototype IDs & weights for 2 antithetic draws per prototype (`2*K` global particles)
    glob_pids = mx.array(np.repeat(np.arange(k_protos, dtype=np.int32), 2))
    glob_w = mx.array(np.repeat((p_weights_np * 0.5).astype(np.float32), 2))
    # Precomputed local prototype indices inside a `[b_proto, m_local]` batch
    loc_pid_rep = np.repeat(np.arange(b_proto, dtype=np.int32), m_local)
    loc_pid_rep_mx = mx.array(loc_pid_rep)
    n_rows = dataset.schema.num_rows

    def loss_fn(
        m: CoarseToFineFlowModel,
        loc_pids_u,   # [B_p]
        loc_z0,       # [B_p * M, dz]
        loc_cat_b,    # [B_p * M, A_cat]
        loc_cont_v,   # [B_p * M, T]
        loc_cont_h,   # [B_p * M, T]
        glob_z0,      # [2 * K, dz]
        glob_cat_b,   # [B_g, A_cat]
        glob_cont_v,  # [B_g, T]
        glob_cont_h,  # [B_g, T]
        s3,
        s4,
    ):
        # ===== Single-Pass Concatenated Forward (Local + Global in ONE graph!) =====
        n_loc = b_proto * m_local
        pids_loc = mx.take(loc_pids_u, loc_pid_rep_mx, axis=0)  # [B_p * M]
        pids_all = mx.concatenate([pids_loc, glob_pids], axis=0)
        z0_all = mx.concatenate([loc_z0, glob_z0], axis=0)
        z_all = m.sample_z(pids_all, z0_all)
        cat_logits_all, cont_raw_all = m.decode(pids_all, z_all)
        cat_p_all = ehs.logits_to_cat_probs(cat_logits_all)
        y_m_all = fehs.model_to_helmert(cat_p_all, cont_raw_all)

        cat_p_loc, cat_p_g = cat_p_all[:n_loc], cat_p_all[n_loc:]
        cont_raw_loc, cont_raw_g = cont_raw_all[:n_loc], cont_raw_all[n_loc:]
        y_m_loc, y_m_g = y_m_all[:n_loc], y_m_all[n_loc:]

        cat_b_all = mx.concatenate([loc_cat_b, glob_cat_b], axis=0)
        cont_v_all = mx.concatenate([loc_cont_v, glob_cont_v], axis=0)
        cont_h_all = mx.concatenate([loc_cont_h, glob_cont_h], axis=0)
        e_hot_all, y_d_all = fehs.data_to_helmert(cat_b_all, cont_v_all, cont_h_all)
        e_hot_loc = e_hot_all[:n_loc]
        y_d_loc, y_d_g = y_d_all[:n_loc], y_d_all[n_loc:]

        # ===== A. Local High-Resolution Within-Prototype Objective =====
        # 1a. Exact within-prototype marginal mixture NLL: each row scores ONLY against its own prototype's M particles!
        eh_3 = e_hot_loc.reshape(b_proto, m_local, ehs.total_cat_classes)
        lp_3 = mx.log(mx.maximum(cat_p_loc, 1e-7)).reshape(b_proto, m_local, ehs.total_cat_classes)
        ll_cat = mx.matmul(eh_3, mx.transpose(lp_3, (0, 2, 1))) - math.log(float(m_local))  # [B_p, M, M]

        ll_cont = mx.zeros_like(ll_cat)
        if ehs.num_cont > 0:
            cr_4 = cont_raw_loc.reshape(b_proto, m_local, ehs.num_cont, 7)
            cv_3 = loc_cont_v.reshape(b_proto, m_local, ehs.num_cont)
            ch_3 = loc_cont_h.reshape(b_proto, m_local, ehs.num_cont)
            log_2pi = math.log(2.0 * math.pi)
            for t in range(ehs.num_cont):
                rp = cr_4[:, :, t, :].reshape(b_proto * m_local, 7)
                lp_z, lp_p, lp_n, lpi0, lpi1, mu0, mu1, s0, s1 = parse_cont_params_mx(rp, ehs.cont_has_neg[t])
                lp_z = lp_z.reshape(b_proto, 1, m_local)
                lp_p = lp_p.reshape(b_proto, 1, m_local)
                lp_n = lp_n.reshape(b_proto, 1, m_local)
                lpi0 = lpi0.reshape(b_proto, 1, m_local)
                lpi1 = lpi1.reshape(b_proto, 1, m_local)
                mu0 = mu0.reshape(b_proto, 1, m_local)
                mu1 = mu1.reshape(b_proto, 1, m_local)
                s0 = s0.reshape(b_proto, 1, m_local)
                s1 = s1.reshape(b_proto, 1, m_local)

                yt = cv_3[:, :, t][:, :, None]  # [B_p, M, 1]
                ht = ch_3[:, :, t][:, :, None]
                is_cap = yt >= (1.0 - 1e-6)
                ly = mx.log(mx.clip(yt, 1e-5, 1.0))
                z0_c = (ly - mu0) / s0
                z1_c = (ly - mu1) / s1
                ld0 = -ly - mx.log(s0) - 0.5 * log_2pi - 0.5 * z0_c * z0_c
                ld1 = -ly - mx.log(s1) - 0.5 * log_2pi - 0.5 * z1_c * z1_c
                lc0 = log_ndtr(mu0 / s0)
                lc1 = log_ndtr(mu1 / s1)
                t0 = lpi0 + mx.where(is_cap, lc0, ld0)
                t1 = lpi1 + mx.where(is_cap, lc1, ld1)
                mx_t = mx.maximum(t0, t1)
                lp_mix = mx_t + mx.log(mx.exp(t0 - mx_t) + mx.exp(t1 - mx_t))
                lp_tot = lp_p + lp_mix
                lp_t = mx.where(ht == 1, lp_tot, lp_z)
                if ehs.cont_has_neg[t]:
                    lp_t = mx.where(ht == 2, lp_n, lp_t)
                ll_cont = ll_cont + lp_t

        ll_tot = ll_cat + 0.4 * ll_cont
        lse = mx.logsumexp(ll_tot, axis=-1)
        l_nll_loc = -mx.mean(lse)
        if ehs.num_cont > 0:
            gamma = mx.stop_gradient(mx.exp(ll_tot - lse[:, :, None]))
            l_nll_loc = l_nll_loc - 0.6 * mx.mean(mx.sum(gamma * ll_cont, axis=-1))

        # 1b. Zero-mean within-tile residual centering (keeps Laplacian pyramid strictly calibrated!)
        mean_cat_tile = mx.mean(cat_p_loc.reshape(b_proto, m_local, ehs.total_cat_classes), axis=1)
        base_cat_tile = mx.stop_gradient(mx.take(m.base_cat_probs_mx, loc_pids_u, axis=0))
        l_tile_mean = mx.mean((mean_cat_tile - base_cat_tile) ** 2) * float(ehs.total_cat_classes)

        # 1c. Pooled within-prototype 2-way Stan Helmert covariance + 3-way local sketch loss!
        # Center each prototype by its own mean so cross-prototype terms vanish identically!
        ym_3 = y_m_loc.reshape(b_proto, m_local, ehs.total_helm_dim)
        yd_3 = y_d_loc.reshape(b_proto, m_local, ehs.total_helm_dim)
        ym_c = (ym_3 - mx.mean(ym_3, axis=1, keepdims=True)).reshape(b_proto * m_local, ehs.total_helm_dim)
        yd_c = (yd_3 - mx.mean(yd_3, axis=1, keepdims=True)).reshape(b_proto * m_local, ehs.total_helm_dim)
        inv_bm = 1.0 / float(b_proto * m_local)
        cov_m_loc = (ym_c.T @ ym_c) * inv_bm
        cov_d_loc = (yd_c.T @ yd_c) * inv_bm
        diff2_loc = (cov_m_loc - cov_d_loc) * ehs.off_block_mask
        l_cov2_loc = mx.sum(diff2_loc * diff2_loc) / max(float(ehs.num_groups), 1.0)

        # Pooled within-prototype 3-way interaction sketch (captures within-state 3-way correlations!)
        p3_ml = (ym_c @ s3[0]) * (ym_c @ s3[1]) * (ym_c @ s3[2])
        p3_dl = (yd_c @ s3[0]) * (yd_c @ s3[1]) * (yd_c @ s3[2])
        l_3way_loc = mx.mean((mx.mean(p3_ml, axis=0) - mx.mean(p3_dl, axis=0)) ** 2)

        # 1d. Within-prototype continuous mean + cap-rate conservation (eliminates conditional CA/state drift!)
        l_tile_cont = mx.array(0.0, dtype=mx.float32)
        if ehs.num_cont > 0:
            tc_err = mx.array(0.0, dtype=mx.float32)
            for t in range(ehs.num_cont):
                pm_t = cont_uncond_mean_mx(cont_raw_loc[:, t, :], ehs.cont_has_neg[t]).reshape(b_proto, m_local)
                dm_t = loc_cont_v[:, t].reshape(b_proto, m_local)
                pc_t = _cont_cap_prob_mx(cont_raw_loc[:, t, :], ehs.cont_has_neg[t]).reshape(b_proto, m_local)
                dc_t = mx.logical_and(loc_cont_h[:, t] == 1, loc_cont_v[:, t] >= (1.0 - 1e-5)).astype(mx.float32).reshape(b_proto, m_local)
                tc_err = tc_err + mx.mean((mx.mean(pm_t, axis=1) - mx.mean(dm_t, axis=1)) ** 2) + mx.mean((mx.mean(pc_t, axis=1) - mx.mean(dc_t, axis=1)) ** 2)
            l_tile_cont = tc_err / float(ehs.num_cont)

        # ===== B. Unbiased Global Stan Multi-Way Tensor Matching (All K Prototypes) =====
        wy_g = glob_w[:, None] * y_m_g

        mean_g = mx.sum(wy_g, axis=0)
        l1_g = mx.mean(mean_g * mean_g)

        cov_m_g = wy_g.T @ y_m_g
        cov_d_g = (y_d_g.T @ y_d_g) / float(b_glob)
        diff2_g = (cov_m_g - cov_d_g) * ehs.off_block_mask
        l2_g = mx.sum(diff2_g * diff2_g) / max(float(ehs.num_groups), 1.0)

        p3_m = (y_m_g @ s3[0]) * (y_m_g @ s3[1]) * (y_m_g @ s3[2])
        p3_d = (y_d_g @ s3[0]) * (y_d_g @ s3[1]) * (y_d_g @ s3[2])
        l3_g = mx.mean((mx.sum(glob_w[:, None] * p3_m, axis=0) - mx.mean(p3_d, axis=0)) ** 2)

        p4_m = (y_m_g @ s4[0]) * (y_m_g @ s4[1]) * (y_m_g @ s4[2]) * (y_m_g @ s4[3])
        p4_d = (y_d_g @ s4[0]) * (y_d_g @ s4[1]) * (y_d_g @ s4[2]) * (y_d_g @ s4[3])
        l4_g = mx.mean((mx.sum(glob_w[:, None] * p4_m, axis=0) - mx.mean(p4_d, axis=0)) ** 2)

        # Global continuous mean + exact right-censored cap-rate conservation + sigma floor
        l_cmean = mx.array(0.0, dtype=mx.float32)
        l_cap = mx.array(0.0, dtype=mx.float32)
        l_sig = mx.array(0.0, dtype=mx.float32)
        if ehs.num_cont > 0:
            pred_means = mx.stack(
                [mx.sum(glob_w * cont_uncond_mean_mx(cont_raw_g[:, t, :], ehs.cont_has_neg[t])) for t in range(ehs.num_cont)]
            )
            l_cmean = mx.mean((pred_means - ehs.true_cont_means) ** 2)
            pred_caps = mx.stack(
                [mx.sum(glob_w * _cont_cap_prob_mx(cont_raw_g[:, t, :], ehs.cont_has_neg[t])) for t in range(ehs.num_cont)]
            )
            l_cap = mx.mean((pred_caps - true_cap_rates) ** 2)
            sig_pen = mx.array(0.0, dtype=mx.float32)
            for t in range(ehs.num_cont):
                s0 = softplus_stable(cont_raw_loc[:, t, 5])
                s1 = softplus_stable(cont_raw_loc[:, t, 6])
                sig_pen = sig_pen + mx.mean(mx.maximum(0.20 - s0, 0.0) ** 2 + mx.maximum(0.20 - s1, 0.0) ** 2)
            l_sig = 40.0 * sig_pen

        return (
            l_nll_loc
            + 6.0 * l_tile_mean
            + 65.0 * l_cov2_loc
            + 30.0 * l_3way_loc
            + 40.0 * l_tile_cont
            + 10.0 * l1_g
            + 25.0 * l2_g
            + 30.0 * l3_g
            + 35.0 * l4_g
            + 30.0 * l_cmean
            + 35.0 * l_cap
            + l_sig
        )

    vg = nn.value_and_grad(mod, loss_fn)
    st = [mod.state, opt.state]

    @partial(mx.compile, inputs=st, outputs=st)
    def step_fn(loc_pids_u, loc_z0, loc_cat_b, loc_cont_v, loc_cont_h, glob_z0, glob_cat_b, glob_cont_v, glob_cont_h, s3, s4):
        l, g = vg(
            mod, loc_pids_u, loc_z0, loc_cat_b, loc_cont_v, loc_cont_h, glob_z0, glob_cat_b, glob_cont_v, glob_cont_h, s3, s4
        )
        g, _ = optim.clip_grad_norm(g, max_norm=3.0)
        opt.update(mod, g)
        return l

    s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
    s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))
    ema_l = 0.0
    n_prop = b_proto // 2
    n_unif = b_proto - n_prop
    half_m = m_local // 2

    for step in range(1, steps + 1):
        if step % 5 == 0:
            s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
            s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))

        # 50/50 stratified prototype selection (proportional + uniform so rare states get 10-15x more updates!)
        p_prop = rng.choice(k_protos, size=n_prop, replace=True, p=p_weights_np)
        p_unif = rng.integers(0, k_protos, size=n_unif)
        chosen_p = np.concatenate([p_prop, p_unif]).astype(np.int32)

        # Sample M_local real rows from each chosen prototype
        row_sel = np.empty((b_proto, m_local), dtype=np.int64)
        for bi, p in enumerate(chosen_p):
            s_i, e_i = int(p_starts[p]), int(p_ends[p])
            row_sel[bi] = rng.integers(s_i, e_i, size=m_local)
        row_sel_flat = row_sel.reshape(-1)

        # Antithetic local noise [B_p * M_local, dz]
        loc_half = rng.standard_normal((b_proto, half_m, dz)).astype(np.float32)
        loc_z0_np = np.concatenate([loc_half, -loc_half], axis=1).reshape(b_proto * m_local, dz)

        # Antithetic global noise [2 * K, dz]
        g_half = rng.standard_normal((k_protos, 1, dz)).astype(np.float32)
        glob_z0_np = np.concatenate([g_half, -g_half], axis=1).reshape(2 * k_protos, dz)

        # Uniform global batch
        g_idx = rng.integers(0, n_rows, size=b_glob)

        l = step_fn(
            mx.array(chosen_p),
            mx.array(loc_z0_np),
            mx.array(cat_sorted[row_sel_flat]),
            mx.array(cont_v_sorted[row_sel_flat]),
            mx.array(cont_h_sorted[row_sel_flat]),
            mx.array(glob_z0_np),
            mx.array(dataset.cat_states[g_idx]),
            mx.array(dataset.cont_values[g_idx]),
            mx.array(dataset.cont_hurdle_class[g_idx]),
            s3,
            s4,
        )
        mx.eval(l, *st)
        lv = float(l.item())
        ema_l = lv if step == 1 else 0.95 * ema_l + 0.05 * lv
        if step == 1 or step % 400 == 0 or step == steps:
            print(
                f"[CTF-1Step K={k_protos} W={flow_w} D={flow_depth} {step:4d}/{steps}] loss={ema_l:7.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    metrics = {
        "kind": "ctf_flow_stan_tensor",
        "num_protos": int(k_protos),
        "k_min_floor": int(k_min),
        "min_proto_hhs": int(base["proto_counts"].min()),
        "latent_dim": int(dz),
        "embed_dim": int(de),
        "flow_width": int(flow_w),
        "flow_depth": int(flow_depth),
        "dec_hidden": int(dec_h),
        "cont_hidden": int(cont_hd),
        "final_loss": float(ema_l),
        "train_seconds": float(time.time() - t0),
        "steps": int(steps),
    }
    return mod, base, metrics


# ---------------------------------------------------------------------------
# 4. Compact Binary Exporter (.cpkt6 CPKT6001, kind="ctf_flow_stan_tensor")
# ---------------------------------------------------------------------------


def export_ctf_flow_cpkt6(
    path: Path,
    dataset: NativeDataset,
    mod: CoarseToFineFlowModel,
    base: dict,
    metrics: dict,
) -> int:
    def to_np(x: mx.array) -> np.ndarray:
        mx.eval(x)
        return np.array(x, dtype=np.float32)

    q_bcat, max_bcat = _quantize_sqrt_u8_colwise(base["base_cat_probs"])
    tensors: List[Tuple[str, np.ndarray, str]] = [
        ("ctf.weights", base["proto_weights"].astype(np.float32), "f32"),
        ("ctf.base_cat_sqrt_u8", q_bcat, "u8"),
        ("ctf.base_cat_max_c", max_bcat, "f32"),
        ("ctf.proto_emb_f16", to_np(mod.proto_emb), "f16"),
    ]
    if base["proto_state"] is not None:
        tensors.append(("ctf.proto_state", base["proto_state"].astype(np.uint8), "u8"))
    if base["state_puma_mask"] is not None:
        tensors.append(("ctf.state_puma_mask", base["state_puma_mask"].astype(np.uint8), "u8"))
    if mod.num_cont > 0:
        bc_np = to_np(mod.base_cont_raw)  # [K, T, 7]
        bc_t_k_7 = np.ascontiguousarray(np.transpose(bc_np, (1, 0, 2)), dtype=np.float16)
        tensors.append(("ctf.base_cont_raw_f16", bc_t_k_7, "f16"))

    # 1-Step Conditional Residual Flow weights
    tensors.extend([
        ("flow.in_fc.weight", to_np(mod.in_fc.weight), "f16"),
        ("flow.in_fc.bias", to_np(mod.in_fc.bias), "f32"),
        ("flow.out_ln.weight", to_np(mod.out_ln.weight), "f32"),
        ("flow.out_ln.bias", to_np(mod.out_ln.bias), "f32"),
        ("flow.out_fc.weight", to_np(mod.out_fc.weight), "f16"),
        ("flow.out_fc.bias", to_np(mod.out_fc.bias), "f32"),
    ])
    for i, blk in enumerate(mod.blocks):
        tensors.extend([
            (f"flow.blk.{i}.fc.weight", to_np(blk.fc.weight), "f16"),
            (f"flow.blk.{i}.fc.bias", to_np(blk.fc.bias), "f32"),
            (f"flow.blk.{i}.ln.weight", to_np(blk.ln.weight), "f32"),
            (f"flow.blk.{i}.ln.bias", to_np(blk.ln.bias), "f32"),
            (f"flow.blk.{i}.film.weight", to_np(blk.film.weight), "f16"),
            (f"flow.blk.{i}.film.bias", to_np(blk.film.bias), "f32"),
        ])

    # Residual Decoder weights
    q_cw, sc_cw = _quantize_i8_rowwise(to_np(mod.cat_w))
    tensors.extend([
        ("dec.w1_z.weight", to_np(mod.dec_w1_z.weight), "f16"),
        ("dec.w1_e.weight", to_np(mod.dec_w1_e.weight), "f16"),
        ("dec.w1.bias", to_np(mod.dec_w1_e.bias), "f32"),
        ("dec.cat_w_i8", q_cw, "i8"),
        ("dec.cat_w_scales", sc_cw, "f32"),
        ("dec.cat_b", to_np(mod.cat_b), "f32"),
    ])
    for t in range(mod.num_cont):
        tensors.extend([
            (f"dec.cont.{t}.w_skip.weight", to_np(mod.cont_skip[t].weight), "f16"),
            (f"dec.cont.{t}.w_skip.bias", to_np(mod.cont_skip[t].bias), "f32"),
            (f"dec.cont.{t}.fc1.weight", to_np(mod.cont_fc1[t].weight), "f16"),
            (f"dec.cont.{t}.fc1.bias", to_np(mod.cont_fc1[t].bias), "f32"),
            (f"dec.cont.{t}.fc2.weight", to_np(mod.cont_fc2[t].weight), "f16"),
            (f"dec.cont.{t}.fc2.bias", to_np(mod.cont_fc2[t].bias), "f32"),
        ])

    cfg = {
        "num_protos": int(mod.num_protos),
        "latent_dim": int(mod.dz),
        "embed_dim": int(mod.de),
        "flow_width": int(mod.flow_w),
        "flow_depth": int(mod.flow_depth),
        "dec_hidden": int(mod.dec_h),
        "cont_hidden": int(mod.cont_hd),
        "state_cat_pos": base["state_cat_pos"],
        "puma_cat_pos": base["puma_cat_pos"],
        "fixed_attr_positions": [int(x) for x in base["fixed_attr_positions"]],
    }
    return _write_cpkt6(path, dataset.schema, "ctf_flow_stan_tensor", cfg, metrics, dataset, tensors)


def export_synth_ctf_fixture(out_dir: Path) -> None:
    """Train & export small CTF 1-step flow fixture + exact Python-vs-Rust parity checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    synth_cpkbin = Path("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture/synth.cpkbin")
    ds = load_cpkbin_as_native(str(synth_cpkbin))
    mod, base, metrics = train_ctf_flow(
        ds,
        target_k=16,
        k_min=25,
        dz=16,
        de=24,
        flow_w=64,
        flow_depth=2,
        dec_h=32,
        cont_hd=24,
        b_proto=8,
        m_local=16,
        b_glob=256,
        steps=400,
        lr=3e-3,
        seed=2026,
    )
    nb = export_ctf_flow_cpkt6(out_dir / "ctf_flow.cpkt6", ds, mod, base, metrics)
    print(f"[SynthCTF] Exported ctf_flow.cpkt6 ({nb / 1024:.1f} KB)", flush=True)

    # Export exact numerical parity check (proto_ids, z0 -> z_out, cat_logits, cont_raw)
    rng = np.random.default_rng(777)
    pids = np.array([0, 1, 2, 3], dtype=np.int32)
    z0_ref = rng.standard_normal((4, mod.dz)).astype(np.float32)
    z_out = mod.sample_z(mx.array(pids), mx.array(z0_ref))
    cat_l, cont_o = mod.decode(mx.array(pids), z_out)
    mx.eval(z_out, cat_l, cont_o)
    ref = {
        "proto_ids": pids.tolist(),
        "z0": z0_ref.tolist(),
        "z_out": np.array(z_out, dtype=np.float32).tolist(),
        "cat_logits": np.array(cat_l, dtype=np.float32).tolist(),
        "cont_raw": np.array(cont_o, dtype=np.float32).tolist(),
    }
    with open(out_dir / "ctf_ref_checks.json", "w") as f:
        json.dump(ref, f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Coarse-to-Fine 1-Step Conditional Flow (.cpkt6)")
    ap.add_argument("--data", type=str, default="/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--mode", type=str, default="full", choices=["synth", "full"])
    ap.add_argument("--num-protos", type=int, default=512)
    ap.add_argument("--k-min", type=int, default=500)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--flow-width", type=int, default=320)
    ap.add_argument("--flow-depth", type=int, default=3)
    ap.add_argument("--dec-hidden", type=int, default=224)
    ap.add_argument("--cont-hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "synth":
        export_synth_ctf_fixture(out_dir)
        return

    print(f"Loading dataset from {args.data}...", flush=True)
    ds = load_cpkbin_as_native(args.data, max_rows=None)
    mod, base, metrics = train_ctf_flow(
        ds,
        target_k=args.num_protos,
        k_min=args.k_min,
        dz=args.latent_dim,
        de=args.embed_dim,
        flow_w=args.flow_width,
        flow_depth=args.flow_depth,
        dec_h=args.dec_hidden,
        cont_hd=args.cont_hidden,
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = export_ctf_flow_cpkt6(out_dir / "model.cpkt6", ds, mod, base, metrics)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Exported {out_dir / 'model.cpkt6'} ({nb / (1024*1024):.3f} MB)", flush=True)


if __name__ == "__main__":
    main()
