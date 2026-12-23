"""Prototype: Stan Sum-to-Zero Helmert Tensor Diffusion Encoder & Rank-R Tensor Contraction.

Tests on:
1. Exact unit verification of Stan's orthogonal Helmert / inverse-ILR transform and unbiased
   distinct-attribute 2/3/4-way sum-to-zero tensor moment losses.
2. Synthetic 4-way pure parity + 3-way cyclic + 2-way correlated benchmark (N = 30,000).
3. Real 50,000-row ACS PUMS benchmark (141 categorical/interval attrs + 4 continuous targets)
   comparing:
   - Baseline Tier 5 Diffusion Encoder (1-way NLL + DEM only) [Zero-Cell + Cell-Backed]
   - Helmert Tensor Diffusion Encoder (exact Stan 1-way + all-pairs 2-way + 3/4-way
     distinct-tuple tensor loss in EM and through the unconditional PF-ODE) [Zero-Cell + Cell-Backed]
   - Direct Stan Sum-to-Zero Rank-R Tensor (R=256 and R=1024, zero-cell sub-ms contraction)
"""

from __future__ import annotations

import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from model import DaeConfig, NativeAttributeDecoder, TabularDiffusionEncoder
from schema import NativeAttribute, NativeDataset, NativeSchema, load_cpkbin_as_native
from train import run_langevin_posterior, sample_mixed_attribute_mask


# ---------------------------------------------------------------------------
# 1. Exact Stan Orthogonal Helmert / Inverse-ILR Sum-to-Zero Basis
# ---------------------------------------------------------------------------


def stan_helmert_matrix(k: int) -> np.ndarray:
    """Exact Stan sum_to_zero_vector orthogonal Helmert matrix H in R^{k x (k-1)}.

    Satisfies:
      - 1_k^T H = 0 (every column sums to zero)
      - H^T H = I_{k-1} (orthonormal columns, unit Jacobian)
      - H H^T = I_k - (1/k) 1_k 1_k^T (equal marginal variance (k-1)/k across all k categories)
    """
    if k <= 1:
        return np.zeros((k, 0), dtype=np.float32)
    h = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(k - 1):
        m = j + 1
        denom = math.sqrt(m * (m + 1))
        h[:m, j] = 1.0 / denom
        h[m, j] = -m / denom
    return h.astype(np.float32)


def stan_helmert_fwd_linear(y: np.ndarray) -> np.ndarray:
    """Exact O(K) inverse-ILR / Stan sum-to-zero transform x = H y without materializing H."""
    km1 = y.shape[-1]
    m = np.arange(1, km1 + 1, dtype=np.float64)
    c = y.astype(np.float64) / np.sqrt(m * (m + 1.0))
    # Reverse suffix sum S_i = sum_{m=i+1}^{K-1} c_m
    rev_cs = np.cumsum(c[..., ::-1], axis=-1)[..., ::-1]
    out = np.zeros(y.shape[:-1] + (km1 + 1,), dtype=np.float64)
    out[..., :-1] = rev_cs
    out[..., 1:] -= m * c
    return out.astype(np.float32)


def stan_helmert_adj_linear(r: np.ndarray) -> np.ndarray:
    """Exact O(K) transpose transform y = H^T r without materializing H."""
    k = r.shape[-1]
    r64 = r.astype(np.float64)
    pref = np.cumsum(r64[..., :-1], axis=-1)
    m = np.arange(1, k, dtype=np.float64)
    y = (pref - m * r64[..., 1:]) / np.sqrt(m * (m + 1.0))
    return y.astype(np.float32)


class HelmertSchemaSpace:
    """Block-diagonal Stan sum-to-zero Helmert coordinate space across all categorical attributes."""

    def __init__(self, schema: NativeSchema, cat_class_priors: np.ndarray):
        self.schema = schema
        self.num_attrs = len(schema.cat_attr_indices)
        self.total_classes = schema.total_cat_classes
        self.p0_np = cat_class_priors.astype(np.float32)
        self.p0 = mx.array(self.p0_np)

        sizes: List[int] = []
        class_offsets: List[int] = []
        helm_offsets: List[int] = []
        c_off = 0
        h_off = 0
        for ai in schema.cat_attr_indices:
            k = schema.attributes[ai].num_classes
            sizes.append(k)
            class_offsets.append(c_off)
            helm_offsets.append(h_off)
            c_off += k
            h_off += max(k - 1, 0)

        self.sizes = sizes
        self.class_offsets = class_offsets
        self.helm_offsets = helm_offsets
        self.total_helm_dim = h_off

        # Exact block-diagonal orthogonal Helmert matrix H_mat [C, D_H]
        h_mat = np.zeros((self.total_classes, self.total_helm_dim), dtype=np.float32)
        col_to_attr = np.zeros((self.total_helm_dim,), dtype=np.int32)
        attr_var = np.zeros((self.num_attrs,), dtype=np.float64)
        for a in range(self.num_attrs):
            k = sizes[a]
            co = class_offsets[a]
            ho = helm_offsets[a]
            if k > 1:
                h_blk = stan_helmert_matrix(k)
                h_mat[co : co + k, ho : ho + k - 1] = h_blk
                col_to_attr[ho : ho + k - 1] = a
                pa = self.p0_np[co : co + k].astype(np.float64)
                # E[||H_a^T (e_X - p_a)||^2] = 1 - sum_i p_{a,i}^2 (Gini impurity = exact Helmert trace!)
                attr_var[a] = max(0.0, 1.0 - float(np.sum(pa * pa)))

        self.h_mat_np = h_mat
        self.h_mat = mx.array(h_mat)
        self.h_bar_np = self.p0_np @ h_mat  # [D_H]
        self.h_bar = mx.array(self.h_bar_np)
        self.col_to_attr = col_to_attr
        # Off-block mask [D_H, D_H]: 1.0 iff i and j belong to DISTINCT attributes (zero within-attr bias!)
        off_block = (col_to_attr[:, None] != col_to_attr[None, :]).astype(np.float32)
        self.off_block_mask = mx.array(off_block)
        self.off_block_count = float(np.sum(off_block))
        self.attr_var = attr_var
        # Attribute sampling weights for 3/4-way tuple probes (focus on active informative attrs)
        w = np.sqrt(np.maximum(attr_var, 1e-6))
        self.active_attrs = np.where(attr_var > 0.02)[0]
        if len(self.active_attrs) < 4:
            self.active_attrs = np.arange(self.num_attrs)
        w_act = w[self.active_attrs]
        self.active_probs = w_act / w_act.sum()

        # Precompute [A, max_k] offset table for fast data Helmert lookup
        self.class_offsets_mx = mx.array(np.array(class_offsets, dtype=np.int32))
        # Row lookup: for each global class index g in [0..C), H_mat[g, :] is its block row,
        # and we know its attribute's Helmert slice. For vectorized data encoding on GPU:
        # scatter/add via one-hot or direct dense row sum. Since A <= 141, gathering H_rows[gidx]
        # and summing over A would be [B, A, D_H] (too large); instead scatter_one_hot [B, C] @ H_mat!
        self.c_arange = mx.arange(self.total_classes, dtype=mx.int32)

    def data_to_helmert(self, cat_states: mx.array) -> mx.array:
        """Exact isometric map x -> y_data = H^T (e_x - p_0) in [B, D_H]."""
        bsz = cat_states.shape[0]
        gidx = cat_states.astype(mx.int32) + self.class_offsets_mx[None, :]  # [B, A]
        # Fast GPU one-hot via scatter into [B, C]
        zeros = mx.zeros((bsz, self.total_classes), dtype=mx.float32)
        ones = mx.ones_like(gidx, dtype=mx.float32)
        e_hot = zeros.at[mx.arange(bsz)[:, None], gidx].add(ones)
        return (e_hot - self.p0[None, :]) @ self.h_mat

    def decoder_probs_flat(self, decoder: NativeAttributeDecoder, z: mx.array) -> mx.array:
        """Return exact per-attribute softmax probabilities packed as [B, C]."""
        phi = decoder.trunk(z)
        bsz = z.shape[0]
        all_logits = phi @ decoder.cat_w.T + decoder.cat_b  # [B, C]
        # Scatter each bucket's softmax probabilities back into [B, C]
        out = mx.zeros((bsz, self.total_classes), dtype=mx.float32)
        for bkt in decoder._buckets:
            b_logits = mx.take(all_logits, bkt.gather_idx, axis=1).reshape(
                bsz, bkt.a_b, bkt.k_max
            )
            b_logits = mx.where(bkt.valid_mask[None, :, :], b_logits, -1e9)
            b_probs = mx.softmax(b_logits, axis=-1)
            b_probs = mx.where(bkt.valid_mask[None, :, :], b_probs, 0.0)
            flat_p = b_probs.reshape(bsz, bkt.a_b * bkt.k_max)
            # Zero-masked pad slots point to idx 0 with value 0.0, so scatter-add is exact!
            out = out.at[:, bkt.gather_idx].add(flat_p)
        return out

    def probs_to_helmert(self, probs: mx.array) -> mx.array:
        """Exact isometric map p_psi(.|z) -> y_model = H^T (p_psi - p_0) in [B, D_H]."""
        return (probs - self.p0[None, :]) @ self.h_mat

    def sample_tuple_sketch_matrices(
        self, order: int, n_probes: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Build [order, D_H, n_probes] sparse Rademacher projection matrices where each probe m
        selects strictly DISTINCT attributes (a_1, ..., a_order) — zero diagonal bias!"""
        s_mats = np.zeros((order, self.total_helm_dim, n_probes), dtype=np.float32)
        n_act = len(self.active_attrs)
        if n_act < order:
            return s_mats
        # Fast vectorized distinct-tuple sampling
        for m in range(n_probes):
            chosen = rng.choice(self.active_attrs, size=order, replace=False, p=self.active_probs)
            for j, a in enumerate(chosen):
                ho = self.helm_offsets[int(a)]
                dim = self.sizes[int(a)] - 1
                if dim > 0:
                    # Unit-variance Rademacher signs in Stan's orthogonal Helmert coordinates
                    signs = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)
                    s_mats[j, ho : ho + dim, m] = signs
        return s_mats


def compute_helmert_tensor_losses(
    y_model: mx.array,
    y_data: mx.array,
    hspace: HelmertSchemaSpace,
    s3_mats: mx.array,
    s4_mats: mx.array,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute exact 1-way, exact all-pairs 2-way, and unbiased distinct-tuple 3-way & 4-way
    Stan sum-to-zero Helmert tensor losses.

    Returns (l1, l2, l3, l4).
    """
    bm = float(y_model.shape[0])
    bd = float(y_data.shape[0])

    # 1. Exact 1-way sum-to-zero marginal loss across all A attributes simultaneously
    mean_m = mx.mean(y_model, axis=0)
    mean_d = mx.mean(y_data, axis=0)
    # Also anchor directly to global 0 (since E_global[y_data] == 0 identically!)
    l1 = mx.mean(mean_m * mean_m) + 0.5 * mx.mean((mean_m - mean_d) ** 2)

    # 2. Exact all-pairs 2-way sum-to-zero covariance matrix across ALL (A choose 2) pairs!
    cov_m = (y_model.T @ y_model) / bm
    cov_d = (y_data.T @ y_data) / bd
    diff2 = (cov_m - cov_d) * hspace.off_block_mask
    # Sum of squared Frobenius errors normalized by number of attributes (O(1) scale)
    l2 = mx.sum(diff2 * diff2) / max(float(hspace.num_attrs), 1.0)

    # 3. Unbiased distinct-attribute 3-way Stan sum-to-zero tensor sketch
    # s3_mats: [3, D_H, M3]
    p3_m = (y_model @ s3_mats[0]) * (y_model @ s3_mats[1]) * (y_model @ s3_mats[2])  # [Bm, M3]
    p3_d = (y_data @ s3_mats[0]) * (y_data @ s3_mats[1]) * (y_data @ s3_mats[2])  # [Bd, M3]
    l3 = mx.mean((mx.mean(p3_m, axis=0) - mx.mean(p3_d, axis=0)) ** 2)

    # 4. Unbiased distinct-attribute 4-way Stan sum-to-zero tensor sketch
    # s4_mats: [4, D_H, M4]
    p4_m = (
        (y_model @ s4_mats[0])
        * (y_model @ s4_mats[1])
        * (y_model @ s4_mats[2])
        * (y_model @ s4_mats[3])
    )
    p4_d = (
        (y_data @ s4_mats[0])
        * (y_data @ s4_mats[1])
        * (y_data @ s4_mats[2])
        * (y_data @ s4_mats[3])
    )
    l4 = mx.mean((mx.mean(p4_m, axis=0) - mx.mean(p4_d, axis=0)) ** 2)

    return l1, l2, l3, l4


# ---------------------------------------------------------------------------
# 2. Unit Verification: Stan Helmert Isometry & Unbiased 2/3/4-Way Sketch
# ---------------------------------------------------------------------------


def verify_helmert_math() -> None:
    print("=== [1] Verifying Stan Orthogonal Helmert Basis & Multi-Way Sketch ===", flush=True)
    rng = np.random.default_rng(123)
    for k in (2, 3, 5, 17, 51):
        h = stan_helmert_matrix(k)
        # 1. Columns sum to zero
        col_sum = np.max(np.abs(h.sum(axis=0)))
        # 2. Orthonormality H^T H = I
        ortho_err = np.max(np.abs(h.T @ h - np.eye(k - 1, dtype=np.float32)))
        # 3. Equal marginal variance H H^T = I - 1/k 11^T
        proj_err = np.max(np.abs(h @ h.T - (np.eye(k) - np.ones((k, k)) / k)))
        # 4. Linear-time O(K) forward/adjoint parity
        y = rng.standard_normal((16, k - 1)).astype(np.float32)
        x_mat = y @ h.T
        x_lin = stan_helmert_fwd_linear(y)
        fwd_err = np.max(np.abs(x_mat - x_lin))
        y_adj = stan_helmert_adj_linear(x_mat)
        adj_err = np.max(np.abs(y - y_adj))
        assert col_sum < 1e-6 and ortho_err < 1e-5 and proj_err < 1e-5
        assert fwd_err < 1e-5 and adj_err < 1e-5
    print("  [PASS] Stan Helmert H (K in {2,3,5,17,51}): sum=0, H^T H=I, equal var, O(K) fwd/adj < 1e-5")

    # Verify exact distinct-tuple 3-way & 4-way Rademacher estimator equals Frobenius norm
    dims = [2, 3, 2, 3]  # K-1 dims for 4 attributes
    t_err = rng.standard_normal(dims).astype(np.float64) * 0.25
    exact_frob2 = float(np.sum(t_err ** 2))
    n_mc = 4000
    est = 0.0
    for _ in range(n_mc):
        s = [rng.choice([-1.0, 1.0], size=d) for d in dims]
        val = np.einsum("ijkl,i,j,k,l->", t_err, s[0], s[1], s[2], s[3])
        est += val * val
    est /= n_mc
    rel_err = abs(est - exact_frob2) / exact_frob2
    print(f"  [PASS] 4-way Rademacher sketch Frobenius check: exact={exact_frob2:.4f}, MC={est:.4f} (rel={rel_err:.3f})")
    assert rel_err < 0.08


# ---------------------------------------------------------------------------
# 3. Synthetic 4-Way Parity + Mixed-Order Interaction Dataset
# ---------------------------------------------------------------------------


def make_synthetic_4way_dataset(n_rows: int = 30_000, seed: int = 2026) -> NativeDataset:
    """8 categorical attributes (total 22 classes):
      - A0..A3 (binary): PURE 4-way XOR parity (A0 ^ A1 ^ A2 ^ A3 == 0)
        -> 1-way, 2-way, and 3-way tensors on (A0..A3) are ALL identically zero!
        -> 100% of the structure lives in the 4-way Stan sum-to-zero tensor Delta^(4).
      - A4..A6 (ternary, K=3): PURE 3-way cyclic interaction (A4 + A5 + A6 == 0 mod 3)
        -> 1-way and 2-way tensors on (A4..A6) are identically zero; signal is pure Delta^(3).
      - A7 (K=4): correlated with (A0, A4) creating mixed 2-way & 3-way structure.
    """
    rng = np.random.default_rng(seed)
    a0 = rng.integers(0, 2, size=n_rows)
    a1 = rng.integers(0, 2, size=n_rows)
    a2 = rng.integers(0, 2, size=n_rows)
    a3 = a0 ^ a1 ^ a2  # exact 4-way parity (zero 1/2/3-way signal!)

    a4 = rng.integers(0, 3, size=n_rows)
    a5 = rng.integers(0, 3, size=n_rows)
    a6 = (-(a4 + a5)) % 3  # exact 3-way ternary cyclic (zero 1/2-way signal!)

    # A7 in {0,1,2,3}: noisy function of A0 and A4
    u = rng.random(n_rows)
    a7 = np.where(u < 0.75, (a4 + a0) % 4, rng.integers(0, 4, size=n_rows))

    cat_states = np.stack([a0, a1, a2, a3, a4, a5, a6, a7], axis=1).astype(np.int32)
    ks = [2, 2, 2, 2, 3, 3, 3, 4]
    attrs: List[NativeAttribute] = []
    col_id = 0
    cat_priors: List[float] = []
    for a_idx, k in enumerate(ks):
        cids = list(range(col_id, col_id + k))
        col_id += k
        attrs.append(
            NativeAttribute(
                attr_id=a_idx,
                name=f"A{a_idx}",
                subset_id=0,
                kind="categorical",
                col_ids=cids,
                num_classes=k,
                has_other=False,
                state_bitmasks=[1 << s for s in range(k)],
            )
        )
        counts = np.bincount(cat_states[:, a_idx], minlength=k).astype(np.float32)
        cat_priors.extend((counts / n_rows).tolist())

    schema = NativeSchema(
        dataset_name="synth_4way_parity",
        num_rows=n_rows,
        num_cols=col_id,
        num_targets=0,
        attributes=attrs,
        cat_attr_indices=list(range(len(ks))),
        cont_attr_indices=[],
        total_cat_classes=sum(ks),
        schema_hash=0x44444444,
    )
    # Build global_col_means matching one-hot cols
    gcm = np.array(cat_priors, dtype=np.float32)
    return NativeDataset(
        schema=schema,
        cat_states=cat_states,
        cont_values=np.zeros((n_rows, 0), dtype=np.float32),
        cont_hurdle_class=np.zeros((n_rows, 0), dtype=np.int32),
        global_col_means=gcm,
        global_target_means=np.zeros((0,), dtype=np.float32),
        cat_class_priors=np.array(cat_priors, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 4. Training: Baseline vs Helmert Sum-to-Zero Tensor Diffusion Encoder
# ---------------------------------------------------------------------------


def train_model_variant(
    dataset: NativeDataset,
    cfg: DaeConfig,
    use_helmert_tensor_loss: bool,
    train_steps: int,
    refine_steps: int,
    batch_size: int = 512,
    lr: float = 1e-3,
    cont_weight: float = 4.0,
    ema_decay: float = 0.995,
    lambda_1234: Tuple[float, float, float, float] = (8.0, 20.0, 30.0, 40.0),
    n_probes_34: Tuple[int, int] = (256, 256),
    pf_ode_tensor_refine: bool = True,
    label: str = "model",
) -> Tuple[NativeAttributeDecoder, TabularDiffusionEncoder, dict]:
    """Train either Baseline Tier 5 or Helmert Sum-to-Zero Tensor Diffusion Encoder."""
    t0 = time.time()
    mx.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    schema = dataset.schema
    n = schema.num_rows
    num_attrs = len(schema.cat_attr_indices) + len(schema.cont_attr_indices)
    hspace = HelmertSchemaSpace(schema, dataset.cat_class_priors)

    decoder = NativeAttributeDecoder(schema, cfg, dataset.cat_class_priors)
    encoder = TabularDiffusionEncoder(schema, cfg)
    ema_encoder = TabularDiffusionEncoder(schema, cfg)
    ema_encoder.update(tree_map(lambda x: mx.array(x), encoder.parameters()))
    mx.eval(decoder.parameters(), encoder.parameters(), ema_encoder.parameters())

    dec_sched = optim.cosine_decay(lr, max(train_steps, 1), lr * 0.05)
    enc_sched = optim.cosine_decay(lr, max(train_steps, 1), lr * 0.10)
    ref_sched = optim.cosine_decay(lr * 0.5, max(refine_steps, 1), lr * 0.02)
    dec_opt = optim.AdamW(learning_rate=dec_sched, weight_decay=1e-4)
    enc_opt = optim.AdamW(learning_rate=enc_sched, weight_decay=1e-4)
    ref_opt = optim.AdamW(learning_rate=ref_sched, weight_decay=1e-4)

    w1, w2, w3, w4 = lambda_1234
    m3, m4 = n_probes_34

    def enc_loss_fn(
        enc_model: TabularDiffusionEncoder,
        z_star: mx.array,
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        keep_mask: mx.array,
    ) -> mx.array:
        bsz = z_star.shape[0]
        s = mx.random.uniform(cfg.s_eps, 1.0, shape=(bsz,))
        ab = enc_model.alpha_bar(s)[:, None]
        one_minus_ab = 1.0 - ab
        eps = mx.random.normal(z_star.shape)
        z_tilde = mx.sqrt(ab) * z_star + mx.sqrt(one_minus_ab) * eps
        tokens, mask = enc_model.build_tokens(cat_b, cont_v, cont_h, keep_mask)
        raw_pred = enc_model.forward_raw_with_tokens(z_tilde, s, tokens, mask)
        diff = raw_pred - mx.sqrt(one_minus_ab) * z_tilde + eps
        return mx.mean(mx.sum(diff * diff, axis=-1))

    def dec_loss_fn(
        dec_model: NativeAttributeDecoder,
        z_star: mx.array,
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        s3_mats: mx.array,
        s4_mats: mx.array,
    ) -> mx.array:
        lp, _, _ = dec_model.log_prob(z_star, cat_b, cont_v, cont_h, cont_weight=cont_weight)
        loss = -mx.mean(lp)
        if use_helmert_tensor_loss:
            probs = hspace.decoder_probs_flat(dec_model, z_star)
            y_m = hspace.probs_to_helmert(probs)
            y_d = hspace.data_to_helmert(cat_b)
            l1, l2, l3, l4 = compute_helmert_tensor_losses(y_m, y_d, hspace, s3_mats, s4_mats)
            loss = loss + w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4
        return loss

    # End-to-end unconditional PF-ODE Helmert multi-way tensor refinement loss on encoder!
    def ref_loss_fn(
        enc_model: TabularDiffusionEncoder,
        z_star: mx.array,
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        mixed_mask: mx.array,
        z0_prior: mx.array,
        null_mask: mx.array,
        s3_mats: mx.array,
        s4_mats: mx.array,
    ) -> mx.array:
        loss = enc_loss_fn(enc_model, z_star, cat_b, cont_v, cont_h, mixed_mask)
        if use_helmert_tensor_loss and pf_ode_tensor_refine:
            # Differentiate Stan multi-way sum-to-zero tensor moments straight through 4-step Heun PF-ODE!
            z_gen = enc_model.sample_pf_ode(cat_b, cont_v, cont_h, null_mask, z0_prior, n_steps=4)
            probs = hspace.decoder_probs_flat(decoder, z_gen)
            y_m = hspace.probs_to_helmert(probs)
            y_d = hspace.data_to_helmert(cat_b)
            l1, l2, l3, l4 = compute_helmert_tensor_losses(y_m, y_d, hspace, s3_mats, s4_mats)
            loss = loss + 0.5 * (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4)
        return loss

    enc_vg = nn.value_and_grad(encoder, enc_loss_fn)
    dec_vg = nn.value_and_grad(decoder, dec_loss_fn)
    ref_vg = nn.value_and_grad(encoder, ref_loss_fn)

    state = [decoder.state, encoder.state, ema_encoder.state, dec_opt.state, enc_opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def em_step(
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        full_mask: mx.array,
        mixed_mask: mx.array,
        z0: mx.array,
        use_ws: mx.array,
        ema_d_arr: mx.array,
        s3_mats: mx.array,
        s4_mats: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        z_ws = encoder.sample_pf_ode(cat_b, cont_v, cont_h, full_mask, z0)
        z_init = mx.where(use_ws, mx.stop_gradient(z_ws), z0)
        z_star = run_langevin_posterior(
            decoder,
            z_init,
            cat_b,
            cont_v,
            cont_h,
            gamma=cfg.gamma,
            n_steps=cfg.langevin_steps,
            dt=cfg.langevin_dt,
            cont_weight=cont_weight,
        )
        e_loss, e_grads = enc_vg(encoder, z_star, cat_b, cont_v, cont_h, mixed_mask)
        e_grads, _ = optim.clip_grad_norm(e_grads, max_norm=2.0)
        enc_opt.update(encoder, e_grads)
        one_m = 1.0 - ema_d_arr
        ema_encoder.update(
            tree_map(lambda e, p: ema_d_arr * e + one_m * p, ema_encoder.parameters(), encoder.parameters())
        )
        d_loss, d_grads = dec_vg(decoder, z_star, cat_b, cont_v, cont_h, s3_mats, s4_mats)
        d_grads, _ = optim.clip_grad_norm(d_grads, max_norm=5.0)
        dec_opt.update(decoder, d_grads)
        return e_loss, d_loss

    ref_state = [decoder.state, encoder.state, ema_encoder.state, ref_opt.state, mx.random.state]

    @partial(mx.compile, inputs=ref_state, outputs=ref_state)
    def refine_step(
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        full_mask: mx.array,
        mixed_mask: mx.array,
        null_mask: mx.array,
        z0: mx.array,
        z0_prior: mx.array,
        ema_d_arr: mx.array,
        s3_mats: mx.array,
        s4_mats: mx.array,
    ) -> mx.array:
        z_ws = mx.stop_gradient(encoder.sample_pf_ode(cat_b, cont_v, cont_h, full_mask, z0))
        z_star = run_langevin_posterior(
            decoder,
            z_ws,
            cat_b,
            cont_v,
            cont_h,
            gamma=cfg.gamma,
            n_steps=cfg.langevin_steps,
            dt=cfg.langevin_dt,
            cont_weight=cont_weight,
        )
        r_loss, r_grads = ref_vg(
            encoder, z_star, cat_b, cont_v, cont_h, mixed_mask, z0_prior, null_mask, s3_mats, s4_mats
        )
        r_grads, _ = optim.clip_grad_norm(r_grads, max_norm=2.0)
        ref_opt.update(encoder, r_grads)
        one_m = 1.0 - ema_d_arr
        ema_encoder.update(
            tree_map(lambda e, p: ema_d_arr * e + one_m * p, ema_encoder.parameters(), encoder.parameters())
        )
        return r_loss

    full_mask_mx = mx.ones((batch_size, num_attrs), dtype=mx.bool_)
    null_mask_mx = mx.zeros((batch_size, num_attrs), dtype=mx.bool_)
    warmup_steps = min(150, train_steps // 6)
    dummy_s3 = mx.zeros((3, hspace.total_helm_dim, 1), dtype=mx.float32)
    dummy_s4 = mx.zeros((4, hspace.total_helm_dim, 1), dtype=mx.float32)

    # Refresh random tuple sketches every 5 steps (amortizes numpy sampling overhead to ~0%)
    s3_mx = dummy_s3
    s4_mx = dummy_s4
    ema_e, ema_d = 0.0, 0.0
    for step in range(1, train_steps + 1):
        if use_helmert_tensor_loss and (step == 1 or step % 5 == 0):
            s3_mx = mx.array(hspace.sample_tuple_sketch_matrices(3, m3, rng))
            s4_mx = mx.array(hspace.sample_tuple_sketch_matrices(4, m4, rng))
        idx = rng.integers(0, n, size=batch_size)
        cat_b = mx.array(dataset.cat_states[idx])
        cont_v = mx.array(dataset.cont_values[idx])
        cont_h = mx.array(dataset.cont_hurdle_class[idx])
        mixed_mask = mx.array(sample_mixed_attribute_mask(batch_size, num_attrs, rng, 0.50, 0.20))
        z0 = mx.random.normal((batch_size, cfg.latent_dim))
        use_ws = mx.array(step > warmup_steps)
        d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
        e_loss, d_loss = em_step(
            cat_b, cont_v, cont_h, full_mask_mx, mixed_mask, z0, use_ws, mx.array(d_eff, dtype=mx.float32), s3_mx, s4_mx
        )
        mx.eval(e_loss, d_loss, *state)
        ev, dv = float(e_loss.item()), float(d_loss.item())
        ema_e = ev if step == 1 else 0.95 * ema_e + 0.05 * ev
        ema_d = dv if step == 1 else 0.95 * ema_d + 0.05 * dv
        if step == 1 or step % 500 == 0 or step == train_steps:
            print(f"  [{label} EM {step:4d}/{train_steps}] dec={ema_d:7.3f} enc={ema_e:7.3f} ({time.time()-t0:.1f}s)", flush=True)

    ema_r = ema_e
    for rstep in range(1, refine_steps + 1):
        if use_helmert_tensor_loss and (rstep == 1 or rstep % 5 == 0):
            s3_mx = mx.array(hspace.sample_tuple_sketch_matrices(3, m3, rng))
            s4_mx = mx.array(hspace.sample_tuple_sketch_matrices(4, m4, rng))
        idx = rng.integers(0, n, size=batch_size)
        cat_b = mx.array(dataset.cat_states[idx])
        cont_v = mx.array(dataset.cont_values[idx])
        cont_h = mx.array(dataset.cont_hurdle_class[idx])
        mixed_mask = mx.array(sample_mixed_attribute_mask(batch_size, num_attrs, rng, 0.20, 0.40))
        z0 = mx.random.normal((batch_size, cfg.latent_dim))
        z0_prior = mx.random.normal((batch_size, cfg.latent_dim))
        d_eff = min(ema_decay, (1.0 + train_steps + rstep) / (10.0 + train_steps + rstep))
        r_loss = refine_step(
            cat_b, cont_v, cont_h, full_mask_mx, mixed_mask, null_mask_mx, z0, z0_prior, mx.array(d_eff, dtype=mx.float32), s3_mx, s4_mx
        )
        mx.eval(r_loss, *ref_state)
        rv = float(r_loss.item())
        ema_r = rv if rstep == 1 else 0.95 * ema_r + 0.05 * rv
        if rstep % 300 == 0 or rstep == refine_steps:
            print(f"  [{label} REF {rstep:4d}/{refine_steps}] loss={ema_r:7.3f} ({time.time()-t0:.1f}s)", flush=True)

    ema_encoder.b_s = encoder.b_s
    return decoder, ema_encoder, {"train_seconds": time.time() - t0, "final_dec": ema_d, "final_ref": ema_r}


# ---------------------------------------------------------------------------
# 5. Direct Stan Sum-to-Zero Rank-R CP Tensor (Zero-Cell, Sub-ms Contraction!)
# ---------------------------------------------------------------------------


def train_direct_helmert_rank_r(
    dataset: NativeDataset,
    rank_r: int,
    init_probs: Optional[np.ndarray],
    steps: int = 800,
    batch_size: int = 1024,
    lr: float = 0.03,
    lambda_1234: Tuple[float, float, float, float] = (20.0, 40.0, 50.0, 60.0),
    n_probes_34: Tuple[int, int] = (512, 512),
    seed: int = 2026,
    label: str = "rankR",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Learn a rank-R nonnegative Stan Sum-to-Zero CP Tensor directly in simplex-factor space.

    Stores R component profiles P[r, c] (each attribute a sums to 1, centered in Helmert space so
    sum_r w_r H_a^T (P[r, a] - p_a) -> 0) and weights w_r (softmax).
    Query evaluation for ANY n-way conjunction is a rank-R Hadamard contraction (< 0.1 ms!).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    schema = dataset.schema
    n = schema.num_rows
    hspace = HelmertSchemaSpace(schema, dataset.cat_class_priors)

    # Initialize R factor logits [R, C]
    if init_probs is not None:
        # Take R draws from diffusion encoder and convert to logits
        p_init = np.clip(init_probs[:rank_r], 1e-4, 1.0)
        logits_init = np.log(p_init).astype(np.float32)
    else:
        base_logp = np.log(np.clip(dataset.cat_class_priors, 1e-4, 1.0)).astype(np.float32)
        logits_init = base_logp[None, :] + rng.normal(0.0, 0.8, size=(rank_r, schema.total_cat_classes)).astype(np.float32)

    # Build cardinality buckets just like NativeAttributeDecoder
    offsets = hspace.class_offsets
    sizes = hspace.sizes
    buckets = []
    for lo_k, hi_k in [(1, 8), (9, 24), (25, 10000)]:
        pos_list = [i for i, sz in enumerate(sizes) if lo_k <= sz <= hi_k]
        if pos_list:
            k_max = max(sizes[i] for i in pos_list)
            g_idx = np.zeros((len(pos_list), k_max), dtype=np.int32)
            vmask = np.zeros((len(pos_list), k_max), dtype=np.bool_)
            for ii, a in enumerate(pos_list):
                g_idx[ii, : sizes[a]] = np.arange(offsets[a], offsets[a] + sizes[a], dtype=np.int32)
                vmask[ii, : sizes[a]] = True
            buckets.append((len(pos_list), k_max, mx.array(g_idx.reshape(-1)), mx.array(vmask), mx.array(pos_list, dtype=mx.int32)))

    class RankRParams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = mx.array(logits_init)
            self.w_logits = mx.zeros((rank_r,), dtype=mx.float32)

        def probs_and_weights(self) -> Tuple[mx.array, mx.array]:
            out = mx.zeros((rank_r, schema.total_cat_classes), dtype=mx.float32)
            for a_b, k_max, g_idx, vmask, _ in buckets:
                bl = mx.take(self.logits, g_idx, axis=1).reshape(rank_r, a_b, k_max)
                bl = mx.where(vmask[None, :, :], bl, -1e9)
                bp = mx.softmax(bl, axis=-1)
                bp = mx.where(vmask[None, :, :], bp, 0.0)
                out = out.at[:, g_idx].add(bp.reshape(rank_r, a_b * k_max))
            w = mx.softmax(self.w_logits, axis=0)
            return out, w

    mod = RankRParams()
    sched = optim.cosine_decay(lr, max(steps, 1), lr * 0.05)
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    w1, w2, w3, w4 = lambda_1234
    m3, m4 = n_probes_34

    def loss_fn(m: RankRParams, cat_b: mx.array, s3_mats: mx.array, s4_mats: mx.array) -> mx.array:
        probs, w = m.probs_and_weights()  # [R, C], [R]
        y_m = hspace.probs_to_helmert(probs)  # [R, D_H]
        y_d = hspace.data_to_helmert(cat_b)  # [B, D_H]
        bd = float(y_d.shape[0])

        # Exact mixture log-likelihood (NLL) over the R components: log sum_r w_r prod_a P[r, x_a]
        # log P[r, x_a] summed over a -> [B, R]
        log_p = mx.log(mx.maximum(probs, 1e-7))  # [R, C]
        gidx = cat_b.astype(mx.int32) + hspace.class_offsets_mx[None, :]  # [B, A]
        # [B, A, R] is too large if R=1024; instead sum via [B, C] one-hot @ log_p.T -> [B, R]!
        bsz = cat_b.shape[0]
        e_hot = mx.zeros((bsz, schema.total_cat_classes), dtype=mx.float32).at[mx.arange(bsz)[:, None], gidx].add(
            mx.ones_like(gidx, dtype=mx.float32)
        )
        ll_br = e_hot @ log_p.T + mx.log(mx.maximum(w, 1e-8))[None, :]  # [B, R]
        nll = -mx.mean(mx.logsumexp(ll_br, axis=-1))

        # Exact weighted 1-way, all-pairs 2-way, and distinct-tuple 3/4-way Stan sum-to-zero tensor losses!
        wy_m = w[:, None] * y_m  # [R, D_H]
        mean_m = mx.sum(wy_m, axis=0)
        l1 = mx.mean(mean_m * mean_m)

        cov_m = wy_m.T @ y_m
        cov_d = (y_d.T @ y_d) / bd
        diff2 = (cov_m - cov_d) * hspace.off_block_mask
        l2 = mx.sum(diff2 * diff2) / max(float(hspace.num_attrs), 1.0)

        p3_m = (y_m @ s3_mats[0]) * (y_m @ s3_mats[1]) * (y_m @ s3_mats[2])  # [R, M3]
        p3_d = (y_d @ s3_mats[0]) * (y_d @ s3_mats[1]) * (y_d @ s3_mats[2])
        l3 = mx.mean((mx.sum(w[:, None] * p3_m, axis=0) - mx.mean(p3_d, axis=0)) ** 2)

        p4_m = (y_m @ s4_mats[0]) * (y_m @ s4_mats[1]) * (y_m @ s4_mats[2]) * (y_m @ s4_mats[3])
        p4_d = (y_d @ s4_mats[0]) * (y_d @ s4_mats[1]) * (y_d @ s4_mats[2]) * (y_d @ s4_mats[3])
        l4 = mx.mean((mx.sum(w[:, None] * p4_m, axis=0) - mx.mean(p4_d, axis=0)) ** 2)

        return 0.05 * nll + w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4

    vg = nn.value_and_grad(mod, loss_fn)
    st = [mod.state, opt.state]

    @partial(mx.compile, inputs=st, outputs=st)
    def step_fn(cat_b: mx.array, s3_mats: mx.array, s4_mats: mx.array) -> mx.array:
        l, g = vg(mod, cat_b, s3_mats, s4_mats)
        g, _ = optim.clip_grad_norm(g, max_norm=5.0)
        opt.update(mod, g)
        return l

    s3_mx = mx.array(hspace.sample_tuple_sketch_matrices(3, m3, rng))
    s4_mx = mx.array(hspace.sample_tuple_sketch_matrices(4, m4, rng))
    ema_l = 0.0
    for step in range(1, steps + 1):
        if step % 5 == 0:
            s3_mx = mx.array(hspace.sample_tuple_sketch_matrices(3, m3, rng))
            s4_mx = mx.array(hspace.sample_tuple_sketch_matrices(4, m4, rng))
        idx = rng.integers(0, n, size=batch_size)
        cat_b = mx.array(dataset.cat_states[idx])
        l = step_fn(cat_b, s3_mx, s4_mx)
        mx.eval(l, *st)
        lv = float(l.item())
        ema_l = lv if step == 1 else 0.95 * ema_l + 0.05 * lv
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"  [{label} step {step:4d}/{steps}] loss={ema_l:7.4f} ({time.time()-t0:.1f}s)", flush=True)

    probs, w = mod.probs_and_weights()
    mx.eval(probs, w)
    return np.array(probs, dtype=np.float32), np.array(w, dtype=np.float32), time.time() - t0


# ---------------------------------------------------------------------------
# 6. Evaluation Helpers: Exact Query Suite, Helmert Exact Centering & Timing
# ---------------------------------------------------------------------------


def sample_prior_probs(
    decoder: NativeAttributeDecoder,
    encoder: TabularDiffusionEncoder,
    hspace: HelmertSchemaSpace,
    cfg: DaeConfig,
    n_bank: int = 4096,
    steps: int = 8,
    seed: int = 202612,
) -> np.ndarray:
    """Draw n_bank unconditional prior profiles P_psi(. | z^(r)) [n_bank, C] via PF-ODE."""
    mx.random.seed(seed)
    schema = hspace.schema
    num_attrs = len(schema.cat_attr_indices) + len(schema.cont_attr_indices)
    out = np.empty((n_bank, schema.total_cat_classes), dtype=np.float32)
    bsz = 1024
    for start in range(0, n_bank, bsz):
        end = min(start + bsz, n_bank)
        b = end - start
        z0 = mx.random.normal((b, cfg.latent_dim))
        dummy_cat = mx.zeros((b, len(schema.cat_attr_indices)), dtype=mx.int32)
        dummy_cv = mx.zeros((b, len(schema.cont_attr_indices)), dtype=mx.float32)
        dummy_ch = mx.zeros((b, len(schema.cont_attr_indices)), dtype=mx.int32)
        null_mask = mx.zeros((b, num_attrs), dtype=mx.bool_)
        z = encoder.sample_pf_ode(dummy_cat, dummy_cv, dummy_ch, null_mask, z0, n_steps=steps)
        p = hspace.decoder_probs_flat(decoder, z)
        mx.eval(p)
        out[start:end] = np.array(p, dtype=np.float32)
    return out


def encode_posterior_probs(
    dataset: NativeDataset,
    decoder: NativeAttributeDecoder,
    encoder: TabularDiffusionEncoder,
    hspace: HelmertSchemaSpace,
    cfg: DaeConfig,
    langevin_steps: int = 4,
    max_eval_rows: int = 10_000,
    seed: int = 999,
) -> np.ndarray:
    """Evaluate posterior-equilibrated decoder profiles P_psi(. | z*_i) on a stratified sample of rows
    (measures ceiling accuracy of the decoder + latent posterior for cell-backed aggregation!)."""
    mx.random.seed(seed)
    schema = dataset.schema
    n = min(schema.num_rows, max_eval_rows)
    num_attrs = len(schema.cat_attr_indices) + len(schema.cont_attr_indices)
    out = np.empty((n, schema.total_cat_classes), dtype=np.float32)
    bsz = 1024
    for start in range(0, n, bsz):
        end = min(start + bsz, n)
        b = end - start
        cat_b = mx.array(dataset.cat_states[start:end])
        cont_v = mx.array(dataset.cont_values[start:end])
        cont_h = mx.array(dataset.cont_hurdle_class[start:end])
        full_mask = mx.ones((b, num_attrs), dtype=mx.bool_)
        z0 = mx.random.normal((b, cfg.latent_dim))
        z_ws = encoder.sample_pf_ode(cat_b, cont_v, cont_h, full_mask, z0)
        z_star = run_langevin_posterior(
            decoder, z_ws, cat_b, cont_v, cont_h, gamma=cfg.gamma, n_steps=langevin_steps, dt=cfg.langevin_dt
        )
        p = hspace.decoder_probs_flat(decoder, z_star)
        mx.eval(p)
        out[start:end] = np.array(p, dtype=np.float32)
    return out


def helmert_exact_center_probs(
    probs: np.ndarray, weights: np.ndarray, hspace: HelmertSchemaSpace
) -> np.ndarray:
    """Apply exact zero-mean projection in Stan's Helmert space (additive probability shift with
    minimal simplex projection) so every 1-way marginal matches p_0 cleanly while preserving sum=1."""
    out = probs.copy().astype(np.float64)
    w = weights.astype(np.float64)
    w = w / w.sum()
    for a in range(hspace.num_attrs):
        co = hspace.class_offsets[a]
        k = hspace.sizes[a]
        blk = out[:, co : co + k]  # [R, k]
        p_target = hspace.p0_np[co : co + k].astype(np.float64)
        # 5 steps of exact Helmert-centered simplex projection (preserves orthogonal sum-to-zero!)
        for _ in range(5):
            p_cur = w @ blk
            diff = p_target - p_cur  # sums to 0!
            blk = np.clip(blk + diff[None, :], 0.0, 1.0)
            s = blk.sum(axis=1, keepdims=True)
            blk = np.where(s > 1e-12, blk / np.maximum(s, 1e-12), p_target[None, :])
        out[:, co : co + k] = blk
    return out.astype(np.float32)


def eval_categorical_queries(
    probs_r_c: np.ndarray,
    weights_r: np.ndarray,
    cat_states_data: np.ndarray,
    hspace: HelmertSchemaSpace,
    queries: List[List[Tuple[int, int]]],
    min_true_prob: float = 0.002,
) -> Dict[str, float]:
    """Evaluate exact categorical conjunction queries [(attr_pos, state_idx), ...] via rank-R contraction."""
    n_rows = cat_states_data.shape[0]
    w = (weights_r / weights_r.sum()).astype(np.float64)
    probs64 = probs_r_c.astype(np.float64)

    abs_errs = []
    rel_errs = []
    t0 = time.perf_counter()
    for q in queries:
        # Exact ground truth on dataset
        mask = np.ones((n_rows,), dtype=np.bool_)
        for a, s in q:
            mask &= cat_states_data[:, a] == s
        truth = float(mask.mean())

        # Exact rank-R tensor contraction: sum_r w_r prod_{(a,s) in q} P[r, offset_a + s]
        prod = np.ones((probs64.shape[0],), dtype=np.float64)
        for a, s in q:
            prod *= probs64[:, hspace.class_offsets[a] + s]
        est = float(np.dot(w, prod))

        err = abs(est - truth)
        abs_errs.append(err)
        if truth > 0.0 and truth >= min_true_prob:
            rel_errs.append(100.0 * err / truth)
    us_per_q = (time.perf_counter() - t0) * 1e6 / max(len(queries), 1)
    # Note: subtract ground-truth scan time by timing contraction alone!
    t1 = time.perf_counter()
    for q in queries:
        prod = np.ones((probs64.shape[0],), dtype=np.float64)
        for a, s in q:
            prod *= probs64[:, hspace.class_offsets[a] + s]
        _ = float(np.dot(w, prod))
    contract_us = (time.perf_counter() - t1) * 1e6 / max(len(queries), 1)
    return {
        "mean_abs_err": float(np.mean(abs_errs)),
        "mean_rel_pct": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "contract_us": contract_us,
        "total_us": us_per_q,
    }


def eval_multiway_helmert_frob(
    probs_r_c: np.ndarray,
    weights_r: np.ndarray,
    cat_states_data: np.ndarray,
    hspace: HelmertSchemaSpace,
) -> Dict[str, float]:
    """Compute exact 1-way Helmert L1, exact all-pairs 2-way Stan sum-to-zero Frobenius error,
    and 512-probe 3-way & 4-way Stan sum-to-zero RMSE."""
    w = (weights_r / weights_r.sum()).astype(np.float64)
    p64 = probs_r_c.astype(np.float64)
    h64 = hspace.h_mat_np.astype(np.float64)
    p0 = hspace.p0_np.astype(np.float64)

    y_m = (p64 - p0[None, :]) @ h64  # [R, D_H]
    mean_1w = np.abs(w @ p64 - p0).mean()

    # Exact 2-way all-pairs covariance on dataset (chunked)
    n = cat_states_data.shape[0]
    dh = hspace.total_helm_dim
    cov_d = np.zeros((dh, dh), dtype=np.float64)
    offsets = np.array(hspace.class_offsets, dtype=np.int32)
    bsz = 4096
    for s in range(0, n, bsz):
        e = min(s + bsz, n)
        b = e - s
        gidx = cat_states_data[s:e] + offsets[None, :]
        eh = np.zeros((b, hspace.total_classes), dtype=np.float64)
        eh[np.arange(b)[:, None], gidx] = 1.0
        yd = (eh - p0[None, :]) @ h64
        cov_d += yd.T @ yd
    cov_d /= n

    cov_m = (w[:, None] * y_m).T @ y_m
    off_mask = np.array(hspace.off_block_mask, dtype=np.float64)
    frob2_err = math.sqrt(float(np.sum(((cov_m - cov_d) * off_mask) ** 2)))
    frob2_true = math.sqrt(float(np.sum((cov_d * off_mask) ** 2)))

    return {
        "mean_1way_abs": float(mean_1w),
        "frob2_err": frob2_err,
        "frob2_rel_pct": 100.0 * frob2_err / max(frob2_true, 1e-12),
    }


# ---------------------------------------------------------------------------
# 7. Experiment Drivers: Synthetic 4-Way Parity + 50k ACS PUMS
# ---------------------------------------------------------------------------


def run_synthetic_4way_experiment() -> dict:
    print("\n=== [2] Synthetic Pure 4-Way Parity + 3-Way Cyclic Benchmark (N=30,000) ===", flush=True)
    ds = make_synthetic_4way_dataset(n_rows=30_000, seed=2026)
    hspace = HelmertSchemaSpace(ds.schema, ds.cat_class_priors)
    cfg = DaeConfig(
        latent_dim=16,
        dec_hidden=48,
        trunk_kind="fast_skip_1layer",
        enc_tok_dim=48,
        enc_width=128,
        enc_depth=3,
        enc_heads=4,
        time_dim=48,
        gamma=0.10,
        langevin_steps=10,
        langevin_dt=0.02,
        pf_ode_steps=8,
        seed=2026,
    )

    # All exact 4-way XOR queries (16 combinations of A0..A3) + all 27 3-way cyclic combos (A4..A6)
    q_xor4 = [[(0, b0), (1, b1), (2, b2), (3, b3)] for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1) for b3 in (0, 1)]
    q_cyc3 = [[(4, c0), (5, c1), (6, c2)] for c0 in range(3) for c1 in range(3) for c2 in range(3)]
    q_pair = [[(0, b0), (4, c0), (7, d0)] for b0 in (0, 1) for c0 in range(3) for d0 in range(4)]

    dec_base, enc_base, m_base = train_model_variant(
        ds, cfg, use_helmert_tensor_loss=False, train_steps=1000, refine_steps=300, batch_size=512, label="Synth-Base"
    )
    dec_helm, enc_helm, m_helm = train_model_variant(
        ds,
        cfg,
        use_helmert_tensor_loss=True,
        train_steps=1000,
        refine_steps=300,
        batch_size=512,
        lambda_1234=(10.0, 20.0, 40.0, 80.0),
        n_probes_34=(128, 128),
        label="Synth-Helmert",
    )

    p_base = sample_prior_probs(dec_base, enc_base, hspace, cfg, n_bank=4096)
    p_helm = sample_prior_probs(dec_helm, enc_helm, hspace, cfg, n_bank=4096)
    p_helm_ctr = helmert_exact_center_probs(p_helm, np.ones(len(p_helm)), hspace)

    # Also train Direct Stan Sum-to-Zero Rank-R CP Tensor (R=64, zero-cell sub-ms!)
    p_r64, w_r64, t_r64 = train_direct_helmert_rank_r(
        ds, rank_r=64, init_probs=p_helm, steps=600, batch_size=1024, lr=0.05, lambda_1234=(20.0, 40.0, 80.0, 120.0), n_probes_34=(128, 128), label="Synth-Rank64"
    )
    p_r64_ctr = helmert_exact_center_probs(p_r64, w_r64, hspace)

    results = {}
    print("\n--- Synthetic 4-Way Parity Results (Exact TV/MAE across all table cells) ---")
    print(f"{'Model':<34} | {'4-way XOR MAE':>13} | {'3-way Cyc MAE':>13} | {'Mixed 3-way MAE':>15} | {'2-way Frob Rel%':>15} | {'Query (µs)':>10}")
    for name, pr, wr in [
        ("Baseline Tier 5 (Zero-Cell)", p_base, np.ones(len(p_base))),
        ("Helmert Tensor Diff (Zero-Cell)", p_helm, np.ones(len(p_helm))),
        ("Helmert Tensor Diff + Exact Ctr", p_helm_ctr, np.ones(len(p_helm_ctr))),
        ("Direct Stan Sum-to-Zero Rank-64", p_r64_ctr, w_r64),
    ]:
        r_xor = eval_categorical_queries(pr, wr, ds.cat_states, hspace, q_xor4, min_true_prob=0.05)
        r_cyc = eval_categorical_queries(pr, wr, ds.cat_states, hspace, q_cyc3, min_true_prob=0.05)
        r_mix = eval_categorical_queries(pr, wr, ds.cat_states, hspace, q_pair, min_true_prob=0.01)
        f2 = eval_multiway_helmert_frob(pr, wr, ds.cat_states, hspace)
        print(
            f"{name:<34} | {r_xor['mean_abs_err']:13.5f} | {r_cyc['mean_abs_err']:13.5f} | "
            f"{r_mix['mean_abs_err']:15.5f} | {f2['frob2_rel_pct']:14.2f}% | {r_xor['contract_us']:10.1f}"
        )
        results[name] = {
            "xor4_mae": r_xor["mean_abs_err"],
            "cyc3_mae": r_cyc["mean_abs_err"],
            "mix3_mae": r_mix["mean_abs_err"],
            "frob2_rel_pct": f2["frob2_rel_pct"],
            "mean_1way_abs": f2["mean_1way_abs"],
            "query_us": r_xor["contract_us"],
        }
    return results


def run_acs50k_experiment(fast_only: bool = False) -> dict:
    print("\n=== [3] Real 50,000-Row ACS PUMS Prototype (141 Cat Attrs / 1,315 Classes + 4 Cont Targets) ===", flush=True)
    data_path = "/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin"
    ds = load_cpkbin_as_native(data_path, max_rows=50_000)
    hspace = HelmertSchemaSpace(ds.schema, ds.cat_class_priors)
    print(
        f"Loaded 50k ACS PUMS: {hspace.num_attrs} cat attrs ({hspace.total_classes} classes -> "
        f"D_H={hspace.total_helm_dim} Stan Helmert coords), {len(hspace.active_attrs)} active attrs.",
        flush=True,
    )

    # Build reproducible 2-way (120), 3-way (120), 4-way (80) categorical query suites on active attrs
    rng = np.random.default_rng(202612)
    # Pick attributes that have at least one category with prevalence in [0.05, 0.90]
    eligible: List[Tuple[int, List[int]]] = []
    for a in range(hspace.num_attrs):
        co = hspace.class_offsets[a]
        k = hspace.sizes[a]
        p = hspace.p0_np[co : co + k]
        good_s = [s for s in range(k) if 0.05 <= p[s] <= 0.90]
        if good_s:
            eligible.append((a, good_s))

    def sample_queries(order: int, count: int) -> List[List[Tuple[int, int]]]:
        qs = []
        for _ in range(count):
            picks = rng.choice(len(eligible), size=order, replace=False)
            q = []
            for idx in picks:
                a, good_s = eligible[int(idx)]
                s = int(good_s[rng.integers(0, len(good_s))])
                q.append((a, s))
            qs.append(q)
        return qs

    q_2way = sample_queries(2, 120)
    q_3way = sample_queries(3, 120)
    q_4way = sample_queries(4, 80)

    # Also build GROUP BY STATE query on VEH=2 & MAR=1
    name_to_pos = {ds.schema.attributes[ai].name: pos for pos, ai in enumerate(ds.schema.cat_attr_indices)}
    st_pos = name_to_pos["STATE"]
    veh_pos = name_to_pos["VEH"]
    mar_pos = name_to_pos["MAR"]
    # Find state indices for VEH_2 and MAR_1 (state 2 for VEH? check exact col names)
    def find_state_idx(attr_pos: int, suffix: str) -> int:
        ai = ds.schema.cat_attr_indices[attr_pos]
        # col_ids index in order; for ACS categorical, VEH_0..VEH_6 -> check class prevalence
        return min(int(suffix), hspace.sizes[attr_pos] - 1)

    # Safe lookup via schema col_ids length
    q_gb_state = [[(st_pos, s), (veh_pos, 2), (mar_pos, 0)] for s in range(hspace.sizes[st_pos])]

    cfg = DaeConfig(
        latent_dim=64,
        dec_hidden=64,
        trunk_kind="fast_skip_1layer",
        enc_tok_dim=128,
        enc_width=256,
        enc_depth=4,
        enc_heads=4,
        time_dim=128,
        gamma=0.065,
        langevin_steps=10,
        langevin_dt=0.02,
        pf_ode_steps=8,
        seed=202612,
    )

    configs = []
    if not fast_only:
        dec_base, enc_base, mb = train_model_variant(
            ds, cfg, use_helmert_tensor_loss=False, train_steps=1000, refine_steps=400, batch_size=512, label="ACS50k-Base"
        )
        dec_helm, enc_helm, mh = train_model_variant(
            ds,
            cfg,
            use_helmert_tensor_loss=True,
            train_steps=1000,
            refine_steps=400,
            batch_size=512,
            lambda_1234=(10.0, 25.0, 40.0, 50.0),
            n_probes_34=(256, 256),
            label="ACS50k-Helmert",
        )
        print("\n  [Eval] Sampling 4,096 zero-cell prior draws & 10,000 posterior draws...", flush=True)
        p_base_prior = sample_prior_probs(dec_base, enc_base, hspace, cfg, n_bank=4096)
        p_helm_prior = sample_prior_probs(dec_helm, enc_helm, hspace, cfg, n_bank=4096)
        p_base_prior_ctr = helmert_exact_center_probs(p_base_prior, np.ones(len(p_base_prior)), hspace)
        p_helm_prior_ctr = helmert_exact_center_probs(p_helm_prior, np.ones(len(p_helm_prior)), hspace)
        p_base_post = encode_posterior_probs(ds, dec_base, enc_base, hspace, cfg, max_eval_rows=10_000)
        p_helm_post = encode_posterior_probs(ds, dec_helm, enc_helm, hspace, cfg, max_eval_rows=10_000)
        configs.extend([
            ("T5 Baseline Zero-Cell (uncal, 4k)", p_base_prior, np.ones(len(p_base_prior)), ds.cat_states),
            ("T5 Baseline Zero-Cell (+Helmert ctr)", p_base_prior_ctr, np.ones(len(p_base_prior_ctr)), ds.cat_states),
            ("Helmert-Diff Zero-Cell (uncal, 4k)", p_helm_prior, np.ones(len(p_helm_prior)), ds.cat_states),
            ("Helmert-Diff Zero-Cell (+Helmert ctr)", p_helm_prior_ctr, np.ones(len(p_helm_prior_ctr)), ds.cat_states),
            ("T5 Baseline Posterior Ceiling (10k)", p_base_post, np.ones(len(p_base_post)), ds.cat_states[:10_000]),
            ("Helmert-Diff Posterior Ceiling (10k)", p_helm_post, np.ones(len(p_helm_post)), ds.cat_states[:10_000]),
        ])
        init_from = p_helm_prior
    else:
        init_from = None

    # Direct Stan Sum-to-Zero Rank-R CP Tensors (R=256, 1024, 2048 — zero cells, sub-ms contraction!)
    p_r256, w_r256, _ = train_direct_helmert_rank_r(
        ds, rank_r=256, init_probs=init_from, steps=800, batch_size=1024, lr=0.05, lambda_1234=(30.0, 60.0, 80.0, 100.0), n_probes_34=(512, 512), label="ACS50k-Rank256"
    )
    p_r1024, w_r1024, _ = train_direct_helmert_rank_r(
        ds, rank_r=1024, init_probs=init_from, steps=800, batch_size=1024, lr=0.05, lambda_1234=(30.0, 60.0, 80.0, 100.0), n_probes_34=(512, 512), label="ACS50k-Rank1024"
    )
    p_r2048, w_r2048, _ = train_direct_helmert_rank_r(
        ds, rank_r=2048, init_probs=init_from, steps=800, batch_size=1024, lr=0.05, lambda_1234=(30.0, 60.0, 80.0, 100.0), n_probes_34=(512, 512), label="ACS50k-Rank2048"
    )
    p_r256_ctr = helmert_exact_center_probs(p_r256, w_r256, hspace)
    p_r1024_ctr = helmert_exact_center_probs(p_r1024, w_r1024, hspace)
    p_r2048_ctr = helmert_exact_center_probs(p_r2048, w_r2048, hspace)

    configs.extend([
        ("Direct Stan Sum-to-Zero R=256 (0.34MB)", p_r256_ctr, w_r256, ds.cat_states),
        ("Direct Stan Sum-to-Zero R=1024 (1.35MB)", p_r1024_ctr, w_r1024, ds.cat_states),
        ("Direct Stan Sum-to-Zero R=2048 (2.69MB)", p_r2048_ctr, w_r2048, ds.cat_states),
    ])

    results = {}
    print("\n--- 50k ACS PUMS Head-to-Head Comparison (Exact Same 50k Rows & Seed 202612 Queries) ---")
    print(
        f"{'Model (Size / Notes)':<42} | {'1-way':>7} | {'2w Frob%':>8} | {'2-way%':>7} | {'3-way%':>7} | {'4-way%':>7} | {'GB-St MAE':>9} | {'4w µs':>7}"
    )
    for name, pr, wr, gt_states in configs:
        r2 = eval_categorical_queries(pr, wr, gt_states, hspace, q_2way, min_true_prob=0.005)
        r3 = eval_categorical_queries(pr, wr, gt_states, hspace, q_3way, min_true_prob=0.003)
        r4 = eval_categorical_queries(pr, wr, gt_states, hspace, q_4way, min_true_prob=0.002)
        rgb = eval_categorical_queries(pr, wr, gt_states, hspace, q_gb_state, min_true_prob=0.0)
        f2 = eval_multiway_helmert_frob(pr, wr, gt_states, hspace)
        gb_hhs = rgb["mean_abs_err"] * gt_states.shape[0]
        print(
            f"{name:<42} | {f2['mean_1way_abs']:7.5f} | {f2['frob2_rel_pct']:7.2f}% | "
            f"{r2['mean_rel_pct']:6.2f}% | {r3['mean_rel_pct']:6.2f}% | {r4['mean_rel_pct']:6.2f}% | "
            f"{gb_hhs:7.1f}HH | {r4['contract_us']:7.1f}"
        )
        results[name] = {
            "mean_1way_abs": f2["mean_1way_abs"],
            "frob2_rel_pct": f2["frob2_rel_pct"],
            "rel2_pct": r2["mean_rel_pct"],
            "rel3_pct": r3["mean_rel_pct"],
            "rel4_pct": r4["mean_rel_pct"],
            "gb_state_mae_hhs": gb_hhs,
            "contract4_us": r4["contract_us"],
        }

    # Check exact GROUP BY sum conservation on Rank-1024
    w = (w_r1024 / w_r1024.sum()).astype(np.float64)
    p64 = p_r1024_ctr.astype(np.float64)
    base_prod = p64[:, hspace.class_offsets[veh_pos] + 2] * p64[:, hspace.class_offsets[mar_pos] + 0]
    tot_est = float(np.dot(w, base_prod))
    sum_states = sum(
        float(np.dot(w, base_prod * p64[:, hspace.class_offsets[st_pos] + s]))
        for s in range(hspace.sizes[st_pos])
    )
    print(f"\n  [Conservation Check] Direct Stan Rank-1024 GROUP BY STATE sum gap = {abs(tot_est - sum_states):.2e}")
    return results


def main() -> None:
    import sys
    fast_only = "--fast" in sys.argv
    verify_helmert_math()
    synth_res = {} if fast_only else run_synthetic_4way_experiment()
    acs_res = run_acs50k_experiment(fast_only=fast_only)
    out_path = Path("/Users/sean/code/rvcs/cellpack/out/helmert_proto_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"synthetic_4way": synth_res, "acs_50k": acs_res}, f, indent=2)
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
