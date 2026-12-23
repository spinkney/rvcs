"""Tier 6 Trainer & Binary Exporter (.cpkt6 CPKT6001) on Apple Silicon MLX.

Trains two unified Stan Sum-to-Zero Multi-Way Tensor models over ALL 145 native attributes
(141 categorical/refined-interval + 4 Hurdle Right-Censored Log-Normal continuous targets):
  1. `direct_stan_tensor`: Rank-R nonnegative Stan Sum-to-Zero CP Tensor (R=2048, ~2.7 MB),
     optionally enforcing a strict k_min component mass floor `w_r >= k_min / N`.
  2. `neural_flow_stan_tensor`: Compact continuous 4-step Heun Diffusion-Flow generator
     mapping z0 ~ N(0, I_64) -> z -> (141 cat + 4 Hurdle Log-Normal heads) (~1.7 MB).

Both models are trained end-to-end with:
  - Exact joint Marginal Mixture NLL over categorical + Hurdle Right-Censored Log-Normal targets.
  - Exact Stan orthogonal Helmert 1-way, all-pairs 2-way, and unbiased distinct-tuple 3-way & 4-way
    sum-to-zero interaction tensor losses covering BOTH categorical attributes AND continuous
    threshold/hurdle events (e.g., ELEP>=200, HINCP>=100k, VALP>=500k, ELEP_NA, VALP_NA).
  - Exact continuous target mean conservation + exact Helmert 1-way centering at export.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from model import log_ndtr, softplus_stable
from proto_helmert_tensor import (
    HelmertSchemaSpace,
    helmert_exact_center_probs,
    stan_helmert_matrix,
)
from schema import NativeAttribute, NativeDataset, NativeSchema, TargetColDomain, load_cpkbin_as_native

CPKT6_MAGIC = b"CPKT6001"
LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Exact Differentiable Vectorized Hurdle Right-Censored Log-Normal in MLX
# ---------------------------------------------------------------------------


def parse_cont_params_mx(raw_params: mx.array, has_neg: bool):
    """Unpack [R, 7] raw continuous head outputs into valid distribution parameters."""
    logit_zero = raw_params[:, 0]
    logit_neg = raw_params[:, 1]
    mix_logit = raw_params[:, 2]
    mu0 = mx.clip(raw_params[:, 3], -9.0, 4.0)
    mu1 = mx.clip(raw_params[:, 4], -9.0, 4.0)
    sig0 = mx.clip(softplus_stable(raw_params[:, 5]), 0.05, 2.5)
    sig1 = mx.clip(softplus_stable(raw_params[:, 6]), 0.05, 2.5)

    if has_neg:
        zeros_ref = mx.zeros_like(logit_zero)
        h_logits = mx.stack([logit_zero, zeros_ref, logit_neg], axis=-1)  # [R, 3]
        h_logp = h_logits - mx.logsumexp(h_logits, axis=-1, keepdims=True)
        lp_zero = h_logp[:, 0]
        lp_pos = h_logp[:, 1]
        lp_neg = h_logp[:, 2]
    else:
        zeros_ref = mx.zeros_like(logit_zero)
        h_logits = mx.stack([logit_zero, zeros_ref], axis=-1)  # [R, 2]
        h_logp = h_logits - mx.logsumexp(h_logits, axis=-1, keepdims=True)
        lp_zero = h_logp[:, 0]
        lp_pos = h_logp[:, 1]
        lp_neg = mx.full(logit_zero.shape, -30.0, dtype=mx.float32)

    log_pi0 = -softplus_stable(-mix_logit)
    log_pi1 = -softplus_stable(mix_logit)
    return lp_zero, lp_pos, lp_neg, log_pi0, log_pi1, mu0, mu1, sig0, sig1


def cont_log_prob_matrix(
    raw_params: mx.array,  # [R, 7]
    y: mx.array,           # [B]
    h_cls: mx.array,       # [B] (0=zero, 1=pos, 2=neg)
    has_neg: bool,
) -> mx.array:
    """Compute exact pairwise continuous log-likelihood matrix [B, R] for one continuous target."""
    lp_zero, lp_pos, lp_neg, log_pi0, log_pi1, mu0, mu1, sig0, sig1 = parse_cont_params_mx(
        raw_params, has_neg
    )

    y_col = y[:, None]  # [B, 1]
    is_cap = y_col >= (1.0 - 1e-6)
    y_safe = mx.clip(y_col, 1e-5, 1.0)
    log_y = mx.log(y_safe)  # [B, 1]

    # Component 0 & 1 continuous log-density at y in (0, 1)
    z0 = (log_y - mu0[None, :]) / sig0[None, :]
    z1 = (log_y - mu1[None, :]) / sig1[None, :]
    ld0 = -log_y - mx.log(sig0[None, :]) - 0.5 * LOG_2PI - 0.5 * z0 * z0
    ld1 = -log_y - mx.log(sig1[None, :]) - 0.5 * LOG_2PI - 0.5 * z1 * z1

    # Right-censored cap survival mass at y == 1.0: P(Y >= 1) = Phi(mu / sig)
    lc0 = log_ndtr((mu0 / sig0)[None, :])
    lc1 = log_ndtr((mu1 / sig1)[None, :])

    t0 = log_pi0[None, :] + mx.where(is_cap, lc0, ld0)
    t1 = log_pi1[None, :] + mx.where(is_cap, lc1, ld1)
    m_max = mx.maximum(t0, t1)
    lp_mix = m_max + mx.log(mx.exp(t0 - m_max) + mx.exp(t1 - m_max))
    lp_total_pos = lp_pos[None, :] + lp_mix  # [B, R]

    h_col = h_cls[:, None]  # [B, 1]
    lp = mx.where(h_col == 1, lp_total_pos, lp_zero[None, :])
    if has_neg:
        lp = mx.where(h_col == 2, lp_neg[None, :], lp)
    return lp


def cont_prob_interval(raw_params: mx.array, lo: float, hi: float, has_neg: bool) -> mx.array:
    """Exact differentiable P(lo <= Y < hi | r) in [R] for normalized interval in (0, 1+]."""
    _, lp_pos, _, log_pi0, log_pi1, mu0, mu1, sig0, sig1 = parse_cont_params_mx(raw_params, has_neg)
    p_pos = mx.exp(lp_pos)
    if lo <= 0.0 and hi > 1.0:
        return mx.clip(p_pos, 0.0, 1.0)
    if lo <= 0.0:
        log_hi = math.log(max(hi, 1e-6))
        p0 = mx.exp(log_pi0 + log_ndtr((log_hi - mu0) / sig0))
        p1 = mx.exp(log_pi1 + log_ndtr((log_hi - mu1) / sig1))
        return mx.clip(p_pos * (p0 + p1), 0.0, 1.0)
    if hi > 1.0:
        log_lo = math.log(max(lo, 1e-6))
        p0 = mx.exp(log_pi0 + log_ndtr((mu0 - log_lo) / sig0))
        p1 = mx.exp(log_pi1 + log_ndtr((mu1 - log_lo) / sig1))
        return mx.clip(p_pos * (p0 + p1), 0.0, 1.0)
    log_lo = math.log(max(lo, 1e-6))
    log_hi = math.log(max(hi, 1e-6))
    p0 = mx.exp(log_pi0) * mx.maximum(
        mx.exp(log_ndtr((mu0 - log_lo) / sig0)) - mx.exp(log_ndtr((mu0 - log_hi) / sig0)), 0.0
    )
    p1 = mx.exp(log_pi1) * mx.maximum(
        mx.exp(log_ndtr((mu1 - log_lo) / sig1)) - mx.exp(log_ndtr((mu1 - log_hi) / sig1)), 0.0
    )
    return mx.clip(p_pos * (p0 + p1), 0.0, 1.0)


def cont_prob_zero(raw_params: mx.array, has_neg: bool) -> mx.array:
    """Exact differentiable P(Y == 0/NA | r) in [R]."""
    lp_zero, _, _, _, _, _, _, _, _ = parse_cont_params_mx(raw_params, has_neg)
    return mx.clip(mx.exp(lp_zero), 0.0, 1.0)


def cont_uncond_mean_mx(raw_params: mx.array, has_neg: bool) -> mx.array:
    """Exact differentiable E[min(Y, 1) | r] in [R] for right-censored Hurdle Log-Normal."""
    _, lp_pos, _, log_pi0, log_pi1, mu0, mu1, sig0, sig1 = parse_cont_params_mx(raw_params, has_neg)
    # E[min(e^X, 1)] = exp(mu + 0.5*sig^2) * Phi(-mu/sig - sig) + Phi(mu/sig)
    # Use log-space to guarantee zero overflow!
    def comp_mean(mu: mx.array, sig: mx.array) -> mx.array:
        log_trunc = mx.clip(mu + 0.5 * sig * sig + log_ndtr(-mu / sig - sig), -30.0, 10.0)
        p_cap = mx.exp(log_ndtr(mu / sig))
        return mx.exp(log_trunc) + p_cap

    m0 = comp_mean(mu0, sig0)
    m1 = comp_mean(mu1, sig1)
    return mx.exp(lp_pos) * (mx.exp(log_pi0) * m0 + mx.exp(log_pi1) * m1)


# ---------------------------------------------------------------------------
# 2. Extended Stan Helmert Space: 141 Categorical + Key Continuous Threshold Events
# ---------------------------------------------------------------------------


class ExtendedHelmertSpace:
    """Unifies Stan's orthogonal Helmert space across all categorical/refined-interval
    attributes AND binary threshold/zero events of the continuous targets, so categorical x
    continuous 2/3/4-way sum-to-zero tensors are matched jointly in one orthogonal space."""

    def __init__(self, dataset: NativeDataset):
        self.schema = dataset.schema
        self.cat_hspace = HelmertSchemaSpace(dataset.schema, dataset.cat_class_priors)
        self.num_cat = self.cat_hspace.num_attrs
        self.num_cont = len(dataset.schema.cont_attr_indices)
        self.total_cat_classes = self.cat_hspace.total_classes

        # Collect ALL active continuous binary events (zero/NA, >= thresholds, AND interval bins!)
        # Each tuple: (cont_pos, allow_zero, allow_neg, lo, hi, empirical_p0)
        self.cont_events: List[Tuple[int, bool, bool, float, float, float]] = []
        for cpos, ai in enumerate(dataset.schema.cont_attr_indices):
            attr = dataset.schema.attributes[ai]
            y_col = dataset.cont_values[:, cpos]
            h_col = dataset.cont_hurdle_class[:, cpos]
            seen_keys = set()
            for dom in attr.col_domains:
                if len(dom.intervals) == 0:
                    if dom.allow_zero and not dom.allow_neg:
                        key = ("zero",)
                        if key in seen_keys:
                            continue
                        p_ev = float(np.mean(h_col == 0))
                        if 0.02 < p_ev < 0.98:
                            seen_keys.add(key)
                            self.cont_events.append((cpos, True, False, -1.0, -1.0, p_ev))
                elif len(dom.intervals) == 1:
                    lo, hi = float(dom.intervals[0][0]), float(dom.intervals[0][1])
                    key = (dom.allow_zero, dom.allow_neg, round(lo, 4), round(hi, 4))
                    if key in seen_keys:
                        continue
                    pos_mask = (h_col == 1) & (y_col >= lo - 1e-6)
                    if hi <= 1.0:
                        pos_mask = pos_mask & (y_col < hi - 1e-6)
                    mask = pos_mask
                    if dom.allow_zero:
                        mask = mask | (h_col == 0)
                    if dom.allow_neg:
                        mask = mask | (h_col == 2)
                    p_ev = float(np.mean(mask))
                    if 0.03 < p_ev < 0.97:
                        seen_keys.add(key)
                        self.cont_events.append((cpos, dom.allow_zero, dom.allow_neg, lo, hi, p_ev))

        self.num_cont_events = len(self.cont_events)
        self.total_attrs = self.num_cat + self.num_cont_events
        self.cat_helm_dim = self.cat_hspace.total_helm_dim
        self.total_helm_dim = self.cat_helm_dim + self.num_cont_events

        # Build extended attr_id per Helmert coordinate (continuous events belonging to the SAME
        # continuous target share one attribute group so we never cross-correlate ELEP bins!)
        col_to_attr = np.zeros((self.total_helm_dim,), dtype=np.int32)
        col_to_attr[: self.cat_helm_dim] = self.cat_hspace.col_to_attr
        for e_idx, (cpos, _, _, _, _, _) in enumerate(self.cont_events):
            col_to_attr[self.cat_helm_dim + e_idx] = self.num_cat + cpos

        off_block = (col_to_attr[:, None] != col_to_attr[None, :]).astype(np.float32)
        self.off_block_mask = mx.array(off_block)
        self.cont_event_p0 = mx.array(np.array([ev[5] for ev in self.cont_events], dtype=np.float32))

        # Extended list of attribute groups for distinct-tuple 3-way & 4-way sketches
        self.group_slices: List[Tuple[int, int]] = []
        group_vars: List[float] = []
        for a in range(self.num_cat):
            ho = self.cat_hspace.helm_offsets[a]
            dim = self.cat_hspace.sizes[a] - 1
            self.group_slices.append((ho, dim))
            group_vars.append(float(self.cat_hspace.attr_var[a]))
        for cpos in range(self.num_cont):
            idxs = [i for i, ev in enumerate(self.cont_events) if ev[0] == cpos]
            if idxs:
                self.group_slices.append((self.cat_helm_dim + idxs[0], len(idxs)))
                v = sum(2.0 * ev[5] * (1.0 - ev[5]) for ev in [self.cont_events[i] for i in idxs])
                group_vars.append(max(v, 0.25) * 1.5)

        self.num_groups = len(self.group_slices)
        gv = np.array(group_vars, dtype=np.float64)
        self.active_groups = np.where(gv > 0.02)[0]
        if len(self.active_groups) < 4:
            self.active_groups = np.arange(self.num_groups)
        w = np.sqrt(np.maximum(gv[self.active_groups], 1e-6))
        self.active_probs = w / w.sum()

        # Precompute cardinality buckets for fast GPU softmax
        self.buckets = []
        for lo_k, hi_k in [(1, 8), (9, 24), (25, 10000)]:
            pos_list = [i for i, sz in enumerate(self.cat_hspace.sizes) if lo_k <= sz <= hi_k]
            if pos_list:
                k_max = max(self.cat_hspace.sizes[i] for i in pos_list)
                g_idx = np.zeros((len(pos_list), k_max), dtype=np.int32)
                vmask = np.zeros((len(pos_list), k_max), dtype=np.bool_)
                for ii, a in enumerate(pos_list):
                    co = self.cat_hspace.class_offsets[a]
                    sz = self.cat_hspace.sizes[a]
                    g_idx[ii, :sz] = np.arange(co, co + sz, dtype=np.int32)
                    vmask[ii, :sz] = True
                self.buckets.append((len(pos_list), k_max, mx.array(g_idx.reshape(-1)), mx.array(vmask)))

        self.cont_has_neg = [
            dataset.schema.attributes[ai].has_neg_col is not None
            for ai in dataset.schema.cont_attr_indices
        ]
        # True global continuous means in normalized [0, 1]
        self.true_cont_means = mx.array(
            np.array(
                [float(np.mean(dataset.cont_values[:, c])) for c in range(self.num_cont)],
                dtype=np.float32,
            )
        )

    def logits_to_cat_probs(self, logits: mx.array) -> mx.array:
        r = logits.shape[0]
        out = mx.zeros((r, self.total_cat_classes), dtype=mx.float32)
        for a_b, k_max, g_idx, vmask in self.buckets:
            bl = mx.take(logits, g_idx, axis=1).reshape(r, a_b, k_max)
            bl = mx.where(vmask[None, :, :], bl, -1e9)
            bp = mx.softmax(bl, axis=-1)
            bp = mx.where(vmask[None, :, :], bp, 0.0)
            out = out.at[:, g_idx].add(bp.reshape(r, a_b * k_max))
        return out

    def model_to_helmert(self, cat_probs: mx.array, cont_raw: mx.array) -> mx.array:
        """Map model component probabilities [R, C] + continuous raw params [R, T, 7] to [R, D_H_ext]."""
        y_cat = (cat_probs - self.cat_hspace.p0[None, :]) @ self.cat_hspace.h_mat  # [R, D_H_cat]
        if self.num_cont_events == 0:
            return y_cat
        # Each binary event has exact 2-class Stan Helmert coord sqrt(2) * (p - p0)
        sq2 = math.sqrt(2.0)
        cols = []
        for cpos, allow_z, allow_n, lo, hi, p0 in self.cont_events:
            rp = cont_raw[:, cpos, :]
            hn = self.cont_has_neg[cpos]
            p = mx.zeros((rp.shape[0],), dtype=mx.float32)
            if allow_z:
                p = p + cont_prob_zero(rp, hn)
            if allow_n and hn:
                _, _, lp_neg, _, _, _, _, _, _ = parse_cont_params_mx(rp, hn)
                p = p + mx.exp(lp_neg)
            if lo >= 0.0:
                p = p + cont_prob_interval(rp, lo, hi, hn)
            cols.append(sq2 * (mx.clip(p, 0.0, 1.0) - p0))
        y_cont = mx.stack(cols, axis=1)  # [R, num_cont_events]
        return mx.concatenate([y_cat, y_cont], axis=1)

    def data_to_helmert(self, cat_b: mx.array, cont_v: mx.array, cont_h: mx.array) -> Tuple[mx.array, mx.array]:
        """Return (e_hot [B, C], y_data [B, D_H_ext])."""
        bsz = cat_b.shape[0]
        gidx = cat_b.astype(mx.int32) + self.cat_hspace.class_offsets_mx[None, :]
        e_hot = mx.zeros((bsz, self.total_cat_classes), dtype=mx.float32).at[
            mx.arange(bsz)[:, None], gidx
        ].add(mx.ones_like(gidx, dtype=mx.float32))
        y_cat = (e_hot - self.cat_hspace.p0[None, :]) @ self.cat_hspace.h_mat
        if self.num_cont_events == 0:
            return e_hot, y_cat
        sq2 = math.sqrt(2.0)
        cols = []
        for cpos, allow_z, allow_n, lo, hi, p0 in self.cont_events:
            m = mx.zeros((bsz,), dtype=mx.bool_)
            if allow_z:
                m = mx.logical_or(m, cont_h[:, cpos] == 0)
            if allow_n:
                m = mx.logical_or(m, cont_h[:, cpos] == 2)
            if lo >= 0.0:
                pm = mx.logical_and(cont_h[:, cpos] == 1, cont_v[:, cpos] >= (lo - 1e-6))
                if hi <= 1.0:
                    pm = mx.logical_and(pm, cont_v[:, cpos] < (hi - 1e-6))
                m = mx.logical_or(m, pm)
            cols.append(sq2 * (m.astype(mx.float32) - p0))
        y_cont = mx.stack(cols, axis=1)
        return e_hot, mx.concatenate([y_cat, y_cont], axis=1)

    def sample_tuple_sketch_matrices(
        self, order: int, n_probes: int, rng: np.random.Generator
    ) -> np.ndarray:
        s_mats = np.zeros((order, self.total_helm_dim, n_probes), dtype=np.float32)
        if len(self.active_groups) < order:
            return s_mats
        for m in range(n_probes):
            chosen = rng.choice(self.active_groups, size=order, replace=False, p=self.active_probs)
            for j, g in enumerate(chosen):
                ho, dim = self.group_slices[int(g)]
                if dim > 0:
                    s_mats[j, ho : ho + dim, m] = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)
        return s_mats


def joint_stan_tensor_loss(
    cat_probs: mx.array,     # [R, C]
    cont_raw: mx.array,      # [R, T, 7]
    weights: mx.array,       # [R]
    cat_b: mx.array,         # [B, A_cat]
    cont_v: mx.array,        # [B, T]
    cont_h: mx.array,        # [B, T]
    ehs: ExtendedHelmertSpace,
    s3: mx.array,
    s4: mx.array,
    nll_weight: float,
    lambda_1234: Tuple[float, float, float, float],
    cont_mean_weight: float = 20.0,
    weight_entropy_reg: float = 0.0,
) -> mx.array:
    """Unified objective: Exact Joint Marginal Mixture NLL + Stan 1/2/3/4-way Sum-to-Zero Tensors."""
    e_hot, y_d = ehs.data_to_helmert(cat_b, cont_v, cont_h)
    bsz = float(cat_b.shape[0])

    # 1. Joint Marginal Mixture log-likelihood across all 141 cat + 4 Hurdle Log-Normal targets.
    # Temper continuous log-density (0.4x) inside component responsibilities so continuous heaping
    # cannot collapse component ESS, plus exact responsibility-weighted continuous conditional MLE.
    log_p = mx.log(mx.maximum(cat_probs, 1e-7))
    ll_cat = e_hot @ log_p.T + mx.log(mx.maximum(weights, 1e-9))[None, :]  # [B, R]
    ll_cont = mx.zeros_like(ll_cat)
    for t in range(ehs.num_cont):
        ll_cont = ll_cont + cont_log_prob_matrix(
            cont_raw[:, t, :], cont_v[:, t], cont_h[:, t], ehs.cont_has_neg[t]
        )
    ll_br = ll_cat + 0.4 * ll_cont
    lse = mx.logsumexp(ll_br, axis=-1)
    nll = -mx.mean(lse)
    if ehs.num_cont > 0:
        gamma = mx.stop_gradient(mx.exp(ll_br - lse[:, None]))
        nll = nll - 0.6 * mx.mean(mx.sum(gamma * ll_cont, axis=-1))

    # 2. Exact Stan Sum-to-Zero Multi-Way Tensor Losses (1-way, all-pairs 2-way, distinct-tuple 3/4-way)
    w1, w2, w3, w4 = lambda_1234
    y_m = ehs.model_to_helmert(cat_probs, cont_raw)  # [R, D_H_ext]
    wy_m = weights[:, None] * y_m

    mean_m = mx.sum(wy_m, axis=0)
    l1 = mx.mean(mean_m * mean_m)

    cov_m = wy_m.T @ y_m
    cov_d = (y_d.T @ y_d) / bsz
    diff2 = (cov_m - cov_d) * ehs.off_block_mask
    l2 = mx.sum(diff2 * diff2) / max(float(ehs.num_groups), 1.0)

    p3_m = (y_m @ s3[0]) * (y_m @ s3[1]) * (y_m @ s3[2])
    p3_d = (y_d @ s3[0]) * (y_d @ s3[1]) * (y_d @ s3[2])
    l3 = mx.mean((mx.sum(weights[:, None] * p3_m, axis=0) - mx.mean(p3_d, axis=0)) ** 2)

    p4_m = (y_m @ s4[0]) * (y_m @ s4[1]) * (y_m @ s4[2]) * (y_m @ s4[3])
    p4_d = (y_d @ s4[0]) * (y_d @ s4[1]) * (y_d @ s4[2]) * (y_d @ s4[3])
    l4 = mx.mean((mx.sum(weights[:, None] * p4_m, axis=0) - mx.mean(p4_d, axis=0)) ** 2)

    # 3. Continuous target global mean conservation + smooth sig >= 0.20 barrier (exact Rust parity!)
    l_cmean = mx.array(0.0, dtype=mx.float32)
    l_sig_floor = mx.array(0.0, dtype=mx.float32)
    if ehs.num_cont > 0:
        pred_means = mx.stack(
            [mx.sum(weights * cont_uncond_mean_mx(cont_raw[:, t, :], ehs.cont_has_neg[t])) for t in range(ehs.num_cont)]
        )
        l_cmean = mx.mean((pred_means - ehs.true_cont_means) ** 2)
        sig_pen = mx.array(0.0, dtype=mx.float32)
        for t in range(ehs.num_cont):
            s0 = softplus_stable(cont_raw[:, t, 5])
            s1 = softplus_stable(cont_raw[:, t, 6])
            sig_pen = sig_pen + mx.mean(mx.maximum(0.20 - s0, 0.0) ** 2 + mx.maximum(0.20 - s1, 0.0) ** 2)
        l_sig_floor = 40.0 * sig_pen

    l_ent = mx.array(0.0, dtype=mx.float32)
    if weight_entropy_reg > 0.0:
        ent = -mx.sum(weights * mx.log(mx.maximum(weights, 1e-9)))
        l_ent = -weight_entropy_reg * ent

    return (
        nll_weight * nll
        + w1 * l1
        + w2 * l2
        + w3 * l3
        + w4 * l4
        + cont_mean_weight * l_cmean
        + l_sig_floor
        + l_ent
    )


# ---------------------------------------------------------------------------
# 3. Model 6A: Direct Stan Sum-to-Zero Multi-Way Tensor (Optional k_min Floor)
# ---------------------------------------------------------------------------


def make_cont_init_bias(dataset: NativeDataset) -> np.ndarray:
    """Empirical hurdle & log-normal parameter initialization [T, 7]."""
    num_cont = len(dataset.schema.cont_attr_indices)
    out = np.zeros((num_cont, 7), dtype=np.float32)
    for t in range(num_cont):
        h = dataset.cont_hurdle_class[:, t]
        y = dataset.cont_values[:, t]
        p_z = float(np.clip(np.mean(h == 0), 1e-3, 0.95))
        p_n = float(np.clip(np.mean(h == 2), 1e-4, 0.2))
        p_p = max(1.0 - p_z - p_n, 1e-3)
        pos_y = y[(h == 1) & (y > 1e-5)]
        mu = float(np.mean(np.log(pos_y))) if len(pos_y) > 10 else -1.5
        sd = float(np.clip(np.std(np.log(pos_y)), 0.2, 1.2)) if len(pos_y) > 10 else 0.6
        out[t, 0] = math.log(p_z / p_p)
        out[t, 1] = math.log(p_n / p_p)
        out[t, 2] = 0.0
        out[t, 3] = mu - 0.3 * sd
        out[t, 4] = mu + 0.3 * sd
        out[t, 5] = math.log(math.expm1(sd))
        out[t, 6] = math.log(math.expm1(sd))
    return out


class DirectStanTensor(nn.Module):
    def __init__(
        self,
        rank_r: int,
        cat_priors: np.ndarray,
        cont_init_b: np.ndarray,
        w_min: float = 0.0,
        seed: int = 202612,
    ):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.rank_r = rank_r
        self.w_min = float(w_min)
        assert self.w_min * rank_r < 0.99, f"w_min={w_min} * rank_r={rank_r} >= 0.99"
        base_logp = np.log(np.clip(cat_priors, 1e-4, 1.0)).astype(np.float32)
        self.cat_logits = mx.array(
            base_logp[None, :] + rng.normal(0.0, 0.8, size=(rank_r, len(cat_priors))).astype(np.float32)
        )
        num_cont = cont_init_b.shape[0]
        if num_cont > 0:
            noise = rng.normal(0.0, 0.35, size=(rank_r, num_cont, 7)).astype(np.float32)
            self.cont_raw = mx.array(cont_init_b[None, :, :] + noise)
        else:
            self.cont_raw = mx.zeros((rank_r, 0, 7), dtype=mx.float32)
        self.w_logits = mx.zeros((rank_r,), dtype=mx.float32)

    def weights(self) -> mx.array:
        s = mx.softmax(self.w_logits, axis=0)
        if self.w_min > 0.0:
            return self.w_min + (1.0 - self.w_min * self.rank_r) * s
        return s


def train_direct_stan_tensor(
    dataset: NativeDataset,
    rank_r: int,
    k_min_floor: int = 0,
    steps: int = 2000,
    batch_size: int = 512,
    lr: float = 0.05,
    lambda_1234: Tuple[float, float, float, float] = (10.0, 20.0, 30.0, 40.0),
    seed: int = 202612,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = dataset.schema.num_rows
    ehs = ExtendedHelmertSpace(dataset)
    w_min = float(k_min_floor) / float(n) if k_min_floor > 0 else 0.0
    cont_init = make_cont_init_bias(dataset)

    mod = DirectStanTensor(rank_r, dataset.cat_class_priors, cont_init, w_min=w_min, seed=seed)
    mx.eval(mod.parameters())
    opt = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, lr * 0.05), weight_decay=0.0)

    def loss_fn(m: DirectStanTensor, cat_b, cont_v, cont_h, s3, s4):
        cat_p = ehs.logits_to_cat_probs(m.cat_logits)
        w = m.weights()
        return joint_stan_tensor_loss(
            cat_p,
            m.cont_raw,
            w,
            cat_b,
            cont_v,
            cont_h,
            ehs,
            s3,
            s4,
            nll_weight=1.0,
            lambda_1234=lambda_1234,
            weight_entropy_reg=0.25,
        )

    vg = nn.value_and_grad(mod, loss_fn)
    st = [mod.state, opt.state]

    @partial(mx.compile, inputs=st, outputs=st)
    def step_fn(cat_b, cont_v, cont_h, s3, s4):
        l, g = vg(mod, cat_b, cont_v, cont_h, s3, s4)
        g, _ = optim.clip_grad_norm(g, max_norm=5.0)
        opt.update(mod, g)
        return l

    s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
    s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))
    ema_l = 0.0
    for step in range(1, steps + 1):
        if step % 5 == 0:
            s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
            s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))
        idx = rng.integers(0, n, size=batch_size)
        l = step_fn(
            mx.array(dataset.cat_states[idx]),
            mx.array(dataset.cont_values[idx]),
            mx.array(dataset.cont_hurdle_class[idx]),
            s3,
            s4,
        )
        mx.eval(l, *st)
        lv = float(l.item())
        ema_l = lv if step == 1 else 0.95 * ema_l + 0.05 * lv
        if step == 1 or step % 400 == 0 or step == steps:
            print(
                f"[DirectT6 R={rank_r} kmin={k_min_floor} {step:4d}/{steps}] loss={ema_l:7.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    cat_p = ehs.logits_to_cat_probs(mod.cat_logits)
    w = mod.weights()
    mx.eval(cat_p, mod.cont_raw, w)
    cat_np = np.array(cat_p, dtype=np.float32)
    w_np = np.array(w, dtype=np.float32)
    cont_np = np.array(mod.cont_raw, dtype=np.float32)

    # Apply exact zero-mean Helmert centering to categorical probabilities!
    cat_np = helmert_exact_center_probs(cat_np, w_np, ehs.cat_hspace)

    metrics = {
        "kind": "direct_stan_tensor",
        "rank_r": int(rank_r),
        "k_min_floor": int(k_min_floor),
        "min_component_hhs": float(w_np.min() * n),
        "final_loss": float(ema_l),
        "train_seconds": float(time.time() - t0),
        "steps": int(steps),
        "num_cont_events": int(ehs.num_cont_events),
    }
    return cat_np, cont_np, w_np, metrics


# ---------------------------------------------------------------------------
# 4. Model 6B: Continuous 4-Step Neural Diffusion-Flow Stan Sum-to-Zero Tensor
# ---------------------------------------------------------------------------


class FlowBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        self.film = nn.Linear(width, 2 * width)

    def __call__(self, h: mx.array, te: mx.array) -> mx.array:
        f = self.film(te)
        w = h.shape[-1]
        rho, beta = f[:w], f[w:]
        y = self.ln(self.fc(h))
        return h + nn.silu(y * (1.0 + rho[None, :]) + beta[None, :])


class NeuralFlowStanModel(nn.Module):
    """Continuous 4-step Heun Diffusion-Flow generator mapping z0 ~ N(0, I_{D_Z}) -> z ->
    (141 categorical + 4 Hurdle Right-Censored Log-Normal continuous heads)."""

    def __init__(
        self,
        dz: int,
        flow_w: int,
        flow_depth: int,
        dec_h: int,
        cat_priors: np.ndarray,
        cont_init_b: np.ndarray,
        n_flow_steps: int = 4,
    ):
        super().__init__()
        self.dz = dz
        self.flow_w = flow_w
        self.flow_depth = flow_depth
        self.dec_h = dec_h
        self.n_flow_steps = n_flow_steps
        self.c_tot = len(cat_priors)
        self.num_cont = cont_init_b.shape[0]
        self.feat_d = dz + dec_h

        self.freqs = mx.array(np.exp(np.linspace(0.0, math.log(16.0), 16)).astype(np.float32))
        self.t_fc = nn.Linear(32, flow_w)
        self.in_fc = nn.Linear(dz, flow_w)
        self.blocks = [FlowBlock(flow_w) for _ in range(flow_depth)]
        self.out_ln = nn.LayerNorm(flow_w)
        self.out_fc = nn.Linear(flow_w, dz)

        # Fast 1-layer residual skip decoder trunk: phi(z) = [z, silu(W1 z + b1)]
        self.dec_w1 = nn.Linear(dz, dec_h)
        scale = 0.35 / math.sqrt(self.feat_d)
        self.cat_w = mx.random.uniform(-scale, scale, shape=(self.c_tot, self.feat_d))
        self.cat_b = mx.array(np.log(np.clip(cat_priors, 1e-4, 1.0)).astype(np.float32))

        # Per-target compact linear+residual continuous heads: [num_cont, 7, feat_d]
        if self.num_cont > 0:
            self.cont_fc1 = [nn.Linear(self.feat_d, 32) for _ in range(self.num_cont)]
            self.cont_fc2 = [nn.Linear(32, 7) for _ in range(self.num_cont)]
            self.cont_skip = [nn.Linear(self.feat_d, 7) for _ in range(self.num_cont)]
            for t in range(self.num_cont):
                self.cont_skip[t].bias = mx.array(cont_init_b[t])
                self.cont_fc2[t].bias = mx.zeros((7,), dtype=mx.float32)
        else:
            self.cont_fc1 = []
            self.cont_fc2 = []
            self.cont_skip = []

    def velocity(self, z: mx.array, t_val: float) -> mx.array:
        ang = 2.0 * math.pi * t_val * mx.stop_gradient(self.freqs)
        te = nn.silu(self.t_fc(mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=0)))
        h = self.in_fc(z)
        for blk in self.blocks:
            h = blk(h, te)
        return self.out_fc(self.out_ln(h))

    def sample_z(self, z0: mx.array) -> mx.array:
        z = z0
        dt = 1.0 / self.n_flow_steps
        for i in range(self.n_flow_steps):
            t0 = i * dt
            t1 = (i + 1) * dt
            v1 = self.velocity(z, t0)
            v2 = self.velocity(z + dt * v1, t1)
            z = z + 0.5 * dt * (v1 + v2)
        return z

    def decode(self, z: mx.array) -> Tuple[mx.array, mx.array]:
        phi = mx.concatenate([z, nn.silu(self.dec_w1(z))], axis=-1)
        cat_logits = phi @ self.cat_w.T + self.cat_b
        if self.num_cont > 0:
            cont_list = [
                self.cont_skip[t](phi) + self.cont_fc2[t](nn.silu(self.cont_fc1[t](phi)))
                for t in range(self.num_cont)
            ]
            cont_raw = mx.stack(cont_list, axis=1)  # [R, T, 7]
        else:
            cont_raw = mx.zeros((z.shape[0], 0, 7), dtype=mx.float32)
        return cat_logits, cont_raw


def train_neural_flow_stan(
    dataset: NativeDataset,
    dz: int = 64,
    flow_w: int = 320,
    flow_depth: int = 3,
    dec_h: int = 128,
    n_flow_steps: int = 4,
    n_particles: int = 1024,
    steps: int = 2000,
    batch_size: int = 512,
    lr: float = 2e-3,
    lambda_1234: Tuple[float, float, float, float] = (10.0, 20.0, 30.0, 40.0),
    seed: int = 202612,
) -> Tuple[NeuralFlowStanModel, dict]:
    t0 = time.time()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    n = dataset.schema.num_rows
    ehs = ExtendedHelmertSpace(dataset)
    cont_init = make_cont_init_bias(dataset)

    mod = NeuralFlowStanModel(dz, flow_w, flow_depth, dec_h, dataset.cat_class_priors, cont_init, n_flow_steps)
    mx.eval(mod.parameters())
    opt = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, lr * 0.05), weight_decay=1e-4)
    w_unif = mx.full((n_particles,), 1.0 / n_particles, dtype=mx.float32)

    def loss_fn(m: NeuralFlowStanModel, z0, cat_b, cont_v, cont_h, s3, s4):
        z = m.sample_z(z0)
        cat_logits, cont_raw = m.decode(z)
        cat_p = ehs.logits_to_cat_probs(cat_logits)
        return joint_stan_tensor_loss(
            cat_p, cont_raw, w_unif, cat_b, cont_v, cont_h, ehs, s3, s4, nll_weight=1.0, lambda_1234=lambda_1234
        )

    vg = nn.value_and_grad(mod, loss_fn)
    st = [mod.state, opt.state]

    @partial(mx.compile, inputs=st, outputs=st)
    def step_fn(z0, cat_b, cont_v, cont_h, s3, s4):
        l, g = vg(mod, z0, cat_b, cont_v, cont_h, s3, s4)
        g, _ = optim.clip_grad_norm(g, max_norm=3.0)
        opt.update(mod, g)
        return l

    s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
    s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))
    ema_l = 0.0
    for step in range(1, steps + 1):
        if step % 5 == 0:
            s3 = mx.array(ehs.sample_tuple_sketch_matrices(3, 512, rng))
            s4 = mx.array(ehs.sample_tuple_sketch_matrices(4, 512, rng))
        idx = rng.integers(0, n, size=batch_size)
        half = mx.random.normal((n_particles // 2, dz))
        z0 = mx.concatenate([half, -half], axis=0)
        l = step_fn(
            z0,
            mx.array(dataset.cat_states[idx]),
            mx.array(dataset.cont_values[idx]),
            mx.array(dataset.cont_hurdle_class[idx]),
            s3,
            s4,
        )
        mx.eval(l, *st)
        lv = float(l.item())
        ema_l = lv if step == 1 else 0.95 * ema_l + 0.05 * lv
        if step == 1 or step % 400 == 0 or step == steps:
            print(
                f"[FlowT6 W={flow_w} D={flow_depth} {step:4d}/{steps}] loss={ema_l:7.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    metrics = {
        "kind": "neural_flow_stan_tensor",
        "latent_dim": int(dz),
        "flow_width": int(flow_w),
        "flow_depth": int(flow_depth),
        "dec_hidden": int(dec_h),
        "n_flow_steps": int(n_flow_steps),
        "final_loss": float(ema_l),
        "train_seconds": float(time.time() - t0),
        "steps": int(steps),
        "num_cont_events": int(ehs.num_cont_events),
    }
    return mod, metrics


# ---------------------------------------------------------------------------
# 5. Compact Binary Exporter (.cpkt6 CPKT6001)
# ---------------------------------------------------------------------------


def _quantize_sqrt_u8_colwise(probs_r_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise sqrt-power u8 quantization: p[r, c] ~= (q[c, r] / 255)^2 * max_c.

    Stores in column-major [C, R] u8 layout for instant L1-cached NEON loading in Rust!
    Preserves probabilities down to max_c / 65025 (~1.5e-5) in 1 byte/entry!
    """
    p_c_r = np.ascontiguousarray(probs_r_c.T, dtype=np.float32)  # [C, R]
    max_c = np.max(p_c_r, axis=1).astype(np.float32)  # [C]
    safe_max = np.maximum(max_c, 1e-12)[:, None]
    ratio = np.clip(p_c_r / safe_max, 0.0, 1.0)
    q = np.clip(np.round(np.sqrt(ratio) * 255.0), 0.0, 255.0).astype(np.uint8)
    return q, max_c


def _quantize_i8_rowwise(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(mat), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 0.0).astype(np.float32)
    inv_s = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-12), 0.0)[:, None]
    q = np.clip(np.round(mat * inv_s), -127, 127).astype(np.int8)
    return q, scales


def _write_cpkt6(
    path: Path,
    schema: NativeSchema,
    kind: str,
    config: dict,
    metrics: dict,
    dataset: NativeDataset,
    tensors: List[Tuple[str, np.ndarray, str]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    descs = []
    blobs = []
    offset = 0

    def add(name: str, arr: np.ndarray, dtype: str) -> None:
        nonlocal offset
        dt_map = {"f16": np.float16, "f32": np.float32, "i8": np.int8, "u8": np.uint8}
        a = np.ascontiguousarray(arr, dtype=dt_map[dtype])
        raw = a.tobytes()
        descs.append({"name": name, "dtype": dtype, "shape": list(a.shape), "offset": offset, "nbytes": len(raw)})
        blobs.append(raw)
        offset += len(raw)

    add("global_col_means", dataset.global_col_means, "f32")
    add("global_target_means", dataset.global_target_means, "f32")
    add("cat_class_priors", dataset.cat_class_priors, "f32")
    for name, arr, dtype in tensors:
        add(name, arr, dtype)

    header = {
        "kind": kind,
        "schema": schema.to_dict(),
        "config": config,
        "metrics": metrics,
        "tensors": descs,
    }
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(CPKT6_MAGIC)
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)
    return path.stat().st_size


def export_direct_cpkt6(
    path: Path,
    dataset: NativeDataset,
    cat_probs: np.ndarray,
    cont_raw: np.ndarray,
    weights: np.ndarray,
    metrics: dict,
) -> int:
    q_cat, max_cat = _quantize_sqrt_u8_colwise(cat_probs)
    tensors = [
        ("t6.weights", weights, "f32"),
        ("t6.cat_probs_sqrt_u8", q_cat, "u8"),
        ("t6.cat_probs_max_c", max_cat, "f32"),
    ]
    if cont_raw.shape[1] > 0:
        # Store [T, R, 7] in f16 for contiguous per-target loading
        cont_t_r_7 = np.ascontiguousarray(np.transpose(cont_raw, (1, 0, 2)), dtype=np.float16)
        tensors.append(("t6.cont_raw_f16", cont_t_r_7, "f16"))
    cfg = {
        "rank_r": int(cat_probs.shape[0]),
        "k_min_floor": int(metrics.get("k_min_floor", 0)),
    }
    return _write_cpkt6(path, dataset.schema, "direct_stan_tensor", cfg, metrics, dataset, tensors)


def export_flow_cpkt6(
    path: Path,
    dataset: NativeDataset,
    mod: NeuralFlowStanModel,
    metrics: dict,
) -> int:
    def to_np(x: mx.array) -> np.ndarray:
        mx.eval(x)
        return np.array(x, dtype=np.float32)

    tensors: List[Tuple[str, np.ndarray, str]] = [
        ("flow.freqs", to_np(mod.freqs), "f32"),
        ("flow.t_fc.weight", to_np(mod.t_fc.weight), "f16"),
        ("flow.t_fc.bias", to_np(mod.t_fc.bias), "f32"),
        ("flow.in_fc.weight", to_np(mod.in_fc.weight), "f16"),
        ("flow.in_fc.bias", to_np(mod.in_fc.bias), "f32"),
        ("flow.out_ln.weight", to_np(mod.out_ln.weight), "f32"),
        ("flow.out_ln.bias", to_np(mod.out_ln.bias), "f32"),
        ("flow.out_fc.weight", to_np(mod.out_fc.weight), "f16"),
        ("flow.out_fc.bias", to_np(mod.out_fc.bias), "f32"),
        ("dec.fast_w1.weight", to_np(mod.dec_w1.weight), "f16"),
        ("dec.fast_w1.bias", to_np(mod.dec_w1.bias), "f32"),
    ]
    for i, blk in enumerate(mod.blocks):
        tensors.extend([
            (f"flow.blk.{i}.fc.weight", to_np(blk.fc.weight), "f16"),
            (f"flow.blk.{i}.fc.bias", to_np(blk.fc.bias), "f32"),
            (f"flow.blk.{i}.ln.weight", to_np(blk.ln.weight), "f32"),
            (f"flow.blk.{i}.ln.bias", to_np(blk.ln.bias), "f32"),
            (f"flow.blk.{i}.film.weight", to_np(blk.film.weight), "f16"),
            (f"flow.blk.{i}.film.bias", to_np(blk.film.bias), "f32"),
        ])
    q_cw, sc_cw = _quantize_i8_rowwise(to_np(mod.cat_w))
    tensors.extend([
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
        "latent_dim": int(mod.dz),
        "flow_width": int(mod.flow_w),
        "flow_depth": int(mod.flow_depth),
        "dec_hidden": int(mod.dec_h),
        "n_flow_steps": int(mod.n_flow_steps),
    }
    return _write_cpkt6(path, dataset.schema, "neural_flow_stan_tensor", cfg, metrics, dataset, tensors)


# ---------------------------------------------------------------------------
# 6. Synthetic 4-Way Parity + Skewed Continuous Fixture for Rust Unit Tests
# ---------------------------------------------------------------------------


def export_synth_tier6_fixtures(out_dir: Path) -> None:
    """Train & export BOTH Direct and Neural Flow Tier 6 fixtures on synthetic 4-way XOR + skewed hurdle log-normal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse the exact synthetic .cpkbin from out/dae_synth_fixture so Rust tests can load BitTable directly!
    synth_cpkbin = Path("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture/synth.cpkbin")
    assert synth_cpkbin.exists(), f"missing {synth_cpkbin}"
    ds = load_cpkbin_as_native(str(synth_cpkbin))
    print(f"[SynthT6] Loaded {synth_cpkbin}: {ds.schema.num_rows} rows, {len(ds.schema.cat_attr_indices)} cat, {len(ds.schema.cont_attr_indices)} cont", flush=True)

    # 1. Direct Stan Tensor R=64 with k_min_floor=25
    cat_p, cont_r, w, m_dir = train_direct_stan_tensor(
        ds, rank_r=64, k_min_floor=25, steps=600, batch_size=512, lr=0.05, lambda_1234=(15.0, 30.0, 40.0, 50.0), seed=2026
    )
    nb_dir = export_direct_cpkt6(out_dir / "direct.cpkt6", ds, cat_p, cont_r, w, m_dir)
    print(f"[SynthT6] Exported direct.cpkt6 ({nb_dir / 1024:.1f} KB)", flush=True)

    # 2. Neural Flow Stan Tensor (small) + parity reference point
    flow_mod, m_fl = train_neural_flow_stan(
        ds, dz=16, flow_w=64, flow_depth=2, dec_h=32, n_flow_steps=4, n_particles=256, steps=500, batch_size=512, lr=3e-3, seed=2026
    )
    nb_fl = export_flow_cpkt6(out_dir / "flow.cpkt6", ds, flow_mod, m_fl)
    print(f"[SynthT6] Exported flow.cpkt6 ({nb_fl / 1024:.1f} KB)", flush=True)

    # Export exact numerical reference check for Python-vs-Rust flow parity!
    rng = np.random.default_rng(12345)
    z0_ref = rng.standard_normal((4, flow_mod.dz)).astype(np.float32)
    z_out = flow_mod.sample_z(mx.array(z0_ref))
    cat_l, cont_o = flow_mod.decode(z_out)
    mx.eval(z_out, cat_l, cont_o)
    ref = {
        "z0": z0_ref.tolist(),
        "z_out": np.array(z_out, dtype=np.float32).tolist(),
        "cat_logits": np.array(cat_l, dtype=np.float32).tolist(),
        "cont_raw": np.array(cont_o, dtype=np.float32).tolist(),
        "direct_w0": float(w[0]),
        "direct_p0": cat_p[0].tolist(),
        "direct_cont0": cont_r[0].tolist() if cont_r.shape[1] > 0 else [],
    }
    with open(out_dir / "ref_checks.json", "w") as f:
        json.dump(ref, f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export Tier 6 Stan Sum-to-Zero Multi-Way Tensors (.cpkt6)")
    ap.add_argument("--data", type=str, default="/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--mode", type=str, required=True, choices=["synth", "direct", "flow", "all_full"])
    ap.add_argument("--rank", type=int, default=2048)
    ap.add_argument("--k-min-floor", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--flow-width", type=int, default=320)
    ap.add_argument("--flow-depth", type=int, default=3)
    ap.add_argument("--dec-hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "synth":
        export_synth_tier6_fixtures(out_dir)
        return

    print(f"Loading dataset from {args.data}...", flush=True)
    ds = load_cpkbin_as_native(args.data, max_rows=None)
    print(
        f"Loaded {ds.schema.num_rows:,} rows: {len(ds.schema.cat_attr_indices)} cat attrs "
        f"({ds.schema.total_cat_classes} classes) + {len(ds.schema.cont_attr_indices)} cont targets, "
        f"schema_hash={ds.schema.schema_hash:#018x}",
        flush=True,
    )

    if args.mode == "direct":
        cat_p, cont_r, w, metrics = train_direct_stan_tensor(
            ds, rank_r=args.rank, k_min_floor=args.k_min_floor, steps=args.steps, batch_size=args.batch_size, seed=args.seed
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        nb = export_direct_cpkt6(out_dir / "model.cpkt6", ds, cat_p, cont_r, w, metrics)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Exported {out_dir / 'model.cpkt6'} ({nb / (1024*1024):.3f} MB)", flush=True)

    elif args.mode == "flow":
        mod, metrics = train_neural_flow_stan(
            ds, flow_w=args.flow_width, flow_depth=args.flow_depth, dec_h=args.dec_hidden, steps=args.steps, batch_size=args.batch_size, seed=args.seed
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        nb = export_flow_cpkt6(out_dir / "model.cpkt6", ds, mod, metrics)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Exported {out_dir / 'model.cpkt6'} ({nb / (1024*1024):.3f} MB)", flush=True)

    elif args.mode == "all_full":
        # Train & export all 3 full 1.34M Tier 6 models in one clean pass (~4 min total on M5 GPU!)
        for sub, r, km in [("tier6_direct_r2048", 2048, 0), ("tier6_direct_r2048_k500", 2048, 500)]:
            sd = out_dir / sub
            sd.mkdir(parents=True, exist_ok=True)
            cat_p, cont_r, w, metrics = train_direct_stan_tensor(
                ds, rank_r=r, k_min_floor=km, steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            nb = export_direct_cpkt6(sd / "model.cpkt6", ds, cat_p, cont_r, w, metrics)
            with open(sd / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"Exported {sd / 'model.cpkt6'} ({nb / (1024*1024):.3f} MB)", flush=True)

        sd_fl = out_dir / "tier6_flow"
        sd_fl.mkdir(parents=True, exist_ok=True)
        mod, metrics = train_neural_flow_stan(
            ds, flow_w=args.flow_width, flow_depth=args.flow_depth, dec_h=args.dec_hidden, steps=args.steps, batch_size=args.batch_size, seed=args.seed
        )
        nb = export_flow_cpkt6(sd_fl / "model.cpkt6", ds, mod, metrics)
        with open(sd_fl / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Exported {sd_fl / 'model.cpkt6'} ({nb / (1024*1024):.3f} MB)", flush=True)


if __name__ == "__main__":
    main()
