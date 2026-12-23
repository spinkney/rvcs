"""MLX implementation of Premkumar & Lucioni (2026) Diffusion Encoder + Native-Attribute Decoder.

Implements:
- NativeAttributeDecoder: shared SiLU residual trunk + bucketed exact ragged softmax
  categorical heads + 2-component Hurdle Right-Censored Log-Normal continuous heads.
- TabularDiffusionEncoder: VP SDE entropy-matching network e_theta(z_tilde, s; x_obs)
  with frozen Fourier time embeddings (Sec. E.2), attribute-token cross-attention (Sec. E.4),
  AdaLN/FiLM residual MLP blocks (Sec. E.5), and Heun PF-ODE sampling (Sec. 5).
- Binary exporter (.cpkdae CPKDAE01 format) and posterior latent buffer exporter (.cpklat).
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from schema import NativeDataset, NativeSchema

CPKDAE_MAGIC = b"CPKDAE01"
CPKLAT_MAGIC = b"CPKLAT01"
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
LOG_2PI = math.log(2.0 * math.pi)


def log_ndtr(x: mx.array) -> mx.array:
    """Numerically stable log(Phi(x)) with full float32 accuracy and smooth gradients across all real x."""
    # Main region x > -3.0: Phi(x) >= 0.00135 so float32 erf keeps full accuracy
    safe_x = mx.maximum(x, -3.0)
    main = mx.log(mx.maximum(0.5 * (1.0 + mx.erf(safe_x * INV_SQRT_2)), 1e-30))
    # Tail region x <= -3.0: Phi(x) = 0.5 * exp(-x^2/2) * erfcx(-x/sqrt(2))
    # Laplace's exact continued fraction for erfcx(u) at u = -x/sqrt(2) >= 2.12 (8 levels -> <1e-7 err)
    u = mx.maximum(-x * INV_SQRT_2, 2.0)
    cf = mx.zeros_like(u)
    for k in range(8, 0, -1):
        cf = (0.5 * k) / (u + cf)
    erfcx_u = (1.0 / math.sqrt(math.pi)) / (u + cf)
    tail = math.log(0.5) - 0.5 * x * x + mx.log(mx.maximum(erfcx_u, 1e-30))
    return mx.where(x > -3.0, main, tail)


def softplus_stable(x: mx.array) -> mx.array:
    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


@dataclass
class DaeConfig:
    latent_dim: int = 40
    dec_hidden: int = 128
    trunk_kind: str = "resmlp_2layer"
    cont_hidden: int = 32
    cont_mix_k: int = 2
    enc_tok_dim: int = 128
    enc_width: int = 256
    enc_depth: int = 4
    enc_heads: int = 4
    time_dim: int = 128
    fourier_scale: float = 10.0
    beta_min: float = 0.1
    beta_max: float = 12.0
    s_eps: float = 1e-3
    gamma: float = 0.5
    langevin_steps: int = 10
    langevin_dt: float = 0.02
    pf_ode_steps: int = 8
    seed: int = 202612

    def to_dict(self) -> dict:
        return {
            "latent_dim": self.latent_dim,
            "dec_hidden": self.dec_hidden,
            "trunk_kind": self.trunk_kind,
            "cont_hidden": self.cont_hidden,
            "cont_mix_k": self.cont_mix_k,
            "enc_tok_dim": self.enc_tok_dim,
            "enc_width": self.enc_width,
            "enc_depth": self.enc_depth,
            "enc_heads": self.enc_heads,
            "time_dim": self.time_dim,
            "fourier_scale": self.fourier_scale,
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "s_eps": self.s_eps,
            "gamma": self.gamma,
            "langevin_steps": self.langevin_steps,
            "langevin_dt": self.langevin_dt,
            "pf_ode_steps": self.pf_ode_steps,
            "seed": self.seed,
        }


class _CatBucket:
    """Precomputed index tensors for fused vectorized segment-softmax over a cardinality bucket."""

    def __init__(self, attr_pos_list: List[int], offsets: List[int], sizes: List[int]):
        self.attr_pos = mx.array(attr_pos_list, dtype=mx.int32)  # [A_b]
        self.a_b = len(attr_pos_list)
        self.k_max = max(sizes)
        # Gather index into flat [total_cat_classes], clamped to 0 for pad slots
        gather_idx = np.zeros((self.a_b, self.k_max), dtype=np.int32)
        valid_mask = np.zeros((self.a_b, self.k_max), dtype=np.bool_)
        for i, (off, sz) in enumerate(zip(offsets, sizes)):
            gather_idx[i, :sz] = np.arange(off, off + sz, dtype=np.int32)
            valid_mask[i, :sz] = True
        self.gather_idx = mx.array(gather_idx.reshape(-1), dtype=mx.int32)
        self.valid_mask = mx.array(valid_mask, dtype=mx.bool_)  # [A_b, K_max]


class ContTargetHead(nn.Module):
    """Per-target residual MLP predicting 3-way hurdle logits + 2-component right-censored log-normal."""

    def __init__(self, in_dim: int, hidden_dim: int, has_neg: bool, mix_k: int = 2):
        super().__init__()
        self.has_neg = has_neg
        self.mix_k = mix_k
        # Outputs: [logit_zero, logit_neg (always 1 slot; unused if not has_neg), mix_logit, mu_0, mu_1, raw_s_0, raw_s_1]
        self.out_dim = 2 + (mix_k - 1) + 2 * mix_k
        self.w_skip = nn.Linear(in_dim, self.out_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, self.out_dim)
        # Initialize bias to reasonable neutral log-normal parameters (mu ~ -1.5, sigma ~ 0.6)
        init_b = np.zeros(self.out_dim, dtype=np.float32)
        init_b[0] = -2.0  # logit_zero
        init_b[1] = -5.0  # logit_neg
        init_b[2] = 0.0   # mix_logit
        init_b[3] = -1.8  # mu_0
        init_b[4] = -1.0  # mu_1
        init_b[5] = -0.3  # raw_sigma_0 -> softplus ~= 0.55
        init_b[6] = -0.3  # raw_sigma_1 -> softplus ~= 0.55
        self.w_skip.bias = mx.array(init_b)
        self.fc2.bias = mx.zeros((self.out_dim,))

    def __call__(self, phi: mx.array) -> mx.array:
        return self.w_skip(phi) + self.fc2(nn.silu(self.fc1(phi)))

    def log_prob(self, phi: mx.array, y: mx.array, h_cls: mx.array) -> mx.array:
        """Exact log p(y, hurdle_class | z) for right-censored hurdle log-normal mixture."""
        out = self(phi)  # [B, 7]
        logit_zero = out[:, 0]
        logit_neg = out[:, 1]
        mix_logit = out[:, 2]
        mu0 = mx.clip(out[:, 3], -9.0, 4.0)
        mu1 = mx.clip(out[:, 4], -9.0, 4.0)
        sig0 = mx.clip(softplus_stable(out[:, 5]), 0.05, 2.5)
        sig1 = mx.clip(softplus_stable(out[:, 6]), 0.05, 2.5)

        # Hurdle gate log-probabilities
        if self.has_neg:
            # 3-way softmax over [zero (0), pos (1), neg (2)] with pos logit anchored at 0
            zeros_ref = mx.zeros_like(logit_zero)
            h_logits = mx.stack([logit_zero, zeros_ref, logit_neg], axis=-1)  # [B, 3]
            h_logp = h_logits - mx.logsumexp(h_logits, axis=-1, keepdims=True)
            lp_zero = h_logp[:, 0]
            lp_pos = h_logp[:, 1]
            lp_neg = h_logp[:, 2]
        else:
            # 2-way binary hurdle: P(zero) = sigmoid(logit_zero), P(pos) = sigmoid(-logit_zero)
            lp_zero = -softplus_stable(-logit_zero)
            lp_pos = -softplus_stable(logit_zero)
            lp_neg = lp_zero

        # Mixture weights log w0, log w1
        lw0 = -softplus_stable(-mix_logit)
        lw1 = -softplus_stable(mix_logit)

        # Interior density on 0 < y < 1: log N(log y; mu, sig^2) - log y
        y_safe = mx.clip(y, 1e-5, 1.0)
        log_y = mx.log(y_safe)
        lp_int0 = lw0 - 0.5 * LOG_2PI - mx.log(sig0) - log_y - 0.5 * ((log_y - mu0) / sig0) ** 2
        lp_int1 = lw1 - 0.5 * LOG_2PI - mx.log(sig1) - log_y - 0.5 * ((log_y - mu1) / sig1) ** 2
        m_int = mx.maximum(lp_int0, lp_int1)
        lp_int = m_int + mx.log(mx.exp(lp_int0 - m_int) + mx.exp(lp_int1 - m_int))

        # Right-censored cap at y >= 1 - 1e-6: log(w0 * Phi(mu0/sig0) + w1 * Phi(mu1/sig1))
        lp_cap0 = lw0 + log_ndtr(mu0 / sig0)
        lp_cap1 = lw1 + log_ndtr(mu1 / sig1)
        m_cap = mx.maximum(lp_cap0, lp_cap1)
        lp_cap = m_cap + mx.log(mx.exp(lp_cap0 - m_cap) + mx.exp(lp_cap1 - m_cap))

        is_cap = y >= (1.0 - 1e-6)
        lp_y_given_pos = mx.where(is_cap, lp_cap, lp_int)
        lp_total_pos = lp_pos + lp_y_given_pos

        lp = mx.where(h_cls == 1, lp_total_pos, lp_zero)
        if self.has_neg:
            lp = mx.where(h_cls == 2, lp_neg, lp)
        return lp


class NativeAttributeDecoder(nn.Module):
    """Coordinate-separable nonlinear decoder outputting native mixed-type attribute distributions."""

    def __init__(self, schema: NativeSchema, cfg: DaeConfig, cat_class_priors: np.ndarray):
        super().__init__()
        self.latent_dim = cfg.latent_dim
        self.trunk_kind = cfg.trunk_kind
        self.num_cat_attrs = len(schema.cat_attr_indices)
        self.num_cont_attrs = len(schema.cont_attr_indices)
        self.total_cat_classes = schema.total_cat_classes

        if self.trunk_kind == "fast_skip_1layer":
            # Fast 1-layer residual skip trunk: phi(z) = concat([z, silu(W1 @ z + b1)])
            self.fast_w1 = nn.Linear(cfg.latent_dim, cfg.dec_hidden)
            feat_dim = cfg.latent_dim + cfg.dec_hidden
        elif self.trunk_kind == "resmlp_2layer":
            # Shared 2-layer residual latent trunk: z -> H -> H
            self.in_proj = nn.Linear(cfg.latent_dim, cfg.dec_hidden)
            self.ln1 = nn.LayerNorm(cfg.dec_hidden)
            self.res_fc1 = nn.Linear(cfg.dec_hidden, cfg.dec_hidden)
            self.res_fc2 = nn.Linear(cfg.dec_hidden, cfg.dec_hidden)
            self.ln2 = nn.LayerNorm(cfg.dec_hidden)
            feat_dim = cfg.dec_hidden
        else:
            raise ValueError(f"Unsupported trunk_kind: {self.trunk_kind!r}")

        self.feat_dim = feat_dim
        self.hidden_dim = feat_dim

        # Coordinate-separable categorical heads packed as [total_cat_classes, feat_dim]
        if self.total_cat_classes > 0:
            scale = 0.35 / math.sqrt(feat_dim)
            self.cat_w = mx.random.uniform(
                -scale, scale, shape=(self.total_cat_classes, feat_dim)
            )
            # Initialize biases to empirical log-priors so step 0 starts calibrated
            init_b = np.log(np.clip(cat_class_priors, 1e-4, 1.0)).astype(np.float32)
            self.cat_b = mx.array(init_b)
        else:
            self.cat_w = mx.zeros((0, feat_dim))
            self.cat_b = mx.zeros((0,))

        # Precompute 3 cardinality buckets for fused GPU segment-softmax
        offsets: List[int] = []
        sizes: List[int] = []
        off = 0
        for ai in schema.cat_attr_indices:
            k = schema.attributes[ai].num_classes
            offsets.append(off)
            sizes.append(k)
            off += k

        buckets: List[_CatBucket] = []
        for lo_k, hi_k in [(1, 8), (9, 24), (25, 10000)]:
            pos_list = [i for i, sz in enumerate(sizes) if lo_k <= sz <= hi_k]
            if pos_list:
                buckets.append(
                    _CatBucket(
                        pos_list,
                        [offsets[i] for i in pos_list],
                        [sizes[i] for i in pos_list],
                    )
                )
        self._buckets = buckets

        # Per-target hurdle right-censored log-normal heads
        self.cont_heads = [
            ContTargetHead(
                feat_dim,
                cfg.cont_hidden,
                has_neg=(schema.attributes[ai].has_neg_col is not None),
                mix_k=cfg.cont_mix_k,
            )
            for ai in schema.cont_attr_indices
        ]

    def trunk(self, z: mx.array) -> mx.array:
        if self.trunk_kind == "fast_skip_1layer":
            return mx.concatenate([z, nn.silu(self.fast_w1(z))], axis=-1)
        h = nn.silu(self.ln1(self.in_proj(z)))
        r = self.res_fc2(nn.silu(self.res_fc1(h)))
        return self.ln2(h + r)

    def log_prob(
        self,
        z: mx.array,
        cat_states: mx.array,
        cont_values: mx.array,
        cont_hurdle: mx.array,
        cont_weight: float = 4.0,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Compute exact per-row log p_psi(x | z) = sum_a log p(x_a | z) + cont_weight * sum_t log p(y_t | z).

        Returns (total_logp [B], cat_logp [B], cont_logp [B]).
        """
        phi = self.trunk(z)  # [B, H]
        bsz = z.shape[0]
        cat_lp = mx.zeros((bsz,), dtype=mx.float32)

        if self.total_cat_classes > 0:
            all_logits = phi @ self.cat_w.T + self.cat_b  # [B, sum_K]
            for bkt in self._buckets:
                # Gather [B, A_b, K_max]
                b_logits = mx.take(all_logits, bkt.gather_idx, axis=1).reshape(
                    bsz, bkt.a_b, bkt.k_max
                )
                b_logits = mx.where(bkt.valid_mask[None, :, :], b_logits, -1e9)
                lse = mx.logsumexp(b_logits, axis=-1)  # [B, A_b]
                targets = mx.take(cat_states, bkt.attr_pos, axis=1).astype(mx.int32)  # [B, A_b]
                chosen = mx.take_along_axis(b_logits, targets[:, :, None], axis=-1)[:, :, 0]
                cat_lp = cat_lp + mx.sum(chosen - lse, axis=-1)

        cont_lp = mx.zeros((bsz,), dtype=mx.float32)
        for t, head in enumerate(self.cont_heads):
            cont_lp = cont_lp + head.log_prob(phi, cont_values[:, t], cont_hurdle[:, t])

        return cat_lp + cont_weight * cont_lp, cat_lp, cont_lp


class AdaLnCrossAttnBlock(nn.Module):
    """Residual MLP block with per-block multi-head cross-attention over observed attribute tokens
    and DiT-style AdaLN/FiLM modulation (Premkumar & Lucioni Sec. E.4-E.5, Eqs. 56-59)."""

    def __init__(self, width: int, tok_dim: int, time_dim: int, num_heads: int):
        super().__init__()
        self.width = width
        self.tok_dim = tok_dim
        self.num_heads = num_heads
        self.head_dim = tok_dim // num_heads
        assert tok_dim % num_heads == 0

        self.q_proj = nn.Linear(width, tok_dim)
        self.k_proj = nn.Linear(tok_dim, tok_dim)
        self.v_proj = nn.Linear(tok_dim, tok_dim)
        self.o_proj = nn.Linear(tok_dim, tok_dim)

        self.cond_proj = nn.Linear(time_dim + 2 * tok_dim, width)
        self.film_proj = nn.Linear(width, 2 * width)
        # Initialize FiLM near identity with tiny live weights so attention receives step-1 gradients
        self.film_proj.weight = mx.random.normal((2 * width, width)) * 0.02
        self.film_proj.bias = mx.zeros((2 * width,))

        self.fc = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)

    def precompute_kv(self, x_tokens: mx.array) -> Tuple[mx.array, mx.array]:
        bsz, n_tok, _ = x_tokens.shape
        k = self.k_proj(x_tokens).reshape(bsz, n_tok, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x_tokens).reshape(bsz, n_tok, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(
        self,
        h: mx.array,
        e_s: mx.array,
        x_pool: mx.array,
        k: mx.array,
        v: mx.array,
        token_mask: mx.array,
    ) -> mx.array:
        """
        h: [B, width]
        e_s: [B, time_dim]
        x_pool: [B, tok_dim]
        k, v: [B, H, N_tok, head_dim]
        token_mask: [B, N_tok] bool (True = valid observed token; at least 1 True per row!)
        """
        bsz = h.shape[0]
        q = self.q_proj(h).reshape(bsz, self.num_heads, 1, self.head_dim)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = (q @ k.transpose(0, 1, 3, 2)) * scale  # [B, H, 1, N_tok]
        attn_logits = mx.where(token_mask[:, None, None, :], attn_logits, -1e9)
        attn_w = mx.softmax(attn_logits, axis=-1)
        attended = (attn_w @ v).transpose(0, 2, 1, 3).reshape(bsz, self.tok_dim)
        attended = self.o_proj(attended)

        c = nn.silu(self.cond_proj(mx.concatenate([e_s, x_pool, attended], axis=-1)))
        film = self.film_proj(c)
        rho = film[:, : self.width]
        beta = film[:, self.width :]

        h_out = self.ln(self.fc(h))
        h_out = h_out * (1.0 + rho) + beta
        h_out = nn.silu(h_out)
        return h + h_out


class TabularDiffusionEncoder(nn.Module):
    """Entropy-matching diffusion encoder e_theta(z_tilde, s; x_obs) (Premkumar & Lucioni Sec. 5 & E).

    Supports three unified conditioning modes via token_mask:
    - Full row (all attributes observed): posterior q*(z | x) for Algorithm 1 warm-start.
    - Empty row (only [NULL] token active): exact aggregate prior q_agg(z).
    - Partial attribute subset x_C: temperature-1 conditional posterior q(z | x_C).
    """

    def __init__(self, schema: NativeSchema, cfg: DaeConfig):
        super().__init__()
        self.cfg = cfg
        self.latent_dim = cfg.latent_dim
        self.num_cat_attrs = len(schema.cat_attr_indices)
        self.num_cont_attrs = len(schema.cont_attr_indices)
        self.num_attrs = self.num_cat_attrs + self.num_cont_attrs
        self.tok_dim = cfg.enc_tok_dim
        self.time_dim = cfg.time_dim

        # Frozen Random Fourier Feature matrix B_s in R^{M x 1} (Eq. 52, Sec. E.2)
        rng = np.random.default_rng(cfg.seed + 101)
        self.b_s = mx.array(
            (rng.standard_normal((cfg.time_dim, 1)) * cfg.fourier_scale).astype(np.float32)
        )
        self.time_fc = nn.Linear(2 * cfg.time_dim, cfg.time_dim)

        # Observed attribute token embeddings
        # Token 0 is reserved for [NULL]; tokens 1..num_cat_attrs are categorical; last num_cont_attrs are continuous
        self.null_token = mx.random.normal((cfg.enc_tok_dim,)) * 0.05
        self.attr_emb = mx.random.normal((self.num_attrs, cfg.enc_tok_dim)) * 0.05
        if schema.total_cat_classes > 0:
            self.cat_val_emb = mx.random.normal((schema.total_cat_classes, cfg.enc_tok_dim)) * 0.1
        else:
            self.cat_val_emb = mx.zeros((0, cfg.enc_tok_dim))

        # Per-cat global offset for O(1) embedding lookup
        cat_offsets = []
        off = 0
        for ai in schema.cat_attr_indices:
            cat_offsets.append(off)
            off += schema.attributes[ai].num_classes
        self._cat_offsets = mx.array(cat_offsets, dtype=mx.int32)  # [A_cat]

        # Continuous attribute feature encoder: [is_zero, is_neg, is_cap, log_y_norm, sin(pi*y), cos(pi*y)] -> tok_dim
        self.cont_val_fc = nn.Linear(6, cfg.enc_tok_dim)

        # Latent + pooled-attribute input projection + AdaLN Cross-Attention residual blocks + readout
        self.z_in = nn.Linear(cfg.latent_dim, cfg.enc_width)
        self.pool_in = nn.Linear(cfg.enc_tok_dim, cfg.enc_width)
        self.blocks = [
            AdaLnCrossAttnBlock(cfg.enc_width, cfg.enc_tok_dim, cfg.time_dim, cfg.enc_heads)
            for _ in range(cfg.enc_depth)
        ]
        self.out_ln = nn.LayerNorm(cfg.enc_width)
        self.out_proj = nn.Linear(cfg.enc_width, cfg.latent_dim)
        self.out_proj.weight = mx.random.normal((cfg.latent_dim, cfg.enc_width)) * 0.02
        self.out_proj.bias = mx.zeros((cfg.latent_dim,))

    def beta(self, s: mx.array) -> mx.array:
        return self.cfg.beta_min + s * (self.cfg.beta_max - self.cfg.beta_min)

    def alpha_bar(self, s: mx.array) -> mx.array:
        integral = self.cfg.beta_min * s + 0.5 * (self.cfg.beta_max - self.cfg.beta_min) * s * s
        return mx.exp(-integral)

    def embed_time(self, s: mx.array) -> mx.array:
        # s: [B] or [B, 1]
        s_col = s.reshape(-1, 1)
        angles = (2.0 * math.pi) * (s_col @ mx.stop_gradient(self.b_s).T)
        ff = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        return nn.silu(self.time_fc(ff))

    def build_tokens(
        self,
        cat_states: mx.array,
        cont_values: mx.array,
        cont_hurdle: mx.array,
        attr_keep_mask: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        """Build [B, 1 + A_cat + A_cont, tok_dim] token sequence and boolean mask.

        Token index 0 is [NULL], activated ONLY when zero attributes are kept for a row!
        """
        bsz = cat_states.shape[0]
        parts = [mx.broadcast_to(self.null_token[None, None, :], (bsz, 1, self.tok_dim))]

        if self.num_cat_attrs > 0:
            flat_idx = cat_states.astype(mx.int32) + self._cat_offsets[None, :]  # [B, A_cat]
            c_tok = self.cat_val_emb[flat_idx] + self.attr_emb[None, : self.num_cat_attrs, :]
            parts.append(c_tok)

        if self.num_cont_attrs > 0:
            is_zero = (cont_hurdle == 0).astype(mx.float32)
            is_neg = (cont_hurdle == 2).astype(mx.float32)
            is_cap = (cont_values >= (1.0 - 1e-6)).astype(mx.float32)
            log_y = (mx.log(mx.clip(cont_values, 1e-4, 1.0)) + 2.0) * 0.5
            s_y = mx.sin(math.pi * cont_values)
            c_y = mx.cos(math.pi * cont_values)
            feats = mx.stack([is_zero, is_neg, is_cap, log_y, s_y, c_y], axis=-1)  # [B, A_cont, 6]
            t_tok = self.cont_val_fc(feats) + self.attr_emb[None, self.num_cat_attrs :, :]
            parts.append(t_tok)

        tokens = mx.concatenate(parts, axis=1)  # [B, 1 + A, tok_dim]
        any_obs = mx.any(attr_keep_mask, axis=1, keepdims=True)  # [B, 1]
        null_active = mx.logical_not(any_obs)
        mask = mx.concatenate([null_active, attr_keep_mask], axis=1)  # [B, 1 + A]
        return tokens, mask

    def _pool_tokens(self, x_tokens: mx.array, token_mask: mx.array) -> mx.array:
        m_f = token_mask.astype(mx.float32)  # [B, N_tok]
        cnt = mx.maximum(mx.sum(m_f, axis=1, keepdims=True), 1.0)
        return mx.sum(x_tokens * m_f[:, :, None], axis=1) / mx.sqrt(cnt)

    def forward_raw_cached(
        self,
        z_tilde: mx.array,
        s: mx.array,
        x_pool: mx.array,
        kv_list: List[Tuple[mx.array, mx.array]],
        token_mask: mx.array,
    ) -> mx.array:
        e_s = self.embed_time(s)
        h = self.z_in(z_tilde) + self.pool_in(x_pool)
        for blk, (k, v) in zip(self.blocks, kv_list):
            h = blk(h, e_s, x_pool, k, v, token_mask)
        return self.out_proj(self.out_ln(h))

    def forward_raw_with_tokens(
        self,
        z_tilde: mx.array,
        s: mx.array,
        x_tokens: mx.array,
        token_mask: mx.array,
    ) -> mx.array:
        """Unit-variance preconditioned output: `e_theta = raw / sqrt(1 - alpha_bar(s))`."""
        x_pool = self._pool_tokens(x_tokens, token_mask)
        kv_list = [blk.precompute_kv(x_tokens) for blk in self.blocks]
        return self.forward_raw_cached(z_tilde, s, x_pool, kv_list, token_mask)

    def forward_with_tokens(
        self,
        z_tilde: mx.array,
        s: mx.array,
        x_tokens: mx.array,
        token_mask: mx.array,
    ) -> mx.array:
        raw = self.forward_raw_with_tokens(z_tilde, s, x_tokens, token_mask)
        denom = mx.sqrt(mx.maximum(1.0 - self.alpha_bar(s), 1e-6))[:, None]
        return raw / denom

    def __call__(
        self,
        z_tilde: mx.array,
        s: mx.array,
        cat_states: mx.array,
        cont_values: mx.array,
        cont_hurdle: mx.array,
        attr_keep_mask: mx.array,
    ) -> mx.array:
        tokens, mask = self.build_tokens(cat_states, cont_values, cont_hurdle, attr_keep_mask)
        return self.forward_with_tokens(z_tilde, s, tokens, mask)

    def sample_pf_ode(
        self,
        cat_states: mx.array,
        cont_values: mx.array,
        cont_hurdle: mx.array,
        attr_keep_mask: mx.array,
        z0: mx.array,
        n_steps: Optional[int] = None,
    ) -> mx.array:
        """Integrate reverse-time PF-ODE dz/dt = +(beta(T-t)/2) * e_theta(z, T-t; x_obs) via 2nd-order Heun."""
        steps = n_steps if n_steps is not None else self.cfg.pf_ode_steps
        tokens, mask = self.build_tokens(cat_states, cont_values, cont_hurdle, attr_keep_mask)
        x_pool = self._pool_tokens(tokens, mask)
        kv_list = [blk.precompute_kv(tokens) for blk in self.blocks]
        bsz = z0.shape[0]
        # Quadratic time grid denser near s = s_eps for sharp terminal score resolution
        u = np.linspace(1.0, 0.0, steps + 1)
        s_grid = self.cfg.s_eps + (1.0 - self.cfg.s_eps) * (u * u)

        z = z0
        for i in range(steps):
            s_cur = float(s_grid[i])
            s_nxt = float(s_grid[i + 1])
            dt = s_cur - s_nxt  # positive reverse step
            s_cur_arr = mx.full((bsz,), s_cur, dtype=mx.float32)
            c1 = 0.5 * float(self.beta(mx.array(s_cur))) / math.sqrt(max(1.0 - float(self.alpha_bar(mx.array(s_cur))), 1e-6))
            v1 = c1 * self.forward_raw_cached(z, s_cur_arr, x_pool, kv_list, mask)
            z_euler = z + dt * v1
            s_nxt_arr = mx.full((bsz,), s_nxt, dtype=mx.float32)
            c2 = 0.5 * float(self.beta(mx.array(s_nxt))) / math.sqrt(max(1.0 - float(self.alpha_bar(mx.array(s_nxt))), 1e-6))
            v2 = c2 * self.forward_raw_cached(z_euler, s_nxt_arr, x_pool, kv_list, mask)
            z = z + 0.5 * dt * (v1 + v2)
        return z


def _quantize_i8_rowwise(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row i8 quantization + f32 scale."""
    max_abs = np.max(np.abs(mat), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 0.0).astype(np.float32)
    inv_s = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-12), 0.0)[:, None]
    q = np.clip(np.round(mat * inv_s), -127, 127).astype(np.int8)
    return q, scales


def export_cpkdae(
    path: str | Path,
    schema: NativeSchema,
    cfg: DaeConfig,
    decoder: NativeAttributeDecoder,
    encoder: TabularDiffusionEncoder,
    dataset: NativeDataset,
    metrics: dict,
) -> int:
    """Export trained Diffusion Encoder + Native-Attribute Decoder to compact binary CPKDAE01 format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tensor_descs: List[dict] = []
    blobs: List[bytes] = []
    offset = 0

    def add_tensor(name: str, arr: np.ndarray, dtype: str) -> None:
        nonlocal offset
        if dtype == "f16":
            a = np.ascontiguousarray(arr, dtype=np.float16)
        elif dtype == "f32":
            a = np.ascontiguousarray(arr, dtype=np.float32)
        elif dtype == "i8":
            a = np.ascontiguousarray(arr, dtype=np.int8)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        raw = a.tobytes()
        tensor_descs.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(a.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        blobs.append(raw)
        offset += len(raw)

    def to_np(x: mx.array) -> np.ndarray:
        return np.array(x, dtype=np.float32)

    # 1. Global empirical anchors (tiny ~5.4 KB)
    add_tensor("global_col_means", dataset.global_col_means, "f32")
    add_tensor("global_target_means", dataset.global_target_means, "f32")
    add_tensor("cat_class_priors", dataset.cat_class_priors, "f32")

    # 2. Decoder weights (trunk in f16, categorical heads in i8 + f32 scale, target heads in f16)
    if decoder.trunk_kind == "fast_skip_1layer":
        add_tensor("dec.fast_w1.weight", to_np(decoder.fast_w1.weight), "f16")
        add_tensor("dec.fast_w1.bias", to_np(decoder.fast_w1.bias), "f32")
    else:
        add_tensor("dec.in_proj.weight", to_np(decoder.in_proj.weight), "f16")
        add_tensor("dec.in_proj.bias", to_np(decoder.in_proj.bias), "f32")
        add_tensor("dec.ln1.weight", to_np(decoder.ln1.weight), "f32")
        add_tensor("dec.ln1.bias", to_np(decoder.ln1.bias), "f32")
        add_tensor("dec.res_fc1.weight", to_np(decoder.res_fc1.weight), "f16")
        add_tensor("dec.res_fc1.bias", to_np(decoder.res_fc1.bias), "f32")
        add_tensor("dec.res_fc2.weight", to_np(decoder.res_fc2.weight), "f16")
        add_tensor("dec.res_fc2.bias", to_np(decoder.res_fc2.bias), "f32")
        add_tensor("dec.ln2.weight", to_np(decoder.ln2.weight), "f32")
        add_tensor("dec.ln2.bias", to_np(decoder.ln2.bias), "f32")

    if decoder.total_cat_classes > 0:
        q_w, sc_w = _quantize_i8_rowwise(to_np(decoder.cat_w))
        add_tensor("dec.cat_w_i8", q_w, "i8")
        add_tensor("dec.cat_w_scales", sc_w, "f32")
        add_tensor("dec.cat_b", to_np(decoder.cat_b), "f32")

    for t, head in enumerate(decoder.cont_heads):
        add_tensor(f"dec.cont.{t}.w_skip.weight", to_np(head.w_skip.weight), "f16")
        add_tensor(f"dec.cont.{t}.w_skip.bias", to_np(head.w_skip.bias), "f32")
        add_tensor(f"dec.cont.{t}.fc1.weight", to_np(head.fc1.weight), "f16")
        add_tensor(f"dec.cont.{t}.fc1.bias", to_np(head.fc1.bias), "f32")
        add_tensor(f"dec.cont.{t}.fc2.weight", to_np(head.fc2.weight), "f16")
        add_tensor(f"dec.cont.{t}.fc2.bias", to_np(head.fc2.bias), "f32")

    # 3. Diffusion Encoder weights (f16 for matrices, f32 for small biases/LayerNorm/Fourier B_s)
    add_tensor("enc.b_s", to_np(encoder.b_s), "f32")
    add_tensor("enc.time_fc.weight", to_np(encoder.time_fc.weight), "f16")
    add_tensor("enc.time_fc.bias", to_np(encoder.time_fc.bias), "f32")
    add_tensor("enc.null_token", to_np(encoder.null_token), "f32")
    add_tensor("enc.attr_emb", to_np(encoder.attr_emb), "f16")
    if encoder.cat_val_emb.shape[0] > 0:
        add_tensor("enc.cat_val_emb", to_np(encoder.cat_val_emb), "f16")
    add_tensor("enc.cont_val_fc.weight", to_np(encoder.cont_val_fc.weight), "f16")
    add_tensor("enc.cont_val_fc.bias", to_np(encoder.cont_val_fc.bias), "f32")
    add_tensor("enc.z_in.weight", to_np(encoder.z_in.weight), "f16")
    add_tensor("enc.z_in.bias", to_np(encoder.z_in.bias), "f32")
    add_tensor("enc.pool_in.weight", to_np(encoder.pool_in.weight), "f16")
    add_tensor("enc.pool_in.bias", to_np(encoder.pool_in.bias), "f32")

    for i, blk in enumerate(encoder.blocks):
        for sub in ("q_proj", "k_proj", "v_proj", "o_proj", "cond_proj", "film_proj", "fc"):
            layer = getattr(blk, sub)
            add_tensor(f"enc.blk.{i}.{sub}.weight", to_np(layer.weight), "f16")
            add_tensor(f"enc.blk.{i}.{sub}.bias", to_np(layer.bias), "f32")
        add_tensor(f"enc.blk.{i}.ln.weight", to_np(blk.ln.weight), "f32")
        add_tensor(f"enc.blk.{i}.ln.bias", to_np(blk.ln.bias), "f32")

    add_tensor("enc.out_ln.weight", to_np(encoder.out_ln.weight), "f32")
    add_tensor("enc.out_ln.bias", to_np(encoder.out_ln.bias), "f32")
    add_tensor("enc.out_proj.weight", to_np(encoder.out_proj.weight), "f16")
    add_tensor("enc.out_proj.bias", to_np(encoder.out_proj.bias), "f32")

    header = {
        "schema": schema.to_dict(),
        "config": cfg.to_dict(),
        "metrics": metrics,
        "tensors": tensor_descs,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    with open(path, "wb") as f:
        f.write(CPKDAE_MAGIC)
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)

    return 16 + len(header_bytes) + offset


def export_cpklat(path: str | Path, latents_f16: np.ndarray) -> int:
    """Export scratch posterior draws [N, B_z, D_Z] in float16 for Tier 5B cell aggregation."""
    assert latents_f16.ndim == 3 and latents_f16.dtype == np.float16
    n, bz, dz = latents_f16.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(CPKLAT_MAGIC)
        f.write(struct.pack("<QQQ", n, bz, dz))
        f.write(np.ascontiguousarray(latents_f16).tobytes())
    return 32 + latents_f16.nbytes
