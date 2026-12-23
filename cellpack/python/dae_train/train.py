"""Premkumar & Lucioni (2026) Algorithm 1 EM Alternating Trainer on Apple Silicon MLX.

Trains the shared Diffusion Encoder + Native-Attribute Decoder on acs_pums_households.cpkbin,
logs Rate-Distortion / Neural Entropy diagnostics (Eq. 32), runs frozen-decoder encoder
refinement for tight unconditional/conditional proposals, and exports .cpkdae + .cpklat.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Dict, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from model import (
    DaeConfig,
    NativeAttributeDecoder,
    TabularDiffusionEncoder,
    export_cpkdae,
    export_cpklat,
)
from schema import NativeDataset, load_cpkbin_as_native


def sample_mixed_attribute_mask(
    bsz: int,
    num_attrs: int,
    rng: np.random.Generator,
    p_full: float = 0.50,
    p_null: float = 0.20,
) -> np.ndarray:
    """Sample 3-regime attribute observation masks:
    - p_full: all attributes observed (full-row posterior q*(z|x))
    - p_null: zero attributes observed (exact aggregate prior q_agg(z))
    - remainder: random query-sized subsets k in {1, 2, 3, 4, 5, 8, 16, 32} (conditional posterior q(z|x_C))
    """
    mask = np.zeros((bsz, num_attrs), dtype=np.bool_)
    u = rng.random(bsz)
    full_rows = u < p_full
    mask[full_rows, :] = True

    partial_idx = np.where(u >= (p_full + p_null))[0]
    if len(partial_idx) > 0 and num_attrs > 0:
        choices = [k for k in (1, 2, 3, 4, 5, 8, 16, 32) if k <= num_attrs]
        if not choices:
            choices = [num_attrs]
        # Heavier weight on query-relevant 1..4 predicate conjunctions
        probs = np.array([1.0 / (k ** 0.55) for k in choices], dtype=np.float64)
        probs /= probs.sum()
        ks = rng.choice(choices, size=len(partial_idx), p=probs)
        for row_i, k in zip(partial_idx, ks):
            cols = rng.choice(num_attrs, size=int(k), replace=False)
            mask[row_i, cols] = True
    return mask


def run_langevin_posterior(
    decoder: NativeAttributeDecoder,
    z_init: mx.array,
    cat_b: mx.array,
    cont_v: mx.array,
    cont_h: mx.array,
    gamma: float,
    n_steps: int,
    dt: float,
    cont_weight: float = 4.0,
    grad_clip: float = 1.0,
) -> mx.array:
    """Premkumar & Lucioni Eq. (21) overdamped Langevin chain with gradient clipping to (-grad_clip, grad_clip)."""
    sqrt_2dt = math.sqrt(2.0 * dt)
    inv_gamma = 1.0 / max(gamma, 1e-4)

    def sum_logp(z_in: mx.array) -> mx.array:
        lp, _, _ = decoder.log_prob(z_in, cat_b, cont_v, cont_h, cont_weight=cont_weight)
        return mx.sum(lp)

    grad_z_fn = mx.grad(sum_logp)
    z = z_init
    for _ in range(n_steps):
        g = grad_z_fn(z)
        g_clipped = mx.clip(g, -grad_clip, grad_clip)
        eps = mx.random.normal(z.shape)
        z = z + (-z + inv_gamma * g_clipped) * dt + sqrt_2dt * eps
    return mx.stop_gradient(z)


def estimate_neural_entropy(
    encoder: TabularDiffusionEncoder,
    z_star: mx.array,
    cat_b: mx.array,
    cont_v: mx.array,
    cont_h: mx.array,
    keep_mask: mx.array,
    n_mc: int = 4,
) -> float:
    """Monte Carlo estimate of conditional/unconditional Neural Entropy S_NN (Eq. 32)."""
    bsz = z_star.shape[0]
    acc = 0.0
    for _ in range(n_mc):
        s = mx.random.uniform(encoder.cfg.s_eps, 1.0, shape=(bsz,))
        ab = encoder.alpha_bar(s)[:, None]
        eps = mx.random.normal(z_star.shape)
        z_tilde = mx.sqrt(ab) * z_star + mx.sqrt(1.0 - ab) * eps
        e_pred = encoder(z_tilde, s, cat_b, cont_v, cont_h, keep_mask)
        beta_s = encoder.beta(s)
        # Integral_0^1 (beta(s)/2) ||e_theta||^2 ds
        val = mx.mean(0.5 * beta_s * mx.sum(e_pred * e_pred, axis=-1))
        mx.eval(val)
        acc += float(val.item())
    return acc / n_mc


def train_dae(
    dataset: NativeDataset,
    cfg: DaeConfig,
    train_steps: int = 12_000,
    refine_steps: int = 3_000,
    batch_size: int = 512,
    lr: float = 1e-3,
    cont_weight: float = 4.0,
    num_posterior_draws: int = 2,
    log_every: int = 500,
    ema_decay: float = 0.995,
) -> Tuple[NativeAttributeDecoder, TabularDiffusionEncoder, dict]:
    """Train Diffusion Encoder + Native-Attribute Decoder with Algorithm 1."""
    t0 = time.time()
    mx.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    schema = dataset.schema
    n = schema.num_rows
    num_attrs = len(schema.cat_attr_indices) + len(schema.cont_attr_indices)

    decoder = NativeAttributeDecoder(schema, cfg, dataset.cat_class_priors)
    encoder = TabularDiffusionEncoder(schema, cfg)
    use_ema = ema_decay > 0.0
    ema_encoder = TabularDiffusionEncoder(schema, cfg) if use_ema else None
    if ema_encoder is not None:
        ema_encoder.update(tree_map(lambda x: mx.array(x), encoder.parameters()))
        mx.eval(decoder.parameters(), encoder.parameters(), ema_encoder.parameters())
    else:
        mx.eval(decoder.parameters(), encoder.parameters())

    # Cosine LR schedules: separate warm-restarted schedule for frozen-decoder refinement so
    # q_theta(z | NULL) and q_theta(z | x_C) converge tightly to the final frozen decoder's q_agg(z)!
    dec_sched = optim.cosine_decay(lr, max(train_steps, 1), lr * 0.05)
    enc_sched = optim.cosine_decay(lr, max(train_steps, 1), lr * 0.10)
    ref_sched = optim.cosine_decay(lr * 0.5, max(refine_steps, 1), lr * 0.02)
    dec_opt = optim.AdamW(learning_rate=dec_sched, weight_decay=1e-4)
    enc_opt = optim.AdamW(learning_rate=enc_sched, weight_decay=1e-4)
    ref_opt = optim.AdamW(learning_rate=ref_sched, weight_decay=1e-4)

    # Compiled E-step denoising loss & update (Eq. 28 variance-dropped objective)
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
        # Preconditioned e_theta = raw / sqrt(1 - alpha_bar) => Eq. (28) variance-dropped loss simplifies to:
        # || raw(z_tilde, s; x_obs) - sqrt(1 - alpha_bar) * z_tilde + eps ||^2 (O(1) target across all s!)
        raw_pred = enc_model.forward_raw_with_tokens(z_tilde, s, tokens, mask)
        diff = raw_pred - mx.sqrt(one_minus_ab) * z_tilde + eps
        return mx.mean(mx.sum(diff * diff, axis=-1))

    def dec_loss_fn(
        dec_model: NativeAttributeDecoder,
        z_star: mx.array,
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
    ) -> mx.array:
        lp, _, _ = dec_model.log_prob(z_star, cat_b, cont_v, cont_h, cont_weight=cont_weight)
        return -mx.mean(lp)

    enc_vg = nn.value_and_grad(encoder, enc_loss_fn)
    dec_vg = nn.value_and_grad(decoder, dec_loss_fn)

    state = [decoder.state, encoder.state, dec_opt.state, enc_opt.state, mx.random.state]
    if ema_encoder is not None:
        state.append(ema_encoder.state)

    @partial(mx.compile, inputs=state, outputs=state)
    def em_step_compiled(
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        full_mask: mx.array,
        mixed_mask: mx.array,
        z0: mx.array,
        use_encoder_warmstart: mx.array,
        ema_d_arr: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        # 1. Warm-start latents from encoder PF-ODE (or prior noise in early warmup)
        z_ws = encoder.sample_pf_ode(cat_b, cont_v, cont_h, full_mask, z0)
        z_init = mx.where(use_encoder_warmstart, mx.stop_gradient(z_ws), z0)

        # 2. Langevin equilibration to q*(z|x) (Eq. 21, Algorithm 1 lines 5-8)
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

        # 3. E-step: update diffusion encoder on (z_star, mixed_mask)
        e_loss, e_grads = enc_vg(encoder, z_star, cat_b, cont_v, cont_h, mixed_mask)
        e_grads, _ = optim.clip_grad_norm(e_grads, max_norm=2.0)
        enc_opt.update(encoder, e_grads)
        if ema_encoder is not None:
            one_minus_d = 1.0 - ema_d_arr
            ema_encoder.update(
                tree_map(
                    lambda e, p: ema_d_arr * e + one_minus_d * p,
                    ema_encoder.parameters(),
                    encoder.parameters(),
                )
            )

        # 4. M-step: update native-attribute decoder on same z_star
        d_loss, d_grads = dec_vg(decoder, z_star, cat_b, cont_v, cont_h)
        d_grads, _ = optim.clip_grad_norm(d_grads, max_norm=5.0)
        dec_opt.update(decoder, d_grads)

        return e_loss, d_loss

    ref_state = [decoder.state, encoder.state, ref_opt.state, mx.random.state]
    if ema_encoder is not None:
        ref_state.append(ema_encoder.state)

    @partial(mx.compile, inputs=ref_state, outputs=ref_state)
    def refine_step_compiled(
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        full_mask: mx.array,
        mixed_mask: mx.array,
        z0: mx.array,
        ema_d_arr: mx.array,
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
        e_loss, e_grads = enc_vg(encoder, z_star, cat_b, cont_v, cont_h, mixed_mask)
        e_grads, _ = optim.clip_grad_norm(e_grads, max_norm=2.0)
        ref_opt.update(encoder, e_grads)
        if ema_encoder is not None:
            one_minus_d = 1.0 - ema_d_arr
            ema_encoder.update(
                tree_map(
                    lambda e, p: ema_d_arr * e + one_minus_d * p,
                    ema_encoder.parameters(),
                    encoder.parameters(),
                )
            )
        return e_loss

    full_mask_mx = mx.ones((batch_size, num_attrs), dtype=mx.bool_)
    warmup_steps = min(150, train_steps // 6)
    ema_e = 0.0
    ema_d = 0.0

    for step in range(1, train_steps + 1):
        idx = rng.integers(0, n, size=batch_size)
        cat_b = mx.array(dataset.cat_states[idx])
        cont_v = mx.array(dataset.cont_values[idx])
        cont_h = mx.array(dataset.cont_hurdle_class[idx])
        mixed_mask = mx.array(sample_mixed_attribute_mask(batch_size, num_attrs, rng, 0.50, 0.20))
        z0 = mx.random.normal((batch_size, cfg.latent_dim))
        use_ws = mx.array(step > warmup_steps)
        d_eff = min(ema_decay, (1.0 + step) / (10.0 + step)) if use_ema else 0.0
        ema_d_arr = mx.array(d_eff, dtype=mx.float32)

        e_loss, d_loss = em_step_compiled(
            cat_b, cont_v, cont_h, full_mask_mx, mixed_mask, z0, use_ws, ema_d_arr
        )
        mx.eval(e_loss, d_loss, *state)

        ev = float(e_loss.item())
        dv = float(d_loss.item())
        ema_e = ev if step == 1 else 0.95 * ema_e + 0.05 * ev
        ema_d = dv if step == 1 else 0.95 * ema_d + 0.05 * dv

        if step == 1 or step % log_every == 0 or step == train_steps:
            elapsed = time.time() - t0
            print(
                f"[EM {step:5d}/{train_steps}] dec_nll={ema_d:8.3f}  enc_dem={ema_e:7.3f}  ({elapsed:.1f}s)",
                flush=True,
            )

    # Frozen-decoder refinement stage for tight unconditional q_agg(z) and partial conditional q(z|x_C)
    ema_ref = ema_e
    for rstep in range(1, refine_steps + 1):
        idx = rng.integers(0, n, size=batch_size)
        cat_b = mx.array(dataset.cat_states[idx])
        cont_v = mx.array(dataset.cont_values[idx])
        cont_h = mx.array(dataset.cont_hurdle_class[idx])
        # Balanced refinement: 20% full-row, 40% NULL aggregate prior, 40% partial query subsets
        mixed_mask = mx.array(sample_mixed_attribute_mask(batch_size, num_attrs, rng, 0.20, 0.40))
        z0 = mx.random.normal((batch_size, cfg.latent_dim))
        total_step = train_steps + rstep
        d_eff = min(ema_decay, (1.0 + total_step) / (10.0 + total_step)) if use_ema else 0.0
        ema_d_arr = mx.array(d_eff, dtype=mx.float32)
        e_loss = refine_step_compiled(
            cat_b, cont_v, cont_h, full_mask_mx, mixed_mask, z0, ema_d_arr
        )
        if ema_encoder is not None:
            mx.eval(e_loss, encoder.state, ema_encoder.state, ref_opt.state)
        else:
            mx.eval(e_loss, encoder.state, ref_opt.state)
        ev = float(e_loss.item())
        ema_ref = 0.95 * ema_ref + 0.05 * ev
        if rstep % max(log_every, 1) == 0 or rstep == refine_steps:
            elapsed = time.time() - t0
            print(
                f"[REF {rstep:4d}/{refine_steps}] enc_dem={ema_ref:7.3f}  ({elapsed:.1f}s)",
                flush=True,
            )

    if ema_encoder is not None:
        ema_encoder.b_s = encoder.b_s
        export_encoder = ema_encoder
    else:
        export_encoder = encoder

    # Evaluate final diagnostics (reconstruction NLL + Neural Entropy S_NN full & null)
    eval_b = min(2048, n)
    eval_idx = rng.integers(0, n, size=eval_b)
    e_cat = mx.array(dataset.cat_states[eval_idx])
    e_cv = mx.array(dataset.cont_values[eval_idx])
    e_ch = mx.array(dataset.cont_hurdle_class[eval_idx])
    e_full = mx.ones((eval_b, num_attrs), dtype=mx.bool_)
    e_null = mx.zeros((eval_b, num_attrs), dtype=mx.bool_)
    z_eval = export_encoder.sample_pf_ode(
        e_cat, e_cv, e_ch, e_full, mx.random.normal((eval_b, cfg.latent_dim))
    )
    z_eval_eq = run_langevin_posterior(
        decoder,
        z_eval,
        e_cat,
        e_cv,
        e_ch,
        gamma=cfg.gamma,
        n_steps=cfg.langevin_steps,
        dt=cfg.langevin_dt,
        cont_weight=cont_weight,
    )
    lp_tot, lp_cat, lp_cont = decoder.log_prob(z_eval_eq, e_cat, e_cv, e_ch, cont_weight=cont_weight)
    lp_enc, _, _ = decoder.log_prob(z_eval, e_cat, e_cv, e_ch, cont_weight=cont_weight)
    mx.eval(lp_tot, lp_cat, lp_cont, lp_enc)

    s_nn_full = estimate_neural_entropy(export_encoder, z_eval_eq, e_cat, e_cv, e_ch, e_full)
    s_nn_null = estimate_neural_entropy(export_encoder, z_eval_eq, e_cat, e_cv, e_ch, e_null)

    metrics = {
        "final_nll_eq": float(-mx.mean(lp_tot).item()),
        "final_nll_enc": float(-mx.mean(lp_enc).item()),
        "final_cat_nll": float(-mx.mean(lp_cat).item()),
        "final_cont_nll": float(-mx.mean(lp_cont).item()),
        "final_dem_loss": float(ema_ref),
        "neural_entropy_full": float(s_nn_full),
        "neural_entropy_null": float(s_nn_null),
        "mi_upper_bound_nats": float(max(0.0, s_nn_full - s_nn_null)),
        "train_seconds": float(time.time() - t0),
        "num_train_rows": int(n),
        "train_steps": int(train_steps),
        "refine_steps": int(refine_steps),
        "num_posterior_draws": int(num_posterior_draws),
        "ema_decay": float(ema_decay),
        "trunk_kind": cfg.trunk_kind,
    }
    print(f"[DIAG] {json.dumps(metrics, indent=2)}", flush=True)
    return decoder, export_encoder, metrics


def encode_dataset_posteriors(
    dataset: NativeDataset,
    decoder: NativeAttributeDecoder,
    encoder: TabularDiffusionEncoder,
    cfg: DaeConfig,
    num_draws: int = 2,
    batch_size: int = 2048,
    langevin_refine_steps: int = 5,
    cont_weight: float = 4.0,
) -> np.ndarray:
    """Encode all N rows into B_z Langevin-equilibrated posterior samples [N, B_z, D_Z] in float16."""
    t0 = time.time()
    n = dataset.schema.num_rows
    num_attrs = len(dataset.schema.cat_attr_indices) + len(dataset.schema.cont_attr_indices)
    out = np.empty((n, num_draws, cfg.latent_dim), dtype=np.float16)

    enc_state = [decoder.state, encoder.state, mx.random.state]

    @partial(mx.compile, inputs=enc_state, outputs=enc_state)
    def encode_batch(
        cat_b: mx.array,
        cont_v: mx.array,
        cont_h: mx.array,
        full_mask: mx.array,
        z0: mx.array,
    ) -> mx.array:
        z_ws = encoder.sample_pf_ode(cat_b, cont_v, cont_h, full_mask, z0)
        if langevin_refine_steps > 0:
            return run_langevin_posterior(
                decoder,
                z_ws,
                cat_b,
                cont_v,
                cont_h,
                gamma=cfg.gamma,
                n_steps=langevin_refine_steps,
                dt=cfg.langevin_dt,
                cont_weight=cont_weight,
            )
        return z_ws

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bsz = end - start
        cat_b = mx.array(dataset.cat_states[start:end])
        cont_v = mx.array(dataset.cont_values[start:end])
        cont_h = mx.array(dataset.cont_hurdle_class[start:end])
        full_mask = mx.ones((bsz, num_attrs), dtype=mx.bool_)
        for d_idx in range(num_draws):
            z0 = mx.random.normal((bsz, cfg.latent_dim))
            z_post = encode_batch(cat_b, cont_v, cont_h, full_mask, z0)
            mx.eval(z_post)
            out[start:end, d_idx, :] = np.array(z_post, dtype=np.float16)
        if start == 0 or (start // batch_size) % 100 == 0 or end == n:
            print(
                f"[ENCODE] {end:7d}/{n} rows ({num_draws} draws) in {time.time() - t0:.1f}s",
                flush=True,
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Diffusion Encoder + Native Decoder in MLX")
    ap.add_argument(
        "--data",
        type=str,
        default="/Users/sean/code/rvcs/cellpack/data/acs_pums_households.cpkbin",
    )
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smoke", action="store_true", help="50k-row fast smoke run")
    ap.add_argument("--full", action="store_true", help="Full 1.34M-row production run")
    ap.add_argument("--gamma-sweep", action="store_true", help="Sweep gamma in {0.25, 0.5, 1.0, 2.0} on 50k rows")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--latent-dim", type=int, default=40)
    ap.add_argument("--trunk-kind", type=str, default="resmlp_2layer", choices=["resmlp_2layer", "fast_skip_1layer"])
    ap.add_argument("--dec-hidden", type=int, default=128)
    ap.add_argument("--enc-width", type=int, default=256)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--langevin-dt", type=float, default=0.02)
    ap.add_argument("--train-steps", type=int, default=None)
    ap.add_argument("--refine-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--encode-langevin", type=int, default=3)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.gamma_sweep:
        print(f"Loading 50,000 rows from {args.data} for gamma RD sweep...", flush=True)
        ds = load_cpkbin_as_native(args.data, max_rows=50_000)
        sweep_results = []
        for g in (0.05, 0.1, 0.25, 0.5):
            print(f"\n=== Gamma Sweep: gamma={g} ===", flush=True)
            cfg = DaeConfig(
                latent_dim=args.latent_dim,
                dec_hidden=args.dec_hidden,
                trunk_kind=args.trunk_kind,
                enc_width=args.enc_width,
                gamma=g,
                langevin_dt=args.langevin_dt,
                seed=args.seed,
            )
            _, _, m = train_dae(
                ds,
                cfg,
                train_steps=args.train_steps or 1000,
                refine_steps=args.refine_steps or 250,
                batch_size=args.batch_size,
                log_every=500,
                ema_decay=args.ema_decay,
            )
            m["gamma"] = g
            sweep_results.append(m)
        with open(out_dir / "gamma_sweep.json", "w") as f:
            json.dump(sweep_results, f, indent=2)
        print("\n=== Gamma Sweep Summary ===")
        print(f"{'gamma':>6} | {'nll_eq':>8} | {'nll_enc':>8} | {'cat_nll':>8} | {'cont_nll':>8} | {'S_NN(Z|X)':>9} | {'S_NN(Z)':>8} | {'MI_ub':>7}")
        for r in sweep_results:
            print(
                f"{r['gamma']:6.2f} | {r['final_nll_eq']:8.3f} | {r['final_nll_enc']:8.3f} | "
                f"{r['final_cat_nll']:8.3f} | {r['final_cont_nll']:8.3f} | "
                f"{r['neural_entropy_full']:9.2f} | {r['neural_entropy_null']:8.2f} | {r['mi_upper_bound_nats']:7.2f}"
            )
        return

    max_rows = 50_000 if args.smoke and not args.full else None
    train_steps = args.train_steps if args.train_steps is not None else (1500 if args.smoke else 15000)
    refine_steps = args.refine_steps if args.refine_steps is not None else (400 if args.smoke else 3500)

    print(f"Loading dataset from {args.data} (max_rows={max_rows})...", flush=True)
    ds = load_cpkbin_as_native(args.data, max_rows=max_rows)
    print(
        f"Compiled NativeSchema: {ds.schema.num_rows} rows, {len(ds.schema.cat_attr_indices)} cat/interval attrs "
        f"({ds.schema.total_cat_classes} total classes), {len(ds.schema.cont_attr_indices)} continuous targets, "
        f"schema_hash={ds.schema.schema_hash:#018x}",
        flush=True,
    )

    cfg = DaeConfig(
        latent_dim=args.latent_dim,
        dec_hidden=args.dec_hidden,
        trunk_kind=args.trunk_kind,
        enc_width=args.enc_width,
        gamma=args.gamma,
        langevin_dt=args.langevin_dt,
        seed=args.seed,
    )
    decoder, encoder, metrics = train_dae(
        ds,
        cfg,
        train_steps=train_steps,
        refine_steps=refine_steps,
        batch_size=args.batch_size,
        num_posterior_draws=args.draws,
        log_every=250 if args.smoke else 500,
        ema_decay=args.ema_decay,
    )

    model_path = out_dir / "model.cpkdae"
    nbytes = export_cpkdae(model_path, ds.schema, cfg, decoder, encoder, ds, metrics)
    print(f"Exported {model_path} ({nbytes / (1024 * 1024):.3f} MB)", flush=True)

    latents = encode_dataset_posteriors(
        ds,
        decoder,
        encoder,
        cfg,
        num_draws=args.draws,
        batch_size=4096,
        langevin_refine_steps=args.encode_langevin,
    )
    lat_path = out_dir / "posteriors.cpklat"
    lbytes = export_cpklat(lat_path, latents)
    print(f"Exported {lat_path} ({lbytes / (1024 * 1024):.2f} MB)", flush=True)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
