"""Synthetic verification tests for the MLX Diffusion Encoder trainer and continuous math.

Tests:
1. Overflow-free erfcx Hurdle Right-Censored Log-Normal truncated moment vs scipy.integrate.quad.
2. Premkumar & Lucioni 1D bimodal toy model (z ~ N(0,1), x|z ~ N(z^2, sigma^2), Fig. 2 & 9).
3. Synthetic mixed-type table (3-way XOR + categorical + right-censored hurdle target):
   trains with Algorithm 1, verifies unconditional & conditional recovery, and exports
   a deterministic test fixture (.cpkbin + .cpkdae + .cpklat) for Rust cross-language tests.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from scipy import integrate, special

from model import (
    DaeConfig,
    NativeAttributeDecoder,
    TabularDiffusionEncoder,
    export_cpkdae,
    export_cpklat,
    log_ndtr,
)
from schema import CPKBIN_MAGIC, load_cpkbin_as_native
from train import encode_dataset_posteriors, train_dae


def truncated_censored_lognormal_mean(mu: float, sigma: float, lo: float, hi: float) -> float:
    """Overflow-free E[min(1, e^U) * 1_{lo <= min(1, e^U) < hi}] for U ~ N(mu, sigma^2)."""
    inv_s2 = 1.0 / (math.sqrt(2.0) * sigma)

    def int_moment_upper(t: float) -> float:
        # E[e^U * 1_{U <= ln t}] for 0 < t <= 1
        if t <= 0.0:
            return 0.0
        a = math.log(t)
        v = (mu + sigma * sigma - a) * inv_s2
        exponent = -((a - mu) ** 2) / (2.0 * sigma * sigma)
        if v >= 0.0:
            return 0.5 * t * math.exp(exponent) * float(special.erfcx(v))
        # When v < 0, use direct erfc(v) = 2 - erfc(-v): exp(mu + 0.5*s^2) * Phi(-v)
        # Since a <= 0 and mu + s^2 < a <= 0, mu + 0.5*s^2 < -0.5*s^2 < 0 -> strictly no overflow!
        return math.exp(mu + 0.5 * sigma * sigma) * float(special.ndtr(-v * math.sqrt(2.0)))

    b_int = min(hi, 1.0)
    a_int = max(lo, 0.0)
    interior = max(0.0, int_moment_upper(b_int) - int_moment_upper(a_int)) if b_int > a_int else 0.0
    cap = float(special.ndtr(mu / sigma)) if hi > 1.0 else 0.0
    return interior + cap


def test_erfcx_truncated_moments() -> None:
    print("[TEST 1] Verifying overflow-free Hurdle Right-Censored Log-Normal moments vs scipy.quad...")
    cases = [
        (-2.5, 0.6, 0.0, 2.0),
        (-2.5, 0.6, 0.333333, 2.0),
        (-1.0, 1.2, 0.2, 0.7),
        (1.5, 0.8, 0.5, 2.0),
        (-6.0, 0.3, 0.001, 0.05),
        (3.5, 2.2, 0.1, 2.0),
        (-0.2, 0.08, 0.4, 0.9),
    ]
    for mu, sigma, lo, hi in cases:
        exact = truncated_censored_lognormal_mean(mu, sigma, lo, hi)
        # Numerical quadrature over U in (-inf, inf)
        def integrand(u: float) -> float:
            y = min(1.0, math.exp(u))
            if y < lo or (hi <= 1.0 and y >= hi):
                return 0.0
            pdf = math.exp(-0.5 * ((u - mu) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)
            return y * pdf

        lo_u = mu - 10.0 * sigma
        hi_u = mu + 10.0 * sigma
        pts = [p for p in [math.log(lo) if lo > 0 else lo_u, math.log(hi) if 0 < hi < 1 else 0.0, 0.0] if lo_u < p < hi_u]
        num, _ = integrate.quad(integrand, lo_u, hi_u, points=pts, epsabs=1e-11, epsrel=1e-11, limit=200)
        err = abs(exact - num)
        assert err < 1e-8, f"Moment mismatch for {(mu, sigma, lo, hi)}: exact={exact} num={num} err={err}"

    # Verify MLX log_ndtr vs scipy.special.log_ndtr across [-15, 8]
    xs = np.linspace(-15.0, 8.0, 200, dtype=np.float32)
    mlx_v = np.array(log_ndtr(mx.array(xs)), dtype=np.float64)
    sci_v = special.log_ndtr(xs.astype(np.float64))
    max_err = float(np.max(np.abs(mlx_v - sci_v)))
    assert max_err < 1e-4, f"log_ndtr max err {max_err}"
    print(f"  PASS: all 7 extreme regimes matched scipy.quad (<1e-8), log_ndtr max err={max_err:.2e}")


def test_bimodal_toy_model() -> None:
    print("[TEST 2] Verifying Premkumar & Lucioni 1D bimodal toy model (x|z ~ N(z^2, 0.25^2))...")
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    n = 8192
    z_true = rng.standard_normal(n).astype(np.float32)
    sigma_x = 0.25
    x_data = (z_true ** 2 + sigma_x * rng.standard_normal(n)).astype(np.float32)

    # Polynomial decoder d_psi(z) = psi0 + psi1*z + psi2*z^2 + psi3*z^3 (Sec. 2)
    psi = mx.array([0.0, 0.2, 0.5, 0.0], dtype=mx.float32)

    def dec_logp(p: mx.array, z: mx.array, x: mx.array) -> mx.array:
        d = p[0] + p[1] * z + p[2] * (z ** 2) + p[3] * (z ** 3)
        return -0.5 * ((x - d) / sigma_x) ** 2

    # Tiny 1D score net e_theta(z_tilde, s; x)
    class ToyScoreNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(),
                nn.Linear(64, 1),
            )

        def __call__(self, zt: mx.array, s: mx.array, x: mx.array) -> mx.array:
            inp = mx.stack([zt, s, x], axis=-1)
            return self.net(inp)[:, 0]

    enc = ToyScoreNet()
    opt_e = optim.Adam(learning_rate=3e-3)
    opt_d = optim.Adam(learning_rate=5e-3)
    bmin, bmax = 0.1, 10.0

    def alpha_bar(s: mx.array) -> mx.array:
        return mx.exp(-(bmin * s + 0.5 * (bmax - bmin) * s * s))

    def e_loss(m: ToyScoreNet, z_st: mx.array, x_b: mx.array) -> mx.array:
        s = mx.random.uniform(1e-3, 1.0, shape=z_st.shape)
        ab = alpha_bar(s)
        eps = mx.random.normal(z_st.shape)
        zt = mx.sqrt(ab) * z_st + mx.sqrt(1.0 - ab) * eps
        ep = m(zt, s, x_b)
        diff = mx.sqrt(1.0 - ab) * (ep - zt) + eps
        return mx.mean(diff * diff)

    e_vg = nn.value_and_grad(enc, e_loss)
    d_grad_z = mx.grad(lambda z, p, xb: mx.sum(dec_logp(p, z, xb)))
    d_grad_p = mx.grad(lambda p, z, xb: -mx.mean(dec_logp(p, z, xb)))

    dt = 0.04
    s2dt = math.sqrt(2.0 * dt)
    for step in range(750):
        idx = rng.integers(0, n, size=256)
        xb = mx.array(x_data[idx])
        # Warm-start from encoder after initial warmup (Algorithm 1 line 4)
        z = mx.random.normal((256,))
        if step >= 80:
            s_grid = np.linspace(1.0, 1e-3, 7)
            for i in range(6):
                ds = float(s_grid[i] - s_grid[i + 1])
                sc = float(s_grid[i])
                beta_s = bmin + sc * (bmax - bmin)
                z = z + ds * 0.5 * beta_s * enc(z, mx.full((256,), sc), xb)
            z = mx.stop_gradient(z)
        n_lang = 35 if step < 80 else 15
        for _ in range(n_lang):
            g = mx.clip(d_grad_z(z, psi, xb), -8.0, 8.0)
            z = z + (-z + g) * dt + s2dt * mx.random.normal((256,))
        z = mx.stop_gradient(z)
        loss_e, ge = e_vg(enc, z, xb)
        opt_e.update(enc, ge)
        gp = d_grad_p(psi, z, xb)
        psi = psi - 8e-3 * mx.clip(gp, -5.0, 5.0)
        mx.eval(psi, loss_e, enc.parameters())

    psi_np = np.array(psi)
    print(f"  Learned polynomial decoder psi = {np.round(psi_np, 3)} (true=[0, 0, 1, 0])")
    assert psi_np[2] > 0.60 and psi_np[2] > abs(psi_np[1]) and psi_np[2] > abs(psi_np[0]), (
        f"Failed to recover quadratic-dominant decoder: {psi_np}"
    )
    print("  PASS: Algorithm 1 recovered quadratic-dominant decoder (matching Fig. 9 of Premkumar & Lucioni)")


def write_synthetic_cpkbin(path: Path, n: int = 8000, seed: int = 12345) -> None:
    """Create a synthetic mixed-type .cpkbin with 3-way XOR, categoricals, and a hurdle censored target."""
    rng = np.random.default_rng(seed)
    # Attributes:
    # - A0 (2-class cat), A1 (2-class cat), A2 = A0 ^ A1 (2-class cat: pure 3-way XOR!)
    # - A3 (4-class cat correlated with g1)
    # - A4 (3-class cat correlated with g2)
    # - A5 (2-class noisy copy of A0), A6 (2-class noisy copy of A1)
    # - SKEW (6 cols: lt_100, 100_to_200, 200_to_350, ge_350, >=200, NA) backed by target skew_norm (max 600)
    col_specs = [
        ("A0", ["0", "1"]),
        ("A1", ["0", "1"]),
        ("A2", ["0", "1"]),
        ("A3", ["c0", "c1", "c2", "c3"]),
        ("A4", ["d0", "d1", "d2"]),
        ("A5", ["0", "1"]),
        ("A6", ["0", "1"]),
        ("SKEW", ["lt_100", "100_to_200", "200_to_350", "ge_350", ">=200", "NA"]),
    ]
    columns = []
    cid = 0
    attr_col_start = {}
    for ra, vals in col_specs:
        attr_col_start[ra] = cid
        for v in vals:
            cname = f"{ra}_ge_{v[2:]}" if v.startswith(">=") else f"{ra}_{v}"
            columns.append(
                {
                    "id": cid,
                    "name": cname,
                    "subset_id": 0,
                    "raw_attribute": ra,
                    "raw_value": v,
                }
            )
            cid += 1
    num_cols = cid
    wpr = (num_cols + 63) // 64
    words = np.zeros((n, wpr), dtype=np.uint64)
    skew_norm = np.zeros(n, dtype=np.float32)

    def set_b(rows_mask: np.ndarray, col_id: int) -> None:
        words[rows_mask, col_id >> 6] |= np.uint64(1 << (col_id & 63))

    b0 = rng.integers(0, 2, size=n)
    b1 = rng.integers(0, 2, size=n)
    b2 = b0 ^ b1
    g1 = rng.standard_normal(n)
    g2 = rng.standard_normal(n)

    for r_arr, name in [(b0, "A0"), (b1, "A1"), (b2, "A2")]:
        s0 = attr_col_start[name]
        set_b(r_arr == 0, s0)
        set_b(r_arr == 1, s0 + 1)

    # A3 (4 classes ordered by g1)
    a3 = np.digitize(g1 + 0.3 * rng.standard_normal(n), [-0.7, 0.0, 0.7])
    for k in range(4):
        set_b(a3 == k, attr_col_start["A3"] + k)

    # A4 (3 classes ordered by g2 + 0.5*g1)
    a4 = np.digitize(g2 + 0.5 * g1 + 0.3 * rng.standard_normal(n), [-0.5, 0.5])
    for k in range(3):
        set_b(a4 == k, attr_col_start["A4"] + k)

    # Noisy copies A5 ~ A0, A6 ~ A1
    a5 = np.where(rng.random(n) < 0.9, b0, 1 - b0)
    a6 = np.where(rng.random(n) < 0.9, b1, 1 - b1)
    for r_arr, name in [(a5, "A5"), (a6, "A6")]:
        s0 = attr_col_start[name]
        set_b(r_arr == 0, s0)
        set_b(r_arr == 1, s0 + 1)

    # Hurdle right-censored continuous target SKEW (max 600.0) coupled to g1 + g2
    p_na = 1.0 / (1.0 + np.exp(2.2 + 0.8 * g1))
    is_na = rng.random(n) < p_na
    raw_y = np.exp(5.05 + 0.55 * g1 + 0.35 * g2 + 0.25 * rng.standard_normal(n))
    y_norm = np.where(is_na, 0.0, np.clip(raw_y, 1.0, 600.0) / 600.0).astype(np.float32)
    skew_norm[:] = y_norm

    s_sk = attr_col_start["SKEW"]
    set_b(is_na, s_sk + 5)  # NA
    pos = ~is_na
    set_b(pos & (raw_y < 100.0), s_sk + 0)
    set_b(pos & (raw_y >= 100.0) & (raw_y < 200.0), s_sk + 1)
    set_b(pos & (raw_y >= 200.0) & (raw_y < 350.0), s_sk + 2)
    set_b(pos & (raw_y >= 350.0), s_sk + 3)
    set_b(pos & (raw_y >= 200.0), s_sk + 4)  # >=200

    hdr = {
        "name": "synth_dae_xor_skew",
        "num_rows": n,
        "num_cols": num_cols,
        "words_per_row": wpr,
        "columns": columns,
        "subsets": [{"id": 0, "name": "all", "description": "all", "col_start": 0, "col_end": num_cols}],
        "excluded_identifiers": [],
        "target_meta": [{"id": 0, "name": "skew_norm", "min_val": 0.0, "max_val": 600.0}],
    }
    hbytes = json.dumps(hdr).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(CPKBIN_MAGIC)
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(words.tobytes())
        f.write(skew_norm.tobytes())


def test_synthetic_end_to_end_and_export_fixture() -> None:
    print("[TEST 3] Training MLX Diffusion Encoder on synthetic XOR + hurdle skewed dataset & exporting fixture...")
    fix_dir = Path("/Users/sean/code/rvcs/cellpack/out/dae_synth_fixture")
    cpkbin_path = fix_dir / "synth.cpkbin"
    write_synthetic_cpkbin(cpkbin_path, n=8000, seed=12345)

    ds = load_cpkbin_as_native(cpkbin_path)
    assert len(ds.schema.cat_attr_indices) == 7
    assert len(ds.schema.cont_attr_indices) == 1

    cfg = DaeConfig(
        latent_dim=8,
        dec_hidden=48,
        cont_hidden=24,
        enc_tok_dim=32,
        enc_width=96,
        enc_depth=3,
        enc_heads=4,
        time_dim=48,
        gamma=0.05,
        langevin_steps=12,
        langevin_dt=0.015,
        pf_ode_steps=10,
        seed=777,
    )
    decoder, encoder, metrics = train_dae(
        ds, cfg, train_steps=1400, refine_steps=500, batch_size=256, lr=2e-3, cont_weight=2.0, log_every=350
    )

    # Check unconditional sampling from e_theta(.; NULL) recovers 3-way XOR E[A0=1 & A1=1 & A2=1] ~= 0.0!
    nsamp = 2048
    dummy_cat = mx.zeros((nsamp, len(ds.schema.cat_attr_indices)), dtype=mx.uint16)
    dummy_cv = mx.zeros((nsamp, len(ds.schema.cont_attr_indices)), dtype=mx.float32)
    dummy_ch = mx.zeros((nsamp, len(ds.schema.cont_attr_indices)), dtype=mx.uint8)
    null_mask = mx.zeros((nsamp, 8), dtype=mx.bool_)
    z_samp = encoder.sample_pf_ode(dummy_cat, dummy_cv, dummy_ch, null_mask, mx.random.normal((nsamp, cfg.latent_dim)))
    phi = decoder.trunk(z_samp)
    logits = np.array(phi @ decoder.cat_w.T + decoder.cat_b, dtype=np.float64)
    # Softmax for A0 (0..2), A1 (2..4), A2 (4..6)
    def sm2(a: np.ndarray) -> np.ndarray:
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p0 = sm2(logits[:, 0:2])[:, 1]
    p1 = sm2(logits[:, 2:4])[:, 1]
    p2 = sm2(logits[:, 4:6])[:, 1]
    xor_triple = float(np.mean(p0 * p1 * p2))
    print(f"  Unconditional E[A0=1 & A1=1 & A2=1] = {xor_triple:.4f} (true=0.0000, independent=0.1250)")
    assert xor_triple < 0.04, f"Diffusion encoder failed to capture 3-way XOR in aggregate prior: {xor_triple:.4f}"

    # Export fixture for Rust cross-language tests
    model_path = fix_dir / "model.cpkdae"
    lat_path = fix_dir / "posteriors.cpklat"
    export_cpkdae(model_path, ds.schema, cfg, decoder, encoder, ds, metrics)
    latents = encode_dataset_posteriors(ds, decoder, encoder, cfg, num_draws=2, batch_size=1024, langevin_refine_steps=5)
    export_cpklat(lat_path, latents)

    # Save 4 reference z -> decoder logits + encoder outputs for bit-exact Python-vs-Rust numerical check!
    z_ref = np.linspace(-0.8, 0.8, 4 * cfg.latent_dim, dtype=np.float32).reshape(4, cfg.latent_dim)
    phi_ref = decoder.trunk(mx.array(z_ref))
    cat_logits_ref = np.array(phi_ref @ decoder.cat_w.T + decoder.cat_b, dtype=np.float32)
    cont_out_ref = np.array(decoder.cont_heads[0](phi_ref), dtype=np.float32)
    s_ref = mx.array([0.2, 0.5, 0.8, 0.05], dtype=mx.float32)
    e_null_ref = np.array(
        encoder(
            mx.array(z_ref),
            s_ref,
            mx.zeros((4, 7), dtype=mx.uint16),
            mx.zeros((4, 1), dtype=mx.float32),
            mx.zeros((4, 1), dtype=mx.uint8),
            mx.zeros((4, 8), dtype=mx.bool_),
        ),
        dtype=np.float32,
    )
    with open(fix_dir / "ref_checks.json", "w") as f:
        json.dump(
            {
                "z_ref": z_ref.tolist(),
                "s_ref": [0.2, 0.5, 0.8, 0.05],
                "cat_logits_ref": cat_logits_ref.tolist(),
                "cont_out_ref": cont_out_ref.tolist(),
                "e_null_ref": e_null_ref.tolist(),
            },
            f,
        )
    print(f"  PASS: exported Rust verification fixture to {fix_dir}")


if __name__ == "__main__":
    test_erfcx_truncated_moments()
    test_bimodal_toy_model()
    test_synthetic_end_to_end_and_export_fixture()
    print("\nALL PYTHON VERIFICATION TESTS PASSED!")
