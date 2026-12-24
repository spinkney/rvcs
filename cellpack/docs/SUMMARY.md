# CellPack: Multi-Tier Compression, Aggregation, and Native Generative Modeling for Wide Tabular Data

This document summarizes all six tiers implemented in `cellpack` and benchmarked on the `1,343,045 × 1,351` U.S. Census ACS PUMS household dataset (`245.92 MB` raw bit-packed, compiled into `145` native attributes: `141` categorical/refined-interval groups totaling `1,315` classes plus `4` continuous Hurdle Right-Censored Log-Normal targets `PINCP`, `HINCP`, `ELEP`, `VALP`).

Full per-tier benchmark reports are archived in [docs/benchmarks/](benchmarks/):
- [dp_tier6c_bench.md](benchmarks/dp_tier6c_bench.md) — **Provably Differentially Private Tier 6C (`DP-Tier6C`)**: end-to-end replace-one $\mu$-GDP / $\rho$-zCDP from raw `BitTable` (`k_min >= 50` noisy floor, zero non-private checkpoints), `k_min × ε` frontier (`k_min in {50, 100, 250, 500}`, `ε in {1, 2, 4, 8}` at `δ = 10⁻⁶`), Path C audit, rounding heaps, 50/50 DP posterior UQ, and full audited privacy budget ledger
- [bayes_seq_bench.md](benchmarks/bayes_seq_bench.md) — **Path B** (Hierarchical Bayesian Sequential Conditional Synthesizer: Stan BYM2/ICAR + isometric `zero_sum_nd` 3-D interaction tensors + non-parametric Bayesian Bootstrap continuous draws + posterior UQ) vs. Tier 6B-CV, Tier 6C-High, and Tier 6C-CVFlow-High
- [tier6c_bench.md](benchmarks/tier6c_bench.md) — Tier 6C (Stan Sum-to-Zero Subspace + Stan ICAR/BYM2 spatial geography + coherent Path A sampler + `Tier 6C-CVFlow` built on the 1-step CV flow) vs. Tiers 1–6B
- [flow_superres_bench.md](benchmarks/flow_superres_bench.md) — CV-inspired flow-bank super-resolution: `4k -> 32k` tiled culling, two-pass deferred Mipmap LOD, foveated local zoom, and Coarse-to-Fine 1-Step Flow (`Tier 6B-CV`)
- [synth_bias_audit.md](benchmarks/synth_bias_audit.md) — Path C synthetic-bias and small-cell audit (held-out linear + depth-2 GBDT propensity discriminators, impossible `(STATE, PUMA)` rate, 10-smallest-state calibration, cap-rate fidelity, upper-tail dependence, and analytical-vs-sampler self-consistency)
- [tier6_bench.md](benchmarks/tier6_bench.md) — Tier 6A Direct Stan Tensor (`R=2048`, `k_min=500`) and Tier 6B Neural Flow Stan Tensor
- [tier5_unified_bench.md](benchmarks/tier5_unified_bench.md) — Tier 5A-Unified (zero-cell global diffusion) and Tier 5B-Unified (`k_min`-cell SIMD mixture)
- [arm1_inference_bench.md](benchmarks/arm1_inference_bench.md) & [arm2_cell_bench.md](benchmarks/arm2_cell_bench.md) — Parallel research arms behind Tier 5-Unified
- [dae_bench.md](benchmarks/dae_bench.md) — Tier 5 v1 baseline
- [diffusion_cell_bench.md](benchmarks/diffusion_cell_bench.md) — Tier 4 attribute-parallel masked-diffusion cells
- [gp_cell_bench.md](benchmarks/gp_cell_bench.md) — Tiers 1–3B (cell marginals, rank-4 covariance, Latent-GP, Inducing-GP)
- [theory_verification.md](benchmarks/theory_verification.md) — Theoretical bounds, partition duality, and martingale audit verification

---

## 1. Architecture Overview

| Tier | Core Mechanism | Native Schema & Continuous Heads | Key Files |
|---|---|---|---|
| **Tier 1** | Pure-aware quantized cell 1-way marginals (`k_min` OT-Avg partition) | No (flat binary indicators) | `src/cell.rs`, `src/partition.rs` |
| **Tier 2** | Tier 1 + pure-aware sparse `i8` rank-4 within-cell covariance | No | `src/cell.rs`, `src/bounds.rs` |
| **Tier 3A** | Mixture of rank-4 Probit Latent-Gaussian GPs over `k_min` cells | No | `src/gp_cell.rs` |
| **Tier 3B** | Inducing-point GP compressing along both rows and columns (`ov <= 0.05`) | No | `src/gp_cell.rs` |
| **Tier 4** | Attribute-parallel masked-diffusion encoder + 1-step nonlinear decoder per cell | No | `src/diffusion_cell.rs` |
| **Tier 5A-Unified** | Zero-cell global Diffusion Encoder (Premkumar & Lucioni 2026) with 16k QMC prior bank (`FastNullEncoderF32` NEON), 5.3 KB 1-way calibration, and ESS-gated FB-DMH | Yes (`NativeSchema`, Hurdle Right-Censored Log-Normal via `erfcx_f64`) | `src/dae_global.rs`, `src/dae_model.rs`, `python/dae_train/train.py` |
| **Tier 5B-Unified** | Shared `FastSkip1Layer` decoder (`0.22 MB`) + `k_min` cell latent Gaussians (`r=12`, orthogonal residual jitter, Laplace tilting) + relative-aware overrides | Yes | `src/dae_cell.rs`, `src/dae_model.rs`, `python/dae_train/train.py` |
| **Tier 6A / 6A-k500** | Zero-cell rank-`2,048` nonnegative Stan Sum-to-Zero Helmert CP Tensor (`w_r N >= 500` optional floor) with ARM64 NEON slice evaluation | Yes | `src/tensor_t6.rs`, `python/dae_train/train_tier6.py` |
| **Tier 6B** | Zero-cell 4-step Heun continuous Neural Flow generator trained with 1/2/3/4-way Stan Helmert interaction tensor matching | Yes | `src/tensor_t6.rs`, `python/dae_train/train_tier6.py` |
| **Tier 6B-CV (1-Step CTF Flow)** | Zero-cell `K = 516` pure-state coarse pyramid (`min 570 HHs`, `sqrt-u8` anchor + right-censored MLE base + valid `(STATE, PUMA)` mask) + 1-step conditional AdaLN residual flow (`1 NFE`), evaluated via `33k` native tiles, unbiased two-pass Mipmap LOD, foveated zoom, and `+1 KB` zero-cell structural/dominance rules | Yes | `src/flow_superres.rs`, `python/dae_train/train_tier6_cvflow.py` |
| **Tier 6C / 6C-CVFlow (+BYM2+NonParam+UQ)** | `k_min`-cell pure-aware `sqrt-u8` marginals + Hurdle-separated `disjoint_partition` & PAVA nested survival bands + non-parametric `k_min`-compliant within-bucket rounding heaps (`ContTargetAtomTable`, `VALP` `$500k`/`$1M` heaps & `$10` `ELEP` grid) + variance-tempered Stan Contrast Subspace `V_stan` (`i8`, from `6A-k500` or `6B-CV`) + per-cell `K × r_glob` factors `B_m` + **Stan ICAR/BYM2 spatial geography** (per-column BYM2 state log-odds + hybrid `480`-col direct & rank-8 SVD `(STATE, PUMA)` log-odds + zero-Jensen `col_geo_alpha`) + zero-drift `StructuralGraph` (Phase-1 2-D Sinkhorn couplings, `CellExactImpRule`, `cont_zero` triggers, Phase-2 `(cont, co_cat)` conditional tables) + `ContDominanceRule` (`PINCP <= HINCP`, `NP_1` Bayes conditioning, `!NP_1` empirical PMI) + 3-stage Kitagawa + antithetic + Golden-Ratio QMC batch sampling + fast parallel `sample_posterior_tables` Bayesian Bootstrap UQ | Yes (Non-parametric heaps + posterior UQ) | `src/tensor_t6_cell.rs`, `src/geo_icar.rs`, `src/synth_audit.rs`, `src/flow_superres.rs` |
| **DP-Tier 6C (`k_min >= 50`, pure DP)** | End-to-end bounded replace-one $\mu$-GDP / $\rho$-zCDP builder from raw `BitTable` with zero non-private checkpoints: `DpBudgetLedger` adaptive composition (`M1` global 1-way & continuous moments, `M2` Analyze-Gauss `C×C` GOE Gram for `V_dp`, `M3` 2-level hierarchical DP Lloyd K-Means in `PCA-24` with noisy leaf floor `>= k_min`, `M4a/M4b` coarse+leaf weighted atomic counts with per-coordinate adaptive EB shrinkage & M1 raking, `M5a/M5b` Wigner-denoised `32×32` GOE leaf covariances fused with Law-of-Total-Covariance `V_dp` prior + 2-component `HurdleLogNormalMix`, `M6` DP Stan BYM2/ICAR with Fisher-attenuated state/PUMA logits & Bonferroni-gated `51×89` PUMA grid, `M7` public-grid rounding heaps, `M8a/M8b` DP structural/dominance tables) + DP-inflated posterior UQ | Yes (Provably DP + public-grid heaps + DP UQ) | `src/dp.rs`, `src/tensor_t6_cell.rs`, `src/geo_icar.rs`, `src/tensor_t6.rs` |
| **Path B (`BayesSeq`)** | Hierarchical Bayesian sequential conditional factorization `P(GEO) * prod_a P(X_a \| X_{pa(a)})` in pure Rust + Rayon (`57.9s` build): exact Dirichlet-Multinomial `STATE`/`PUMA\|STATE` & deterministic Boolean lookups, `140` Stan BYM2/ICAR spatial state random effects with exact `51×51` Newton-Laplace posterior Cholesky, `79` Helmert-space `(STATE, PUMA)` shrinkage tables, `436` mode-by-mode isometric `zero_sum_nd` 3-D interaction tensors (`H_a ⊗ H_b ⊗ H_y`), non-parametric threshold-aligned quantile bins + bit-exact `f64` Dirichlet Bayesian Bootstrap atoms, and ancestor-pruned unbiased Sequential Importance Sampling (SIS) | Yes (Non-parametric empirical heaps + posterior UQ) | `src/bayes_seq.rs`, `src/geo_icar.rs` |

---

## 2. Full Comparison: Capabilities, Size, Accuracy, and Latency (`k_min = 500`)

All rows except Tier 4\* use the exact Seed `202612` query suite (`120` 2-way, `120` 3-way, `80` 4-way, `60` `SUM(ELEP)` queries) on all `1,343,045` households (`M = 2,016` cells for partitioned methods). Tier 4\* was run on the earlier household query seed in [diffusion_cell_bench.md](benchmarks/diffusion_cell_bench.md).

| Method | Cells / Floor | Size (MB) | Ratio | 2-way HH (Rel%) | 3-way HH (Rel%) | 4-way HH (Rel%) | `SUM(ELEP)` | `GROUP BY STATE` MAE | 3-way Lat | Native Sampling? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Tier 1** Cell Marginals | 2,016 (`k=500`) | 2.54 | 96.7× | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | — | 63.7 µs | No |
| **Tier 2** `r=4` Cov | 2,016 (`k=500`) | 12.94 | 19.0× | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | — | 65.9 µs | No |
| **Tier 3A** Latent-GP `r=4` | 2,016 (`k=500`) | 9.94 | 24.7× | 767.9 (6.49%) | 456.3 (8.42%) | **98.0** (7.10%) | 10.08% | — | 882 µs | No |
| **Tier 3B** Inducing-GP | 2,016 (`k=500`) | **1.37** | **179.9×** | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | — | 1,004 µs | No |
| **Tier 4\*** Masked-Diff `r=6, ov≤.05` | 2,016 (`k=500`) | 2.04 | 120.3× | 2850.8 (13.19%)\* | 1632.4 (18.07%)\* | 252.5 (20.11%)\* | 9.66%\* | — | 17,148 µs | No |
| **Tier 5A-Unified** Global dAE | **0 cells** | 6.13 | 40.1× | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 324.2 HHs (2.8 ms) | 5,299 µs | **Yes** (Uncond PF-ODE & Cond QMC/FB-DMH) |
| **Tier 5B-Unified** dAE Cells `r=12` | 2,016 (`k=500`) | 4.33 | 56.8× | 826.9 (**4.39%**) | 413.6 (6.94%) | 129.2 (10.10%) | **4.60%** | 324.2 HHs (11.3 ms) | 7,282 µs | **Yes** (Uncond & Cond cell+Laplace) |
| **Tier 6A** Direct Stan `R=2048` | **0 cells** | 2.70 | 91.2× | 1249.9 (7.62%) | 936.1 (16.37%) | 277.9 (17.75%) | 7.44% | 319.4 HHs (323 µs) | 79.4 µs | **Yes** (Uncond & Exact Bayes Cond) |
| **Tier 6A-k500** Direct Stan `w_r N≥500` | **0 cells** (min 500) | 2.70 | 91.2× | 1421.0 (6.59%) | 816.6 (16.80%) | 310.3 (20.84%) | 6.70% | 271.7 HHs (**313 µs**) | **66.4 µs** | **Yes** (Uncond & Exact Bayes Cond) |
| **Tier 6B** Legacy Neural Flow | **0 cells** | 2.22 | 111.0× | 1847.1 (11.01%) | 1239.4 (20.96%) | 188.8 (17.89%) | 10.17% | 368.0 HHs (406 µs) | 156 µs | **Yes** (Continuous 4-step Flow Uncond & Cond) |
| **Tier 6B-CV** 1-Step CTF Flow (`33k` LOD) | **0 cells** (min 570) | 2.29 | 107.5× | 1477.1 (9.55%) | 385.5 (9.66%) | 194.8 (13.34%) | 8.40% | 136.4 HHs (2.1 ms) | 216 µs | **Yes** (1-step CTF Flow + `+1 KB` struct rules) |
| **Tier 6C-Compact** `K=64 r=6+2 +BYM2` | 2,016 (`k=500`) | 4.55 | 54.1× | 586.3 (5.57%) | 262.0 (6.73%) | 110.0 (7.36%) | 5.45% | 115.6 HHs (2.4 ms) | 471 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **Tier 6C-Balanced** `K=96 r=8 +BYM2` | 2,016 (`k=500`) | 5.17 | 47.6× | 597.8 (5.58%) | 243.2 (5.98%) | 117.2 (7.49%) | 5.30% | 99.7 HHs (2.7 ms) | 601 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **Tier 6C-High** `K=128 r=8 +BYM2+ov` | 2,016 (`k=500`) | 6.06 | 40.6× | **533.7** (5.35%) | **231.8** (5.66%) | 99.5 (**6.73%**) | 5.05% | 94.3 HHs (2.9 ms) | 582 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **Tier 6C-Flow** `Legacy Flow K=80 r=8+2` | 2,016 (`k=500`) | 5.20 | 47.3× | 753.0 (7.32%) | 259.5 (5.70%) | 144.2 (8.48%) | 5.99% | 102.7 HHs (2.8 ms) | 514 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **Tier 6C-CVFlow-Bal** `CV-Flow K=96 +BYM2` | 2,016 (`k=500`) | 5.17 | 47.6× | 738.1 (7.27%) | 315.0 (6.20%) | 134.0 (9.95%) | 5.25% | 113.2 HHs (2.6 ms) | 547 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **Tier 6C-CVFlow-High** `CV-Flow K=128 +BYM2+ov` | 2,016 (`k=500`) | 6.06 | 40.6× | 693.5 (6.88%) | 298.8 (**5.43%**) | **96.1** (7.51%) | 5.16% | **73.8 HHs** (2.9–3.5 ms) | 586 µs | **Yes** (NonParam heaps + QMC batch + UQ) |
| **DP-Tier 6C** (`k=50`, `ε=1.0`, `δ=10⁻⁶`) | 561 (`k=50`, 967 PUMAs) | 1.88 | 130.8× | — (11.94%) | — (14.17%) | — (13.64%) | 7.42% | 210.5 HHs | 146 µs | **Yes** (Provably DP + public heaps + DP UQ) |
| **DP-Tier 6C** (`k=50`, `ε=4.0`, `δ=10⁻⁶`) | 981 (`k=50`, 967 PUMAs) | 3.47 | 70.9× | — (8.07%) | — (10.29%) | — (11.46%) | 5.78% | 172.7 HHs | 358 µs | **Yes** (Provably DP + public heaps + DP UQ) |
| **DP-Tier 6C** (`k=50`, `ε=8.0`, `δ=10⁻⁶`) | 1,022 (`k=50`, 967 PUMAs) | 3.65 | 67.4× | — (7.44%) | — (8.71%) | — (10.54%) | 6.14% | 191.8 HHs | 379 µs | **Yes** (Provably DP + public heaps + DP UQ) |
| **Path B (`BayesSeq` SIS, `2,048` particles)** | No cells (1,008 PUMAs) | 14.98 | 16.4× | 2247.1 (9.94%) | 769.1 (15.73%) | 249.6 (16.00%) | 8.14% | 112.5 HHs (104.1 ms) | 4,113 µs | **Yes** (Sequential + NonParam + Posterior UQ) |
| **Path B (`BayesSeq` `200k` Synth Bank)** | Materialized bank | 36.62 | 6.7× | 1875.7 (6.88%) | 585.2 (11.86%) | 230.9 (16.80%) | 6.04% | 137.1 HHs (23.4 ms) | 432 µs | **Yes** (Pre-sampled 200k draws) |

All Tier 5 and Tier 6 `GROUP BY STATE` queries satisfy exact sum conservation (`|total - sum(groups)| <= 1.4e-16`). On Tier 6C, the Stan BYM2/ICAR graph covers the 48 contiguous U.S. states plus DC (`109` Queen land-border edges, Riebler scaling `s_ICAR = 0.525021`, Empirical Bayes mean spatial mixing `rho = 0.72`) with Alaska and Hawaii as disconnected island singletons, plus `654` strictly `k_min`-compliant `(STATE, PUMA)` pairs (`N >= 500`) calibrated with 5-pass Sinkhorn/IPF prior-odds scaling.

---

## 3. Named Household Queries (`k_min = 500`)

| Query | True | Tier 3A GP | Tier 5B-Unified | Tier 6A-k500 | 6C-Compact (`4.55 MB`) | 6C-Balanced (`5.17 MB`) | 6C-High (`6.08 MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 146,278 | 1.79% | 0.43% | **0.07%** | 2.35% | 2.02% | 1.31% |
| `STATE_06 (CA) ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 14,829 | 2.03% | **0.78%** | 2.58% | 1.78% | 1.21% | 1.33% |
| `STATE_48 (TX) ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 17,649 | 2.14% | 0.58% | 2.91% | 0.97% | **0.46%** | 0.76% |
| `TEN_1 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 85,055 | 1.17% | 1.11% | 1.18% | 1.58% | 1.21% | **0.12%** |
| `HFL_3 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 61,628 | 3.05% | 0.93% | 3.97% | 1.91% | 1.02% | **0.71%** |
| `HINCP≥$100k ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 87,445 | 1.27% | 0.52% | 2.01% | 1.10% | 1.26% | **0.01%** |
| `SUM(ELEP $/mo)` (`VEH_2 ∧ ELEP≥$200 ∧ MAR_1`) | $44.19M | 14.34% | 2.83% | 6.98% | **0.88%** | 1.34% | 2.26% |
| `SUM(HINCP $/yr)` (`VEH_2 ∧ ELEP≥$200 ∧ MAR_1`) | $21.00B | 1.26% | 0.50% | **0.08%** | 1.48% | 2.01% | 1.20% |

---

## 4. Rare 5-Way / 6-Way Slice Stress Tests

| Rare Slice | True | Tier 3A (`9.94 MB`) | Tier 5B (`4.33 MB`) | Tier 6B-CV (`2.29 MB`) | **6C-High (`6.06 MB`)** | **6C-CVFlow-High (`6.06 MB`)** | Path B SIS (`14.98 MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 125 | 77.6 (37.9%) | 10.8 (91.4%) | 101.8 (18.5%) | 128.8 (3.0%) | **127.4 (1.9%)** | 118.2 (5.5%) |
| `TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1` | 138 | 219.7 (59.2%) | 173.6 (25.8%) | 185.5 (34.4%) | **129.4 (6.2%)** | 125.6 (9.0%) | 127.3 (7.8%) |
| `CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1` | 265 | 277.2 (4.6%) | **266.4 (0.5%)** | 215.3 (18.8%) | 256.8 (3.1%) | 272.1 (2.7%) | 301.8 (13.9%) |
| `HI ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1` | 80 | 67.5 (15.6%) | 64.2 (19.7%) | 52.3 (34.6%) | **77.2 (3.5%)** | 74.4 (7.0%) | 87.4 (9.3%) |
| `AK ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1` | 7 | 13.1 (86.8%) | 5.6 (20.4%) | 5.4 (22.8%) | **8.4 (19.6%)** | 8.5 (21.6%) | 8.4 (20.5%) |

---

## 5. Generative Sampling Fidelity

Only Tiers 5 and 6 implement `sample_unconditional` and `sample_conditional` returning `NativePerson` records. Every method below achieved **100.00% structural validity** on 20,000 unconditional samples and **500/500 validity plus 500/500 exact predicate satisfaction** on conditional CA samples.

### Unconditional (20,000 Samples)

| Method | Fresh Continuous Latent? | Mean 1-Way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` | W1 `HINCP` | W1 `ELEP` | W1 `VALP` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 5A-Unified** | Yes (PF-ODE) | 0.00333 | 0.00378 | $3,642 | $4,634 | $5.1/mo | $11,454 |
| **Tier 5B-Unified** (PCA-Part) | Yes | 0.00282 | **0.00337** | $4,067 | $2,193 | $6.0/mo | $10,281 |
| **Tier 5B-Unified** (dAE-Part) | Yes | 0.00291 | 0.00382 | **$727** | **$2,147** | $7.4/mo | **$9,232** |
| **Tier 6A** Direct (`R=2048`) | No (2,048 atoms) | **0.00158** | 0.00788 | $4,923 | $7,879 | $9.1/mo | $21,926 |
| **Tier 6A-k500** (`w_r N≥500`) | No (2,048 atoms) | 0.00183 | 0.00570 | $5,784 | $9,070 | $10.7/mo | $26,794 |
| **Tier 6B** Flow (fresh `z_0`) | Yes (4-step Flow) | 0.00357 | 0.00942 | $1,440 | $2,772 | **$4.5/mo** | $12,152 |
| **Tier 6B** Flow (4k bank) | Cached bank | 0.00165 | 0.00968 | $1,782 | $3,045 | $5.2/mo | $11,314 |
| **Tier 6C-Compact** (`4.55 MB`) | Yes (within-cell `ξ`) | 0.00135 | 0.00074 | $699 | **$892** | $1.3/mo | $5,132 |
| **Tier 6C-Balanced** (`5.17 MB`) | Yes (within-cell `ξ`) | 0.00132 | 0.00070 | $775 | $1,265 | **$1.2/mo** | $3,379 |
| **Tier 6C-High** (`6.06–6.08 MB`) | Yes (within-cell `ξ`) | 0.00114–0.00133 | **0.00069** | $478\* | $722\* | **$1.0/mo\*** | **$1,905\*** |
| **Tier 6C-Flow** (`5.20 MB`) | Yes (within-cell `ξ`) | 0.00145 | 0.00089 | **$318** | $897 | $1.2/mo | $6,837 |
| **Tier 6C-CVFlow-Bal** (`5.17 MB`) | Yes (within-cell `ξ`) | 0.00129 | 0.00077 | $831 | $1,149 | $1.4/mo | **$1,822** |
| **Tier 6C-CVFlow-High** (`6.06–6.08 MB`) | Yes (within-cell `ξ`) | **0.00118–0.00125** | 0.00072 | $553\* | $746\* | **$0.6/mo\*** | $3,966\* |
| **Path B (`BayesSeq`, `14.98 MB`)** | Yes (Sequential) | 0.00163 | 0.00089 | $1,110\* | $1,904\* | $1.3/mo\* | $3,472\* |

\*Full-population W1 measured against all `1,343,045` ACS PUMS households in [bayes_seq_bench.md](benchmarks/bayes_seq_bench.md); unmodified `AuditContext` `real_eval` (`20k`) W1 values are also tabulated there alongside `real_eval`'s own subsample distance (`$695 / $1,185 / $1.7 / $2,049`).

### Conditional CA Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples)

| Method | `HINCP` Mean / Med (Cap%) | `ELEP` Mean / Med (Cap%) | `VALP` Mean / Med (Cap%) |
|---|---:|---:|---:|
| **Ground Truth (14,829 HHs)** | `$173,967 / $151,000 (14.9%)` | `$335.3 / $300.0 (9.7%)` | `$739,318 / $720,000 (19.8%)` |
| **Tier 5A-Unified** | `$153,245 / $132,585 (9.2%)` | `$325.5 / $279.6 (5.6%)` | `$719,620 / $674,279 (14.8%)` |
| **Tier 5B-Unified** | `$170,786 / $155,832 (11.8%)` | `$343.7 / $304.3 (8.6%)` | `$746,029 / $733,151 (15.8%)` |
| **Tier 6A** Direct | `$176,684 / $158,742 (15.8%)` | `$353.4 / $317.1 (13.0%)` | `$693,600 / $644,524 (15.2%)` |
| **Tier 6B** Flow | `$168,957 / $148,173 (11.8%)` | `$345.5 / $308.1 (7.6%)` | `$618,443 / $537,827 (11.2%)` |
| **Tier 6C-Balanced** (`5.17 MB`) | **`$176,904 / $157,640 (16.4%)`** | **`$341.2 / $300.0 (8.0%)`** | **`$752,588 / $713,000 (19.0%)`** |
| **Tier 6C-High** (`6.08 MB`) | `$163,432 / $138,990 (13.8%)` | **`$342.7 / $300.0 (9.4%)`** | `$697,152 / $680,000 (16.8%)` |

---

## 6. Path C Synthetic-Bias & Small-Cell Audit

To catch method-induced biases that marginal metrics miss, `src/synth_audit.rs` and `examples/synth_bias_audit.rs` evaluate every generative tier against `20,000` real rows (`50/50` train/test split) using an L2 logistic propensity discriminator across all `1,363` binary/continuous/cap/zero features, a 60-tree depth-2 GBDT interaction discriminator, an impossible `(STATE, PUMA)` detector, 10-smallest-state conditional calibration (`60` cells), top-20 `(STATE, PUMA)` 2-way accuracy, exact cap-rate fidelity, empirical upper-tail dependence (`P(HINCP≥200k | VALP≥1M)`, `P(ELEP≥400 | VALP≥1M)`, `P(VALP=cap | CA & HINCP=cap)`), and analytical-vs-sampler self-consistency across 30 queries. The `Real Held-Out Reference` row runs the same audit on `20,000` disjoint real rows to establish the finite-sample Monte Carlo floor.

| Model | Lin pMSE | Lin AUC | NL GBDT pMSE | NL GBDT AUC | Invalid `(ST,PUMA)`% | Pair Cov RMSE | Self-Cons (`z`) | 10-Small-St MAE (An/Sam, pp) | Top-20 `(ST,PUMA)` Rel% | Uncond Cap Err pp (`P/H/E/V`) | Tail-Dep Err pp (`H\|V1M`, `E\|V1M`, `Vc\|CA&Hc`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Held-Out Reference** | 0.01136 | 0.5000 | 0.00048 | 0.4940 | 0.00% | 0.00077 | 0.69σ | 0.00 / 5.56 | 20.4% | +0.3/+0.2/+0.0/-0.0 | -0.8 / -1.3 / -1.1 |
| **Tier 5A-Unified** | 0.02474 | 0.6169 | 0.02868 | 0.7251 | 43.14% | 0.00394 | 2.27σ | 3.01 / 4.68 | 38.7% | -0.8/-1.1/-0.6/-1.2 | -7.5 / -4.3 / -17.6 |
| **Tier 5B-Unified** | 0.02499 | 0.6189 | 0.02902 | 0.7067 | 43.22% | 0.00350 | 1.76σ | 2.57 / 3.92 | 44.1% | -1.1/-0.8/-0.3/-1.1 | -1.9 / -2.1 / -15.7 |
| **Tier 6A-k500** | 0.02225 | 0.6040 | 0.04144 | 0.8291 | 52.36% | 0.00581 | 2.51σ | 3.77 / 5.97 | 39.5% | +1.3/+1.6/+0.8/+0.7 | -6.3 / -1.6 / -24.4 |
| **Tier 6B Flow (4k)** | 0.01633 | 0.5448 | 0.04092 | 0.7807 | 59.65% | 0.00965 | 1.06σ | 3.55 / 5.10 | 49.8% | +0.2/+0.3/+0.1/+0.1 | -14.6 / -8.0 / -30.0 |
| **Tier 6B-CV 1-Step (pure, 33k)** | 0.01605 | **0.5408** | 0.01734 | 0.8580 | **0.00%** | 0.00080 | 1.05σ | **0.56** / 3.92 | 19.9% | +0.2/-0.1/-0.0/-0.1 | -7.8 / -4.5 / -7.3 |
| **Tier 6B-CV 1-Step (+1KB struct, 0 cells)** | 0.01845 | 0.5844 | 0.01464 | 0.7511 | **0.00%** | 0.00092 | 1.12σ | 0.56 / 4.48 | 16.3% | +0.1/-0.3/-0.1/+0.0 | -7.7 / -5.3 / -8.9 |
| **Tier 6C-Balanced** (`5.17 MB`, batch QMC) | 0.01425 | 0.5566 | 0.00466 | 0.5534 | **0.00%** | 0.00082 | 1.07σ | **0.28 / 3.90** | 15.3% | -0.1/-0.2/-0.0/-0.1 | +1.2 / +1.8 / -16.7 |
| **Tier 6C-High** (`6.06 MB`, `bayes_seq_bench`) | **0.01415** | 0.5477 | **0.00043** | **0.5199** | **0.00%** | 0.00086 | 0.77σ | **0.28 / 3.93** | **12.9%** | -0.1/-0.2/-0.0/+0.1 | +2.3 / -1.0 / -14.0 |
| **Tier 6C-CVFlow-Bal** (`5.17 MB`, batch QMC) | 0.01545 | 0.5581 | 0.00061 | **0.5198** | **0.00%** | 0.00087 | 0.82σ | **0.28** / 4.76 | 18.8% | -0.1/-0.2/+0.0/-0.1 | +4.5 / +2.1 / -11.3 |
| **Tier 6C-CVFlow-High** (`6.06 MB`, `bayes_seq_bench`) | 0.01594 | 0.5499 | 0.00065 | 0.5231 | **0.00%** | **0.00078** | **0.50σ** | **0.28 / 4.00** | 15.4% | **-0.0/+0.0/+0.0/+0.1** | +3.9 / +1.5 / -18.6 |
| **DP-Tier 6C** (`k=50`, `ε=4.0`, `3.47 MB`) | 0.01665 | 0.5655 | 0.00560 | 0.6793 | **0.00%** | 0.00080 | 1.54σ | 2.49 / 5.88 | 23.5% | — | — |
| **DP-Tier 6C** (`k=50`, `ε=8.0`, `3.65 MB`) | 0.01688 | 0.5617 | 0.00283 | 0.6535 | **0.00%** | **0.00074** | 1.54σ | 1.28 / 5.37 | 21.7% | — | — |
| **Path B (`BayesSeq`, `14.98 MB`)** | 0.01454 | **0.5410** | 0.00124 | 0.5618 | **0.00%** | 0.00089 | 0.79σ | 0.57 / 4.07 | 16.4% | -0.3/-0.4/-0.2/-0.1 | -5.3 / -4.2 / -9.6 |

The Path A upgrades in `src/tensor_t6_cell.rs` and `src/geo_icar.rs` (`+0.01 MB` total) eliminated the five primary bias leaks exposed by the baseline audit:
1. **Hierarchical `STATE -> PUMA` sampling:** Conditioning `PUMA` on `drawn_state` via `StanBym2GeoLayer`'s Sinkhorn-IPF table reduced impossible `(STATE, PUMA)` combinations from `58.39%` to `0.00%` and cut top-20 `(STATE, PUMA)` sample relative error from `43.8%` to `15.7–21.5%` (matching the `20.4%` real MC floor).
2. **Coherent categorical and `RefinedInterval` decoding:** Replacing naive independent-bit products on cumulative threshold attributes (`GASP`, `OCPIP`, `WATP`, `AGEP`, etc.) with 8-step symmetric IPF and replacing naive categorical renormalization with precision-weighted binary-KL simplex projection (`logit(q_s) = logit(p_s) - (1 - rho_s) lambda`) plus inferred `"__OTHER__"` loadings cut linear AUC from `0.7001` to `0.5616` and 1-way error from `0.00256` to `0.00132`.
3. **Exact cell cap-mass (`4 B/cell`) + continuous atomic-bucket IPF + continuous dominance coupling:** Storing exact `sqrt-u8` cell cap probabilities, running 8-step atomic-bucket IPF matching all binary threshold/NA columns and cap-probit `p_cap(xi)`, snapping interior draws to auto-detected survey reporting quanta (`$10` for `ELEP`), and applying zero-drift Sinkhorn coupling on auto-detected continuous dominance (`PINCP <= HINCP` at `99.95%` and `NP_1 => PINCP == HINCP` at `100.00%`) reduced unconditional cap errors from `-1.1/-1.7/-1.0/-1.1 pp` to `-0.2/-0.5/-0.0/-0.2 pp`, cut conditional CA `VALP` mean error from `-$53.5k` to `-$12.6k` (`+$10.5k` on Balanced), and reduced `P(VALP=cap | CA & HINCP=cap)` tail-dependence error from `-26.5 pp` to `-3.2 pp` (`Balanced`) and `-9.5 pp` (`High`).
4. **Zero-drift `StructuralGraph` (`~2 KB`, `k_min`-compliant):** Auto-discovering 0-exception functional hierarchies (`STATE -> DIVISION -> REGION`) and exact complementary/partition skip-patterns (`WATFP_3 <=> !WATP_NA`, `GASFP_4 <=> !GASP_NA`, `TEN => VALP_NA`) reduced `Pair Cov RMSE` from `0.00774` to `0.00079` (real MC floor `0.00077`), dropped `NL GBDT pMSE` by `15.3×` (`0.04346 -> 0.00284`), and improved analytical batch 2/3/4-way accuracy via query-time pruning in `compile_plan`.
5. **Continuous Newton-Laplace Student-$t_6$ SIR + Student-$t_\nu$ copula ablation:** Replacing discrete 20-point quadrature resampling in `sample_cell_posterior_latent` with 16-proposal continuous Laplace-$t_6$ SIR eliminated conditional mode collapse and brought analytical-vs-sampler self-consistency to `0.69σ` (matching the real MC floor). Ablating a global Student-$t_\nu$ scale-mixture copula (`--ablate-t`, `df = 16, 10, 6`) showed that an isotropic global shock across all 145 attributes degrades both propensity AUC (`0.544 -> 0.683` linear, `0.630 -> 0.738` GBDT) and cross-domain skip-patterns, while the 2,016-cell Gaussian mixture with exact cap-probit already captures upper-tail dependence cleanly.

6. **CV-inspired flow super-resolution (`Tier 6B-CV 1-Step` & `Tier 6C-CVFlow`):** Scaling the legacy Tier 6B checkpoint from `4k` to `32k` barely moved accuracy (`11.01% -> 10.63%` 2-way, `20.96% -> 21.05%` 3-way), isolating generator blur as the main bottleneck. Replacing the flat 4-step Heun generator with a `K = 516` pure-state coarse pyramid + 1-step conditional AdaLN residual flow (`Tier 6B-CV`, `2.27 MB`, `0` cells) plus `+1 KB` zero-cell structural rules cut 3-way SQL error from `20.96%` to `9.66%` (`202 µs` via unbiased two-pass Mipmap LOD scanning `12.1%` of `33,024` atoms), dropped `GROUP BY STATE` MAE from `368.0` to `136.4 HHs`, and dropped `NL GBDT pMSE` from `0.04092` to `0.00676` (`0.6643` AUC, `0.00%` invalid `(STATE, PUMA)`). Building `Tier 6C` on top of `Tier 6B-CV`'s `V_stan` basis (`Tier 6C-CVFlow-High`, `5.65 MB`) set new bests in `NL GBDT pMSE` (`0.00126`, `0.5326` AUC vs `0.4940` real floor), 3-way Rel% (`6.18%`), 4-way HH MAE (`96.2`), `GROUP BY STATE` (`168.2 HHs`), `HI 5-way` (`16.5%`), and `TX PUMA_00100` (`12.3%`).

7. **Head-to-head Path B (`BayesSeq`) vs. upgraded Tier 6C (`src/tensor_t6_cell.rs`, `src/geo_icar.rs`, `docs/benchmarks/bayes_seq_bench.md`):** Upgrading Tier 6C with five `k_min = 500`-compliant components (`+0.41 MB`, from `5.65 MB` to `6.06 MB`) closed every remaining gap to Path B (`14.98 MB`, `57.9s` build, no `k_min` floor):
   - **Non-parametric continuous rounding heaps + Step 2b PAVA bands + PMI dominance:** `ContTargetAtomTable` preserves ACS PUMS rounding heaps (`VALP` top-8 heaps `28.74%` on `20k` / `28.02%` on `100k` vs `27.51%` real; `$500k` `3.91%` vs `3.84%`; `$1.0M` `1.59%` vs `1.65%`; `ELEP` `$10` grid `99.81%`), while `ContDominanceRule` enforces `100.00%` `PINCP <= HINCP` and `100.00%` `NP=1 => PINCP == HINCP` (vs `99.34% / 99.91%` for Path B) and folds `k_min`-safe `!NP_1` empirical PMI (`360 B`) into Sinkhorn coupling. Against the full `1,343,045`-row population, Tier 6C-High (`20k` draw) scores `W1 = $478 / $722 / $1.0 / $1,905` (`PINCP / HINCP / ELEP / VALP`), `1.3–2.6×` closer than Path B (`$1,110 / $1,904 / $1.3 / $3,472`).
   - **Hybrid direct+SVD BYM2 PUMA logits + zero-Jensen `col_geo_alpha`:** Adding `480`-column direct PUMA residual logits plus rank-8 SVD cut `10-Sm-St` analytic MAE from `1.76` to `0.28 pp` (Path B: `0.57 pp`), cut `GROUP BY STATE` MAE from `200.5` to `94.3 HHs` (`73.8 HHs` on `6C-CVFlow-High`, `2.9–3.5 ms` vs Path B `112.5 HHs` in `104.1 ms`), and outperformed Path B on all five rare 5/6-way slices (`3.0 / 6.2 / 3.1 / 3.5 / 19.6%` vs `5.5 / 7.8 / 13.9 / 9.3 / 20.5%`).
   - **Zero-drift `StructuralGraph` Phase-1/Phase-2 couplings + 3-stage QMC batch sampling:** Compact `k_min`-safe 2-D Sinkhorn couplings (including `HINS3 -> R65`, `NWAB -> NWLA`, `NP -> NPF`, `HHT -> HHT2`) and Phase-2 conditional tables (`POVPIP`, `OCPIP`, `GRPIP`, `WAGP`, `PERNP`, `SSP`, `TAXAMT`, `GRNTP`, `ELEFP`) reduced Tier 6C-High's held-out GBDT discriminator to `0.00043` pMSE / `0.5199` AUC (matching the `0.00048` real held-out MC floor, `2.9×` below Path B's `0.00124` / `0.5618`), lowered `Lin pMSE` to `0.01415` (Path B: `0.01454`), cut `1-Way MAE` to `0.00114` (Path B: `0.00163`), and brought `20k` unconditional sampling to `69–75 ms` (`3.5–3.8 µs/person`) and `1k` conditional CA sampling to `7–8 ms` (`2.1–2.4×` faster than Path B's `17 ms`), with `12.9%` Top-20 `(STATE, PUMA)` error (Path B: `16.4%`) and `3.93 pp` 10-small-state sample MAE (Path B: `4.07 pp`). Linear AUC (`0.5477` vs Path B `0.5410`) reflects the `354` sub-`500` `(STATE, PUMA)` cells folded into `PUMA_OTHER` by strict `k_min = 500` privacy.
   - **Fast Bayesian posterior UQ (`sample_posterior_tables`):** On the identical disjoint 50/50 split (`M = 20` posterior replicates across 45 small-state and rare targets), Tier 6C-High drew 20 posterior tables in `732 ms` and evaluated all `45 × 20` CIs in `919 ms` (`1,651 ms` total vs `4,105 ms` for Path B), with sharper parameter SD (`8.01%` vs `13.79%`) and calibrated predictive coverage (`41/45 = 91.1%` at 90%, `44/45 = 97.8%` at 95%, `5/5` rare slices covered vs Path B `41/45`, `43/45`, `5/5`).

8. **Provably Differentially Private Tier 6C (`DP-Tier6C`, `src/dp.rs`, `src/tensor_t6_cell.rs`, `src/geo_icar.rs`, `docs/benchmarks/dp_tier6c_bench.md`):** `StanResidualCellTable::build_dp` constructs a complete Tier 6C model directly from raw `BitTable` through a hard-enforced `DpBudgetLedger` with zero non-private checkpoints, certifying bounded (replace-one) exact $\mu$-GDP ($\varepsilon_{\text{GDP}}(\delta=10^{-6}) \le \varepsilon_{\text{target}}$) alongside conservative Canonne–Kamath–Steinke (2020) and Bun–Steinke (2016) $\rho$-zCDP bounds while enforcing a minimum noisy cell/PUMA/heap floor of `k_min >= 50`.
   - **Opposing levers (`k_min` vs. DP noise):** Sweeping `k_min in {50, 100, 250, 500}` at fixed `ε = 4.0` (`δ = 10⁻⁶`, `11.4–12.7s` build) isolates the trade-off between lowering the aggregation floor and hitting the DP noise floor. Dropping `k_min` from `500` to `50..100` unlocks `967` active `(STATE, PUMA)` pairs instead of `656` (`+47%` geographic support with `0.00%` invalid pairs via Bonferroni thresholding on the full public `51×89` grid), improves `GROUP BY STATE` MAE (`195.1 -> 167.7–172.7 HHs`), `Lin AUC` (`0.5983 -> 0.5563–0.5655`), and `CA PUMA_00700` error (`86.9%` suppression bias at `k=500` down to `6.4–24.0%` at `k=50..100`). Pushing leaf count beyond `~1,000` (`d=11` producing `1,493` leaves) degrades every SQL and rare-slice metric (`2-way 8.07 -> 8.65%`, `3-way 10.29 -> 11.59%`, `Rare avg 29.0 -> 38.4%`) and grows footprint (`3.47 -> 4.81 MB`). Keeping `d = 10` (`~980` 2-level DP K-Means cells) with `k_min = 50..100` sits at the Pareto knee.
   - **Privacy-utility scaling and comparison to non-DP baselines:** Across all 10 tested `(k_min, ε)` points (`ε in {1, 2, 4, 8}`), `DP-Tier6C` keeps `100.0%` `NativePerson` validity, `0.00%` impossible `(STATE, PUMA)` pairs, `100.00%` `PINCP <= HINCP`, `100.00%` `NP_1 => PINCP == HINCP`, `100.0%` `$10` `ELEP` grid adherence, `VALP` top-8 rounding heaps within `0.8 pp` of ACS truth (`27.0–28.3%` vs `27.5%`), and `NL GBDT pMSE` in `0.0025–0.0088`. At `k_min = 50, ε = 4.0` (`3.47 MB`, `12.5s` build, `358 µs/q`), `DP-Tier6C` outperforms non-DP Path B SIS (`14.98 MB`, `57.9s`, `4,113 µs/q`) on 2/3/4-way SQL and `SUM(ELEP)` (`8.07/10.29/11.46/5.78%` vs `9.94/15.73/16.00/8.14%`), `1-Way MAE` (`0.00136` vs `0.00163`), `PairCov RMSE` (`0.00080` vs `0.00089`), and full-population continuous `W1` (`$671/$643/$0.7/$3,095` vs `$1,110/$1,904/$1.3/$3,472`). At `ε = 8.0`, rare 5/6-way mean error reaches `12.0%` (`NL pMSE = 0.00283`, `PairCov = 0.00074`).
   - **DP posterior UQ:** Inflating `sample_posterior_tables` draws by exact M4b/M6b/M6a1 DP noise variances widens credible intervals monotonically as `ε` tightens (`mean_param_SD = 29.07%` at `ε = 4.0` vs `44.13%` at `ε = 1.0`, achieving `39/45 = 87%` at 90% and `41/45 = 91%` at 95% out-of-sample coverage at `ε = 1.0` in `74 ms` for 20 draws).

---

## 7. Reproducing the Analysis

See [scripts/recreate_analysis.sh](../scripts/recreate_analysis.sh) for the complete reproducible pipeline covering ACS PUMS ingestion, Python MLX training (`Tier 5-Unified`, `Tier 6A`, `Tier 6A-k500`, `Tier 6B`, `Tier 6B-CV 1-Step`), synthetic verification fixtures, `cargo test --release` (56/56 tests across 19 suites, including `dp_tier6c_tests`), the provably DP Tier 6C frontier benchmark (`dp_tier6c_bench`), the Path B vs. Tier 6C benchmark (`bayes_seq_bench`), the flow super-resolution benchmark (`flow_superres_bench`), the Path C synthetic-bias audit (`synth_bias_audit`), and all Rust benchmark binaries.
