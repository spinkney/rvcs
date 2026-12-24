# Path B (Hierarchical Bayesian Sequential Conditional Synthesizer) vs Tier 6 Comparison (`1,343,045 × 145` ACS PUMS)

## Build & Model Architecture Accounting

- Raw bit-packed dataset: **245.92 MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` = **145 native attributes**).
- **Path B (`BayesSeqModel`)**: pure-Rust NEON+Rayon build in **57.9s** | parameter footprint **14.98 MB** (`16.4×` vs raw, vs `6.06 MB` for Tier 6C-High, `6.06 MB` for Tier 6C-CVFlow-High, and `2.29 MB` for Tier 6B-CV).
  - Nodes: `145 total` (`5` exact Dirichlet-Multinomial lookups for geography & deterministic survey formulas, `136` hierarchical BYM2 + isometric `zero_sum_nd` multinomial models, `4` non-parametric Bayesian continuous models).
  - Spatial & interaction structure: `140` nodes with Stan BYM2/ICAR state random effects (mean Empirical Bayes spatial mixing `rho = 0.49`, exact AK/HI islands), `79` nodes with hierarchical `(STATE, PUMA)` shrinkage, `436` 3-D isometric `zero_sum_nd` interaction tensors, `1008` exact valid `(STATE, PUMA)` pairs.
  - Sampling throughput: Path B = `73 ms` (`20k` uncond, `3.7 µs/person`) / `17 ms` (`1k` cond CA); **Tier 6C-High** = `75 ms` (`3.8 µs/person`) / `8 ms`; **Tier 6C-CVFlow-High** = `69 ms` (`3.5 µs/person`) / `7 ms`; Path B `200k` bank = `0.81s` (`36.62 MB`).
  - Tier 6 build times on same hardware: `Tier 6C-High (6.06 MB)` = `29.4s`, `Tier 6C-CVFlow-High (6.06 MB)` = `32.0s` (+ GPU flow train).

## 1. Path C Synthetic-Data Bias & Adversarial Discriminator Audit (`20,000` Uncond + `1,000` Cond CA)

| Model | Lin pMSE | Lin AUC | NL GBDT pMSE | NL AUC | Invalid (ST,PUMA)% | 1-Way MAE | Pair Cov RMSE | Self-Cons (z) | 10-Sm-St An/Sam (pp) | Top-20 (ST,PUMA) Rel% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | 0.01136 | 0.5000 | 0.00048 | 0.4940 | 0.00% | 0.00105 | 0.00077 | 0.69σ | 0.00 / 5.56 | 20.4% |
| Tier 6B-CV 1-Step (+1KB struct, 2.27MB) | 0.01881 | 0.5807 | 0.00756 | 0.7219 | 0.00% | 0.00137 | 0.00089 | 1.62σ | 0.56 / 4.64 | 14.6% |
| Tier 6C-High (Direct K=128 +BYM2, 6.06MB) | 0.01415 | 0.5477 | 0.00043 | 0.5199 | 0.00% | 0.00114 | 0.00086 | 0.77σ | 0.28 / 3.93 | 12.9% |
| Tier 6C-CVFlow-High (CV-Flow K=128, 6.06MB) | 0.01594 | 0.5499 | 0.00065 | 0.5231 | 0.00% | 0.00118 | 0.00078 | 0.50σ | 0.28 / 4.00 | 15.4% |
| Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam) | 0.01454 | 0.5410 | 0.00124 | 0.5618 | 0.00% | 0.00163 | 0.00089 | 0.79σ | 0.57 / 4.07 | 16.4% |

### Continuous Tails, Cap Rates, Upper-Tail Dependence & Wasserstein W1

| Model | Uncond Cap Err (P/H/E/V pp) | Cond CA Cap Err (H/E/V pp) | Cond CA Mean Err (H / E / V) | Tail-Dep Err (H|V1M, E|V1M, Vcap|CA&Hcap pp) | W1 (PINCP / HINCP / ELEP / VALP) |
|---|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | +0.28/+0.24/+0.02/-0.03 | -0.2/-0.9/-0.5 | +635/-0.1/-4309 | -0.8/-1.3/-1.1 | $1432/$2183/$2.3/$4602 |
| Tier 6B-CV 1-Step (+1KB struct, 2.27MB) | +0.20/-0.30/-0.10/-0.20 | +0.7/+1.9/-1.2 | +11447/+21.7/-5043 | -10.3/-5.9/-13.1 | $2788/$2083/$5.5/$5860 |
| Tier 6C-High (Direct K=128 +BYM2, 6.06MB) | -0.12/-0.16/-0.01/+0.05 | -2.1/-1.2/+1.1 | +3351/+8.7/+16123 | +2.3/-1.0/-14.0 | $735/$1695/$1.1/$3705 |
| Tier 6C-CVFlow-High (CV-Flow K=128, 6.06MB) | -0.01/+0.00/+0.03/+0.12 | +0.6/+1.5/-0.5 | +4503/+15.4/+20544 | +3.9/+1.5/-18.6 | $638/$1845/$1.8/$5810 |
| Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam) | -0.26/-0.39/-0.16/-0.09 | -4.0/-0.3/-4.9 | -20923/-6.2/-66437 | -5.3/-4.2/-9.6 | $685/$986/$2.0/$3833 |

### Full-Population Continuous Wasserstein W1 (vs Exact `1,343,045`-Row ACS PUMS)

Note: the fixed `20,000`-row audit evaluation split (`real_eval`) itself has finite-sample Wasserstein distance `PINCP=$695 / HINCP=$1185 / ELEP=$1.7 / VALP=$2049` from the full `1,343,045`-row population (including a `-$1,142` `HINCP` subsample mean shift). Measuring each `20,000`-row synthetic draw directly against the full population removes `real_eval` subsample noise:

| Model (`20,000` Uncond Draw) | Pop W1 PINCP | Pop W1 HINCP | Pop W1 ELEP | Pop W1 VALP |
|---|---:|---:|---:|---:|
| Audit `real_eval` Split (20k Real Subsample) | $695 | $1185 | $1.7 | $2049 |
| Real Held-Out Reference (20k Disjoint Real) | $324 | $651 | $0.9 | $2575 |
| Tier 6B-CV 1-Step (2.29MB) | $2212 | $1265 | $5.5 | $6282 |
| Tier 6C-High (Direct K=128 +BYM2, 6.06MB) | $478 | $722 | $1.0 | $1905 |
| Tier 6C-CVFlow-High (CV-Flow K=128, 6.06MB) | $553 | $746 | $0.6 | $3966 |
| **Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam)** | $1110 | $1904 | $1.3 | $3472 |

### Top Remaining Adversarial Discriminator Signals (Real vs Tier 6C-High vs Tier 6C-CVFlow-High vs Path B)

- **Real Held-Out Reference (MC floor)**:
  - Top linear: `TAXAMT_bin_1950_to_2650` (+0.07), `WAOB_4` (+0.05), `WIF_1` (+0.05), `SMOCP_bin_1520_to_1880` (+0.05), `HHT2_10` (+0.04)
  - Top GBDT splits: `ACR_1 × CONT_PINCP` (22.5), `CONT_HINCP × ZERO_PINCP` (20.7), `CONT_PINCP × ZERO_PINCP` (19.0), `VEH_4 × ZERO_PINCP` (15.6), `RAC3P_001 × CONT_VALP` (15.4)
- **Tier 6C-High (Direct K=128 +BYM2, 6.06MB)**:
  - Top linear: `RAC3P_029` (+0.07), `PUMA_00100` (+0.07), `PUMA_00400` (+0.07), `PUMA_01000` (+0.06), `PUMA_00200` (+0.06)
  - Top GBDT splits: `POVPIP_ge_501 × CONT_PINCP` (53.2), `BLD_02 × CONT_ELEP` (42.5), `HINCP_ge_100000 × ANC_2` (34.5), `NWLA_2 × NWAB_3` (31.8), `REGION_3 × CONT_HINCP` (25.3)
- **Tier 6C-CVFlow-High (CV-Flow K=128, 6.06MB)**:
  - Top linear: `PUMA_00101` (+0.07), `PUMA_00300` (+0.06), `PUMA_00700` (+0.06), `PUMA_00502` (+0.06), `PUMA_00600` (+0.06)
  - Top GBDT splits: `WAGP_0_to_1000 × DRIVESP_1` (36.6), `HFL_3 × GASFP_3` (32.7), `PUMA_00700 × NPF_2` (31.2), `NPF_2 × POVPIP_ge_501` (30.0), `HINS3_2 × ZERO_PINCP` (26.9)
- **Path B: BayesSeq (BYM2 + zero_sum_nd + NonParam)**:
  - Top linear: `MIGSP_006` (+0.11), `OCPIP_NA` (+0.07), `DECADE_2` (+0.07), `ZERO_HINCP` (+0.06), `RMSP_bin_lt_4` (+0.06)
  - Top GBDT splits: `PAOC_4 × CONT_PINCP` (158.8), `RAC3P_001 × CONT_VALP` (137.3), `R65_0 × ZERO_HINCP` (87.8), `HFL_3 × CONT_ELEP` (84.8), `SEX_2 × CONT_PINCP` (47.0)

## 2. Continuous Rounding-Heap & Household Dominance Fidelity

| Model | VALP Top-8 Round Heaps (%) | VALP Exact $500k (%) | VALP Exact $1.0M (%) | ELEP Exact $10 Grid (%) | `PINCP <= HINCP` (%) | `NP=1 => PINCP==HINCP` (%) |
|---|---:|---:|---:|---:|---:|---:|
| Real ACS PUMS (Ground Truth) | 27.51% | 3.84% | 1.65% | 99.84% | 99.95% | 100.00% |
| Tier 6B-CV 1-Step (+1KB struct) | 0.84% | 0.08% | 0.02% | 100.00% | 95.85% | 100.00% |
| Tier 6C-High (Direct K=128 +BYM2) | 28.74% | 4.14% | 1.79% | 99.81% | 100.00% | 100.00% |
| Tier 6C-CVFlow-High (CV-Flow K=128) | 28.72% | 4.08% | 1.56% | 99.86% | 100.00% | 100.00% |
| **Path B: BayesSeq (NonParam Atoms)** | 27.35% | 3.73% | 1.67% | 99.82% | 99.34% | 99.91% |

## 3. SQL Batch Query Accuracy & Latency (`Seed 202612` Suite, `145` Attributes)

| Model | Size (MB) | 2-way (HHs / Rel%) | 3-way (HHs / Rel%) | 4-way (HHs / Rel%) | `SUM(ELEP)` Rel% | `GROUP BY STATE` MAE (Latency) | 3-way Latency (µs/q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 6B-CV 1-Step (`+1KB struct`, 33k LOD) | 2.29 | 1477.1 (9.55%) | 385.5 (9.66%) | 194.8 (13.34%) | 8.40% | — | 240.9 |
| Tier 6C-High (`Direct K=128 +BYM2+ov`) | 6.06 | 533.7 (5.35%) | 231.8 (5.66%) | 99.5 (6.73%) | 5.05% | 94.3 HHs (2886 µs) | 581.5 |
| Tier 6C-CVFlow-High (`CV-Flow K=128 +BYM2+ov`) | 6.06 | 693.5 (6.88%) | 298.8 (5.43%) | 96.1 (7.51%) | 5.16% | 73.8 HHs (3546 µs) | 585.6 |
| **Path B: BayesSeq (Exact SIS, 2,048 particles)** | 14.98 | 2247.1 (9.94%) | 769.1 (15.73%) | 249.6 (16.00%) | 8.14% | 112.5 HHs (104118 µs) | 4112.7 |
| **Path B: BayesSeq (`200k` Synthetic Bank)** | 36.62 | 1875.7 (6.88%) | 585.2 (11.86%) | 230.9 (16.80%) | 6.04% | 137.1 HHs (23370 µs) | 432.1 |

## 4. Rare 5-Way & 6-Way Query Stress Test

| Rare Query | True | Tier 6B-CV (`2.29MB`) | Tier 6C-High (`6.06MB`) | Tier 6C-CVFlow-High (`6.06MB`) | **Path B SIS (`4,096` particles)** | **Path B 200k Bank** |
|---|---:|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 101.8 (18.5%) | 128.8 (3.0%) | 127.4 (1.9%) | 118.2 (5.5%) | 114.2 (8.7%) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 185.5 (34.4%) | 129.4 (6.2%) | 125.6 (9.0%) | 127.3 (7.8%) | 107.4 (22.1%) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 215.3 (18.8%) | 256.8 (3.1%) | 272.1 (2.7%) | 301.8 (13.9%) | 382.8 (44.4%) |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 52.3 (34.6%) | 77.2 (3.5%) | 74.4 (7.0%) | 87.4 (9.3%) | 100.7 (25.9%) |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 5.4 (22.8%) | 8.4 (19.6%) | 8.5 (21.6%) | 8.4 (20.5%) | 0.0 (100.0%) |

## 5. Out-of-Sample Bayesian Posterior Credible Interval Calibration (50/50 Split, `M = 20` Posterior Draws)

Fit BOTH Path B and Tier 6C-High strictly on even rows (`671523 HHs`), drew `20` independent posterior replicates `theta^(m) ~ p(theta | D_train)`, and evaluated against the exact same disjoint held-out odd rows (`671522 HHs`) across `45` targets (`10` smallest states × `4` probes + `5` rare 5/6-way slices):

| Model | Draw 20 Replicates | Eval 45×20 CIs | Mean Param SD (%) | 90% Param CI | 90% Predictive CI | 95% Predictive CI | Rare 5/6-way Covered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Path B (`BayesSeq`) | 640 ms | 3465 ms | 13.79% | 38/45 (84.4%) | 41/45 (91.1%) | 43/45 (95.6%) | 5/5 |
| **Tier 6C-High (`sample_posterior_table`)** | 732 ms | 919 ms | 8.01% | 32/45 (71.1%) | 41/45 (91.1%) | 44/45 (97.8%) | 5/5 |

| Held-Out Rare Slice (`N_test = 671522`) | Held-Out Truth | Path B Mean [95% CI] | Tier 6C-High Mean [95% CI] |
|---|---:|---:|---:|
| Rare: CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 64 | 56.7 [38.0, 75.5] (Yes) | 63.0 [44.2, 81.8] (Yes) |
| Rare: TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 62 | 70.2 [49.9, 90.5] (Yes) | 73.2 [54.7, 91.7] (Yes) |
| Rare: CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 142 | 170.0 [132.7, 207.3] (Yes) | 131.8 [108.1, 155.6] (Yes) |
| Rare: HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 47 | 42.1 [23.3, 61.0] (Yes) | 37.6 [23.8, 51.5] (Yes) |
| Rare: AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 1 | 4.7 [0.0, 9.7] (Yes) | 4.5 [0.1, 9.0] (Yes) |
