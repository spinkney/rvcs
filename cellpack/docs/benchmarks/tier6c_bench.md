# Tier 6C Benchmark: Stan Sum-to-Zero Subspace + Stan ICAR/BYM2 Spatial Geography (`1,343,045 × 1,351` ACS PUMS)

- Raw bit-packed table: **245.92 MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` -> **145 native attributes**).
- Partition (`k_min = 500`): `M = 2016` cells (PCA-48 OT-Avg, identical to Tier 1/2/3/5B benchmarks).
- Stan BYM2 / ICAR Spatial Geography Layer: 48 contiguous states + DC (`109` Queen edges, Riebler `s_ICAR = 0.5250`, Empirical Bayes mean spatial mixing `rho = 0.72`) + disconnected island singletons (`AK`, `HI`) + `654` strictly `k_min`-compliant `(STATE, PUMA)` Sinkhorn-IPF pairs.
- Pure-Rust NEON+Rayon build times: `6C-Compact (4.55 MB)` = `18.6s`, `6C-Balanced (5.17 MB)` = `21.0s`, `6C-High (6.08 MB)` = `30.5s`, `6C-Flow (5.20 MB)` = `20.7s`, `6C-CVFlow-Bal (5.17 MB)` = `22.5s`, `6C-CVFlow-High (6.08 MB)` = `32.3s`.

## Full 145-Attribute Batch Query Benchmark (Exact Seed `202612` Suite, `k_min = 500`)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals, k=500) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 62.7 |
| Tier 2 (r=4 Cov, k=500) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 65.4 |
| Tier 3A Latent-GP (r=4, k=500) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 919.1 |
| Tier 3B Inducing-GP (ov≤0.05, k=500) | 1.37 | 179.9x | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 967.9 |
| Tier 5A-Unified (0 cells, 16k QMC) | 6.13 | 40.1x (0 cells) | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 5580.2 |
| Tier 5B-Unified (k=500, r=12 rel-ov) | 4.33 | 56.8x | 826.9 (4.39%) | 413.6 (6.94%) | 129.2 (10.10%) | 4.60% | 7264.4 |
| Tier 6A: Direct Stan (`R=2048`, 0 cells) | 2.70 | 91.2x (0 cells) | 1249.9 (7.62%) | 936.1 (16.37%) | 277.9 (17.75%) | 7.44% | 75.5 |
| Tier 6A-k500: Direct Stan (`w_r*N≥500`) | 2.70 | 91.2x (min 500HH) | 1421.0 (6.59%) | 816.6 (16.80%) | 310.3 (20.84%) | 6.70% | 65.8 |
| Tier 6B: Legacy Neural Flow (`0 cells, 4k`) | 2.22 | 111.0x (0 cells) | 1847.1 (11.01%) | 1239.4 (20.96%) | 188.8 (17.89%) | 10.17% | 154.7 |
| **Tier 6B-CV: 1-Step CTF Flow (`0 cells, 33k LOD`)** | 2.29 | 107.5x (min 570HH) | 1477.1 (9.55%) | 385.5 (9.66%) | 194.8 (13.34%) | 8.40% | 216.4 |
| **Tier 6C-Compact (`K=64 r=6+2 +BYM2`, k500)** | 4.55 | 54.1x (strict k500) | 586.3 (5.57%) | 262.0 (6.73%) | 110.0 (7.36%) | 5.45% | 471.1 |
| **Tier 6C-Balanced (`K=96 r=8 +BYM2`, k500)** | 5.17 | 47.6x (strict k500) | 597.8 (5.58%) | 243.2 (5.98%) | 117.2 (7.49%) | 5.30% | 601.1 |
| **Tier 6C-High (`K=128 r=8 +BYM2+ov`, k500)** | 6.08 | 40.5x (strict k500) | 533.7 (5.35%) | 231.8 (5.66%) | 99.5 (6.73%) | 5.05% | 620.0 |
| **Tier 6C-Flow (`Legacy Flow K=80 r=8+2 +BYM2`)** | 5.20 | 47.3x | 753.0 (7.32%) | 259.5 (5.70%) | 144.2 (8.48%) | 5.99% | 514.4 |
| **Tier 6C-CVFlow-Bal (`CV-Flow K=96 r=8 +BYM2`)** | 5.17 | 47.6x (strict k500) | 738.1 (7.27%) | 315.0 (6.20%) | 134.0 (9.95%) | 5.25% | 546.8 |
| **Tier 6C-CVFlow-High (`CV-Flow K=128 r=8 +BYM2+ov`)** | 6.08 | 40.5x (strict k500) | 693.5 (6.88%) | 298.8 (5.43%) | 96.1 (7.51%) | 5.16% | 624.6 |

## Named Household Queries (8 Core ACS PUMS Queries)

| Query | True | Tier 3A GP | Tier 5B-Unified | **6C-Compact (`4.55MB`)** | **6C-Balanced (`5.17MB`)** | **6C-High (`6.08MB`)** |
|---|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 145646 (0.43%) | 142838 (2.35%) | 143319 (2.02%) | 144354 (1.31%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 14944 (0.78%) | 15093 (1.78%) | 15009 (1.21%) | 15026 (1.33%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17546 (0.58%) | 17820 (0.97%) | 17730 (0.46%) | 17784 (0.76%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84108 (1.11%) | 83710 (1.58%) | 84022 (1.21%) | 84956 (0.12%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 61053 (0.93%) | 60453 (1.91%) | 60999 (1.02%) | 61193 (0.71%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86988 (0.52%) | 86485 (1.10%) | 86340 (1.26%) | 87451 (0.01%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $45.44M (2.83%) | $44.58M (0.88%) | $44.78M (1.34%) | $45.19M (2.26%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.89B (0.50%) | $20.68B (1.48%) | $20.57B (2.01%) | $20.74B (1.20%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** 6C-Compact MAE = `115.6 HHs` (2399.2 µs, gap `5.55e-17`) | 6C-Balanced MAE = `99.7 HHs` (2663.9 µs, gap `0.00e0`) | 6C-High MAE = `94.3 HHs` (2807.4 µs, gap `0.00e0`) | 6C-Flow MAE = `102.7 HHs` (2781.9 µs, gap `0.00e0`) | 6C-CVFlow-Bal MAE = `113.2 HHs` (2644.6 µs, gap `1.39e-17`) | 6C-CVFlow-High MAE = `73.8 HHs` (2901.0 µs, gap `0.00e0`).

## Rare 5-Way / 6-Way Query Stress Test

| Rare Query | True | Tier 3A GP (`9.94MB`) | Tier 5B-Unified (`4.33MB`) | **6C-Compact (`4.55MB`)** | **6C-Balanced (`5.17MB`)** | **6C-High (`6.08MB`)** | **6C-CVFlow-High (`6.08MB`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 77.6 (37.9%) | 10.8 (91.4%) | 128.0 (2.4%) | 127.8 (2.3%) | 128.8 (3.0%) | 127.4 (1.9%) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 219.7 (59.2%) | 173.6 (25.8%) | 131.3 (4.8%) | 129.8 (5.9%) | 129.4 (6.2%) | 125.6 (9.0%) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 277.2 (4.6%) | 266.4 (0.5%) | 255.3 (3.6%) | 259.3 (2.1%) | 256.8 (3.1%) | 272.1 (2.7%) |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 67.5 (15.6%) | 64.2 (19.7%) | 80.1 (0.1%) | 76.4 (4.5%) | 77.2 (3.5%) | 74.4 (7.0%) |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 13.1 (86.8%) | 5.6 (20.4%) | 8.6 (22.8%) | 8.4 (20.5%) | 8.4 (19.6%) | 8.5 (21.6%) |

## Generative Fidelity Audit (20,000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 6C-Compact (`K=64 r=6+2 +BYM2`, 4.55MB)** | 100.00% | 0.00135 | 0.00074 | $699 | $892 | $1.3 | $5132 |
| **Tier 6C-Balanced (`K=96 r=8 +BYM2`, 5.17MB)** | 100.00% | 0.00132 | 0.00070 | $775 | $1265 | $1.2 | $3379 |
| **Tier 6C-High (`K=128 r=8 +BYM2+ov`, 6.08MB)** | 100.00% | 0.00133 | 0.00069 | $1179 | $1507 | $1.4 | $3534 |
| **Tier 6C-Flow (`Legacy Flow K=80 r=8+2 +BYM2`, 5.20MB)** | 100.00% | 0.00145 | 0.00089 | $318 | $897 | $1.2 | $6837 |
| **Tier 6C-CVFlow-Bal (`CV-Flow K=96 r=8 +BYM2`, 5.17MB)** | 100.00% | 0.00129 | 0.00077 | $831 | $1149 | $1.4 | $1822 |
| **Tier 6C-CVFlow-High (`CV-Flow K=128 r=8 +BYM2+ov`, 6.08MB)** | 100.00% | 0.00125 | 0.00072 | $587 | $1198 | $1.3 | $5509 |

## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs 14829 True HHs)

- Tier 6C-Balanced (`K=96 r=8 +BYM2`, 5.17MB): **500/500** valid, **500/500** predicate-matching | Tier 6C-High (`K=128 r=8 +BYM2+ov`, 6.08MB): **500/500** valid, **500/500** predicate-matching.

| Continuous Target | Ground-Truth Mean / Med (Cap%) | Tier 6C-Balanced Mean / Med (Cap%) | Tier 6C-High Mean / Med (Cap%) |
|---|---:|---:|---:|
| `HINCP` ($/yr, cap $350k) | $173967 / $151000 (14.9%) | $176904 / $157640 (16.4%) | $163432 / $138990 (13.8%) |
| `ELEP` ($/mo, cap $600) | $335.3 / $300.0 (9.7%) | $341.2 / $300.0 (8.0%) | $342.7 / $300.0 (9.4%) |
| `VALP` ($, cap $1.5M) | $739318 / $720000 (19.8%) | $752588 / $713000 (19.0%) | $697152 / $680000 (16.8%) |
