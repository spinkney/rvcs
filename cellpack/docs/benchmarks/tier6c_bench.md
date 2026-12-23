# Tier 6C Benchmark: Stan Sum-to-Zero Subspace + Stan ICAR/BYM2 Spatial Geography (`1,343,045 × 1,351` ACS PUMS)

- Raw bit-packed table: **245.92 MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` -> **145 native attributes**).
- Partition (`k_min = 500`): `M = 2016` cells (PCA-48 OT-Avg, identical to Tier 1/2/3/5B benchmarks).
- Stan BYM2 / ICAR Spatial Geography Layer: 48 contiguous states + DC (`109` Queen edges, Riebler `s_ICAR = 0.5250`, Empirical Bayes mean spatial mixing `rho = 0.72`) + disconnected island singletons (`AK`, `HI`) + `654` strictly `k_min`-compliant `(STATE, PUMA)` Sinkhorn-IPF pairs.
- Pure-Rust NEON+Rayon build times: `6C-Compact (4.11 MB)` = `4.3s`, `6C-Balanced (4.73 MB)` = `5.2s`, `6C-High (5.64 MB)` = `14.1s`, `6C-Flow (4.76 MB)` = `5.5s`.

## Full 145-Attribute Batch Query Benchmark (Exact Seed `202612` Suite, `k_min = 500`)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals, k=500) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 63.7 |
| Tier 2 (r=4 Cov, k=500) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 65.9 |
| Tier 3A Latent-GP (r=4, k=500) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 882.1 |
| Tier 3B Inducing-GP (ov≤0.05, k=500) | 1.37 | 179.9x | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 1004.1 |
| Tier 5A-Unified (0 cells, 16k QMC) | 6.13 | 40.1x (0 cells) | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 5298.8 |
| Tier 5B-Unified (k=500, r=12 rel-ov) | 4.33 | 56.8x | 826.9 (4.39%) | 413.6 (6.94%) | 129.2 (10.10%) | 4.60% | 7281.8 |
| Tier 6A: Direct Stan (`R=2048`, 0 cells) | 2.70 | 91.2x (0 cells) | 1249.9 (7.62%) | 936.1 (16.37%) | 277.9 (17.75%) | 7.44% | 79.4 |
| Tier 6A-k500: Direct Stan (`w_r*N≥500`) | 2.70 | 91.2x (min 500HH) | 1421.0 (6.59%) | 816.6 (16.80%) | 310.3 (20.84%) | 6.70% | 66.4 |
| Tier 6B: Neural Flow (`0 cells, 4k`) | 2.22 | 111.0x (0 cells) | 1847.1 (11.01%) | 1239.4 (20.96%) | 188.8 (17.89%) | 10.17% | 156.3 |
| **Tier 6C-Compact (`K=64 r=6+2 +BYM2`, k500)** | 4.11 | 59.9x (strict k500) | 615.7 (5.60%) | 432.8 (8.34%) | 121.3 (7.58%) | 5.50% | 344.4 |
| **Tier 6C-Balanced (`K=96 r=8 +BYM2`, k500)** | 4.73 | 52.0x (strict k500) | 624.0 (5.63%) | 374.2 (7.27%) | 129.2 (7.86%) | 5.34% | 455.3 |
| **Tier 6C-High (`K=128 r=8 +BYM2+ov`, k500)** | 5.64 | 43.6x (strict k500) | 560.4 (5.40%) | 359.1 (6.83%) | 110.9 (6.99%) | 5.08% | 529.0 |
| **Tier 6C-Flow (`Flow K=80 r=8+2 +BYM2`)** | 4.76 | 51.7x | 771.9 (7.32%) | 405.7 (6.92%) | 151.3 (8.57%) | 6.03% | 424.0 |

## Named Household Queries (8 Core ACS PUMS Queries)

| Query | True | Tier 3A GP | Tier 5B-Unified | **6C-Compact (`4.11MB`)** | **6C-Balanced (`4.73MB`)** | **6C-High (`5.64MB`)** |
|---|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 145646 (0.43%) | 142838 (2.35%) | 143319 (2.02%) | 144354 (1.31%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 14944 (0.78%) | 14412 (2.81%) | 14178 (4.39%) | 14246 (3.93%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17546 (0.58%) | 17953 (1.72%) | 18152 (2.85%) | 18091 (2.51%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84108 (1.11%) | 83710 (1.58%) | 84022 (1.21%) | 84956 (0.12%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 61053 (0.93%) | 60453 (1.91%) | 60999 (1.02%) | 61193 (0.71%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86988 (0.52%) | 86485 (1.10%) | 86340 (1.26%) | 87451 (0.01%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $45.44M (2.83%) | $44.58M (0.88%) | $44.78M (1.34%) | $45.19M (2.26%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.89B (0.50%) | $20.68B (1.48%) | $20.57B (2.01%) | $20.74B (1.20%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** 6C-Compact MAE = `236.6 HHs` (5367.9 µs, gap `1.39e-16`) | 6C-Balanced MAE = `213.2 HHs` (7450.5 µs, gap `6.94e-17`) | 6C-High MAE = `200.5 HHs` (8602.0 µs, gap `1.11e-16`) | 6C-Flow MAE = `250.2 HHs` (7691.8 µs, gap `1.25e-16`).

## Rare 5-Way / 6-Way Query Stress Test

| Rare Query | True | Tier 3A GP (`9.94MB`) | Tier 5B-Unified (`4.33MB`) | **6C-Compact (`4.11MB`)** | **6C-Balanced (`4.73MB`)** | **6C-High (`5.64MB`)** |
|---|---:|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 77.6 (37.9%) | 10.8 (91.4%) | 84.2 (32.6%) | 85.2 (31.9%) | 87.2 (30.3%) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 219.7 (59.2%) | 173.6 (25.8%) | 169.9 (23.1%) | 168.4 (22.0%) | 164.6 (19.2%) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 277.2 (4.6%) | 266.4 (0.5%) | 253.6 (4.3%) | 259.3 (2.1%) | 253.7 (4.3%) |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 67.5 (15.6%) | 64.2 (19.7%) | 58.8 (26.5%) | 59.5 (25.6%) | 57.7 (27.9%) |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 13.1 (86.8%) | 5.6 (20.4%) | 9.6 (36.7%) | 9.3 (32.4%) | 9.1 (29.6%) |

## Generative Fidelity Audit (20,000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 6C-Compact (`K=64 r=6+2 +BYM2`, 4.11MB)** | 100.00% | 0.00255 | 0.00814 | $2113 | $2765 | $5.8 | $10315 |
| **Tier 6C-Balanced (`K=96 r=8 +BYM2`, 4.73MB)** | 100.00% | 0.00265 | 0.00779 | $1966 | $3323 | $6.4 | $10475 |
| **Tier 6C-High (`K=128 r=8 +BYM2+ov`, 5.64MB)** | 100.00% | 0.00252 | 0.00775 | $1949 | $3200 | $5.9 | $10616 |
| **Tier 6C-Flow (`Flow K=80 r=8+2 +BYM2`, 4.76MB)** | 100.00% | 0.00296 | 0.00661 | $2551 | $4227 | $5.9 | $12779 |

## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs 14829 True HHs)

- Tier 6C-Balanced (`K=96 r=8 +BYM2`, 4.73MB): **500/500** valid, **500/500** predicate-matching | Tier 6C-High (`K=128 r=8 +BYM2+ov`, 5.64MB): **500/500** valid, **500/500** predicate-matching.

| Continuous Target | Ground-Truth Mean / Med (Cap%) | Tier 6C-Balanced Mean / Med (Cap%) | Tier 6C-High Mean / Med (Cap%) |
|---|---:|---:|---:|
| `HINCP` ($/yr, cap $350k) | $173967 / $151000 (14.9%) | $174408 / $151218 (9.0%) | $171162 / $150892 (7.0%) |
| `ELEP` ($/mo, cap $600) | $335.3 / $300.0 (9.7%) | $345.9 / $315.5 (4.8%) | $353.9 / $333.9 (5.2%) |
| `VALP` ($, cap $1.5M) | $739318 / $720000 (19.8%) | $704070 / $669567 (9.6%) | $674685 / $636531 (9.2%) |
