# Tier 4 Attribute-Parallel Masked-Diffusion Latent Cell Benchmark (`1.34M × 1,351` ACS PUMS Households)

Raw individual dataset: **1343045 unique occupied U.S. households × 1351 attributes** (**245.92 MB** bit-packed, **1,750.9 MB** 1-byte table).
Tier 4 model: `d=40` latent dim, `h=48` 1-step nonlinear denoiser, `th=24` softplus target heads, trained in **4.9s** (masked BCE `0.0930`, target MSE `0.00404`, shared quantized decoder `0.14 MB`), encoded 1.34M households in **0.21s**.

## Results at `k_min = 500` (2016 cells)

### Batch Accuracy (2-way, 3-way, 4-way, and `SUM(ELEP)`) & Compression vs. Raw 245.9 MB

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| General ot-avg Tier 1 | 2.54 | 96.7x | 934.1 (3.60%) | 954.6 (17.43%) | 163.7 (11.30%) | 14.55% | 69.5 |
| General ot-avg Tier 2 (r=4) | 12.94 | 19.0x | 624.5 (1.76%) | 954.6 (17.43%) | 163.7 (11.30%) | 14.55% | 56.5 |
| General ot-avg Tier 3A Latent-GP (r=4) | 9.94 | 24.7x | 652.8 (1.88%) | 605.9 (10.10%) | 94.5 (7.08%) | 7.77% | 962.0 |
| General ot-avg Tier 3B Inducing-GP (ov≤0.05) | 1.37 | 179.9x (ov 0.9%) | 952.5 (3.61%) | 791.6 (14.22%) | 140.9 (9.41%) | 8.60% | 1363.3 |
| **General ot-avg Tier 4 Diffusion (mean-only `D(z̄)`)** | 1.00 | 245.4x (RMSE 0.0542) | 11900.2 (35.85%) | 5349.5 (46.05%) | 805.2 (48.47%) | 21.61% | 1170.5 |
| **General ot-avg Tier 4 Diffusion (r=6, pure)** | 1.51 | 162.9x (agg 0.41s, var 41%) | 7794.2 (23.74%) | 2352.2 (26.47%) | 517.0 (33.22%) | 15.00% | 16842.3 |
| **General ot-avg Tier 4 Diffusion (r=6, ov≤0.05)** | 2.04 | 120.3x (ov 6.9%) | 2850.8 (13.19%) | 1632.4 (18.07%) | 252.5 (20.11%) | 9.66% | 17148.1 |
| **Diff-Latent Partition + Tier 4 (r=6, ov≤0.05)** | 2.06 | 119.1x (ov 7.4%) | 2874.1 (13.42%) | 1511.4 (16.78%) | 259.3 (20.76%) | 10.06% | 17796.1 |
| **stratified-core3 + Tier 4 (r=6, ov≤0.05)** | 2.14 | 114.8x (ov 8.6%) | 3943.4 (15.11%) | 2499.5 (25.27%) | 353.1 (22.96%) | 10.69% | 15847.7 |

### Named Household Queries (`k_min = 500`)

| Query | True (Raw 1.34M) | Tier 3A GP | Tier 3B ov≤0.05 | **T4 mean-only `D(z̄)`** | **T4 pure (r=6)** | **T4 ov≤0.05 (r=6)** | **Diff-Part + T4** | **Core3 + T4** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 144349 (1.32%) | 170452 (16.53%) | 168050 (14.88%) | 146044 (0.16%) | 145630 (0.44%) | 146278 (0.00%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 15139 (2.09%) | 11311 (23.73%) | 14733 (0.65%) | 12884 (13.11%) | 13293 (10.36%) | 12271 (17.25%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17566 (0.47%) | 7816 (55.72%) | 13834 (21.61%) | 15713 (10.97%) | 15865 (10.11%) | 15711 (10.98%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84501 (0.65%) | 118509 (39.33%) | 104434 (22.78%) | 86461 (1.65%) | 85464 (0.48%) | 85517 (0.54%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 60270 (2.20%) | 77433 (25.65%) | 68532 (11.20%) | 61662 (0.05%) | 61672 (0.07%) | 61319 (0.50%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86461 (1.13%) | 114479 (30.91%) | 97842 (11.89%) | 84127 (3.79%) | 85738 (1.95%) | 88095 (0.74%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $38.03M (13.93%) | $44.18M (0.02%) | $48.35M (9.42%) | $42.67M (3.43%) | $42.41M (4.03%) | $44.19M (0.00%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.81B (0.88%) | $25.31B (20.56%) | $23.39B (11.40%) | $20.59B (1.94%) | $20.69B (1.43%) | $21.00B (0.00%) |

## Results at `k_min = 100` (10218 cells)

### Batch Accuracy (2-way, 3-way, 4-way, and `SUM(ELEP)`) & Compression vs. Raw 245.9 MB

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| General doob-tree Tier 1 | 10.38 | 23.7x | 874.0 (2.57%) | 797.0 (14.35%) | 135.7 (9.67%) | 11.54% | 441.8 |
| General doob-tree Tier 2 (r=4) | 63.20 | 3.9x | 533.7 (1.52%) | 797.0 (14.35%) | 135.7 (9.67%) | 11.54% | 537.3 |
| General doob-tree Tier 3A Latent-GP (r=4) | 37.83 | 6.5x | 561.2 (1.78%) | 456.5 (8.17%) | 93.1 (6.85%) | 6.62% | 4517.4 |
| General doob-tree Tier 3B Inducing-GP (ov≤0.05) | 6.03 | 40.8x (ov 3.0%) | 1138.7 (4.72%) | 678.0 (13.61%) | 148.3 (10.21%) | 8.19% | 5487.2 |
| **General doob-tree Tier 4 Diffusion (mean-only `D(z̄)`)** | 4.49 | 54.8x (RMSE 0.0637) | 10695.5 (33.39%) | 4457.7 (41.47%) | 925.9 (44.69%) | 19.93% | 4359.7 |
| **General doob-tree Tier 4 Diffusion (r=6, pure)** | 7.06 | 34.8x (agg 1.35s, var 47%) | 6407.5 (20.62%) | 1981.0 (22.89%) | 506.6 (27.82%) | 12.48% | 70558.7 |
| **General doob-tree Tier 4 Diffusion (r=6, ov≤0.05)** | 9.96 | 24.7x (ov 7.3%) | 2229.9 (10.62%) | 1310.3 (14.69%) | 220.9 (15.46%) | 7.94% | 73708.1 |
| **Diff-Latent Partition + Tier 4 (r=6, ov≤0.05)** | 9.97 | 24.7x (ov 7.8%) | 2369.2 (10.74%) | 1389.5 (14.32%) | 211.8 (15.11%) | 9.14% | 75708.0 |
| **stratified-core3 + Tier 4 (r=6, ov≤0.05)** | 10.35 | 23.8x (ov 8.7%) | 2931.6 (11.43%) | 2040.4 (19.36%) | 219.6 (16.47%) | 8.09% | 66237.8 |

### Named Household Queries (`k_min = 100`)

| Query | True (Raw 1.34M) | Tier 3A GP | Tier 3B ov≤0.05 | **T4 mean-only `D(z̄)`** | **T4 pure (r=6)** | **T4 ov≤0.05 (r=6)** | **Diff-Part + T4** | **Core3 + T4** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 145814 (0.32%) | 146219 (0.04%) | 165998 (13.48%) | 160691 (9.85%) | 146357 (0.05%) | 144798 (1.01%) | 146278 (0.00%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14702 (0.86%) | 14455 (2.52%) | 12475 (15.88%) | 14225 (4.07%) | 13338 (10.06%) | 13053 (11.97%) | 12724 (14.19%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17654 (0.03%) | 17661 (0.07%) | 9506 (46.14%) | 14528 (17.68%) | 15603 (11.59%) | 15688 (11.11%) | 15665 (11.24%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85239 (0.22%) | 85307 (0.30%) | 113124 (33.00%) | 98158 (15.41%) | 85694 (0.75%) | 84104 (1.12%) | 85497 (0.52%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 60796 (1.35%) | 61019 (0.99%) | 75698 (22.83%) | 66257 (7.51%) | 61796 (0.27%) | 60775 (1.38%) | 61556 (0.12%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 87518 (0.08%) | 87451 (0.01%) | 109970 (25.76%) | 95519 (9.23%) | 85887 (1.78%) | 85595 (2.12%) | 88172 (0.83%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $39.22M (11.25%) | $39.31M (11.03%) | $44.48M (0.66%) | $46.48M (5.19%) | $42.77M (3.21%) | $42.10M (4.73%) | $44.19M (0.00%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.98B (0.09%) | $21.02B (0.12%) | $24.73B (17.80%) | $22.76B (8.43%) | $20.85B (0.67%) | $20.68B (1.52%) | $21.00B (0.00%) |

