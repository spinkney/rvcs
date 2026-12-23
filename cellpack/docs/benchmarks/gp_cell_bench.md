# Tier 3 Latent-Gaussian & Inducing-Point GP Cell Benchmark (`1.34M × 1,351` ACS PUMS Households)

Raw individual dataset: **1343045 unique occupied U.S. households × 1351 attributes** (**245.92 MB** bit-packed, **1,750.9 MB** 1-byte table).

## Results at `k_min = 500` (2016 cells)

### Batch Accuracy (2-way, 3-way, 4-way, and `SUM(ELEP)`) & Compression vs. Raw 245.9 MB

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Query Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| General ot-avg Tier 1 | 2.54 | 96.7x | 934.1 (3.60%) | 954.6 (17.43%) | 163.7 (11.30%) | 14.55% | 65.6 |
| General ot-avg Tier 2 (r=4) | 12.94 | 19.0x | 624.5 (1.76%) | 954.6 (17.43%) | 163.7 (11.30%) | 14.55% | 65.3 |
| **General ot-avg Tier 3A Latent-GP (r=4)** | 9.94 | 24.7x (built 1.3s) | 660.2 (1.88%) | 619.7 (10.24%) | 99.6 (6.97%) | 7.49% | 865.5 |
| **General ot-avg Tier 3B Inducing-GP (L=64,Lu=48, pure)** | 0.99 | 249.4x (RMSE 0.0175) | 1226.8 (5.31%) | 1007.0 (17.49%) | 161.8 (13.35%) | 9.18% | 930.6 |
| **General ot-avg Tier 3B Inducing-GP (L=96,Lu=64, ov≤0.05)** | 1.37 | 179.9x (ov 0.9%) | 948.3 (3.46%) | 795.4 (13.83%) | 139.8 (8.85%) | 8.29% | 962.2 |
| **stratified-core3 + Tier 3A Latent-GP (r=4)** | 11.14 | 22.1x | 1220.7 (3.64%) | 777.5 (17.01%) | 144.1 (9.94%) | 2.09% | 784.6 |
| **stratified-core3 + Tier 3B Inducing-GP (ov≤0.05)** | 1.31 | 187.6x | 1286.6 (3.80%) | 894.5 (18.92%) | 152.3 (11.39%) | 2.58% | 963.3 |

### Named Household Queries (`k_min = 500`)

| Query | True (Raw 1.34M) | Gen Tier 1 | Gen Tier 2 r=4 | **Gen Tier 3A GP r=4** | **Gen Tier 3B Inducing-GP (pure)** | **Gen Tier 3B Inducing-GP (ov≤0.05)** | **Core3 + Tier 3A GP** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 146722 (0.30%) | 146722 (0.30%) | 144069 (1.51%) | 143847 (1.66%) | 144826 (0.99%) | 146278 (0.00%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14261 (3.83%) | 14261 (3.83%) | 14748 (0.55%) | 15240 (2.77%) | 15282 (3.05%) | 14831 (0.02%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 15546 (11.91%) | 15546 (11.91%) | 17356 (1.66%) | 17464 (1.05%) | 17663 (0.08%) | 17645 (0.02%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85169 (0.13%) | 85169 (0.13%) | 84447 (0.72%) | 84520 (0.63%) | 84998 (0.07%) | 85064 (0.01%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59196 (3.95%) | 59196 (3.95%) | 59846 (2.89%) | 59875 (2.84%) | 60341 (2.09%) | 61634 (0.01%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 88733 (1.47%) | 88733 (1.47%) | 86822 (0.71%) | 86393 (1.20%) | 86924 (0.60%) | 87432 (0.02%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $34.78M (21.30%) | $34.78M (21.30%) | $38.01M (13.99%) | $38.01M (13.99%) | $38.21M (13.54%) | $44.18M (0.01%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $21.23B (1.12%) | $21.23B (1.12%) | $20.78B (1.04%) | $20.64B (1.67%) | $20.86B (0.63%) | $20.99B (0.02%) |

## Results at `k_min = 100` (10218 cells)

### Batch Accuracy (2-way, 3-way, 4-way, and `SUM(ELEP)`) & Compression vs. Raw 245.9 MB

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Query Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| General doob-tree Tier 1 | 10.38 | 23.7x | 874.0 (2.57%) | 797.0 (14.35%) | 135.7 (9.67%) | 11.54% | 472.9 |
| General doob-tree Tier 2 (r=4) | 63.20 | 3.9x | 533.7 (1.52%) | 797.0 (14.35%) | 135.7 (9.67%) | 11.54% | 494.1 |
| **General doob-tree Tier 3A Latent-GP (r=4)** | 37.83 | 6.5x (built 33.1s) | 563.9 (1.68%) | 462.3 (7.95%) | 94.5 (6.36%) | 6.77% | 3954.5 |
| **General doob-tree Tier 3B Inducing-GP (L=64,Lu=48, pure)** | 3.80 | 64.7x (RMSE 0.0249) | 1540.4 (6.85%) | 1253.4 (23.03%) | 225.1 (14.16%) | 8.65% | 4836.9 |
| **General doob-tree Tier 3B Inducing-GP (L=96,Lu=64, ov≤0.05)** | 6.03 | 40.8x (ov 3.0%) | 1133.1 (4.53%) | 677.8 (13.11%) | 144.0 (9.49%) | 7.92% | 4977.1 |
| **stratified-core3 + Tier 3A Latent-GP (r=4)** | 40.78 | 6.0x | 949.6 (3.01%) | 618.0 (12.87%) | 127.2 (8.16%) | 1.56% | 3465.1 |
| **stratified-core3 + Tier 3B Inducing-GP (ov≤0.05)** | 5.68 | 43.3x | 1167.2 (4.22%) | 834.7 (16.82%) | 146.8 (11.12%) | 2.40% | 4875.5 |

### Named Household Queries (`k_min = 100`)

| Query | True (Raw 1.34M) | Gen Tier 1 | Gen Tier 2 r=4 | **Gen Tier 3A GP r=4** | **Gen Tier 3B Inducing-GP (pure)** | **Gen Tier 3B Inducing-GP (ov≤0.05)** | **Core3 + Tier 3A GP** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 146482 (0.14%) | 146482 (0.14%) | 145842 (0.30%) | 145088 (0.81%) | 146367 (0.06%) | 146278 (0.00%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14117 (4.80%) | 14117 (4.80%) | 14719 (0.74%) | 15638 (5.46%) | 14442 (2.61%) | 14829 (0.00%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 16290 (7.70%) | 16290 (7.70%) | 17767 (0.67%) | 17810 (0.91%) | 17794 (0.82%) | 17645 (0.02%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85859 (0.95%) | 85859 (0.95%) | 85224 (0.20%) | 84946 (0.13%) | 85350 (0.35%) | 85049 (0.01%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 60835 (1.29%) | 60835 (1.29%) | 60774 (1.39%) | 61186 (0.72%) | 61046 (0.94%) | 61616 (0.02%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 88698 (1.43%) | 88698 (1.43%) | 87403 (0.05%) | 87128 (0.36%) | 87446 (0.00%) | 87437 (0.01%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $36.18M (18.12%) | $36.18M (18.12%) | $39.25M (11.18%) | $39.35M (10.96%) | $39.38M (10.89%) | $44.19M (0.01%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $21.16B (0.80%) | $21.16B (0.80%) | $20.95B (0.23%) | $20.82B (0.86%) | $21.01B (0.07%) | $20.99B (0.01%) |

