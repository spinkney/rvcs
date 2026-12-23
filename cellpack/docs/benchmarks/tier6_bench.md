# Tier 6 Benchmark: Stan Sum-to-Zero Multi-Way Tensor & Continuous Neural Diffusion-Flow (`1,343,045 × 1,351` ACS PUMS)

- Raw bit-packed table: **245.92 MB** (`1,343,045 rows × 1,351 binary cols + 4 continuous targets` -> **145 native attributes**).
- **Tier 6A (`Direct R=2048`):** `2.70 MB` (`91.2x` compression, 0 cells, loaded in `26.5 ms`), train `575.1s`.
- **Tier 6A-k500 (`Direct R=2048, w_r*N >= 500`):** `2.70 MB` (`91.2x` compression, min component mass `500.0 HHs`, loaded in `26.0 ms`), train `581.7s`.
- **Tier 6B (`Neural Flow 4-step, 4k QMC cache`):** `2.22 MB` (`111.0x` compression, 0 cells, 4,096 QMC bank materialized in `383.2 ms` via NEON `dot4_f32`), train `419.9s`.

## Full 145-Attribute Batch Query Benchmark (Exact Seed `202612` Suite)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals, k=500) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 63.1 |
| Tier 2 (r=4 Cov, k=500) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 65.7 |
| Tier 3A Latent-GP (r=4, k=500) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 946.2 |
| Tier 3B Inducing-GP (ov≤0.05, k=500) | 1.37 | 179.9x | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 966.9 |
| Tier 5A-Unified (0 cells, 16k QMC) | 6.13 | 40.1x (0 cells) | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 5276.4 |
| Tier 5B-Unified (k=500, r=12 rel-ov) | 4.33 | 56.8x | 826.9 (4.39%) | 413.6 (6.94%) | 129.2 (10.10%) | 4.60% | 6935.0 |
| **Tier 6A: Direct Stan Tensor (`R=2048`, 0 cells)** | 2.70 | 91.2x (0 cells) | 1249.9 (7.62%) | 936.1 (16.37%) | 277.9 (17.75%) | 7.44% | 75.2 |
| **Tier 6A-k500: Direct Stan Tensor (`w_r*N≥500`)** | 2.70 | 91.2x (min 500HH) | 1421.0 (6.59%) | 816.6 (16.80%) | 310.3 (20.84%) | 6.70% | 66.1 |
| **Tier 6B: Neural Flow Stan Tensor (`0 cells`)** | 2.22 | 111.0x (0 cells, 4k) | 1847.1 (11.01%) | 1239.4 (20.96%) | 188.8 (17.89%) | 10.17% | 156.1 |

## Named Household Queries (8 Core ACS PUMS Queries)

| Query | True | Tier 3A GP | Tier 5B-Unified | **Tier 6A (`R=2048`)** | **Tier 6A-k500** | **Tier 6B (`Flow`)** |
|---|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 145646 (0.43%) | 149392 (2.13%) | 146175 (0.07%) | 149084 (1.92%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 14944 (0.78%) | 15387 (3.76%) | 15212 (2.58%) | 14986 (1.06%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17546 (0.58%) | 17318 (1.88%) | 18163 (2.91%) | 15347 (13.04%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84108 (1.11%) | 86656 (1.88%) | 86060 (1.18%) | 86330 (1.50%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 61053 (0.93%) | 56625 (8.12%) | 59180 (3.97%) | 53069 (13.89%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86988 (0.52%) | 88992 (1.77%) | 89203 (2.01%) | 91426 (4.55%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $45.44M (2.83%) | $48.14M (8.95%) | $47.27M (6.98%) | $48.51M (9.78%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.89B (0.50%) | $21.15B (0.75%) | $20.98B (0.08%) | $21.85B (4.07%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** Tier 6A MAE = `319.4 HHs` (323.3 µs, gap `0.00e0`) | Tier 6A-k500 MAE = `271.7 HHs` (312.5 µs, gap `0.00e0`) | Tier 6B Flow MAE = `368.0 HHs` (443.4 µs, gap `0.00e0`).

## Rare 5-Way / 6-Way Query Stress Test

| Rare Query | True | Tier 5B-Unified (`k=500`) | **Tier 6A (`R=2048`)** | **Tier 6A-k500** | **Tier 6B (`Flow`)** |
|---|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 10.8 (91.4%) | 50.5 (59.6%) | 60.0 (52.0%) | 54.8 (56.2%) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 173.6 (25.8%) | 132.5 (3.9%) | 141.1 (2.3%) | 177.5 (28.6%) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 266.4 (0.5%) | 347.1 (31.0%) | 373.1 (40.8%) | 69.8 (73.7%) |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 64.2 (19.7%) | 13.4 (83.2%) | 11.7 (85.3%) | 23.1 (71.1%) |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 5.6 (20.4%) | 5.0 (28.0%) | 5.7 (18.9%) | 5.5 (21.1%) |

## Generative Fidelity Audit (20,000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 6A: Direct Stan Tensor (`R=2048`)** | 100.00% | 0.00158 | 0.00788 | $4923 | $7879 | $9.1 | $21926 |
| **Tier 6A-k500: Direct Stan Tensor (`w_r*N≥500`)** | 100.00% | 0.00183 | 0.00570 | $5784 | $9070 | $10.7 | $26794 |
| **Tier 6B: Neural Flow (`4k cached bank`)** | 100.00% | 0.00165 | 0.00968 | $1782 | $3045 | $5.2 | $11314 |
| **Tier 6B: Neural Flow (`fresh continuous z0`)** | 100.00% | 0.00357 | 0.00942 | $1440 | $2772 | $4.5 | $12152 |

## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs 14829 True HHs)

- Tier 6A Direct (`R=2048`): **500/500** valid, **500/500** predicate-matching | Tier 6B Flow: **500/500** valid, **500/500** predicate-matching.

| Continuous Target | Ground-Truth Mean / Med (Cap%) | Tier 6A Direct Mean / Med (Cap%) | Tier 6B Flow Mean / Med (Cap%) |
|---|---:|---:|---:|
| `HINCP` ($/yr, cap $350k) | $173967 / $151000 (14.9%) | $176684 / $158742 (15.8%) | $168957 / $148173 (11.8%) |
| `ELEP` ($/mo, cap $600) | $335.3 / $300.0 (9.7%) | $353.4 / $317.1 (13.0%) | $345.5 / $308.1 (7.6%) |
| `VALP` ($, cap $1.5M) | $739318 / $720000 (19.8%) | $693600 / $644524 (15.2%) | $618443 / $537827 (11.2%) |

### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)

- **Tier 6A Direct #0:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=3, AGEP=30_to_34, ELEP=$600, HINCP=$350000, VALP=$886188
- **Tier 6A Direct #1:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=3, AGEP=47_to_52, ELEP=$600, HINCP=$350000, VALP=$559440
- **Tier 6A Direct #2:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=39_to_43, ELEP=$357, HINCP=$68969, VALP=$462064
- **Tier 6B Flow #0:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=8, AGEP=34_to_39, ELEP=$334, HINCP=$180169, VALP=$696584
- **Tier 6B Flow #1:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=47_to_52, ELEP=$353, HINCP=$85683, VALP=$357799
- **Tier 6B Flow #2:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=72_to_76, ELEP=$526, HINCP=$53608, VALP=$417539
