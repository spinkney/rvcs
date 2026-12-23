# Tier 5-Unified Benchmark: Arm 1 (Zero-Cell Global Diffusion) + Arm 2 (Fast SIMD `k_min`-Cell Mixture) on One Shared Model (`1343045 × 1351` ACS PUMS)

- Raw bit-packed table: **245.92 MB** (`1343045 rows × 1351 binary cols + 4 continuous targets` -> **145 native attributes**).
- Single shared checkpoint (`/Users/sean/code/rvcs/cellpack/out/tier5_unified`): `trunk_kind=fast_skip_1layer`, `D_Z=64`, `dec_hidden=64` (`feat_dim=128`), `enc_width=384`, `gamma=0.065`, decoder **0.22 MB**, encoder **5.91 MB**.
- Tier 5A-Unified startup (16,384 QMC prior bank via NEON `FastNullEncoderF32` + 1,312-col Newton calibration): **1.68s** (`0` cells, 3-way mean ESS `542.9`, direct median `1608 µs/q`, rare FB-DMH triggers `8/117`).
- Training diagnostics: `{"ema_decay":0.995,"final_cat_nll":38.67522430419922,"final_cont_nll":-9.856958389282227,"final_dem_loss":25.701515617600958,"final_nll_enc":80.21688842773438,"final_nll_eq":-0.7526118755340576,"mi_upper_bound_nats":36.08184337615967,"neural_entropy_full":68.93764877319336,"neural_entropy_null":32.85580539703369,"num_posterior_draws":2,"num_train_rows":1343045,"refine_steps":3000,"train_seconds":846.0876829624176,"train_steps":3500,"trunk_kind":"fast_skip_1layer"}`.

## Results at `k_min = 500` (2016 PCA cells / 1971 dAE cells)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 66.5 |
| Tier 2 (r=4 Cov) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 73.0 |
| Tier 3A Latent-GP (r=4) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 860.0 |
| Tier 3B Inducing-GP (ov≤0.05) | 1.37 | 179.9x (ov 0.9%) | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 968.5 |
| Tier 5B-Unified (r=6, rel-ov 0.04/25%) | 3.72 | 66.2x (ov 21.0%, var 37%) | 880.0 (5.31%) | 477.2 (7.25%) | 143.1 (9.15%) | 4.41% | 5208.1 |
| Tier 5B-Unified (r=12, pure) | 2.87 | 85.7x (agg 1.5s, var 50%) | 3060.4 (9.79%) | 872.0 (11.27%) | 357.0 (17.26%) | 5.55% | 16656.4 |
| **Tier 5B-Unified (r=12, rel-ov 0.04/25%)** | 4.33 | 56.8x (ov 18.8%, var 50%) | 826.9 (4.39%) | 413.6 (6.94%) | 129.2 (10.10%) | 4.60% | 7480.4 |
| **Tier 5B-Unified dAE-Part (r=12, rel-ov 0.04/25%)** | 4.24 | 58.0x (ov 18.8%, var 37%) | 919.7 (4.98%) | 494.6 (7.16%) | 152.8 (11.12%) | 3.57% | 9309.4 |
| Tier 5A-Unified Uncal (0 cells, 16k QMC) | 6.13 | 40.1x (0 cells) | 3464.6 (10.54%) | 1615.5 (17.78%) | 465.1 (27.97%) | 11.21% | 5993.8 |
| **Tier 5A-Unified Cal (+5.3 KB, 0 cells)** | 6.13 | 40.1x (0 cells, direct med 1608µs) | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 5279.4 |

### Named Household Queries (`k_min = 500`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | **T5A-Unified Cal (0 cells)** | T5B-Unified pure | **T5B-Unified r=12 rel-ov** | **T5B-Unified dAE-Part** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 144349 (1.32%) | 138748 (5.15%) | 143099 (2.17%) | 145646 (0.43%) | 144728 (1.06%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 15139 (2.09%) | 14461 (2.48%) | 15753 (6.23%) | 14944 (0.78%) | 14692 (0.93%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17566 (0.47%) | 14295 (19.00%) | 15498 (12.19%) | 17546 (0.58%) | 17027 (3.53%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84501 (0.65%) | 77645 (8.71%) | 81946 (3.66%) | 84108 (1.11%) | 82820 (2.63%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 60270 (2.20%) | 59037 (4.20%) | 59101 (4.10%) | 61053 (0.93%) | 59220 (3.91%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86461 (1.13%) | 79901 (8.63%) | 82574 (5.57%) | 86988 (0.52%) | 84488 (3.38%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $38.03M (13.93%) | $43.20M (2.24%) | $44.78M (1.33%) | $45.44M (2.83%) | $45.00M (1.84%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.81B (0.88%) | $19.30B (8.08%) | $20.23B (3.66%) | $20.89B (0.50%) | $20.63B (1.73%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5A-Unified (0 cells) MAE = `324.2 HHs` (2.8 ms, gap `2.78e-17`) | T5B-Unified PCA-Part MAE = `324.2 HHs` (11.3 ms, gap `1.39e-17`) | T5B-Unified dAE-Part MAE = `329.7 HHs` (12.7 ms, gap `1.39e-17`).

## Results at `k_min = 100` (10218 PCA cells / 9888 dAE cells)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 10.38 | 23.7x | 930.2 (7.27%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 521.6 |
| Tier 2 (r=4 Cov) | 63.20 | 3.9x | 592.0 (5.10%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 611.0 |
| Tier 3A Latent-GP (r=4) | 37.83 | 6.5x | 637.7 (5.48%) | 357.3 (7.37%) | 96.5 (6.85%) | 8.93% | 4811.5 |
| Tier 3B Inducing-GP (ov≤0.05) | 6.03 | 40.8x (ov 3.0%) | 1063.5 (7.86%) | 550.5 (12.48%) | 152.9 (10.23%) | 10.06% | 6184.3 |
| Tier 5B-Unified (r=6, rel-ov 0.04/25%) | 18.81 | 13.1x (ov 23.1%, var 40%) | 695.8 (4.26%) | 403.6 (6.74%) | 112.8 (8.84%) | 4.96% | 27881.4 |
| Tier 5B-Unified (r=12, pure) | 13.65 | 18.0x (agg 7.3s, var 55%) | 2691.3 (9.23%) | 774.0 (10.78%) | 327.9 (16.00%) | 4.55% | 86227.8 |
| **Tier 5B-Unified (r=12, rel-ov 0.04/25%)** | 22.15 | 11.1x (ov 21.5%, var 55%) | 700.8 (3.77%) | 350.3 (6.28%) | 113.9 (8.33%) | 4.69% | 28972.2 |
| **Tier 5B-Unified dAE-Part (r=12, rel-ov 0.04/25%)** | 21.88 | 11.2x (ov 22.7%, var 44%) | 910.6 (4.14%) | 494.8 (7.37%) | 141.6 (10.64%) | 2.87% | 38026.4 |
| Tier 5A-Unified Uncal (0 cells, 16k QMC) | 6.13 | 40.1x (0 cells) | 3464.6 (10.54%) | 1615.5 (17.78%) | 465.1 (27.97%) | 11.21% | 5993.8 |
| **Tier 5A-Unified Cal (+5.3 KB, 0 cells)** | 6.13 | 40.1x (0 cells, direct med 1608µs) | 1359.6 (6.43%) | 771.7 (13.66%) | 245.9 (21.70%) | 5.51% | 5279.4 |

### Named Household Queries (`k_min = 100`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | **T5A-Unified Cal (0 cells)** | T5B-Unified pure | **T5B-Unified r=12 rel-ov** | **T5B-Unified dAE-Part** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 145814 (0.32%) | 146219 (0.04%) | 138748 (5.15%) | 142587 (2.52%) | 146586 (0.21%) | 144283 (1.36%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14702 (0.86%) | 14455 (2.52%) | 14461 (2.48%) | 14757 (0.48%) | 14759 (0.47%) | 14590 (1.61%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17654 (0.03%) | 17661 (0.07%) | 14295 (19.00%) | 15336 (13.10%) | 17535 (0.64%) | 16165 (8.41%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85239 (0.22%) | 85307 (0.30%) | 77645 (8.71%) | 80829 (4.97%) | 84644 (0.48%) | 82670 (2.80%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 60796 (1.35%) | 61019 (0.99%) | 59037 (4.20%) | 59638 (3.23%) | 62071 (0.72%) | 59044 (4.19%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 87518 (0.08%) | 87451 (0.01%) | 79901 (8.63%) | 83283 (4.76%) | 88131 (0.78%) | 85018 (2.78%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $39.22M (11.25%) | $39.31M (11.03%) | $43.20M (2.24%) | $44.86M (1.52%) | $45.90M (3.87%) | $44.94M (1.70%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.98B (0.09%) | $21.02B (0.12%) | $19.30B (8.08%) | $20.25B (3.55%) | $21.08B (0.39%) | $20.59B (1.91%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5A-Unified (0 cells) MAE = `324.2 HHs` (2.8 ms, gap `2.78e-17`) | T5B-Unified PCA-Part MAE = `280.2 HHs` (63.0 ms, gap `4.16e-17`) | T5B-Unified dAE-Part MAE = `318.6 HHs` (68.8 ms, gap `0.00e0`).

## Rare-Query Stress Test (`Tier 5A-Unified` Direct/FB-DMH vs `Tier 5B-Unified k_min=500`)

| Rare Query | True | T5A Direct 16k [ESS] | T5A FB-DMH (3-seed mean ± std) | T5A FB-DMH (ms) | T5B-Unified (`k_min=500`) |
|---|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 22.9 (81.7%) [36.6] | 10.0 (92.0%) (±6.6) | 151.8 | 10.8 (91.4%) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 115.2 (16.5%) [58.7] | 93.3 (32.4%) (±48.4) | 139.8 | 173.6 (25.8%) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 109.9 (58.5%) [13.1] | 20.2 (92.4%) (±5.3) | 181.4 | 266.4 (0.5%) |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 98.3 (22.8%) [2.3] | 5.7 (92.9%) (±7.9) | 193.7 | 64.2 (19.7%) |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 14.3 (104.5%) [2.2] | 2.7 (61.7%) (±2.6) | 165.8 | 5.6 (20.4%) |

## Generative Fidelity Audit (20000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Abs Err (1,351 cols) | Pairwise Cov RMSE (32 cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 5A-Unified (0 cells, PF-ODE `q(z\|∅)`)** | 100.00% | 0.00333 | 0.00378 | $3642 | $4634 | $5.1 | $11454 |
| **Tier 5B-Unified PCA-Part (`k_min=500, r=12`)** | 100.00% | 0.00282 | 0.00337 | $4067 | $2193 | $6.0 | $10281 |
| **Tier 5B-Unified dAE-Part (`k_min=500, r=12`)** | 100.00% | 0.00291 | 0.00382 | $727 | $2147 | $7.4 | $9232 |

## Conditional Synthetic CA Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs 14829 True HHs)

- Tier 5A-Unified (0 cells): **500/500** valid, **500/500** predicate-matching | Tier 5B-Unified (`k_min=500`): **500/500** valid, **500/500** predicate-matching.

| Continuous Target | Ground-Truth Mean / Med (Cap%) | T5A-Unified Mean / Med (Cap%) | T5B-Unified Mean / Med (Cap%) |
|---|---:|---:|---:|
| `HINCP` ($/yr, cap $350k) | $173967 / $151000 (14.9%) | $153245 / $132585 (9.2%) | $170786 / $155832 (11.8%) |
| `ELEP` ($/mo, cap $600) | $335.3 / $300.0 (9.7%) | $325.5 / $279.6 (5.6%) | $343.7 / $304.3 (8.6%) |
| `VALP` ($, cap $1.5M) | $739318 / $720000 (19.8%) | $719620 / $674279 (14.8%) | $746029 / $733151 (15.8%) |

### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)

- **Tier 5A-Unified #0:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=2, AGEP=76_to_82, ELEP=$224, HINCP=$51752, VALP=$1500000
- **Tier 5A-Unified #1:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=76_to_82, ELEP=$211, HINCP=$181306, VALP=$1500000
- **Tier 5A-Unified #2:** STATE=06, VEH=2, MAR=1, TEN=3, HFL=1, AGEP=66_to_69, ELEP=$251, HINCP=$108492, VALP=0/NA
- **Tier 5B-Unified #0:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=66_to_69, ELEP=$451, HINCP=$85637, VALP=$1140724
- **Tier 5B-Unified #1:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=72_to_76, ELEP=$210, HINCP=$218243, VALP=$589601
- **Tier 5B-Unified #2:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=52_to_56, ELEP=$206, HINCP=$71108, VALP=$441258
