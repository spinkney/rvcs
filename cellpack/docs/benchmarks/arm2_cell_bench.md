# Arm 2 (Tier 5B-v2): Fast SIMD 1-Layer Trunk + `D_Z=64`, `gamma=0.04`, `r=12` + Relative-Aware Overrides (`1343045 × 1351` ACS PUMS)

- Raw bit-packed table: **245.92 MB** (`1343045 rows × 1351 binary cols + 4 continuous targets` -> **145 native attributes**).
- Arm 2 model (`/Users/sean/code/rvcs/cellpack/out/arm2_fast64`): `trunk_kind=fast_skip_1layer`, `D_Z=64`, `dec_hidden=64` (`feat_dim=128`), `enc_width=320`, `gamma=0.04`, decoder **0.22 MB**, encoder **4.59 MB**.
- Training diagnostics: `{"ema_decay":0.995,"final_cat_nll":28.697509765625,"final_cont_nll":-9.962259292602539,"final_dem_loss":29.103331986303957,"final_nll_enc":85.3165283203125,"final_nll_eq":-11.151525497436523,"mi_upper_bound_nats":45.50851249694824,"neural_entropy_full":131.35970306396484,"neural_entropy_null":85.8511905670166,"num_posterior_draws":2,"num_train_rows":1343045,"refine_steps":1800,"train_seconds":714.6465399265289,"train_steps":3500,"trunk_kind":"fast_skip_1layer"}`.

## Results at `k_min = 500` (2016 PCA cells / 1994 dAE cells)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 70.5 |
| Tier 2 (r=4 Cov) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 74.2 |
| Tier 3A Latent-GP (r=4) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 923.3 |
| Tier 3B Inducing-GP (ov≤0.05) | 1.37 | 179.9x (ov 0.9%) | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 1033.9 |
| Tier 5B-v2 (r=6, pure) | 2.08 | 118.0x (agg 1.5s, var 44%) | 3446.1 (11.98%) | 1425.0 (17.76%) | 424.8 (22.50%) | 6.01% | 16759.6 |
| Tier 5B-v2 (r=6, rel-ov 0.04/25%) | 3.84 | 64.0x (ov 22.6%, var 44%) | 912.2 (5.21%) | 495.6 (9.50%) | 146.5 (11.81%) | 4.97% | 5470.7 |
| Tier 5B-v2 (r=12, pure) | 2.87 | 85.7x (agg 1.5s, var 56%) | 3259.8 (10.80%) | 1011.1 (16.10%) | 403.3 (21.17%) | 7.61% | 17573.4 |
| Tier 5B-v2 (r=12, ov≤0.04) | 3.54 | 69.4x (ov 8.7%, var 56%) | 1052.0 (5.21%) | 522.7 (9.84%) | 136.5 (12.15%) | 6.82% | 9981.2 |
| **Tier 5B-v2 (r=12, rel-ov 0.04/25%)** | 4.43 | 55.5x (ov 20.1%, var 56%) | 783.0 (4.17%) | 460.0 (8.60%) | 109.7 (11.03%) | 5.59% | 7439.9 |
| **Tier 5B-v2 dAE-Part (r=12, rel-ov 0.04/25%)** | 4.45 | 55.3x (ov 20.9%, var 42%) | 851.6 (4.46%) | 567.5 (11.29%) | 166.3 (13.11%) | 5.31% | 9977.7 |

### Named Household Queries (`k_min = 500`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | T5B-v2 r=12 pure | T5B-v2 r=12 ov≤0.04 | **T5B-v2 r=12 rel-ov** | **T5B-v2 dAE-Part rel-ov** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 144349 (1.32%) | 138627 (5.23%) | 147861 (1.08%) | 147562 (0.88%) | 146863 (0.40%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 15139 (2.09%) | 16211 (9.32%) | 15799 (6.54%) | 15477 (4.37%) | 15049 (1.48%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17566 (0.47%) | 17103 (3.09%) | 18257 (3.44%) | 18398 (4.25%) | 16374 (7.22%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84501 (0.65%) | 81314 (4.40%) | 86072 (1.20%) | 85904 (1.00%) | 85549 (0.58%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 60270 (2.20%) | 56844 (7.76%) | 61834 (0.33%) | 61608 (0.03%) | 59882 (2.83%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86461 (1.13%) | 85795 (1.89%) | 89552 (2.41%) | 89359 (2.19%) | 87363 (0.09%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $38.03M (13.93%) | $44.02M (0.37%) | $47.14M (6.69%) | $47.06M (6.49%) | $46.60M (5.46%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.81B (0.88%) | $19.99B (4.80%) | $21.52B (2.48%) | $21.48B (2.31%) | $21.10B (0.48%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5B-v2 PCA-Part MAE = `286.3 HHs` (21.6 ms, gap `2.78e-17`), T5B-v2 dAE-Part MAE = `337.4 HHs` (54.1 ms, gap `0.00e0`).

## Results at `k_min = 100` (10218 PCA cells / 9871 dAE cells)

| Representation | Size (MB) | Ratio / Notes | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 10.38 | 23.7x | 930.2 (7.27%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 475.6 |
| Tier 2 (r=4 Cov) | 63.20 | 3.9x | 592.0 (5.10%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 507.8 |
| Tier 3A Latent-GP (r=4) | 37.83 | 6.5x | 637.7 (5.48%) | 357.3 (7.37%) | 96.5 (6.85%) | 8.93% | 3959.8 |
| Tier 3B Inducing-GP (ov≤0.05) | 6.03 | 40.8x (ov 3.0%) | 1063.5 (7.86%) | 550.5 (12.48%) | 152.9 (10.23%) | 10.06% | 5307.2 |
| Tier 5B-v2 (r=6, pure) | 9.67 | 25.4x (agg 5.0s, var 46%) | 2951.9 (10.73%) | 1172.4 (16.56%) | 380.6 (20.20%) | 5.76% | 70462.4 |
| Tier 5B-v2 (r=6, rel-ov 0.04/25%) | 19.11 | 12.9x (ov 23.9%, var 46%) | 695.2 (4.28%) | 469.3 (8.60%) | 115.2 (9.82%) | 5.67% | 19724.7 |
| Tier 5B-v2 (r=12, pure) | 13.65 | 18.0x (agg 5.2s, var 61%) | 2838.4 (9.80%) | 739.7 (14.41%) | 315.1 (18.12%) | 6.63% | 67535.9 |
| Tier 5B-v2 (r=12, ov≤0.04) | 17.49 | 14.1x (ov 9.7%, var 61%) | 833.0 (4.49%) | 412.0 (8.29%) | 124.2 (10.57%) | 6.66% | 36296.8 |
| **Tier 5B-v2 (r=12, rel-ov 0.04/25%)** | 22.31 | 11.0x (ov 21.9%, var 61%) | 659.6 (3.55%) | 396.0 (7.51%) | 106.0 (10.06%) | 5.94% | 27527.4 |
| **Tier 5B-v2 dAE-Part (r=12, rel-ov 0.04/25%)** | 22.30 | 11.0x (ov 23.9%, var 48%) | 894.7 (3.99%) | 588.7 (9.40%) | 155.3 (12.50%) | 4.02% | 37149.5 |

### Named Household Queries (`k_min = 100`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | T5B-v2 r=12 pure | T5B-v2 r=12 ov≤0.04 | **T5B-v2 r=12 rel-ov** | **T5B-v2 dAE-Part rel-ov** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 145814 (0.32%) | 146219 (0.04%) | 140298 (4.09%) | 147960 (1.15%) | 147579 (0.89%) | 145980 (0.20%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14702 (0.86%) | 14455 (2.52%) | 15019 (1.28%) | 14926 (0.65%) | 14742 (0.59%) | 15202 (2.51%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17654 (0.03%) | 17661 (0.07%) | 16609 (5.89%) | 18062 (2.34%) | 18088 (2.49%) | 16460 (6.73%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85239 (0.22%) | 85307 (0.30%) | 80809 (4.99%) | 85564 (0.60%) | 85389 (0.39%) | 84587 (0.55%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 60796 (1.35%) | 61019 (0.99%) | 58311 (5.38%) | 62677 (1.70%) | 62440 (1.32%) | 59080 (4.14%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 87518 (0.08%) | 87451 (0.01%) | 87121 (0.37%) | 89588 (2.45%) | 89421 (2.26%) | 87701 (0.29%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $39.22M (11.25%) | $39.31M (11.03%) | $44.46M (0.62%) | $47.34M (7.13%) | $47.26M (6.94%) | $46.37M (4.94%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.98B (0.09%) | $21.02B (0.12%) | $20.13B (4.13%) | $21.39B (1.87%) | $21.36B (1.72%) | $21.11B (0.56%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5B-v2 PCA-Part MAE = `294.4 HHs` (74.3 ms, gap `4.16e-17`), T5B-v2 dAE-Part MAE = `319.7 HHs` (63.7 ms, gap `4.16e-17`).

## Generative Fidelity Audit (20000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Marginal Abs Err (all 1,351 cols) | Pairwise Cov RMSE (32 active cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 5B-v2 PCA-Part (`k_min=500, r=12`)** | 100.00% | 0.00313 | 0.00354 | $4678 | $15012 | $5.1 | $4450 |
| **Tier 5B-v2 dAE-Part (`k_min=500, r=12`)** | 100.00% | 0.00330 | 0.00394 | $1317 | $7736 | $5.4 | $3121 |

### Sample Conditional Synthetic Households (`STATE=CA ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)

- **Tier 5B-v2 #0:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=34_to_39, ELEP=$243, HINCP=$72631, VALP=$232750
- **Tier 5B-v2 #1:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=56_to_59, ELEP=$254, HINCP=$136958, VALP=$476517
- **Tier 5B-v2 #2:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=39_to_43, ELEP=$230, HINCP=$203328, VALP=$790802
