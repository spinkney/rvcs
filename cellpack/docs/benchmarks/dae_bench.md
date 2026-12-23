# Tier 5 Diffusion Encoder Latent Representation & Dual Aggregation Benchmark (`1343045 × 1351` ACS PUMS Households)

- Raw bit-packed table: **245.92 MB** (`1343045 rows × 1351 binary cols + 4 continuous targets` -> **145 native attributes**: 141 categorical/refined-interval + 4 hurdle right-censored log-normal targets).
- Shared Diffusion Encoder model: `D_Z=40`, `gamma=0.1`, decoder **0.29 MB**, encoder **3.43 MB**, training diagnostics `{"final_cat_nll":70.89234924316406,"final_cont_nll":-9.192197799682617,"final_dem_loss":15.299158143133425,"final_nll_enc":78.55327606201172,"final_nll_eq":34.123565673828125,"mi_upper_bound_nats":15.493932366371155,"neural_entropy_full":22.953778743743896,"neural_entropy_null":7.459846377372742,"num_posterior_draws":2,"num_train_rows":1343045,"refine_steps":1500,"train_seconds":583.9245250225067,"train_steps":3200}`.

## Results at `k_min = 500` (2016 cells)

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 2.54 | 96.7x | 1061.9 (8.31%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 64.4 |
| Tier 2 (r=4 Cov) | 12.94 | 19.0x | 734.9 (6.22%) | 746.5 (12.90%) | 167.6 (11.19%) | 17.66% | 66.3 |
| Tier 3A Latent-GP (r=4) | 9.94 | 24.7x | 767.9 (6.49%) | 456.3 (8.42%) | 98.0 (7.10%) | 10.08% | 862.2 |
| Tier 3B Inducing-GP (ov≤0.05) | 1.37 | 179.9x (ov 0.9%) | 1032.7 (7.98%) | 681.0 (12.78%) | 145.1 (9.53%) | 10.54% | 961.5 |
| **Tier 5B dAE Cells (r=6, pure)** | 1.74 | 141.6x (agg 0.9s, var 34%) | 5092.2 (19.90%) | 2271.3 (20.02%) | 724.0 (23.37%) | 16.73% | 140386.4 |
| **Tier 5B dAE Cells (r=6, ov≤0.05)** | 2.42 | 101.6x (ov 8.8%) | 1965.9 (12.41%) | 1155.3 (12.80%) | 287.5 (12.01%) | 11.69% | 84164.5 |
| **Tier 5B dAE-Latent Partition (ov≤0.05)** | 2.12 | 115.9x (ov 5.7%) | 2541.3 (13.86%) | 1378.9 (13.50%) | 491.0 (17.13%) | 10.12% | 102021.1 |
| **Tier 5A Global Diffusion (0 cells, Predicate-SMC)** | 3.73 | 66.0x (0 cells) | 7739.7 (24.98%) | 3660.9 (37.12%) | 1084.1 (42.56%) | 26.38% | 39590.0 |

### Named Household Queries (`k_min = 500`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | **T5A Global SMC** | **T5A Global PF-IS (ESS)** | **T5B pure** | **T5B ov≤0.05** | **T5B dAE-Part** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 143654 (1.79%) | 144349 (1.32%) | 96285 (34.18%) | 155402 (6.24%) [ESS 4.7] | 116339 (20.47%) | 143579 (1.84%) | 145321 (0.65%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14528 (2.03%) | 15139 (2.09%) | 8817 (40.54%) | 3521 (76.26%) [ESS 2.7] | 14471 (2.41%) | 18064 (21.82%) | 17045 (14.94%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17272 (2.14%) | 17566 (0.47%) | 9940 (43.68%) | 6133 (65.25%) [ESS 4.8] | 12261 (30.53%) | 17570 (0.45%) | 17759 (0.62%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 84063 (1.17%) | 84501 (0.65%) | 55417 (34.85%) | 56104 (34.04%) [ESS 2.8] | 69462 (18.33%) | 84338 (0.84%) | 87509 (2.88%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 59746 (3.05%) | 60270 (2.20%) | 35972 (41.63%) | 55718 (9.59%) [ESS 6.3] | 41392 (32.84%) | 58631 (4.86%) | 55011 (10.74%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 86331 (1.27%) | 86461 (1.13%) | 28594 (67.30%) | 100288 (14.69%) [ESS 4.2] | 71834 (17.85%) | 87851 (0.46%) | 89066 (1.85%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $37.85M (14.34%) | $38.03M (13.93%) | $40.71M (7.88%) | $21.10M (52.25%) [ESS 4.1] | $40.34M (8.71%) | $48.44M (9.63%) | $48.35M (9.42%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.73B (1.26%) | $20.81B (0.88%) | $15.22B (27.52%) | $8.76B (58.27%) [ESS 6.5] | $17.50B (16.64%) | $21.12B (0.57%) | $21.48B (2.31%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5A-SMC MAE = `1449.7 HHs` (sum conservation gap `2.78e-17`), T5B-dAE-Part MAE = `608.1 HHs` (sum conservation gap `1.46e-15`).

## Results at `k_min = 100` (10218 cells)

| Representation | Size (MB) | Ratio vs Bitpacked | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tier 1 (Cell Marginals) | 10.38 | 23.7x | 930.2 (7.27%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 454.4 |
| Tier 2 (r=4 Cov) | 63.20 | 3.9x | 592.0 (5.10%) | 628.0 (10.77%) | 139.7 (9.69%) | 14.49% | 467.8 |
| Tier 3A Latent-GP (r=4) | 37.83 | 6.5x | 637.7 (5.48%) | 357.3 (7.37%) | 96.5 (6.85%) | 8.93% | 4040.4 |
| Tier 3B Inducing-GP (ov≤0.05) | 6.03 | 40.8x (ov 3.0%) | 1063.5 (7.86%) | 550.5 (12.48%) | 152.9 (10.23%) | 10.06% | 5010.8 |
| **Tier 5B dAE Cells (r=6, pure)** | 7.63 | 32.2x (agg 3.9s, var 37%) | 4723.5 (19.52%) | 2242.7 (19.84%) | 907.5 (22.60%) | 16.17% | 472849.6 |
| **Tier 5B dAE Cells (r=6, ov≤0.05)** | 11.68 | 21.1x (ov 10.2%) | 1615.5 (11.05%) | 977.1 (10.96%) | 255.0 (11.65%) | 11.16% | 308318.6 |
| **Tier 5B dAE-Latent Partition (ov≤0.05)** | 10.11 | 24.3x (ov 7.2%) | 2261.5 (12.48%) | 1201.3 (12.33%) | 405.5 (14.75%) | 9.42% | 347513.0 |
| **Tier 5A Global Diffusion (0 cells, Predicate-SMC)** | 3.73 | 66.0x (0 cells) | 7739.7 (24.98%) | 3660.9 (37.12%) | 1084.1 (42.56%) | 26.38% | 39590.0 |

### Named Household Queries (`k_min = 100`)

| Query | True | Tier 3A GP | Tier 3B ov≤0.05 | **T5A Global SMC** | **T5A Global PF-IS (ESS)** | **T5B pure** | **T5B ov≤0.05** | **T5B dAE-Part** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 145814 (0.32%) | 146219 (0.04%) | 96285 (34.18%) | 155402 (6.24%) [ESS 4.7] | 117792 (19.47%) | 144226 (1.40%) | 144000 (1.56%) |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 14702 (0.86%) | 14455 (2.52%) | 8817 (40.54%) | 3521 (76.26%) [ESS 2.7] | 13915 (6.16%) | 16689 (12.54%) | 16769 (13.08%) |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 17654 (0.03%) | 17661 (0.07%) | 9940 (43.68%) | 6133 (65.25%) [ESS 4.8] | 12591 (28.66%) | 18229 (3.29%) | 17117 (3.01%) |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 85239 (0.22%) | 85307 (0.30%) | 55417 (34.85%) | 56104 (34.04%) [ESS 2.8] | 69758 (17.98%) | 85340 (0.33%) | 85211 (0.18%) |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 60796 (1.35%) | 61019 (0.99%) | 35972 (41.63%) | 55718 (9.59%) [ESS 6.3] | 41892 (32.02%) | 60061 (2.54%) | 55200 (10.43%) |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 87518 (0.08%) | 87451 (0.01%) | 28594 (67.30%) | 100288 (14.69%) [ESS 4.2] | 73507 (15.94%) | 87797 (0.40%) | 88063 (0.71%) |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $39.22M (11.25%) | $39.31M (11.03%) | $40.71M (7.88%) | $21.10M (52.25%) [ESS 4.1] | $40.62M (8.07%) | $48.53M (9.81%) | $47.58M (7.67%) |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $20.98B (0.09%) | $21.02B (0.12%) | $15.22B (27.52%) | $8.76B (58.27%) [ESS 6.5] | $17.72B (15.60%) | $21.08B (0.40%) | $21.20B (0.96%) |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states):** T5A-SMC MAE = `1449.7 HHs` (sum conservation gap `2.78e-17`), T5B-dAE-Part MAE = `609.4 HHs` (sum conservation gap `2.61e-15`).

## Generative Fidelity Audit (20000 Unconditional Native-Encoding Samples)

| Model | Encoding Validity | Mean 1-way Marginal Abs Err (all 1,351 cols) | Pairwise Cov RMSE (32 active cols) | W1 `PINCP` ($) | W1 `HINCP` ($) | W1 `ELEP` ($/mo) | W1 `VALP` ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 5A Global Diffusion (PF-ODE `q(z\|∅)`)** | 100.00% | 0.00363 | 0.00419 | $2122 | $15517 | $14.9 | $1763 |
| **Tier 5B dAE $k_{\min}$-Cell Mixture** | 100.00% | 0.00243 | 0.00401 | $905 | $8149 | $16.2 | $2254 |

### Sample Conditional Synthetic Households (`STATE=CA ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)

- **Tier 5A #0:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=62_to_66, ELEP=$600, HINCP=$350000, VALP=$1011179
- **Tier 5A #1:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=39_to_43, ELEP=$360, HINCP=$350000, VALP=$1500000
- **Tier 5A #2:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=52_to_56, ELEP=$600, HINCP=$350000, VALP=$1291298
- **Tier 5B #0:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=47_to_52, ELEP=$473, HINCP=$108398, VALP=$753981
- **Tier 5B #1:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=2, AGEP=62_to_66, ELEP=$276, HINCP=$312392, VALP=$939898
- **Tier 5B #2:** STATE=06, VEH=2, MAR=1, TEN=1, HFL=1, AGEP=47_to_52, ELEP=$276, HINCP=$346222, VALP=$475571
