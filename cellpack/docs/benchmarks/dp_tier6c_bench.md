# Provably Differentially Private Tier 6C (`DP-Tier6C`) Benchmark Report (`1,343,045 × 145` ACS PUMS)

## Privacy Guarantee & Architecture

- **End-to-end pure DP from scratch:** Zero non-private checkpoints or cached partitions touched (`StanResidualCellTable::build_dp(&table, &schema, cfg)` reads ONLY raw `BitTable` through [`DpBudgetLedger`] + public `NativeSchema` + public US Census FIPS graph + public continuous rounding grids).
- **Bounded (replace-one) exact $\mu$-GDP / $\rho$-zCDP:** Every data-touching step (`M1..M8b`) is a pure Gaussian mechanism with proved replace-one $L_2$ sensitivity; exact adaptive composition certifies $\varepsilon_{\text{GDP}}(\delta=10^{-6}) \le \varepsilon_{\text{target}}$ alongside conservative Canonne–Kamath–Steinke (2020) and Bun–Steinke (2016) zCDP bounds.
- **Minimum noisy cell/PUMA/heap floor:** Strictly enforced `k_min >= 50` on noisy counts only (zero support leakage!).
- Raw bit-packed dataset: **245.92 MB** (`1,343,045` rows × `1,351` binary cols + `4` continuous targets).

## 1. Privacy–Floor Frontier (`k_min` × `ε`, δ = 10⁻⁶): SQL Query Accuracy & Size

| Model | `k_min` | $\varepsilon_{\text{GDP}}$ | $\varepsilon_{\text{CKS}}$ | $\varepsilon_{\text{BS}}$ | Cells | Active PUMAs | Size (MB) | Build (s) | 2-Way Rel% | 3-Way Rel% | 4-Way Rel% | SUM(ELEP) Rel% | GROUP BY ST (HHs) | Rare 5/6-Way Avg% | Query (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DP-Tier6C (k=50, ε=1.0) | `50` | `1.000` | `1.08` | `1.27` | `561` | `967` | `1.88` | `8.0` | `11.94%` | `14.17%` | `13.64%` | `7.42%` | `210.5` | `35.0%` | `146` |
| DP-Tier6C (k=50, ε=2.0) | `50` | `2.000` | `2.15` | `2.46` | `821` | `967` | `2.77` | `10.6` | `9.77%` | `13.70%` | `16.27%` | `6.61%` | `205.7` | `45.6%` | `255` |
| DP-Tier6C (k=50, ε=4.0) | `50` | `4.000` | `4.28` | `4.76` | `981` | `967` | `3.47` | `12.5` | `8.07%` | `10.29%` | `11.46%` | `5.78%` | `172.7` | `29.0%` | `358` |
| DP-Tier6C (k=50, ε=8.0) | `50` | `8.000` | `8.52` | `9.22` | `1022` | `967` | `3.65` | `14.0` | `7.44%` | `8.71%` | `10.54%` | `6.14%` | `191.8` | `12.0%` | `379` |
| DP-Tier6C (k=100, ε=4.0) | `100` | `4.000` | `4.28` | `4.76` | `975` | `967` | `3.45` | `12.7` | `8.11%` | `10.33%` | `12.17%` | `6.15%` | `167.7` | `26.0%` | `341` |
| DP-Tier6C (k=250, ε=4.0) | `250` | `4.000` | `4.28` | `4.76` | `938` | `962` | `3.35` | `12.4` | `8.07%` | `11.12%` | `13.14%` | `6.19%` | `167.8` | `30.7%` | `324` |
| DP-Tier6C (k=500, ε=4.0) | `500` | `4.000` | `4.28` | `4.76` | `866` | `656` | `3.01` | `11.4` | `8.39%` | `9.84%` | `11.07%` | `6.22%` | `195.1` | `31.2%` | `295` |
| DP-Tier6C (k=50, ε=4.0, d=11) | `50` | `4.000` | `4.28` | `4.76` | `1493` | `967` | `4.81` | `15.6` | `8.65%` | `11.59%` | `12.94%` | `6.64%` | `181.5` | `38.4%` | `519` |
| DP-Tier6C (k=250, ε=2.0) | `250` | `2.000` | `2.15` | `2.46` | `763` | `962` | `2.63` | `10.2` | `9.29%` | `12.75%` | `15.65%` | `6.16%` | `199.0` | `42.9%` | `241` |
| DP-Tier6C (k=500, ε=1.0) | `500` | `1.000` | `1.08` | `1.27` | `462` | `662` | `1.59` | `7.6` | `11.42%` | `13.87%` | `14.91%` | `7.32%` | `200.6` | `39.8%` | `138` |
| *Non-DP Tier 6C-High (ref)* | `500` | `∞` | `∞` | `∞` | `2,016` | `654` | `6.06` | `29.4` | `5.35%` | `5.66%` | `6.73%` | `5.05%` | `94.3` | `7.1%` | `582` |
| *Non-DP Path B BayesSeq SIS (ref)* | `—` | `∞` | `∞` | `∞` | `—` | `1,008` | `14.98` | `57.9` | `9.94%` | `15.73%` | `16.00%` | `8.14%` | `112.5` | `11.4%` | `4,113` |

## 2. Path C Synthetic-Data Bias & Adversarial Discriminator Audit (`20,000` Uncond + `1,000` Cond CA)

| Model | Valid% | Lin pMSE | Lin AUC | NL GBDT pMSE | NL AUC | Inv (ST,PUMA)% | 1-Way MAE | Pair Cov RMSE | Self-Cons (z) | 10-Sm-St An/Sam (pp) | Top-20 (ST,PUMA) Rel% | 20k/1k Sample (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Held-Out Reference** | `100.0%` | `0.01136` | `0.5000` | `0.00048` | `0.4940` | `0.00%` | `0.00105` | `0.00077` | `—` | `0.00 / 5.56` | `20.4%` | `—` |
| DP-Tier6C (k=50, ε=1.0) | `100.0%` | `0.01916` | `0.5998` | `0.00429` | `0.6544` | `0.00%` | `0.00157` | `0.00095` | `1.90σ` | `3.92 / 6.04` | `29.5%` | `100 / 9` |
| DP-Tier6C (k=50, ε=2.0) | `100.0%` | `0.01796` | `0.5769` | `0.00653` | `0.7049` | `0.00%` | `0.00144` | `0.00089` | `1.72σ` | `4.07 / 6.43` | `28.6%` | `102 / 9` |
| DP-Tier6C (k=50, ε=4.0) | `100.0%` | `0.01665` | `0.5655` | `0.00560` | `0.6793` | `0.00%` | `0.00136` | `0.00080` | `1.54σ` | `2.49 / 5.88` | `23.5%` | `111 / 10` |
| DP-Tier6C (k=50, ε=8.0) | `100.0%` | `0.01688` | `0.5617` | `0.00283` | `0.6535` | `0.00%` | `0.00134` | `0.00074` | `1.54σ` | `1.28 / 5.37` | `21.7%` | `121 / 10` |
| DP-Tier6C (k=100, ε=4.0) | `100.0%` | `0.01673` | `0.5563` | `0.00465` | `0.6585` | `0.00%` | `0.00140` | `0.00084` | `1.62σ` | `2.51 / 4.82` | `27.5%` | `112 / 10` |
| DP-Tier6C (k=250, ε=4.0) | `100.0%` | `0.01677` | `0.5610` | `0.00321` | `0.6264` | `0.00%` | `0.00134` | `0.00073` | `1.57σ` | `2.87 / 5.49` | `21.5%` | `109 / 9` |
| DP-Tier6C (k=500, ε=4.0) | `100.0%` | `0.01957` | `0.5983` | `0.00324` | `0.6471` | `0.00%` | `0.00144` | `0.00069` | `1.66σ` | `2.37 / 6.76` | `20.7%` | `109 / 10` |
| DP-Tier6C (k=50, ε=4.0, d=11) | `100.0%` | `0.01714` | `0.5801` | `0.00883` | `0.6524` | `0.00%` | `0.00143` | `0.00081` | `1.74σ` | `2.48 / 5.47` | `21.0%` | `108 / 10` |
| DP-Tier6C (k=250, ε=2.0) | `100.0%` | `0.01752` | `0.5845` | `0.00248` | `0.6512` | `0.00%` | `0.00151` | `0.00077` | `1.84σ` | `3.79 / 5.42` | `25.9%` | `103 / 9` |
| DP-Tier6C (k=500, ε=1.0) | `100.0%` | `0.02142` | `0.6171` | `0.00817` | `0.7618` | `0.00%` | `0.00156` | `0.00097` | `1.81σ` | `4.05 / 6.22` | `27.4%` | `99 / 9` |
| *Non-DP Tier 6C-High (ref)* | `100.0%` | `0.01415` | `0.5477` | `0.00043` | `0.5199` | `0.00%` | `0.00114` | `0.00086` | `0.77σ` | `0.28 / 3.93` | `12.9%` | `75 / 8` |
| *Non-DP Path B BayesSeq (ref)* | `100.0%` | `0.01454` | `0.5410` | `0.00124` | `0.5618` | `0.00%` | `0.00163` | `0.00089` | `0.79σ` | `0.57 / 4.07` | `16.4%` | `73 / 17` |

## 3. Continuous Rounding Heaps, Dominance Invariants, & Full-1.34M Population W1

| Model | VALP Heaps% | VALP $500k% | VALP $1M% | ELEP $10-Grid% | PINCP ≤ HINCP% | NP_1 ⇒ PINCP==HINCP% | Pop W1 PINCP / HINCP / ELEP / VALP |
|---|---:|---:|---:|---:|---:|---:|---|
| **Real ACS PUMS** | `27.5%` | `3.84%` | `1.65%` | `99.8%` | `99.95%` | `100.00%` | *(ground truth)* |
| DP-Tier6C (k=50, ε=1.0) | `27.4%` | `4.00%` | `1.60%` | `100.0%` | `100.00%` | `100.00%` | `$802 / $861 / $1.3 / $2496` |
| DP-Tier6C (k=50, ε=2.0) | `27.7%` | `3.87%` | `1.61%` | `100.0%` | `100.00%` | `100.00%` | `$1011 / $923 / $0.5 / $2590` |
| DP-Tier6C (k=50, ε=4.0) | `27.6%` | `3.98%` | `1.63%` | `100.0%` | `100.00%` | `100.00%` | `$671 / $643 / $0.7 / $3095` |
| DP-Tier6C (k=50, ε=8.0) | `27.6%` | `4.16%` | `1.35%` | `100.0%` | `100.00%` | `100.00%` | `$814 / $885 / $1.1 / $2017` |
| DP-Tier6C (k=100, ε=4.0) | `28.3%` | `4.01%` | `1.59%` | `100.0%` | `100.00%` | `100.00%` | `$799 / $445 / $0.7 / $4641` |
| DP-Tier6C (k=250, ε=4.0) | `27.6%` | `3.84%` | `1.26%` | `100.0%` | `100.00%` | `100.00%` | `$810 / $640 / $0.9 / $3101` |
| DP-Tier6C (k=500, ε=4.0) | `28.2%` | `3.98%` | `1.39%` | `100.0%` | `100.00%` | `100.00%` | `$714 / $621 / $0.7 / $2841` |
| DP-Tier6C (k=50, ε=4.0, d=11) | `28.2%` | `3.89%` | `1.43%` | `100.0%` | `100.00%` | `100.00%` | `$810 / $769 / $0.6 / $3082` |
| DP-Tier6C (k=250, ε=2.0) | `27.0%` | `3.87%` | `1.58%` | `100.0%` | `100.00%` | `100.00%` | `$1037 / $651 / $0.9 / $3730` |
| DP-Tier6C (k=500, ε=1.0) | `27.3%` | `3.80%` | `1.34%` | `100.0%` | `100.00%` | `100.00%` | `$1047 / $1053 / $1.2 / $2154` |
| *Non-DP Tier 6C-High (ref)* | `28.7%` | `4.14%` | `1.79%` | `99.8%` | `100.00%` | `100.00%` | `$478 / $722 / $1.0 / $1,905` |
| *Non-DP Path B BayesSeq (ref)* | `27.4%` | `3.73%` | `1.67%` | `99.8%` | `99.34%` | `99.91%` | `$1,110 / $1,904 / $1.3 / $3,472` |

## 4. Rare 5/6-Way Slice Errors (Relative % Error vs Exact ACS)

| Model | CA PUMA_00700 | TX PUMA_00100 | CA 6-Way $1M | HI 5-Way $1M | AK 5-Way | Mean Rel% |
|---|---:|---:|---:|---:|---:|---:|
| DP-Tier6C (k=50, ε=1.0) | `49.3%` | `17.8%` | `27.9%` | `75.6%` | `4.2%` | `35.0%` |
| DP-Tier6C (k=50, ε=2.0) | `19.7%` | `22.5%` | `31.5%` | `47.0%` | `107.4%` | `45.6%` |
| DP-Tier6C (k=50, ε=4.0) | `24.0%` | `37.3%` | `35.3%` | `12.3%` | `36.1%` | `29.0%` |
| DP-Tier6C (k=50, ε=8.0) | `9.6%` | `21.9%` | `19.6%` | `0.8%` | `8.1%` | `12.0%` |
| DP-Tier6C (k=100, ε=4.0) | `6.4%` | `35.3%` | `37.0%` | `43.6%` | `7.6%` | `26.0%` |
| DP-Tier6C (k=250, ε=4.0) | `16.5%` | `53.7%` | `36.2%` | `19.5%` | `27.5%` | `30.7%` |
| DP-Tier6C (k=500, ε=4.0) | `86.9%` | `11.1%` | `29.5%` | `23.9%` | `4.8%` | `31.2%` |
| DP-Tier6C (k=50, ε=4.0, d=11) | `18.6%` | `69.5%` | `35.2%` | `36.0%` | `32.5%` | `38.4%` |
| DP-Tier6C (k=250, ε=2.0) | `69.2%` | `7.1%` | `29.8%` | `44.9%` | `63.3%` | `42.9%` |
| DP-Tier6C (k=500, ε=1.0) | `0.1%` | `7.8%` | `38.6%` | `55.0%` | `97.3%` | `39.8%` |
| *Non-DP Tier 6C-High (ref)* | `3.0%` | `6.2%` | `3.1%` | `3.5%` | `19.6%` | `7.1%` |
| *Non-DP Path B BayesSeq SIS (ref)* | `5.5%` | `7.8%` | `13.9%` | `9.3%` | `20.5%` | `11.4%` |

## 5. 50/50 Split Out-of-Sample DP Posterior Credible Interval Calibration (`M = 20`, 45 Targets)

| Model | 20-Draw UQ Time (ms) | Mean Param SD% | Param 90% Cov | Pred 90% Cov | Pred 95% Cov |
|---|---:|---:|---:|---:|---:|
| DP-Tier6C (k=50, ε=4.0) | `272` | `29.07%` | `30/45` (67%) | `31/45` (69%) | `34/45` (76%) |
| DP-Tier6C (k=50, ε=1.0) | `74` | `44.13%` | `38/45` (84%) | `39/45` (87%) | `41/45` (91%) |
| DP-Tier6C (k=250, ε=4.0) | `177` | `30.92%` | `32/45` (71%) | `34/45` (76%) | `35/45` (78%) |
| *Non-DP Tier 6C-High (ref)* | `732` | `8.01%` | `32/45` (71%) | `41/45` (91%) | `44/45` (98%) |
| *Non-DP Path B BayesSeq (ref)* | `640` | `13.79%` | `38/45` (84%) | `41/45` (91%) | `43/45` (96%) |

## 6. Audited Privacy Budget Ledger (`DP-Tier6C`, `k_min = 50`, `ε = 4.0`, `δ = 10⁻⁶`)

| Mechanism | Replace-One $\Delta_2$ | Noise $\sigma$ | $\rho_k$ (zCDP) | $\mu_k$ (GDP) | Share | Details |
|---|---:|---:|---:|---:|---:|---|
| `M1a_global_atomic_1way` | `16.912` | `118.94` | `0.010109` | `0.1422` | `2.9%` | 1377 atomic states (uniform sens) |
| `M1b_global_cont_moments` | `6.325` | `71.33` | `0.003931` | `0.0887` | `1.1%` | 4 continuous targets x 5 bounded [0,1] moments |
| `M2_global_analyze_gauss_gram` | `1.414` | `4.68` | `0.045630` | `0.3021` | `13.0%` | C=1351x1351 GOE Gram, L2-clipped <= 1.0 (b_ones=200) |
| `M3_coarse_init_d0_mean` | `4.000` | `334.35` | `0.000072` | `0.0120` | `0.0%` | coarse init depth=0 clipped z in [-2,2] |
| `M3_coarse_init_d0_counts` | `1.414` | `77.39` | `0.000167` | `0.0183` | `0.0%` | coarse init depth=0 child counts |
| `M3_coarse_init_d1_mean` | `4.000` | `287.76` | `0.000097` | `0.0139` | `0.0%` | coarse init depth=1 clipped z in [-2,2] |
| `M3_coarse_init_d1_counts` | `1.414` | `66.60` | `0.000225` | `0.0212` | `0.1%` | coarse init depth=1 child counts |
| `M3_coarse_init_d2_mean` | `4.000` | `256.43` | `0.000122` | `0.0156` | `0.0%` | coarse init depth=2 clipped z in [-2,2] |
| `M3_coarse_init_d2_counts` | `1.414` | `59.35` | `0.000284` | `0.0238` | `0.1%` | coarse init depth=2 child counts |
| `M3_coarse_init_d3_mean` | `4.000` | `233.52` | `0.000147` | `0.0171` | `0.0%` | coarse init depth=3 clipped z in [-2,2] |
| `M3_coarse_init_d3_counts` | `1.414` | `54.05` | `0.000342` | `0.0262` | `0.1%` | coarse init depth=3 child counts |
| `M3_coarse_init_d4_mean` | `4.000` | `215.82` | `0.000172` | `0.0185` | `0.0%` | coarse init depth=4 clipped z in [-2,2] |
| `M3_coarse_init_d4_counts` | `1.414` | `49.95` | `0.000401` | `0.0283` | `0.1%` | coarse init depth=4 child counts |
| `M3_coarse_init_d5_mean` | `4.000` | `201.62` | `0.000197` | `0.0198` | `0.1%` | coarse init depth=5 clipped z in [-2,2] |
| `M3_coarse_init_d5_counts` | `1.414` | `46.67` | `0.000459` | `0.0303` | `0.1%` | coarse init depth=5 child counts |
| `M3_km_coarse_it0_sums` | `10.000` | `190.20` | `0.001382` | `0.0526` | `0.4%` | K_coarse=64 disjoint cluster sums in PCA-24 (||z||<=5) |
| `M3_km_coarse_it0_counts` | `1.414` | `46.59` | `0.000461` | `0.0304` | `0.1%` | K_coarse=64 disjoint cluster counts |
| `M3_km_coarse_it1_sums` | `10.000` | `190.20` | `0.001382` | `0.0526` | `0.4%` | K_coarse=64 disjoint cluster sums in PCA-24 (||z||<=5) |
| `M3_km_coarse_it1_counts` | `1.414` | `46.59` | `0.000461` | `0.0304` | `0.1%` | K_coarse=64 disjoint cluster counts |
| `M3_coarse_counts` | `1.414` | `20.17` | `0.002457` | `0.0701` | `0.7%` | M_coarse=64 disjoint coarse K-Means counts |
| `M3_fine_init_d6_mean` | `4.000` | `189.90` | `0.000222` | `0.0211` | `0.1%` | fine init depth=6 clipped z in [-2,2] |
| `M3_fine_init_d6_counts` | `1.414` | `43.95` | `0.000518` | `0.0322` | `0.1%` | fine init depth=6 child counts |
| `M3_fine_init_d7_mean` | `4.000` | `180.01` | `0.000247` | `0.0222` | `0.1%` | fine init depth=7 clipped z in [-2,2] |
| `M3_fine_init_d7_counts` | `1.414` | `41.66` | `0.000576` | `0.0339` | `0.2%` | fine init depth=7 child counts |
| `M3_fine_init_d8_mean` | `4.000` | `171.52` | `0.000272` | `0.0233` | `0.1%` | fine init depth=8 clipped z in [-2,2] |
| `M3_fine_init_d8_counts` | `1.414` | `39.70` | `0.000635` | `0.0356` | `0.2%` | fine init depth=8 child counts |
| `M3_fine_init_d9_mean` | `4.000` | `164.12` | `0.000297` | `0.0244` | `0.1%` | fine init depth=9 clipped z in [-2,2] |
| `M3_fine_init_d9_counts` | `1.414` | `37.99` | `0.000693` | `0.0372` | `0.2%` | fine init depth=9 child counts |
| `M3_km_fine_it0_sums` | `10.000` | `147.33` | `0.002303` | `0.0679` | `0.7%` | M_leaf=1024 disjoint local K-Means sums in PCA-24 |
| `M3_km_fine_it0_counts` | `1.414` | `36.09` | `0.000768` | `0.0392` | `0.2%` | M_leaf=1024 disjoint local K-Means counts |
| `M3_km_fine_it1_sums` | `10.000` | `147.33` | `0.002303` | `0.0679` | `0.7%` | M_leaf=1024 disjoint local K-Means sums in PCA-24 |
| `M3_km_fine_it1_counts` | `1.414` | `36.09` | `0.000768` | `0.0392` | `0.2%` | M_leaf=1024 disjoint local K-Means counts |
| `M3_leaf_counts` | `1.414` | `12.76` | `0.006143` | `0.1108` | `1.7%` | M_leaf=1020 disjoint final K-Means leaf counts |
| `M4a_coarse_cell_1way` | `17.562` | `74.11` | `0.028080` | `0.2370` | `8.0%` | M_coarse=64 disjoint coarse cells x 1377 weighted atomic states |
| `M4b_leaf_cell_1way` | `17.562` | `43.71` | `0.080731` | `0.4018` | `23.0%` | M_leaf=981 disjoint leaves x 1377 weighted atomic states |
| `M5a_leaf_goe_subspace_cov` | `1.414` | `4.96` | `0.040576` | `0.2849` | `11.6%` | M=981 disjoint leaves x 32x32 residual-subspace GOE cov (b_u=5.87) |
| `M5b_leaf_cont_mean_xcov` | `4.899` | `25.07` | `0.019095` | `0.1954` | `5.4%` | M=981 disjoint leaves x 4 targets (mean + 12-dim xcov) |
| `M6a1_geo_state_counts` | `1.414` | `20.47` | `0.002387` | `0.0691` | `0.7%` | n_states=51 disjoint state counts |
| `M6a2_geo_state_puma_grid` | `1.414` | `11.82` | `0.007160` | `0.1197` | `2.0%` | 51x89 full public (STATE,PUMA) grid |
| `M6b_geo_state_atomic_counts` | `17.456` | `70.07` | `0.031029` | `0.2491` | `8.8%` | 51 disjoint states x 1236 weighted atomic states |
| `M6c_geo_puma_atomic_counts` | `17.456` | `89.32` | `0.019095` | `0.1954` | `5.4%` | 967 disjoint active (STATE,PUMA) x 1236 weighted atomic states |
| `M8a_struct_discovery_tables` | `20.494` | `133.44` | `0.011794` | `0.1536` | `3.4%` | 96 disjoint histograms + 228 scalar law/eq checks |
| `M8b_struct_phase2_dom_tables` | `4.000` | `22.16` | `0.016287` | `0.1805` | `4.6%` | 3 Phase-2 3-way + 1 dom 3-way + 8 zero-equiv checks |
| `M7_cont_public_heaps` | `2.828` | `19.49` | `0.010530` | `0.1451` | `3.0%` | 4 cont targets, 701 disjoint public grid bins |
| **TOTAL CERTIFIED** | — | — | **`0.351004`** | **`0.8379`** | **`100.0%`** | **Exact $\mu$-GDP $\varepsilon=4.0000$ ($\delta=10^{-6}$), CKS2020 $\varepsilon=4.28$, BS $\varepsilon=4.76$** |

