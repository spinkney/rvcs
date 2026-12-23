# Empirical Verification Report: Theorems 1–3 at 1M-Row Scale

## 1. Problem 1: Minimum-Cell-Weight Simplex Tensor Lower Bounds

### 1A. Uniform $K$-Way Diagonal Tightness ($D_{1\dots K}(d)$)

| $K$ | $d$ | $w_{\min}$ | Dilution $r = d w_{\min}$ | Constructive TV | Theorem 1.1 Vertex LB | Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 100 | 0.020 | 2.0 | 0.414214 | 0.414214 | 6.66e-16 |
| 3 | 100 | 0.020 | 2.0 | 0.491220 | 0.491220 | 2.22e-16 |
| 4 | 100 | 0.020 | 2.0 | 0.499359 | 0.499359 | 5.55e-16 |
| 5 | 100 | 0.020 | 2.0 | 0.499964 | 0.499964 | 5.55e-16 |
| 3 | 150 | 0.020 | 3.0 | 0.637834 | 0.637834 | 6.66e-16 |
| 3 | 160 | 0.050 | 8.0 | 0.750000 | 0.750000 | 1.11e-16 |
| 4 | 240 | 0.050 | 12.0 | 0.870826 | 0.870826 | 1.11e-16 |

### 1B. Non-Uniform Sub-Threshold Separation ($d = 20 = \lfloor 1/w_{\min} \rfloor$, All Rank Bounds = 0)

| $K$ | $d$ | $w_{\min}$ | Max Cells $M$ | ATG 2-Way Cut Floor | Theorem 1.1 TV LB | Theorem 1.1 $L_\infty$ LB |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 20 | 0.050 | 20 | 0.000000 | 0.098701 | 0.000000 |
| 4 | 20 | 0.050 | 20 | 0.000000 | 0.105140 | 0.000000 |
| 5 | 20 | 0.050 | 20 | 0.000000 | 0.108608 | 0.000000 |

### 1C. $K$-Way Parity Exponential Separation ($P_{\mathrm{par}}^{(K)}$)

| $K$ | $w_{\min}$ | $M$ | Exact Simplex Rank | Unconstrained CP / Cut Rank | ATG Frob Floor | Thm 1.2 TV LB | Thm 1.1 Codim-1 TV LB | Thm 1.2 Rel Frob LB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.500 | 2 | 4 | 2 | 0.0000 | 0.2857 | 0.2749 | 0.5941 |
| 4 | 0.250 | 4 | 8 | 2 | 0.0000 | 0.2667 | 0.2000 | 0.5527 |
| 4 | 0.500 | 2 | 8 | 2 | 0.0000 | 0.4000 | 0.3055 | 0.6570 |
| 5 | 0.125 | 8 | 16 | 2 | 0.0000 | 0.2581 | 0.1562 | 0.5347 |
| 5 | 0.250 | 4 | 16 | 2 | 0.0000 | 0.3871 | 0.2467 | 0.6357 |

### 1D. 1M-Row Empirical Multi-Way Simplex Bounds vs. ATG & Actual Partitions

| Dataset | $K$-Subset Tuple | $K$ | $k_{\min}$ | $M$ | Simplex TV LB | Actual Doob TV | Simplex $L_\infty$ LB | Actual Doob $L_\infty$ | ATG Cut Frob Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 100 | 10000 | 0.00000 | 0.09481 | 0.000000 | 0.000737 | 0.00000 |
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 250 | 4000 | 0.00000 | 0.09810 | 0.000000 | 0.000810 | 0.00000 |
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 500 | 2000 | 0.00000 | 0.10137 | 0.000000 | 0.001335 | 0.00000 |
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 1000 | 1000 | 0.00000 | 0.10406 | 0.000000 | 0.001872 | 0.00000 |
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 2500 | 400 | 0.00000 | 0.10844 | 0.000000 | 0.002506 | 0.00000 |
| acs_pums_1m | `geography x employment_occupation x income_poverty` | 3 | 5000 | 200 | 0.00000 | 0.11152 | 0.000000 | 0.003801 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 100 | 10000 | 0.00000 | 0.19236 | 0.000000 | 0.003675 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 250 | 4000 | 0.00000 | 0.20006 | 0.000000 | 0.003862 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 500 | 2000 | 0.00000 | 0.20553 | 0.000000 | 0.003891 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 1000 | 1000 | 0.00000 | 0.21298 | 0.000000 | 0.003907 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 2500 | 400 | 0.00000 | 0.22356 | 0.000000 | 0.003918 | 0.00000 |
| acs_pums_1m | `geography x demographics x education_language x income_poverty` | 4 | 5000 | 200 | 0.00000 | 0.22780 | 0.000000 | 0.003946 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 100 | 10000 | 0.00000 | 0.08548 | 0.000000 | 0.000582 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 250 | 4000 | 0.00000 | 0.08842 | 0.000000 | 0.000559 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 500 | 2000 | 0.00000 | 0.09112 | 0.000000 | 0.000554 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 1000 | 1000 | 0.00000 | 0.09489 | 0.000000 | 0.000649 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 2500 | 400 | 0.00000 | 0.10175 | 0.000000 | 0.000710 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x atg_multiway` | 3 | 5000 | 200 | 0.00000 | 0.10972 | 0.000000 | 0.001161 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 100 | 10000 | 0.00000 | 0.23885 | 0.000000 | 0.000282 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 250 | 4000 | 0.00000 | 0.24450 | 0.000000 | 0.000291 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 500 | 2000 | 0.00000 | 0.24896 | 0.000000 | 0.000313 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 1000 | 1000 | 0.00000 | 0.25571 | 0.000000 | 0.000323 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 2500 | 400 | 0.00000 | 0.26641 | 0.000000 | 0.000442 | 0.00000 |
| synth_1m | `demographics_geo x attitudes_core x purchase_behavior x atg_multiway` | 4 | 5000 | 200 | 0.00000 | 0.27834 | 0.000000 | 0.000427 | 0.00156 |

## 2. Problem 2: Joint Partition + Variable Per-Cell Rank under Fixed Byte Budget

### 2A. Fixed Byte-Budget Head-to-Head on 1M Rows ($k_{\min} = 500$, 8-bit Quantization)

| Dataset | Budget (MB) | Method | Size (MB) | Cells | Rank min/mean/max | Time (s) | 2-way Mean | 2-way Max | 3-way Mean | 3-way Max | Univ 2-way Cert | Gap % | Viol |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| acs_pums_1m | 1.0 | Single-cell global SVD (M=1, r=32) | 0.02 | 1 | 21/21.00/21 | 16.61 | 0.00129 | 0.03937 | 0.00458 | 0.11012 | 0.1411 | - | 0 |
| acs_pums_1m | 1.0 | Pure Tier 1 (r=0, sparse) | 1.00 | 1210 | 0/0.00/0 | 3.04 | 0.00046 | 0.03892 | 0.00020 | 0.00525 | 0.1651 | 0.00% | 0 |
| acs_pums_1m | 1.0 | Uniform Tier 2 (r=4, dense) | 0.99 | 200 | 3/3.96/4 | 1.02 | 0.00048 | 0.04057 | 0.00031 | 0.00835 | 0.1404 | - | 0 |
| acs_pums_1m | 1.0 | Joint Tree-DP (variable r, dense) | 0.96 | 146 | 1/5.60/6 | 3.64 | 0.00051 | 0.03830 | 0.00034 | 0.00989 | 0.1290 | 0.03% | 0 |
| acs_pums_1m | 1.0 | Joint Tree-DP (variable r, sparse) | 0.96 | 202 | 1/5.59/6 | 3.59 | 0.00048 | 0.03506 | 0.00032 | 0.00789 | 0.1273 | 0.02% | 0 |
| acs_pums_1m | 1.0 | Joint Worst-Cell Spectral (sparse) | 0.07 | 14 | 3/5.14/6 | 4.95 | 0.00128 | 0.04929 | 0.00113 | 0.07385 | 0.2280 | 0.00% | 0 |
| acs_pums_1m | 2.5 | Single-cell global SVD (M=1, r=32) | 0.02 | 1 | 21/21.00/21 | 16.69 | 0.00129 | 0.03937 | 0.00458 | 0.11012 | 0.1411 | - | 0 |
| acs_pums_1m | 2.5 | Pure Tier 1 (r=0, sparse) | 1.23 | 1517 | 0/0.00/0 | 3.04 | 0.00044 | 0.03690 | 0.00019 | 0.00512 | 0.1608 | 0.00% | 0 |
| acs_pums_1m | 2.5 | Uniform Tier 2 (r=4, dense) | 2.44 | 500 | 2/3.97/4 | 1.12 | 0.00038 | 0.03318 | 0.00025 | 0.00603 | 0.1330 | - | 0 |
| acs_pums_1m | 2.5 | Joint Tree-DP (variable r, dense) | 2.37 | 362 | 2/5.64/6 | 3.60 | 0.00039 | 0.03216 | 0.00028 | 0.00731 | 0.1225 | 0.01% | 0 |
| acs_pums_1m | 2.5 | Joint Tree-DP (variable r, sparse) | 2.42 | 542 | 2/5.69/6 | 3.59 | 0.00035 | 0.02927 | 0.00026 | 0.00640 | 0.1198 | 0.00% | 0 |
| acs_pums_1m | 2.5 | Joint Worst-Cell Spectral (sparse) | 0.07 | 14 | 3/5.14/6 | 4.95 | 0.00128 | 0.04929 | 0.00113 | 0.07385 | 0.2280 | 0.00% | 0 |
| acs_pums_1m | 5.0 | Single-cell global SVD (M=1, r=32) | 0.02 | 1 | 21/21.00/21 | 16.65 | 0.00129 | 0.03937 | 0.00458 | 0.11012 | 0.1411 | - | 0 |
| acs_pums_1m | 5.0 | Pure Tier 1 (r=0, sparse) | 1.23 | 1517 | 0/0.00/0 | 3.04 | 0.00044 | 0.03690 | 0.00019 | 0.00512 | 0.1608 | 0.00% | 0 |
| acs_pums_1m | 5.0 | Uniform Tier 2 (r=4, dense) | 4.81 | 1001 | 1/3.97/4 | 1.13 | 0.00030 | 0.02694 | 0.00021 | 0.00534 | 0.1266 | - | 0 |
| acs_pums_1m | 5.0 | Joint Tree-DP (variable r, dense) | 4.75 | 719 | 2/5.75/6 | 3.60 | 0.00032 | 0.02748 | 0.00024 | 0.00583 | 0.1173 | 0.00% | 0 |
| acs_pums_1m | 5.0 | Joint Tree-DP (variable r, sparse) | 3.44 | 780 | 2/5.77/6 | 3.63 | 0.00031 | 0.02625 | 0.00023 | 0.00561 | 0.1167 | 0.00% | 0 |
| acs_pums_1m | 5.0 | Joint Worst-Cell Spectral (sparse) | 0.07 | 14 | 3/5.14/6 | 4.98 | 0.00128 | 0.04929 | 0.00113 | 0.07385 | 0.2280 | 0.00% | 0 |
| synth_1m | 1.0 | Single-cell global SVD (M=1, r=32) | 0.03 | 1 | 32/32.00/32 | 62.55 | 0.00115 | 0.01749 | 0.00959 | 0.13562 | 0.2521 | - | 0 |
| synth_1m | 1.0 | Pure Tier 1 (r=0, sparse) | 1.00 | 858 | 0/0.00/0 | 5.58 | 0.00110 | 0.01851 | 0.00098 | 0.01810 | 0.2551 | 0.00% | 0 |
| synth_1m | 1.0 | Uniform Tier 2 (r=4, dense) | 1.04 | 203 | 4/4.00/4 | 3.17 | 0.00084 | 0.01662 | 0.00113 | 0.02008 | 0.2553 | - | 0 |
| synth_1m | 1.0 | Joint Tree-DP (variable r, dense) | 1.03 | 146 | 4/5.97/6 | 7.98 | 0.00076 | 0.01408 | 0.00135 | 0.02046 | 0.2550 | 0.01% | 0 |
| synth_1m | 1.0 | Joint Tree-DP (variable r, sparse) | 1.00 | 146 | 5/5.99/6 | 9.14 | 0.00076 | 0.01410 | 0.00137 | 0.02046 | 0.2551 | 0.01% | 0 |
| synth_1m | 1.0 | Joint Worst-Cell Spectral (sparse) | 0.09 | 13 | 3/5.46/6 | 8.49 | 0.00123 | 0.01515 | 0.00375 | 0.04439 | 0.2572 | 0.00% | 0 |
| synth_1m | 2.5 | Single-cell global SVD (M=1, r=32) | 0.03 | 1 | 32/32.00/32 | 64.57 | 0.00115 | 0.01749 | 0.00959 | 0.13562 | 0.2521 | - | 0 |
| synth_1m | 2.5 | Pure Tier 1 (r=0, sparse) | 1.68 | 1468 | 0/0.00/0 | 5.57 | 0.00104 | 0.01807 | 0.00093 | 0.01715 | 0.2547 | 0.00% | 0 |
| synth_1m | 2.5 | Uniform Tier 2 (r=4, dense) | 2.59 | 508 | 4/4.00/4 | 2.37 | 0.00073 | 0.01447 | 0.00103 | 0.01885 | 0.2544 | - | 0 |
| synth_1m | 2.5 | Joint Tree-DP (variable r, dense) | 2.57 | 363 | 6/6.00/6 | 7.79 | 0.00064 | 0.01229 | 0.00110 | 0.01961 | 0.2541 | 0.01% | 0 |
| synth_1m | 2.5 | Joint Tree-DP (variable r, sparse) | 2.50 | 371 | 6/6.00/6 | 7.68 | 0.00064 | 0.01215 | 0.00110 | 0.01959 | 0.2541 | 0.01% | 0 |
| synth_1m | 2.5 | Joint Worst-Cell Spectral (sparse) | 0.09 | 13 | 3/5.46/6 | 8.38 | 0.00123 | 0.01515 | 0.00375 | 0.04439 | 0.2572 | 0.00% | 0 |
| synth_1m | 5.0 | Single-cell global SVD (M=1, r=32) | 0.03 | 1 | 32/32.00/32 | 65.20 | 0.00115 | 0.01749 | 0.00959 | 0.13562 | 0.2521 | - | 0 |
| synth_1m | 5.0 | Pure Tier 1 (r=0, sparse) | 1.68 | 1468 | 0/0.00/0 | 5.58 | 0.00104 | 0.01807 | 0.00093 | 0.01715 | 0.2547 | 0.00% | 0 |
| synth_1m | 5.0 | Uniform Tier 2 (r=4, dense) | 5.16 | 1016 | 4/4.00/4 | 2.61 | 0.00067 | 0.01322 | 0.00097 | 0.01772 | 0.2532 | - | 0 |
| synth_1m | 5.0 | Joint Tree-DP (variable r, dense) | 5.12 | 726 | 6/6.00/6 | 7.88 | 0.00059 | 0.01111 | 0.00102 | 0.01861 | 0.2530 | 0.00% | 0 |
| synth_1m | 5.0 | Joint Tree-DP (variable r, sparse) | 4.90 | 745 | 6/6.00/6 | 7.75 | 0.00059 | 0.01113 | 0.00102 | 0.01855 | 0.2529 | 0.00% | 0 |
| synth_1m | 5.0 | Joint Worst-Cell Spectral (sparse) | 0.09 | 13 | 3/5.46/6 | 8.60 | 0.00123 | 0.01515 | 0.00375 | 0.04439 | 0.2572 | 0.00% | 0 |

### 2B. Theorem 2.2a Tier-1 Minimax Tree Pruning ($M = 500, \tau = 0.5$)

| Dataset | Frac Cells | Frac Max Col Var | LP Dual LB | Rounded Cells | Rounded Max Col Var | Err Ratio ($\le 2$) | Cell Ratio ($\le 2$) | Best Strict Max Var |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| acs_pums_1m | 498.5 | 0.16320 | 0.15474 | 479 | 0.16341 | 1.001x | 0.961x | 0.16192 |
| synth_1m | 500.0 | 0.24751 | 0.23949 | 496 | 0.24751 | 1.000x | 0.992x | 0.24743 |

### 2C. Theorem 2.2b Convex Fantope Variable-Rank Minimax ($M = 400$, Strict $B_2 = 1.5$ MB, $\theta = 0.5$)

| Dataset | Frac Max Col Var | LP Dual LB | Rounded Max Col Var | Used Rank MB | Err Ratio ($\le 2$) | Budget Ratio ($\le 2$) | Mean/Max Rank | 2-way Mean | 2-way Max | Viol |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| acs_pums_1m | 0.10582 | 0.06587 | 0.14730 | 0.358 | 1.392x | 0.478x | 1.32/4 | 0.00054 | 0.03421 | 0 |
| synth_1m | 0.23969 | 0.21683 | 0.24753 | 0.002 | 1.033x | 0.003x | 0.01/1 | 0.00123 | 0.01890 | 0 |

## 3. Problem 3: Compositional $Q$-Alignment Information-Theoretic Pareto Frontier

### 3A. Theorem 3.1/3.2 Exact Tightness Sweep (Varying $I(Y_Q; X_{\bar{S}})$ at $H(Y_Q|X_{\bar{S}})=3$, $H(X_B)=4$, $B(k_{\min})=5$)

| $I(Y_Q; X_{\bar{S}})$ | Method | $\delta_Q$ (TV) | $H(X_B \mid G)$ | Thm 3.1 Frontier ($\delta_Q=0$) | Naive Strat LB | Thm 3.1 LHS $\ge$ RHS |
|---:|---|---:|---:|---:|---:|---|
| 1 bits | general doob-tree | 0.0000 | 0.000 | 0.000 | 3.000 | 0.000 >= 0.000 |
| 1 bits | naive stratified-Q | 0.0000 | 3.000 | 0.000 | 3.000 | 3.000 >= 0.000 |
| 1 bits | sufficient-stat-q | 0.0000 | 0.000 | 0.000 | 3.000 | 0.000 >= 0.000 |
| 2 bits | general doob-tree | 0.5000 | 0.000 | 1.000 | 4.000 | 3.477 >= 1.000 |
| 2 bits | naive stratified-Q | 0.0000 | 4.000 | 1.000 | 4.000 | 4.000 >= 1.000 |
| 2 bits | sufficient-stat-q | 0.0000 | 1.000 | 1.000 | 4.000 | 1.000 >= 1.000 |
| 3 bits | general doob-tree | 0.7500 | 0.000 | 2.000 | 5.000 | 5.294 >= 2.000 |
| 3 bits | naive stratified-Q | 0.0000 | 4.000 | 2.000 | 5.000 | 4.000 >= 2.000 |
| 3 bits | sufficient-stat-q | 0.0000 | 2.000 | 2.000 | 5.000 | 2.000 >= 2.000 |
| 4 bits | general doob-tree | 0.8750 | 0.000 | 3.000 | 6.000 | 6.659 >= 3.000 |
| 4 bits | naive stratified-Q | 0.0000 | 4.000 | 3.000 | 6.000 | 4.000 >= 3.000 |
| 4 bits | sufficient-stat-q | 0.0000 | 3.000 | 3.000 | 6.000 | 3.000 >= 3.000 |

### 3B. 1M-Row Empirical Pareto Trade-Off ($k_{\min} = 500$)

| Dataset | Method | Cells | Q Mean | QxUnseen Mean | QxUnseen Max | Other Mean | Other Max | $\delta_Q$ | $H(X_B|G)$ | $I(Y_Q; X_{\bar{S}})$ | $H(Y_Q|X_{\bar{S}})$ | Thm 3.1 LHS $\ge$ RHS | Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| acs_pums_1m | general (gamma=0.00) | 1517 | 0.00076 | 0.00066 | 0.01130 | 0.00098 | 0.03710 | 0.0459 | 1.431 | 1.455 | 1.767 | 1.912 >= -6.920 | 0 |
| acs_pums_1m | workload-q (gamma=0.50) | 1508 | 0.00025 | 0.00039 | 0.00724 | 0.00122 | 0.04308 | 0.0077 | 1.450 | 1.455 | 1.767 | 1.551 >= -6.920 | 0 |
| acs_pums_1m | workload-q (gamma=0.95) | 1511 | 0.00015 | 0.00029 | 0.00154 | 0.00255 | 0.06259 | 0.0085 | 1.617 | 1.455 | 1.767 | 1.728 >= -6.920 | 0 |
| acs_pums_1m | stratified-Q | 1519 | 0.00006 | 0.00009 | 0.00075 | 0.00239 | 0.05591 | 0.0034 | 1.680 | 1.455 | 1.767 | 1.729 >= -6.920 | 0 |
| acs_pums_1m | sufficient-stat-q (gamma=0.50) | 1535 | 0.00040 | 0.00044 | 0.00595 | 0.00123 | 0.04312 | 0.0114 | 1.420 | 1.455 | 1.767 | 1.562 >= -6.920 | 0 |
| acs_pums_1m | sufficient-stat-q (gamma=0.90) | 1517 | 0.00024 | 0.00034 | 0.00248 | 0.00227 | 0.05870 | 0.0076 | 1.597 | 1.455 | 1.767 | 1.696 >= -6.920 | 0 |
| acs_pums_1m | sufficient-stat-q (stratified) | 1531 | 0.00024 | 0.00041 | 0.00383 | 0.00483 | 0.09115 | 0.0086 | 1.913 | 1.455 | 1.767 | 2.023 >= -6.920 | 0 |
| synth_1m | general (gamma=0.00) | 1468 | 0.00158 | 0.00137 | 0.00685 | 0.00317 | 0.03891 | 0.0519 | 2.763 | 0.414 | 5.271 | 3.367 >= -5.782 | 0 |
| synth_1m | workload-q (gamma=0.50) | 1489 | 0.00097 | 0.00107 | 0.00565 | 0.00415 | 0.04664 | 0.0515 | 2.871 | 0.414 | 5.271 | 3.471 >= -5.782 | 0 |
| synth_1m | workload-q (gamma=0.95) | 1471 | 0.00083 | 0.00136 | 0.00679 | 0.00742 | 0.05906 | 0.0569 | 3.133 | 0.414 | 5.271 | 3.788 >= -5.782 | 0 |
| synth_1m | stratified-Q | 1490 | 0.00012 | 0.00093 | 0.00557 | 0.01602 | 0.08378 | 0.0128 | 3.877 | 0.414 | 5.271 | 4.052 >= -5.782 | 0 |
| synth_1m | sufficient-stat-q (gamma=0.50) | 1480 | 0.00074 | 0.00123 | 0.00554 | 0.00450 | 0.04905 | 0.0542 | 2.925 | 0.414 | 5.271 | 3.553 >= -5.782 | 0 |
| synth_1m | sufficient-stat-q (gamma=0.90) | 1459 | 0.00050 | 0.00149 | 0.00787 | 0.00844 | 0.06125 | 0.0606 | 3.277 | 0.414 | 5.271 | 3.969 >= -5.782 | 0 |
| synth_1m | sufficient-stat-q (stratified) | 1488 | 0.00067 | 0.00187 | 0.00861 | 0.01220 | 0.07647 | 0.0668 | 3.583 | 0.414 | 5.271 | 4.336 >= -5.782 | 0 |
