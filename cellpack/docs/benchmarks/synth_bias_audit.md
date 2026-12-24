# Path C Synthetic-Bias & Small-Cell Audit (`20,000` Unconditional + `1,000` Conditional CA Samples)

Held-out adversarial propensity discriminators (`50/50` split, `0.0000` pMSE / `0.500` AUC = indistinguishable), impossible `(STATE, PUMA)` rate, 10-smallest-state calibration, upper-tail dependence, exact cap-rate fidelity, and analytical-vs-sampler self-consistency.

## 1. Adversarial Propensity & Structural Integrity

| Model | Lin pMSE | Lin AUC | NL GBDT pMSE | NL GBDT AUC | Invalid `(ST,PUMA)`% | 1-Way Err | Pair Cov RMSE | Self-Cons Gap (Mean `z`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | 0.01136 | 0.5000 | 0.00048 | 0.4940 | 0.00% | 0.00105 | 0.00077 | 0.00135 (0.69σ) |
| Tier 5A-Unified (0 cells) | 0.02474 | 0.6169 | 0.02868 | 0.7251 | 43.14% | 0.00332 | 0.00394 | 0.00503 (2.27σ) |
| Tier 5B-Unified (k500, r=12) | 0.02499 | 0.6189 | 0.02902 | 0.7067 | 43.22% | 0.00267 | 0.00350 | 0.00346 (1.76σ) |
| Tier 6A-k500 (Direct R=2048) | 0.02225 | 0.6040 | 0.04144 | 0.8291 | 52.36% | 0.00211 | 0.00581 | 0.00381 (2.51σ) |
| Tier 6B Flow (4k bank) | 0.01633 | 0.5448 | 0.04092 | 0.7807 | 59.65% | 0.00169 | 0.00965 | 0.00212 (1.06σ) |
| Tier 6B-CV 1-Step (pure, 33k) | 0.01605 | 0.5408 | 0.01734 | 0.8580 | 0.00% | 0.00146 | 0.00080 | 0.00180 (1.05σ) |
| Tier 6B-CV 1-Step (+1KB struct, 0 cells) | 0.01845 | 0.5844 | 0.01464 | 0.7511 | 0.00% | 0.00141 | 0.00092 | 0.00193 (1.12σ) |
| Tier 6C-Balanced (+BYM2) | 0.01425 | 0.5566 | 0.00466 | 0.5534 | 0.00% | 0.00117 | 0.00082 | 0.00175 (1.07σ) |
| Tier 6C-High (+BYM2+ov) | 0.01430 | 0.5525 | 0.00119 | 0.5336 | 0.00% | 0.00115 | 0.00080 | 0.00136 (0.79σ) |
| Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2) | 0.01545 | 0.5581 | 0.00061 | 0.5198 | 0.00% | 0.00119 | 0.00087 | 0.00141 (0.82σ) |
| Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov) | 0.01533 | 0.5580 | 0.00061 | 0.5283 | 0.00% | 0.00123 | 0.00096 | 0.00145 (0.95σ) |

## 2. Small-Subgroup Calibration, Upper-Tail Dependence & Exact Cap Rates

| Model | 10-Small-State MAE (An / Sam, pp) | Top-20 `(ST,PUMA)` Rel% | Uncond Cap Err pp (`P/H/E/V`) | Cond CA Cap Err pp (`H/E/V`) | Cond CA Mean Err (`HINCP / ELEP / VALP`) | Tail-Dep Err pp (`H|V1M`, `E|V1M`, `Vc|CA&Hc`) |
|---|---:|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | 0.00 / 5.56 | 20.4% | +0.3/+0.2/+0.0/-0.0 | -0.2/-0.9/-0.5 | +635 / -0.1 / -4309 | -0.8 / -1.3 / -1.1 |
| Tier 5A-Unified (0 cells) | 3.01 / 4.68 | 38.7% | -0.8/-1.1/-0.6/-1.2 | -6.8/-3.7/-6.4 | -19803 / -10.0 / -55107 | -7.5 / -4.3 / -17.6 |
| Tier 5B-Unified (k500, r=12) | 2.57 / 3.92 | 44.1% | -1.1/-0.8/-0.3/-1.1 | -3.4/-1.5/-5.9 | -3682 / +11.3 / -46157 | -1.9 / -2.1 / -15.7 |
| Tier 6A-k500 (Direct R=2048) | 3.77 / 5.97 | 39.5% | +1.3/+1.6/+0.8/+0.7 | +0.8/+0.3/-5.0 | -210 / +12.4 / -20795 | -6.3 / -1.6 / -24.4 |
| Tier 6B Flow (4k bank) | 3.55 / 5.10 | 49.8% | +0.2/+0.3/+0.1/+0.1 | -1.3/-0.8/-11.0 | -21 / +0.2 / -145771 | -14.6 / -8.0 / -30.0 |
| Tier 6B-CV 1-Step (pure, 33k) | 0.56 / 3.92 | 19.9% | +0.2/-0.1/-0.0/-0.1 | +0.1/+1.5/-2.0 | +2304 / +17.5 / -8387 | -7.8 / -4.5 / -7.3 |
| Tier 6B-CV 1-Step (+1KB struct, 0 cells) | 0.56 / 4.48 | 16.3% | +0.1/-0.3/-0.1/+0.0 | +1.2/-0.5/-1.9 | +9455 / +8.2 / +413 | -7.7 / -5.3 / -8.9 |
| Tier 6C-Balanced (+BYM2) | 0.28 / 3.90 | 15.3% | -0.1/-0.2/-0.0/-0.1 | +0.1/-0.1/-1.8 | +2264 / +6.1 / -17333 | +1.2 / +1.8 / -16.7 |
| Tier 6C-High (+BYM2+ov) | 0.28 / 3.84 | 14.6% | +0.0/-0.1/+0.0/-0.1 | -1.3/-1.4/-4.0 | -1116 / +8.5 / -37918 | -1.0 / +0.4 / -18.0 |
| Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2) | 0.28 / 4.76 | 18.8% | -0.1/-0.2/+0.0/-0.1 | -0.4/-0.7/-2.4 | -844 / +6.1 / -6903 | +4.5 / +2.1 / -11.3 |
| Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov) | 0.28 / 4.89 | 16.8% | -0.1/-0.3/-0.3/-0.1 | -0.3/-0.6/-2.0 | -356 / +6.2 / -37532 | +2.0 / +0.9 / -5.9 |

## 3. Top Discriminating Features & Interactions (What Leaks Synthetic Bias)

- **Real Held-Out Reference (MC floor)**
  - Linear top leaks: `TAXAMT_bin_1950_to_2650` (0.066), `WAOB_4` (0.052), `WIF_1` (0.047), `SMOCP_bin_1520_to_1880` (0.046), `HHT2_10` (0.044), `POVPIP_lt_50` (0.044)
  - Nonlinear GBDT top splits: `ACR_1 × CONT_PINCP` (22.5), `CONT_HINCP × ZERO_PINCP` (20.7), `CONT_PINCP × ZERO_PINCP` (19.0), `VEH_4 × ZERO_PINCP` (15.6), `RAC3P_001 × CONT_VALP` (15.4), `PUMA_00700 × CONT_VALP` (13.4)
- **Tier 5A-Unified (0 cells)**
  - Linear top leaks: `CAP_VALP` (0.120), `NATIVITY_2` (0.105), `ELEP_bin_100_to_110` (0.092), `ANC1P_902` (0.092), `CAP_HINCP` (0.087), `HHT_2` (0.082)
  - Nonlinear GBDT top splits: `VALID_STATE_PUMA` (10531.6), `DRIVESP_1 × VALID_STATE_PUMA` (1308.7), `ELEP_ge_150 × VALID_STATE_PUMA` (756.5), `MAR_1 × HHT_1` (530.9), `CAP_VALP × VALID_STATE_PUMA` (528.7), `JWRIP_1 × DRIVESP_1` (459.4)
- **Tier 5B-Unified (k500, r=12)**
  - Linear top leaks: `HINCP_bin_lt_13200` (0.136), `CAP_VALP` (0.122), `PINCP_0_to_2000` (0.096), `WAGP_0_to_1000` (0.093), `CAP_HINCP` (0.091), `VALP_bin_525000_to_695000` (0.090)
  - Nonlinear GBDT top splits: `VALID_STATE_PUMA` (9954.8), `CONT_ELEP × VALID_STATE_PUMA` (1363.9), `STATE_06 × VALID_STATE_PUMA` (966.8), `ELEP_ge_150 × VALID_STATE_PUMA` (541.0), `MRGP_NA × TEN_2` (399.2), `CAP_VALP × VALID_STATE_PUMA` (341.7)
- **Tier 6A-k500 (Direct R=2048)**
  - Linear top leaks: `VALP_NA` (0.145), `ZERO_VALP` (0.145), `HINCP_bin_lt_13200` (0.134), `PINCP_59000_to_66000` (0.134), `VALP_bin_175000_to_210000` (0.126), `PINCP_75000_to_87200` (0.103)
  - Nonlinear GBDT top splits: `VALID_STATE_PUMA` (12653.4), `CONT_VALP × VALID_STATE_PUMA` (1998.8), `MAR_1 × HHT_1` (1816.3), `HINCP_ge_50000 × VALID_STATE_PUMA` (1230.6), `RAC1P_1 × RAC2P_1000` (1032.0), `CONT_PINCP × CONT_HINCP` (944.8)
- **Tier 6B Flow (4k bank)**
  - Linear top leaks: `VALP_bin_175000_to_210000` (0.098), `ELEP_bin_100_to_110` (0.094), `PINCP_59000_to_66000` (0.081), `ELEP_bin_ge_360` (0.080), `PINCP_15100_to_20000` (0.075), `POVPIP_lt_50` (0.071)
  - Nonlinear GBDT top splits: `VALID_STATE_PUMA` (14333.5), `RAC2P_1000 × RAC3P_001` (1855.4), `CONT_VALP × VALID_STATE_PUMA` (1710.5), `ELEP_ge_150 × VALID_STATE_PUMA` (1355.3), `CONT_PINCP × CONT_HINCP` (932.3), `RAC1P_1 × VALID_STATE_PUMA` (776.4)
- **Tier 6B-CV 1-Step (pure, 33k)**
  - Linear top leaks: `VALP_bin_175000_to_210000` (0.093), `VALP_bin_264000_to_300000` (0.078), `ELEP_bin_ge_360` (0.078), `ELEP_bin_100_to_110` (0.078), `VALP_bin_525000_to_695000` (0.071), `WKWN_ge_52` (0.068)
  - Nonlinear GBDT top splits: `ANC2P_999 × ANC_2` (6720.1), `PAOC_NA × SEX_1` (2799.2), `MAR_1 × HHT_1` (1569.5), `CONT_PINCP × CONT_HINCP` (1270.5), `NP_2 × NPF_2` (975.1), `ELEP_ge_200 × CONT_ELEP` (813.4)
- **Tier 6B-CV 1-Step (+1KB struct, 0 cells)**
  - Linear top leaks: `ELEFP_1` (0.305), `ELEFP_2` (0.233), `ELEP_NA` (0.115), `ZERO_ELEP` (0.115), `ELEP_bin_100_to_110` (0.113), `VALP_bin_175000_to_210000` (0.080)
  - Nonlinear GBDT top splits: `NWLA_3 × NWAB_3` (2360.0), `NP_2 × NPF_2` (1838.7), `POVPIP_ge_501 × CONT_PINCP` (1573.5), `NWLK_3 × NWAB_2` (1099.1), `MAR_1 × HHT_1` (1005.4), `NWLA_3 × NWLK_3` (988.5)
- **Tier 6C-Balanced (+BYM2)**
  - Linear top leaks: `PUMA_00400` (0.071), `PUMA_00101` (0.064), `PUMA_01000` (0.063), `RAC3P_003` (0.062), `PUMA_00200` (0.055), `PUMA_00302` (0.055)
  - Nonlinear GBDT top splits: `TEN_1 × MRGP_NA` (1426.5), `MRGP_NA × TEN_2` (837.0), `WKHP_40_to_42 × CONT_PINCP` (83.8), `MARHT_1 × POVPIP_ge_501` (68.8), `NWAB_3 × CONT_HINCP` (27.9), `HFL_3 × GASFP_3` (23.2)
- **Tier 6C-High (+BYM2+ov)**
  - Linear top leaks: `PUMA_00100` (0.062), `RAC3P_003` (0.061), `PUMA_01000` (0.058), `PUMA_01901` (0.056), `PERNP_5000_to_16000` (0.056), `PUMA_02702` (0.055)
  - Nonlinear GBDT top splits: `HFL_1 × GASFP_3` (399.2), `HHT_1 × POVPIP_ge_501` (60.5), `WAGP_0_to_1000 × DRIVESP_1` (44.8), `GASFP_4 × ZERO_ELEP` (34.6), `CONT_PINCP` (26.7), `ANC_1 × ANC_2` (20.7)
- **Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2)**
  - Linear top leaks: `PUMA_00400` (0.073), `PUMA_01000` (0.064), `PUMA_00200` (0.062), `POVPIP_98_to_140` (0.062), `GASP_ge_200` (0.059), `RAC3P_003` (0.056)
  - Nonlinear GBDT top splits: `WKL_1 × ZERO_PINCP` (76.3), `BLD_02 × CONT_ELEP` (46.0), `WAGP_0_to_1000 × DRIVESP_1` (35.1), `NP_2 × NPF_2` (23.8), `WKWN_NA × ZERO_PINCP` (17.6), `ACR_1 × ANC_2` (16.6)
- **Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov)**
  - Linear top leaks: `PUMA_01000` (0.066), `PUMA_00302` (0.061), `PUMA_00902` (0.059), `JWTRNS_03` (0.059), `RAC3P_003` (0.054), `JWTRNS_12` (0.053)
  - Nonlinear GBDT top splits: `WKWN_NA × ZERO_PINCP` (69.1), `WKHP_40_to_42 × CONT_PINCP` (46.7), `WAGP_0_to_1000 × DRIVESP_1` (38.1), `POVPIP_ge_501 × CONT_PINCP` (30.2), `NWLA_2 × NWAB_3` (29.2), `HHT_1 × POVPIP_ge_501` (27.0)
