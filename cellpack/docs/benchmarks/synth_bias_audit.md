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
| Tier 6B-CV 1-Step (+1KB struct, 0 cells) | 0.01647 | 0.5602 | 0.00676 | 0.6643 | 0.00% | 0.00140 | 0.00077 | 0.00172 (1.00σ) |
| Tier 6C-Balanced (+BYM2) | 0.01574 | 0.5677 | 0.00399 | 0.6464 | 0.00% | 0.00148 | 0.00082 | 0.00109 (0.78σ) |
| Tier 6C-High (+BYM2+ov) | 0.01630 | 0.5595 | 0.00227 | 0.6112 | 0.00% | 0.00126 | 0.00092 | 0.00143 (0.91σ) |
| Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2) | 0.01686 | 0.5795 | 0.00261 | 0.6227 | 0.00% | 0.00140 | 0.00098 | 0.00161 (1.03σ) |
| Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov) | 0.01625 | 0.5637 | 0.00126 | 0.5326 | 0.00% | 0.00136 | 0.00088 | 0.00157 (0.93σ) |

## 2. Small-Subgroup Calibration, Upper-Tail Dependence & Exact Cap Rates

| Model | 10-Small-State MAE (An / Sam, pp) | Top-20 `(ST,PUMA)` Rel% | Uncond Cap Err pp (`P/H/E/V`) | Cond CA Cap Err pp (`H/E/V`) | Cond CA Mean Err (`HINCP / ELEP / VALP`) | Tail-Dep Err pp (`H|V1M`, `E|V1M`, `Vc|CA&Hc`) |
|---|---:|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | 0.00 / 5.56 | 20.4% | +0.3/+0.2/+0.0/-0.0 | -0.2/-0.9/-0.5 | +635 / -0.1 / -4309 | -0.8 / -1.3 / -1.1 |
| Tier 5A-Unified (0 cells) | 3.01 / 4.68 | 38.7% | -0.8/-1.1/-0.6/-1.2 | -6.8/-3.7/-6.4 | -19803 / -10.0 / -55107 | -7.5 / -4.3 / -17.6 |
| Tier 5B-Unified (k500, r=12) | 2.57 / 3.92 | 44.1% | -1.1/-0.8/-0.3/-1.1 | -3.4/-1.5/-5.9 | -3682 / +11.3 / -46157 | -1.9 / -2.1 / -15.7 |
| Tier 6A-k500 (Direct R=2048) | 3.77 / 5.97 | 39.5% | +1.3/+1.6/+0.8/+0.7 | +0.8/+0.3/-5.0 | -210 / +12.4 / -20795 | -6.3 / -1.6 / -24.4 |
| Tier 6B Flow (4k bank) | 3.55 / 5.10 | 49.8% | +0.2/+0.3/+0.1/+0.1 | -1.3/-0.8/-11.0 | -21 / +0.2 / -145771 | -14.6 / -8.0 / -30.0 |
| Tier 6B-CV 1-Step (pure, 33k) | 0.56 / 3.92 | 19.9% | +0.2/-0.1/-0.0/-0.1 | +0.1/+1.5/-2.0 | +2304 / +17.5 / -8387 | -7.8 / -4.5 / -7.3 |
| Tier 6B-CV 1-Step (+1KB struct, 0 cells) | 0.56 / 4.08 | 17.6% | +0.2/-0.1/-0.0/+0.1 | -0.2/-0.2/-2.5 | +5767 / +8.8 / -23587 | -8.1 / -5.6 / -10.6 |
| Tier 6C-Balanced (+BYM2) | 1.79 / 4.25 | 14.8% | -0.4/-0.3/-0.2/-0.2 | +0.0/-0.9/+0.6 | +4028 / +5.1 / +15520 | +0.4 / +2.3 / -16.6 |
| Tier 6C-High (+BYM2+ov) | 1.76 / 4.63 | 16.2% | -0.2/-0.4/-0.2/-0.2 | -0.2/-1.4/+0.6 | +8118 / -0.5 / +694 | +0.8 / +1.7 / -6.0 |
| Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2) | 1.52 / 4.45 | 20.9% | -0.5/-0.3/-0.1/-0.3 | +0.4/-1.9/+1.0 | +6713 / -8.9 / +19192 | +4.0 / +3.4 / -14.0 |
| Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov) | 1.53 / 3.79 | 19.2% | -0.2/-0.4/-0.3/-0.2 | -2.9/-2.4/-0.2 | -690 / -1.3 / -11217 | +2.0 / +0.7 / -5.3 |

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
  - Linear top leaks: `ELEP_bin_100_to_110` (0.111), `RACASN_1` (0.097), `VALP_bin_175000_to_210000` (0.095), `LANX_1` (0.094), `MIG_3` (0.091), `WAOB_5` (0.091)
  - Nonlinear GBDT top splits: `MAR_1 × HHT_1` (1996.1), `HINCP_ge_100000 × POVPIP_ge_501` (1383.5), `POVPIP_ge_501 × HINCP_ge_50000` (695.9), `POVPIP_ge_501 × CONT_PINCP` (693.1), `CONT_PINCP × CONT_HINCP` (153.1), `VALP_ge_300000 × CONT_VALP` (93.6)
- **Tier 6C-Balanced (+BYM2)**
  - Linear top leaks: `WAOB_5` (0.096), `OCPIP_bin_lt_6` (0.083), `RACASN_1` (0.079), `GASP_ge_200` (0.074), `RACNUM_3` (0.065), `LANX_1` (0.062)
  - Nonlinear GBDT top splits: `NP_2 × NPF_2` (988.1), `POVPIP_ge_501 × CONT_HINCP` (644.8), `NWLK_3 × NWAB_2` (483.1), `NWLA_3 × NWAB_3` (444.5), `NWLA_2 × NWAB_3` (385.3), `MAR_1 × HHT_1` (299.6)
- **Tier 6C-High (+BYM2+ov)**
  - Linear top leaks: `WAOB_5` (0.106), `RAC1P_3` (0.078), `GASP_ge_200` (0.076), `RACASN_1` (0.073), `OCPIP_bin_lt_6` (0.072), `RACNUM_3` (0.071)
  - Nonlinear GBDT top splits: `NP_2 × NPF_2` (734.1), `HINCP_ge_100000 × POVPIP_ge_501` (462.6), `HINS1_1 × PRIVCOV_1` (268.1), `PUBCOV_1 × HINS3_1` (190.4), `WIF_NA × NP_1` (136.4), `VALP_ge_1000000 × CONT_VALP` (100.0)
- **Tier 6C-CVFlow-Bal (CV-Flow K=96 +BYM2)**
  - Linear top leaks: `WAOB_5` (0.101), `MIG_3` (0.080), `RACASN_1` (0.077), `RAC1P_3` (0.077), `RACNUM_3` (0.073), `OCPIP_bin_lt_6` (0.063)
  - Nonlinear GBDT top splits: `TEN_1 × MRGP_NA` (1208.1), `NWLA_3 × NWAB_3` (536.0), `POVPIP_ge_501 × CONT_HINCP` (437.3), `MAR_1 × HHT_1` (166.9), `HHT_1 × HHT2_02` (136.8), `PUBCOV_1 × HINS3_2` (102.3)
- **Tier 6C-CVFlow-High (CV-Flow K=128 +BYM2+ov)**
  - Linear top leaks: `WAOB_5` (0.089), `RACASN_1` (0.078), `PUMA_00400` (0.076), `MIG_3` (0.072), `CAP_HINCP` (0.071), `HINCP_bin_150200_to_188600` (0.067)
  - Nonlinear GBDT top splits: `POVPIP_ge_501 × CONT_HINCP` (190.5), `PUBCOV_1 × HINS3_1` (154.1), `PUBCOV_2 × HINS3_2` (104.7), `PUBCOV_2 × HINS3_1` (85.9), `CONT_HINCP × CAP_PINCP` (83.0), `STATE_06 × CONT_VALP` (77.6)
