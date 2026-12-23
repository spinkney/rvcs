# CV-Inspired Flow Bank Super-Resolution & Coarse-to-Fine 1-Step Flow Benchmark

- Legacy Tier 6B (`tier6_flow/model.cpkt6`, `2.22 MB`): 4k load = `396 ms`; 32k mat = `2873 ms` + 256-tile cluster/index = `118 ms` (max culling rel diff vs full 32k scan = `0.1629%`).
- **Tier 6B-CV Coarse-to-Fine 1-Step Flow** (`/Users/sean/code/rvcs/cellpack/out/tier6_ctf_flow_v2/model.cpkt6`, `2.27 MB`): `K = 516` native pure-state tiles × `64` particles = `R = 33024` atoms, 1-step materialize + index = `716 ms`.

## 1. Batch SQL Aggregation Benchmark (Seed `202612`)

| Model | Size (MB) | 2-way (HHs / Rel%) | 3-way (HHs / Rel%) | 4-way (HHs / Rel%) | `SUM(ELEP)` Rel% | 3-way Latency (µs/q) | 3-way Atoms Scanned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 6B Legacy (flat 4k) | 2.22 | 1847.1 (11.01%) | 1239.4 (20.96%) | 188.8 (17.89%) | 10.17% | 155.0 | 100.0% |
| Tier 6B Legacy (flat 32k unculled) | 2.22 | 1687.1 (10.63%) | 1249.1 (21.05%) | 174.3 (18.19%) | 10.05% | 1210.1 | 100.0% |
| Tier 6B Legacy (tiled 32k, eps=0.2%) | 2.22 | 1705.1 (10.63%) | 1251.1 (21.05%) | 172.5 (18.19%) | 10.05% | 1212.7 | 94.8% |
| Tier 6B Legacy (Mipmap LOD 32k) | 2.22 | 1985.8 (11.12%) | 1281.4 (21.44%) | 202.3 (18.17%) | 10.44% | 226.9 | 15.8% |
| Tier 6B-CV 1-Step (flat 32k unculled) | 2.27 | 1238.0 (9.21%) | 463.3 (9.47%) | 178.3 (12.85%) | 8.19% | 939.5 | 100.0% |
| Tier 6B-CV 1-Step (tiled 32k, eps=0.2%) | 2.27 | 1245.3 (9.21%) | 464.1 (9.47%) | 179.8 (12.85%) | 8.19% | 835.3 | 58.2% |
| Tier 6B-CV 1-Step (Mipmap LOD 32k) | 2.27 | 1505.2 (9.55%) | 532.0 (10.02%) | 194.7 (13.18%) | 8.40% | 197.8 | 12.6% |
| Tier 6B-CV 1-Step (+2KB struct, Mipmap LOD 33k) | 2.27 | 1477.1 (9.55%) | 385.5 (9.66%) | 194.8 (13.34%) | 8.40% | 202.2 | 12.1% |
| Tier 6B-CV 1-Step (Mipmap LOD + Foveated Zoom) | 2.27 | 1505.2 (9.55%) | 532.0 (10.02%) | 194.7 (13.18%) | 8.40% | 197.9 | 12.6% |

## 2. Rare 5-Way / 6-Way Query Stress Test

| Rare Query | True | Tier 6B Legacy (flat 4k) | Tier 6B Legacy (Mipmap LOD 32k) | Tier 6B-CV 1-Step (Mipmap LOD 32k) | Tier 6B-CV 1-Step (+2KB struct, Mipmap LOD 33k) | Tier 6B-CV 1-Step (Mipmap LOD + Foveated Zoom) |
|---|---:|---:|---:|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 54.8 (56.2%, 192µs) | 57.3 (54.1%, 375µs, 18.0% atoms) | 101.8 (18.5%, 206µs, 8.9% atoms) | 101.8 (18.5%, 203µs, 8.9% atoms) | 101.8 (18.5%, 170µs, 8.9% atoms) |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 177.5 (28.6%, 277µs) | 175.3 (27.1%, 386µs, 16.9% atoms) | 185.5 (34.4%, 188µs, 8.1% atoms) | 185.5 (34.4%, 176µs, 8.1% atoms) | 185.5 (34.4%, 157µs, 8.1% atoms) |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 69.8 (73.7%, 622µs) | 77.6 (70.7%, 558µs, 10.1% atoms) | 215.3 (18.8%, 345µs, 4.5% atoms) | 215.3 (18.8%, 337µs, 4.5% atoms) | 215.3 (18.8%, 300µs, 4.5% atoms) |
| HI ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 23.1 (71.1%, 539µs) | 24.2 (69.8%, 547µs, 10.4% atoms) | 52.3 (34.6%, 34µs, 0.4% atoms) | 52.3 (34.6%, 29µs, 0.4% atoms) | 44.0 (45.0%, 2461µs, 0.4% atoms, +256z) |
| AK ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 5.5 (21.1%, 674µs) | 6.5 (7.1%, 749µs, 14.7% atoms) | 5.4 (22.8%, 25µs, 0.4% atoms) | 5.4 (22.8%, 24µs, 0.4% atoms) | 6.2 (12.0%, 2007µs, 0.4% atoms, +256z) |

## 3. Named Queries & `GROUP BY STATE`

- **Tier 6B Legacy (4k):** `GROUP BY STATE` MAE = `368.0 HHs` (`421.6 µs`, sum gap `0.00e0`)
- **Tier 6B Legacy (tiled 32k):** `GROUP BY STATE` MAE = `397.0 HHs` (`3229.0 µs`, sum gap `9.71e-17`)
- **Tier 6B-CV 1-Step (tiled 32k):** `GROUP BY STATE` MAE = `136.4 HHs` (`2152.9 µs`, sum gap `1.39e-17`)

| Named Query | True | Legacy 4k | Legacy tiled 32k | **Tier 6B-CV 1-Step (tiled 32k)** |
|---|---:|---:|---:|---:|
| VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 146278 | 149084 (1.92%) | 149419 (2.15%) | 152705 (4.39%) |
| CA ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 14829 | 14986 (1.06%) | 15447 (4.16%) | 15213 (2.59%) |
| TX ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 17649 | 15347 (13.04%) | 15074 (14.59%) | 18198 (3.11%) |
| TEN_1 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 85055 | 86330 (1.50%) | 86318 (1.49%) | 87145 (2.46%) |
| HFL_3 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 61628 | 53069 (13.89%) | 53052 (13.92%) | 57453 (6.78%) |
| HINCP≥$100k ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 87445 | 91426 (4.55%) | 92645 (5.95%) | 93840 (7.31%) |
| SUM(ELEP $/mo) VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | $44.19M | $48.51M (9.78%) | $48.69M (10.18%) | $48.66M (10.11%) |
| SUM(HINCP $/yr) VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | $21.00B | $21.85B (4.07%) | $22.14B (5.45%) | $22.33B (6.34%) |

## 4. Path C Synthetic-Bias Audit (20k Uncond + 1k CA Cond)

| Model | Lin AUC | NL GBDT pMSE | NL GBDT AUC | Invalid `(ST,PUMA)`% | 1-Way Err | Pair Cov RMSE | Self-Cons (`z`) | 10-Sm-St An/Sam (pp) | Top-20 `(ST,PUMA)` | Cond CA Mean Err (`H/E/V`) | Tail-Dep pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Held-Out Reference (MC floor) | 0.5000 | 0.00048 | 0.4940 | 0.00% | 0.00105 | 0.00077 | 0.69σ | 0.00/5.56 | 20.4% | +635/-0.1/-4309 | -0.8/-1.3/-1.1 |
| Tier 6B Legacy (4k) | 0.5504 | 0.04302 | 0.8272 | 59.65% | 0.00152 | 0.00973 | 1.30σ | 3.55/5.47 | 46.5% | -7664/+2.2/-122257 | -13.4/-7.8/-26.7 |
| Tier 6B Legacy (tiled 32k) | 0.5469 | 0.03943 | 0.7530 | 59.00% | 0.00156 | 0.00967 | 1.17σ | 3.49/6.51 | 52.0% | -3616/+4.6/-136459 | -15.9/-8.0/-34.4 |
| Tier 6B-CV 1-Step (pure neural, 33k) | 0.5391 | 0.01463 | 0.7833 | 0.00% | 0.00129 | 0.00090 | 1.15σ | 0.56/4.51 | 18.2% | +4785/+16.3/-27146 | -10.2/-6.3/-3.9 |
| Tier 6B-CV 1-Step (+2KB struct rules, 0 cells) | 0.5673 | 0.01270 | 0.7504 | 0.00% | 0.00153 | 0.00071 | 1.23σ | 0.56/4.68 | 20.7% | +9188/+13.7/+30358 | -7.6/-6.3/-8.7 |

- **Real Held-Out Reference (MC floor)** top GBDT leaks: `ACR_1 × CONT_PINCP` (23), `CONT_HINCP × ZERO_PINCP` (21), `CONT_PINCP × ZERO_PINCP` (19), `VEH_4 × ZERO_PINCP` (16), `RAC3P_001 × CONT_VALP` (15)
- **Tier 6B Legacy (4k)** top GBDT leaks: `VALID_STATE_PUMA` (14779), `CONT_VALP × VALID_STATE_PUMA` (2512), `CONT_PINCP × CONT_HINCP` (1190), `RAC1P_1 × VALID_STATE_PUMA` (1035), `NWLA_3 × NWAB_3` (1012)
- **Tier 6B Legacy (tiled 32k)** top GBDT leaks: `VALID_STATE_PUMA` (14512), `ZERO_VALP × VALID_STATE_PUMA` (1390), `CONT_ELEP × VALID_STATE_PUMA` (1166), `CONT_VALP × VALID_STATE_PUMA` (1143), `ELEP_ge_150 × VALID_STATE_PUMA` (721)
- **Tier 6B-CV 1-Step (pure neural, 33k)** top GBDT leaks: `WATP_NA × WATFP_3` (5058), `CONT_PINCP × CONT_HINCP` (1652), `WATP_ge_500 × WATFP_3` (1509), `POVPIP_ge_501 × CONT_PINCP` (993), `JWTRNS_01 × JWRIP_NA` (876)
- **Tier 6B-CV 1-Step (+2KB struct rules, 0 cells)** top GBDT leaks: `MAR_1 × HHT_1` (2966), `POVPIP_ge_501 × CONT_PINCP` (1640), `NP_2 × NPF_2` (1214), `HINS1_2 × PRIVCOV_2` (927), `HHT_1 × HHT2_02` (570)
