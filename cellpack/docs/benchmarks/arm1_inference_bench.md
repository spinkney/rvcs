# Research Arm 1 — Tier 5A-v2 Zero-Cell Global Latent Diffusion Benchmark (`1343045 × 1351` ACS PUMS Households)

- Model: `/Users/sean/code/rvcs/cellpack/out/dae_full/model.cpkdae` (`trunk=resmlp_2layer`, `D_Z=40`, `gamma=0.1`, `pf_ode_steps=8`, raw bit-packed table **245.92 MB**, **0 cells**).
- Prior bank: `16,384` stratified antithetic LHS quasi-random draws (`0` disk bytes, initialized in **1.26s** across all CPU cores).
- Compressed footprint: **3.72 MB** uncalibrated (`66.1x` vs bitpacked) | **3.73 MB** with `5.29 KB` global 1-way + target anchors (`66.0x` vs bitpacked).
- Global 1-way marginal audit across `1312` active columns (`0.002 < p < 0.998`): uncalibrated mean abs err `0.00332` (max `0.07172`) -> calibrated mean abs err **`1.06e-5`** (max **`2.32e-4`**).
- Continuous target conservation scales `[PINCP, HINCP, ELEP, VALP]`: `[1.0374, 1.0033, 1.0751, 1.0067]`.

## Batch Query Benchmark (Exact `dae_bench.rs` Suite, Seed `202612`)

| Representation | Size (MB) | Ratio | 2-way Mean (HHs / Rel%) | 3-way Mean (HHs / Rel%) | 4-way Mean (HHs / Rel%) | `SUM(ELEP)` Mean Rel% | 3-way Latency (µs/q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Tier 5A SMC (`dae_bench.md`, 4k bank + noisy Langevin) | 3.73 | 66.0x | 7739.7 (24.98%) | 3660.9 (37.12%) | 1084.1 (42.56%) | 26.38% | 39590.0 |
| **Tier 5A-v2 Uncalibrated** (16k QMC + Direct/FB-DMH, 0 cells) | 3.72 | 66.1x | 4405.6 (15.05%) | 1515.0 (17.72%) | 420.2 (20.04%) | 18.17% | 3587.1 |
| **Tier 5A-v2 Global-1Way Calibrated** (+5.3 KB anchors, 0 cells) | 3.73 | 66.0x | 1581.3 (9.78%) | 801.9 (14.07%) | 260.9 (17.27%) | 5.63% | 2619.8 |

### ESS-Gated Routing & Latency Diagnostics (Tier 5A-v2 Calibrated, `ess_rejuv_threshold = 32.0`)

| Workload | Total | Impossible | Direct (`ESS ≥ 32`) | Rare FB-DMH (`ESS < 32`) | Feasible Mean / Min ESS | Direct Mean / Median (µs/q) | Rare FB-DMH Mean (ms/q) | Overall Uncal / Cal (µs/q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-way COUNT | 120 | 2 | 117 | 1 | 2989.6 / 21.6 | 1188 / 764 | 59.5 | 1838 / 1826 |
| 3-way COUNT | 120 | 3 | 116 | 1 | 1184.3 / 23.8 | 2109 / 2011 | 76.6 | 3587 / 2620 |
| 4-way COUNT | 80 | 8 | 68 | 4 | 904.5 / 5.1 | 1965 / 2023 | 62.1 | 5705 / 4736 |
| 2-way `SUM(ELEP)` | 60 | 1 | 59 | 0 | 3581.6 / 204.8 | 2897 / 2496 | 0.0 | 3000 / 2545 |

## Named Household Queries (8 Benchmark Queries)

| Query | True | Baseline T5A-SMC | **T5A-v2 Uncal [ESS]** | **T5A-v2 Cal (+5.3KB) [ESS]** | **T5A-v2 PF-ODE IS Uncal (32) [ESS]** | **T5A-v2 PF-ODE IS Cal (32) [ESS]** |
|---|---:|---:|---:|---:|---:|---:|
| 2 cars ∧ ELEP≥$200/mo ∧ Married (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`) | 146278 | 96285 (34.18%) | 110379 (24.54%) [3429] | 135935 (7.07%) [4011] | 77409 (47.08%) [10.9] | 106105 (27.46%) [12.2] |
| CA: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_06 ∧ ...`) | 14829 | 8817 (40.54%) | 10970 (26.02%) [582] | 14972 (0.97%) [739] | 20488 (38.16%) [2.9] | 27912 (88.23%) [3.0] |
| TX: 2 cars ∧ ELEP≥$200/mo ∧ Married (`STATE_48 ∧ ...`) | 17649 | 9940 (43.68%) | 11899 (32.58%) [731] | 14344 (18.72%) [847] | 11157 (36.79%) [8.1] | 13662 (22.59%) [10.3] |
| Own w/ mortgage (`TEN_1`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 85055 | 55417 (34.85%) | 59899 (29.58%) [1963] | 75816 (10.86%) [2369] | 44620 (47.54%) [5.5] | 58351 (31.40%) [6.9] |
| Electric heat (`HFL_3`) ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 61628 | 35972 (41.63%) | 44950 (27.06%) [2357] | 57092 (7.36%) [2809] | 60959 (1.09%) [11.8] | 69282 (12.42%) [12.0] |
| HH Income ≥$100k ∧ 2 cars ∧ ELEP≥$200 ∧ Married | 87445 | 28594 (67.30%) | 65641 (24.93%) [2110] | 79686 (8.87%) [2433] | 35994 (58.84%) [4.9] | 58255 (33.38%) [7.0] |
| SUM(ELEP $/mo) for 2 cars ∧ ELEP≥$200 ∧ Married | $44.19M | $40.71M (7.88%) | $33.51M (24.16%) [3429] | $44.20M (0.03%) [4011] | $41.22M (6.72%) [11.2] | $52.21M (18.14%) [11.9] |
| SUM(HINCP $/yr) for 2 cars ∧ ELEP≥$200 ∧ Married | $21.00B | $15.22B (27.52%) | $15.45B (26.42%) [3429] | $18.79B (10.51%) [4011] | $16.25B (22.60%) [7.8] | $18.97B (9.63%) [9.5] |

**`GROUP BY STATE` (`VEH_2 ∧ ELEP_ge_200 ∧ MAR_1`, 51 states, ~3.3 ms):** Baseline T5A-SMC MAE = `1449.7 HHs` -> **T5A-v2 Uncal MAE = `793.1 HHs`** (sum gap `1.39e-17`), **T5A-v2 Cal MAE = `383.6 HHs`** (sum gap `1.39e-17`).

## Rare-Query Stress Test (Direct 16k Rao-Blackwellized vs Tempered FB-DMH SMC vs PF-ODE IS)

Note: Rao-Blackwellization over smooth conditional probabilities `P_psi(E | z)` lifts ESS dramatically on moderate rare events (e.g., `CA PUMA_00700` has `125 HHs` = `1.5` naive raw hits in 16k samples, yet Rao-Blackwellized `ESS = 673.5`). Queries with `ESS < 32` trigger FB-DMH SMC automatically (`auto`); queries with `ESS ≥ 32` are also cross-checked with forced FB-DMH (`forced`, `ess_rejuv_threshold = 1e9`).

| Rare Query | True | Direct 16k Cal [ESS] | FB-DMH Mode | **Tempered FB-DMH Cal (3-seed mean ± std)** | PF-ODE IS Cal (32) [ESS] | FB-DMH Latency (ms) |
|---|---:|---:|---|---:|---:|---:|
| CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 125 | 36.3 (71.0%) [673.5] | forced cross-check | 38.1 (69.5%) (±7.2) | 74.4 (40.5%) [4.2] | 92.0 |
| TX PUMA_00100 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | 138 | 137.9 (0.1%) [576.7] | forced cross-check | 153.6 (11.3%) (±50.7) | 138.3 (0.2%) [4.4] | 79.2 |
| SUM(HINCP $/yr) for CA PUMA_00700 ∧ VEH_2 ∧ ELEP≥$200 ∧ MAR_1 | $13.55M | $4.32M (68.1%) [673.5] | forced cross-check | $3.24M (76.1%) (±$0.52M) | $9.57M (29.4%) [4.2] | 108.9 |
| CA ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ VEH_4 ∧ TEN_1 | 265 | 194.9 (26.5%) [29.0] | **auto** (`ESS<32`) | 198.5 (25.1%) (±3.8) | 542.2 (104.6%) [1.0] | 33.7 |
| HI (`STATE_15`) ∧ VALP≥$1M ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 80 | 73.2 (8.5%) [21.2] | **auto** (`ESS<32`) | 73.1 (8.6%) (±3.9) | 0.1 (99.9%) [1.3] | 42.3 |
| AK (`STATE_02`) ∧ VEH_3 ∧ ELEP≥$400 ∧ HINCP≥$200k ∧ MAR_1 | 7 | 9.4 (34.4%) [47.9] | forced cross-check | 5.1 (27.5%) (±3.7) | 3.8 (45.9%) [1.0] | 105.4 |

## Conditional Synthetic Household Audit (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`, 500 Samples vs 14829 True HHs)

- Structural native-encoding validity: **100.00%** (`500/500`); exact predicate satisfaction: **100.00%** (`500/500`).

| Continuous Target | Ground-Truth Mean / Median | T5A-v2 Mean / Median | Ground-Truth Cap Hit% | T5A-v2 Cap Hit% |
|---|---:|---:|---:|---:|
| `HINCP` ($/yr, cap $350k) | $173967 / $151000 | $158218 / $134826 | 14.9% | 10.6% |
| `ELEP` ($/mo, cap $600) | $335.3 / $300.0 | $330.2 / $279.8 | 9.7% | 11.0% |
| `VALP` ($, cap $1.5M) | $739318 / $720000 | $657631 / $600853 | 19.8% | 8.4% |

### Sample Conditional CA Households (`STATE=06 ∧ VEH=2 ∧ ELEP≥$200/mo ∧ MAR=1`)

- **Tier 5A-v2 #0:** STATE=06, VEH=2, MAR=1, TEN=3, HFL=3, AGEP=72_to_76, ELEP=$205, HINCP=$52142, VALP=0/NA
- **Tier 5A-v2 #1:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=66_to_69, ELEP=$281, HINCP=$119450, VALP=$1265146
- **Tier 5A-v2 #2:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=72_to_76, ELEP=$272, HINCP=$123665, VALP=$1075976
- **Tier 5A-v2 #3:** STATE=06, VEH=2, MAR=1, TEN=2, HFL=1, AGEP=56_to_59, ELEP=$215, HINCP=$290645, VALP=$983764
- **Tier 5A-v2 #4:** STATE=06, VEH=2, MAR=1, TEN=3, HFL=3, AGEP=30_to_34, ELEP=$256, HINCP=$56430, VALP=0/NA
