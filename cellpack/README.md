# CellPack

Summary-only compression, exact SQL aggregation (`COUNT`, `SUM`, `AVG`, `GROUP BY`), and native-encoding generative modeling for wide mixed-type tabular datasets (benchmarked on `1,343,045 × 1,351` U.S. Census ACS PUMS households).

- **Full method comparison & results:** [docs/SUMMARY.md](docs/SUMMARY.md)
- **Provably Differentially Private Tier 6C (`DP-Tier6C`, `k_min >= 50`):** [docs/benchmarks/dp_tier6c_bench.md](docs/benchmarks/dp_tier6c_bench.md)
- **Path B Bayesian sequential synthesizer vs. Tier 6:** [docs/benchmarks/bayes_seq_bench.md](docs/benchmarks/bayes_seq_bench.md)
- **CV-inspired flow-bank super-resolution & 1-step CTF flow:** [docs/benchmarks/flow_superres_bench.md](docs/benchmarks/flow_superres_bench.md)
- **Path C synthetic-bias & small-cell audit:** [docs/benchmarks/synth_bias_audit.md](docs/benchmarks/synth_bias_audit.md)
- **Archived benchmark tables:** [docs/benchmarks/](docs/benchmarks/)
- **End-to-end reproduction script:** [scripts/recreate_analysis.sh](scripts/recreate_analysis.sh)
- **Theory monograph:** [docs/theory_monograph.md](docs/theory_monograph.md)

## Quick Start

```bash
# Run all 56 release tests across 19 test suites
cd cellpack
cargo test --release

# Recreate benchmarks using existing checkpoints in out/ (or run --all to train from scratch)
./scripts/recreate_analysis.sh --benchmarks-only
```

For full training from raw ACS PUMS archives (`data/csv_pus.zip` and `data/csv_hus.zip`) on Apple Silicon MLX:

```bash
./scripts/recreate_analysis.sh --all
```
