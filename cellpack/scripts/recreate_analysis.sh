#!/usr/bin/env bash
# End-to-end reproduction script for CellPack (Tiers 1 through 6C + Stan ICAR/BYM2 geography).
#
# Usage:
#   ./scripts/recreate_analysis.sh --tests-only       # Synthetic fixtures + 56 Rust release tests
#   ./scripts/recreate_analysis.sh --benchmarks-only  # Run Rust benchmarks against existing data/ & out/ checkpoints
#   ./scripts/recreate_analysis.sh --train-only       # Ingest PUMS (if needed) + train Tier 5-Unified & Tier 6 models
#   ./scripts/recreate_analysis.sh --all              # Full pipeline: ingest -> train -> tests -> all benchmarks
#
# Prerequisites:
#   - Rust toolchain (stable, tested on macOS ARM64 / Apple Silicon NEON)
#   - uv + Python 3.11+ with Apple Silicon MLX (configured in python/dae_train/pyproject.toml)
#   - Raw U.S. Census 2023 1-Year ACS PUMS archives placed in data/csv_pus.zip and data/csv_hus.zip:
#       https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pus.zip
#       https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_hus.zip
#     (Not needed if data/acs_pums_households.cpkbin already exists.)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY_DIR="${ROOT_DIR}/python/dae_train"
DATA_BIN="${ROOT_DIR}/data/acs_pums_households.cpkbin"

MODE="${1:---all}"

run_ingest() {
    if [[ -f "${DATA_BIN}" ]]; then
        echo "[recreate] Found existing ${DATA_BIN}; skipping ingestion."
        return
    fi
    if [[ ! -f "${ROOT_DIR}/data/csv_pus.zip" || ! -f "${ROOT_DIR}/data/csv_hus.zip" ]]; then
        echo "[recreate] ERROR: Missing data/csv_pus.zip or data/csv_hus.zip." >&2
        echo "  Download 2023 1-Year ACS PUMS from:" >&2
        echo "    https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pus.zip" >&2
        echo "    https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_hus.zip" >&2
        exit 1
    fi
    echo "[recreate] Ingesting joined ACS PUMS households -> ${DATA_BIN}..."
    (cd "${ROOT_DIR}" && cargo run --release -- ingest-pums \
        --zip "${ROOT_DIR}/data/csv_pus.zip" \
        --hus-zip "${ROOT_DIR}/data/csv_hus.zip" \
        --out "${DATA_BIN}" \
        --max-rows 1500000 \
        --min-cols 1024)
}

run_py_sync() {
    echo "[recreate] Syncing Python MLX environment in ${PY_DIR}..."
    (cd "${PY_DIR}" && uv sync)
}

run_synth_and_tests() {
    run_py_sync
    echo "[recreate] Generating synthetic Tier 6 & CTF 1-step flow Python-to-Rust parity fixtures..."
    (cd "${PY_DIR}" && uv run python train_tier6.py \
        --mode synth \
        --out-dir "${ROOT_DIR}/out/tier6_synth_fixture")
    (cd "${PY_DIR}" && uv run python train_tier6_cvflow.py \
        --mode synth \
        --out-dir "${ROOT_DIR}/out/tier6_synth_fixture")

    echo "[recreate] Running Python Helmert prototype and synthetic verification checks..."
    (cd "${PY_DIR}" && uv run python verify_synthetic.py)
    (cd "${PY_DIR}" && uv run python proto_helmert_tensor.py)

    echo "[recreate] Running full Rust release test suite (56 tests across 19 suites)..."
    (cd "${ROOT_DIR}" && cargo test --release)
}

run_train() {
    run_ingest
    run_py_sync

    echo "[recreate] Training Tier 5-Unified Diffusion Encoder (fast_skip_1layer, D_Z=64, gamma=0.065)..."
    (cd "${PY_DIR}" && uv run python train.py \
        --data "${DATA_BIN}" \
        --full \
        --trunk-kind fast_skip_1layer \
        --latent-dim 64 \
        --dec-hidden 64 \
        --enc-width 384 \
        --gamma 0.065 \
        --train-steps 3500 \
        --refine-steps 3000 \
        --batch-size 512 \
        --draws 2 \
        --encode-langevin 3 \
        --ema-decay 0.995 \
        --seed 202612 \
        --out-dir "${ROOT_DIR}/out/tier5_unified")

    echo "[recreate] Training Tier 6A (Direct R=2048), Tier 6A-k500 (w_r*N>=500), and Tier 6B (Neural Flow)..."
    (cd "${PY_DIR}" && uv run python train_tier6.py \
        --data "${DATA_BIN}" \
        --mode all_full \
        --rank 2048 \
        --steps 3000 \
        --batch-size 768 \
        --flow-width 320 \
        --flow-depth 3 \
        --dec-hidden 128 \
        --seed 202612 \
        --out-dir "${ROOT_DIR}/out")

    echo "[recreate] Training Tier 6B-CV Coarse-to-Fine 1-Step Flow (K=512 pure-state, k_min=500)..."
    (cd "${PY_DIR}" && uv run python train_tier6_cvflow.py \
        --data "${DATA_BIN}" \
        --mode full \
        --num-protos 512 \
        --k-min 500 \
        --steps 3200 \
        --seed 202612 \
        --out-dir "${ROOT_DIR}/out/tier6_ctf_flow_v2")

    echo "[recreate] Running Stan Helmert held-out ablation scripts..."
    (cd "${PY_DIR}" && uv run python proto_helmert_ablation.py)
    (cd "${PY_DIR}" && uv run python proto_helmert_full_check.py)
}

run_benchmarks() {
    if [[ ! -f "${DATA_BIN}" ]]; then
        echo "[recreate] ERROR: Missing ${DATA_BIN}. Run with --train-only or --all first." >&2
        exit 1
    fi
    echo "[recreate] Running Tier 1-3B GP benchmark -> out/gp_cell_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example gp_cell_bench)

    echo "[recreate] Running Tier 4 masked-diffusion cell benchmark -> out/diffusion_cell_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example diffusion_cell_bench)

    echo "[recreate] Running Tier 5-Unified benchmark -> out/tier5_unified_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example tier5_unified_bench)

    echo "[recreate] Running Tier 6A/6B benchmark -> out/tier6_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example tier6_bench)

    echo "[recreate] Running CV-inspired flow super-resolution & 1-step CTF flow benchmark -> out/flow_superres_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example flow_superres_bench -- --ctf "${ROOT_DIR}/out/tier6_ctf_flow_v2/model.cpkt6" --audit)

    echo "[recreate] Running Tier 6C + Tier 6C-CVFlow + Stan BYM2/ICAR full benchmark -> out/tier6c_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example tier6c_bench)

    echo "[recreate] Running Tier 6C rare-slice BYM2/ICAR ablation (--diag-rare)..."
    (cd "${ROOT_DIR}" && cargo run --release --example tier6c_bench -- --diag-rare)

    echo "[recreate] Running Path C synthetic-bias & small-cell audit -> out/synth_bias_audit.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example synth_bias_audit)

    echo "[recreate] Running Path B (BayesSeq) vs Tier 6 benchmark & posterior UQ calibration -> out/bayes_seq_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example bayes_seq_bench)

    echo "[recreate] Running Provably DP Tier 6C (k_min >= 50) frontier benchmark -> out/dp_tier6c_bench.md..."
    (cd "${ROOT_DIR}" && cargo run --release --example dp_tier6c_bench)

    echo "[recreate] Done. Fresh reports written to ${ROOT_DIR}/out/*.md"
}

case "${MODE}" in
    --tests-only)
        run_synth_and_tests
        ;;
    --train-only)
        run_train
        ;;
    --benchmarks-only)
        run_benchmarks
        ;;
    --all)
        run_train
        run_synth_and_tests
        run_benchmarks
        ;;
    *)
        echo "Unknown mode: ${MODE}" >&2
        echo "Usage: $0 [--tests-only | --train-only | --benchmarks-only | --all]" >&2
        exit 1
        ;;
esac
