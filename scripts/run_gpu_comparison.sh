#!/usr/bin/env bash
# Run the MPPI CPU-vs-GPU comparison and save figures to results/gpu/.
#
#   scripts/run_gpu_comparison.sh                # defaults
#   scripts/run_gpu_comparison.sh --duration 20  # any flag is passed through
set -o pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO/src"
exec python3.10 mppi_gpu_comparison.py "$@"
