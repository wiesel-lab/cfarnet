#!/usr/bin/env bash
# Train, evaluate, and plot all 3 experiments, then run the speed benchmark.
#
# Usage:
#   ./run_all.sh          # paper-scale settings (slow, especially on CPU)
#   ./run_all.sh --quick  # fast smoke-test settings (verifies the pipeline runs)
set -euo pipefail
cd "$(dirname "$0")"

QUICK_FLAG=""
if [[ "${1:-}" == "--quick" ]]; then
  QUICK_FLAG="--quick"
fi

for exp in exp1_uncorrelated_noise exp2_correlated_noise exp3_secondary_data; do
  echo "=== $exp: train ==="
  python3 "$exp/train.py" $QUICK_FLAG
  echo "=== $exp: evaluate ==="
  python3 "$exp/evaluate.py" $QUICK_FLAG
  echo "=== $exp: plot ==="
  python3 "$exp/plot.py" $QUICK_FLAG
done

echo "=== speed benchmark (Experiment 1) ==="
python3 speed_benchmark.py $QUICK_FLAG

echo
echo "All done. Figures are under results/*/figures/, tables were printed above."
