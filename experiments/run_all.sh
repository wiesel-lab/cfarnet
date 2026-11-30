#!/usr/bin/env bash
# Trains, evaluates and reproduces every figure and table.
#   bash experiments/run_all.sh           full-scale settings (use a GPU)
#   bash experiments/run_all.sh --quick   smoke test, under a minute on a CPU
set -euo pipefail
cd "$(dirname "$0")/.."

for k in 1 2 3; do
  python experiments/train.py --experiment $k "$@"
  python experiments/evaluate.py --experiment $k "$@"
done
for script in figure1 figure2 figure3 table1 table2 table3 table_a4; do
  python experiments/$script.py "$@"
done
