#!/usr/bin/env bash
set -euo pipefail

partitions_root="${1:?Usage: smoke_test.sh PARTITIONS_ROOT OUTPUT_ROOT}"
output_root="${2:?Usage: smoke_test.sh PARTITIONS_ROOT OUTPUT_ROOT}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"
python_bin="${PYTHON_BIN:-python3}"

export ROUNDS=1
export LOCAL_EPOCHS=1
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LEARNING_RATE="${LEARNING_RATE:-0.0001}"

partition="iid_seed_42"
seed=42

"$python_bin" centralized.py \
  --data-root "$partitions_root/$partition" \
  --results-dir "$output_root/smoke/$partition/centralized/seed_$seed" \
  --shared-artifacts-dir "$output_root/smoke/$partition/shared_initialization" \
  --seed "$seed" \
  --rounds 1 \
  --local-epochs 1 \
  --batch-size "$BATCH_SIZE" \
  --learning-rate "$LEARNING_RATE"

bash run_federated.sh fedavg "$seed" "$partitions_root" "$output_root/smoke" "$partition"
bash run_federated.sh inverse_val_loss "$seed" "$partitions_root" "$output_root/smoke" "$partition"

"$python_bin" summarize_results.py --results-root "$output_root/smoke/$partition"
echo "Smoke test complete: $output_root/smoke/$partition"
