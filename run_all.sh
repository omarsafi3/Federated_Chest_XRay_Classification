#!/usr/bin/env bash
set -euo pipefail

data_root="${1:?Usage: run_all.sh PARTITIONS_ROOT OUTPUT_ROOT}"
output_root="${2:?Usage: run_all.sh DATA_ROOT OUTPUT_ROOT}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"
python_bin="${PYTHON_BIN:-python3}"

mkdir -p "$output_root"

seeds=(42 123 2025)
partitions=(iid_seed_42 dirichlet_a0p5_seed_42)
for partition in "${partitions[@]}"; do
  partition_root="$data_root/$partition"
  "$python_bin" validate_dataset.py \
    --data-root "$partition_root" \
    --output-dir "$output_root/$partition/dataset_audit" \
    --expected-test 1705

  for seed in "${seeds[@]}"; do
    "$python_bin" centralized.py \
      --data-root "$partition_root" \
      --results-dir "$output_root/$partition/centralized/seed_$seed" \
      --shared-artifacts-dir "$output_root/$partition/shared_initialization" \
      --seed "$seed" \
      --rounds "${ROUNDS:-10}" \
      --local-epochs "${LOCAL_EPOCHS:-10}" \
      --batch-size "${BATCH_SIZE:-8}" \
      --learning-rate "${LEARNING_RATE:-0.0001}"

    bash run_federated.sh fedavg "$seed" "$data_root" "$output_root" "$partition"
    bash run_federated.sh inverse_val_loss "$seed" "$data_root" "$output_root" "$partition"
  done

  "$python_bin" summarize_results.py --results-root "$output_root/$partition"
done

"$python_bin" summarize_results.py --results-root "$output_root" --recursive
"$python_bin" analyze_convergence.py --results-root "$output_root" --fraction-of-best 0.95
