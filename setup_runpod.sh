#!/usr/bin/env bash
set -euo pipefail

source_central="${1:?Usage: setup_runpod.sh SOURCE_CENTRAL WORK_ROOT}"
work_root="${2:?Usage: setup_runpod.sh SOURCE_CENTRAL WORK_ROOT}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"
python_bin="${PYTHON_BIN:-python3}"

partitions_root="$work_root/partitions"
results_root="$work_root/results"
mkdir -p "$work_root" "$results_root"

"$python_bin" prepare_partitions.py \
  --source-central "$source_central" \
  --output-root "$partitions_root" \
  --seed 42 \
  --num-clients 4 \
  --dirichlet-alpha 0.5 \
  --min-per-class 5 \
  --link-mode symlink \
  --force

for partition in iid_seed_42 dirichlet_a0p5_seed_42; do
  "$python_bin" validate_dataset.py \
    --data-root "$partitions_root/$partition" \
    --output-dir "$results_root/$partition/dataset_audit" \
    --expected-test 1705
done

echo "RunPod setup complete."
echo "Partitions: $partitions_root"
echo "Results:    $results_root"
echo "Next smoke test: bash smoke_test.sh $partitions_root $results_root"
echo "Full matrix:     bash run_all.sh $partitions_root $results_root"
