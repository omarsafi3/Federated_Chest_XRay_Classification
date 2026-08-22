#!/usr/bin/env bash
set -euo pipefail

strategy="${1:?Usage: run_federated.sh STRATEGY SEED DATA_ROOT OUTPUT_ROOT}"
seed="${2:?Usage: run_federated.sh STRATEGY SEED DATA_ROOT OUTPUT_ROOT}"
data_root="${3:?Usage: run_federated.sh STRATEGY SEED DATA_ROOT OUTPUT_ROOT}"
output_root="${4:?Usage: run_federated.sh STRATEGY SEED DATA_ROOT OUTPUT_ROOT}"
partition_name="${5:-}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"
python_bin="${PYTHON_BIN:-python3}"

if [[ -z "$partition_name" ]]; then
  echo "A partition name is required (for example iid_seed_42)" >&2
  exit 2
fi
data_root="$data_root/$partition_name"

case "$strategy" in
  fedavg|inverse_val_loss) ;;
  *) echo "Strategy must be fedavg or inverse_val_loss" >&2; exit 2 ;;
esac

run_dir="$output_root/$partition_name/federated/$strategy/seed_$seed"
shared_dir="$output_root/shared_initialization"
mkdir -p "$run_dir" "$shared_dir"
if [[ -e "$run_dir/round_metrics.csv" ]]; then
  echo "Refusing to append to an existing run: $run_dir" >&2
  exit 3
fi

export PYTHONHASHSEED="$seed"
export TF_DETERMINISTIC_OPS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true

server_pid=""
client_pids=()

cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
  fi
  for pid in "${client_pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

"$python_bin" fl_server.py \
  --strategy "$strategy" \
  --data-root "$data_root" \
  --results-dir "$run_dir" \
  --shared-artifacts-dir "$shared_dir" \
  --seed "$seed" \
  --rounds "${ROUNDS:-10}" \
  --min-clients 4 \
  --batch-size "${BATCH_SIZE:-8}" \
  --learning-rate "${LEARNING_RATE:-0.0001}" \
  >"$run_dir/server.log" 2>&1 &
server_pid=$!

"$python_bin" - <<'PY'
import socket
import time

deadline = time.time() + 120
while time.time() < deadline:
    try:
        with socket.create_connection(("127.0.0.1", 8080), timeout=2):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("Flower server did not open port 8080 within 120 seconds")
PY

for client_id in 0 1 2 3; do
  "$python_bin" fl_client.py \
    --client-id "$client_id" \
    --data-root "$data_root" \
    --results-dir "$run_dir" \
    --server-address "127.0.0.1:8080" \
    --seed "$seed" \
    --batch-size "${BATCH_SIZE:-8}" \
    --local-epochs "${LOCAL_EPOCHS:-10}" \
    --learning-rate "${LEARNING_RATE:-0.0001}" \
    >"$run_dir/client_$client_id.log" 2>&1 &
  client_pids+=("$!")
done

wait "$server_pid"
server_pid=""
for pid in "${client_pids[@]}"; do
  wait "$pid"
done
client_pids=()
trap - EXIT INT TERM
