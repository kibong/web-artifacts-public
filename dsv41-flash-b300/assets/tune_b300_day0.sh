#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 (763B) — 8x HGX B300 (SM103, 288 GiB) Day-0 Auto-Calibration Script
# Prewarms SM103 local NVMe JIT/AutoTuner caches, runs verify_dsv41.py (smoke + accuracy),
# and sweeps RESERVED_SMS in {4,6,8} & DSPARK_BLOCK_SIZE in {3,4,5} on PROFILE=reasoning.
#
# Usage:
#   MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 ./tune_b300_day0.sh
# Optional:
#   CACHE_DIR=/local/scratch/dsv41_opt_sm103 OUT_DIR=./b300_day0_results ROUTER_PORT=30000
#   RES_SWEEP="4 6 8" BLOCK_SWEEP="3 4 5" BENCH_SCRIPT=/path/to/bench_dsv41.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-/path/to/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-/local/scratch/dsv41_opt_sm103}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/b300_day0_results}"
ROUTER_PORT="${ROUTER_PORT:-30000}"
ADMIN_API_KEY="${ADMIN_API_KEY:-changeme}"
RES_SWEEP="${RES_SWEEP:-4 6 8}"
BLOCK_SWEEP="${BLOCK_SWEEP:-3 4 5}"
BENCH_SCRIPT="${BENCH_SCRIPT:-}"
UV_LINK_MODE=copy
export UV_LINK_MODE

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

SERVER_PID=""
stop_server() {
  if [[ -n "${SERVER_PID}" && "${SERVER_PID}" =~ ^[0-9]+$ && "${SERVER_PID}" -gt 1 ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
  fi
  # Wait up to 30s for B300 MegaMoE symmetric memory teardown (<512 MiB/GPU)
  for _ in $(seq 1 15); do
    max_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -n1 || echo 0)
    if [[ "${max_mem:-0}" -lt 512 ]]; then
      break
    fi
    sleep 2
  done
}
trap stop_server EXIT INT TERM

echo "=== [Stage 0] B300 (SM103) Pre-Flight Check ==="
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used --format=csv
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: MODEL_DIR=${MODEL_DIR} does not exist. Export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214" >&2
  exit 2
fi
if [[ ! -x "${SCRIPT_DIR}/launch_dsv41_b300_sm103.sh" ]]; then
  chmod +x "${SCRIPT_DIR}/launch_dsv41_b300_sm103.sh"
fi

run_cell() {
  local tag="$1" res="$2" blk="$3" do_acc="${4:-0}"
  stop_server
  echo ""
  echo "=== [Cell: ${tag}] PROFILE=reasoning RESERVED_SMS=${res} DSPARK_BLOCK_SIZE=${blk} ==="
  PROFILE=reasoning MODEL_DIR="${MODEL_DIR}" CACHE_DIR="${CACHE_DIR}" \
    ROUTER_PORT="${ROUTER_PORT}" ADMIN_API_KEY="${ADMIN_API_KEY}" \
    RESERVED_SMS="${res}" DSPARK_BLOCK_SIZE="${blk}" \
    "${SCRIPT_DIR}/launch_dsv41_b300_sm103.sh" > "${OUT_DIR}/${tag}_server.log" 2>&1 &
  SERVER_PID=$!

  local ready=0
  for _ in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 3
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "ERROR: Server failed to become healthy for ${tag}. Check ${OUT_DIR}/${tag}_server.log" >&2
    stop_server
    exit 1
  fi

  python3 "${SCRIPT_DIR}/verify_dsv41.py" --mode smoke \
    --url "http://127.0.0.1:${ROUTER_PORT}" --metrics-url "http://127.0.0.1:30100" \
    | tee "${OUT_DIR}/${tag}_smoke.txt"

  if [[ "${do_acc}" -eq 1 ]]; then
    python3 "${SCRIPT_DIR}/verify_dsv41.py" --mode accuracy \
      --url "http://127.0.0.1:${ROUTER_PORT}" --metrics-url "http://127.0.0.1:30100" \
      | tee "${OUT_DIR}/${tag}_accuracy.txt"
  fi

  if [[ -n "${BENCH_SCRIPT}" && -f "${BENCH_SCRIPT}" ]]; then
    python3 "${BENCH_SCRIPT}" --suite reasoning \
      --url "http://127.0.0.1:${ROUTER_PORT}" --metrics-url "http://127.0.0.1:30100" \
      --gpus 8 --flush-cache --admin-api-key "${ADMIN_API_KEY}" --run-tag "${tag}" \
      --out-json "${OUT_DIR}/${tag}_reasoning.json" --out-md "${OUT_DIR}/${tag}_reasoning.md"
  else
    python3 "${SCRIPT_DIR}/verify_dsv41.py" --mode bulk \
      --url "http://127.0.0.1:${ROUTER_PORT}" --metrics-url "http://127.0.0.1:30100" \
      | tee "${OUT_DIR}/${tag}_bulk.txt"
  fi
  stop_server
}

echo "=== [Stage 1] Prewarm SM103 Cache + Accuracy Gate (res=4, block=4) ==="
run_cell "b300_res4_b4" 4 4 1

echo "=== [Stage 2] Sweep RESERVED_SMS in {${RES_SWEEP}} (block=4) ==="
for r in ${RES_SWEEP}; do
  [[ "${r}" == "4" ]] && continue
  run_cell "b300_res${r}_b4" "${r}" 4 0
done

echo "=== [Stage 3] Sweep DSPARK_BLOCK_SIZE in {${BLOCK_SWEEP}} (res=4) ==="
for b in ${BLOCK_SWEEP}; do
  [[ "${b}" == "4" ]] && continue
  run_cell "b300_res4_b${b}" 4 "${b}" 0
done

echo ""
echo "=== B300 Day-0 Calibration Complete! Results saved under: ${OUT_DIR} ==="
ls -lh "${OUT_DIR}"
