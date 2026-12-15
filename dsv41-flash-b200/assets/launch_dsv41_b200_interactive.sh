#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 (763B) — 8x HGX B200 (SM100) Interactive Ultra-Low-Latency Champion
# Topology: 2x (TP4 · EP4) NUMA-aligned (GPU 0-3 + 4-7) + TRT-LLM-Gen Attn + P2 BLOCK_N=32 + P3 NVLS + CPU THP Engram
# Container: lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d + dsv41_b200_b300_opt.patch
set -euo pipefail
ulimit -n 65536 || true

MODEL_DIR="${MODEL_DIR:-/path/to/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-/local/scratch/dsv41_opt}"
ROUTER_PORT="${ROUTER_PORT:-30000}"
P0="${P0:-30100}"
P1="${P1:-30101}"
ADMIN_API_KEY="${ADMIN_API_KEY:-changeme}"
HOST="${HOST:-0.0.0.0}"
DSPARK_BLOCK_SIZE="${DSPARK_BLOCK_SIZE:-7}"

mkdir -p "${CACHE_DIR}"/{triton,flashinfer,inductor,cuda,tvm,tilelang,xdg,home,tmp}
export HOME="${CACHE_DIR}/home"
export XDG_CACHE_HOME="${CACHE_DIR}/xdg"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export FLASHINFER_WORKSPACE_BASE="${CACHE_DIR}/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export CUDA_CACHE_PATH="${CACHE_DIR}/cuda"
export TVM_FFI_CACHE_DIR="${CACHE_DIR}/tvm"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"
export TMPDIR="${CACHE_DIR}/tmp"
export UV_LINK_MODE=copy
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"

export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_USE_CUDA_MXFP4_DECODE_MOE=1
export SGLANG_CUDA_MXFP4_BLOCK_N_THRESHOLD=32   # Exact B200 148-SM concave optimum across {0,16,32,64}
export SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=32768
export SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=0      # GUARDRAIL: NEVER set 1
export SGLANG_OPT_USE_FLASHINFER_MHC=1
export SGLANG_OPT_DSV4_INDEXER_TP_SHARD=1
export SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET=1
export SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1
export SGLANG_OPT_ENGRAM_EXTEND_HASH=1
export SGLANG_DSV41_PREFILL_COALESCE=1
export SGLANG_DSV41_PREFILL_COALESCE_MIN_RUNNING=16

PIDS=()
_CLEANED=0
cleanup() {
  [[ "${_CLEANED}" -eq 1 ]] && return 0
  _CLEANED=1
  for p in "${PIDS[@]:-}"; do
    [[ "${p}" =~ ^[0-9]+$ && "${p}" -gt 1 ]] && kill "${p}" 2>/dev/null || true
  done
  for p in "${PIDS[@]:-}"; do
    [[ "${p}" =~ ^[0-9]+$ && "${p}" -gt 1 ]] && wait "${p}" 2>/dev/null || true
  done
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

launch_replica() {
  local gpus="$1" port="$2" kv_port="$3" dist_port="$4"
  CUDA_VISIBLE_DEVICES="${gpus}" python3 -m sglang.launch_server \
    --model-path "${MODEL_DIR}" \
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --trust-remote-code \
    --host "${HOST}" --port "${port}" --dist-init-addr "127.0.0.1:${dist_port}" \
    --tp-size 4 --ep-size 4 \
    --dsv4-attn-backend trtllm \
    --enable-nccl-nvls --lm-head-vp-size 4 \
    --dsa-topk-backend flashinfer \
    --engram-config '{"placement":"cpu"}' \
    --mem-fraction-static 0.80 \
    --cuda-graph-max-bs-decode 128 \
    --kv-events-config "{\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:${kv_port}\"}" \
    --load-publish-endpoint auto \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "${MODEL_DIR}" \
    --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE}" \
    --admin-api-key "${ADMIN_API_KEY}" \
    --enable-metrics &
  PIDS+=("$!")
}

launch_replica "0,1,2,3" "${P0}" 5557 20100
launch_replica "4,5,6,7" "${P1}" 5600 20101

until curl -fsS "http://127.0.0.1:${P0}/health" >/dev/null 2>&1 && curl -fsS "http://127.0.0.1:${P1}/health" >/dev/null 2>&1; do
  sleep 2
done

sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" \
  --worker-urls "http://127.0.0.1:${P0}" "http://127.0.0.1:${P1}" \
  --policy cache_aware \
  --cache-affinity-min-matched-tokens 512 \
  --tokenizer-l1-cache-mb 512 \
  --tokenizer-path "${MODEL_DIR}/tokenizer.json" \
  --shutdown-drain-secs 0 &
FG_PID=$!
PIDS+=("${FG_PID}")
wait "${FG_PID}"
