#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 (763B) — 8x HGX B200 (SM100) Throughput / Agentic / Ultra-Long Champion
# Topology: 1x DP8 · ATTN-DP8 · EP8 + flashmla_mega + MegaMoE (RESERVED_SMS=4) + P1 Coalescer + sgl-router L1 Cache
# Container: lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d (CUDA 13.4.1, FlashInfer 0.7.7, DeepGEMM 0.3.0)
# Prerequisite: git -C /sgl-workspace/sglang apply dsv41_b200_b300_opt.patch
set -euo pipefail
ulimit -n 65536 || true

MODEL_DIR="${MODEL_DIR:-/path/to/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-/local/scratch/dsv41_opt}"
ROUTER_PORT="${ROUTER_PORT:-30000}"
WORKER_PORT="${WORKER_PORT:-30100}"
ADMIN_API_KEY="${ADMIN_API_KEY:-changeme}"
HOST="${HOST:-0.0.0.0}"

# Use DSPARK_BLOCK_SIZE=4 for Agentic/Mixed/Ultra-Scale/Reasoning overall optimum, or 5 for cold Bulk/Longctx peak
DSPARK_BLOCK_SIZE="${DSPARK_BLOCK_SIZE:-4}"
RESERVED_SMS="${RESERVED_SMS:-4}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-1024}"
TOKENIZER_WORKERS="${TOKENIZER_WORKERS:-8}"
DETOKENIZER_WORKERS="${DETOKENIZER_WORKERS:-8}"
BATCH_NOTIFY_SIZE="${BATCH_NOTIFY_SIZE:-64}"
STREAM_INTERVAL="${STREAM_INTERVAL:-1}"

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

# Core Blackwell SM100 Optimizations (lossless verified on real weights)
export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE=1
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${RESERVED_SMS}"   # Exact B200 148-SM concave optimum across {0,2,4,8}
export SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=0   # GUARDRAIL: NEVER set 1 (1.9s runtime JIT freeze)
export SGLANG_OPT_USE_FLASHINFER_MHC=1
export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1
export SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET=1
export SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1
export SGLANG_OPT_ENGRAM_EXTEND_HASH=1

# P1 Saturation-Aware Prefill Coalescer (0ms bypass at low concurrency; coalesces Agentic delta prefills)
export SGLANG_DSV41_PREFILL_COALESCE="${SGLANG_DSV41_PREFILL_COALESCE:-1}"
export SGLANG_DSV41_PREFILL_COALESCE_MIN_RUNNING="${SGLANG_DSV41_PREFILL_COALESCE_MIN_RUNNING:-4}"
export SGLANG_DSV41_PREFILL_COALESCE_MIN_TOK="${SGLANG_DSV41_PREFILL_COALESCE_MIN_TOK:-6144}"
export SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES="${SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES:-30}"
export SGLANG_DSV41_PREFILL_COALESCE_MIXED_MAX_PASSES="${SGLANG_DSV41_PREFILL_COALESCE_MIXED_MAX_PASSES:-25}"
export SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES_HIGH="${SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES_HIGH:-12}"
export SGLANG_DSV41_PREFILL_COALESCE_MAX_DELAY_MS="${SGLANG_DSV41_PREFILL_COALESCE_MAX_DELAY_MS:-350}"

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

(
  until curl -fsS "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null 2>&1; do sleep 2; done
  exec sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" \
    --worker-urls "http://127.0.0.1:${WORKER_PORT}" \
    --dp-aware --policy cache_aware \
    --dp-rank-policy least_tokens \
    --cache-affinity-min-matched-tokens 512 \
    --tokenizer-l1-cache-mb 512 \
    --tokenizer-path "${MODEL_DIR}/tokenizer.json" \
    --shutdown-drain-secs 0
) &
PIDS+=("$!")

python3 -m sglang.launch_server \
  --model-path "${MODEL_DIR}" \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code \
  --host "${HOST}" --port "${WORKER_PORT}" \
  --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
  --enable-dp-attention-local-control-broadcast \
  --tokenizer-worker-num "${TOKENIZER_WORKERS}" \
  --detokenizer-worker-num "${DETOKENIZER_WORKERS}" \
  --enable-http-worker-reuseport \
  --batch-notify-size "${BATCH_NOTIFY_SIZE}" \
  --stream-interval "${STREAM_INTERVAL}" \
  --dsv4-attn-backend flashmla_mega \
  --moe-a2a-backend megamoe \
  --dsa-topk-backend flashinfer \
  --chunked-prefill-size 65536 \
  --max-running-requests "${MAX_RUNNING_REQS}" \
  --mem-fraction-static 0.78 \
  --cuda-graph-max-bs-decode 128 \
  --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557"}' \
  --load-publish-endpoint auto \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "${MODEL_DIR}" \
  --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE}" \
  --admin-api-key "${ADMIN_API_KEY}" \
  --enable-metrics "$@" &
FG_PID=$!
PIDS+=("${FG_PID}")
wait "${FG_PID}"
