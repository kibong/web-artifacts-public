#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 (763B) — 8x HGX B300 SXM6 AC (SM103, 148 SMs, 267.7 GiB usable / 288 GB nominal) Launcher
# Profiles (PROFILE=...):
#   reasoning  (default) : 1x DP8·EP8 + GPU Engram (~178 GiB KV/GPU) tuned for non-agentic long-output (4K-128K, c256-c1024)
#   throughput           : 1x DP8·EP8 + GPU Engram + tuned P1 Coalescer for mixed Agentic / Bulk / Ultra-Long
#   interactive          : 2x TP4·EP4 + trtllm + GPU-Resident Engram UNLOCKED (~120 GiB KV/GPU!)
#   quad_dp2             : 4x DP2·EP2 + CPU THP Engram (~102 GiB KV/GPU, B300-only topology)
#
# Guardrail: ALWAYS use a dedicated SM103 local NVMe CACHE_DIR (NEVER share B200 SM100 caches!).
set -euo pipefail
ulimit -n 65536 || true

PROFILE="${PROFILE:-reasoning}"
MODEL_DIR="${MODEL_DIR:-/path/to/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-/local/scratch/dsv41_opt_sm103}"
ROUTER_PORT="${ROUTER_PORT:-30000}"
ADMIN_API_KEY="${ADMIN_API_KEY:-changeme}"
HOST="${HOST:-0.0.0.0}"
TOKENIZER_WORKERS="${TOKENIZER_WORKERS:-8}"
DETOKENIZER_WORKERS="${DETOKENIZER_WORKERS:-8}"
BATCH_NOTIFY_SIZE="${BATCH_NOTIFY_SIZE:-64}"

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
export SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=0   # GUARDRAIL: NEVER set 1
export SGLANG_OPT_USE_FLASHINFER_MHC=1
export SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET=1
export SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1
export SGLANG_OPT_ENGRAM_EXTEND_HASH=1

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

case "${PROFILE}" in
  reasoning)
    # Non-agentic long-output reasoning (OSL 4K-32K, c=256/512/1024): prefill <3% of wall -> zero unnecessary hold!
    export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${RESERVED_SMS:-4}"   # Sweep {4,6,8} via tune_b300_day0.sh
    export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1
    export SGLANG_DSV41_PREFILL_COALESCE="${SGLANG_DSV41_PREFILL_COALESCE:-0}"
    python3 -m sglang.launch_server \
      --model-path "${MODEL_DIR}" --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code \
      --host "${HOST}" --port 30100 \
      --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
      --enable-dp-attention-local-control-broadcast \
      --tokenizer-worker-num "${TOKENIZER_WORKERS}" --detokenizer-worker-num "${DETOKENIZER_WORKERS}" \
      --enable-http-worker-reuseport --batch-notify-size "${BATCH_NOTIFY_SIZE}" \
      --stream-interval "${STREAM_INTERVAL:-8}" \
      --dsv4-attn-backend flashmla_mega --moe-a2a-backend megamoe --dsa-topk-backend flashinfer \
      --chunked-prefill-size 65536 --max-running-requests "${MAX_RUNNING_REQS:-1024}" \
      --mem-fraction-static 0.85 --cuda-graph-max-bs-decode "${CG_MAX_BS:-256}" \
      --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557"}' --load-publish-endpoint auto \
      --speculative-algorithm DSPARK --speculative-draft-model-path "${MODEL_DIR}" \
      --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE:-4}" \
      --admin-api-key "${ADMIN_API_KEY}" --enable-metrics &
    PIDS+=("$!")
    until curl -fsS "http://127.0.0.1:30100/health" >/dev/null 2>&1; do sleep 2; done
    sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" --worker-urls "http://127.0.0.1:30100" \
      --dp-aware --policy cache_aware --dp-rank-policy least_tokens \
      --cache-affinity-min-matched-tokens 512 \
      --tokenizer-l1-cache-mb 512 --tokenizer-path "${MODEL_DIR}/tokenizer.json" \
      --request-timeout-secs "${REQUEST_TIMEOUT_SECS:-3600}" \
      --stream-idle-timeout-secs 600 \
      --stale-request-timeout-secs "${REQUEST_TIMEOUT_SECS:-3600}" \
      --shutdown-drain-secs 0 &
    FG_PID=$!
    PIDS+=("${FG_PID}")
    wait "${FG_PID}"
    ;;
  throughput)
    export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${RESERVED_SMS:-4}"  # Sweep {4,6,8} on 148-SM B300
    export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1
    export SGLANG_DSV41_PREFILL_COALESCE=1
    export SGLANG_DSV41_PREFILL_COALESCE_MIN_RUNNING=4
    export SGLANG_DSV41_PREFILL_COALESCE_MIN_TOK=6144
    export SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES=30
    export SGLANG_DSV41_PREFILL_COALESCE_MIXED_MAX_PASSES=25
    export SGLANG_DSV41_PREFILL_COALESCE_MAX_PASSES_HIGH=12
    export SGLANG_DSV41_PREFILL_COALESCE_MAX_DELAY_MS=350
    python3 -m sglang.launch_server \
      --model-path "${MODEL_DIR}" --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code \
      --host "${HOST}" --port 30100 \
      --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
      --enable-dp-attention-local-control-broadcast \
      --tokenizer-worker-num "${TOKENIZER_WORKERS}" --detokenizer-worker-num "${DETOKENIZER_WORKERS}" \
      --enable-http-worker-reuseport --batch-notify-size "${BATCH_NOTIFY_SIZE}" \
      --stream-interval "${STREAM_INTERVAL:-1}" \
      --dsv4-attn-backend flashmla_mega --moe-a2a-backend megamoe --dsa-topk-backend flashinfer \
      --chunked-prefill-size 65536 --max-running-requests 1024 --mem-fraction-static 0.85 --cuda-graph-max-bs-decode "${CG_MAX_BS:-256}" \
      --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557"}' --load-publish-endpoint auto \
      --speculative-algorithm DSPARK --speculative-draft-model-path "${MODEL_DIR}" --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE:-4}" \
      --admin-api-key "${ADMIN_API_KEY}" --enable-metrics &
    PIDS+=("$!")
    until curl -fsS "http://127.0.0.1:30100/health" >/dev/null 2>&1; do sleep 2; done
    sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" --worker-urls "http://127.0.0.1:30100" \
      --dp-aware --policy cache_aware --dp-rank-policy least_tokens \
      --cache-affinity-min-matched-tokens 512 \
      --tokenizer-l1-cache-mb 512 --tokenizer-path "${MODEL_DIR}/tokenizer.json" --shutdown-drain-secs 0 &
    FG_PID=$!
    PIDS+=("${FG_PID}")
    wait "${FG_PID}"
    ;;
  interactive)
    # B300 267.7 GiB usable (288 GB nominal) unlocks GPU-resident Engram on 2xTP4 (~120 GiB KV/GPU, 0 retractions!)
    export SGLANG_USE_CUDA_MXFP4_DECODE_MOE=1
    export SGLANG_CUDA_MXFP4_BLOCK_N_THRESHOLD="${BLOCK_N_THRESHOLD:-64}"   # Sweep {32,64} on 148-SM B300
    export SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=32768
    export SGLANG_OPT_DSV4_INDEXER_TP_SHARD=1
    export SGLANG_DSV41_PREFILL_COALESCE=1
    export SGLANG_DSV41_PREFILL_COALESCE_MIN_RUNNING=16
    for idx in 0 1; do
      gpus=$([[ $idx -eq 0 ]] && echo "0,1,2,3" || echo "4,5,6,7")
      port=$((30100 + idx))
      kvp=$([[ $idx -eq 0 ]] && echo 5557 || echo 5600)
      CUDA_VISIBLE_DEVICES="${gpus}" python3 -m sglang.launch_server \
        --model-path "${MODEL_DIR}" --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code \
        --host "${HOST}" --port "${port}" --dist-init-addr "127.0.0.1:$((20100 + idx))" \
        --tp-size 4 --ep-size 4 --dsv4-attn-backend trtllm --enable-nccl-nvls --lm-head-vp-size 4 \
        --dsa-topk-backend flashinfer --mem-fraction-static 0.82 --cuda-graph-max-bs-decode 128 \
        --kv-events-config "{\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:${kvp}\"}" --load-publish-endpoint auto \
        --speculative-algorithm DSPARK --speculative-draft-model-path "${MODEL_DIR}" --speculative-dspark-block-size "${DSPARK_BLOCK_SIZE:-7}" \
        --admin-api-key "${ADMIN_API_KEY}" --enable-metrics &
      PIDS+=("$!")
    done
    until curl -fsS "http://127.0.0.1:30100/health" >/dev/null 2>&1 && curl -fsS "http://127.0.0.1:30101/health" >/dev/null 2>&1; do sleep 2; done
    sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" \
      --worker-urls "http://127.0.0.1:30100" "http://127.0.0.1:30101" \
      --policy cache_aware --cache-affinity-min-matched-tokens 512 \
      --tokenizer-l1-cache-mb 512 --tokenizer-path "${MODEL_DIR}/tokenizer.json" --shutdown-drain-secs 0 &
    FG_PID=$!
    PIDS+=("${FG_PID}")
    wait "${FG_PID}"
    ;;
  quad_dp2)
    # B300-only 4x (DP2·EP2) with CPU THP Engram (~102 GiB KV/GPU per replica)
    export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE=1
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS=4
    export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1
    WURLS=()
    for idx in 0 1 2 3; do
      gpus="$((idx * 2)),$((idx * 2 + 1))"
      port=$((30100 + idx))
      kvp=$((5557 + idx * 20))
      WURLS+=("http://127.0.0.1:${port}")
      CUDA_VISIBLE_DEVICES="${gpus}" python3 -m sglang.launch_server \
        --model-path "${MODEL_DIR}" --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code \
        --host "${HOST}" --port "${port}" --dist-init-addr "127.0.0.1:$((20100 + idx))" \
        --tp-size 2 --attn-dp-size 2 --ep-size 2 --enable-dp-lm-head \
        --enable-dp-attention-local-control-broadcast \
        --tokenizer-worker-num "${TOKENIZER_WORKERS}" --detokenizer-worker-num "${DETOKENIZER_WORKERS}" \
        --enable-http-worker-reuseport --batch-notify-size "${BATCH_NOTIFY_SIZE}" \
        --dsv4-attn-backend flashmla_mega --moe-a2a-backend megamoe --dsa-topk-backend flashinfer \
        --engram-config '{"placement":"cpu"}' --chunked-prefill-size 16384 \
        --mem-fraction-static 0.84 --cuda-graph-max-bs-decode 128 \
        --kv-events-config "{\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:${kvp}\"}" --load-publish-endpoint auto \
        --speculative-algorithm DSPARK --speculative-draft-model-path "${MODEL_DIR}" --speculative-dspark-block-size 4 \
        --admin-api-key "${ADMIN_API_KEY}" --enable-metrics &
      PIDS+=("$!")
    done
    for u in "${WURLS[@]}"; do until curl -fsS "${u}/health" >/dev/null 2>&1; do sleep 2; done; done
    sgl-router --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --disable-input-ids-forwarding --host "${HOST}" --port "${ROUTER_PORT}" --worker-urls "${WURLS[@]}" \
      --dp-aware --policy cache_aware --dp-rank-policy least_tokens \
      --cache-affinity-min-matched-tokens 512 \
      --tokenizer-l1-cache-mb 512 --tokenizer-path "${MODEL_DIR}/tokenizer.json" --shutdown-drain-secs 0 &
    FG_PID=$!
    PIDS+=("${FG_PID}")
    wait "${FG_PID}"
    ;;
  *)
    echo "Unknown PROFILE=${PROFILE} (expected: reasoning | throughput | interactive | quad_dp2)" >&2
    exit 2
    ;;
esac
