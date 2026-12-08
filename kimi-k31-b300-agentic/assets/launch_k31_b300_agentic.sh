#!/usr/bin/env bash
# Kimi-K3.1-Pro (2.8T) — 8x NVIDIA B300 Agentic Multi-Turn Champion Launcher (Exp5_Champ)
# Source: https://kibong.github.io/web-artifacts-public/kimi-k31-b300-agentic/
#
# Usage inside v8 container (ghcr.io/lg-ai-exaone-lab/sglang:kimi-k31-pro.261129):
#   MODEL_PATH=/local/models/Kimi-K3.1-Pro \
#   DRAFT_PATH=/local/models/Kimi-K3.1-Dflash2-Preview \
#   ./launch_k31_b300_agentic.sh
#
# Profiles (PROFILE=...):
#   agentic_champ (default) : Exp5_Champ (bf16 SSM + HiCache write_back + Agentic Opt Pack)
#   agentic_fp32            : Strict fp32 SSM + HiCache write_back + Agentic Opt Pack
#   bulk                    : Offline single-turn bulk (--disable-radix-cache, RESERVED_SMS=24)
set -euo pipefail

export PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}"

PROFILE="${PROFILE:-agentic_champ}"
MODEL_PATH="${MODEL_PATH:-/local/models/Kimi-K3.1-Pro}"
DRAFT_PATH="${DRAFT_PATH:-/local/models/Kimi-K3.1-Dflash2-Preview}"
CACHE_DIR="${CACHE_DIR:-/local/tmp/sgl_cache/k31_b300_agentic}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
DIST_PORT="${DIST_PORT:-20000}"
SGLANG_REPO="${SGLANG_REPO:-/sgl-workspace/sglang}"
PATCH_URL="${PATCH_URL:-https://kibong.github.io/web-artifacts-public/kimi-k31-b300-agentic/assets/b300_agentic_opt.patch}"
SKIP_AUTO_PATCH="${SKIP_AUTO_PATCH:-0}"

# 1) Idempotent unified 11-file patch on stock v8 image (skipped automatically if already baked)
if [[ "${SKIP_AUTO_PATCH}" != "1" ]]; then
  MARKER="${SGLANG_REPO}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
  if ! grep -q "_dsa_unpack_paired_i64_kernel" "${MARKER}" 2>/dev/null; then
    echo "[launch] Applying unified B300 Agentic Opt patch (11 files) to ${SGLANG_REPO}..."
    git -C "${SGLANG_REPO}" checkout -- . 2>/dev/null || true
    rm -f "${SGLANG_REPO}/python/sglang/kernels/ops/moe/configs/moe_front/strategy,E=896,topk=16,device_name=NVIDIA_B300_SXM6_AC.json"
    curl -fsSL "${PATCH_URL}" | git -C "${SGLANG_REPO}" apply
    echo "[launch] Patch applied successfully."
  else
    echo "[launch] Unified B300 Agentic Opt patch already present — skipping download."
  fi
fi

# 2) Node-local persistent JIT / autotune cache
CACHE_ROOT="${CACHE_DIR}_$(hostname)"
mkdir -p "${CACHE_ROOT}"/{triton,inductor,sglang/jit,flashinfer/cute_dsl,nv,mscclpp,tvm_ffi,deep_ep,hf_modules}
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/inductor"
export SGLANG_CACHE_DIR="${CACHE_ROOT}/sglang"
export SGLANG_JIT_CACHE_DIR="${CACHE_ROOT}/sglang/jit"
export CUDA_CACHE_PATH="${CACHE_ROOT}/nv"
export FLASHINFER_WORKSPACE_BASE="${CACHE_ROOT}/flashinfer"
export CUTE_DSL_CACHE_DIR="${CACHE_ROOT}/flashinfer/cute_dsl"
export MSCCLPP_CACHE_DIR="${CACHE_ROOT}/mscclpp"
export TVM_FFI_CACHE_DIR="${CACHE_ROOT}/tvm_ffi"
export EP_JIT_CACHE_DIR="${CACHE_ROOT}/deep_ep"
export HF_MODULES_CACHE="${CACHE_ROOT}/hf_modules"

# 3) Auto-size HiCache based on Host RAM unless explicitly set
#    - 2 TiB RAM node -> 64 GiB/rank (512 GiB total; preserves OS page cache for 1.56 TB weights)
#    - 3.5+ TiB RAM node -> 128 GiB/rank (1 TiB total = ~28.98M tokens L2 cache)
if [[ -z "${HICACHE_SIZE:-}" ]]; then
  TOTAL_RAM_GIB=$(awk '/MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 2048)
  if (( TOTAL_RAM_GIB >= 3000 )); then
    HICACHE_SIZE=128
  else
    HICACHE_SIZE=64
  fi
fi

# 4) Common B300 + Agentic Opt Pack environment
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-1}"
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-1800}"
export TORCH_DISTRIBUTED_DEFAULT_TIMEOUT="${TORCH_DISTRIBUTED_DEFAULT_TIMEOUT:-1800}"

export SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB="${SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB:-32768}"
export SGLANG_DCP_PUSH_COMBINE_MAX_ROWS="${SGLANG_DCP_PUSH_COMBINE_MAX_ROWS:-1536}"
export SGLANG_TRTLLM_MLA_WORKSPACE_MB="${SGLANG_TRTLLM_MLA_WORKSPACE_MB:-256}"
export SGLANG_DSA_PREWARM_CONCAT_JIT="${SGLANG_DSA_PREWARM_CONCAT_JIT:-1}"
export SGLANG_DSA_OVERLAP_CONCAT_Q_FP8="${SGLANG_DSA_OVERLAP_CONCAT_Q_FP8:-1}"
export SGLANG_DSA_CUTEDSL_MQA_DCP="${SGLANG_DSA_CUTEDSL_MQA_DCP:-1}"
export SGLANG_DSA_INDEXER_MIRROR_SPLIT="${SGLANG_DSA_INDEXER_MIRROR_SPLIT:-1}"

export SGLANG_K3_SITU_PERSISTENT_GRID="${SGLANG_K3_SITU_PERSISTENT_GRID:-1}"
export SGLANG_K3_SIDE_STREAM_MAX_TOKENS="${SGLANG_K3_SIDE_STREAM_MAX_TOKENS:-512}"
export SGLANG_K3_SP_COLLECTIVE="${SGLANG_K3_SP_COLLECTIVE:-1}"
export SGLANG_K3_AR_FUSION="${SGLANG_K3_AR_FUSION:-0}"
export SGLANG_K3_SP_ATTN_RES="${SGLANG_K3_SP_ATTN_RES:-1}"
export SGLANG_K3_ATTN_RES_FUSED_DELTA="${SGLANG_K3_ATTN_RES_FUSED_DELTA:-1}"

# Online Rowwise FP8 (Conservative High-ROI Default: 485 target proj + draft)
# - Converts v1-verified all_tp8 + replicated routed_up/routed_down (+4.40 GiB/GPU -> ~85% of max KV gain)
# - Keeps router gate (92L), MLA q_b_proj (dsa_qb, 24L), and KDA o_proj (kda_o, 69L) in BF16 for long-horizon agentic safety
# - For absolute max KV (+44%, Exp5_Champ), override: SGLANG_K3_ONLINE_FP8_ROWWISE="all,routed_up,routed_down,draft_large"
export SGLANG_K3_ONLINE_FP8_ROWWISE="${SGLANG_K3_ONLINE_FP8_ROWWISE:-all_tp8,routed_up,routed_down,draft_large}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL:-1}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL_MAX_M="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL_MAX_M:-512}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL_OUT_MAX_M="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL_OUT_MAX_M:-64}"

export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-3840}"
export SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION="${SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION:-1}"
export SGLANG_OPT_DFLASH_FULL_EMBED_CACHE="${SGLANG_OPT_DFLASH_FULL_EMBED_CACHE:-1}"
export SGLANG_DFLASH_AUX_GRAPH_BUCKET="${SGLANG_DFLASH_AUX_GRAPH_BUCKET:-1}"
export SGLANG_DFLASH_DISABLE_DCP="${SGLANG_DFLASH_DISABLE_DCP:-1}"
export SGLANG_OPT_DFLASH_SWA_SKIP_LSE="${SGLANG_OPT_DFLASH_SWA_SKIP_LSE:-1}"
export SGLANG_OPT_DFLASH_ASYNC_MAMBA_COMMIT="${SGLANG_OPT_DFLASH_ASYNC_MAMBA_COMMIT:-1}"
export SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS="${SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS:-16}"
export SGLANG_KDA_FOLD_BLOCK_V="${SGLANG_KDA_FOLD_BLOCK_V:-32}"
export SGLANG_KDA_FOLD_MAX_CTAS=0  # Guardrail: NEVER set 48 (deadlock/starvation)
export SGLANG_FLASHINFER_AUTOTUNE_EXTEND="${SGLANG_FLASHINFER_AUTOTUNE_EXTEND:-1}"
export SGLANG_FLASHINFER_AUTOTUNE_CACHE="${SGLANG_FLASHINFER_AUTOTUNE_CACHE:-1}"
export DG_USE_FP8_COMBINE="${DG_USE_FP8_COMBINE:-0}"

DRAFT_TOKENS="${DRAFT_TOKENS:-4}"
CHUNK_SIZE="${CHUNK_SIZE:-30720}"

# 5) Profile-specific settings
EXTRA_PROFILE_ARGS=()
case "${PROFILE}" in
  agentic_champ)
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS:-8}"
    export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK="${SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK:-1}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS="${SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS:-16384}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES="${SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES:-8}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES_HIGH="${SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES_HIGH:-3}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO="${SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO:-0.85}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING="${SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING:-32}"
    DSA_PREFILL="${DSA_PREFILL:-prims_ts}"
    MAMBA_DTYPE="${MAMBA_DTYPE:-bfloat16}"
    MAX_MAMBA="${MAX_MAMBA_CACHE_SIZE:-576}"
    MAMBA_TRACK="${MAMBA_TRACK_INTERVAL:-64}"
    MEM_FRAC="${MEM_FRAC:-0.905}"
    MAX_RUNNING="${MAX_RUNNING:-192}"
    CG_MAX_BS="${CG_MAX_BS:-${MAX_RUNNING}}"
    CG_BS_LIST=()
    for _bs in 1 2 4 8 12 16 24 32 40 48 64 80 96 112 128 144 160 176 192 224 256 320; do
      if (( _bs <= CG_MAX_BS )); then
        CG_BS_LIST+=("${_bs}")
      fi
    done
    if (( ${#CG_BS_LIST[@]} == 0 || CG_BS_LIST[${#CG_BS_LIST[@]}-1] != CG_MAX_BS )); then
      CG_BS_LIST+=("${CG_MAX_BS}")
    fi
    EXTRA_PROFILE_ARGS+=(
      --mamba-max-states-per-path -1
      --mamba-radix-cache-strategy extra_buffer_lazy
      --mamba-track-interval "${MAMBA_TRACK}"
      --max-mamba-cache-size "${MAX_MAMBA}"
      --schedule-policy lpm
      --enable-hierarchical-cache
      --hicache-size "${HICACHE_SIZE}"
      --hicache-write-policy write_back
      --cuda-graph-bs-decode "${CG_BS_LIST[@]}"
    )
    ;;
  agentic_fp32)
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS:-8}"
    export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK="${SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK:-1}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS="${SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS:-16384}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES="${SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES:-8}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES_HIGH="${SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES_HIGH:-3}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO="${SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO:-0.85}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING="${SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING:-32}"
    DSA_PREFILL="${DSA_PREFILL:-prims_ts}"
    MAMBA_DTYPE="${MAMBA_DTYPE:-float32}"
    MAX_MAMBA="${MAX_MAMBA_CACHE_SIZE:-384}"
    MAMBA_TRACK="${MAMBA_TRACK_INTERVAL:-64}"
    MEM_FRAC="${MEM_FRAC:-0.905}"
    MAX_RUNNING="${MAX_RUNNING:-128}"
    CG_MAX_BS="${CG_MAX_BS:-${MAX_RUNNING}}"
    CG_BS_LIST=()
    for _bs in 1 2 4 8 12 16 24 32 40 48 64 80 96 112 128 144 160 176 192 224 256 320; do
      if (( _bs <= CG_MAX_BS )); then
        CG_BS_LIST+=("${_bs}")
      fi
    done
    if (( ${#CG_BS_LIST[@]} == 0 || CG_BS_LIST[${#CG_BS_LIST[@]}-1] != CG_MAX_BS )); then
      CG_BS_LIST+=("${CG_MAX_BS}")
    fi
    EXTRA_PROFILE_ARGS+=(
      --mamba-max-states-per-path -1
      --mamba-radix-cache-strategy extra_buffer_lazy
      --mamba-track-interval "${MAMBA_TRACK}"
      --max-mamba-cache-size "${MAX_MAMBA}"
      --schedule-policy lpm
      --enable-hierarchical-cache
      --hicache-size "${HICACHE_SIZE}"
      --hicache-write-policy write_back
      --cuda-graph-bs-decode "${CG_BS_LIST[@]}"
    )
    ;;
  bulk)
    export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS="${SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS:-24}"
    export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS=0
    DSA_PREFILL="${DSA_PREFILL:-trtllm}"
    MAMBA_DTYPE="${MAMBA_DTYPE:-bfloat16}"
    MEM_FRAC="${MEM_FRAC:-0.88}"
    MAX_RUNNING="${MAX_RUNNING:-320}"
    CG_MAX_BS="${CG_MAX_BS:-320}"
    EXTRA_PROFILE_ARGS+=(--disable-radix-cache)
    ;;
  *)
    echo "Unknown PROFILE=${PROFILE} (expected: agentic_champ | agentic_fp32 | bulk)" >&2
    exit 1
    ;;
esac

echo "[launch] Starting Kimi-K3.1-Pro (PROFILE=${PROFILE}, PORT=${PORT}, MAX_RUNNING=${MAX_RUNNING}, HICACHE_SIZE=${HICACHE_SIZE} GiB/rank, FP8=${SGLANG_K3_ONLINE_FP8_ROWWISE})"

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name moonshotai/Kimi-K3.1-Pro \
  --trust-remote-code --language-only \
  --host "${HOST}" --port "${PORT}" \
  --dist-init-addr "127.0.0.1:${DIST_PORT}" \
  --tp-size 8 --ep-size 8 --dcp-size 8 \
  --moe-a2a-backend megamoe --moe-runner-backend deep_gemm \
  --dsa-prefill-backend "${DSA_PREFILL}" --dsa-decode-backend prims_ts \
  --dsa-paged-mqa-logits-backend cutedsl \
  --kv-cache-dtype fp8_e4m3 --page-size 64 \
  --mamba-ssm-dtype "${MAMBA_DTYPE}" \
  --enable-nccl-nvls \
  --mem-fraction-static "${MEM_FRAC}" \
  --max-running-requests "${MAX_RUNNING}" \
  --cuda-graph-max-bs-decode "${CG_MAX_BS}" \
  --chunked-prefill-size "${CHUNK_SIZE}" --max-prefill-tokens "${CHUNK_SIZE}" \
  --load-format auto --enable-metrics \
  --speculative-algorithm DFLASH --speculative-num-draft-tokens "${DRAFT_TOKENS}" \
  --speculative-draft-model-path "${DRAFT_PATH}" \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --speculative-draft-attention-backend trtllm_mla \
  --speculative-use-block-verification \
  --enable-linear-replayssm-spec --linear-replayssm-cache-len 8 \
  --reasoning-parser kimi_k3 --tool-call-parser kimi_k3 \
  --watchdog-timeout 3600 --gc-threshold 700 10 100000 \
  "${EXTRA_PROFILE_ARGS[@]}" \
  "$@"
