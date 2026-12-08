#!/usr/bin/env bash
# Kimi-K3.1-Pro (2.8T) + Kimi-K3.1-Dflash2-Preview
# Standalone 2-Node 16x HGX B200 (SM100) v9 Agentic Throughput Launcher
# Source: https://kibong.github.io/web-artifacts-public/kimi-k31-b200-agentic/
#
# Topology: DP2 · ATTN-TP8 · EP16 · DCP8 (+dp-attention +dp-lm-head) + DeepEP v2
#
# Usage inside v8 container (ghcr.io/lg-ai-exaone-lab/sglang:kimi-k31-pro.261129):
#   # Node 0 (also auto-starts cache_aware sglang-router on :30000 -> server :30001):
#   NODE_RANK=0 HEAD_IP=<node0_ip> IB_HCA=mlx5_1,mlx5_2,mlx5_4,mlx5_9 \
#     ./launch_k31_b200_agentic.sh
#
#   # Node 1:
#   NODE_RANK=1 HEAD_IP=<node0_ip> IB_HCA=mlx5_1,mlx5_2,mlx5_4,mlx5_9 \
#     ./launch_k31_b200_agentic.sh
#
#   # Under Slurm srun -N2 --ntasks=2 --ntasks-per-node=1, NODE_RANK defaults to SLURM_NODEID.
#
# Profiles (PROFILE=...):
#   agentic_champ (default) : B200 v9 Champion (bf16 SSM + P1..P6 + 64K chunk + 750ms DP coalescer)
#   agentic_fp32            : Strict float32 SSM + P1..P6 + 64K chunk + 750ms DP coalescer
#   bulk_max                : 0%-hit bulk / long32k profile (coalescer off, DeepEP 64-SM prefill)
#
# Operational Switch:
#   CLIENT_TRANSPARENT_ROUTER=1 (default):
#     Binds sglang-router (--policy cache_aware) on :30000 and SGLang server on :30001
#     so existing :30000 clients automatically get prefix-aware DP2 routing without
#     client-side changes. Router waits for backend :30001 /health == 200 before opening :30000.
set -euo pipefail

export PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}"

PROFILE="${PROFILE:-agentic_champ}"
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
HEAD_IP="${HEAD_IP:-}"
if [[ -z "${HEAD_IP}" ]]; then
  echo "FATAL: Set HEAD_IP=<node0_ip> (reachable from both B200 nodes)." >&2
  exit 2
fi

CLIENT_TRANSPARENT_ROUTER="${CLIENT_TRANSPARENT_ROUTER:-1}"
ENABLE_ROUTER="${ENABLE_ROUTER:-1}"
if [[ "${CLIENT_TRANSPARENT_ROUTER}" == "1" ]]; then
  ROUTER_PORT="${ROUTER_PORT:-30000}"
  HTTP_PORT="${HTTP_PORT:-30001}"
else
  HTTP_PORT="${HTTP_PORT:-30000}"
  ROUTER_PORT="${ROUTER_PORT:-30001}"
fi
DIST_PORT="${DIST_PORT:-20000}"
HOST="${HOST:-0.0.0.0}"

MODEL_PATH="${MODEL_PATH:-/local/models/Kimi-K3.1-Pro}"
DRAFT_PATH="${DRAFT_PATH:-/local/models/Kimi-K3.1-Dflash2-Preview}"
CACHE_DIR="${CACHE_DIR:-/local/tmp/sgl_cache/k31_b200_v9_agentic}"
SGLANG_REPO="${SGLANG_REPO:-/sgl-workspace/sglang}"
PATCH_URL="${PATCH_URL:-https://kibong.github.io/web-artifacts-public/kimi-k31-b200-agentic/assets/b200_v9_agentic_opt.patch}"
SKIP_AUTO_PATCH="${SKIP_AUTO_PATCH:-0}"

SOCKET_IFNAME="${SOCKET_IFNAME:-bond0}"
IB_HCA="${IB_HCA:-mlx5_1,mlx5_2,mlx5_4,mlx5_9}"
MSCCLPP_HCA_DEVICES="${MSCCLPP_HCA_DEVICES:-mlx5_2,mlx5_2,mlx5_1,mlx5_1,mlx5_4,mlx5_4,mlx5_9,mlx5_9}"

case "${PROFILE}" in
  agentic_champ)
    : "${MAMBA_DTYPE:=bfloat16}"
    : "${COALESCE_MIN_TOK:=16384}"
    : "${COALESCE_MAX_PASSES:=14}"
    : "${COALESCE_MAX_PASSES_HIGH:=5}"
    : "${COALESCE_MAX_DELAY_MS:=750}"
    : "${DEEPEP_V2_PREFILL_NUM_SMS:=0}"
    : "${MEM_FRAC:=0.87}"
    ;;
  agentic_fp32)
    : "${MAMBA_DTYPE:=float32}"
    : "${COALESCE_MIN_TOK:=16384}"
    : "${COALESCE_MAX_PASSES:=14}"
    : "${COALESCE_MAX_PASSES_HIGH:=5}"
    : "${COALESCE_MAX_DELAY_MS:=750}"
    : "${DEEPEP_V2_PREFILL_NUM_SMS:=0}"
    : "${MEM_FRAC:=0.86}"
    ;;
  bulk_max)
    : "${MAMBA_DTYPE:=bfloat16}"
    : "${COALESCE_MIN_TOK:=0}"
    : "${COALESCE_MAX_PASSES:=8}"
    : "${COALESCE_MAX_PASSES_HIGH:=3}"
    : "${COALESCE_MAX_DELAY_MS:=0}"
    : "${DEEPEP_V2_PREFILL_NUM_SMS:=64}"
    : "${MEM_FRAC:=0.87}"
    ;;
  *)
    echo "FATAL: Unknown PROFILE='${PROFILE}' (expected: agentic_champ | agentic_fp32 | bulk_max)" >&2
    exit 2
    ;;
esac

# 1) Idempotent unified 19-file B200 v9 patch on stock v8 image (skipped if already baked)
if [[ "${SKIP_AUTO_PATCH}" != "1" ]]; then
  MARKER="${SGLANG_REPO}/python/sglang/srt/layers/quantization/kimi_k3_fused_fp8_quant.py"
  if [[ ! -f "${MARKER}" ]]; then
    echo "[launch node=${NODE_RANK}] Applying unified B200 v9 Agentic Opt patch (19 files) to ${SGLANG_REPO}..."
    git -C "${SGLANG_REPO}" checkout -- . 2>/dev/null || true
    rm -f "${SGLANG_REPO}/python/sglang/kernels/ops/moe/configs/moe_front/strategy,E=896,topk=16,device_name=NVIDIA_B300_SXM6_AC.json"
    rm -f "${MARKER}"
    curl -fsSL "${PATCH_URL}" | git -C "${SGLANG_REPO}" apply
    echo "[launch node=${NODE_RANK}] Patch applied successfully."
  else
    echo "[launch node=${NODE_RANK}] Unified B200 v9 patch already present — skipping download."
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

# 3) Network / RDMA / DeepEP v2 (IBGDA) + Common B200 SM100 environment
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-1}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_HCA}"
export NVSHMEM_IB_ENABLE_IBGDA="${NVSHMEM_IB_ENABLE_IBGDA:-1}"
export NVSHMEM_HCA_LIST="${IB_HCA}"
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="${SOCKET_IFNAME}"
export MSCCLPP_HCA_DEVICES
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-1800}"
export TORCH_DISTRIBUTED_DEFAULT_TIMEOUT="${TORCH_DISTRIBUTED_DEFAULT_TIMEOUT:-1800}"
export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-60}"
export SGLANG_NUMA_BIND_V2="${SGLANG_NUMA_BIND_V2:-0}"

# Wave 5-8 & B200 SM100 baseline optimizations
export SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB="${SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB:-32768}"
export SGLANG_DCP_PUSH_COMBINE_MAX_ROWS="${SGLANG_DCP_PUSH_COMBINE_MAX_ROWS:-1536}"
export SGLANG_TRTLLM_MLA_WORKSPACE_MB="${SGLANG_TRTLLM_MLA_WORKSPACE_MB:-256}"
export SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION="${SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION:-0.2}"
export SGLANG_DSA_PREWARM_CONCAT_JIT="${SGLANG_DSA_PREWARM_CONCAT_JIT:-1}"
export SGLANG_DSA_OVERLAP_CONCAT_Q_FP8="${SGLANG_DSA_OVERLAP_CONCAT_Q_FP8:-1}"
export SGLANG_DSA_CUTEDSL_MQA_DCP="${SGLANG_DSA_CUTEDSL_MQA_DCP:-1}"
export SGLANG_K3_SITU_PERSISTENT_GRID="${SGLANG_K3_SITU_PERSISTENT_GRID:-1}"
export SGLANG_K3_MLA_OUTPUT_GATE_VECN="${SGLANG_K3_MLA_OUTPUT_GATE_VECN:-8}"
export SGLANG_KDA_FOLD_BLOCK_V="${SGLANG_KDA_FOLD_BLOCK_V:-32}"
export SGLANG_KDA_FOLD_MAX_CTAS=0  # Guardrail: NEVER set 48
export SGLANG_KDA_COMPACT_REPLAYSSM="${SGLANG_KDA_COMPACT_REPLAYSSM:-1}"
export SGLANG_K3_ATTN_RES_FUSED_DELTA="${SGLANG_K3_ATTN_RES_FUSED_DELTA:-1}"
export SGLANG_K3_SP_ATTN_RES="${SGLANG_K3_SP_ATTN_RES:-1}"
export SGLANG_K3_SP_COLLECTIVE="${SGLANG_K3_SP_COLLECTIVE:-1}"
export SGLANG_K3_SHARED_TP8_SP_COLLECTIVE="${SGLANG_K3_SHARED_TP8_SP_COLLECTIVE:-1}"
export SGLANG_K3_SHARED_TP8_SP_OVERLAP="${SGLANG_K3_SHARED_TP8_SP_OVERLAP:-1}"
export SGLANG_K3_SHARED_SP_OVERLAP_BLOCKS="${SGLANG_K3_SHARED_SP_OVERLAP_BLOCKS:-32}"
export SGLANG_K3_SPLIT_AR_HIGH_PRIO_REORDER="${SGLANG_K3_SPLIT_AR_HIGH_PRIO_REORDER:-0}"
export SGLANG_FLASHINFER_AUTOTUNE_EXTEND="${SGLANG_FLASHINFER_AUTOTUNE_EXTEND:-1}"
export SGLANG_FLASHINFER_AUTOTUNE_CACHE="${SGLANG_FLASHINFER_AUTOTUNE_CACHE:-1}"
export SGLANG_HICACHE_DSA_SIZE_CORRECTION="${SGLANG_HICACHE_DSA_SIZE_CORRECTION:-1}"

# DFLASH2 + Mamba decode optimizations
export SGLANG_DFLASH_DISABLE_DCP="${SGLANG_DFLASH_DISABLE_DCP:-1}"
export SGLANG_OPT_DFLASH_SWA_SKIP_LSE="${SGLANG_OPT_DFLASH_SWA_SKIP_LSE:-1}"
export SGLANG_OPT_DFLASH_PACKED_VERIFY_BCAST="${SGLANG_OPT_DFLASH_PACKED_VERIFY_BCAST:-1}"
export SGLANG_OPT_DFLASH_ASYNC_MAMBA_COMMIT="${SGLANG_OPT_DFLASH_ASYNC_MAMBA_COMMIT:-1}"
export SGLANG_OPT_DFLASH_AUX_OVERLAP_WITH_HICACHE_RING="${SGLANG_OPT_DFLASH_AUX_OVERLAP_WITH_HICACHE_RING:-1}"
export SGLANG_DFLASH_AUX_GRAPH="${SGLANG_DFLASH_AUX_GRAPH:-1}"
export SGLANG_OPT_DFLASH_AUX_OVERLAP="${SGLANG_OPT_DFLASH_AUX_OVERLAP:-1}"
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
export SGLANG_OPT_DFLASH_TP_AUX_FC="${SGLANG_OPT_DFLASH_TP_AUX_FC:-1}"
export SGLANG_OPT_DFLASH_PACKED_CANDIDATE_AG="${SGLANG_OPT_DFLASH_PACKED_CANDIDATE_AG:-1}"
export SGLANG_OPT_DFLASH_MASK_EMBED_CACHE="${SGLANG_OPT_DFLASH_MASK_EMBED_CACHE:-1}"
export SGLANG_DFLASH_COMMIT_METADATA="${SGLANG_DFLASH_COMMIT_METADATA:-1}"
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH="${SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH:-1}"
export SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY="${SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY:-1}"
export SGLANG_OPT_DFLASH_RING_LOCS_FUSED="${SGLANG_OPT_DFLASH_RING_LOCS_FUSED:-1}"
export SGLANG_OPT_DFLASH_DEFER_DP_LM_HEAD="${SGLANG_OPT_DFLASH_DEFER_DP_LM_HEAD:-1}"
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK="${SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK:-1}"
export SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH="${SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH:-1}"
export SGLANG_SPEC_TP_SYNC="${SGLANG_SPEC_TP_SYNC:-all}"

# 4) B200 SM100 v9 Core Optimizations (Online FP8 + P1..P6)
#    NOTE: On B200 SM100, sgl_kernel.fp8_scaled_mm is fastest for M<=256 (regresses at M>=384).
export SGLANG_K3_ONLINE_FP8_ROWWISE="${SGLANG_K3_ONLINE_FP8_ROWWISE:-all,routed_up,routed_down,draft_large}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL:-1}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL_MAX_M="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL_MAX_M:-256}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL_OUT_MAX_M="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL_OUT_MAX_M:-64}"
export SGLANG_K3_ONLINE_FP8_SGL_KERNEL_SHARED="${SGLANG_K3_ONLINE_FP8_SGL_KERNEL_SHARED:-1}"
export SGLANG_K3_FUSED_FP8_QUANT="${SGLANG_K3_FUSED_FP8_QUANT:-1}"
export SGLANG_K3_SHARED_TP8_FP8_AG="${SGLANG_K3_SHARED_TP8_FP8_AG:-1}"
export SGLANG_DSA_INDEXER_MIRROR_SPLIT="${SGLANG_DSA_INDEXER_MIRROR_SPLIT:-1}"
export SGLANG_DSA_INDEXER_DIRECT_AG="${SGLANG_DSA_INDEXER_DIRECT_AG:-1}"
export SGLANG_DFLASH_AUX_GRAPH_BUCKET="${SGLANG_DFLASH_AUX_GRAPH_BUCKET:-1}"
export SGLANG_OPT_DFLASH_FULL_EMBED_CACHE="${SGLANG_OPT_DFLASH_FULL_EMBED_CACHE:-1}"
export SGLANG_K3_SIDE_STREAM_MAX_TOKENS="${SGLANG_K3_SIDE_STREAM_MAX_TOKENS:-512}"
export SGLANG_K3_SHARED_TP8_SP_OVERLAP_MAX_TOKENS="${SGLANG_K3_SHARED_TP8_SP_OVERLAP_MAX_TOKENS:-512}"

# P1: DFLASH DP Spec Prefill Coordination
export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION="${SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION:-1}"

# P2: DP-Synchronized Agentic Prefill Coalescer
export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_TOKENS="${COALESCE_MIN_TOK}"
export SGLANG_AGENTIC_PREFILL_COALESCE_DP_SYNC="${SGLANG_AGENTIC_PREFILL_COALESCE_DP_SYNC:-1}"
export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES="${COALESCE_MAX_PASSES}"
export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_PASSES_HIGH="${COALESCE_MAX_PASSES_HIGH}"
export SGLANG_AGENTIC_PREFILL_COALESCE_MIXED_MAX_PASSES="${SGLANG_AGENTIC_PREFILL_COALESCE_MIXED_MAX_PASSES:-0}"
export SGLANG_AGENTIC_PREFILL_COALESCE_MAX_DELAY_MS="${COALESCE_MAX_DELAY_MS}"
export SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO="${SGLANG_AGENTIC_PREFILL_COALESCE_HIGH_RATIO:-0.85}"
export SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING="${SGLANG_AGENTIC_PREFILL_COALESCE_MIN_RUNNING:-8}"

# P3: DeepEP v2 hybrid buffers (8x slimmer decode cap=64)
export SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-4096}"
export SGLANG_DEEPEP_V2_DECODE_MAX_TOKENS_PER_RANK="${SGLANG_DEEPEP_V2_DECODE_MAX_TOKENS_PER_RANK:-64}"
export SGLANG_DEEPEP_V2_ZERO_COPY_PSUM="${SGLANG_DEEPEP_V2_ZERO_COPY_PSUM:-1}"
export SGLANG_DEEPEP_V2_NUM_SMS="${SGLANG_DEEPEP_V2_NUM_SMS:-8}"
export SGLANG_DEEPEP_V2_PREFILL_NUM_SMS="${DEEPEP_V2_PREFILL_NUM_SMS}"

# 5) Dense CUDA Graph decode buckets (cuts 48->64 padding waste)
MAX_RUNNING="${MAX_RUNNING:-192}"
CG_MAX_BS="${CG_MAX_BS:-96}"
CHUNK_SIZE="${CHUNK_SIZE:-65536}"
DRAFT_TOKENS="${DRAFT_TOKENS:-4}"
CG_BUCKETS=()
for _bs in 1 2 4 8 12 16 24 32 36 40 44 48 52 56 60 64 72 80 88 96 112 128; do
  if (( _bs <= CG_MAX_BS )); then
    CG_BUCKETS+=("${_bs}")
  fi
done
if [[ "${CG_BUCKETS[${#CG_BUCKETS[@]}-1]}" != "${CG_MAX_BS}" ]]; then
  CG_BUCKETS+=("${CG_MAX_BS}")
fi

# 6) Node 0 optional delayed sglang-router (--policy cache_aware)
#    Waits until backend http://127.0.0.1:${HTTP_PORT}/health == 200 so :30000
#    never returns premature 200 /health -> 503 during 2.8T model startup.
ROUTER_PID=""
cleanup_router() {
  if [[ -n "${ROUTER_PID}" ]]; then
    kill "${ROUTER_PID}" 2>/dev/null || true
    wait "${ROUTER_PID}" 2>/dev/null || true
  fi
}

if [[ "${NODE_RANK}" == "0" && "${ENABLE_ROUTER}" == "1" ]]; then
  trap cleanup_router EXIT INT TERM
  (
    echo "[router-wait] Waiting for backend http://127.0.0.1:${HTTP_PORT}/health before starting sglang-router on :${ROUTER_PORT}..."
    while true; do
      if python3 -c "import sys, urllib.request
try:
    with urllib.request.urlopen('http://127.0.0.1:${HTTP_PORT}/health', timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)" 2>/dev/null; then
        echo "[router-wait] Backend READY; launching sglang-router (: ${ROUTER_PORT} -> http://${HEAD_IP}:${HTTP_PORT})"
        exec sglang-router launch \
          --host "${HOST}" --port "${ROUTER_PORT}" \
          --worker-urls "http://${HEAD_IP}:${HTTP_PORT}" \
          --dp-aware --policy cache_aware \
          --cache-threshold "${ROUTER_CACHE_THRESHOLD:-0.3}" \
          --balance-abs-threshold "${ROUTER_BALANCE_ABS:-4}" \
          --balance-rel-threshold "${ROUTER_BALANCE_REL:-1.10}" \
          --worker-startup-timeout-secs 1800 \
          --model-path "${MODEL_PATH}"
      fi
      sleep 2
    done
  ) &
  ROUTER_PID=$!
fi

ARGS=(
  --node-rank "${NODE_RANK}"
  --nnodes 2
  --dist-init-addr "${HEAD_IP}:${DIST_PORT}"
  --model-path "${MODEL_PATH}"
  --served-model-name moonshotai/Kimi-K3.1-Pro
  --trust-remote-code --language-only
  --host "${HOST}" --port "${HTTP_PORT}"
  --tp-size 16 --ep-size 16 --dcp-size 8 --dp-size 2
  --enable-dp-attention --enable-dp-lm-head
  --load-balance-method total_requests
  --moe-a2a-backend deepep_v2 --deepep-v2-mode hybrid
  --moe-runner-backend deep_gemm
  --speculative-moe-a2a-backend none
  --enable-shared-experts-attn-tp --enable-dense-mlp-attn-tp
  --enable-dp-attention-local-control-broadcast
  --dsa-prefill-backend prims_ts --dsa-decode-backend prims_ts
  --dsa-paged-mqa-logits-backend cutedsl
  --kv-cache-dtype fp8_e4m3 --page-size 64
  --mamba-ssm-dtype "${MAMBA_DTYPE}"
  --mamba-max-states-per-path -1
  --mamba-track-interval 64
  --mamba-radix-cache-strategy extra_buffer_lazy
  --schedule-policy lpm
  --enable-nccl-nvls
  --mem-fraction-static "${MEM_FRAC}"
  --max-running-requests "${MAX_RUNNING}"
  --cuda-graph-max-bs-decode "${CG_MAX_BS}"
  --cuda-graph-bs-decode "${CG_BUCKETS[@]}"
  --chunked-prefill-size "${CHUNK_SIZE}"
  --max-prefill-tokens "${CHUNK_SIZE}"
  --load-format auto --enable-metrics
  --speculative-algorithm DFLASH
  --speculative-num-draft-tokens "${DRAFT_TOKENS}"
  --speculative-draft-model-path "${DRAFT_PATH}"
  --speculative-draft-kv-cache-dtype fp8_e4m3
  --speculative-draft-attention-backend trtllm_mla
  --speculative-use-block-verification
  --enable-linear-replayssm-spec --linear-replayssm-cache-len 8
  --reasoning-parser kimi_k3 --tool-call-parser kimi_k3
  --watchdog-timeout 3600
  --gc-threshold 700 10 100000
)

echo "[launch_k31_b200_agentic] NODE_RANK=${NODE_RANK}/2 PROFILE=${PROFILE} MAMBA_DTYPE=${MAMBA_DTYPE} FP8=${SGLANG_K3_ONLINE_FP8_ROWWISE} ROUTER=:${ROUTER_PORT}->SERVER=:${HTTP_PORT}"
if [[ -n "${ROUTER_PID}" ]]; then
  python3 -m sglang.launch_server "${ARGS[@]}" "$@"
else
  exec python3 -m sglang.launch_server "${ARGS[@]}" "$@"
fi
