#!/usr/bin/env bash
# ==============================================================================
# DeepSeek-V4.1-Flash-1214 (763B / 15.2B Active) — 8x HGX H200 (SM90) Launcher
# ==============================================================================
# Profiles (--profile):
#   champion  : Final verified 11-patch SM90 champion (W4A8 + DSpark K=5 +
#               compact ragged verify + 2D H200 SPS table + built-in coalesce +
#               p1a, p2, p3, p5, p6, p7, p8a, p8b, p9, p10, p11).
#   static    : Non-compact static K=5 verify (P4d2 base: p1a..p9, no SPS table).
#   baseline  : Stock SGLang H200 cookbook baseline (B0: W4A16, CG64, no patches).
#
# Runtimes (--runtime):
#   docker    : Launches detached container with host UID/GID & local NVMe caches.
#   enroot    : Prints / runs `srun --container-image=...` Slurm+Enroot command.
#   bare      : Runs `python3 -m sglang.launch_server` directly inside container.
#
# Usage:
#   ./launch_dsv41_h200.sh --model /nvme/DeepSeek-V4.1-Flash-1214 --cache-dir /nvme/cache
#   ./launch_dsv41_h200.sh --profile static --runtime docker --dry-run
#   ./launch_dsv41_h200.sh --profile champion --runtime enroot --dry-run
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defaults
PROFILE="champion"
RUNTIME="docker"
IMAGE="lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d"
MODEL_DIR="/mnt/localssd/dsv41_flash/model"
CACHE_DIR="/mnt/localssd/dsv41_flash/cache/nightly_2e64d25d"
PATCH_FILE="${SCRIPT_DIR}/dsv41_h200_opt.patch"
OVERLAY_DIR=""
SPS_TABLE="${SCRIPT_DIR}/dspark_sps_h200_w4a8_2d.json"
HOST="0.0.0.0"
PORT="30000"
GPUS="all"
MAX_RUNNING_REQUESTS="256"
MEM_FRACTION_STATIC="0.80"
CONTAINER_NAME=""
ADMIN_API_KEY="dsv41admin"
NO_WAIT=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: launch_dsv41_h200.sh [OPTIONS]

Options:
  --profile PROFILE       champion (default) | static | baseline
  --runtime RUNTIME       docker (default) | enroot | bare
  --image IMAGE           Container image (default: lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d)
  --model PATH            Local NVMe path to DeepSeek-V4.1-Flash-1214 weights
  --cache-dir PATH        Local NVMe directory for FlashInfer/Triton/Inductor/SGLang/HF caches
  --patch PATH            Path to unified dsv41_h200_opt.patch (default: <script_dir>/dsv41_h200_opt.patch)
  --patch-dir PATH        Directory containing dsv41_h200_opt.patch (overrides --patch)
  --overlay PATH          Pre-patched host sglang repo to bind-mount over /sgl-workspace/sglang
                          (if omitted in docker mode, patch is applied idempotently inside container)
  --sps-table PATH        Path to 2D H200 SPS table JSON (default: <script_dir>/dspark_sps_h200_w4a8_2d.json)
  --host ADDR             Server bind address (default: 0.0.0.0)
  --port PORT             Server listen port (default: 30000)
  --gpus SPEC             Docker --gpus spec (default: all)
  --max-running-requests N  Max concurrent running requests (default: 256)
  --mem-fraction-static F KV cache static HBM fraction (default: 0.80)
  --name NAME             Docker container name (default: dsv41_h200_<profile>)
  --no-wait               Do not wait for /health_generate readiness after starting
  --dry-run               Print the exact command without executing
  -h, --help              Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --runtime) RUNTIME="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --model) MODEL_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --patch) PATCH_FILE="$2"; shift 2 ;;
    --patch-dir) PATCH_FILE="${2%/}/dsv41_h200_opt.patch"; shift 2 ;;
    --overlay) OVERLAY_DIR="$2"; shift 2 ;;
    --sps-table) SPS_TABLE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --max-running-requests) MAX_RUNNING_REQUESTS="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    --name) CONTAINER_NAME="$2"; shift 2 ;;
    --admin-api-key) ADMIN_API_KEY="$2"; shift 2 ;;
    --no-wait) NO_WAIT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PROFILE" in
  champion|static|baseline) ;;
  *) echo "Invalid --profile: $PROFILE (expected champion|static|baseline)" >&2; exit 2 ;;
esac
case "$RUNTIME" in
  docker|enroot|bare) ;;
  *) echo "Invalid --runtime: $RUNTIME (expected docker|enroot|bare)" >&2; exit 2 ;;
esac

if [[ -z "$CONTAINER_NAME" ]]; then
  CONTAINER_NAME="dsv41_h200_${PROFILE}"
fi

# ------------------------------------------------------------------------------
# Common NVMe Cache & Runtime Hygiene Env Vars (all profiles)
# ------------------------------------------------------------------------------
ENV_VARS=(
  "HOME=${CACHE_DIR}/home"
  "FLASHINFER_WORKSPACE_BASE=${CACHE_DIR}/flashinfer"
  "TRITON_CACHE_DIR=${CACHE_DIR}/triton"
  "TORCHINDUCTOR_CACHE_DIR=${CACHE_DIR}/inductor"
  "SGLANG_CACHE_DIR=${CACHE_DIR}/sglang"
  "XDG_CACHE_HOME=${CACHE_DIR}/xdg"
  "TVM_FFI_CACHE_DIR=${CACHE_DIR}/tvmffi"
  "TMPDIR=${CACHE_DIR}/tmp"
  "HF_HOME=${CACHE_DIR}/hf"
  "TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas"
  "PYTHONDONTWRITEBYTECODE=1"
  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "OMP_NUM_THREADS=8"
  "SGLANG_RUST_BUILD_MODE=never"
  "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"
  "TORCH_DIST_USE_NCCL2=0"
  "TORCH_NCCL_AVOID_RECORD_STREAMS=1"
)

# ------------------------------------------------------------------------------
# Profile-Specific Environment Variables & Server CLI Flags
# ------------------------------------------------------------------------------
SERVER_ARGS=(
  "--host" "${HOST}"
  "--port" "${PORT}"
  "--model-path" "${MODEL_DIR}"
  "--trust-remote-code"
  "--tp" "8"
  "--ep-size" "8"
  "--mem-fraction-static" "${MEM_FRACTION_STATIC}"
  "--attention-backend" "dsv4"
  "--moe-runner-backend" "flashinfer_mxfp4"
  "--enable-decoder-swa-bounded-replay"
  "--max-running-requests" "${MAX_RUNNING_REQUESTS}"
  "--reasoning-parser" "auto"
  "--tool-call-parser" "auto"
  "--enable-metrics"
  "--enable-cache-report"
)
if [[ -n "$ADMIN_API_KEY" ]]; then
  SERVER_ARGS+=("--admin-api-key" "${ADMIN_API_KEY}")
fi

if [[ "$PROFILE" == "baseline" ]]; then
  SERVER_ARGS+=("--cuda-graph-max-bs-decode" "64")
else
  # Shared SM90 Champion/Static Engine + 9 Core Kernel Patches (p1a..p9)
  ENV_VARS+=(
    "NCCL_NVLS_ENABLE=1"
    "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1"
    "SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1"
    "SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION=1"
    "SGLANG_OPT_DSV4_INDEXER_TP_SHARD=1"
    "SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1"
    "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=167936"
    # Patch p1a: DSpark wo_a TP8 fast linear
    "SGLANG_DSV41_WO_A_TP8_FAST=1"
    # Patch p2: SM90 mHC cluster/prefill/small-M dispatch
    "SGLANG_DSV41_MHC_SM90_OPT=1"
    # Patch p3 + p7 + p8b: SM90 zero-copy decode AR (2shot_push <= 8MB) + 64-block NVLS prefill AR
    "SGLANG_DSV41_MULTI_STREAM_BS_LIMIT=256"
    "SGLANG_SM90_AR_PULL_BLOCKS=132"
    "SGLANG_SM90_AR_TWO_SHOT_PUSH_MB=8"
    "SGLANG_SM90_AR_MC_BLOCKS=64"
    "SGLANG_SM90_AR_EAGER_MAX_MB=164"
    # Patch p5: SM90 38L low-ratio multi-stream overlap + DSpark fold
    "SGLANG_DSV41_SM90_OVERLAP_OPT=1"
    "SGLANG_DSV41_SM90_LOW_RATIO_MS_VERIFY=1"
    # Patch p6: SM90 FP8 TMA-aligned scales (eliminates 212x transpose_fp32)
    "SGLANG_DSV41_SM90_FP8_TMA_SCALES=1"
    # Patch p8a: SM90 block-level candidate mask (eliminates 402-805 MB repeat_interleave)
    "SGLANG_DSV41_SM90_BLOCK_CANDIDATE_MASK=1"
    # Patch p9: SM90 32-block NVLink vocab gather + fused softcap logits
    "SGLANG_SM90_NVLINK_AG_PULL_BLOCKS=32"
    "SGLANG_SM90_LM_HEAD_VOCAB_GATHER_ROWS=960"
    "SGLANG_SM90_LM_HEAD_FUSED_GATHER_SOFTCAP=1"
    # Safe minimal TP sync (p10 syncs compact budget+verify_lens; zero in-graph NCCL broadcast)
    "SGLANG_SPEC_TP_SYNC=init"
  )

  SERVER_ARGS+=(
    "--flashinfer-mxfp4-moe-precision" "fp8"
    "--speculative-algorithm" "DSPARK"
    "--speculative-dspark-block-size" "5"
    "--cuda-graph-max-bs-decode" "160"
    "--chunked-prefill-size" "16384"
    "--lm-head-vp-size" "8"
    "--enable-prefill-delayer"
    "--prefill-delayer-mode" "coalesce"
    "--prefill-delayer-fill-ratio" "0.5"
    "--prefill-delayer-ttft-ticks" "8"
  )

  if [[ "$PROFILE" == "champion" ]]; then
    # Patch p10 + p11: Deadlock-free compact verify TP sync + Ragged Grouped FP4 Indexer
    ENV_VARS+=(
      "SGLANG_RAGGED_VERIFY_MODE=compact"
      "SGLANG_DSPARK_COMPACT_TP_SYNC=1"
      "SGLANG_DSV41_SM90_RAGGED_GROUPED_INDEXER=1"
    )
    SERVER_ARGS+=(
      "--speculative-dspark-sps-table-path" "${SPS_TABLE}"
      "--speculative-dspark-align-verify-tokens-to-graph-tier"
    )
  fi
fi

# ------------------------------------------------------------------------------
# Prepare NVMe Cache Subdirectories
# ------------------------------------------------------------------------------
prepare_caches() {
  mkdir -p \
    "${CACHE_DIR}/home" \
    "${CACHE_DIR}/flashinfer" \
    "${CACHE_DIR}/triton" \
    "${CACHE_DIR}/inductor" \
    "${CACHE_DIR}/sglang" \
    "${CACHE_DIR}/xdg/torch/kernels" \
    "${CACHE_DIR}/tvmffi" \
    "${CACHE_DIR}/tmp" \
    "${CACHE_DIR}/hf"
}

wait_ready() {
  local url="http://127.0.0.1:${PORT}/health_generate"
  echo "[launch] Waiting for ${url} (cold JIT + CUDA graph capture takes ~7-10 min; warm cache ~3-4 min)..."
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -sf --max-time 5 "${url}" >/dev/null 2>&1; then
      local elapsed=$(( $(date +%s) - start_ts ))
      echo "[launch] READY on http://127.0.0.1:${PORT} in ${elapsed}s (profile=${PROFILE})."
      return 0
    fi
    if [[ "$RUNTIME" == "docker" ]]; then
      if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        echo "[launch] ERROR: container ${CONTAINER_NAME} exited before becoming ready. Last 40 log lines:" >&2
        docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
        return 1
      fi
    fi
    sleep 5
  done
}

# ------------------------------------------------------------------------------
# Runtime Dispatch
# ------------------------------------------------------------------------------
if [[ "$RUNTIME" == "bare" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "# [dry-run] Bare / in-container launch (profile=${PROFILE})"
    for kv in "${ENV_VARS[@]}"; do
      printf 'export %q\n' "$kv"
    done
    if [[ "$PROFILE" != "baseline" && -f "$PATCH_FILE" ]]; then
      echo "# Ensure patch applied once: git -C /sgl-workspace/sglang apply ${PATCH_FILE}"
    fi
    printf 'python3 -m sglang.launch_server'
    for a in "${SERVER_ARGS[@]}"; do printf ' %q' "$a"; done
    printf '\n'
    exit 0
  fi

  prepare_caches
  if [[ "$PROFILE" != "baseline" && -f "$PATCH_FILE" && -d /sgl-workspace/sglang ]]; then
    if ! grep -q "SGLANG_DSV41_SM90_RAGGED_GROUPED_INDEXER" /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py 2>/dev/null; then
      echo "[launch] Applying ${PATCH_FILE} to /sgl-workspace/sglang ..."
      git -C /sgl-workspace/sglang apply "${PATCH_FILE}"
    fi
  fi
  for kv in "${ENV_VARS[@]}"; do
    export "${kv?}"
  done
  exec python3 -m sglang.launch_server "${SERVER_ARGS[@]}"
fi

if [[ "$RUNTIME" == "enroot" ]]; then
  MOUNTS="${MODEL_DIR}:${MODEL_DIR}:ro,${CACHE_DIR}:${CACHE_DIR}:rw"
  if [[ -n "$OVERLAY_DIR" ]]; then
    MOUNTS="${MOUNTS},${OVERLAY_DIR}:/sgl-workspace/sglang:ro"
  elif [[ "$PROFILE" != "baseline" ]]; then
    MOUNTS="${MOUNTS},$(dirname "$PATCH_FILE"):$(dirname "$PATCH_FILE"):ro"
  fi
  if [[ "$PROFILE" == "champion" ]]; then
    MOUNTS="${MOUNTS},$(dirname "$SPS_TABLE"):$(dirname "$SPS_TABLE"):ro"
  fi

  INNER_CMD=""
  if [[ "$PROFILE" != "baseline" && -z "$OVERLAY_DIR" ]]; then
    INNER_CMD="if ! grep -q SGLANG_DSV41_SM90_RAGGED_GROUPED_INDEXER /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py 2>/dev/null; then git -C /sgl-workspace/sglang apply ${PATCH_FILE}; fi && "
  fi
  INNER_CMD="${INNER_CMD}exec python3 -m sglang.launch_server"
  for a in "${SERVER_ARGS[@]}"; do
    INNER_CMD="${INNER_CMD} $(printf '%q' "$a")"
  done

  SRUN_CMD=(
    srun --nodes=1 --ntasks=1 --gpus-per-node=8
    --container-image="${IMAGE}"
    --container-mounts="${MOUNTS}"
    --container-writable
    --export="ALL,$(IFS=,; echo "${ENV_VARS[*]}")"
    bash -lc "${INNER_CMD}"
  )
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "# [dry-run] Enroot + Slurm launch (profile=${PROFILE})"
    printf '%q ' "${SRUN_CMD[@]}"
    printf '\n'
    exit 0
  fi
  prepare_caches
  exec "${SRUN_CMD[@]}"
fi

# Default: Docker runtime
DOCKER_CMD=(
  docker run -d
  --name "${CONTAINER_NAME}"
  --gpus "${GPUS}"
  --network host
  --ipc host
  --shm-size 64g
  --cap-add SYS_NICE
  --ulimit memlock=-1
  --ulimit stack=67108864
  --user "$(id -u):$(id -g)"
  -w /tmp
  -v "${MODEL_DIR}:${MODEL_DIR}:ro"
  -v "${CACHE_DIR}:${CACHE_DIR}:rw"
)

if [[ "$PROFILE" == "champion" ]]; then
  DOCKER_CMD+=(-v "${SPS_TABLE}:${SPS_TABLE}:ro")
fi

if [[ -n "$OVERLAY_DIR" ]]; then
  DOCKER_CMD+=(-v "${OVERLAY_DIR}:/sgl-workspace/sglang:ro")
elif [[ "$PROFILE" != "baseline" ]]; then
  DOCKER_CMD+=(-v "${PATCH_FILE}:/tmp/dsv41_h200_opt.patch:ro")
fi

for kv in "${ENV_VARS[@]}"; do
  DOCKER_CMD+=(-e "${kv}")
done

if [[ "$PROFILE" != "baseline" && -z "$OVERLAY_DIR" ]]; then
  # Copy container sglang python tree to writable NVMe workdir & apply patch cleanly as non-root UID
  WORK_OVERLAY="${CACHE_DIR}/sglang_patched_2e64d25d"
  DOCKER_CMD+=(
    --entrypoint bash
    "${IMAGE}"
    -lc
    "set -euo pipefail
if [ ! -f '${WORK_OVERLAY}/.patched_v11' ]; then
  rm -rf '${WORK_OVERLAY}'
  cp -r /sgl-workspace/sglang '${WORK_OVERLAY}'
  git -C '${WORK_OVERLAY}' apply /tmp/dsv41_h200_opt.patch
  touch '${WORK_OVERLAY}/.patched_v11'
fi
export PYTHONPATH='${WORK_OVERLAY}/python':\${PYTHONPATH:-}
exec python3 -m sglang.launch_server $(printf '%q ' "${SERVER_ARGS[@]}")"
  )
else
  DOCKER_CMD+=(
    --entrypoint python3
    "${IMAGE}"
    -m sglang.launch_server
    "${SERVER_ARGS[@]}"
  )
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "# [dry-run] Docker launch (profile=${PROFILE})"
  printf '%q ' "${DOCKER_CMD[@]}"
  printf '\n'
  exit 0
fi

prepare_caches
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[launch] Stopping existing container ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi
echo "[launch] Starting ${CONTAINER_NAME} (profile=${PROFILE}, image=${IMAGE})..."
"${DOCKER_CMD[@]}"
if [[ "$NO_WAIT" -eq 0 ]]; then
  wait_ready
fi
