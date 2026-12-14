#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env_profiles.sh"
supervised_sft_load_profile

TRAIN_FILE=${TRAIN_FILE:?Set TRAIN_FILE to a verl SFT parquet}
VAL_FILE=${VAL_FILE:-null}
RUN_NAME=${RUN_NAME:-supervised_sft_$(date +%Y%m%d_%H%M%S)}
RUN_DIR=${RUN_DIR:-$OUT_ROOT/checkpoints/$RUN_NAME}
LOG_DIR=${LOG_DIR:-$OUT_ROOT/logs}
LOG=${LOG:-$LOG_DIR/${RUN_NAME}.log}
PORT=${PORT:-$((29500 + RANDOM % 1000))}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
MAX_LENGTH=${MAX_LENGTH:-36864}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-$MAX_LENGTH}
ULYSSES_SEQUENCE_PARALLEL_SIZE=${ULYSSES_SEQUENCE_PARALLEL_SIZE:-1}
TILED_MLP_ENABLED=${TILED_MLP_ENABLED:-false}
TILED_MLP_NUM_SHARDS=${TILED_MLP_NUM_SHARDS:-4}
FUSED_KERNELS_ENABLED=${FUSED_KERNELS_ENABLED:-true}
FUSED_KERNELS_BACKEND=${FUSED_KERNELS_BACKEND:-torch}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
LR=${LR:-1e-5}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine}
LR_WARMUP_STEPS_RATIO=${LR_WARMUP_STEPS_RATIO:-0.1}
OPTIM_BETAS=${OPTIM_BETAS:-[0.9,0.95]}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:--1}
DROP_LAST=${DROP_LAST:-false}
NUM_WORKERS=${NUM_WORKERS:-0}
AUTO_REMAP_PARQUET_PATHS=${AUTO_REMAP_PARQUET_PATHS:-1}
AUTO_DISABLE_SMALL_VAL=${AUTO_DISABLE_SMALL_VAL:-1}
DRY_RUN=${DRY_RUN:-0}
ALLOW_UNDERSIZED_SMOKE=${ALLOW_UNDERSIZED_SMOKE:-0}

if (( NPROC_PER_NODE < 4 )) && [[ "$ALLOW_UNDERSIZED_SMOKE" != "1" ]]; then
  echo "ERROR: NPROC_PER_NODE=$NPROC_PER_NODE is not allowed for SUPERVISED Qwen3.5 SFT. Use 4+ GPUs for FSDP, or set ALLOW_UNDERSIZED_SMOKE=1 only for explicit debugging." >&2
  exit 2
fi
if (( TRAIN_BATCH_SIZE < NPROC_PER_NODE )); then
  echo "ERROR: TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE must be >= NPROC_PER_NODE=$NPROC_PER_NODE so every FSDP rank receives data." >&2
  exit 2
fi

TRAIN_FILE=$(supervised_sft_map_path "$TRAIN_FILE")
VAL_FILE=$(supervised_sft_map_path "$VAL_FILE")
supervised_sft_require_path TRAIN_FILE "$TRAIN_FILE"
supervised_sft_require_path VAL_FILE "$VAL_FILE"
supervised_sft_require_path VERL_ROOT "$VERL_ROOT"
if ! command -v "$PYTHON" >/dev/null; then
  echo "Missing Python interpreter: $PYTHON" >&2
  exit 3
fi
supervised_sft_require_path MODEL_PATH "$MODEL_PATH"

if [[ "$AUTO_REMAP_PARQUET_PATHS" == "1" && -n "$SUPERVISED_SFT_DATA_PREFIX_FROM" ]]; then
  REMAP_ROOT=${REMAP_ROOT:-$OUT_ROOT/path_mapped/$SUPERVISED_SFT_PROFILE_RESOLVED}
  mkdir -p "$REMAP_ROOT"
  remap_one() {
    local label="$1"
    local src="$2"
    if [[ -z "$src" || "$src" == "null" ]]; then
      echo "$src"
      return 0
    fi
    local stem
    stem="$(basename "${src%.parquet}")"
    local out="$REMAP_ROOT/${stem}.${label}.parquet"
    "$PYTHON" "$SCRIPT_DIR/remap_multimodal_parquet_paths.py" \
      --input "$src" \
      --output "$out" \
      --map "$SUPERVISED_SFT_DATA_PREFIX_FROM=$SUPERVISED_SFT_DATA_PREFIX_TO" \
      --check-images >/dev/null
    echo "$out"
  }
  TRAIN_FILE=$(remap_one train "$TRAIN_FILE")
  VAL_FILE=$(remap_one val "$VAL_FILE")
fi

parquet_rows() {
  local parquet="$1"
  "$PYTHON" - "$parquet" <<'PY_ROWS'
import pandas as pd
import sys
print(len(pd.read_parquet(sys.argv[1])))
PY_ROWS
}

if [[ "$AUTO_DISABLE_SMALL_VAL" == "1" && -n "$VAL_FILE" && "$VAL_FILE" != "null" ]]; then
  VAL_ROWS=$(parquet_rows "$VAL_FILE")
  if (( VAL_ROWS < NPROC_PER_NODE )); then
    echo "WARN: VAL_FILE has $VAL_ROWS rows but NPROC_PER_NODE=$NPROC_PER_NODE; disabling validation to avoid an empty distributed val dataloader." >&2
    VAL_FILE=null
    TEST_FREQ=-1
  fi
fi

mkdir -p "$LOG_DIR" "$OUT_ROOT/checkpoints"
cd "$VERL_ROOT"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export VERL_NCCL_TIMEOUT_SECONDS="${VERL_NCCL_TIMEOUT_SECONDS:-7200}"
export FLA_TILELANG="${FLA_TILELANG:-0}"
if [[ -n "${SUPERVISED_SFT_NCCL_SOCKET_IFNAME:-}" ]]; then
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SUPERVISED_SFT_NCCL_SOCKET_IFNAME}"
fi
if [[ -n "${SUPERVISED_SFT_CUDART_SO_PATH:-}" && -e "${SUPERVISED_SFT_CUDART_SO_PATH}" ]]; then
  export VLLM_CUDART_SO_PATH="${VLLM_CUDART_SO_PATH:-$SUPERVISED_SFT_CUDART_SO_PATH}"
fi
if [[ "${KEEP_PYTORCH_CUDA_ALLOC_CONF:-0}" != "1" ]]; then
  unset PYTORCH_CUDA_ALLOC_CONF
fi

echo "RUN_NAME=$RUN_NAME"
echo "RUN_DIR=$RUN_DIR"
echo "LOG=$LOG"
echo "TRAIN_FILE=$TRAIN_FILE"
echo "VAL_FILE=$VAL_FILE"
echo "PROFILE=$SUPERVISED_SFT_PROFILE_RESOLVED"
echo "PYTHON=$PYTHON"
echo "MODEL_PATH=$MODEL_PATH"
echo "AUTO_REMAP_PARQUET_PATHS=$AUTO_REMAP_PARQUET_PATHS AUTO_DISABLE_SMALL_VAL=$AUTO_DISABLE_SMALL_VAL DRY_RUN=$DRY_RUN"
echo "LR=$LR TOTAL_EPOCHS=$TOTAL_EPOCHS TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE MICRO=$MICRO_BATCH_SIZE_PER_GPU ULYSSES_SP=$ULYSSES_SEQUENCE_PARALLEL_SIZE TILED_MLP=$TILED_MLP_ENABLED TILED_MLP_SHARDS=$TILED_MLP_NUM_SHARDS FUSED_KERNELS=$FUSED_KERNELS_ENABLED FUSED_BACKEND=$FUSED_KERNELS_BACKEND LR_SCHEDULER_TYPE=$LR_SCHEDULER_TYPE LR_WARMUP_STEPS_RATIO=$LR_WARMUP_STEPS_RATIO OPTIM_BETAS=$OPTIM_BETAS"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN=1; finished SUPERVISED SFT preflight without launching torch.distributed.run."
  exit 0
fi

PYTHONPATH="$VERL_ROOT" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled "$PYTHON" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:$PORT \
  -m verl.trainer.sft_trainer \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
  data.max_length="$MAX_LENGTH" \
  data.truncation=error \
  data.pad_mode=no_padding \
  data.num_workers="$NUM_WORKERS" \
  data.use_dynamic_bsz=false \
  data.max_token_len_per_gpu="$MAX_TOKEN_LEN_PER_GPU" \
  +data.wsi_fulltrace=true \
  data.enable_thinking_default=true \
  data.ignore_input_ids_mismatch=true \
  +data.drop_last="$DROP_LAST" \
  model.path="$MODEL_PATH" \
  model.trust_remote_code=true \
  model.use_remove_padding=true \
  model.enable_activation_offload=true \
  model.tiled_mlp.enabled="$TILED_MLP_ENABLED" \
  model.tiled_mlp.num_shards="$TILED_MLP_NUM_SHARDS" \
  model.use_fused_kernels="$FUSED_KERNELS_ENABLED" \
  model.fused_kernel_options.impl_backend="$FUSED_KERNELS_BACKEND" \
  +model.override_config._attn_implementation=flash_attention_2 \
  +model.override_config.attn_implementation=flash_attention_2 \
  engine.model_dtype=bf16 \
  engine.dtype=bfloat16 \
  engine.use_torch_compile=false \
  engine.ulysses_sequence_parallel_size="$ULYSSES_SEQUENCE_PARALLEL_SIZE" \
  engine.optimizer_offload=true \
  engine.param_offload=true \
  optim.lr="$LR" \
  optim.lr_scheduler_type="$LR_SCHEDULER_TYPE" \
  optim.lr_warmup_steps_ratio="$LR_WARMUP_STEPS_RATIO" \
  optim.betas="$OPTIM_BETAS" \
  trainer.total_epochs="$TOTAL_EPOCHS" \
  trainer.logger='["console"]' \
  trainer.default_local_dir="$RUN_DIR" \
  trainer.n_gpus_per_node="$NPROC_PER_NODE" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" 2>&1 | tee "$LOG"
