#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
TRAIN_FILE=${TRAIN_FILE:-}
VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
MODEL_PATH=${MODEL_PATH:-}
TOOL_CONFIG_PATH=${TOOL_CONFIG_PATH:-$ROOT/configs/tools.yaml}
AGENT_LOOP_CONFIG_PATH=${AGENT_LOOP_CONFIG_PATH:-$ROOT/configs/agent_loops.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/output/rl}
AUDIT_PATH=${AUDIT_PATH:-$OUTPUT_DIR/rollout_audit.jsonl}

export PYTHONPATH="$ROOT:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export VERL_USE_EXTERNAL_MODULES=scripts.trajectory_rl_wsi
export WSI_FEATURE_ROOT=${WSI_FEATURE_ROOT:-}
export WSI_ARTIFACT_ROOT=${WSI_ARTIFACT_ROOT:-$OUTPUT_DIR/artifacts}
export KEEP_MODEL_PATH=${KEEP_MODEL_PATH:-}
export WSI_TOOL_DEVICE=${WSI_TOOL_DEVICE:-cuda:0}
export WSI_TRAJECTORY_RL_AUDIT_PATH="$AUDIT_PATH"

ROLLOUT_N=${ROLLOUT_N:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-32768}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-36864}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-36864}
N_GPUS=${N_GPUS:-4}
FSDP_SIZE=${FSDP_SIZE:-$N_GPUS}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-null}
ACTOR_LR=${ACTOR_LR:-1e-6}
PROJECT_NAME=${PROJECT_NAME:-agentic-wsi-rl}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-simplified-trajectory-reward}
TRAINER_LOGGER=${TRAINER_LOGGER:-'[console]'}
EVAL_ONLY=${EVAL_ONLY:-0}

cmd=(
  "$PYTHON_BIN" -m verl.trainer.main_ppo
  algorithm.adv_estimator=wsi_trajectory_rl
  algorithm.use_kl_in_reward=false
  +algorithm.filter_groups.enable=false
  +algorithm.wsi_trajectory_rl.tool_protocol_weight=1.0
  +algorithm.wsi_trajectory_rl.audit_path="$AUDIT_PATH"
  +algorithm.wsi_trajectory_rl.expected_group_size="$ROLLOUT_N"
  data.train_files="[$TRAIN_FILE]"
  data.val_files="[$VAL_FILE]"
  data.train_batch_size="$TRAIN_BATCH_SIZE"
  data.max_prompt_length="$MAX_PROMPT_LENGTH"
  data.max_response_length="$MAX_RESPONSE_LENGTH"
  data.return_raw_chat=true
  data.shuffle=false
  data.filter_overlong_prompts=true
  data.truncation=error
  data.tool_config_path="$TOOL_CONFIG_PATH"
  +data.need_tools_kwargs=true
  +data.apply_chat_template_kwargs.enable_thinking=true
  actor_rollout_ref.model.path="$MODEL_PATH"
  actor_rollout_ref.model.use_remove_padding=true
  actor_rollout_ref.model.enable_gradient_checkpointing=true
  actor_rollout_ref.actor.freeze_vision_tower=false
  actor_rollout_ref.actor.strategy=fsdp
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE"
  actor_rollout_ref.actor.fsdp_config.param_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true
  actor_rollout_ref.actor.use_dynamic_bsz=true
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOKEN_LEN_PER_GPU"
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE"
  actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR"
  actor_rollout_ref.actor.optim.weight_decay=0.01
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
  actor_rollout_ref.actor.use_kl_loss=false
  actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.clip_ratio_low=0.2
  actor_rollout_ref.actor.clip_ratio_high=0.28
  actor_rollout_ref.actor.clip_ratio_c=10.0
  actor_rollout_ref.actor.loss_agg_mode=token-mean
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.n="$ROLLOUT_N"
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images=16
  actor_rollout_ref.rollout.multi_turn.enable=true
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=12
  actor_rollout_ref.rollout.multi_turn.max_user_turns=12
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048
  actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=middle
  actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG_PATH"
  actor_rollout_ref.rollout.agent.num_workers=1
  +actor_rollout_ref.rollout.agent.agent_loop_manager_class=scripts.trajectory_rl_wsi.agent_loop_manager.WsiTrajectoryRLAgentLoopManager
  actor_rollout_ref.rollout.agent.default_agent_loop=wsi_trajectory_rl_rl_12turn
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG_PATH"
  critic.enable=false
  reward.reward_manager.source=register
  reward.reward_manager.name=wsi_trajectory_rl
  reward.reward_model.enable=false
  +reward.reward_kwargs.simplified_effective=true
  +reward.reward_kwargs.overlong_buffer_cfg.enable=false
  trainer.balance_batch=true
  trainer.n_gpus_per_node="$N_GPUS"
  trainer.nnodes=1
  trainer.total_epochs="$TOTAL_EPOCHS"
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS"
  trainer.save_freq=-1
  trainer.test_freq=-1
  trainer.val_before_train=false
  trainer.resume_mode=disable
  trainer.logger="$TRAINER_LOGGER"
  trainer.project_name="$PROJECT_NAME"
  trainer.experiment_name="$EXPERIMENT_NAME"
  trainer.default_local_dir="$OUTPUT_DIR"
)

if [[ "$EVAL_ONLY" == 1 ]]; then
  cmd+=(trainer.val_only=true trainer.val_before_train=true)
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

for required in "$TRAIN_FILE" "$VAL_FILE" "$MODEL_PATH/config.json" \
  "$TOOL_CONFIG_PATH" "$AGENT_LOOP_CONFIG_PATH" "$WSI_FEATURE_ROOT" \
  "$KEEP_MODEL_PATH"; do
  [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 3; }
done
mkdir -p "$OUTPUT_DIR" "$WSI_ARTIFACT_ROOT"
cd "$ROOT"
exec "${cmd[@]}"
