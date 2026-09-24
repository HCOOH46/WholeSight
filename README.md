# WholeSight

## Components

- Multimodal SFT data normalization, splitting, path remapping, training, and
  checkpoint export.
- Tool-augmented RL rollout with navigation and crop tools.
- Native WSI runtime, feature retrieval, crop rendering, tool schemas, session
  management, and fulltrace terminal protocol.
- Trajectory reward
  `R = R_acc + R_fmt`.
- DAPO-style policy optimization with asymmetric clipping, token-level
  loss aggregation, no KL reward or KL loss, and no overlong shaping.
  Dynamic group filtering is disabled.
- Validation-only rollout and offline evaluation entry points.
- Reward, protocol, rollout, transport, and model-runtime tests.
- `Search` is called `NavigateWithKeepTool`, Crop_view is called `CropViewTool`

## SFT

Expected SFT rows contain a complete `messages` trajectory and multimodal image
references compatible with verl's multi-turn SFT loader.

```bash
export VERL_ROOT=$PWD
export PYTHON=python3
export MODEL_PATH=/path/to/model
export OUT_ROOT=/path/to/output
export TRAIN_FILE=/path/to/train.parquet
export VAL_FILE=/path/to/val.parquet
bash scripts/supervised_train/run_supervised_sft.sh
```

## RL

Expected RL rows contain `prompt`, `reward_model.ground_truth`, `agent_name`,
and generic `extra_info` bindings for the slide and feature files. Dataset
provenance is neither required nor consumed by the reward.

The default prompt batch size is BS=18 (`TRAIN_BATCH_SIZE=18`), with
`PPO_MINI_BATCH_SIZE=18` and 8 rollouts per prompt (144 trajectories per batch).

```bash
export MODEL_PATH=/path/to/sft-model
export TRAIN_FILE=/path/to/train.parquet
export VAL_FILE=/path/to/val.parquet
export WSI_FEATURE_ROOT=/path/to/features
export WSI_ARTIFACT_ROOT=/path/to/runtime-artifacts
export KEEP_MODEL_PATH=/path/to/feature-encoder
bash scripts/run_rl.sh
```

Render the trainer command without loading a model:

```bash
DRY_RUN=1 bash scripts/run_rl.sh
```

## Evaluation

```bash
export TEST_FILE=/path/to/test.parquet
export MODEL_PATH=/path/to/model
export WSI_FEATURE_ROOT=/path/to/features
export KEEP_MODEL_PATH=/path/to/feature-encoder
bash scripts/run_eval.sh
```
