# WholeSight

## Components

- Multimodal SFT from prepared trajectories, optional path remapping, training, and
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

Run the commands from the repository root after replacing the example paths
with your local model, dataset, and output directories.

## SFT

Use the prepared teacher-trajectory Parquet directly. Each row contains a
complete `messages` trajectory with image references and the `tools` schemas.
Both native lists and JSON-encoded lists are supported. SFT and RL use the
same Qwen3.5 fulltrace template, `navigate_with_keep` and `crop_view`.
The legacy SUPERVISED converter uses a different protocol and is only for
archived data.

```bash
export VERL_ROOT="$PWD"
export PYTHON=python3
export MODEL_PATH=/path/to/Qwen3.5-9B
export OUT_ROOT=/path/to/output/sft
export TRAIN_FILE=/path/to/sft/train.parquet
export VAL_FILE=/path/to/sft/val.parquet
bash scripts/supervised_train/run_supervised_sft.sh
```

## RL

Use prepared choice Parquet or convert one JSON object per question from a
JSONL manifest. Each record supplies `case_id`, `question`, `question_kind`
(`choice`), `options`, `slide_id`, `slide_path`, `feature_path` and
`artifacts_path`. Under `metadata.dataset_record`, provide the option label
in `answer` and its zero-based `answer_index`. If present, `answer_text`
must match the selected option.

```bash
PYTHONPATH=.:src python3 -m neutral_open.wsi_agent.verl_rl_data \
  --manifest train.jsonl --output train.parquet --split train --batch-size 18
```

For manifests without `artifacts_path`, pass `--artifacts-root DIR` with
`DIR/wsi_<slide_id>/artifacts.json` for each slide. The compiler reads the
KEEP manifest and binds both tools to the same slide and feature digests.
The runtime verifies the paired coordinates and accepts FP16 and FP32 H5
features. Search uses fixed 16 × 16 windows with at least 26 tissue patches.
A slide with no eligible window returns `no_navigation_windows`.

Start online RL from the exported SFT model. The command uses 18 prompts
and 8 rollouts per prompt (144 trajectories per batch). The launcher
disables checkpoint saving by default.

```bash
export MODEL_PATH=/path/to/sft-model
export TRAIN_FILE=/path/to/rl/train.parquet
export VAL_FILE=/path/to/rl/val.parquet
export WSI_FEATURE_ROOT=/path/to/features
export OUTPUT_DIR=/path/to/output/rl
export WSI_ARTIFACT_ROOT="$OUTPUT_DIR/artifacts"
export KEEP_MODEL_PATH=/path/to/feature-encoder
TRAIN_BATCH_SIZE=18 PPO_MINI_BATCH_SIZE=18 ROLLOUT_N=8 bash scripts/run_rl.sh
```

## Evaluation

The primary validation metric is `acc`, the mean of the binary answer
correctness field `r_answer` over questions. Multiply by 100 for a percentage.
Protocol bonuses and process penalties contribute to training reward only.

```bash
export TEST_FILE=/path/to/test.parquet
export MODEL_PATH=/path/to/wholesight-model
export WSI_FEATURE_ROOT=/path/to/features
export OUTPUT_DIR=/path/to/output/eval
export WSI_ARTIFACT_ROOT="$OUTPUT_DIR/artifacts"
export KEEP_MODEL_PATH=/path/to/feature-encoder
bash scripts/run_eval.sh
```
