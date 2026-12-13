# Package Components

## Supervised fine-tuning

- prepared trajectory loading and splitting;
- optional external path remapping;
- multi-turn multimodal SFT trainer entry point;
- grid launcher and log summary utilities;
- FSDP checkpoint export to a standard model directory.

## Reinforcement learning

- choice-question manifest to RL Parquet compiler;
- twelve-turn tool-agent rollout;
- trajectory trace and marker transport;
- simplified trajectory reward;
- group-relative advantage estimation;
- synchronous training launcher and validation-only launcher;
- reward and rollout monitoring.

## Harness

- WSI session server;
- feature retrieval and text encoding;
- navigation and crop tools;
- tool schema and argument validation;
- multimodal observation rendering;
- terminal and force-final protocols;
- single-agent and multi-agent evaluation loops.

## Verification

- reward, advantage, marker, monitoring, and agent-manager tests;
- fulltrace protocol tests;
- model runtime and packed-attention tests.

## Run WholeSight

Set the model and data paths in the linked README sections before running
each command from the repository root.

| Stage | Command |
| --- | --- |
| [Supervised fine-tuning](README.md#sft) | `bash scripts/supervised_train/run_supervised_sft.sh` |
| [Online RL](README.md#rl) | `bash scripts/run_rl.sh` |
| [Evaluation](README.md#evaluation) | `bash scripts/run_eval.sh` |
