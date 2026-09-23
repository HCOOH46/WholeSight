# Package Components

## Supervised fine-tuning

- data normalization and splitting;
- optional external path remapping;
- multi-turn multimodal SFT trainer entry point;
- grid launcher and log summary utilities;
- FSDP checkpoint export to a standard model directory.

## Reinforcement learning

- generic RL row compiler;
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
- model runtime and packed-attention tests;
- dry-run launch paths for SFT, RL, and evaluation.
