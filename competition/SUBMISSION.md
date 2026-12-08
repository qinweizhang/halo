# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen-Image-2.1
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @qinweizhang
- Branch of the public fork that holds the final code: work-qwen-image

## What changed and why

Halo trains autoregressive language models and vision-language models, and ships without `diffusers`. We added `Qwen/Qwen-Image-2.1` as a `PreTrainedModel` in PyTorch under `halo/models/qwen_image/`, covering the 32-layer block-causal DiT, the 64-channel RGBA VAE, the Euler flow-matching scheduler, and `Qwen3-VL` conditioning. We also added `FlowMatchingSFTTrainer` and `FlowDPOTrainer` under `halo/trainers/flow_matching.py` on Halo's `DistributedTrainerMixin`, with FSDP2 per-layer sharding and PEFT LoRA adapter save and exact resume. Both scripts pre-encode frozen `Qwen3-VL` hidden states and VAE latents once so DiT optimization runs without holding the frozen towers in GPU memory. This lets Halo post-train `Qwen-Image-2.1` on image-editing datasets and preference pairs ranked by our Ministral-3-8B Image Referee.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- `huggingface/diffusers` (Apache-2.0): `QwenImage21Transformer2DModel`, `AutoencoderKLQwenImage21`, `FlowMatchEulerDiscreteScheduler`, and `QwenImage21Pipeline`, adapted to PyTorch and `transformers.PreTrainedModel`.
- `Qwen/Qwen-Image-2.1` (Apache-2.0): base image generation and editing checkpoint.

## Limits

- Context Parallelism (`CP`), Pipeline Parallelism (`PP`), and Expert Parallelism (`EP`) are not enabled for `Qwen-Image-2.1`; runs use single-GPU or FSDP2 data parallelism.
- Multi-sample micro-batches require a shared image resolution per batch so the block-causal joint sequence shares one spatial layout; mixed-aspect-ratio datasets train at `per_device_train_batch_size: 1` with gradient accumulation or fixed resolution resizing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @jschoormans, 2026-12-02
