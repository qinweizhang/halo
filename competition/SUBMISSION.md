# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen-Image-2.1`
- Best-use tracks: none
- Team lead: @qinweizhang
- Branch of the public fork that holds the final code: `work-qwen-image`

## What changed and why

Halo trains autoregressive language and vision-language models and ships without `diffusers`. We added `Qwen/Qwen-Image-2.1` in PyTorch under `halo/models/qwen_image/`, covering the 32-layer block-causal DiT, the 64-channel RGBA VAE, the Euler flow scheduler, and `Qwen3-VL` conditioning. We also added `FlowMatchingSFTTrainer` and `FlowDPOTrainer` under `halo/trainers/flow_matching.py` on Halo's `DistributedTrainerMixin`, with CPU latent pre-encoding, FSDP2 sharding, and zero-VRAM reference predictions via `disable_adapter()`.

Off-policy Flow-SFT on foreign edited target images degraded `Qwen/Qwen-Image-2.1` from `6.72` to `6.0075`, and two-stage SFT followed by Flow-DPO only partially recovered from `6.5125` to `6.3375`. Skipping off-policy SFT and training Direct On-Policy Flow-DPO on 224 swap-consistent preference pairs mined from Base rollouts by our `ft-mistral` referee (`jschoormans/ministral3-8b-image-referee-v6-lora`) raised the order-averaged score across all splits while preserving glyph sharpness.

## Result

Measured on 1× NVIDIA H200 in Halo 1.3.0 across 100 unseen scenes, comprising 40 disjoint in-domain scenes and 60 external OOD scenes from `EditScore/EditReward-Bench`. Every matchup runs 200 bidirectional verdicts at 512px, 20 Euler steps, matched seeds `42 + idx * 17`, and `repeats: 1`. At step 180 on all 100 scenes, Direct Flow-DPO v2 scored `22W-71T-7L`, a `75.9%` decisive win rate, and `93.0%` non-loss.

| Measured point | Base (0-10) | Trained (0-10) |
|---|---:|---:|
| **Headline: Direct Flow-DPO v2 step 180 vs Base (all 100 scenes)** | `6.23` | `6.7375` |
| Direct Flow-DPO v2 step 120 vs Base (all 100 scenes) | `6.3` | `6.835` |
| Direct Flow-DPO v2 step 180 vs Base (ID 40 scenes) | `6.0187` | `6.5625` |
| Direct Flow-DPO v2 step 180 vs Base (OOD 60 scenes) | `6.3708` | `6.8542` |
| Direct Flow-DPO v2 step 120 vs Base (OOD 60 scenes) | `6.3958` | `7.0083` |
| Direct Flow-DPO v2 step 180 vs Base (unique 53 prompts) | `6.1047` | `6.6244` |
| Ablation: Direct Flow-DPO v1 (`w_sft=25.0`, 100 scenes) | `6.5825` | `6.595` |
| Ablation: Two-Stage Off-Policy SFT+DPO (100 scenes) | `6.5125` | `6.3375` |
| Ablation: Off-Policy Flow-SFT (100 scenes) | `6.72` | `6.0075` |

## How to reproduce

```bash
python scripts/image_referee/eval_qwen_image_editing.py \
  --model Qwen/Qwen-Image-2.1 \
  --dpo_adapter jschoormans/qwen-image-2.1-direct-flow-dpo-lora \
  --id_eval_dataset jschoormans/qwen-image-2.1-eval-id40 \
  --id_scenes 40 --ood_scenes 60 --resolution 512 --steps 20 --seed 42 \
  --referee_model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --referee_adapter jschoormans/ministral3-8b-image-referee-v6-lora \
  --output_dir /tmp/eval_qwen_image_direct_dpo_v2
```

Requires 1× H200 in the Halo 1.3.0 image and finishes in about 13 minutes. Training finishes in about 14 minutes with `halo launch preference/flow-dpo examples/preference/qwen_image/flow-dpo-qwen-image-2.1-direct-v2.yaml -n 1 --output_dir=/tmp/qwen-image-2.1-direct-flow-dpo-v2 --report_to=none`.

## What it builds on

- `huggingface/diffusers`, Apache-2.0: `QwenImage21Transformer2DModel`, `AutoencoderKLQwenImage21`, `FlowMatchEulerDiscreteScheduler`, and `QwenImage21Pipeline`, adapted to PyTorch.
- `Qwen/Qwen-Image-2.1`, Apache-2.0, revision `d26bb61231c3`.
- `TIGER-Lab/EditReward-Data`, Apache-2.0, revision `32910be2574e`, and `EditScore/EditReward-Bench`, revision `7dc4a0ff83c1`.
- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0, revision `fb3313d27dd7`.

## Limits

- Evaluated with our fine-tuned VLM referee using swap-invariant verdicts rather than a blind human rating panel.
- Square 512px inference cannot fulfill canvas aspect-ratio requests, accounting for the lone ID loss on Scene #037 requesting 9:16.
- Context, Pipeline, and Expert Parallelism are not enabled for `Qwen-Image-2.1`; runs use single-GPU or FSDP2 data parallelism.

## Acknowledgment

- Rules read and accepted by: @jschoormans, 2026-12-02
