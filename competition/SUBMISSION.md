# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: none
- Team lead: @qinweizhang
- Branch of the public fork that holds the final code: `work`

## What changed and why

Unmodified `mistralai/Ministral-3-8B-Instruct-2512-BF16` exhibits strong right-position bias when judging candidate image edits, getting both presentation orders right on only `2.0%` to `25.0%` of scenes. We post-trained it in Halo 1.3.0 with `all-linear` LoRA at rank 32, adapting the Pixtral vision encoder, multimodal projector, and Ministral-3 language backbone on 5,000 swap-balanced rows combining 4,000 high-margin `TIGER-Lab/EditReward-Data` pairs and 1,000 controlled synthetic-defect pairs from `osunlp/MagicBrush` `train`. We also built a seeded 3D Blender proportion benchmark suite and evaluated transfer across unseen photographs, 3D renders, and real-world virtual staging rooms.

## Result

Measured on 1× NVIDIA H200 in Halo 1.3.0 with greedy decoding, `seed: 42`, and `repeats: 1`. Strict `both_ok` requires selecting the true winner in both `(A, B)` and `(B, A)` orders.

| Measured point | Base (%) | Trained (%) |
|---|---:|---:|
| **Headline: EditScore/EditReward-Bench OOD `both_ok` (80 scenes, `sft-v6`)** | `25.0` | `70.0` |
| EditScore/EditReward-Bench OOD pairwise accuracy (80 scenes, `sft-v6`) | `60.62` | `77.5` |
| EditScore/EditReward-Bench OOD `both_ok` (80 scenes, `sft-v4` ablation) | `25.0` | `73.75` |
| Frozen EditReward-v2 `both_ok` (50 scenes, `sft-v6`) | `10.0` | `56.0` |
| Unseen MagicBrush dev synthetic defects `both_ok` (40 scenes, `sft-v6`) | `5.0` | `95.0` |
| Zero-shot 3D Blender Simple `both_ok` (100 scenes, paired, `sft-v6`) | `3.0` | `52.0` |
| Zero-shot 3D Blender Furnished `both_ok` (100 scenes, paired, `sft-v6`) | `2.0` | `76.0` |
| Real-world Funda virtual staging `both_ok` (24 labelled tasks, `sft-v6`) | `16.67` | `45.83` |
| General text capability check (10 prompts, `sft-v6`) | `90.0` | `90.0` |
| Ablation: Blender-only SFT on Funda staging `both_ok` (24 tasks) | `16.67` | `12.5` |
| Ablation: Blender-only SMPO on Funda staging `both_ok` (24 tasks) | `16.67` | `20.83` |

## How to reproduce

```bash
python scripts/image_referee/eval_editreward_bench.py \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path jschoormans/ministral3-8b-image-referee-v6-lora \
  --num_scenes 80 --output_json /tmp/eval_erbench_v6.json
```

Omit `--adapter_path` to score the base model. Runs in about 15 minutes on 1× H200 in Halo 1.3.0. Full training runs with `halo launch sft examples/sft/image_referee/ministral3-8b-image-referee-v6-public.yaml -n 1 --output_dir=/tmp/ministral3-8b-sft-v6 --report_to=none`.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0, revision `fb3313d27dd7`.
- `TIGER-Lab/EditReward-Data`, Apache-2.0, revision `32910be2574e`.
- `osunlp/MagicBrush`, CC BY 4.0, revision `6c254560879d`.
- `EditScore/EditReward-Bench`, revision `7dc4a0ff83c1`.

## Limits

- The tested `EditScore/EditReward-Bench` sample is concentrated on `prompt_following` rather than uniform coverage of all failure categories.
- Halo VLM SMPO stayed flat over SFT on structured JSON outputs because length-normalized log-probabilities diluted the winner token across boilerplate tokens.
- Blender-only adapters did not transfer to real Funda room photographs.

## Acknowledgment

- Rules read and accepted by: @jschoormans, 2026-12-02
