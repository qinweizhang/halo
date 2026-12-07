# Blender referee SFT and SMPO run

## What ran

On 2026-12-07, one Hugging Face Jobs H200 run trained and evaluated the image
referee under `qzhang`:

- Job: [referee-blender-20261207-084252](https://huggingface.co/jobs/qzhang/6b1671fd5f905d9800642cc2)
- Halo image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision
  `fb3313d27dd71163eb24636a1845883489b542f2`
- SFT: 120 steps, LoRA rank 32, `all-linear`, learning rate `2.5e-5`;
  completed with train loss `0.2022`.
- Preference stage: 100 Halo SMPO steps from the merged SFT model, LoRA rank 32,
  `all-linear`, learning rate `2e-5`; completed with train loss `0.1968`.
- GPU runtime: 4,961 seconds (82.7 minutes). At the last checked H200 rate of
  $5/hour, estimated compute was **$6.89**. This excludes storage and billing
  adjustments; the account billing page is authoritative. The job had one
  attempt and a 7,200-second timeout (a $10 compute ceiling at that rate).

This is SFT followed by **SMPO preference optimization**. It is not online GRPO:
the job did not sample new edits or run online rollouts. SMPO trained the referee
to prefer the labeled verdict over an inverted-winner verdict.

## Training set

The raw Blender set contains 300 scenes, each with a source and two candidate
edits (900 PNGs, 512×512). It uses seed `20261208` and the proportion-distortion
failure mode: both candidates follow a recoloring request, while one also
stretches or compresses the object. Scene-level splits were fixed before
rendering: 270 train and 30 validation scenes. Both candidate orders are
included, giving 540 training rows and 60 validation rows per recipe; winner
positions are exactly balanced within each split.

For training transfer, each image was resized to 384×384 and encoded as JPEG at
quality 80. The raw PNGs and labels were not changed. Training scenes were
rendered with denoised CPU Cycles because the local Mac's headless EEVEE renderer
could not access a Metal device. The two frozen 100-scene evaluation sets were
left untouched and use their original renderer. This gives a useful renderer
shift, but the scenes still share Blender geometry and the same defect family.

The public [dataset repository](https://huggingface.co/datasets/qzhang/blender-referee-training-v1)
contains the raw 512px PNG triplets, SFT rows, SMPO pairs, and provenance. Its
revision is `c1a02a52dd97449c30b7b0b8d80ad834e80a4fa7`; it is released under
CC BY 4.0. The earlier 30-scene dataset and both 100-scene evaluation datasets
were already public.

The public model repositories contain the two trained adapters:
[SFT](https://huggingface.co/qzhang/ministral3-8b-image-referee-blender-sft-v1)
(revision `543a58b129f583e7b8e1e26b1dd07569629fbb56`) and
[SMPO](https://huggingface.co/qzhang/ministral3-8b-image-referee-blender-smpo-v1)
(revision `ec3760b75774b13b6facd7308ed97f0558c699ba`). Both include the pinned
base revision, loader files, provenance, and run notes. The base checkpoint is
public separately. The SMPO adapter requires first merging the SFT adapter into
that base; its model card gives the loading sequence. Adapter repos use Apache
2.0, matching the base model's license.

Run outputs, logs, and backup adapters remain in the private
`qzhang/halo-referee-runs` bucket under
`runs/blender-20261207-084252/`. The public exports include only the data and
model files needed to use and reproduce the run, not the whole bucket. Generated
images and raw model weights are not committed to Git; the HTML reports embed
only reduced display thumbnails. The local run copy is under
`/tmp/referee-blender-results/blender-20261207-084252/`.

## Frozen evaluation

Each condition received both left/right presentations of every scene (200
judgments per condition per set). These are correlated pairs: `both orders
correct` counts scenes where both presentations are right.

| Frozen 100-scene set | Condition | Correct judgments | Accuracy | Both orders correct | Valid verdicts |
|---|---|---:|---:|---:|---:|
| Simple | Base | 89/200 | 44.5% | 3/100 | 176/200 |
| Simple | SFT | 188/200 | 94.0% | 90/100 | 200/200 |
| Simple | SMPO | 186/200 | 93.0% | 88/100 | 200/200 |
| Furnished | Base | 93/200 | 46.5% | 3/100 | 185/200 |
| Furnished | SFT | 198/200 | 99.0% | 98/100 | 200/200 |
| Furnished | SMPO | 197/200 | 98.5% | 97/100 | 200/200 |

Across both sets, the unmodified base scored 182/400 judgments (45.5%) and got
both orders right on 6/200 scenes. SFT scored 386/400 (96.5%) and got both
orders right on 188/200 scenes. SMPO scored 383/400 (95.75%) and got both
orders right on 185/200 scenes. The base chose the right-hand candidate on
about 96% of parsed judgments; SFT and SMPO chose the left on 48.5% and 49.3%
of judgments across the two sets. The trained referee largely removed the
measured position bias.

SFT is slightly ahead of SMPO on these two benchmarks. SMPO maintained most of
the SFT gain but did not improve it in this run. These controlled results support
learning the proportion-preservation judgment across held-out Blender scenes;
they do **not** show improved image edits or transfer to photographs, other
editing models, or the other failure modes in the project plan. The base
position-bias measurements also depend on the exact prompt and decoder settings.

The live comparison reports embed the original candidate triplets and include
per-scene verdicts:

- [Simple scenes: Base vs SFT vs SMPO](../experiments/evals/blender-referee-sft-smpo-simple.html)
- [Furnished scenes: Base vs SFT vs SMPO](../experiments/evals/blender-referee-sft-smpo-harder.html)
- [Machine-readable comparison index](../experiments/evals/blender-referee-sft-smpo-index.json)

## Reproduce

Render or validate the raw 300-scene set with
`scripts/image_referee/blender/training.py`. Export the split-preserving
multimodal datasets with `scripts/image_referee/blender/export_training.py`.
Then, with the authenticated `whitecircle-py312` environment, preview and launch
the bounded H200 run:

```bash
python scripts/image_referee/blender/hf_train.py
python scripts/image_referee/blender/hf_train.py --execute
```

The launcher pins the base and evaluation dataset revisions, stages only the
code/configs/datasets to the private bucket, submits one H200 attempt, and
persists logs, metrics, and adapters there. It does not publish a model or
dataset repository. `scripts/image_referee/blender/compare_training.py` builds
the HTML reports from downloaded run results and the unchanged local benchmark
packages.

## Interpretation limits

- The evaluation sets are held out by scene seed, but come from the same
  synthetic task and Blender object families as training.
- The training/evaluation renderers differ, while scene composition remains
  controlled and similar. This is not a real-photo OOD test.
- Both presentation orders are not independent samples. Report scene counts as
  well as judgment counts.
- This run trains only the referee. No image-editing/generation model was
  updated, and no human rating study or downstream edit-selection experiment
  was run.
- Halo/Transformers logged a warning converting a scalar image-processor size
  value to a square mapping and a generation warning about `max_length` alongside
  `max_new_tokens`. The processor checkpoint records longest-edge size 1540 and
  patch size 14; the warnings did not stop training or evaluation. Investigate
  these upstream config warnings before treating the run as a final benchmark.
