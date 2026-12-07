# Blender referee diagnostic benchmarks

Run the existing referee on two frozen, evaluation-only datasets before training
on Blender data. Step one uses simple geometric objects. Step two uses procedural
mugs, chairs, tables, and lamps in furnished, textured scenes. Each stage contains
100 scenes and 300 RGB images at 512 by 512 pixels.

Every scene has one correct recoloring and one recoloring with object-only
proportion distortion. Camera, lighting, and surroundings stay fixed within each
triplet. The evaluator presents both candidate orders to expose position bias:
200 judgments per model, or 400 for the base and one adapter.

## Model comparison

Both conditions use `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision
`fb3313d27dd71163eb24636a1845883489b542f2`. The adapter is the user's saved
ten-step Halo smoke adapter. It is a pipeline control, not Jasper's full SFT
checkpoint, which this account cannot access. Neither condition was trained on
these Blender scenes. No training occurs in either benchmark stage.

The processor requests `fix_mistral_regex=True` identically for both conditions.
A CPU preflight loads the processor, checks image hashes and labels, and verifies
the adapter's base-model provenance before an H200 job starts.

## Generate, store, and evaluate

Use the [Blender setup](image-referee-blender.md) to locate the executable, then
generate a separate evaluation dataset:

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/image_referee/blender/benchmark.py -- \
  --stage simple --scenes 100 --seed 20261206 --save-blend \
  --output-dir /tmp/blender-simple-100
```

The benchmark generator assigns every scene to `test`. It freezes source hashes,
scene parameters, labels, and image hashes. Keep these scenes out of future
training and prompt tuning. Resume uses the same arguments with `--resume` and
rejects changed code or artifacts.

The [private dataset publisher](image-referee-blender.md#hugging-face-dataset)
also packages evaluation-only benchmarks. Use a fresh private dataset repository
for each stage and pin its uploaded revision.

Preview the evaluation job plan without submission:

```bash
python -m scripts.image_referee.blender.cloud_benchmark \
  --source /tmp/blender-simple-100 --output /tmp/blender-simple-results \
  --dataset-repo qzhang/blender-proportion-benchmark-simple-v1 \
  --dataset-revision 8ac55bb603123a5dd7894fc047ae8d1ec9cfd69b
```

Add `--execute` to upload private inputs, run CPU preflight, and then launch one
H200 evaluation with a 40-minute timeout and one attempt. At the checked rate of
$5/hour, that caps GPU execution at about $3.33 per stage. CPU execution, storage,
and billing adjustments are separate. A failed stage receives no automatic paid
retry. Results are saved in the private artifact bucket and downloaded locally.

Generate a self-contained HTML summary from measured results:

```bash
python -m scripts.image_referee.blender.report \
  --results /tmp/blender-simple-results/evaluation.json \
  --manifest /tmp/blender-simple-100/manifest.jsonl \
  --image-root /tmp/blender-simple-100 \
  --output /tmp/blender-simple-summary.html --title 'Step one: simple scenes'
```

The report includes accuracy, valid binary-verdict rate, candidate-position bias, both-orders
correct, order consistency, category breakdowns, and an embedded scene gallery
with raw verdicts. Both-orders correct means both presentations select the right
candidate; it does not mean both candidates are acceptable. The two orders share
one scene and must not be treated as independent samples.

## Execution order

Finish step one's evaluation, HTML summary, and private code push before rendering
step two. Repeat the same model conditions for step two using `--stage harder`
and seed `20261207`. Inspect one example per procedural object family before the
full render. Differences between stages reflect several scene changes together;
they do not isolate the effect of texture, clutter, or object family individually.

After step two's summary and private push, stop. Blender SFT, real-edit transfer
experiments, rotation defects, and lighting defects require further instruction.

## Step one results

The [HTML summary](../presentations/blender-step1-summary.html) contains all 100
scene triplets and raw responses. The [measured JSON](../experiments/evals/blender_step1_simple_100.json)
preserves all 400 judgments. The private
[simple-scene dataset](https://huggingface.co/datasets/qzhang/blender-proportion-benchmark-simple-v1)
is pinned in the reproduction command above.

| Condition | Correct judgments | Both orders correct | Valid binary verdicts | Unsupported ties |
|---|---:|---:|---:|---:|
| Base | 90/200 (45.0%) | 4/100 | 176/200 | 24 |
| Ten-step smoke control | 67/200 (33.5%) | 8/100 | 111/200 | 89 |

Every rejected response was valid JSON with `winner: tie`; none was malformed
JSON. The binary benchmark counts these unsupported abstentions as incorrect.
The base selected left in only 9 of 176 valid binary judgments, showing strong
right-position bias. These measurements do not evaluate Jasper's full SFT model
or demonstrate a Blender training gain.

Rendering took about 203 seconds on the local Mac. The
[H200 job](https://huggingface.co/jobs/qzhang/6b14ce5d5f905d98005e4809)
ran for 1,658 seconds, corresponding to approximately $2.30 of GPU compute at the
checked rate. CPU preflight ran for 51 seconds. No GPU retry was launched.
Both conditions used the same mounted base checkpoint; model loading was slow
before the first judgment. The worker supports local model copies for subsequent
stages to avoid memory-mapped weight access through a network mount.

## Step two dataset and adapter reuse

The private
[furnished-scene dataset](https://huggingface.co/datasets/qzhang/blender-proportion-benchmark-harder-v1)
contains 25 mugs, 25 chairs, 25 tables, and 25 lamps. It is evaluation-only at
revision `9ba6708af018b26edc2f4925bbda7d6d96b821cd`. Source images, correct
recolorings, and proportion-distorted candidates share the same camera and room
within each scene. Room furniture, procedural textures, and viewpoints vary
between scenes. This stage does not introduce rotation or lighting edit tasks.

The second job can reuse the exact adapter already staged for step one, avoiding
a download to the Mac and another upload. Pass these options to the cloud launcher:

```bash
--adapter-inputs benchmark-inputs/simple-20261206-025124/adapter \
--expected-adapter-sha256 a4654123a1a15f4662603f3b5460f09a4c88c17a239bfd470fa8fb9895404b9e
```

CPU preflight verifies the weight hash before GPU submission. The evaluator
checks the base-model provenance again. GPU inference reads local copies of
the pinned model and adapter; original images retain their recorded hashes.
The stopped local adapter transfer submitted no cloud job and used no GPU time.

## Step two results

The [HTML summary](../presentations/blender-step2-summary.html) contains all
100 furnished-scene triplets and raw responses. The [measured JSON](../experiments/evals/blender_step2_harder_100.json)
preserves all 400 judgments. The dataset was read back and validated against
its pinned revision before evaluation. All 100 scenes have both candidate
orders for both model conditions.

| Condition | Correct judgments | Both orders correct | Valid binary verdicts | Unsupported ties |
|---|---:|---:|---:|---:|
| Base | 93/200 (46.5%) | 3/100 | 185/200 (92.5%) | 15 |
| Ten-step smoke control | 92/200 (46.0%) | 3/100 | 180/200 (90.0%) | 20 |

All non-binary responses were valid JSON with `winner: tie`; neither model
produced malformed JSON. Both conditions chose the left candidate in fewer than
4% of valid judgments (6/185 base, 7/180 smoke control), indicating a strong
right-position bias. The higher valid-verdict rate on these scenes did not
translate into reliably correct pairs: both orders were correct for only 3 of
100 scenes in each condition. Object-family accuracy ranged from 44% to 48% for
the base and 38% to 52% for the smoke control, with small samples of 25 scenes
per family.

Across the two scene sets, the base scored 45.0% on simple scenes and 46.5% on
furnished scenes; the smoke control scored 33.5% and 46.0%. This is a
descriptive comparison across different scenes, not a paired experiment or
evidence that the model learned between stages. The saved smoke adapter is only
a ten-step pipeline control; it is not Jasper's full SFT model. No model was
trained in either stage.

The [H200 job](https://huggingface.co/jobs/qzhang/6b151ad55f905d98005f812b)
ran for 1,642 seconds, or approximately $2.28 in GPU compute at the checked
$5/hour rate. CPU preflight ran for 19 seconds. No GPU retry was launched.
