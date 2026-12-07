# Blender proportion-distortion toy dataset

Generate 30 scenes with one original and two edited candidates per scene: 90 RGB
images at 512 by 512 pixels. The instruction asks for a recoloring that preserves
the object's proportions. One candidate recolors correctly; the other also
stretches or compresses the central object along its width or height.

The generator uses boxes, cylinders, ellipsoids, and bottles. Scene geometry,
camera, lighting, and surroundings stay fixed across each triplet. Scaling occurs
around the target's base, so height changes keep it grounded. A projection check
rejects targets that would leave the frame. Shadows follow the changed geometry.

## Render

Run from the repository root with Blender 5.3. The generator runs inside Blender,
independently of Halo or the GPU training provider. This command uses local
rendering and consumes no Hugging Face or Modal credits:

```bash
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/image_referee/blender/generate.py -- \
  --output-dir /tmp/blender-proportions-30 --scenes 30 --seed 42 \
  --resolution 512 --save-blend
```

On the original Mac, the Blender executable is
`/Volumes/BlenderApps/Blender.app/Contents/MacOS/Blender`; mount the app volume
before running it. Use a persistent output directory outside the Git checkout
when retaining a dataset. The generator refuses outputs inside the checkout.

Add `--render-limit 3` to inspect three scenes before rendering the remainder.
Run the same command with `--resume` to verify and skip completed scenes. Resume
checks the frozen manifest, generator source hash, configuration, labels, PNG
hashes, and saved Blender file hashes. It refuses changed or corrupt artifacts.
An interrupted scene without completed metadata is rendered again.

Use ordinary Python with `--plan-only` to write the manifest without importing
Blender or rendering images. After planning, add `--resume` when rendering.

## Splits and labels

The seeded plan assigns 24 training, 3 validation, and 3 test scenes before any
rendering. Every variant of a scene shares its split. Holdout selection covers
both defect axes, compression and stretching, and three shapes in each holdout
for the default 30-scene seed. These tiny splits support pipeline validation;
they do not establish OOD performance or a reliable training gain.

Correct candidates are balanced across A and B. Shape, deformation, and candidate
order are shuffled separately. Both candidates use the requested target color.
Defect scale factors are 0.65, 0.75, 1.30, and 1.45. Ground truth comes from the
controlled transforms; visually inspect examples before using them for training.

The output contains:

- `config.json`: dataset settings and generator source hash.
- `manifest.jsonl`: one record per scene, including split, instruction, relative
  image paths, correct candidate, and scene parameters.
- `scenes/<scene_id>/`: `source.png`, `candidate_a.png`, `candidate_b.png`, and
  `metadata.json` with transforms, hashes, framing bounds, and Blender version.
- `scene.blend` inside each scene directory when `--save-blend` is enabled. It
  opens in the original state.
- `status.json`: planned and completed scene counts.

Feed only the instruction and three images to the referee. Keep ground-truth
fields, filenames, and scene metadata out of model-visible inputs. The Halo
dataset exporter still needs to map these records to pairwise messages and retain
the existing scene splits, including when producing swapped candidate orders.

See the [project plan](image-referee.md) for the next steps.
The [diagnostic benchmark guide](image-referee-benchmarks.md) covers the separate
100-scene simple and harder evaluation stages and their HTML summaries.

## Hugging Face dataset

The private dataset is
[qzhang/blender-proportion-referee-v1](https://huggingface.co/datasets/qzhang/blender-proportion-referee-v1).
Its frozen revision is `e846e0795dceb685ff5a360f4abc0bed6c26710a`.
It preserves the 24/3/3 scene split, with `val` named `validation` on Hugging Face.
Each row contains the original and both candidates as native image columns, the
instruction, correct candidate, and scene attributes. PNG bytes are embedded in
Parquet, so the dataset does not depend on the original Mac's file paths.

```python
from datasets import load_dataset

ds = load_dataset(
    "qzhang/blender-proportion-referee-v1",
    revision="e846e0795dceb685ff5a360f4abc0bed6c26710a",
    token=True,
)
row = ds["train"][0]
images = [row["source_image"], row["candidate_a"], row["candidate_b"]]
```

Use the saved Hugging Face login with permission to read the private dataset.
The repository includes editable Blender sources in an archive, the dataset card,
and provenance with the manifest, hashes, library versions, and source-code commit.
The card leaves public-release licensing undecided. Model weights and training
checkpoints remain separate assets.

To package another generated batch, use
`scripts/image_referee/blender/publish_dataset.py` in an environment with
`datasets`, `huggingface_hub`, and Pillow:

```bash
python -m scripts.image_referee.blender.publish_dataset \
  --source /tmp/blender-proportions-30 --output /tmp/blender-hf-package
```

This verifies the frozen source and exports the package locally. Add `--push`
and `--repo-id <owner>/<new-dataset>` to create a private repository and upload.
The publisher requires the authenticated owner and refuses an existing repository,
so it cannot overwrite an older dataset by accident. Use fresh output directories.
It launches no GPU job. Halo message formatting remains a separate exporter step.

For the separate 300-scene training set, the balanced multimodal SFT/SMPO export,
and the measured H200 run, see the [training guide](image-referee-blender-training.md).
