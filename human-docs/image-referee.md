# Image referee project

For fresh runs using the user's own credits, see the
[Hugging Face reproduction guide](image-referee-hf.md) or
[Modal reproduction guide](image-referee-modal.md).

Build a referee that compares an original image, an editing instruction, and an
edited image. It should judge instruction following, preservation of unrelated
content, and visual correctness. Use its feedback to improve candidate selection
and, if experiments support it, train better image editors.

Product identity is one application. The intended scope includes general image
editing. No referee training or evaluation results are available yet.

## First experiment

Start with hundreds of Blender-generated examples, with every image at most
512 by 512 pixels. The proposed toy task is to recolor an object while preserving
its proportions and the surrounding scene.

For each original scene, render a correct recoloring and an incorrect recoloring
that also stretches or compresses the object. Save the scene parameters so labels
come from the controlled change. Vary deformation independently of color, lighting,
and background. Review renders to confirm the defect is visible.

Split by scene and object configuration before producing variants. Keep all
variants of one scene in the same split, and reserve unseen shapes and viewpoints
for evaluation. A proposed starting size is 300 scenes with two edited candidates
each; confirm that budget before generation.

You should evaluate verdict accuracy, false acceptance of faulty edits, and
accuracy by deformation severity. Compare an unmodified referee, a prompted
referee, supervised fine-tuning, and RL post-training where supported. Judge the
selected edits with independent labels or human review; a higher referee score
alone does not demonstrate better editing.

## Code locations

The scaffold contains empty files and recipe directories; project behavior is not
implemented yet.

| Location | Responsibility |
|---|---|
| `scripts/image_referee/blender/generate.py` | Generate controlled scenes and render edit variants |
| `scripts/image_referee/dataset.py` | Export examples, labels, and splits |
| `scripts/image_referee/referee.py` | Run inference and parse structured judgments |
| `scripts/image_referee/rewards.py` | Score judgments against verified labels |
| `scripts/image_referee/evaluate.py` | Evaluate referees and candidate selection |
| `examples/sft/image_referee/` | Halo supervised training recipes |
| `examples/grpo/image_referee/` | Halo RL training recipes |

Keep datasets, Blender renders, checkpoints, and credentials outside Git. Store
the final datasets and models on Hugging Face as required by the competition.

## TODOs

### Repository and compute

- [x] Create the private working repository and public Halo fork using official setup.
- [x] Clone the competition branch and populate the submission base commit.
- [x] Install the competition GitHub App, as confirmed by the team lead.
- [x] Send `jschoormans` write-access invitations to both repositories.
- [x] Install Python 3.12 in the `whitecircle-py312` Conda environment for local documentation checks.
- [x] Confirm the teammate accepted the invitations.
- [x] Record participant acknowledgment in `competition/SUBMISSION.md` after confirmation.
- [ ] Select an exact vision-capable model checkpoint and its post-training track.
- [ ] Check multi-image inputs, Halo training support, license, and GPU memory needs.
- [ ] Claim partner credits and choose a GPU provider.
- [x] Push the initialized `work` branch to the private repository for teammates to clone.

### Toy data

- [ ] Confirm proportion distortion as the first failure mode and fix the dataset budget.
- [x] Create the project scaffold listed in Code locations.
- [ ] Implement seeded Blender generation with fixed camera and scene parameters per pair.
- [ ] Save original, instruction, candidate images, defect labels, and scene metadata.
- [ ] Separate training, validation, and test scenes before rendering variants.
- [ ] Check image dimensions, label balance, duplicate scenes, and visible defect severity.
- [ ] Review a sample of correct and incorrect edits manually.

### Referee and training

- [ ] Test specific vision-capable checkpoints from Gemma, Nemotron, or Mistral where supported.
- [ ] Define verdicts, defect labels, confidence, and a short visible-evidence field.
- [ ] Run unmodified and prompted baselines on the frozen evaluation set.
- [ ] Choose one base model based on accuracy, training support, and compute cost.
- [ ] Build a supervised training recipe in Halo.
- [ ] Define rewards using verified verdict and defect labels.
- [ ] Test RL post-training against the same model's prompted and supervised baselines.
- [ ] Record seeds, model revisions, prompts, configs, and all measured outcomes.

### Improving image editing

- [ ] Generate multiple edits per original image and instruction using an image editor.
- [ ] Use the referee to rank candidates and compare with unranked selection.
- [ ] Evaluate selected edits using independent labels or blinded human review.
- [ ] Test transfer from Blender renders to real model-generated editing failures.
- [ ] If the referee generalizes, investigate correction feedback and editor reward training.

### Additional failure modes

- [ ] Depth and front-to-back ordering.
- [ ] Incorrect color, material, or color spill.
- [ ] Orientation, angle, and perspective.
- [ ] Unrequested changes to surroundings.
- [ ] Object identity, missing parts, and incorrect counts.
- [ ] Shadows, lighting, and reflections.

### Submission

- [ ] Fill the manifest and submission description with actual methods and measured results.
- [ ] Provide one reproducible evaluation command and test it from a clean checkout.
- [ ] Publish the model and datasets with competition attribution.
- [ ] Prepare a public writeup and demo, and the required X post.
- [ ] Prepare agent session artifacts after scanning and removing secrets.
- [ ] Review final submission requirements with the team lead before publication.

Use the [competition README](../README.md#dates) for the cutoff and the
[submission manifest](../competition/submission.yaml) for required fields.
