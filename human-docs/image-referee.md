# Image referee project

For fresh runs using the user's own credits, see the
[Hugging Face reproduction guide](image-referee-hf.md) or
[Modal reproduction guide](image-referee-modal.md).

Build a referee that compares an original image, an editing instruction, and an
edited image. It should judge instruction following, preservation of unrelated
content, and visual correctness. Use its feedback to improve candidate selection
and, if experiments support it, train better image editors.

Product identity is one application. The intended scope includes general image
editing. The referee's first controlled training and evaluation run is complete.
It improves proportion-distortion judgments on held-out Blender scenes; real-photo
transfer and using the referee to improve an image editor remain future work.

## First experiment

The first pipeline check used 30 Blender-generated scenes, each image at most
512 by 512 pixels. The training pilot then expanded to 300 scenes. The toy task is to recolor an object while preserving
its proportions and the surrounding scene.

For each original scene, render a correct recoloring and an incorrect recoloring
that also stretches or compresses the object. Save the scene parameters so labels
come from the controlled change. Vary deformation independently of color, lighting,
and background. Review renders to confirm the defect is visible.

Split by scene and object configuration before producing variants. Keep all
variants of one scene in the same split. The 30-scene bootstrap has a 24/3/3
train/validation/test split. The 300-scene pilot uses 270 train and 30 validation
scenes; two separate 100-scene benchmarks remain held out for evaluation. See the
[Blender guide](image-referee-blender.md) and the
[SFT/SMPO run record](image-referee-blender-training.md).

You should evaluate verdict accuracy, false acceptance of faulty edits, and
accuracy by deformation severity. Compare an unmodified referee, a prompted
referee, supervised fine-tuning, and RL post-training where supported. Judge the
selected edits with independent labels or human review; a higher referee score
alone does not demonstrate better editing.

## Code locations

The project code and training recipes live in these locations. Blender generation
emits a raw scene manifest; exporters preserve scene splits for Halo.

| Location | Responsibility |
|---|---|
| `scripts/image_referee/blender/generate.py` | Generate the initial controlled scenes |
| `scripts/image_referee/blender/training.py` | Plan, render, and validate the 300-scene training set |
| `scripts/image_referee/blender/export_training.py` | Export balanced multimodal SFT and SMPO rows |
| `scripts/image_referee/blender/hf_train.py` | Stage data and submit the bounded Hugging Face H200 job |
| `scripts/image_referee/blender/evaluate_hub_dataset.py` | Evaluate a pinned base model or adapter on a frozen Blender dataset |
| `scripts/image_referee/blender/compare_training.py` | Build HTML and JSON Base/SFT/SMPO comparisons |
| `scripts/image_referee/referee.py` | Run inference and parse structured judgments |
| `scripts/image_referee/rewards.py` | Score judgments against verified labels |
| `scripts/image_referee/evaluate.py` | Evaluate referees and candidate selection |
| `examples/sft/image_referee/` | Halo supervised training recipes |
| `examples/preference/image_referee/` | Halo SMPO image-preference recipe |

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
- [x] Select the vision-capable `mistralai/Ministral-3-8B-Instruct-2512-BF16` checkpoint and Halo image SFT track.
- [x] Check multi-image inputs, Halo training support, license, and H200 memory needs.
- [x] Claim Hugging Face credits and choose Hugging Face Jobs H200 for the user's run.
- [x] Push the initialized `work` branch to the private repository for teammates to clone.

### Toy data

- [x] Confirm proportion distortion as the first failure mode: 30 scenes, 90 images total.
- [x] Create the project scaffold listed in Code locations.
- [x] Implement seeded Blender generation with fixed camera and scene parameters per pair.
- [x] Save original, instruction, candidate images, defect labels, and scene metadata.
- [x] Separate training, validation, and test scenes before rendering variants.
- [x] Export scene-level splits to multimodal SFT and SMPO DatasetDicts.
- [x] Check image dimensions, label balance, duplicate scenes, and visible defect severity.
- [x] Review a sample of correct and incorrect edits manually.

### Referee and training

- [x] Define structured referee verdicts and visible-evidence fields.
- [x] Run unmodified base evaluations on the two frozen Blender benchmarks.
- [x] Choose Ministral-3-8B based on image support, Halo support, and H200 feasibility.
- [x] Build and run the 120-step Halo SFT recipe.
- [x] Run 100-step SMPO preference optimization initialized from the SFT model.
- [x] Record seeds, revisions, recipes, job artifacts, and measured outcomes.
- [ ] Diagnose image-processor warnings in the logs and repeat if they affect the 512/384 pixel path.
- [ ] Test a prompt-only baseline under the same decoder and evaluate real-edit failures.

### Improving image editing

- [ ] Generate multiple edits per original image and instruction using an image editor.
- [ ] Use the referee to rank candidates and compare with unranked selection.
- [ ] Evaluate selected edits using independent labels or blinded human review.
- [ ] Test transfer from Blender renders to real model-generated editing failures and photos.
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
