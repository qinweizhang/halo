# Image referee handoff

Prepared December 3, 2026, Asia/Shanghai. This document transfers the project context
to the user's agent on another machine. It describes completed setup, the intended
experiment, and decisions still open. Read the current repository instructions and
competition guidance before starting training or submission work.

## Project goal

Build an image editing referee and use its feedback to improve image editing in
general. The user explicitly selected this direction after an earlier brainstorm.
The referee should compare an original image, an editing instruction, and an
edited image, with optional reference images. It should detect specific failures,
produce structured judgments, and recognize when the visual evidence is insufficient.

The brainstorm included catalog-product fidelity and product insertion into rooms.
Those are applications and possible test cases, not the limit of the project.
It also explored an unrelated indoor mapping/accessibility idea called SpatialSense
Home. That is not the selected project. An earlier assistant mistakenly focused on
it; the user corrected that misunderstanding.

The intended improvement loop has two separately measured outcomes:

1. A referee that judges editing errors reliably on held-out examples.
2. Better edits through candidate ranking, correction feedback, or eventually
   generator post-training using the referee's rewards.

A higher score from the trained referee alone does not establish better editing.
Use independent labels or blinded human review to assess the second outcome.

## Current implementation state

The repository contains a project overview, TODOs, and an empty code scaffold.
There is no working dataset generator, referee, reward function, evaluation runner,
or project training recipe. No model has been selected, downloaded, evaluated, or
trained for this project. No measured results are available.

The latest known project commit before this handoff is `1cdc8622`, titled
`Add image referee scaffold and project plan`. It was pushed to the private
repository's `work` branch on December 2. Inspect the live branch for subsequent
teammate commits and preserve their changes.

## Repositories, branches, and team

- Team lead and GitHub owner: `qinweizhang`.
- Private working repository: https://github.com/qinweizhang/whitecircle-image-referee
- Public submission fork: https://github.com/qinweizhang/halo
- Upstream: https://github.com/whitecircle/halo
- Active development branch: `work`.
- Upstream starting branch: `competition`.
- Recorded upstream base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.
- Teammate: https://github.com/jschoormans

Both repositories were created using the inspected official competition setup
script. The private repository contains the complete Halo training framework and
its Git history, which explains the large directory structure. It is not a blank
repository specifically for the referee.

The public fork is public; the working repository is private. Keep working code in
the private repository until final publication is authorized. Do not change the
private repository's visibility.

The user authorized inviting `jschoormans` to both repos and requested full rights.
GitHub rejected `admin` for these personal-account repositories, so invitations
were successfully sent with `write` permission. Acceptance has not been verified.
The teammate can push code and branches after accepting; account ownership stays
with `qinweizhang`. Do not send duplicate invitations without checking.

The default branch was still `main` when last checked. Our project files are on
`work`; the default repository landing page may display the inherited Halo README.
GitHub's recent-push notice for `competition` came from setup and is expected.
Do not open an upstream pull request just to respond to that notice.

## Continue on another machine

Use an authorized GitHub account that can access the private repository:

```bash
git clone -b work https://github.com/qinweizhang/whitecircle-image-referee.git
cd whitecircle-image-referee
git remote add halo https://github.com/whitecircle/halo.git
git remote add public https://github.com/qinweizhang/halo.git
git status --short
git remote -v
```

For an existing checkout, inspect remotes first and add only missing ones. Expected
remotes are `origin` for the private repo, `halo` for upstream, and `public` for the
submission fork. Teammates should clone the lead's branch rather than rerun the
competition setup script and create another team repository.

Read `AGENTS.md` fully, then `CLAUDE.md`, then this document and
`human-docs/image-referee.md`. Repository instructions describe setup checks,
competition acknowledgments, model/track selection, documentation rules, and tests.
Keep branches descended from `competition`. Do not rebase or force-push teammate
history to repair setup.

No credentials are included here. Authenticate separately on the new machine.

## Project files

```text
README.md                                  Project overview above inherited Halo guide
human-docs/image-referee.md                 Project plan and task checklist
handoff.md                                 This transfer document
competition/submission.yaml                Manifest with base_commit populated
competition/SUBMISSION.md                  Upstream description template
scripts/image_referee/
  __init__.py                              Empty
  blender/
    __init__.py                            Empty
    generate.py                            Empty
  dataset.py                               Empty
  referee.py                               Empty
  rewards.py                               Empty
  evaluate.py                              Empty
examples/sft/image_referee/.gitkeep         Empty recipe directory marker
examples/grpo/image_referee/.gitkeep        Empty recipe directory marker
```

There is no `toy.yaml` yet. The user was explicitly told that the recipe directories
contain only `.gitkeep`. Do not describe the scaffold as functioning code.

The inherited Halo code is under `halo/`; its training entry points are under
`scripts/training/`, recipes under `examples/`, and documentation under
`human-docs/` and `agent-docs/`. Avoid broad framework changes for the toy experiment.

## Toy experiment proposal

The user's concrete constraints are hundreds of examples, maximum 512 by 512 pixels,
one simple failure mode, and Blender for data generation. The assistant proposed
the following first task, which still needs confirmation before expensive work:

- Render an object in a simple scene.
- Instruction: change its color while preserving geometry and surroundings.
- Correct candidate: change the material color only.
- Incorrect candidate: perform the color change and stretch or compress the object.
- Record the changed dimension and deformation magnitude from Blender parameters.
- Proposed initial size: 300 original scenes with two edited candidates each.

The exact sample count, geometry, deformation severities, rendering settings, and
split proportions are not fixed. Treat 300 as a proposal, not an accepted budget.

Split by scene and object configuration before producing variants. Keep all
variants of a scene in the same split. Reserve unseen shapes, viewpoints, and
backgrounds for evaluation. Vary distortion independently of color and lighting
so the referee cannot use those as label shortcuts. Review renders to ensure the
defect is visible at the chosen resolution.

Store original images, instructions, candidate edits, labels, seeds, and scene
metadata. Keep renders, datasets, and model weights outside Git. Masks and depth
can be useful labels from Blender, but their inclusion is not decided.

## Referee design and evaluation

Useful judgment dimensions from the brainstorm:

- Instruction following.
- Geometry, proportions, and structure.
- Color, material, and texture fidelity.
- Identity and distinctive attributes when a reference is supplied.
- Placement, scale, perspective, and occlusion.
- Preservation of unrelated scene content.
- Visual artifacts, lighting, shadows, and reflections.

Keep dimensions separate so an attractive image cannot hide an instruction or
identity error. A proposed structured output includes a verdict, defect labels,
confidence, and a short description of visible evidence. Permit an uncertain or
cannot-verify outcome when the relevant feature is obscured. Exact JSON schema,
confidence calibration, and abstention policy are still open.

Use verified labels to reward correct verdicts and defect identification. Do not
reward an explanation merely for sounding persuasive, or assume longer reasoning
means better inspection. Illustrative reward weights mentioned in the brainstorm
were not chosen or validated.

Baseline comparisons should use the same checkpoint and frozen evaluation data:

1. Unmodified model with a simple prompt.
2. Carefully prompted model.
3. Supervised fine-tuning with Halo.
4. RL post-training if supported and justified by the baseline failures.

Measure verdict accuracy, false acceptance of incorrect edits, defect-label
accuracy, and performance by severity. Address class imbalance and report the full
confusion matrix. Do not tune prompts, thresholds, or rewards on the final test set.

For editor improvement, first rank multiple candidate edits for the same input and
compare selected results with unranked selection using independent evaluation.
Test transfer from Blender renders to actual image-editor outputs before treating
the referee as a general reward. Generator RL is a later experiment, not completed
or guaranteed to be feasible within the competition.

## Models, literature, and open decisions

Gemma, Nemotron, and Mistral were named as candidate families. No exact checkpoint
is selected. Choose a vision-capable checkpoint with the needed multiple-image
inputs, an appropriate license, affordable memory use, and verified Halo support.
A family name alone does not establish multimodal or RL compatibility.

The project is intended for post-training, but the manifest's `track` and
`extra.model` remain empty. Partner-family choices map to the appropriate `ft-*`
track; other supported Hub models may map to `ft-hf`. Check the current matrix and
specific training-method documentation before recording a choice or launching jobs.

The original brainstorm started from EditHF-1M, discussed reward models and image
editing, and later mentioned AnyDoor, ObjectStitch, CoCoEdit, Amazon Berkeley
Objects, and 3D-FRONT. These are research leads from that chat. Their exact claims,
licenses, dataset availability, and applicability have not been independently
verified here. Do not copy the chat's numbers into the writeup as verified facts.

Shared brainstorm: https://chatgpt.com/share/6b0fddb1-f2c4-83ed-9328-46e897698ccc

## Competition setup and remaining requirements

Upstream was fetched on December 3 while preparing this handoff. Its rules and
README add an organizer-provided two-repeat exception for four long-running
optimization benchmark rows through `competition/relaxed_repeats.py`. Other rows
keep the usual minimum of three repeats. This is not a general post-training
evaluation exception. No upstream merge was made and the project base is unchanged.

The user confirmed the Halo Competition GitHub App was installed. The CLI could
not independently list the installation using its OAuth token (HTTP 403). The
user understood that installing authorizes the organizers' service on selected
repos; it does not install software locally. The guide says the App copies pushed
branches roughly every 30 minutes and at the cutoff to establish timing and
attribution. Restrict its access to the competition repositories.

The formal participant acknowledgment section in `competition/SUBMISSION.md` is
still unfilled. An earlier agent requested confirmation of acceptance, reading
Terms/README, deadline, App selection/logging, public deliverables, and the team
limit; the user has not supplied the full acknowledgment. Do not fill or sign it
on the user's behalf. The exact model/track also remains unresolved. Follow the
current repository rules and existing explicit user authorizations for next work.

No partner credits have been claimed by this agent. No GPU provider or budget is
chosen. The user's team membership is the lead plus the invited teammate; any
other collaborators and the four-person limit should be checked before adding people.

Published cutoff is December 10, 2026, 23:59 CET / 22:59 UTC, which is December 11,
2026, 06:59 in Asia/Shanghai. Recheck current organizer announcements and terms.

Expected final artifacts include code/configs and generation/evaluation code in
the public fork, public Hugging Face model and datasets, a public writeup on a
Hugging Face Space or Lovable, the required post-training X post, and appropriately
redacted agent session artifacts where required. Complete both submission files
and set `final_review` only when authorized. Preserve exact manifest schema and
types. Attribute reused published work in `builds_on` after checking provenance.

Keep individual files below 10 MB and total changed content/history below 100 MB
as the guide specifies. Link datasets and weights rather than committing them.
Do not add symlinks, submodules, or nested vendored repositories to the submission.
Keep the private repository private; final publishing uses the public fork.

## Local machine setup and checks

The original machine's project checkout path was
`/Users/Kerry/Documents/ChatGPT/whitecircle-project/halo`. Paths are machine-specific.
Do not assume it exists on the destination machine.

Python 3.12.16 was installed in the existing Miniconda installation as a separate
environment, after Homebrew failed because `/usr/local/libexec` was root-owned.
No ownership change was made to that directory. Use:

```bash
conda activate whitecircle-py312
python --version
```

Its original interpreter path is
`/Users/Kerry/miniconda3/envs/whitecircle-py312/bin/python3.12`.
Recreate a Python 3.12 environment on the destination machine as needed.
GitHub CLI was downloaded from the official release, checksum-verified, and run
from `/tmp/halo-gh-cli/gh_2.106.0_macOS_arm64/bin/gh`. That temporary path is not a
portable installation. Install/authenticate GitHub CLI normally on the new machine.

The project documentation passed these checks with Python 3.12:

```bash
python3.12 skills/voice/scripts/scan.py human-docs/image-referee.md
bash scripts/docs/check_links.sh README.md human-docs/image-referee.md
git diff --check
```

The code files were empty, so no training or behavioral tests were run. Halo itself
requires its supported Linux GPU container environment; installing Python locally
does not make the training framework runnable on this Mac. Read current Halo
quickstart, model compatibility, method, and compute docs before job setup.

## Recommended next actions

1. Verify the destination checkout, current remote `work`, Git status, and teammate
   changes. Read repository instructions and check for updated competition rules.
2. Confirm teammate access, participant acknowledgment, exact checkpoint, eligible
   post-training track, credits, and compute budget. Avoid duplicate account setup.
3. Confirm the toy task and dataset size. Implement the seeded Blender generator
   and split/export schema with a small visual preview before hundreds of renders.
4. Establish the frozen held-out baseline before tuning prompts or training.
5. Add supervised and then RL experiments only where supported, keeping seeds,
   configs, model revisions, prompts, and all measured outcomes.
6. Test candidate ranking and transfer to real image-editing outputs with independent
   evaluation. Reserve time for reproducibility and final artifact preparation.

The user prefers action and dislikes repeated permission questions. Authorization
already covers these repository setup, scaffold, documentation, and private push
tasks. Ask only for genuinely missing decisions or explicitly required confirmations.
Never invent results, claim code works because files exist, or treat an unselected
model, proposed dataset size, or planned experiment as completed.

## Reference links

- Participant guide: https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d
- Submission instructions: https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
- Terms: https://whitecircle.com/halo/competition/terms.md
- Halo docs: https://whitecircle.com/halo/docs
- Project work branch: https://github.com/qinweizhang/whitecircle-image-referee/tree/work
- Project plan: https://github.com/qinweizhang/whitecircle-image-referee/blob/work/human-docs/image-referee.md

## Handoff recovery note

On December 3, the supplied local workspace contained only an older `handoff.md`
from another chat and no Git checkout. That older file incorrectly lacked this
conversation's project and setup history. It was preserved separately before
restoring the private repo from GitHub. This document is based on the image referee
conversation and the restored checkout; no new competition repositories were created.
The restored `work` branch matched `1cdc86228ee48cf2e67b9e40a8a6afcb0986ab00`,
and the expected `halo` and `public` remotes were restored locally.
