# Reproduce the referee on Modal

Use your Modal credits for GPU compute and your Hugging Face account for access
to the public base model and datasets. The launcher stages this checkout's referee
code into Halo's Hopper 1.3.0 image. It uses a separate Modal Volume, so Jasper's
private Hugging Face bucket is not required.

## First run

The first submission built the official Halo image, then Modal refused to register
the H200 function because the workspace requires a payment method for that GPU.
The app is stopped with no active tasks. No data-preparation or GPU training stage
ran. The API reported a billed total of $0 after the attempt; a small app-setup
usage item may be subject to billing updates. Redeem the event coupon and resolve
GPU billing eligibility in the Modal workspace before retrying. Do not treat a
successful CLI sign-in as proof that GPU billing is enabled.

The initial smoke test derives from the working SFT v4 recipe. It uses 64 training
rows, 10 evaluation rows, and 10 training steps. Preparation and model download run
on CPUs before allocating one H200. Base evaluation, training, and adapted-model
evaluation run in separate subprocesses on that GPU.

This verifies the pipeline; the tiny evaluation is insufficient for a capability
claim. Jasper's original dataset/model revisions were not recorded. The launcher
pins the currently resolved revisions and verifies evaluation metadata against the
first ten recorded examples, which does not establish pixel-identical data.

The CPU and GPU stages each have a 15-minute timeout, one container, no configured
retries, capped CPU/memory, and a short idle timeout. These bound execution time,
not the final dollar amount. Check Modal's credited workspace, billing, and current
rates before execution. Startup, image preparation, and persistent storage can add
cost. The user's first-run authorization is up to $5; larger training needs its
own budget.

## Accounts and credentials

The user supplied Hugging Face account `qzhang` and Modal event credits. Modal
authentication uses the local profile `whitecircle`, connected to workspace
`qinweizhang`. Confirm the credited workspace before submitting a job.

On the original Mac, the clients are installed in the `whitecircle-py312` Conda
environment. On another machine, install them in a Python 3.12 environment:

```bash
pip install modal huggingface_hub
modal token new --profile whitecircle
hf auth login
modal billing summary --profile whitecircle --json
```

Create a Modal secret named `qzhang-huggingface` containing `HF_TOKEN`, using your
own Hugging Face token. A read token is sufficient: the smoke test does not publish
a model or dataset. Keep credentials outside Git and command arguments. A White
Circle scoring API key is not used by this run.

## Preview and launch

From the repository root, preview the plan locally. This command makes no remote
function calls and does not build the image:

```bash
python -c 'from scripts.image_referee.modal_train import main; main()'
```

After authentication, credit verification, and secret creation:

```bash
modal run --profile whitecircle scripts/image_referee/modal_train.py --execute
```

See [the launcher](../scripts/image_referee/modal_train.py) for the resource limits.
The CPU stage creates data, checks evaluation metadata, downloads the base model,
and writes a run-specific config. It must finish successfully before the GPU stage
starts. A missing prepared dataset raises instead of allowing the existing
evaluator to fall back to another split.

Commands save full logs into the Volume and print their tails after completion.
The launcher returns base and adapted evaluation summaries. Inspect Modal's app
dashboard for execution status and usage. A timeout is a failed smoke test; inspect
the logs before using more credits.

## Saved artifacts

The persistent Volume is `qzhang-image-referee-runs`, mounted at `/outputs`.
Each invocation creates a separate directory under `/outputs/runs/` with:

- `metadata.json`: resolved source revisions and settings.
- `dataset/`: splits and evaluation metadata.
- `smoke.yaml`: generated Halo configuration.
- `base.log`, `training.log`, `trained.log`: stage logs, where the stage ran.
- `checkpoints/checkpoint-10/`: LoRA adapter if training completed.
- `base.json`, `trained.json`, `comparison.json`: evaluation results if completed.

The model download cache is under `/outputs/hf`. Persistent files consume storage
after a function stops. Keep needed results and review storage use after testing.

## Full reproduction

The smoke launcher has no full-training mode. After a successful smoke test,
prepare a separately budgeted v4 job with 4,000 training rows, the full 100-row
frozen evaluation, 475 training steps, and the original v4 hyperparameters. Then
evaluate the external benchmark. A complete repeat of Jasper's sequence also
requires his v3-to-SMPO stage and v6 mixed-data experiment.

See [the project plan](image-referee.md) and
[experiment records](../experiments/runs.json) for the existing variants.
