# Reproduce the referee on Hugging Face Jobs

Run the smoke pipeline on the user's `qzhang` Hugging Face account, using its
event credits and a private bucket. The jobs are separate from Jasper's account
and the Modal setup. No Modal access token or secret is needed by these jobs.

## Resources and limits

The launcher creates private bucket `qzhang/halo-referee-runs`, uploads only referee
Python files, the v4 recipe, and the frozen evaluation reference, then submits:

1. A `cpu-basic` job, limited to 20 minutes, to build data and download the model.
2. One `h200` job, limited to 30 minutes, only after successful preparation.

Each stage has one attempt. H200 was listed at $5/hour when checked, so its
30-minute execution limit corresponds to $2.50 at that rate, plus CPU preparation
and any applicable storage or billing overhead. The user authorized up to $5 for
the first smoke test. Check actual billing and do not start a larger run or retry
without considering the remaining allowance.

Both jobs use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. A run-specific code
directory is mounted read-only at `/inputs`. The entrypoint copies the custom code
into the image's existing Halo checkout before invoking it. Artifacts are created
on local job storage and explicitly synced to the private bucket before exit.
The GPU stage restores that persisted run before evaluation or training. Model
files use a regular directory.

## Preview and run

Use the `whitecircle-py312` Conda environment on the original Mac, or install
`huggingface_hub` in another Python 3.12 environment. Authenticate as `qzhang` with
Jobs and bucket access. Confirm the credited account before submission.

```bash
hf auth whoami
hf jobs hardware
python scripts/image_referee/hf_train.py
```

The Python command previews the plan without API calls. After checking it:

```bash
python scripts/image_referee/hf_train.py --execute
```

If the streaming dataset exporter crashes during interpreter shutdown after
saving data, reuse a previously verified dataset to bypass that streaming step:

```bash
python scripts/image_referee/hf_train.py --execute \
  --dataset-source hf://buckets/qzhang/halo-referee-runs/runs/smoke-20261205-080706/dataset
```

This checks split sizes, decodes every saved image, and applies the same frozen
evaluation metadata check before preparing the model.

The launcher uses the saved Hugging Face credential and passes it through the Jobs
secret mechanism. Credentials are excluded from uploaded files and saved run
records. The code creates no public model or dataset repositories.

## Experiment scope

The ten-step smoke test uses 64 training rows and ten evaluation rows,
derived from the SFT v4 recipe. It is not a full reproduction of the reported
benchmark gains. It pins the currently resolved model and dataset revisions,
checks evaluation metadata against Jasper's first ten recorded examples, runs
fresh base evaluation, trains the LoRA adapter through Halo, and evaluates it.

Jasper's original revisions and pixel hashes were not recorded. Matching the
stored metadata does not prove pixel-identical historical data. Larger v4,
SMPO, and v6 experiments require a separate budget after validating this pipeline.

## Results and monitoring

The command prints the job links and polls their status. A failed preparation
prevents GPU submission. Local job records are written under
`/tmp/referee-hf-results/`, with a separate directory for each invocation.

Remote results live under `runs/` in the private bucket. Each run contains its
dataset, pinned-source metadata, generated config, logs, adapter checkpoint, and
base/trained result JSON files when those stages complete. Uploaded code and
SHA-256 hashes live under `code/`. On success, the launcher downloads the result
JSON files into the local run directory.

Use `hf jobs ps -a` to inspect jobs and `hf jobs logs` with the printed job identifier
to read logs. Jobs ending on a timeout or error do not imply a usable checkpoint;
inspect the saved logs before retrying. Keep datasets and weights outside Git.

The initial CPU job `6b13c637dccc34da9451d6fb` completed preparation in 256
seconds, but the mounted bucket did not retain its final files or model snapshot.
It started no GPU job. The launcher now explicitly syncs artifacts to avoid relying
on that mount's write-back behavior. A disconnected local status poll also retries
inspection of the same job rather than submitting another job.

See [the shared pipeline](../scripts/image_referee/reproduction.py),
[the HF launcher](../scripts/image_referee/hf_train.py), and
[the project plan](image-referee.md).

## Verified smoke run

Run `smoke-20261205-162440` completed under `qzhang` using
[CPU preparation](https://huggingface.co/jobs/qzhang/6b143ad2dccc34da9454117f)
and [one H200 job](https://huggingface.co/jobs/qzhang/6b143baa5f905d98005bd9d8).
The saved dataset came from `smoke-20261205-080706`; every image decoded and its
evaluation metadata matched the frozen reference. Halo completed ten steps in
29.16 seconds and persisted a 215,741,216-byte LoRA adapter.

| Metric | Base | Ten-step adapter |
|---|---:|---:|
| Correct judgments | 6/10 | 5/10 |
| Parsed responses | 10/10 | 9/10 |
| Both orders correct | 1/5 | 1/5 |

The smoke test shows no quality improvement. Five scenes cannot establish the
effect of training; use the full frozen evaluation set for a larger experiment.
The logs also warn about the Mistral tokenizer regex. Investigate tokenizer
loading consistently in Halo and the evaluator before a larger training run.
No tokenizer correction was applied to these measured results.

H200 execution lasted 226 seconds. Across all preparation attempts, CPU execution
totaled 823 seconds. At the checked rates of $5/hour and $0.01/hour, compute is
approximately $0.32, excluding storage and any billing adjustments. The estimate
uses job durations; the account billing page holds the actual charges.

Artifacts are in private bucket `qzhang/halo-referee-runs` under
`runs/smoke-20261205-162440/`, including `base.json`, `trained.json`,
`comparison.json`, logs, and `checkpoints/checkpoint-10/`. The Mac's downloaded
JSON results are under `/tmp/referee-hf-results/smoke-20261205-162440/`.
No full v4 or RL run has been launched on this account.
