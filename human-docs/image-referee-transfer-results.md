# Image referee transfer results

This report organizes Jasper's already-completed external preference and real-room
evaluation runs. It is not an evaluation of qzhang's Blender-trained adapters.
The generated [HTML report](../presentations/referee-transfer-results.html)
includes the per-condition metrics, sample decisions, and links to the Funda
image galleries.

## Step 3: external candidate preferences

The run sampled 80 task-stratified examples from the public
`EditScore/EditReward-Bench` dataset. Each source, instruction, and pair of edits
was evaluated in both candidate orders, for 160 decisions per model. The dataset
provides a human preference label. The base scored 60.6% accuracy and selected
the preferred edit in both orders for 25.0% of scenes. Jasper's SFT v4 scored
80.0% and 73.8%; SFT v6 scored 77.5% and 70.0%. The tested sample's recorded
dimension is `prompt_following`, so this result should not be read as balanced
coverage of every editing failure category.

Committed outputs: `experiments/evals/eval_erbench_{base,v4,v6}.json`.
The evaluation implementation is `scripts/image_referee/eval_editreward_bench.py`.

## Step 4: real-room candidate ranking

The Funda evaluation used 12 real room photos and 3 candidate-style comparisons
per room. Two styles had explicit requested-style labels (24 scene tasks, 48
judgments); one open quality comparison had no objective winner. The four-way
comparison measured:

| Model | Accuracy on 24 labelled tasks | Both orders correct | Order consistency on all 36 |
|---|---:|---:|---:|
| Base | 58.3% | 16.7% | 13.9% |
| Jasper SFT v6 | 66.7% | 45.8% | 61.1% |
| qzhang Blender SFT | 54.2% | 12.5% | 16.7% |
| qzhang Blender SMPO | 52.1% | 20.8% | 36.1% |

The open task contributes to consistency, not to labelled accuracy. The two
Blender adapters scored below base on the labelled style task, which is evidence
that the Blender-only behavior did not transfer to this broader real-photo task.

Committed outputs: `experiments/evals/eval_funda_{base,v6}.json` and
`presentations/funda-orig-vs-ai.html`.

There are also original-versus-AI-staged audits for 36 room/style pairs. They
have no independently adjudicated preservation labels, so their consistency
scores are not accuracy. The separate structured architecture audit parsed
2/36 base responses, 35/36 Jasper v6 responses, 26/36 Blender SFT responses,
and 3/36 Blender SMPO responses. Its PASS/FAIL rates are not comparable until
the output-format problem is corrected. See the `eval_funda_audit_*.json`
files and `presentations/funda-direct-audit.html`.

## Scope and next experiment

Jasper's EditReward/MagicBrush adapters improve over base on the external
preference benchmark and the small Funda set. The qzhang Blender adapters trail
base on the labelled Funda style task and remain untested on EditReward-Bench.
The next experiment should evaluate base, Blender SFT, and Blender SMPO on the
same frozen EditReward-Bench sample. A broader training mix should then be
tested before using the referee to select real edits. No image editor was
fine-tuned in these evaluations.

Regenerate the HTML from the committed JSON files with:

```bash
python3 scripts/image_referee/report_transfer_results.py
```
