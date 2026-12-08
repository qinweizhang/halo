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
judgments); one open quality comparison had no objective winner. On the two
labelled comparisons, base accuracy was 58.3% with 16.7% both-order accuracy;
SFT v6 reached 66.7% and 45.8%. Across all 36 comparisons, order consistency
was 13.9% for base and 61.1% for SFT v6. The open task contributes to
consistency, not to the labelled accuracy.

Committed outputs: `experiments/evals/eval_funda_{base,v6}.json` and
`presentations/funda-orig-vs-ai.html`.

There is a separate original-versus-AI-staged audit for 36 room/style pairs.
It has no independently adjudicated preservation labels, so its order
consistency (8.3% base; 52.8% SFT v6) is not accuracy. Its base output parser
also accepted only 2 of 36 responses, compared with 35 of 36 for v6. See
`experiments/evals/eval_funda_orig_vs_ai_{base,v6}.json` and
`presentations/funda-direct-audit.html`.

## Scope and next experiment

These are Jasper's EditReward/MagicBrush-trained adapters. They show that a
broader referee can rank candidates on an external preference benchmark and a
small real-room set. They do not show that the Blender SFT or SMPO adapters
transfer to real images. The next controlled comparison should evaluate the base
and both qzhang Blender adapters on the same frozen external sample, then use
independent human ratings to check whether the selected edits are actually
better. No image editor was fine-tuned in these evaluations.

Regenerate the HTML from the committed JSON files with:

```bash
python3 scripts/image_referee/report_transfer_results.py
```
