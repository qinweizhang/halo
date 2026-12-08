"""Build a compact HTML report from the committed transfer-evaluation JSONs."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "experiments/evals"


def load(name: str) -> dict:
    return json.loads((EVALS / name).read_text())


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def metric_row(label: str, d: dict, keys: list[tuple[str, str]]) -> str:
    cells = "".join(f"<td>{pct(d.get(key))}</td>" for key, _ in keys)
    return f"<tr><th scope='row'>{html.escape(label)}</th>{cells}</tr>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "presentations/referee-transfer-results.html",
    )
    args = parser.parse_args()

    er = {
        "Base": load("eval_erbench_base.json"),
        "Jasper SFT v4": load("eval_erbench_v4.json"),
        "Jasper SFT v6": load("eval_erbench_v6.json"),
    }
    funda = {
        "Base": load("eval_funda_base.json"),
        "Jasper SFT v6": load("eval_funda_v6.json"),
        "qzhang Blender SFT": load("eval_funda_blender_sft.json"),
        "qzhang Blender SMPO": load("eval_funda_blender_smpo.json"),
    }
    direct = {
        "Base": load("eval_funda_orig_vs_ai_base.json"),
        "Jasper SFT v6": load("eval_funda_orig_vs_ai_v6.json"),
    }
    audit = {
        "Base": load("eval_funda_audit_base.json"),
        "Jasper SFT v6": load("eval_funda_audit_v6.json"),
        "qzhang Blender SFT": load("eval_funda_audit_blender_sft.json"),
        "qzhang Blender SMPO": load("eval_funda_audit_blender_smpo.json"),
    }

    er_columns = [
        ("pairwise_accuracy", "Pairwise accuracy"),
        ("both_ok", "Both orders correct"),
        ("order_consistency", "Order consistency"),
        ("pred_left_rate", "Left-choice rate"),
        ("parse_rate", "Parse rate"),
    ]
    er_rows = "".join(metric_row(name, data, er_columns) for name, data in er.items())
    funda_columns = [
        ("objective_accuracy", "Objective accuracy"),
        ("objective_both_ok", "Both orders correct"),
        ("all_order_consistency", "Consistency, all tasks"),
        ("pred_left_rate", "Left-choice rate"),
    ]
    funda_rows = "".join(metric_row(name, data, funda_columns) for name, data in funda.items())

    direct_rows = "".join(
        "<tr>"
        f"<th scope='row'>{html.escape(name)}</th>"
        f"<td>{pct(data.get('order_consistency'))}</td>"
        f"<td>{data.get('consistent_original', 0)}/36</td>"
        f"<td>{data.get('consistent_ai_staged', 0)}/36</td>"
        f"<td>{data.get('inconsistent', 0)}/36</td>"
        "</tr>"
        for name, data in direct.items()
    )
    audit_rows = "".join(
        "<tr>"
        f"<th scope='row'>{html.escape(name)}</th>"
        f"<td>{pct(data.get('parse_rate'))}</td>"
        f"<td>{data.get('pass_count', 0)}</td>"
        f"<td>{data.get('fail_count', 0)}</td>"
        "</tr>"
        for name, data in audit.items()
    )

    key_map = {r["key"]: r for r in er["Jasper SFT v6"]["records"]}
    comparison = []
    for base_record in er["Base"]["records"]:
        adapted = key_map[base_record["key"]]
        if base_record["both_ok"] != adapted["both_ok"]:
            comparison.append((base_record, adapted))
        if len(comparison) == 3:
            break
    examples = "".join(
        "<article class='example'>"
        f"<h3>{html.escape(str(adapted['task_type']))} · {html.escape(str(adapted['dimension']))}</h3>"
        f"<p><b>Instruction:</b> {html.escape(adapted['instruction'])}</p>"
        f"<p><b>Base:</b> {html.escape(str(base['orig_pred']))} in original order; "
        f"both orders {'correct' if base['both_ok'] else 'not both correct'}.</p>"
        f"<p><b>SFT v6:</b> {html.escape(str(adapted['orig_pred']))} in original order; "
        f"both orders {'correct' if adapted['both_ok'] else 'not both correct'}.</p>"
        f"<p class='evidence'>{html.escape(str(adapted.get('orig_evidence', ''))[:450])}</p>"
        "</article>"
        for base, adapted in comparison
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image referee transfer results</title><style>
:root{color-scheme:light;--ink:#17232a;--muted:#586970;--line:#d5e0dc;--green:#dff3e9;--cream:#f7f5ef;--accent:#176c56}
*{box-sizing:border-box}body{margin:0;background:#f1f5f2;color:var(--ink);font:16px/1.55 system-ui,-apple-system,sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 24px 70px}.hero{padding:38px;border-radius:22px;background:#173c36;color:white}
.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-size:.78rem;color:#c6e7dc}.hero h1{font-size:clamp(2rem,4vw,3.5rem);line-height:1.04;margin:.5rem 0 1rem;max-width:760px}
.hero p{max-width:760px;color:#e4f0eb}.stamp{margin-top:24px;color:#b9d9cf;font-size:.9rem}.callout{background:#fff8df;border:1px solid #e7d89e;padding:16px 18px;border-radius:14px;margin:22px 0}
section{margin:38px 0}.section-head{display:flex;gap:14px;align-items:baseline}.number{font-size:1.5rem;color:var(--accent);font-weight:750}.section-head h2{margin:.25rem 0;font-size:1.8rem}
.card{background:white;border:1px solid var(--line);border-radius:16px;padding:22px;margin:18px 0;box-shadow:0 6px 24px #17232a0a}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.95rem}th,td{text-align:right;border-bottom:1px solid var(--line);padding:11px 10px;white-space:nowrap}thead th{color:var(--muted);font-size:.82rem}th:first-child{text-align:left}tbody th{font-weight:650}tbody tr:nth-child(2){background:#f0faf5}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}.fact{background:var(--cream);padding:15px;border-radius:12px}.fact b{display:block;font-size:1.25rem;color:var(--accent)}.fact span{font-size:.9rem;color:var(--muted)}
.examples{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}.example{border:1px solid var(--line);padding:16px;border-radius:13px;background:#fbfcfa}.example h3{margin:0 0 10px}.example p{margin:8px 0}.evidence{border-left:3px solid #93c9b4;padding-left:10px;color:var(--muted);font-size:.92rem}
a{color:#116b55}small,.muted{color:var(--muted)}.caveat{border-left:4px solid #d5a53a;padding:12px 16px;background:#fff9e8}
footer{border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:.9rem}
</style></head><body><main>
<header class="hero"><div class="eyebrow">Image referee · transfer studies</div><h1>Can the referee pick better edits beyond Blender?</h1>
<p>External preference and real-room evaluations show both what generalizes and where the Blender-trained referee falls short. The results compare Jasper’s broader EditReward/MagicBrush adapters with qzhang’s Blender SFT and SMPO adapters.</p>
<div class="stamp">Repository results reviewed 8 December 2026</div></header>
<div class="callout"><b>Model provenance:</b> EditReward-Bench results are Jasper’s SFT v4/v6. Funda style ranking includes qzhang’s Blender SFT and SMPO adapters. They were evaluated on the same real-room tasks, with weak transfer performance.</div>
<section><div class="section-head"><span class="number">03</span><h2>OOD preference ranking</h2></div>
<p>On 80 task-stratified scenes from <a href="https://huggingface.co/datasets/EditScore/EditReward-Bench">EditScore/EditReward-Bench</a>, each instruction and two candidate edits were presented in both orders (160 judgments per model). The dataset supplies a human-preferred candidate, so accuracy measures whether the referee selects it. “Both orders correct” requires both presentations for the same scene to be correct.</p>
<div class="facts"><div class="fact"><b>80 scenes</b><span>one frozen sample</span></div><div class="fact"><b>160</b><span>candidate comparisons per model</span></div><div class="fact"><b>+19.4 pts</b><span>v6 accuracy over base</span></div><div class="fact"><b>2.8×</b><span>v6 both-order success vs base</span></div></div>
<div class="card table-wrap"><table><thead><tr><th>Model</th><th>Pairwise accuracy</th><th>Both orders correct</th><th>Order consistency</th><th>Left-choice rate</th><th>Parse rate</th></tr></thead><tbody>"""
        + er_rows
        + """</tbody></table></div>
<p class="muted">The base strongly favors the right-hand candidate. Both trained adapters are closer to balanced, and their paired-order consistency is much higher. This is an evaluation of candidate selection against existing human preference labels; it does not show that either model generated better edits.</p>
<h3>Sample decisions</h3><div class="examples">"""
        + examples
        + """</div></section>
<section><div class="section-head"><span class="number">04</span><h2>Real-room staging selection</h2></div>
<p>On 12 Funda room photos, the referee compared three pairs of virtually staged versions per room. Two comparisons had a specified requested style (24 scene tasks, 48 judgments); the third was an open quality comparison with no objective preferred answer. All 36 scene tasks were order-swapped.</p>
<div class="card table-wrap"><table><thead><tr><th>Model</th><th>Accuracy on 24 style tasks</th><th>Both orders correct</th><th>Order consistency, all 36</th><th>Left-choice rate</th></tr></thead><tbody>"""
        + funda_rows
        + """</tbody></table></div>
<p>Jasper v6 leads the two objective style comparisons. The Blender SFT and SMPO adapters score below the unmodified base on accuracy (54.2% and 52.1% versus 58.3%). Their both-order success is 12.5% and 20.8%, respectively. The open comparison contributes only to consistency, not to accuracy. The 12-room sample is small, but it shows no useful transfer from Blender-only training to this broader real-photo task.</p>
<p><a href="funda-4way-comparison.html">Open the four-model room-photo gallery and evidence</a>.</p>
<div class="card"><h3>Separate original-versus-staged audit</h3><p>This audit compares each original room with three AI-staged versions. It has no independent ground-truth label for whether each staged image truly preserved the architecture, so only order consistency and the model’s consistent choice are reported.</p>
<div class="table-wrap"><table><thead><tr><th>Model</th><th>Order consistency</th><th>Consistently chose original</th><th>Consistently chose staged</th><th>Order-inconsistent</th></tr></thead><tbody>"""
        + direct_rows
        + """</tbody></table></div><p class="muted">This comparison has no independent ground-truth preservation labels, so order consistency is not accuracy.</p>
<h4>Architecture-audit output diagnostics</h4><p>The direct audit asks each model to label the staged image PASS or FAIL. Without independent labels, PASS/FAIL counts are not accuracy; parse rates show whether the structured response could be read.</p>
<div class="table-wrap"><table><thead><tr><th>Model</th><th>Parse rate</th><th>PASS</th><th>FAIL</th></tr></thead><tbody>"""
        + audit_rows
        + """</tbody></table></div><p class="muted">Parse rates were 5.6% for base, 97.2% for Jasper v6, 72.2% for Blender SFT, and 8.3% for Blender SMPO. Do not compare their verdict rates until this output-format problem is corrected. <a href="funda-direct-audit.html">Open the direct audit report</a>.</p></div></section>
<section><div class="section-head"><span class="number">Next</span><h2>What this means for our Blender adapters</h2></div>
<div class="caveat"><b>Remaining:</b> qzhang’s Blender SFT and SMPO adapters have not been evaluated on EditReward-Bench. On Funda, both trail the base model on objective style selection. The next step is training on broader real editing preferences and controlled non-Blender defects, then repeating frozen external evaluations. These runs train the referee; no image editor was fine-tuned.</div>
<p>For a reproducible snapshot, see <a href="../experiments/evals/eval_erbench_base.json">EditReward base</a>, <a href="../experiments/evals/eval_erbench_v4.json">v4</a>, <a href="../experiments/evals/eval_erbench_v6.json">v6</a>, and the <a href="../experiments/evals/eval_funda_blender_sft.json">Funda Blender SFT</a> and <a href="../experiments/evals/eval_funda_blender_smpo.json">SMPO results</a>.</p></section>
<footer>Generated from committed evaluation JSON by <code>scripts/image_referee/report_transfer_results.py</code>. Candidate image pixels are not embedded for the EditReward sample; the linked Funda gallery contains the room examples.</footer>
</main></body></html>""",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
