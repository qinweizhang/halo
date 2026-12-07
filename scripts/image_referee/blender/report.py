"""Build a self-contained HTML report from measured Blender referee judgments."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image


def escape(value) -> str:
    return html.escape(str(value), quote=True)


def safe_url(value) -> str:
    text = str(value or "")
    return text if urlparse(text).scheme in {"https", "http"} else ""


def summarize(records: list[dict]) -> dict:
    """Count judgments and complete scene pairs without treating orders as independent scenes."""
    pairs = defaultdict(dict)
    for r in records:
        pairs[r["scene_id"]][r["order"]] = r
    complete = [p for p in pairs.values() if set(p) == {"orig", "swapped"}]
    correct = sum(r["correct"] for r in records)
    parsed = sum(r["parsed"] for r in records)
    both = sum(all(r["correct"] for r in p.values()) for p in complete)
    consistent = sum(
        all(r["parsed"] for r in p.values()) and p["orig"]["pred_winner"] != p["swapped"]["pred_winner"]
        for p in complete
    )
    return {
        "judgments": len(records),
        "scenes": len(pairs),
        "complete_scenes": len(complete),
        "correct": correct,
        "parsed": parsed,
        "both_correct": both,
        "consistent": consistent,
        "left": sum(r["parsed"] and r["pred_winner"] == "left" for r in records),
    }


def fraction(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.1f}%" if denominator else "—"


def rejection_counts(records: list[dict]) -> dict:
    counts = {"ties": 0, "other_nonbinary": 0, "malformed": 0}
    decoder = json.JSONDecoder()
    for record in records:
        if record["parsed"]:
            continue
        raw = record.get("raw_text", "")
        try:
            value, _ = decoder.raw_decode(raw[raw.index("{") :])
            if not isinstance(value, dict):
                raise ValueError("Not an object")
            kind = "ties" if str(value.get("winner", "")).lower() == "tie" else "other_nonbinary"
        except ValueError:
            kind = "malformed"
        counts[kind] += 1
    return counts


def validated_models(results: dict, manifest: dict[str, dict]) -> list[dict]:
    labels = set()
    models = []
    for model in results["models"]:
        label = str(model["label"])
        if label in labels:
            raise ValueError(f"Duplicate model label: {label}")
        labels.add(label)
        seen = set()
        records = []
        for record in model["records"]:
            r = dict(record)
            scene = manifest.get(r["scene_id"])
            if scene is None or r["order"] not in {"orig", "swapped"}:
                raise ValueError("Judgment references an unknown scene or order")
            key = (r["scene_id"], r["order"])
            if key in seen:
                raise ValueError("Duplicate scene/order judgment")
            seen.add(key)
            left_correct = scene["correct_candidate"] == ("a" if r["order"] == "orig" else "b")
            expected = "left" if left_correct else "right"
            if r["gold_winner"] != expected:
                raise ValueError(f"Gold label disagrees with manifest: {key}")
            if r["pred_winner"] not in {"left", "right", None}:
                raise ValueError("Unsupported predicted winner")
            if bool(r["parsed"]) != (r["pred_winner"] in {"left", "right"}):
                raise ValueError("Parse flag disagrees with predicted winner")
            actual_correct = bool(r["parsed"]) and r["pred_winner"] == expected
            if "correct" in r and bool(r["correct"]) != actual_correct:
                raise ValueError("Stored correctness disagrees with verdict")
            r["correct"] = actual_correct
            records.append(r)
        models.append({**model, "label": label, "records": records, "measured": summarize(records)})
    if not models:
        raise ValueError("No model measurements supplied")
    return models


def thumbnail(root: Path, relative: str, cache: dict[str, str]) -> str:
    if relative not in cache:
        path = (root / relative).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Image path leaves the dataset directory")
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((320, 320))
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=76, optimize=True)
        cache[relative] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return cache[relative]


def breakdown(models: list[dict], manifest: dict[str, dict], dimension: str) -> str:
    def key(scene):
        if dimension == "shape":
            return str(scene["scene"]["shape"])
        if dimension == "axis":
            return str(scene["defect"]["axis"])
        factor = float(scene["defect"]["scale_factor"])
        return f"{factor:g}×"

    groups = sorted({key(scene) for scene in manifest.values()})
    rows = []
    for group in groups:
        cells = []
        for model in models:
            subset = [r for r in model["records"] if key(manifest[r["scene_id"]]) == group]
            s = summarize(subset)
            percentage = 100 * s["correct"] / s["judgments"] if s["judgments"] else 0
            cells.append(
                f'<td><div class="bar"><i style="width:{percentage:.2f}%"></i></div>'
                f"<strong>{fraction(s['correct'], s['judgments'])}</strong> "
                f'<span class="muted">{s["correct"]}/{s["judgments"]} judgments · '
                f"{s['complete_scenes']} paired scenes</span></td>"
            )
        rows.append(f'<tr><th scope="row">{escape(group)}</th>{"".join(cells)}</tr>')
    headers = "".join(f"<th>{escape(m['label'])}</th>" for m in models)
    return f'<div class="table-wrap"><table><thead><tr><th>{dimension.title()}</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def generate_report(results: dict, scene_records: list[dict], image_root: Path, title: str) -> str:
    manifest = {s["scene_id"]: s for s in scene_records}
    if len(manifest) != len(scene_records):
        raise ValueError("Duplicate scene IDs in manifest")
    models = validated_models(results, manifest)
    comparison = ""
    if results.get("reference_summary"):
        compared = list(results["reference_summary"]["models"])
        compared.extend({"stage": results["stage"], "label": m["label"], **m["measured"]} for m in models)
        comparison_rows = []
        for item in compared:
            for count, total in (
                ("correct", "judgments"),
                ("both_correct", "complete_scenes"),
                ("parsed", "judgments"),
            ):
                if (
                    not isinstance(item[count], int)
                    or not isinstance(item[total], int)
                    or not 0 <= item[count] <= item[total]
                ):
                    raise ValueError("Invalid cross-stage summary counts")
            comparison_rows.append(
                f"<tr><th>{escape(item['stage'])}</th><td>{escape(item['label'])}</td>"
                f"<td>{fraction(item['correct'], item['judgments'])} ({item['correct']}/{item['judgments']})</td>"
                f"<td>{fraction(item['both_correct'], item['complete_scenes'])} ({item['both_correct']}/{item['complete_scenes']})</td>"
                f"<td>{fraction(item['parsed'], item['judgments'])}</td></tr>"
            )
        comparison = (
            '<section id="comparison"><h2>Comparison with the simple-scene benchmark</h2>'
            '<div class="table-wrap"><table><thead><tr><th>Scene set</th><th>Condition</th>'
            "<th>Judgment accuracy</th><th>Both orders correct</th><th>Valid binary verdicts</th>"
            f"</tr></thead><tbody>{''.join(comparison_rows)}</tbody></table></div>"
            '<p class="muted">The checkpoints and prompt are unchanged. These are different scene sets, '
            "with several visual factors changing together. Differences are descriptive, not a paired "
            "ablation or evidence of learning between stages.</p></section>"
        )
    cache = {}
    model_cards = []
    for model in models:
        s = model["measured"]
        metrics = [
            ("Judgment accuracy", s["correct"], s["judgments"]),
            ("Both orders correct", s["both_correct"], s["complete_scenes"]),
            ("Order consistency", s["consistent"], s["complete_scenes"]),
            ("Valid binary verdicts", s["parsed"], s["judgments"]),
            ("Left predictions", s["left"], s["parsed"]),
        ]
        tiles = "".join(
            f'<div class="metric"><span>{name}</span><b>{fraction(n, d)}</b><small>{n}/{d}</small></div>'
            for name, n, d in metrics
        )
        provenance = model.get("adapter_provenance") or "Unmodified base model"
        if not isinstance(provenance, str):
            provenance = json.dumps(provenance, ensure_ascii=False)
        rejected = rejection_counts(model["records"])
        model_cards.append(
            f'<article class="model"><h3>{escape(model["label"])}</h3><p class="muted provenance">{escape(provenance)}</p>'
            f'<div class="metrics">{tiles}</div><p class="coverage">{s["scenes"]}/{len(manifest)} scenes represented · '
            f"{s['complete_scenes']}/{len(manifest)} scenes have both orders</p>"
            f'<p class="muted">Unsupported ties: {rejected["ties"]} · Other non-binary verdicts: '
            f"{rejected['other_nonbinary']} · Malformed JSON: {rejected['malformed']}. "
            "All rejected verdicts count as incorrect in overall accuracy.</p></article>"
        )
    lookup = [{(r["scene_id"], r["order"]): r for r in m["records"]} for m in models]
    gallery = []
    for scene in scene_records:
        sid = scene["scene_id"]
        figures = "".join(
            f'<figure><img loading="lazy" src="{thumbnail(image_root, path, cache)}" alt="{escape(sid)} {label}">'
            f"<figcaption>{label}</figcaption></figure>"
            for label, path in [
                ("Original", scene["source"]),
                ("Candidate A", scene["candidates"]["a"]),
                ("Candidate B", scene["candidates"]["b"]),
            ]
        )
        detail = []
        statuses = []
        searchable = [sid, scene["instruction"], scene["scene"]["shape"], scene["defect"]["axis"]]
        for index, model in enumerate(models):
            rows = []
            model_records = []
            for order in ("orig", "swapped"):
                r = lookup[index].get((sid, order))
                if r is None:
                    rows.append(f'<p class="muted">{order}: measurement missing</p>')
                    continue
                model_records.append(r)
                verdict = "Correct" if r["correct"] else "Non-binary / unparsed" if not r["parsed"] else "Incorrect"
                css = "good" if r["correct"] else "bad"
                elapsed = r.get("elapsed_seconds")
                timing = f" · {float(elapsed):.2f}s" if elapsed is not None else ""
                rows.append(
                    f'<div class="verdict"><span class="badge {css}">{verdict}</span> '
                    f"<b>{order}</b> · gold {escape(r['gold_winner'])} · predicted {escape(r['pred_winner'] or 'unparsed')}{timing}"
                    f"<p>{escape(r.get('evidence', ''))}</p><details><summary>Raw model response</summary>"
                    f"<pre>{escape(r.get('raw_text', ''))}</pre></details></div>"
                )
                searchable.append(str(r.get("evidence", "")))
            status = (
                "missing"
                if len(model_records) != 2
                else "unparsed"
                if any(not r["parsed"] for r in model_records)
                else "correct"
                if all(r["correct"] for r in model_records)
                else "error"
            )
            statuses.append(status)
            detail.append(
                f'<section class="model-verdict" data-model="{index}"><h4>{escape(model["label"])}</h4>{"".join(rows)}</section>'
            )
        attrs = escape(json.dumps(statuses))
        defect = scene["defect"]
        gallery.append(
            f'<article class="scene" data-shape="{escape(scene["scene"]["shape"])}" data-statuses="{attrs}" '
            f'data-search="{escape(" ".join(searchable).lower())}"><header><h3>{escape(sid)}</h3>'
            f'<span class="pill">{escape(scene["scene"]["shape"])} · {escape(defect["axis"])} '
            f'{float(defect["scale_factor"]):g}×</span></header><p class="instruction">{escape(scene["instruction"])}</p>'
            f'<div class="triplet">{figures}</div><p class="truth">Controlled label: candidate {escape(scene["correct_candidate"].upper())} '
            f"preserves proportions. Defect: {escape(defect.get('operation', 'scale'))} along {escape(defect['axis'])}.</p>"
            f'<div class="verdicts">{"".join(detail)}</div></article>'
        )
    dataset = results.get("dataset", {})
    dataset_url = (
        safe_url(f"https://huggingface.co/datasets/{dataset.get('repo_id', '')}") if dataset.get("repo_id") else ""
    )
    job = results.get("job", {})
    job_url = safe_url(job.get("url"))
    provenance_items = [
        (
            "Dataset",
            f'<a href="{escape(dataset_url)}">{escape(dataset.get("repo_id", "Not supplied"))}</a>'
            if dataset_url
            else "Not supplied",
        ),
        ("Dataset revision", escape(dataset.get("revision", "Not supplied"))),
        ("Model revision", escape(results.get("model_revision", "Not supplied"))),
        (
            "GPU job",
            f'<a href="{escape(job_url)}">{escape(job.get("id", job_url))}</a>'
            if job_url
            else escape(job.get("id", "Not supplied")),
        ),
    ]
    if job.get("running_seconds") is not None:
        provenance_items.append(("Job runtime", f"{float(job['running_seconds']):.1f} seconds"))
    if results.get("code_commit"):
        provenance_items.append(("Evaluation code commit", escape(results["code_commit"])))
    if results.get("report_generator_sha256"):
        provenance_items.append(("Report generator SHA-256", escape(results["report_generator_sha256"])))
    if results.get("reference_summary", {}).get("source_sha256"):
        provenance_items.append(("Simple-result JSON SHA-256", escape(results["reference_summary"]["source_sha256"])))
    if job.get("cost_estimate") is not None:
        provenance_items.append(
            ("Compute estimate", f"${float(job['cost_estimate']):.2f}; excludes storage and billing adjustments")
        )
    provenance_html = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in provenance_items)
    notes = "".join(f"<li>{escape(note)}</li>" for note in results.get("comparison_notes", []))
    shape_options = "".join(
        f'<option value="{escape(shape)}">{escape(shape.title())}</option>'
        for shape in sorted({s["scene"]["shape"] for s in scene_records})
    )
    model_options = "".join(f'<option value="{i}">{escape(m["label"])}</option>' for i, m in enumerate(models))
    stages = escape(str(results.get("stage", "Blender benchmark")))
    trained = bool(results.get("training_run"))
    lead = (
        f"{len(manifest)} held-out Blender scenes, two candidate orders each. Base, SFT, and SMPO are compared."
        if trained
        else f"{len(manifest)} controlled scenes. Two candidate orders per model. No training was performed in this stage."
    )
    notice = (
        "These held-out synthetic measurements test controlled recoloring and proportion preservation. "
        "They do not establish transfer to real photographs or general image-editing tasks. The two orders "
        "share one scene and are not independent samples."
        if trained
        else "These measurements test controlled recoloring and proportion preservation. They do not establish "
        "real-world transfer or a training gain. The two presentation orders share one scene; they are not "
        "independent samples."
    )
    body = f"""<div class="container"><header class="hero"><div class="eyebrow">IMAGE REFEREE / {stages}</div>
+<h1>{escape(title)}</h1><p class="lead">{lead}</p>
+<nav><a href="#results">Results</a><a href="#breakdowns">Breakdowns</a><a href="#scenes">Scene review</a><a href="#provenance">Provenance</a></nav></header>
+<section class="notice"><strong>Diagnostic synthetic benchmark</strong><p>{notice}</p></section>
+<section id="results"><h2>Measured results</h2>{"".join(model_cards)}
+<details class="definitions"><summary>Metric definitions</summary><ul><li>Judgment accuracy counts every presentation. Unsupported ties and malformed responses count as incorrect. A valid binary verdict requires a left/right winner; this is stricter than JSON syntax validity.</li><li>Both orders correct counts scenes whose original and swapped presentations are both correct. It does not mean both candidates are acceptable.</li><li>Order consistency requires two parsed judgments that select the same physical candidate after swapping its position.</li><li>Left predictions is the fraction of parsed responses choosing the left candidate.</li><li>Coverage shows missing judgments explicitly. No confidence interval treats repeated orders as independent samples.</li></ul></details>{f'<ul class="notes">{notes}</ul>' if notes else ""}</section>
+{comparison}<section id="breakdowns"><h2>Where judgments succeed or fail</h2><p class="muted">Rates below count judgments; paired-scene counts show the underlying sample size. Categories are descriptive and can be correlated.</p>
+<h3>Object family</h3>{breakdown(models, manifest, "shape")}<h3>Deformation axis</h3>{breakdown(models, manifest, "axis")}<h3>Scale factor</h3>{breakdown(models, manifest, "severity")}</section>
+<section id="scenes"><h2>Inspect the scenes</h2><p class="muted">Images show the original candidate order. A swapped judgment presents candidate B on the left and candidate A on the right.</p>
+<div class="filters"><label>Model<select id="model-filter">{model_options}</select></label><label>Outcome<select id="status-filter"><option value="all">All scenes</option><option value="problem">Any error or missing verdict</option><option value="correct">Both orders correct</option><option value="unparsed">Non-binary / unparsed</option><option value="missing">Missing measurement</option></select></label><label>Shape<select id="shape-filter"><option value="all">All shapes</option>{shape_options}</select></label><label class="search">Search<input id="search-filter" type="search" placeholder="Scene, instruction, or evidence"></label></div>
+<p id="visible-count" aria-live="polite"></p><div class="gallery">{"".join(gallery)}</div></section>
+<section id="provenance"><h2>Reproduce and interpret</h2><dl>{provenance_html}</dl><p class="muted">This report is self-contained. Images are display thumbnails; use the pinned dataset for original PNG bytes. Ground-truth labels and diagnostic metadata must stay outside model-visible prompts. Raw responses are preserved under each judgment.</p></section>
+<footer>White Circle Halo Competition · image-editing referee · measured evaluation report</footer></div>""".replace(
        "\n+", "\n"
    )
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head><body>{body}<script>{JS}</script></body></html>'


CSS = """
:root{color-scheme:dark;--bg:#090e18;--panel:#121c2c;--line:#28364c;--text:#edf3fb;--muted:#a0aec3;--accent:#77e4c9;--bad:#ff9c9c}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:20px}body{margin:0;background:radial-gradient(ellipse at 85% 0,#173047 0,transparent 45%),var(--bg);color:var(--text);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.container{max-width:1180px;margin:auto;padding:48px 24px}a{color:var(--accent);overflow-wrap:anywhere}h1{font-size:clamp(34px,5vw,62px);line-height:1.08;letter-spacing:-.04em;margin:20px 0}h2{font-size:28px;letter-spacing:-.02em;margin:40px 0 20px}h3{font-size:20px;margin:24px 0 12px}h4{margin:6px 0 14px}.eyebrow{font-size:12px;letter-spacing:.18em;color:var(--accent)}.lead{max-width:750px;color:#bfccde;font-size:20px}nav{display:flex;flex-wrap:wrap;gap:24px;margin:32px 0}nav a{text-decoration:none}.notice{border-left:3px solid var(--accent);background:#102329;padding:20px 24px;border-radius:4px 14px 14px 4px;margin:36px 0}.notice p{margin:8px 0 0}.model{background:linear-gradient(135deg,#18263b,var(--panel));border:1px solid var(--line);border-radius:16px;padding:22px;margin:16px 0}.model h3{margin:0 0 8px}.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:22px 0}.metric{border-left:1px solid #35445a;padding-left:14px}.metric span,.metric small{display:block;color:var(--muted);font-size:12px}.metric b{display:block;font-size:31px;letter-spacing:-.04em}.coverage,.muted{color:var(--muted)}.coverage{font-size:13px;margin:0}.provenance{font-size:13px;overflow-wrap:anywhere}.definitions{padding:18px;border:1px solid var(--line);border-radius:12px}.definitions summary,details summary{cursor:pointer;color:var(--accent)}.definitions li{margin:10px 0}.notes{border:1px solid var(--line);padding:18px 18px 18px 36px;border-radius:12px}.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px}table{width:100%;border-collapse:collapse;min-width:500px;background:#0e1725}th,td{text-align:left;padding:14px 18px;border-bottom:1px solid var(--line);vertical-align:middle}thead th{font-size:12px;color:var(--muted);background:#152135}tbody tr:last-child>*{border-bottom:0}td .muted{display:block;font-size:11px}.bar{height:5px;width:100%;max-width:180px;background:#243348;border-radius:3px;margin-bottom:8px}.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}.filters{display:flex;flex-wrap:wrap;gap:14px;padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:12px;position:sticky;top:10px;z-index:3;box-shadow:0 6px 24px #0005}.filters label{font-size:12px;color:var(--muted);flex:1;min-width:150px}.filters .search{flex:2}select,input{display:block;width:100%;padding:10px 12px;border:1px solid #384a64;border-radius:7px;background:#0c1421;color:var(--text);font:inherit;margin-top:5px}.scene{border:1px solid var(--line);border-radius:16px;background:var(--panel);padding:22px;margin:22px 0}.scene>header{display:flex;align-items:center;justify-content:space-between;gap:14px}.scene h3{margin:0}.pill{font-size:12px;white-space:nowrap;background:#25354b;padding:5px 10px;border-radius:20px;color:#c6d6e9}.instruction{color:#d7e3f3}.triplet{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.triplet figure{margin:0}.triplet img{display:block;width:100%;aspect-ratio:1;border-radius:8px;background:#1a2535;object-fit:contain}.triplet figcaption{font-size:12px;color:var(--muted);padding:6px 0}.truth{font-size:13px;color:var(--accent)}.verdicts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.model-verdict{min-width:0;padding:16px;border:1px solid var(--line);border-radius:10px}.verdict{font-size:12px;margin-bottom:16px;line-height:1.65}.verdict:last-child{margin-bottom:0}.verdict p{margin:8px 0;color:#c2d0e3}.badge{display:inline-block;padding:2px 7px;border-radius:4px;font-size:11px;margin-right:4px}.good{color:#9df2c8;background:#173c31}.bad{color:var(--bad);background:#462b32}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:#08111e;padding:12px;border-radius:6px;max-height:300px;overflow:auto}dl{display:grid;grid-template-columns:170px 1fr;gap:12px 20px;background:var(--panel);padding:24px;border:1px solid var(--line);border-radius:14px}dt{font-size:13px;color:var(--muted)}dd{margin:0;font:13px/1.7 ui-monospace,monospace;overflow-wrap:anywhere}footer{margin:48px 0 0;border-top:1px solid var(--line);padding-top:20px;font-size:12px;color:var(--muted)}[hidden]{display:none!important}@media(max-width:700px){.container{padding:28px 14px}.metrics{grid-template-columns:repeat(2,1fr);gap:20px}.metric b{font-size:28px}.scene{padding:14px}.scene>header{align-items:flex-start;flex-direction:column}.triplet{gap:5px}.filters{position:static}.filters label{min-width:130px}dl{grid-template-columns:1fr;gap:4px}dd{margin-bottom:14px}.verdicts{grid-template-columns:1fr}}@media print{body{background:white;color:#111}.container{max-width:none}.filters,nav{display:none}.scene,.model,.notice,.model-verdict,dl,table{background:#fff;color:#111;break-inside:avoid}.muted,.coverage,.provenance,dt,.triplet figcaption{color:#555}.scene[hidden]{display:block!important}a{color:#174a61}}
"""

JS = """
(() => {
  const model=document.getElementById('model-filter');
  const status=document.getElementById('status-filter');
  const shape=document.getElementById('shape-filter');
  const search=document.getElementById('search-filter');
  const scenes=[...document.querySelectorAll('.scene')];
  function update(){
    let visible=0;
    for(const scene of scenes){
      const state=JSON.parse(scene.dataset.statuses)[Number(model.value)];
      const matchesStatus=status.value==='all'||(status.value==='problem'?state!=='correct':state===status.value);
      const show=matchesStatus&&(shape.value==='all'||scene.dataset.shape===shape.value)&&scene.dataset.search.includes(search.value.toLowerCase().trim());
      scene.hidden=!show;
      if(show) visible++;
      for(const section of scene.querySelectorAll('.model-verdict')) section.hidden=section.dataset.model!==model.value;
    }
    document.getElementById('visible-count').textContent=`${visible} of ${scenes.length} scenes shown`;
  }
  for(const control of [model,status,shape,search]) control.addEventListener('input',update);
  update();
})();
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Blender referee benchmark")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    scenes = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    report = generate_report(results, scenes, args.image_root, args.title)
    if len(report.encode()) >= 10_000_000:
        raise ValueError("Self-contained report exceeds the 10 MB repository artifact limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(f"Saved {args.output} ({len(report.encode()):,} bytes)")


if __name__ == "__main__":
    main()
