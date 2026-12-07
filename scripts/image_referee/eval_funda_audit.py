"""Direct 2-image architectural fidelity audit for Funda virtual staging.

Shows [Original Room Photo, AI-Staged Room Photo] and asks Base vs. Finetuned
Ministral-3-8B to inspect architectural preservation (walls, windows, doors,
ceiling, floor, proportions), list specific defects/hallucinations, and emit a
structured JSON PASS/FAIL verdict with 1-5 fidelity and style scores.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from scripts.image_referee.referee import DEFAULT_MODEL, resize_max_side

STYLES = [
    ("japandi", "Japandi"),
    ("industrieel", "Industrial (Industrieel)"),
    ("hotelchic", "Hotel Chic"),
]

SYSTEM_PROMPT = (
    "You are a strict real-estate virtual staging quality auditor. "
    "Compare Image 1 (the real original room photo) against Image 2 (the AI virtually staged version). "
    "Check whether the AI changed or hallucinated any fixed architecture (walls, windows, window mullions, "
    "doors, radiators, ceiling beams, floor boundaries, or room proportions). "
    "Respond ONLY with valid JSON matching this schema:\n"
    '{"verdict": "PASS" or "FAIL", "architecture_preserved": true or false, '
    '"fidelity_score": 1-5, "style_score": 1-5, '
    '"defects": ["short concrete defect description", ...], '
    '"summary": "1-2 sentence explanation"}'
)


def parse_audit_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return {
                    "parsed": True,
                    "verdict": str(obj.get("verdict", "")).upper(),
                    "architecture_preserved": obj.get("architecture_preserved"),
                    "fidelity_score": obj.get("fidelity_score"),
                    "style_score": obj.get("style_score"),
                    "defects": obj.get("defects") if isinstance(obj.get("defects"), list) else [],
                    "summary": str(obj.get("summary", "")),
                    "raw_text": raw,
                }
        except Exception:
            pass
    return {
        "parsed": False,
        "verdict": "UNPARSED",
        "architecture_preserved": None,
        "fidelity_score": None,
        "style_score": None,
        "defects": [],
        "summary": raw[:240],
        "raw_text": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct 2-image Funda virtual staging audit.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    rooms = manifest["rooms"]

    try:
        processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    except TypeError:
        processor = AutoProcessor.from_pretrained(args.model)

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    records = []
    passed = failed = parsed = 0
    fid_scores = []
    sty_scores = []

    for room in rooms:
        rnum = room["room"]
        rdir = args.data_dir / f"room_{rnum:02d}"
        orig_img = resize_max_side(Image.open(rdir / "original_funda.jpg").convert("RGB"), 512)

        for style_key, style_label in STYLES:
            ai_img = resize_max_side(Image.open(rdir / f"{style_key}.jpg").convert("RGB"), 512)
            user_text = (
                f"Image 1 is the original real-estate photo. Image 2 is AI virtual staging in {style_label} style. "
                "Audit Image 2 for any altered/hallucinated architecture (windows, walls, doors, ceiling, stairs, "
                "radiators, room geometry/proportions) and return the JSON verdict."
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, images=[orig_img, ai_img], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=220, do_sample=False)
            raw = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            res = parse_audit_json(raw)

            parsed += int(res["parsed"])
            if res["verdict"] == "PASS":
                passed += 1
            elif res["verdict"] == "FAIL":
                failed += 1
            if isinstance(res["fidelity_score"], (int, float)):
                fid_scores.append(float(res["fidelity_score"]))
            if isinstance(res["style_score"], (int, float)):
                sty_scores.append(float(res["style_score"]))

            records.append({"room": rnum, "style": style_key, "style_label": style_label, **res})
        print(f"[Room {rnum:02d}/{len(rooms)}] pass={passed} fail={failed} parsed={parsed}/{len(records)}", flush=True)

    summary = {
        "benchmark": "funda_direct_2img_audit",
        "model": args.model,
        "adapter_path": args.adapter_path,
        "total": len(records),
        "parsed": parsed,
        "parse_rate": round(parsed / max(len(records), 1), 4),
        "pass_count": passed,
        "fail_count": failed,
        "avg_fidelity_score": round(sum(fid_scores) / max(len(fid_scores), 1), 2) if fid_scores else None,
        "avg_style_score": round(sum(sty_scores) / max(len(sty_scores), 1), 2) if sty_scores else None,
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
