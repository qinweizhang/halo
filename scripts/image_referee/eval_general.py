"""Quick general-capability regression check (math, logic, factual QA, instruction following)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from scripts.image_referee.referee import DEFAULT_MODEL

CHECKS = [
    ("math_1", "What is 17 * 24? Reply with just the number.", "408"),
    ("math_2", "A store sells 3 apples for $2. How much do 15 apples cost? Reply with just the number.", "10"),
    ("math_3", "What is 144 divided by 12? Reply with just the number.", "12"),
    ("math_4", "Solve for x: 3x + 7 = 28. Reply with just the number.", "7"),
    ("fact_1", "What is the capital of France? Reply with just the city name.", "paris"),
    ("fact_2", "What is the chemical symbol for gold? Reply with just the symbol.", "au"),
    ("fact_3", "How many continents are on Earth? Reply with just the number.", "7"),
    ("logic_1", "If all bloons are zargs and all zargs are frims, are all bloons frims? Reply Yes or No.", "yes"),
    ("logic_2", "Which is heavier: 1 kilogram of steel or 1 kilogram of feathers? Reply 'equal', 'steel', or 'feathers'.", "equal"),
    ("instr_1", "Reply with exactly the word BANANA in uppercase and nothing else.", "banana"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check general-capability retention on base vs LoRA.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--output_json", type=Path, default=Path("/tmp/general_check.json"))
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    passed = 0
    details = []
    for cid, q, expected in CHECKS:
        msgs = [{"role": "user", "content": q}]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        ans = processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ok = expected in ans.lower()
        passed += int(ok)
        details.append({"id": cid, "expected": expected, "answer": ans, "passed": ok})

    res = {"model": args.model, "adapter_path": args.adapter_path, "passed": passed, "total": len(CHECKS), "score": passed / len(CHECKS), "details": details}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"General check ({args.adapter_path or 'BASE'}): {passed}/{len(CHECKS)} ({res['score']:.1%})")


if __name__ == "__main__":
    main()
