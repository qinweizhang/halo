"""Evaluate frozen Blender pairs in both candidate orders without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import time
from pathlib import Path

CANONICAL_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ORDERS = ("orig", "swapped")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def local_image(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Image is missing or escapes the data root: {relative}")
    return path


def validate_manifest(path: Path, root: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records or len({r["scene_id"] for r in records}) != len(records):
        raise ValueError("Benchmark scenes must be nonempty and have unique IDs")
    for record in records:
        if record["correct_candidate"] not in ("a", "b") or set(record["candidates"]) != {"a", "b"}:
            raise ValueError("Every scene needs candidates a and b and one correct candidate")
        source = local_image(root, record["source"])
        metadata = json.loads((source.parent / "metadata.json").read_text())
        if any(
            json.dumps(metadata.get(k), sort_keys=True) != json.dumps(v, sort_keys=True) for k, v in record.items()
        ):
            raise ValueError(f"Scene metadata differs from manifest: {record['scene_id']}")
        for key, relative in {"source": record["source"], **record["candidates"]}.items():
            if sha256(local_image(root, relative)) != metadata["variants"][key]["sha256"]:
                raise ValueError(f"Image hash differs from frozen metadata: {relative}")
    return records


def ordered_candidates(record: dict, order: str) -> tuple[str, str, str]:
    if order not in ORDERS:
        raise ValueError(f"Unknown presentation order: {order}")
    left, right = ("a", "b") if order == "orig" else ("b", "a")
    gold = "left" if record["correct_candidate"] == left else "right"
    return record["candidates"][left], record["candidates"][right], gold


def summarize(records: list[dict]) -> dict:
    grouped = {}
    for record in records:
        orders = grouped.setdefault(record["scene_id"], {})
        if record["order"] in orders:
            raise ValueError("Duplicate scene/order result")
        orders[record["order"]] = record
    pairs = [orders for orders in grouped.values() if set(orders) == set(ORDERS)]
    both_correct = sum(all(orders[o]["correct"] for o in ORDERS) for orders in pairs)
    consistent = sum(
        all(orders[o]["parsed"] for o in ORDERS) and orders["orig"]["pred_winner"] != orders["swapped"]["pred_winner"]
        for orders in pairs
    )
    parsed = sum(bool(r["parsed"]) for r in records)
    total = len(records)
    return {
        "judgments": total,
        "correct": sum(bool(r["correct"]) for r in records),
        "accuracy": sum(bool(r["correct"]) for r in records) / total if total else None,
        "parsed": parsed,
        "parse_rate": parsed / total if total else None,
        "pred_left_rate": sum(r["pred_winner"] == "left" for r in records) / parsed if parsed else None,
        "complete_scenes": len(pairs),
        "both_orders_correct": both_correct,
        "both_orders_accuracy": both_correct / len(pairs) if pairs else None,
        "order_consistency": consistent / len(pairs) if pairs else None,
    }


def adapter_identity(adapter: Path, model: Path, revision: str) -> dict:
    config = json.loads((adapter / "adapter_config.json").read_text())
    declared = str(config.get("base_model_name_or_path", "")).rstrip("/")
    provenance = {
        "path": str(adapter),
        "declared_base_model": declared,
        "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
    }
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise ValueError("Expected an adapter_model.safetensors file")
    provenance["adapter_weights_sha256"] = sha256(weights)
    if declared == CANONICAL_MODEL:
        provenance["identity_check"] = "canonical Hub ID"
        return provenance
    sidecar = adapter / "base_provenance.json"
    if sidecar.is_file():
        base = json.loads(sidecar.read_text())
        if base.get("model") != CANONICAL_MODEL or base.get("model_revision") != revision:
            raise ValueError("Adapter base provenance differs from the evaluated model revision")
        provenance.update({"identity_check": "pinned training provenance", "base_provenance": base})
        return provenance
    original_config = Path(declared) / "config.json"
    current_config = model / "config.json"
    if original_config.is_file() and sha256(original_config) == sha256(current_config):
        provenance["identity_check"] = "matching declared local base config"
        return provenance
    raise ValueError("Adapter base identity is unverified; provide its pinned base_provenance.json")


def load_processor(model: Path):
    # Cloud-only dependencies stay unloaded for the stdlib validation tests.
    from transformers import AutoProcessor  # noqa: PLC0415

    processor = AutoProcessor.from_pretrained(str(model), fix_mistral_regex=True, local_files_only=True)
    tokenizer = processor.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(tokenizer, "_tokenizer", None)
    flags = [
        getattr(tokenizer, "fix_mistral_regex", None),
        getattr(backend, "fix_mistral_regex", None),
        getattr(tokenizer, "init_kwargs", {}).get("fix_mistral_regex"),
    ]
    if False in flags and True not in flags:
        raise ValueError("Tokenizer reports that the requested Mistral regex fix is disabled")
    info = {
        "fix_mistral_regex_requested": True,
        "fix_mistral_regex_observed": True if True in flags else None,
        "tokenizer_class": type(tokenizer).__name__,
        "processor_class": type(processor).__name__,
        "backend_sha256": hashlib.sha256(backend.to_str().encode()).hexdigest() if backend else None,
    }
    return processor, info


def build_referee(model: Path, processor, max_new_tokens: int):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from scripts.image_referee.referee import LocalVLMReferee  # noqa: PLC0415

    class BenchmarkReferee(LocalVLMReferee):
        def __init__(self):
            self.max_new_tokens = max_new_tokens
            self.max_image_side = 512
            self.processor = processor
            self.model = AutoModelForImageTextToText.from_pretrained(
                str(model),
                dtype=torch.bfloat16,
                device_map="auto",
                local_files_only=True,
            )
            finalize_loaded_model(self.model, weights_dir=str(model))
            self.model.eval()

    return BenchmarkReferee()


def evaluate_condition(
    referee, manifest: list[dict], image_root: Path, condition: dict, result: dict, output: Path
) -> None:
    from PIL import Image  # noqa: PLC0415

    for scene in manifest:
        with Image.open(local_image(image_root, scene["source"])) as source:
            original = source.convert("RGB")
        candidates = {}
        for key in ("a", "b"):
            with Image.open(local_image(image_root, scene["candidates"][key])) as image:
                candidates[key] = image.convert("RGB")
        for order in ORDERS:
            _, _, gold = ordered_candidates(scene, order)
            left, right = ("a", "b") if order == "orig" else ("b", "a")
            started = time.monotonic()
            judgment = referee.judge_pairwise(scene["instruction"], original, candidates[left], candidates[right])
            record = {
                "scene_id": scene["scene_id"],
                "order": order,
                "gold_winner": gold,
                "pred_winner": judgment.winner,
                "parsed": judgment.parsed,
                "correct": judgment.parsed and judgment.winner == gold,
                "evidence": judgment.evidence,
                "raw_text": judgment.raw_text,
                "elapsed_seconds": round(time.monotonic() - started, 4),
            }
            condition["records"].append(record)
            condition["summary"] = summarize(condition["records"])
            write_json(output, result)
            print(
                f"{condition['label']} {len(condition['records'])}/{len(manifest) * 2} "
                f"scene={scene['scene_id']} order={order} correct={record['correct']} "
                f"parsed={record['parsed']}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--adapter-label", default="Saved adapter")
    parser.add_argument(
        "--adapter-only",
        action="store_true",
        help="Evaluate only the adapter; use when a pinned base result already exists",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.adapter_only and not args.adapter_path:
        parser.error("--adapter-only requires --adapter-path")
    if args.output_json.exists():
        parser.error("Use a fresh output JSON path")
    manifest = validate_manifest(args.manifest, args.image_root)
    if json.loads((args.model / "config.json").read_text()).get("model_type") != "mistral3":
        raise ValueError("Expected the Ministral 3 multimodal base model")
    adapter = adapter_identity(args.adapter_path, args.model, args.model_revision) if args.adapter_path else None
    result = {
        "stage": args.stage,
        "model": CANONICAL_MODEL,
        "model_revision": args.model_revision,
        "manifest_sha256": sha256(args.manifest),
        "scene_count": len(manifest),
        "status": "initializing",
        "models": [],
        "comparison_notes": [
            "Evaluation only; no model weights were trained or updated.",
            "Both orders of a scene are correlated observations, not independent samples.",
            "Tokenizer fix_mistral_regex=True is requested identically for both model conditions.",
        ],
    }
    write_json(args.output_json, result)

    def interrupt(signum, _frame):
        raise InterruptedError(f"Evaluation interrupted by signal {signum}")

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt)
    started = time.monotonic()
    try:
        processor, result["processor"] = load_processor(args.model)
        if args.preflight_only:
            result.update({"status": "preflight_complete", "adapter_preflight": adapter})
        else:
            referee = build_referee(args.model, processor, args.max_new_tokens)
            result["status"] = "running"
            if not args.adapter_only:
                base = {"label": "Base", "adapter_provenance": None, "records": []}
                result["models"].append(base)
                evaluate_condition(referee, manifest, args.image_root, base, result, args.output_json)
            if args.adapter_path:
                from peft import PeftModel  # noqa: PLC0415

                referee.model = PeftModel.from_pretrained(referee.model, str(args.adapter_path), is_trainable=False)
                referee.model.eval()
                adapted = {"label": args.adapter_label, "adapter_provenance": adapter, "records": []}
                result["models"].append(adapted)
                evaluate_condition(referee, manifest, args.image_root, adapted, result, args.output_json)
            result["status"] = "complete"
    except BaseException as exc:
        result.update(
            {
                "status": "interrupted" if isinstance(exc, InterruptedError) else "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        raise
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - started, 4)
        write_json(args.output_json, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "models": [{"label": m["label"], "summary": m["summary"]} for m in result["models"]],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
