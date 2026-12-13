"""Multimodal image-edit referee: prompts, structured JSON parsing, and HF VLM inference."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image

DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"

PAIRWISE_SYSTEM_PROMPT = (
    "You are an expert image-editing referee. You are given three images in order: "
    "(1) the original source image, (2) Candidate A (left edit), and (3) Candidate B (right edit), "
    "along with the user's editing instruction. "
    "First score each candidate on instruction following (1-5) and visual quality (1-5), "
    "sum them into overall scores (1-10), then pick the winner. "
    "Respond ONLY with a single JSON object with keys in this order: "
    '"left_if" (1-5), "left_qa" (1-5), "right_if" (1-5), "right_qa" (1-5), '
    '"left_score" (1-10), "right_score" (1-10), "winner" ("left" or "right"), '
    'and "evidence" (one concise sentence citing the visible difference).'
)


def build_pairwise_user_text(instruction: str) -> str:
    return (
        f"Editing instruction: {instruction}\n\n"
        "Image 1 is the original image. Image 2 is Candidate A (left). Image 3 is Candidate B (right).\n"
        "Which candidate is the better edit? Reply with JSON only."
    )


def build_pairwise_messages(instruction: str, assistant_json: str | None = None) -> list[dict[str, Any]]:
    """Build chat messages compatible with Halo's SFT-VLM (`images_field: images`) and HF processors."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
        {"role": "user", "content": build_pairwise_user_text(instruction)},
    ]
    if assistant_json is not None:
        msgs.append({"role": "assistant", "content": assistant_json})
    return msgs


@dataclass
class PairwiseJudgment:
    winner: str | None  # "left" | "right" | None
    left_score: float | None
    right_score: float | None
    evidence: str
    raw_text: str
    parsed: bool


_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_pairwise_judgment(raw_text: str) -> PairwiseJudgment:
    """Extract structured JSON verdict from model output."""
    text = raw_text.strip()
    candidates = [text]
    candidates.extend(m.group(0) for m in _JSON_BLOCK_RE.finditer(text))
    for blob in candidates:
        try:
            data = json.loads(blob)
            if not isinstance(data, dict):
                continue
            winner_raw = str(data.get("winner", "")).strip().lower()
            winner = winner_raw if winner_raw in ("left", "right") else None
            if winner is None:
                if winner_raw in ("a", "candidate a", "image 2"):
                    winner = "left"
                elif winner_raw in ("b", "candidate b", "image 3"):
                    winner = "right"
            left_s = float(data["left_score"]) if data.get("left_score") is not None else None
            right_s = float(data["right_score"]) if data.get("right_score") is not None else None
            evidence = str(data.get("evidence", "")).strip()
            return PairwiseJudgment(
                winner=winner,
                left_score=left_s,
                right_score=right_s,
                evidence=evidence,
                raw_text=raw_text,
                parsed=winner is not None,
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    return PairwiseJudgment(
        winner=None,
        left_score=None,
        right_score=None,
        evidence="",
        raw_text=raw_text,
        parsed=False,
    )


def resize_max_side(img: Image.Image, max_side: int = 512) -> Image.Image:
    """Aspect-preserving resize + letterbox pad to fixed (max_side, max_side) for Pixtral batching."""
    img = img.convert("RGB")
    scale = min(max_side / max(1, img.width), max_side / max(1, img.height))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (max_side, max_side), (0, 0, 0))
    canvas.paste(resized, ((max_side - new_w) // 2, (max_side - new_h) // 2))
    return canvas


class LocalVLMReferee:
    """Runs HuggingFace AutoModelForImageTextToText (+ optional LoRA adapter) for pairwise judging."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL,
        adapter_path: str | None = None,
        max_new_tokens: int = 160,
        max_image_side: int = 512,
    ) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        self.max_new_tokens = max_new_tokens
        self.max_image_side = max_image_side
        try:
            self.processor = AutoProcessor.from_pretrained(model_name_or_path, fix_mistral_regex=True)
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_name_or_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        if adapter_path:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def judge_pairwise(
        self,
        instruction: str,
        source_img: Image.Image,
        left_img: Image.Image,
        right_img: Image.Image,
    ) -> PairwiseJudgment:
        import torch  # noqa: PLC0415

        imgs = [
            resize_max_side(source_img, self.max_image_side),
            resize_max_side(left_img, self.max_image_side),
            resize_max_side(right_img, self.max_image_side),
        ]
        messages = [
            {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": build_pairwise_user_text(instruction)},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=imgs, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        raw = self.processor.decode(gen_ids, skip_special_tokens=True)
        return parse_pairwise_judgment(raw)
