"""Score a model on the frozen benchmark.

Two kinds of evidence, each used only where it can be trusted:

* scenes are graded exactly, from pixels (counts, colours, positions);
* for everything else SigLIP2 must pick the right caption out of the whole suite. Published
  comparisons find CLIP-style models decent at "what is this" but near chance on layout, so they
  are never asked about layout. Rank-based scoring also avoids reading meaning into raw cosines.

An answer that is not a usable SVG scores 0.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .canon import canonicalize
from .data import read_jsonl, write_jsonl
from .dataset import contact_sheet
from .scenes import grade
from .svg import SVGError, extract, render, validate

SCORER = "google/siglip2-base-patch16-224"
SCORER_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
SUITES = ("unseen", "seen", "scenes", "freeform")


def usable(raw: str) -> str:
    """Return safe SVG from a model answer. Styling through CSS or transforms is fine too."""
    svg = extract(raw)
    try:
        return validate(svg)
    except SVGError:
        return validate(canonicalize(svg))


class SiglipScorer:
    def __init__(self, name: str = SCORER, revision: str = SCORER_REVISION):
        from transformers import AutoModel, AutoProcessor

        from .model import pick_device
        self.device, _ = pick_device()
        self.model = AutoModel.from_pretrained(name, revision=revision).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(name, revision=revision, use_fast=False)  # the same with or without torchvision
        self.identity = f"{name}@{getattr(self.model.config, '_commit_hash', None) or revision}"

    def similarity(self, images, texts) -> np.ndarray:
        """Cosine similarity, images by texts."""
        import torch
        normal = lambda x: torch.nn.functional.normalize(x, dim=-1)
        with torch.inference_mode():
            words = self.processor(text=[f"this is a picture of {t}" for t in texts], padding="max_length", max_length=64,
                                   truncation=True, return_tensors="pt").to(self.device)
            text = normal(self.model.get_text_features(**words))
            parts = []
            for i in range(0, len(images), 32):
                pixels = self.processor(images=images[i:i+32], return_tensors="pt").to(self.device)
                parts.append(normal(self.model.get_image_features(**pixels)))
            return (torch.cat(parts) @ text.T).float().cpu().numpy()


def reciprocal_ranks(matrix: np.ndarray, targets: list[int]) -> np.ndarray:
    """1 when the right caption fits best, 1/2 when second best, and so on. Ties count against us."""
    correct = matrix[np.arange(len(targets)), targets]
    return 1/(matrix >= correct[:, None]).sum(axis=1)


def score_outputs(benchmark: dict, outputs: dict[str, list[str]], scorer, training_svgs: set[str] | None = None):
    """Grade raw answers per suite. Returns (summary, one record per prompt)."""
    records = []
    for suite in SUITES:
        items = benchmark["suites"][suite]
        rows, images, targets = [], [], []
        for i, (item, raw) in enumerate(zip(items, outputs[suite], strict=True)):
            row = {"suite": suite, "index": i, "prompt": item["prompt"], "valid": False, "score": 0.0, "raw": raw}
            try:
                row["svg"] = usable(raw)
                image = render(row["svg"], 224)
                row["valid"] = True
            except (SVGError, ValueError) as e:
                row["error"] = str(e)[:200]
            else:
                if training_svgs is not None:
                    row["copied"] = row["svg"] in training_svgs
                if suite == "scenes":
                    row["checks"] = grade(image, item["checks"])
                    row["score"] = sum(row["checks"])/len(row["checks"])
                else:
                    images.append(image)
                    targets.append(i)
            rows.append(row)
        if images:
            ranks = reciprocal_ranks(scorer.similarity(images, [item["text"] for item in items]), targets)
            for i, value in zip(targets, ranks):
                rows[i]["score"] = float(value)
        records += rows
    return summarize(records), records


def summarize(records: list[dict]) -> dict:
    by_suite = {s: [r for r in records if r["suite"] == s] for s in SUITES}
    summary = {"suites": {s: round(float(np.mean([r["score"] for r in rows])), 4) for s, rows in by_suite.items() if rows},
               "valid_rate": round(float(np.mean([r["valid"] for r in records])), 4)}
    # Suites weigh the same whatever their size.
    summary["overall"] = round(float(np.mean(list(summary["suites"].values()))), 4)
    scenes = [r for r in by_suite["scenes"] if "checks" in r]
    summary["scenes_fully_correct"] = round(sum(all(r["checks"]) for r in scenes)/max(1, len(by_suite["scenes"])), 4)
    if any("copied" in r for r in records):
        summary["copied_from_training"] = round(float(np.mean([r.get("copied", False) for r in records])), 4)
    return summary


def evaluate(student, benchmark: dict, out: Path, scorer, data: Path | None = None, max_tokens: int = 1500,
             batch_size: int = 16, label: str = "", log=print) -> dict:
    """Generate every answer, score them, and write results plus contact sheets for human review."""
    out.mkdir(parents=True, exist_ok=True)
    prompts = [(s, item["prompt"]) for s in SUITES for item in benchmark["suites"][s]]
    started = time.monotonic()
    raw = student.generate_many([p for _, p in prompts], max_tokens, batch_size, log=log)
    seconds = time.monotonic() - started
    outputs = {s: [r for (suite, _), r in zip(prompts, raw) if suite == s] for s in SUITES}
    training = {r["svg"] for r in read_jsonl(data/"train.jsonl")} if data else None
    summary, records = score_outputs(benchmark, outputs, scorer, training)
    summary.update(label=label, benchmark=benchmark["name"], fingerprint=benchmark["fingerprint"], scorer=scorer.identity,
                   max_tokens=max_tokens, seconds_per_prompt=round(seconds/len(prompts), 2),
                   model=getattr(student, "resolved_revision", None))
    write_jsonl(out/"results.jsonl", records)
    (out/"summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for suite in SUITES:
        rows = [{"prompt": item["text"], "svg": r.get("svg")} for item, r in
                zip(benchmark["suites"][suite], [r for r in records if r["suite"] == suite])]
        contact_sheet(rows, out/f"{suite}.png")
    return summary


class ReferenceStudent:
    """Answers with the benchmark's own drawings: the practical ceiling of each score."""

    def __init__(self, benchmark):
        self.answers = {i["prompt"]: i.get("reference", "") for s in SUITES for i in benchmark["suites"][s]}

    def generate_many(self, prompts, *_, **__):
        return [self.answers[p] for p in prompts]
