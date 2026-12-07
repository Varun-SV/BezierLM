"""Evaluate matched baselines and stage a minimal, local Hugging Face adapter release."""
import json
import re
import shutil
import tempfile
from pathlib import Path

from .model import Student, evaluate, sha256_file

MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
REVISION = re.compile(r"[a-f0-9]{40}")
ADAPTER_FILES = (
    "adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "added_tokens.json", "chat_template.jinja",
)
REQUIRED = {"adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _train_info(run):
    config = _read(run / "run_config.json")
    _read(run / "metrics.json")
    return config


def compare(run: Path, data: Path, out: Path, limit=50, max_tokens=2048):
    """Run base and adapter sequentially on exactly the same held-out cases."""
    import gc
    import torch

    meta = _train_info(run)
    test_hash = sha256_file(data)
    if test_hash != meta["dataset_sha256"]["test"]:
        raise ValueError("Evaluation data must be the held-out test split from this training run.")
    if max_tokens < 1 or limit < 1:
        raise ValueError("Positive generation and sample limits required.")
    out.mkdir(parents=True, exist_ok=False)
    adapter = run / "adapter"
    adapter_hash = sha256_file(adapter / "adapter_model.safetensors")
    reports = {}
    for profile, weights in (("base", None), ("adapter", adapter)):
        model = Student(meta["base"], meta["resolved_revision"], weights, mode=meta["mode"])
        reports[profile] = evaluate(model, data, out / profile, limit, max_tokens)
        del model
        gc.collect()
        if meta["mode"] == "cuda-nf4":
            torch.cuda.empty_cache()
    result = {
        "base_model": meta["base"], "base_revision": meta["resolved_revision"],
        "mode": meta["mode"], "test_sha256": test_hash, "adapter_sha256": adapter_hash,
        "limit": limit, "max_new_tokens": max_tokens, "scores": reports,
    }
    _write(out / "comparison.json", result)
    return result


def _card(meta, comparison, dataset_note, fixture):
    label = "BézierLM CPU smoke fixture (do not upload)" if fixture else "BézierLM text-to-SVG adapter"
    model = "Local randomly initialized smoke fixture" if fixture else f'[{meta["base"]}](https://huggingface.co/{meta["base"]})'
    metadata = "tags:\n- peft\n- lora\n- text-to-svg\n"
    if not fixture:
        metadata += 'base_model: "' + meta["base"] + '"\nbase_model_relation: adapter\n'
    lines = []
    for stage, result in comparison["scores"].items():
        lines.append(f'| {stage} | {result["samples"]} | {result["valid_rate"]:.1%} | {result["mean_foreground_similarity_all"]:.3f} |')
    results = "\n".join(lines)
    return f"""---
{metadata}---
# {label}

**Base:** {model}  
**Base revision:** `{meta["resolved_revision"]}`  
**Training mode:** `{meta["mode"]}` on {meta["hardware"]}  
**Training seed:** {meta["training_config"]["seed"]}

This PEFT LoRA adapter is not a full checkpoint. Load it with its exact base revision
and the BézierLM CLI from [the source repository](https://github.com/Varun-SV/BezierLM).
Validate generated SVGs before rendering or embedding them. Do not assume semantic
accuracy, stylistic diversity, or safe output outside BézierLM’s conservative validator.

## Dataset and rights

{dataset_note}

Review and add any license metadata only after verifying the specific base, dataset,
teacher, attribution and redistribution obligations. The code license does not
by itself license trained weights or training data.

## Held-out evaluation

| Checkpoint | Samples | Valid SVGs | Mean foreground similarity (all) |
|---|---:|---:|---:|
{results}

Greedy decoding, up to {comparison["max_new_tokens"]} new tokens. Invalid outputs score zero.
Foreground similarity is a raster reference metric, not semantic prompt alignment.
This is not a production-readiness or quality guarantee.
"""


def export_adapter(run: Path, comparison_path: Path, out: Path, dataset_note, *, fixture=False):
    """Stage only allowlisted inference files and aggregate metrics. Never upload."""
    meta = _train_info(run)
    comparison = _read(comparison_path)
    if not dataset_note.strip():
        raise ValueError("Supply a non-empty public dataset, attribution and rights note.")
    base = meta["base"]
    revision = meta["resolved_revision"]
    if not fixture and not (MODEL_ID.fullmatch(base) and REVISION.fullmatch(revision)):
        raise ValueError("Release requires a Hub base model ID and immutable 40-character revision.")
    adapter = run / "adapter"
    for key, expected in {
        "base_model": base, "base_revision": revision, "mode": meta["mode"],
        "test_sha256": meta["dataset_sha256"]["test"],
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
    }.items():
        if comparison.get(key) != expected:
            raise ValueError(f"Comparison does not match this run: {key}.")
    if set(comparison["scores"]) != {"base", "adapter"}:
        raise ValueError("Comparison must include exactly base and adapter results.")
    scores = comparison["scores"]
    if scores["base"]["samples"] < 1 or scores["base"]["samples"] != scores["adapter"]["samples"]:
        raise ValueError("Comparison must cover the same nonempty set for base and adapter.")
    config = _read(adapter / "adapter_config.json")
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("Expected a causal-LM LoRA adapter.")
    config.update(base_model_name_or_path=base, revision=revision, inference_mode=True)
    if out.exists():
        raise FileExistsError(f"Export already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".bezierlm-release-") as scratch:
        staging = Path(scratch) / "bundle"
        staging.mkdir()
        for name in ADAPTER_FILES:
            source = adapter / name
            if source.is_symlink():
                raise ValueError(f"Unexpected symlink in adapter: {name}")
            if source.is_file():
                shutil.copyfile(source, staging / name)
        if not all((staging / name).is_file() for name in REQUIRED):
            raise ValueError("The trained adapter is missing required inference files.")
        _write(staging / "adapter_config.json", config)
        public_scores = {
            stage: {key: values[key] for key in (
                "samples", "valid", "valid_rate", "mean_foreground_similarity_all",
                "mean_pixel_similarity_all", "mean_seconds", "mean_bytes_valid",
            )} for stage, values in scores.items()
        }
        _write(staging / "evaluation.json", {
            "fixture_only": fixture, "base_revision": revision, "max_new_tokens": comparison["max_new_tokens"],
            "test_sha256": comparison["test_sha256"], "scores": public_scores,
        })
        (staging / "README.md").write_text(_card(meta, comparison, dataset_note, fixture), encoding="utf-8")
        hashes = {p.name: sha256_file(p) for p in staging.iterdir()}
        _write(staging / "checksums.json", dict(sorted(hashes.items())))
        staging.rename(out)
    return {"directory": str(out), "fixture_only": fixture, "file_count": len(hashes) + 1}


def verify_export(bundle: Path, prompt="Draw a blue circle.", max_tokens=32, *, mode="cpu"):
    checksums = _read(bundle / "checksums.json")
    allowed = set(ADAPTER_FILES) | {"README.md", "evaluation.json"}
    actual = {p.name for p in bundle.iterdir()}
    if (set(checksums) - allowed or actual != set(checksums) | {"checksums.json"}
            or REQUIRED - set(checksums) or {"README.md", "evaluation.json"} - set(checksums)):
        raise ValueError("Unexpected or missing files in release bundle.")
    for name, expected in checksums.items():
        path = bundle / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Release checksum mismatch: {name}")
    config = _read(bundle / "adapter_config.json")
    model = Student(config["base_model_name_or_path"], config["revision"], bundle, mode=mode)
    decoded = model.generate(prompt, max_tokens)
    from .svg import extract, render, validate
    try:
        render(validate(extract(decoded)))
        valid_example = True
    except ValueError:
        valid_example = False
    return {"files_verified": len(checksums), "adapter_reloaded": True,
            "generation_executed": True, "sample_valid_svg": valid_example}
