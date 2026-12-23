"""Preflight: find out in a minute, not at 2 a.m., whether this machine can train."""
from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path


def check(data: Path = Path("work/v1"), base: str | None = None, min_disk_gb: float = 30, min_vram_gb: float = 9) -> dict:
    results = []

    def add(name, ok, detail, fix=""):
        results.append({"check": name, "ok": bool(ok), "detail": str(detail), **({"fix": fix} if fix and not ok else {})})

    add("python", (3, 10) <= sys.version_info[:2] < (3, 13), sys.version.split()[0], "use Python 3.12")
    free = shutil.disk_usage(Path.cwd()).free/2**30
    add("disk", free >= min_disk_gb, f"{free:.0f} GB free", f"free at least {min_disk_gb:.0f} GB")
    try:
        from .scenes import generate, grade
        from .svg import render
        import random
        scene = generate(random.Random(0))
        add("renderer", all(grade(render(scene["svg"], 200), scene["checks"])), "test scene rendered and graded")
    except Exception as e:
        add("renderer", False, e, "pip install -e .")

    summary = data/"summary.json"
    if summary.exists():
        from .dataset import summarize
        recorded = json.loads(summary.read_text(encoding="utf-8"))
        same = summarize(data)["sha256"] == recorded["sha256"]
        add("dataset", same and not recorded.get("sample"), f"{recorded['rows']} in {data}", "run: bezierlm dataset build")
        expected = Path("configs/dataset-v1.json")
        if expected.exists():
            match = json.loads(expected.read_text(encoding="utf-8"))["sha256"] == recorded["sha256"]
            results.append({"check": "dataset identical to the published build", "ok": True, "detail": "yes" if match else
                            "no; expected after changing sources, and possible from rounding differences between systems"})
    else:
        add("dataset", False, f"{data} not found", "run: bezierlm dataset build")

    try:
        import torch
        add("torch", True, torch.__version__)
        if not torch.cuda.is_available():
            add("gpu", False, "PyTorch cannot see a CUDA GPU", "install the CUDA build of torch (see RUNBOOK.md) and check nvidia-smi")
        for i in range(torch.cuda.device_count()):
            free_vram, total = (v/2**30 for v in torch.cuda.mem_get_info(i))
            add(f"gpu {i}", free_vram >= min_vram_gb,
                f"{torch.cuda.get_device_name(i)}: {free_vram:.1f} of {total:.1f} GB free, bf16 {torch.cuda.is_bf16_supported()}",
                "close programs using the GPU (video editor, browser, games), or pick another card with --gpu")
    except ImportError as e:
        add("torch", False, e, "pip install -e .[train]")
    for package in ("transformers", "peft", "accelerate"):
        try:
            add(package, True, __import__(package).__version__)
        except ImportError as e:
            add(package, False, e, "pip install -e .[train]")

    if base is None:
        from .model import BASE as base
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    try:
        with urllib.request.urlopen(f"{endpoint}/{base}/resolve/main/config.json", timeout=15) as response:
            add("model download", response.status == 200, base)
    except OSError as e:
        add("model download", False, f"{base}: {e}", "check the internet connection; already downloaded models still work offline")
    return {"ready": all(r["ok"] for r in results), "checks": results}
