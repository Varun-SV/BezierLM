"""Train, test, compare, record. A model becomes champion only by beating the current one.

Git holds the evidence (``registry/``): config, dataset hash, scores and the decision for every
run, including the failed ones. Weights stay in ``outputs/`` until ``bezierlm publish``.
"""
from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

import numpy as np

from . import benchmark as benchmarks
from .data import read_jsonl
from .evaluate import SUITES

GATE = {"max_valid_drop": 0.01, "max_suite_drop": 0.05, "confidence": 0.95, "resamples": 4000}
COMPARABLE = ("benchmark", "fingerprint", "scorer", "max_tokens")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def compare(candidate: dict, champion: dict, gate: dict = GATE) -> dict:
    """Paired comparison of two evaluations; each is {"summary", "scores": {suite: [per-prompt]}}.

    Prompts are resampled within suites, so the interval reflects how much the result depends on
    which prompts happen to be in the benchmark. A lucky handful of drawings is not enough.
    """
    a, b = candidate["summary"], champion["summary"]
    for key in COMPARABLE:
        if a.get(key) != b.get(key):
            raise ValueError(f"not comparable: {key} differs ({a.get(key)} vs {b.get(key)}); evaluate both again")
    rng = np.random.default_rng(0)
    deltas = {s: np.array(candidate["scores"][s]) - np.array(champion["scores"][s]) for s in SUITES}
    means = np.mean([d[rng.integers(0, len(d), (gate["resamples"], len(d)))].mean(axis=1) for d in deltas.values()], axis=0)
    tail = (1 - gate["confidence"])/2*100
    low, high = np.percentile(means, [tail, 100-tail])
    difference = float(np.mean([d.mean() for d in deltas.values()]))
    reasons = []
    if low <= 0:
        reasons.append(f"improvement is not clear: {difference:+.3f}, {gate['confidence']:.0%} interval [{low:+.3f}, {high:+.3f}]")
    if a["valid_rate"] < b["valid_rate"] - gate["max_valid_drop"]:
        reasons.append(f"valid SVG rate fell from {b['valid_rate']:.1%} to {a['valid_rate']:.1%}")
    for suite, d in deltas.items():
        if d.mean() < -gate["max_suite_drop"]:
            reasons.append(f"{suite} suite fell by {-d.mean():.3f}")
    return {"passed": not reasons, "difference": round(difference, 4), "interval": [round(float(low), 4), round(float(high), 4)],
            "suite_differences": {s: round(float(d.mean()), 4) for s, d in deltas.items()}, "reasons": reasons,
            "against": b.get("label")}


def load_evaluation(folder: Path) -> dict:
    scores = {s: [] for s in SUITES}
    for row in read_jsonl(folder/"results.jsonl"):
        scores[row["suite"]].append(round(row["score"], 4))
    return {"summary": _read(folder/"summary.json"), "scores": scores}


class Registry:
    def __init__(self, folder: Path = Path("registry")):
        self.folder = folder

    def runs(self) -> list[dict]:
        return sorted((_read(p) for p in (self.folder/"runs").glob("*.json")), key=lambda r: r["recorded"])

    def get(self, name: str) -> dict:
        return _read(self.folder/"runs"/f"{name}.json")

    def champion(self) -> dict | None:
        pointer = self.folder/"champion.json"
        return self.get(_read(pointer)["run"]) if pointer.exists() else None

    def record(self, entry: dict, promote: bool) -> None:
        path = self.folder/"runs"/f"{entry['name']}.json"
        if path.exists():
            raise ValueError(f"{entry['name']} is already recorded; runs are never overwritten")
        _write(path, entry)
        if promote:
            _write(self.folder/"champion.json", {"run": entry["name"], "since": entry["recorded"]})
        self.write_leaderboard()

    def write_leaderboard(self) -> None:
        pointer = self.folder/"champion.json"
        champion = _read(pointer)["run"] if pointer.exists() else None
        lines = ["# Leaderboard", "", "Written by `bezierlm cycle`; do not edit. Higher is better everywhere.", "",
                 "| Run | Overall | Unseen | Seen | Scenes | Freeform | Valid | Decision |", "|---|---|---|---|---|---|---|---|"]
        for run in sorted(self.runs(), key=lambda r: -r["evaluation"]["summary"]["overall"]):
            s = run["evaluation"]["summary"]
            verdict = "**champion**" if run["name"] == champion else run["decision"]
            lines.append(f"| {run['name']} | {s['overall']:.3f} | " + " | ".join(f"{s['suites'][x]:.3f}" for x in SUITES)
                         + f" | {s['valid_rate']:.1%} | {verdict} |")
        (self.folder/"LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _free_memory():
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_run(base: str, revision: str, adapter: Path | None, out: Path, benchmark: dict, scorer_factory, label: str,
                 data: Path | None, batch_size: int, log) -> dict:
    """Evaluate once; a finished evaluation of the same benchmark is reused."""
    from .evaluate import evaluate
    from .model import Student
    if (out/"summary.json").exists() and _read(out/"summary.json").get("fingerprint") == benchmark["fingerprint"]:
        log(f"{label}: already evaluated")
        return load_evaluation(out)
    log(f"{label}: evaluating")
    student = Student(base, revision, adapter)
    try:
        evaluate(student, benchmark, out, scorer_factory(), data, batch_size=batch_size, label=label, log=log)
    finally:
        del student
        _free_memory()
    return load_evaluation(out)


def cycle(config_path: Path, name: str | None = None, data: Path = Path("work/v1"), outputs: Path = Path("outputs"),
          registry: Registry | None = None, benchmark_path: Path = Path("benchmarks/v1.json"), max_hours: float | None = None,
          batch_size: int = 16, scorer_factory=None, log=print) -> dict:
    """One full turn. Safe to repeat: finished stages are skipped and a paused training resumes."""
    from .evaluate import SiglipScorer
    from .model import DEFAULTS, train
    registry = registry or Registry()
    scorer_factory = scorer_factory or SiglipScorer
    config = _read(config_path)
    name = name or config_path.stem
    run, benchmark = outputs/name, benchmarks.load(benchmark_path)
    if (registry.folder/"runs"/f"{name}.json").exists():
        raise ValueError(f"run {name!r} is already recorded; pick a new --name")

    log(f"[1/4] training {name}")
    trained = train(data, run, config, max_hours)
    _free_memory()
    if trained["status"] == "paused":
        log(f"paused by {trained['paused_by']} at step {trained['step']}/{trained['steps']}; run the same command to continue")
        return {"status": "paused", "step": trained["step"], "steps": trained["steps"]}

    base, revision = trained["config"]["base"], trained["resolved_revision"]
    log("[2/4] measuring the untrained base model")
    slug = f"{base.replace('/', '--')}-{revision[:12]}-{benchmark['fingerprint']}"
    baseline = evaluate_run(base, revision, None, outputs/"baselines"/slug, benchmark, scorer_factory, f"base:{base}", None, batch_size, log)
    log("[3/4] measuring the trained model")
    evaluation = evaluate_run(base, revision, run/"adapter", run/"eval", benchmark, scorer_factory, name, data, batch_size, log)

    log("[4/4] deciding")
    champion = registry.champion()
    gates = {"base": compare(evaluation, baseline)}
    if champion:
        gates["champion"] = compare(evaluation, champion["evaluation"])
    promote = all(g["passed"] for g in gates.values())
    summary = _read(data/"summary.json") if (data/"summary.json").exists() else {}
    entry = {"name": name, "recorded": _now(), "decision": "promoted" if promote else "rejected", "gates": gates,
             "config": {**DEFAULTS, **config}, "training": {k: v for k, v in trained.items() if k not in {"config", "history"}},
             "dataset": {k: summary.get(k) for k in ("rows", "sha256", "lock_sha256")},
             "baseline": baseline["summary"], "evaluation": evaluation}
    registry.record(entry, promote)
    result = {"status": entry["decision"], "summary": evaluation["summary"], "gates": gates, "review": str(run/"eval")}
    log(json.dumps({"decision": entry["decision"], "overall": evaluation["summary"]["overall"],
                    "why_not": [r for g in gates.values() for r in g["reasons"]]}, indent=1))
    return result


def model_card(entry: dict, attribution_text: str) -> str:
    s, b, base = entry["evaluation"]["summary"], entry["baseline"], entry["config"]["base"]
    rows = "\n".join(f"| {label} | {b['suites'][key]:.3f} | {s['suites'][key]:.3f} |" for key, label in (
        ("unseen", "Subjects never seen in training"), ("seen", "Common subjects, new wording"),
        ("scenes", "Counts, colours and layout"), ("freeform", "Open requests")))
    return f"""---
license: apache-2.0
base_model: {base}
library_name: peft
pipeline_tag: text-generation
tags: [svg, text-to-svg, vector-graphics]
---

# BézierLM: {entry['name']}

Writes small, editable SVG drawings from a text description. Fine-tuned from `{base}` with LoRA.

System prompt: `Reply with one complete SVG, viewBox 0 0 200 200, and nothing else.`

## Results on the frozen benchmark `{s['benchmark']}` ({s['fingerprint']})

| Suite | Base model | This model |
|---|---|---|
{rows}
| Valid SVG | {b['valid_rate']:.1%} | {s['valid_rate']:.1%} |

Scenes are graded from pixels. The other suites report how highly SigLIP2 (`{s['scorer']}`) ranks the right caption
among all captions of the suite (mean reciprocal rank). Exact copies of training drawings: {s.get('copied_from_training', 0):.1%} of answers.

## Limits

Trained on icons, emoji, doodles and simple geometric scenes with captions made from file names. Expect icon-style
drawings; detailed illustrations, text and accurate logos are out of scope. Check generated SVG before serving it on a web page.

{attribution_text.replace('# Training data attribution', '## Training data attribution', 1)}"""


def publish(repo: str, outputs: Path = Path("outputs"), data: Path = Path("work/v1"), registry: Registry | None = None,
            public: bool = False, reviewed: bool = False, min_valid: float = 0.95, merged: bool = False, dry_run: bool = False,
            log=print) -> dict:
    """Upload the champion to the Hugging Face Hub: private unless ``public``, and never a loser."""
    entry = (registry or Registry()).champion()
    if not entry:
        raise ValueError("there is no champion yet; run `bezierlm cycle` first")
    run = outputs/entry["name"]
    if not (run/"adapter"/"adapter_model.safetensors").exists():
        raise ValueError(f"the champion's weights are not on this machine: {run/'adapter'}")
    valid = entry["evaluation"]["summary"]["valid_rate"]
    if public and valid < min_valid:
        raise ValueError(f"only {valid:.1%} of answers are valid SVG; a public release needs {min_valid:.0%}")
    if public and not reviewed:
        raise ValueError(f"look at the contact sheets in {run/'eval'} first, then pass --reviewed")
    folder = run/"release"
    shutil.rmtree(folder, ignore_errors=True)
    if merged:
        from .model import merge
        merge(run, folder)
    else:
        shutil.copytree(run/"adapter", folder)
    (folder/"README.md").write_text(model_card(entry, (data/"ATTRIBUTION.md").read_text(encoding="utf-8")), encoding="utf-8")
    _write(folder/"evaluation.json", {k: entry[k] for k in ("name", "gates", "dataset", "baseline")} | {"summary": entry["evaluation"]["summary"]})
    result = {"run": entry["name"], "repo": repo, "public": public, "folder": str(folder), "uploaded": False}
    if dry_run:
        log("dry run: nothing uploaded")
        return result
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    commit = api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"Release {entry['name']}")
    if public:  # flip visibility only after a complete upload
        api.update_repo_settings(repo_id=repo, private=False)
    return {**result, "uploaded": True, "url": str(commit)}


