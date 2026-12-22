import json

import numpy as np
import pytest

from bezierlm import benchmark, dataset
from bezierlm.cycle import Registry, compare, publish
from bezierlm.evaluate import SUITES, ReferenceStudent, evaluate, reciprocal_ranks, score_outputs

SIZES = {"unseen": 80, "seen": 60, "scenes": 120, "freeform": 40}


class FakeScorer:
    """Understands pictures perfectly: each image matches its own caption."""
    identity = "fake@1"

    def similarity(self, images, texts):
        matrix = np.zeros((len(images), len(texts)))
        matrix[np.arange(len(images)), np.arange(len(images))] = 1
        return matrix


def evaluation(level, seed=0, valid=0.98, label="run", noise=0.2, **extra):
    rng = np.random.default_rng(seed)
    scores = {s: np.clip(level + rng.normal(0, noise, n), 0, 1).tolist() for s, n in SIZES.items()}
    suites = {s: float(np.mean(v)) for s, v in scores.items()}
    return {"summary": {"suites": suites, "overall": float(np.mean(list(suites.values()))), "valid_rate": valid, "label": label,
                        "benchmark": "v1", "fingerprint": "f", "scorer": "s", "max_tokens": 1500, **extra}, "scores": scores}


def test_gate_accepts_clear_gains_only():
    old = evaluation(0.5)
    assert compare(evaluation(0.6, 1), old)["passed"]
    assert not compare(old, old)["passed"]
    # Noise alone must almost never win: 40 equally good challengers.
    assert sum(compare(evaluation(0.5, s), old)["passed"] for s in range(1, 41)) <= 3
    assert "valid SVG rate" in compare(evaluation(0.6, 1, valid=0.9), old)["reasons"][0]
    lopsided = evaluation(0.7, 1)
    lopsided["scores"]["scenes"] = [0.3]*120
    assert any("scenes" in r for r in compare(lopsided, old)["reasons"])
    with pytest.raises(ValueError, match="scorer"):
        compare(evaluation(0.6, scorer="other"), old)


def entry(name, level):
    e = evaluation(level, label=name)
    return {"name": name, "recorded": f"2026-01-0{len(name)}", "decision": "promoted", "gates": {}, "config": {"base": "org/base"},
            "dataset": {}, "baseline": evaluation(0.2)["summary"], "evaluation": e}


def test_registry_keeps_history(tmp_path):
    registry = Registry(tmp_path)
    assert registry.champion() is None
    registry.record(entry("a", 0.5), True)
    registry.record({**entry("bb", 0.4), "decision": "rejected"}, False)
    assert registry.champion()["name"] == "a"
    board = (tmp_path/"LEADERBOARD.md").read_text()
    assert "| a |" in board and "**champion**" in board and "rejected" in board
    with pytest.raises(ValueError, match="never overwritten"):
        registry.record(entry("a", 0.9), True)


def test_publish_guards(tmp_path):
    registry, outputs, data = Registry(tmp_path/"r"), tmp_path/"out", tmp_path/"data"
    data.mkdir()
    (data/"ATTRIBUTION.md").write_text("# Training data attribution\ncredits")
    with pytest.raises(ValueError, match="no champion"):
        publish("me/x", outputs, data, registry)
    registry.record(entry("a", 0.5), True)
    with pytest.raises(ValueError, match="not on this machine"):
        publish("me/x", outputs, data, registry)
    (outputs/"a"/"adapter").mkdir(parents=True)
    (outputs/"a"/"adapter"/"adapter_model.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="contact sheets"):
        publish("me/x", outputs, data, registry, public=True)
    with pytest.raises(ValueError, match="valid SVG"):
        publish("me/x", outputs, data, registry, public=True, reviewed=True, min_valid=0.99)
    result = publish("me/x", outputs, data, registry, dry_run=True)
    card = (outputs/"a"/"release"/"README.md").read_text(encoding="utf-8")
    assert not result["uploaded"] and "base_model: org/base" in card and "credits" in card


def test_reference_drawings_reach_the_ceiling(tmp_path):
    frozen = benchmark.load(dataset.BENCHMARK)
    summary = evaluate(ReferenceStudent(frozen), frozen, tmp_path, FakeScorer(), log=None)
    assert summary["suites"]["scenes"] == 1 and summary["suites"]["unseen"] == 1 and summary["suites"]["freeform"] == 0
    assert (tmp_path/"scenes.png").exists()


def test_bad_answers_score_zero():
    frozen = benchmark.load(dataset.BENCHMARK)
    outputs = {s: ["sorry, I cannot draw"]*len(frozen["suites"][s]) for s in SUITES}
    summary, records = score_outputs(frozen, outputs, FakeScorer())
    assert summary["overall"] == summary["valid_rate"] == 0 and len(records) == 300


def test_reciprocal_rank_punishes_ties():
    matrix = np.array([[0.9, 0.1, 0.2], [0.5, 0.5, 0.5], [0.8, 0.9, 0.1]])
    assert reciprocal_ranks(matrix, [0, 1, 2]).tolist() == [1, 1/3, 1/3]


def test_config_files_are_valid():
    from pathlib import Path

    from bezierlm.model import DEFAULTS
    for path in Path("configs").glob("*.json"):
        if not path.name.startswith(("sources", "dataset")):
            assert set(json.loads(path.read_text())) <= set(DEFAULTS) | {"note"}, path
