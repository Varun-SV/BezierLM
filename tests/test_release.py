import json
import math

import pytest

from bezierlm.model import evaluate
from bezierlm.release import export_adapter, verify_export


def test_inference_error_does_not_count_as_bad_svg(tmp_path):
    from bezierlm.data import write_jsonl
    data = tmp_path / "test.jsonl"
    write_jsonl(data, [{"prompt": "draw", "group_id": "g", "svg": "<svg/>"}])

    class BrokenModel:
        def generate(self, *_):
            raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        evaluate(BrokenModel(), data, tmp_path / "evaluation")


def test_real_offline_train_compare_export_reload(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from bezierlm.smoke import smoke
    out = tmp_path / "smoke"
    receipt = smoke(out)
    assert math.isfinite(receipt["train_loss"])
    assert math.isfinite(receipt["validation_loss"])
    assert receipt["baseline_samples"] == receipt["adapter_samples"] == 2
    assert receipt["fixture_only"] and receipt["adapter_reloaded"] and receipt["generation_executed"]
    assert "do not upload" in (out / "bundle" / "README.md").read_text(encoding="utf-8")
    assert "results.jsonl" not in {p.name for p in (out / "bundle").iterdir()}
    run, report = out / "run", out / "eval" / "comparison.json"
    with pytest.raises(ValueError, match="immutable"):
        export_adapter(run, report, out / "release", "Dataset description.")
    forged = json.loads(report.read_text())
    forged["adapter_sha256"] = "not-the-tracked-adapter"
    wrong = tmp_path / "wrong-comparison.json"
    wrong.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="adapter_sha256"):
        export_adapter(run, wrong, out / "bad-release", "Dataset description.", fixture=True)
    with (out / "bundle" / "README.md").open("a", encoding="utf-8") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_export(out / "bundle")
