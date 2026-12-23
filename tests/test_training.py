"""The real training, pause/resume, evaluation and promotion code on a tiny model. CPU only."""
import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from bezierlm import scenes
from bezierlm.cycle import Registry, cycle
from bezierlm.data import write_jsonl
from bezierlm.model import Student, chunked_loss, merge, train
from test_cycle import FakeScorer


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    root = tmp_path_factory.mktemp("world")
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(["<pad>", "<end>", *alphabet])}, merges=[]))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<end>")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
    torch.manual_seed(0)
    # Layers must be at least 64 wide: bitsandbytes packs 4-bit weights in blocks of 64 on some CPUs.
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=1, eos_token_id=1, pad_token_id=0))
    model.save_pretrained(root/"base")
    tokenizer.save_pretrained(root/"base")
    rows = [{**scenes.generate(random.Random(i)), "group_id": str(i)} for i in range(60)]
    write_jsonl(root/"data"/"train.jsonl", rows[:48])
    write_jsonl(root/"data"/"validation.jsonl", rows[48:])
    frozen = {"name": "tiny", "held_out_subjects": [], "suites": {
        s: [{"prompt": f"{s} {i}", "text": f"{s} {i}", "checks": rows[0]["checks"]} for i in range(2)] for s in ("unseen", "seen", "scenes", "freeform")}}
    (root/"bench.json").write_text(json.dumps(frozen))
    return root


def config(world, **changes):
    return {"base": str(world/"base"), "max_length": 900, "tokens_per_batch": 1800, "grad_accum": 2, "epochs": 2, "rank": 4, "alpha": 8,
            "evals_per_epoch": 2, "learning_rate": 5e-3, **changes}


def test_chunked_loss_equals_the_standard_loss():
    head, hidden = torch.nn.Linear(16, 50, bias=False), torch.randn(3, 40, 16, requires_grad=True)
    labels = torch.randint(0, 50, (3, 40))
    labels[:, :7] = -100
    standard = torch.nn.functional.cross_entropy(head(hidden)[:, :-1].reshape(-1, 50), labels[:, 1:].reshape(-1), ignore_index=-100)
    expected, = torch.autograd.grad(standard, hidden)
    ours = chunked_loss(hidden, head, labels, chunk=8)
    actual, = torch.autograd.grad(ours, hidden)
    assert torch.allclose(ours, standard) and torch.allclose(actual, expected, atol=1e-6)


def test_pause_resume_and_finish(world):
    out = world/"paused"
    first = train(world/"data", out, config(world), max_hours=1e-9)
    assert first["status"] == "paused" and first["step"] == 1
    assert not (out/"adapter").exists()
    second = train(world/"data", out, config(world))
    assert second["status"] == "finished" and second["step"] == second["steps"] > 1
    losses = [h["eval_loss"] for h in second["history"] if "eval_loss" in h]
    assert losses[-1] < losses[0]
    assert train(world/"data", out, config(world)) == second  # finished runs are not repeated
    with pytest.raises(ValueError, match="different config"):
        train(world/"data", out, config(world, rank=8))
    with pytest.raises(ValueError, match="unknown config"):
        train(world/"data", world/"typo", config(world, epoch=1))


def test_four_bit_path(world):
    pytest.importorskip("bitsandbytes")
    result = train(world/"data", world/"4bit", config(world, load_in_4bit=True, max_steps=2))
    assert result["status"] == "finished"


def test_warm_start_and_merge(world):
    train(world/"data", world/"first", config(world, max_steps=2))
    again = train(world/"data", world/"second", config(world, max_steps=2, init_adapter=str(world/"first"/"adapter")))
    assert again["status"] == "finished"
    merged = merge(world/"first", world/"merged")
    prompts = ["a red circle", "two much longer blue squares in a row"]
    tuned = Student(str(world/"base"), adapter=world/"first"/"adapter").generate_many(prompts, 24)
    assert Student(str(merged)).generate_many(prompts, 24) == tuned
    # Left padding must not change an answer.
    assert Student(str(merged)).generate_many(prompts[:1], 24) == tuned[:1]


def test_full_cycle_records_an_honest_rejection(world, monkeypatch):
    (world/"config.json").write_text(json.dumps(config(world, max_steps=2)))
    registry = Registry(world/"registry")
    monkeypatch.setattr("bezierlm.model.Student.generate_many", lambda self, prompts, *a, **k: ["not an svg"]*len(prompts))
    options = dict(name="tiny", data=world/"data", outputs=world/"outputs", registry=registry, benchmark_path=world/"bench.json",
                   scorer_factory=FakeScorer, log=lambda _: None)
    result = cycle(world/"config.json", **options)
    assert result["status"] == "rejected" and registry.champion() is None
    assert registry.get("tiny")["gates"]["base"]["reasons"]
    with pytest.raises(ValueError, match="already recorded"):
        cycle(world/"config.json", **options)
