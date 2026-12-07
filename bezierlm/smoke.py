"""Download-free real LoRA train/evaluate/export/reload integration check."""
from pathlib import Path

from .model import train
from .release import compare, export_adapter, verify_export
from .data import write_jsonl

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"


def _base(out, seed):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteDecoder
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

    set_seed(seed)
    raw = Tokenizer(BPE(unk_token="<unk>"))
    raw.pre_tokenizer = ByteLevel(add_prefix_space=False)
    raw.decoder = ByteDecoder()
    raw.train_from_iterator(["SVG green rectangle circle red blue white assistant system user"],
                            BpeTrainer(vocab_size=260, initial_alphabet=ByteLevel.alphabet(),
                                       special_tokens=["<pad>", "<eos>", "<unk>"]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>",
                                       unk_token="<unk>", chat_template=TEMPLATE, model_max_length=512)
    tokenizer.save_pretrained(out)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, use_sliding_window=False,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )).save_pretrained(out, safe_serialization=True)


def smoke(out: Path):
    import torch

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    seed = 42
    base, dataset = out / "base", out / "dataset"
    _base(base, seed)
    dataset.mkdir()
    for name, samples in {
        "train": [("red", 10), ("green", 18)],
        "validation": [("blue", 24)],
        "test": [("orange", 40), ("purple", 50)],
    }.items():
        write_jsonl(dataset / f"{name}.jsonl", [
            {"prompt": f"Draw a {color} circle.", "group_id": f"smoke-{color}",
             "svg": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="{x}" cy="32" r="7" fill="{color}"/></svg>'}
            for color, x in samples
        ])
    metrics = train(dataset, out / "run", {
        "base": str(base), "revision": "local-smoke", "mode": "cpu", "seed": seed, "max_length": 512,
        "rank": 2, "grad_accum": 1, "learning_rate": 0.001, "epochs": 1, "max_steps": 2,
    })
    comparison = compare(out / "run", dataset / "test.jsonl", out / "eval", limit=2, max_tokens=8)
    export = export_adapter(out / "run", out / "eval" / "comparison.json", out / "bundle",
                            "Original synthetic SVGs. This local fixture is not a release.", fixture=True)
    reload = verify_export(out / "bundle", max_tokens=8)
    return {"fixture_only": True, "train_loss": metrics["train_loss"], "validation_loss": metrics["eval_loss"],
            "baseline_samples": comparison["scores"]["base"]["samples"],
            "adapter_samples": comparison["scores"]["adapter"]["samples"], **export, **reload}
