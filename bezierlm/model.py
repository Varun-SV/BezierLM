"""LoRA training and generation on one local GPU. No API usage.

Designed for a workstation that has other jobs: a run can be paused at any time (time limit, or a
file named STOP in the output folder) and the same command later continues where it stopped.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from .data import read_jsonl
from .svg import validate

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SYSTEM = "Reply with one complete SVG, viewBox 0 0 200 200, and nothing else."
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEFAULTS = {
    "base": BASE, "revision": "main", "seed": 42, "load_in_4bit": False, "init_adapter": None,
    "max_length": 1664, "tokens_per_batch": 4096, "grad_accum": 4, "max_train_samples": None,
    "rank": 32, "alpha": 64, "dropout": 0.05, "learning_rate": 2e-4, "warmup_ratio": 0.03,
    "epochs": 3, "max_steps": -1, "evals_per_epoch": 4, "patience": 3,
}


def messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def prompt_text(tokenizer, prompt):
    # enable_thinking is ignored by templates that do not define it.
    return tokenizer.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_example(tokenizer, row, max_length):
    """Token ids with everything but the SVG masked out; None when it would not fit whole."""
    prefix = tokenizer(prompt_text(tokenizer, row["prompt"]), add_special_tokens=False)["input_ids"]
    target = tokenizer(validate(row["svg"]), add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prefix) + len(target) > max_length:
        return None  # never truncate: a target without its closing tag teaches broken SVG
    return {"input_ids": prefix + target, "labels": [-100]*len(prefix) + target}


def make_batches(examples, tokens_per_batch, seed):
    """Group examples of similar length so each batch stays under a padded-token budget.

    Icons vary from 60 to 1,600 tokens. A token budget keeps memory flat and wastes little on padding,
    unlike a fixed batch size, which must be small enough for the longest drawing.
    """
    rng = random.Random(seed)
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i]["input_ids"])//32, rng.random()))
    batches, current, longest = [], [], 0
    for i in order:
        size = len(examples[i]["input_ids"])
        if current and max(longest, size)*(len(current)+1) > tokens_per_batch:
            batches.append(current)
            current, longest = [], 0
        current.append(examples[i])
        longest = max(longest, size)
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


def collate(batches, pad_id):
    """Pad one or more ready-made batches (lists of examples) into tensors."""
    import torch
    rows = [row for batch in batches for row in batch]
    length = max(len(r["input_ids"]) for r in rows)
    pad = lambda values, fill: values + [fill]*(length - len(values))
    return {"input_ids": torch.tensor([pad(r["input_ids"], pad_id) for r in rows]),
            "attention_mask": torch.tensor([pad([1]*len(r["input_ids"]), 0) for r in rows]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in rows])}


def pick_device():
    """(device, dtype). CPU is accepted so the whole path can be tested without a GPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


def load_model(base, revision="main", load_in_4bit=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device, dtype = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = {"revision": revision, "dtype": dtype, "device_map": {"": device}, "trust_remote_code": False}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(base, **options), tokenizer


def _pause_callback(out: Path, max_hours: float | None):
    from transformers import TrainerCallback

    class Pause(TrainerCallback):
        reason = None

        def on_train_begin(self, args, state, control, **_):
            self.started = time.monotonic()

        def on_step_end(self, args, state, control, **_):
            if state.global_step >= state.max_steps:
                return
            if (out/"STOP").exists():
                self.reason = "STOP file"
            elif max_hours and time.monotonic() - self.started > max_hours*3600:
                self.reason = f"time limit of {max_hours:g} h"
            if self.reason:
                control.should_save = control.should_training_stop = True
    return Pause()


def chunked_loss(hidden, head, labels, items=None, chunk=512):
    """Next-token loss that never holds scores for the whole batch.

    With a 151,936-word vocabulary, float32 scores for 4,096 tokens take 2.5 GB and the usual loss
    keeps several copies. Scoring 512 tokens at a time, and recomputing them for the backward pass,
    keeps that under 1 GB with an identical result.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    targets = labels[:, 1:]
    keep = targets != -100
    hidden, targets = hidden[:, :-1][keep], targets[keep]

    def part(h, t):
        return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")
    total = sum(checkpoint(part, h, t, use_reentrant=False) for h, t in zip(hidden.split(chunk), targets.split(chunk)))
    return total/(items if items is not None else max(1, len(targets)))


def _trainer_class():
    from transformers import Trainer

    class LeanTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True  # our loss is already averaged over the accumulated batch

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inner = self.accelerator.unwrap_model(model).get_base_model()
            with self.accelerator.autocast():
                hidden = inner.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)[0]
                loss = chunked_loss(hidden, inner.lm_head, inputs["labels"], num_items_in_batch)
            return (loss, {"loss": loss}) if return_outputs else loss
    return LeanTrainer


def _dataset(data: Path, tokenizer, config):
    encoded, dropped, groups = {}, {}, {}
    for name in ("train", "validation"):
        rows = list(read_jsonl(data/f"{name}.jsonl"))
        if name == "train" and config["max_train_samples"]:
            rows = rows[:config["max_train_samples"]]
        groups[name] = {r["group_id"] for r in rows}
        items = [encode_example(tokenizer, r, config["max_length"]) for r in rows]
        encoded[name] = [i for i in items if i]
        dropped[name] = len(items) - len(encoded[name])
    if groups["train"] & groups["validation"]:
        raise ValueError("the same subject appears in train and validation")
    if not encoded["train"] or not encoded["validation"]:
        raise ValueError("train and validation must both have usable rows")
    return encoded, dropped


def train(data: Path, out: Path, config: dict, max_hours: float | None = None) -> dict:
    """Train, or continue, one run. Returns a summary whose status is "finished" or "paused"."""
    import torch
    from transformers import EarlyStoppingCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    unknown = set(config) - set(DEFAULTS) - {"note"}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    config = {**DEFAULTS, **config}
    out.mkdir(parents=True, exist_ok=True)
    data_summary = json.loads((data/"summary.json").read_text(encoding="utf-8")) if (data/"summary.json").exists() else {}
    identity = {"config": config, "data_sha256": data_summary.get("sha256", {}).get("train")}
    saved = out/"run.json"
    if saved.exists():
        previous = json.loads(saved.read_text(encoding="utf-8"))
        if {k: previous.get(k) for k in identity} != identity:
            raise ValueError(f"{out} belongs to a run with a different config or dataset; choose another name")
        if previous.get("status") == "finished":
            return previous
    (out/"STOP").unlink(missing_ok=True)

    set_seed(config["seed"])
    model, tokenizer = load_model(config["base"], config["revision"], config["load_in_4bit"])
    resolved = getattr(model.config, "_commit_hash", None) or config["revision"]
    if config["load_in_4bit"]:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.enable_input_require_grads()  # gradient checkpointing with a frozen embedding needs this
    model.config.use_cache = False
    if config["init_adapter"]:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, config["init_adapter"], is_trainable=True)
    else:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
                                                 bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS))

    encoded, dropped = _dataset(data, tokenizer, config)
    batches = make_batches(encoded["train"], config["tokens_per_batch"], config["seed"])
    # No gradients at evaluation, so twice the budget fits.
    held = make_batches(encoded["validation"], 2*config["tokens_per_batch"], config["seed"])
    epoch_tokens = sum(len(r["input_ids"]) for r in encoded["train"])
    steps_per_epoch = math.ceil(len(batches)/config["grad_accum"])
    total = config["max_steps"] if config["max_steps"] > 0 else steps_per_epoch*config["epochs"]
    interval = max(1, min(total, steps_per_epoch//config["evals_per_epoch"] or 1))
    record = {**identity, "status": "running", "resolved_revision": resolved, "epoch_tokens": epoch_tokens,
              "examples": {k: len(v) for k, v in encoded.items()}, "dropped_too_long": dropped, "steps": total,
              "versions": _versions()}
    saved.write_text(json.dumps(record, indent=1), encoding="utf-8")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    arguments = TrainingArguments(
        output_dir=str(out/"checkpoints"), num_train_epochs=config["epochs"], max_steps=config["max_steps"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"], lr_scheduler_type="cosine", warmup_steps=int(total*config["warmup_ratio"]),
        logging_steps=max(1, min(20, total//5)), eval_strategy="steps", save_strategy="steps", eval_steps=interval,
        save_steps=interval, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=cuda and not bf16, use_cpu=not cuda, optim="adamw_torch", max_grad_norm=1.0, report_to=[],
        seed=config["seed"], remove_unused_columns=False, label_names=["labels"], prediction_loss_only=True,
        dataloader_pin_memory=cuda)
    pause = _pause_callback(out, max_hours)
    trainer = _trainer_class()(model=model, args=arguments, train_dataset=batches, eval_dataset=held,
                               data_collator=lambda rows: collate(rows, tokenizer.pad_token_id),
                               callbacks=[pause, EarlyStoppingCallback(config["patience"])])
    checkpoint = get_last_checkpoint(arguments.output_dir) if Path(arguments.output_dir).is_dir() else None
    before = int(Path(checkpoint).name.rsplit("-", 1)[1]) if checkpoint else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    trainer.train(resume_from_checkpoint=checkpoint)
    seconds = time.monotonic() - started
    done = trainer.state.global_step - before
    speed = done*config["grad_accum"]*epoch_tokens/len(batches)/seconds if seconds else 0
    record.update(status="paused" if pause.reason else "finished", paused_by=pause.reason, step=trainer.state.global_step,
                  best_eval_loss=trainer.state.best_metric, tokens_per_second=round(speed, 1),
                  hours_per_epoch_at_this_speed=round(epoch_tokens/speed/3600, 2) if speed else None,
                  peak_vram_gb=round(torch.cuda.max_memory_allocated()/2**30, 2) if cuda else None,
                  history=[h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h])
    if not pause.reason:  # the best checkpoint has been reloaded by now
        trainer.save_model(str(out/"adapter"))
        tokenizer.save_pretrained(out/"adapter")
    saved.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    found = {}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "resvg_py"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    return found


class Student:
    """A base model, optionally with a trained adapter, that answers prompts with SVG text."""

    def __init__(self, base=BASE, revision="main", adapter=None):
        self.model, self.tokenizer = load_model(base, revision)
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or revision
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
        self.model.eval()
        self.tokenizer.padding_side = "left"  # generation continues from the right edge

    def generate_many(self, prompts, max_tokens=1500, batch_size=16, temperature=0.0, log=None):
        """Greedy by default, so an evaluation gives the same answer twice."""
        import torch
        outputs = []
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95} if temperature > 0 else {
            "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        for i in range(0, len(prompts), batch_size):
            texts = [prompt_text(self.tokenizer, p) for p in prompts[i:i+batch_size]]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with torch.inference_mode():
                # Named explicitly: some tokenizers add fields that generate() rejects.
                ids = self.model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], max_new_tokens=max_tokens,
                                          stop_strings=["</svg>"], tokenizer=self.tokenizer,
                                          repetition_penalty=1.0, pad_token_id=self.tokenizer.pad_token_id,
                                          eos_token_id=self.tokenizer.eos_token_id, **sampling)
            outputs += self.tokenizer.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            if log:
                log(f"  generated {len(outputs)}/{len(prompts)}")
        return outputs

    def generate(self, prompt, max_tokens=1500):
        return self.generate_many([prompt], max_tokens)[0]


def merge(run: Path, out: Path) -> Path:
    """Write a standalone model (base plus adapter) that Transformers or llama.cpp can load."""
    record = json.loads((run/"run.json").read_text(encoding="utf-8"))
    student = Student(record["config"]["base"], record["resolved_revision"], run/"adapter")
    student.tokenizer.padding_side = "right"
    student.model.save_pretrained(out, safe_serialization=True)
    student.tokenizer.save_pretrained(out)
    return out
