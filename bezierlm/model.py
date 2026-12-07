"""Local PEFT training and baseline/adapter evaluation. No API usage."""
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from .data import read_jsonl, write_jsonl
from .svg import validate, extract, render, similarity

BASE="Qwen/Qwen2.5-Coder-1.5B-Instruct"
BASE_REVISION="2e1fd397ee46e1388853d2af2c993145b0f1098a"
SYSTEM="Generate exactly one complete, safe, standalone SVG with a viewBox. Use static vector primitives only. Return SVG markup without commentary or markdown."

def messages(prompt):
    return [{"role":"system","content":SYSTEM},{"role":"user","content":prompt}]

def encode_example(tokenizer,row,max_length):
    # Tokenize prompt separately: labels for system/user/assistant prefix are masked.
    prefix=tokenizer.apply_chat_template(messages(row["prompt"]),tokenize=True,add_generation_prompt=True)
    output=tokenizer(validate(row["svg"]),add_special_tokens=False)["input_ids"]+[tokenizer.eos_token_id]
    ids=prefix+output
    if len(ids)>max_length: return None # never truncate the closing tag
    return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":[-100]*len(prefix)+output}

def collate(rows,pad_id):
    import torch
    length=max(len(r["input_ids"]) for r in rows)
    return {k:torch.tensor([r[k]+[pad]*(length-len(r[k])) for r in rows],dtype=torch.long) for k,pad in (("input_ids",pad_id),("attention_mask",0),("labels",-100))}

def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha256_stream(stream)


def _sha256_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def load_model(base, revision, mode="cuda-nf4", tokenizer_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if mode not in {"cpu", "cuda-nf4"}:
        raise ValueError(f"unknown model mode: {mode}")
    gpu = mode == "cuda-nf4"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. For the CPU pipeline check, run bezierlm smoke.")
    bf16 = gpu and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if bf16 else torch.float16) if gpu else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path or base, revision=None if tokenizer_path else revision,
        trust_remote_code=False, local_files_only=bool(tokenizer_path),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("The base tokenizer must define an EOS token and a pad token or EOS fallback.")
    tokenizer.padding_side = "right"
    opts = {"revision": revision, "torch_dtype": dtype, "trust_remote_code": False}
    if gpu:
        opts.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ))
    return AutoModelForCausalLM.from_pretrained(base, **opts), tokenizer, bf16


def train(data: Path, out: Path, config: dict, resume=None):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if config["max_length"] < 128:
        raise ValueError("context too small")
    mode = config.get("mode", "cuda-nf4")
    gpu = mode == "cuda-nf4"
    base = config.get("base", BASE)
    revision = config.get("revision", BASE_REVISION)
    dataset_hashes = {name: sha256_file(data / f"{name}.jsonl") for name in ("train", "validation", "test")}
    if out.exists() and any(out.iterdir()):
        if not resume:
            raise ValueError("Output already contains files. Use a new directory or explicitly resume.")
        previous = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        if previous["training_config"] != config or previous["dataset_sha256"] != dataset_hashes:
            raise ValueError("Resume requires the same profile and exact dataset splits.")
        resume = Path(resume).resolve()
        if resume.parent != (out / "checkpoints").resolve() or not (resume / "trainer_state.json").is_file():
            raise ValueError("Resume checkpoint must belong to this output directory.")
        resume = str(resume)
        revision = previous["resolved_revision"]
    elif resume:
        raise ValueError("Resume needs the output directory of an existing run.")
    set_seed(config["seed"])
    model, tok, bf16 = load_model(base, revision, mode)
    resolved = getattr(model.config, "_commit_hash", None) or revision
    if gpu:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=config["rank"], lora_alpha=config["rank"] * 2, lora_dropout=.05, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        revision=resolved,
    )
    model = get_peft_model(model, lora)
    model.config.use_cache = False
    encoded, rejected, groups = {}, {}, {}
    svg_hashes = {}
    for name in ("train", "validation", "test"):
        rows = list(read_jsonl(data / f"{name}.jsonl"))
        groups[name] = {r["group_id"] for r in rows}
        svg_hashes[name] = {hashlib.sha256(validate(r["svg"]).encode()).hexdigest() for r in rows}
        items = [encode_example(tok, r, config["max_length"]) for r in rows]
        encoded[name] = [r for r in items if r is not None]
        rejected[name] = len(items) - len(encoded[name])
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    if any(groups[a] & groups[b] or svg_hashes[a] & svg_hashes[b] for a, b in pairs):
        raise ValueError("group or exact SVG leakage across splits")
    if not all(encoded.values()):
        raise ValueError("train, validation, and test must all have usable rows")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        # A failed resumed run must not leave a previous run marked as export-ready.
        (out / "metrics.json").unlink()
    receipt = {
        "training_config": config, "base": base, "resolved_revision": resolved, "mode": mode,
        "dataset_sha256": dataset_hashes, "usable": {k: len(v) for k, v in encoded.items()},
        "overlength": rejected, "versions": {p: importlib.metadata.version(p) for p in
        (["torch", "transformers", "accelerate", "peft", "safetensors"] + (["bitsandbytes"] if gpu else []))},
        "hardware": torch.cuda.get_device_name(0) if gpu else "CPU",
    }
    (out / "run_config.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=config["epochs"],
        max_steps=config.get("max_steps", -1), per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"], logging_steps=5, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=2, gradient_checkpointing=gpu,
        bf16=bf16, fp16=gpu and not bf16, use_cpu=not gpu,
        optim="paged_adamw_8bit" if gpu else "adamw_torch", report_to=[],
        seed=config["seed"], data_seed=config["seed"], remove_unused_columns=False,
        label_names=["labels"], prediction_loss_only=True, disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=encoded["train"],
                      eval_dataset=encoded["validation"], data_collator=lambda r: collate(r, tok.pad_token_id))
    result = trainer.train(resume_from_checkpoint=resume)
    validation = trainer.evaluate()
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(out / "adapter")
    result.metrics.update(validation)
    (out / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    return result.metrics


class Student:
    def __init__(self, base=BASE, revision=BASE_REVISION, adapter=None, mode="cuda-nf4"):
        self.model, self.tokenizer, _ = load_model(base, revision, mode, tokenizer_path=adapter)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False)
        self.model.eval()

    def generate(self, prompt, max_tokens=2048):
        import torch
        text = self.tokenizer.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(student, dataset:Path, out:Path, limit=50,max_tokens=2048):
    if limit<1: raise ValueError("positive limit required")
    out.mkdir(parents=True,exist_ok=True); results=[]
    for i,row in enumerate(read_jsonl(dataset)):
        if i>=limit: break
        start=time.perf_counter(); result={"prompt":row["prompt"],"group_id":row["group_id"],"valid":False}
        # Infrastructure and reference-data failures must fail the run, not look like invalid SVGs.
        raw=student.generate(row["prompt"],max_tokens); result["raw"]=raw
        ref=render(row["svg"])
        try:
            svg=validate(extract(raw)); img=render(svg)
            result.update(valid=True,svg=svg,bytes=len(svg.encode()),**similarity(ref,img))
        except ValueError as e: result["error"]=f"{type(e).__name__}: {e}"
        else: (out/f"{i:05}.svg").write_text(svg,encoding="utf-8")
        result["seconds"]=time.perf_counter()-start;results.append(result)
    if not results: raise ValueError("empty evaluation dataset")
    valid=[r for r in results if r["valid"]]; total=len(results)
    summary={"samples":total,"valid":len(valid),"valid_rate":len(valid)/total,"mean_foreground_similarity_all":sum(r.get("foreground_similarity",0) for r in results)/total,"mean_pixel_similarity_all":sum(r.get("pixel_similarity",0) for r in results)/total,"mean_seconds":sum(r["seconds"] for r in results)/total,"mean_bytes_valid":sum(r["bytes"] for r in valid)/len(valid) if valid else None}
    write_jsonl(out/"results.jsonl",results); (out/"summary.json").write_text(json.dumps(summary,indent=2));return summary
