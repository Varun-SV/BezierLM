"""Local PEFT training and baseline/adapter evaluation. No API usage."""
import json
import time
from pathlib import Path
from .data import read_jsonl, write_jsonl
from .svg import validate, extract, render, similarity

BASE="Qwen/Qwen2.5-Coder-1.5B-Instruct"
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

def load_model(base,revision,quantized=True):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for this local GPU profile")
    bf16=torch.cuda.is_bf16_supported(); dtype=torch.bfloat16 if bf16 else torch.float16
    tokenizer=AutoTokenizer.from_pretrained(base,revision=revision,trust_remote_code=False)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    opts={"revision":revision,"torch_dtype":dtype,"device_map":{"":0},"trust_remote_code":False}
    if quantized: opts["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(base,**opts),tokenizer,bf16

def train(data:Path,out:Path,config:dict,resume=None):
    import torch
    from transformers import Trainer,TrainingArguments,set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    if config["max_length"]<128: raise ValueError("context too small")
    set_seed(config["seed"]); base=config.get("base",BASE); revision=config.get("revision","main")
    model,tok,bf16=load_model(base,revision,True)
    # Record actual commit when Transformers exposes it.
    resolved=getattr(model.config,"_commit_hash",None) or revision
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    model=get_peft_model(model,LoraConfig(r=config["rank"],lora_alpha=config["rank"]*2,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    model.config.use_cache=False
    encoded={}; rejected={}; groups={}
    for name in ("train","validation","test"):
        rows=list(read_jsonl(data/f"{name}.jsonl")); groups[name]={r["group_id"] for r in rows}
        items=[encode_example(tok,r,config["max_length"]) for r in rows]; encoded[name]=[r for r in items if r is not None]; rejected[name]=len(items)-len(encoded[name])
    if any(groups[a]&groups[b] for a,b in (("train","validation"),("train","test"),("validation","test"))): raise ValueError("group leakage")
    if not encoded["train"] or not encoded["validation"]: raise ValueError("train and validation must both have usable rows")
    out.mkdir(parents=True,exist_ok=True)
    (out/"run_config.json").write_text(json.dumps({**config,"resolved_revision":resolved,"usable":{k:len(v) for k,v in encoded.items()},"overlength":rejected},indent=2))
    args=TrainingArguments(output_dir=str(out/"checkpoints"),num_train_epochs=config["epochs"],max_steps=config.get("max_steps",-1),per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=config["grad_accum"],learning_rate=config["learning_rate"],logging_steps=5,eval_strategy="epoch",save_strategy="epoch",save_total_limit=2,gradient_checkpointing=True,bf16=bf16,fp16=not bf16,optim="paged_adamw_8bit",report_to=[],seed=config["seed"],remove_unused_columns=False)
    trainer=Trainer(model=model,args=args,train_dataset=encoded["train"],eval_dataset=encoded["validation"],data_collator=lambda r:collate(r,tok.pad_token_id))
    result=trainer.train(resume_from_checkpoint=resume); trainer.save_model(str(out/"adapter"));tok.save_pretrained(out/"adapter")
    (out/"metrics.json").write_text(json.dumps(result.metrics,indent=2));return result.metrics

class Student:
    def __init__(self,base=BASE,revision="main",adapter=None):
        self.model,self.tokenizer,_=load_model(base,revision,True)
        if adapter:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,str(adapter),is_trainable=False)
        self.model.eval()
    def generate(self,prompt,max_tokens=2048):
        import torch
        text=self.tokenizer.apply_chat_template(messages(prompt),tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)

def evaluate(student, dataset:Path, out:Path, limit=50,max_tokens=2048):
    if limit<1: raise ValueError("positive limit required")
    out.mkdir(parents=True,exist_ok=True); results=[]
    for i,row in enumerate(read_jsonl(dataset)):
        if i>=limit: break
        start=time.perf_counter(); result={"prompt":row["prompt"],"group_id":row["group_id"],"valid":False}
        try:
            raw=student.generate(row["prompt"],max_tokens); result["raw"]=raw
            svg=validate(extract(raw)); img=render(svg); ref=render(row["svg"])
            result.update(valid=True,svg=svg,bytes=len(svg.encode()),**similarity(ref,img))
            (out/f"{i:05}.svg").write_text(svg,encoding="utf-8")
        except Exception as e: result["error"]=f"{type(e).__name__}: {e}"
        result["seconds"]=time.perf_counter()-start;results.append(result)
    if not results: raise ValueError("empty evaluation dataset")
    valid=[r for r in results if r["valid"]]; total=len(results)
    summary={"samples":total,"valid":len(valid),"valid_rate":len(valid)/total,"mean_foreground_similarity_all":sum(r.get("foreground_similarity",0) for r in results)/total,"mean_pixel_similarity_all":sum(r.get("pixel_similarity",0) for r in results)/total,"mean_seconds":sum(r["seconds"] for r in results)/total,"mean_bytes_valid":sum(r["bytes"] for r in valid)/len(valid) if valid else None}
    write_jsonl(out/"results.jsonl",results); (out/"summary.json").write_text(json.dumps(summary,indent=2));return summary
