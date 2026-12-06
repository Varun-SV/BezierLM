"""Teacher interfaces; heavy dependencies loaded only for the chosen backend."""
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from .svg import prepare

class FixtureTeacher:
    identity="fixture-ground-truth-v1"
    def convert(self,path,row): return row["reference_svg"]

class UnlimitedSVG:
    def __init__(self, revision, max_tokens=4096, *, trust_remote_code=False):
        if not trust_remote_code: raise ValueError("review upstream custom code first; pass --trust-teacher-code explicitly")
        import re
        if not re.fullmatch(r"[0-9a-f]{40}",revision): raise ValueError("teacher revision must be an immutable 40-character HF commit SHA")
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError("teacher needs a BF16-capable CUDA GPU")
        self.torch=torch; self.identity=f"baidu/Unlimited-SVG@{revision}:greedy:{max_tokens}"
        folder=snapshot_download("baidu/Unlimited-SVG",revision=revision)
        self.tokenizer=AutoTokenizer.from_pretrained(folder,trust_remote_code=True)
        options={"low_cpu_mem_usage":True}
        weights=list(Path(folder).glob("model*.safetensors"))
        if len(weights)==1:
            with safe_open(weights[0],framework="pt",device="cpu") as shard: metadata=shard.metadata()
            if metadata is None: options={"low_cpu_mem_usage":False,"state_dict":load_file(weights[0])}
        self.model=AutoModel.from_pretrained(folder,trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16,attn_implementation="eager",**options).eval().cuda()
        original=self.model.generate
        def generate(*args,**kwargs):
            kwargs.pop("temperature",None);kwargs.update(max_new_tokens=max_tokens,no_repeat_ngram_size=0,do_sample=False,repetition_penalty=1)
            return original(*args,**kwargs)
        self.model.generate=generate
    def convert(self,path,row):
        with TemporaryDirectory() as directory:
            prepared=Path(directory)/"input.png"
            with Image.open(path) as im: prepare(im).save(prepared)
            with self.torch.inference_mode():
                raw=self.model.infer(self.tokenizer,prompt="<image> SVG:",image_file=str(prepared),output_path=directory,base_size=2048,image_size=2048,crop_mode=False,eval_mode=True)
            if not isinstance(raw,str): raise RuntimeError("unexpected teacher return type")
            return raw
