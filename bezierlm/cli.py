import argparse
import json
from pathlib import Path
from .data import kaggle_fetch, import_quickdraw, synthetic, build, QUICKDRAW
from .teacher import FixtureTeacher, UnlimitedSVG
from .svg import validate, extract, render

def main(argv=None):
    p=argparse.ArgumentParser(prog="bezierlm",description="Vector-native model research")
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("fetch-kaggle");q.add_argument("--handle",default=QUICKDRAW);q.add_argument("--file");q.add_argument("--output",type=Path,default=Path("work/kaggle-path.txt"))
    q=sub.add_parser("import-quickdraw");q.add_argument("source",type=Path);q.add_argument("--out",type=Path,required=True);q.add_argument("--limit",type=int,default=100);q.add_argument("--per-class",type=int,default=20);q.add_argument("--confirm-rights",action="store_true",help="attest review of source rights, terms and actual contents")
    q=sub.add_parser("synthetic");q.add_argument("--out",type=Path,required=True);q.add_argument("--count",type=int,default=100)
    q=sub.add_parser("build");q.add_argument("manifests",nargs="+",type=Path);q.add_argument("--out",type=Path,required=True);q.add_argument("--teacher",choices=["unlimited","fixture"],default="unlimited");q.add_argument("--revision",default="");q.add_argument("--trust-teacher-code",action="store_true");q.add_argument("--max-tokens",type=int,default=4096);q.add_argument("--limit",type=int,default=100);q.add_argument("--threshold",type=float,default=.55);q.add_argument("--paraphrase",action="store_true")
    q=sub.add_parser("train");q.add_argument("--data",type=Path,required=True);q.add_argument("--out",type=Path,required=True);q.add_argument("--config",type=Path,required=True);q.add_argument("--resume")
    q=sub.add_parser("smoke",help="run a download-free CPU train/evaluate/export/reload check");q.add_argument("--out",type=Path,required=True)
    q=sub.add_parser("compare",help="compare adapter and base on the same held-out split");q.add_argument("--run",type=Path,required=True);q.add_argument("--data",type=Path,required=True);q.add_argument("--out",type=Path,required=True);q.add_argument("--limit",type=int,default=50);q.add_argument("--max-tokens",type=int,default=2048)
    q=sub.add_parser("export",help="stage a local, reviewed-metadata Hugging Face adapter folder");q.add_argument("--run",type=Path,required=True);q.add_argument("--comparison",type=Path,required=True);q.add_argument("--metadata",type=Path,required=True,help="public dataset attribution, license and rights notes in Markdown");q.add_argument("--out",type=Path,required=True)
    q=sub.add_parser("verify-export",help="check manifest and reload the exported adapter");q.add_argument("bundle",type=Path);q.add_argument("--mode",choices=["cpu","cuda-nf4"],default="cuda-nf4");q.add_argument("--prompt",default="Draw a blue circle.");q.add_argument("--max-tokens",type=int,default=64)
    for cmd in ("generate","evaluate"):
        q=sub.add_parser(cmd);q.add_argument("--base");q.add_argument("--revision");q.add_argument("--mode",choices=["cpu","cuda-nf4"],default="cuda-nf4");q.add_argument("--adapter",type=Path);q.add_argument("--out",type=Path,required=True);q.add_argument("--max-tokens",type=int,default=2048)
        if cmd=="generate": q.add_argument("prompt")
        else: q.add_argument("--data",type=Path,required=True);q.add_argument("--limit",type=int,default=50)
    q=sub.add_parser("validate");q.add_argument("svg",type=Path);q.add_argument("--preview",type=Path)
    a=p.parse_args(argv)
    if a.command=="fetch-kaggle": result=str(kaggle_fetch(a.handle,a.file,a.output))
    elif a.command=="import-quickdraw": result={"images":import_quickdraw(a.source,a.out,a.limit,a.per_class,rights_reviewed=a.confirm_rights)}
    elif a.command=="synthetic": result={"images":synthetic(a.out,a.count)}
    elif a.command=="build":
        teacher=FixtureTeacher() if a.teacher=="fixture" else UnlimitedSVG(a.revision,a.max_tokens,trust_remote_code=a.trust_teacher_code)
        result=build(a.manifests,a.out,teacher,threshold=a.threshold,max_items=a.limit,paraphrase=a.paraphrase)
    elif a.command=="train":
        from .model import train
        result=train(a.data,a.out,json.loads(a.config.read_text()),a.resume)
    elif a.command=="smoke":
        from .smoke import smoke
        result=smoke(a.out)
    elif a.command=="compare":
        from .release import compare
        result=compare(a.run,a.data,a.out,a.limit,a.max_tokens)
    elif a.command=="export":
        from .release import export_adapter
        result=export_adapter(a.run,a.comparison,a.out,a.metadata.read_text(encoding="utf-8"))
    elif a.command=="verify-export":
        from .release import verify_export
        result=verify_export(a.bundle,a.prompt,a.max_tokens,mode=a.mode)
    elif a.command in {"generate","evaluate"}:
        from .model import BASE,BASE_REVISION,Student,evaluate
        if a.adapter:
            config=json.loads((a.adapter/"adapter_config.json").read_text(encoding="utf-8"))
            if a.revision and a.revision!=config.get("revision"):
                raise ValueError("The requested base revision does not match the adapter.")
            if a.base and a.base!=config.get("base_model_name_or_path"):
                raise ValueError("The requested base model does not match the adapter.")
            base=config["base_model_name_or_path"];revision=config.get("revision")
            if not revision:
                raise ValueError("Adapter has no pinned revision; use an adapter from a recorded run.")
        else:
            base=a.base or BASE;revision=a.revision or (BASE_REVISION if base==BASE else "main")
        student=Student(base,revision,a.adapter,mode=a.mode)
        if a.command=="generate":
            svg=validate(extract(student.generate(a.prompt,a.max_tokens)));a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(svg,encoding="utf-8");result={"svg":str(a.out)}
        else: result=evaluate(student,a.data,a.out,a.limit,a.max_tokens)
    elif a.command=="validate":
        svg=validate(a.svg.read_text());rendered=render(svg)
        if a.preview: a.preview.parent.mkdir(parents=True,exist_ok=True);rendered.save(a.preview)
        result={"valid":True,"bytes":len(svg.encode())}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
