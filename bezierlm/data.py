"""Data adapters, provenance, deterministic splits and resumable conversion."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from PIL import Image
import numpy as np
from .svg import validate, extract, prepare, render, similarity

QUICKDRAW = "drbeane/quickdraw-np"
ATTRIBUTION = "Google, Inc., Quick, Draw! Dataset (CC BY 4.0); converted from raster, via Kaggle mirror drbeane/quickdraw-np. https://github.com/googlecreativelab/quickdraw-dataset"

def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:  # same bytes, and so same hashes, on Windows
        for row in rows: f.write(json.dumps(row, ensure_ascii=False)+"\n")
    tmp.replace(path)

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def split_for(group: str) -> str:
    x = int(digest(group.encode())[:8],16)/2**32
    return "train" if x < .8 else "validation" if x < .9 else "test"

def kaggle_fetch(handle: str, file: str | None, output: Path):
    import kagglehub
    # A specific file is recommended; the complete mirror can be very large.
    path = Path(kagglehub.dataset_download(handle, path=file or None))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(str(path.resolve())+"\n", encoding="utf-8")
    return path

def import_quickdraw(source: Path, dest: Path, limit: int, per_class: int, source_id=QUICKDRAW, *, rights_reviewed=False):
    if limit < 1 or per_class < 1: raise ValueError("positive limits required")
    source = source.resolve(); dest = dest.resolve(); (dest/"images").mkdir(parents=True, exist_ok=True)
    files = [source] if source.is_file() else sorted(source.rglob("*.npy"))
    if not files: raise ValueError("no .npy bitmaps found")
    rows = []; seen=set()
    for file in files:
        if file.suffix.lower() != ".npy": continue
        arr = np.load(file, mmap_mode="r", allow_pickle=False)
        if arr.ndim not in (2,3) or tuple(arr.shape[1:]) not in ((784,),(28,28)) or arr.dtype != np.uint8:
            raise ValueError(f"unsupported Quick Draw shape/dtype: {file.name} {arr.shape} {arr.dtype}")
        label = re.sub(r"^(full_numpy_bitmap_|numpy_bitmap_)","",file.stem).replace("_"," ")
        for i in range(min(len(arr),per_class)):
            ink = arr[i].reshape(28,28); h = digest(ink.tobytes())
            if h in seen or not ink.any(): continue
            seen.add(h); img = Image.fromarray(255-ink).convert("RGB")
            rel = f"images/{h}.png"; img.resize((224,224), Image.Resampling.BICUBIC).save(dest/rel)
            rows.append({"image":rel,"id":h,"label":label,"prompts":[f"Draw a simple black line doodle of {label} on a white background."],"source":f"kaggle:{source_id}/{file.name}#{i}","license":"CC-BY-4.0","attribution":ATTRIBUTION,"rights_reviewed":rights_reviewed})
            if len(rows)>=limit: break
        if len(rows)>=limit: break
    if not rows: raise ValueError("no usable drawings")
    write_jsonl(dest/"manifest.jsonl", rows); return len(rows)

def build(manifests, dest: Path, teacher, *, threshold=.55, max_items=100, paraphrase=False):
    """One writer per run directory. Persist outcomes, then export leakage-aware splits."""
    if not 0 <= threshold <= 1 or max_items < 1: raise ValueError("invalid threshold/limit")
    dest.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(dest/"jobs.sqlite"); db.execute("PRAGMA journal_mode=WAL")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, row TEXT NOT NULL, status TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        policy=json.dumps({"teacher":teacher.identity,"threshold":threshold,"paraphrase":paraphrase},sort_keys=True)
        existing=db.execute("SELECT value FROM settings WHERE key='policy'").fetchone()
        if existing and existing[0]!=policy: raise ValueError("run policy changed; use a new output directory")
        db.execute("INSERT OR IGNORE INTO settings VALUES ('policy',?)",(policy,)); db.commit()
        count=0
        for manifest in manifests:
            manifest=Path(manifest).resolve()
            for row in read_jsonl(manifest):
                if count>=max_items: break
                count+=1
                if row.get("rights_reviewed") is not True or row.get("license") not in {"CC-BY-4.0","CC0-1.0","Apache-2.0","MIT"} or not row.get("attribution") or not row.get("source"):
                    raise ValueError("missing reviewed, permissive provenance")
                imgpath=(manifest.parent/row["image"]).resolve()
                if not imgpath.is_relative_to(manifest.parent): raise ValueError("image path escapes manifest directory")
                prompts=row.get("prompts")
                if not isinstance(prompts,list) or not prompts or not all(isinstance(p,str) and p.strip() for p in prompts): raise ValueError("missing prompts")
                with Image.open(imgpath) as im: original=prepare(im,256)
                pixel_hash=digest(original.tobytes()); key=digest((pixel_hash+json.dumps(row,sort_keys=True)).encode())
                previous=db.execute("SELECT status FROM jobs WHERE key=?",(key,)).fetchone()
                if previous and previous[0] != "error": continue
                start=time.perf_counter(); result={**row,"pixel_hash":pixel_hash,"teacher":teacher.identity}; status="error"
                try:
                    svg=validate(extract(teacher.convert(imgpath,row)))
                    preview=render(svg); scores=similarity(original,preview)
                    result.update(svg=svg,svg_hash=digest(svg.encode()),scores=scores)
                    if paraphrase and row.get("label"):
                        result["prompts"]=list(dict.fromkeys([*prompts,f"Create a simple monochrome SVG doodle of {row['label']} on white."]))
                    status="accepted" if scores["foreground_similarity"]>=threshold else "rejected"
                except Exception as e:
                    result["error"]=f"{type(e).__name__}: {e}"
                result["seconds"]=time.perf_counter()-start
                db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?)",(key,json.dumps(result),status)); db.commit()
        # Deduplicate exact rendered inputs and identical canonical outputs before assigning splits.
        records=[(json.loads(r),s) for r,s in db.execute("SELECT row,status FROM jobs ORDER BY key")]
        splits={s:[] for s in ("train","validation","test")}; seen_p=set(); seen_s=set(); duplicate=0
        for row,status in records:
            if status!="accepted": continue
            p,s=row["pixel_hash"],row["svg_hash"]
            if p in seen_p or s in seen_s: duplicate+=1; continue
            seen_p.add(p);seen_s.add(s)
            group=split_for(p)
            for prompt in row["prompts"]:
                splits[group].append({"prompt":prompt,"svg":row["svg"],"group_id":p,"svg_hash":s,"source":row["source"],"license":row["license"],"attribution":row["attribution"],"teacher":row["teacher"],"scores":row["scores"]})
        for name, rows in splits.items(): write_jsonl(dest/f"{name}.jsonl", rows)
        summary={"attempted":len(records),"accepted_before_dedup":sum(s=="accepted" for _,s in records),"rejected":sum(s=="rejected" for _,s in records),"errors":sum(s=="error" for _,s in records),"duplicates":duplicate,"pairs":{k:len(v) for k,v in splits.items()},"policy":json.loads(policy)}
        (dest/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        write_jsonl(dest/"audit.jsonl", ({**r,"status":s} for r,s in records)); return summary
    finally: db.close()

def synthetic(dest: Path, n=100):
    """Original geometric fixtures: useful for CPU smoke tests, not teacher evidence."""
    dest.mkdir(parents=True,exist_ok=True); (dest/"images").mkdir(exist_ok=True); rows=[]
    for i in range(n):
        x=15+i%20*2; y=18+(i//20)*4; r=8+i%9; color=["red","blue","green","purple","orange"][i%5]
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" fill="white"/><circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/></svg>'
        rel=f"images/{i:05}.png"; render(svg).save(dest/rel)
        rows.append({"id":str(i),"image":rel,"reference_svg":svg,"prompts":[f"Draw a {color} circle centered at ({x}, {y}) with radius {r} on a white 100 by 100 canvas."],"source":f"bezierlm:synthetic/{i}","license":"Apache-2.0","attribution":"BézierLM project, original synthetic geometry","rights_reviewed":True})
    write_jsonl(dest/"manifest.jsonl",rows); return len(rows)
