"""Build the native-SVG training set on a CPU: no GPU, no teacher model, no API keys.

Pipeline: pinned sources -> usable names -> balanced selection -> canonical SVG -> fidelity check
-> dedupe -> subject-level splits -> prompts. The same lock file gives the same dataset.
"""
from __future__ import annotations

import collections
import hashlib
import inspect
import json
import random
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import canon, captions, scenes, sources
from . import svg as svg_module
from .canon import canonicalize, write_svg
from .data import read_jsonl, write_jsonl
from .svg import SVGError, render, similarity, validate

LOCK = Path("configs/sources.lock.json")
BENCHMARK = Path("benchmarks/v1.json")
SPLITS = ("train", "validation", "test")
RENDER_SIZE = 128


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def estimate_tokens(svg: str) -> int:
    """Qwen2.5 token count without the tokenizer; training re-checks with the real one."""
    digits = len(re.findall(r"\d", svg))
    other = len(re.findall(r"[a-z]+|[A-Z]|[^\w\s]+|(?<=\d) (?=\d)", re.sub(r"\d+", "0", svg)))
    return digits + other


def _raw_render(svg: str):
    """Render an untouched source icon for comparison, with currentColor shown as black."""
    from io import BytesIO

    import resvg_py
    from PIL import Image
    png = resvg_py.svg_to_bytes(svg_string=svg.replace("currentColor", "#000"), width=RENDER_SIZE, height=RENDER_SIZE,
                                background="white", skip_system_fonts=True)
    return Image.open(BytesIO(bytes(png))).convert("RGB")


def process(job):
    """Worker: canonicalise one candidate and measure it. Returns (candidate, result or reason)."""
    candidate, limits = job
    try:
        svg = canonicalize(candidate["raw"])
        if validate(svg) != svg:
            raise SVGError("canonical form is not stable")
        tokens = estimate_tokens(svg)
        if tokens > limits["max_tokens"]:
            return candidate, "too long"
        image = render(svg, RENDER_SIZE)
        # Darkest channel, not luminance: a yellow star must not look like an empty white page.
        pixels = np.asarray(image, dtype=np.float32).min(axis=2)
        if (pixels < 230).mean() < 0.01:
            return candidate, "nearly blank"
        if candidate.get("check", True):
            score = similarity(_raw_render(candidate["raw"]), image, RENDER_SIZE)["foreground_similarity"]
            if score < limits["min_similarity"]:
                return candidate, "changed by normalisation"
    except (SVGError, ValueError) as e:
        return candidate, re.sub(r":.*", "", str(e))
    # Near-duplicate key: 16x16 average in 5 levels, plus coarse colour.
    key = (pixels.reshape(16, 8, 16, 8).mean(axis=(1, 3)) // 52).astype(np.uint8).tobytes()
    tint = (np.asarray(image, dtype=np.float32).mean(axis=(0, 1)) // 24).astype(np.uint8).tobytes()
    return candidate, {"svg": svg, "tokens": tokens, "look": sha(key.hex() + tint.hex())[:16],
                       "colors": captions.dominant_colors(image) if candidate["style"] in {"color", "emoji"} else []}


def _process_all(candidates, limits, cache: Path, workers, log):
    """Yield (candidate, result) in order, reusing results from earlier builds with identical code."""
    code = "".join(inspect.getsource(part) for part in (canon, svg_module, process, _raw_render, estimate_tokens, captions.dominant_colors))
    path = cache/f"processed-{sha(code + json.dumps(limits, sort_keys=True))[:16]}.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keys = [sha(c["style"] + c["raw"]) for c in candidates]
    todo = [(c, limits) for c, key in zip(candidates, keys) if key not in known]
    log(f"{len(candidates)} candidates after balancing; {len(todo)} to normalise and check")
    if todo:
        with Pool(workers) as pool:
            for i, (c, result) in enumerate(pool.imap(process, todo, chunksize=32), 1):
                known[sha(c["style"] + c["raw"])] = result
                if i % 10000 == 0:
                    log(f"  {i}/{len(todo)}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known), encoding="utf-8")
    return ((c, known[key]) for c, key in zip(candidates, keys))


def _candidates(lock, cache, log):
    """Usable icons, one per (source, concept, style), balanced over subjects and name families."""
    documents = {s["id"]: sources.load_npm(s, cache) for s in lock["icons"]}
    ordinary, parsed = set(), []
    for source in lock["icons"]:
        best = {}
        for name, raw in sources.iconify_svgs(documents[source["id"]]):
            named = captions.parse_name(name, source)
            if named and (named not in best or (len(name), name) < (len(best[named][0]), best[named][0])):
                best[named] = (name, raw)
        for (concept, style), (name, raw) in best.items():
            parsed.append({"source": source["id"], "license": source["license"], "name": name, "concept": concept,
                           "style": style, "root": captions.root_of(concept), "raw": raw})
        if source["id"] in lock["blocklist"]["ordinary_words_from"]:
            ordinary.update(concept for concept, _ in best)
    # "apple" and "target" are brands and also ordinary words; sets without brand icons tell them apart.
    brands = {n.replace("-", " ") for n in sources.load_npm(lock["blocklist"], cache)["icons"]}
    parsed = [c for c in parsed if c["concept"] not in brands or c["concept"] in ordinary]
    log(f"{len(parsed)} usable icon names")
    # Plain "key" before "key minus" or "lock key", so variants cannot crowd out the subject itself.
    parsed.sort(key=lambda c: (len(c["concept"].split()) > len(c["root"].split()), sha(f"{lock['seed']}:{c['source']}:{c['name']}")))
    subjects, families, per_source = collections.Counter(), collections.Counter(), collections.Counter()
    chosen = []
    limits = {s["id"]: s.get("limit", 10**9) for s in lock["icons"]}
    for c in parsed:
        family = c["concept"].split()[0]
        if (subjects[c["root"]] < lock["max_per_subject"] and families[family] < lock["max_per_family"]
                and per_source[c["source"]] < limits[c["source"]]):
            subjects[c["root"]] += 1
            families[family] += 1
            per_source[c["source"]] += 1
            chosen.append(c)
    return chosen


def _doodles(lock, cache):
    q = lock["quickdraw"]
    for word, key, strokes in sources.load_quickdraw(q, cache, q["per_class"]):
        xs, ys = [x for s in strokes for x in s[0]], [y for s in strokes for y in s[1]]
        scale = 176/max(max(xs)-min(xs), max(ys)-min(ys), 1)
        dx, dy = 100 - scale*(max(xs)+min(xs))/2, 100 - scale*(max(ys)+min(ys))/2
        d = "".join("M" + "L".join(f"{x*scale+dx:.0f} {y*scale+dy:.0f}" for x, y in zip(*s)) for s in strokes)
        style = {"fill": "none", "stroke": "#000", "stroke-width": "4", "stroke-linecap": "round", "stroke-linejoin": "round"}
        yield {"source": "quickdraw", "license": q["license"], "name": key, "concept": word.lower(), "style": "doodle",
               "root": captions.root_of(word), "raw": write_svg([("path", {"d": d}, style)]), "check": False}


def _groups(rows):
    """Union rows that share a subject or look alike, so near-duplicates cannot straddle a split."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for row in rows:
        a, b = sorted((find("root:" + row["root"]), find("look:" + row["look"])))
        parent[b] = a
    return [find("root:" + row["root"]) for row in rows]


def _split_of(group: str, seed: int) -> str:
    x = int(sha(f"{seed}:{group}")[:8], 16)/2**32
    return "train" if x < 0.96 else "validation" if x < 0.98 else "test"


def build(out: Path, cache: Path = Path("work/cache"), lock_path: Path = LOCK, benchmark: Path | None = BENCHMARK,
          workers: int | None = None, sample: int | None = None, log=print) -> dict:
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    seed = lock["seed"]
    held_out, reserved = [], set()
    if benchmark and Path(benchmark).exists():
        frozen = json.loads(Path(benchmark).read_text(encoding="utf-8"))
        held_out = [set(subject.split()) for subject in frozen["held_out_subjects"]]
        reserved = {item["reference"] for item in frozen["suites"]["scenes"]}
    candidates = _candidates(lock, cache, log)
    candidates += list(_doodles(lock, cache))
    if sample:
        candidates = candidates[::max(1, len(candidates)//sample)]
    limits = {k: lock[k] for k in ("max_tokens", "min_similarity")}
    rows, rejected = [], collections.Counter()
    seen_svg, seen_look = set(), set()
    for c, result in _process_all(candidates, limits, cache, workers, log):
        if isinstance(result, str):
            rejected[result] += 1
            continue
        key = sha(result["svg"])
        if key in seen_svg or (c["root"], result["look"]) in seen_look:
            rejected["duplicate"] += 1
            continue
        seen_svg.add(key)
        seen_look.add((c["root"], result["look"]))
        rows.append({**{k: c[k] for k in ("source", "license", "name", "concept", "style", "root")}, **result})

    groups = _groups(rows)
    # Subset test: holding out "turtle" must also hold out "sea turtle" and "turtle neck".
    banned = {g for g, row in zip(groups, rows) if any(subject <= set(row["root"].split()) for subject in held_out)}
    splits = {name: [] for name in SPLITS}
    for group, row in zip(groups, rows):
        split = "test" if group in banned else _split_of(group, seed)
        rng = random.Random(sha(f"{seed}:prompt:{row['source']}:{row['name']}"))
        svg, color, colors = row["svg"], None, None
        single = set(re.findall(r'(?:fill|stroke)="(#[0-9a-f]+)"', svg)) == {"#000"}
        if single and row["style"] != "doodle" and rng.random() < 0.35:
            color = rng.choice([c for c in captions.PALETTE if c not in {"black", "white"}])
            svg = svg.replace('"#000"', f'"{captions.PALETTE[color]}"')
        elif row["style"] in {"color", "emoji"} and row["colors"] and rng.random() < 0.4:
            colors = row["colors"]
        prompt = captions.write_prompt(row["concept"], row["style"], rng, color=color, colors=colors)
        splits[split].append({"prompt": prompt, "svg": svg, "group_id": sha(group)[:16], "source": f"{row['source']}:{row['name']}",
                              "license": row["license"], "concept": row["concept"], "style": row["style"], "tokens": row["tokens"]})
    for split, count in sorted(lock["scenes"].items(), reverse=True):  # validation first, so it keeps its scenes
        for i in range(count if not sample else min(count, sample//10)):
            scene = scenes.generate(random.Random(f"{seed}:{split}:{i}"))
            if scene["svg"] in reserved:
                continue
            if split != "train":
                reserved.add(scene["svg"])
            splits[split].append({"prompt": scene["prompt"], "svg": scene["svg"], "group_id": f"scene:{split}:{i}",
                                  "source": f"scene:{split}:{i}", "license": "Apache-2.0", "concept": scene["layout"],
                                  "style": "scene", "tokens": estimate_tokens(scene["svg"])})
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        items.sort(key=lambda r: sha(f"{seed}:order:{r['source']}"))
        write_jsonl(out/f"{name}.jsonl", items)
    (out/"ATTRIBUTION.md").write_text(sources.attribution(lock), encoding="utf-8")
    summary = summarize(out)
    summary.update(rejected=dict(rejected.most_common()), held_out_subjects=len(held_out), lock_sha256=sha(Path(lock_path).read_text(encoding="utf-8")),
                   largest_group=max(collections.Counter(groups).values()), sample=sample)
    (out/"summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    contact_sheet(splits["train"][:120], out/"preview.png")
    return summary


def summarize(folder: Path) -> dict:
    """Counts, token statistics and file hashes of a built dataset."""
    result = {"rows": {}, "sha256": {}, "sources": {}, "styles": {}}
    for name in SPLITS:
        path = folder/f"{name}.jsonl"
        rows = list(read_jsonl(path))
        result["rows"][name] = len(rows)
        result["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == "train":
            tokens = np.array([r["tokens"] for r in rows])
            result["train_tokens"] = {"total": int(tokens.sum()), "median": int(np.median(tokens)),
                                      "p90": int(np.percentile(tokens, 90)), "max": int(tokens.max())}
            result["subjects"] = len({r["group_id"] for r in rows if r["style"] != "scene"})
            result["sources"] = dict(collections.Counter(r["source"].split(":")[0] for r in rows).most_common())
            result["styles"] = dict(collections.Counter(r["style"] for r in rows).most_common())
    return result


def contact_sheet(rows, path: Path, columns: int = 12, size: int = 96, key: str = "svg") -> None:
    """PNG grid for a quick human look at a dataset or a model's outputs."""
    from PIL import Image, ImageDraw
    height = size + 26
    sheet = Image.new("RGB", (columns*(size+6), ((len(rows)-1)//columns + 1)*height), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % columns)*(size+6) + 3, (i//columns)*height + 2
        try:
            sheet.paste(render(row[key] or "", size), (x, y))  # a failed answer has no SVG
        except SVGError:
            draw.rectangle([x, y, x+size, y+size], outline="red")
            draw.text((x+4, y+size//2), "invalid", fill="red")
        text = row["prompt"].encode("ascii", "replace").decode()
        draw.text((x, y+size), text[:16], fill="black")
        draw.text((x, y+size+11), text[16:32], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
