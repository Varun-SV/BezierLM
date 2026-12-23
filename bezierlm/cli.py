"""Command line. ``bezierlm cycle`` is the one that matters; the rest are its parts."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .data import QUICKDRAW, build, import_quickdraw, kaggle_fetch, synthetic
from .svg import extract, render, validate


def _parser():
    p = argparse.ArgumentParser(prog="bezierlm", description="Train and release small text-to-SVG models")
    sub = p.add_subparsers(dest="command", required=True)

    q = sub.add_parser("doctor", help="check whether this machine is ready to train")
    q.add_argument("--data", type=Path, default=Path("work/v1"))
    q.add_argument("--base")

    q = sub.add_parser("dataset", help="build the native-SVG dataset on the CPU")
    actions = q.add_subparsers(dest="action", required=True)
    a = actions.add_parser("build")
    a.add_argument("--out", type=Path, default=Path("work/v1"))
    a.add_argument("--cache", type=Path, default=Path("work/cache"))
    a.add_argument("--workers", type=int)
    a.add_argument("--sample", type=int, help="build a small subset for a quick test")
    actions.add_parser("lock", help="move configs/sources.lock.json to the latest upstream releases")

    q = sub.add_parser("cycle", help="train, evaluate, compare with the champion, record")
    q.add_argument("--config", type=Path, required=True)
    q.add_argument("--name", help="run name; default: the config's file name")
    q.add_argument("--data", type=Path, default=Path("work/v1"))
    q.add_argument("--outputs", type=Path, default=Path("outputs"))
    q.add_argument("--max-hours", type=float, help="save and stop training after this long; repeat the command to continue")
    q.add_argument("--batch-size", type=int, default=16, help="prompts generated at once during evaluation")
    q.add_argument("--gpu", help="which GPU to use, for example 1")

    q = sub.add_parser("train", help="only the training step of a cycle")
    q.add_argument("--config", type=Path, required=True)
    q.add_argument("--data", type=Path, default=Path("work/v1"))
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--max-hours", type=float)
    q.add_argument("--gpu")

    q = sub.add_parser("evaluate", help="score a base model or a run on the frozen benchmark")
    q.add_argument("--base", help="Hugging Face model name; default: the one the run was trained from")
    q.add_argument("--run", type=Path, help="folder of a finished run, for example outputs/v1-qwen")
    q.add_argument("--reference", action="store_true", help="score the benchmark's own drawings (the practical ceiling)")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--benchmark", type=Path, default=Path("benchmarks/v1.json"))
    q.add_argument("--batch-size", type=int, default=16)
    q.add_argument("--gpu")

    q = sub.add_parser("generate", help="draw one prompt")
    q.add_argument("prompt")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--gpu")

    q = sub.add_parser("merge", help="write base plus adapter as one standalone model")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)

    q = sub.add_parser("publish", help="upload the champion to the Hugging Face Hub (private by default)")
    q.add_argument("--repo", required=True, help="for example your-name/BezierLM-1.5B")
    q.add_argument("--public", action="store_true")
    q.add_argument("--reviewed", action="store_true", help="you looked at the contact sheets")
    q.add_argument("--merged", action="store_true", help="upload a standalone model instead of the adapter")
    q.add_argument("--dry-run", action="store_true")

    q = sub.add_parser("validate", help="check an SVG file against the safe subset")
    q.add_argument("svg", type=Path)
    q.add_argument("--preview", type=Path)

    # Optional later stage: raster images traced by a teacher model. Needs a GPU.
    q = sub.add_parser("fetch-kaggle")
    q.add_argument("--handle", default=QUICKDRAW)
    q.add_argument("--file")
    q.add_argument("--output", type=Path, default=Path("work/kaggle-path.txt"))
    q = sub.add_parser("import-quickdraw")
    q.add_argument("source", type=Path)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--limit", type=int, default=100)
    q.add_argument("--per-class", type=int, default=20)
    q.add_argument("--confirm-rights", action="store_true", help="attest review of source rights, terms and actual contents")
    q = sub.add_parser("synthetic")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--count", type=int, default=100)
    q = sub.add_parser("build", help="convert raster manifests with a teacher")
    q.add_argument("manifests", nargs="+", type=Path)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--teacher", choices=["unlimited", "fixture"], default="unlimited")
    q.add_argument("--revision", default="")
    q.add_argument("--trust-teacher-code", action="store_true")
    q.add_argument("--max-tokens", type=int, default=4096)
    q.add_argument("--limit", type=int, default=100)
    q.add_argument("--threshold", type=float, default=.55)
    q.add_argument("--paraphrase", action="store_true")
    return p


def _run_model(run: Path):
    from .model import Student
    record = json.loads((run/"run.json").read_text(encoding="utf-8"))
    return Student(record["config"]["base"], record["resolved_revision"], run/"adapter")


def _dispatch(a):
    if a.command == "doctor":
        from .doctor import check
        return check(a.data, a.base)
    if a.command == "dataset":
        from . import dataset, sources
        if a.action == "build":
            return dataset.build(a.out, a.cache, workers=a.workers, sample=a.sample)
        lock = sources.relock(json.loads(dataset.LOCK.read_text(encoding="utf-8")))
        dataset.LOCK.write_text(json.dumps(lock, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"locked": len(lock["icons"]), "file": str(dataset.LOCK)}
    if a.command == "cycle":
        from .cycle import cycle
        return cycle(a.config, a.name, a.data, a.outputs, max_hours=a.max_hours, batch_size=a.batch_size)
    if a.command == "train":
        from .model import train
        result = train(a.data, a.out, json.loads(a.config.read_text(encoding="utf-8")), a.max_hours)
        return {k: v for k, v in result.items() if k != "history"}
    if a.command == "evaluate":
        from . import benchmark
        from .evaluate import ReferenceStudent, SiglipScorer, evaluate
        from .model import BASE, Student
        frozen = benchmark.load(a.benchmark)
        student = ReferenceStudent(frozen) if a.reference else _run_model(a.run) if a.run else Student(a.base or BASE)
        return evaluate(student, frozen, a.out, SiglipScorer(), batch_size=a.batch_size, label=str(a.run or a.base or "reference"))
    if a.command == "generate":
        from .evaluate import usable
        svg = usable(_run_model(a.run).generate(a.prompt))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(svg, encoding="utf-8")
        return {"svg": str(a.out)}
    if a.command == "merge":
        from .model import merge
        return {"model": str(merge(a.run, a.out))}
    if a.command == "publish":
        from .cycle import publish
        return publish(a.repo, public=a.public, reviewed=a.reviewed, merged=a.merged, dry_run=a.dry_run)
    if a.command == "validate":
        svg = validate(extract(a.svg.read_text(encoding="utf-8")))
        image = render(svg)
        if a.preview:
            a.preview.parent.mkdir(parents=True, exist_ok=True)
            image.save(a.preview)
        return {"valid": True, "bytes": len(svg.encode())}
    if a.command == "fetch-kaggle":
        return str(kaggle_fetch(a.handle, a.file, a.output))
    if a.command == "import-quickdraw":
        return {"images": import_quickdraw(a.source, a.out, a.limit, a.per_class, rights_reviewed=a.confirm_rights)}
    if a.command == "synthetic":
        return {"images": synthetic(a.out, a.count)}
    from .teacher import FixtureTeacher, UnlimitedSVG
    teacher = FixtureTeacher() if a.teacher == "fixture" else UnlimitedSVG(a.revision, a.max_tokens, trust_remote_code=a.trust_teacher_code)
    return build(a.manifests, a.out, teacher, threshold=a.threshold, max_items=a.limit, paraphrase=a.paraphrase)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = _parser().parse_args(argv)
    if getattr(a, "gpu", None):
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu  # must be set before torch is imported
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    result = _dispatch(a)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not (a.command == "doctor" and not result["ready"]) else 1


if __name__ == "__main__":
    sys.exit(main())
