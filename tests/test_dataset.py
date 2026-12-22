import base64
import hashlib
import io
import json
import random
import re
import tarfile

import numpy as np
import pytest

from bezierlm import benchmark, captions, dataset, scenes, sources
from bezierlm.canon import canonicalize, parse_path
from bezierlm.data import read_jsonl
from bezierlm.svg import SVGError, render, similarity, validate

wrap = lambda body, box="0 0 24 24", extra="": f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}"{extra}>{body}</svg>'


@pytest.mark.parametrize("body", [
    '<path d="M4 4h16v16H4z" fill="red"/>',
    '<g fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m5 12 7-7 7 7M12 19V5"/></g>',
    '<g transform="translate(12 12) rotate(45)"><rect x="-6" y="-4" width="12" height="8" rx="2"/></g>',
    '<path d="M12 2a10 10 0 1 0 .01 0z"/>', '<path d="M2 12C2 2 22 2 22 12S12 22 2 12Q5 3 9 9T20 20" fill="none" stroke="#123456"/>',
    '<ellipse cx="12" cy="12" rx="9" ry="4" style="fill:#0af;opacity:.5"/><polygon points="1,1 5,1 3,6"/>',
    '<path transform="scale(1 -1) translate(0 -24)" d="M4 12a8 8 0 0 1 16 0z" fill-rule="evenodd"/>',
    '<path transform="scale(1.5 .8)" d="M3 12a5 5 0 0 1 10 0z"/>',
])
def test_canonical_form_is_stable_and_faithful(body):
    source = wrap(body)
    result = canonicalize(source)
    assert canonicalize(result) == result == validate(result)
    assert not re.search(r"\d\.\d|currentColor|transform|style", result.replace('opacity="0.5"', "").replace("w3.org", ""))
    assert similarity(dataset._raw_render(source), render(result, 128), 128)["foreground_similarity"] > 0.93


def test_ring_does_not_become_a_crescent():
    # Rounding this ring's near-semicircles naively moves the inner circle by about 9 units.
    ring = wrap('<path d="M8 15A7 7 0 1 0 8 1a7 7 0 0 0 0 14m0 1A8 8 0 1 1 8 0a8 8 0 0 1 0 16"/>', "0 0 16 16")
    ink = np.asarray(render(canonicalize(ring), 200).convert("L")) < 128
    left, right = ink[100, :100].sum(), ink[100, 100:].sum()
    assert abs(int(left) - int(right)) <= 3 and 9 <= left <= 16


@pytest.mark.parametrize("body", [
    '<path d="M0 0L1 1" fill="url(#a)"/>', '<image href="x.png"/>', '<text>hi</text>', '<mask id="m"/><rect width="4" height="4"/>',
    '<rect width="4" height="4" filter="url(#f)"/>', '<path d="L1 1"/>', '<path d="M0 0X"/>', '<rect width="4" height="4" fill="none"/>',
    '<path d="M0 0h9" stroke="red" stroke-dasharray="2"/>',
])
def test_unsupported_input_is_refused(body):
    with pytest.raises(SVGError):
        canonicalize(wrap(body))


def test_compact_arc_flags():
    assert parse_path("M0 0a1 1 0 011 1")[1] == ("A", 1.0, 1.0, 0.0, 0, 1, 1.0, 1.0)


def test_names_become_subjects():
    source = {"style": "outline", "suffixes": {"fill": "solid"}}
    assert captions.parse_name("shopping-cart-24-fill", source) == ("shopping cart", "solid")
    assert captions.parse_name("boy-two", source) == ("boy", "outline")
    for unusable in ("google-drive", "flag-france", "h2", "abc-letter-a", "x"):
        assert captions.parse_name(unusable, source) is None
    assert captions.root_of("bell off") == captions.root_of("bells") == "bell"
    assert captions.root_of("arrow up") != captions.root_of("bell")


@pytest.mark.parametrize("phrasing", ["train", "test"])
def test_scenes_pass_their_own_checks_and_fail_when_wrong(phrasing):
    blank = render(wrap('<circle r="1" fill="#fff"/>'), 200)
    wrong_accepted = 0
    for i in range(40):
        scene, other = (scenes.generate(random.Random(f"{phrasing}{n}"), phrasing) for n in (i, i+1000))
        assert canonicalize(scene["svg"]) == scene["svg"]
        assert all(scenes.grade(render(scene["svg"], 200), scene["checks"])), scene["prompt"]
        assert not any(scenes.grade(blank, scene["checks"]))
        wrong_accepted += all(scenes.grade(render(other["svg"], 200), scene["checks"]))
    assert wrong_accepted <= 1


@pytest.fixture
def small_world(tmp_path):
    """A pretend npm registry: two icon sets and a brand list, already in the download cache."""
    cache, names = tmp_path/"cache", ["cat", "dog", "house", "sea-turtle", "turtle", "tree", "lamp", "cup", "acme"]
    (cache/"npm").mkdir(parents=True)

    def package(name, icons):
        data = json.dumps({"width": 24, "height": 24, "icons": icons}).encode()
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("package/icons.json")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        blob = buffer.getvalue()
        (cache/"npm"/f"@t__{name}-1.0.0.tgz").write_bytes(blob)
        return {"id": name, "package": f"@t/{name}", "version": "1.0.0", "style": "solid", "license": "MIT", "title": name, "author": "T",
                "url": "https://example.com", "integrity": "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode()}
    icon = lambda i, k: {"body": f'<path d="M{2+i} {3+k}h{8+i}v{6+k}h-{3+i}z" fill="currentColor"/>'}
    lock = {"seed": 1, "max_tokens": 900, "min_similarity": 0.9, "max_per_subject": 9, "max_per_family": 99,
            "icons": [package(s, {n: icon(i, k) for i, n in enumerate(names)}) for k, s in enumerate(("one", "two"))],
            "blocklist": {**package("brands", {"acme": icon(0, 0)}), "ordinary_words_from": []},
            "quickdraw": {"title": "Q", "author": "G", "url": "u", "license": "CC-BY-4.0", "per_class": 1, "generations": {}},
            "scenes": {"train": 30, "validation": 10}}
    (tmp_path/"lock.json").write_text(json.dumps(lock))
    frozen = scenes.generate(random.Random("1:train:0"))  # pretend a benchmark scene collides with a training scene
    (tmp_path/"bench.json").write_text(json.dumps({"held_out_subjects": ["turtle"], "suites": {"scenes": [{"reference": frozen["svg"]}]}}))
    return tmp_path, lock


def test_build_is_reproducible_and_respects_the_benchmark(small_world):
    root, _ = small_world
    run = lambda name: dataset.build(root/name, root/"cache", root/"lock.json", root/"bench.json", workers=2, log=lambda _: None)
    first, second = run("a"), run("b")
    assert first["sha256"] == second["sha256"] and first["rows"]["train"] > 30
    learned = [r for s in ("train", "validation") for r in read_jsonl(root/"a"/f"{s}.jsonl")]
    assert not any("turtle" in r["prompt"] or "acme" in r["prompt"] for r in learned)
    assert {"turtle", "sea turtle"} <= {r["concept"] for r in read_jsonl(root/"a"/"test.jsonl")}
    reserved = json.loads((root/"bench.json").read_text())["suites"]["scenes"][0]["reference"]
    assert reserved not in {r["svg"] for r in learned}
    assert "@t/one@1.0.0 | MIT" in (root/"a"/"ATTRIBUTION.md").read_text(encoding="utf-8")


def test_tampered_download_is_refused(small_world):
    root, lock = small_world
    with pytest.raises(RuntimeError, match="pinned hash"):
        sources.load_npm({**lock["icons"][0], "integrity": "sha512-AAAA"}, root/"cache")


def test_shipped_benchmark_is_sound():
    frozen = benchmark.load(dataset.BENCHMARK)
    assert {k: len(v) for k, v in frozen["suites"].items()} == {"unseen": 80, "seen": 60, "scenes": 120, "freeform": 40}
    assert frozen["held_out_subjects"] == sorted(i["subject"] for i in frozen["suites"]["unseen"])
    for item in frozen["suites"]["unseen"] + frozen["suites"]["seen"] + frozen["suites"]["scenes"]:
        assert validate(item["reference"]) == item["reference"]
    texts = [i["text"] for i in frozen["suites"]["unseen"]]
    assert len(set(texts)) == len(texts)
