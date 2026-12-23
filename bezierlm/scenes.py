"""Synthetic scenes with exact captions, and a checker that grades a rendering against them.

Icon names never say "two red circles left of a blue square", and CLIP-style scores are close to
chance on counts and spatial relations. So colour, count and layout are taught with generated
scenes whose captions are true by construction, and tested by measuring pixels.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .canon import CANVAS, canonicalize, write_svg
from .captions import PALETTE

COLORS = [c for c in PALETTE if c not in {"white", "gray", "navy", "teal"}]  # easy to tell apart
SHAPES = ["circle", "square", "triangle", "star", "diamond", "hexagon", "heart", "rectangle"]
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
SIZES = {"small": 18, "medium": 28, "large": 42}


def _polygon(points) -> dict:
    return {"d": "M" + "L".join(f"{round(x)} {round(y)}" for x, y in points) + "Z"}


def shape(kind: str, cx: float, cy: float, r: float) -> tuple[str, dict]:
    """Canonical element for a shape whose half-size is about r."""
    ring = lambda n, radius, turn=-90: [(cx + radius(i)*math.cos(math.radians(turn + 360*i/n)),
                                         cy + radius(i)*math.sin(math.radians(turn + 360*i/n))) for i in range(n)]
    cx, cy, r = round(cx), round(cy), round(r)
    if kind == "circle":
        return "circle", {"cx": str(cx), "cy": str(cy), "r": str(r)}
    if kind in {"square", "rectangle"}:
        h = r if kind == "square" else round(r*0.55)
        return "rect", {"x": str(cx-r), "y": str(cy-h), "width": str(2*r), "height": str(2*h)}
    if kind == "triangle":
        return "path", _polygon([(cx, cy-r), (cx+r, cy+r), (cx-r, cy+r)])
    if kind == "diamond":
        return "path", _polygon(ring(4, lambda i: r))
    if kind == "hexagon":
        return "path", _polygon(ring(6, lambda i: r, 0))
    if kind == "star":
        return "path", _polygon(ring(10, lambda i: r if i % 2 == 0 else r*0.42))
    if kind == "heart":
        k = lambda f: round(r*f)
        return "path", {"d": f"M{cx} {cy+r}C{cx-k(1.5)} {cy} {cx-k(.9)} {cy-k(1.2)} {cx} {cy-k(.4)}"
                             f"C{cx+k(.9)} {cy-k(1.2)} {cx+k(1.5)} {cy} {cx} {cy+r}Z"}
    raise ValueError(kind)


def _draw(objects) -> str:
    shapes = []
    for kind, color, cx, cy, r in objects:
        tag, geometry = shape(kind, cx, cy, r)
        shapes.append((tag, geometry, {"fill": PALETTE[color]}))
    return canonicalize(write_svg(shapes))


def _noun(kind, count=1):
    return kind if count == 1 else kind + "s"


def generate(rng: random.Random, phrasing: str = "train") -> dict:
    """Return {"prompt", "svg", "checks"}. ``phrasing`` keeps benchmark wording out of training."""
    test = phrasing == "test"
    layout = rng.choice(["single", "row", "beside", "stack", "inside", "groups"])
    c1, c2 = rng.sample(COLORS, 2)
    s1, s2 = rng.choice(SHAPES), rng.choice(SHAPES)
    jitter = lambda v=6: rng.randint(-v, v)
    pick = lambda train, held_out: rng.choice(held_out if test else train)

    if layout == "single":
        size = rng.choice(list(SIZES))
        r = SIZES[size]*1.5
        prompt = pick(["A {z} {c} {s} in the center of a white canvas", "Draw a {z} {c} {s}.", "{z} {c} {s} centered on white"],
                      ["Please make one {z} {s}, coloured {c}, in the middle."]).format(z=size, c=c1, s=s1)
        objects = [(s1, c1, 100, 100, r)]
        checks = [{"type": "count", "color": c1, "shape": s1, "count": 1}, {"type": "place", "color": c1, "at": [100, 100]}]
    elif layout == "row":
        n, vertical = rng.randint(2, 5), rng.random() < 0.3
        r = min(30, 80/n)
        spots = [200*(i+0.5)/n for i in range(n)]
        cross = 100 + jitter()
        objects = [(s1, c1, cross if vertical else p, p if vertical else cross, r) for p in spots]
        line = "column" if vertical else "row"
        prompt = pick(["{n} {c} {s} in a {l}", "Draw {n} {c} {s} arranged in a {l}.", "A {l} of {n} {c} {s}"],
                      ["Line up {n} {s} in a single {l}, all of them {c}."]
                      ).format(n=NUMBERS[n], c=c1, s=_noun(s1, n), l=line)
        checks = [{"type": "count", "color": c1, "shape": s1, "count": n},
                  {"type": "aligned", "color": c1, "axis": "vertical" if vertical else "horizontal"}]
    elif layout in {"beside", "stack"}:
        r1, r2 = rng.randint(26, 38), rng.randint(26, 38)
        if layout == "beside":
            objects = [(s1, c1, 52 + jitter(), 100 + jitter(), r1), (s2, c2, 148 + jitter(), 100 + jitter(), r2)]
            relation, words = "left of", pick(["to the left of", "on the left side of"], ["immediately left of"])
        else:
            objects = [(s1, c1, 100 + jitter(), 52 + jitter(), r1), (s2, c2, 100 + jitter(), 148 + jitter(), r2)]
            relation, words = "above", pick(["above", "on top of", "over"], ["directly higher up than"])
        prompt = pick(["A {c1} {s1} {w} a {c2} {s2}", "Draw a {c1} {s1} {w} a {c2} {s2}."],
                      ["I need a {c1} {s1} placed {w} a {c2} {s2}."]).format(c1=c1, s1=s1, w=words, c2=c2, s2=s2)
        checks = [{"type": "count", "color": c1, "shape": s1, "count": 1}, {"type": "count", "color": c2, "shape": s2, "count": 1},
                  {"type": "relation", "a": c1, "b": c2, "is": relation}]
    elif layout == "inside":
        s2 = rng.choice(["circle", "square", "hexagon"])
        objects = [(s2, c2, 100, 100, rng.randint(68, 84)), (s1, c1, 100 + jitter(4), 100 + jitter(4), rng.randint(24, 34))]
        prompt = pick(["A {c1} {s1} inside a {c2} {s2}", "A large {c2} {s2} with a small {c1} {s1} in the middle"],
                      ["Put a {c1} {s1} within a bigger {c2} {s2}."]).format(c1=c1, s1=s1, c2=c2, s2=s2)
        checks = [{"type": "count", "color": c1, "shape": s1, "count": 1}, {"type": "count", "color": c2, "shape": s2, "count": 1},
                  {"type": "relation", "a": c1, "b": c2, "is": "inside"}]
    else:
        n1, n2 = rng.randint(1, 4), rng.randint(1, 4)
        r = 18
        place = lambda n, y, k, c: [(k, c, 200*(i+0.5)/n, y + jitter(3), r) for i in range(n)]
        objects = place(n1, 55, s1, c1) + place(n2, 145, s2, c2)
        a = f"{NUMBERS[n1]} {c1} {_noun(s1, n1)}"
        b = f"{NUMBERS[n2]} {c2} {_noun(s2, n2)}"
        prompt = pick(["{a} above {b}", "{a} in the top half and {b} in the bottom half", "Draw {a} with {b} below."],
                      ["The upper part shows {a}; the lower part shows {b}."]).format(a=a, b=b)
        checks = [{"type": "count", "color": c1, "shape": s1, "count": n1}, {"type": "count", "color": c2, "shape": s2, "count": n2},
                  {"type": "relation", "a": c1, "b": c2, "is": "above"}]
    prompt = prompt[0].upper() + prompt[1:]
    for wrong, right in ((" a orange", " an orange"), ("A orange", "An orange")):
        prompt = prompt.replace(wrong, right)
    return {"prompt": prompt, "svg": _draw(objects), "checks": checks, "layout": layout}

# --------------------------------------------------------------------------- grading


def _color_masks(pixels, tolerance=70):
    """Assign every pixel to its nearest palette colour; pixels far from all of them stay unassigned."""
    palette = np.array([[int(h, 16)*17 for h in v[1:]] for v in PALETTE.values()], dtype=np.float32)
    flat = pixels.reshape(-1, 3)
    # |p - c|^2 = |p|^2 - 2 p.c + |c|^2 needs one matrix product instead of a large broadcast.
    distance = (flat**2).sum(1)[:, None] - 2*flat @ palette.T + (palette**2).sum(1)[None]
    nearest = distance.argmin(1)
    nearest[distance.min(1) > tolerance**2] = -1
    nearest = nearest.reshape(pixels.shape[:2])
    return {name: nearest == i for i, name in enumerate(PALETTE)}


def _components(mask):
    from scipy import ndimage
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    found = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        part = labels[box] == index
        if part.sum() >= 0.002*mask.size:  # ignore anti-aliasing crumbs
            found.append((box, ndimage.binary_fill_holes(part)))
    return found


def _looks_like(part, kind) -> bool:
    """Compare a filled component with each ideal shape stretched to the same box; best match wins."""
    from PIL import Image

    from .svg import render
    size = 48
    got = np.asarray(Image.fromarray(part.astype(np.uint8)*255).resize((size, size))) > 127
    ratio = part.shape[1]/part.shape[0]
    scores = {}
    for candidate in SHAPES:
        if candidate not in _TEMPLATES:
            full = np.asarray(render(write_svg([(*shape(candidate, 100, 100, 80), {"fill": "#000"})]), 128).convert("L")) < 128
            ys, xs = np.where(full)
            crop = full[ys.min():ys.max()+1, xs.min():xs.max()+1]
            ideal = np.asarray(Image.fromarray(crop.astype(np.uint8)*255).resize((size, size))) > 127
            _TEMPLATES[candidate] = (ideal, crop.shape[1]/crop.shape[0])
        ideal, ideal_ratio = _TEMPLATES[candidate]
        scores[candidate] = (got & ideal).sum()/(got | ideal).sum() - 0.4*abs(math.log(ratio/ideal_ratio))
    return scores[kind] >= max(scores.values()) - 0.03


_TEMPLATES: dict = {}


def grade(image, checks: list[dict]) -> list[bool]:
    """Evaluate each check on a rendered image. The checks are the ones made by generate()."""
    pixels = np.asarray(image.convert("RGB").resize((CANVAS, CANVAS)), dtype=np.float32)
    masks, parts = _color_masks(pixels), {}

    def found(color):
        if color not in parts:
            parts[color] = _components(masks[color])
        return parts[color]

    def bounds(color):
        boxes = [box for box, _ in found(color)]
        if not boxes:
            return None
        return (min(b[1].start for b in boxes), min(b[0].start for b in boxes),
                max(b[1].stop for b in boxes), max(b[0].stop for b in boxes))

    results = []
    for check in checks:
        ok = False
        if check["type"] == "count":
            shapes = found(check["color"])
            ok = len(shapes) == check["count"] and all(_looks_like(part, check["shape"]) for _, part in shapes)
        elif check["type"] == "place" and (b := bounds(check["color"])):
            ok = math.dist(((b[0]+b[2])/2, (b[1]+b[3])/2), check["at"]) <= 25
        elif check["type"] == "aligned" and len(found(check["color"])) > 1:
            axis = 0 if check["axis"] == "horizontal" else 1
            centers = [(box[axis].start + box[axis].stop)/2 for box, _ in found(check["color"])]
            ok = max(centers) - min(centers) <= 20
        elif check["type"] == "relation" and (a := bounds(check["a"])) and (b := bounds(check["b"])):
            ax, ay, bx, by = (a[0]+a[2])/2, (a[1]+a[3])/2, (b[0]+b[2])/2, (b[1]+b[3])/2
            if check["is"] == "inside":
                ok = b[0] <= a[0] and b[1] <= a[1] and a[2] <= b[2] and a[3] <= b[3]
            elif check["is"] == "left of":
                ok = ax < bx - 10 and abs(ax-bx) > abs(ay-by)
            else:
                ok = ay < by - 10 and abs(ay-by) > abs(ax-bx)*0.5
        results.append(bool(ok))
    return results

