"""Rewrite any supported SVG into one compact, predictable form.

Every training target uses the same conventions, so the model spends its capacity on
shape rather than on formatting quirks of 30 different icon teams:

* one 200x200 canvas, absolute commands, integer coordinates;
* transforms, inheritance and ``style=""`` resolved away;
* 12-bit colours (``#rgb``), one attribute order, shared style hoisted to one ``<g>``.

Absolute commands with integer coordinates on a 200x200 canvas is the representation
that did best in the IntroSVG ablation; see research/BASE_MODEL.md.
Anything outside the subset raises SVGError: we skip a file rather than guess at it.
"""
from __future__ import annotations

import math
import re

from defusedxml import ElementTree as ET
from PIL import ImageColor

from .svg import SVGError

CANVAS = 200
HEADER = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS} {CANVAS}">'
SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
CONTAINERS = {"svg", "g"}
IGNORED = {"title", "desc", "metadata"}
# Presentation properties we understand, with their SVG initial values.
INHERITED = {
    "fill": "black", "fill-rule": "nonzero", "fill-opacity": "1", "stroke": "none",
    "stroke-width": "1", "stroke-opacity": "1", "stroke-linecap": "butt", "stroke-linejoin": "miter",
}
# Present in many icon files, but without visible effect on the subset we accept.
HARMLESS = {"clip-rule", "stroke-miterlimit", "color", "id", "class", "version", "enable-background", "overflow",
            "xmlns", "width", "height", "viewBox", "preserveAspectRatio", "role", "focusable", "vector-effect",
            "paint-order", "stroke-dashoffset", "font-family", "font-size", "font-weight", "text-anchor", "letter-spacing"}
GEOMETRY = {"d", "points", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "width", "height"}

# --------------------------------------------------------------------------- numbers and matrices

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _floats(text: str) -> list[float]:
    return [float(n) for n in _NUM.findall(text)]


def _length(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    match = re.fullmatch(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?:px)?\s*", value)
    if not match:
        raise SVGError(f"unsupported length: {value}")
    return float(match.group(1))


def _mul(m, n):
    a, b, c, d, e, f = m
    g, h, i, j, k, l = n
    return (a*g + c*h, b*g + d*h, a*i + c*j, b*i + d*j, a*k + c*l + e, b*k + d*l + f)


def _apply(m, x, y):
    return m[0]*x + m[2]*y + m[4], m[1]*x + m[3]*y + m[5]


def parse_transform(text: str | None):
    matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    for name, body in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", text or ""):
        v = _floats(body)
        if name == "matrix" and len(v) == 6:
            step = tuple(v)
        elif name == "translate" and v:
            step = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale" and v:
            step = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate" and len(v) in (1, 3):
            t = math.radians(v[0])
            step = (math.cos(t), math.sin(t), -math.sin(t), math.cos(t), 0, 0)
            if len(v) == 3:
                step = _mul(_mul((1, 0, 0, 1, v[1], v[2]), step), (1, 0, 0, 1, -v[1], -v[2]))
        elif name == "skewX" and len(v) == 1:
            step = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY" and len(v) == 1:
            step = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            raise SVGError(f"unsupported transform: {name}")
        matrix = _mul(matrix, step)
    return matrix


def _similarity(m):
    """Return (scale, rotation in degrees, mirrored), or None for skewed/non-uniform matrices."""
    a, b, c, d = m[:4]
    sx, sy = math.hypot(a, b), math.hypot(c, d)
    if sx < 1e-9 or abs(sx - sy) > 1e-3*sx or abs(a*c + b*d) > 1e-3*sx*sy:
        return None
    return sx, math.degrees(math.atan2(b, a)), a*d - b*c < 0

# --------------------------------------------------------------------------- path data


_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}


def parse_path(d: str) -> list[tuple]:
    """Parse path data to absolute M/L/C/Q/A/Z tuples (shorthands H V S T are expanded)."""
    pos, out, command = 0, [], None
    x = y = sx = sy = 0.0
    control = None  # reflected control point source for S/T: (kind, cx, cy)

    def skip():
        nonlocal pos
        while pos < len(d) and d[pos] in " ,\t\r\n":
            pos += 1

    def number():
        nonlocal pos
        skip()
        match = _NUM.match(d, pos)
        if not match:
            raise SVGError("malformed path data")
        pos = match.end()
        return float(match.group())

    def flag():
        nonlocal pos
        skip()
        if pos >= len(d) or d[pos] not in "01":
            raise SVGError("malformed arc flag")
        pos += 1
        return int(d[pos-1])

    while True:
        skip()
        if pos >= len(d):
            return out
        if d[pos].isalpha():
            command = d[pos]
            pos += 1
            if command.upper() not in _ARGS:
                raise SVGError(f"unknown path command: {command}")
        elif command is None or command in "zZ":
            raise SVGError("malformed path data")
        if not out and command not in "mM":
            raise SVGError("path must start with a moveto")
        kind, relative = command.upper(), command.islower()
        ox, oy = (x, y) if relative else (0.0, 0.0)
        if kind == "Z":
            out.append(("Z",))
            x, y, control = sx, sy, None
            continue
        if kind == "A":
            rx, ry, rotation = number(), number(), number()
            large, sweep = flag(), flag()
            nx, ny = number() + ox, number() + oy
            out.append(("A", abs(rx), abs(ry), rotation, large, sweep, nx, ny) if rx and ry else ("L", nx, ny))
            x, y, control = nx, ny, None
            continue
        v = [number() for _ in range(_ARGS[kind])]
        if kind == "H":
            x, control = v[0] + ox, None
            out.append(("L", x, y))
            continue
        if kind == "V":
            y, control = v[0] + oy, None
            out.append(("L", x, y))
            continue
        p = [n + (ox if i % 2 == 0 else oy) for i, n in enumerate(v)]
        if kind == "M":
            x, y = sx, sy = p
            out.append(("M", x, y))
            command, control = ("l" if relative else "L"), None
            continue
        if kind == "S":
            c1 = (2*x - control[1], 2*y - control[2]) if control and control[0] == "C" else (x, y)
            p, kind = [*c1, *p], "C"
        elif kind == "T":
            c1 = (2*x - control[1], 2*y - control[2]) if control and control[0] == "Q" else (x, y)
            p, kind = [*c1, *p], "Q"
        out.append((kind, *p))
        control = (kind, p[-4], p[-3]) if kind in "CQ" else None
        x, y = p[-2:]


def _arc_center(x1, y1, rx, ry, rotation, large, sweep, x2, y2):
    """Endpoint-to-centre conversion (SVG 1.1 appendix F.6): point function, start and sweep angles."""
    phi = math.radians(rotation)
    cos, sin = math.cos(phi), math.sin(phi)
    dx, dy = (x1-x2)/2, (y1-y2)/2
    xp, yp = cos*dx + sin*dy, -sin*dx + cos*dy
    grow = (xp/rx)**2 + (yp/ry)**2
    if grow > 1:
        rx, ry = rx*math.sqrt(grow), ry*math.sqrt(grow)
    denominator = (rx*yp)**2 + (ry*xp)**2
    factor = math.sqrt(max(0.0, (rx*ry)**2 - denominator)/denominator) * (-1 if large == sweep else 1)
    cxp, cyp = factor*rx*yp/ry, -factor*ry*xp/rx
    cx, cy = cos*cxp - sin*cyp + (x1+x2)/2, sin*cxp + cos*cyp + (y1+y2)/2
    start = math.atan2((yp-cyp)/ry, (xp-cxp)/rx)
    delta = math.atan2((-yp-cyp)/ry, (-xp-cxp)/rx) - start
    if sweep and delta < 0:
        delta += 2*math.pi
    elif not sweep and delta > 0:
        delta -= 2*math.pi

    def point(u, v):
        return cx + cos*rx*u - sin*ry*v, cy + sin*rx*u + cos*ry*v
    return point, start, delta


def _arc_to_cubics(x1, y1, rx, ry, rotation, large, sweep, x2, y2):
    if (x1, y1) == (x2, y2):
        return []
    point, start, delta = _arc_center(x1, y1, rx, ry, rotation, large, sweep, x2, y2)
    count = max(1, math.ceil(abs(delta)/(math.pi/2) - 1e-9))
    step = delta/count
    k = 4/3*math.tan(step/4)
    result = []
    for i in range(count):
        t0, t1 = start + i*step, start + (i+1)*step
        c0, s0, c1, s1 = math.cos(t0), math.sin(t0), math.cos(t1), math.sin(t1)
        result.append(("C", *point(c0 - k*s0, s0 + k*c0), *point(c1 + k*s1, s1 - k*c1), *point(c1, s1)))
    return result


def _grid_arc(x, y, arc, depth=0):
    """Fit an arc to the integer grid without letting its centre wander.

    Rounding the ends of a near-semicircle by half a pixel can move its centre by sqrt(r)
    pixels, which turns rings into crescents. Pick the integer radius that best preserves
    the curve, and split the arc in two when no radius does.
    """
    _, rx, ry, rotation, large, sweep, nx, ny = arc
    if (x, y) == (nx, ny):
        return []
    if min(rx, ry) > 5*CANVAS:
        return [("L", nx, ny)]
    point, start, delta = _arc_center(x, y, *arc[1:])
    samples = (0.25, 0.5, 0.75)
    truth = [point(math.cos(start + delta*t), math.sin(start + delta*t)) for t in samples]
    a, b = (_round(x), _round(y)), (_round(nx), _round(ny))
    best, error = None, math.inf
    if a != b:
        for change in (0, -1, 1):
            r1, r2 = max(1, _round(rx) + change), max(1, _round(ry) + change)
            candidate = ("A", r1, r2, _round(rotation) % 180 if r1 != r2 else 0, large, sweep, *b)
            p, s, d = _arc_center(*a, *candidate[1:])
            worst = max(math.dist(q, p(math.cos(s + d*t), math.sin(s + d*t))) for q, t in zip(truth, samples))
            if worst < error - 1e-9:
                best, error = candidate, worst
    if error <= 1 or depth == 3 or abs(delta)*max(rx, ry) < 4:
        return [best] if best else [("L", nx, ny)]
    halves = int(abs(delta)/2 > math.pi)
    mx, my = truth[1]
    return (_grid_arc(x, y, ("A", rx, ry, rotation, halves, sweep, mx, my), depth+1)
            + _grid_arc(mx, my, ("A", rx, ry, rotation, halves, sweep, nx, ny), depth+1))


def _fit_arcs(segments):
    out, x, y, start = [], 0.0, 0.0, (0.0, 0.0)
    for s in segments:
        out.extend(_grid_arc(x, y, s) if s[0] == "A" else [s])
        if s[0] == "Z":
            x, y = start
        else:
            x, y = s[-2:]
            if s[0] == "M":
                start = (x, y)
    return out


def _transform_path(segments, m):
    similar = _similarity(m)
    out, x, y, start = [], 0.0, 0.0, (0.0, 0.0)
    for s in segments:
        kind = s[0]
        if kind == "Z":
            out.append(s)
            x, y = start
            continue
        if kind == "A":
            _, rx, ry, rotation, large, sweep, nx, ny = s
            if similar:
                scale, angle, mirrored = similar
                turned = angle - rotation if mirrored else angle + rotation
                out.append(("A", rx*scale, ry*scale, 0.0 if abs(rx-ry) < 1e-6 else turned % 180, large,
                            sweep ^ mirrored, *_apply(m, nx, ny)))
            else:
                for c in _arc_to_cubics(x, y, *s[1:]):
                    out.append(("C", *_apply(m, *c[1:3]), *_apply(m, *c[3:5]), *_apply(m, *c[5:7])))
            x, y = nx, ny
            continue
        points = [_apply(m, s[i], s[i+1]) for i in range(1, len(s), 2)]
        out.append((kind, *(v for p in points for v in p)))
        x, y = s[-2:]
        if kind == "M":
            start = (x, y)
    return out


def _round(value: float) -> int:
    if not math.isfinite(value) or abs(value) > 10*CANVAS:
        raise SVGError("coordinates far outside the canvas")
    return math.floor(value + 0.5)


def _is_straight(x, y, p, tolerance=0.75):
    """True when every control point of a rounded curve sits on the chord, between its ends."""
    ex, ey = p[-2] - x, p[-1] - y
    length = math.hypot(ex, ey)
    if length == 0:
        return all((p[i], p[i+1]) == (x, y) for i in range(0, len(p), 2))
    for i in range(0, len(p)-2, 2):
        px, py = p[i] - x, p[i+1] - y
        along = (px*ex + py*ey)/length
        if abs(px*ey - py*ex)/length > tolerance or not -tolerance <= along <= length + tolerance:
            return False
    return True


def format_path(segments) -> str:
    """Emit rounded, compact path data; segments that vanish on the grid are dropped."""
    out: list[tuple[str, list[int]]] = []
    x = y = 0
    start = (0, 0)
    for s in _fit_arcs(segments):
        kind = s[0]
        if kind == "Z":
            if out and out[-1][0] not in "ZM":
                out.append(("Z", []))
            x, y = start
            continue
        if kind == "A":  # already on the grid, see _fit_arcs
            out.append(("A", [int(v) for v in s[1:]]))
            x, y = out[-1][1][-2:]
            continue
        p = [_round(v) for v in s[1:]]
        if kind == "M":
            if out and out[-1][0] == "M":
                out.pop()
            out.append(("M", p))
            x, y = start = tuple(p)
            continue
        if kind in "CQ" and _is_straight(x, y, p):
            kind, p = "L", p[-2:]
        if kind == "L":
            if tuple(p) == (x, y):
                # A zero-length stroke is how icon sets draw round dots; keep those.
                if out and out[-1][0] == "M":
                    out.append(("L", p))
                continue
            if p[1] == y:
                out.append(("H", [p[0]]))
            elif p[0] == x:
                out.append(("V", [p[1]]))
            else:
                out.append(("L", p))
        else:
            out.append((kind, p))
        x, y = p[-2:]
    while out and out[-1][0] == "M":
        out.pop()
    text, previous = [], ""
    for kind, args in out:
        # "M" is always spelled out; other repeated commands reuse the previous letter.
        joined = " ".join(map(str, args))
        text.append(f" {joined}" if kind == previous and kind not in "MZ" else kind + joined)
        previous = kind
    return "".join(text)

# --------------------------------------------------------------------------- colours and style


def parse_color(value: str, current: str = "#000") -> tuple[str, float] | None:
    """Return (12-bit hex, alpha), or None for ``none``."""
    v = value.strip().lower()
    if v in {"none", "transparent"}:
        return None
    if v in {"currentcolor", "inherit", "context-fill", "context-stroke"}:
        return current, 1.0
    if "url(" in v or "var(" in v:
        raise SVGError("paint servers and variables are not supported")
    try:
        rgba = ImageColor.getcolor(v, "RGBA")
    except ValueError as e:
        raise SVGError(f"unsupported colour: {value}") from e
    return "#" + "".join(f"{round(c/17):x}" for c in rgba[:3]), rgba[3]/255


def _declared(element) -> dict[str, str]:
    declared = {k.rsplit("}", 1)[-1]: v for k, v in element.attrib.items()}
    for item in declared.pop("style", "").split(";"):
        key, _, value = item.partition(":")
        if value:
            declared[key.strip()] = value.strip()
    return declared


def _opacity(value: str) -> float:
    v = value.strip()
    return max(0.0, min(1.0, float(v[:-1])/100 if v.endswith("%") else float(v)))


def _style(state: dict, scale: float) -> dict[str, str] | None:
    """Turn resolved properties into minimal canonical attributes; None if nothing is painted."""
    alpha = state["opacity"]
    fill, stroke = parse_color(state["fill"]), parse_color(state["stroke"])
    fill_alpha = round((fill[1]*_opacity(state["fill-opacity"])*alpha if fill else 0) + 1e-9, 1)
    stroke_alpha = round((stroke[1]*_opacity(state["stroke-opacity"])*alpha if stroke else 0) + 1e-9, 1)
    width = _length(state["stroke-width"])*scale
    if width <= 0:
        stroke_alpha = 0
    if fill_alpha <= 0 and stroke_alpha <= 0:
        return None
    out = {"fill": fill[0] if fill_alpha > 0 else "none"}
    if fill_alpha > 0 and state["fill-rule"].strip() == "evenodd":
        out["fill-rule"] = "evenodd"
    if stroke_alpha > 0:
        out["stroke"] = stroke[0]
        out["stroke-width"] = str(max(1, _round(width)))
        if state["stroke-linecap"] in {"round", "square"}:
            out["stroke-linecap"] = state["stroke-linecap"]
        if state["stroke-linejoin"] in {"round", "bevel"}:
            out["stroke-linejoin"] = state["stroke-linejoin"]
    painted = {a for a in (fill_alpha, stroke_alpha) if a > 0}
    if len(painted) == 1:
        if painted != {1.0}:
            out["opacity"] = f"{painted.pop():g}"
    else:
        if fill_alpha < 1:
            out["fill-opacity"] = f"{fill_alpha:g}"
        if stroke_alpha < 1:
            out["stroke-opacity"] = f"{stroke_alpha:g}"
    return out

# --------------------------------------------------------------------------- shapes


def _rounded_rect(x, y, w, h, rx, ry):
    if rx <= 0 or ry <= 0:
        return [("M", x, y), ("L", x+w, y), ("L", x+w, y+h), ("L", x, y+h), ("Z",)]
    arc = lambda ex, ey: ("A", rx, ry, 0.0, 0, 1, ex, ey)
    return [("M", x+rx, y), ("L", x+w-rx, y), arc(x+w, y+ry), ("L", x+w, y+h-ry), arc(x+w-rx, y+h),
            ("L", x+rx, y+h), arc(x, y+h-ry), ("L", x, y+ry), arc(x+rx, y), ("Z",)]


def _shape(tag: str, a: dict, m) -> tuple[str, dict[str, str]] | None:
    """Return (tag, geometry attributes) on the canvas, or None if the shape vanishes."""
    similar = _similarity(m)
    upright = similar is not None and min(similar[1] % 90, 90 - similar[1] % 90) < 1e-3
    quarter = upright and round(similar[1]/90) % 2 == 1
    ints = lambda **values: {k: str(_round(v)) for k, v in values.items()}

    if tag in {"circle", "ellipse"}:
        cx, cy = _length(a.get("cx")), _length(a.get("cy"))
        rx = _length(a.get("r" if tag == "circle" else "rx"))
        ry = rx if tag == "circle" else _length(a.get("ry"))
        if rx <= 0 or ry <= 0:
            return None
        if similar and abs(rx-ry) < 1e-9:
            px, py = _apply(m, cx, cy)
            return "circle", ints(cx=px, cy=py, r=max(1, rx*similar[0]))
        if upright:
            px, py = _apply(m, cx, cy)
            ax, ay = ((ry, rx) if quarter else (rx, ry))
            g = ints(cx=px, cy=py, rx=max(1, ax*similar[0]), ry=max(1, ay*similar[0]))
            if g["rx"] == g["ry"]:  # equal once rounded: say so the simpler way
                return "circle", {"cx": g["cx"], "cy": g["cy"], "r": g["rx"]}
            return "ellipse", g
        segments = [("M", cx-rx, cy), ("A", rx, ry, 0.0, 1, 1, cx+rx, cy), ("A", rx, ry, 0.0, 1, 1, cx-rx, cy), ("Z",)]
    elif tag == "rect":
        x, y, w, h = (_length(a.get(k)) for k in ("x", "y", "width", "height"))
        if w <= 0 or h <= 0:
            return None
        rx, ry = a.get("rx"), a.get("ry")
        rx = _length(rx if rx is not None else ry)
        ry = _length(ry) if ry is not None else rx
        rx, ry = min(rx, w/2), min(ry, h/2)
        if upright and abs(rx-ry) < 1e-9:
            (x0, y0), (x1, y1) = _apply(m, x, y), _apply(m, x+w, y+h)
            left, top, right, bottom = _round(min(x0, x1)), _round(min(y0, y1)), _round(max(x0, x1)), _round(max(y0, y1))
            geometry = ints(x=left, y=top, width=max(1, right-left), height=max(1, bottom-top))
            if _round(rx*similar[0]) > 0:
                geometry["rx"] = str(_round(rx*similar[0]))
            return "rect", geometry
        segments = _rounded_rect(x, y, w, h, rx, ry)
    elif tag == "line":
        x1, y1, x2, y2 = (_length(a.get(k)) for k in ("x1", "y1", "x2", "y2"))
        segments = [("M", x1, y1), ("L", x2, y2)]
    elif tag in {"polyline", "polygon"}:
        v = _floats(a.get("points", ""))
        if len(v) < 4 or len(v) % 2:
            raise SVGError("malformed points")
        segments = [("M" if i == 0 else "L", v[i], v[i+1]) for i in range(0, len(v), 2)]
        if tag == "polygon":
            segments.append(("Z",))
    else:
        segments = parse_path(a.get("d", ""))
    d = format_path(_transform_path(segments, m))
    return ("path", {"d": d}) if d else None

# --------------------------------------------------------------------------- document


_STYLE_ORDER = ["fill", "fill-rule", "fill-opacity", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin",
                "stroke-opacity", "opacity"]


def _attributes(items: dict[str, str]) -> str:
    return "".join(f' {k}="{v}"' for k, v in items.items())


def write_svg(shapes: list[tuple[str, dict, dict]]) -> str:
    """Serialise (tag, geometry, style) triples; style shared by every shape moves to one <g>."""
    if not shapes:
        raise SVGError("nothing is painted")
    shared = dict(shapes[0][2])
    for _, _, style in shapes[1:]:
        shared = {k: v for k, v in shared.items() if style.get(k) == v}
    # Group opacity composites differently from per-shape opacity, so it is never hoisted.
    shared = {k: v for k, v in shared.items() if len(shapes) > 1 and k != "opacity"}
    body = "".join(
        f"<{tag}{_attributes(geometry)}{_attributes({k: style[k] for k in _STYLE_ORDER if k in style and k not in shared})} />"
        for tag, geometry, style in shapes)
    if shared:
        body = f"<g{_attributes({k: shared[k] for k in _STYLE_ORDER if k in shared})}>{body}</g>"
    return f"{HEADER}{body}</svg>"


def canonicalize(svg: str) -> str:
    """Parse, normalise and re-emit one SVG document. Idempotent."""
    try:
        root = ET.fromstring(svg, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except Exception as e:
        raise SVGError(f"invalid XML: {e}") from e
    box = _floats(root.get("viewBox") or f"0 0 {_length(root.get('width'))} {_length(root.get('height'))}")
    if len(box) != 4 or min(box[2:]) <= 0:
        raise SVGError("invalid viewBox")
    scale = CANVAS/max(box[2:])
    view = (scale, 0, 0, scale, (CANVAS - box[2]*scale)/2 - box[0]*scale, (CANVAS - box[3]*scale)/2 - box[1]*scale)
    shapes: list[tuple[str, dict, dict]] = []

    def walk(element, state, matrix, depth):
        if not isinstance(element.tag, str):
            return
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in IGNORED or (tag == "defs" and len(element) == 0):
            return
        if tag not in SHAPES | CONTAINERS or (tag == "svg" and depth):
            raise SVGError(f"unsupported element: {tag}")
        if depth > 32 or len(shapes) > 400:
            raise SVGError("SVG is too complex")
        declared, state = _declared(element), dict(state)
        for key, value in declared.items():
            if key in INHERITED:
                if value.strip() != "inherit":
                    state[key] = value
            elif key == "opacity":
                state["opacity"] *= _opacity(value)
            elif key in {"display", "visibility"}:
                if value.strip() in {"none", "hidden"}:
                    return
            elif key == "stroke-dasharray":
                if value.strip() != "none":
                    raise SVGError("dashed strokes are not supported")
            elif key not in HARMLESS | GEOMETRY | {"transform"} and not key.startswith(("data-", "aria-")):
                raise SVGError(f"unsupported attribute: {key}")
        matrix = _mul(matrix, parse_transform(declared.get("transform")))
        if tag in SHAPES:
            similar = _similarity(matrix)
            factor = similar[0] if similar else math.sqrt(abs(matrix[0]*matrix[3] - matrix[1]*matrix[2]))
            style = _style(state, factor)
            geometry = _shape(tag, declared, matrix) if style else None
            if geometry:
                shapes.append((*geometry, style))
        for child in element:
            walk(child, state, matrix, depth+1)

    walk(root, {**INHERITED, "opacity": 1.0}, view, 0)
    return write_svg(shapes)
