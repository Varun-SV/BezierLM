"""Conservative static SVG subset. Reject unsafe content, never repair silently."""
import re
import math
from io import BytesIO
from defusedxml import ElementTree as ET
import xml.etree.ElementTree as StdET
from PIL import Image, ImageOps
import numpy as np

NS = "http://www.w3.org/2000/svg"
StdET.register_namespace("", NS)
TAGS = set("svg g path rect circle ellipse line polyline polygon defs linearGradient radialGradient stop title desc".split())
DRAW = set("path rect circle ellipse line polyline polygon".split())
ATTRS = set("viewBox width height x y x1 y1 x2 y2 cx cy r rx ry fx fy fr d points fill fill-opacity fill-rule stroke stroke-width stroke-linecap stroke-linejoin stroke-miterlimit stroke-dasharray stroke-dashoffset stroke-opacity opacity transform id gradientUnits gradientTransform spreadMethod offset stop-color stop-opacity preserveAspectRatio version".split())
LOCAL_URL = re.compile(r"url\(#[A-Za-z_][\w.-]*\)")
ID = re.compile(r"[A-Za-z_][\w.-]*\Z")
NUMBER = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")

class SVGError(ValueError):
    pass

def extract(raw: str) -> str:
    matches = re.findall(r"<svg(?=[\s>]).*?</svg\s*>", raw, flags=re.S)
    if len(matches) != 1:
        raise SVGError("expected exactly one complete SVG")
    return matches[0]

def validate(svg: str, max_bytes: int = 200_000) -> str:
    if len(svg.encode()) > max_bytes or re.search(r"<!|<\?", svg):
        raise SVGError("oversized SVG or forbidden XML declaration/DTD/comment")
    try:
        root = ET.fromstring(svg, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except Exception as e:
        raise SVGError(f"invalid XML: {e}") from e
    if root.tag not in ("svg", f"{{{NS}}}svg"):
        raise SVGError("not an SVG root")
    if not root.get("viewBox"):
        raise SVGError("viewBox required")
    try:
        box = [float(v) for v in re.split(r"[ ,]+", root.get("viewBox").strip())]
        if len(box) != 4 or not all(math.isfinite(x) and abs(x) <= 1e5 for x in box) or min(box[2:]) <= 0 or max(box[2:])/min(box[2:]) > 100:
            raise ValueError()
    except ValueError as e:
        raise SVGError("invalid viewBox") from e
    stack = [(root, 0)]; nodes = 0; drawing = 0; ids = set(); refs = set()
    while stack:
        el, depth = stack.pop(); nodes += 1
        if depth > 32 or nodes > 3000:
            raise SVGError("SVG structural complexity exceeds policy")
        if not isinstance(el.tag, str):
            raise SVGError("non-element node")
        tag = el.tag.removeprefix(f"{{{NS}}}")
        if tag not in TAGS or (tag == "svg" and depth):
            raise SVGError(f"unsupported element: {tag}")
        el.tag = f"{{{NS}}}{tag}"
        drawing += tag in DRAW
        if el.text and el.text.strip() and tag not in {"title", "desc"}:
            raise SVGError("unexpected text")
        if el.tail and el.tail.strip():
            raise SVGError("unexpected tail text")
        for key, value in el.attrib.items():
            if key not in ATTRS or len(value) > 100_000:
                raise SVGError(f"unsupported attribute: {key}")
            if key == "id":
                if not ID.fullmatch(value) or value in ids:
                    raise SVGError("invalid/duplicate id")
                ids.add(value)
            if re.search(r"url\s*\(|[\\<>]|(?:https?|data|javascript|file):", value, re.I):
                if key not in {"fill", "stroke"} or not LOCAL_URL.fullmatch(value):
                    raise SVGError("external or unsafe reference")
                refs.add(value[5:-1])
            if key in {"d","points","transform","gradientTransform","width","height","x","y","cx","cy","r","rx","ry","stroke-width"}:
                for n in NUMBER.findall(value):
                    if not math.isfinite(float(n)) or abs(float(n)) > 1e6:
                        raise SVGError("extreme coordinates")
        stack.extend((child, depth+1) for child in el)
    if not drawing or not refs.issubset(ids):
        raise SVGError("no vector primitives or unresolved reference")
    return StdET.tostring(root, encoding="unicode")

def prepare(image: Image.Image, size: int = 2048) -> Image.Image:
    im = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", im.size, "white"); white.alpha_composite(im)
    return ImageOps.pad(white.convert("RGB"), (size,size), method=Image.Resampling.BICUBIC, color=(127,127,127))

def render(svg: str, size: int = 256) -> Image.Image:
    """Rasterise a validated SVG on white, letterboxed to a square.

    resvg ships as a self-contained wheel for Windows, Linux and macOS, so scores computed
    on the training PC and in CI come from the same renderer.
    """
    import resvg_py
    safe = validate(svg)
    if not 16 <= size <= 1024:
        raise SVGError("render size out of bounds")
    box = [float(v) for v in re.split(r"[ ,]+", ET.fromstring(safe).get("viewBox").strip())]
    # Let the viewBox alone decide the geometry: explicit width/height only mean display size.
    safe = re.sub(r'(<svg\b[^>]*?)\s(?:width|height)="[^"]*"', r"\1", safe, count=1)
    safe = re.sub(r'(<svg\b[^>]*?)\s(?:width|height)="[^"]*"', r"\1", safe, count=1)
    scale = size/max(box[2:])
    w, h = max(1, round(box[2]*scale)), max(1, round(box[3]*scale))
    try:
        png = resvg_py.svg_to_bytes(svg_string=safe, width=w, height=h, background="white", skip_system_fonts=True)
    except ValueError as e:
        raise SVGError(f"render failed: {e}") from e
    image = Image.new("RGB", (size, size), "white")
    image.paste(Image.open(BytesIO(bytes(png))).convert("RGB").resize((w, h)), ((size-w)//2, (size-h)//2))
    return image

def similarity(a: Image.Image, b: Image.Image, size: int = 256) -> dict:
    x, y = [np.asarray(i.convert("RGB") if i.size == (size, size) else i.convert("RGB").resize((size, size))).astype(np.int16)
            for i in (a, b)]
    difference = np.abs(x-y).sum(axis=2)
    # Foreground union makes sparse drawings harder to pass by emitting a blank image.
    darkest = np.minimum(np.minimum(x[..., 0], x[..., 1]), x[..., 2]), np.minimum(np.minimum(y[..., 0], y[..., 1]), y[..., 2])
    mask = (darkest[0] < 0.85*255) | (darkest[1] < 0.85*255)
    foreground = float(difference[mask].mean())/765 if mask.any() else 0.0
    return {"pixel_similarity": 1-float(difference.mean())/765, "foreground_similarity": 1-foreground}
