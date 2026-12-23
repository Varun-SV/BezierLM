"""Turn icon file names into concepts, splits and prompts.

Captions only state what is known: the name its designer gave the icon, the drawing style,
and colours measured from the rendering. Nothing is invented about the content.
"""
from __future__ import annotations

import random
import re

import numpy as np

# Names people actually use, mapped to the exact 12-bit colour the model should write.
PALETTE = {
    "black": "#000", "white": "#fff", "gray": "#888", "red": "#e22", "orange": "#f80", "yellow": "#fc0",
    "green": "#2a4", "teal": "#0aa", "blue": "#26e", "navy": "#036", "purple": "#83c", "pink": "#f6a", "brown": "#853",
}
_RGB = np.array([[int(h, 16)*17 for h in value[1:]] for value in PALETTE.values()], dtype=np.float32)

# Words that qualify a subject rather than name it: "bell off" and "bell plus" are both about a bell.
MODIFIERS = set("""plus minus add remove delete off on slash check checked checkmark x cross cancel close up down left right
 top bottom circle square rounded round box alt variant new edit search lock locked unlock heart star question exclamation info
 alert warning error dot dots small large big mini open closed in out of the a an and with for to by from old double multiple
 1 2 3 4 5 6 7 8 9 0 one two three simple basic fill badge clock settings cog share play pause stop refresh sync upload download
 forward back backward north south east west upper lower horizontal vertical center middle half quarter full empty none""".split())
UNUSABLE = re.compile(r"\b(skin tone|flag|brand|logo|logotype|letter|keycap|regional indicator|swastika|nazi|input latin|"
                      r"google|facebook|twitter|instagram|youtube|github|gitlab|linkedin|whatsapp|telegram|tiktok|discord|"
                      r"slack|spotify|netflix|amazon|microsoft|android|macos|ios|xbox|playstation|nintendo|paypal|alipay|"
                      r"wechat|weibo|openai|chatgpt|adobe|figma|docker|deathly hallows|meta|dropbox|pinterest|reddit)\b")
STYLES = {
    "outline": ["outline", "line", "minimal line"], "bold": ["bold line", "thick outline"],
    "solid": ["solid", "filled", "solid glyph"], "duotone": ["duotone", "two-tone"],
    "color": ["flat color", "colorful flat"], "emoji": ["colorful emoji-style", "emoji-style flat color"],
    "doodle": ["rough hand-drawn", "quick doodle-style"], "plain": ["simple", "minimal"],
}
ICON_TEMPLATES = [
    "{style} icon of {name}", "{name} icon, {style} style", "Draw a {style} icon for {name}.", "{name}, {style} icon",
    "Create an SVG icon: {name}, {style} style.", "A {style} vector icon representing {name}", "{name} icon",
    "Design a clean {style} icon of {name} on a white background.", "Generate a {style} SVG of {name}.",
]
PICTURE_TEMPLATES = [
    "{style} illustration of {name}", "{name}, {style} illustration", "Draw {name} as a {style} picture.",
    "A {style} drawing of {name}", "Create an SVG of {name}, {style}.", "{name}", "Make a {style} vector image of {name}.",
]
DOODLE_TEMPLATES = ["A {style} doodle of {name}", "{name}, {style} sketch", "Sketch {name} as a {style} line drawing.",
                    "Draw a {style} doodle of {name} in black ink."]


def parse_name(name: str, source: dict) -> tuple[str, str] | None:
    """Split a file name into (concept words, style); None when the name is not a usable caption."""
    if re.search(source.get("drop", r"$^"), name):
        return None
    tokens, style = name.split("-"), None
    suffixes = source.get("suffixes", {})
    while len(tokens) > 1 and (tokens[-1] in suffixes or re.fullmatch(r"\d+(px)?", tokens[-1])):
        last = tokens.pop()
        style = style or suffixes.get(last)
    while len(tokens) > 1 and tokens[-1] in {"one", "two", "three", "four", "alt", "variant"}:  # "boy-two" is a second boy
        tokens.pop()
    words = " ".join(tokens)
    if UNUSABLE.search(words) or len(words) < 3 or not re.search(r"[a-z]{3}", words) or len(tokens) > 7:
        return None
    if sum(bool(re.search(r"\d", t)) for t in tokens):  # "block 7", "h2", "filetype mp4"
        return None
    return words, style or source["style"]


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def root_of(concept: str) -> str:
    """Key used to keep every depiction of one subject on the same side of the train/test split."""
    tokens = [_singular(t) for t in re.findall(r"[a-z]+", concept.lower())]
    core = sorted({t for t in tokens if t not in MODIFIERS})
    return " ".join(core or sorted(set(tokens)))


def dominant_colors(image, limit: int = 3, floor: float = 0.12) -> list[str]:
    """Palette names covering a meaningful share of the non-white area, largest first."""
    pixels = np.asarray(image, dtype=np.float32).reshape(-1, 3)
    pixels = pixels[pixels.min(axis=1) < 240]
    if not len(pixels):
        return []
    # Weighted RGB distance ("redmean") is a cheap, adequate stand-in for a perceptual space.
    delta = pixels[:, None] - _RGB[None]
    red = (pixels[:, None, 0] + _RGB[None, :, 0])/2
    distance = (2 + red/256)*delta[..., 0]**2 + 4*delta[..., 1]**2 + (2 + (255-red)/256)*delta[..., 2]**2
    share = np.bincount(distance.argmin(axis=1), minlength=len(_RGB))/len(pixels)
    share[list(PALETTE).index("white")] = 0  # pale tints land here; calling them white would mislead
    return [list(PALETTE)[i] for i in np.argsort(-share, kind="stable")[:limit] if share[i] >= floor]


def join_words(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _fix_article(text: str) -> str:
    text = re.sub(r"\b([Aa]) (?=[aeiouAEIOU])", r"\1n ", text)
    return text[0].upper() + text[1:] if text.startswith(("a ", "an ")) else text


def write_prompt(concept: str, style: str, rng: random.Random, *, color: str | None = None,
                 colors: list[str] | None = None) -> str:
    """One prompt. ``color`` recolours a single-colour icon; ``colors`` describes a multi-colour one."""
    look = rng.choice(STYLES[style])
    if style == "doodle":
        template = rng.choice(DOODLE_TEMPLATES)
    else:
        template = rng.choice(PICTURE_TEMPLATES if style in {"color", "emoji"} else ICON_TEMPLATES)
    if color and "{style}" not in template:
        template = "{style} {name} icon"
    text = _fix_article(template.format(style=f"{color} {look}" if color else look, name=concept))
    if colors:
        end = "." if text.endswith(".") else ""
        text = f"{text.rstrip('.')} {rng.choice(['in', 'using', 'with'])} {join_words(colors)}{end}"
    return text
