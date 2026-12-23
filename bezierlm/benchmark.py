"""The frozen test every model version takes.

Four suites, because one number hides too much:

* ``unseen``   subjects removed from training entirely: does it generalise?
* ``seen``     common subjects in wording never used in training: is it useful?
* ``scenes``   counts, colours and layout, graded exactly from pixels.
* ``freeform`` open requests of the kind real users type; no reference drawing exists.

Once a model has been scored on a benchmark file, never edit it. Make v2 instead, and re-score
the champion on it. ``held_out_subjects`` is honoured by every later dataset build.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from . import scenes
from .captions import root_of
from .data import read_jsonl

WORDING = {  # deliberately different from the templates in captions.py
    "outline": "I'm building an app and need a line-art symbol for: {name}",
    "solid": "Give me a filled black symbol that stands for {name}, please",
    "color": "Can you make a colourful picture of {name}?",
}
# Chosen by hand: recognisable things, but not the most requested ones, because whatever is listed
# here never enters training. Everyday subjects belong in SEEN so the released model can draw them.
UNSEEN = """amphora, anvil, badger, banjo, beer mug, bell pepper, bison, boomerang, bow tie, bubble tea, bulldozer, buoy,
camel, candy cane, canoe, chopsticks, circus tent, coffin, comb, comet, crab, crayon, croissant, crystal ball, deer, dolphin,
eggplant, ferry, fireplace, flamingo, fountain pen, garlic, goat, gorilla, hanger, honey pot, horseshoe, hot dog, ice skate,
jeans, kangaroo, kite, koala, lollipop, mango, maple leaf, money bag, mosquito, necklace, octopus, parachute, peach,
pineapple, polar bear, pumpkin, rat, refrigerator, roller coaster, rooster, safety pin, sandwich, saxophone, scarf, shark,
snail, soccer ball, spider web, stapler, stopwatch, syringe, taco, teapot, toothbrush, treasure chest, trumpet, turtle,
unicorn, violin, volcano, watermelon"""
SEEN = """airplane, ambulance, anchor, apple, backpack, banana, bird, bomb, brain, bread, bus, cake, calculator, candle, car,
castle, cat, cheese, chess knight, clover, cookie, diamond, dog, duck, ear, factory, fish, flower, gear, ghost, gift, glasses,
graduation cap, guitar, hammer, helicopter, hospital, ice cream, key, ladder, leaf, lipstick, magnet, microscope, moon,
palm tree, piggy bank, rainbow, robot, rose, scissors, shopping cart, skull, snowflake, star, sun, tooth, tree, umbrella, watch"""
# Icon names can mislead ("anchor" is a dashed line in one set); these were chosen by looking.
REFERENCES = {"anchor": "ph:anchor", "key": "heroicons:key-solid", "boomerang": "game-icons:boomerang", "cheese": "tabler:cheese"}
FREEFORM = """a cozy cabin with smoke coming out of the chimney
a sailboat on calm blue water under a yellow sun
a green cactus in an orange pot
a smiling sun wearing sunglasses
two mountains with snow on top and a river between them
a rocket flying past a purple planet
a cup of coffee with steam rising from it
a red balloon tied to a gift box
a cat sleeping on a crescent moon
a traffic light showing green
an umbrella with rain falling around it
a robot holding a flower
a slice of pizza with three toppings
a lighthouse at night with a beam of light
an open book with a tree growing out of it
a bicycle leaning against a wall
a snowman with a carrot nose and a scarf
a fish in a round glass bowl
a hot air balloon above the clouds
a birthday cake with five candles
a warning sign with an exclamation mark
a laptop showing a bar chart
a magnifying glass over a document
a shield with a check mark in the middle
a calendar page with a heart on one day
a phone with a chat bubble
a camera icon for a photo app
a play button inside a rounded square
a house with a dollar sign for a real estate app
a battery that is almost empty
a logo made of two overlapping circles
an abstract logo with three curved leaves
a minimalist fox head made of triangles
a black and white chess board corner
a target with an arrow in the bullseye
a potted plant next to a window
a pair of headphones around a music note
a clock showing three o'clock
a key and a padlock side by side
a paper plane leaving a dotted trail""".splitlines()


def fingerprint(benchmark: dict) -> str:
    return hashlib.sha256(json.dumps(benchmark, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def create(dataset: Path, name: str, seed: int = 7, scene_count: int = 120) -> dict:
    """Assemble the benchmark from a dataset that was built without any hold-out."""
    depicted = collections.defaultdict(list)
    for split in ("train", "validation", "test"):
        for r in read_jsonl(dataset/f"{split}.jsonl"):
            if r["style"] in {"outline", "solid", "color", "emoji"}:
                depicted[root_of(r["concept"])].append(r)

    def items(listing):
        chosen = []
        for concept in " ".join(listing.split()).split(", "):
            rows = depicted[root_of(concept)]
            color = [r for r in rows if r["style"] in {"color", "emoji"}]
            mono = [r for r in rows if r["style"] in {"outline", "solid"}]
            if not rows:
                raise ValueError(f"no drawing of {concept!r} in {dataset}")
            if concept in REFERENCES:
                color, mono = [], [r for r in rows if r["source"] == REFERENCES[concept]]
            use_color = bool(color) and (len(chosen) % 5 < 2 or not mono)  # about 40% colour
            row = min(color if use_color else mono, key=lambda r: (abs(len(r["concept"]) - len(concept)), r["tokens"], r["source"]))
            style = "color" if use_color else row["style"]
            # Single-colour training rows may have been recoloured; the benchmark asks for black.
            reference = row["svg"] if use_color else re.sub(r'"#[0-9a-f]{3}"', '"#000"', row["svg"])
            chosen.append({"subject": root_of(concept), "prompt": WORDING[style].format(name=concept), "text": concept,
                           "reference": reference, "source": row["source"], "license": row["license"]})
        return chosen

    new, familiar = items(UNSEEN), items(SEEN)
    layouts, made = collections.Counter(), []
    index = 0
    while len(made) < scene_count:
        scene = scenes.generate(random.Random(f"{name}:{seed}:{index}"), phrasing="test")
        index += 1
        if layouts[scene["layout"]] < scene_count/6:
            layouts[scene["layout"]] += 1
            made.append({"prompt": scene["prompt"], "text": scene["prompt"], "reference": scene["svg"],
                         "checks": scene["checks"], "layout": scene["layout"]})
    return {"name": name, "held_out_subjects": sorted(i["subject"] for i in new),
            "suites": {"unseen": new, "seen": familiar, "scenes": made,
                       "freeform": [{"prompt": f"{line[0].upper()}{line[1:]}", "text": line} for line in FREEFORM]}}


def load(path: Path) -> dict:
    benchmark = json.loads(Path(path).read_text(encoding="utf-8"))
    benchmark["fingerprint"] = fingerprint(benchmark)
    return benchmark
