"""Pinned, permissively licensed vector sources. CPU and plain HTTPS only.

``configs/sources.lock.json`` pins every input: npm packages by version and sha512, Quick Draw
files by Google Cloud Storage generation. The same lock therefore yields the same raw data on
any machine. ``bezierlm dataset lock`` moves the pins forward deliberately.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NPM = "https://registry.npmjs.org"
GCS = "https://storage.googleapis.com"
QUICKDRAW_BYTES = 160_000  # prefix of each category file; plenty for the few drawings we keep
# Licences that allow redistribution of derived works with at most attribution. No NC, ND, SA or GPL.
ALLOWED_LICENSES = {"MIT", "ISC", "Apache-2.0", "CC0-1.0", "CC-BY-4.0", "CC-BY-3.0"}


def _get(url: str, headers: dict | None = None, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dataset-builder", **(headers or {})})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            error = e
        except OSError as e:
            error = e
        time.sleep(2**attempt)
    raise RuntimeError(f"download failed after {attempts} attempts: {url}: {error}")


def _cached(cache: Path, name: str, fetch) -> bytes:
    path = cache/name
    if path.exists():
        return path.read_bytes()
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return data


def load_npm(source: dict, cache: Path) -> dict:
    """Return the Iconify document of a pinned package, after checking its hash."""
    package, version = source["package"], source["version"]
    url = f"{NPM}/{package}/-/{package.rsplit('/', 1)[-1]}-{version}.tgz"
    name = f"npm/{package.replace('/', '__')}-{version}.tgz"
    data = _cached(cache, name, lambda: _get(url))
    actual = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
    if actual != source["integrity"]:
        (cache/name).unlink(missing_ok=True)
        raise RuntimeError(f"{package}@{version}: downloaded file does not match the pinned hash")
    # Read members in memory; nothing from the archive is ever written to disk or executed.
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        return json.load(archive.extractfile("package/icons.json"))


def iconify_svgs(document: dict):
    """Yield (name, svg) for every square icon in an Iconify document."""
    width, height = document.get("width", 16), document.get("height", 16)
    for name, icon in sorted(document["icons"].items()):
        w, h = icon.get("width", width), icon.get("height", height)
        if w != h or icon.get("hidden"):
            continue
        yield name, (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{icon.get("left", 0)} {icon.get("top", 0)} '
                     f'{w} {h}">{icon["body"]}</svg>')


def load_quickdraw(source: dict, cache: Path, per_class: int):
    """Yield (word, key_id, strokes) for the first clean, recognised drawings of every category."""
    def category(item):
        word, generation = item
        url = f"{GCS}/quickdraw_dataset/full/simplified/{urllib.parse.quote(word)}.ndjson?generation={generation}"
        name = f"quickdraw/{re.sub('[^a-z0-9]+', '-', word.lower())}-{generation}.ndjson"
        data = _cached(cache, name, lambda: _get(url, {"Range": f"bytes=0-{QUICKDRAW_BYTES-1}"}))
        kept = []
        for line in data.split(b"\n")[:-1]:  # the last line of a byte range is usually cut off
            row = json.loads(line)
            points = sum(len(stroke[0]) for stroke in row["drawing"])
            if row["recognized"] and 2 <= len(row["drawing"]) <= 14 and 20 <= points <= 110:
                kept.append((word, row["key_id"], row["drawing"]))
                if len(kept) == per_class:
                    break
        return kept
    with ThreadPoolExecutor(12) as pool:
        for kept in pool.map(category, sorted(source["generations"].items())):
            yield from kept


def relock(lock: dict) -> dict:
    """Refresh every pin to the current upstream release, keeping our own settings."""
    def npm(source):
        latest = json.loads(_get(f"{NPM}/{source['package']}/latest"))
        document = _get(latest["dist"]["tarball"])
        with tarfile.open(fileobj=io.BytesIO(document), mode="r:gz") as archive:
            info = json.load(archive.extractfile("package/info.json"))
        license_id = info["license"].get("spdx", "")
        if license_id not in ALLOWED_LICENSES:
            raise RuntimeError(f"{source['package']}: licence is now {license_id!r}; review before using it")
        return {**source, "version": latest["version"], "integrity": latest["dist"]["integrity"], "license": license_id,
                "title": info["name"], "author": info["author"]["name"], "url": info["author"].get("url", "")}

    with ThreadPoolExecutor(8) as pool:
        *icons, blocklist = pool.map(npm, [*lock["icons"], lock["blocklist"]])
    generations, token = {}, ""
    while True:
        query = urllib.parse.urlencode({"prefix": "full/simplified/", "fields": "nextPageToken,items(name,generation)",
                                        "maxResults": 1000, **({"pageToken": token} if token else {})})
        page = json.loads(_get(f"{GCS}/storage/v1/b/quickdraw_dataset/o?{query}"))
        for item in page["items"]:
            generations[item["name"].removeprefix("full/simplified/").removesuffix(".ndjson")] = item["generation"]
        token = page.get("nextPageToken", "")
        if not token:
            break
    return {**lock, "icons": icons, "blocklist": blocklist, "quickdraw": {**lock["quickdraw"], "generations": generations}}


def attribution(lock: dict) -> str:
    """Credits required by the sources; shipped with every dataset build and model release."""
    lines = ["# Training data attribution", "",
             "All icons were normalised to a 200x200 canvas with integer coordinates and 12-bit colours, some were",
             "recoloured, and captions were generated from file names. The original authors do not endorse this project.", "",
             "| Source | Version | Licence | Author |", "|---|---|---|---|"]
    for s in lock["icons"]:
        lines.append(f"| [{s['title']}]({s['url']}) | {s['package']}@{s['version']} | {s['license']} | {s['author']} |")
    q = lock["quickdraw"]
    lines.append(f"| [{q['title']}]({q['url']}) | {len(q.get('generations', {}))} categories, pinned by generation | "
                 f"{q['license']} | {q['author']} |")
    lines.append("| Synthetic scenes | generated by this repository | Apache-2.0 | BézierLM project |")
    return "\n".join(lines) + "\n"
