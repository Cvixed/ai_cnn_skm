"""Fetch curated animal icons from Iconify API and expand PhyloPic horse/cat silhouettes."""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import numpy as np
import requests
import resvg_py
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1] / "datasets"

ICONIFY_RULES = {
    "cat": (
        ["cat", "kitten", "feline"],
        r"(^|[:_-])(cat|cats|kitty|kitten|feline|black-cat|smiling-cat|cat-face)($|[:_-])",
        r"paw|print|food|bowl|litter|house|cage|vet|sleep|box|trap|pinhead|under-|badge|shield|chess|emoji|robot|space|alien|ghost|skull",
    ),
    "dog": (
        ["dog", "hound", "puppy", "poodle"],
        r"(^|[:_-])(dog|dogs|puppy|hound|poodle|guide-dog|service-dog|dog-face|basset-hound)($|[:_-])",
        r"paw|print|food|bowl|house|bone|leash|hot|balloon|poop|vet|pinhead|under-|badge|shield|robot|skull",
    ),
    "deer": (
        ["deer", "stag", "reindeer"],
        r"(^|[:_-])(deer|stag|reindeer|buck|elk|deer-head|stag-head)($|[:_-])",
        r"track|footprint|crossing|sign|sleigh|santa|meat|trophy|pinhead|under-|badge|shield|christmas",
    ),
    "horse": (
        ["horse", "stallion", "pony"],
        r"(^|[:_-])(horse|horses|stallion|mare|pony|horse-head|horse-face)($|[:_-])",
        r"shoe|sea|seahorse|toy|rocking|chess|knight|carousel|stable|cart|carriage|rider|man|racing|jockey|pinhead|under-|badge|shield|trojan|cloaked",
    ),
}


def render_svg_to_png_bytes(svg_text: str, width: int = 96, height: int = 96) -> bytes:
    # Ensure svg has explicit color instead of currentColor so monochrome icons render black
    svg_clean = svg_text.replace("currentColor", "#000000")
    return resvg_py.svg_to_bytes(svg_string=svg_clean, width=width, height=height)


def fetch_iconify_curated() -> dict[str, int]:
    out_root = BASE_DIR / "iconify_curated"
    s = requests.Session()
    s.headers.update({"User-Agent": "ai_cnn_skm-research/1.0"})

    # 1. Collect all matched icon IDs across all 4 classes
    all_matched: dict[str, set[str]] = {}
    needed_by_prefix: dict[str, list[tuple[str, str]]] = {}
    for cls_name, (queries, inc_re, exc_re) in ICONIFY_RULES.items():
        cls_dir = out_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        matched: set[str] = set()
        for q in queries:
            r = s.get("https://api.iconify.design/search", params={"query": q, "limit": 200}, timeout=15)
            if r.status_code != 200:
                continue
            for ic in r.json().get("icons", []):
                name = ic.split(":", 1)[-1].lower()
                if re.search(inc_re, ic.lower()) and not re.search(exc_re, name):
                    matched.add(ic)
        all_matched[cls_name] = matched
        for ic in sorted(matched):
            prefix, icon_name = ic.split(":", 1)
            needed_by_prefix.setdefault(prefix, []).append((cls_name, icon_name))

    # 2. Fetch one JSON per icon-set from GitHub iconify/icon-sets (zero API rate limit!)
    icon_sets_cache: dict[str, dict] = {}
    print(f"[iconify] Fetching {len(needed_by_prefix)} icon-set JSON files from GitHub ...")
    for prefix in sorted(needed_by_prefix):
        gh_url = f"https://raw.githubusercontent.com/iconify/icon-sets/master/json/{prefix}.json"
        r = s.get(gh_url, timeout=20)
        if r.status_code == 200:
            icon_sets_cache[prefix] = r.json()

    counts = {c: 0 for c in ICONIFY_RULES}
    for prefix, items in needed_by_prefix.items():
        data = icon_sets_cache.get(prefix)
        if not data:
            continue
        default_w = int(data.get("width", 24))
        default_h = int(data.get("height", 24))
        icons_dict = data.get("icons", {})
        aliases_dict = data.get("aliases", {})

        for cls_name, icon_name in items:
            safe_fname = f"{prefix}__{icon_name}.png".replace("/", "_")
            dest = out_root / cls_name / safe_fname
            if dest.exists() and dest.stat().st_size > 100:
                counts[cls_name] += 1
                continue

            entry = icons_dict.get(icon_name)
            if entry is None and icon_name in aliases_dict:
                parent = aliases_dict[icon_name].get("parent")
                entry = icons_dict.get(parent)
            if not entry or "body" not in entry:
                continue

            w = int(entry.get("width", default_w))
            h = int(entry.get("height", default_h))
            left = int(entry.get("left", 0))
            top = int(entry.get("top", 0))
            svg_text = (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{left} {top} {w} {h}">'
                f'{entry["body"]}</svg>'
            )
            try:
                png_bytes = render_svg_to_png_bytes(svg_text, width=96, height=96)
                arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
                if arr[..., 3].max() > 20 or arr[..., :3].std() > 2.0:
                    dest.write_bytes(png_bytes)
                    counts[cls_name] += 1
            except Exception:
                pass

    for cls_name in ICONIFY_RULES:
        print(f"[iconify] {cls_name}: {counts[cls_name]} icons saved (from {len(all_matched[cls_name])} filtered)")
    return counts


def expand_phylopic() -> dict[str, int]:
    """Query broader PhyloPic taxa to increase horse and cat counts cleanly."""
    out_root = BASE_DIR / "phylopic_silhouettes"
    s = requests.Session()
    s.headers.update({"User-Agent": "ai_cnn_skm-research/1.0"})
    build = int(s.get("https://api.phylopic.org/", timeout=15).json()["build"])

    extra_taxa = {
        "cat": ["Felis silvestris", "Felis catus", "Lynx", "Panthera", "Felidae", "Felinae"],
        "dog": ["Canis", "Canis lupus familiaris", "Canidae"],
        "deer": ["Cervus", "Capreolus", "Dama", "Odocoileus", "Rangifer", "Cervidae"],
        "horse": ["Equus caballus", "Equus ferus", "Equus", "Equidae", "Equini"],
    }
    counts: dict[str, int] = {}
    for cls_name, taxa in extra_taxa.items():
        cls_dir = out_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = {p.stem for p in cls_dir.glob("*.png")}
        for taxon in taxa:
            if len(existing) >= 60:
                break
            r = s.get(
                "https://api.phylopic.org/nodes",
                params={"build": build, "filter_name": taxon.lower(), "page": 0},
                timeout=20,
            )
            if r.status_code != 200:
                continue
            nodes = r.json().get("_links", {}).get("items", [])
            for node_link in nodes[:5]:
                node_uuid = node_link.get("href", "").split("/")[-1].split("?")[0]
                if not node_uuid:
                    continue
                for page in range(5):
                    if len(existing) >= 60:
                        break
                    ir = s.get(
                        "https://api.phylopic.org/images",
                        params={"build": build, "filter_node": node_uuid, "embed_items": "true", "page": page},
                        timeout=20,
                    )
                    if ir.status_code != 200:
                        break
                    items = ir.json().get("_embedded", {}).get("items", [])
                    if not items:
                        break
                    for item in items:
                        if len(existing) >= 60:
                            break
                        uuid = item.get("uuid")
                        if not uuid or uuid in existing:
                            continue
                        thumbs = item.get("_links", {}).get("thumbnailFiles", []) or item.get("_links", {}).get("rasterFiles", [])
                        if not thumbs:
                            continue
                        dl_url = thumbs[0].get("href")
                        for t in thumbs:
                            if "128x128" in str(t.get("sizes", "")) or "256x256" in str(t.get("sizes", "")):
                                dl_url = t.get("href")
                                break
                        if not dl_url:
                            continue
                        img_r = s.get(dl_url, timeout=20)
                        if img_r.status_code == 200 and len(img_r.content) > 100:
                            (cls_dir / f"{uuid}.png").write_bytes(img_r.content)
                            existing.add(uuid)
                            time.sleep(0.03)
        counts[cls_name] = len(existing)
        print(f"[phylopic+] {cls_name}: {counts[cls_name]} total")
    return counts


if __name__ == "__main__":
    fetch_iconify_curated()
    expand_phylopic()
