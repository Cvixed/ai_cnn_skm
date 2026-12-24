"""Fetch real biological animal silhouettes for Cat, Dog, Deer, Horse from PhyloPic API v2."""

from __future__ import annotations

import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1] / "datasets" / "phylopic_silhouettes"

# Scientific taxa mapped to our 4 classes
TAXA_MAP = {
    "cat": ["Felis catus", "Felis", "Felinae", "Felidae"],
    "dog": ["Canis lupus", "Canis familiaris", "Canis", "Canidae"],
    "deer": ["Cervus", "Odocoileus", "Capreolus", "Cervidae"],
    "horse": ["Equus ferus", "Equus caballus", "Equus", "Equidae"],
}


def get_build(sess: requests.Session) -> int:
    r = sess.get("https://api.phylopic.org/", timeout=20)
    r.raise_for_status()
    return int(r.json()["build"])


def fetch_phylopic_silhouettes(max_per_class: int = 80) -> dict[str, int]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "ai_cnn_skm-research/1.0"})
    build = get_build(sess)
    print(f"[phylopic] Using API build={build}")

    counts: dict[str, int] = {}
    for cls_name, taxa in TAXA_MAP.items():
        cls_dir = BASE_DIR / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        seen_uuids: set[str] = set()
        saved = 0

        for taxon in taxa:
            if saved >= max_per_class:
                break
            r = sess.get(
                "https://api.phylopic.org/nodes",
                params={"build": build, "filter_name": taxon.lower(), "page": 0},
                timeout=20,
            )
            if r.status_code != 200:
                continue
            nodes = r.json().get("_links", {}).get("items", [])
            if not nodes:
                continue

            # Query images under matching nodes (take first 2 node matches)
            for node_link in nodes[:2]:
                href = node_link.get("href", "")
                node_uuid = href.split("/")[-1].split("?")[0]
                if not node_uuid:
                    continue

                for page in range(4):
                    if saved >= max_per_class:
                        break
                    ir = sess.get(
                        "https://api.phylopic.org/images",
                        params={
                            "build": build,
                            "filter_node": node_uuid,
                            "embed_items": "true",
                            "page": page,
                        },
                        timeout=20,
                    )
                    if ir.status_code != 200:
                        break
                    items = ir.json().get("_embedded", {}).get("items", [])
                    if not items:
                        break

                    for item in items:
                        if saved >= max_per_class:
                            break
                        uuid = item.get("uuid")
                        if not uuid or uuid in seen_uuids:
                            continue
                        seen_uuids.add(uuid)

                        links = item.get("_links", {})
                        thumbs = links.get("thumbnailFiles", []) or links.get("rasterFiles", [])
                        if not thumbs:
                            continue
                        # Pick ~128px or largest thumbnail
                        dl_url = thumbs[0].get("href")
                        for t in thumbs:
                            if "128x128" in str(t.get("sizes", "")) or "256x256" in str(t.get("sizes", "")):
                                dl_url = t.get("href")
                                break
                        if not dl_url:
                            continue

                        dest = cls_dir / f"{uuid}.png"
                        if not dest.exists():
                            img_resp = sess.get(dl_url, timeout=20)
                            if img_resp.status_code == 200 and len(img_resp.content) > 100:
                                dest.write_bytes(img_resp.content)
                                saved += 1
                                time.sleep(0.05)
                        else:
                            saved += 1

        counts[cls_name] = saved
        print(f"[phylopic] {cls_name}: {saved} silhouettes saved")
    return counts


if __name__ == "__main__":
    fetch_phylopic_silhouettes()
