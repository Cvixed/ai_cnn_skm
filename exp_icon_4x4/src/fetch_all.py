"""Download and inspect candidate datasets cleanly inside exp_icon_4x4/datasets/."""

from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import kagglehub
import requests

BASE_DIR = Path(__file__).resolve().parents[1] / "datasets"
BASE_DIR.mkdir(parents=True, exist_ok=True)


def check_remote_file(url: str) -> dict[str, str | int | None]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=15)
        return {
            "url": r.url,
            "status": r.status_code,
            "length": int(r.headers.get("Content-Length", 0)) if r.headers.get("Content-Length") else None,
            "accept_ranges": r.headers.get("Accept-Ranges"),
        }
    except Exception as exc:
        return {"url": url, "status": f"ERR: {exc}", "length": None, "accept_ranges": None}


def fetch_mpeg7() -> None:
    out_dir = BASE_DIR / "mpeg7_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = BASE_DIR / "mpeg7shapeB.tar.gz"
    if not tgz_path.exists():
        print("[mpeg7] Downloading https://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz ...")
        r = requests.get("https://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz", timeout=60)
        r.raise_for_status()
        tgz_path.write_bytes(r.content)
    with tarfile.open(tgz_path, "r:gz") as tf:
        names = tf.getnames()
        prefixes = sorted({Path(n).name.split("-")[0].lower() for n in names if n.lower().endswith((".gif", ".png", ".bmp", ".tif", ".jpg"))})
        print(f"[mpeg7] Total files={len(names)}, unique class prefixes={len(prefixes)}")
        print(f"[mpeg7] Sample prefixes matching cat/dog/deer/horse/cattle: {[p for p in prefixes if any(k in p for k in ['cat', 'dog', 'deer', 'horse'])]}")
        tf.extractall(out_dir)


def fetch_emojis() -> None:
    """Download OpenMoji (color+black), Twemoji, and Noto Emoji PNGs for the 4 animals."""
    out_dir = BASE_DIR / "emoji_icons"
    codepoints = {
        "cat": ["1f408", "1f431", "1f638", "1f639", "1f63a", "1f63b", "1f63c", "1f63d", "1f63e", "1f63f", "1f640"],
        "dog": ["1f415", "1f436", "1f429"],
        "deer": ["1f98c"],
        "horse": ["1f40e", "1f434", "1f3a0"],
    }
    # Check Noto Emoji PNG path via GitHub API
    noto_branch_paths = []
    try:
        r = requests.get("https://api.github.com/repos/googlefonts/noto-emoji/contents/png", timeout=15)
        if r.status_code == 200:
            noto_branch_paths = [x["name"] for x in r.json()]
    except Exception:
        pass
    print(f"[emoji] Noto png subdirs: {noto_branch_paths}")

    saved = {k: 0 for k in codepoints}
    for cls_name, cps in codepoints.items():
        cls_dir = out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for cp in cps:
            candidates = [
                (f"openmoji_color_{cp}.png", f"https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/72x72/{cp.upper()}.png"),
                (f"openmoji_black_{cp}.png", f"https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/black/72x72/{cp.upper()}.png"),
                (f"twemoji_{cp}.png", f"https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/{cp.lower()}.png"),
            ]
            for sub in ["128", "72", "512"]:
                if sub in noto_branch_paths:
                    candidates.append((f"noto_{sub}_{cp}.png", f"https://raw.githubusercontent.com/googlefonts/noto-emoji/main/png/{sub}/emoji_u{cp.lower()}.png"))
            for fname, url in candidates:
                dest = cls_dir / fname
                if dest.exists() and dest.stat().st_size > 100:
                    saved[cls_name] += 1
                    continue
                try:
                    resp = requests.get(url, timeout=15)
                    if resp.status_code == 200 and len(resp.content) > 100:
                        dest.write_bytes(resp.content)
                        saved[cls_name] += 1
                except Exception:
                    pass
    print(f"[emoji] Saved counts: {saved}")


def probe_remote_zips() -> None:
    urls = [
        "https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/data/ImageNet-Sketch.zip",
        "https://huggingface.co/datasets/DrRORAL/sketchy-dataset/resolve/main/dataset/sketchy_dataset_20260309.tar.gz",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
    ]
    print("=== REMOTE ARCHIVE PROBE ===")
    for u in urls:
        info = check_remote_file(u)
        mb = f"{info['length'] / (1024*1024):.1f} MB" if info["length"] else "?"
        print(f"  status={info['status']} size={mb} ranges={info['accept_ranges']} url={info['url']}")


def probe_kaggle() -> None:
    print("=== KAGGLE DOWNLOAD TESTS ===")
    for slug in [
        "iamsouravbanerjee/animal-image-dataset-90-different-animals",
        "ashishsaxena2209/animal-image-dataset-90-differen",
    ]:
        try:
            p = Path(kagglehub.dataset_download(slug))
            print(f"[kaggle] Downloaded {slug} -> {p}")
            # Inspect folders
            dirs = sorted({d.name.lower(): d for d in p.rglob("*") if d.is_dir()}.items())
            matches = [(name, str(path)) for name, path in dirs if name in {"cat", "cats", "dog", "dogs", "deer", "horse", "horses"}]
            print(f"[kaggle] Matching 4-class folders: {matches}")
            break
        except Exception as exc:
            print(f"[kaggle] {slug} ERR: {exc}")

    # Test pixel art slug if available
    for slug in ["theainerd/pixel-art", "ebrahimelgazar/pixel-art"]:
        try:
            p = Path(kagglehub.dataset_download(slug))
            files = list(p.rglob("*"))
            print(f"[kaggle pixel-art] {slug} -> {p}, items={len(files)}, sample={[x.name for x in files[:15]]}")
            break
        except Exception as exc:
            print(f"[kaggle pixel-art] {slug} ERR: {exc}")


if __name__ == "__main__":
    fetch_mpeg7()
    fetch_emojis()
    probe_remote_zips()
    probe_kaggle()
