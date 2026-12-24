"""Probe availability, file structure, and exact class names of candidate datasets."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi


def check_url_head(url: str, timeout: int = 15) -> tuple[int | str, str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, f"len={resp.headers.get('Content-Length')}"
    except Exception as exc:
        # Fallback to ranged GET
        try:
            req2 = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-63"}
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp:
                return resp.status, f"partial len={resp.headers.get('Content-Range')}"
        except Exception as exc2:
            return "ERR", f"{exc} / {exc2}"


def main() -> None:
    print("=== 1. URL HEAD CHECKS ===")
    urls = [
        "https://www.dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip",
        "http://www.dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip",
        "https://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz",
        "https://raw.githubusercontent.com/lanl/multishapeGP/main/data/MPEG7.npz",
        "https://raw.githubusercontent.com/lanl/multishapeGP/master/MPEG7.npz",
        "https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f408.png",
        "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/72x72/1F98C.png",
        "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/black/72x72/1F98C.png",
        "https://raw.githubusercontent.com/googlefonts/noto-emoji/main/png/128/emoji_u1f98c.png",
    ]
    for u in urls:
        status, info = check_url_head(u)
        print(f"  [{status}] {u} -> {info}")

    print("\n=== 2. HUGGING FACE REPO LISTINGS ===")
    api = HfApi()
    for repo in ["DrRORAL/sketchy-dataset", "songweig/imagenet_sketch"]:
        try:
            files = api.list_repo_files(repo_id=repo, repo_type="dataset")
            print(f"  {repo}: {len(files)} files, sample={files[:10]}")
        except Exception as exc:
            print(f"  {repo}: ERR {exc}")


if __name__ == "__main__":
    main()
