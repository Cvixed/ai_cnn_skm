"""Stream DrRORAL/sketchy-dataset tar.gz and extract ONLY cat, dog, deer, horse sketches & photos."""

from __future__ import annotations

import tarfile
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1] / "datasets"
SKETCHY_URL = (
    "https://huggingface.co/datasets/DrRORAL/sketchy-dataset/"
    "resolve/main/dataset/sketchy_dataset_20260309.tar.gz"
)
TARGET_CLASSES = {"cat", "dog", "deer", "horse"}


def main() -> None:
    sketch_dir = BASE_DIR / "sketchy_sketch"
    photo_dir = BASE_DIR / "sketchy_photo"
    for d in (sketch_dir, photo_dir):
        for c in TARGET_CLASSES:
            (d / c).mkdir(parents=True, exist_ok=True)

    counts_sketch = {c: 0 for c in TARGET_CLASSES}
    counts_photo = {c: 0 for c in TARGET_CLASSES}

    print("[sketchy] Streaming 1.03 GB tar.gz and filtering cat/dog/deer/horse ...")
    with requests.get(SKETCHY_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                parts = [p.lower() for p in Path(member.name).parts]
                # Skip hidden / macOS / checkpoints files
                fname = Path(member.name).name
                if fname.startswith(".") or ".ipynb_checkpoints" in parts:
                    continue
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                matched_cls = None
                for p in parts:
                    if p in TARGET_CLASSES:
                        matched_cls = p
                        break
                if matched_cls is None:
                    continue

                is_sketch = any("sketch" in p for p in parts[1:])
                is_photo = any("photo" in p for p in parts[1:])
                if is_sketch:
                    out_path = sketch_dir / matched_cls / fname
                    counts_sketch[matched_cls] += 1
                elif is_photo:
                    out_path = photo_dir / matched_cls / fname
                    counts_photo[matched_cls] += 1
                else:
                    continue

                if not out_path.exists():
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        out_path.write_bytes(fobj.read())

    print(f"[sketchy] Done! Sketches: {counts_sketch}")
    print(f"[sketchy] Done! Photos  : {counts_photo}")


if __name__ == "__main__":
    main()
