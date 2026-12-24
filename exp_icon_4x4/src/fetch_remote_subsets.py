"""Selective HTTP-Range extractor for DomainNet (Clipart, Sketch, QuickDraw) 4-class subsets."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[1] / "datasets"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, chunk_cache_size: int = 256 * 1024) -> None:
        self.url = url
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": "Mozilla/5.0"})
        r = self.sess.head(url, allow_redirects=True, timeout=20)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.chunk_cache_size = chunk_cache_size
        self._buf_start = 0
        self._buf = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.pos
        end = min(self.pos + size, self.size)
        n = end - self.pos
        if n <= 0:
            return b""

        # Serve from single-chunk cache when possible (great for Zip central directory reads)
        if self._buf_start <= self.pos and end <= self._buf_start + len(self._buf):
            rel = self.pos - self._buf_start
            data = self._buf[rel : rel + n]
            self.pos += len(data)
            return data

        fetch_end = min(max(end, self.pos + self.chunk_cache_size) - 1, self.size - 1)
        headers = {"Range": f"bytes={self.pos}-{fetch_end}"}
        r = self.sess.get(self.url, headers=headers, timeout=60)
        if r.status_code not in (200, 206):
            r.raise_for_status()
        self._buf_start = self.pos
        self._buf = r.content
        data = self._buf[:n]
        self.pos += len(data)
        return data


def extract_domainnet_subset(
    name: str,
    url: str,
    max_per_class: int = 500,
) -> dict[str, int]:
    """Inspect folders inside a DomainNet zip and extract cat/dog/deer/horse classes."""
    out_dir = BASE_DIR / f"domainnet_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Check if already extracted cleanly
    existing = {c: len(list((out_dir / c).glob("*"))) if (out_dir / c).is_dir() else 0 for c in ["cat", "dog", "deer", "horse"]}
    if all(v > 0 for v in existing.values()):
        print(f"[domainnet_{name}] Already populated: {existing}")
        return existing

    print(f"[domainnet_{name}] Reading zip central directory via HTTP Range...")
    rf = HttpRangeFile(url)
    counts = {c: 0 for c in ["cat", "dog", "deer", "horse"]}
    # DomainNet folder candidates
    target_map = {
        "cat": "cat",
        "dog": "dog",
        "horse": "horse",
        "deer": "deer",
    }
    with zipfile.ZipFile(rf, "r") as zf:
        all_names = zf.namelist()
        folders = sorted({Path(p).parts[-2].lower() for p in all_names if len(Path(p).parts) >= 2 and not p.endswith("/")})
        animal_like = [f for f in folders if any(k in f for k in ["cat", "dog", "deer", "horse", "elk", "stag", "reindeer", "zebra", "cow"])]
        print(f"[domainnet_{name}] Total entries={len(all_names)}, folders={len(folders)}, animal_like={animal_like}")

        by_cls: dict[str, list[str]] = {c: [] for c in ["cat", "dog", "deer", "horse"]}
        for entry in all_names:
            if entry.endswith("/"):
                continue
            parts = Path(entry).parts
            if len(parts) < 2:
                continue
            folder = parts[-2].lower()
            if folder in target_map:
                by_cls[target_map[folder]].append(entry)

        for cls_name, entries in by_cls.items():
            cls_dir = out_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            entries = sorted(entries)[:max_per_class]
            for e in entries:
                fname = Path(e).name
                dest = cls_dir / fname
                if not dest.exists():
                    dest.write_bytes(zf.read(e))
                counts[cls_name] += 1
        print(f"[domainnet_{name}] Extracted: {counts}")
    return counts


if __name__ == "__main__":
    extract_domainnet_subset("clipart", "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip", max_per_class=500)
    extract_domainnet_subset("sketch", "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip", max_per_class=500)
    extract_domainnet_subset("quickdraw", "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip", max_per_class=500)
