"""Probe Iconify API, FluentUI Emoji, Game-Icons, and PhyloPic expanded counts."""

from __future__ import annotations

import requests

s = requests.Session()
s.headers.update({"User-Agent": "ai_cnn_skm-research/1.0"})

print("=== 1. ICONIFY API ===")
for kw in ["cat", "dog", "deer", "horse", "stag", "reindeer", "equine", "feline", "canine"]:
    r = s.get("https://api.iconify.design/search", params={"query": kw, "limit": 99}, timeout=15)
    if r.status_code == 200:
        d = r.json()
        icons = d.get("icons", [])
        print(f"  query={kw:10s} total={d.get('total'):>4} returned={len(icons):>3} sample={icons[:5]}")
    else:
        print(f"  query={kw:10s} status={r.status_code}")

print("\n=== 2. FLUENTUI EMOJI ===")
for folder in ["Cat", "Cat face", "Black cat", "Dog", "Dog face", "Guide dog", "Poodle", "Deer", "Horse", "Horse face"]:
    r = s.get(f"https://api.github.com/repos/microsoft/fluentui-emoji/contents/assets/{folder}", timeout=15)
    if r.status_code == 200:
        print(f"  {folder:12s}: {[x['name'] for x in r.json()]}")
    else:
        print(f"  {folder:12s}: status={r.status_code}")

print("\n=== 3. GAME-ICONS REPO ===")
r = s.get("https://api.github.com/repos/game-icons/icons/git/trees/HEAD?recursive=1", timeout=20)
if r.status_code == 200:
    tree = [x["path"] for x in r.json().get("tree", []) if x["path"].endswith(".svg")]
    for kw in ["cat", "dog", "deer", "stag", "horse", "hound", "feline", "stallion", "antelope"]:
        hits = [p for p in tree if kw in p.lower()]
        print(f"  kw={kw:9s}: {len(hits):>3} -> {[h.split('/')[-1] for h in hits[:8]]}")
else:
    print("  game-icons status:", r.status_code)
