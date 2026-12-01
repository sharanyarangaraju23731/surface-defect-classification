"""Make a small fake dataset (4 classes of textured 'surfaces') to check the setup works.

This is NOT real data. Use it only to confirm your install runs before you download
the real dataset. Never report numbers from it.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def background(rng, size=200):
    noise = rng.normal(128, 25, (size, size)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 2)
    stripes = 10 * np.sin(np.linspace(0, 20 * np.pi, size))[None, :]
    return np.clip(noise + stripes, 0, 255)


def make(kind, rng, size=200):
    img = background(rng, size)
    if kind == "scratch":
        for _ in range(rng.integers(1, 3)):
            p1 = tuple(int(v) for v in rng.integers(0, size, 2))
            p2 = tuple(int(v) for v in rng.integers(0, size, 2))
            cv2.line(img, p1, p2, float(rng.choice([40, 220])), 2)
    elif kind == "spot":
        for _ in range(rng.integers(5, 12)):
            c = tuple(int(v) for v in rng.integers(10, size - 10, 2))
            cv2.circle(img, c, int(rng.integers(2, 5)), 30.0, -1)
    elif kind == "patch":
        x, y = (int(v) for v in rng.integers(20, size - 80, 2))
        img[y:y + 60, x:x + 60] += 35
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=60)
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    for kind in ["clean", "scratch", "spot", "patch"]:
        d = Path(a.out) / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            cv2.imwrite(str(d / f"{kind}_{i:03d}.png"), make(kind, rng))
    print(f"Wrote synthetic data to {a.out}")
