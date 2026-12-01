"""Load a folder of defect images into memory.

Works with the NEU surface defect database (file names like Cr_1.bmp, Sc_23.bmp)
and with any dataset organised as <root>/<class_name>/<image files>.
"""
import re
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# NEU surface defect database file-name prefixes
NEU_CODES = {
    "Cr": "crazing",
    "In": "inclusion",
    "Pa": "patches",
    "PS": "pitted_surface",
    "RS": "rolled-in_scale",
    "Sc": "scratches",
}


NEU_NAMES = set(NEU_CODES.values())


def _label_from_path(p: Path) -> str:
    """Class from the file name (Cr_1.bmp or crazing_1.jpg), else the parent folder name."""
    m = re.match(r"^(.*?)[_\-\s]?\d+$", p.stem)
    if m:
        prefix = m.group(1)
        if prefix in NEU_CODES:
            return NEU_CODES[prefix]
        if prefix.lower() in NEU_NAMES:
            return prefix.lower()
    return p.parent.name


def load_dataset(root, size=128):
    """Return (images, labels, paths). Images are grayscale uint8, resized to size x size."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}")

    images, labels, paths = [], [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        images.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
        labels.append(_label_from_path(p))
        paths.append(str(p))

    labels = np.array(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError(
            f"Found {len(classes)} class(es) in {root}: {classes}. "
            "Expected images named like Cr_1.bmp or folders per class."
        )
    print(f"Loaded {len(images)} images, {len(classes)} classes:")
    for c, n in zip(classes, counts):
        print(f"  {c:20s} {n}")
    return np.array(images), labels, paths
