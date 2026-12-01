"""Hand-crafted image features, grouped so each group can be tested on its own (ablation).

Every function takes a grayscale uint8 image and returns a 1D float vector.
"""
import cv2
import numpy as np
from scipy import stats
from skimage.feature import hog, local_binary_pattern
from skimage.filters import gabor


def intensity_features(img):
    """Global brightness statistics."""
    x = img.astype(np.float32).ravel()
    pct = np.percentile(x, [5, 25, 50, 75, 95])
    return np.array([x.mean(), x.std(), stats.skew(x), stats.kurtosis(x), *pct])


def lbp_features(img, P=8, R=1):
    """Local Binary Pattern histogram: describes fine texture."""
    lbp = local_binary_pattern(img, P, R, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(0, P + 3), density=True)
    return hist


def hog_features(img):
    """Histogram of Oriented Gradients: describes edge directions and shapes."""
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), feature_vector=True)


def fft_features(img, n_radial=16, n_angular=8):
    """Frequency-domain features (signal processing).

    - radial profile: how much energy sits at low vs high spatial frequencies
    - angular profile: in which directions the energy lies (scratches are directional)
    """
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32) - img.mean()))
    mag = np.log1p(np.abs(f))
    h, w = img.shape
    yy, xx = np.indices((h, w))
    dy, dx = yy - h // 2, xx - w // 2
    r = np.hypot(dy, dx)

    r_max = min(h, w) / 2
    edges = np.linspace(0, r_max, n_radial + 1)
    ridx = np.clip(np.digitize(r.ravel(), edges) - 1, 0, n_radial)
    flat = mag.ravel()
    radial = np.array([flat[ridx == b].mean() if (ridx == b).any() else 0.0
                       for b in range(n_radial)])

    theta = np.arctan2(dy, dx) % np.pi          # 0..pi (spectrum is symmetric)
    mask = (r > 4) & (r <= r_max)
    aidx = np.clip((theta / np.pi * n_angular).astype(int), 0, n_angular - 1)
    angular = np.array([mag[mask & (aidx == a)].mean() if (mask & (aidx == a)).any() else 0.0
                        for a in range(n_angular)])
    return np.concatenate([radial, angular])


def gabor_features(img, freqs=(0.1, 0.25), thetas=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)):
    """Gabor filter bank: responses to texture at several scales and orientations."""
    x = img.astype(np.float32) / 255.0
    out = []
    for f in freqs:
        for t in thetas:
            real, imag = gabor(x, frequency=f, theta=t)
            m = np.hypot(real, imag)
            out += [m.mean(), m.std()]
    return np.array(out)


def blob_features(img):
    """Classical segmentation: remove background, threshold, clean up, measure blobs."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    background = cv2.GaussianBlur(img, (0, 0), 15)
    diff = cv2.absdiff(blur, background)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    total = float(img.size)
    if n > 1:
        areas = st[1:, cv2.CC_STAT_AREA].astype(np.float32)
        k = int(np.argmax(areas)) + 1
        bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        aspect = max(bw, bh) / max(1, min(bw, bh))
        largest, mean_area = areas.max() / total, areas.mean() / total
    else:
        aspect, largest, mean_area = 0.0, 0.0, 0.0
    return np.array([mask.mean() / 255.0, n - 1, largest, mean_area, aspect,
                     diff.mean(), diff.std()])


EXTRACTORS = {
    "intensity": intensity_features,
    "lbp": lbp_features,
    "hog": hog_features,
    "fft": fft_features,
    "gabor": gabor_features,
    "blob": blob_features,
}
GROUPS = list(EXTRACTORS)


def extract_all(img):
    """Return {group_name: feature_vector} for one image."""
    return {g: np.nan_to_num(fn(img).astype(np.float64)) for g, fn in EXTRACTORS.items()}
