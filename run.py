"""Full pipeline: load images -> extract features -> cross-validate -> ablation -> save results.

Usage:
    python run.py --data data/NEU-CLS
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed, dump
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import load_dataset
from src.features import GROUPS, extract_all


def build_features(images):
    rows = Parallel(n_jobs=-1)(delayed(extract_all)(im) for im in images)
    return {g: np.vstack([r[g] for r in rows]) for g in GROUPS}


def make_model(kind, seed):
    # Scaler and PCA live INSIDE the pipeline so they are fit on training folds only
    # (no data leakage into the validation fold).
    if kind == "svm":
        return Pipeline([("scale", StandardScaler()),
                         ("pca", PCA(n_components=0.95, random_state=seed)),
                         ("clf", SVC(C=10, kernel="rbf", gamma="scale"))])
    if kind == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("pca", PCA(n_components=0.95, random_state=seed)),
                         ("clf", LogisticRegression(max_iter=3000))])
    if kind == "random_forest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))])
    raise ValueError(kind)


def cv_predict(X, y, kind, folds, seed):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pred = cross_val_predict(make_model(kind, seed), X, y, cv=cv)
    return pred, accuracy_score(y, pred), f1_score(y, pred, average="macro")


def save_samples(images, labels, out):
    classes = sorted(set(labels))
    fig, axes = plt.subplots(1, len(classes), figsize=(2.2 * len(classes), 2.6))
    for ax, c in zip(np.atleast_1d(axes), classes):
        ax.imshow(images[list(labels).index(c)], cmap="gray")
        ax.set_title(c, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "sample_images.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    images, y, _ = load_dataset(a.data, a.size)
    save_samples(images, y, out)

    t = time.time()
    feats = build_features(images)
    X_all = np.hstack([feats[g] for g in GROUPS])
    print(f"Features: {X_all.shape[1]} dims ({time.time() - t:.0f}s)  "
          + ", ".join(f"{g}={feats[g].shape[1]}" for g in GROUPS))

    # 1) Compare three classifiers on all features
    comparison = {}
    preds = {}
    for kind in ["svm", "logreg", "random_forest"]:
        pred, acc, f1 = cv_predict(X_all, y, kind, a.folds, a.seed)
        comparison[kind] = {"accuracy": acc, "macro_f1": f1}
        preds[kind] = pred
        print(f"{kind:14s} acc={acc:.3f}  macro-F1={f1:.3f}")
    best = max(comparison, key=lambda k: comparison[k]["macro_f1"])

    # 2) Ablation with the SVM: each group alone, and everything except that group
    ablation = []
    for g in GROUPS:
        _, a_only, f_only = cv_predict(feats[g], y, "svm", a.folds, a.seed)
        rest = np.hstack([feats[h] for h in GROUPS if h != g])
        _, a_wo, f_wo = cv_predict(rest, y, "svm", a.folds, a.seed)
        ablation.append({"group": g, "only_f1": f_only, "without_f1": f_wo})
        print(f"ablation {g:10s} only={f_only:.3f}  all-without={f_wo:.3f}")

    # 3) Save outputs
    classes = sorted(set(y))
    cm = confusion_matrix(y, preds[best], labels=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"Confusion matrix ({best}, {a.folds}-fold CV)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    full_f1 = comparison["svm"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(GROUPS))
    ax.bar(xs - 0.2, [r["only_f1"] for r in ablation], 0.4, label="group alone")
    ax.bar(xs + 0.2, [r["without_f1"] for r in ablation], 0.4, label="all except group")
    ax.axhline(full_f1, color="k", ls="--", lw=1, label="all features")
    ax.set_xticks(xs)
    ax.set_xticklabels(GROUPS)
    ax.set_ylabel("macro-F1 (SVM, CV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=150)
    plt.close(fig)

    with open(out / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "only_f1", "without_f1"])
        w.writeheader()
        w.writerows(ablation)

    report = classification_report(y, preds[best], output_dict=True, zero_division=0)
    with open(out / "metrics.json", "w") as f:
        json.dump({"best_model": best, "comparison": comparison, "per_class": report}, f, indent=2)

    lines = ["# Results (auto-generated)\n",
             f"{len(y)} images, {len(classes)} classes, {a.folds}-fold stratified CV, "
             f"images resized to {a.size}x{a.size}.\n",
             "| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
    lines += [f"| {k} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in comparison.items()]
    lines += ["\n| Feature group | Alone (macro-F1) | All except group (macro-F1) |", "|---|---|---|"]
    lines += [f"| {r['group']} | {r['only_f1']:.3f} | {r['without_f1']:.3f} |" for r in ablation]
    (out / "results.md").write_text("\n".join(lines) + "\n")

    # 4) Final model on all data, for predict.py
    final = make_model(best, a.seed).fit(X_all, y)
    dump({"model": final, "size": a.size, "classes": classes}, out / "model.joblib")
    print(f"Best model: {best}. Results saved in {out}/")


if __name__ == "__main__":
    main()
