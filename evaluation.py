"""Image-level and pixel-level evaluation + comparison report of all trained models.

Thresholds are calibrated on the validation split and metrics are computed on the
held-out test split (never used for training, early stopping or calibration).
"""
from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import config as C
from anomaly_detection import (available_models, collect_predictions, compute_calibration,
                               load_detector, save_calibration)
from dataset import make_splits
from visualization import plot_metric_bars, plot_roc_curves


def image_metrics(labels, scores, thr) -> Dict[str, float]:
    pred = (scores >= thr).astype(int)
    auroc = roc_auc_score(labels, scores) if len(set(labels.tolist())) > 1 else float("nan")
    return dict(accuracy=accuracy_score(labels, pred),
                precision=precision_score(labels, pred, zero_division=0),
                recall=recall_score(labels, pred, zero_division=0),
                f1=f1_score(labels, pred, zero_division=0), auroc=auroc)


def pixel_metrics(masks, maps, thr, max_pixels: int = 2_000_000, seed: int = C.SEED) -> Dict[str, float]:
    gt, sc = masks.ravel() > 0.5, maps.ravel()
    if sc.size > max_pixels:                                   # subsample for AUROC only
        idx = np.random.default_rng(seed).choice(sc.size, max_pixels, replace=False)
        auroc = roc_auc_score(gt[idx], sc[idx]) if 0 < gt[idx].sum() < idx.size else float("nan")
    else:
        auroc = roc_auc_score(gt, sc) if 0 < gt.sum() < gt.size else float("nan")
    pred = sc >= thr
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    return dict(auroc=auroc, iou=div(tp, tp + fp + fn), dice=div(2 * tp, 2 * tp + fp + fn),
                precision=div(tp, tp + fp), recall=div(tp, tp + fn))


def _roc_points(labels, scores, n=150):
    if len(set(labels.tolist())) < 2:
        return {"fpr": [], "tpr": []}
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int))
    return {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}


def evaluate_category(category: str, model_names=None, batch_size: int = 8) -> dict:
    splits = make_splits(category)
    val, test = splits["val"], splits["test"]
    if not test:
        raise RuntimeError("Held-out test split is empty.")
    names = [m for m in (model_names or available_models(category)) if m in available_models(category)]
    if not names:
        raise RuntimeError(f"No trained models found for '{category}'. See README for the training commands.")
    report = dict(category=category, dataset="synthetic" if C.is_synthetic(category) else "mvtec_ad",
                  is_demo=C.is_synthetic(category), n_val=len(val), n_test=len(test),
                  n_test_defective=int(sum(s.label for s in test)), models={})
    for name in names:
        print(f"[eval] {name} ...")
        det = load_detector(name, category)
        v_labels, v_scores, v_maps, v_masks, _ = collect_predictions(det, val, batch_size)
        cal = compute_calibration(v_labels, v_scores, v_maps, v_masks)       # validation only
        save_calibration(category, name, cal)
        labels, scores, maps, masks, ms = collect_predictions(det, test, batch_size)
        report["models"][name] = dict(
            image=image_metrics(labels, scores, cal.image_threshold),
            pixel=pixel_metrics(masks, maps, cal.pixel_threshold),
            image_threshold=cal.image_threshold, pixel_threshold=cal.pixel_threshold,
            ms_per_image=ms, roc=_roc_points(labels, scores))
    C.metrics_path(category).write_text(json.dumps(report, indent=2, default=float))
    write_comparison(report)
    return report


def metrics_to_dataframe(report: dict) -> pd.DataFrame:
    rows = []
    for name, m in report["models"].items():
        rows.append({"Model": name,
                     **{f"Image {k}": v for k, v in m["image"].items()},
                     **{f"Pixel {k}": v for k, v in m["pixel"].items()},
                     "ms/image": m["ms_per_image"]})
    return pd.DataFrame(rows)


def write_comparison(report: dict) -> None:
    cat = report["category"]
    df = metrics_to_dataframe(report)
    df.to_csv(C.RESULTS_DIR / f"comparison_{cat}.csv", index=False)
    plot_metric_bars(df).savefig(C.RESULTS_DIR / f"comparison_{cat}.png", dpi=150, bbox_inches="tight")
    plot_roc_curves(report).savefig(C.RESULTS_DIR / f"roc_{cat}.png", dpi=150, bbox_inches="tight")
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n"
                   for r in df.itertuples(index=False))
    note = ("> **DEMONSTRATION ONLY** - computed on a synthetic dataset; these numbers do NOT represent "
            "real industrial performance.\n\n" if report["is_demo"] else "")
    (C.RESULTS_DIR / f"report_{cat}.md").write_text(
        f"# Model comparison - {cat}\n\n{note}Held-out test images: {report['n_test']} "
        f"({report['n_test_defective']} defective).\n\n{head}{body}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate all trained models on the held-out test split")
    ap.add_argument("--category", required=True)
    ap.add_argument("--models", nargs="*", choices=list(C.MODEL_NAMES))
    a = ap.parse_args()
    rep = evaluate_category(a.category, a.models)
    print(metrics_to_dataframe(rep).round(3).to_string(index=False))
    print(f"\nSaved results to {C.RESULTS_DIR}")
