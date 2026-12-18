"""Heat-maps, overlays, region extraction, bounding boxes and matplotlib figures."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from matplotlib.figure import Figure

import config as C

DEFECT_RGB = (231, 76, 60)
OK_RGB = (46, 204, 113)


def heatmap_rgb(norm_map: np.ndarray) -> np.ndarray:
    """Normalised [0,1] map -> JET colour heat-map (RGB uint8)."""
    colored = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def overlay_heatmap(image_rgb: np.ndarray, norm_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend the heat-map onto the image; transparent where the anomaly score is low."""
    heat = heatmap_rgb(norm_map).astype(np.float32)
    a = (alpha * np.clip(norm_map * 1.5, 0, 1))[..., None]
    return (image_rgb.astype(np.float32) * (1 - a) + heat * a).astype(np.uint8)


def find_regions(norm_map: np.ndarray, thr_norm: float, min_fraction: float = C.MIN_REGION_FRACTION):
    """Threshold the map, clean it morphologically and return (binary_mask, regions)."""
    mask = ((norm_map >= thr_norm) * 255).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area, regions = min_fraction * mask.size, []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            mask[lab == i] = 0
            continue
        regions.append(dict(x=x, y=y, w=w, h=h, area=area, area_pct=100 * area / mask.size,
                            peak=float(norm_map[lab == i].max())))
    return mask, sorted(regions, key=lambda r: -r["peak"])


def draw_boxes(image_rgb: np.ndarray, regions: List[dict], color=DEFECT_RGB, label: bool = True) -> np.ndarray:
    out = image_rgb.copy()
    th = max(2, out.shape[1] // 200)
    for i, r in enumerate(regions, 1):
        cv2.rectangle(out, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), color, th)
        if label:
            cv2.putText(out, f"#{i} {r['peak']:.2f}", (r["x"], max(12, r["y"] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.4, out.shape[1] / 1000), color, 1, cv2.LINE_AA)
    return out


def mask_outline(image_rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    out = image_rgb.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def side_by_side_figure(panels: List[Tuple[str, np.ndarray]], title: Optional[str] = None) -> Figure:
    """Matplotlib figure with the given (title, image) panels in a row."""
    fig = Figure(figsize=(4 * len(panels), 4.3), dpi=110)
    axes = fig.subplots(1, len(panels))
    for ax, (t, im) in zip(np.atleast_1d(axes), panels):
        ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_metric_bars(df, metrics=("Image accuracy", "Image f1", "Image auroc", "Pixel auroc", "Pixel iou", "Pixel dice")) -> Figure:
    metrics = [m for m in metrics if m in df.columns]
    fig = Figure(figsize=(9, 4.2), dpi=110)
    ax = fig.subplots()
    w = 0.8 / max(1, len(df))
    x = np.arange(len(metrics))
    colors = ["#F39C12", "#3498DB", "#2ECC71", "#9B59B6"]
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [float(np.nan_to_num(row[m])) for m in metrics]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=row["Model"], color=colors[i % 4])
    ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Model comparison (held-out test split)")
    fig.tight_layout()
    return fig


def plot_roc_curves(report: dict) -> Figure:
    fig = Figure(figsize=(5, 4.4), dpi=110)
    ax = fig.subplots()
    for name, m in report["models"].items():
        if m["roc"]["fpr"]:
            auc = m["image"]["auroc"]
            ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], label=f"{name} (AUROC {auc:.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Image-level ROC"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
