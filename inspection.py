"""Inspection engine: image in -> verdict, score, heat-map, regions, persisted history."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import config as C
from anomaly_detection import (BaseDetector, Calibration, MissingModelError, available_models,
                               get_calibration, load_detector)
from preprocessing import load_image_safe, preprocess_pil
from visualization import draw_boxes, find_regions, heatmap_rgb, overlay_heatmap

HISTORY_COLUMNS = ["timestamp", "image_name", "category", "model", "prediction", "score",
                   "threshold", "confidence", "n_regions", "is_demo", "result_image"]


@dataclass
class InspectionResult:
    image_name: str
    category: str
    model: str
    prediction: str
    is_defective: bool
    score: float
    threshold: float
    confidence: float
    regions: List[dict]
    original: np.ndarray
    heatmap: np.ndarray
    overlay: np.ndarray
    boxed: np.ndarray
    binary_mask: np.ndarray
    elapsed_ms: float
    is_demo: bool
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def _sigmoid(z: float) -> float:
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))


class InspectionEngine:
    """Caches loaded detectors + calibrations for one product category."""

    def __init__(self, category: str, device=C.DEVICE, max_display: int = 640):
        self.category, self.device, self.max_display = category, device, max_display
        self._cache: Dict[str, tuple] = {}

    def models(self) -> List[str]:
        return available_models(self.category)

    def _get(self, model: str):
        if model not in self._cache:
            det: BaseDetector = load_detector(model, self.category, self.device)
            self._cache[model] = (det, get_calibration(det, self.category))
        return self._cache[model]

    def inspect(self, image, model: str, image_name: str = "upload", sensitivity: float = 1.0,
                alpha: float = 0.5) -> InspectionResult:
        """image: PIL image / path / bytes / uploaded file. sensitivity>1 flags more (lower threshold)."""
        pil = image if isinstance(image, Image.Image) else load_image_safe(image)
        det, cal = self._get(model)
        t0 = time.perf_counter()
        scores, maps = det.predict(preprocess_pil(pil))
        elapsed = (time.perf_counter() - t0) * 1000
        score, amap = float(scores[0]), maps[0]

        scale = min(1.0, self.max_display / max(pil.size))
        disp = np.asarray(pil.resize((max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))))
        norm = cv2.resize(cal.normalize(amap), (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_LINEAR)

        thr = cal.image_threshold / max(sensitivity, 1e-6)
        defective = score >= thr
        mask, regions = find_regions(norm, float(np.clip(cal.pixel_threshold_norm / max(sensitivity, 1e-6), 0, 1)))
        if not defective:
            mask, regions = np.zeros_like(mask), []
        p_def = score if model == "ResNet" else _sigmoid((score - thr) / cal.score_scale)
        conf = p_def if defective else 1 - p_def
        return InspectionResult(
            image_name=image_name, category=self.category, model=model,
            prediction="Defective" if defective else "Normal", is_defective=bool(defective),
            score=score, threshold=float(thr), confidence=float(np.clip(conf, 0, 1)), regions=regions,
            original=disp, heatmap=heatmap_rgb(norm), overlay=overlay_heatmap(disp, norm, alpha),
            boxed=draw_boxes(disp, regions), binary_mask=mask, elapsed_ms=elapsed,
            is_demo=C.is_synthetic(self.category))


# ------------------------------------------------------------------- history
def log_inspection(res: InspectionResult) -> Path:
    """Save a result image and append a row to the history CSV."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(res.image_name).stem)[:40]
    out = C.OUTPUTS_DIR / f"{stamp}_{safe}.png"
    panel = np.hstack([res.original, res.overlay, res.boxed])
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    row = dict(timestamp=res.timestamp, image_name=res.image_name, category=res.category, model=res.model,
               prediction=res.prediction, score=round(res.score, 5), threshold=round(res.threshold, 5),
               confidence=round(res.confidence, 4), n_regions=len(res.regions), is_demo=res.is_demo,
               result_image=out.name)
    pd.DataFrame([row], columns=HISTORY_COLUMNS).to_csv(
        C.HISTORY_CSV, mode="a", header=not C.HISTORY_CSV.exists(), index=False)
    return out


def load_history() -> pd.DataFrame:
    if not C.HISTORY_CSV.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        return pd.read_csv(C.HISTORY_CSV)
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def clear_history() -> None:
    C.HISTORY_CSV.unlink(missing_ok=True)
