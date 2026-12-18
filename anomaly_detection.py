"""Unified detector interface for ResNet (Grad-CAM), PatchCore and the autoencoder,
plus threshold calibration on the validation split.

Every detector exposes ``predict(x) -> (scores[B], maps[B,H,W])`` where a larger value
means "more defective" (ResNet: P(defective) and a probability-scaled Grad-CAM map).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve

import config as C
from autoencoder import load_autoencoder
from dataset import InspectionDataset, Sample
from patchcore import PatchCore
from train_resnet import load_resnet


class MissingModelError(FileNotFoundError):
    pass


# ------------------------------------------------------------------ detectors
class BaseDetector:
    name = "base"

    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class ResNetDetector(BaseDetector):
    name = "ResNet"

    def __init__(self, category: str, device=C.DEVICE):
        self.device, self.model = device, load_resnet(category, device)

    def predict(self, x):
        x = x.to(self.device)
        feats, grads = [], []

        def fwd_hook(_, __, out):
            feats.append(out)
            out.register_hook(lambda g: grads.append(g))

        handle = self.model.layer4.register_forward_hook(fwd_hook)
        try:
            with torch.enable_grad():                    # Grad-CAM needs gradients even inside no_grad callers
                logits = self.model(x)
                prob = torch.softmax(logits, 1)[:, 1]
                self.model.zero_grad(set_to_none=True)
                logits[:, 1].sum().backward()
        finally:
            handle.remove()
        with torch.no_grad():
            w = grads[0].mean((2, 3), keepdim=True)
            cam = F.relu((w * feats[0]).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            cam = cam / (cam.flatten(1).max(1).values.view(-1, 1, 1) + 1e-8) * prob.view(-1, 1, 1)
        maps = np.stack([cv2.GaussianBlur(m, (0, 0), 2.0) for m in cam.cpu().numpy()])
        return prob.detach().cpu().numpy().astype(np.float32), maps.astype(np.float32)


class PatchCoreDetector(BaseDetector):
    name = "PatchCore"

    def __init__(self, category: str, device=C.DEVICE):
        self.model = PatchCore.load(category, device)

    def predict(self, x):
        return self.model.predict(x)


class AutoencoderDetector(BaseDetector):
    name = "Autoencoder"

    def __init__(self, category: str, device=C.DEVICE):
        self.device, self.model = device, load_autoencoder(category, device)

    @torch.no_grad()
    def predict(self, x):
        err = self.model.error_map(x.to(self.device)).cpu().numpy()
        maps = np.stack([cv2.GaussianBlur(e, (0, 0), C.AE_CFG["blur_sigma"]) for e in err]).astype(np.float32)
        k = max(1, int(C.AE_CFG["topk_fraction"] * maps[0].size))
        scores = np.array([np.partition(m.ravel(), -k)[-k:].mean() for m in maps], np.float32)
        return scores, maps


DETECTORS = {"ResNet": ResNetDetector, "PatchCore": PatchCoreDetector, "Autoencoder": AutoencoderDetector}


def available_models(category: str) -> List[str]:
    return [m for m in C.MODEL_NAMES if C.model_path(m, category).exists()]


def trained_categories() -> List[str]:
    return [c for c in C.ALL_CATEGORIES if available_models(c)]


def load_detector(name: str, category: str, device=C.DEVICE) -> BaseDetector:
    if name not in DETECTORS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(DETECTORS)}")
    if not C.model_path(name, category).exists():
        cmd = {"ResNet": "train_resnet.py", "PatchCore": "patchcore.py", "Autoencoder": "autoencoder.py"}[name]
        raise MissingModelError(f"{name} model for '{category}' not found. Run: python {cmd} --category {category}")
    return DETECTORS[name](category, device)


# ------------------------------------------------------------ batch inference
def collect_predictions(detector: BaseDetector, samples: List[Sample], batch_size: int = 8):
    """Run a detector over samples. Returns labels, scores, maps, masks and ms/image."""
    from torch.utils.data import DataLoader
    loader = DataLoader(InspectionDataset(samples), batch_size=batch_size, num_workers=C.NUM_WORKERS)
    labels, scores, maps, masks = [], [], [], []
    t0 = time.perf_counter()
    for batch in loader:
        s, m = detector.predict(batch["image"])
        labels.append(batch["label"].numpy()); scores.append(s); maps.append(m)
        masks.append(batch["mask"][:, 0].numpy())
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(samples))
    return (np.concatenate(labels), np.concatenate(scores), np.concatenate(maps),
            np.concatenate(masks), ms)


# ---------------------------------------------------------------- calibration
@dataclass
class Calibration:
    image_threshold: float
    pixel_threshold: float
    map_min: float
    map_max: float
    score_scale: float

    def normalize(self, m: np.ndarray) -> np.ndarray:
        return np.clip((m - self.map_min) / (self.map_max - self.map_min + 1e-12), 0, 1)

    @property
    def pixel_threshold_norm(self) -> float:
        return float(np.clip((self.pixel_threshold - self.map_min) / (self.map_max - self.map_min + 1e-12), 0, 1))


def _best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(t[int(np.argmax(f1))])


def compute_calibration(labels, scores, maps, masks, max_pixels: int = 2_000_000, seed: int = C.SEED) -> Calibration:
    """Pick the image/pixel thresholds that maximise F1 on the VALIDATION split."""
    if len(set(labels.tolist())) > 1:
        img_thr = _best_f1_threshold(labels, scores)
    elif labels[0] == 0:
        img_thr = float(scores.max() * 1.1)
    else:
        img_thr = float(scores.min() * 0.9)
    flat_m, flat_y = maps.ravel(), masks.ravel() > 0.5
    if flat_m.size > max_pixels:
        idx = np.random.default_rng(seed).choice(flat_m.size, max_pixels, replace=False)
        flat_m, flat_y = flat_m[idx], flat_y[idx]
    pix_thr = _best_f1_threshold(flat_y.astype(int), flat_m) if 0 < flat_y.sum() < flat_y.size else img_thr
    lo = min(float(np.percentile(flat_m, 1)), pix_thr * 0.5)
    hi = max(float(np.percentile(flat_m, 99.9)), pix_thr * 1.5)
    return Calibration(img_thr, float(pix_thr), lo, hi, float(max(scores.std(), 1e-6)))


def save_calibration(category: str, model: str, calib: Calibration) -> None:
    path = C.thresholds_path(category)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[model] = asdict(calib)
    path.write_text(json.dumps(data, indent=2))


def load_calibration(category: str, model: str):
    path = C.thresholds_path(category)
    if path.exists():
        d = json.loads(path.read_text())
        if model in d:
            return Calibration(**d[model])
    return None


def get_calibration(detector: BaseDetector, category: str, force: bool = False) -> Calibration:
    """Load saved thresholds or (re)compute them on the validation split."""
    if not force:
        cal = load_calibration(category, detector.name)
        if cal is not None:
            return cal
    from dataset import make_splits
    val = make_splits(category)["val"]
    if not val:
        raise RuntimeError("Validation split is empty - cannot calibrate thresholds.")
    labels, scores, maps, masks, _ = collect_predictions(detector, val)
    cal = compute_calibration(labels, scores, maps, masks)
    save_calibration(category, detector.name, cal)
    return cal
