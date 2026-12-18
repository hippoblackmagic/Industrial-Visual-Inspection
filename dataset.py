"""Dataset scanning, leakage-free splitting, PyTorch datasets and a synthetic demo generator.

Folder layout expected (MVTec AD format, also produced by the synthetic generator):

    data/<mvtec_ad|synthetic>/<category>/
        train/good/*.png
        test/good/*.png
        test/<defect_type>/*.png
        ground_truth/<defect_type>/<image_stem>_mask.png

Splitting policy (no leakage)
-----------------------------
* PatchCore / Autoencoder are trained ONLY on ``train/good`` images.
* The labelled ``test/`` folder is split (stratified per defect type) into
  supervised-train / validation / held-out test. Validation is used for early stopping and
  threshold calibration, the held-out test split is touched only by evaluation.py.
* The ResNet classifier trains on supervised-train + ``train/good`` and never sees val/test.
* All three models are therefore evaluated on exactly the same unseen test images.
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import config as C
from preprocessing import build_transform, load_image_safe


class DatasetNotFoundError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class Sample:
    path: str
    label: int                      # 0 = normal, 1 = defective
    defect_type: str                # "good" or the defect folder name
    mask_path: Optional[str] = None


def _list_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in C.ALLOWED_EXTENSIONS)


def scan_category(category: str) -> Tuple[List[Sample], List[Sample]]:
    root = C.category_dir(category)
    if not (root / "train" / "good").is_dir() or not (root / "test").is_dir():
        hint = ("python dataset.py --generate-synthetic" if C.is_synthetic(category)
                else f"download MVTec AD and extract '{category}' to {root} (see README)")
        raise DatasetNotFoundError(f"Dataset for '{category}' not found at {root}. Please {hint}.")
    train_good = [Sample(str(p), 0, "good") for p in _list_images(root / "train" / "good")]
    test: List[Sample] = []
    for d in sorted(x for x in (root / "test").iterdir() if x.is_dir()):
        for p in _list_images(d):
            if d.name == "good":
                test.append(Sample(str(p), 0, "good"))
            else:
                m = root / "ground_truth" / d.name / f"{p.stem}_mask.png"
                test.append(Sample(str(p), 1, d.name, str(m) if m.exists() else None))
    if not train_good or not test:
        raise DatasetNotFoundError(f"Dataset for '{category}' at {root} is empty.")
    return train_good, test


def _split_group(items: List[Sample], rng: random.Random) -> Tuple[List, List, List]:
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    if n < 3:                                   # too small to hold anything out
        return items, [], []
    n_test = max(1, round(n * C.TEST_FRACTION))
    n_val = max(1, round(n * C.VAL_FRACTION))
    return items[n_test + n_val:], items[n_test:n_test + n_val], items[:n_test]


def make_splits(category: str, seed: int = C.SEED) -> Dict[str, List[Sample]]:
    """Deterministic, stratified split. Keys: train_good, sup_train, val, test."""
    train_good, test_all = scan_category(category)
    rng = random.Random(seed)
    groups: Dict[str, List[Sample]] = {}
    for s in test_all:
        groups.setdefault(s.defect_type, []).append(s)
    sup, val, test = [], [], []
    for key in sorted(groups):
        a, b, c = _split_group(groups[key], rng)
        sup += a; val += b; test += c
    splits = dict(train_good=train_good, sup_train=sup + train_good, val=val, test=test)
    assert_no_leakage(splits)
    return splits


def assert_no_leakage(splits: Dict[str, List[Sample]]) -> None:
    sets = {k: {s.path for s in v} for k, v in splits.items()}
    for held_out in ("val", "test"):
        for trainish in ("train_good", "sup_train"):
            overlap = sets[held_out] & sets[trainish]
            assert not overlap, f"Data leakage: {len(overlap)} images in both {held_out} and {trainish}"
    assert not (sets["val"] & sets["test"]), "Data leakage between val and test"
    assert all(s.label == 0 for s in splits["train_good"]), "train_good contains defective images"


class InspectionDataset(Dataset):
    """Returns dict(image, mask, label, path). Masks are binary [1,H,W] (zeros for normal)."""

    def __init__(self, samples: List[Sample], image_size: int = C.IMAGE_SIZE, augment: str = "none"):
        self.samples = list(samples)
        self.size = image_size
        self.transform = build_transform(image_size, augment)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = load_image_safe(s.path)
        mask = np.zeros((self.size, self.size), np.float32)
        if s.mask_path:
            m = Image.open(s.mask_path).convert("L").resize((self.size, self.size), Image.NEAREST)
            mask = (np.asarray(m) > 127).astype(np.float32)
        return {"image": self.transform(img), "mask": torch.from_numpy(mask)[None],
                "label": s.label, "path": s.path}


def make_loader(samples: List[Sample], batch_size: int, augment: str = "none",
                shuffle: bool = False, drop_last: bool = False) -> DataLoader:
    return DataLoader(InspectionDataset(samples, augment=augment), batch_size=batch_size,
                      shuffle=shuffle, drop_last=drop_last, num_workers=C.NUM_WORKERS)


# =============================================================== synthetic data
def _texture(kind: str, rng: np.random.Generator, size: int) -> np.ndarray:
    fine = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.0)
    if kind == "plate":      # brushed metal
        streak = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), sigmaX=20, sigmaY=0.8)
        streak /= streak.std() + 1e-6
        base, tint = 150 + 12 * streak + 4 * fine, np.array([1.0, 1.0, 1.04])
    else:                    # woven fabric
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        px, py = rng.uniform(0, 2 * np.pi, 2)
        weave = np.sin(2 * np.pi * xx / 8 + px) * np.sin(2 * np.pi * yy / 8 + py)
        base, tint = 120 + 25 * weave + 6 * fine, np.array([1.05, 0.95, 0.85])
    return (base[..., None] * tint * rng.uniform(0.95, 1.05)).astype(np.float32).copy()


def _scratch(img, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    p0 = rng.integers(25, min(h, w) - 25, 2).astype(np.float32)
    ang, length = rng.uniform(0, np.pi), rng.integers(40, 110)
    p1 = p0 + np.array([np.cos(ang), np.sin(ang)], np.float32) * length
    th, col = int(rng.integers(1, 4)), float(rng.choice([35, 235]))
    a, b = tuple(int(v) for v in p0), tuple(int(v) for v in np.clip(p1, 0, h - 1))
    cv2.line(img, a, b, (col, col, col), th, cv2.LINE_AA)
    cv2.line(mask, a, b, 255, th + 2)
    return img, mask


def _blob(img, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    c = (int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40)))
    ax = (int(rng.integers(8, 22)), int(rng.integers(6, 16)))
    cv2.ellipse(mask, c, ax, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3) / 255.0
    img = img * (1 - 0.55 * soft[..., None])
    return img, mask


def _hole(img, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    c = (int(rng.integers(30, w - 30)), int(rng.integers(30, h - 30)))
    r = int(rng.integers(5, 11))
    cv2.circle(img, c, r, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(mask, c, r + 1, 255, -1)
    return img, mask


DEFECTS = {"scratch": _scratch, "stain": _blob, "hole": _hole}


def generate_synthetic(categories=None, n_train=120, n_test_good=30, n_per_defect=15,
                       size=256, seed=C.SEED) -> None:
    """Create a small MVTec-format dataset. NOT real industrial data - for demos/testing only."""
    rng = np.random.default_rng(seed)
    for cat in categories or C.SYNTHETIC_CATEGORIES:
        kind = "plate" if cat.endswith("plate") else "fabric"
        root = C.category_dir(cat)

        def save(img, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.clip(img, 0, 255).astype(np.uint8))

        for i in range(n_train):
            save(_texture(kind, rng, size), root / "train" / "good" / f"{i:04d}.png")
        for i in range(n_test_good):
            save(_texture(kind, rng, size), root / "test" / "good" / f"{i:04d}.png")
        for name, fn in DEFECTS.items():
            for i in range(n_per_defect):
                img, mask = fn(_texture(kind, rng, size), rng)
                save(img, root / "test" / name / f"{i:04d}.png")
                save(mask, root / "ground_truth" / name / f"{i:04d}_mask.png")
        print(f"[synthetic] generated '{cat}' at {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dataset utilities")
    ap.add_argument("--generate-synthetic", action="store_true", help="create the synthetic demo dataset")
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-test-good", type=int, default=30)
    ap.add_argument("--n-per-defect", type=int, default=15)
    ap.add_argument("--check", metavar="CATEGORY", help="print split sizes for a category")
    a = ap.parse_args()
    if a.generate_synthetic:
        generate_synthetic(n_train=a.n_train, n_test_good=a.n_test_good, n_per_defect=a.n_per_defect)
    if a.check:
        sp = make_splits(a.check)
        for k, v in sp.items():
            print(f"{k:<10} n={len(v):4d}  defective={sum(s.label for s in v)}")
