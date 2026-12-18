"""Central configuration: paths, hyper-parameters and small path helpers."""
from __future__ import annotations

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MVTEC_DIR = DATA_DIR / "mvtec_ad"
SYNTH_DIR = DATA_DIR / "synthetic"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"
for _d in (DATA_DIR, MVTEC_DIR, SYNTH_DIR, MODELS_DIR, OUTPUTS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HISTORY_CSV = OUTPUTS_DIR / "inspection_history.csv"

# ----------------------------------------------------------------- general
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = int(os.environ.get("IIVIS_NUM_WORKERS", 0))  # 0 = safest on Windows
CLASS_NAMES = ("Normal", "Defective")
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
SYNTHETIC_CATEGORIES = ["synthetic_plate", "synthetic_fabric"]
ALL_CATEGORIES = MVTEC_CATEGORIES + SYNTHETIC_CATEGORIES

# Fractions of every test-folder group (good / each defect type) that go to the
# validation and the held-out test split. The rest is used for supervised training.
VAL_FRACTION = 0.2
TEST_FRACTION = 0.2

# ----------------------------------------------------------- model settings
RESNET_CFG = dict(arch="resnet18", epochs=15, batch_size=16, lr_backbone=1e-4,
                  lr_head=1e-3, weight_decay=1e-4, patience=5, dropout=0.3)

PATCHCORE_CFG = dict(backbone="wide_resnet50_2", layers=("layer2", "layer3"),
                     pool_kernel=3, target_dim=1024, coreset_ratio=0.10,
                     max_memory=30000, max_candidates=250000, n_neighbors=1,
                     batch_size=8, blur_sigma=4.0)

AE_CFG = dict(epochs=60, batch_size=16, lr=1e-3, latent_channels=64, patience=10,
              blur_sigma=4.0, topk_fraction=0.01)

# Smallest region (fraction of image area) that is reported as a defect box.
MIN_REGION_FRACTION = 0.0006

MODEL_NAMES = ("ResNet", "PatchCore", "Autoencoder")


# ------------------------------------------------------------------ helpers
def is_synthetic(category: str) -> bool:
    return category.startswith("synthetic_")


def category_dir(category: str) -> Path:
    return (SYNTH_DIR if is_synthetic(category) else MVTEC_DIR) / category


def model_path(model_name: str, category: str) -> Path:
    stem = {"ResNet": "resnet", "PatchCore": "patchcore", "Autoencoder": "autoencoder"}[model_name]
    return MODELS_DIR / f"{stem}_{category}.pt"


def thresholds_path(category: str) -> Path:
    return RESULTS_DIR / f"thresholds_{category}.json"


def metrics_path(category: str) -> Path:
    return RESULTS_DIR / f"metrics_{category}.json"
