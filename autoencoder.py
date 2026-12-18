"""Convolutional autoencoder anomaly detector (trained on normal images only).

Defects are not reconstructed well by a model that only saw normal products, so the
per-pixel reconstruction error acts as an anomaly map.
"""
from __future__ import annotations

import argparse
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from dataset import make_loader, make_splits
from preprocessing import denormalize


def _down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True))


def _up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class ConvAutoencoder(nn.Module):
    """224x224x3 -> latent (64 x 7 x 7) -> 224x224x3 in [0, 1]. Input is ImageNet-normalised."""

    def __init__(self, latent_channels: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(_down(3, 32), _down(32, 64), _down(64, 128), _down(128, 256),
                                     _down(256, 256), nn.Conv2d(256, latent_channels, 1))
        self.decoder = nn.Sequential(nn.Conv2d(latent_channels, 256, 1), nn.ReLU(True),
                                     _up(256, 256), _up(256, 128), _up(128, 64), _up(64, 32),
                                     nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    @staticmethod
    def to_unit(x: torch.Tensor) -> torch.Tensor:
        return denormalize(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def error_map(self, x: torch.Tensor) -> torch.Tensor:
        """Per-pixel squared reconstruction error averaged over channels: [B, H, W]."""
        return ((self.to_unit(x) - self(x)) ** 2).mean(1)


def load_autoencoder(category: str, device=C.DEVICE) -> ConvAutoencoder:
    path = C.model_path("Autoencoder", category)
    if not path.exists():
        raise FileNotFoundError(f"Missing autoencoder weights: {path}. Run: python autoencoder.py --category {category}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ConvAutoencoder(ckpt["latent_channels"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def _epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            x = batch["image"].to(device)
            target, recon = model.to_unit(x), model(x)
            loss = F.mse_loss(recon, target) + 0.5 * F.l1_loss(recon, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x); n += len(x)
    return total / n


def train(category: str, epochs=None, batch_size=None, seed=C.SEED):
    cfg = dict(C.AE_CFG)
    epochs, batch_size = epochs or cfg["epochs"], batch_size or cfg["batch_size"]
    torch.manual_seed(seed)
    train_good = make_splits(category, seed)["train_good"]          # normal images only
    assert all(s.label == 0 for s in train_good)
    items = list(train_good)
    random.Random(seed).shuffle(items)
    n_val = max(1, len(items) // 10)                                # 10% of NORMAL images for early stopping
    val_s, tr_s = items[:n_val], items[n_val:]
    train_loader = make_loader(tr_s, batch_size, augment="light", shuffle=True, drop_last=len(tr_s) > batch_size)
    val_loader = make_loader(val_s, batch_size)
    print(f"[ae] train={len(tr_s)} val(normal)={len(val_s)} device={C.DEVICE}")

    model = ConvAutoencoder(cfg["latent_channels"]).to(C.DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, bad = np.inf, None, 0
    for ep in range(1, epochs + 1):
        tr, va = _epoch(model, train_loader, C.DEVICE, opt), _epoch(model, val_loader, C.DEVICE)
        sched.step(va)
        print(f"[ae] ep {ep:02d}/{epochs} train_loss={tr:.5f} val_loss={va:.5f}")
        if va < best:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("[ae] early stopping"); break
    torch.save({"state_dict": best_state, "latent_channels": cfg["latent_channels"], "category": category,
                "val_loss": best}, C.model_path("Autoencoder", category))
    print(f"[ae] saved -> {C.model_path('Autoencoder', category)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the convolutional autoencoder on normal images")
    ap.add_argument("--category", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()
    train(a.category, a.epochs, a.batch_size)
