"""PatchCore (Roth et al., 2022) - unsupervised anomaly detection trained on normal images only.

Pipeline: pretrained CNN -> mid-level feature maps (layer2+layer3) -> local neighbourhood
aggregation -> patch embeddings -> greedy k-center coreset memory bank. At test time the
anomaly score of every patch is its distance to the nearest memory-bank entry; the image
score is the maximum patch score and the patch-score map is upsampled to an anomaly map.
(The optional re-weighting step of the paper is omitted for simplicity.)
"""
from __future__ import annotations

import argparse
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm

import config as C
from dataset import make_loader, make_splits


class FeatureExtractor(nn.Module):
    """Frozen ImageNet backbone returning the requested intermediate layers."""

    def __init__(self, backbone: str, layers, pretrained: bool = True):
        super().__init__()
        try:
            net = models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        except Exception as exc:
            raise RuntimeError(f"Could not load pretrained {backbone} weights ({exc}). Check your internet "
                               "connection or use --no-pretrained.") from exc
        self.net, self.layers = net.eval(), tuple(layers)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        out = {}
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(n, name)(x)
            if name in self.layers:
                out[name] = x
            if len(out) == len(self.layers):
                break
        return out


def greedy_coreset(features: torch.Tensor, n_select: int, device, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Greedy k-center selection in a random low-dimensional projection. Returns selected indices."""
    n, d = features.shape
    if n_select >= n:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    z = (features @ (torch.randn(d, proj_dim, generator=g) / proj_dim ** 0.5)).to(device)
    selected = [int(torch.randint(n, (1,), generator=g))]
    min_d = torch.full((n,), float("inf"), device=device)
    last = z[selected[0]]
    for _ in tqdm(range(n_select - 1), desc="coreset", leave=False):
        min_d = torch.minimum(min_d, ((z - last) ** 2).sum(1))
        idx = int(torch.argmax(min_d))
        selected.append(idx)
        last = z[idx]
    return torch.tensor(selected)


class PatchCore:
    def __init__(self, cfg: dict = None, device=C.DEVICE, pretrained: bool = True):
        self.cfg = dict(cfg or C.PATCHCORE_CFG)
        self.device = device
        self.extractor = FeatureExtractor(self.cfg["backbone"], self.cfg["layers"], pretrained).to(device)
        self.memory_bank: torch.Tensor = None  # [M, D]

    # ------------------------------------------------------------ embedding
    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """[B,3,H,W] -> patch embeddings [B*h*w, D] and the feature-map size (h, w)."""
        feats = self.extractor(x.to(self.device))
        k, maps = self.cfg["pool_kernel"], []
        for name in self.cfg["layers"]:
            f = F.avg_pool2d(feats[name], k, stride=1, padding=k // 2)   # local neighbourhood aggregation
            maps.append(f)
        h, w = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == (h, w) else F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
                for m in maps]
        emb = torch.cat(maps, 1)                                          # [B, C, h, w]
        b, c = emb.shape[:2]
        emb = emb.permute(0, 2, 3, 1).reshape(-1, c)                      # [B*h*w, C]
        if c > self.cfg["target_dim"]:                                    # dimensionality reduction by pooling
            emb = F.adaptive_avg_pool1d(emb.unsqueeze(1), self.cfg["target_dim"]).squeeze(1)
        return emb, (h, w)

    # ------------------------------------------------------------- training
    def fit(self, samples, batch_size: int = None) -> None:
        assert all(s.label == 0 for s in samples), "PatchCore must be trained on NORMAL images only"
        loader = make_loader(samples, batch_size or self.cfg["batch_size"])
        chunks = []
        for batch in tqdm(loader, desc="embedding normal images"):
            chunks.append(self.embed(batch["image"])[0].cpu())
        feats = torch.cat(chunks)
        if len(feats) > self.cfg["max_candidates"]:
            g = torch.Generator().manual_seed(C.SEED)
            feats = feats[torch.randperm(len(feats), generator=g)[: self.cfg["max_candidates"]]]
        n_select = min(self.cfg["max_memory"], max(1, int(len(feats) * self.cfg["coreset_ratio"])))
        print(f"[patchcore] {len(feats)} candidate patches -> coreset of {n_select}")
        idx = greedy_coreset(feats, n_select, self.device)
        self.memory_bank = feats[idx].to(self.device)

    # ------------------------------------------------------------ inference
    def _nn_distance(self, q: torch.Tensor) -> torch.Tensor:
        out, k = [], self.cfg["n_neighbors"]
        for chunk in q.split(1024):
            d = torch.cdist(chunk, self.memory_bank)
            out.append(d.min(1).values if k == 1 else d.topk(k, largest=False).values.mean(1))
        return torch.cat(out)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Returns image scores [B] and anomaly maps [B, H, W] (float32, in embedding-distance units)."""
        if self.memory_bank is None:
            raise RuntimeError("PatchCore memory bank is empty - call fit() or load().")
        b, (H, W) = x.shape[0], x.shape[-2:]
        emb, (h, w) = self.embed(x)
        emb = emb.view(b, h * w, -1)
        scores, maps = [], []
        for i in range(b):
            pm = self._nn_distance(emb[i]).view(1, 1, h, w)
            scores.append(pm.max().item())
            up = F.interpolate(pm, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            maps.append(cv2.GaussianBlur(up, (0, 0), self.cfg["blur_sigma"]))
        return np.array(scores, np.float32), np.stack(maps).astype(np.float32)

    # ----------------------------------------------------------- persistence
    def save(self, category: str, n_images: int) -> None:
        torch.save({"memory_bank": self.memory_bank.cpu(), "cfg": self.cfg, "category": category,
                    "n_train_images": n_images}, C.model_path("PatchCore", category))

    @classmethod
    def load(cls, category: str, device=C.DEVICE) -> "PatchCore":
        path = C.model_path("PatchCore", category)
        if not path.exists():
            raise FileNotFoundError(f"Missing PatchCore memory bank: {path}. Run: python patchcore.py --category {category}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        pc = cls(ckpt["cfg"], device)
        pc.memory_bank = ckpt["memory_bank"].to(device)
        return pc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the PatchCore memory bank from normal images")
    ap.add_argument("--category", required=True)
    ap.add_argument("--backbone", choices=["resnet18", "resnet50", "wide_resnet50_2"], default=None)
    ap.add_argument("--coreset-ratio", type=float, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    cfg = dict(C.PATCHCORE_CFG)
    if a.backbone: cfg["backbone"] = a.backbone
    if a.coreset_ratio: cfg["coreset_ratio"] = a.coreset_ratio
    torch.manual_seed(C.SEED)
    train_good = make_splits(a.category)["train_good"]      # normal images only
    pc = PatchCore(cfg, pretrained=not a.no_pretrained)
    pc.fit(train_good)
    pc.save(a.category, len(train_good))
    print(f"[patchcore] saved -> {C.model_path('PatchCore', a.category)}")
