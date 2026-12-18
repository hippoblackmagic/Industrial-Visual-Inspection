"""Supervised Normal/Defective classifier: transfer learning with a pretrained ResNet."""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torchvision import models

import config as C
from dataset import make_loader, make_splits


def build_resnet(arch: str = "resnet18", pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """ImageNet-pretrained ResNet with the final FC replaced by a 2-class head."""
    if arch not in ("resnet18", "resnet50"):
        raise ValueError("arch must be 'resnet18' or 'resnet50'")
    try:
        model = models.get_model(arch, weights="DEFAULT" if pretrained else None)
    except Exception as exc:  # most often: no internet to download weights
        raise RuntimeError(
            f"Could not load pretrained {arch} weights ({exc}). Check your internet connection "
            "or pass --no-pretrained (much worse accuracy).") from exc
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 2))
    return model


def load_resnet(category: str, device=C.DEVICE) -> nn.Module:
    path = C.model_path("ResNet", category)
    if not path.exists():
        raise FileNotFoundError(f"Missing ResNet weights: {path}. Run: python train_resnet.py --category {category}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_resnet(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    losses, probs, labels = [], [], []
    with torch.set_grad_enabled(train):
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(loss.item() * len(y))
            probs.append(torch.softmax(logits, 1)[:, 1].detach().cpu().numpy())
            labels.append(y.cpu().numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    pred = (probs >= 0.5).astype(int)
    out = dict(loss=sum(losses) / len(labels), acc=accuracy_score(labels, pred),
               f1=f1_score(labels, pred, zero_division=0))
    out["auroc"] = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return out


def train(category: str, arch=None, epochs=None, batch_size=None, pretrained=True, seed=C.SEED):
    cfg = dict(C.RESNET_CFG)
    arch, epochs, batch_size = arch or cfg["arch"], epochs or cfg["epochs"], batch_size or cfg["batch_size"]
    torch.manual_seed(seed); np.random.seed(seed)
    splits = make_splits(category, seed)
    labels = np.array([s.label for s in splits["sup_train"]])
    counts = np.bincount(labels, minlength=2)
    if counts.min() == 0:
        raise RuntimeError("Supervised training needs both normal and defective samples.")
    print(f"[resnet] train n={len(labels)} (normal={counts[0]}, defective={counts[1]}) | "
          f"val n={len(splits['val'])} | device={C.DEVICE}")

    train_loader = make_loader(splits["sup_train"], batch_size, augment="strong", shuffle=True, drop_last=len(labels) > batch_size)
    val_loader = make_loader(splits["val"], batch_size) if splits["val"] else None

    model = build_resnet(arch, pretrained, cfg["dropout"]).to(C.DEVICE)
    weights = torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float32, device=C.DEVICE)  # class balance
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg["lr_backbone"]},
         {"params": head, "lr": cfg["lr_head"]}], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score, best_state, best_val, bad, history = -np.inf, None, {}, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = _run_epoch(model, train_loader, criterion, optimizer, C.DEVICE, True)
        scheduler.step()
        va = _run_epoch(model, val_loader, criterion, None, C.DEVICE, False) if val_loader else tr
        history.append({"epoch": ep, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        score = va["auroc"] if not np.isnan(va["auroc"]) else va["f1"]
        print(f"[resnet] ep {ep:02d}/{epochs} train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} "
              f"val_acc={va['acc']:.3f} val_f1={va['f1']:.3f} val_auroc={va['auroc']:.3f} ({time.time()-t0:.0f}s)")
        if score > best_score:
            best_score, best_state, best_val, bad = score, copy.deepcopy(model.state_dict()), va, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("[resnet] early stopping"); break

    out = C.model_path("ResNet", category)
    torch.save({"state_dict": best_state, "arch": arch, "category": category, "class_names": C.CLASS_NAMES,
                "image_size": C.IMAGE_SIZE, "val_metrics": best_val, "pretrained": pretrained}, out)
    pd.DataFrame(history).to_csv(C.RESULTS_DIR / f"resnet_history_{category}.csv", index=False)
    print(f"[resnet] saved best model -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the ResNet defect classifier")
    ap.add_argument("--category", required=True)
    ap.add_argument("--arch", choices=["resnet18", "resnet50"], default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    train(a.category, a.arch, a.epochs, a.batch_size, pretrained=not a.no_pretrained)
