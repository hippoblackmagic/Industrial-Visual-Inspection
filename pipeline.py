"""Convenience: train all three models for a category and evaluate them."""
import argparse

import autoencoder
import evaluation
import patchcore as pc_module
import train_resnet
import config as C
from dataset import make_splits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--resnet-epochs", type=int, default=None)
    ap.add_argument("--ae-epochs", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    train_resnet.train(a.category, epochs=a.resnet_epochs, pretrained=not a.no_pretrained)
    good = make_splits(a.category)["train_good"]
    pc = pc_module.PatchCore(pretrained=not a.no_pretrained)
    pc.fit(good); pc.save(a.category, len(good))
    autoencoder.train(a.category, epochs=a.ae_epochs)
    rep = evaluation.evaluate_category(a.category)
    print(evaluation.metrics_to_dataframe(rep).round(3).to_string(index=False))
