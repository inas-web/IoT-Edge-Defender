"""MLP PyTorch (early stopping sur le macro-F1 de VALIDATION, jamais sur le test). python -m src.train_dl"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .config import ARTIFACTS, RESULTS, SEED
from .data import load_meta, load_split
from .metrics import evaluate
from .models import IoTMLP, signed_log1p_np


def predict_proba(model, X, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs])), 1).numpy())
    return np.vstack(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # 1 thread => reproductibilité CPU et cohérence avec le benchmark "edge"
    torch.set_num_threads(1)

    classes = load_meta()["categories"]
    Xtr, ytr, _ = load_split("train")
    Xva, yva, _ = load_split("val")
    Xte, yte, _ = load_split("test")

    Z = signed_log1p_np(Xtr)  # statistiques calculées sur le TRAIN uniquement
    model = IoTMLP(Xtr.shape[1], len(classes), hidden=(128, 64))
    model.mean.copy_(torch.from_numpy(Z.mean(0)))
    model.std.copy_(torch.from_numpy(Z.std(0) + 1e-6))

    w = len(ytr) / (len(classes) * np.bincount(ytr, minlength=len(classes)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)

    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        f1 = f1_score(yva, predict_proba(model, Xva).argmax(1), average="macro")
        print(f"epoch {ep + 1:02d}  loss={loss.item():.4f}  val macro-F1={f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_features": Xtr.shape[1],
                "n_classes": len(classes), "hidden": [128, 64]}, ARTIFACTS / "mlp.pt")
    res = {"model": "mlp_torch", "train_seconds": time.time() - t0,
           "val": evaluate(yva, predict_proba(model, Xva), classes),
           "test": evaluate(yte, predict_proba(model, Xte), classes)}
    (RESULTS / "metrics_mlp_torch.json").write_text(json.dumps(res, indent=2))
    print(f"mlp_torch: test macro-F1={res['test']['macro_f1']:.4f}  FPR={res['test']['fpr']}")