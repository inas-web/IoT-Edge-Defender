"""Benchmark de tous les modèles disponibles : qualité (test) + coût d'inférence.
Chaque modèle est mesuré dans un processus neuf (mémoire propre).  python -m src.benchmark
Latence : 1 thread, échantillon unique (cas edge) ; débit : lot de 256."""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd


def _worker(key, n_single, batch):
    import psutil
    from .data import load_meta, load_split
    from .inference import load_predictor
    from .metrics import evaluate

    classes = load_meta()["categories"]
    X, y, _ = load_split("test")
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    pred, path = load_predictor(key)
    pred.predict_proba(X[:batch])  # warm-up
    rss1 = proc.memory_info().rss

    idx = np.random.default_rng(0).choice(len(X), n_single)
    lat = []
    for i in idx:
        x = X[i:i + 1]
        t = time.perf_counter()
        pred.predict_proba(x)
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)

    reps, xb = 5, X[:batch]
    t = time.perf_counter()
    for _ in range(reps):
        pred.predict_proba(xb)
    thr = reps * len(xb) / (time.perf_counter() - t)

    proba = np.vstack([pred.predict_proba(X[i:i + 4096]) for i in range(0, len(X), 4096)])
    m = evaluate(y, proba, classes)
    return {"model": key, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "fpr": m["fpr"],
            "attack_recall": m["attack_recall"], "size_mb": path.stat().st_size / 1e6,
            "ram_delta_mb": (rss1 - rss0) / 1e6, "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)),
            "throughput_sps": thr}


if __name__ == "__main__":
    from .config import RESULTS
    from .inference import available_models

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-single", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    rows = []
    for key in available_models():
        print("benchmark", key, "...", flush=True)
        with ctx.Pool(1) as pool:
            rows.append(pool.apply(_worker, (key, a.n_single, a.batch)))
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "benchmark.csv", index=False)
    print(df.round(4).to_string(index=False))
