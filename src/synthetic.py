"""Générateur de CSV SYNTHÉTIQUES au format CICIoT2023 (smoke-test / tests unitaires uniquement).
Les résultats obtenus dessus n'ont AUCUNE valeur scientifique."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_NAMES

# Labels alignés sur CATEGORIES = ["Benign", "DDoS", "Mirai", "Recon"]
LABELS = ["BenignTraffic", "DDoS-UDP_Flood", "Mirai-udpplain", "Recon-PortScan"]


def make_synthetic_csvs(out_dir, n_files=3, rows=2000, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slopes = rng.uniform(0.3, 1.2, size=(1, len(FEATURE_NAMES)))
    for i in range(n_files):
        lab = rng.choice(LABELS, size=rows, p=[0.25, 0.35, 0.20, 0.20])
        shift = np.array([LABELS.index(x) for x in lab])[:, None]
        X = np.abs(rng.normal(size=(rows, len(FEATURE_NAMES))) + shift * slopes)
        df = pd.DataFrame(X, columns=FEATURE_NAMES)
        df["Label"] = lab
        df.to_csv(out_dir / f"part-{i:05d}.csv", index=False)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--files", type=int, default=5)
    ap.add_argument("--rows", type=int, default=4000)
    a = ap.parse_args()
    print("CSV synthétiques écrits dans", make_synthetic_csvs(a.out, a.files, a.rows))