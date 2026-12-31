import json

import numpy as np
import pandas as pd

from .config import DATA_PROC


def load_meta():
    return json.loads((DATA_PROC / "meta.json").read_text())


def load_split(name):
    """Retourne X (float32), y (int), DataFrame complet pour 'train' | 'val' | 'test'."""
    meta = load_meta()
    df = pd.read_parquet(DATA_PROC / f"{name}.parquet")
    idx = {c: i for i, c in enumerate(meta["categories"])}
    X = df[meta["features"]].to_numpy(np.float32)
    y = df["category"].map(idx).to_numpy(np.int64)
    return X, y, df
