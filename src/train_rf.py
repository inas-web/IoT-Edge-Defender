"""Baseline Random Forest (complet) + version compacte pour l'edge.  python -m src.train_rf"""
import json
import time

import joblib
from sklearn.ensemble import RandomForestClassifier

from .config import ARTIFACTS, RESULTS, SEED
from .data import load_meta, load_split
from .metrics import evaluate

CONFIGS = {
    "rf_full": dict(n_estimators=200, max_depth=None, min_samples_leaf=1),
    "rf_compact": dict(n_estimators=30, max_depth=12, min_samples_leaf=5),
}

if __name__ == "__main__":
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    classes = load_meta()["categories"]
    Xtr, ytr, _ = load_split("train")
    Xva, yva, _ = load_split("val")
    Xte, yte, _ = load_split("test")
    for name, cfg in CONFIGS.items():
        clf = RandomForestClassifier(**cfg, class_weight="balanced", n_jobs=-1, random_state=SEED)
        t0 = time.time()
        clf.fit(Xtr, ytr)
        train_s = time.time() - t0
        joblib.dump(clf, ARTIFACTS / f"{name}.joblib", compress=3)
        res = {"model": name, "config": cfg, "train_seconds": train_s,
               "val": evaluate(yva, clf.predict_proba(Xva), classes),
               "test": evaluate(yte, clf.predict_proba(Xte), classes)}
        (RESULTS / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))
        print(f"{name}: val macro-F1={res['val']['macro_f1']:.4f}  test macro-F1={res['test']['macro_f1']:.4f}  "
              f"FPR={res['test']['fpr']}")
