import json

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_NAMES, to_category
from src.data_prep import prepare
from src.metrics import evaluate
from src.synthetic import make_synthetic_csvs


def test_to_category():
    assert to_category("BenignTraffic") == "Benign"
    assert to_category("DDoS-SYN_Flood") == "DDoS"
    assert to_category("DoS-UDP_Flood") == "DoS"
    assert to_category("Mirai-greeth_flood") == "Mirai"
    assert to_category("Recon-PortScan") == "Recon"
    assert to_category("VulnerabilityScan") == "Recon"
    assert to_category("XSS") == "Web"


@pytest.fixture()
def prepared(tmp_path):
    raw = make_synthetic_csvs(tmp_path / "raw", n_files=3, rows=1500, seed=1)
    # on injecte des doublons exacts pour vérifier leur suppression
    f = sorted(raw.glob("*.csv"))[0]
    df = pd.read_csv(f)
    pd.concat([df, df.head(50)]).to_csv(f, index=False)
    meta = prepare(raw, tmp_path / "proc", frac=1.0, max_per_class=None, seed=1)
    return tmp_path / "proc", meta


def test_prepare_filters_categories_and_dedups(prepared):
    proc, meta = prepared
    assert set(meta["categories"]) == {"Benign", "DDoS", "Mirai", "Recon"}  # DoS écartée
    assert meta["audit"]["exact_duplicates_removed"] >= 30
    assert set(meta["features"]) == set(FEATURE_NAMES)


def test_no_leakage_between_splits(prepared):
    proc, meta = prepared
    feats = meta["features"]
    hashes = {}
    for s in ["train", "val", "test"]:
        d = pd.read_parquet(proc / f"{s}.parquet")
        hashes[s] = set(pd.util.hash_pandas_object(d[feats], index=False))
    assert not hashes["train"] & hashes["test"]
    assert not hashes["train"] & hashes["val"]
    assert not hashes["val"] & hashes["test"]


def test_split_is_stratified(prepared):
    proc, meta = prepared
    tr = pd.read_parquet(proc / "train.parquet")["category"].value_counts(normalize=True)
    te = pd.read_parquet(proc / "test.parquet")["category"].value_counts(normalize=True)
    assert np.allclose(tr.sort_index().values, te.sort_index().values, atol=0.02)


def test_metrics_fpr_and_recall():
    classes = ["Benign", "DDoS"]
    y = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([[.9, .1], [.9, .1], [.9, .1], [.2, .8], [.1, .9], [.6, .4]])
    m = evaluate(y, proba, classes)
    assert m["fpr"] == pytest.approx(0.25)
    assert m["attack_recall"] == pytest.approx(0.5)
    assert 0 <= m["macro_f1"] <= 1


def test_rf_onnx_parity(tmp_path):
    pytest.importorskip("skl2onnx")
    pytest.importorskip("onnxruntime")
    from sklearn.ensemble import RandomForestClassifier
    from src.export_onnx import export_rf_onnx
    from src.inference import OnnxPredictor
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 8)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1)
    clf = RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0).fit(X, y)
    export_rf_onnx(clf, tmp_path / "rf.onnx", 8)
    p = OnnxPredictor(tmp_path / "rf.onnx").predict_proba(X)
    assert (p.argmax(1) == clf.predict_proba(X).argmax(1)).mean() > 0.99


def test_mlp_onnx_parity_and_int8(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from src.export_onnx import export_mlp_onnx, quantize_int8
    from src.inference import OnnxPredictor
    from src.models import IoTMLP
    model = IoTMLP(10, 3, hidden=(16, 8)).eval()
    X = np.abs(np.random.default_rng(0).normal(size=(64, 10))).astype(np.float32) * 100
    export_mlp_onnx(model, tmp_path / "m.onnx", 10)
    with torch.no_grad():
        ref = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
    p = OnnxPredictor(tmp_path / "m.onnx").predict_proba(X)
    assert np.abs(p - ref).max() < 1e-4
    quantize_int8(tmp_path / "m.onnx", tmp_path / "m8.onnx")
    p8 = OnnxPredictor(tmp_path / "m8.onnx").predict_proba(X)
    assert p8.shape == ref.shape


def test_split_by_scenario_no_overlap(tmp_path):
    """Vérifie que le split par scénario (--split-by-scenario) garantit l'absence de fuite
    entre train et test au niveau fichier/scénario."""
    raw = make_synthetic_csvs(tmp_path / "raw", n_files=6, rows=800, seed=3)
    meta = prepare(raw, tmp_path / "proc_sc", frac=1.0, max_per_class=None,
                   seed=3, split_by_scenario=True)
    assert meta["audit"]["split_mode"] == "group_by_scenario"
    assert meta["audit"]["scenario_overlap_train_test"] == []
    assert meta["audit"]["scenario_overlap_train_val"] == []
    assert meta["audit"]["scenario_overlap_val_test"] == []


def test_benchmark_columns_match_project_spec():
    """Vérifie que benchmark.csv contient toutes les colonnes exigées par la fiche projet :
    macro_f1, recall, latence p50/p95, mémoire, taille."""
    from src.config import RESULTS
    f = RESULTS / "benchmark.csv"
    if not f.exists():
        pytest.skip("benchmark.csv absent — lancer python -m src.benchmark")
    df = pd.read_csv(f)
    required = {"model", "macro_f1", "accuracy", "fpr", "attack_recall",
                "size_mb", "ram_delta_mb", "p50_ms", "p95_ms", "p99_ms", "throughput_sps"}
    missing = required - set(df.columns)
    assert not missing, f"Colonnes manquantes dans benchmark.csv : {missing}"
    assert len(df) >= 2, "Au moins baseline + 1 modèle attendu"
    assert df["macro_f1"].between(0, 1).all()
    assert (df["size_mb"] > 0).all()
    assert (df["p50_ms"] > 0).all()


def test_feature_importance_csv_columns():
    """Vérifie que feature_importance_rf_full.csv existe et contient les bonnes colonnes."""
    from src.config import RESULTS
    f = RESULTS / "feature_importance_rf_full.csv"
    if not f.exists():
        pytest.skip("feature_importance_rf_full.csv absent — lancer python feature_importance.py")
    df = pd.read_csv(f)
    assert set(["variable", "importance", "rang"]).issubset(df.columns)
    assert df["importance"].sum() == pytest.approx(1.0, abs=1e-6)
    assert df["rang"].is_monotonic_increasing