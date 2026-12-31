#!/usr/bin/env bash
# Pipeline complet reproductible : données -> modèles -> ONNX -> benchmark -> figures -> importance
set -euo pipefail

FRAC=${FRAC:-1.0}          # surchargeable : FRAC=0.01 ./run_all.sh
MAX_PER_CLASS=${MAX_PER_CLASS:-60000}
SPLIT_BY_SCENARIO=${SPLIT_BY_SCENARIO:-0}  # 1 = split par scénario (anti-fuite intra-session)

SPLIT_FLAG=""
if [ "$SPLIT_BY_SCENARIO" = "1" ]; then
  SPLIT_FLAG="--split-by-scenario"
  echo "⚠️  Mode split par scénario activé (plus rigoureux, résultats possiblement plus bas)"
fi

echo "▶️  [1/7] Préparation des données (frac=$FRAC, max_per_class=$MAX_PER_CLASS)"
python -m src.data_prep --raw data/raw --frac "$FRAC" --max-per-class "$MAX_PER_CLASS" $SPLIT_FLAG

echo "▶️  [2/7] Baseline Random Forest"
python -m src.train_rf

echo "▶️  [3/7] MLP PyTorch"
python -m src.train_dl

echo "▶️  [4/7] Export ONNX (RF + MLP fp32/int8)"
python -m src.export_onnx

echo "▶️  [5/7] Benchmark"
python -m src.benchmark

echo "▶️  [6/7] Importance des variables (Random Forest)"
python feature_importance.py

echo "▶️  [7/7] Export des figures du rapport"
python - <<'PY'
from pathlib import Path
import pandas as pd
from src.config import RESULTS
from src.data import load_meta, load_split
from src.inference import load_predictor
from src.metrics import evaluate
from src.plots import save_all

meta = load_meta()
classes = meta["categories"]
X, y, _ = load_split("test")
bench = pd.read_csv(RESULTS / "benchmark.csv")
best = bench.loc[bench["macro_f1"].idxmax(), "model"]
pred, _ = load_predictor(best)
m = evaluate(y, pred.predict_proba(X), classes)
out = save_all(RESULTS, m["confusion_matrix"], classes, m["per_class"], bench)
print(f"Figures ({best}) -> {out}")
PY

echo "✅ Pipeline terminé."
echo "   Résultats : results/benchmark.csv, results/figures/*.png, results/feature_importance_rf_full.csv"
echo "   Dashboard : streamlit run app/dashboard.py"