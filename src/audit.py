"""Journal d'audit : trace toutes les décisions d'inférence (modèle, entrée, résultat, timestamp).
Format JSON Lines => facile à parser et à archiver."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_FILE = LOG_DIR / "audit.jsonl"

# Logger Python standard (rotation simple)
_logger = logging.getLogger("iot_edge_defender.audit")
if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    _h = logging.FileHandler(LOG_DIR / "audit.log", encoding="utf-8")
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    _logger.addHandler(_h)


def log_inference(models, n_flows, source, duration_ms, predictions_summary, user_note=""):
    """Enregistre une décision d'inférence dans audit.jsonl + audit.log.
    - models : liste des clés de modèles utilisés
    - n_flows : nombre de flux inférés
    - source : 'test_sample' | 'upload_csv' | 'demo'
    - duration_ms : durée totale de l'inférence
    - predictions_summary : dict {classe: count}
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "inference",
        "models": models,
        "n_flows": n_flows,
        "source": source,
        "duration_ms": round(duration_ms, 2),
        "predictions_summary": predictions_summary,
        "note": user_note,
    }
    with AUDIT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _logger.info(json.dumps(record, ensure_ascii=False))
    return record


def log_upload(filename, n_rows, n_cols, missing_cols=None):
    """Trace un upload CSV (traçabilité des entrées)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "upload",
        "filename": filename,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_cols": missing_cols or [],
    }
    with AUDIT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _logger.info(json.dumps(record, ensure_ascii=False))
    return record


def read_audit(limit=200):
    """Retourne les `limit` derniers enregistrements (pour le dashboard)."""
    if not AUDIT_FILE.exists():
        return []
    lines = AUDIT_FILE.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(l) for l in lines[-limit:]]