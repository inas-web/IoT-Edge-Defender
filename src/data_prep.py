"""Préparation des données CICIoT2023 : échantillonnage stratifié, nettoyage, audit, split sans fuite.

Usage : python -m src.data_prep --raw data/raw --frac 1.0 --max-per-class 60000
        python -m src.data_prep --raw data/raw --split-by-scenario  # split par scénario (anti-fuite intra-session)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import CATEGORIES, DATA_PROC, DATA_RAW, META_COLS, SEED, to_category


def _find_label_col(df):
    for c in df.columns:
        if c.strip().lower() == "label":
            return c
    raise ValueError("Colonne 'Label' introuvable dans le CSV")


def load_and_sample(raw_dir, frac, seed):
    """Lit chaque CSV, garde les catégories choisies et échantillonne `frac` par catégorie
    (échantillonnage proportionnel => les distributions de classes sont préservées)."""
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun CSV trouvé dans {raw_dir}. Voir README (téléchargement).")
    parts = []
    for i, f in enumerate(files):
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        lab = _find_label_col(df)
        df = df.rename(columns={lab: "label_raw"})
        df["category"] = df["label_raw"].map(to_category)
        df = df[df["category"].isin(CATEGORIES)]
        if df.empty:
            continue
        df = df.groupby("category", group_keys=False).sample(frac=frac, random_state=seed + i)
        df["source_file"] = f.name  # identifiant de scénario/partie conservé pour la traçabilité
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def clean(df, max_per_class, seed):
    feats = [c for c in df.columns if c not in META_COLS]
    report = {"rows_loaded": int(len(df))}
    df = df.copy()
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
    df = df.replace([np.inf, -np.inf], np.nan)
    report["rows_with_nan_or_inf"] = int(df[feats].isna().any(axis=1).sum())
    df = df.dropna(subset=feats)

    # Doublons exacts + conflits (mêmes features, labels différents) : source majeure de fuite train/test
    h = pd.util.hash_pandas_object(df[feats], index=False)
    nun = df.groupby(h.values)["category"].transform("nunique")
    report["rows_label_conflict_removed"] = int((nun > 1).sum())
    df, h = df[nun == 1], h[nun == 1]
    dup = h.duplicated()
    report["exact_duplicates_removed"] = int(dup.sum())
    df = df[~dup.values]

    if max_per_class:
        df = pd.concat([g.sample(min(len(g), max_per_class), random_state=seed)
                        for _, g in df.groupby("category")])
    report["constant_features"] = [c for c in feats if df[c].nunique() <= 1]
    report["rows_final"] = int(len(df))
    report["class_distribution"] = df["category"].value_counts().to_dict()
    return df.reset_index(drop=True), feats, report


def _split_random(df, seed):
    """Split stratifié 70/15/15 (baseline, rapide)."""
    train, tmp = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=seed)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["category"], random_state=seed)
    return train, val, test


def _split_by_scenario(df, seed):
    """Split par scénario (source_file) : aucun flux d'un même fichier dans train et test.
    Plus rigoureux : évite la fuite intra-session. La stratification par catégorie est
    approximative (GroupShuffleSplit ne stratifie pas), mais les distributions restent proches
    car chaque fichier CICIoT2023 est mono-label (une attaque par fichier)."""
    groups = df["source_file"].to_numpy()
    # 1er split : 70% train / 30% tmp
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(gss1.split(df, groups=groups))
    train, tmp = df.iloc[tr_idx], df.iloc[tmp_idx]
    # 2e split : tmp -> 50% val / 50% test (donc 15% / 15% du total)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    v_idx, te_idx = next(gss2.split(tmp, groups=tmp["source_file"].to_numpy()))
    val, test = tmp.iloc[v_idx], tmp.iloc[te_idx]
    return train, val, test


def prepare(raw_dir=DATA_RAW, out_dir=DATA_PROC, frac=1.0, max_per_class=60000,
            seed=SEED, split_by_scenario=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_sample(raw_dir, frac, seed)
    df, feats, report = clean(df, max_per_class, seed)

    if split_by_scenario:
        train, val, test = _split_by_scenario(df, seed)
        report["split_mode"] = "group_by_scenario"
    else:
        train, val, test = _split_random(df, seed)
        report["split_mode"] = "stratified_random"

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        report[f"{name}_distribution"] = part["category"].value_counts().to_dict()
        report[f"{name}_n_files"] = int(part["source_file"].nunique())

    # Vérification anti-fuite : aucun fichier ne doit traverser les splits
    tr_files = set(train["source_file"])
    va_files = set(val["source_file"])
    te_files = set(test["source_file"])
    report["scenario_overlap_train_test"] = sorted(tr_files & te_files)
    report["scenario_overlap_train_val"] = sorted(tr_files & va_files)
    report["scenario_overlap_val_test"] = sorted(va_files & te_files)

    # Note explicite : en mode stratified_random avec un seul fichier source, les overlaps
    # de scénario sont attendus et ne constituent PAS une fuite (la séparation est vérifiée
    # au niveau des lignes via hash dans test_no_leakage_between_splits).
    if not split_by_scenario and len(set(df["source_file"])) == 1:
        report["scenario_overlap_note"] = (
            "Un seul fichier source (Merged01.csv) : les overlaps de scénario sont "
            "attendus en mode stratified_random et ne constituent pas une fuite. "
            "La séparation train/val/test est vérifiée au niveau des lignes (hash)."
        )

    present = [c for c in CATEGORIES if c in set(df["category"])]
    meta = {"features": feats, "categories": present, "seed": seed, "frac": frac,
            "max_per_class": max_per_class, "split_by_scenario": split_by_scenario,
            "audit": report}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA_RAW))
    ap.add_argument("--out", default=str(DATA_PROC))
    ap.add_argument("--frac", type=float, default=1.0,
                    help="fraction échantillonnée par catégorie et par fichier (défaut 1.0 = tout)")
    ap.add_argument("--max-per-class", type=int, default=60000, help="0 = pas de plafond")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--split-by-scenario", action="store_true",
                    help="split par fichier/scénario (plus rigoureux, évite la fuite intra-session)")
    a = ap.parse_args()
    m = prepare(a.raw, a.out, a.frac, a.max_per_class or None, a.seed, a.split_by_scenario)
    print(json.dumps(m["audit"], indent=2))