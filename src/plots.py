"""Génération des figures du rapport (matrice de confusion, rappel/précision par classe,
comparatif benchmark). Appelé par run_all.sh : from src.plots import save_all."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend non-interactif (headless / CI)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Palette cohérente avec le dashboard
GREEN_DARK = "#0B3D2E"
GREEN = "#12805C"
GREEN_SOFT = "#DDF3E8"
YELLOW = "#FFC107"
YELLOW_SOFT = "#FFF3C4"
IVORY = "#FBFBF4"
TEXT = "#10261D"
MUTED = "#3E5A4C"


def _style_ax(ax):
    ax.set_facecolor("#ffffff")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.grid(axis="y", color="#e3ede6", linewidth=0.8)
    ax.set_axisbelow(True)


def save_confusion_matrix(out_dir, cm, classes, name="confusion_matrix.png"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    fig.patch.set_facecolor("#ffffff")
    cmap = LinearSegmentedColormap.from_list(
        "vm", [IVORY, YELLOW_SOFT, YELLOW, GREEN, GREEN_DARK]
    )
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", color=TEXT, fontsize=10)
    ax.set_yticks(range(len(classes)), classes, color=TEXT, fontsize=10)
    ax.set_xlabel("Prédit", color=TEXT, fontweight="bold", fontsize=11)
    ax.set_ylabel("Réel", color=TEXT, fontweight="bold", fontsize=11)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else GREEN_DARK,
                fontsize=10, fontweight="bold",
            )
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def save_per_class_metrics(out_dir, per_class, classes, name="per_class_metrics.png"):
    """Bar chart precision / recall / f1 par classe."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(per_class).T.reindex(classes)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df["precision"], w, label="Precision", color=GREEN)
    ax.bar(x, df["recall"], w, label="Recall", color=YELLOW)
    ax.bar(x + w, df["f1"], w, label="F1", color=GREEN_DARK)
    ax.set_xticks(x, df.index, rotation=20, ha="right", color=TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", color=TEXT, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    _style_ax(ax)
    fig.tight_layout()
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def save_benchmark_comparison(out_dir, bench, name="benchmark_comparison.png"):
    """Bar chart comparatif : macro-F1 (vert) vs latence p95 (jaune)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = bench.set_index("model")
    fig, ax1 = plt.subplots(figsize=(9.5, 4.6))
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(df))
    ax1.bar(x - 0.2, df["macro_f1"], 0.4, label="Macro-F1", color=GREEN)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Macro-F1", color=GREEN, fontweight="bold")
    ax1.tick_params(axis="y", colors=GREEN)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, df["p95_ms"], 0.4, label="Latence p95 (ms)", color=YELLOW)
    ax2.set_ylabel("Latence p95 (ms)", color="#B45309", fontweight="bold")
    ax2.tick_params(axis="y", colors="#B45309")
    ax1.set_xticks(x, df.index, rotation=25, ha="right", color=TEXT)
    ax1.set_facecolor("#ffffff")
    for s in ax1.spines.values():
        s.set_visible(False)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax1.grid(axis="y", color="#e3ede6", linewidth=0.8)
    ax1.set_axisbelow(True)
    # Légendes combinées
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def save_size_latency(out_dir, bench, name="size_latency.png"):
    """Deux sous-graphiques : taille (Mo) et latence p50/p95."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = bench.set_index("model")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.patch.set_facecolor("#ffffff")

    ax1.bar(df.index, df["size_mb"], color=YELLOW)
    ax1.set_title("Taille du modèle (Mo)", color=GREEN_DARK, fontweight="bold")
    ax1.tick_params(axis="x", rotation=25)
    _style_ax(ax1)

    x = np.arange(len(df))
    ax2.bar(x - 0.2, df["p50_ms"], 0.4, label="p50", color=GREEN)
    ax2.bar(x + 0.2, df["p95_ms"], 0.4, label="p95", color=YELLOW)
    ax2.set_xticks(x, df.index, rotation=25, ha="right")
    ax2.set_title("Latence p50 / p95 (ms)", color=GREEN_DARK, fontweight="bold")
    ax2.legend(frameon=False)
    _style_ax(ax2)

    fig.tight_layout()
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def save_all(out_dir, cm, classes, per_class, bench):
    """Point d'entrée appelé par run_all.sh. Retourne la liste des chemins générés."""
    out_dir = Path(out_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        save_confusion_matrix(out_dir, cm, classes),
        save_per_class_metrics(out_dir, per_class, classes),
        save_benchmark_comparison(out_dir, bench),
        save_size_latency(out_dir, bench),
    ]
    return [str(p) for p in paths]