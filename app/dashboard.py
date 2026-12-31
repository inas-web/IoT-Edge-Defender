"""Dashboard Streamlit : inférence sur lots de trafic IoT, classement des attaques, comparatif,
et journal d'audit. Lancer :  streamlit run app/dashboard.py
"""
import sys
import time
import io
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from src.config import RESULTS, to_category
from src.data import load_meta, load_split
from src.inference import available_models, load_predictor
from src.metrics import evaluate
from src.audit import log_inference, log_upload, read_audit, LOG_DIR, AUDIT_FILE

st.set_page_config(
    page_title="IoT-Edge Defender",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
#  RESSOURCES EXTERNES
# ============================================================
st.markdown('<link rel="preconnect" href="https://fonts.googleapis.com">', unsafe_allow_html=True)
st.markdown(
    '<link rel="stylesheet" '
    'href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap">',
    unsafe_allow_html=True,
)
st.markdown(
    '<link rel="stylesheet" '
    'href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css">',
    unsafe_allow_html=True,
)

# ============================================================
#  PALETTE & CSS
# ============================================================
GREEN_DARK = "#0B3D2E"
GREEN = "#12805C"
GREEN_SOFT = "#DDF3E8"
YELLOW = "#FFC107"
YELLOW_SOFT = "#FFF3C4"
IVORY = "#FBFBF4"
TEXT = "#10261D"
MUTED = "#3E5A4C"

CSS = (
    "<style>"
    ":root{"
    "--primary-color: #12805C !important;"
    "--primary-background-color: #FBFBF4 !important;"
    "--secondary-background-color: #DDF3E8 !important;"
    "--text-color: #10261D !important;"
    "--font: 'Plus Jakarta Sans', sans-serif !important;"
    "}"

    ":root{--green-dark:#0B3D2E;--green:#12805C;--green-soft:#DDF3E8;"
    "--yellow:#FFC107;--yellow-soft:#FFF3C4;--ivory:#FBFBF4;"
    "--text:#10261D;--muted:#3E5A4C;--radius:22px;--radius-sm:14px;"
    "--shadow:0 12px 32px -12px rgba(11,61,46,0.25);"
    "--shadow-lg:0 20px 48px -16px rgba(255,193,7,0.30);}"

    "html,body,[class*='css'],.stMarkdown,p,span,div,label{"
    "font-family:'Plus Jakarta Sans',sans-serif;color:var(--text)!important;}"

    ".stApp{background:radial-gradient(1200px 600px at 0% -10%,rgba(255,193,7,0.10),transparent 60%),"
    "radial-gradient(1000px 500px at 100% 0%,rgba(18,128,92,0.12),transparent 55%),"
    "radial-gradient(800px 400px at 50% 100%,rgba(11,61,46,0.05),transparent 60%),"
    "var(--ivory)!important;}"

    "#MainMenu,footer,header,[data-testid='stToolbar']{visibility:hidden!important;height:0!important;}"

    "h1{font-family:'Space Grotesk',sans-serif!important;font-weight:800!important;"
    "font-size:2.6rem!important;letter-spacing:-1px;"
    "background:linear-gradient(120deg,#0B3D2E 0%,#12805C 50%,#FFC107 100%);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
    "background-clip:text;margin-bottom:6px!important;}"

    "h2,h3{font-family:'Space Grotesk',sans-serif!important;font-weight:700!important;"
    "color:var(--green-dark)!important;letter-spacing:-0.5px;}"

    "[data-testid='stCaptionContainer']{color:var(--muted)!important;"
    "font-size:0.95rem!important;font-weight:500;}"

    "i.bi{line-height:1;vertical-align:-0.125em;}"
    ".hero h1 i.bi,.creative-card h3 i.bi{margin-right:10px;}"

    ".ico-green{color:var(--green);}.ico-yellow{color:var(--yellow);}"
    ".ico-dark{color:var(--green-dark);}.ico-mint{color:#34d399;}"

    "section[data-testid='stSidebar']{background:linear-gradient(180deg,#fff9e6 0%,#f4fbf7 100%)!important;"
    "border-right:2px solid #e3ede6;}"

    ".hero{position:relative;padding:40px 36px;margin:-10px 0 28px 0;border-radius:28px;"
    "background:radial-gradient(circle at 20% 30%,rgba(255,193,7,0.18),transparent 40%),"
    "radial-gradient(circle at 80% 20%,rgba(18,128,92,0.22),transparent 40%),"
    "radial-gradient(circle at 50% 90%,rgba(11,61,46,0.18),transparent 40%),"
    "linear-gradient(135deg,#fffdf5 0%,#f4fbf7 100%);"
    "border:2px solid #fff;box-shadow:var(--shadow-lg);overflow:hidden;}"

    ".hero::before,.hero::after{content:'';position:absolute;border-radius:50%;"
    "filter:blur(40px);z-index:0;}"
    ".hero::before{width:220px;height:220px;background:rgba(255,193,7,.35);top:-80px;right:10%;}"
    ".hero::after{width:180px;height:180px;background:rgba(18,128,92,.35);bottom:-70px;left:8%;}"

    ".hero-content{position:relative;z-index:1;}"
    ".hero h1{margin-top:0!important;}"
    ".hero p{color:var(--muted)!important;font-size:1.05rem!important;margin-top:8px!important;}"

    ".pill{display:inline-flex;align-items:center;gap:7px;padding:7px 16px;border-radius:999px;"
    "font-size:0.82rem;font-weight:700;letter-spacing:0.2px;margin:4px 6px 4px 0;"
    "border:2px solid transparent;transition:transform 0.2s ease;}"
    ".pill:hover{transform:translateY(-2px);}"
    ".pill-green{background:var(--green-soft);color:#0B3D2E;border-color:#A7F3D0;}"
    ".pill-yellow{background:var(--yellow-soft);color:#B45309;border-color:#FDE68A;}"

    "button[data-baseweb='tab']{background:#ffffff!important;"
    "border:2px solid #e3ede6!important;border-radius:999px!important;"
    "color:var(--muted)!important;font-family:'Space Grotesk',sans-serif!important;"
    "font-weight:700!important;padding:11px 22px!important;margin-right:8px!important;"
    "transition:all 0.25s ease!important;}"

    "button[data-baseweb='tab']:hover{background:var(--yellow-soft)!important;"
    "color:#0B3D2E!important;border-color:#FDE68A!important;transform:translateY(-2px);}"

    "button[data-baseweb='tab'][aria-selected='true']{"
    "background:linear-gradient(120deg,#12805C 0%,#0B3D2E 100%)!important;"
    "color:#ffffff!important;border-color:transparent!important;"
    "box-shadow:0 8px 20px -6px rgba(18,128,92,0.5)!important;}"

    "button[data-baseweb='tab'][aria-selected='true'] i.bi{color:#ffffff!important;}"
    "[data-baseweb='tab-highlight']{display:none!important;}"

    ".creative-card{background:#ffffff;border:2px solid #e3ede6;"
    "border-radius:var(--radius);padding:26px 28px;margin-bottom:20px;"
    "box-shadow:var(--shadow);transition:transform 0.25s ease,box-shadow 0.25s ease;"
    "position:relative;overflow:hidden;}"

    ".creative-card:hover{transform:translateY(-3px);box-shadow:var(--shadow-lg);}"

    ".creative-card::before{content:'';position:absolute;left:0;top:0;bottom:0;width:6px;"
    "background:linear-gradient(180deg,#FFC107,#12805C);"
    "border-radius:6px 0 0 6px;}"

    ".creative-card h3{margin:0 0 6px 0!important;font-size:1.25rem!important;}"
    ".creative-card p{color:var(--muted)!important;margin:0!important;"
    "font-size:0.92rem!important;line-height:1.5;}"

    ".card-green{border-color:#A7F3D0;background:linear-gradient(135deg,#f4fbf7,#ffffff);}"
    ".card-yellow{border-color:#FDE68A;background:linear-gradient(135deg,#fffdf5,#ffffff);}"

    "[data-testid='stMetric']{background:linear-gradient(135deg,#ffffff,#fffdf5)!important;"
    "border:2px solid #e3ede6!important;border-radius:var(--radius)!important;"
    "padding:20px 22px!important;box-shadow:var(--shadow)!important;"
    "transition:transform 0.25s ease!important;}"

    "[data-testid='stMetric']:hover{transform:translateY(-3px);}"

    "[data-testid='stMetricLabel']{color:var(--muted)!important;font-weight:700!important;"
    "font-size:0.78rem!important;letter-spacing:0.8px!important;text-transform:uppercase!important;}"

    "[data-testid='stMetricValue']{color:var(--green-dark)!important;"
    "font-family:'Space Grotesk',sans-serif!important;font-weight:800!important;"
    "font-size:1.7rem!important;}"

    ".stButton>button{background:linear-gradient(120deg,#12805C 0%,#0B3D2E 100%)!important;"
    "color:var(--yellow)!important;border:none!important;border-radius:999px!important;"
    "padding:12px 28px!important;font-family:'Space Grotesk',sans-serif!important;"
    "font-weight:700!important;font-size:0.95rem!important;letter-spacing:0.3px!important;"
    "box-shadow:0 8px 24px -8px rgba(18,128,92,0.6)!important;"
    "transition:all 0.25s ease!important;display:inline-flex!important;"
    "align-items:center;gap:8px;}"

    ".stButton>button, .stButton>button p { color: #FFFFFF !important; }"
    ".stButton>button [data-testid='stIconMaterial'] { color: #FFFFFF !important; fill: #FFFFFF !important; }"

    ".stButton>button:hover{transform:translateY(-2px) scale(1.02);"
    "box-shadow:0 12px 28px -8px rgba(11,61,46,0.7)!important;}"
    ".stButton>button i.bi{color:var(--yellow)!important;}"

    ".stSelectbox div[data-baseweb='select']>div,.stNumberInput input,"
    ".stTextArea textarea,.stTextInput input{background:#ffffff!important;"
    "border:2px solid #e3ede6!important;border-radius:var(--radius-sm)!important;"
    "color:var(--text)!important;font-family:'Plus Jakarta Sans',sans-serif!important;"
    "padding:10px 14px!important;transition:all 0.2s ease!important;}"

    ".stSelectbox div[data-baseweb='select']>div:focus-within,"
    ".stNumberInput input:focus,.stTextArea textarea:focus{"
    "border-color:var(--green)!important;box-shadow:0 0 0 4px rgba(18,128,92,0.15)!important;}"

    "label{color:var(--muted)!important;font-weight:700!important;"
    "font-size:0.85rem!important;letter-spacing:0.3px!important;}"

    ".stSlider [role='slider']{background:linear-gradient(120deg,#12805C,#0B3D2E)!important;"
    "border:3px solid #ffffff!important;"
    "box-shadow:0 4px 12px rgba(18,128,92,0.4)!important;}"

    ".stSlider div[data-baseweb='slider'] div { background-color: var(--green) !important; }"

    "div[role='radiogroup'] [data-baseweb='radio'] div:first-child { border-color: var(--green) !important; }"
    "div[role='radiogroup'] [data-baseweb='radio'] div:first-child div { background-color: var(--green) !important; }"

    "[data-testid='stMultiSelect'] [data-baseweb='tag'] {"
    "   background-color: var(--green-dark) !important;"
    "   color: var(--yellow) !important;"
    "   border: 1px solid var(--green) !important;"
    "   border-radius: 8px !important;"
    "}"
    "[data-testid='stMultiSelect'] [data-baseweb='tag'] span {"
    "   color: var(--yellow) !important;"
    "   font-weight: 700 !important;"
    "}"
    "[data-testid='stMultiSelect'] [data-baseweb='tag'] svg {"
    "   fill: var(--yellow) !important;"
    "}"
    "[data-testid='stMultiSelect'] [data-baseweb='tag'] svg:hover {"
    "   fill: #ffffff !important;"
    "}"

    ".custom-alert{background:var(--green-soft);border-left:6px solid var(--green);"
    "border-radius:var(--radius-sm);padding:14px 18px;font-weight:600;color:var(--green-dark);"
    "display:flex;align-items:center;gap:10px;margin-bottom:15px;}"

    "[data-testid='stJson']{background:#f4fbf7!important;border:2px solid #e3ede6!important;"
    "border-radius:var(--radius-sm)!important;padding:12px!important;}"

    "hr{border:none!important;height:2px!important;"
    "background:linear-gradient(90deg,transparent,#e3ede6,transparent)!important;"
    "margin:28px 0!important;}"

    "::-webkit-scrollbar{width:12px;height:12px;}"
    "::-webkit-scrollbar-track{background:var(--ivory);}"
    "::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#12805C,#0B3D2E);"
    "border-radius:8px;border:3px solid var(--ivory);}"

    "@keyframes fadeUp{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:translateY(0);}}"
    ".creative-card,[data-testid='stMetric'],.hero{animation:fadeUp 0.5s ease both;}"
    "</style>"
)
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================
#  HELPERS
# ============================================================
def icon(name: str, color: str = "green") -> str:
    return f'<i class="bi bi-{name} ico-{color}"></i>'


def pill(text: str, kind: str = "green", icon_name: str | None = None) -> str:
    ic = f'<i class="bi bi-{icon_name}"></i>' if icon_name else ""
    return f'<span class="pill pill-{kind}">{ic}{text}</span>'


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def show_df(df, **kw):
    """Affiche un DataFrame pleine largeur."""
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def fig_to_streamlit(fig, use_container_width=True):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    st.image(buf, use_container_width=use_container_width)


# ============================================================
#  CHARGEMENT
# ============================================================
try:
    meta = load_meta()
except FileNotFoundError:
    st.error("Données non préparées. Lancez d'abord : python -m src.data_prep")
    st.stop()

classes, feats = meta["categories"], meta["features"]
models = available_models()
if not models:
    st.error("Aucun modèle trouvé dans artifacts/. Lancez train_rf / train_dl / export_onnx.")
    st.stop()


# ============================================================
#  HERO
# ============================================================
chips = "".join(
    f'<span class="pill pill-yellow" style="margin-right: 8px;">{c}</span>' for c in classes
)

hero_html = (
    f'<div class="hero">'
    f'<div class="hero-content">'
    f'<h1>{icon("shield-lock-fill", "green")} IoT-Edge Defender</h1>'
    f'<p>Détection d\'attaques IoT (CICIoT2023) · comparaison de modèles compacts pour l\'edge</p>'
    f'<div style="margin-top:18px;">'
    f'{pill("Random Forest", "green", "diagram-3-fill")}'
    f'{pill("Deep Learning MLP", "green", "cpu-fill")}'
    f'{pill("ONNX Runtime", "green", "lightning-charge-fill")}'
    f'{pill("Latence & Edge", "yellow", "stopwatch-fill")}'
    f'{pill("Journal d\'audit", "yellow", "journal-text")}'
    f'</div>'
    f'<div style="margin-top:15px;font-size:0.85rem;opacity:0.75;font-weight:600;">'
    f'Classes analysées :</div>'
    f'<div style="margin-top:5px;">{chips}</div>'
    f'</div></div>'
)
st.markdown(hero_html, unsafe_allow_html=True)


# ============================================================
#  KPI GLOBAUX
# ============================================================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Modèles disponibles", len(models))
k2.metric("Classes de trafic", len(classes))
k3.metric("Features par flux", len(feats))
k4.metric("Événements d'audit", len(read_audit(limit=10000)))


# ============================================================
#  ONGLETS
# ============================================================
tab_inf, tab_bench, tab_audit = st.tabs([
    "Inférence sur un lot",
    "Benchmark précision / taille / latence",
    "Journal d'audit",
])


# ============================================================
#  ONGLET 1 : INFÉRENCE
# ============================================================
with tab_inf:
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        with st.container(border=True):
            section(f"{icon('gear-fill', 'green')} Paramètres")
            chosen = st.multiselect("Modèle(s)", models, default=models[:1])
            source = st.radio("Source du lot", ["Échantillon du jeu de test", "Upload CSV"])
            if source == "Échantillon du jeu de test":
                n = st.slider("Taille du lot", 100, 20000, 2000, step=100)
                seed = st.number_input("Seed", 0, 9999, 0)
            else:
                up = st.file_uploader(
                    "CSV de flux (colonnes de features CICIoT2023, 'Label' optionnel)",
                    type="csv",
                )

            go = st.button(
                "Lancer l'inférence",
                type="primary",
                disabled=not chosen,
                icon=":material/play_arrow:",
            )

    if go:
        y_true = None
        source_key = "test_sample"
        if source == "Échantillon du jeu de test":
            X, y, df = load_split("test")
            idx = np.random.default_rng(int(seed)).choice(len(X), min(n, len(X)), replace=False)
            Xb, y_true, ids = X[idx], y[idx], idx
        elif up is not None:
            source_key = "upload_csv"
            raw = pd.read_csv(up)
            raw.columns = [c.strip() for c in raw.columns]
            missing = [f for f in feats if f not in raw.columns]
            # Traçabilité de l'upload (même si colonnes manquantes)
            log_upload(up.name, len(raw), len(raw.columns), missing_cols=missing)
            if missing:
                st.error(f"Colonnes manquantes : {missing[:5]}...")
                st.stop()
            Xb = raw[feats].to_numpy(np.float32)
            Xb = np.nan_to_num(Xb, nan=0.0, posinf=0.0, neginf=0.0)
            ids = raw.index.to_numpy()
            lab = next((c for c in raw.columns if c.lower() in ("label", "category")), None)
            if lab:
                cats = raw[lab].map(lambda v: v if v in classes else to_category(v))
                if cats.isin(classes).all():
                    y_true = cats.map({c: i for i, c in enumerate(classes)}).to_numpy()
        else:
            st.warning("Chargez un fichier CSV.")
            st.stop()

        runs = {}
        for key in chosen:
            pred = load_predictor(key)[0]
            t = time.perf_counter()
            proba = pred.predict_proba(Xb)
            runs[key] = {"proba": proba, "ms": (time.perf_counter() - t) * 1000}

        # --- Journal d'audit : trace la décision d'inférence ---
        total_ms = sum(r["ms"] for r in runs.values())
        first_proba = next(iter(runs.values()))["proba"]
        pred_counts = pd.Series([classes[i] for i in first_proba.argmax(1)]).value_counts().to_dict()
        log_inference(
            models=chosen,
            n_flows=len(Xb),
            source=source_key,
            duration_ms=total_ms,
            predictions_summary=pred_counts,
        )

        st.session_state["run"] = {
            "runs": runs,
            "y": y_true,
            "ids": ids,
            "n": len(Xb),
            "source": source_key,
        }

    run = st.session_state.get("run")
    with c2:
        if run:
            rows = []
            for key, r in run["runs"].items():
                row = {
                    "modèle": key,
                    "latence lot (ms)": round(r["ms"], 1),
                    "ms / flux": round(r["ms"] / run["n"], 4),
                }
                if run["y"] is not None:
                    m = evaluate(run["y"], r["proba"], classes)
                    row.update({
                        "macro-F1": round(m["macro_f1"], 4),
                        "FPR": m["fpr"] and round(m["fpr"], 4),
                        "rappel attaques": m["attack_recall"] and round(m["attack_recall"], 4),
                    })
                rows.append(row)

            section(f"Comparatif sur {run['n']} flux")
            show_df(pd.DataFrame(rows), hide_index=True)

            detail = st.selectbox("Modèle détaillé", list(run["runs"]))
            proba = run["runs"][detail]["proba"]
            pred_idx = proba.argmax(1)
            out = pd.DataFrame({
                "flux": run["ids"],
                "classe prédite": [classes[i] for i in pred_idx],
                "confiance": proba.max(1).round(4),
            })

            if run["y"] is not None:
                out["classe réelle"] = [classes[i] for i in run["y"]]
                out["erreur"] = out["classe prédite"] != out["classe réelle"]

            a, b = st.columns(2, gap="large")
            with a:
                section("Classement des attaques détectées")
                st.bar_chart(out["classe prédite"].value_counts(), color=GREEN)
            if run["y"] is not None:
                m = evaluate(run["y"], proba, classes)
                with b:
                    section("Matrice de confusion")
                    fig, ax = plt.subplots(figsize=(5.4, 4.4))
                    fig.patch.set_facecolor("#ffffff")
                    cm_cmap = LinearSegmentedColormap.from_list(
                        "vm", [IVORY, YELLOW_SOFT, YELLOW, GREEN, GREEN_DARK]
                    )
                    cm = np.array(m["confusion_matrix"])
                    ax.imshow(cm, cmap=cm_cmap)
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
                    fig_to_streamlit(fig)

                section("Rappel / précision par classe")
                show_df(pd.DataFrame(m["per_class"]).T.round(4))

                section("Flux mal classés (les plus confiants d'abord)")
                show_df(
                    out[out["erreur"]].sort_values("confiance", ascending=False).head(200),
                    hide_index=True,
                )
            else:
                show_df(out.head(500), hide_index=True)
        else:
            st.markdown(
                f'<div class="custom-alert">'
                f'<i class="bi bi-info-circle-fill ico-green"></i> '
                f'Choisissez un ou plusieurs modèles puis cliquez sur <b>Lancer l\'inférence</b>.'
                f'</div>',
                unsafe_allow_html=True,
            )


# ============================================================
#  ONGLET 2 : BENCHMARK
# ============================================================
with tab_bench:
    f = RESULTS / "benchmark.csv"
    if not f.exists():
        st.info("Lancez : python -m src.benchmark")
    else:
        bdf = pd.read_csv(f)
        section("Tableau comparatif")
        show_df(bdf.round(4), hide_index=True)

        section("Compromis performance / latence")
        graph_df = bdf.set_index("model")[["macro_f1", "p95_ms"]].copy()
        graph_df.columns = ["Précision (Macro-F1)", "Latence (p95 ms)"]
        st.bar_chart(
            graph_df,
            color=[GREEN, YELLOW],
            height=400,
            use_container_width=True,
        )
        st.caption(
            "Un bon modèle doit avoir une haute précision (vert) et une faible latence (jaune)."
        )

        a, b = st.columns(2, gap="large")
        with a:
            section("Taille du modèle (Mo)")
            st.bar_chart(bdf.set_index("model")["size_mb"], color=YELLOW)
        with b:
            section("Latence p50 / p95 (ms)")
            st.bar_chart(bdf.set_index("model")[["p50_ms", "p95_ms"]], color=[GREEN, YELLOW])


# ============================================================
#  ONGLET 3 : JOURNAL D'AUDIT
# ============================================================
with tab_audit:
    section(f"Journal d'audit")
    st.caption(
        "Chaque inférence et chaque upload CSV sont tracés automatiquement "
        "(timestamp UTC, modèles, nombre de flux, résumé des prédictions)."
    )

    logs = read_audit(limit=200)
    if not logs:
        st.markdown(
            f'<div class="custom-alert">'
            f'<i class="bi bi-info-circle-fill ico-green"></i> '
            f'Aucune entrée d\'audit. Lancez une inférence pour générer des logs.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Fichier : `{AUDIT_FILE}` — {len(logs)} derniers événements (max 200 affichés)")

        audit_df = pd.DataFrame(logs)
        # Aplatir predictions_summary pour un affichage lisible
        if "predictions_summary" in audit_df.columns:
            audit_df["predictions_summary"] = audit_df["predictions_summary"].apply(
                lambda d: json.dumps(d, ensure_ascii=False) if isinstance(d, dict) else d
            )
        # Colonnes préférées en premier
        preferred = ["timestamp", "event", "models", "n_flows", "source", "duration_ms",
                     "predictions_summary", "filename", "missing_cols", "note"]
        cols = [c for c in preferred if c in audit_df.columns] + [
            c for c in audit_df.columns if c not in preferred
        ]
        audit_df = audit_df[cols]

        show_df(audit_df.iloc[::-1], hide_index=True)  # plus récent en haut

        # Téléchargement du journal complet
        if AUDIT_FILE.exists():
            st.download_button(
                "Télécharger le journal complet (JSONL)",
                data=AUDIT_FILE.read_bytes(),
                file_name="audit.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
            )