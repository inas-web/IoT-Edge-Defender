import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support


def evaluate(y_true, proba, classes, benign_name="Benign"):
    """Macro-F1, recall par classe, FPR (bénin classé attaque), PR-AUC macro, matrice de confusion."""
    y_true = np.asarray(y_true)
    n = len(classes)
    labels = list(range(n))
    y_pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0
    out = {
        "n_samples": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f[present].mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    aps = [average_precision_score(y_true == k, proba[:, k]) for k in labels
           if (y_true == k).any() and (y_true != k).any()]
    out["pr_auc_macro"] = float(np.mean(aps)) if aps else None
    out["fpr"] = out["attack_recall"] = None
    if benign_name in classes:
        b = classes.index(benign_name)
        ben = y_true == b
        if ben.any():
            out["fpr"] = float((y_pred[ben] != b).mean())
        if (~ben).any():
            out["attack_recall"] = float((y_pred[~ben] != b).mean())
    return out
