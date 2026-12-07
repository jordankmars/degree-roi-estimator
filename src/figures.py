"""Evaluation figures, generated from saved training outputs so that they can be redrawn without retraining.

Run from the project root:  .venv/bin/python src/figures.py
Reads outputs/test_predictions.parquet and outputs/metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from features import FAMILIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#2b5c8f", "#c0392b", "#8a8a8a", "#e08a1e", "#3a8f5c", "#7b4f9d"
LEGEND = {"Peer benchmark only": "Peer benchmark", "Logistic regression": "Logistic"}
CLF_MODELS = ["Peer benchmark only", "Logistic regression", "HGB direct", "HGB decomposed", "Ensemble"]


def style():
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "font.family": "Arial"})


def fig_classification(tp: pd.DataFrame, out: Path):
    y = tp.y_risk.values.astype(int)
    col = dict(zip(CLF_MODELS, [GREY, BLUE, GREEN, PURPLE, RED]))
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.55))
    for k in CLF_MODELS:
        p = tp[f"p_{k}"].values
        pr, rc_, _ = precision_recall_curve(y, p)
        ax[0].plot(rc_, pr, color=col[k], lw=1.7 if k == "Ensemble" else 1.1, label=f"{LEGEND.get(k, k)} ({average_precision_score(y, p):.3f})")
    ax[0].axhline(y.mean(), color="k", ls=":", lw=1)
    ax[0].text(0.02, y.mean() - 0.075, f"No skill ({y.mean():.3f})", fontsize=7.5)
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_ylim(0, 1.03)
    ax[0].set_title("(a) Precision-recall (AP in brackets)")
    # the lower-left corner is empty: every curve stays above 0.6 precision until recall 0.6
    ax[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.26), handlelength=1.3, labelspacing=0.25,
                 borderaxespad=0.2)
    for k in CLF_MODELS[1:]:
        fp_, mp_ = calibration_curve(y, tp[f"p_{k}"].values, n_bins=10, strategy="quantile")
        ax[1].plot(mp_, fp_, marker="o", ms=2.5, color=col[k], lw=1.1, label=k)
    ax[1].plot([0, 1], [0, 1], color="k", ls=":", lw=1)
    ax[1].set_xlabel("Mean predicted probability"); ax[1].set_ylabel("Observed share risky"); ax[1].set_title("(b) Calibration (deciles)")
    ax[1].legend(frameon=False, loc="upper left", handlelength=1.3, labelspacing=0.25)
    plt.tight_layout(); plt.savefig(out / "classification.png", dpi=300, bbox_inches="tight"); plt.close()


def fig_importance(M: dict, out: Path):
    shap_share, perm = M["shap_family"], M["permutation"]["drops"]
    fams = list(FAMILIES)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw={"width_ratios": [1.5, 1]})
    order = sorted(fams, key=lambda f: shap_share["Risk (classifier)"][f])
    yy = np.arange(len(order)); h = 0.27
    for j, (nm, c) in enumerate([("Risk (classifier)", RED), ("Debt head", ORANGE), ("Earnings head", BLUE)]):
        ax[0].barh(yy + (1 - j) * h, [shap_share[nm][f] * 100 for f in order], height=h, color=c, label=nm)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(order); ax[0].set_xlabel("Share of mean |SHAP| (%)")
    ax[0].set_title("(a) SHAP share by feature family"); ax[0].legend(frameon=False, loc="lower right")
    pk = sorted([k for k in perm if k != "Field + credential together"], key=lambda k: perm[k]["ap_drop"])
    ax[1].barh(pk, [perm[k]["ap_drop"] for k in pk], color=GREY)
    for i, k in enumerate(pk):
        ax[1].text(perm[k]["ap_drop"] + 0.006, i, f"{perm[k]['ap_drop']:.3f}", va="center", fontsize=7.5)
    ax[1].set_xlim(0, max(perm[k]["ap_drop"] for k in pk) * 1.32)
    ax[1].set_xlabel("Drop in average precision"); ax[1].set_title("(b) Shuffle raw inputs (ensemble)")
    plt.tight_layout(); plt.savefig(out / "importance.png", dpi=300, bbox_inches="tight"); plt.close()


def make_all(tp: pd.DataFrame, M: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_classification(tp, out)
    fig_importance(M, out)


if __name__ == "__main__":
    with open(ROOT / "outputs/metrics.json") as fh:
        metrics = json.load(fh)
    make_all(pd.read_parquet(ROOT / "outputs/test_predictions.parquet"), metrics, ROOT / "outputs/figures")
    print("figures written")
