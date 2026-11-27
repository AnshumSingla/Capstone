"""Probability calibration inside cross-validation (experiment 4).

    python src/calibration.py [--run checkpoints_research/main_calib]

For each (repeat, fold): fit Platt scaling (logistic regression on logit(p)) on that fold's
inner-validation predictions only, then apply it to the fold's test subjects. Compared with the raw
model output and with the threshold-shifted risk score used by predict.py. Metrics on pooled
out-of-fold predictions: Brier score, expected calibration error (ECE, 5 equal-count bins), and a
reliability plot. n is small (67 subjects x 2 repeats, 18 controls), so bins are coarse.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

MODEL = Path(__file__).resolve().parents[1]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=5):
    order = np.argsort(p)
    e = 0.0
    for idx in np.array_split(order, bins):
        e += len(idx) / len(p) * abs(y[idx].mean() - p[idx].mean())
    return float(e)


def curve(y, p, bins=5):
    order = np.argsort(p)
    return [(float(p[i].mean()), float(y[i].mean())) for i in np.array_split(order, bins)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints_research/main_calib")
    a = ap.parse_args()
    run = MODEL / a.run
    oof = pd.read_csv(run / "oof_predictions.csv")
    inner = pd.read_csv(run / "inner_val_predictions.csv")
    out = MODEL / "checkpoints_research" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    res, curves = {}, {}
    for inp in ("feet_only", "feet+tabular"):
        o = oof[oof.inputs == inp].copy()
        o["platt"] = np.nan
        for (rep, fold), g in o.groupby(["rep", "fold"]):
            iv = inner[(inner.rep == rep) & (inner.fold == fold) & (inner.inputs == inp)]
            lr = LogisticRegression(C=1.0).fit(logit(iv.p.values).reshape(-1, 1), iv.y.values)
            o.loc[g.index, "platt"] = lr.predict_proba(logit(g.p.values).reshape(-1, 1))[:, 1]
        o["shifted"] = 1 / (1 + np.exp(-(logit(o.p.values) - logit(o.thr.values))))
        y = o.y.values
        res[inp] = {}
        for col, name in (("p", "raw output"), ("shifted", "threshold-shifted (predict.py)"), ("platt", "Platt, fitted per fold")):
            p = o[col].values
            res[inp][name] = dict(brier=round(brier_score_loss(y, p), 4), ece=round(ece(y, p), 4),
                                  auc_pooled=round(roc_auc_score(y, p), 3), mean_pred=round(float(p.mean()), 3))
            curves[(inp, name)] = curve(y, p)
        res[inp]["prevalence"] = round(float(y.mean()), 3)
    (out / "calibration.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| inputs | score | Brier ↓ | ECE ↓ | pooled AUC | mean prediction |", "|---|---|---|---|---|---|"]
    for inp, r in res.items():
        for name, v in r.items():
            if name != "prevalence":
                lines.append(f"| {inp} | {name} | {v['brier']:.3f} | {v['ece']:.3f} | {v['auc_pooled']:.3f} | {v['mean_pred']:.3f} |")
        lines.append(f"| {inp} | (true prevalence) | | | | {r['prevalence']:.3f} |")
    (out / "calibration.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150)
    for ax, inp in zip(axes, ("feet_only", "feet+tabular")):
        ax.plot([0, 1], [0, 1], color="#7a8793", ls="--", lw=0.8)
        for name, col in (("raw output", "#7a8793"), ("threshold-shifted (predict.py)", "#d9480f"), ("Platt, fitted per fold", "#0b7a6e")):
            c = np.array(curves[(inp, name)])
            ax.plot(c[:, 0], c[:, 1], "o-", color=col, label=f"{name} (ECE {res[inp][name]['ece']:.2f})")
        ax.set_title(inp.replace("_", " "))
        ax.set_xlabel("mean predicted probability (5 equal-count bins)")
        ax.set_ylabel("observed fraction diabetic")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Calibration on real D1 subjects (out-of-fold, 2×5-fold CV)")
    fig.tight_layout()
    fig.savefig(out / "reliability.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
