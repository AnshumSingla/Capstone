"""95% bootstrap confidence intervals for every CV run (experiment 5).

    python src/bootstrap_ci.py                      # all runs found under model/
    python src/bootstrap_ci.py --runs checkpoints_cv_multisite checkpoints_research/adv_age

Resamples subjects with replacement inside every (repeat, fold) test set, stratified by class,
so the fold structure (each fold's own model and threshold) is kept. Reports the fold-mean AUC,
sensitivity and specificity at the inner-validation threshold, and the spline age-residual AUC.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_baseline import age_residual

MODEL = Path(__file__).resolve().parents[1]


def boot(g, B, rng):
    folds = [f for _, f in g.groupby(["rep", "fold"])]
    idx = [(np.flatnonzero(f.y.values == 1), np.flatnonzero(f.y.values == 0)) for f in folds]
    aucs, sens, spec = [], [], []
    for _ in range(B):
        fa, tp, fn, tn, fp = [], 0, 0, 0, 0
        for f, (pos, neg) in zip(folds, idx):
            s = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            y, p, t = f.y.values[s], f.p.values[s], f.thr.values[s] if "thr" in f else np.full(len(s), 0.5)
            fa.append(roc_auc_score(y, p))
            pred = p >= t
            tp += (pred & (y == 1)).sum(); fn += (~pred & (y == 1)).sum()
            tn += (~pred & (y == 0)).sum(); fp += (pred & (y == 0)).sum()
        aucs.append(np.mean(fa)); sens.append(tp / (tp + fn)); spec.append(tn / (tn + fp))
    return aucs, sens, spec


def summarise(path, B, rng):
    oof = pd.read_csv(path / "oof_predictions.csv")
    out = {}
    if not ({"arm", "inputs"} <= set(oof.columns) or {"features", "model"} <= set(oof.columns)):
        return None  # other format (e.g. checkpoints_cv_d1)
    group_cols = ["arm", "inputs"] if "arm" in oof else ["features", "model"]
    for key, g in oof.groupby(group_cols):
        a, s, sp = boot(g, B, rng)
        point = np.mean([roc_auc_score(f.y, f.p) for _, f in g.groupby(["rep", "fold"])])
        sub = g.groupby("subject_id").agg(p=("p", "mean"), y=("y", "first"), age=("age", "first"))
        ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        out["|".join(key)] = dict(auc=round(float(point), 3), auc_ci=ci(a), sens_ci=ci(s), spec_ci=ci(sp),
                                  sens=round(float(np.mean(s)), 3), spec=round(float(np.mean(sp)), 3),
                                  age_residual_auc=round(float(roc_auc_score(sub.y, age_residual(sub.p.values, sub.age.values))), 3))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    runs = [MODEL / r for r in a.runs] if a.runs else sorted(
        p.parent for p in MODEL.glob("checkpoints_*/**/oof_predictions.csv") if "smoke" not in str(p))
    rng = np.random.default_rng(0)
    allres = {}
    for r in runs:
        res = summarise(r, a.B, rng)
        if res is not None:
            allres[str(r.relative_to(MODEL)).replace("\\", "/")] = res
    out = MODEL / "checkpoints_research" / "bootstrap_ci.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(allres, indent=2), encoding="utf-8")
    lines = ["| run | arm/inputs | AUC [95% CI] | sens [CI] | spec [CI] | AUC beyond age |", "|---|---|---|---|---|---|"]
    for run, res in allres.items():
        for k, v in res.items():
            lines.append(f"| {run} | {k} | {v['auc']:.3f} [{v['auc_ci'][0]:.3f}–{v['auc_ci'][1]:.3f}] | "
                         f"{v['sens']:.2f} [{v['sens_ci'][0]:.2f}–{v['sens_ci'][1]:.2f}] | "
                         f"{v['spec']:.2f} [{v['spec_ci'][0]:.2f}–{v['spec_ci'][1]:.2f}] | {v['age_residual_auc']:.3f} |")
    (MODEL / "checkpoints_research" / "bootstrap_ci.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
