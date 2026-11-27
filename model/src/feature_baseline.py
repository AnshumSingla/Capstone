"""Hand-crafted angiosome-feature baseline on the SAME folds as cv_multisite.py (experiment 2b).

    python src/feature_baseline.py

Features from D1's own spreadsheet (per-foot mean of the whole foot and of 4 angiosomes: LCA, LPA, MCA, MPA):
  L/R-averaged temperatures, |L-R| asymmetry per region, region-minus-whole-foot "pattern" offsets.
BMI is missing for 27 D1 subjects (all diabetic): it is median-imputed from the training fold
(class-independent), never filled from class-matched NHANES rows.
TCI (thermal change index) is reported separately: by the D1 definition it is computed relative to
the control group's average, so it carries some label information.
Eval pool / folds / calibration subjects are identical to cv_multisite.py (2x5 folds, random_state 100+rep).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CAPSTONE = Path(__file__).resolve().parents[2]
REG = ["general", "LCA", "LPA", "MCA", "MPA"]


def age_residual(p, age):
    """Score minus a flexible (cubic spline) function of age: what the score says beyond age.
    A straight-line fit leaves nonlinear age information behind (age-only would still score > 0.5)."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import SplineTransformer
    a = np.asarray(age, float).reshape(-1, 1)
    f = make_pipeline(SplineTransformer(n_knots=5, degree=3), Ridge(alpha=1e-3)).fit(a, p)
    return np.asarray(p) - f.predict(a)


def features(m):
    f = pd.DataFrame({"subject_id": m.subject_id})
    for r in REG:
        f[f"mean_{r}"] = (m[f"L_{r}"] + m[f"R_{r}"]) / 2
        f[f"asym_{r}"] = (m[f"L_{r}"] - m[f"R_{r}"]).abs()
    for r in REG[1:]:
        f[f"pattern_{r}"] = f[f"mean_{r}"] - f["mean_general"]
    f["tci"] = (m.L_TCI + m.R_TCI) / 2
    f["age"], f["bmi"], f["sex_m"] = m.age, m.bmi, (m.sex == "M").astype(float)
    return f


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    meta = pd.read_csv(CAPSTONE / "dataset_builder" / "data" / "public" / "d1_plantar" / "metadata.csv")
    df = pd.read_csv(CAPSTONE / "dataset_builder" / "data" / "unified" / "patients.csv")
    real = df[df.source == "hybrid"]
    calib = real[real.split == "train"][["subject_id", "Diabetic"]]
    pool = real[real.split.isin(["val", "test"])].reset_index(drop=True)[["subject_id", "Diabetic"]]
    F = features(meta).set_index("subject_id")
    thermal = [c for c in F.columns if c.startswith(("mean_", "asym_", "pattern_"))]
    sets = {"age_only": ["age"], "thermal": thermal, "thermal+tci": thermal + ["tci"],
            "thermal+age/bmi/sex": thermal + ["age", "bmi", "sex_m"]}
    models = {"logreg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
              "gboost": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200)}
    rows = []
    for rep in range(2):
        skf = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
        for k, (tr, te) in enumerate(skf.split(pool, pool.Diabetic)):
            train = pd.concat([calib, pool.iloc[tr]])
            test = pool.iloc[te]
            for sname, cols in sets.items():
                for mname, mk in models.items():
                    if sname == "age_only" and mname == "gboost":
                        continue
                    clf = mk().fit(F.loc[train.subject_id, cols], train.Diabetic)
                    p = clf.predict_proba(F.loc[test.subject_id, cols])[:, 1]
                    rows += [dict(rep=rep, fold=k, features=sname, model=mname, subject_id=s, y=int(y),
                                  age=float(F.loc[s, "age"]), p=float(pp)) for s, y, pp in zip(test.subject_id, test.Diabetic, p)]
    oof = pd.DataFrame(rows)
    out = CAPSTONE / "model" / "checkpoints_research" / "feature_baseline"
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    res = {}
    for (s, m), g in oof.groupby(["features", "model"]):
        per = g.groupby(["rep", "fold"]).apply(lambda f: roc_auc_score(f.y, f.p), include_groups=False)
        sub = g.groupby("subject_id").agg(p=("p", "mean"), y=("y", "first"), age=("age", "first"))
        resid = age_residual(sub.p.values, sub.age.values)
        res[f"{s}|{m}"] = dict(fold_auc_mean=float(per.mean()), fold_auc_sd=float(per.std()),
                              age_residual_auc=float(roc_auc_score(sub.y, resid)))
    (out / "report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| features | model | AUC (fold mean ± sd) | AUC after removing age |", "|---|---|---|---|"]
    lines += [f"| {k.split('|')[0]} | {k.split('|')[1]} | {v['fold_auc_mean']:.3f} ± {v['fold_auc_sd']:.3f} | "
              f"{v['age_residual_auc']:.3f} |" for k, v in res.items()]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
