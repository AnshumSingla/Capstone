"""Objectives 2-3: SVM vs NRBO-SVM on per-site features, single-site vs multi-site fusion, glucose regression
with a Clarke Error Grid, and SHAP / LIME explanations.

    "data collection/.venv/Scripts/python.exe" model/src/site_models.py [--quick]

Needs model/checkpoints_research/site_features/features.npz (src/site_features.py).

Experiments
  A. Real D1 feet, all 167 subjects, 10-fold stratified CV x 3 repeats. Feature sets: first-order+GLCM,
     CNN (frozen MobileNetV3, PCA 16 per block inside the pipeline), both, both + clinical (age, BMI, sex),
     clinical only. Models: SVM tuned by grid search, SVM tuned by NRBO. AUC beyond age (cubic spline) too.
  B. Synthetic subjects (1000), 10-fold CV: each site alone vs early fusion of all sites (and without the tongue,
     which carries no diabetes effect by design). Fusion gain = fused minus best single site, paired by fold.
  C. Glucose regression (synthetic; real D1 glucose is NHANES-matched, not the patients' own): SVR grid vs
     NRBO-SVR, face only (as in Wu et al. 2025) and all sites fused. MAE, RMSE, MARD, Clarke Error Grid zones.
  D. SHAP (kernel explainer) for the real-feet model and per-site attribution in the fused synthetic model;
     LIME for one control and one diabetic real subject.

NRBO = Newton-Raphson-based optimiser (Sowmya et al. 2024), used by Wu et al. (2025) to tune an SVM. Here it
searches log10 C and log10 gamma (plus log10 epsilon for SVR) to maximise inner 3-fold CV AUC (or minimise RMSE).
Inner CV only ever sees the outer training fold.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_baseline import age_residual  # noqa: E402
from src.multisite import CAPSTONE  # noqa: E402

warnings.filterwarnings("ignore")
FEAT = CAPSTONE / "model" / "checkpoints_research" / "site_features"
SITES = ("feet", "hands", "face", "tongue")
GRID_C = 10.0 ** np.arange(-1, 3)        # 0.1 .. 100
GRID_G = 10.0 ** np.arange(-3, 1)        # 1e-3 .. 1  (features standardised)
GRID_E = (1.0, 5.0)                      # SVR epsilon on the mg/dL scale (target standardised -> /SD)


# ---------------------------------------------------------------- NRBO
def nrbo(f, lb, ub, pop=10, iters=12, df=0.6, seed=0):
    """Newton-Raphson-based optimiser (Sowmya, Premkumar & Jangir 2024), minimisation.
    Newton-Raphson search rule (NRSR) + trap avoidance operator (TAO) with deciding factor df."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d = len(lb)
    cache = {}

    def ev(x):
        k = tuple(np.round(x, 3))
        if k not in cache:
            cache[k] = f(x)
        return cache[k]

    X = lb + rng.random((pop, d)) * (ub - lb)
    fit = np.array([ev(x) for x in X])
    for it in range(iters):
        delta = (1 - 2 * (it + 1) / iters) ** 5
        ib, iw = fit.argmin(), fit.argmax()
        xb, xw = X[ib].copy(), X[iw].copy()
        for i in range(pop):
            r1, r2 = rng.choice([j for j in range(pop) if j != i], 2, replace=False)
            a, b = rng.random(), rng.random()
            rho = a * (xb - X[i]) + b * (X[r1] - X[r2])
            dx = rng.random(d) * np.abs(xb - X[i])
            den = 2 * (xw + xb - 2 * X[i])
            den = np.where(np.abs(den) < 1e-9, 1e-9, den)
            nrsr = rng.standard_normal(d) * (xw - xb) * dx / den
            nrsr = np.clip(nrsr, -(ub - lb), ub - lb)
            x1 = X[i] - nrsr + rho
            x2 = xb - nrsr + rho
            x3 = X[i] - delta * (x2 - x1)
            r = rng.random()
            xn = r * (r * x1 + (1 - r) * x2) + (1 - r) * x3
            if rng.random() < df:  # trap avoidance operator
                th1, th2 = rng.uniform(-1, 1, d), rng.uniform(-0.5, 0.5, d)
                beta = rng.random() < 0.5
                mu1 = 3 * rng.random() if beta else 1.0
                mu2 = rng.random() if beta else 1.0
                base = xn if mu1 < mu2 else xb
                xn = base + th1 * (mu1 * xb - mu2 * X[i]) + th2 * delta * (mu1 * X.mean(0) - mu2 * X[i])
            xn = np.clip(xn, lb, ub)
            fn = ev(xn)
            if fn < fit[i]:
                X[i], fit[i] = xn, fn
    ib = fit.argmin()
    return X[ib], fit[ib], len(cache)


# ---------------------------------------------------------------- pipelines
def preprocessor(blocks):
    """blocks: list of (name, column indices, kind) with kind 'hc' | 'cnn' | 'clin'."""
    tr = []
    for name, cols, kind in blocks:
        if kind == "cnn":
            tr.append((name, make_pipeline(StandardScaler(), PCA(16, random_state=0)), cols))
        else:
            tr.append((name, StandardScaler(), cols))
    return ColumnTransformer(tr)


def inner_auc(X, y, blocks, C, g, seed):
    sk = StratifiedKFold(3, shuffle=True, random_state=seed)
    aucs = []
    for tr, va in sk.split(X, y):
        m = Pipeline([("p", preprocessor(blocks)), ("m", SVC(C=C, gamma=g, class_weight="balanced"))])
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.decision_function(X[va])))
    return float(np.mean(aucs))


def inner_rmse(X, y, blocks, C, g, e, seed):
    kf = KFold(3, shuffle=True, random_state=seed)
    err = []
    for tr, va in kf.split(X):
        mu, sd = y[tr].mean(), y[tr].std()
        m = Pipeline([("p", preprocessor(blocks)), ("m", SVR(C=C, gamma=g, epsilon=e / sd))])
        m.fit(X[tr], (y[tr] - mu) / sd)
        err.append(np.sqrt(np.mean((m.predict(X[va]) * sd + mu - y[va]) ** 2)))
    return float(np.mean(err))


def fit_classifier(X, y, blocks, tuner, seed, budget):
    t0 = time.time()
    if tuner == "grid":
        scores = {(C, g): inner_auc(X, y, blocks, C, g, seed) for C in GRID_C for g in GRID_G}
        (C, g), best = max(scores.items(), key=lambda kv: kv[1])
        n_eval = len(scores)
    else:
        x, fbest, n_eval = nrbo(lambda p: -inner_auc(X, y, blocks, 10 ** p[0], 10 ** p[1], seed),
                                [-2, -4], [3, 1], pop=budget[0], iters=budget[1], seed=seed)
        C, g, best = 10 ** x[0], 10 ** x[1], -fbest
    m = Pipeline([("p", preprocessor(blocks)), ("m", SVC(C=C, gamma=g, class_weight="balanced"))]).fit(X, y)
    return m, dict(C=float(C), gamma=float(g), inner_auc=float(best), n_eval=n_eval, sec=round(time.time() - t0, 1))


def fit_regressor(X, y, blocks, tuner, seed, budget):
    if tuner == "grid":
        scores = {(C, g, e): inner_rmse(X, y, blocks, C, g, e, seed) for C in GRID_C for g in GRID_G for e in GRID_E}
        (C, g, e), best = min(scores.items(), key=lambda kv: kv[1])
    else:
        x, best, _ = nrbo(lambda p: inner_rmse(X, y, blocks, 10 ** p[0], 10 ** p[1], 10 ** p[2], seed),
                          [-2, -4, -1], [3, 1, 1.3], pop=budget[0], iters=budget[1], seed=seed)
        C, g, e = 10 ** x
    mu, sd = y.mean(), y.std()
    m = Pipeline([("p", preprocessor(blocks)), ("m", SVR(C=C, gamma=g, epsilon=e / sd))]).fit(X, (y - mu) / sd)
    return (m, mu, sd), dict(C=float(C), gamma=float(g), epsilon=float(e), inner_rmse=float(best))


# ---------------------------------------------------------------- feature assembly
def assemble(F, rows, parts):
    """parts: list of ('hc'|'cnn', site) or ('clin', None) -> X, blocks."""
    mats, blocks, names, k = [], [], [], 0
    for kind, site in parts:
        if kind == "clin":
            m = F["clin"][rows]
            nm = ["age", "bmi", "sex_m"]
        else:
            m = F[f"{kind}_{site}"][rows]
            nm = [f"{site}:{c}" for c in (F["hc_names_feet"] if site == "feet" else F["hc_names"])] if kind == "hc" \
                else [f"{site}:cnn{j}" for j in range(m.shape[1])]
        mats.append(m)
        names += nm
        blocks.append((f"{kind}_{site}", list(range(k, k + m.shape[1])), kind))
        k += m.shape[1]
    return np.hstack(mats).astype(np.float64), blocks, names


# ---------------------------------------------------------------- Clarke Error Grid
def clarke_zone(ref, pred):
    """Clarke et al. (1987) zones, both values in mg/dL."""
    if (ref <= 70 and pred <= 70) or (0.8 * ref <= pred <= 1.2 * ref):
        return "A"
    if (ref >= 180 and pred <= 70) or (ref <= 70 and pred >= 180):
        return "E"
    if (70 <= ref <= 290 and pred >= ref + 110) or (130 <= ref <= 180 and pred <= (7 / 5) * ref - 182):
        return "C"
    if (ref >= 240 and 70 <= pred <= 180) or (ref <= 175 / 3 and 70 <= pred <= 180) or \
            (175 / 3 <= ref <= 70 and pred >= (6 / 5) * ref):
        return "D"
    return "B"


def clarke_plot(ref, pred, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    zones = np.array([clarke_zone(r, p) for r, p in zip(ref, pred)])
    col = {"A": "#15803d", "B": "#ca8a04", "C": "#ea580c", "D": "#dc2626", "E": "#7f1d1d"}
    for z in "ABCDE":
        k = zones == z
        if k.any():
            ax.scatter(ref[k], pred[k], s=9, c=col[z], label=f"{z}: {k.mean() * 100:.1f}%", alpha=.7, lw=0)
    L = 400
    kw = dict(color="#334155", lw=0.8)
    ax.plot([0, L], [0, L], ls=":", **kw)
    ax.plot([0, 175 / 3], [70, 70], **kw); ax.plot([175 / 3, L / 1.2], [70, L], **kw)
    ax.plot([70, 70], [84, L], **kw); ax.plot([0, 70], [180, 180], **kw); ax.plot([70, 290], [180, L], **kw)
    ax.plot([70, 70], [0, 56], **kw); ax.plot([70, L], [56, 320], **kw)
    ax.plot([180, 180], [0, 70], **kw); ax.plot([180, L], [70, 70], **kw)
    ax.plot([240, 240], [70, 180], **kw); ax.plot([240, L], [180, 180], **kw)
    ax.plot([130, 180], [0, 70], **kw)
    for z, (x, y) in {"A": (30, 15), "B": (370, 260), "B ": (280, 370), "C": (160, 370), "C ": (160, 15),
                      "D": (30, 140), "D ": (370, 120), "E": (30, 370), "E ": (370, 15)}.items():
        ax.text(x, y, z.strip(), fontsize=12, color="#475569")
    ax.set(xlim=(0, L), ylim=(0, L), xlabel="Reference glucose (mg/dL)", ylabel="Predicted glucose (mg/dL)",
           title=title)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.9), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return {z: float((zones == z).mean()) for z in "ABCDE"}


# ---------------------------------------------------------------- experiments
def cv_classify(F, rows, y, parts, tuner, folds, repeats, budget, age=None):
    X, blocks, _ = assemble(F, rows, parts)
    jobs = []
    for rep in range(repeats):
        sk = StratifiedKFold(folds, shuffle=True, random_state=100 + rep)
        jobs += [(rep, k, tr, te) for k, (tr, te) in enumerate(sk.split(X, y))]

    def one(rep, k, tr, te):
        m, info = fit_classifier(X[tr], y[tr], blocks, tuner, seed=rep * 100 + k, budget=budget)
        s = m.decision_function(X[te])
        pred = (s > 0).astype(int)
        return rep, te, s, pred, info

    res = Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs)
    oof = np.zeros((repeats, len(y)))
    fold_auc, sens, spec, infos = [], [], [], []
    for rep, te, s, pred, info in res:
        oof[rep, te] = s
        fold_auc.append(roc_auc_score(y[te], s))
        infos.append(info)
    for rep in range(repeats):
        p = (oof[rep] > 0).astype(int)
        sens.append(p[y == 1].mean()); spec.append(1 - p[y == 0].mean())
    score = oof.mean(0)
    out = dict(fold_auc_mean=float(np.mean(fold_auc)), fold_auc_sd=float(np.std(fold_auc)),
               fold_aucs=[float(a) for a in fold_auc],
               pooled_auc=float(np.mean([roc_auc_score(y, oof[r]) for r in range(repeats)])),
               sens=float(np.mean(sens)), spec=float(np.mean(spec)),
               median_C=float(np.median([i["C"] for i in infos])), median_gamma=float(np.median([i["gamma"] for i in infos])),
               mean_evals=float(np.mean([i["n_eval"] for i in infos])), mean_sec=float(np.mean([i["sec"] for i in infos])))
    if age is not None:
        out["auc_beyond_age"] = float(roc_auc_score(y, age_residual(score, age)))
    return out


def cv_regress(F, rows, yv, parts, tuner, folds, budget):
    X, blocks, _ = assemble(F, rows, parts)
    kf = KFold(folds, shuffle=True, random_state=7)

    def one(k, tr, te):
        (m, mu, sd), info = fit_regressor(X[tr], yv[tr], blocks, tuner, seed=k, budget=budget)
        return te, m.predict(X[te]) * sd + mu, info

    res = Parallel(n_jobs=-1)(delayed(one)(k, tr, te) for k, (tr, te) in enumerate(kf.split(X)))
    pred = np.zeros(len(yv))
    for te, p, _ in res:
        pred[te] = p
    return pred, dict(mae=float(mean_absolute_error(yv, pred)), rmse=float(np.sqrt(np.mean((pred - yv) ** 2))),
                      mard=float(np.mean(np.abs(pred - yv) / yv) * 100), r=float(stats.pearsonr(yv, pred)[0]),
                      baseline_mae_predict_mean=float(np.mean(np.abs(yv - yv.mean()))))


def paired_gain(a, b):
    d = np.asarray(a) - np.asarray(b)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)],
                p=float(stats.ttest_rel(a, b).pvalue))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 folds, 1 repeat, tiny NRBO budget (smoke test)")
    ap.add_argument("--only", default="ABCD")
    a = ap.parse_args()
    folds, repeats, budget = (3, 1, (4, 3)) if a.quick else (10, 3, (10, 12))
    out_dir = FEAT / ("quick" if a.quick else "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(FEAT / "features.npz")
    cols = json.loads((FEAT / "columns.json").read_text())
    subj = pd.read_csv(FEAT / "subjects.csv")
    F = {k: z[k] for k in z.files}
    F["hc_names"], F["hc_names_feet"] = cols["hc"], cols["hc_feet"]
    F["clin"] = np.c_[subj.age, subj.bmi, (subj.sex == "M").astype(float)]
    real = np.where(subj.source == "hybrid")[0]
    syn = np.where(subj.source == "synthetic")[0]
    syn = syn[np.all([np.isfinite(F[f"hc_{s}"][syn]).all(1) for s in SITES], axis=0)]
    results = json.loads((out_dir / "results.json").read_text()) if (out_dir / "results.json").exists() else {}

    def save():
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    # ---- A: real feet
    if "A" in a.only:
        y, age = subj.Diabetic.values[real], subj.age.values[real]
        sets = {"stat+GLCM": [("hc", "feet")], "CNN": [("cnn", "feet")],
                "stat+GLCM+CNN": [("hc", "feet"), ("cnn", "feet")],
                "stat+GLCM+CNN+clinical": [("hc", "feet"), ("cnn", "feet"), ("clin", None)],
                "clinical only": [("clin", None)]}
        results["A_real_feet"] = {}
        for name, parts in sets.items():
            for tuner in ("grid", "nrbo"):
                t0 = time.time()
                r = cv_classify(F, real, y, parts, tuner, folds, repeats, budget,
                                age=None if "clin" in str(parts) else age)
                results["A_real_feet"][f"{name}|{tuner}"] = r
                print(f"A {name:24s} {tuner:5s} AUC {r['fold_auc_mean']:.3f}±{r['fold_auc_sd']:.3f} pooled "
                      f"{r['pooled_auc']:.3f} sens {r['sens']:.2f} spec {r['spec']:.2f} beyond-age "
                      f"{r.get('auc_beyond_age', float('nan')):.2f}  ({time.time() - t0:.0f}s)", flush=True)
                save()

    # ---- B: synthetic sites vs fusion
    if "B" in a.only:
        y = subj.Diabetic.values[syn]
        results["B_synthetic_sites"] = {}
        configs = {}
        for feats in ("stat+GLCM", "CNN", "stat+GLCM+CNN"):
            kinds = {"stat+GLCM": ["hc"], "CNN": ["cnn"], "stat+GLCM+CNN": ["hc", "cnn"]}[feats]
            for s in SITES:
                configs[f"{s}|{feats}"] = [(k, s) for k in kinds]
            configs[f"fused (all 4)|{feats}"] = [(k, s) for s in SITES for k in kinds]
            configs[f"fused (no tongue)|{feats}"] = [(k, s) for s in SITES[:3] for k in kinds]
        for name, parts in configs.items():
            for tuner in ("grid", "nrbo"):
                t0 = time.time()
                r = cv_classify(F, syn, y, parts, tuner, folds, 1, budget)
                results["B_synthetic_sites"][f"{name}|{tuner}"] = r
                print(f"B {name:32s} {tuner:5s} AUC {r['fold_auc_mean']:.3f}±{r['fold_auc_sd']:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save()
        gains = {}
        B = results["B_synthetic_sites"]
        for feats in ("stat+GLCM", "CNN", "stat+GLCM+CNN"):
            for tuner in ("grid", "nrbo"):
                best = max(SITES, key=lambda s: B[f"{s}|{feats}|{tuner}"]["fold_auc_mean"])
                for fz in ("fused (all 4)", "fused (no tongue)"):
                    gains[f"{fz} vs {best}|{feats}|{tuner}"] = paired_gain(
                        B[f"{fz}|{feats}|{tuner}"]["fold_aucs"], B[f"{best}|{feats}|{tuner}"]["fold_aucs"])
        results["B_fusion_gain"] = gains
        save()

    # ---- C: glucose regression
    if "C" in a.only:
        yv = subj.Glucose_mgdL.values[syn].astype(float)
        results["C_glucose"] = {}
        for name, parts in {"face only (stat+GLCM+CNN)": [("hc", "face"), ("cnn", "face")],
                            "all sites fused (stat+GLCM+CNN)": [(k, s) for s in SITES for k in ("hc", "cnn")],
                            "all sites fused + clinical": [(k, s) for s in SITES for k in ("hc", "cnn")] + [("clin", None)]
                            }.items():
            for tuner in ("grid", "nrbo"):
                pred, r = cv_regress(F, syn, yv, parts, tuner, folds, budget)
                tag = f"{name}|{tuner}"
                r["clarke"] = clarke_plot(yv, pred, f"{name}, {'NRBO-SVR' if tuner == 'nrbo' else 'SVR'}",
                                          out_dir / f"clarke_{'face' if 'face' in name else 'fused_clin' if 'clinical' in name else 'fused'}_{tuner}.png")
                results["C_glucose"][tag] = r
                print(f"C {tag:44s} MAE {r['mae']:.1f} RMSE {r['rmse']:.1f} MARD {r['mard']:.1f}% r {r['r']:.2f} "
                      f"Clarke A {r['clarke']['A'] * 100:.0f}% A+B {(r['clarke']['A'] + r['clarke']['B']) * 100:.0f}%", flush=True)
                save()

    # ---- D: SHAP + LIME
    if "D" in a.only:
        explain(F, subj, real, syn, out_dir, results, quick=a.quick)
        save()
    write_report(results, out_dir)


def explain(F, subj, real, syn, out_dir, results, quick=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    # real feet: stat+GLCM + clinical (interpretable features), NRBO-tuned SVM fitted on all 167
    y = subj.Diabetic.values[real]
    X, blocks, names = assemble(F, real, [("hc", "feet"), ("clin", None)])
    m, info = fit_classifier(X, y, blocks, "nrbo", seed=0, budget=(4, 3) if quick else (10, 12))
    bg = shap.kmeans(X, 10)
    ex = shap.KernelExplainer(m.decision_function, bg)
    sv = ex.shap_values(X if not quick else X[:20], nsamples=100 if quick else 300, silent=True)
    Xs = X if not quick else X[:20]
    imp = np.abs(sv).mean(0)
    order = np.argsort(imp)[::-1]
    results["D_shap_real_feet"] = {"top": [[names[i], float(imp[i])] for i in order[:15]], "svm": info}
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=names, max_display=15, show=False)
    plt.title("SHAP, real D1 feet: stat+GLCM + clinical (NRBO-SVM)", fontsize=10)
    plt.tight_layout(); plt.savefig(out_dir / "shap_real_feet.png", dpi=200); plt.close("all")

    # LIME: one control, one diabetic (closest to the median age of their class)
    lime = LimeTabularExplainer(X, feature_names=names, class_names=["control", "diabetic"], discretize_continuous=True,
                                random_state=0)
    from scipy.special import expit
    fn = lambda Z: np.c_[1 - expit(m.decision_function(Z)), expit(m.decision_function(Z))]  # noqa: E731
    lime_out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, cls in zip(axes, (0, 1)):
        idx = np.where(y == cls)[0]
        ages = subj.age.values[real][idx]
        i = idx[np.argmin(np.abs(ages - np.median(ages)))]
        e = lime.explain_instance(X[i], fn, num_features=8, num_samples=500 if quick else 3000)
        lst = e.as_list()
        lime_out[subj.subject_id.values[real][i]] = lst
        lab = [t for t, _ in lst][::-1]
        val = [v for _, v in lst][::-1]
        ax.barh(lab, val, color=["#b91c1c" if v > 0 else "#15803d" for v in val])
        ax.set_title(f"LIME, {subj.subject_id.values[real][i]} ({'diabetic' if cls else 'control'}, age "
                     f"{subj.age.values[real][i]:.0f})", fontsize=10)
        ax.axvline(0, color="#334155", lw=0.8)
        ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "lime_real_feet.png", dpi=200); plt.close(fig)
    results["D_lime_real_feet"] = lime_out

    # synthetic fused stat+GLCM: which site carries the decision (mean |SHAP| summed per site)
    ys = subj.Diabetic.values[syn]
    Xs_, blocks_s, names_s = assemble(F, syn, [("hc", s) for s in SITES])
    ms, _ = fit_classifier(Xs_, ys, blocks_s, "grid", seed=0, budget=None)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ys), 30 if quick else 150, replace=False)
    ex2 = shap.KernelExplainer(ms.decision_function, shap.kmeans(Xs_, 10))
    sv2 = ex2.shap_values(Xs_[pick], nsamples=200 if quick else 600, silent=True)
    per = {s: float(np.abs(sv2[:, [j for j, n in enumerate(names_s) if n.startswith(s + ":")]]).sum(1).mean())
           for s in SITES}
    tot = sum(per.values())
    results["D_shap_synthetic_sites"] = {s: v / tot for s, v in per.items()}
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(list(per), [v / tot * 100 for v in per.values()], color="#0f766e")
    ax.set_ylabel("share of mean |SHAP| (%)"); ax.set_title("Synthetic fused model: attribution per site", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / "shap_synthetic_sites.png", dpi=200); plt.close(fig)


def write_report(R, out_dir):
    L = ["# Site features, SVM vs NRBO-SVM, fusion, glucose (objectives 2-3)", "",
         "Generated by `model/src/site_models.py`. AUC = fold mean ± SD; sens/spec at the SVM decision boundary "
         "(class-balanced). NRBO = Newton-Raphson-based optimiser tuning log C and log gamma on inner 3-fold CV.", ""]
    if "A_real_feet" in R:
        L += ["## A. Real D1 feet (167 subjects, 10-fold x 3)", "",
              "| features | tuner | AUC | pooled AUC | sens | spec | AUC beyond age | median C / gamma | evals |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, r in R["A_real_feet"].items():
            n, t = k.split("|")
            L.append(f"| {n} | {'NRBO-SVM' if t == 'nrbo' else 'SVM (grid)'} | {r['fold_auc_mean']:.3f} ± {r['fold_auc_sd']:.3f} | "
                     f"{r['pooled_auc']:.3f} | {r['sens']:.2f} | {r['spec']:.2f} | "
                     f"{r['auc_beyond_age']:.2f} | {r['median_C']:.3g} / {r['median_gamma']:.3g} | {r['mean_evals']:.0f} |"
                     if "auc_beyond_age" in r else
                     f"| {n} | {'NRBO-SVM' if t == 'nrbo' else 'SVM (grid)'} | {r['fold_auc_mean']:.3f} ± {r['fold_auc_sd']:.3f} | "
                     f"{r['pooled_auc']:.3f} | {r['sens']:.2f} | {r['spec']:.2f} | – | {r['median_C']:.3g} / {r['median_gamma']:.3g} | {r['mean_evals']:.0f} |")
        L.append("")
    if "B_synthetic_sites" in R:
        L += ["## B. Synthetic subjects: single site vs fusion (10-fold)", "",
              "| site | stat+GLCM (SVM / NRBO) | CNN (SVM / NRBO) | stat+GLCM+CNN (SVM / NRBO) |", "|---|---|---|---|"]
        B = R["B_synthetic_sites"]
        for s in list(SITES) + ["fused (all 4)", "fused (no tongue)"]:
            cells = []
            for f in ("stat+GLCM", "CNN", "stat+GLCM+CNN"):
                g, n = B.get(f"{s}|{f}|grid"), B.get(f"{s}|{f}|nrbo")
                cells.append(f"{g['fold_auc_mean']:.3f} / {n['fold_auc_mean']:.3f}" if g and n else "–")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L += ["", "Fusion gain (AUC, fused minus best single site, paired over folds):", ""]
        for k, g in R.get("B_fusion_gain", {}).items():
            L.append(f"- {k}: {g['mean']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}], p = {g['p']:.3g}")
        L.append("")
    if "C_glucose" in R:
        L += ["## C. Glucose regression (synthetic; 10-fold)", "",
              "| inputs | model | MAE | RMSE | MARD % | r | Clarke A | A+B | predict-mean MAE |", "|---|---|---|---|---|---|---|---|---|"]
        for k, r in R["C_glucose"].items():
            n, t = k.split("|")
            c = r["clarke"]
            L.append(f"| {n} | {'NRBO-SVR' if t == 'nrbo' else 'SVR (grid)'} | {r['mae']:.1f} | {r['rmse']:.1f} | {r['mard']:.1f} | "
                     f"{r['r']:.2f} | {c['A'] * 100:.1f}% | {(c['A'] + c['B']) * 100:.1f}% | {r['baseline_mae_predict_mean']:.1f} |")
        L.append("")
    if "D_shap_real_feet" in R:
        L += ["## D. Explanations", "", "SHAP top features, real feet (mean |SHAP|):", ""]
        L += [f"{i + 1}. {n}: {v:.3f}" for i, (n, v) in enumerate(R["D_shap_real_feet"]["top"][:10])]
        L += ["", "Synthetic fused model, share of attribution per site: " +
              ", ".join(f"{s} {v * 100:.0f}%" for s, v in R["D_shap_synthetic_sites"].items()), ""]
    (out_dir / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
