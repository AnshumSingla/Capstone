"""Check the unified dataset and write data/unified/validation_report.md.

    python validate.py [--dataset data/unified]

1. Integrity: unique subjects, one split per subject, files present, ROI temps in range.
2. Effects re-measured from the images (not the latents) vs the cited config values.
3. Synthetic vs real: canthus vs PhysioNet D3, skin pixels vs our own FLIR images.
4. Learnability (sanity only) and train-synthetic -> test-real on D1 feet when available.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ks_2samp, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PUBLIC, UNIFIED, load_config, v

FEATURES = ["feet_asym", "feet_mean", "hands_mean", "hands_gradient", "face_canthus", "tongue_mean"]


def load(d, sid, site):
    temp = np.load(d / "images" / sid / f"{site}.npy")
    mask = np.asarray(Image.open(d / "images" / sid / f"{site}_mask.png"))
    return temp, mask


def measure(d, sid, sites):
    """Image-derived features: what a model could actually see."""
    f = {}
    if "feet" in sites:
        t, m = load(d, sid, "feet")
        l, r = t[m == 1].mean(), t[m == 2].mean()
        f.update(feet_L=l, feet_R=r, feet_asym=abs(l - r), feet_mean=(l + r) / 2)
    if "hands" in sites:
        t, m = load(d, sid, "hands")
        ys = np.nonzero(m)[0]
        lo, hi = np.percentile(ys, [20, 80])
        f.update(hands_mean=t[m > 0].mean(),
                 hands_gradient=t[(m > 0) & (np.arange(m.shape[0])[:, None] >= hi)].mean()
                 - t[(m > 0) & (np.arange(m.shape[0])[:, None] <= lo)].mean())
    if "face" in sites:
        t, m = load(d, sid, "face")
        f["face_canthus"] = t[m == 2].max()
    if "tongue" in sites:
        t, m = load(d, sid, "tongue")
        f["tongue_mean"] = t[m > 0].mean()
    return f


def d1_feet_features(d, sid):
    out = {}
    for side in ("L", "R"):
        p = d / "images" / sid / f"feet_{side}.npy"
        if not p.exists():
            return None
        a = np.load(p)
        out[side] = float(np.nanmean(a))  # background is NaN after fetch_public parsing
    return dict(feet_asym=abs(out["L"] - out["R"]), feet_mean=(out["L"] + out["R"]) / 2)


PATTERN = ["toes", "forefoot", "arch_medial", "arch_lateral", "heel"]


def _pattern_mean(per_foot):
    return {k: float(np.nanmean([f[k] for f in per_foot])) for k in PATTERN}


def synthetic_pattern(d, sid):
    from calibrate_feet import foot_offsets
    t, m = load(d, sid, "feet")
    return _pattern_mean([foot_offsets(np.where(m == lab, t, np.nan), side)[1] for side, lab in (("L", 1), ("R", 2))])


def real_pattern(d, sid):
    from calibrate_feet import foot_offsets
    return _pattern_mean([foot_offsets(np.load(d / "images" / sid / f"feet_{side}.npy"), side)[1] for side in ("L", "R")])


def auc_cv(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")
    return roc_auc_score(y, p[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(UNIFIED))
    a = ap.parse_args()
    d = Path(a.dataset)
    cfg = load_config()
    df = pd.read_csv(d / "patients.csv")
    rep = ["# Validation report", "", f"Dataset: `{d}`", ""]
    ok = True

    # 1. Integrity
    rep += ["## 1. Integrity", ""]
    dup = df.subject_id.duplicated().sum()
    rep.append(f"- subjects: {len(df)}; duplicate subject_id: {dup}")
    ok &= dup == 0
    leak = df.groupby("subject_id").split.nunique().gt(1).sum()
    rep.append(f"- subjects in more than one split: {leak}")
    syn = df[df.source == "synthetic"].copy()
    sites = syn.sites.iloc[0].split(",") if len(syn) else []
    missing = sum(not (d / "images" / s / f"{site}.npy").exists() for s in syn.subject_id for site in sites)
    rep.append(f"- missing synthetic image files: {missing}")
    ok &= missing == 0 and leak == 0
    rep.append(f"- split counts: {df.groupby(['source', 'split']).size().to_dict()}")
    cal_path = Path(__file__).resolve().parent / "config" / "feet_calibration.yaml"
    if cal_path.exists():
        import yaml
        cal_ids = set(yaml.safe_load(cal_path.read_text(encoding="utf-8"))["subject_ids"])
        split_of = df.set_index("subject_id").split
        bad = sorted(i for i in cal_ids if split_of.get(i) != "train")
        rep.append(f"- feet calibration subjects ({len(cal_ids)}) outside the train split: {len(bad)}"
                   + (f" -> {bad[:5]} (rebuild with the same --seed/--real-train-frac or recalibrate)" if bad else ""))
        ok &= not bad
    rep.append("")

    if not len(syn):
        rep.append("No synthetic subjects; skipping sections 2-4.")
    else:
        feats = pd.DataFrame([measure(d, s, sites) for s in syn.subject_id], index=syn.index)
        syn = pd.concat([syn, feats], axis=1)
        roi_vals = feats.drop(columns=[c for c in ("feet_asym", "hands_gradient") if c in feats]).to_numpy()
        in_range = np.mean((roi_vals > 15) & (roi_vals < 40))
        rep.append(f"- ROI temperatures within 15-40 C: {in_range:.1%}")
        ok &= in_range == 1.0

        # 2. Effects
        rep += ["", "## 2. Effects re-measured from images vs config", "",
                "| quantity | control | diabetic | config / expectation |", "|---|---|---|---|"]
        g = syn.groupby("Diabetic")
        s = cfg["sites"]

        def row(name, col, expect):
            if col in syn:
                m, sd = g[col].mean(), g[col].std()
                rep.append(f"| {name} | {m.get(0, np.nan):.2f} ± {sd.get(0, np.nan):.2f} | "
                           f"{m.get(1, np.nan):.2f} ± {sd.get(1, np.nan):.2f} | {expect} |")
        import thermal_gen
        fc = thermal_gen.load_feet_calibration()
        row("feet inter-foot asymmetry (C)", "feet_asym",
            f"{fc['control']['asym_mean']} ± {fc['control']['asym_sd']} vs {fc['diabetic']['asym_mean']} ± "
            f"{fc['diabetic']['asym_sd']} (D1 train-split calibration)" if fc else
            f"{s['feet']['asymmetry_control']['mean']} ± {s['feet']['asymmetry_control']['sd']} vs "
            f"{s['feet']['asymmetry_diabetic']['mean']} ± {s['feet']['asymmetry_diabetic']['sd']} (JMIR 2025)")
        row("feet mean (C)", "feet_mean", f"{v(s['feet']['mean'])} vs {v(s['feet']['mean']) + v(s['feet']['diabetic_mean_delta'])} (JMIR 2025)")
        row("hand mean (C)", "hands_mean", f"diabetic {v(s['hands']['diabetic_mean_delta'])} lower (qualitative)")
        row("hand proximal-distal drop (C)", "hands_gradient", "larger in diabetics (qualitative, P13)")
        row("canthus max (C)", "face_canthus", f"{v(s['face']['canthus'])} control; diabetic {v(s['face']['canthus_diabetic_delta'])} (qualitative)")
        tsc = s["tongue"]["scenario"]
        row("tongue mean (C)", "tongue_mean",
            f"scenario '{tsc}': diabetic {s['tongue']['scenarios'][tsc]['diabetic_delta']:+} (P6 vs P7 conflict)")
        rep.append("")
        if "face_canthus" in syn:
            r, p = pearsonr(syn.face_canthus, syn.HbA1c_pct)
            rep.append(f"- canthus vs HbA1c: r = {r:.3f} (p = {p:.2g}); expected weak negative")
            ok &= r < 0
        if "feet_asym" in syn:
            ok &= g.feet_asym.mean().get(1, 0) > g.feet_asym.mean().get(0, 0)
        lat_path = d / "synthetic_latents.csv"
        if lat_path.exists() and "feet_asym" in syn:
            lat = pd.read_csv(lat_path).set_index("subject_id")
            err = (syn.set_index("subject_id").feet_asym - lat.feet_asym).abs()
            rep.append(f"- feet asymmetry, image vs generator latent: MAE {err.mean():.3f} C "
                       "(blur/noise only; should be ~0)")

        # 3. Synthetic vs real
        rep += ["", "## 3. Synthetic vs real distributions", ""]
        d3 = PUBLIC / "physionet_face" / "FLIR_groups1and2.csv"
        if d3.exists() and "face_canthus" in syn:
            real = pd.to_numeric(pd.read_csv(d3, header=2).canthiMax1, errors="coerce").dropna()
            ctrl = syn[syn.Diabetic == 0].face_canthus
            ks = ks_2samp(ctrl, real)
            rep.append(f"- canthus (synthetic controls) {ctrl.mean():.2f} ± {ctrl.std():.2f} vs PhysioNet D3 "
                       f"{real.mean():.2f} ± {real.std():.2f}; KS D = {ks.statistic:.3f} "
                       "(D3 is young/healthy; synthetic controls are NHANES-aged)")
        own = df[df.source == "real_own"]
        own_px = []
        for sid in own.subject_id:
            for npy in (d / "images" / sid).glob("unlabelled_*.npy"):
                t = np.load(npy)
                own_px.append(t[t > np.percentile(t, 50)].ravel()[::50])
        if own_px:
            own_px = np.concatenate(own_px)
            syn_px = []
            for sid in syn.subject_id[:100]:
                for site in sites:
                    t, m = load(d, sid, site)
                    syn_px.append(t[m > 0].ravel()[::50])
            syn_px = np.concatenate(syn_px)
            ks = ks_2samp(syn_px, own_px)
            rep.append(f"- skin pixels: synthetic {np.percentile(syn_px, [5, 50, 95]).round(1).tolist()} vs own FLIR "
                       f"{np.percentile(own_px, [5, 50, 95]).round(1).tolist()} (5/50/95th pct, C); KS D = {ks.statistic:.3f}")
        hyb_d1 = df[(df.source == "hybrid") & (df.image_format == "d1_temperature_npy") & df.split.isin(["val", "test"])]
        if len(hyb_d1) and "feet_asym" in syn:
            real_f = pd.DataFrame([d1_feet_features(d, x) or {} for x in hyb_d1.subject_id], index=hyb_d1.index)
            real_f["Diabetic"] = hyb_d1.Diabetic
            rep += ["- Real D1 feet (val+test subjects) vs synthetic feet. Foot mean comes from JMIR 2025; with v0.2, asymmetry "
                    "and regional pattern come from D1 train-split subjects only, so this comparison stays non-circular:", "",
                    "| quantity | class | synthetic | real D1 | KS D |", "|---|---|---|---|---|"]
            for col in ("feet_asym", "feet_mean"):
                for lab, name in ((0, "control"), (1, "diabetic")):
                    a_, b_ = syn[syn.Diabetic == lab][col], real_f[real_f.Diabetic == lab][col].dropna()
                    rep.append(f"| {col} | {name} | {a_.mean():.2f} ± {a_.std():.2f} | {b_.mean():.2f} ± {b_.std():.2f} | "
                               f"{ks_2samp(a_, b_).statistic:.3f} |")
            rep.append("")
        else:
            rep.append("- Real D1 plantar temperatures: not downloaded (see fetch_public.py --d1); "
                       "DS-001 PNGs are palette images with no temperatures.")

        # 4. Learnability and transfer
        rep += ["", "## 4. Learnability (sanity check, NOT diagnostic performance)", ""]
        cols = [c for c in FEATURES if c in syn]
        y = syn.Diabetic.to_numpy()
        if len(np.unique(y)) == 2 and min(np.bincount(y)) >= 5:
            rep.append(f"- 5-fold AUC, logistic regression on image features {cols}: "
                       f"{auc_cv(syn[cols].to_numpy(), y):.3f}")
            rep.append("  This only shows the injected effects are recoverable. It says nothing about real patients.")
        hyb = df[(df.source == "hybrid") & (df.image_format == "d1_temperature_npy") & df.split.isin(["val", "test"])]
        if len(hyb) and "feet_asym" in syn:
            real_f = pd.DataFrame([d1_feet_features(d, s) or {} for s in hyb.subject_id], index=hyb.index)
            keep = real_f.notna().all(axis=1)
            # Regional pattern features (toes / arches / heel offsets, averaged over both feet)
            syn_p = pd.DataFrame([synthetic_pattern(d, x) for x in syn.subject_id], index=syn.index)
            real_p = pd.DataFrame([real_pattern(d, x) for x in hyb.subject_id], index=hyb.index)
            syn_all, real_all = pd.concat([syn, syn_p], axis=1), pd.concat([real_f, real_p], axis=1)
            keep = real_all.notna().all(axis=1)
            yr = hyb.Diabetic[keep].to_numpy()
            rep += [f"- **Train synthetic -> test real D1 feet** (val+test subjects only, n={keep.sum()}). "
                    "This is the honest usefulness check for the foot generator:", "",
                    "| features | train synthetic -> test real AUC | real-only 5-fold CV AUC (reference) |", "|---|---|---|"]
            for name, fc in (("asymmetry + mean", ["feet_asym", "feet_mean"]),
                             ("regional pattern", PATTERN), ("all", ["feet_asym", "feet_mean"] + PATTERN)):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(syn_all[fc], y)
                auc = roc_auc_score(yr, clf.predict_proba(real_all.loc[keep, fc])[:, 1])
                rep.append(f"| {name} | {auc:.3f} | {auc_cv(real_all.loc[keep, fc].to_numpy(), yr):.3f} |")
            rep.append("")
            rep.append("  D1 controls are ~28 y younger than diabetics, so real-only numbers partly reflect age.")
        else:
            rep.append("- Train synthetic -> test real: skipped (needs D1 temperature maps; run fetch_public.py --d1).")

    rep += ["", f"**Overall checks: {'PASS' if ok else 'FAIL'}**", ""]
    text = "\n".join(rep)
    (d / "validation_report.md").write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
