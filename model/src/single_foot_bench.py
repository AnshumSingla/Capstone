"""Single-foot model benchmark on real D1 (PROJECT_LOG entry 12).

    python src/single_foot_bench.py            # handcrafted + ImageNet MobileNet features
    python src/single_foot_bench.py --dinov2   # + DINOv2 (needs torch.hub download from GitHub)

Photos will be taken one foot at a time, so every model here sees ONE foot per image.
Two evaluation modes per subject:
  one_foot   only the left-foot photo is available at test time
  two_feet   both feet photographed separately: per-foot features averaged + left/right difference features
Feature families (all frozen / hand-made, so the comparison is cheap and fair):
  handcrafted  temperature statistics, region offsets (toes/forefoot/arches/heel), hot/cold-spot fractions,
               gradient energy (in the spirit of Khandakar et al. 2021, Comput Biol Med 137:104838)
  dinov2_s     DINOv2 ViT-S/14 CLS embedding (self-supervised natural-image foundation model)
  mnv3_imnet   ImageNet MobileNetV3-Small pooled features (baseline)
Classifiers: logistic regression (embeddings: PCA 32 first), gradient boosting, AdaBoost (handcrafted).
Same eval pool and folds as cv_multisite.py: 67 real subjects, 2x5 folds, 100 calibration subjects always in train.
Reports fold-mean AUC and spline "beyond age" AUC.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from src.feature_baseline import age_residual
from src.multisite import CAPSTONE

sys.path.insert(0, str(CAPSTONE / "dataset_builder"))
from calibrate_feet import REGIONS, medial_side_of, region_masks

DATA = CAPSTONE / "dataset_builder" / "data" / "unified"
OUT = MODEL / "checkpoints_research" / "single_foot"
H, W = 224, 112


def canvas(t):
    """Masked foot (NaN background) -> H x W canvas, foot height 95 %, aspect kept, NaN background."""
    ys, xs = np.nonzero(np.isfinite(t))
    t = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    fh = int(H * 0.95)
    fw = min(W - 4, max(8, int(round(fh * t.shape[1] / t.shape[0]))))
    x = torch.from_numpy(np.nan_to_num(t, nan=-1000.0).astype(np.float32))[None, None]
    m = torch.from_numpy(np.isfinite(t).astype(np.float32))[None, None]
    x = F.interpolate(x, size=(fh, fw), mode="bilinear", align_corners=False)[0, 0].numpy()
    m = F.interpolate(m, size=(fh, fw), mode="nearest")[0, 0].numpy() > 0.5
    out = np.full((H, W), np.nan, np.float32)
    top, left = (H - fh) // 2, (W - fw) // 2
    out[top:top + fh, left:left + fw] = np.where(m & (x > 10), x, np.nan)
    return out


def handcrafted(t, side):
    v = t[np.isfinite(t)]
    mean = float(v.mean())
    f = dict(mean=mean, std=float(v.std()), p10=float(np.percentile(v, 10)), p50=float(np.median(v)),
             p90=float(np.percentile(v, 90)), hot_frac=float((v > mean + 1.5).mean()), cold_frac=float((v < mean - 1.5).mean()))
    gy, gx = np.gradient(np.nan_to_num(t, nan=mean))
    g = np.hypot(gx, gy)[np.isfinite(t)]
    f["grad"] = float(np.mean(g))
    big = medial_side_of(t)
    eff = side if (big == "right") == (side == "L") else ("R" if side == "L" else "L")
    for r, m in region_masks(np.isfinite(t), eff).items():
        f[f"off_{r}"] = float(t[m].mean() - mean) if m.any() else 0.0
        f[f"mean_{r}"] = float(t[m].mean()) if m.any() else mean
    return f


def to_rgb(maps, lo=20.0, hi=36.0):
    """Fixed absolute temperature window -> grey 3-channel, ImageNet-normalised, background 0 (after norm)."""
    x = np.stack([np.clip((np.nan_to_num(m, nan=lo) - lo) / (hi - lo), 0, 1) for m in maps]).astype(np.float32)
    x = torch.from_numpy(x)[:, None].expand(-1, 3, -1, -1)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / std


@torch.no_grad()
def embed(maps, which, device):
    if which == "dinov2_s":
        net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
        fn = lambda x: net(x)
    else:
        import torchvision.models as models
        net = models.mobilenet_v3_small(weights="IMAGENET1K_V1").features.to(device).eval()
        fn = lambda x: F.adaptive_avg_pool2d(net(x), 1).flatten(1)
    out = []
    for i in range(0, len(maps), 32):
        out.append(fn(to_rgb(maps[i:i + 32]).to(device)).cpu())
    del net
    torch.cuda.empty_cache()
    return torch.cat(out).numpy()


def subject_features(per_foot, sid, mode):
    L, R = per_foot[(sid, "L")], per_foot[(sid, "R")]
    if mode == "one_foot":
        return L
    return np.concatenate([(L + R) / 2, np.abs(L - R)])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(DATA / "patients.csv")
    real = df[df.source == "hybrid"]
    calib = real[real.split == "train"]
    pool = real[real.split.isin(["val", "test"])].reset_index(drop=True)
    ids = real.subject_id.tolist()
    age = real.set_index("subject_id").age

    maps, keys, hand = [], [], []
    for sid in ids:
        for side in ("L", "R"):
            c = canvas(np.load(DATA / "images" / sid / f"feet_{side}.npy"))
            maps.append(c); keys.append((sid, side)); hand.append(handcrafted(c, side))
    hand = pd.DataFrame(hand)
    feats = {"handcrafted": hand.values.astype(np.float32)}
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dinov2", action="store_true", help="also use DINOv2 (downloads code+weights via torch.hub)")
    args = ap.parse_args()
    for which in ("mnv3_imnet",) + (("dinov2_s",) if args.dinov2 or (OUT / "emb_dinov2_s.npy").exists() else ()):
        cache = OUT / f"emb_{which}.npy"
        if cache.exists():
            feats[which] = np.load(cache)
        else:
            feats[which] = embed(maps, which, device)
            np.save(cache, feats[which])
        print(f"[bench] {which}: {feats[which].shape}", flush=True)

    def clf_for(family, name):
        if name == "logreg":
            steps = [StandardScaler()] + ([PCA(32, random_state=0)] if family != "handcrafted" else []) + \
                    [LogisticRegression(C=0.1 if family != "handcrafted" else 0.5, max_iter=5000)]
            return make_pipeline(*steps)
        if name == "gboost":
            return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200)
        return AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=0)

    rows = []
    for family, X in feats.items():
        per_foot = {k: X[i] for i, k in enumerate(keys)}
        models = ("logreg", "gboost", "adaboost") if family == "handcrafted" else ("logreg",)
        for mode in ("one_foot", "two_feet"):
            for name in models:
                for rep in range(2):
                    skf = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
                    for k, (tr, te) in enumerate(skf.split(pool, pool.Diabetic)):
                        train = pd.concat([calib, pool.iloc[tr]])
                        test = pool.iloc[te]
                        if mode == "one_foot":  # train on every single foot as its own sample
                            Xtr = np.stack([per_foot[(s, sd)] for s in train.subject_id for sd in ("L", "R")])
                            ytr = np.repeat(train.Diabetic.values, 2)
                        else:
                            Xtr = np.stack([subject_features(per_foot, s, mode) for s in train.subject_id])
                            ytr = train.Diabetic.values
                        Xte = np.stack([subject_features(per_foot, s, mode) for s in test.subject_id])
                        p = clf_for(family, name).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                        rows += [dict(family=family, mode=mode, model=name, rep=rep, fold=k, subject_id=s, y=int(y),
                                      age=float(age[s]), p=float(pp)) for s, y, pp in zip(test.subject_id, test.Diabetic, p)]
    oof = pd.DataFrame(rows)
    oof.to_csv(OUT / "oof_predictions.csv", index=False)
    res = []
    for (fam, mode, name), g in oof.groupby(["family", "mode", "model"]):
        per = g.groupby(["rep", "fold"]).apply(lambda f: roc_auc_score(f.y, f.p), include_groups=False)
        sub = g.groupby("subject_id").agg(p=("p", "mean"), y=("y", "first"), age=("age", "first"))
        res.append(dict(family=fam, mode=mode, model=name, auc=per.mean(), auc_sd=per.std(),
                        beyond_age=roc_auc_score(sub.y, age_residual(sub.p.values, sub.age.values))))
    res = pd.DataFrame(res).sort_values(["mode", "auc"], ascending=[True, False])
    res.to_csv(OUT / "summary.csv", index=False)
    lines = ["| mode | features | classifier | AUC (fold mean ± sd) | AUC beyond age |", "|---|---|---|---|---|"]
    lines += [f"| {r.mode} | {r.family} | {r.model} | {r.auc:.3f} ± {r.auc_sd:.3f} | {r.beyond_age:.3f} |" for r in res.itertuples()]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
