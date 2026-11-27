"""Robustness of model v1 vs v2 for ALL sites (PROJECT_LOG entry 13).

    python src/robustness_all.py [--n-syn 200] [--v2-ckpt checkpoints_final_v2b]

Test data neither model has trained on:
  real feet   v2's 34 inner-validation D1 subjects (v1 sees the two-foot composite, v2 the two single feet)
  synthetic   --n-syn fresh subjects (new seed 777) with all four sites, generated in memory
Each site is scored alone (no clinical data) with each model's own decision rule (threshold-shifted
score >= 0.5; 0.5 raw for sites without a real-data threshold).
Perturbations on the deg C maps: emissivity 0.96, room +4 C (site slope from config), offset +1 C,
noise 0.1 / 0.2 C, scale 0.9 / 1.1, rotation 5 / 15 deg.
Output: model/checkpoints_research/robustness_all/
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import affine_transform, rotate
from sklearn.metrics import roc_auc_score

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
import src.multisite as v1
import src.multisite_v2 as v2

CAP = v1.CAPSTONE
sys.path.insert(0, str(CAP / "dataset_builder"))
DATA = CAP / "dataset_builder" / "data" / "unified"
OUT = MODEL / "checkpoints_research" / "robustness_all"
K = 273.15
SLOPE = {"feet": 0.35, "hands": 0.30, "face": 0.12, "tongue": 0.05}


def emiss(t, e_true=0.96, e_set=0.98, tr=25.0):
    return ((e_true * (t + K) ** 4 + (e_set - e_true) * (tr + K) ** 4) / e_set) ** 0.25 - K


def scale(t, s):
    c = np.array(t.shape) / 2
    m = np.eye(2) / s
    return affine_transform(t, m, offset=c - m @ c, order=1, cval=np.nan)


def noise(t, s):
    return np.where(np.isfinite(t), t + np.random.default_rng(1).normal(0, s, t.shape), np.nan)


PERTURB = {
    "clean": lambda t, site: t,
    "emissivity 0.96": lambda t, site: emiss(t),
    "room +4 °C": lambda t, site: t + SLOPE[site] * 4,
    "offset +1 °C": lambda t, site: t + 1.0,
    "noise 0.1 °C": lambda t, site: noise(t, 0.1),
    "noise 0.2 °C": lambda t, site: noise(t, 0.2),
    "scale ×0.9": lambda t, site: scale(t, 0.9),
    "scale ×1.1": lambda t, site: scale(t, 1.1),
    "rotate 5°": lambda t, site: rotate(t, 5, reshape=False, order=1, cval=np.nan),
    "rotate 15°": lambda t, site: rotate(t, 15, reshape=False, order=1, cval=np.nan),
}


def synthetic_subjects(n, seed=777):
    import tabular_gen
    import thermal_gen
    from common import load_config
    cfg = load_config()
    tab = tabular_gen.generate(n, diabetic_ratio=0.5, seed=seed, cfg=cfg, prefix="RB")
    rng = np.random.default_rng(seed)
    subs = []
    for _, row in tab.iterrows():
        imgs, _ = thermal_gen.render(row, cfg, rng, ("feet", "hands", "face", "tongue"))
        s = dict(y=int(row.Diabetic))
        for site, (t, m) in imgs.items():
            s[site] = np.where(m > 0, t, np.nan).astype(np.float32)
            if site == "feet":
                s["feet_single"] = [np.where(m == lab, t, np.nan).astype(np.float32) for lab in (1, 2)]
        subs.append(s)
    return subs


def thr_shift(p, thr):
    thr = min(max(thr, 1e-4), 1 - 1e-4)
    lg = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    return 1 / (1 + np.exp(-(lg - np.log(thr / (1 - thr)))))


@torch.no_grad()
def run_v1(model, maps, site, device):
    k = v1.SITES.index(site)
    out = []
    for i in range(0, len(maps), 32):
        b = maps[i:i + 32]
        imgs = torch.zeros(len(b), len(v1.SITES), 1, 240, 320)
        for j, t in enumerate(b):
            imgs[j, k] = v1.prep_temp(t, np.isfinite(t).astype(np.uint8))
        pres = torch.zeros(len(b), len(v1.SITES), dtype=torch.bool); pres[:, k] = True
        lg, _, _, _ = model(imgs.to(device), pres.to(device), torch.zeros(len(b), 6, device=device), torch.zeros(len(b), dtype=torch.bool, device=device))
        out.append(torch.sigmoid(lg).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def run_v2(model, maps, site, device):
    """maps: list of per-subject inputs; for feet each item is a list of 1-2 single-foot maps."""
    out = []
    for i in range(0, len(maps), 32):
        b = maps[i:i + 32]
        imgs = torch.full((len(b), len(v2.SITES), 1, v2.H, v2.W), float("nan"))
        pres = torch.zeros(len(b), len(v2.SITES), dtype=torch.bool)
        for j, t in enumerate(b):
            if site == "feet":
                for q, f in enumerate(t[:2]):
                    imgs[j, q] = v2.prep(v2.foot_canvas(f)); pres[j, q] = True
            else:
                k = v2.SITES.index(site)
                imgs[j, k] = v2.prep(v2.site_map(np.nan_to_num(t, nan=0), np.isfinite(t))); pres[j, k] = True
        lg, _, _, _ = model(imgs.to(device), pres.to(device), torch.zeros(len(b), 6, device=device), torch.zeros(len(b), dtype=torch.bool, device=device))
        out.append(torch.sigmoid(lg).cpu())
    return torch.cat(out).numpy()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-syn", type=int, default=200)
    ap.add_argument("--v2-ckpt", default="checkpoints_final_v2b")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1, meta1 = v1.load(MODEL / "checkpoints_final" / "best.pt", device)
    m2, meta2 = v2.load(MODEL / a.v2_ckpt / "best.pt", device)
    thr1 = {"feet": meta1["thresholds"]["feet_only"]}
    thr2 = {"feet": meta2["thresholds"]["two_feet"]}

    # real feet: v2 inner-val subjects
    pts = pd.read_csv(DATA / "patients.csv").set_index("subject_id")
    ids = meta2["inner_val_ids"]
    real = []
    for sid in ids:
        d = DATA / "images" / sid
        comp = np.load(d / "feet.npy").astype(np.float32)
        cm = np.asarray(Image.open(d / "feet_mask.png")) > 0
        real.append(dict(y=int(pts.loc[sid, "Diabetic"]), feet=np.where(cm, comp, np.nan),
                         feet_single=[np.load(d / f"feet_{s}.npy").astype(np.float32) for s in ("L", "R")]))
    syn = synthetic_subjects(a.n_syn)
    print(f"[robustness] real feet {len(real)}, synthetic {len(syn)}", flush=True)

    rows = []
    for data_name, subs, sites in (("real D1", real, ("feet",)), ("synthetic", syn, ("feet", "hands", "face", "tongue"))):
        y = np.array([s["y"] for s in subs])
        for site in sites:
            base = {}
            for pname, f in PERTURB.items():
                with np.errstate(invalid="ignore"):
                    p1 = run_v1(m1, [f(s[site], site) for s in subs], site, device)
                    if site == "feet":
                        p2 = run_v2(m2, [[f(x, site) for x in s["feet_single"]] for s in subs], site, device)
                    else:
                        p2 = run_v2(m2, [f(s[site], site) for s in subs], site, device)
                for mname, p, thr in (("v1", p1, thr1.get(site, 0.5)), ("v2", p2, thr2.get(site, 0.5))):
                    sc = thr_shift(p, thr)
                    if pname == "clean":
                        base[mname] = sc
                    rows.append(dict(data=data_name, site=site, perturbation=pname, model=mname,
                                     auc=roc_auc_score(y, p), flips_pct=float(((sc >= 0.5) != (base[mname] >= 0.5)).mean() * 100),
                                     mean_abs_change=float(np.abs(sc - base[mname]).mean())))
            print(f"  {data_name} {site} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness_all.csv", index=False)
    piv = res.pivot_table(index=["data", "site", "perturbation"], columns="model", values=["auc", "flips_pct"], sort=False)
    lines = ["| data | site | perturbation | AUC v1 | AUC v2 | flips v1 | flips v2 |", "|---|---|---|---|---|---|---|"]
    for (d, s, pn), r in piv.iterrows():
        lines.append(f"| {d} | {s} | {pn} | {r[('auc', 'v1')]:.3f} | {r[('auc', 'v2')]:.3f} | "
                     f"{r[('flips_pct', 'v1')]:.0f}% | {r[('flips_pct', 'v2')]:.0f}% |")
    summ = res[res.perturbation != "clean"].groupby(["data", "site", "model"]).agg(
        mean_flips=("flips_pct", "mean"), worst_flips=("flips_pct", "max"), min_auc=("auc", "min")).reset_index()
    lines += ["", "| data | site | model | mean flips | worst flips | lowest AUC |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.data} | {r.site} | {r.model} | {r.mean_flips:.1f}% | {r.worst_flips:.0f}% | {r.min_auc:.3f} |" for r in summ.itertuples()]
    (OUT / "robustness_all.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.2), dpi=140, sharey=True)
    panels = [("real D1", "feet")] + [("synthetic", s) for s in ("feet", "hands", "face", "tongue")]
    pert = [p for p in PERTURB if p != "clean"]
    for ax, (d, s) in zip(axes, panels):
        g = res[(res.data == d) & (res.site == s) & (res.perturbation != "clean")]
        yy = np.arange(len(pert))
        for off, (mname, col) in zip((-0.2, 0.2), (("v1", "#7a8793"), ("v2", "#d9480f"))):
            vals = g[g.model == mname].set_index("perturbation").loc[pert, "flips_pct"]
            ax.barh(yy + off, vals, 0.4, color=col, label=mname)
        ax.set_yticks(yy, pert, fontsize=8)
        ax.set_title(f"{s} ({d})", fontsize=10)
        ax.set_xlabel("% decisions flipped")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Robustness: v1 (no augmentation) vs v2 (augmentation for all sites)")
    fig.tight_layout()
    fig.savefig(OUT / "robustness_all.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
