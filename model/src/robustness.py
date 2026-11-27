"""Robustness of the final model to camera / room conditions on held-out real D1 feet (experiment 6).

    python src/robustness.py

Final model, its 34 inner-validation subjects (never trained on), feet image only, operating point
'feet_only'. Each perturbation is applied to the measured deg C map:
  emissivity  camera set to 0.98, true skin emissivity differs: T_meas^4 = (e_true T^4 + (0.98 - e_true) Tr^4) / 0.98
              (Stefan-Boltzmann approximation of the 7.5-14 um band; reflected temperature Tr = 25 C)
  room        skin follows room temperature: +0.35 C per C (feet slope, config/effect_sizes.yaml, assumed)
  offset      camera calibration error (FLIR spec +-2 C or 2 %)
  noise       Gaussian sensor noise (FLIR NETD ~0.05 C)
  distance    feet appear smaller/larger in the frame (scale around the image centre)
  rotation    camera roll
Metrics: mean |change in risk score|, % of subjects whose decision flips, AUC (9 controls / 25 DM: indicative).
"""
import json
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
from src.multisite import CAPSTONE, SITES, load, prep_temp

DATA = CAPSTONE / "dataset_builder" / "data" / "unified"
OUT = MODEL / "checkpoints_research" / "robustness"
K = 273.15


def emiss(t, e_true, e_set=0.98, tr=25.0):
    T, R = t + K, tr + K
    return ((e_true * T ** 4 + (e_set - e_true) * R ** 4) / e_set) ** 0.25 - K


def scale(t, s):
    c = np.array(t.shape) / 2
    m = np.eye(2) / s
    return affine_transform(t, m, offset=c - m @ c, order=1, cval=np.nan)


PERTURB = {
    "emissivity": [(f"ε {e}", lambda t, e=e: emiss(t, e)) for e in (0.94, 0.96, 0.97, 0.99)],
    "room temperature": [(f"{d:+d} °C room", lambda t, d=d: t + 0.35 * d) for d in (-4, -2, 2, 4)],
    "calibration offset": [(f"{d:+.1f} °C", lambda t, d=d: t + d) for d in (-1.0, -0.5, 0.5, 1.0)],
    "sensor noise": [(f"σ {s} °C", lambda t, s=s: t + np.random.default_rng(0).normal(0, s, t.shape)) for s in (0.05, 0.1, 0.2, 0.5)],
    "distance (scale)": [(f"×{s}", lambda t, s=s: scale(t, s)) for s in (0.8, 0.9, 1.1, 1.2)],
    "rotation": [(f"{a:+d}°", lambda t, a=a: rotate(t, a, reshape=False, order=1, cval=np.nan)) for a in (-15, -5, 5, 15)],
}


@torch.no_grad()
def score(model, thr, maps, device):
    x = torch.stack([prep_temp(m, np.isfinite(m).astype(np.uint8)) for m in maps])
    imgs = torch.zeros(len(maps), len(SITES), 1, 240, 320, device=device)
    imgs[:, 0] = x.to(device)
    present = torch.zeros(len(maps), len(SITES), dtype=torch.bool, device=device)
    present[:, 0] = True
    logit, _, _, _ = model(imgs, present, torch.zeros(len(maps), 6, device=device), torch.zeros(len(maps), dtype=torch.bool, device=device))
    return torch.sigmoid(logit - float(np.log(thr / (1 - thr)))).cpu().numpy()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load(MODEL / "checkpoints_final" / "best.pt", device)
    thr = meta["thresholds"]["feet_only"]
    pts = pd.read_csv(DATA / "patients.csv").set_index("subject_id")
    ids = meta["inner_val_ids"]
    y = pts.loc[ids, "Diabetic"].values
    maps = []
    for sid in ids:
        t = np.load(DATA / "images" / sid / "feet.npy").astype(np.float32)
        m = np.asarray(Image.open(DATA / "images" / sid / "feet_mask.png")) > 0
        maps.append(np.where(m, t, np.nan))
    base = score(model, thr, maps, device)
    rows = [dict(kind="baseline", level="none", mean_abs_change=0.0, decision_flips_pct=0.0, auc=roc_auc_score(y, base))]
    for kind, levels in PERTURB.items():
        for name, f in levels:
            with np.errstate(invalid="ignore"):
                p = score(model, thr, [f(m) for m in maps], device)
            rows.append(dict(kind=kind, level=name, mean_abs_change=float(np.abs(p - base).mean()),
                             decision_flips_pct=float(((p >= 0.5) != (base >= 0.5)).mean() * 100),
                             auc=float(roc_auc_score(y, p)),
                             mean_score_shift=float((p - base).mean())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness.csv", index=False)
    lines = ["| perturbation | level | mean abs. change in risk score | mean shift | decisions flipped | AUC |", "|---|---|---|---|---|---|"]
    for r in res.itertuples():
        lines.append(f"| {r.kind} | {r.level} | {r.mean_abs_change:.3f} | {getattr(r, 'mean_score_shift', 0) if pd.notna(getattr(r, 'mean_score_shift', 0)) else 0:+.3f} | "
                     f"{r.decision_flips_pct:.0f}% | {r.auc:.3f} |")
    (OUT / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    r = res[res.kind != "baseline"]
    labels = [f"{k}: {l}" for k, l in zip(r.kind, r.level)]
    cols = {k: c for k, c in zip(PERTURB, ("#d9480f", "#e8890c", "#6a52c7", "#0b7a6e", "#3b82c4", "#7a8793"))}
    ypos = np.arange(len(r))[::-1]
    ax[0].barh(ypos, r.decision_flips_pct, color=[cols[k] for k in r.kind])
    ax[0].set_yticks(ypos, labels, fontsize=8)
    ax[0].set_xlabel("% of subjects whose decision flips")
    ax[1].barh(ypos, r.auc, color=[cols[k] for k in r.kind])
    ax[1].axvline(res.auc.iloc[0], color="k", ls="--", lw=0.8)
    ax[1].set_yticks(ypos, [""] * len(r))
    ax[1].set_xlim(0.5, 1.0)
    ax[1].set_xlabel("AUC (dashed = unperturbed)")
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle("Robustness to camera and room conditions (34 held-out real D1 subjects, feet only)")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
