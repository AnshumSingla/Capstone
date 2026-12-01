"""Objective 2: per-site hand-crafted (first-order + GLCM) and deep CNN features.

    "data collection/.venv/Scripts/python.exe" model/src/site_features.py

For every subject in dataset_builder/data/unified (167 real D1 + 1000 synthetic) and every site present:
  - first-order temperature statistics (8): mean, SD, median, P5, P95, range P95-P5, skewness, kurtosis
  - GLCM texture (7 properties x 3 distances = 21): contrast, dissimilarity, homogeneity, energy, correlation,
    ASM, entropy; averaged over 0/45/90/135 degrees; 32 grey levels over each ROI's own P1-P99 range,
    background excluded (pairs touching the background are not counted)
  - deep features (576): frozen ImageNet MobileNetV3-small, global-average-pooled, on the same model input the
    CNN sees ((T-30)/4, 2-px eroded ROI, background 0, three channels)
Feet: each foot is processed upright on the 240x320 canvas; the subject's feet features are the mean of the two
feet plus the absolute left-right difference (asymmetry), as in the v2b fusion.
Output: model/checkpoints_research/site_features/features.npz  (+ columns.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multisite import CAPSTONE  # noqa: E402
import src.multisite_v2 as M  # noqa: E402

DATA = CAPSTONE / "dataset_builder" / "data" / "unified"
OUT = CAPSTONE / "model" / "checkpoints_research" / "site_features"
LEVELS = 32
DISTS = (1, 2, 4)
ANGLES = ((0, 1), (-1, 1), (-1, 0), (-1, -1))  # 0, 45, 90, 135 degrees as (dy, dx)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "asm", "entropy")
STAT_NAMES = ("mean", "sd", "median", "p5", "p95", "range", "skew", "kurt")


def first_order(t):
    v = t[np.isfinite(t)]
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return [v.mean(), v.std(), p50, p5, p95, p95 - p5, skew(v), kurtosis(v)]


def glcm_features(t):
    """GLCM on the ROI only. Levels 1..LEVELS inside the ROI, 0 = background (dropped)."""
    m = np.isfinite(t)
    lo, hi = np.percentile(t[m], [1, 99])
    q = np.zeros(t.shape, np.int64)
    q[m] = 1 + np.clip(((t[m] - lo) / max(hi - lo, 1e-6) * LEVELS).astype(np.int64), 0, LEVELS - 1)
    i_idx, j_idx = np.meshgrid(np.arange(LEVELS), np.arange(LEVELS), indexing="ij")
    feats = []
    for d in DISTS:
        acc = np.zeros(len(GLCM_PROPS))
        for dy, dx in ANGLES:
            oy, ox = dy * d, dx * d
            H, W = q.shape
            a = q[max(0, -oy):H - max(0, oy), max(0, -ox):W - max(0, ox)]
            b = q[max(0, oy):H + min(0, oy), max(0, ox):W + min(0, ox)]
            keep = (a > 0) & (b > 0)
            g = np.zeros((LEVELS, LEVELS))
            np.add.at(g, (a[keep] - 1, b[keep] - 1), 1)
            g = g + g.T  # symmetric
            g /= max(g.sum(), 1)
            mu_i, mu_j = (i_idx * g).sum(), (j_idx * g).sum()
            sd_i = np.sqrt(((i_idx - mu_i) ** 2 * g).sum())
            sd_j = np.sqrt(((j_idx - mu_j) ** 2 * g).sum())
            diff = (i_idx - j_idx)
            asm = (g ** 2).sum()
            acc += [
                (diff ** 2 * g).sum(),
                (np.abs(diff) * g).sum(),
                (g / (1 + diff ** 2)).sum(),
                np.sqrt(asm),
                ((i_idx - mu_i) * (j_idx - mu_j) * g).sum() / max(sd_i * sd_j, 1e-9),
                asm,
                -(g[g > 0] * np.log2(g[g > 0])).sum(),
            ]
        feats += list(acc / len(ANGLES))
    return feats


def handcrafted(t):
    return first_order(t) + glcm_features(t)


HC_NAMES = list(STAT_NAMES) + [f"glcm_{p}_d{d}" for d in DISTS for p in GLCM_PROPS]


@torch.no_grad()
def cnn_features(maps, enc, dev):
    """maps: list of H x W deg-C arrays with NaN background -> (n, 576) pooled MobileNetV3 features."""
    out = []
    for k in range(0, len(maps), 64):
        x = torch.stack([M.prep(t) for t in maps[k:k + 64]]).to(dev)  # (n,1,H,W), NaN bg
        x = M.finalize(x).repeat(1, 3, 1, 1)
        out.append(enc(x).flatten(1).cpu().numpy())
    return np.concatenate(out)


def site_maps(d, site):
    if site == "feet":
        return [M.foot_canvas(f) for f in M.subject_feet(d, None)]
    if not (d / f"{site}.npy").exists():
        return []
    return [M.site_map(np.load(d / f"{site}.npy"), np.asarray(Image.open(d / f"{site}_mask.png")))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    enc = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1)).eval().to(dev)

    df = pd.read_csv(DATA / "patients.csv")
    df = df[df.source.isin(["hybrid", "synthetic"])].reset_index(drop=True)
    sites = ("feet", "hands", "face", "tongue")
    nh = len(HC_NAMES)
    hc = {s: np.full((len(df), 2 * nh if s == "feet" else nh), np.nan, np.float32) for s in sites}
    cnn = {s: np.full((len(df), 2 * 576 if s == "feet" else 576), np.nan, np.float32) for s in sites}
    for i, r in enumerate(df.itertuples()):
        d = DATA / "images" / r.subject_id
        for s in sites:
            maps = site_maps(d, s)
            if s == "feet" and len(maps) == 2:
                h = np.array([handcrafted(t) for t in maps])
                c = cnn_features(maps, enc, dev)
                hc[s][i] = np.concatenate([h.mean(0), np.abs(h[0] - h[1])])
                cnn[s][i] = np.concatenate([c.mean(0), np.abs(c[0] - c[1])])
            elif s != "feet" and maps:
                hc[s][i] = handcrafted(maps[0])
                cnn[s][i] = cnn_features(maps, enc, dev)[0]
        if i % 100 == 0:
            print(f"{i}/{len(df)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features.npz", **{f"hc_{s}": hc[s] for s in sites}, **{f"cnn_{s}": cnn[s] for s in sites})
    df[["subject_id", "source", "split", "Diabetic", "Glucose_mgdL", "HbA1c_pct", "age", "sex", "bmi"]].to_csv(
        OUT / "subjects.csv", index=False)
    hc_feet = [f"mean_{n}" for n in HC_NAMES] + [f"asym_{n}" for n in HC_NAMES]
    (OUT / "columns.json").write_text(json.dumps({"hc": HC_NAMES, "hc_feet": hc_feet}, indent=1))
    print("saved", OUT / "features.npz")


if __name__ == "__main__":
    main()
