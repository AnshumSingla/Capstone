"""External sanity check on our own 5 FLIR patients (experiment 7). Anecdotal: n = 5 (1 diabetic).

    python src/own_patients.py

Site labels: dataset_builder/data/own_site_labels.csv (labelled from previews; confirm them).
Our feet photos are single, angled soles; training feet are two upright soles side by side, so the
two foot photos are masked, rotated upright (long axis vertical, wider forefoot on top) and composed
into the same 240x320 two-foot layout. RESULT (2026-11-26): automatic foot masking fails on these
photos (warm clothing touches the foot; masks come out as fragments), so the feet and all-four scores
are NOT valid; use hands/face/tongue only. Hands: first hand photo. No age/BMI were recorded, so all
predictions are image-only. Output: model/checkpoints_research/own_patients/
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
from scipy.ndimage import rotate

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from src.multisite import CAPSTONE, SITES, TAB_COLS, load, prep_temp
from src.predict import auto_mask

DATA = CAPSTONE / "dataset_builder" / "data"
OUT = MODEL / "checkpoints_research" / "own_patients"


def foot_mask(temp):
    """Feet photos include warm clothing: Otsu separates body+clothes from the room, then a second
    Otsu inside the warm pixels keeps the warmer class (skin), then the largest blob with holes filled."""
    from scipy.ndimage import binary_fill_holes, binary_opening, label
    from src.predict import otsu
    t = np.asarray(temp, np.float32)
    warm = t > otsu(t[np.isfinite(t)])
    skin = warm & (t > otsu(t[warm]))
    skin = binary_opening(skin, iterations=2)
    lab, n = label(skin)
    if n == 0:
        return warm
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return binary_fill_holes(lab == big)


def upright_foot(temp, mask):
    """Crop one foot, rotate so its long axis is vertical with the wider (forefoot) end on top.
    NaN background with linear interpolation: edge pixels become NaN instead of mixing in fake values."""
    ys, xs = np.nonzero(mask)
    c = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
    vx, vy = np.linalg.eigh(c)[1][:, -1]
    ang = np.degrees(np.arctan2(vy, vx)) - 90
    t = np.where(mask, temp, np.nan).astype(np.float32)
    tr = rotate(t, ang, reshape=True, order=1, cval=np.nan)
    mr = np.isfinite(tr)
    ys, xs = np.nonzero(mr)
    tr = tr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mr = np.isfinite(tr)
    h = mr.shape[0]
    if mr[: h // 3].sum() < mr[-h // 3:].sum():  # forefoot is wider: put it on top
        tr = tr[::-1]
    return tr


def compose_feet(feet, h=240, w=320):
    from scipy.ndimage import zoom
    out = np.full((h, w), np.nan, np.float32)
    for f, cx in zip(feet, (0.3 * w, 0.7 * w)):
        fh = int(h * 0.83)
        fw = min(max(8, int(fh * f.shape[1] / f.shape[0])), int(w * 0.38))
        im = zoom(f, (fh / f.shape[0], fw / f.shape[1]), order=1, mode="nearest")[:fh, :fw]
        top, left = (h - fh) // 2, int(cx - fw / 2)
        region = out[top:top + im.shape[0], left:left + im.shape[1]]
        m = np.isfinite(im)
        region[m] = im[m]
    return out


@torch.no_grad()
def predict(model, meta, imgs_by_site):
    imgs = torch.zeros(1, len(SITES), 1, 240, 320)
    present = torch.zeros(1, len(SITES), dtype=torch.bool)
    for k, s in enumerate(SITES):
        if s in imgs_by_site:
            imgs[0, k], present[0, k] = imgs_by_site[s], True
    logit, _, aux, w = model(imgs, present, torch.zeros(1, len(TAB_COLS)), torch.tensor([False]))
    used = [s for s in SITES if s in imgs_by_site]
    key = "feet_only" if used == ["feet"] else None
    thr = meta["thresholds"].get(key, 0.5) if key else 0.5
    score = float(torch.sigmoid(logit - np.log(thr / (1 - thr))))
    return score, {s: round(float(w[0, k]), 2) for k, s in enumerate(SITES) if present[0, k]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    model, meta = load(MODEL / "checkpoints_final" / "best.pt")
    labels = pd.read_csv(DATA / "own_site_labels.csv")
    pts = pd.read_csv(DATA / "unified" / "patients.csv").set_index("subject_id")
    rows, qc = [], []
    for sid, g in labels.groupby("subject_id"):
        d = DATA / "unified" / "images" / sid
        inputs, shown = {}, {}
        for site in ("hands", "face", "tongue"):
            f = g[g.site == site].file.tolist()
            if f:
                t = np.load(d / f"{f[0]}.npy")
                m = auto_mask(t, 1)
                inputs[site], shown[site] = prep_temp(t, m), np.where(m > 0, t, np.nan)
        feet = []
        for f in g[g.site == "foot"].file:
            t = np.load(d / f"{f}.npy")
            feet.append(upright_foot(t, foot_mask(t)))
        if len(feet) == 2:
            comp = compose_feet(feet)
            inputs["feet"], shown["feet"] = prep_temp(comp, np.isfinite(comp).astype(np.uint8)), comp
        y = int(pts.loc[sid, "Diabetic"])
        r = dict(subject_id=sid, diabetic=y)
        for combo in (("feet",), ("hands",), ("face",), ("tongue",), ("hands", "face", "tongue"), SITES):
            score, att = predict(model, meta, {s: inputs[s] for s in combo if s in inputs})
            name = "all four" if len(combo) == 4 else "+".join(combo)
            r[name] = round(score, 3)
            if len(combo) == 4:
                r["attention_all"] = att
        rows.append(r)
        qc.append((sid, y, shown))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "own_patients.csv", index=False)
    (OUT / "own_patients.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(res.to_string(index=False))

    fig, ax = plt.subplots(len(qc), 4, figsize=(12, 2.6 * len(qc)), dpi=110)
    for i, (sid, y, shown) in enumerate(qc):
        for j, s in enumerate(SITES):
            a = ax[i, j]
            if s in shown:
                a.imshow(shown[s], cmap="inferno")
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(s)
        ax[i, 0].set_ylabel(f"{sid}\n{'diabetic' if y else 'control'}")
    fig.suptitle("Own patients: inputs exactly as the model sees them (masked °C)")
    fig.tight_layout()
    fig.savefig(OUT / "own_patients_inputs.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
