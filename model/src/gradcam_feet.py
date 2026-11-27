"""Grad-CAM on real D1 feet: where does the final model look? (experiment 3)

    python src/gradcam_feet.py

Uses model/checkpoints_final/best.pt on its 34 inner-validation subjects (real D1, never trained on).
Feet image only, no clinical data. For each subject: Grad-CAM on the last encoder block, restricted to
the foot mask, then the share of CAM mass per foot region (toes / forefoot / medial arch / lateral arch /
heel, same regions as calibrate_feet.py) compared with each region's share of foot area.
Output: model/checkpoints_research/gradcam/ (gradcam_examples.png, gradcam_regions.png, regions.csv, summary.json)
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
import torch.nn.functional as F
from PIL import Image

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from src.multisite import CAPSTONE, SITES, load, prep_temp

sys.path.insert(0, str(CAPSTONE / "dataset_builder"))
from calibrate_feet import REGIONS, medial_side_of, region_masks

DATA = CAPSTONE / "dataset_builder" / "data" / "unified"
OUT = MODEL / "checkpoints_research" / "gradcam"


def gradcam(model, x, device):
    acts = {}
    layer = model.encoder[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: acts.__setitem__("g", go[0]))
    imgs = torch.zeros(1, len(SITES), 1, 240, 320, device=device)
    imgs[0, 0] = x.to(device)
    present = torch.tensor([[True, False, False, False]], device=device)
    model.zero_grad()
    logit, _, _, _ = model(imgs, present, torch.zeros(1, 6, device=device), torch.tensor([False], device=device))
    logit.sum().backward()
    h1.remove(); h2.remove()
    w = acts["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(240, 320), mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy(), float(torch.sigmoid(logit).item())


def foot_regions(temp, mask):
    """Region masks for the two-foot composite (mask 1 = L, 2 = R)."""
    regs = {r: np.zeros(mask.shape, bool) for r in REGIONS}
    for lab, side in ((1, "L"), (2, "R")):
        m = mask == lab
        if not m.any():
            continue
        arr = np.where(m, temp, np.nan)
        big_toe = medial_side_of(arr)
        eff = side if (big_toe == "right") == (side == "L") else ("R" if side == "L" else "L")
        for r, rm in region_masks(m, eff).items():
            regs[r] |= rm
    return regs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load(MODEL / "checkpoints_final" / "best.pt", device)
    for p in model.parameters():
        p.requires_grad_(True)
    df = pd.read_csv(DATA / "patients.csv").set_index("subject_id")
    ids = meta["inner_val_ids"]
    rows, examples = [], []
    for sid in ids:
        d = DATA / "images" / sid
        temp = np.load(d / "feet.npy")
        mask = np.asarray(Image.open(d / "feet_mask.png"))
        x = prep_temp(temp, mask)
        cam, prob = gradcam(model, x, device)
        cam = np.where(mask > 0, cam, 0)
        tot = cam.sum() + 1e-9
        regs = foot_regions(temp, mask)
        area = (mask > 0).sum()
        r = dict(subject_id=sid, y=int(df.loc[sid, "Diabetic"]), age=float(df.loc[sid, "age"]), p=prob)
        for k, m in regs.items():
            r[f"cam_{k}"] = float(cam[m].sum() / tot)
            r[f"area_{k}"] = float(m.sum() / area)
        r["cam_outside_regions"] = 1 - sum(r[f"cam_{k}"] for k in REGIONS)
        rows.append(r)
        examples.append((sid, r["y"], prob, temp, mask, cam))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "regions.csv", index=False)

    # ratio of attention share to area share (>1 = region gets more attention than its size)
    summ = {}
    for cls, g in res.groupby("y"):
        summ["diabetic" if cls else "control"] = {
            k: dict(cam_share=round(g[f"cam_{k}"].mean(), 3), area_share=round(g[f"area_{k}"].mean(), 3),
                    ratio=round(g[f"cam_{k}"].mean() / g[f"area_{k}"].mean(), 2)) for k in REGIONS}
    summ["n"] = dict(control=int((res.y == 0).sum()), diabetic=int((res.y == 1).sum()))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))

    # Figure 1: examples (3 controls, 3 diabetics; lowest/highest scores)
    ctrl = sorted([e for e in examples if e[1] == 0], key=lambda e: e[2])[:3]
    dm = sorted([e for e in examples if e[1] == 1], key=lambda e: -e[2])[:3]
    fig, ax = plt.subplots(2, 6, figsize=(18, 6.2), dpi=150)
    for j, (sid, y, prob, temp, mask, cam) in enumerate(ctrl + dm):
        t = np.where(mask > 0, temp, np.nan)
        ax[0, j].imshow(t, cmap="inferno")
        ax[0, j].set_title(f"{sid} ({'diabetic' if y else 'control'})\nage {df.loc[sid, 'age']:.0f}, output {prob:.2f}",
                           fontsize=10)
        ax[1, j].imshow(t, cmap="gray")
        c = np.where(mask > 0, cam / (cam.max() + 1e-9), np.nan)
        ax[1, j].imshow(c, cmap="jet", alpha=0.55, vmin=0, vmax=1)
        for a in ax[:, j]:
            a.axis("off")
    ax[0, 0].text(-0.08, 0.5, "thermal (°C)", transform=ax[0, 0].transAxes, rotation=90, va="center", fontsize=11)
    ax[1, 0].text(-0.08, 0.5, "Grad-CAM", transform=ax[1, 0].transAxes, rotation=90, va="center", fontsize=11)
    fig.suptitle("Grad-CAM of the final model on held-out real D1 feet (feet image only)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_examples.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: attention share vs area share per region, by class
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    xs = np.arange(len(REGIONS))
    for i, (name, col) in enumerate((("control", "#2a9d8f"), ("diabetic", "#e76f51"))):
        ax.bar(xs + (i - 0.5) * 0.38, [summ[name][k]["ratio"] for k in REGIONS], 0.38, color=col, label=name)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(xs, [k.replace("_", " ") for k in REGIONS])
    ax.set_ylabel("attention share ÷ area share")
    ax.set_title("Which foot regions the model attends to (1 = proportional to size)")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_regions.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
