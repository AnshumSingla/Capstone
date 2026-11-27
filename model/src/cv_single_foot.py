"""Fine-tuned single-foot CNN with robustness augmentation (PROJECT_LOG entry 12).

    python src/cv_single_foot.py [--arms real,real+syn] [--epochs 12]

One foot per image (photos are taken one foot at a time). MobileNetV3-Small, ImageNet init.
Training augmentation: mirror, rotation +-12 deg (p 0.7), scale 0.85-1.15 (p 0.7), sensor noise sigma 0-0.15 C,
global offset +-0.5 C. 'real+syn' adds 2,000 synthetic single feet cut from the 1,000 synthetic
two-foot images. Same eval pool / folds as cv_multisite.py; inner validation (20 % of real training
subjects) picks the epoch. Scores per subject: one_foot (left photo only) and two_feet (mean of both).
Each test fold is also scored under noise 0.1 C, rotation 5 deg and scale 1.1 to measure robustness.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from scipy.ndimage import affine_transform, rotate
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from src.feature_baseline import age_residual
from src.single_foot_bench import DATA, H, W, canvas

OUT = MODEL / "checkpoints_research" / "single_foot_cnn"
T_MEAN, T_STD = 30.0, 4.0


def norm(c):
    """Erode the foot edge by 2 px for EVERY image (train and test): rotation/scaling interpolation removes
    the cool edge rim from augmented images only, which made un-augmented test images look different."""
    from scipy.ndimage import binary_erosion
    m = binary_erosion(np.isfinite(c), iterations=2)
    return np.where(m, (np.nan_to_num(c) - T_MEAN) / T_STD, 0.0).astype(np.float32)


def scale_map(t, s):
    c = np.array(t.shape) / 2
    m = np.eye(2) / s
    return affine_transform(t, m, offset=c - m @ c, order=1, cval=np.nan)


def augment(c, rng):
    if rng.random() < 0.5:
        c = c[:, ::-1]
    if rng.random() < 0.7:
        c = rotate(c, rng.uniform(-12, 12), reshape=False, order=1, cval=np.nan)
    if rng.random() < 0.7:
        c = scale_map(c, rng.uniform(0.85, 1.15))
    m = np.isfinite(c)
    c = c + rng.normal(0, rng.uniform(0, 0.15), c.shape) + rng.uniform(-0.5, 0.5)
    return np.where(m, c, np.nan)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = models.mobilenet_v3_small(weights="IMAGENET1K_V1").features
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(576, 1))

    def forward(self, x):
        return self.h(F.adaptive_avg_pool2d(self.f(x.expand(-1, 3, -1, -1)), 1).flatten(1)).squeeze(-1)


@torch.no_grad()
def predict(net, maps, device):
    net.eval()
    x = torch.from_numpy(np.stack([norm(m) for m in maps]))[:, None]
    return torch.cat([torch.sigmoid(net(x[i:i + 64].to(device))).cpu() for i in range(0, len(x), 64)]).numpy()


def load_synthetic_feet(n_max=1000):
    df = pd.read_csv(DATA / "patients.csv")
    syn = df[(df.source == "synthetic") & (df.split == "train")].head(n_max)
    maps, ys = [], []
    for r in syn.itertuples():
        t = np.load(DATA / "images" / r.subject_id / "feet.npy")
        m = np.asarray(Image.open(DATA / "images" / r.subject_id / "feet_mask.png"))
        for lab in (1, 2):
            maps.append(canvas(np.where(m == lab, t, np.nan))); ys.append(r.Diabetic)
    return maps, np.array(ys)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="real,real+syn")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(DATA / "patients.csv")
    real = df[df.source == "hybrid"]
    calib = real[real.split == "train"]
    pool = real[real.split.isin(["val", "test"])].reset_index(drop=True)
    feet = {(s, sd): canvas(np.load(DATA / "images" / s / f"feet_{sd}.npy")) for s in real.subject_id for sd in ("L", "R")}
    age = real.set_index("subject_id").age
    syn_maps, syn_y = load_synthetic_feet() if "real+syn" in a.arms else ([], np.array([]))
    print(f"[single-foot] real feet {len(feet)}, synthetic feet {len(syn_maps)}, device {device}", flush=True)
    perturb = {"noise_0.1": lambda c: np.where(np.isfinite(c), c + np.random.default_rng(1).normal(0, 0.1, c.shape), np.nan),
               "rotate_5": lambda c: rotate(c, 5, reshape=False, order=1, cval=np.nan),
               "scale_1.1": lambda c: scale_map(c, 1.1)}
    rows = []
    for arm in a.arms.split(","):
        for rep in range(2):
            skf = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
            for k, (tr, te) in enumerate(skf.split(pool, pool.Diabetic)):
                t0 = time.time()
                torch.manual_seed(rep * 100 + k)
                rng = np.random.default_rng(rep * 100 + k)
                real_tr = pd.concat([calib, pool.iloc[tr]])
                fit, inner = train_test_split(real_tr, test_size=0.2, stratify=real_tr.Diabetic, random_state=rep * 10 + k)
                tr_maps = [feet[(s, sd)] for s in fit.subject_id for sd in ("L", "R")]
                tr_y = np.repeat(fit.Diabetic.values, 2)
                if arm == "real+syn":
                    tr_maps, tr_y = tr_maps + syn_maps, np.r_[tr_y, syn_y]
                net = Net().to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
                pos_w = torch.tensor((1 - tr_y.mean()) / tr_y.mean(), device=device)
                best, state = -1, None
                for ep in range(a.epochs):
                    net.train()
                    order = rng.permutation(len(tr_maps))
                    for i in range(0, len(order), a.batch):
                        j = order[i:i + a.batch]
                        x = torch.from_numpy(np.stack([norm(augment(tr_maps[t], rng)) for t in j]))[:, None].to(device)
                        y = torch.from_numpy(tr_y[j].astype(np.float32)).to(device)
                        loss = F.binary_cross_entropy_with_logits(net(x), y, pos_weight=pos_w)
                        opt.zero_grad(); loss.backward(); opt.step()
                    sched.step()
                    pv = predict(net, [feet[(s, sd)] for s in inner.subject_id for sd in ("L", "R")], device)
                    auc = roc_auc_score(inner.Diabetic.values, pv.reshape(-1, 2).mean(1))
                    if auc > best:
                        best, state = auc, {kk: v.detach().clone() for kk, v in net.state_dict().items()}
                net.load_state_dict(state)
                test = pool.iloc[te]
                variants = {"clean": lambda c: c, **perturb}
                for vname, f in variants.items():
                    pl = predict(net, [f(feet[(s, "L")]) for s in test.subject_id], device)
                    pr = predict(net, [f(feet[(s, "R")]) for s in test.subject_id], device)
                    for mode, p in (("one_foot", pl), ("two_feet", (pl + pr) / 2)):
                        rows += [dict(arm=arm, variant=vname, mode=mode, rep=rep, fold=k, subject_id=s, y=int(y),
                                      age=float(age[s]), p=float(pp)) for s, y, pp in zip(test.subject_id, test.Diabetic, p)]
                cur = pd.DataFrame([r for r in rows if r["arm"] == arm and r["rep"] == rep and r["fold"] == k
                                    and r["variant"] == "clean" and r["mode"] == "two_feet"])
                print(f"  {arm:8s} rep {rep} fold {k}  two-feet AUC {roc_auc_score(cur.y, cur.p):.3f}  inner {best:.3f}  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                pd.DataFrame(rows).to_csv(OUT / "oof_predictions.csv", index=False)
                del net; torch.cuda.empty_cache()
    oof = pd.DataFrame(rows)
    res = []
    for (arm, var, mode), g in oof.groupby(["arm", "variant", "mode"]):
        per = g.groupby(["rep", "fold"]).apply(lambda f: roc_auc_score(f.y, f.p), include_groups=False)
        sub = g.groupby("subject_id").agg(p=("p", "mean"), y=("y", "first"), age=("age", "first"))
        clean = oof[(oof.arm == arm) & (oof.variant == "clean") & (oof["mode"] == mode)].set_index(["rep", "fold", "subject_id"]).p
        cur = g.set_index(["rep", "fold", "subject_id"]).p
        res.append(dict(arm=arm, variant=var, mode=mode, auc=per.mean(), auc_sd=per.std(),
                        beyond_age=roc_auc_score(sub.y, age_residual(sub.p.values, sub.age.values)),
                        mean_abs_change=float((cur - clean).abs().mean())))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "summary.csv", index=False)
    lines = ["| arm | mode | test images | AUC (fold mean ± sd) | beyond age | mean abs. change vs clean |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.arm} | {r.mode} | {r.variant} | {r.auc:.3f} ± {r.auc_sd:.3f} | {r.beyond_age:.3f} | {r.mean_abs_change:.3f} |"
              for r in res.itertuples()]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
