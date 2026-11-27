"""Honest foot baseline: subject-level cross-validation on the real D1 temperature maps.

Replaces the per-image DS-001 split (98% of test feet had a copy in training). Each
subject's two feet stay in the same fold; augmentation happens only inside training.
Because D1 controls are ~28 y younger than diabetics (age alone: AUC 0.97), the script
also tests whether the CNN adds information beyond age.

    python src/cv_d1.py --folds 5 --epochs 25
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import FootClassifier

CAPSTONE = Path(__file__).resolve().parents[2]
D1 = CAPSTONE / "dataset_builder" / "data" / "public" / "d1_plantar"
T_MEAN, T_STD, SIZE = 30.0, 4.0, 224


def prep_foot(arr):
    """Crop to the foot, pad to square, resize to SIZE. Returns [1,S,S] normalised temps (background 0)."""
    ys, xs = np.nonzero(np.isfinite(arr))
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = arr.shape
    side = max(h, w)
    canvas = np.full((side, side), np.nan, np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = arr
    x = torch.from_numpy(np.nan_to_num((canvas - T_MEAN) / T_STD, nan=0.0))[None, None]
    return F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]


class FootSet(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train  # items: list of (tensor[1,S,S], label)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        if self.train:
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            angle = float(torch.empty(1).uniform_(-12, 12)) * np.pi / 180
            theta = torch.tensor([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0]],
                                 dtype=torch.float32)[None]
            grid = F.affine_grid(theta, x[None].shape, align_corners=False)
            x = F.grid_sample(x[None], grid, align_corners=False)[0]
            fg = x != 0
            x = torch.where(fg, x + float(torch.randn(1)) * 0.25, x)  # ~1 C global offset (ambient shift)
        return x.expand(3, -1, -1), torch.tensor(float(y))


def train_fold(train_items, val_items, args, device):
    model = FootClassifier(freeze_backbone=False).to(device)
    pos = sum(y for _, y in train_items)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(train_items) - pos) / max(pos, 1)], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    tl = DataLoader(FootSet(train_items, True), batch_size=args.batch, shuffle=True)
    best_auc, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            loss = crit(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        sched.step()
        p = predict(model, val_items, device)
        yv = [y for _, y in val_items]
        auc = roc_auc_score(yv, p) if len(set(yv)) == 2 else 0
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_auc


@torch.no_grad()
def predict(model, items, device):
    model.eval()
    xs = torch.stack([x.expand(3, -1, -1) for x, _ in items])
    out = []
    for i in range(0, len(xs), 64):
        out.append(torch.sigmoid(model(xs[i:i + 64].to(device))).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(CAPSTONE / "model" / "checkpoints_cv_d1"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(D1 / "index.csv")
    meta = pd.read_csv(D1 / "metadata.csv").set_index("subject_id")
    subjects = idx.groupby("subject_id").diabetic.first()
    feet = {(r.subject_id, r.side): prep_foot(np.load(r.path)) for r in idx.itertuples()}
    sids = subjects.index.to_numpy()
    y_subj = subjects.to_numpy()
    print(f"[cv] {len(sids)} subjects ({y_subj.sum()} diabetic), {len(feet)} feet, device={device}")

    skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    oof = pd.Series(np.nan, index=sids)
    folds = []
    for k, (tr_i, te_i) in enumerate(skf.split(sids, y_subj)):
        tr_s, te_s = sids[tr_i], sids[te_i]
        # inner validation split (by subject) for checkpoint selection
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed + k)
        a, b = next(inner.split(tr_s, y_subj[tr_i], groups=tr_s))
        fit_s, val_s = tr_s[a], tr_s[b]

        def items(ss):
            return [(feet[(s, side)], subjects[s]) for s in ss for side in ("L", "R") if (s, side) in feet]
        model, val_auc = train_fold(items(fit_s), items(val_s), args, device)
        for s in te_s:  # subject score = mean over both feet
            oof[s] = predict(model, [(feet[(s, side)], 0) for side in ("L", "R") if (s, side) in feet], device).mean()
        yt, pt = subjects[te_s].to_numpy(), oof[te_s].to_numpy()
        m = dict(fold=k, n_test=len(te_s), inner_val_auc=val_auc, auc=roc_auc_score(yt, pt),
                 acc=accuracy_score(yt, pt > 0.5), sens=float(((pt > 0.5) & (yt == 1)).sum() / max((yt == 1).sum(), 1)),
                 spec=float(((pt <= 0.5) & (yt == 0)).sum() / max((yt == 0).sum(), 1)))
        folds.append(m)
        print(f"  fold {k}: AUC {m['auc']:.3f} acc {m['acc']:.3f} sens {m['sens']:.3f} spec {m['spec']:.3f}")

    f = pd.DataFrame(folds)
    df = pd.DataFrame({"subject_id": sids, "diabetic": y_subj, "cnn_score": oof.to_numpy(),
                       "age": meta.loc[sids, "age"].to_numpy()})
    df.to_csv(out / "oof_predictions.csv", index=False)

    # Does the CNN add anything beyond age? Compare CV AUC of age-only vs age + out-of-fold CNN score.
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    age_auc = roc_auc_score(df.diabetic, cross_val_predict(lr, df[["age"]], df.diabetic, cv=cv, method="predict_proba")[:, 1])
    both_auc = roc_auc_score(df.diabetic, cross_val_predict(lr, df[["age", "cnn_score"]], df.diabetic, cv=cv,
                                                            method="predict_proba")[:, 1])
    # Residual check: CNN score vs diabetes after removing what age explains
    resid = df.cnn_score - np.poly1d(np.polyfit(df.age, df.cnn_score, 1))(df.age)
    older = df[df.age >= 35]
    report = dict(
        method="5-fold subject-level CV on D1 temperature maps; MobileNetV3-Small (ImageNet init), full fine-tune; "
               "inner subject-level split for checkpoint selection; augmentation in training only",
        n_subjects=int(len(df)), n_diabetic=int(df.diabetic.sum()),
        cnn_auc_mean=float(f.auc.mean()), cnn_auc_sd=float(f.auc.std()),
        acc_mean=float(f.acc.mean()), sens_mean=float(f.sens.mean()), spec_mean=float(f.spec.mean()),
        cnn_auc_pooled_oof=float(roc_auc_score(df.diabetic, df.cnn_score)),
        age_only_auc=float(age_auc), age_plus_cnn_auc=float(both_auc),
        cnn_residual_after_age_auc=float(roc_auc_score(df.diabetic, resid)),
        age_ge35_subset=dict(n_control=int((older.diabetic == 0).sum()), n_diabetic=int(older.diabetic.sum()),
                             cnn_auc=float(roc_auc_score(older.diabetic, older.cnn_score))
                             if older.diabetic.nunique() == 2 else None),
        folds=folds, args=vars(args),
    )
    (out / "cv_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("folds", "args", "method")}, indent=2))


if __name__ == "__main__":
    main()
