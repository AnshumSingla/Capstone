"""Train the missing-modality multi-site model on dataset_builder/data/unified.

    python src/train_multisite.py --epochs 12

Train: synthetic (all 4 sites) + real D1 feet in the train split. 15% of synthetic subjects
are held out to measure behaviour for every subset of sites. Model selection uses real val
feet (image only) and the synthetic holdout. Reported diagnostic numbers come from REAL
test subjects only; synthetic-holdout tables show robustness to missing photos, not accuracy.
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.multisite import (CAPSTONE, GLU_MEAN, GLU_STD, SITES, MultiSiteDataset, MultiSiteNet,
                           modality_dropout, save)

DATASET = CAPSTONE / "dataset_builder" / "data" / "unified"


def cache(ds):
    """Load a whole (small) eval set into memory once."""
    return [torch.stack(t) for t in zip(*[ds[i] for i in range(len(ds))])]


@torch.no_grad()
def evaluate(model, data, device, sites, use_tab, batch=32):
    imgs, present, tab, tab_present, y, glu = data
    want = torch.tensor([s in sites for s in SITES])
    p_eval = present & want
    t_eval = tab_present & use_tab
    rows = (p_eval.sum(1) > 0) | t_eval
    if rows.sum() < 4:
        return None
    probs, preds = [], []
    model.eval()
    sel = torch.nonzero(rows).flatten()
    for i in range(0, len(sel), batch):
        j = sel[i:i + batch]
        logit, reg, _, _ = model(imgs[j].to(device), p_eval[j].to(device), tab[j].to(device), t_eval[j].to(device))
        probs.append(torch.sigmoid(logit).cpu())
        preds.append(reg.cpu())
    p, g = torch.cat(probs).numpy(), torch.cat(preds).numpy()
    yy, gg = y[sel].numpy(), glu[sel].numpy()
    ok = ~np.isnan(gg)
    return dict(n=int(len(sel)), auc=float(roc_auc_score(yy, p)) if len(set(yy)) == 2 else None,
                acc=float(((p > 0.5) == yy).mean()),
                glucose_mae_mgdl=float(np.abs(g[ok] - gg[ok]).mean() * GLU_STD) if ok.any() else None)


def subsets():
    for k in range(1, len(SITES) + 1):
        yield from itertools.combinations(SITES, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--out", default=str(CAPSTONE / "model" / "checkpoints_multisite"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.dataset) / "patients.csv")
    tr = df[df.split == "train"]
    syn = tr[tr.source == "synthetic"]
    syn_fit, syn_hold = train_test_split(syn, test_size=0.15, stratify=syn.Diabetic, random_state=args.seed)
    fit = pd.concat([syn_fit, tr[tr.source != "synthetic"]])
    val, test = df[df.split == "val"], df[df.split == "test"]
    print(f"[multisite] fit {len(fit)} (real {int((fit.source != 'synthetic').sum())}), synthetic holdout {len(syn_hold)}, "
          f"real val {len(val)}, real test {len(test)}, device={device}")

    loader = DataLoader(MultiSiteDataset(fit, args.dataset, train=True), batch_size=args.batch, shuffle=True)
    val_c = cache(MultiSiteDataset(val, args.dataset))
    hold_c = cache(MultiSiteDataset(syn_hold, args.dataset))

    model = MultiSiteNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pos = fit.Diabetic.mean()
    pos_w = torch.tensor((1 - pos) / pos, device=device)
    best, history = -1, []
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for imgs, present, tab, tab_present, y, glu in loader:
            present, tab_present = modality_dropout(present, tab_present)
            imgs, present, tab, tab_present, y, glu = (t.to(device) for t in (imgs, present, tab, tab_present, y, glu))
            logit, reg, aux, _ = model(imgs, present, tab, tab_present)
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
            if present.any():
                yy = y.unsqueeze(1).expand_as(aux)[present]
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(aux[present], yy, pos_weight=pos_w)
            ok = ~torch.isnan(glu)
            if ok.any():
                loss = loss + 0.5 * F.smooth_l1_loss(reg[ok], glu[ok])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        v_feet = evaluate(model, val_c, device, ("feet",), False)
        h_all = evaluate(model, hold_c, device, SITES, False)
        score = np.mean([v_feet["auc"], h_all["auc"]])
        history.append(dict(epoch=ep + 1, loss=tot / len(fit), val_real_feet_auc=v_feet["auc"],
                            holdout_all_sites_auc=h_all["auc"], holdout_glucose_mae=h_all["glucose_mae_mgdl"]))
        print(f"  ep {ep + 1:2d} loss {tot / len(fit):.3f}  real-val feet AUC {v_feet['auc']:.3f}  "
              f"synthetic all-sites AUC {h_all['auc']:.3f}  glucose MAE {h_all['glucose_mae_mgdl']:.1f}")
        if score > best:
            best = score
            save(model, out / "best.pt", dict(epoch=ep + 1, args=vars(args), sites=SITES))

    from src.multisite import load
    model, _ = load(out / "best.pt", device)
    test_c = cache(MultiSiteDataset(test, args.dataset))
    report = dict(args=vars(args), history=history, n_fit=len(fit), n_holdout=len(syn_hold), n_val=len(val),
                  n_test=len(test))
    report["real_test"] = {name: evaluate(model, test_c, device, s, t) for name, s, t in (
        ("feet_only", ("feet",), False), ("tabular_only", (), True), ("feet+tabular", ("feet",), True))}
    report["real_val"] = {name: evaluate(model, val_c, device, s, t) for name, s, t in (
        ("feet_only", ("feet",), False), ("tabular_only", (), True), ("feet+tabular", ("feet",), True))}
    report["synthetic_holdout_by_subset"] = {
        f"{'+'.join(s)}{' +tab' if t else ''}": evaluate(model, hold_c, device, s, t)
        for s in subsets() for t in (False, True)}
    report["synthetic_holdout_by_subset"]["tabular_only"] = evaluate(model, hold_c, device, (), True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Multi-site model report", "",
             "## Real test subjects (D1 feet; only feet exist for real subjects)", "",
             "| inputs | n | AUC | accuracy |", "|---|---|---|---|"]
    for k, r in report["real_test"].items():
        lines.append(f"| {k} | {r['n']} | {r['auc']:.3f} | {r['acc']:.3f} |")
    lines += ["", "Tabular includes real D1 age; D1 controls are ~28 y younger, so tabular-only mostly measures age.", "",
              "## Synthetic holdout: robustness to missing photos (NOT diagnostic accuracy)", "",
              "| sites given | AUC | glucose MAE (mg/dL) |", "|---|---|---|"]
    for k, r in report["synthetic_holdout_by_subset"].items():
        lines.append(f"| {k} | {r['auc']:.3f} | {r['glucose_mae_mgdl']:.1f} |")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
