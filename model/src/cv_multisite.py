"""Cross-validated real-data evaluation of the multi-site model, and does synthetic data help?

    python src/cv_multisite.py --repeats 2 --folds 5

Why: the single-split result (34 real test subjects, val also used for checkpointing) is too
small/noisy to report. Here:

- Eval pool E = the 67 real D1 subjects in val+test. They were NOT used to calibrate the foot
  generator (calibrate_feet.py used only the 100 train-split subjects), so synthetic data is
  never fitted on anyone we test on.
- Calibration pool C = 100 real train subjects: always in training (both arms).
- Repeated stratified K-fold over E. Each outer fold:
    inner val (20% of real training subjects) -> checkpoint + decision threshold (Youden J)
    outer fold -> metrics, never seen before.
- Arms: 'real'      = real feet (+ tabular) only
        'real+syn'  = the same + 1000 synthetic subjects (all 4 sites)
- Inputs reported: feet image only, feet + tabular, tabular only.
- Age analysis on pooled out-of-fold scores (D1 controls are ~28 y younger).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.multisite import BACKBONES, CAPSTONE
import importlib
V2 = "--v2" in sys.argv  # model v2: single-foot slots + augmentation for all sites (multisite_v2.py)
_ms = importlib.import_module("src.multisite_v2" if V2 else "src.multisite")
SITES, MultiSiteDataset, MultiSiteNet, modality_dropout = _ms.SITES, _ms.MultiSiteDataset, _ms.MultiSiteNet, _ms.modality_dropout

DATASET = CAPSTONE / "dataset_builder" / "data" / "unified"
if V2:
    INPUTS = {"one_foot": (("foot1",), False), "one_foot+tabular": (("foot1",), True),
              "two_feet": (("foot1", "foot2"), False),
              "two_feet+tabular": (("foot1", "foot2"), True), "tabular_only": ((), True)}
    FEET = "two_feet"
else:
    INPUTS = {"feet_only": (("feet",), False), "feet+tabular": (("feet",), True), "tabular_only": ((), True)}
    FEET = "feet_only"


def cache(ds):
    return [torch.stack(t) for t in zip(*[ds[i] for i in range(len(ds))])]


@torch.no_grad()
def scores(model, data, device, sites, use_tab, batch=32):
    imgs, present, tab, tab_present, y, _ = data
    want = torch.tensor([s in sites for s in SITES])
    p_eval, t_eval = present & want, tab_present & use_tab
    model.eval()
    out = []
    for i in range(0, len(y), batch):
        sl = slice(i, i + batch)
        logit, _, _, _ = model(imgs[sl].to(device), p_eval[sl].to(device), tab[sl].to(device), t_eval[sl].to(device))
        out.append(torch.sigmoid(logit).cpu())
    return torch.cat(out).numpy(), y.numpy()


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))


def op(y, p, t):
    pred = p >= t
    return dict(sens=float(pred[y == 1].mean()), spec=float((~pred[y == 0]).mean()), acc=float((pred == y).mean()))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def train_fold(fit, inner_val, args, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(MultiSiteDataset(fit, args.dataset, train=True), batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    val_c = cache(MultiSiteDataset(inner_val, args.dataset))
    model = MultiSiteNet(backbone=args.backbone).to(device)
    synth = (fit.source == "synthetic").any()
    epochs = args.epochs_syn if synth else args.epochs_real
    adv_w = getattr(args, "adv_age", 0.0)
    params = list(model.parameters())
    if adv_w > 0:  # age adversary on the IMAGE embedding only (age may still enter via the tabular branch)
        adv = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(device)
        params += list(adv.parameters())
        grab = {}
        model.cls.register_forward_hook(lambda m, inp, out: grab.__setitem__("z", inp[0]))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos = fit.Diabetic.mean()
    pos_w = torch.tensor((1 - pos) / pos, device=device)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for imgs, present, tab, tab_present, y, glu in loader:
            age_ok = tab_present.clone()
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
            if adv_w > 0:
                rows = age_ok.to(device) & (present.sum(1) > 0)
                if rows.any():
                    a_pred = adv(_GradReverse.apply(grab["z"][rows, :128])).squeeze(-1)
                    loss = loss + adv_w * F.mse_loss(a_pred, tab[rows, 0])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        p, y = scores(model, val_c, device, *INPUTS[FEET])
        auc = roc_auc_score(y, p)
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.inner_val_scores = {k: scores(model, val_c, device, *v) for k, v in INPUTS.items()}  # (p, y) for calibration
    thr = {k: youden(y, p) for k, (p, y) in model.inner_val_scores.items()}
    return model, thr, best


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--epochs-real", type=int, default=25)
    ap.add_argument("--epochs-syn", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", default="real,real+syn")
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=BACKBONES)
    ap.add_argument("--v2", action="store_true", help="model v2 (single-foot slots + augmentation, multisite_v2.py)")
    ap.add_argument("--no-syn-feet", action="store_true", help="v2: do not train on synthetic feet")
    ap.add_argument("--resume", action="store_true", help="keep finished folds in --out and run only the missing ones")
    ap.add_argument("--syn-csv", default=None, help="alternative synthetic set (e.g. dataset_builder/data/ablation/<v>/patients.csv)")
    ap.add_argument("--n-syn", type=int, default=0, help="stratified subsample of synthetic subjects (0 = all)")
    ap.add_argument("--adv-age", type=float, default=0.0, help="weight of the age-adversarial loss on the image embedding")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--out", default=str(CAPSTONE / "model" / "checkpoints_cv_multisite"))
    args = ap.parse_args()
    if getattr(args, "no_syn_feet", False):
        import src.multisite_v2 as _v2
        _v2.SYN_FEET = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.dataset) / "patients.csv")
    real = df[df.source == "hybrid"]
    calib = real[real.split == "train"]
    pool = real[real.split.isin(["val", "test"])].reset_index(drop=True)
    syn = df[(df.source == "synthetic") & (df.split == "train")]
    if args.syn_csv:
        syn = pd.read_csv(args.syn_csv)
    if args.n_syn and args.n_syn < len(syn):
        syn = train_test_split(syn, train_size=args.n_syn, stratify=syn.Diabetic, random_state=0)[0]
    print(f"[cv] eval pool {len(pool)} ({int((pool.Diabetic == 0).sum())} controls), calib {len(calib)}, "
          f"synthetic {len(syn)}, device {device}")

    rows, fold_log, inner_rows = [], [], []
    done = set()
    if args.resume and (out / "oof_predictions.csv").exists():  # keep finished (rep, fold, arm) and run the rest
        rows = pd.read_csv(out / "oof_predictions.csv").to_dict("records")
        if (out / "inner_val_predictions.csv").exists():
            inner_rows = pd.read_csv(out / "inner_val_predictions.csv").to_dict("records")
        done = {(r["rep"], r["fold"], r["arm"]) for r in rows}
        print(f"[cv] resuming: {len(done)} finished (rep, fold, arm) kept", flush=True)
    for rep in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=100 + rep)
        for k, (tr_i, te_i) in enumerate(skf.split(pool, pool.Diabetic)):
            real_tr = pd.concat([calib, pool.iloc[tr_i]])
            fit_r, inner = train_test_split(real_tr, test_size=0.2, stratify=real_tr.Diabetic, random_state=rep * 10 + k)
            test = pool.iloc[te_i]
            test_c = cache(MultiSiteDataset(test, args.dataset))
            for arm in args.arms.split(","):
                if (rep, k, arm) in done:
                    continue
                fit = pd.concat([fit_r, syn]) if arm == "real+syn" else fit_r
                t0 = time.time()
                model, thr, vbest = train_fold(fit, inner, args, device, seed=rep * 100 + k)
                for name, (ip, iy) in model.inner_val_scores.items():
                    inner_rows += [dict(rep=rep, fold=k, arm=arm, inputs=name, subject_id=sid, y=int(yy), p=float(pp))
                                   for sid, pp, yy in zip(inner.subject_id, ip, iy)]
                pd.DataFrame(inner_rows).to_csv(out / "inner_val_predictions.csv", index=False)
                for name, (s, t) in INPUTS.items():
                    p, y = scores(model, test_c, device, s, t)
                    for sid, pp, yy, age in zip(test.subject_id, p, y, test.age):
                        rows.append(dict(rep=rep, fold=k, arm=arm, inputs=name, subject_id=sid, y=int(yy),
                                         age=float(age), p=float(pp), thr=thr[name]))
                fold_log.append(dict(rep=rep, fold=k, arm=arm, inner_val_feet_auc=vbest, thresholds=thr,
                                     minutes=(time.time() - t0) / 60))
                fp = [r for r in rows if r["rep"] == rep and r["fold"] == k and r["arm"] == arm and r["inputs"] == FEET]
                fy, fpp = np.array([r["y"] for r in fp]), np.array([r["p"] for r in fp])
                print(f"  rep {rep} fold {k} {arm:9s} feet AUC {roc_auc_score(fy, fpp):.3f}  "
                      f"inner-val {vbest:.3f}  thr {thr[FEET]:.2f}  {(time.time() - t0) / 60:.1f} min", flush=True)
                pd.DataFrame(rows).to_csv(out / "oof_predictions.csv", index=False)
                del model
                torch.cuda.empty_cache()

    oof = pd.DataFrame(rows)
    report = dict(args=vars(args), n_pool=len(pool), n_pool_controls=int((pool.Diabetic == 0).sum()),
                  n_calib=len(calib), n_synthetic=len(syn), folds=fold_log, results={})
    for (arm, inp), g in oof.groupby(["arm", "inputs"]):
        per = g.groupby(["rep", "fold"]).apply(lambda f: roc_auc_score(f.y, f.p) if f.y.nunique() == 2 else np.nan,
                                               include_groups=False)
        pooled = [roc_auc_score(r.y, r.p) for _, r in g.groupby("rep")]
        at_half = op(g.y.values, g.p.values, 0.5)
        at_thr = op(g.y.values, g.p.values, g.thr.values)
        report["results"][f"{arm}|{inp}"] = dict(fold_auc_mean=float(per.mean()), fold_auc_sd=float(per.std()),
                                                 pooled_auc_per_repeat=pooled, at_0_5=at_half, at_inner_val_threshold=at_thr)

    # age confound analysis on feet-only image scores (averaged over repeats per subject)
    age_rep = {}
    subj = oof[oof.inputs == FEET].groupby(["arm", "subject_id"]).agg(p=("p", "mean"), y=("y", "first"),
                                                                             age=("age", "first")).reset_index()
    for arm, g in subj.groupby("arm"):
        a = g.age.values.reshape(-1, 1)
        resid = g.p.values - LinearRegression().fit(a, g.p.values).predict(a)
        lr = cross_val_predict(LogisticRegression(), np.c_[g.age, g.p], g.y, cv=5, method="predict_proba")[:, 1]
        old = g[g.age >= 35]
        age_rep[arm] = dict(age_only_auc=float(roc_auc_score(g.y, g.age)), cnn_auc=float(roc_auc_score(g.y, g.p)),
                            cnn_age_residual_auc=float(roc_auc_score(g.y, resid)),
                            age_plus_cnn_auc_cv=float(roc_auc_score(g.y, lr)),
                            age35plus=dict(n=len(old), controls=int((old.y == 0).sum()),
                                           cnn_auc=float(roc_auc_score(old.y, old.p)) if old.y.nunique() == 2 else None))
    report["age_analysis"] = age_rep
    (out / "cv_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Cross-validated multi-site model on real D1 feet", "",
             f"Eval pool: {len(pool)} real subjects ({report['n_pool_controls']} controls) never used for generator "
             f"calibration; {args.repeats}x{args.folds}-fold CV. Threshold picked on inner validation (Youden J).", "",
             "| arm | inputs | AUC (fold mean ± sd) | sens / spec @0.5 | sens / spec @val-thr |", "|---|---|---|---|---|"]
    for key, r in report["results"].items():
        arm, inp = key.split("|")
        a, b = r["at_0_5"], r["at_inner_val_threshold"]
        lines.append(f"| {arm} | {inp} | {r['fold_auc_mean']:.3f} ± {r['fold_auc_sd']:.3f} | "
                     f"{a['sens']:.2f} / {a['spec']:.2f} | {b['sens']:.2f} / {b['spec']:.2f} |")
    lines += ["", "## Age confound (feet image score, subject-averaged)", "",
              "| arm | age only | CNN | CNN after removing age | age+CNN | CNN, age≥35 (n, controls) |", "|---|---|---|---|---|---|"]
    for arm, r in age_rep.items():
        o = r["age35plus"]
        lines.append(f"| {arm} | {r['age_only_auc']:.3f} | {r['cnn_auc']:.3f} | {r['cnn_age_residual_auc']:.3f} | "
                     f"{r['age_plus_cnn_auc_cv']:.3f} | {o['cnn_auc'] if o['cnn_auc'] is None else round(o['cnn_auc'], 3)} "
                     f"({o['n']}, {o['controls']}) |")
    (out / "cv_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
