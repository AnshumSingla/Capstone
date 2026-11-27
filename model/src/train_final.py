"""Train the final deployable multi-site model with the procedure validated in cv_multisite.py.

    python src/train_final.py

Data: all 167 real D1 subjects + 1000 synthetic subjects. 20% of the real subjects (stratified)
are held out as inner validation for the checkpoint and per-input decision thresholds (Youden J),
exactly as in each CV fold. Expected real-world performance = the CV estimate
(checkpoints_cv_multisite/cv_report.md), not anything measured on this inner split.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cv_multisite import DATASET, V2, train_fold
from src.multisite import CAPSTONE
if V2:
    from src.multisite_v2 import SITES, save
else:
    from src.multisite import SITES, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs-real", type=int, default=25)
    ap.add_argument("--epochs-syn", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", default="mobilenet_v3_small")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--no-syn-feet", action="store_true", help="v2: do not train on synthetic feet")
    ap.add_argument("--cv-report", default=str(CAPSTONE / "model" / "checkpoints_cv_multisite" / "cv_report.json"))
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--out", default=str(CAPSTONE / "model" / "checkpoints_final"))
    args = ap.parse_args()
    if getattr(args, "no_syn_feet", False):
        import src.multisite_v2 as _v2
        _v2.SYN_FEET = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.dataset) / "patients.csv")
    real = df[df.source == "hybrid"]
    syn = df[(df.source == "synthetic") & (df.split == "train")]
    fit_r, inner = train_test_split(real, test_size=0.2, stratify=real.Diabetic, random_state=args.seed)
    fit = pd.concat([fit_r, syn])
    print(f"[final] fit {len(fit)} (real {len(fit_r)}, synthetic {len(syn)}), inner val {len(inner)}, device {device}")
    model, thr, vbest = train_fold(fit, inner, args, device, seed=args.seed)

    cv = json.loads(Path(args.cv_report).read_text(encoding="utf-8")) if Path(args.cv_report).exists() else {"results": {}}
    expected = {k.split("|")[1]: dict(auc=round(v["fold_auc_mean"], 3), auc_sd=round(v["fold_auc_sd"], 3),
                                      sens=round(v["at_inner_val_threshold"]["sens"], 2),
                                      spec=round(v["at_inner_val_threshold"]["spec"], 2))
                for k, v in cv["results"].items() if k.startswith("real+syn|")} if Path(args.cv_report).exists() else {}
    meta = dict(args=vars(args), backbone=args.backbone, sites=SITES, thresholds=thr, inner_val_feet_auc=vbest,
                inner_val_ids=inner.subject_id.tolist(), expected_performance_cv=expected)
    save(model, out / "best.pt", meta)
    (out / "meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "inner_val_ids"}, indent=2),
                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("inner_val_ids", "args")}, indent=2))


if __name__ == "__main__":
    main()
