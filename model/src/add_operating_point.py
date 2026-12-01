"""Add the "one_foot+tabular" operating point to the final v2b model without retraining.

    "data collection/.venv/Scripts/python.exe" model/src/add_operating_point.py

The final model (train_final.py) chose a decision threshold per input combination by Youden J on its 34
inner-validation subjects. One foot + clinical data was not among those combinations, so predict.py labelled it
"unvalidated". This script:
  1. scores the same 34 inner-validation subjects with one foot + clinical data and picks the Youden-J threshold,
     exactly as train_final.py did for the other combinations;
  2. takes the expected cross-validated performance of that combination from checkpoints_cv_multisite_v2c
     (same 2x5-fold protocol as v2b, re-run with the extra combination);
  3. writes both into the checkpoint meta (best.pt and meta.json). A backup of best.pt is kept.
The network weights are not changed.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

sys.argv.append("--v2")  # cv_multisite selects the v2 input set at import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cv_multisite import cache, scores, youden  # noqa: E402
import src.multisite_v2 as M  # noqa: E402
from src.multisite import CAPSTONE  # noqa: E402

KEY = "one_foot+tabular"
CKPT = CAPSTONE / "model" / "checkpoints_final_v2b" / "best.pt"
CV = CAPSTONE / "model" / "checkpoints_cv_multisite_v2c" / "cv_report.json"
DATA = CAPSTONE / "dataset_builder" / "data" / "unified"


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    df = pd.read_csv(DATA / "patients.csv")
    inner = df[df.subject_id.isin(meta["inner_val_ids"])]
    assert len(inner) == len(meta["inner_val_ids"]) == 34, len(inner)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = M.load(CKPT, device)
    data = cache(M.MultiSiteDataset(inner, DATA))
    p, y = scores(model, data, device, ("foot1",), True)
    thr = float(youden(y, p))

    cv = json.loads(CV.read_text(encoding="utf-8"))["results"][f"real+syn|{KEY}"]
    expected = dict(auc=round(cv["fold_auc_mean"], 3), auc_sd=round(cv["fold_auc_sd"], 3),
                    sens=round(cv["at_inner_val_threshold"]["sens"], 2),
                    spec=round(cv["at_inner_val_threshold"]["spec"], 2))

    backup = CKPT.with_name("best.pt.bak_before_one_foot_tabular")
    if not backup.exists():
        shutil.copy2(CKPT, backup)
    meta["thresholds"][KEY] = thr
    meta.setdefault("expected_performance_cv", {})[KEY] = expected
    meta["expected_performance_cv_source"] = {KEY: str(CV.relative_to(CAPSTONE))}
    ck["meta"] = meta
    torch.save(ck, CKPT)
    mj = CKPT.with_name("meta.json")
    m2 = json.loads(mj.read_text(encoding="utf-8"))
    m2["thresholds"][KEY] = thr
    m2["expected_performance_cv"][KEY] = expected
    m2["expected_performance_cv_source"] = meta["expected_performance_cv_source"]
    mj.write_text(json.dumps(m2, indent=2), encoding="utf-8")
    print(f"{KEY}: threshold {thr:.3f}, expected CV {expected}")


if __name__ == "__main__":
    main()
