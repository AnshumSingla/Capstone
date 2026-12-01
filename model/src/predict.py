"""Predict T2D risk + glucose from WHATEVER photos a patient has (any subset of 4 sites).

    python src/predict.py --feet left.jpg right.jpg --face FLIR0047.jpg --age 52 --bmi 27 --sex M
    python src/predict.py --feet left.jpg                        # one foot photo is enough (model v2)
    python src/predict.py --hands hand.npy                       # one photo, no clinical data
    python src/predict.py --age 60 --bmi 31 --sex F              # no photos: tabular only

Inputs: FLIR radiometric .jpg (decoded to deg C, EXIF-rotated) or .npy temperature maps.
The body part is segmented automatically (Otsu threshold on temperature + largest blobs).
Model v2 (default when checkpoints_final_v2b exists): feet are ONE foot per photo, 1 or 2 photos, sole facing
the camera; the foot is rotated upright automatically. Model v1 expects one two-foot image.
Research prototype trained mostly on synthetic data; not a diagnostic device.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.multisite import CAPSTONE, GLU_MEAN, GLU_STD, SITES, TAB_COLS, load, norm_tab, prep_temp

DEFAULT_CKPT = next((p for p in (CAPSTONE / "model" / "checkpoints_final_v2b" / "best.pt",
                                  CAPSTONE / "model" / "checkpoints_final" / "best.pt",
                                  CAPSTONE / "model" / "checkpoints_multisite" / "best.pt") if p.exists()), None)


def otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def auto_mask(temp, n_blobs=1):
    """Warm body part vs cooler room: Otsu threshold, keep the n largest blobs, fill holes."""
    t = np.asarray(temp, np.float32)
    m = np.isfinite(t)
    m &= t > otsu(t[m])
    lab, n = label(m)
    if n == 0:
        return m.astype(np.uint8)
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.argsort(sizes)[::-1][:n_blobs] + 1
    return binary_fill_holes(np.isin(lab, keep)).astype(np.uint8)


def load_image(path, site):
    p = Path(path)
    if p.suffix.lower() == ".npy":
        temp = np.load(p)
    else:
        sys.path.insert(0, str(CAPSTONE / "dataset_builder"))
        from common import read_flir
        temp, _ = read_flir(p)
    if np.isnan(temp).any():  # already masked (e.g. D1 maps): NaN = background
        mask = np.isfinite(temp).astype(np.uint8)
    else:
        mask = auto_mask(temp, n_blobs=2 if site == "feet" else 1)
    return temp, mask


def run_predict(feet=None, hands=None, face=None, tongue=None, age=None, bmi=None, sex=None, atm=None,
                humidity=None, distance=None, checkpoint=None, return_inputs=False):
    """Same as the CLI, as a function (used by webapp/server.py). Paths for images; returns the result dict.
    With return_inputs=True also returns {site: preprocessed deg-C-normalised array} = what the model saw."""
    from types import SimpleNamespace
    checkpoint = str(checkpoint or DEFAULT_CKPT)
    a = SimpleNamespace(feet=feet, hands=hands, face=face, tongue=tongue, age=age, bmi=bmi, sex=sex, atm=atm,
                        humidity=humidity, distance=distance)

    ck_meta = torch.load(checkpoint, map_location="cpu", weights_only=False)["meta"]
    v2 = ck_meta.get("version") == 2
    if v2:
        import src.multisite_v2 as M
        from src.own_patients import foot_mask, upright_foot
        sites = M.SITES
        imgs = torch.full((1, len(sites), 1, M.H, M.W), float("nan"))
        present = torch.zeros(1, len(sites), dtype=torch.bool)
        for q, f in enumerate((a.feet or [])[:2]):
            temp, mask = load_image(f, "foot")
            if Path(f).suffix.lower() == ".npy" and np.isnan(temp).any():
                foot = temp  # already a masked, upright single foot (e.g. D1 feet_L.npy)
            else:
                foot = upright_foot(temp, foot_mask(temp))
            imgs[0, q], present[0, q] = M.prep(M.foot_canvas(foot)), True
        for s in ("hands", "face", "tongue"):
            if getattr(a, s):
                temp, mask = load_image(getattr(a, s), s)
                k = sites.index(s)
                imgs[0, k], present[0, k] = M.prep(M.site_map(np.nan_to_num(temp, nan=0), mask)), True
        load_fn = M.load
    else:
        sites = SITES
        imgs = torch.zeros(1, len(sites), 1, 240, 320)
        present = torch.zeros(1, len(sites), dtype=torch.bool)
        if a.feet and len(a.feet) > 1:
            raise ValueError("model v1 takes one two-foot image for feet")
        for k, s in enumerate(sites):
            v = (a.feet or [None])[0] if s == "feet" else getattr(a, s)
            if v:
                temp, mask = load_image(v, s)
                imgs[0, k], present[0, k] = prep_temp(temp, mask), True
        load_fn = load
    tab = norm_tab({"age": a.age, "bmi": a.bmi, "sex": a.sex, "Atmospheric_Temp_C": a.atm,
                    "Relative_Humidity_pct": a.humidity, "Object_Distance_m": a.distance})
    tab_present = torch.tensor([tab is not None])
    tab = torch.from_numpy(tab)[None] if tab is not None else torch.zeros(1, len(TAB_COLS))
    if not present.any() and not tab_present.any():
        raise ValueError("give at least one image, or age and BMI")

    model, meta = load_fn(checkpoint)
    with torch.no_grad():
        logit, reg, aux, w = model(imgs, present, tab, tab_present)
    used = [s for k, s in enumerate(sites) if present[0, k]]
    has_tab = bool(tab_present)
    # Which validated operating point applies (thresholds chosen on real inner-val subjects, Youden J).
    if v2:
        n_feet = sum(s.startswith("foot") for s in used)
        only_feet = n_feet == len(used) and n_feet > 0
        key = ("two_feet+tabular" if n_feet == 2 and has_tab else "two_feet" if n_feet == 2 else
               "one_foot+tabular" if n_feet == 1 and has_tab else "one_foot" if n_feet == 1 else None) \
            if only_feet else ("tabular_only" if not used else None)
        if key and key not in meta.get("thresholds", {}):  # older checkpoint without this operating point
            key = None
    else:
        key = ("feet+tabular" if has_tab else "feet_only") if used == ["feet"] else "tabular_only" if not used else None
    thresholds = meta.get("thresholds", {})
    thr = thresholds.get(key, 0.5) if key else 0.5
    thr = min(max(thr, 1e-4), 1 - 1e-4)
    shift = float(np.log(thr / (1 - thr)))
    raw = float(torch.sigmoid(logit))
    score = float(torch.sigmoid(logit - shift))  # 0.5 == decision threshold
    expected = meta.get("expected_performance_cv", {}).get(key) if key else None
    result = {
        "risk_score": round(score, 3),
        "risk": "elevated" if score >= 0.5 else "low",
        "risk_score_meaning": "model output shifted so 0.5 = validated decision threshold; not a calibrated probability",
        "raw_model_output": round(raw, 3),
        "decision_threshold_raw": round(thr, 3),
        "operating_point": key or "unvalidated (no real data for these sites; synthetic only, threshold 0.5)",
        "expected_performance_cv": expected,
        "glucose_estimate_mgdl": round(float(reg) * GLU_STD + GLU_MEAN),
        "sites_used": used,
        "model_version": 2 if v2 else 1,
        "sites_missing": [s for s in sites if s not in used],
        "clinical_data_used": has_tab,
        "site_attention": {s: round(float(w[0, k]), 3) for k, s in enumerate(sites) if present[0, k]},
        "per_site_raw_output": {s: round(float(torch.sigmoid(aux[0, k])), 3) for k, s in enumerate(sites)
                                if present[0, k]},
        "note": "Research prototype. Real validation exists only for feet (D1, cross-validated); hands/face/tongue "
                "are trained on synthetic data; glucose output is not validated on real patients. Not for clinical use.",
    }
    if return_inputs:
        seen = {s: imgs[0, k, 0].numpy() for k, s in enumerate(sites) if present[0, k]}
        return result, seen
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feet", nargs="+", help="v2: 1-2 single-foot photos; v1: one two-foot image")
    for s in ("hands", "face", "tongue"):
        ap.add_argument(f"--{s}", help=f"{s} thermal image (.jpg FLIR radiometric or .npy deg C)")
    ap.add_argument("--age", type=float)
    ap.add_argument("--bmi", type=float)
    ap.add_argument("--sex", choices=["M", "F"])
    ap.add_argument("--atm", type=float, help="room temperature C")
    ap.add_argument("--humidity", type=float)
    ap.add_argument("--distance", type=float)
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    a = ap.parse_args()
    try:
        result = run_predict(a.feet, a.hands, a.face, a.tongue, a.age, a.bmi, a.sex, a.atm, a.humidity,
                             a.distance, a.checkpoint)
    except ValueError as e:
        ap.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
