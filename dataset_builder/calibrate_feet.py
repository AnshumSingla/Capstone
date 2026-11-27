"""Calibrate the synthetic foot pattern from REAL D1 subjects in the train split only.

    python build_dataset.py --n-synthetic 0 --real-train-frac 0.6   # fixes the real split
    python calibrate_feet.py                                       # writes config/feet_calibration.yaml
    python build_dataset.py --n-synthetic 1000 --real-train-frac 0.6   # same seed -> same split

Measures, per class, the regional temperature offsets relative to the foot mean
(toes, forefoot, medial arch, lateral arch, heel) and the inter-foot asymmetry. Val/test
subjects are never read, so testing the generator on them stays non-circular;
validate.py checks that the calibration subjects are all in the train split.
"""
import numpy as np
import pandas as pd
import yaml

from common import ROOT, UNIFIED

OUT = ROOT / "config" / "feet_calibration.yaml"
REGIONS = ("toes", "forefoot", "arch_medial", "arch_lateral", "heel")


def region_masks(valid, side):
    """Soft-free boolean regions from normalised foot coordinates (0 toes .. 1 heel; medial 1 = big-toe side)."""
    ys, xs = np.nonzero(valid)
    yy, xx = np.mgrid[0:valid.shape[0], 0:valid.shape[1]]
    v = (yy - ys.min()) / max(ys.max() - ys.min(), 1)
    u = (xx - xs.min()) / max(xs.max() - xs.min(), 1)
    medial = u if side == "L" else 1 - u
    return {
        "toes": valid & (v < 0.2),
        "forefoot": valid & (v >= 0.2) & (v < 0.4),
        "arch_medial": valid & (v >= 0.4) & (v < 0.72) & (medial >= 0.5),
        "arch_lateral": valid & (v >= 0.4) & (v < 0.72) & (medial < 0.5),
        "heel": valid & (v >= 0.72),
    }


def medial_side_of(arr):
    """D1 orientation check: return which image side holds the big toe (the higher toe tip)."""
    valid = np.isfinite(arr)
    ys, xs = np.nonzero(valid)
    top = ys.min() + 0.1 * (ys.max() - ys.min())
    cols = xs[ys <= top]
    return "left" if cols.mean() < (xs.min() + xs.max()) / 2 else "right"


def foot_offsets(arr, side):
    valid = np.isfinite(arr)
    mean = float(np.nanmean(arr))
    big_toe = medial_side_of(arr)
    # region_masks assumes L-foot medial on the right of the image; flip if this image has it on the left
    eff_side = side if (big_toe == "right") == (side == "L") else ("R" if side == "L" else "L")
    regs = region_masks(valid, eff_side)
    return mean, {r: float(arr[m].mean() - mean) if m.any() else np.nan for r, m in regs.items()}, big_toe


def main():
    pts = pd.read_csv(UNIFIED / "patients.csv")
    calib = pts[(pts.source == "hybrid") & (pts.split == "train") & (pts.image_format == "d1_temperature_npy")]
    if calib.empty:
        raise SystemExit("No real D1 subjects in the train split. Run build_dataset.py with --real-train-frac > 0 first.")
    rows, toe_side = [], []
    for r in calib.itertuples():
        d = UNIFIED / "images" / r.subject_id
        means = {}
        for side in ("L", "R"):
            arr = np.load(d / f"feet_{side}.npy")
            m, offs, bt = foot_offsets(arr, side)
            means[side] = m
            toe_side.append((side, bt))
            rows.append({"subject_id": r.subject_id, "diabetic": r.Diabetic, "side": side, **offs})
        rows[-1]["asym"] = abs(means["L"] - means["R"])
    df = pd.DataFrame(rows)
    cal = {"source": "D1 Plantar Thermogram DB, train-split subjects only",
           "subject_ids": sorted(calib.subject_id.tolist()),
           "big_toe_image_side": pd.DataFrame(toe_side, columns=["side", "bt"]).groupby("side").bt
           .agg(lambda s: s.value_counts().to_dict()).to_dict()}
    for lab, name in ((0, "control"), (1, "diabetic")):
        g = df[df.diabetic == lab]
        cal[name] = {
            "n_subjects": int(g.subject_id.nunique()),
            "region_offset_mean": {k: round(float(g[k].mean()), 3) for k in REGIONS},
            "region_offset_sd": {k: round(float(g[k].std()), 3) for k in REGIONS},
            "asym_mean": round(float(g.asym.mean()), 3),
            "asym_sd": round(float(g.asym.std()), 3),
        }
    OUT.write_text(yaml.safe_dump(cal, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump({k: v for k, v in cal.items() if k != "subject_ids"}, sort_keys=False))
    print(f"wrote {OUT} ({len(cal['subject_ids'])} calibration subjects)")


if __name__ == "__main__":
    main()
