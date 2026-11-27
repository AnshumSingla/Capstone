"""Hybrid subjects: REAL public foot thermograms paired with synthetic clinical rows.

Feet images are real (D1 temperature maps if downloaded, else DS-001 un-augmented
palette PNGs). With D1 metadata, age/sex/BMI are the subject's real values and
glucose/HbA1c come from the NHANES person of the same class and sex closest in age/BMI.
Labs and environment are therefore plausible but NOT the subject's own values.
"""
import shutil

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import zoom

import tabular_gen
from common import PUBLIC, save_preview

D1_INDEX = PUBLIC / "d1_plantar" / "index.csv"
DS001_INDEX = PUBLIC / "ds001" / "originals.csv"


def foot_index():
    if D1_INDEX.exists():
        return pd.read_csv(D1_INDEX), "d1_temperature_npy"
    if DS001_INDEX.exists():
        return pd.read_csv(DS001_INDEX), "ds001_palette_png"
    return None, None


def composite_feet(left, right, h, w):
    """Place real L/R foot maps side by side like the synthetic feet image (1=L, 2=R in mask)."""
    temp = np.full((h, w), np.nan, np.float32)
    label = np.zeros((h, w), np.uint8)
    for arr, cx, lab in ((left, w * 0.3, 1), (right, w * 0.7, 2)):
        ys, xs = np.nonzero(np.isfinite(arr))
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        fh = int(h * 0.85)
        f = min(fh / arr.shape[0], (w * 0.38) / arr.shape[1])
        m = zoom(np.isfinite(arr).astype(np.float32), f, order=0) > 0.5
        t = zoom(np.nan_to_num(arr, nan=float(np.nanmean(arr))), f, order=1)
        top, left_px = (h - m.shape[0]) // 2, int(cx - m.shape[1] / 2)
        region = (slice(top, top + m.shape[0]), slice(left_px, left_px + m.shape[1]))
        temp[region] = np.where(m, t, temp[region])
        label[region] = np.where(m, lab, label[region])
    return temp, label


def _match(subject, pool, used, rng, k=10):
    """Pick one of the k pool rows (same class and sex) closest in age/BMI; each row used once."""
    cand = pool[(pool.Diabetic == subject.diabetic) & (pool.sex == subject.sex) & ~pool.index.isin(used)]
    if cand.empty:
        cand = pool[(pool.Diabetic == subject.diabetic) & ~pool.index.isin(used)]
    dist = ((cand.age - subject.age) / 12.0) ** 2
    if pd.notna(subject.get("bmi")):
        dist = dist + ((cand.bmi - subject.bmi) / 5.0) ** 2
    choice = rng.choice(dist.nsmallest(k).index)
    used.add(choice)
    return pool.loc[choice].to_dict()


def build(out_dir, cfg, seed):
    """Write images/<subject>/feet_{L,R}.* and return one row per real foot subject."""
    idx, fmt = foot_index()
    if idx is None:
        print("[hybrid] no D1 or DS-001 index; run fetch_public.py first. Skipping.")
        return pd.DataFrame()
    subjects = idx.groupby("subject_id").agg(diabetic=("diabetic", "first"), sex=("sex", "first")).reset_index()
    meta_path = D1_INDEX.parent / "metadata.csv"
    has_meta = meta_path.exists()
    if has_meta:  # real age/BMI from the D1 spreadsheet
        meta = pd.read_csv(meta_path)[["subject_id", "age", "bmi"]]
        subjects = subjects.merge(meta, on="subject_id", how="left")
    else:
        subjects["age"], subjects["bmi"] = np.nan, np.nan
    # Large NHANES-bootstrapped pool to match each real subject against
    pool = tabular_gen.generate(max(2000, 8 * len(subjects)), diabetic_ratio=0.5, seed=seed + 1,
                                cfg=cfg, prefix="HYB", start_index=1)
    rng = np.random.default_rng(seed + 2)
    used = set()
    rows = []
    for _, s in subjects.iterrows():
        if pd.isna(s.age):
            r = pool[(pool.Diabetic == s.diabetic) & ~pool.index.isin(used)].sample(1, random_state=int(rng.integers(1 << 31))).iloc[0].to_dict()
        else:
            r = _match(s, pool, used, rng)
            r["age"] = int(s.age)
            if pd.notna(s.bmi):
                r["bmi"] = round(float(s.bmi), 1)
        r.update(subject_id=s.subject_id, Patient_Name=s.subject_id, sex=s.sex,
                 source="hybrid", image_format=fmt, sites="feet",
                 tabular_source="real_demographics+nhanes_matched_labs" if has_meta else r["tabular_source"])
        d = out_dir / "images" / s.subject_id
        d.mkdir(parents=True, exist_ok=True)
        for _, f in idx[idx.subject_id == s.subject_id].iterrows():
            if fmt == "d1_temperature_npy":
                arr = np.load(f.path)
                np.save(d / f"feet_{f.side}.npy", arr)
                save_preview(np.nan_to_num(arr, nan=np.nanmin(arr) - 1), d / f"feet_{f.side}.png")
            else:
                shutil.copyfile(f.path, d / f"feet_{f.side}.png")
        if fmt == "d1_temperature_npy" and (d / "feet_L.npy").exists() and (d / "feet_R.npy").exists():
            temp, label = composite_feet(np.load(d / "feet_L.npy"), np.load(d / "feet_R.npy"),
                                         cfg["image"]["height"], cfg["image"]["width"])
            np.save(d / "feet.npy", temp)  # NaN background; loader fills it
            Image.fromarray(label).save(d / "feet_mask.png")
            save_preview(np.nan_to_num(temp, nan=np.nanmin(temp) - 1), d / "feet.png")
        rows.append(r)
    df = pd.DataFrame(rows)
    print(f"[hybrid] {len(df)} real foot subjects ({int(df.Diabetic.sum())} diabetic) from {fmt}"
          + (", real age/sex/BMI + NHANES-matched labs" if has_meta else ""))
    return df
