"""Build the unified dataset: synthetic + hybrid (real feet) + our own FLIR patients.

    python build_dataset.py --n-synthetic 1000 --ratio 0.5 --seed 42
    python build_dataset.py --n-synthetic 200 --sites feet,face --no-hybrid

Output (data/unified/):
    patients.csv            one row per subject, logger columns + subject_id/age/sex/bmi/source/split
    images/<subject>/<site>.npy        deg C float32 (synthetic: 240x320)
    images/<subject>/<site>_mask.png   0 background, 1 ROI (feet: 1=L, 2=R; face: 2=canthus ROI)
    images/<subject>/<site>.png        false-colour preview (do not train on these)
    synthetic_latents.csv   generator ground truth per synthetic subject (for validate.py only, not a feature)
    manifest.json           counts, config hash, seed, citations, rules

Splits are per subject. Synthetic subjects go to train only. Real-image subjects (hybrid)
go to val/test unless --real-train-frac > 0. Own clinic patients are a separate holdout.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import hybrid_build
import tabular_gen
import thermal_gen
from common import (EXTRA_COLUMNS, LOGGER_COLUMNS, OWN_CSV, OWN_IMAGES, SITES, UNIFIED,
                    config_hash, load_config, read_flir, save_preview)

RULES = [
    "Synthetic images encode cited literature assumptions (config/effect_sizes.yaml), not new clinical evidence.",
    "Hybrid rows: feet images are real; glucose/HbA1c/age/BMI are NHANES-sampled for the same class, not the subject's own.",
    "Never report metrics measured on synthetic or hybrid clinical values as diagnostic performance.",
    "Diabetic is defined from HbA1c/glucose: do not feed HbA1c_pct or Glucose_mgdL as inputs when predicting Diabetic.",
]


def build_synthetic(n, ratio, seed, sites, cfg, out_dir, previews):
    tab = tabular_gen.generate(n, diabetic_ratio=ratio, seed=seed, cfg=cfg, prefix="SYN")
    rng = np.random.default_rng(seed)
    latents = []
    for i, row in tab.iterrows():
        imgs, stats = thermal_gen.render(row, cfg, rng, sites)
        d = out_dir / "images" / row.subject_id
        d.mkdir(parents=True, exist_ok=True)
        for site, (temp, mask) in imgs.items():
            np.save(d / f"{site}.npy", temp)
            Image.fromarray(mask).save(d / f"{site}_mask.png")
            if previews:
                save_preview(temp, d / f"{site}.png")
        latents.append({"subject_id": row.subject_id, "Diabetic": row.Diabetic, "HbA1c_pct": row.HbA1c_pct,
                        **{k: x if isinstance(x, str) else float(x) for k, x in stats.items()}})
        if (i + 1) % 100 == 0:
            print(f"  synthetic {i + 1}/{n}")
    tab["source"] = "synthetic"
    tab["image_format"] = "synthetic_temperature_npy"
    tab["sites"] = ",".join(sites)
    return tab, pd.DataFrame(latents)


def build_own(out_dir):
    """Our clinic patients: real FLIR radiometric images decoded to deg C. Site per photo is not labelled yet."""
    if not OWN_CSV.exists():
        return pd.DataFrame()
    own = pd.read_csv(OWN_CSV)
    rows = []
    for _, r in own.iterrows():
        folders = list(OWN_IMAGES.glob(f"{r.Record_Number}_*"))
        sid = f"OWN{int(r.Record_Number):04d}"
        n_img = 0
        if folders:
            d = out_dir / "images" / sid
            d.mkdir(parents=True, exist_ok=True)
            for k, jpg in enumerate(sorted(folders[0].glob("*.jpg"))):
                try:
                    temp, _ = read_flir(jpg)
                except Exception as e:  # non-radiometric or corrupt file
                    print(f"  [own] skip {jpg.name}: {e}")
                    continue
                np.save(d / f"unlabelled_{k:02d}.npy", temp)  # read_flir already applied EXIF orientation
                save_preview(temp, d / f"unlabelled_{k:02d}.png")
                n_img += 1
        row = r.to_dict()
        # Names stay in the logger CSV only; the unified dataset uses pseudonymous IDs.
        row.update(subject_id=sid, Patient_Name=sid, source="real_own",
                   image_format=f"flir_temperature_npy_unlabelled_sites({n_img})", sites="unlabelled")
        rows.append(row)
    print(f"[own] {len(rows)} clinic patients")
    return pd.DataFrame(rows)


def assign_splits(df, seed, real_train_frac, allow_synthetic_eval):
    df["split"] = ""
    syn = df.source == "synthetic"
    if allow_synthetic_eval and syn.sum() >= 10:
        ids = df[syn].subject_id
        tr, rest = train_test_split(ids, test_size=0.3, stratify=df[syn].Diabetic, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, random_state=seed)
        df.loc[df.subject_id.isin(tr), "split"] = "train"
        df.loc[df.subject_id.isin(va), "split"] = "val"
        df.loc[df.subject_id.isin(te), "split"] = "test"
    else:
        df.loc[syn, "split"] = "train"
    hyb = df[df.source == "hybrid"]
    if len(hyb):
        ids, y = hyb.subject_id, hyb.Diabetic
        if real_train_frac > 0:
            tr, ids, _, y = train_test_split(ids, y, train_size=real_train_frac, stratify=y, random_state=seed)
            df.loc[df.subject_id.isin(tr), "split"] = "train"
        va, te = train_test_split(ids, test_size=0.5, stratify=y, random_state=seed)
        df.loc[df.subject_id.isin(va), "split"] = "val"
        df.loc[df.subject_id.isin(te), "split"] = "test"
    df.loc[df.source == "real_own", "split"] = "holdout_own"
    return df


def citations(cfg):
    found = set()

    def walk(x):
        if isinstance(x, dict):
            for k, val in x.items():
                if k == "source" and isinstance(val, str):
                    found.add(val)
                walk(val)
    walk(cfg)
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-synthetic", type=int, default=1000)
    ap.add_argument("--ratio", type=float, default=0.5, help="diabetic fraction of synthetic subjects")
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hybrid", action="store_true", help="skip real public foot subjects")
    ap.add_argument("--no-own", action="store_true", help="skip our clinic FLIR patients")
    ap.add_argument("--real-train-frac", type=float, default=0.0,
                    help="fraction of real-image subjects allowed into train (default 0: all for val/test)")
    ap.add_argument("--allow-synthetic-eval", action="store_true",
                    help="also put synthetic subjects in val/test (pipeline smoke tests only)")
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--out", default=str(UNIFIED))
    a = ap.parse_args()

    from pathlib import Path
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = load_config()
    sites = tuple(s.strip() for s in a.sites.split(",") if s.strip())
    unknown = set(sites) - set(SITES)
    if unknown:
        ap.error(f"unknown sites: {unknown}")

    print(f"[synthetic] {a.n_synthetic} subjects, sites={sites}")
    parts, latents = [], pd.DataFrame()
    if a.n_synthetic > 0:
        syn, latents = build_synthetic(a.n_synthetic, a.ratio, a.seed, sites, cfg, out, not a.no_previews)
        parts.append(syn)
    if not a.no_hybrid:
        parts.append(hybrid_build.build(out, cfg, a.seed))
    if not a.no_own:
        parts.append(build_own(out))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df = assign_splits(df, a.seed, a.real_train_frac, a.allow_synthetic_eval)
    cols = LOGGER_COLUMNS + EXTRA_COLUMNS + ["tabular_source", "image_format", "sites"]
    df = df.reindex(columns=cols)
    df.to_csv(out / "patients.csv", index=False)
    if len(latents):
        latents.to_csv(out / "synthetic_latents.csv", index=False)

    counts = (df.groupby(["source", "split", "Diabetic"]).size()
              .reset_index(name="n").to_dict(orient="records"))
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        generator_version=cfg["generator_version"],
        config_sha256_16=config_hash(),
        seed=a.seed, args=vars(a), sites=list(sites),
        image_size=[cfg["image"]["height"], cfg["image"]["width"]],
        counts=counts, rules=RULES, citations=citations(cfg),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(df.groupby(["source", "split"]).Diabetic.agg(["count", "sum"]).rename(
        columns={"count": "subjects", "sum": "diabetic"}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
