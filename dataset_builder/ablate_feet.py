"""Feet-only synthetic sets with one generator ingredient switched off (experiment 1, PROJECT_LOG entry 10).

    python ablate_feet.py --n 1000

Same tabular rows (seed 42, same as the main build) for every variant, so only the switched-off
ingredient differs. Writes data/ablation/<variant>/images/<sid>/feet.npy + feet_mask.png and
data/ablation/<variant>/patients.csv (column image_root tells the loader where the images are).
Variants: full | no_pattern | no_asym | no_mean | no_severity | none (all three off = no class signal in feet).
"""
import argparse

import numpy as np
from PIL import Image

import tabular_gen
import thermal_gen
from common import ROOT, load_config

VARIANTS = {"full": set(), "no_pattern": {"no_pattern"}, "no_asym": {"no_asym"}, "no_mean": {"no_mean"}, "no_severity": {"no_severity"},
            "none": {"no_pattern", "no_asym", "no_mean"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--suffix", default="", help="output folder suffix, e.g. _n2000")
    a = ap.parse_args()
    cfg = load_config()
    tab = tabular_gen.generate(a.n, diabetic_ratio=0.5, seed=a.seed, cfg=cfg, prefix="SYN")
    for name in a.variants.split(","):
        thermal_gen.ABLATE = VARIANTS[name]
        out = ROOT / "data" / "ablation" / (name + a.suffix)
        rng = np.random.default_rng(a.seed)
        for i, row in tab.iterrows():
            imgs, _ = thermal_gen.render(row, cfg, rng, ("feet",))
            d = out / "images" / row.subject_id
            d.mkdir(parents=True, exist_ok=True)
            temp, mask = imgs["feet"]
            np.save(d / "feet.npy", temp)
            Image.fromarray(mask).save(d / "feet_mask.png")
        t = tab.copy()
        t["source"], t["split"], t["sites"], t["image_root"] = "synthetic", "train", "feet", str(out)
        t.to_csv(out / "patients.csv", index=False)
        print(f"[ablation] {name}: {len(t)} subjects -> {out}", flush=True)
    thermal_gen.ABLATE = set()


if __name__ == "__main__":
    main()
