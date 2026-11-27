"""Read the unified dataset for training.

    from loader import load_split, UnifiedThermalDataset
    X, tab, y = load_split("train", sites=("feet", "face"))          # numpy, no torch needed
    ds = UnifiedThermalDataset("train", sites=("feet",))              # torch Dataset (if torch installed)

Tabular features exclude HbA1c/glucose, because the Diabetic label is defined from them.
Glucose_mgdL is returned as a regression target, not an input.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import UNIFIED

TABULAR_INPUTS = ["age", "bmi", "sex_m", "Emissivity", "Relative_Humidity_pct",
                  "Atmospheric_Temp_C", "Object_Distance_m"]


def _table(dataset):
    df = pd.read_csv(Path(dataset) / "patients.csv")
    df["sex_m"] = (df.sex == "M").astype(float)
    return df


def subjects(split, sites, dataset=UNIFIED):
    """Rows in `split` that have a temperature .npy for every requested site."""
    df = _table(dataset)
    df = df[df.split == split]
    have = df.subject_id.map(lambda s: all((Path(dataset) / "images" / s / f"{x}.npy").exists() for x in sites))
    return df[have].reset_index(drop=True)


def load_subject(sid, sites, dataset=UNIFIED, mask_background=True, fill=np.nan):
    """Stack of temperature maps, shape [len(sites), H, W], deg C.

    mask_background blanks everything outside the site mask for every source, so a model
    cannot tell synthetic (room scene) from real D1 (no background) by the background.
    `fill` defaults to NaN; the torch Dataset replaces it with 0 after normalisation.
    """
    out = []
    for s in sites:
        d = Path(dataset) / "images" / sid
        t = np.load(d / f"{s}.npy").astype(np.float32)
        mask_path = d / f"{s}_mask.png"
        if mask_background and mask_path.exists():
            t = np.where(np.asarray(Image.open(mask_path)) > 0, t, fill)
        out.append(t)
    return np.stack(out)


def load_split(split, sites=("feet", "hands", "face", "tongue"), dataset=UNIFIED):
    df = subjects(split, sites, dataset)
    X = np.stack([load_subject(s, sites, dataset) for s in df.subject_id]) if len(df) else np.empty((0,))
    tab = df[TABULAR_INPUTS].fillna(0).to_numpy(np.float32)
    y = df[["Diabetic", "Glucose_mgdL"]].to_numpy(np.float32)
    return X, tab, y


try:
    import torch
    from torch.utils.data import Dataset

    class UnifiedThermalDataset(Dataset):
        """Returns (images [S,H,W] normalised deg C, tabular [7], diabetic, glucose)."""

        def __init__(self, split, sites=("feet", "hands", "face", "tongue"), dataset=UNIFIED,
                     transform=None, t_mean=30.0, t_std=4.0):
            self.df = subjects(split, sites, dataset)
            self.sites, self.dataset, self.transform = sites, dataset, transform
            self.t_mean, self.t_std = t_mean, t_std

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            r = self.df.iloc[i]
            x = (load_subject(r.subject_id, self.sites, self.dataset) - self.t_mean) / self.t_std
            x = torch.from_numpy(np.nan_to_num(x, nan=0.0))
            if self.transform:
                x = self.transform(x)
            tab = torch.tensor(r[TABULAR_INPUTS].fillna(0).to_numpy(np.float32))
            glucose = float(r.Glucose_mgdL) if pd.notna(r.Glucose_mgdL) else float("nan")
            return x, tab, torch.tensor(float(r.Diabetic)), torch.tensor(glucose)
except ImportError:
    UnifiedThermalDataset = None


if __name__ == "__main__":
    X, tab, y = load_split("train")
    print("train", X.shape, tab.shape, y.shape, "diabetic", int(y[:, 0].sum()))
    for split in ("val", "test"):
        X, tab, y = load_split(split, sites=("feet",))
        print(split, "feet", X.shape, "diabetic", int(y[:, 0].sum()), "finite px", f"{np.isfinite(X).mean():.2f}")
    print("holdout_own", len(_table(UNIFIED).query("split == 'holdout_own'")), "subjects (site per photo unlabelled)")
