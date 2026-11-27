"""Multi-site thermal T2D model that works with ANY subset of sites (feet, hands, face, tongue).

- One shared MobileNetV3-Small encoder for all sites + a learned site embedding.
- Attention pooling over the sites that are present (missing sites are masked out, never zero-filled).
- Optional tabular branch (age, BMI, sex, environment); it can be missing too.
- Heads: diabetic logit, glucose (normalised), and an auxiliary per-site logit so each
  site's embedding is predictive on its own (helps when only one photo is given).
- Training uses modality dropout so every subset is seen.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset

CAPSTONE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CAPSTONE / "dataset_builder"))

SITES = ("feet", "hands", "face", "tongue")
T_MEAN, T_STD = 30.0, 4.0
GLU_MEAN, GLU_STD = 120.0, 40.0
TAB_COLS = ["age", "bmi", "sex_m", "Atmospheric_Temp_C", "Relative_Humidity_pct", "Object_Distance_m"]
TAB_NORM = {"age": (50, 15), "bmi": (28, 6), "sex_m": (0.5, 0.5), "Atmospheric_Temp_C": (25, 2),
            "Relative_Humidity_pct": (50, 15), "Object_Distance_m": (1.0, 0.3)}


def norm_tab(row):
    """Normalised tabular vector, or None if age/bmi are missing."""
    vals = []
    for c in TAB_COLS:
        x = row.get(c)
        if c == "sex_m":
            x = 1.0 if row.get("sex") == "M" else 0.0 if row.get("sex") == "F" else 0.5
        if x is None or (isinstance(x, float) and np.isnan(x)):
            if c in ("age", "bmi"):
                return None
            x = TAB_NORM[c][0]
        m, s = TAB_NORM[c]
        vals.append((float(x) - m) / s)
    return np.asarray(vals, np.float32)


def prep_temp(temp, mask=None, size=(240, 320)):
    """deg C map (+ optional ROI mask) -> normalised [1,H,W] tensor, background 0."""
    t = np.asarray(temp, np.float32)
    if mask is not None:
        t = np.where(mask > 0, t, np.nan)
    x = torch.from_numpy(np.nan_to_num((t - T_MEAN) / T_STD, nan=0.0))[None, None]
    if tuple(x.shape[-2:]) != size:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x[0]


class MultiSiteDataset(Dataset):
    """Rows of dataset_builder/data/unified/patients.csv; any site may be absent."""

    def __init__(self, df, dataset_dir, train=False):
        self.df, self.dir, self.train = df.reset_index(drop=True), Path(dataset_dir), train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        from PIL import Image
        r = self.df.iloc[i]
        imgs = torch.zeros(len(SITES), 1, 240, 320)
        present = torch.zeros(len(SITES), dtype=torch.bool)
        root = Path(r.image_root) if "image_root" in r.index and pd.notna(r.image_root) else self.dir
        d = root / "images" / r.subject_id
        for k, s in enumerate(SITES):
            if (d / f"{s}.npy").exists() and (d / f"{s}_mask.png").exists():
                x = prep_temp(np.load(d / f"{s}.npy"), np.asarray(Image.open(d / f"{s}_mask.png")))
                if self.train:
                    if torch.rand(1) < 0.5:
                        x = x.flip(-1)
                    x = torch.where(x != 0, x + float(torch.randn(1)) * 0.2, x)
                imgs[k], present[k] = x, True
        tab = norm_tab(r.to_dict())
        tab_present = tab is not None
        tab = torch.from_numpy(tab) if tab_present else torch.zeros(len(TAB_COLS))
        g = r.Glucose_mgdL
        glu = (float(g) - GLU_MEAN) / GLU_STD if pd.notna(g) else float("nan")
        return imgs, present, tab, torch.tensor(tab_present), torch.tensor(float(r.Diabetic)), torch.tensor(glu)


BACKBONES = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


def make_encoder(name, pretrained):
    """ImageNet-pretrained conv trunk (no pooling/classifier) and its output channel count."""
    w = "IMAGENET1K_V1" if pretrained else None
    if name == "mobilenet_v3_small":
        return models.mobilenet_v3_small(weights=w).features, 576
    if name == "efficientnet_b0":
        return models.efficientnet_b0(weights=w).features, 1280
    if name == "resnet18":
        r = models.resnet18(weights=w)
        return nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4), 512
    raise ValueError(f"unknown backbone {name}")


class MultiSiteNet(nn.Module):
    def __init__(self, d=128, pretrained=True, backbone="mobilenet_v3_small"):
        super().__init__()
        self.encoder, c = make_encoder(backbone, pretrained)
        self.proj = nn.Sequential(nn.Linear(c, d), nn.ReLU())
        self.site_emb = nn.Parameter(torch.zeros(len(SITES), d))
        self.attn = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.tab = nn.Sequential(nn.Linear(len(TAB_COLS), 64), nn.ReLU(), nn.Linear(64, d), nn.ReLU())
        z = 2 * d + len(SITES) + 1
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 1))
        self.reg = nn.Sequential(nn.Dropout(0.3), nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 1))
        self.aux = nn.Linear(d, 1)

    def forward(self, imgs, present, tab, tab_present):
        B, S = present.shape
        d = self.site_emb.shape[1]
        feats = imgs.new_zeros(B, S, d)
        aux = imgs.new_full((B, S), float("nan"))
        idx = present.nonzero(as_tuple=False)
        if len(idx):
            x = imgs[idx[:, 0], idx[:, 1]].expand(-1, 3, -1, -1)  # only encode sites that exist
            h = self.proj(F.adaptive_avg_pool2d(self.encoder(x), 1).flatten(1)) + self.site_emb[idx[:, 1]]
            feats = feats.index_put((idx[:, 0], idx[:, 1]), h)
            aux = aux.index_put((idx[:, 0], idx[:, 1]), self.aux(h).squeeze(-1))
        scores = self.attn(feats).squeeze(-1).masked_fill(~present, float("-inf"))
        weights = torch.nan_to_num(torch.softmax(scores, dim=1), nan=0.0)  # all-missing rows -> zeros
        img_vec = (weights.unsqueeze(-1) * feats).sum(1)
        t = self.tab(tab) * tab_present.float().unsqueeze(-1)
        z = torch.cat([img_vec, t, present.float(), tab_present.float().unsqueeze(-1)], dim=1)
        return self.cls(z).squeeze(-1), self.reg(z).squeeze(-1), aux, weights


def modality_dropout(present, tab_present, p_site=0.35, p_tab=0.3, p_no_img=0.05):
    """Randomly hide sites/tabular so the model learns every subset; never leaves a sample with nothing."""
    keep = present & (torch.rand_like(present, dtype=torch.float) > p_site)
    empty = keep.sum(1) == 0
    for b in torch.nonzero(empty & (present.sum(1) > 0)).flatten():
        opts = torch.nonzero(present[b]).flatten()
        keep[b, opts[torch.randint(len(opts), (1,))]] = True
    tab_keep = tab_present & (torch.rand(tab_present.shape) > p_tab)
    # occasionally train tabular-only
    no_img = (torch.rand(tab_present.shape) < p_no_img) & tab_present
    keep[no_img] = False
    tab_keep = tab_keep | no_img
    # a row must keep at least one input
    nothing = (keep.sum(1) == 0) & ~tab_keep
    tab_keep = tab_keep | (nothing & tab_present)
    return keep, tab_keep


def save(model, path, meta):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    backbone = ck["meta"].get("backbone") or ck["meta"].get("args", {}).get("backbone", "mobilenet_v3_small")
    m = MultiSiteNet(pretrained=False, backbone=backbone)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["meta"]
