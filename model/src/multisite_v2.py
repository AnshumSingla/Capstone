"""Multi-site model v2: single-foot photos + robustness augmentation for every site (PROJECT_LOG entry 13).

Changes from multisite.py (v1):
- Feet are photographed one at a time: two slots, foot1 and foot2, each ONE foot (either side, any order).
  Both share the encoder and the 'feet' site embedding. When both are present, |h_foot1 - h_foot2| (a learned
  left/right difference) is added to the fused vector. One foot alone works.
- Training augmentation for ALL sites: mirror, rotation +-12 deg (p 0.7), scale 0.85-1.15 (p 0.7),
  sensor noise sigma U(0, 0.15) C, offset U(-0.5, 0.5) C.
- Augmentation runs on the GPU inside forward() while training (mask-renormalised resampling, so no cool-rim
  artefact). Every image, train and test, then has its ROI eroded by 2 px inside the model (finalize()).
  Dataset images carry a NaN background; missing slots are never encoded.
Same exported names as multisite.py so cv_multisite.py / train_final.py / predict.py can switch with --v2.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import affine_transform, binary_erosion, rotate
from torch.utils.data import Dataset

from src.multisite import (CAPSTONE, GLU_MEAN, GLU_STD, T_MEAN, T_STD, TAB_COLS, make_encoder,  # noqa: F401
                           modality_dropout, norm_tab)

VERSION = 2
SITES = ("foot1", "foot2", "hands", "face", "tongue")   # input slots
SLOT_SITE = (0, 0, 1, 2, 3)                              # slot -> body-site embedding (feet, hands, face, tongue)
H, W = 240, 320
SYN_FEET = True  # False: synthetic subjects contribute hands/face/tongue only; feet are learned from real D1 only


def foot_canvas(t):
    """One masked foot (NaN background) -> H x W canvas, foot upright, height 95 %, centred."""
    ys, xs = np.nonzero(np.isfinite(t))
    t = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    fh = int(H * 0.95)
    fw = min(W - 4, max(8, int(round(fh * t.shape[1] / t.shape[0]))))
    x = torch.from_numpy(np.nan_to_num(t, nan=-1000.0).astype(np.float32))[None, None]
    m = torch.from_numpy(np.isfinite(t).astype(np.float32))[None, None]
    x = F.interpolate(x, size=(fh, fw), mode="bilinear", align_corners=False)[0, 0].numpy()
    m = F.interpolate(m, size=(fh, fw), mode="nearest")[0, 0].numpy() > 0.5
    out = np.full((H, W), np.nan, np.float32)
    top, left = (H - fh) // 2, (W - fw) // 2
    out[top:top + fh, left:left + fw] = np.where(m & (x > 10), x, np.nan)
    return out


def site_map(temp, mask):
    """Masked deg C map at H x W (NaN background)."""
    t = np.where(np.asarray(mask) > 0, np.asarray(temp, np.float32), np.nan)
    if t.shape != (H, W):
        x = torch.from_numpy(np.nan_to_num(t, nan=-1000.0))[None, None]
        t = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
        t = np.where(t > 10, t, np.nan)
    return t


def _scale(t, s):
    c = np.array(t.shape) / 2
    m = np.eye(2) / s
    return affine_transform(t, m, offset=c - m @ c, order=1, cval=np.nan)


def augment(t, rng):
    if rng.random() < 0.5:
        t = t[:, ::-1]
    if rng.random() < 0.7:
        t = rotate(t, rng.uniform(-12, 12), reshape=False, order=1, cval=np.nan)
    if rng.random() < 0.7:
        t = _scale(t, rng.uniform(0.85, 1.15))
    m = np.isfinite(t)
    t = t + rng.normal(0, rng.uniform(0, 0.15), t.shape) + rng.uniform(-0.5, 0.5)
    return np.where(m, t, np.nan)


def prep(t):
    """NaN-background deg C map -> normalised [1,H,W] tensor with NaN background (the model erodes and zeroes it)."""
    return torch.from_numpy(((np.asarray(t, np.float32) - T_MEAN) / T_STD))[None]


def gpu_augment(x):
    """x: [N,1,H,W] normalised, NaN background. Mirror, rotation +-12 deg (p .7), scale .85-1.15 (p .7) with
    mask-renormalised bilinear resampling (no cool-rim artefact), then noise U(0,.15) C and offset +-0.5 C."""
    n = x.shape[0]
    dev = x.device
    m = torch.isfinite(x).float()
    x0 = torch.nan_to_num(x, nan=0.0)
    ang = torch.where(torch.rand(n, device=dev) < 0.7, (torch.rand(n, device=dev) * 24 - 12) * torch.pi / 180, torch.zeros(n, device=dev))
    sc = torch.where(torch.rand(n, device=dev) < 0.7, torch.rand(n, device=dev) * 0.3 + 0.85, torch.ones(n, device=dev))
    fl = torch.where(torch.rand(n, device=dev) < 0.5, -torch.ones(n, device=dev), torch.ones(n, device=dev))
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * fl, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin * fl, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    xs = F.grid_sample(x0 * m, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ms = F.grid_sample(m, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    keep = ms > 0.5
    xs = xs / ms.clamp_min(1e-6)
    sigma = torch.rand(n, 1, 1, 1, device=dev) * 0.15 / T_STD
    off = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) / T_STD
    xs = xs + torch.randn_like(xs) * sigma + off
    return torch.where(keep, xs, torch.full_like(xs, float("nan")))


def finalize(x, erode=2):
    """Erode the ROI by `erode` px (same for train and test), background -> 0."""
    m = torch.isfinite(x)
    if erode:
        m = -F.max_pool2d(-(m.float()), 2 * erode + 1, stride=1, padding=erode) > 0.5
    return torch.where(m, torch.nan_to_num(x, nan=0.0), torch.zeros_like(x))


def subject_feet(d, source):
    """List of single-foot NaN maps for one subject (real D1: feet_L/R.npy; synthetic: cut from the composite)."""
    if (d / "feet_L.npy").exists():
        return [np.load(d / f"feet_{s}.npy").astype(np.float32) for s in ("L", "R")]
    if (d / "feet.npy").exists():
        t = np.load(d / "feet.npy").astype(np.float32)
        m = np.asarray(Image.open(d / "feet_mask.png"))
        return [np.where(m == lab, t, np.nan) for lab in (1, 2) if (m == lab).any()]
    return []


class MultiSiteDataset(Dataset):
    def __init__(self, df, dataset_dir, train=False, seed=0):
        self.df, self.dir, self.train = df.reset_index(drop=True), Path(dataset_dir), train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rng = self.rng if self.train else np.random.default_rng(i)
        root = Path(r.image_root) if "image_root" in r.index and pd.notna(r.image_root) else self.dir
        d = root / "images" / r.subject_id
        imgs = torch.full((len(SITES), 1, H, W), float("nan"))
        present = torch.zeros(len(SITES), dtype=torch.bool)
        feet = [foot_canvas(f) for f in subject_feet(d, r.source)] if (SYN_FEET or r.source != "synthetic") else []
        if self.train and len(feet) == 2 and rng.random() < 0.5:
            feet = feet[::-1]
        maps = {f"foot{k + 1}": f for k, f in enumerate(feet[:2])}
        for s in ("hands", "face", "tongue"):
            if (d / f"{s}.npy").exists() and (d / f"{s}_mask.png").exists():
                maps[s] = site_map(np.load(d / f"{s}.npy"), np.asarray(Image.open(d / f"{s}_mask.png")))
        for k, s in enumerate(SITES):
            if s in maps:
                imgs[k], present[k] = prep(maps[s]), True
        tab = norm_tab(r.to_dict())
        tab_present = tab is not None
        tab = torch.from_numpy(tab) if tab_present else torch.zeros(len(TAB_COLS))
        g = r.Glucose_mgdL
        glu = (float(g) - GLU_MEAN) / GLU_STD if pd.notna(g) else float("nan")
        return imgs, present, tab, torch.tensor(tab_present), torch.tensor(float(r.Diabetic)), torch.tensor(glu)


class MultiSiteNet(nn.Module):
    def __init__(self, d=128, pretrained=True, backbone="mobilenet_v3_small", augment=True):
        super().__init__()
        self.augment = augment  # GPU augmentation inside forward() while training
        self.encoder, c = make_encoder(backbone, pretrained)
        self.proj = nn.Sequential(nn.Linear(c, d), nn.ReLU())
        self.site_emb = nn.Parameter(torch.zeros(4, d))
        self.register_buffer("slot_site", torch.tensor(SLOT_SITE))
        self.attn = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.tab = nn.Sequential(nn.Linear(len(TAB_COLS), 64), nn.ReLU(), nn.Linear(64, d), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        z = 3 * d + len(SITES) + 1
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
            x = imgs[idx[:, 0], idx[:, 1]]
            if self.training and self.augment:
                x = gpu_augment(x)
            x = finalize(x).expand(-1, 3, -1, -1)
            h = self.proj(F.adaptive_avg_pool2d(self.encoder(x), 1).flatten(1)) + self.site_emb[self.slot_site[idx[:, 1]]]
            feats = feats.index_put((idx[:, 0], idx[:, 1]), h)
            aux = aux.index_put((idx[:, 0], idx[:, 1]), self.aux(h).squeeze(-1))
        scores = self.attn(feats).squeeze(-1).masked_fill(~present, float("-inf"))
        weights = torch.nan_to_num(torch.softmax(scores, dim=1), nan=0.0)
        img_vec = (weights.unsqueeze(-1) * feats).sum(1)
        both = (present[:, 0] & present[:, 1]).float().unsqueeze(-1)
        pair = self.pair((feats[:, 0] - feats[:, 1]).abs()) * both
        t = self.tab(tab) * tab_present.float().unsqueeze(-1)
        z = torch.cat([img_vec, t, pair, present.float(), tab_present.float().unsqueeze(-1)], dim=1)
        return self.cls(z).squeeze(-1), self.reg(z).squeeze(-1), aux, weights


def save(model, path, meta):
    torch.save({"state_dict": model.state_dict(), "meta": {**meta, "version": VERSION}}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = MultiSiteNet(pretrained=False, backbone=ck["meta"].get("backbone", "mobilenet_v3_small"))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["meta"]
