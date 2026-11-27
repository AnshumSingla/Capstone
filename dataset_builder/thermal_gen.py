"""Parametric synthetic thermograms (deg C float32) for feet, hands, face and tongue.

Each site = shape mask + per-patient baseline + cited diabetes effects + smooth texture
+ blur + sensor noise. Every number comes from config/effect_sizes.yaml; for feet, v0.2
takes the regional pattern and asymmetry from config/feet_calibration.yaml (D1 train
subjects only) when present. Patterns are
mean-zeroed inside the mask, so the ROI mean / asymmetry / canthus value in the image
equal the latent values returned in `stats` (which validate.py re-measures).
"""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, gaussian_filter

from common import PUBLIC, v

_FOOT_TEMPLATES = None


def _grf(shape, sigma, rng):
    f = gaussian_filter(rng.standard_normal(shape), sigma)
    return f / (f.std() + 1e-9)


def _grid(h, w):
    return np.mgrid[0:h, 0:w].astype(np.float32)


def _ellipse(yy, xx, cy, cx, ry, rx, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = xx - cx, yy - cy
    return ((c * dx + s * dy) / rx) ** 2 + ((-s * dx + c * dy) / ry) ** 2 <= 1


def _capsule(yy, xx, p0, p1, r):
    (y0, x0), (y1, x1) = p0, p1
    d = np.array([y1 - y0, x1 - x0], np.float32)
    t = np.clip(((yy - y0) * d[0] + (xx - x0) * d[1]) / (d @ d), 0, 1)
    return (yy - (y0 + t * d[0])) ** 2 + (xx - (x0 + t * d[1])) ** 2 <= r * r


def _gauss(yy, xx, cy, cx, s):
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))


def _zero_mean(field, mask):
    return field - field[mask].mean()


def _gamma_mean_sd(rng, mean, sd):
    k = (mean / sd) ** 2
    return float(rng.gamma(k, sd * sd / mean))


def _foot_pairs():
    """Real (L, R) plantar outline pairs from the same person.

    Preference: D1 subjects listed in config/feet_calibration.yaml (train split only, so
    val/test shapes never appear in synthetic images); else DS-001 originals; else none.
    """
    global _FOOT_TEMPLATES
    if _FOOT_TEMPLATES is None:
        import pandas as pd
        _FOOT_TEMPLATES = []
        cal = load_feet_calibration()
        d1 = PUBLIC / "d1_plantar" / "index.csv"
        ds = PUBLIC / "ds001" / "originals.csv"
        if cal and d1.exists():
            idx = pd.read_csv(d1)
            idx = idx[idx.subject_id.isin(cal["subject_ids"])]
            load = lambda p: np.isfinite(np.load(p))
        elif ds.exists():
            idx = pd.read_csv(ds)
            load = lambda p: binary_fill_holes(np.asarray(Image.open(p).convert("RGB"), np.int32).sum(2) > 40)
        else:
            return _FOOT_TEMPLATES
        for _, g in idx.groupby("subject_id"):
            sides = dict(zip(g.side, g.path))
            if "L" in sides and "R" in sides:
                masks = {k: _crop(load(sides[k])) for k in ("L", "R")}
                if all(m.mean() > 0.2 for m in masks.values()):
                    _FOOT_TEMPLATES.append((masks["L"], masks["R"]))
    return _FOOT_TEMPLATES


_CALIBRATION = False

# Ablation switches for experiments only (ablate_feet.py); empty = normal generator.
#   no_pattern: diabetics get the control regional pattern   no_asym: diabetics get control asymmetry
#   no_mean:    no diabetic mean-temperature shift            (all three together = no feet signal)
#   no_severity: diabetic pattern not graded by HbA1c severity (constant average weight)
ABLATE = set()


def load_feet_calibration():
    """config/feet_calibration.yaml written by calibrate_feet.py, or None."""
    global _CALIBRATION
    if _CALIBRATION is False:
        import yaml
        from common import ROOT
        p = ROOT / "config" / "feet_calibration.yaml"
        _CALIBRATION = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else None
    return _CALIBRATION


def _crop(m):
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _place(t, h, w, cx, fh):
    fw = max(8, int(fh * t.shape[1] / t.shape[0]))
    m = np.asarray(Image.fromarray(t.astype(np.uint8) * 255).resize((fw, fh), Image.NEAREST)) > 127
    out = np.zeros((h, w), bool)
    top, left = (h - fh) // 2, int(cx - fw / 2)
    lo, hi = max(left, 0), min(left + fw, w)
    out[top:top + fh, lo:hi] = m[:, lo - left:hi - left]
    return out


def _foot_masks(rng, h, w):
    """Left and right foot masks (sole view, toes up), from the same real person when available."""
    fh = int(h * rng.uniform(0.78, 0.88))
    pairs = _foot_pairs()
    if pairs:
        left, right = pairs[rng.integers(len(pairs))]
        return _place(left, h, w, w * 0.3, fh), _place(right, h, w, w * 0.7, fh)
    yy, xx = _grid(h, w)
    out = []
    for cx in (w * 0.3, w * 0.7):
        top, fw = (h - fh) / 2, fh * 0.36
        m = _ellipse(yy, xx, top + fh * 0.32, cx, fh * 0.32, fw * 0.5)       # forefoot
        m |= _ellipse(yy, xx, top + fh * 0.8, cx, fh * 0.2, fw * 0.38)       # heel
        m |= _capsule(yy, xx, (top + fh * 0.32, cx), (top + fh * 0.8, cx), fw * 0.3)  # midfoot
        out.append(m)
    return out


def _calibrated_pattern(m, side, p, cal, rng):
    """v0.2: regional offsets (toes/forefoot/arches/heel) sampled from the D1 calibration subset."""
    from calibrate_feet import REGIONS, medial_side_of, region_masks
    big_toe = medial_side_of(np.where(m, 1.0, np.nan))
    eff_side = side if (big_toe == "right") == (side == "L") else ("R" if side == "L" else "L")
    regs = region_masks(m, eff_side)
    # Diabetics move from the control pattern toward the diabetic one as severity rises (assumed mixing).
    wgt = float(np.clip(0.5 + p["severity"], 0, 1)) if p["diabetic"] and "no_pattern" not in ABLATE else 0.0
    if p["diabetic"] and "no_severity" in ABLATE and "no_pattern" not in ABLATE:
        wgt = 0.829  # same average effect for every diabetic, not graded by HbA1c (mean of the graded weight)
    f = np.zeros(m.shape, np.float32)
    for r in REGIONS:
        mu = (1 - wgt) * cal["control"]["region_offset_mean"][r] + wgt * cal["diabetic"]["region_offset_mean"][r]
        sd = (1 - wgt) * cal["control"]["region_offset_sd"][r] + wgt * cal["diabetic"]["region_offset_sd"][r]
        f += rng.normal(mu, 0.8 * sd) * gaussian_filter(regs[r].astype(np.float32), 5)
    return f


def gen_feet(p, cfg, rng, h, w):
    s = cfg["sites"]["feet"]
    cal = load_feet_calibration()
    yy, xx = _grid(h, w)
    sev = p["severity"]
    dm = 0.0 if "no_mean" in ABLATE else v(s["diabetic_mean_delta"])
    base = (rng.normal(v(s["mean"]), s["mean"]["sd"]) + p["diabetic"] * dm
            + p["ambient_shift"]["feet"] + p["bmi_shift"] + p["shared"])
    base = float(np.clip(base, 22, 35))
    if cal:
        c = cal["diabetic"] if p["diabetic"] and "no_asym" not in ABLATE else cal["control"]
        asym = _gamma_mean_sd(rng, c["asym_mean"], c["asym_sd"])
    else:
        asym_cfg = s["asymmetry_diabetic"] if p["diabetic"] else s["asymmetry_control"]
        asym = _gamma_mean_sd(rng, asym_cfg["mean"], asym_cfg["sd"])
    sign = rng.choice([-1, 1])
    means = {"L": base + sign * asym / 2, "R": base - sign * asym / 2}
    temp = np.full((h, w), np.nan, np.float32)
    label = np.zeros((h, w), np.uint8)
    butterfly = max(0.0, v(s["butterfly_amp_control"]) * (1 - v(s["butterfly_loss_per_severity"]) * sev))
    n_hot = 0 if cal else int(rng.random() < min(1.0, v(s["hotspot_prob_per_severity"]) * sev)) * int(rng.integers(1, 3))
    hot_feet = rng.choice(["L", "R"], n_hot)
    for side, m, lab in zip(("L", "R"), _foot_masks(rng, h, w), (1, 2)):
        if cal:
            f = _calibrated_pattern(m, side, p, cal, rng)
        else:  # v0.1 literature-only pattern
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            vpos = (yy - y0) / max(y1 - y0, 1)              # 0 toes .. 1 heel
            upos = (xx - x0) / max(x1 - x0, 1)              # 0 .. 1 across
            medial = upos if side == "L" else 1 - upos      # medial edge faces the other foot
            f = butterfly * np.exp(-((vpos - 0.55) ** 2 / 0.03 + (medial - 0.8) ** 2 / 0.06))
            f -= v(s["toe_cooling"]) / (1 + np.exp((vpos - 0.2) / 0.04))
            for _ in range(int((hot_feet == side).sum())):
                site_v = rng.choice([0.3, 0.88])             # metatarsal heads or heel
                f += rng.normal(v(s["hotspot_amp"]), s["hotspot_amp"]["sd"]) * np.exp(
                    -((vpos - site_v) ** 2 + (upos - rng.uniform(0.3, 0.7)) ** 2) / 0.012)
        f += v(s["texture_amp"]) * _grf((h, w), 12, rng)
        temp[m] = (means[side] + _zero_mean(f, m))[m]
        label[m] = lab
    stats = dict(feet_mean_L=means["L"], feet_mean_R=means["R"], feet_asym=asym,
                 feet_pattern="d1_calibrated" if cal else "literature_v0.1", feet_hotspots=n_hot)
    return temp, label, stats


def gen_hands(p, cfg, rng, h, w):
    s = cfg["sites"]["hands"]
    yy, xx = _grid(h, w)
    sc = rng.uniform(0.9, 1.1)
    cy, cx = h * 0.68, w * 0.5
    m = _ellipse(yy, xx, cy, cx, 55 * sc, 48 * sc)
    m |= _capsule(yy, xx, (cy + 40 * sc, cx), (h + 10, cx), 38 * sc)  # wrist
    tips = []
    for ang, length in ((-0.45, 70), (-0.15, 85), (0.08, 90), (0.3, 80), (0.55, 60)):
        a = ang + rng.normal(0, 0.04)
        base_pt = (cy - 40 * sc, cx + 70 * sc * np.sin(a))
        tip = (base_pt[0] - length * sc * np.cos(a), base_pt[1] + length * sc * np.sin(a))
        m |= _capsule(yy, xx, base_pt, tip, 10 * sc)
        tips.append(tip)
    thumb_base = (cy + 5 * sc, cx - 40 * sc)
    thumb_tip = (cy - 40 * sc, cx - 95 * sc)
    m |= _capsule(yy, xx, thumb_base, thumb_tip, 12 * sc)
    m &= (yy < h) & (yy >= 0)
    # Distance along the hand: 0 at wrist (bottom) .. 1 at highest fingertip
    top = min(t[0] for t in tips)
    dist = np.clip((h - yy) / (h - top), 0, 1)
    grad = v(s["distal_gradient_control"]) + v(s["distal_gradient_per_severity"]) * p["severity"]
    mean = (rng.normal(v(s["mean"]), s["mean"]["sd"]) + p["diabetic"] * v(s["diabetic_mean_delta"])
            + v(s["per_hba1c"]) * p["hba1c_excess"] + p["ambient_shift"]["hands"] + p["bmi_shift"] + p["shared"])
    mean = float(np.clip(mean, 24, 36))
    f = -grad * dist ** 1.5 + v(s["texture_amp"]) * _grf((h, w), 12, rng)
    temp = np.full((h, w), np.nan, np.float32)
    temp[m] = (mean + _zero_mean(f, m))[m]
    return temp, m.astype(np.uint8), dict(hands_mean=mean, hands_gradient=grad)


def gen_face(p, cfg, rng, h, w):
    s = cfg["sites"]["face"]
    yy, xx = _grid(h, w)
    cy, cx = h * 0.5 + rng.normal(0, 4), w * 0.5 + rng.normal(0, 6)
    ry, rx = 100 * rng.uniform(0.93, 1.05), 72 * rng.uniform(0.93, 1.05)
    face = _ellipse(yy, xx, cy, cx, ry, rx)
    neck = _capsule(yy, xx, (cy + ry * 0.8, cx), (h + 20, cx), rx * 0.55)
    canthus = (rng.normal(v(s["canthus"]), s["canthus"]["sd"])
               + p["diabetic"] * v(s["canthus_diabetic_delta"]) + v(s["canthus_per_hba1c"]) * p["hba1c_excess"]
               + p["ambient_shift"]["face"] + p["shared"] * 0.5)
    canthus = float(np.clip(canthus, 33, 38))
    skin = canthus + v(s["forehead_offset"])
    ey = cy - ry * 0.12
    f = np.full((h, w), skin, np.float32)
    f += v(s["cheek_offset"]) * _gauss(yy, xx, cy + ry * 0.25, cx - rx * 0.55, 18)
    f += v(s["cheek_offset"]) * _gauss(yy, xx, cy + ry * 0.25, cx + rx * 0.55, 18)
    f += rng.normal(v(s["nose_offset"]), s["nose_offset"]["sd"]) * _gauss(yy, xx, cy + ry * 0.18, cx, 9)
    f += -1.5 * np.clip((cy - ry * 0.65 - yy) / (ry * 0.3), 0, 1)  # hairline cooler
    f -= 1.0 * np.clip((np.abs(xx - cx) - rx * 0.75) / (rx * 0.25), 0, 1)  # face edges cooler
    for side in (-1, 1):
        f -= 1.0 * _ellipse(yy, xx, ey, cx + side * rx * 0.38, 6, 13)     # eyeball cooler than canthus
    f += v(s["texture_amp"]) * _grf((h, w), 12, rng)
    roi = np.zeros((h, w), bool)
    for side in (-1, 1):
        ccx = cx + side * rx * 0.17
        f += (canthus - skin) * _gauss(yy, xx, ey, ccx, 3.0)
        roi |= _ellipse(yy, xx, ey, ccx, 6, 6)
    m = face | neck
    temp = np.where(m, f, np.nan).astype(np.float32)
    label = m.astype(np.uint8)
    label[roi] = 2
    return temp, label, dict(face_canthus=canthus)


def gen_tongue(p, cfg, rng, h, w):
    s = cfg["sites"]["tongue"]
    yy, xx = _grid(h, w)
    cy, cx = h * 0.55, w * 0.5 + rng.normal(0, 5)
    mouth = _ellipse(yy, xx, cy - 20, cx, 70, 110)
    lips = mouth & ~_ellipse(yy, xx, cy - 20, cx, 58, 96)
    tongue = _ellipse(yy, xx, cy + 15, cx, 85 * rng.uniform(0.9, 1.05), 62 * rng.uniform(0.9, 1.05)) & (yy > cy - 45)
    sc = s["scenarios"][s["scenario"]]  # literature conflicts on direction; see effect_sizes.yaml
    mean = (rng.normal(v(s["mean"]), s["mean"]["sd"]) + p["diabetic"] * sc["diabetic_delta"]
            + sc["per_hba1c"] * p["hba1c_excess"] + p["ambient_shift"]["tongue"] + p["shared"] * 0.3)
    mean = float(np.clip(mean, 32, 37.5))
    r2 = ((yy - (cy + 15)) / 85) ** 2 + ((xx - cx) / 62) ** 2
    f = v(s["centre_edge_gradient"]) * (1 - np.clip(r2, 0, 1)) + v(s["texture_amp"]) * _grf((h, w), 10, rng)
    skin = mean - 1.5 + rng.normal(0, 0.3)
    temp = np.full((h, w), skin, np.float32) - 1.5 * np.clip((np.abs(yy - cy) - 80) / 60, 0, 1)
    temp[lips] = mean - 0.5
    temp[mouth & ~lips] = mean - 1.2  # oral cavity behind tongue
    temp[tongue] = (mean + _zero_mean(f, tongue))[tongue]
    return temp.astype(np.float32), tongue.astype(np.uint8), dict(tongue_mean=mean)


GENERATORS = {"feet": gen_feet, "hands": gen_hands, "face": gen_face, "tongue": gen_tongue}


def patient_params(row, cfg, rng):
    sv = cfg["severity"]
    hba1c = float(row["HbA1c_pct"])
    diabetic = int(row["Diabetic"])
    excess = max(0.0, hba1c - sv["hba1c_ref"])
    sev = float(np.clip(excess / sv["scale"], 0, sv["max"])) if diabetic else 0.0
    atm = float(row["Atmospheric_Temp_C"])
    amb = cfg["ambient"]
    return dict(
        diabetic=diabetic, severity=sev, hba1c_excess=excess, atm=atm,
        ambient_shift={k: v(e) * (atm - amb["ref_c"]) for k, e in amb["slope"].items()},
        bmi_shift=v(cfg["subject"]["bmi_slope_distal"]) * (float(row.get("bmi", 25)) - 25),
        shared=float(rng.normal(0, v(cfg["subject"]["shared_offset_sd"]))),
    )


def render(row, cfg, rng, sites):
    """Return {site: (temp_C float32, label_mask uint8)} and a dict of latent stats."""
    h, w = cfg["image"]["height"], cfg["image"]["width"]
    p = patient_params(row, cfg, rng)
    yy, xx = _grid(h, w)
    out, stats = {}, dict(severity=p["severity"])
    for site in sites:
        temp, label, st = GENERATORS[site](p, cfg, rng, h, w)
        # Background: room-temperature scene with mild gradient
        bg = p["atm"] - 0.5 + 0.6 * (yy / h - 0.5) + 0.3 * _grf((h, w), 20, rng)
        img = np.where(np.isnan(temp), bg, temp)
        img = gaussian_filter(img, v(cfg["image"]["blur_sigma_px"]))
        img += rng.normal(0, v(cfg["image"]["netd_c"]), img.shape)
        out[site] = (img.astype(np.float32), label)
        stats.update(st)
    return out, stats


if __name__ == "__main__":
    from common import load_config
    cfg = load_config()
    rng = np.random.default_rng(0)
    row = {"HbA1c_pct": 8.2, "Diabetic": 1, "Atmospheric_Temp_C": 24.0, "bmi": 30}
    imgs, st = render(row, cfg, rng, ("feet", "hands", "face", "tongue"))
    for k, (t, m) in imgs.items():
        print(k, t.shape, round(float(t.min()), 1), round(float(t.max()), 1), "roi px", int((m > 0).sum()))
    print({k: round(x, 2) if isinstance(x, float) else x for k, x in st.items()})
