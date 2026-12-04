"""Real-photo thumbnails (feet, hand, tongue) for the architecture figure.

Decodes the FLIR radiometric JPEGs to deg C, keeps only the body region (Otsu mask, largest blob,
or an ellipse for the tongue), crops, turns it upright, and renders it in inferno on a transparent
background, so no FLIR overlay (readouts, crosshair, logo) remains. Writes the base64 PNGs into
thumbs.json under foot_L, foot_R, hands, tongue. The source folder is passed on the command line,
so the volunteer's name never ends up in the figure or its files.

    python make_real_thumbs.py "<folder with FLIR0074..79.jpg>"
"""
import sys, io, json, base64
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "dataset_builder"))
from common import read_flir

SRC = Path(sys.argv[1])
PREVIEW = HERE / "_real_thumbs"          # local previews for checking; git-ignored scratch
PREVIEW.mkdir(exist_ok=True)


def threshold_otsu(t, bins=256):
    v = t[np.isfinite(t)].ravel()
    hist, edges = np.histogram(v, bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def largest_blob(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return ndimage.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def body_mask(t, offset=0.0):
    m = t > threshold_otsu(t) + offset
    m = ndimage.binary_opening(m, iterations=3)
    return largest_blob(m)


def crop(t, m, pad=6):
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, t.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, t.shape[1])
    return t[y0:y1, x0:x1], m[y0:y1, x0:x1]


def render(t, m, name, width_in=2.0):
    temp = np.where(m, t, np.nan)
    h, w = temp.shape
    fig = plt.figure(figsize=(width_in, width_in * h / w), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(temp, cmap="inferno", vmin=np.nanmin(temp) - 1.0, vmax=np.nanmax(temp) + 0.1, interpolation="bilinear")
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True); plt.close(fig)
    (PREVIEW / f"{name}.png").write_bytes(buf.getvalue())
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def temp_of(fname):
    return read_flir(SRC / fname)[0]


out = {}

# Feet: the legs and clothing are warmer than the foot and touch it, so Otsu alone merges them.
# Keep the warm pixels inside a superellipse fitted along the foot (heel -> toes, in pixels),
# then rotate so the toes point up.
def foot(fname, heel, toes, half_w, hot_cut, key):
    t = temp_of(fname)
    h, w = t.shape
    (hx, hy), (tx, ty) = heel, toes
    cx, cy = (hx + tx) / 2, (hy + ty) / 2
    L = np.hypot(tx - hx, ty - hy) / 2
    ux, uy = (tx - hx) / (2 * L), (ty - hy) / (2 * L)
    yy, xx = np.mgrid[0:h, 0:w]
    a = (xx - cx) * ux + (yy - cy) * uy            # along the foot
    b = -(xx - cx) * uy + (yy - cy) * ux           # across the foot
    m = (np.abs(a / L) ** 3 + np.abs(b / half_w) ** 3 <= 1) & (t > threshold_otsu(t)) & (t < hot_cut)   # hot_cut drops leg/clothing
    m = largest_blob(ndimage.binary_opening(m, iterations=2))
    ang = np.degrees(np.arctan2(uy, ux)) + 90       # toes -> up
    tr = ndimage.rotate(np.where(m, t, np.nanmean(t[m])), ang, order=1, reshape=True, cval=0)
    mr = ndimage.rotate(m.astype(float), ang, order=0, reshape=True, cval=0) > 0.5
    tc, mc = crop(tr, mr)
    out[key] = render(tc, mc, key, width_in=1.0)


foot("FLIR0078.jpg", heel=(595, 290), toes=(45, 200), half_w=118, hot_cut=30.6, key="foot_L")
foot("FLIR0079.jpg", heel=(65, 280), toes=(615, 170), half_w=115, hot_cut=31.3, key="foot_R")

# Hand: palm-up, fingers pointing left -> rotate fingers-up.
t = temp_of("FLIR0074.jpg")
m = body_mask(t)
tc, mc = crop(t, m)
tc, mc = np.rot90(tc, -1), np.rot90(mc, -1)
out["hands"] = render(tc, mc, "hands")

# Tongue: a U-shaped mask inside the tongue outline only (excludes lips, beard and chin).
t = temp_of("FLIR0077.jpg")
h, w = t.shape
yy, xx = np.mgrid[0:h, 0:w]
m = (((yy - 90) / 270) ** 2 + ((xx - 335) / 152) ** 2 <= 1) & (yy > 80) & (yy < 345)
tc, mc = crop(t, m, pad=0)
out["tongue"] = render(tc, mc, "tongue")

thumbs = json.loads((HERE / "thumbs.json").read_text())
thumbs.update(out)
(HERE / "thumbs.json").write_text(json.dumps(thumbs))
print("updated:", ", ".join(out), "| previews in", PREVIEW)
