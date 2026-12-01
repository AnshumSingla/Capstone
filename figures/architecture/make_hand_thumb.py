"""Five-digit (4 fingers + thumb) synthetic hand thumbnail for the architecture figure."""
import sys, io, base64
import numpy as np
sys.path.insert(0, r"D:/VS/Capstone/dataset_builder")
import thermal_gen as tg
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
h, w = 240, 320
rng = np.random.default_rng(7)
yy, xx = tg._grid(h, w)
cy, cx = h * 0.70, w * 0.52
m = tg._ellipse(yy, xx, cy, cx, 52, 44)
m |= tg._capsule(yy, xx, (cy + 40, cx), (h + 10, cx), 36)            # wrist
tips = []
for ang, length in ((-0.30, 74), (-0.09, 86), (0.12, 82), (0.33, 64)):  # index, middle, ring, little
    base = (cy - 38, cx + 62 * np.sin(ang))
    tip = (base[0] - length * np.cos(ang), base[1] + length * np.sin(ang))
    m |= tg._capsule(yy, xx, base, tip, 11.0)
    tips.append(tip)
m |= tg._capsule(yy, xx, (cy + 12, cx - 34), (cy - 20, cx - 76), 12.5)  # thumb
m &= (yy < h) & (yy >= 0)
top = min(t[0] for t in tips)
dist = np.clip((h - yy) / (h - top), 0, 1)
f = -1.0 * dist ** 1.5 + 0.3 * tg._grf((h, w), 12, rng)
temp = np.where(m, 32.0 + tg._zero_mean(f, m), np.nan)
fig = plt.figure(figsize=(2.0, 1.5), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.imshow(temp, cmap="inferno", vmin=np.nanmin(temp) - 2.5, vmax=np.nanmax(temp) + 0.1, interpolation="bilinear")
buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True); buf.seek(0)
open(out, "wb").write(buf.getvalue())
print("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()[:40])
