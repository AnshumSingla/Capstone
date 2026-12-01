"""SHAP on real D1 feet (fig7_shap.png) and Clarke Error Grid of NRBO-SVR glucose on synthetic subjects
(fig8_clarke.png), cropped from model/src/site_models.py outputs (model/checkpoints_research/site_features/results)."""
from pathlib import Path
import numpy as np
import matplotlib.image as mpimg
R = Path(__file__).resolve().parents[2] / "model" / "checkpoints_research" / "site_features" / "results"
HERE = Path(__file__).resolve().parent
def crop(im, pad=8):
    ink = (im[..., :3] < 0.97).any(-1)
    ys, xs = np.nonzero(ink)
    return im[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
for src, dst in (("shap_real_feet.png", "fig7_shap.png"), ("clarke_fused_nrbo.png", "fig8_clarke.png")):
    mpimg.imsave(HERE / dst, crop(mpimg.imread(R / src)))
