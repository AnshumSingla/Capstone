"""Builds the journal figures for the JTB manuscript from the project outputs (run from anywhere)."""
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600, "axes.linewidth": 0.6})
C_CTRL, C_DM = "#2b6cb0", "#c05621"

# ---------- Fig. 3: D1 thermal physiology ----------
cal = yaml.safe_load(open(ROOT / "dataset_builder/config/feet_calibration.yaml"))
meta = pd.read_csv(ROOT / "dataset_builder/data/public/d1_plantar/metadata.csv")
meta["mean_t"] = meta[["L_general", "R_general"]].mean(axis=1)
meta["asym"] = (meta.L_general - meta.R_general).abs()
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
regs = ["toes", "forefoot", "arch_medial", "arch_lateral", "heel"]
lab = ["Toes", "Fore-\nfoot","Medial\narch", "Lateral\narch", "Heel"]
x = np.arange(len(regs)); w = 0.38
for k, (g, c, n) in enumerate([("control", C_CTRL, "Control"), ("diabetic", C_DM, "Diabetic")]):
    m = [cal[g]["region_offset_mean"][r] for r in regs]; s = [cal[g]["region_offset_sd"][r] for r in regs]
    ax[0].bar(x + (k - .5) * w, m, w, yerr=s, color=c, label=f"{n} (n={cal[g]['n_subjects']})",
              error_kw=dict(lw=0.6, capsize=1.5))
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_xticks(x, lab); ax[0].set_ylabel("Region − whole-foot mean (°C)")
ax[0].legend(frameon=False, fontsize=7, loc="lower right"); ax[0].set_title("a", loc="left", fontweight="bold")
for g, c, n in [(0, C_CTRL, "Control"), (1, C_DM, "Diabetic")]:
    d = meta[meta.diabetic == g]
    ax[1].scatter(d.age, d.mean_t, s=7, color=c, alpha=.75, lw=0, label=n)
    ax[2].scatter(d.age, d.asym, s=7, color=c, alpha=.75, lw=0, label=n)
ax[1].set_xlabel("Age (years)"); ax[1].set_ylabel("Mean plantar temperature (°C)")
ax[2].set_xlabel("Age (years)"); ax[2].set_ylabel("|Left − right| mean (°C)")
ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("b", loc="left", fontweight="bold")
ax[2].set_title("c", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig3_d1_physiology.pdf"); fig.savefig(OUT / "fig3_d1_physiology.png", dpi=200)
print("D1 n", len(meta), "age-temp r ctrl/dm:",
      meta[meta.diabetic == 0][["age", "mean_t"]].corr().iloc[0, 1].round(3),
      meta[meta.diabetic == 1][["age", "mean_t"]].corr().iloc[0, 1].round(3),
      "all:", meta[["age", "mean_t"]].corr().iloc[0, 1].round(3))
print("controls aged >=40:", int(((meta.diabetic == 0) & (meta.age >= 40)).sum()),
      "diabetics aged <40:", int(((meta.diabetic == 1) & (meta.age < 40)).sum()))

# ---------- Fig. 4: age confound ----------
oof = pd.read_csv(ROOT / "model/checkpoints_cv_multisite_v2b/oof_predictions.csv")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
oof["risk"] = 1 / (1 + np.exp(-(lg(oof.p) - lg(oof.thr))))
sub = oof.groupby(["inputs", "subject_id"]).agg(y=("y", "first"), age=("age", "first"), risk=("risk", "mean")).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
tf = sub[sub.inputs == "two_feet"]
for g, c, n in [(0, C_CTRL, "Control"), (1, C_DM, "Diabetic")]:
    d = tf[tf.y == g]; ax[0].scatter(d.age, d.risk, s=10, color=c, alpha=.8, lw=0, label=n)
ax[0].axhline(0.5, color="grey", lw=0.6, ls="--")
ax[0].set_xlabel("Age (years)"); ax[0].set_ylabel("Risk score, two feet (out-of-fold)")
ax[0].legend(frameon=False, fontsize=7, loc="lower right"); ax[0].set_title("a", loc="left", fontweight="bold")
print("Spearman risk~age two_feet:", tf[["risk", "age"]].corr(method="spearman").iloc[0, 1].round(3))
curves = [("one_foot", "One foot", "#718096", "-"), ("two_feet", "Two feet", C_DM, "-"),
          ("two_feet+tabular", "Two feet + clinical", "#276749", "-")]
for key, name, c, ls in curves:
    d = sub[sub.inputs == key]; f, t, _ = roc_curve(d.y, d.risk); a = roc_auc_score(d.y, d.risk)
    ax[1].plot(f, t, color=c, ls=ls, lw=1.1, label=f"{name} ({a:.3f})"); print("pooled", key, round(a, 3))
f, t, _ = roc_curve(tf.y, tf.age); a = roc_auc_score(tf.y, tf.age)
ax[1].plot(f, t, color="k", ls="--", lw=1.1, label=f"Age alone ({a:.3f})"); print("age only", round(a, 3), "n", len(tf), "ctrl", int((tf.y == 0).sum()))
ax[1].plot([0, 1], [0, 1], color="grey", lw=0.5, ls=":")
ax[1].set_xlabel("1 − specificity"); ax[1].set_ylabel("Sensitivity"); ax[1].legend(frameon=False, fontsize=7, loc="lower right")
ax[1].set_title("b", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig4_age_confound.pdf"); fig.savefig(OUT / "fig4_age_confound.png", dpi=200)

# ---------- Fig. 6: robustness v1 vs v2b on real feet ----------
rb = pd.read_csv(ROOT / "model/checkpoints_research/robustness_all/robustness_all.csv")
rb = rb[(rb.data == "real D1") & (rb.perturbation != "clean")]
pert = list(dict.fromkeys(rb.perturbation))
fig, ax = plt.subplots(figsize=(7.0, 2.4)); x = np.arange(len(pert)); w = 0.38
for k, (mdl, name, c) in enumerate([("v1", "Two-foot composite model (v1)", "#a0aec0"), ("v2", "Single-foot augmented model (v2b)", C_DM)]):
    v = [rb[(rb.perturbation == p) & (rb.model == mdl)].flips_pct.iloc[0] for p in pert]
    ax.bar(x + (k - .5) * w, v, w, color=c, label=name)
ax.set_xticks(x, [p.replace(" °C", " °C") for p in pert], rotation=0, fontsize=7)
ax.set_ylabel("Decisions flipped (%)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig6_robustness.pdf"); fig.savefig(OUT / "fig6_robustness.png", dpi=200)

# ---------- Fig. 2 and 5: crop existing renders (drop baked-in titles/captions) ----------
im = Image.open(ROOT / "figures/architecture/fig2_model.png"); W, H = im.size
im.crop((0, int(H * 0.125), W, int(H * 0.795))).save(OUT / "fig2_model.png")
im = Image.open(ROOT / "model/checkpoints_research/gradcam/gradcam_examples.png"); W, H = im.size
im.crop((0, int(H * 0.07), W, H)).save(OUT / "fig5_gradcam.png")
print("done")
