# Project Log: FLIR Thermal T2D Capstone (CPG84)

A running record of what was done, in order, and why. Use it to write the project overview, methodology and
report chapters. **Add a new dated entry at the bottom after every work session.**

Entry format: date · what was done · key numbers · decisions (and why) · files touched · open items.
Entries 1–4 were reconstructed on 19 Nov 2026 from file dates, git history and existing docs. Entries 5 onward were written as the work happened.

---

## 1. 2026-08-08 · Data-collection system built and first patients logged *(reconstructed)*
- Built the patient logger `data collection/FLIR_Local.html`: a browser form with start/stop session timer, glucose type, HbA1c and camera parameters, plus CSV export.
- Built `data collection/flir-mapper/map_photos.js`, which matches FLIR E96 photos to patients by EXIF timestamp (±5 s).
- Logged 5 patients (team members, 1 diabetic) in `flir-mapper/flir_patients_local.csv`, with 37 FLIR photos in `mapped_images/`.
- Git: "mapper and website", "mapping bug removed", "types of glucose added and parameters added", "new features".

## 2. 2026-08-20 / 22 · Architecture written, first foot model trained *(reconstructed)*
- Wrote `final_goal.md` and `architecture.md`, the master spec: a multi-site (feet, hands, face/canthus, tongue) multi-modal CNN that predicts diabetic 0/1 and glucose in mg/dL.
- `datasets.md`: DS-001 (Kaggle "Thermography images of diabetic foot", 1,866 PNGs) chosen as the starting point for the feet branch.
- Trained MobileNetV3-Small on DS-001 (`model/src/*.py`): 90.0% accuracy, AUC 0.972 on 280 test images (`model/checkpoints/eval_report.json`). Git: "pehla model train" (21 Aug).
- Report figures generated on 22 Aug (`figure_4_1..4_3`).

## 3. Up to 2026-10-05 · Mid-semester report and presentation *(reconstructed)*
- `Documents/Capstone_Report_CPG84_Formatted (2) (1).pdf` and `CPG84_MidSem_Thermal_T2D.pptx (3).pdf`.

## 4. 2026-10-05 · Dataset/paper audit and leakage finding *(reconstructed from `dataset_registry_v2.md`)*
- Searched for public datasets per body site. Feet: the Plantar Thermogram Database (D1, 167 subjects). Face: healthy-only data (PhysioNet D3, Charlotte-ThermalFace D4). Tongue: visible-light only (D5). Hands and glucose-paired thermal data: none public.
- **Leakage found:** DS-001 = 167 subjects with each foot augmented up to 6×. A per-image random split put 97.9% of test images' feet into training. The 90% / 0.97 AUC result measures memorisation, not generalisation, and has to be redone with a subject-level split.
- Found that our FLIR JPEGs contain full radiometric data (640×480, 16-bit + Planck constants). Wrote `flir-mapper/flir_radiometric.py`, which decodes them to °C (within ~0.3 °C of the on-image scale).
- Found that the camera environment fields are factory defaults (0.98 / 1 m / 15% / 25 °C), so they carry no information yet.
- Built a paper tracker (P1–P15) and a 4-tier plan: use public data, request data from authors, run our own collection, and use synthetic data only where honest.

## 5. 2026-11-19 · Dataset builder: real public data + synthetic generator
**Goal:** get a usable dataset when no public one exists, combining real data and synthetic data that is custom-made but labelled honestly.

- **Re-searched the literature** (19 Nov): still no public multi-site thermal + glucose dataset, and no published synthetic diabetic *thermogram* generator (synthetic DFU work is RGB only: arXiv 2310.20140, Frontiers Med 2026 GAN-LSTM).
- **Decision:** a parametric, literature-calibrated generator, not a GAN or diffusion model. *Why:* with 5 own patients there is nothing to train a generative model on. A parametric generator makes every assumption explicit and citable.
- Built `dataset_builder/`:
  - `fetch_public.py` downloads NHANES 2017–20 (8,322 adults, 1,625 diabetic; real HbA1c, fasting glucose, age and BMI) and PhysioNet D3 (checksums verified), and indexes the DS-001 originals only (333 images, 167 subjects).
  - `config/effect_sizes.yaml` holds every generator parameter with its citation and evidence level (reported / qualitative / assumed).
  - `tabular_gen.py` generates clinical rows by a smoothed bootstrap of NHANES per class, in the logger's CSV schema.
  - `thermal_gen.py` generates 240×320 °C maps for feet, hands, face and tongue: mask + baseline + diabetes effects scaled by HbA1c severity + texture + blur + NETD noise.
  - `hybrid_build.py` pairs real feet images with matched clinical rows. `build_dataset.py` merges everything with subject-level splits and a manifest. `validate.py` checks the result. `loader.py` loads it.
- **Calibrated from real data:** canthus 35.72 ± 0.56 °C and room-temperature slope 0.116 °C/°C (PhysioNet D3, n = 1,003). Forehead is 1.3 °C below canthus.
- **Split policy:** synthetic subjects are train-only, real-image subjects are val/test, and own patients are a holdout. *Why:* metrics should only ever be measured on real subjects.
- **Rule set:** don't use HbA1c/glucose as inputs when predicting Diabetic, because the label is defined from them (ADA criteria).
- Fixed EXIF rotation of own FLIR photos (some are stored rotated), filled holes in foot outlines, and smoothed textures after comparing previews with real photos.
- First build (200 synthetic + 167 DS-001 hybrid + 5 own): all checks pass. Synthetic canthus vs D3: KS D = 0.135. Synthetic skin pixels vs own FLIR: KS D = 0.090.
- Files: `dataset_builder/*`, `data collection/dataset_registry_v2.md` §8.

## 6. 2026-11-19 · Real D1 Plantar Thermogram Database integrated
- User supplied `ThermoDataBase.zip` (IEEE DataPort D1). Copied it to `dataset_builder/data/public/d1_plantar/` and parsed it with `python fetch_public.py --d1`.
- Contents: 167 subjects (45 control / 122 DM), 334 whole-foot temperature CSVs + 1,336 angiosome CSVs, and the metadata spreadsheet `Plantar Thermogram Database.xlsx` (age, sex, weight, height, BMI, per-foot General/LCA/LPA/MCA/MPA means, TCI).
- Parser fixes: background is stored as 0 and is now converted to NaN. Spreadsheet parsed to `metadata.csv`, which needed `openpyxl`, so it was installed and added to requirements. Verified that the decoded CG001_L mean of 25.451 °C equals the spreadsheet value exactly.
- **Real D1 foot statistics (control vs DM):** age 27.8 vs 56.0; BMI 25.4 vs 29.7; mean plantar temperature 26.70 ± 1.61 vs 29.73 ± 2.87 °C; inter-foot asymmetry 0.32 ± 0.21 vs 0.71 ± 0.77 °C.
  - D1 controls are ~28 years younger, so the 3 °C mean difference is confounded by age.
  - D1 asymmetry is much smaller than the JMIR 2025 values used by the generator (0.47 vs 1.78).
- **Decision:** keep the generator calibrated on JMIR 2025 and store the D1 numbers only as `d1_reference` in the config. *Why:* tuning on D1 and then testing on D1 would be circular.
- Hybrid rows now use each D1 subject's **real age/sex/BMI**, with glucose/HbA1c taken from the NHANES person of the same class and sex closest in age/BMI. Real feet are also saved as a 240×320 two-foot composite (`feet.npy` + mask), so real and synthetic load the same way. `loader.py` blanks the background for every source, so a model can't tell synthetic from real by the background.
- **Build (1,000 synthetic + 167 real D1 + 5 own) → all checks PASS.**
  - **Train on synthetic → test on real D1 feet: AUC 0.660** (logistic regression, asymmetry + mean foot temperature, n = 167).
  - Reference, trained and tested on real D1 with the same features (5-fold CV): AUC 0.878. Part of that is age.
  - Reading: the synthetic feet carry some real signal, but there is a clear domain gap.
- **Visual comparison of real vs synthetic feet** (next steps for generator v0.2):
  - Real controls show a strong warm medial arch ("butterfly") and cold toes. Real diabetic feet are flatter, often with warm toes. Synthetic butterfly is too weak, and the toes are always cold.
  - Synthetic asymmetry sometimes looks extreme (gamma tail). D1 asymmetry is smaller.
  - Synthetic L/R outlines come from different people. They should come from the same subject's pair.
- Open items: generator v0.2 for feet (above); verify the tongue effect sign in P6/P7; label own photos by body site; collect more real patients with a balanced diabetic mix; redo the foot CNN baseline with a subject-level split on D1.
- Files: `dataset_builder/{fetch_public,hybrid_build,validate,loader}.py`, `config/effect_sizes.yaml`, `requirements.txt`, `README.md`, `data collection/dataset_registry_v2.md`, this log.

## 7. 2026-11-19 · Honest foot baseline, generator v0.2, missing-photo multi-site model
User request: work through the leftover next steps, and make the model work when a patient does not provide every photo.

**Environment:** used `data collection/.venv` (torch 2.5.1 + CUDA, RTX 3050 6 GB). The system Python has no torch.

**a) Honest foot baseline (fixes the leakage from entry 4)**: `model/src/cv_d1.py`
- 5-fold CV on the 167 D1 subjects with real temperature maps. Both feet of a person stay in the same fold, an inner subject-level split picks the checkpoint, and augmentation runs on training data only. Model: MobileNetV3-Small, full fine-tune.
- **CNN AUC 0.938 ± 0.067** (pooled out-of-fold 0.926). Accuracy 0.83, sensitivity 0.97, **specificity 0.47** at threshold 0.5.
- **Age confound:** age alone gives AUC 0.965 in D1 (controls 27.8 y vs diabetics 56.0 y; only 4 controls aged 40–60).
  - Age + CNN: 0.985, so the CNN adds information beyond age.
  - CNN score after removing what age explains: 0.647.
  - Ages 35+ only (7 controls / 118 diabetics): CNN AUC 0.935.
- **Conclusion for the report:** replace the 90% / 0.97 claim with 0.94 ± 0.07 under a subject-level split, and state the age confound and the low specificity.
- Output: `model/checkpoints_cv_d1/cv_report.json`, `oof_predictions.csv`.

**b) Generator v0.2 for feet**: `dataset_builder/calibrate_feet.py`, `thermal_gen.py`
- Real split fixed first (`--real-train-frac 0.6` → 100 train / 33 val / 34 test real subjects). The foot pattern was then calibrated from the **100 train-split D1 subjects only**.
  - Controls: medial arch +1.91 °C, toes −1.73 °C relative to the foot mean, i.e. a strong "butterfly" pattern.
  - Diabetics: nearly flat (arch +0.54, toes +0.02).
  - Asymmetry: 0.29 ± 0.23 vs 0.72 ± 0.76 °C.
- Synthetic feet now use L/R outlines from the same person and the calibrated regional pattern. Diabetics are mixed toward the diabetic pattern as severity rises.
- Mean foot temperature is still from JMIR 2025 (not D1), because D1's mean difference is age-driven.
- `validate.py` now fails if any calibration subject is outside train. Result: 0 outside.
- **Train synthetic → test real (val+test D1, n = 67):**
  - Regional-pattern AUC **0.833** (real-trained reference 0.847).
  - All features: 0.851 (reference 0.893).
  - v0.1 only reached 0.660 with asymmetry + mean, so v0.2 closes most of the gap.

**c) Tongue and hand literature checks**
- The tongue papers conflict.
  - P6 (Sensors 2024, PMC11055020; 30 vs 33): diabetics ~0.8 °C cooler; ΔT vs HbA1c r = 0.46.
  - P7 (eCAM 2020, PMC7201785; 70 vs 70): diabetics warmer; HbA1c r² = 0.57.
  - Decision: tongue `scenario: none` by default (no fabricated signal), with `cooler_P6` / `warmer_P7` available to switch on. Synthetic tongue-only AUC is now 0.40, i.e. chance, as intended.
- Hand gradient: added a supporting source (IR thermography in Mexican children with diabetes: significant distal–proximal upper-limb and palm gradient difference).

**d) Multi-site model that works with any subset of photos**: `model/src/multisite.py`, `train_multisite.py`, `predict.py`
- Design:
  - One shared MobileNetV3-Small encoder plus a learned embedding for each site.
  - **Attention pooling over only the sites present** (missing sites are masked out, not zero-filled).
  - Optional tabular branch (age, BMI, sex, environment), which can also be missing.
  - Heads for diabetic logit and glucose, plus a per-site helper output so each site is informative on its own.
  - **Modality dropout** in training, so every combination of sites and clinical data is seen.
- Data: 850 synthetic + 100 real D1 train feet. 150 synthetic people held out to test missing-photo robustness. Checkpoint selected on real val feet (image only) + the synthetic holdout.
- **Real test (34 D1 subjects, feet only):** feet image only AUC **0.956** (acc 0.79); tabular only 0.991 (that is age); feet + tabular 0.982 (acc 0.91). n is small (9 controls), and val was used for checkpoint selection.
- **Synthetic holdout by subset (robustness, not accuracy):**
  - Any subset including feet: 0.985–0.991.
  - Hands 0.69, face 0.60, tongue 0.40 (no signal by design).
  - Hands + face 0.70; with tabular added, single non-feet sites 0.74–0.78; tabular only 0.74.
  - Glucose MAE 27–33 mg/dL. That is synthetic only; the real glucose values in the dataset are NHANES-matched, not the patients' own.
- Earlier run with the old tongue setting (+0.4 °C) is kept for comparison in `model/checkpoints_multisite_tongueP7/`.
- `predict.py` takes any mix of FLIR `.jpg` (decoded + EXIF-rotated) or `.npy` files, with or without clinical data. It finds the body part automatically (temperature threshold + largest blobs) and reports which sites it used, which were missing, the attention weights and per-site probabilities.
  - Tested: hand + face + clinical, one hand photo only, clinical only (no photos), and a D1 foot map. All return a prediction.
  - The demo inputs were not real evaluations. The ages/BMI and the photo-to-site assignment for our own patients were placeholders (own photos are still not labelled by site), and DM001 is a train-split subject.
- Detection limitation: on our foot/arm photos it also picks up warm clothing. Our foot photos are single, angled feet, while training feet are two upright soles, so the photo protocol must match.

**e) Other**
- `common.read_flir` now applies EXIF orientation itself (shared by builder and predictor).
- Drafted author data-request emails + tracker: `data collection/data_request_emails.md` (P5, P6, P9, P10, children hand study). **Not sent**: the user has to send them.

**Open items:**
1. Send the data-request emails and log the replies.
2. Label own photos by site (protocol or logger field), and match the photo protocol to the training format (both soles upright).
3. Collect balanced real patients (age-matched controls!).
4. Choose the operating threshold on validation data (specificity is low at 0.5).
5. Update the report: replace Table 16 / Figs 11–12 with entry 7a numbers; add dataset-construction and missing-modality sections.

## 8. 2026-11-25 · Cross-validated multi-site model, final model, thresholds
**Data is final:** the author data-request emails got no reply, and no further collection is possible (user, 25 Nov). The dataset stays D1 (167 real) + 1,000 synthetic + 5 own patients. Missing real hand/face/tongue data and the D1 age confound are now stated limitations, not open items.

**a) Cross-validated real evaluation**: `model/src/cv_multisite.py`, output in `model/checkpoints_cv_multisite/`
- Eval pool: the 67 real D1 subjects (18 controls) not used for generator calibration. The 100 calibration subjects are always in train. 2 repeats × 5-fold stratified CV.
- Each fold holds out 20% of the real training subjects as an inner validation set, which picks the checkpoint and a Youden-J threshold per input type. The outer fold is only used for scoring.
- Two arms: real data only, and real + 1,000 synthetic.

| arm | inputs | AUC (fold mean ± sd) | sens/spec @0.5 | sens/spec @val-thr |
|---|---|---|---|---|
| real | feet only | 0.941 ± 0.068 | 1.00 / 0.14 | 0.86 / 0.83 |
| real | feet+tab | 0.956 ± 0.074 | 1.00 / 0.19 | 0.84 / 0.89 |
| real+syn | feet only | **0.960 ± 0.043** | 0.99 / 0.25 | **0.91 / 0.83** |
| real+syn | feet+tab | **0.986 ± 0.025** | 0.99 / 0.58 | **0.95 / 0.89** |
| real+syn | tab only | 0.984 ± 0.042 | 0.57 / 1.00 | 0.82 / 0.94 |

- **Synthetic data mainly adds stability.** Within a fold the AUC gain is small (feet only +0.019: better in 4 folds, tied in 4, worse in 2). Pooled across folds, real-only AUC falls to 0.70–0.79, because the score scale shifts from fold to fold. With synthetic data it stays at 0.96–0.98.
- **Threshold (open item 4 resolved):** specificity at 0.5 is 0.14–0.25 and unusable. A threshold picked on inner validation gives sens 0.91 / spec 0.83 (feet) and 0.95 / 0.89 (feet + tabular). The raw model output is squeezed near 1: chosen thresholds range 0.42–0.99 across folds (median ~0.95).
- **Age confound is still there.** Age alone gives 0.989 in this pool. The CNN score with age removed gives 0.58. Age + CNN gives 0.969, which is no better than age alone in this pool. The age ≥35 subgroup has only 2 controls, so it is not reportable.

**b) Final model**: `model/src/train_final.py`, output in `model/checkpoints_final/` (`best.pt`, `meta.json`)
- Same procedure as one CV fold: all 167 real + 1,000 synthetic, with 34 real subjects as inner validation.
- Thresholds: feet only 0.988, feet + tabular 0.983, tabular only 0.233. These come from 34 subjects, so they are noisy.
- `meta.json` stores the CV-expected performance.
- Needed `--workers 2`: 4 workers hit Windows error 1455 (page file too small).

**c) `predict.py`**
- Defaults to `checkpoints_final`.
- Outputs `risk_score = sigmoid(logit − logit(thr))`, so 0.5 = the validated threshold, plus the raw output, the operating point, and the CV-expected sens/spec.
- Subsets without feet that contain an image site are flagged "unvalidated (synthetic only)".
- Smoke test: CG008 → low; DM002 feet only → low (missed); DM002 feet + age/BMI → elevated; tabular only works.

**d) Other**
- `multisite.py`: `MultiSiteDataset` no longer stores the PIL module on `self`, so the DataLoader can use worker processes on Windows.

**Open items:**
1. Report update:
   - Replace the leaked 90% / 0.97 result with the CV numbers above (7a + 8a).
   - Add sections on dataset construction, the missing-photo model, thresholds, and limitations (age confound, feet-only real validation, synthetic-only hands/face/tongue, NHANES-matched glucose).
2. Optional: label the 5 own patients' existing photos by site, as an external sanity check.

## 9. 2026-11-26 · Backbone / epoch comparison (same CV folds as entry 8)
User asked whether a bigger model or more epochs would score better.
- Setup: real+syn arm only, same 2×5 folds, seeds and 67 eval subjects as entry 8a.
- Changes: `multisite.py` now takes a `backbone` option (`mobilenet_v3_small` / `resnet18` / `efficientnet_b0`; `load()` reads it from the checkpoint meta), with matching `--backbone` flags in `cv_multisite.py` and `train_final.py`. Output: `model/checkpoints_ablation/`.

| model | params | feet-only AUC | feet+tab AUC | feet sens/spec @val-thr |
|---|---|---|---|---|
| MobileNetV3-S, 10 ep (entry 8) | 1.1M | 0.960 ± 0.043 | 0.986 ± 0.025 | 0.91 / 0.83 |
| MobileNetV3-S, 20 ep | 1.1M | 0.963 ± 0.037 | 0.984 ± 0.025 | 0.92 / 0.78 |
| ResNet-18, 10 ep | 11.3M | 0.945 ± 0.073 | 0.969 ± 0.060 | 0.91 / 0.78 |
| EfficientNet-B0, 10 ep, batch 8 | 4.2M | incomplete (2/10 folds: 1.000, 0.750) | – | – |

- **Conclusion:** neither more epochs nor a bigger backbone helps. All differences are well within the fold SD (~0.04). ResNet-18 is slightly worse and less stable. MobileNetV3-Small at 10 epochs stays the final model. *Why:* 133 real training subjects and the age confound limit performance; model capacity is not the bottleneck.
- **EfficientNet-B0:** needs ~8.9 GB at batch 16 (the GPU has 6 GB), so it ran at batch 8. Claude Code stopped the run after 2 folds because the system ran low on RAM. It was not restarted.
- **Windows error 1455** (page file too small) crashed DataLoader worker runs even with 2 workers. `--workers 0` avoids it. A larger page file would fix it permanently.

## 10. 2026-11-26 · Research experiments, architecture infographic
User asked for an architecture infographic and all recommended research actions (1 generator ablation, 2 age de-confounding + feature baseline, 3 Grad-CAM, 5 bootstrap CIs).

**Infographic**: `figures/architecture/`
- `build.py` builds `architecture.html` from `architecture.template.html` and renders light-theme 2× PNGs with headless Edge: `architecture_full.png` and `fig1_data`, `fig2_model`, `fig3_cases`, `fig4_combinations`.
- Figures:
  1. Data pipeline.
  2. Model flow with real thermal thumbnails and a missing tongue photo (encoder skipped, −∞ score, presence flags).
  3. Four example patients with the operating point and evidence for each.
  4. AUC for all 15 photo subsets ± clinical (synthetic holdout from entry 7) next to the real-patient CV results.
- Published as a private artifact: https://claude.ai/artifact/WGfFqKFmAC1PT313YCu7ji

**3. Grad-CAM**: `model/src/gradcam_feet.py`, output in `model/checkpoints_research/gradcam/`
- Final model on its 34 inner-val subjects (feet only).
- Attention share ÷ area share:
  - Forefoot 1.6 (control) / 1.5 (DM).
  - Arches 1.1–1.25.
  - Toes 0.75–0.9.
  - Heel 0.2.
- In diabetic feet the model attends to the warm forefoot/mid-foot band, matching the D1 regional pattern. Caveat: Grad-CAM shows only evidence *for* diabetic, so control maps are weak.

**2b. Hand-crafted angiosome features**: `model/src/feature_baseline.py`
- Same folds as entry 8.
- Thermal features (means, |L−R|, region − whole-foot): logistic regression AUC 0.872 ± 0.121, gradient boosting 0.847.
- Adding TCI changes nothing.
- Age alone: 0.991.
- **BMI leak check:** 27 D1 diabetics have no BMI. `hybrid_build` filled it from the class-matched NHANES person. The effect is negligible: BMI-only AUC 0.788 with the filled values vs 0.798 with real values (median-imputed). Feet-only results are unaffected.

**Age-residual method corrected**
- The linear residual used in entries 7–8 leaves nonlinear age information behind: age-only still scored 0.81.
- Replaced with a cubic-spline residual (`feature_baseline.age_residual`). Age-only now scores 0.43, about chance.
- Corrected "AUC beyond age" values:
  - CNN real+syn: **0.54** (was reported as 0.58).
  - CNN real-only: 0.54.
  - ResNet-18: 0.64.
  - Hand-crafted features: 0.45–0.57.
- **Conclusion:** on D1, little thermal signal can be shown beyond age. This is the main limitation for the report.

**5. Bootstrap CIs**: `model/src/bootstrap_ci.py`
- Stratified resampling of subjects within each fold. It keeps each fold's model and threshold, so it does not include training variability.
- Main model, feet only: AUC 0.960 [0.921–0.988], sens 0.91 [0.86–0.96], spec 0.83 [0.75–0.92].
- Feet + clinical: 0.986 [0.965–1.000].

**1b. Generator ablation**: `dataset_builder/ablate_feet.py` + `thermal_gen.ABLATE`, data in `dataset_builder/data/ablation/` (1.5 GB)
- 5 variants × 1,000 feet-only synthetic subjects, all from the same NHANES rows. Same CV folds as entry 8.

| synthetic data | fold AUC | pooled AUC | beyond age |
|---|---|---|---|
| none (real only) | 0.941 ± 0.068 | 0.744 | 0.535 |
| feet: full generator | **0.978 ± 0.036** | 0.938 | 0.509 |
| feet: no regional pattern | 0.972 ± 0.035 | 0.935 | 0.649 |
| feet: no asymmetry difference | 0.958 ± 0.064 | 0.904 | 0.483 |
| feet: no diabetes signal at all | 0.956 ± 0.067 | 0.917 | 0.533 |
| main set (4 sites) | 0.960 ± 0.043 | 0.961 | 0.542 |

- **Reading:**
  - Most of the benefit comes from having *more thermal foot images*, which works as regularisation: synthetic feet with no class signal still raise pooled AUC from 0.74 to 0.92.
  - The literature/D1-calibrated effects add a small gain on top (+0.022 vs no signal: better in 2 of 10 folds, worse in 1), mostly from the asymmetry difference (−0.019 when removed). The regional pattern adds almost nothing (−0.005).
  - None of these differences is beyond fold noise.
- `no_mean` is nearly a null ablation anyway: the JMIR diabetic mean shift is +0.1 °C, cancelled by BMI cooling.

**Not finished:** Claude Code stopped the queue (`model/run_experiments.sh`) during `gen_no_mean` because system RAM was low (~1.7 GB free of 16 GB; browser + WSL). Still to run: `gen_no_mean`, `adv_age` (2a, age-adversarial image embedding: code ready in `cv_multisite.py --adv-age`), `nsyn_100/250/500` (1a). The script is resumable and skips finished runs.

**Other code changes**
- `multisite.py`: `backbone` option; per-row `image_root`.
- `cv_multisite.py`: `--backbone`, `--syn-csv`, `--n-syn`, `--adv-age`.

## 11. 2026-11-26 · All seven research items completed
User asked to do all 7 research items. Everything uses the same 67-subject real D1 evaluation pool and the same 2×5 folds as entry 8. CIs come from `model/checkpoints_research/bootstrap_ci.md` (all runs, B = 1,000).

**Queue incident:** the "killed" first queue (entry 10) had only lost its shell wrapper. Its Python children kept running (`gen_no_mean`, `adv_age`, `nsyn_100/250/500`) alongside the new queue for about 20 minutes, which is the likely cause of the RAM pressure. It then crashed when `run_experiments.sh` was rewritten under it. Every run wrote to its own folder, so all results are valid. Lesson: check for leftover `cv_multisite` processes before starting a queue.

**Reproducibility:** `main_calib` is the main configuration retrained from scratch: 0.956 [0.914–0.990] vs entry 8's 0.960. Run-to-run difference is about 0.004.

**1. Generator** (feet-only AUC [95% CI])
- Ablation, 1,000 feet-only synthetic subjects each:

| synthetic data | AUC [95% CI] |
|---|---|
| full generator | 0.978 [0.943–1.000] |
| no severity grading | 0.977 [0.947–1.000] |
| no regional pattern | 0.972 [0.942–0.997] |
| no mean shift | 0.968 [0.932–0.994] |
| no asymmetry difference | 0.958 [0.912–0.990] |
| no signal at all | 0.956 [0.912–0.987] |
| real only | 0.941 [0.894–0.979] |

- Amount sweep, feet-only full generator:

| synthetic subjects | AUC |
|---|---|
| 0 | 0.941 |
| 250 | 0.976 |
| 500 | 0.948 |
| 1,000 | 0.958 |
| 2,000 | 0.953 |

- Amount sweep, main 4-site set:

| synthetic subjects | AUC |
|---|---|
| 100 | 0.837 |
| 250 | 0.858 |
| 500 | 0.949 |
| 1,000 | 0.960 |

  Confound: with fixed epochs, small sets also mean fewer training steps.
- **Conclusion:** synthetic feet help mainly as extra realistic training images (stability: pooled AUC 0.74 → 0.92 even without class signal). The calibrated effects add a small, non-significant gain, mostly from asymmetry. There is no gain beyond about 250 subjects. All CIs overlap.

**2. Age**
- **2a, age-adversarial training** (gradient-reversal age head on the image embedding, `--adv-age 1.0`):
  - Feet AUC falls to 0.853 [0.780–0.923] per fold (subject-averaged 0.70, vs 0.97).
  - Spearman correlation of score with age: 0.63 → 0.35.
  - AUC beyond age stays at chance (0.52).
- **2b, hand-crafted angiosome features** (entry 10): 0.872 [0.800–0.928], with specificity only 0.50.
- **Conclusion:** on D1 the image signal is mostly age-linked. Every model's AUC beyond age is 0.43–0.65 (spline residual). D1 cannot show thermal diabetes signal independent of age. This is the central limitation for the report.

**3. Grad-CAM:** entry 10. Forefoot/mid-foot attention, heel ignored.

**4. Calibration**: `model/src/calibration.py`, output in `checkpoints_research/calibration/`. Uses the `main_calib` run, which now saves `inner_val_predictions.csv`.

| score | ECE | Brier |
|---|---|---|
| raw output (overconfident, mean 0.89 vs prevalence 0.73) | 0.157 | 0.138 |
| threshold-shifted `risk_score` (`predict.py`) | **0.031** | 0.085 |
| Platt scaling fitted on each fold's inner-val | 0.041 | 0.085 |

- The `predict.py` score is already well calibrated, so no change is needed.
- Valid only at D1 prevalence (73% diabetic).
- Feet + tabular gives the same ranking.

**5. Bootstrap CIs:** all runs in `bootstrap_ci.md`. `bootstrap_ci.py` now skips foreign-format OOF files such as `checkpoints_cv_d1`.

**6. Camera robustness**: `model/src/robustness.py`, output in `checkpoints_research/robustness/`. Final model, 34 inner-val feet.
- **Temperature-level errors are tolerated:**
  - emissivity 0.94–0.99: ≤ 3% decisions flipped, AUC 0.93–0.94
  - room ±2 °C: ≤ 6%
  - calibration offset ±0.5 °C: ≤ 6%
  - ±1 °C offset or +4 °C room: 12%
- **Noise and geometry are not:**
  - sensor noise σ 0.05 °C: 12% flipped; 0.1 °C: 18% (AUC 0.83); 0.5 °C: 47%
  - scale ×0.8–1.2: 9–21%
  - rotation ±5–15°: 9–18%
- *Why:* D1 maps are smooth, and training augmentation was only horizontal flips + a global offset.
- **Recommendations:**
  - Use a fixed photo protocol (distance, alignment).
  - Add noise/rotation/scale augmentation if the model is retrained.

**7. Own patients**: `model/src/own_patients.py`, labels in `dataset_builder/data/own_site_labels.csv`, output in `checkpoints_research/own_patients/`
- Site labels were assigned by Claude from previews (same order for all patients: 2 hands, face, tongue, 2 feet). OWN0002/00 is an empty frame and is excluded. **The user should confirm the labels.**
- **Feet are invalid:**
  - The photos are single angled soles with warm clothing touching the foot.
  - Masking fails even with a two-stage Otsu threshold.
  - Fixed along the way: an interpolation bug that put −100 °C edge values into the composite.
- **Hands + face + tongue together** (image only; no age/BMI was recorded):
  - The diabetic OWN0002 scores highest, 0.89.
  - Controls score 0.45–0.86, and 3 of 4 are above 0.5.
  - Anecdotal (1 diabetic). These sites are synthetic-trained.

**Infographic:** Figure 4 callout updated to "age removed 0.47–0.54 (chance)" plus the adversarial result. Republished as v2.

**Open items:**
1. Report write-up with these results. Main message: an honest pipeline and a missing-photo architecture; D1 performance is high but age-confounded.
2. Optional: retrain with noise/rotation/scale augmentation (item 6).
3. User to confirm the own-photo site labels.

## 12. 2026-11-26 · Clean-up, literature on better models, single-foot models
**User constraint:** in practice the feet are photographed **one at a time**. The current feet input is a two-foot composite, so the feet branch has to accept single-foot images.

**Clean-up**
- Added a top-level `README.md`: results, limitation, folder map, environment, reproduce commands, predict usage.
- Labelled `model/checkpoints/README_LEAKED.md`. The folder is not deleted: the mid-semester figures came from it and `train.py`/`evaluate.py` default to it.
- Deleted `dataset_builder/data/ablation/` (2.4 GB; `ablate_feet.py` regenerates it with the same seed).
- Moved the root logs to `model/logs/`.
- Fixed the stale result line in `dataset_builder/README.md`.

**Literature (D1 comparators and model ideas)**
- Khandakar et al. 2021, Comput Biol Med 137:104838, same D1 control-vs-DM task:
  - Hand-crafted features + AdaBoost: F1 97%. MobileNetV2: F1 ≈ 95%.
  - Two-foot input beat single-foot.
  - The validation design could not be confirmed from the abstracts.
- Other D1 work:
  - Cruz-Vega et al. 2020 (DFTNet) and the TCI Sensors 2022 paper do TCI risk classes (a different task).
  - Panamonta et al. 2025 (JDST): 72% accuracy, ulcer-risk grading, 5-fold CV.
  - Hybrid ORB + DNN features (Diagnostics 2025).
  - Small ViT, Complutense (Appl Sci 2025, 15:5886).
- None of these papers discusses D1's age confound.
- No published test of foundation models (DINOv2) on thermograms. On radiology, DINOv2 linear probes are competitive on small data (arXiv 2312.02366).

**Single-foot benchmark**: `model/src/single_foot_bench.py`, output in `checkpoints_research/single_foot/`. Frozen features, same 67-subject pool and folds.

| features → classifier | one foot | both feet (separate photos, mean + abs. L−R features) | beyond age [95% CI] |
|---|---|---|---|
| ImageNet MobileNetV3 frozen → PCA 32 → logreg | 0.947 ± 0.052 | 0.954 ± 0.063 | 0.672 [0.47–0.86] |
| hand-crafted → gradient boosting | 0.851 | 0.915 | 0.609 |
| hand-crafted → AdaBoost (Khandakar style) | 0.865 | 0.909 | 0.594 |
| hand-crafted → logreg | 0.823 | 0.898 | 0.628 [0.44–0.81] |

- DINOv2 was not run. Loading it via `torch.hub` (code from GitHub) was blocked by the permission classifier, so the user must approve it. The `--dinov2` flag is ready.

**Fine-tuned single-foot CNN with robustness augmentation**: `model/src/cv_single_foot.py`, output in `checkpoints_research/single_foot_cnn/`
- Setup: MobileNetV3-S, ImageNet init, one foot per image.
- Augmentation: mirror, rotation ±12° (p 0.7), scale 0.85–1.15 (p 0.7), noise σ 0–0.15 °C, offset ±0.5 °C.
- **First run artifact:** perturbed test images scored *higher* than clean ones (0.95 vs 0.81). Cause: rotation/scale interpolation strips the cool foot rim from augmented training images only. Fix: erode the mask by 2 px for every image and apply geometric augmentation with p = 0.7.
- **v2 results:**

| arm | one foot | both feet | AUC under noise 0.1 °C | rotate 5° | scale 1.1 |
|---|---|---|---|---|---|
| real only | **0.957 ± 0.058** | 0.956 ± 0.073 | 0.959 | 0.922 | 0.951 |
| real + 2,000 synthetic single feet | 0.926 ± 0.117 | 0.926 | 0.927 | 0.932 | 0.940 |

- Robustness is fixed: the old two-foot model dropped 0.933 → 0.831 under noise 0.1 °C. The new model does not drop (mean probability change ≈ 0.03).
- Synthetic single feet do not help here.
- Beyond age is ≈ 0.6 for every model, and all CIs include 0.5. As before, D1 cannot show signal beyond age.

**Conclusion:**
- For single-foot photos, the augmented single-foot CNN (real data) matches the old two-foot model on D1 (0.957 vs 0.960) and is robust to noise and framing.
- The frozen-feature + logreg model is an equally accurate, simpler alternative, but its robustness is untested.
- No "better" model beats the age ceiling on D1. Gains can only be in usability and robustness.

**Next (proposed, not done):**
1. Replace the two-foot "feet" input of the multi-site model with up to 2 single-foot images, using the augmented single-foot encoder, and retrain `checkpoints_final`.
2. DINOv2 test if the user approves the download.
3. Report.

## 13. 2026-11-26 · DINOv2, canvas bug fix, model v2 (single-foot input + augmentation for all sites), in progress
User asked: augmentation retrain for **all sites** (not feet only), plus a DINOv2 test. The feet constraint from entry 12 also applies: feet are photographed one at a time.

**DINOv2** (user approved the `torch.hub` download): `single_foot_bench.py --dinov2`
- ViT-S/14 frozen CLS → PCA 32 → logreg: one foot 0.946 ± 0.062, two feet 0.961 ± 0.059; beyond age 0.53 / 0.64.
- No gain over ImageNet MobileNet features (0.947 / 0.954) or hand-crafted features.

**Bug fixed: canvas edge values**
- `canvas()` / `foot_canvas()` / `site_map()` resized with a −1000 fill and kept values > −100, so bilinear edge pixels down to −95 °C survived.
- Now keep only values > 10 °C.
- This had corrupted the hand-crafted single-foot features. Corrected: one foot 0.929, two feet 0.961 (logreg); AdaBoost 0.917 / 0.944; gboost 0.911 / 0.952. Previously 0.82–0.90.
- Every family now lands at about 0.95–0.96 for two feet; beyond age is about 0.5–0.7, and all CIs include 0.5.
- CNN results were unaffected (the 2 px erosion removed those pixels).

**Model v2**: `model/src/multisite_v2.py`; `cv_multisite.py` / `train_final.py` take `--v2`
- Slots: `foot1`, `foot2` (single feet, any order, shared "feet" embedding), hands, face, tongue.
- When both feet are present, `pair = MLP(|h_foot1 − h_foot2|)` is added to the fused vector.
- GPU augmentation inside `forward()` while training, for every site:
  - mirror
  - rotation ±12° (p 0.7)
  - scale 0.85–1.15 (p 0.7)
  - noise U(0, 0.15) °C
  - offset ±0.5 °C
- Resampling is mask-renormalised (no rim artefact). `finalize()` erodes every image by 2 px, for train and test alike.
- Option `--no-syn-feet`: synthetic subjects give hands/face/tongue only.
- `cv_multisite.py --resume` keeps finished folds.

**v2 results** (all 1,000 synthetic subjects including their feet, 10 epochs): `checkpoints_cv_multisite_v2/`, `checkpoints_final_v2/`
- One foot 0.870 ± 0.136, two feet 0.902 ± 0.090, two feet + tabular 0.960, tabular 0.973.
- Worse than v1 (0.960). Same cause as entry 12: synthetic single feet hurt (2,000 synthetic vs 266 real feet).

**v2b** (`--no-syn-feet`, 15 epochs): `checkpoints_cv_multisite_v2b/`
- Claude Code stopped the run for low RAM after 7 of 10 folds. No orphaned processes were left.
- On those 7 folds:

| model | one foot | two feet | two feet + tab | tab only |
|---|---|---|---|---|
| v2 | 0.888 | 0.920 | 0.966 | 0.986 |
| **v2b** | **0.931** | **0.954** | **0.988** | 0.995 |

- v2b nearly matches v1 (0.960 two-foot composite) while accepting single-foot photos, with augmentation for all sites.

**Ready but not run** (waiting for the user's go-ahead after the memory kill):
1. `cv_multisite.py --v2 --no-syn-feet --epochs-syn 15 --resume --out checkpoints_cv_multisite_v2b` (3 folds)
2. `train_final.py --v2 --no-syn-feet --epochs-syn 15 --cv-report checkpoints_cv_multisite_v2b/cv_report.json --out checkpoints_final_v2b`
3. `robustness_all.py --v2-ckpt checkpoints_final_v2b`: v1 vs v2b, real D1 feet + 200 fresh synthetic subjects, all 4 sites.

**`predict.py`**
- `--feet` takes 1–2 single-foot photos, rotated upright automatically.
- The model version is detected from the checkpoint.
- Default checkpoint: `checkpoints_final_v2b` once it exists, otherwise v1 `checkpoints_final`. (Fixed so it never picks the weaker v2.)

### 13 (cont.) 2026-11-27 · v2b finished, made default
After the user freed memory: resumed the CV (3 missing folds), trained the final model, ran robustness. No memory kills.

**v2b cross-validated**: `checkpoints_cv_multisite_v2b/`, 95% CIs from `bootstrap_ci.py`

| inputs | AUC | sens | spec | beyond age |
|---|---|---|---|---|
| one foot | 0.918 [0.857–0.970] | 0.88 | 0.83 | 0.60 |
| two feet | 0.928 [0.877–0.968] | 0.91 | 0.80 | 0.57 |
| two feet + tabular | 0.968 [0.930–0.993] | 0.95 | 0.83 | 0.69 |
| tabular only | 0.987 [0.963–1.000] | 0.86 | 1.00 | 0.58 |

- Below v1 (0.960 feet, 0.986 + tabular), but the CIs overlap. One weak fold (0.70) pulls the mean down. The first 7 folds averaged 0.954.
- **Final**: `checkpoints_final_v2b/`. Thresholds: one foot 0.848, two feet 0.841, two feet + tab 0.853, tab 0.253. These are less extreme than v1's 0.98–0.99.

**Robustness, all sites**: `robustness_all.py`, output in `checkpoints_research/robustness_all/`. v1 vs v2b. Mean / worst share of decisions flipped across 9 perturbations.

| data / site | v1 flips (mean / worst) | v2b flips | v1 AUC clean | v2b AUC clean |
|---|---|---|---|---|
| real D1 feet (34) | 13.7% / 21% | **4.6% / 9%** | 0.933 | 0.862 |
| synthetic feet (200 fresh) | 5.1% / 14% | 3.8% / 8% | 0.994 | 0.636 (never trained on synthetic feet) |
| synthetic hands | 5.5% / 12% | 11.1% / 17% | 0.650 | **0.807** |
| synthetic face | 1.8% / 10% | 16.4% / 54% | 0.578 | 0.630 |
| synthetic tongue (no signal) | 17.9% / 46% | 13.1% / 20% | 0.449 | 0.505 |

- Real feet, noise 0.1 °C: v1 flips 21% (AUC 0.84); v2b flips 3% (AUC 0.88).
- Rotation and scale: v1 flips 12–21%; v2b flips 0–6%.
- The hands/face flips in v2b come from the +1 °C offset (face 54%) and room +4 °C (face 27%).
  - In the generator, the hand and face effects *are* absolute temperature shifts of ~0.6–1 °C, so a 1 °C calibration error looks like the disease signal. No model can be invariant to that without losing the signal.
  - Conclusion: hands and face need a calibrated camera and controlled room temperature. Feet (pattern-based) do not.
- v1's face/hand predictions barely move because v1 barely uses those sites (clean AUC 0.58 / 0.65).

**`predict.py` smoke test (v2b default)**
- One foot: OK. Two feet: OK. Two feet + clinical: OK. Hand only: labelled "unvalidated". Clinical only: OK.
- A raw own-patient FLIR foot photo goes through the upright/mask pipeline. Masking caveat as in entry 11.
- DM002 (diabetic, inner-val) with two feet + clinical: v2b risk 0.05 (missed); v1 gave 0.52. Single case.

**Docs**
- README: v2b is the default; results, reproduce commands, predict usage.
- Infographic v3: Figure 2 shows 1–2 single-foot inputs, augmentation, edge trim and the |h₁ − h₂| fusion (390-d). Figures 3–4 use v2b numbers.

**Decision:** v2b is the default because the photo protocol (single feet) requires it and it is much more robust on real feet. Its D1 feet AUC is ~0.03 lower than v1, within the CIs. v1 is kept for comparison.

**Open items:**
1. Report.
2. User to confirm own-photo labels.
3. Optional: reshoot own feet photos per protocol (one foot per photo, sole to camera, clothing clear).

## 14. 2026-11-27 · Project pushed to GitHub
- Private repo `AnshumSingla/Capstone`. Pushed on branch `full-project`, then fast-forwarded into **`main`** at the user's request (no PR).
- **Repo root moved:** `.git` moved from `data collection/` up to the project folder. Old files show as renames into `data collection/`; history is kept.
- Root `.gitignore` excludes:
  - venvs, node_modules, caches, `.claude/`
  - `**/.env`
  - `dataset_builder/data/*` except `own_site_labels.csv`
  - `model/data/`
  - the own-patient input figure (faces)
  - `_render.html`
- **Security:** `.env` (Kaggle API token) was committed before this session and is still in the history of `main`. It is untracked now. **Rotate the token.**
- `data collection/flir-mapper/flir_patients_local.csv` (patient names) was already tracked and stays tracked (private repo).
- Size about 51 MB; largest file 6 MB.

## 15. 2026-11-28 · Journal manuscript (Journal of Thermal Biology, Elsevier template)
User asked for a paper aimed at the Journal of Thermal Biology, in the Elsevier Overleaf template, written with the humanizer skill.
- New folder `paper/`: `main.tex` (elsarticle, author-year, line numbers), `references.bib`, `highlights.txt`, `README.md`, `figures/`, and `JTB_manuscript_overleaf.zip` to upload to Overleaf. It compiles locally with MiKTeX (24 pages; `lineno` was installed).
- Framing: a subject-level re-evaluation of D1. Leakage, age confound (age 0.989; beyond age 0.45–0.67), generator ablation, missing-site model, acquisition robustness. Thermal-physiology angle for JTB: regional pattern, asymmetry, emissivity/room/offset tolerance.
- New figures from `paper/figures/make_figures.py`: D1 regional pattern plus temperature/asymmetry vs age (Fig 3); v2b OOF risk vs age plus ROC vs age (Fig 4); v1 vs v2b flips (Fig 6). Figs 2 and 5 are crops of the existing infographic and Grad-CAM. The design diagram (Fig 1) is TikZ.
- New numbers computed: within-class correlation of age with mean plantar temperature r = −0.10 (controls), 0.03 (DM), pooled 0.37. Pooled threshold-shifted OOF AUC for v2b: one foot 0.931, two feet 0.931, + clinical 0.975. Spearman of risk with age 0.56.
- Own 5 patients left out of the paper (no ethics approval stated). Only public data are used.
- Open items: verify the bib entries marked VERIFY (Khandakar 2022 authors, Nagase 2011 authors, Anaya-Isaza 2022, Sivanandam 2012); fill in the corresponding-author e-mail; confirm CRediT roles, author order and the AI-use declaration; check the JTB Guide for Authors for limits.
- Same day, follow-ups: removed the line numbers from the manuscript (user request). Added Teunissen & Daanen 2011: the canthus is proposed as a core-temperature proxy, but its agreement with core temperature has been questioned. The user's note had claimed the opposite. Replaced the hand thumbnail in the infographic (`thumbs.json` "hands"; `figures/architecture/make_hand_thumb.py`) with a 4-finger + thumb hand, then rebuilt the infographic and paper Fig 2.
- **Generator bug found:** `thermal_gen.gen_hands` draws 5 fingers plus a thumb (6 digits). This affects every synthetic hand image. It is not fixed: fixing it means rebuilding the dataset and retraining v2b. Hands are synthetic-only, so no real-data result changes.

## 16. 2026-12-01 · Paper: title, numbered citations, foundation papers
- Title changed so it is not about age alone: "Multi-site infrared thermography for type 2 diabetes screening: subject-level deep learning evaluation, synthetic thermograms and a missing-site model".
- Citation style changed to numbered: `elsarticle` option `number,sort&compress` and `elsarticle-num`. Every `\citet`/`\citealp` was rewritten as `[n]`; the reference list is in order of first citation.
- Removed the affiliation label: all authors share one affiliation, so the superscript "a" is gone.
- The abstract sentence and highlight about decision flips were rewritten in plain words (0.1 °C noise changed 21% of decisions for v1 and 3% for v2b).
- Foundation papers the user supplied are now cited:
  - Thirunavukkarasu 2024 (Sci Rep, tongue thermal+visible fusion, age- and sex-matched 80+80, VGG16 94%). Its bib entry existed but was uncited.
  - Wu 2025 (IJIST e70100, facial thermography glucose, MobileNetV3 + NRBO-SVM). New bib entry.
- PDF rebuilt (25 pages) and `JTB_manuscript_overleaf.zip` regenerated.
- Preprocessing question: the pipeline already masks, crops, uprights, resamples, standardises (T−30)/4, erodes the rim and augments. Options not yet tested: per-foot mean subtraction (relative maps), denoising. CLAHE/histogram equalisation is not advised on temperature maps.

## 17. 2026-12-01 · Web app + ESP32, objectives 2–3 (GLCM, SVM vs NRBO-SVM, fusion, glucose, SHAP/LIME)
User restated the original four objectives and asked to finish what was left.

**Objective 4: web + mobile clinical interface (`webapp/`)**
- `server.py`: stdlib HTTP server, no new dependencies. It wraps `predict.run_predict` (predict.py refactored; the CLI is unchanged).
  - API: `/api/predict`, `/api/samples` (D1 demo subjects; the 34 inner-val subjects are flagged "held out" using the same split as `train_final.py`), `/api/runs` + `/api/runs.csv`, `/api/esp32?host=` (LAN-only proxy).
  - Flags: `--lan` for phones; `--cert/--key` for HTTPS, which Web Bluetooth on a phone needs.
- `index.html`: single page with New test / Results / History views.
  - New test: 5 image slots (feet = validated, others = synthetic-trained), session fields (patient ID, operator, notes), and clinical fields from ESP32 over BLE (Web Bluetooth) or WiFi.
  - Results: risk gauge, validated operating point with its CV AUC/sens/spec, the images as the model saw them, attention, and D1 ground truth.
  - Checked with Playwright at desktop and 390-px mobile widths, no console errors. A non-radiometric JPG gives a clear error.
- `esp32/t2d_clinical/t2d_clinical.ino`: BLE GATT (read + notify) plus a WiFi `/clinical` JSON endpoint and `/set`; falls back to an access point; mDNS `t2d-esp32.local`.
  - Sensors: DHT22 (room temp/RH), HC-SR04 (distance), optional HX711 (weight); age/sex/height via Serial or `/set`.
  - `DEMO_MODE` simulates missing sensors. **Not compiled here** (no arduino-cli); needs the Huge APP partition.
- Run history is in `webapp/runs/` (gitignored).

**Objectives 2–3 (`model/src/site_features.py`, `site_models.py`)**
- Features per site:
  - first-order stats (8) + GLCM (7 properties × d = 1, 2, 4, 32 levels, ROI only; own numpy implementation, sanity-checked)
  - frozen MobileNetV3 features (576)
  - feet use mean + |L−R|
- Experiments:
  - A: real D1 feet, 167 subjects, 10-fold × 3.
  - B: synthetic single site vs early fusion, 10-fold.
  - C: glucose SVR vs NRBO-SVR + Clarke Error Grid (synthetic only).
  - D: SHAP (kernel) + LIME.
- NRBO implemented from Sowmya et al. 2024 (NRSR + TAO).
- Quick-run signals:
  - SHAP on real feet ranks age, then sex, then BMI first, which is consistent with the age confound.
  - Synthetic fusion beats the best single site with stat+GLCM; with CNN features, fusion is below feet alone.
- shap 0.51 and lime were installed in `data collection/.venv`.
- Paper (same day):
  - Accuracy and balanced accuracy added to Table 2, computed from the OOF predictions. v2b: one foot 86.6/85.5, two feet 88.1/85.7, + clinical 91.8/89.1, clinical only 89.6/92.9. v1 feet 88.8/87.0, + clinical 93.3/92.0; v1 real-only 85.1/84.5. The all-diabetic baseline is 73.1%.
  - The accuracy sentences in Results, the Discussion (leaky 90%) and the Abstract now give these figures.
  - New paragraph in Discussion, "Implications for image acquisition": the ESP32 acquisition-condition logger plus the web interface. It is stated as built after the analyses, not used for any data, and making no accuracy claim; emissivity is fixed at 0.98 and not measured. 26 pages; zip rebuilt.
- **Full site_models run done** (`model/checkpoints_research/site_features/results/`: report.md, results.json, clarke_*.png, shap_*.png, lime_real_feet.png).
  - **A. Real feet**, 167 subjects, 10-fold × 3; SVM grid / NRBO; beyond-age figures are for the image-only feature sets.
    - stat+GLCM: 0.934 / 0.938, beyond age 0.62–0.63
    - CNN: 0.958 / 0.958
    - stat+GLCM+CNN: 0.955 / 0.956, beyond age 0.64–0.65
    - + clinical: 0.966 / 0.962
    - clinical only: 0.974 / 0.976
    - NRBO is no better than the 16-point grid and costs ~8× the evaluations.
  - **B. Synthetic.** Single sites: feet 0.97, hands 0.85 (GLCM) / 0.69 (CNN), face 0.65, tongue ~0.5 (no effect, as designed).
    - Fusion gain over feet is +0.010 with stat+GLCM (CI excludes 0).
    - With CNN features fusion is *worse* than feet alone (−0.01 to −0.04): the extra PCA blocks add noise.
    - With stat+GLCM+CNN and NRBO the gain is ≈ 0 (CI includes 0).
  - **C. Glucose, synthetic.**
    - Face only: r ≈ 0, MAE equal to predicting the mean (34 mg/dL), yet Clarke A+B is 95%. **Clarke A+B is uninformative here** because most values are 80–150 mg/dL.
    - Fused all sites, NRBO-SVR: MAE 25.2, RMSE 39.1, MARD 18.7%, r 0.64, Clarke A 63.5% / A+B 97.4%. Grid SVR: MAE 26.8.
  - **D. SHAP on real feet:** age 0.445 ≫ sex 0.128 > temperature stats; BMI ranks 8th. Synthetic fused attribution: feet 71%, hands 24%, face 3%, tongue 2%.
- **Paper: objectives 2–3 added** (no website content added; the earlier logger paragraph remains).
  - New Methods §"Texture features, support vector machines and multi-site fusion".
  - New Results §"Texture features, NRBO-tuned SVMs and multi-site fusion" with Table `tab:svm` (real feet SVM grid vs NRBO; synthetic per-site vs fused), plus Fig `fig:shap` (`fig7_shap.png`) and Fig `fig:clarke` (`fig8_clarke.png`), both from `paper/figures/make_fig7.py`.
  - New Discussion §"Feature-based classifiers and multi-site fusion", which includes the warning that Clarke A+B alone is misleading.
  - Also: aim (v), an Abstract sentence and a Conclusions sentence.
  - 6 refs verified on Crossref: Haralick 1973, Cortes & Vapnik 1995, Sowmya 2024, Clarke 1987, Ribeiro 2016, plus Lundberg 2017 (NeurIPS, no DOI).
  - 30 pages; zip rebuilt.
- **Web app: only validated inputs by default.**
  - The page shows only Foot 1 / Foot 2. A "Show research sites" toggle (remembered in localStorage; `--research-sites` turns it on by default) brings back hands/face/tongue, with a research-mode banner and an "Unvalidated: includes synthetic-trained sites" result label.
  - The server rejects hands/face/tongue unless the request comes from research mode. It rejects partial clinical data (age without BMI, etc.) and any operating point that is not validated.
  - Fields are marked "optional" or "needed for clinical".
  - Adding the "one_foot+tabular" operating point: `cv_multisite.py` INPUTS extended; CV is re-running into `checkpoints_cv_multisite_v2c`.
  - `src/add_operating_point.py` will write the Youden threshold (34 inner-val subjects) and the CV performance into the v2b meta. It keeps `best.pt.bak_before_one_foot_tabular`, and the weights are unchanged.
  - `predict.py` already maps one foot + clinical to that key.
- **one_foot+tabular operating point added.**
  - CV v2c (same protocol, re-run): one foot 0.921, **one foot + clinical 0.984 ± 0.042 (sens 0.92 / spec 0.89)**, two feet 0.934, two feet + clinical 0.985, clinical 0.987. This matches v2b within run-to-run noise; v2b reported two feet + clinical as 0.968.
  - Threshold 0.318 (Youden J on the final model's 34 inner-val subjects) written to the `checkpoints_final_v2b` meta; backup `best.pt.bak_before_one_foot_tabular`.
  - Web app and `predict.py` now return a validated result for one foot + clinical. Every default-mode input is now validated.

## 18. 2026-12-01 · Supervisor's formatting comments on the paper
- New title (short, no commas, names the framework): "An attention-based missing-site deep learning framework for thermographic screening of type 2 diabetes".
- Author spelling corrected: Simranjit Kaur (author list and CRediT).
- The JTB Guide for Authors blocks automated fetching (403). A web search confirmed: abstract ≤ 250 words, 1–7 keywords, 3–5 highlights of ≤ 85 characters each in a separate file.
  - Abstract rewritten to 231 words; it now leads with the proposed framework.
  - Keywords (6) and highlights (76–81 characters) were already compliant.
- All figure captions shortened; table captions trimmed to their definitions.
- The Introduction now states the proposed framework and "five questions".
- Added the Elsevier "Declaration of generative AI and AI-assisted technologies in the writing process" (Claude, for analysis code and language editing). **Authors must confirm the wording.**
- 30 pages; zip rebuilt. Pre-edit copy kept in the session scratchpad only.

## 19. 2026-12-01 · Pushed everything to GitHub
- Commit d02e777 on main: paper/, webapp/, site_features/site_models, CV v2c, updated final v2b checkpoint, figures, LaTeX report template.
- LaTeX build artifacts (paper/*.aux, .bbl, .blg, .log, .out, .spl) are now in .gitignore. webapp/runs and webapp/certs remain ignored.

## 20. 2026-12-01 · Added Dr. Madhu Gupta as an author
- Added Madhu Gupta as the seventh (last) author, with a second affiliation: Department of Community Medicine and School of Public Health, PGIMER, Chandigarh 160012.
- The author list now uses elsarticle affiliation labels (`tiet`, `pgi`).
- CRediT entry added as "Validation, Writing – review & editing". **Her actual roles still need confirming.**
- Paper compiles cleanly; Overleaf zip updated (main.tex, main.bbl).

## 21. 2026-12-01 · Removed two authors
- Removed Shubham Goyal and Akshat Sarin from the paper: author list and CRediT statement.
- Authors are now Anshum Singla, Preet Kanwar Singh, Simranjit Kaur, Harpreet Singh and Madhu Gupta.
- Paper compiles cleanly; Overleaf zip updated.

## 22. 2026-12-01 · CRediT roles updated
- Preet Kanwar Singh: changed to "Resources (hardware device), Writing – review & editing" (built the hardware device; reviewed the paper).
- Dr. Harpreet Singh and Dr. Simranjit Kaur are the project mentors. Both already have the Supervision role; no change.

## 23. 2026-12-01 · Corresponding author email filled in
- Replaced the `[corresponding author e-mail]` placeholder with Anshum's work Gmail. Only the corresponding author's email is printed, as Elsevier requires.

## 24. 2026-12-01 · Real thermograms in the architecture figure (Fig. 2)
- Fig. 2 now shows real FLIR photos of one volunteer (FLIR0074 hand, FLIR0077 tongue, FLIR0078/79 feet) in place of the synthetic thumbnails.
- The face is now the "missing" example lane; tongue moved to lane 3. Reason: the face photo is identifiable and would need publication consent; tight foot, hand and tongue crops are not identifiable.
- New `figures/architecture/make_real_thumbs.py`:
  - Converts the photos to °C and masks out the background (feet: superellipse plus a hot cut to drop the legs; tongue: U-shaped mask that excludes lips and beard).
  - Renders them in inferno with no FLIR overlay.
  - Takes the source folder as an argument, so the volunteer's name never reaches the figure or the repo.
- Synthetic thumbnails kept in `thumbs_synthetic.json`; old render in `_fig2_model_before_real_photos.png` (ignored by git).
- Template: hands/tongue cards say "trained on synthetic"; heading is "face photo missing".
- Paper:
  - Caption updated (face missing, real volunteer photos, hand and tongue branches trained on synthetic data).
  - Ethics statement now mentions the volunteer images. **Consent wording is a bracketed placeholder to confirm.**
- Paper compiles; zip updated (main.tex, main.bbl, figures/fig2_model.png).

## 25. 2026-12-01 · Added Sanjay Kumar Bhadada; Harpreet Singh co-corresponding
- New last author: Sanjay Kumar Bhadada, Department of Endocrinology, PGIMER, Chandigarh (affiliation label `pgiendo`).
  - CRediT entry "Validation, Writing – review & editing". **Roles still need confirming.**
- Dr. Harpreet Singh is now a corresponding author alongside Anshum (harpreet.s@thapar.edu); the footnote reads "Corresponding authors."
- Author order: Singla, Preet Kanwar Singh, Simranjit Kaur, Harpreet Singh, Madhu Gupta, Sanjay Kumar Bhadada.
- Paper compiles; zip updated.

## 26. 2026-12-01 · Harpreet Singh is the sole corresponding author
- Anshum is no longer a corresponding author: the asterisk and email were removed. Anshum stays first author.
- Footnote now reads "Corresponding author. Email address: harpreet.s@thapar.edu (Harpreet Singh)".

## 27. 2026-12-02 · CRediT statement refined
- Sanjay Kumar Bhadada: Validation (endocrinology domain expertise), Writing – review & editing.
- Madhu Gupta: Validation (community medicine and healthcare expertise), Writing – review & editing.
- Others refined within the 14 CRediT roles:
  - Anshum: + Investigation, Validation.
  - Preet: "thermal imaging hardware device".
  - Simranjit: + Methodology.
  - Harpreet: + Project administration.
- Placeholder "confirm roles" comments removed.

## 28. 2026-12-02 · CRediT for the PGIMER authors
- Madhu Gupta and Sanjay Kumar Bhadada now list "Validation" only. The bracketed expertise and "Writing – review & editing" were removed.
