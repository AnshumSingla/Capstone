# Thermal imaging for type 2 diabetes screening (Capstone CPG84)

A model that scores type 2 diabetes risk from FLIR thermal photos of the **feet, hands, face and tongue**,
with optional clinical data (age, BMI, sex, room conditions). It accepts **any subset** of photos.
Research prototype, not for clinical use.

Full history and every number with its context: [`PROJECT_LOG.md`](PROJECT_LOG.md). Architecture infographic:
[`figures/architecture/`](figures/architecture/).

## Headline results (real patients, D1 Plantar Thermogram DB)

67 real subjects never used to tune the generator, 2 × 5-fold subject-level cross-validation, 95 % bootstrap CI.

**Default model: v2b** (`model/checkpoints_final_v2b/`). Feet are photographed one at a time (1–2 single-foot photos);
every site is trained with mirror / rotation / scale / noise / offset augmentation.

| inputs | AUC | sensitivity | specificity |
|---|---|---|---|
| one foot photo | 0.918 [0.86–0.97] | 0.88 | 0.83 |
| both feet (2 photos) | 0.928 [0.88–0.97] | 0.91 | 0.80 |
| both feet + clinical | 0.968 [0.93–0.99] | 0.95 | 0.83 |
| clinical only | 0.987 [0.96–1.00] | 0.86 | 1.00 |

v1 (`checkpoints_final/`, one two-foot image) scored 0.960 [0.92–0.99] on feet and 0.986 with clinical data. The CIs
overlap. v1 cannot take single-foot photos, and it is far less robust: on real feet with 0.1 °C sensor noise, 21 % of
v1's decisions flip vs 3 % for v2b (`checkpoints_research/robustness_all/`).

**Read with the main limitation:** in D1 the controls are ~28 years younger than the diabetics. Age alone gives AUC 0.99;
the feet score after removing age is at chance (0.47–0.54), and training the image features to ignore age drops AUC
to ~0.70–0.85. D1 cannot show a thermal diabetes signal independent of age (PROJECT_LOG entries 10–11).
Hands, face and tongue have **no real data**: they are trained on literature-calibrated synthetic images only.
The glucose output is not validated.

## Folders

| folder | what it holds |
|---|---|
| `dataset_builder/` | builds the dataset: public data download/parse, parametric thermal generator, hybrid real rows, splits, validation ([README](dataset_builder/README.md)) |
| `dataset_builder/data/unified/` | the built dataset: `patients.csv` + per-subject °C maps (1,172 subjects) |
| `dataset_builder/data/public/` | NHANES, PhysioNet D3, D1 plantar database |
| `dataset_builder/data/own_site_labels.csv` | body site per photo of our 5 own patients (labelled from previews, to be confirmed) |
| `model/src/` | model, training, evaluation and research scripts (below) |
| `model/checkpoints_final_v2b/` | **the model to use** (v2b): `best.pt` + `meta.json` (thresholds, expected performance) |
| `model/checkpoints_cv_multisite_v2b/` | its cross-validated evaluation |
| `model/checkpoints_final/`, `model/checkpoints_cv_multisite/` | v1 (two-foot image input), kept for comparison |
| `model/checkpoints_final_v2/` | v2 trained with synthetic feet: weaker on real feet (0.90), superseded by v2b |
| `model/checkpoints_ablation/` | backbone / epoch comparison (`effb0_ep10_b8` is incomplete: 2 of 10 folds) |
| `model/checkpoints_research/` | research experiments: generator ablation, amount sweep, age-adversarial, Grad-CAM, calibration, robustness, own patients, `bootstrap_ci.md` |
| `model/checkpoints/` | **leaked first model, do not report** (see its `README_LEAKED.md`) |
| `model/checkpoints_multisite*/` | earlier single-split multi-site models (superseded by `checkpoints_final`) |
| `model/logs/` | console logs of long runs |
| `figures/architecture/` | infographic (`architecture.html`) and report PNGs; `build.py` regenerates them |
| `flir-mapper/`, `data collection/` | FLIR radiometric decoder, data logger, literature/dataset registry, author email drafts |
| `Documents/` | mid-semester report and slides |

## Environment

Python 3.11 venv at `data collection/.venv` (torch 2.5.1 + CUDA, RTX 3050 6 GB). The system Python has no torch.

```
"data collection/.venv/Scripts/python.exe" <script>
```

On this PC use `--workers 0` for training: DataLoader worker processes hit Windows error 1455 (page file too small).

## Reproduce

```bash
# 1. dataset (dataset_builder/README.md for details)
cd dataset_builder
python fetch_public.py --all            # D1 zip must be placed manually (IEEE DataPort login)
python build_dataset.py --n-synthetic 0 --real-train-frac 0.6
python calibrate_feet.py
python build_dataset.py --n-synthetic 1000 --real-train-frac 0.6
python validate.py

# 2. main evaluation and final model (v2b: single-foot input, augmentation, feet learned from real D1 only)
cd ../model
python src/cv_multisite.py --v2 --no-syn-feet --epochs-syn 15 --repeats 2 --folds 5 --workers 0 --out checkpoints_cv_multisite_v2b
python src/train_final.py --v2 --no-syn-feet --epochs-syn 15 --workers 0 --cv-report checkpoints_cv_multisite_v2b/cv_report.json --out checkpoints_final_v2b
# (v1: same two commands without --v2/--no-syn-feet/--epochs-syn and with the default --out)

# 3. research experiments (resumable queue; generator ablation needs the ablation sets first)
python ../dataset_builder/ablate_feet.py --n 1000                  # data/ablation/<variant>/ (regenerable, ~1.5 GB)
python ../dataset_builder/ablate_feet.py --variants full --n 2000 --suffix _n2000
./run_experiments.sh
python src/feature_baseline.py      # hand-crafted angiosome features, same folds
python src/gradcam_feet.py          # what the model looks at
python src/calibration.py           # needs checkpoints_research/main_calib
python src/robustness.py            # emissivity / room / offset / noise / distance / rotation
python src/own_patients.py          # our 5 FLIR patients (feet photos currently unusable)
python src/single_foot_bench.py --dinov2   # frozen features (hand-made, ImageNet, DINOv2) on single feet
python src/cv_single_foot.py        # standalone augmented single-foot CNN
python src/robustness_all.py        # v1 vs v2b robustness, real feet + fresh synthetic subjects, all sites
python src/bootstrap_ci.py          # 95 % CIs for every run

# 4. figures
cd ../figures/architecture && python build.py
```

## Predict for one patient

```bash
cd model
python src/predict.py --feet left.jpg right.jpg --hands hand.jpg --age 52 --bmi 27 --sex M
python src/predict.py --feet left.jpg             # one foot photo is enough
python src/predict.py --hands hand.jpg            # any single photo works
python src/predict.py --age 60 --bmi 31 --sex F   # no photos: clinical only
```

Foot photos: one foot per photo, sole facing the camera; the foot is masked and rotated upright automatically
(warm clothing touching the foot breaks the mask, so keep it clear). The output gives a `risk_score` (0.5 = the validated threshold; calibrated at D1 prevalence), the operating point used
and its cross-validated performance, the sites used and missing, and the attention weight of each photo. Combinations
without real-patient validation are labelled as such.

## Web app (showcase + clinical interface)

```bash
"data collection/.venv/Scripts/python.exe" webapp/server.py        # http://localhost:8000 (Chrome/Edge)
"data collection/.venv/Scripts/python.exe" webapp/server.py --lan  # also reachable from a phone on the same WiFi
```

The site is a single page with three views:
- **New test**: upload images or pick a D1 demo subject; clinical data typed in or read from the ESP32 (Bluetooth LE or WiFi).
- **Results**: risk gauge, validated performance, and the images as the model saw them.
- **History**: past runs with patient ID and notes, plus CSV export.

ESP32 firmware: `webapp/esp32/t2d_clinical/`. See `webapp/README.md` for wiring and setup.

## Scripts in `model/src/`

| script | purpose |
|---|---|
| `multisite_v2.py` | **v2 model**: foot1/foot2 single-foot slots + L/R difference, GPU augmentation for all sites, edge trim |
| `multisite.py` | v1 model (shared encoder, site embeddings, masked attention, tabular branch, three heads), dataset, modality dropout |
| `cv_multisite.py` | cross-validated real-data evaluation; options for backbone, synthetic set/amount, age-adversarial loss |
| `train_final.py` | trains the deployable model with the validated procedure |
| `predict.py` | prediction from any subset of FLIR `.jpg` / `.npy` photos |
| `feature_baseline.py` | logistic regression / gradient boosting on D1 angiosome temperatures; `age_residual()` |
| `bootstrap_ci.py`, `calibration.py`, `gradcam_feet.py`, `robustness.py`, `own_patients.py` | research analyses (PROJECT_LOG entries 10–11) |
| `single_foot_bench.py`, `cv_single_foot.py`, `robustness_all.py` | single-foot model comparison and v1-vs-v2 robustness (entries 12–13) |
| `cv_d1.py` | first honest feet-only baseline (entry 7) |
| `train.py`, `evaluate.py`, `model.py`, `dataset.py` | first DS-001 model (leaked split, kept for history) |
