# Dataset builder: real public data + literature-calibrated synthetic thermograms

No public dataset has multi-site thermal images (feet, hands, face, tongue) together with glucose/HbA1c
(search log: `../data collection/dataset_registry_v2.md`). This folder builds one from three kinds of subject:

| source | images | clinical values | split |
|---|---|---|---|
| `synthetic` | parametric temperature maps (°C), all 4 sites | NHANES 2017–20 adults, smoothed bootstrap per class | train only |
| `hybrid` | **real** feet: D1 temperatures (`feet_L/R.npy` + 240×320 composite `feet.npy`); DS-001 palette PNGs if D1 is absent | real D1 age/sex/BMI; glucose/HbA1c from the closest NHANES person of the same class (not the person's own) | val / test |
| `real_own` | our FLIR E96 photos decoded to °C (site per photo not labelled yet) | our logger CSV | holdout |

## Run

```
pip install -r requirements.txt
python fetch_public.py --all                                         # NHANES, PhysioNet, DS-001 index, D1 parse
python build_dataset.py --n-synthetic 0 --real-train-frac 0.6        # 1. fix the real-subject split
python calibrate_feet.py                                             # 2. foot pattern from D1 TRAIN subjects only
python build_dataset.py --n-synthetic 1000 --real-train-frac 0.6     # 3. full build (same seed -> same split)
python validate.py                     # writes data/unified/validation_report.md, exit code 1 on failure
python loader.py                       # quick load check
```

D1 (Plantar Thermogram Database, real per-pixel temperatures) needs a free IEEE DataPort login. Put the zip in
`data/public/d1_plantar/`, then run `python fetch_public.py --d1`. Already done on 19 Nov 2026 with `ThermoDataBase.zip`:
167 subjects, parsed and verified against the spreadsheet. Results and history: see `../PROJECT_LOG.md` and `../README.md` (v0.1 gave AUC 0.660 train-synthetic → test-real; v0.2 gave 0.833)
.

Useful flags: `--sites feet,face`, `--ratio 0.3`, `--real-train-frac 0.6` (let real feet into train),
`--allow-synthetic-eval` (smoke tests only), `--no-hybrid`, `--no-own`, `--no-previews`.

## How the synthetic images are made (`thermal_gen.py`)

For each patient, the generator builds a body-part mask (feet use real DS-001 plantar outlines). It adds a baseline
temperature (literature mean, room-temperature slope, BMI, and a per-person offset), then diabetes effects scaled by
severity = (HbA1c − 5.7)/3, then smooth texture, blur and FLIR-level sensor noise. Every number is in
`config/effect_sizes.yaml` with its source and an evidence level:

- **reported**: number from the paper (foot asymmetry 0.47 ± 0.43 vs 1.78 ± 1.58 °C from JMIR Diabetes 2025; canthus 35.7 ± 0.55 °C and room-temperature slope 0.12 fitted on PhysioNet D3).
- **qualitative**: the paper gives the direction, and we chose the size (cooler canthus and palms in diabetics, steeper hand gradient, loss of the plantar "butterfly" pattern).
- **assumed**: an engineering choice. Tongue effect values are marked `verify: true`: check the sign in P6/P7 before relying on them.

Change the YAML, rebuild, re-validate. The manifest stores the config hash, so every dataset can be traced to its assumptions.

### Generator v0.2 (feet)

`calibrate_feet.py` measures regional offsets from the foot mean (toes, forefoot, medial and lateral arch, heel) and
inter-foot asymmetry on the **D1 subjects in the train split only**. It writes them to `config/feet_calibration.yaml`.
`thermal_gen.py` then:
- samples each synthetic foot's regional pattern from those numbers, mixing the control pattern toward the diabetic one as HbA1c severity rises;
- uses L/R outlines from the same calibration subject.

Mean foot temperature still comes from JMIR 2025, because the D1 mean difference is confounded by age.
`validate.py` fails if any calibration subject is outside the train split.
Result: train synthetic → test real D1 (val+test) regional-pattern AUC **0.833**, vs 0.847 when trained on real data.

### Tongue scenario

The papers disagree on direction: P6 (Sensors 2024) reports cooler tongues in diabetics, P7 (2020) warmer.
`sites.tongue.scenario` is therefore `none` by default, so tongue images carry no diabetes signal. Set it to
`cooler_P6` or `warmer_P7` to test either published direction.

## Outputs (`data/unified/`)

- `patients.csv`: logger columns + `subject_id, age, sex, bmi, source, split, tabular_source, image_format, sites`.
- `images/<id>/<site>.npy` (°C), `<site>_mask.png` (feet 1=L 2=R; face 2=canthus ROI), `<site>.png` preview.
- `synthetic_latents.csv`: generator ground truth for validation. **Never use it as a model input.**
- `manifest.json`, `validation_report.md`.

## Rules (also in manifest.json)

1. Synthetic images encode our cited assumptions. They are not clinical evidence, and a model trained only on them learns those assumptions.
2. Report diagnostic performance only on real subjects (D1 grouped split, our own patients). Never report metrics computed on synthetic data or on hybrid clinical values.
3. `Diabetic` is defined from HbA1c/glucose (ADA). Do not feed `HbA1c_pct` or `Glucose_mgdL` as inputs when predicting it. `loader.py` already excludes them.
4. Synthetic is most useful for pipeline development, pre-training ROI/temperature features, and augmenting a real training set. Check its value with the train-synthetic → test-real result in `validate.py`.

## Known limitations

- Hands, face and tongue use schematic shapes (ellipses and capsules). Compared with the real FLIR photos (`*.png` previews), they lack anatomy detail.
- Feet `mean` in diabetics comes out a bit lower than in JMIR 2025, because BMI cooling is added on top. Lower `subject.bmi_slope_distal` if that matters.
- The synthetic feet differ from real D1: a weaker arch pattern, always-cold toes, sometimes extreme asymmetry, and L/R outlines from different people (planned for generator v0.2).
- `loader.py` blanks pixels outside each site mask for all sources (NaN in numpy, 0 in torch), so background can't reveal which source an image came from.
- Own-clinic photos are not labelled by site. Add a photo-order protocol or a `site` column to the logger to fix this.
