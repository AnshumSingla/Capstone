# Dataset & Paper Registry v2: FLIR T2D Capstone

**Search date:** 5 Oct 2026. Supersedes the "Datasets Under Investigation" and "Wishlist" sections of `datasets.md`.
**Status key:** Verified = I opened the source page. Listed = appeared in search, not audited. Not public = authors state data is on request only.

## 1. Bottom line

| Site | Public thermal data with diabetes labels? | Best option |
|---|---|---|
| Feet | **Yes** | Plantar Thermogram Database (167 subjects). DS-001 on Kaggle is derived from it. |
| Hands | **No** | Collect our own. Contact authors of hand/metabolic thermography papers. |
| Face / medial canthus | **No** (healthy or fever-screening only) | Use public face sets for ROI/canthus pre-training. Diabetes labels must come from our own data. |
| Tongue | **No thermal.** One public *visible-light* T2D tongue set. | Request data from tongue-thermography authors; collect our own. |
| Thermal + glucose/HbA1c, any site | **No** | Our own collection only. |

No public dataset covers hands, tongue or paired glucose/HbA1c. The multi-site model therefore cannot be trained on public data alone. A public dataset exists only for feet, and the foot baseline has to be redone (section 2).

## 2. Critical finding: the DS-001 baseline is leaking

I checked the DS-001 filenames in `model/data/ThermoDataBase` and re-ran the exact split from `model/src/dataset.py` (seed 42, 70/15/15, stratified by image).

- DS-001 holds 1,866 images but only **167 subjects / 333 feet**. Each original foot appears as up to 6 files: the original, `-rotated1`, `-rotated2`, `-sharpened`, and rotated-of-rotated variants. Controls are heavily oversampled: 890 control images come from 45 subjects.
- With a random per-image split, **274 of 280 test images (97.9%) have a copy of the same foot in the training set, and all 280 (100%) have the same subject in training.**
- So the reported 90.00% accuracy / 97.18% AUC measures memorisation of seen feet, not generalisation to new patients. The numbers in the mid-sem report (Table 16, Fig. 11-12) should not be presented as evidence the model generalises.
- **Fix:** split by subject ID (parse `CG###` / `DM###` from the filename), use only original images for val/test, and augment only inside the training fold. With 167 subjects, report cross-validation (e.g. 5-fold grouped) instead of one split.

## 3. Datasets

### Public and usable

**D1. Plantar Thermogram Database (Hernández-Contreras et al.)**: Verified
- 167 subjects (122 diabetic, 45 control), 1,670 RGB thermograms + 1,670 temperature CSVs (18.5 MB), left/right foot and four plantar angiosomes per foot. PNG false-colour maps plus real per-pixel temperatures.
- Open access, free IEEE account needed. DOI 10.21227/tm4t-9n15. https://ieee-dataport.org/open-access/plantar-thermogram-database-study-diabetic-foot-complications
- Gaps: feet only; no glucose/HbA1c in the listing; no camera parameters.
- Use: foot-branch pre-training with a subject-level split. The CSVs carry real temperatures, so we can use temperature maps directly rather than palette images.

**D2. DS-001, Thermography images of diabetic foot (Kaggle, CC0)**: Verified (structure) / Listed (page)
- Derived from D1 (167 subjects, matching ID scheme `CG###`/`DM###`) with offline augmentation baked in. Prefer D1 as the source of truth. Use DS-001 only after filtering to un-augmented originals.

**D3. Facial and Oral Temperature Data (FDA, PhysioNet)**: Verified
- ~1,020 subjects (FLIR) and ~1,009 (ICI). Six CSVs, 26 facial temperature variables per subject, oral temperature, ambient temperature, humidity, distance, demographics. CC0, DOI 10.13026/3bhc-9065, 4.5 MB.
- Limits: tabular only (no images); ~95% of subjects under 30; fever-screening purpose, no diabetes labels.
- Use: reference distribution for canthus/face temperature vs ambient and distance; helps design the tabular branch and normalisation.

**D4. Charlotte-ThermalFace (UNC Charlotte)**: Verified
- ~10,000 raw 16-bit radiometric FLIR images, 10 healthy subjects, varied ambient temperature, distance (1-6.6 m) and head pose, 72 facial landmarks, environmental metadata per image. https://github.com/TeCSAR-UNCC/UNCC-ThermalFace
- Use: pre-train face/canthus localisation and ROI extraction; study how distance and ambient temperature shift readings. Healthy only.

**D5. Type 2 Diabetes Mellitus Tongue Dataset (Mendeley, Nurhasanah et al., v2 Oct 2024)**: Verified
- **Visible-light** smartphone tongue images, T2DM vs non-diabetic, 5 photos per participant, blood-test confirmed. DOI 10.17632/hyb44jf936.2. License not shown on page; check before use. https://data.mendeley.com/datasets/hyb44jf936/2
- Use: pre-train the tongue branch's texture/colour features. Not thermal, so it cannot replace thermal tongue data.

### Listed but not audited
- Comprehensive Facial Thermal Dataset (Mendeley 8885sc9p4z): 2,250 UNI-T low-resolution images, emotion/recognition, no diabetes labels. https://data.mendeley.com/datasets/8885sc9p4z/1
- Chips Thermal Face Dataset and Thermal Image of Faces for Temperature Detection (Kaggle): face detection only, licences unchecked.
- A New Hand Image Database in Visible, NIR and Thermal Spectrums: a biometric database of healthy hands. Access page was blocked when I tried; unverified.

### Not public (authors state on request)
- Thirunavukkarasu et al. 2024, *Sci Rep*: 160 subjects (80 T2DM / 80 normal), FLIR A305 SC, tongue thermal + visible, on request.
- Sensors 2024, 24(8), 2447: tongue surface thermography, 63 subjects (30 T2DM / 33 healthy), FLIR T540, no repository given.
- Infrared thermography-based radiomics for metabolic syndrome, *Sci Rep* 2025: 200 men, fasting and 2 h postprandial glucose, HIR-2000 A camera, not public.
- Reliability-aware fusion of ocular thermal imaging, *Front. Med.* 2026: 558 eye images (278 normal / 280 DR), FLIR Edge Pro, on request.

## 4. Paper tracker

| # | Paper | Site | Data public? | Relevance |
|---|---|---|---|---|
| P1 | Hernández-Contreras et al., Plantar Thermogram Database for the Study of Diabetic Foot Complications (IEEE Access, 2019); https://ieeexplore.ieee.org/abstract/document/8890887/ | Foot | Yes (D1) | Source of foot data |
| P2 | A machine learning model for early detection of diabetic foot using thermogram images (Comput. Biol. Med., 2021); https://www.sciencedirect.com/science/article/pii/S0010482521006326 | Foot | Uses D1 | Subject-level handling, 4 angiosomes |
| P3 | Thermal Change Index-Based Diabetic Foot Thermogram Classification (Sensors 2022, 22, 1793); https://www.mdpi.com/1424-8220/22/5/1793 | Foot | Uses D1 | Alternative feature: Thermal Change Index |
| P4 | Unpaired RGB-to-thermal learning for explainable diabetic-foot risk screening (Sci Rep 2026); https://www.nature.com/articles/s41598-026-61426-5 | Foot | Uses public Kaggle data | Precedent for RGB-to-thermal translation |
| P5 | Thirunavukkarasu et al., Tongue image fusion of thermal and visible images (Sci Rep 2024, 14, 14571); https://www.nature.com/articles/s41598-024-64150-0 | Tongue | On request | Fusion precedent; data request target |
| P6 | Thermal Imaging of the Tongue Surface as a Predictive Method in the Diagnosis of T2DM (Sensors 2024, 24, 2447); https://www.mdpi.com/1424-8220/24/8/2447 | Tongue | Unclear | Data request target |
| P7 | Thirunavukkarasu et al., Human tongue thermography for prescreening T2DM (Evid.-Based Complement. Alternat. Med. 2020); https://onlinelibrary.wiley.com/doi/10.1155/2020/3186208 | Tongue | Not stated | Already cited as [8] |
| P8 | Estimation of blood glucose by non-invasive infrared thermography for diagnosis of T2D (PubMed 23274424) | Face/hand | Not stated | Early glucose-regression precedent |
| P9 | Infrared thermography-based radiomics for early detection of metabolic syndrome (Sci Rep 2025); https://www.nature.com/articles/s41598-025-98831-1 | Multi-region | No | Glucose-labelled thermography precedent |
| P10 | Reliability-aware fusion of ocular thermal imaging... diabetic retinopathy (Front. Med. 2026); https://pmc.ncbi.nlm.nih.gov/articles/PMC13500280/ | Eye/periocular | On request | Fusion of images + radiometric features |
| P11 | Facial and oral temperature data from a large set of human subject volunteers (PhysioNet); https://physionet.org/content/face-oral-temp-data/1.0.0/ | Face | Yes (D3) | Reference temperatures |
| P12 | Charlotte-ThermalFace (Infrared Phys. Technol. 2022); https://www.sciencedirect.com/science/article/abs/pii/S1350449522001906 | Face | Yes (D4) | ROI + environment effects |
| P13 | Temperature proximal-to-distal dorsal hand gradient as thermography sign of altered glucose metabolism; https://www.med-alphabet.com/jour/article/view/1703 | Hand | Not checked | Only hand-glucose lead found; read next |
| P14 | JMIR Diabetes 2025, AI-powered thermography for early plantar abnormalities; https://diabetes.jmir.org/2025/1/e65209 | Foot | Not checked (page would not load) | Check data statement |
| P15 | Hand Neuropathies and Musculoskeletal Disorders: IR Thermography (Appl. Sci. 2024, 14, 70); https://www.mdpi.com/2076-3417/14/1/70 | Hand | Not checked | Hand ROI protocol |

Already cited in the report: [1]-[12]. P1, P5, P6, P9 are suggested additions for the final report.

## 5. Plan

**Tier A: use what exists (now).** Pre-train the Feet branch on D1 with subject-level, grouped k-fold evaluation and temperature-domain inputs. Use D3/D4 for face ROI and tabular normalisation, D5 for tongue texture. Re-report the foot baseline honestly.

**Tier B: ask for data (this week).** Email the corresponding authors of P5, P6, P9, P10 (and P13/P15 after reading). One short template: purpose, ethics, what we'd cite, offer to share our pipeline. Log replies in this file.

**Tier C: our own collection, the real dataset.** Prioritise feet + hands + face (our protocol already supports these). Target 50+ subjects *with a balanced diabetic/non-diabetic mix*; right now the logged set is 5 team members with 1 diabetic.

**Tier D: synthetic, used only where it is honest.** With 5 patients, we cannot synthesise clinically valid diabetic thermal patterns. Generated "diabetic" images would just encode our own assumptions. What synthetic/augmented data *can* do:
1. **Pipeline smoke tests.** Generate dummy mapped folders + CSV so `FLIRDataset`, the fusion model, and training loops run end to end before real data arrives. These must be labelled synthetic and never used for reported metrics.
2. **Temperature-domain augmentation of real radiometric images** (see section 6): global offsets simulating ambient shifts, small rotation/flip/crop, sensor noise, palette changes. Applied inside training folds only, after splitting by patient.
3. **Cross-site pre-training** of generic thermal-feature extractors (D1, D4) before fine-tuning on our small set.
Do not report any metric measured on synthetic or leaked data as evidence of diagnostic performance.

## 6. New finding: your FLIR photos contain full radiometric data

The JPEGs in `mapped_images` are not just palette pictures. Each embeds a 640x480, 16-bit raw thermal image plus Planck calibration constants. I decoded them (helper: `flir_radiometric.py`) and the temperatures match the on-image scale to about 0.3 °C (e.g. FLIR0045: 25.7-34.8 °C decoded vs 25.9-34.7 °C overlay).

Consequences:
- Train on **temperature arrays**, not rainbow screenshots. This removes the palette, the "Max" readout box, crosshair and FLIR logo, all of which a CNN could latch onto.
- The camera stores emissivity 0.98, distance 1.0 m, humidity 15% and atmospheric 25 °C in all three photos I checked. These are the camera's default settings, identical to the logger defaults. The tabular "environment" features are therefore constants right now and carry no information. They only become useful if someone actually sets them per session (or the ESP32 supplies measured values).
- Image orientation varies (the face photo is stored rotated; EXIF orientation 8). Normalise it when building the dataset.
- Public D1 and D4 also provide real temperatures, so one temperature-array pipeline can cover our data and public data.

## 7. Open items
1. Re-run the foot baseline with a subject-level split on D1 (or filtered DS-001).
2. Read P13 and P15; check P14's data statement and the Mendeley D5 licence.
3. Send data requests to the authors of P5, P6, P9, P10.
4. Decide the body-part labelling protocol for photo order (still open from the architecture doc).
5. Plan and run the next collection session with a balanced diabetic mix.

## 8. Synthetic / hybrid dataset builder (19 Nov 2026)

Re-search (19 Nov 2026) found no new public multi-site thermal + glucose dataset. No published generator for synthetic diabetic *thermograms* exists either: synthetic DFU work is RGB only (Basiri et al., arXiv 2310.20140; Frontiers Med 2026 GAN-LSTM). The way out is therefore `../dataset_builder/` (see its README):

- **Real tabular source added: NHANES 2017–Mar 2020** (CDC, public domain): 8,322 adults with HbA1c + BMI, 1,625 diabetic (ADA criteria or self-report), 4,087 with fasting glucose. Synthetic and hybrid clinical rows are bootstrapped from it.
- **D3 PhysioNet now used for calibration**: canthiMax1 35.72 ± 0.56 °C (n = 1,003); slope vs room temperature 0.116 °C/°C.
- **New effect-size sources**: JMIR Diabetes 2025;10:e65209 (inter-foot asymmetry 1.78 ± 1.58 vs 0.47 ± 0.43 °C, n = 98 + 98); Frontiers Med 2026 10.3389/fmed.2026.1888280 (lower canthus/palmar temperature in diabetics, weak negative correlation with HbA1c).
- Synthetic subjects are train-only. Real feet (D1/DS-001) are val/test. Own patients are a holdout. Metric rules are in section 5, Tier D.
- First build (200 synthetic + 167 hybrid + 5 own): all validation checks pass. Synthetic canthus vs D3: KS D = 0.135. Synthetic skin pixels vs own FLIR: KS D = 0.090. The train-synthetic → test-real check is pending the D1 download.
- **Update (same day): D1 obtained and integrated** (`ThermoDataBase.zip`, 167 subjects, 334 whole-foot temperature maps + metadata spreadsheet). Real D1: mean plantar temperature control 26.70 ± 1.61 vs DM 29.73 ± 2.87 °C (age-confounded: 27.8 vs 56.0 y); asymmetry 0.32 ± 0.21 vs 0.71 ± 0.77 °C. Train synthetic → test real D1: AUC 0.660 (real-trained reference 0.878). Details in `../PROJECT_LOG.md` entry 6.
- **Update (19 Nov, later): open items closed.** Subject-level D1 CV: CNN AUC 0.938 ± 0.067; age alone 0.965; age + CNN 0.985. Generator v0.2 (feet calibrated on D1 train split only) transfers at AUC 0.833 to held-out real feet. Tongue direction conflicts between P6 (cooler, PMC11055020) and P7 (warmer, PMC7201785), so it defaults to no effect. Data-request drafts are in `data_request_emails.md`. See `../PROJECT_LOG.md` entry 7.
