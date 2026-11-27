# Dataset Registry — FLIR T2D Capstone Project

A living document tracking all external datasets evaluated for use in training the multi-modal T2D CNN model.

**Last updated**: 2026-08-20

---

## How to Read This File

Each entry documents:
- **What the dataset contains**
- **What our model needs** (reference: `architecture.md` §5 — Feature Pipeline)
- **Gap analysis**: Which required columns/modalities are missing
- **Verdict**: Whether and how the dataset can be incorporated

### Our Model's Required Inputs (Reference)

| Input | Type | Source |
|---|---|---|
| Thermal image — Feet | Image (JPEG) | FLIR E96 |
| Thermal image — Hands | Image (JPEG) | FLIR E96 |
| Thermal image — Face (Medial Canthus) | Image (JPEG) | FLIR E96 |
| Thermal image — Tongue | Image (JPEG) | FLIR E96 |
| Blood Glucose (mg/dL) | Continuous | Clinical reading |
| Glucose Reading Type | Categorical | Fasting / Pre-meal / Post-meal / Random |
| HbA1c (%) | Continuous | Clinical reading |
| Emissivity | Continuous | Camera / manual |
| Relative Humidity (%) | Continuous | Camera / sensor |
| Atmospheric Temperature (°C) | Continuous | Camera / sensor |
| Object Distance (m) | Continuous | Camera / manual |
| Diabetic Label | Binary (0/1) | Clinical diagnosis |

---

## Datasets

---

### DS-001 — Thermography Images of Diabetic Foot

| Field | Value |
|---|---|
| **Name** | Thermography images of diabetic foot |
| **Source** | [Kaggle — vuppalaadithyasairam](https://www.kaggle.com/datasets/vuppalaadithyasairam/thermography-images-of-diabetic-foot) |
| **Author** | Vuppala Adithya Sairam |
| **Published** | November 2022 |
| **License** | CC0 — Public Domain (free to use, no restrictions) |
| **Size** | ~87 MB (zip) |
| **Downloads** | 1,556 |
| **Views** | 10,698 |
| **Task** | Binary Classification (Diabetic vs. Normal) |
| **Tags** | `image`, `diabetes`, `binary-classification`, `pytorch`, `tensorflow` |

#### Content
- Thermal foot images of people **with** and **without** diabetes.
- Clinical motivation: Diabetes manifests in the feet through temperature irregularities detectable by thermography.
- Images are organized by class (diabetic / non-diabetic).

#### Coverage vs. Our Required Schema

| Required Input | Available? | Notes |
|---|---|---|
| Thermal image — **Feet** | ✅ Yes | Core content of the dataset |
| Thermal image — Hands | ❌ No | Not included |
| Thermal image — Face (Medial Canthus) | ❌ No | Not included |
| Thermal image — Tongue | ❌ No | Not included |
| Blood Glucose (mg/dL) | ❌ No | No per-image clinical metadata |
| Glucose Reading Type | ❌ No | Not recorded |
| HbA1c (%) | ❌ No | Not recorded |
| Emissivity | ❌ No | Camera parameters not provided |
| Relative Humidity (%) | ❌ No | Environmental parameters not provided |
| Atmospheric Temperature (°C) | ❌ No | Not recorded |
| Object Distance (m) | ❌ No | Not recorded |
| **Diabetic Label (0/1)** | ✅ Yes | Binary classification label present |

#### Gaps Summary
- ✅ **2 / 12** required inputs covered (foot images + diabetic label).
- ❌ Hands, Face, and Tongue images are absent — the 3 other modalities needed by our model.
- ❌ All tabular clinical metadata (glucose, HbA1c, reading type) is missing.
- ❌ All camera/environmental parameters missing.

#### Verdict

> [!NOTE]
> **Partial use — Foot modality pre-training only.**
>
> This dataset cannot train the full multi-modal model. However, it is highly useful for:
> 1. **Pre-training the Feet branch** of the CNN backbone on a meaningful thermal foot classification task before fine-tuning on proprietary clinical data.
> 2. **Augmenting the diabetic foot images** in our proprietary dataset if our clinical collection is too small.
> 3. **Benchmarking** a foot-only baseline classification model to measure how much the other 3 modalities improve accuracy.
>
> **Do not use as primary training data** — it lacks 10 of our 12 required inputs.

---

## Datasets Under Investigation

*Datasets found but not yet fully audited.*

| ID | Name | Source | Status |
|---|---|---|---|
| — | *(empty)* | — | — |

---

## Wishlist — Datasets We Need

Datasets that would fill the gaps in our schema. Add links here as they are discovered.

| Modality Gap | What We're Looking For |
|---|---|
| Thermal — Hands | Thermographic hand images, diabetic vs. non-diabetic |
| Thermal — Face / Medial Canthus | Periorbital or facial thermography with diabetes labels |
| Thermal — Tongue | Tongue thermographic imagery (very rare) |
| Tabular Clinical | Paired glucose + HbA1c + reading type records with any thermal image |
| Camera Parameters | Datasets that record emissivity, humidity, and distance alongside thermal images |

---

## Notes

- **Primary data gap**: No public dataset exists with all 4 required thermal body sites + clinical tabular metadata in a single collection. This is the core justification for our proprietary clinical data collection pipeline (`FLIR_Local.html` + `map_photos.js`).
- **Licensing**: All datasets used must be checked for research/academic use compatibility before incorporation into training.
- **Citation**: Any dataset used in the final paper must be formally cited. Add citation strings to each entry as they are confirmed.
