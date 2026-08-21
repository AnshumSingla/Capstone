# FLIR T2D Diagnostic System — Full Architecture

> This document is a complete engineering architecture derived from `final_goal.md`.
> An agent reading only this file should be able to understand, build, or extend every part of the system.

---

## 0. System-Level Summary

The project is a **proprietary clinical AI pipeline** with three major phases:

| Phase | Purpose | Output |
|---|---|---|
| **Phase 1 — Collection** | Log patient sessions with clinical & camera metadata | `flir_patients.csv` + FLIR `.jpg` images |
| **Phase 2 — Mapping** | Pair each FLIR photo to the correct patient row via EXIF timestamps | `mapped_images/{id}_{name}/` folders |
| **Phase 3 — Inference** | Run a Multi-Modal CNN to predict blood glucose (mg/dL) and T2D status | Prediction dashboard |

Because no public dataset exists with this exact combination of inputs, Phase 1 and Phase 2 together constitute the **dataset-creation engine** that feeds Phase 3.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Clinic["🏥 Clinic (Data Collection)"]
        DR[Doctor / Clinician] -->|Fills patient form| WebUI["Patient Logger\nFLIR_Local.html / index.html"]
        WebUI -->|Start Session| Session["Session Timer\n(ISO 8601 UTC brackets)"]
        Session -->|Stop Session| DB[(SQLite DB\nflir_logger.db)]
        DR -->|Takes photos during session| FLIR["FLIR E96 Camera\nFLIR0001.jpeg…"]
    end

    subgraph Mapping["🗂️ Post-Processing (map_photos.js)"]
        DB -->|Export CSV| CSV["flir_patients.csv"]
        FLIR -->|Raw images| ImgDir["images/ folder"]
        CSV & ImgDir -->|EXIF ±5s matching| Mapper["map_photos.js\n(Node.js)"]
        Mapper -->|Matched| Mapped["mapped_images/\n{id}_{name}/FLIR*.jpg"]
        Mapper -->|Unmatched| Unmatched["unmatched_images.csv"]
    end

    subgraph ML["🧠 ML Training Pipeline (Python)"]
        Mapped & CSV -->|DataLoader| Dataset["PyTorch / TF Dataset\n(images + tabular rows)"]
        Dataset --> Preproc["Preprocessing\n(resize, normalize, one-hot)"]
        Preproc --> Model["Multi-Modal CNN\n(Late Fusion)"]
        Model --> RegHead["Regression Head\nGlucose mg/dL"]
        Model --> ClsHead["Classification Head\nDiabetic 0/1"]
    end

    subgraph Frontend["💻 Diagnostic Interface (Browser)"]
        User["Patient / User"] -->|Upload 4 thermal images| UploadUI["4-Slot Drop Zone"]
        UploadUI --> Canvas["Canvas Heatmap Inspector"]
        Canvas -->|Analyze| SimEngine["Simulation Engine\n(color → temperature)"]
        SimEngine --> GaugeDial["Blood Glucose Gauge\n(mg/dL)"]
        SimEngine --> T2DBadge["T2D Risk Badge"]
    end

    Model -.->|Trained weights loaded| SimEngine
```

---

## 2. Layer 1 — Patient Data Collection

### 2.1 Frontend Logger (`FLIR_Local.html` / `index.html`)

The logging frontend is a **single self-contained HTML file** with no build step. It runs both as a static file opened directly in a browser (Local mode) or served by a backend (Server mode).

#### Session Flow State Machine

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Validating : Doctor clicks Start
    Validating --> Idle : name empty → Toast error
    Validating --> Active : name valid
    Active --> Saving : Doctor clicks Stop
    Active --> Idle : Cancel (no save)
    Saving --> Idle : POST /api/patients success → resetForm()
```

#### Form Fields & Collected Data

| Field | ID | Type | Required | Notes |
|---|---|---|---|---|
| Patient Name | `field-name` | `text` | ✅ | Trimmed before submission |
| Diabetic | `field-diabetic` | `checkbox` | ✅ | `0` or `1` integer only |
| Glucose (mg/dL) | `field-glucose` | `number` | ❌ | Stored as `NULL` if blank |
| Glucose Type | `field-glucose-type` | `select` | Conditional | Required when glucose is entered |
| HbA1c (%) | `field-hba1c` | `number` | ❌ | Stored as `NULL` if blank |
| Emissivity | `field-emissivity` | `number` | ✅ | Default `0.98` |
| Rel. Humidity (%) | `field-humidity` | `number` | ✅ | Default `15` |
| Atmos. Temp (°C) | `field-temp` | `number` | ✅ | Default `25` |
| Object Distance (m) | `field-distance` | `number` | ✅ | Default `1.0` |

> [!NOTE]
> Camera parameters (emissivity, humidity, temp, distance) may not be available directly from FLIR EXIF. A **Parameter Tuning Device** (manual input panel or hardware sensor over serial/Wi-Fi) populates these fields when the camera cannot.

#### Session Timestamps
Generated client-side via `new Date().toISOString()` at the exact moment Start and Stop are clicked. These UTC ISO 8601 strings become the **time bracket** used for EXIF image matching.

---

## 3. Layer 2 — Backend & Persistence

### 3.1 Deployment Modes

The project ships **two interchangeable backends** sharing the same SQLite schema and API contract:

| Property | Python / FastAPI | Node.js / Express |
|---|---|---|
| Entry point | `main.py` | `server.js` |
| Port | `8000` | `3000` |
| Static files | `FastAPI.mount('/static', ...)` | `express.static('public/')` |
| DB client | `sqlite3` (stdlib) | `better-sqlite3` |
| Run command | `python main.py` | `node server.js` |

Both bind to `host='0.0.0.0'` so any device on the clinic Wi-Fi can reach them via `http://<server-ip>:<port>`.

### 3.2 Database Schema (SQLite)

```sql
CREATE TABLE IF NOT EXISTS patients (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT    NOT NULL,
    diabetic         INTEGER NOT NULL,   -- strictly 0 or 1
    glucose          REAL,               -- mg/dL; NULL if not collected
    glucose_type     TEXT,               -- Fasting | Pre-meal | Post-meal | Random
    hba1c            REAL,               -- %; NULL if not collected
    emissivity       REAL    DEFAULT 0.98,
    humidity         REAL    DEFAULT 15.0,
    temp             REAL    DEFAULT 25.0,
    distance         REAL    DEFAULT 1.0,
    session_start    TEXT    NOT NULL,   -- ISO 8601 UTC, e.g. 2026-08-20T12:00:00.000Z
    session_stop     TEXT    NOT NULL,
    duration_seconds INTEGER NOT NULL,
    created_at       TEXT    NOT NULL    -- server insertion time (not client time)
);
```

### 3.3 API Contract

| Method | Path | Purpose | Success |
|---|---|---|---|
| `POST` | `/api/patients` | Save session record | `201` `{ id, message }` |
| `GET` | `/api/patients` | Fetch all records | `200` `{ records[], total }` |
| `DELETE` | `/api/patients/:id` | Delete one record | `200` or `404` |
| `GET` | `/api/export/csv` | Stream CSV download | `200` + file |

#### POST Validation Rules
- `name`: non-empty after `.trim()` / `.strip()`
- `diabetic`: exactly `0` or `1` (integer, not string)
- `glucose` / `hba1c`: positive float or `null` — never `0` as a proxy for absent
- `glucose_type`: required when `glucose` is present
- `session_stop` > `session_start` (enforced server-side)

#### CSV Export Column Order
```
Record_Number, Patient_Name, Diabetic, Glucose_mgdL, Glucose_Type, HbA1c_pct,
Emissivity, Relative_Humidity_pct, Atmospheric_Temp_C, Object_Distance_m,
Session_Start_UTC, Session_Stop_UTC, Duration_Seconds, Created_At
```
`NULL` values are written as empty strings (`""`), never as `"null"` or `"None"`.

---

## 4. Layer 3 — EXIF Photo Mapper

### 4.1 Purpose
The FLIR E96 camera has no concept of "patients". It saves sequential files (`FLIR0001.jpeg`, `FLIR0002.jpeg`, …) each stamped with a local-time EXIF `DateTimeOriginal`. The mapper bridges the gap by matching each image's timestamp to the patient session bracket stored in the database.

### 4.2 Matching Algorithm

```
For each image in images/:
  1. Parse EXIF DateTimeOriginal → extract raw UTC epoch
  2. Reconstruct as local Date (camera writes local time, not UTC)
  3. Fallback: use file birthtime/mtime if EXIF unavailable

For each patient record in CSV:
  4. session_window = [session_start − 5s, session_stop + 5s]
  5. If image_time ∈ session_window → match found

On match:
  6. Create folder: mapped_images/{Record_Number}_{Patient_Name}/
  7. Copy image into folder

On no match:
  8. Append to unmatched_images.csv
```

The **±5 second buffer** accounts for clock drift between the camera's internal clock and the server PC's system clock.

### 4.3 Output Structure
```
mapped_images/
├── 1_John_Doe/
│   ├── FLIR0045.jpg   ← feet
│   ├── FLIR0046.jpg   ← hands
│   ├── FLIR0047.jpg   ← face
│   └── FLIR0048.jpg   ← tongue
├── 2_Jane_Smith/
│   └── ...
unmatched_images.csv   ← requires manual review
```

> [!IMPORTANT]
> There is currently **no guaranteed mechanism** that the correct 4 images (feet, hands, face, tongue) are captured per session in a defined order. The doctor must photograph the body parts within the session window. Body-part labeling (which FLIR file is which body region) is an **open design problem** — either via strict shooting order protocol or a future tagging extension to the logging UI.

---

## 5. Layer 4 — Multi-Modal CNN Model

### 5.1 Why Multi-Modal?

The prediction cannot rely on images alone because:
- A cool foot in isolation may be normal *or* diabetic depending on ambient temperature
- HbA1c and glucose reading type (fasting vs post-meal) shift the interpretation range dramatically
- Camera parameters (emissivity, distance) affect absolute temperature readings and must be corrected for

The model therefore has **two parallel input streams** fused before the output heads.

### 5.2 Full Model Architecture

```mermaid
flowchart LR
    subgraph VisualStream["Visual Stream"]
        direction TB
        F["Feet Image\n224×224×3"]
        H["Hands Image\n224×224×3"]
        Fc["Face Image\n224×224×3"]
        T["Tongue Image\n224×224×3"]
        F & H & Fc & T --> Backbone["Shared CNN Backbone\nMobileNetV3 / ResNet18\npre-trained on ImageNet\nweights shared across 4 inputs"]
        Backbone --> GAP["Global Average Pooling"]
        GAP --> VEmbed["Visual Embedding\n128-dim vector"]
    end

    subgraph TabStream["Tabular Stream"]
        direction TB
        Tab["Raw Tabular Features\n• HbA1c\n• Glucose Type (one-hot)\n• Emissivity\n• Humidity\n• Ambient Temp\n• Distance"]
        Tab --> Norm["Z-score Normalization\n(continuous)\nOne-Hot Encoding\n(categorical)"]
        Norm --> MLP1["Dense 64 + BatchNorm + ReLU"]
        MLP1 --> MLP2["Dense 32 + BatchNorm + ReLU"]
        MLP2 --> TEmbed["Tabular Embedding\n32-dim vector"]
    end

    VEmbed & TEmbed --> Concat["Concatenation\n160-dim vector"]
    Concat --> FC1["Dense 128 + Dropout(0.3) + ReLU"]
    FC1 --> FC2["Dense 64 + Dropout(0.2) + ReLU"]
    FC2 --> Reg["Regression Head\nDense(1) → Linear\nPredicts: Glucose mg/dL"]
    FC2 --> Cls["Classification Head\nDense(1) → Sigmoid\nPredicts: Diabetic 0/1"]
```

### 5.3 Input Preprocessing

#### Image Branch
| Step | Detail |
|---|---|
| Resize | `224 × 224` pixels |
| Channels | RGB (FLIR E96 saves composite JPEG with visible+thermal) |
| Normalization | ImageNet mean/std: `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]` |
| Augmentation (train only) | Random horizontal flip, ±10° rotation, ±5% brightness jitter |

#### Tabular Branch
| Feature | Type | Preprocessing |
|---|---|---|
| HbA1c (%) | Continuous | Z-score: `(x − μ) / σ` |
| Emissivity | Continuous | Z-score |
| Relative Humidity (%) | Continuous | Z-score |
| Atmospheric Temp (°C) | Continuous | Z-score |
| Object Distance (m) | Continuous | Z-score |
| Glucose Type | Categorical | One-hot: `[Fasting, Pre-meal, Post-meal, Random]` → 4-dim |

### 5.4 Loss Functions & Training

| Head | Loss | Metric |
|---|---|---|
| Regression (glucose) | `MSELoss` | MAE (mg/dL), R² |
| Classification (T2D) | `BCELoss` | Accuracy, AUC-ROC, F1 |
| Combined | `L_total = α·MSE + β·BCE` | Weighted sum (α=1.0, β=0.5 initially) |

**Transfer Learning Strategy** (critical for small datasets):
1. Freeze backbone layers initially; train only MLP + fusion + heads for 10 epochs.
2. Unfreeze backbone last 2 blocks; fine-tune end-to-end with a lower LR (`1e-5`).

### 5.5 Dataset Class (PyTorch)

```python
class FLIRDataset(Dataset):
    def __init__(self, csv_path, images_root, transform=None):
        self.df = pd.read_csv(csv_path)
        self.images_root = images_root  # mapped_images/

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        patient_dir = f"{int(row.Record_Number)}_{row.Patient_Name.replace(' ', '_')}"

        # Load 4 images sorted by capture order [feet, hands, face, tongue]
        imgs = []
        for img_file in sorted(os.listdir(os.path.join(self.images_root, patient_dir))):
            img = Image.open(...).convert('RGB')
            if self.transform: img = self.transform(img)
            imgs.append(img)
        images = torch.stack(imgs)  # [4, 3, 224, 224]

        tabular = torch.tensor([
            row.HbA1c_pct, row.Emissivity,
            row.Relative_Humidity_pct, row.Atmospheric_Temp_C,
            row.Object_Distance_m,
            *one_hot_glucose_type(row.Glucose_Type)  # 4-dim
        ], dtype=torch.float32)

        labels = {
            'glucose':  torch.tensor(row.Glucose_mgdL, dtype=torch.float32),
            'diabetic': torch.tensor(row.Diabetic,     dtype=torch.float32)
        }
        return images, tabular, labels
```

---

## 6. Layer 5 — Interactive Diagnostic Frontend

This is the **user-facing inference interface** — distinct from the clinical logger. It allows uploading 4 thermal images and returns a T2D prediction.

### 6.1 Component Map

```
┌─────────────────────────────────────────────────────────┐
│                  Diagnostic Dashboard                    │
│                                                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │  Feet    │ │  Hands   │ │  Face    │ │  Tongue  │   │
│  │ Drop Zone│ │ Drop Zone│ │ Drop Zone│ │ Drop Zone│   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │         Heatmap Canvas Inspector                  │   │
│  │  [hover pixel → show simulated °C readout]        │   │
│  │  [scan line animation on Analyze click]           │   │
│  └──────────────────────────────────────────────────┘   │
│                                                          │
│  ┌─────────────────────┐  ┌───────────────────────────┐ │
│  │  Blood Glucose Dial  │  │  T2D Risk Badge           │ │
│  │  ◎ 152 mg/dL        │  │  🔴 High Risk (Diabetic)  │ │
│  └─────────────────────┘  └───────────────────────────┘ │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │  [INFO] Parsing medial canthus baseline...        │   │
│  │  [INFO] Extremity differential: -4.1°C            │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### 6.2 Simulation / Inference Engine

Pixel color → temperature mapping on HTML5 Canvas:

```
Red/Orange  → ~34–36°C    (hot zone)
Yellow      → ~32–34°C
Green       → ~30–32°C
Cyan        → ~28–30°C
Blue/Purple → ~26–28°C    (cold zone)
```

Glucose estimation heuristic:
```
differential    = avg(face_pixels_temp) − avg(feet_pixels_temp + hands_pixels_temp)
asymmetry       = |avg(left_half_temp) − avg(right_half_temp)|
predicted_glucose = 90 + (differential × 20) + (asymmetry × 15)
```

> [!NOTE]
> When a real trained model is available, the simulation engine is replaced by a `fetch()` call to a FastAPI `/api/predict` endpoint that loads PyTorch weights server-side and returns actual predictions.

---

## 7. Data Scarcity Mitigation Architecture

```mermaid
flowchart LR
    A["Clinical Trial\n(FLIR_Local.html)"] -->|real sessions| D["Training Dataset"]
    B["Parameter Tuning Device\n(DHT22 / ESP32 sensor)"] -->|env params| A
    C["Synthetic Generator\n(synth_gen.py)"] -->|mock data| D
    D --> E["FLIRDataset\n(PyTorch DataLoader)"]
    E --> F["Multi-Modal CNN\n+ Transfer Learning"]
    F -->|exported weights| G["FastAPI /api/predict\nor JS Simulation Engine"]
```

### Strategy 1: Clinical Data Collection
- The logging portal + mapper are the primary collection tools.
- Each patient session → 1 CSV row + 1 image folder.

### Strategy 2: Parameter Tuning Device
- Hardware sensor (e.g., DHT22 on ESP32) transmits humidity and ambient temperature in real time to the logger frontend, auto-populating `field-humidity` and `field-temp` when the camera EXIF does not include them.

### Strategy 3: Synthetic Pre-Training
- Mock thermal JPEGs generated with clinically plausible color distributions.
- Diabetic: blue-shifted extremities, high differential.
- Non-diabetic: uniform warm profiles, low differential.

### Strategy 4: Transfer Learning
- ImageNet-pretrained backbone → freeze → train heads only → unfreeze → fine-tune.
- Dramatically reduces minimum viable dataset size.

---

## 8. Deployment Topology

```
                         Clinic Local Network
    ┌─────────────────────────────────────────────────────────────┐
    │  Server PC                                                  │
    │  ├── main.py (FastAPI :8000)  /  server.js (Express :3000)  │◄──Wi-Fi──► Doctor Devices
    │  ├── flir_logger.db (SQLite)                                │
    │  ├── mapped_images/                                         │
    │  └── flir-mapper/map_photos.js  (run post-session)          │
    │                                                             │
    │  FLIR E96 Camera → SD Card/USB → images/ folder            │
    └─────────────────────────────────────────────────────────────┘

    ML Training (offline):
    └── python train.py --csv flir_patients.csv --images mapped_images/
```

---

## 9. File Responsibility Map

| File | Layer | Language | Responsibility |
|---|---|---|---|
| `FLIR_Local.html` | Collection | HTML/JS | Standalone local logger (LocalStorage mode) |
| `index.html` | Collection | HTML/JS | Server-mode logger frontend |
| `server.js` | Backend | Node.js | Express API + better-sqlite3 |
| `main.py` | Backend | Python | FastAPI API + sqlite3 stdlib |
| `flir_logger.db` | Persistence | SQLite | Patient records |
| `flir-mapper/map_photos.js` | Mapping | Node.js | EXIF → session window matching |
| `flir-mapper/images/` | Mapping | — | Raw FLIR JPEG dump |
| `flir-mapper/mapped_images/` | Mapping | — | Per-patient organized images |
| `unmatched_images.csv` | Mapping | — | Photos that failed to match |
| `dataset.py` | ML | Python | PyTorch Dataset class |
| `model.py` | ML | Python | Multi-Modal CNN definition |
| `train.py` | ML | Python | Training loop + evaluation |
| `synth_gen.py` | ML | Python | Synthetic dataset generator |
| `FLIR_Predictor.html` | Inference UI | HTML/JS | Diagnostic dashboard |
| `final_goal.md` | Docs | Markdown | Master project specification |
| `architecture.md` | Docs | Markdown | This file — full engineering architecture |

---

## 10. Key Design Decisions & Rationale

| Decision | Rationale |
|---|---|
| **SQLite over PostgreSQL** | Zero-config, single file, runs on the clinic PC without a separate DB process |
| **Shared CNN weights across 4 images** | Reduces parameter count; forces the backbone to learn a universal thermal feature extractor since all 4 images share the same camera sensor and color-map characteristics |
| **Late Fusion (not early or intermediate)** | Visual and tabular features have fundamentally different scales and semantics; late fusion lets each branch develop its own optimal representation before merging |
| **session_start/stop stored as TEXT** | SQLite has no native datetime type; ISO 8601 strings sort and compare correctly as text and are timezone-unambiguous |
| **±5s EXIF tolerance** | Empirically chosen to handle typical clock drift between the FLIR E96 and a clinic PC; tunable via `bufferMs` constant in `map_photos.js` |
| **Camera parameters as model inputs** | Rather than correcting images for emissivity/humidity mathematically before ingestion, feeding them as tabular features lets the model learn the implicit correction from data |
| **No login / authentication** | Clinic-internal tool on a trusted LAN; auth would add friction for clinical staff with no real security gain in this topology |
