# FLIR Diabetes Thermal Diagnostic & Clinical Logging System
## Master Product Requirements & Architecture Blueprint

This document serves as the absolute source of truth for the Capstone Project. It integrates all specifications for the patient logger frontends, SQLite backend servers (Node/Python), image-mapping script, and the final multi-modal CNN model architecture.

---

# 1. Project Overview & Clinical Objectives

The goal of this system is to collect, map, and analyze multi-site thermal images alongside patient clinical metrics to screen for Type 2 Diabetes (T2D) and estimate blood glucose levels (e.g., 152 mg/dL).

### Clinical Target Sites & Diagnoses
- **Feet (Left/Right Sole)**: Detect signs of diabetic peripheral neuropathy, microvascular damage, and thermal asymmetry.
- **Hands (Dorsal/Palmar)**: Analyze peripheral circulation profiles.
- **Face (Medial Canthus)**: Reference core temperature using the high-vascularity region near the inner corners of the eyes.
- **Tongue**: Assess alternative micro-circulatory thermal characteristics.

---

# 2. Tech Stack & File Structure

The project supports both client-only local deployments and client-server clinic network architectures.

### Architecture Options
1. **Local-Only Client**: Uses HTML LocalStorage and browser-driven CSV downloads.
2. **Server Build**: Python 3.11 + FastAPI + SQLite (with a Node/Express alternative).

```
flir-logger/
├── main.py               # FastAPI app (routes, DB initialization, static serving)
├── server.js             # Alternative Node.js Express server
├── requirements.txt      # Python dependencies: fastapi, uvicorn
├── package.json          # Node dependencies: express, better-sqlite3, csv-parse, exif-parser
├── flir_logger.db        # SQLite database file (created automatically)
├── static/ / public/
│   └── index.html        # Unified patient logging frontend (HTML + CSS + JS)
├── flir-mapper/
│   ├── map_photos.js     # EXIF time-based image mapping script
│   ├── images/           # Raw FLIR JPEG photos
│   └── mapped_images/    # Sorted patient-specific folders
└── final_goal.md         # This master design specification
```

---

# 3. Database Schema

Both the Node.js (`better-sqlite3`) and Python (`sqlite3`) backends utilize the following SQLite schema:

```sql
CREATE TABLE IF NOT EXISTS patients (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT    NOT NULL,
    diabetic         INTEGER NOT NULL,   -- 0 = Non-diabetic, 1 = Diabetic (no strings)
    glucose          REAL,               -- Blood glucose in mg/dL (nullable)
    glucose_type     TEXT,               -- Fasting, Pre-meal, Post-meal, Random
    hba1c            REAL,               -- HbA1c in % (nullable)
    emissivity       REAL    DEFAULT 0.98,
    humidity         REAL    DEFAULT 15.0,
    temp             REAL    DEFAULT 25.0,
    distance         REAL    DEFAULT 1.0,
    session_start    TEXT    NOT NULL,   -- ISO 8601 UTC timestamp from client
    session_stop     TEXT    NOT NULL,   -- ISO 8601 UTC timestamp from client
    duration_seconds INTEGER NOT NULL,   -- floor((stop - start) / 1000)
    created_at       TEXT    NOT NULL    -- ISO 8601 UTC server-insertion timestamp
);
```

### Constraints & Types
- **diabetic**: Strictly integer `0` or `1`.
- **glucose** / **hba1c**: Stored as standard SQLite `NULL` if omitted by the clinician (never stored as `0` or empty text).
- **session_start** / **session_stop**: ISO 8601 UTC strings (e.g., `2026-08-20T12:00:00.000Z`) generated client-side via `new Date().toISOString()`.

---

# 4. API Specification

All endpoints are prefixed with `/api`. The server must bind to `0.0.0.0` so clinical staff can access the portal from other devices on the same Wi-Fi.

### 4.1 POST `/api/patients` — Save Patient Record
- **Request Body (JSON)**:
  ```json
  {
    "name": "John Doe",
    "diabetic": 1,
    "glucose": 152.0,
    "glucose_type": "Post-meal",
    "hba1c": 6.8,
    "emissivity": 0.98,
    "humidity": 15.0,
    "temp": 25.0,
    "distance": 1.0,
    "session_start": "2026-08-20T12:00:00.000Z",
    "session_stop": "2026-08-20T12:02:30.000Z",
    "duration_seconds": 150
  }
  ```
- **Validation**:
  - `name`: Must be a non-empty string after stripping whitespace.
  - `diabetic`: Must be exactly `0` or `1`.
  - `glucose` / `hba1c`: Must be positive numbers if provided.
  - `glucose_type`: If `glucose` is provided, `glucose_type` must be present.
  - `session_start` / `session_stop`: Valid ISO 8601 strings.
  - `session_stop` must occur after `session_start`.
- **Responses**:
  - `201 Created`: `{ "id": 12, "message": "Record saved" }`
  - `400 / 422 Bad Request`: `{ "error": "Validation details..." }`

### 4.2 GET `/api/patients` — List Records
- **Response (HTTP 200)**:
  ```json
  {
    "records": [
      {
        "id": 1,
        "name": "John Doe",
        ...
      }
    ],
    "total": 1
  }
  ```
- Returns all columns, ordered by `id` ascending.

### 4.3 DELETE `/api/patients/:id` — Delete Record
- Deletes the record by primary key `id`.
- Returns `200 OK` on success, or `404 Not Found` if the key does not exist.

### 4.4 GET `/api/export/csv` — Stream CSV Export
- Generates a CSV file on the server.
- **Headers**:
  - `Content-Type: text/csv`
  - `Content-Disposition: attachment; filename="flir_patients.csv"`
- **Schema Headers**: `Record_Number,Patient_Name,Diabetic,Glucose_mgdL,Glucose_Type,HbA1c_pct,Emissivity,Relative_Humidity_pct,Atmospheric_Temp_C,Object_Distance_m,Session_Start_UTC,Session_Stop_UTC,Duration_Seconds,Created_At`
- **Formatting Rules**:
  - Null parameters must be outputted as empty fields (`""`).
  - Values should be enclosed in double quotes under standard CSV quoting (`QUOTE_MINIMAL`).

---

# 5. EXIF Patient-to-Photo Mapper Script

The script [map_photos.js](file:///d:/VS/Capstone/data%20collection/flir-mapper/map_photos.js) matches standalone FLIR JPEG images to patients by comparing their EXIF headers against the session time brackets in the exported CSV.

```
       Patient Session Start [   Image Taken   ] Patient Session Stop
  <--------- (Start - 5s) ------------ (Image Time) ------------ (Stop + 5s) --------->
```

### Mapping Logic
1. Read the exported CSV and extract `Session_Start_UTC` and `Session_Stop_UTC` for each record.
2. Read the EXIF `DateTimeOriginal` tag from each image in the `images/` directory.
   - *Note*: Cameras often write local time instead of UTC to EXIF. The parser extracts the raw datetime integer and normalizes it to UTC.
3. Compare the image timestamp against the patient session bracket with a **$\pm$ 5-second tolerance** to accommodate clock drift between the camera and the logging server:
   $$\text{Session Start} - 5\text{s} \le \text{Image Timestamp} \le \text{Session Stop} + 5\text{s}$$
4. If a match is found:
   - Create a folder under `mapped_images/` named: `{Record_Number}_{Patient_Name_Cleaned}` (with spaces replaced by underscores).
   - Copy the image into this folder.
5. If no match is found, append the photo details to `unmatched_images.csv` for manual inspection.

---

# 6. Interactive Visual Diagnostic Interface & Simulation

The frontend allows clinical staff or users to test for Type 2 Diabetes via an interactive dashboard.

### A. Four-Slot Drop Zone
- File upload targets for: **Feet**, **Hands**, **Medial Canthus (Face)**, and **Tongue**.
- Show placeholder wireframe silhouettes representing each region.

### B. Interactive Heatmap Inspector
- A canvas renders the uploaded images.
- Hovering or clicking on pixels performs real-time color extraction:
  - Hot pixels (Red/Yellow) $\rightarrow$ mapped to higher simulated temperatures ($32^\circ\text{C} - 36^\circ\text{C}$).
  - Cool pixels (Blue/Purple) $\rightarrow$ mapped to lower simulated temperatures ($26^\circ\text{C} - 30^\circ\text{C}$).
  - Displays localized temperature readouts (e.g., *Right Sole: 28.1°C*).

### C. Live Diagnostic Scanning
- Shows a glowing scan-line sweeping across images.
- Appends simulated analysis metrics to a console output:
  - `[INFO] Parsing medial canthus thermal baseline...`
  - `[INFO] Extremity temperature differential calculated: -4.1°C`

### D. Prediction Output
- **Blood Glucose Dial**: Radial gauge outputting values (e.g., 152 mg/dL) with safety zones (Normal: Green, Elevated: Yellow, High: Red).
- **T2D Status Indicator**: High-visibility badge indicating risk status.

---

# 7. Multi-Modal CNN Model Architecture (Training Specs)

To process both the visual images and tabular patient/environmental logs, the final model employs a **Late Fusion Multi-Modal Network**.

```mermaid
graph TD
    %% Image Stream
    subgraph Visual CNN Stream (Pre-trained Backbone)
        I1[Feet Thermal Image] --> SharedCNN[Shared ResNet/MobileNet Backbone]
        I2[Hands Thermal Image] --> SharedCNN
        I3[Face Thermal Image] --> SharedCNN
        I4[Tongue Thermal Image] --> SharedCNN
        SharedCNN --> VF[Combined Visual Feature Vector]
    end

    %% Tabular Stream
    subgraph Tabular MLP Stream
        TabularInputs[Glucose Type, HbA1c, Emissivity, Temp, Humidity, Dist] --> TabMLP[Multi-Layer Dense Network]
        TabMLP --> TF[Tabular Feature Vector]
    end

    %% Fusion Network
    VF & TF --> FusionConcat[Concatenation Layer]
    FusionConcat --> DenseFC[Joint Dense Layers + Dropout]
    DenseFC --> RegHead[Regression: Glucose Level mg/dL]
    DenseFC --> ClsHead[Classification: Diabetic Status 0/1]
```

### Feature Pipeline
- **Visual Features**: The 4 thermal images are resized to $224 \times 224 \times 3$ and processed by a pre-trained feature extractor (e.g., MobileNetV3) with shared weights.
- **Tabular Features**:
  - Continuous variables (HbA1c, emissivity, relative humidity, atmospheric temperature, distance) are standardized via Z-score normalization.
  - Categorical variables (glucose type: fasting, random, etc.) are one-hot encoded.
  - Fed through fully-connected layers ($64 \rightarrow 32$ channels) with ReLU activations.
- **Fusion Layer**: Concatenates visual vector ($128$ dimensions) and tabular vector ($32$ dimensions).
- **Target Outputs**:
  - **Blood Glucose**: Linear regression head.
  - **T2D Status**: Sigmoid binary classification head.

---

# 8. Data Scarcity & Collection Pipeline Strategy

### 8.1 Custom Data Collection
Due to the absence of public datasets with this configuration, the [FLIR_Local.html](file:///d:/VS/Capstone/data%20collection/FLIR_Local.html) portal serves as the primary dataset collection terminal. 

### 8.2 Parameter Tuning Device
To support setups where the camera does not natively record relative humidity or atmospheric temperature in EXIF, the system interface allows manual entry of these variables. A hardware physical sensor (Tuning Device) can transmit these conditions to the logging application automatically via a serial or local network interface.

### 8.3 Synthetic Dataset Generation
To develop and debug the training script prior to clinical data collection:
- We use a Python script to populate a mock `mapped_images/` folder with simulated thermal JPEGs.
- A dummy CSV file with clinically valid distributions is generated (e.g., high HbA1c and high glucose are correlated with reduced heat gradients in extremity images).

---

# 9. Interface Styling & Design System

The clinical dashboard adheres to a modern, medical-grade layout with specific visual parameters.

```css
:root {
  --bg: #F0F4F8;             /* Light clinical page background */
  --card: #FFFFFF;           /* Card container background */
  --border: #D1D9E0;         /* Card and input borders */
  --text: #1E293B;           /* Primary text */
  --muted: #64748B;          /* Labels and secondary descriptions */
  --accent: #2563EB;         /* Focus rings and links */
  --start: #16A34A;          /* Start button (Green) */
  --stop: #DC2626;           /* Stop button (Red) */
  --cancel: #6B7280;         /* Cancel button (Gray) */
  --badge-d-bg: #FEE2E2;     /* Diabetic badge background */
  --badge-d-fg: #991B1B;     /* Diabetic badge text */
  --badge-n-bg: #DCFCE7;     /* Non-diabetic badge background */
  --badge-n-fg: #166534;     /* Non-diabetic badge text */
}
```

### Layout Grid Specifications
- **Max Width**: `740px` (centered).
- **Card Containers**: Border radius `10px`, border `1px solid var(--border)`, padding `20px 24px`, shadow `0 1px 3px rgba(0,0,0,0.06)`.
- **Inputs**: Height `38px`, border radius `6px`, border `1px solid var(--border)`. Active focus: outline `3px solid rgba(37,99,235,0.15)`.
- **Custom Checkbox**: Standard checkbox is hidden. Replaced by a custom `20x20px` wrapper showing a white checkmark SVG on a `var(--accent)` background when selected.
