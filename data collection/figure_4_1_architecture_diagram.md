# FLIR T2D Diagnostic System — Full Architecture Diagram

> **Figure 4.1** — High-level three-phase system architecture: Collection, Mapping, and Inference.
> Blue = Implemented · Red = Planned · Green = Data/Storage · Amber = ML · Purple = Frontend UI

---

## System Overview

```mermaid
flowchart TD

    %% PHASE 1 — DATA COLLECTION
    subgraph P1["PHASE 1 — DATA COLLECTION  [Implemented]"]
        direction TB
        DR["Doctor / Clinician"]
        CAM["FLIR E96 Camera"]
        PTD["Param Tuning Device\nDHT22 / ESP32 sensor\nAuto-fills humidity and temp\n[PLANNED]"]
        LOGGER["Patient Logger Frontend\nFLIR_Local.html / index.html\n[Implemented]"]
        TIMER["Session Timer\nISO 8601 UTC brackets\nStart click to Stop click"]
        DB[("SQLite DB\nflir_logger.db\n[Implemented]")]
        IMGDIR["images/ folder\nFLIR*.jpeg\nSD Card / USB"]
        API["FastAPI\nPOST /api/patients"]

        DR -->|Fills patient form| LOGGER
        LOGGER -->|Start / Stop| TIMER
        TIMER --> DB
        DB --- API
        PTD -.->|Auto-populate fields| LOGGER
        CAM -->|Photos during session| IMGDIR
    end

    %% PHASE 2 — EXIF MAPPING
    subgraph P2["PHASE 2 — EXIF PHOTO MAPPING  [Implemented]"]
        direction TB
        CSV["flir_patients.csv\nexported from DB"]
        RAWIMG["images/ folder\nraw FLIR JPEGs"]
        MAPPER["map_photos.js  Node.js\nEXIF DateTimeOriginal\nparse to UTC epoch\nplus or minus 5s clock tolerance\n[Implemented]"]
        MATCHED["mapped_images/\n{id}_{name}/\nmatched output"]
        UNMATCHED["unmatched_images.csv\nrequires manual review"]
        BLABEL["[PLANNED] Body-Part Labeling Extension\nStrict shoot-order protocol\nOR future tagging UI\nto identify Feet / Hands / Face / Tongue"]

        CSV --> MAPPER
        RAWIMG --> MAPPER
        MAPPER -->|Match found| MATCHED
        MAPPER -->|No match| UNMATCHED
        BLABEL -. planned .-> MATCHED
    end

    %% PHASE 3 — ML TRAINING
    subgraph P3["PHASE 3 — ML TRAINING PIPELINE  [Planned]"]
        direction TB

        subgraph DataPrep["Data Preparation  [Planned]"]
            SYNTH["synth_gen.py\nSynthetic thermal JPEGs\nclinically valid mock CSV"]
            DATASET["dataset.py\nFLIRDataset PyTorch\nDataLoader batching"]
            PREPROC["Preprocessing\nResize 224x224\nZ-score normalization\nOne-Hot Glucose Type"]
        end

        subgraph VisStream["Visual CNN Stream  [Planned]"]
            direction TB
            IMGS["4 Thermal Images\nFeet 224x224x3\nHands 224x224x3\nFace 224x224x3\nTongue 224x224x3"]
            BACKBONE["Shared CNN Backbone\nMobileNetV3 / ResNet18\npre-trained on ImageNet\nShared weights across 4 inputs"]
            GAP["Global Average Pooling\n128-dim visual embedding"]
            IMGS --> BACKBONE --> GAP
        end

        subgraph TabStream["Tabular MLP Stream  [Planned]"]
            direction TB
            TABINPUT["Tabular Inputs\nHbA1c  |  Emissivity\nHumidity  |  Atmos Temp\nDistance  |  Glucose Type"]
            NORM["Z-score Normalization\nOne-Hot Encoding"]
            MLP["Dense 64 + BatchNorm + ReLU\nDense 32 + BatchNorm + ReLU\n32-dim tabular embedding"]
            TABINPUT --> NORM --> MLP
        end

        FUSION["FUSION LAYER  [Planned]\nConcatenate  128 + 32 = 160-dim\nDense 128 + Dropout 0.3 + ReLU\nDense 64  + Dropout 0.2 + ReLU"]

        REGHEAD["Regression Head  [Planned]\nDense 1 Linear\nPredicts: Blood Glucose mg/dL\nLoss: MSELoss  |  Metric: MAE, R2"]
        CLSHEAD["Classification Head  [Planned]\nDense 1 Sigmoid\nPredicts: Diabetic Status 0 or 1\nLoss: BCELoss  |  Metric: AUC-ROC, F1"]

        WEIGHTS[("Trained Weights\n.pt file\n[Planned]")]

        SYNTH --> DATASET
        DATASET --> PREPROC
        PREPROC --> VisStream
        PREPROC --> TabStream
        GAP --> FUSION
        MLP --> FUSION
        FUSION --> REGHEAD
        FUSION --> CLSHEAD
        REGHEAD --> WEIGHTS
        CLSHEAD --> WEIGHTS
    end

    %% BACKEND
    subgraph BACK["BACKEND  [Implemented]"]
        direction TB
        FASTAPI["FastAPI Server\nmain.py :8000\n0.0.0.0 bind  clinic Wi-Fi"]
        NODE["Node/Express Server\nserver.js :3000\nbetter-sqlite3  alternate"]
        DBBACK[("SQLite  flir_logger.db\npatients table")]
        ENDPOINTS["API Endpoints\nPOST   /api/patients         201\nGET    /api/patients         200\nDELETE /api/patients/:id  200 or 404\nGET    /api/export/csv    text/csv"]
        VALIDATION["Validation Rules\nname: non-empty after strip\ndiabetic: exactly 0 or 1 integer\nglucose / hba1c: positive float or NULL\nglucose_type: required if glucose present\nsession_stop greater than session_start enforced"]

        FASTAPI & NODE --- DBBACK
        DBBACK --- ENDPOINTS
        ENDPOINTS --- VALIDATION
    end

    %% DIAGNOSTIC FRONTEND
    subgraph FRONT["DIAGNOSTIC FRONTEND — FLIR_Predictor.html  [Planned]"]
        direction TB
        DROPZONE["4-Slot Drop Zone\nFeet  |  Hands  |  Face  |  Tongue\nwireframe silhouette placeholders"]
        CANVAS["Heatmap Canvas Inspector\nhover pixel to color extraction to simulated temp C\nscan-line animation on Analyze click"]
        DIAL["Blood Glucose Dial  Radial Gauge\n152 mg/dL  |  Green / Yellow / Red zones"]
        BADGE["T2D Risk Badge\nHIGH RISK Diabetic\nLOW RISK Non-Diabetic"]
        SIMENGINE["Simulation Engine\ndifferential = avg face_temp minus avg feet+hands_temp\nglucose_pred = 90 + differential x 20 + asymmetry x 15\nReplaced by /api/predict when model is ready"]
        CONSOLE["Console Log Output\nINFO Parsing medial canthus thermal baseline\nINFO Extremity differential: minus 4.1 C"]
        PREDICT["FastAPI  /api/predict  Endpoint\nPyTorch weights loaded server-side\nReal CNN predictions replace simulation\n[Planned]"]
        COLORMAP["Pixel Color to Temperature Map\nRed/Orange: 34-36 C  hot\nYellow:     32-34 C\nGreen:      30-32 C\nCyan:       28-30 C\nBlue/Purple: 26-28 C  cold"]

        DROPZONE --> CANVAS
        CANVAS --> SIMENGINE
        SIMENGINE --> DIAL & BADGE & CONSOLE
        PREDICT -.->|when model ready replaces simulation| SIMENGINE
    end

    %% CROSS-SECTION CONNECTIONS
    DB -->|Export CSV| CSV
    IMGDIR --> RAWIMG
    MATCHED -->|mapped_images + CSV| DATASET
    WEIGHTS -.->|Trained weights loaded| PREDICT
    DB -.->|POST /api/patients| FASTAPI

    %% STYLES
    classDef impl    fill:#1F3A5F,stroke:#58A6FF,color:#A8D8FF
    classDef planned fill:#4A1010,stroke:#FF7B72,color:#FFB3AE
    classDef data    fill:#0D3320,stroke:#56D364,color:#86EFAC
    classDef ml      fill:#3A2800,stroke:#E3B341,color:#FDE68A
    classDef ui      fill:#1E0A3C,stroke:#C4B5FD,color:#DDD6FE

    class LOGGER,TIMER,MAPPER,FASTAPI,NODE,ENDPOINTS,VALIDATION,API impl
    class PTD,BLABEL,SYNTH,DATASET,PREPROC,BACKBONE,GAP,IMGS,TABINPUT,NORM,MLP,FUSION,REGHEAD,CLSHEAD,DROPZONE,CANVAS,DIAL,BADGE,SIMENGINE,CONSOLE,PREDICT planned
    class DB,IMGDIR,CSV,RAWIMG,MATCHED,UNMATCHED,DBBACK,WEIGHTS data
    class COLORMAP ui
```

---

## Color Legend

| Color | Meaning |
|---|---|
| Blue border | **Implemented** — code exists and works |
| Red border | **Planned** — to be built |
| Green border | **Data / Storage** — files, databases, exports |
| Amber border | **ML / Model** — training pipeline components |
| Purple border | **Frontend UI** — diagnostic dashboard components |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| SQLite over PostgreSQL | Zero-config, single file, runs on clinic PC without a separate DB process |
| Shared CNN weights across 4 images | Reduces parameter count; forces backbone to learn universal thermal features |
| Late Fusion not early or intermediate | Visual and tabular data have different scales; each branch develops its own representation before merging |
| session_start and session_stop stored as TEXT | ISO 8601 strings sort and compare correctly as text; timezone-unambiguous |
| Plus or minus 5s EXIF tolerance | Handles clock drift between FLIR E96 and clinic PC; tunable via bufferMs constant |
| Camera parameters as model inputs | Lets the model learn the implicit emissivity/humidity correction from data |
| No login / auth | Clinic-internal tool on a trusted LAN; auth adds friction with no real security gain |
