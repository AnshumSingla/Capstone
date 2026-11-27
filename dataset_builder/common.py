"""Shared paths, config loading and image helpers for the dataset builder."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
CAPSTONE = ROOT.parent
DATA = ROOT / "data"
PUBLIC = DATA / "public"
UNIFIED = DATA / "unified"
CONFIG_PATH = ROOT / "config" / "effect_sizes.yaml"

DS001_DIR = CAPSTONE / "model" / "data" / "ThermoDataBase"
OWN_CSV = CAPSTONE / "data collection" / "flir-mapper" / "flir_patients_local.csv"
OWN_IMAGES = CAPSTONE / "data collection" / "flir-mapper" / "mapped_images"

SITES = ("feet", "hands", "face", "tongue")

# Same columns as the logger's flir_patients_local.csv, plus provenance/demographics.
LOGGER_COLUMNS = [
    "Record_Number", "Patient_Name", "Diabetic", "Glucose_mgdL", "Glucose_Type", "HbA1c_pct",
    "Emissivity", "Relative_Humidity_pct", "Atmospheric_Temp_C", "Object_Distance_m",
    "Session_Start_UTC", "Session_Stop_UTC", "Duration_Seconds", "Created_At",
]
EXTRA_COLUMNS = ["subject_id", "age", "sex", "bmi", "source", "split"]


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(path=CONFIG_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def v(entry):
    """Return the numeric value of a config entry ({value: x, ...} or plain number)."""
    return entry["value"] if isinstance(entry, dict) else entry


def read_flir(path, orient=True):
    """Decode a FLIR radiometric JPEG to deg C using the existing helper in data collection/.

    orient=True applies the JPEG's EXIF orientation (FLIR stores some shots rotated).
    """
    sys.path.insert(0, str(CAPSTONE / "data collection" / "flir-mapper"))
    from flir_radiometric import read_flir as _read
    temp, meta = _read(str(path))
    if orient:
        o = Image.open(path).getexif().get(0x0112, 1)
        temp = {3: np.rot90(temp, 2), 6: np.rot90(temp, -1), 8: np.rot90(temp, 1)}.get(o, temp)
    return np.ascontiguousarray(temp, dtype=np.float32), meta


def _inferno_lut():
    try:
        from matplotlib import colormaps
        return (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    except Exception:
        g = np.linspace(0, 255, 256).astype(np.uint8)
        return np.stack([g, (g * 0.6).astype(np.uint8), (255 - g) // 3], axis=1)


_LUT = None


def save_preview(temp, path, lo=None, hi=None):
    """Save a false-colour PNG of a temperature array (for humans only; train on the .npy)."""
    global _LUT
    if _LUT is None:
        _LUT = _inferno_lut()
    lo = np.percentile(temp, 1) if lo is None else lo
    hi = np.percentile(temp, 99.5) if hi is None else hi
    idx = np.clip((temp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(_LUT[idx]).save(path)
