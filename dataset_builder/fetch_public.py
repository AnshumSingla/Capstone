"""Download and organise the public datasets the builder uses.

    python fetch_public.py --all            # NHANES + PhysioNet + DS-001 index + D1 check
    python fetch_public.py --nhanes --physionet
    python fetch_public.py --d1             # prints instructions or parses a downloaded zip

Each source lands in its own folder under data/public/. Parsing only reads data
(CSV/XPT); nothing from a download folder is executed or imported.
"""
import argparse
import hashlib
import re
import zipfile

import numpy as np
import pandas as pd
import requests

from common import DS001_DIR, PUBLIC

NHANES_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
NHANES_FILES = ["P_DEMO", "P_BMX", "P_GHB", "P_GLU", "P_DIQ"]  # 2017-Mar 2020 pre-pandemic
PHYSIONET_BASE = "https://physionet.org/files/face-oral-temp-data/1.0.0/"
PHYSIONET_FILES = ["FLIR_groups1and2.csv", "ICI_groups1and2.csv", "LICENSE.txt"]

FOOT_RE = re.compile(r"^(CG|DM)(\d{3})_([MF])_([LR])$", re.I)


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get  {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def fetch_nhanes():
    """NHANES 2017-2020: real joint distribution of age, sex, BMI, HbA1c, fasting glucose, diabetes dx."""
    out = PUBLIC / "nhanes"
    print("[NHANES] CDC, public domain")
    frames = {}
    for name in NHANES_FILES:
        path = download(NHANES_BASE + name + ".xpt", out / f"{name}.xpt")
        frames[name] = pd.read_sas(path, format="xport")
    df = frames["P_DEMO"][["SEQN", "RIDAGEYR", "RIAGENDR"]]
    df = df.merge(frames["P_BMX"][["SEQN", "BMXBMI"]], on="SEQN", how="left")
    df = df.merge(frames["P_GHB"][["SEQN", "LBXGH"]], on="SEQN", how="left")
    df = df.merge(frames["P_GLU"][["SEQN", "LBXGLU"]], on="SEQN", how="left")
    df = df.merge(frames["P_DIQ"][["SEQN", "DIQ010"]], on="SEQN", how="left")
    df = df.rename(columns={"RIDAGEYR": "age", "RIAGENDR": "sex_code", "BMXBMI": "bmi",
                            "LBXGH": "hba1c", "LBXGLU": "fasting_glucose", "DIQ010": "dx_told"})
    df = df[(df.age >= 18) & df.hba1c.notna() & df.bmi.notna()].copy()
    df["sex"] = df.sex_code.map({1.0: "M", 2.0: "F"})
    # ADA criteria or self-reported diagnosis
    df["diabetic"] = ((df.dx_told == 1) | (df.hba1c >= 6.5) | (df.fasting_glucose >= 126)).astype(int)
    df = df[["SEQN", "age", "sex", "bmi", "hba1c", "fasting_glucose", "diabetic"]]
    df.to_csv(out / "nhanes_adults.csv", index=False)
    print(f"  adults with HbA1c+BMI: {len(df)}  diabetic: {df.diabetic.sum()}  "
          f"with fasting glucose: {df.fasting_glucose.notna().sum()}")


def fetch_physionet():
    """PhysioNet Facial and Oral Temperature Data (D3), CC0."""
    out = PUBLIC / "physionet_face"
    print("[PhysioNet D3] face/oral temperatures, CC0")
    sums = download(PHYSIONET_BASE + "SHA256SUMS.txt", out / "SHA256SUMS.txt").read_text().split("\n")
    expected = {line.split()[1]: line.split()[0] for line in sums if len(line.split()) == 2}
    for name in PHYSIONET_FILES:
        path = download(PHYSIONET_BASE + name, out / name)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in expected and got != expected[name]:
            path.unlink()
            raise RuntimeError(f"checksum mismatch for {name}; deleted, rerun to retry")
    print("  checksums ok")


def index_ds001():
    """List only un-augmented DS-001 images (drops -rotated*/-sharpened copies that leak across splits)."""
    out = PUBLIC / "ds001"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(DS001_DIR.rglob("*.png")):
        m = FOOT_RE.match(p.stem)
        if not m:
            continue  # augmented copy
        grp, num, sex, side = m.groups()
        rows.append(dict(subject_id=f"{grp.upper()}{num}", sex=sex.upper(), side=side.upper(),
                         diabetic=int(grp.upper() == "DM"), path=str(p)))
    df = pd.DataFrame(rows).drop_duplicates(["subject_id", "side"])
    df.to_csv(out / "originals.csv", index=False)
    print(f"[DS-001] {len(df)} original foot images, {df.subject_id.nunique()} subjects "
          f"({df.groupby('subject_id').diabetic.first().sum()} diabetic)")


def fetch_d1():
    """Plantar Thermogram Database (D1). Needs a free IEEE account, so download is manual."""
    out = PUBLIC / "d1_plantar"
    zips = list(out.glob("*.zip"))
    if not zips:
        out.mkdir(parents=True, exist_ok=True)
        print("[D1] Plantar Thermogram Database needs a (free) IEEE DataPort login:\n"
              "  1. Open https://ieee-dataport.org/open-access/plantar-thermogram-database-study-diabetic-foot-complications\n"
              "  2. Log in, download the dataset zip\n"
              f"  3. Put the zip in {out}\n"
              "  4. Rerun: python fetch_public.py --d1")
        return
    raw = out / "raw"
    if not raw.exists():
        with zipfile.ZipFile(zips[0]) as z:
            for member in z.namelist():  # guard against path traversal
                if member.startswith("/") or ".." in member:
                    raise RuntimeError(f"unsafe path in zip: {member}")
            z.extractall(raw)
    parsed = out / "parsed"
    parsed.mkdir(exist_ok=True)
    rows = []
    for csv in sorted(raw.rglob("*.csv")):
        m = FOOT_RE.match(csv.stem)  # whole-foot temperature maps only, not angiosome crops
        if not m:
            continue
        grp, num, sex, side = m.groups()
        arr = pd.read_csv(csv, header=None, sep=None, engine="python").apply(pd.to_numeric, errors="coerce")
        arr = arr.to_numpy(np.float32)
        arr[arr <= 0] = np.nan  # D1 stores background as 0
        sid = f"{grp.upper()}{num}"
        np.save(parsed / f"{sid}_{side.upper()}.npy", arr)
        rows.append(dict(subject_id=sid, sex=sex.upper(), side=side.upper(),
                         diabetic=int(grp.upper() == "DM"), path=str(parsed / f"{sid}_{side.upper()}.npy")))
    if not rows:
        print("[D1] zip extracted but no CG###_X_L.csv style files found; check the layout in", raw)
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "index.csv", index=False)
    print(f"[D1] parsed {len(df)} foot temperature maps from {df.subject_id.nunique()} subjects "
          f"(expected 167 subjects)")
    xlsx = list(raw.rglob("*.xlsx"))
    if xlsx:
        meta = parse_d1_metadata(xlsx[0])
        meta.to_csv(out / "metadata.csv", index=False)
        print(f"[D1] metadata (age, sex, BMI, per-foot mean temps) for {len(meta)} subjects")


def parse_d1_metadata(path):
    """Per-subject sheet: Subject, Gender, Age, Weight, Height, IMC (BMI), then General/LCA/LPA/MCA/MPA/TCI per foot."""
    cols = ["subject_id", "sex", "age", "weight_kg", "height_m", "bmi",
            "R_general", "R_LCA", "R_LPA", "R_MCA", "R_MPA", "R_TCI",
            "L_general", "L_LCA", "L_LPA", "L_MCA", "L_MPA", "L_TCI"]
    parts = []
    for sheet, label in (("Control Group", 0), ("DM Group", 1)):
        s = pd.read_excel(path, sheet_name=sheet, header=None, skiprows=2).iloc[:, :len(cols)]
        s.columns = cols
        s = s[s.subject_id.astype(str).str.match(r"^(CG|DM)\d{3}$")].copy()
        s["diabetic"] = label
        parts.append(s)
    meta = pd.concat(parts, ignore_index=True)
    for c in cols[2:]:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta["sex"] = meta.sex.astype(str).str.strip().str.upper()
    return meta


def optional_instructions():
    print("[D4 Charlotte-ThermalFace] ~10k radiometric face images, large: "
          "https://github.com/TeCSAR-UNCC/UNCC-ThermalFace (download into data/public/charlotte_face/)")
    print("[D5 T2DM tongue, visible light] https://data.mendeley.com/datasets/hyb44jf936/2 "
          "(check licence; download into data/public/tongue_rgb/)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--nhanes", action="store_true")
    ap.add_argument("--physionet", action="store_true")
    ap.add_argument("--ds001", action="store_true")
    ap.add_argument("--d1", action="store_true")
    ap.add_argument("--optional", action="store_true", help="print D4/D5 instructions")
    a = ap.parse_args()
    if not any(vars(a).values()):
        a.all = True
    if a.all or a.nhanes:
        fetch_nhanes()
    if a.all or a.physionet:
        fetch_physionet()
    if a.all or a.ds001:
        index_ds001()
    if a.all or a.d1:
        fetch_d1()
    if a.all or a.optional:
        optional_instructions()


if __name__ == "__main__":
    main()
