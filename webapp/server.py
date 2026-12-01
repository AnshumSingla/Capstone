"""Local showcase server for the T2D thermal screening model.

    "data collection/.venv/Scripts/python.exe" webapp/server.py          # then open http://localhost:8000

Standard library only (plus the model's own torch/numpy/PIL stack). It serves the single-page site
(webapp/index.html) and a small JSON API:

    GET  /api/health          model version, checkpoint, validated operating points
    GET  /api/samples         D1 subjects for demo runs (inner-validation subjects flagged)
    POST /api/predict         {files: {foot1|foot2|hands|face|tongue: {name, b64}}, sample_id?, clinical: {...}}
    GET  /api/runs            history of test runs (webapp/runs/runs.jsonl, gitignored)
    GET  /api/esp32?host=IP   reads clinical data from an ESP32 on the LAN (WiFi fallback to Web Bluetooth)

Bound to localhost by default: Web Bluetooth needs a secure context, and http://localhost counts as one.
Research prototype; not a diagnostic device.
"""
import argparse
import base64
import io
import ipaddress
import json
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
CAPSTONE = ROOT.parent
sys.path.insert(0, str(CAPSTONE / "model"))
from src.predict import DEFAULT_CKPT, run_predict  # noqa: E402

DATA = CAPSTONE / "dataset_builder" / "data" / "unified"
RUNS = ROOT / "runs" / "runs.jsonl"
SITES_IN = ("foot1", "foot2", "hands", "face", "tongue")
MAX_BODY = 40 * 1024 * 1024
LOCK = threading.Lock()  # one prediction at a time (torch + shared checkpoint)
RESEARCH_SITES = False  # --research-sites: also accept hands/face/tongue (synthetic-trained, not validated on people)
VALIDATED = "1 or 2 single-foot images, with or without clinical data (age and BMI), or clinical data alone"


# ---------------------------------------------------------------- helpers
def colormap_png(arr):
    """Model input (normalised, NaN background) -> PNG data URL in deg C with a fixed 20-36 C scale."""
    from matplotlib import cm
    from PIL import Image
    t = np.asarray(arr, np.float32) * 4.0 + 30.0
    bg = ~np.isfinite(arr) | (arr == 0)
    v = np.clip((np.nan_to_num(t, nan=20.0) - 20.0) / 16.0, 0, 1)
    rgba = (cm.inferno(v) * 255).astype(np.uint8)
    rgba[bg, 3] = 0
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def num(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def load_samples():
    if not (DATA / "patients.csv").exists():
        return []
    import pandas as pd
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(DATA / "patients.csv")
    real = df[df.source == "hybrid"]
    # Same split as model/src/train_final.py: these 34 subjects were not used to fit the final model's weights
    # (they chose its epoch and decision thresholds), so they are the fairest demo cases available.
    _, inner = train_test_split(real, test_size=0.2, stratify=real.Diabetic, random_state=42)
    held = set(inner.subject_id)
    out = []
    for r in real.itertuples():
        d = DATA / "images" / r.subject_id
        if not (d / "feet_L.npy").exists():
            continue
        out.append(dict(id=r.subject_id, diabetic=int(r.Diabetic), age=num(r.age), sex=r.sex, bmi=num(r.bmi),
                        atm=num(r.Atmospheric_Temp_C), humidity=num(r.Relative_Humidity_pct),
                        distance=num(r.Object_Distance_m), held_out=r.subject_id in held))
    out.sort(key=lambda s: (not s["held_out"], s["id"]))
    return out


SAMPLES = None


def samples():
    global SAMPLES
    if SAMPLES is None:
        SAMPLES = load_samples()
    return SAMPLES


def private_host(host):
    """Only talk to devices on the local network (the ESP32), never arbitrary internet hosts."""
    host = host.strip()
    if host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(host))
    except (OSError, ValueError):
        return False
    return ip.is_private and not ip.is_loopback


def predict(body):
    files = body.get("files") or {}
    c = body.get("clinical") or {}
    sample = None
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for site in SITES_IN:
            f = files.get(site)
            if not f:
                continue
            ext = Path(f.get("name", "x.jpg")).suffix.lower()
            if ext not in (".npy", ".jpg", ".jpeg"):
                raise ValueError(f"{site}: use a FLIR radiometric .jpg or a .npy temperature map (got {ext})")
            p = Path(tmp) / f"{site}{ext}"
            p.write_bytes(base64.b64decode(f["b64"].split(",")[-1]))
            paths[site] = str(p)
        research = RESEARCH_SITES or bool(body.get("research"))  # page toggle "Show research sites"
        extra = [s for s in ("hands", "face", "tongue") if s in paths]
        if extra and not research:
            raise ValueError(f"{', '.join(extra)}: these sites are trained on synthetic data only and have no "
                             f"validated operating point. Accepted inputs: {VALIDATED}.")
        if body.get("sample_id"):
            sample = next((s for s in samples() if s["id"] == body["sample_id"]), None)
            if sample is None:
                raise ValueError("unknown sample")
            d = DATA / "images" / sample["id"]
            paths.setdefault("foot1", str(d / "feet_L.npy"))
            paths.setdefault("foot2", str(d / "feet_R.npy"))
        feet = [paths[k] for k in ("foot1", "foot2") if k in paths] or None
        bmi = num(c.get("bmi"))
        if bmi is None and num(c.get("weight_kg")) and num(c.get("height_cm")):
            bmi = round(num(c["weight_kg"]) / (num(c["height_cm"]) / 100) ** 2, 1)
        sex = c.get("sex") if c.get("sex") in ("M", "F") else None
        age = num(c.get("age"))
        if (age is None) != (bmi is None) or (sex and age is None):
            raise ValueError("Clinical data is used only as a set: enter both age and BMI (or height and weight), "
                             "or clear the patient fields to run on the images alone.")
        if not feet and not extra and age is None:
            raise ValueError(f"Nothing to run. Accepted inputs: {VALIDATED}.")
        kw = dict(feet=feet, hands=paths.get("hands"), face=paths.get("face"), tongue=paths.get("tongue"),
                  age=num(c.get("age")), bmi=bmi, sex=sex, atm=num(c.get("room_temp_c")),
                  humidity=num(c.get("humidity_pct")), distance=num(c.get("distance_m")))
        t0 = time.time()
        with LOCK:
            try:
                result, seen = run_predict(**kw, return_inputs=True)
                if str(result["operating_point"]).startswith("unvalidated") and not research:
                    raise ValueError(f"This combination of inputs has no validated operating point. "
                                     f"Accepted inputs: {VALIDATED}.")
            except ValueError:
                raise
            except Exception as e:  # noqa: BLE001  (a plain photo has no FLIR radiometric block)
                if any(p.endswith((".jpg", ".jpeg")) for p in paths.values()):
                    raise ValueError("could not read temperatures from the .jpg: it must be a FLIR radiometric "
                                     f"image straight from the camera, not an edited or screenshot copy ({e})")
                raise
        ms = round((time.time() - t0) * 1000)
    run = dict(
        id=time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}",
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        label=body.get("label") or (sample["id"] if sample else "Uploaded images"),
        source=body.get("clinical_source") or "manual",
        patient_id=(body.get("patient_id") or "")[:40], operator=(body.get("operator") or "")[:40],
        notes=(body.get("notes") or "")[:200],
        research=bool(extra), sample=sample, clinical={k: v for k, v in dict(age=kw["age"], sex=sex, bmi=bmi, room_temp_c=kw["atm"],
                                                        humidity_pct=kw["humidity"],
                                                        distance_m=kw["distance"]).items() if v is not None},
        files={k: Path(files[k]["name"]).name for k in files if files.get(k)},
        result=result, ms=ms,
    )
    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run) + "\n")
    run["previews"] = {s: colormap_png(a) for s, a in seen.items()}
    return run


def read_runs(limit=50):
    if not RUNS.exists():
        return []
    lines = RUNS.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in reversed(lines) if x.strip()]


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "T2DThermal/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif u.path == "/api/health":
            import torch
            meta = torch.load(DEFAULT_CKPT, map_location="cpu", weights_only=False)["meta"]
            self.send_json(dict(ok=True, checkpoint=Path(DEFAULT_CKPT).parent.name, research_sites=RESEARCH_SITES,
                                validated=VALIDATED, thresholds=sorted(meta.get("thresholds", {})),
                                model_version=meta.get("version", 1), sites=meta.get("sites"),
                                expected=meta.get("expected_performance_cv", {})))
        elif u.path == "/api/samples":
            self.send_json(samples())
        elif u.path == "/api/runs":
            self.send_json(read_runs())
        elif u.path == "/api/runs.csv":
            import csv
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["time", "run_id", "patient_id", "operator", "notes", "sites_used", "clinical_source",
                        "age", "sex", "bmi", "room_temp_c", "humidity_pct", "distance_m", "risk_score", "risk",
                        "operating_point", "glucose_estimate_mgdl", "d1_subject", "d1_truth"])
            for r in reversed(read_runs(10 ** 6)):
                c, res, sm = r.get("clinical", {}), r["result"], r.get("sample") or {}
                w.writerow([r["time"], r["id"], r.get("patient_id", ""), r.get("operator", ""), r.get("notes", ""),
                            "+".join(res["sites_used"]), r["source"] if res["clinical_data_used"] else "",
                            *[c.get(k, "") for k in ("age", "sex", "bmi", "room_temp_c", "humidity_pct", "distance_m")],
                            res["risk_score"], res["risk"], res["operating_point"], res["glucose_estimate_mgdl"],
                            sm.get("id", ""), ("diabetic" if sm.get("diabetic") else "control") if sm else ""])
            data = buf.getvalue().encode("utf-8-sig")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="t2d_runs.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif u.path == "/api/esp32":
            host = (parse_qs(u.query).get("host") or [""])[0]
            if not host or not private_host(host):
                return self.send_json(dict(error="give the ESP32's local IP (e.g. 192.168.1.50) or name.local"), 400)
            try:
                with urllib.request.urlopen(f"http://{host}/clinical", timeout=4) as r:
                    self.send_json(json.loads(r.read().decode()))
            except Exception as e:  # noqa: BLE001
                self.send_json(dict(error=f"could not reach ESP32 at {host}: {e}"), 502)
        else:
            self.send_json(dict(error="not found"), 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_json(dict(error="not found"), 404)
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self.send_json(dict(error="upload too large"), 413)
        try:
            self.send_json(predict(json.loads(self.rfile.read(n) or b"{}")))
        except ValueError as e:
            self.send_json(dict(error=str(e)), 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send_json(dict(error=f"prediction failed: {e}"), 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="also serve to phones/tablets on the same network")
    ap.add_argument("--cert", help="TLS certificate (PEM) for HTTPS; needed for Web Bluetooth on a phone")
    ap.add_argument("--key", help="TLS private key (PEM)")
    ap.add_argument("--research-sites", action="store_true",
                    help="start with the page's 'Show research sites' toggle on (hands/face/tongue, unvalidated)")
    a = ap.parse_args()
    global RESEARCH_SITES
    RESEARCH_SITES = a.research_sites
    srv = ThreadingHTTPServer(("0.0.0.0" if a.lan else "127.0.0.1", a.port), Handler)
    scheme = "http"
    if a.cert:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(a.cert, a.key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        scheme = "https"
    print(f"T2D thermal showcase on {scheme}://localhost:{a.port}  (model: {Path(DEFAULT_CKPT).parent.name})")
    if a.lan:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            print(f"On a phone (same WiFi): {scheme}://{s.getsockname()[0]}:{a.port}")
            s.close()
        except OSError:
            pass
        if scheme == "http":
            print("Phones block Web Bluetooth on plain http: use the WiFi option there, or start with --cert/--key.")
    srv.serve_forever()


if __name__ == "__main__":
    main()
