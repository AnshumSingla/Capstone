# Web app: model showcase + clinical interface

A single-page site for running the screening model, plus an ESP32 node that supplies clinical data over Bluetooth LE or WiFi.

```
webapp/
  server.py                         local server: serves the page, runs the model, stores run history
  index.html                        the single page: New test · Results · History
  esp32/t2d_clinical/t2d_clinical.ino   ESP32 firmware (BLE + WiFi)
  runs/runs.jsonl                   run history (gitignored: it can hold patient data)
```

## Start

```
"data collection/.venv/Scripts/python.exe" webapp/server.py
```

Open **http://localhost:8000** in Chrome or Edge. Web Bluetooth only works in Chromium browsers and only in a secure context; `localhost` counts as one.

- **New test**:
  - Drop thermal images into any of the five slots (Foot 1, Foot 2, Hands, Face, Tongue). Use a FLIR radiometric `.jpg` straight from the camera, or a `.npy` temperature map in °C.
  - Or pick a D1 subject in the demo list. "★ held out" subjects were not used to fit the final model's weights.
  - Then fill in the session and clinical data, or read the clinical data from the ESP32.
- **Results**:
  - risk gauge (0.5 = validated threshold), the result, and the cross-validated AUC, sensitivity and specificity for that combination of inputs
  - the images exactly as the model saw them (masked, upright, °C colour scale), with per-site attention
  - ground truth for D1 demo subjects
- **History**: every run, with patient ID, operator and notes. **Export CSV** downloads it.

### Phone or tablet

```
"data collection/.venv/Scripts/python.exe" webapp/server.py --lan
```

This prints a LAN address (e.g. `http://192.168.1.20:8000`); open it on the phone. Phones refuse Web Bluetooth on plain `http`, so on a phone either use the **WiFi** option for the ESP32, or serve over HTTPS:

```
mkdir webapp/certs
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=t2d" -keyout webapp/certs/key.pem -out webapp/certs/cert.pem
"data collection/.venv/Scripts/python.exe" webapp/server.py --lan --cert webapp/certs/cert.pem --key webapp/certs/key.pem
```

Accept the self-signed certificate warning once on the phone. Web Bluetooth works in Chrome on Android; iOS browsers do not support it, so use WiFi there.

## ESP32 clinical node

**Arduino IDE setup**
- Board package "esp32" by Espressif.
- Board: ESP32 Dev Module.
- **Tools → Partition Scheme → Huge APP (3MB No OTA)**: BLE + WiFi does not fit the default partition.

**Libraries**
- "DHT sensor library" (Adafruit).
- "HX711" (Bogdan Necula), only if you fit a scale.

**Wiring** (each sensor optional; set its `USE_...` define to 0 if it is not fitted)

| Sensor | Measures | Pins |
|---|---|---|
| DHT22 | room temperature, humidity | data → GPIO 4 |
| HC-SR04 | camera-to-patient distance | trig → GPIO 5, echo → GPIO 18 (divide 5 V echo down to 3.3 V) |
| HX711 + load cell | weight | DT → GPIO 16, SCK → GPIO 17 |

**Test without sensors.** `DEMO_MODE 1` sends realistic simulated values for any missing sensor, so the whole flow can be tested with a bare ESP32.

**Patient fields.** Age, sex and height can't be measured, so set them in one of two ways:
- Serial Monitor (115200 baud): `age 52`, `sex M`, `height 170`, `weight 72.5`, `show`, `clear`
- Over WiFi: `http://<esp32-ip>/set?age=52&sex=M&height=170`

BMI is computed from height and weight.

**Bluetooth (preferred).** On the page, open **Clinical data → Bluetooth → Connect ESP32**, choose **T2D-ESP32**, and the fields fill in (blue, marked "ESP32"). The ESP32 notifies on every change and the page reads the new values.

**WiFi (fallback)**
- Put your network in `WIFI_SSID` / `WIFI_PASS`, flash, and read the IP from the Serial Monitor.
- Or leave `WIFI_SSID` empty: the ESP32 then starts its own access point **T2D-ESP32** (password `t2dscreen`, IP `192.168.4.1`), and the computer joins it.
- On the page: **WiFi → enter the IP (or `t2d-esp32.local`) → Read**, and optionally "Refresh every 3 s".
- The server fetches `http://<ip>/clinical` itself, so no CORS setup is needed.

JSON sent on both channels:

```json
{"device":"T2D-ESP32","age":52,"sex":"M","height_cm":170.0,"weight_kg":72.4,"bmi":25.1,
 "room_temp_c":24.6,"humidity_pct":48,"distance_m":0.98,"ts":123456}
```

If a different device should feed the page, it can send these keys. The page also accepts `height`, `weight`, `temperature`, `humidity` and `distance`.

## Caveats

This is a research prototype and not a diagnostic device:
- Real validation exists only for feet (D1, cross-validated, with the age confound described in the paper).
- Hands, face and tongue are trained on synthetic data and shown as "unvalidated".
- The glucose estimate is not validated on real patients.
