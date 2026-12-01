/*
  T2D thermal screening: clinical-data node for ESP32 (Arduino core 2.x or 3.x)

  Publishes one JSON reading over BOTH channels:
    - Bluetooth LE (preferred): service 6e1f0001-..., characteristic 6e1f0002-... (READ + NOTIFY)
      The web page connects with Web Bluetooth (Chrome/Edge) and reads the JSON.
    - WiFi (fallback): GET http://<esp32-ip>/clinical  -> same JSON
                       GET http://<esp32-ip>/set?age=52&sex=M&height=170&weight=72  -> set patient fields
                       mDNS name: http://t2d-esp32.local/clinical

  JSON: {"device":"T2D-ESP32","age":52,"sex":"M","height_cm":170,"weight_kg":72.4,"bmi":25.1,
         "room_temp_c":24.6,"humidity_pct":48,"distance_m":0.98,"ts":123456}

  Sensors (each optional; set the #define to 0 if not fitted, then a simulated value is sent in DEMO_MODE):
    DHT22  room temperature + humidity   data -> GPIO 4            (library: "DHT sensor library" by Adafruit)
    HC-SR04 camera-to-patient distance   trig -> GPIO 5, echo -> GPIO 18 (use a 5V->3.3V divider on echo)
    HX711 + load cell (weighing scale)   DT -> GPIO 16, SCK -> GPIO 17 (library: "HX711" by Bogdan Necula)

  Patient fields that a sensor cannot measure (age, sex, height) are set from the Serial Monitor
  (115200 baud: "age 52", "sex M", "height 170", "weight 72.5", "show") or with /set over WiFi.

  Research prototype; not a medical device.
*/
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// ------------------------------------------------------------------ configuration
#define WIFI_SSID      ""            // your WiFi; leave "" to run as an access point "T2D-ESP32" (192.168.4.1)
#define WIFI_PASS      ""
#define AP_PASS        "t2dscreen"   // password of the fallback access point (8+ chars)
#define USE_DHT22      1
#define USE_HCSR04     1
#define USE_HX711      0
#define DEMO_MODE      1             // send plausible simulated values for sensors that are missing or fail
#define HX711_SCALE    -7050.0f      // calibrate with a known weight
#define READ_EVERY_MS  2000

#define PIN_DHT   4
#define PIN_TRIG  5
#define PIN_ECHO  18
#define PIN_HX_DT 16
#define PIN_HX_SCK 17

#define SVC_UUID "6e1f0001-7c3a-4b8e-9d2a-5a1c0e7d2b10"
#define CHR_UUID "6e1f0002-7c3a-4b8e-9d2a-5a1c0e7d2b10"

#if USE_DHT22
#include <DHT.h>
DHT dht(PIN_DHT, DHT22);
#endif
#if USE_HX711
#include <HX711.h>
HX711 scale;
#endif

// ------------------------------------------------------------------ state
struct Reading {
  float age = NAN, height = NAN, weight = NAN, roomT = NAN, rh = NAN, dist = NAN;
  char sex = '?';
} cur;

WebServer http(80);
BLECharacteristic *chr = nullptr;
bool bleClient = false;
String lastJson;

class ServerCB : public BLEServerCallbacks {
  void onConnect(BLEServer *) override { bleClient = true; }
  void onDisconnect(BLEServer *s) override { bleClient = false; s->getAdvertising()->start(); }
};

// ------------------------------------------------------------------ sensors
float readDistance() {
#if USE_HCSR04
  digitalWrite(PIN_TRIG, LOW); delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH); delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long us = pulseIn(PIN_ECHO, HIGH, 30000);   // 30 ms = ~5 m
  if (us > 0) return us * 0.000343f / 2.0f;           // metres
#endif
  return NAN;
}

float jitter(float base, float spread) { return base + spread * ((esp_random() % 2001) / 1000.0f - 1.0f); }

void readSensors() {
  float t = NAN, h = NAN, w = NAN;
#if USE_DHT22
  t = dht.readTemperature(); h = dht.readHumidity();
#endif
#if USE_HX711
  if (scale.is_ready()) w = scale.get_units(5);
  if (!isnan(w) && w < 2) w = NAN;                     // nobody on the scale
#endif
  float d = readDistance();
#if DEMO_MODE
  if (isnan(t)) t = jitter(24.5, 0.3);
  if (isnan(h)) h = jitter(50, 3);
  if (isnan(d)) d = jitter(1.0, 0.05);
#endif
  cur.roomT = t; cur.rh = h; cur.dist = d;
  if (!isnan(w)) cur.weight = w;                       // keep a typed-in weight if there is no scale
}

// ------------------------------------------------------------------ JSON
void addNum(String &s, const char *k, float v, int dec) {
  if (isnan(v)) return;
  s += ",\""; s += k; s += "\":"; s += String(v, dec);
}

String buildJson() {
  String s = "{\"device\":\"T2D-ESP32\"";
  addNum(s, "age", cur.age, 0);
  if (cur.sex == 'M' || cur.sex == 'F') { s += ",\"sex\":\""; s += cur.sex; s += "\""; }
  addNum(s, "height_cm", cur.height, 1);
  addNum(s, "weight_kg", cur.weight, 1);
  if (!isnan(cur.height) && !isnan(cur.weight) && cur.height > 50)
    addNum(s, "bmi", cur.weight / ((cur.height / 100) * (cur.height / 100)), 1);
  addNum(s, "room_temp_c", cur.roomT, 1);
  addNum(s, "humidity_pct", cur.rh, 0);
  addNum(s, "distance_m", cur.dist, 2);
  s += ",\"ts\":"; s += String(millis());
  s += "}";
  return s;
}

void publish() {
  String j = buildJson();
  if (chr) {
    chr->setValue(j.c_str());
    // Only notify when something other than the timestamp changed; the page then does a full read.
    String a = j.substring(0, j.lastIndexOf(",\"ts\"")), b = lastJson.substring(0, lastJson.lastIndexOf(",\"ts\""));
    if (bleClient && a != b) chr->notify();
  }
  lastJson = j;
}

// ------------------------------------------------------------------ patient fields (Serial + /set)
bool setField(String k, String v) {
  k.trim(); k.toLowerCase(); v.trim();
  if (k == "age") cur.age = v.toFloat();
  else if (k == "sex") { char c = toupper(v.charAt(0)); cur.sex = (c == 'M' || c == 'F') ? c : '?'; }
  else if (k == "height") cur.height = v.toFloat();
  else if (k == "weight") cur.weight = v.toFloat();
  else if (k == "clear") { cur.age = cur.height = cur.weight = NAN; cur.sex = '?'; }
  else return false;
  publish();
  return true;
}

void handleSerial() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n'); line.trim();
  if (line == "show") { Serial.println(buildJson()); return; }
  int sp = line.indexOf(' ');
  String k = sp < 0 ? line : line.substring(0, sp), v = sp < 0 ? "" : line.substring(sp + 1);
  Serial.println(setField(k, v) ? "ok " + buildJson() : "commands: age N | sex M/F | height CM | weight KG | clear | show");
}

void cors() { http.sendHeader("Access-Control-Allow-Origin", "*"); http.sendHeader("Cache-Control", "no-store"); }

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(50);
#if USE_DHT22
  dht.begin();
#endif
#if USE_HCSR04
  pinMode(PIN_TRIG, OUTPUT); pinMode(PIN_ECHO, INPUT);
#endif
#if USE_HX711
  scale.begin(PIN_HX_DT, PIN_HX_SCK); scale.set_scale(HX711_SCALE); scale.tare();
#endif

  // WiFi: join the configured network, else start an access point
  if (strlen(WIFI_SSID)) {
    WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID, WIFI_PASS);
    for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) delay(250);
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("WiFi IP: "); Serial.println(WiFi.localIP());
  } else {
    WiFi.mode(WIFI_AP); WiFi.softAP("T2D-ESP32", AP_PASS);
    Serial.print("Access point T2D-ESP32, IP: "); Serial.println(WiFi.softAPIP());
  }
  if (MDNS.begin("t2d-esp32")) MDNS.addService("http", "tcp", 80);

  http.on("/clinical", HTTP_GET, [] { cors(); http.send(200, "application/json", buildJson()); });
  http.on("/set", HTTP_GET, [] {
    for (int i = 0; i < http.args(); i++) setField(http.argName(i), http.arg(i));
    cors(); http.send(200, "application/json", buildJson());
  });
  http.on("/", HTTP_GET, [] { cors(); http.send(200, "text/plain", "T2D-ESP32: GET /clinical, GET /set?age=&sex=&height=&weight="); });
  http.begin();

  // Bluetooth LE
  BLEDevice::init("T2D-ESP32");
  BLEDevice::setMTU(517);
  BLEServer *srv = BLEDevice::createServer();
  srv->setCallbacks(new ServerCB());
  BLEService *svc = srv->createService(SVC_UUID);
  chr = svc->createCharacteristic(CHR_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  chr->addDescriptor(new BLE2902());
  svc->start();
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SVC_UUID);
  adv->setScanResponse(true);
  BLEDevice::startAdvertising();
  Serial.println("BLE advertising as T2D-ESP32. Serial commands: age 52 | sex M | height 170 | weight 72 | show");

  readSensors(); publish();
}

unsigned long lastRead = 0;
void loop() {
  http.handleClient();
  handleSerial();
  if (millis() - lastRead > READ_EVERY_MS) { lastRead = millis(); readSensors(); publish(); }
}
