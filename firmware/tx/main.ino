#include "boardInit.h"
#include <cstring>
#include "settings.h"

#include <WiFi.h>
#include <WiFiMulti.h>

#include "kiosUpload.h"
#include "wifiEnterprise.h"   // enterprise module

String hashedID;
uint32_t deviceID = 0;

static const uint32_t PERIOD_MS = 30000;  // 30seconds
static uint32_t lastTick = 0;
static bool headerPrinted = false;

WiFiMulti wifiMulti;
static bool hasPskNetwork = false;

static const uint32_t WIFI_RETRY_MS = 5000;
static uint32_t lastWifiTry = 0;
static bool wifiAnnounced = false;

enum WifiModeUsed { WIFI_NONE, WIFI_UCY_ENTERPRISE, WIFI_PSK_LIST };
static WifiModeUsed wifiModeUsed = WIFI_NONE;

// Print connection info (Serial only)
static void printWifiOk()
{
  Serial.printf("Wi-Fi OK: %s  RSSI=%ld  IP=%s\n",
                WiFi.SSID().c_str(),
                WiFi.RSSI(),
                WiFi.localIP().toString().c_str());
}

// ---------------- WIFI CONNECT (boot-time, bounded) ----------------
bool connectWifi(uint32_t timeout_ms = 5000)
{
  if (WiFi.status() == WL_CONNECTED) {
    wifiAnnounced = true;
    return true;
  }

  // 1) Try UCY Enterprise first
  if (USE_UCY_WIFI)
  {
    bool ok = connectUcyWifiEnterprise(UCY_SSID, UCY_IDENTITY, UCY_PASSWORD, timeout_ms);
    if (ok) {
      wifiModeUsed = WIFI_UCY_ENTERPRISE;
      wifiAnnounced = true;
      printWifiOk();
      return true;
    }
  }

  // 2) Fall back to PSK WiFiMulti list
  uint32_t start = millis();
  while (hasPskNetwork && millis() - start < timeout_ms)
  {
    if (wifiMulti.run() == WL_CONNECTED)
    {
      wifiModeUsed = WIFI_PSK_LIST;
      wifiAnnounced = true;
      printWifiOk();
      return true;
    }
    delay(250);
  }

  wifiAnnounced = false;
  wifiModeUsed = WIFI_NONE;
  return false;
}

// ---------------- WIFI ENSURE (non-blocking, retry every 5s) ----------------
void ensureWifiNonBlocking()
{
  if (WiFi.status() == WL_CONNECTED)
  {
    if (!wifiAnnounced)
    {
      printWifiOk();
      wifiAnnounced = true;
    }
    return;
  }

  wifiAnnounced = false;

  if (millis() - lastWifiTry < WIFI_RETRY_MS) return;
  lastWifiTry = millis();

  // Prefer UCY if enabled (even from NONE)
  if (USE_UCY_WIFI && (wifiModeUsed == WIFI_UCY_ENTERPRISE || wifiModeUsed == WIFI_NONE))
  {
    if (connectUcyWifiEnterprise(UCY_SSID, UCY_IDENTITY, UCY_PASSWORD, 10000)) {
      wifiModeUsed = WIFI_UCY_ENTERPRISE;
      wifiAnnounced = true;
      printWifiOk();
      return;
    }
  }

  // Otherwise try the PSK list
  if (hasPskNetwork && wifiMulti.run() == WL_CONNECTED) {
    wifiModeUsed = WIFI_PSK_LIST;
    wifiAnnounced = true;
    printWifiOk();
    return;
  }
}

void setup()
{
  initBoard();
  delay(500);

  Serial.println("=== TX FULL TELEMETRY ===");

  // Add WiFi credentials to WiFiMulti (PSK fallback list)
  for (const auto &network : WIFI_LIST) {
    if (network.ssid[0] && network.pass[0] && wifiMulti.addAP(network.ssid, network.pass)) {
      hasPskNetwork = true;
    }
  }

  // Short connect attempt at boot
  if (USE_UCY_WIFI || hasPskNetwork) connectWifi(8000);

  uint8_t deviceMac[8];
  BoardGetUniqueId(deviceMac);

  deviceID += (uint32_t)deviceMac[2] << 24;
  deviceID += (uint32_t)deviceMac[3] << 16;
  deviceID += (uint32_t)deviceMac[4] << 8;
  deviceID += (uint32_t)deviceMac[5];

  int IDLength = String(deviceID).length();
  hashedID = String(deviceID).substring(IDLength - 4);

  Serial.print("TX ID: ");
  Serial.println(hashedID);
  if (hashedID == "0036") initLoraTX();

  // OLED status
  cleanDisplay();
  displayMessage(0, 16, ("ID: " + hashedID).c_str());

  const char* modeText =
    (WiFi.status() == WL_CONNECTED)
      ? (wifiModeUsed == WIFI_UCY_ENTERPRISE ? "WiFi: UCY" :
         wifiModeUsed == WIFI_PSK_LIST      ? "WiFi: PSK" : "WiFi: OK")
      : "WiFi: ---";

  displayMessage(0, 32, modeText);
  delay(800);
}

void loop()
{
  pollLoraTX();
  if (USE_UCY_WIFI || hasPskNetwork) ensureWifiNonBlocking();

  if (millis() - lastTick < PERIOD_MS) return;
  lastTick = millis();

  static uint32_t seq = 0;
  static bool lenPrinted = false;

  if (!headerPrinted)
  {
    Serial.println("SEQ,ID,PM1,PM2.5,PM4,PM10,VOC,NOx,SEN_T,SEN_H,BME_T,BME_H,PRESS,AX,AY,AZ,BATT");
    headerPrinted = true;
  }

  if (sen55OK)
  {
    SensorData d = readSensorData();

    String bmeT = BMETemperature();
    String bmeH = BMEHumidity();
    String bmeP = BMEPressure();

    float ax = getAccelerationX();
    float ay = getAccelerationY();
    float az = getAccelerationZ();

    int batt = batteryPercentage();

    char line[256];
    seq++;

    snprintf(line, sizeof(line),
      "%lu,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%s,%s,%s,%.2f,%.2f,%.2f,%d",
      (unsigned long)seq,
      hashedID.c_str(),
      d.pm1p0, d.pm2p5, d.pm4p0, d.pm10p0,
      d.voc, d.nox,
      d.temperature, d.humidity,
      bmeT.c_str(), bmeH.c_str(), bmeP.c_str(),
      ax, ay, az,
      batt
    );

    if (!lenPrinted)
    {
      Serial.print("LEN=");
      Serial.println(strlen(line));
      lenPrinted = true;
    }

    Serial.println(line);
    if (d.valid) sendConditions(seq, d.temperature, d.humidity, d.voc);

    bool up = KIOS_WRITE_KEY[0] && kiosUploadTelemetry(
      KIOS_WRITE_KEY,
      (unsigned long)seq,
      hashedID.c_str(),
      d.pm1p0, d.pm2p5, d.pm4p0, d.pm10p0,
      d.voc, d.nox,
      d.temperature, d.humidity,
      bmeT.c_str(), bmeH.c_str(), bmeP.c_str(),
      ax, ay, az,
      batt
    );

    Serial.println(!KIOS_WRITE_KEY[0] ? "KIOS: not configured" : up ? "KIOS: upload OK" : "KIOS: upload FAIL");

    // OLED minimal
    cleanDisplay();
    displayMessage(0, 16, ("ID: " + hashedID).c_str());
    displayMessage(0, 32, ("PM2.5: " + String(d.pm2p5, 1)).c_str());
    displayMessage(0, 48, ("VOC:" + String(d.voc, 0) + " NOx:" + String(d.nox, 1)).c_str());
    displayMessage(80, 16, (String(batt) + "%").c_str());
  }
  else
  {
    seq++;
    Serial.printf("%lu,%s,SEN55_NOT_READY\n", (unsigned long)seq, hashedID.c_str());

    cleanDisplay();
    displayMessage(0, 16, ("ID: " + hashedID).c_str());
    displayMessage(0, 48, "SEN55 NOT READY");
  }
}
