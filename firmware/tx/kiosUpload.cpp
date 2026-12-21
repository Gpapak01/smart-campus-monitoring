#include "kiosUpload.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>

static const char* KIOS_HOST = "kiosapps.ucy.ac.cy";
static const char* KIOS_PATH = "/kiosiot/channels/addfielddata/";

// Minimal URL encode (good enough for IDs etc.)
static String urlEncode(const String& s) {
  String out;
  out.reserve(s.length() * 3);
  const char* hex = "0123456789ABCDEF";
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (isalnum((unsigned char)c) || c == '_' || c == '-') out += c;
    else {
      out += '%';
      out += hex[(c >> 4) & 0xF];
      out += hex[c & 0xF];
    }
  }
  return out;
}

bool kiosUploadTelemetry(
  const char* writeApiKey,
  unsigned long seq,
  const char* id,
  float pm1, float pm25, float pm4, float pm10,
  float voc, float nox,
  float sen_t, float sen_h,
  const char* bme_t, const char* bme_h, const char* press,
  float ax, float ay, float az,
  int batt
) {
  if (WiFi.status() != WL_CONNECTED) return false;

  WiFiClientSecure client;
  client.setTimeout(15000);
  client.setInsecure();

  HTTPClient http;

  // IMPORTANT: these names MUST match your Channel field names exactly
  String url = String("https://") + KIOS_HOST + KIOS_PATH + "?api_key=" + writeApiKey;

url += "&SEQ="   + String(seq);
url += "&ID="    + urlEncode(String(id));

url += "&PM1="   + String(pm1, 1);
url += "&PM2.5="  + String(pm25, 1);
url += "&PM4="   + String(pm4, 1);
url += "&PM10="  + String(pm10, 1);

url += "&VOC="   + String(voc, 1);
url += "&NOx="   + String(nox, 1);

url += "&SEN_T=" + String(sen_t, 1);
url += "&SEN_H=" + String(sen_h, 1);

url += "&BME_T=" + String(bme_t);
url += "&BME_H=" + String(bme_h);
url += "&PRESS=" + String(press);

url += "&AX="    + String(ax, 2);
url += "&AY="    + String(ay, 2);
url += "&AZ="    + String(az, 2);

url += "&BATT="  + String(batt);



  if (!http.begin(client, url)) {
    Serial.println("KIOS: http.begin() failed");
    return false;
  }

  int code = http.GET();
  Serial.printf("KIOS HTTP status: %d\n", code);

  if (code > 0) {
    String body = http.getString();
    Serial.println("KIOS body: " + body);
  }

  http.end();
  return (code == 200);
}
