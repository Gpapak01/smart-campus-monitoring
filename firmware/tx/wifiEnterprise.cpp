#include "wifiEnterprise.h"
#include <WiFi.h>

extern "C" {
  #include "esp_wpa2.h"
}

bool connectUcyWifiEnterprise(const char* ssid, const char* identity, const char* password, uint32_t timeoutMs)
{
  WiFi.disconnect(true);
  delay(200);

  WiFi.mode(WIFI_STA);

  esp_wifi_sta_wpa2_ent_set_identity((uint8_t*)identity, strlen(identity));
  esp_wifi_sta_wpa2_ent_set_username((uint8_t*)identity, strlen(identity));
  esp_wifi_sta_wpa2_ent_set_password((uint8_t*)password, strlen(password));

  esp_wifi_sta_wpa2_ent_enable();

  WiFi.begin(ssid);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < timeoutMs) {
    delay(250);
  }

  return (WiFi.status() == WL_CONNECTED);
}
