#pragma once
#include <Arduino.h>

bool connectUcyWifiEnterprise(const char* ssid, const char* identity, const char* password, uint32_t timeoutMs = 20000);
