#pragma once
#include <Arduino.h>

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
);
