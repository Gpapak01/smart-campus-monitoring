#pragma once
#include <Arduino.h>

void initLoraTX();
void pollLoraTX();
void sendConditions(uint32_t sequence, float temperature, float humidity, float voc);
