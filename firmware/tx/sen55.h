#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include <U8g2lib.h>
#include "utilities.h"
#pragma once


struct SensorData
{
    float pm1p0;
    float pm2p5;
    float pm4p0;
    float pm10p0;
    float humidity;
    float temperature;
    float voc;
    float nox;
    bool valid;
};

const int16_t SEN55_ADDRESS = 0x69;

extern bool sen55OK;

bool initSEN55(uint32_t timeout_ms = 4000);
uint8_t calculateCRC(uint8_t data[], uint8_t len);
SensorData readSensorData();
