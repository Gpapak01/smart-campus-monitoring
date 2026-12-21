#pragma once

#ifndef BME_H
#define BME_H

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include "utilities.h"

#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>

#define SEALEVELPRESSURE_HPA (1013.25)

void initBoard();
void initBME();
String BMETemperature();
String BMEPressure();
String BMEAltitude();
String BMEHumidity();

#endif
