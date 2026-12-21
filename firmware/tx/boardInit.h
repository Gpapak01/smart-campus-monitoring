#pragma once
#ifndef BOARDSINIT_H
#define BOARDSINIT_H

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>

#include "utilities.h"
#include "display.h"
#include "pmu.h"
#include "loraTX.h"

// Keep these included only when we actually re-enable them.
// (Optional: leave them included if you prefer, but it slows compiles.)
#include "sen55.h"
#include "bme.h"
// #include "gps.h"
// #include "sdTest.h"
#include "imuSensor.h"

void initBoard();
void BoardGetUniqueId(uint8_t *id);

#endif // BOARDSINIT_H
