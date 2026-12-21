#pragma once

#ifndef DISPLAY_H
#define DISPLAY_H

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include <U8g2lib.h>
#include "utilities.h"



void initDisplay();
void displayMessage(u8g2_uint_t xLocation, u8g2_uint_t yLocation, const char *message);
void cleanDisplay();

#endif
