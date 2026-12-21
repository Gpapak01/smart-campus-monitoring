#pragma once

#ifndef IMUSENSOR_H
#define IMUSENSOR_H

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include "utilities.h"

#include "SensorQMI8658.hpp"
#include "SensorQMC6310.hpp"

void initIMU();
float getAccelerationX();
float getAccelerationY();
float getAccelerationZ();

#endif
