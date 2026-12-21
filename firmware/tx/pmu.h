#include "XPowersLib.h"
#include "utilities.h"

#ifndef PMU_WIRE_PORT
#define PMU_WIRE_PORT Wire
#endif

void setPmuFlag();
bool initPMU();
void disablePeripherals();
int batteryPercentage();
