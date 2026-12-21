#include "boardInit.h"

static void scanI2C(TwoWire &bus, const char *name)
{
    Serial.printf("\n=== I2C scan on %s ===\n", name);
    int found = 0;

    for (uint8_t addr = 1; addr < 127; addr++) {
        bus.beginTransmission(addr);
        uint8_t err = bus.endTransmission();
        if (err == 0) {
            Serial.printf("  Device @ 0x%02X\n", addr);
            found++;
        }
        delay(2);
    }

    Serial.printf("I2C scan done on %s. Found %d device(s).\n\n", name, found);
}


void initBoard()
{
    Serial.begin(115200);
    delay(500);
    Serial.println("initBoard(): MINIMAL init starting");

    // Buses (needed for LoRa + OLED)
SPI.begin(RADIO_SCLK_PIN, RADIO_MISO_PIN, RADIO_MOSI_PIN);

// I2C buses
Wire.begin(I2C_SDA, I2C_SCL);
scanI2C(Wire, "Wire");

#ifdef I2C1_SDA
    Wire1.begin(I2C1_SDA, I2C1_SCL);
    scanI2C(Wire1, "Wire1");
#endif

    // Power rails / battery
    initPMU();
    Serial.print("Battery: ");
    Serial.println(batteryPercentage());

    initDisplay();
cleanDisplay();
displayMessage(0, 16, "Booting...");
delay(800);

cleanDisplay();
displayMessage(0, 16, "I2C OK");
delay(500);

cleanDisplay();
displayMessage(0, 16, "SEN55 Init...");
delay(300);


    // IMPORTANT: Skip these for now (they can block or slow debugging)
    // initSD();
    initSEN55();
    cleanDisplay();
if (sen55OK)
    displayMessage(0, 16, "SEN55 OK");
else
    displayMessage(0, 16, "SEN55 FAIL");

delay(800);

    initBME();
    // initGPS();
     initIMU();

        // LoRa TX
    //initLoraTX();
    //Serial.println("initBoard(): LoRa TX OK");

    cleanDisplay();
   // displayMessage(0, 16, "LoRa Ready");
    delay(800);
    cleanDisplay();
}


void BoardGetUniqueId(uint8_t *id)
{
    uint64_t uniqueId = ESP.getEfuseMac();
    id[7] = (uint8_t)(uniqueId >> 56);
    id[6] = (uint8_t)(uniqueId >> 48);
    id[5] = (uint8_t)(uniqueId >> 40);
    id[4] = (uint8_t)(uniqueId >> 32);
    id[3] = (uint8_t)(uniqueId >> 24);
    id[2] = (uint8_t)(uniqueId >> 16);
    id[1] = (uint8_t)(uniqueId >> 8);
    id[0] = (uint8_t)(uniqueId);
}
