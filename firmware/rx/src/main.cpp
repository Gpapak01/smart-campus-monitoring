#include <Arduino.h>
#include <RadioLib.h>
#include <SPI.h>
#include <U8g2lib.h>
#include <Wire.h>
#include <XPowersLib.h>
#include "../../common/packet.h"

namespace {
constexpr int radioClockPin = 12;
constexpr int radioMisoPin = 13;
constexpr int radioMosiPin = 11;
constexpr int radioSelectPin = 10;
constexpr int radioResetPin = 5;
constexpr int radioInterruptPin = 1;
constexpr int radioBusyPin = 4;
constexpr int powerSdaPin = 42;
constexpr int powerSclPin = 41;
constexpr int displaySdaPin = 17;
constexpr int displaySclPin = 18;

XPowersAXP2101 power(Wire1);
U8G2_SH1106_128X64_NONAME_F_HW_I2C display(U8G2_R0, U8X8_PIN_NONE);
Module radioModule(radioSelectPin, radioInterruptPin, radioResetPin, radioBusyPin);
SX1262 radio(&radioModule);
volatile bool packetReady = false;
bool listening = false;
bool displayReady = false;
bool powerReady = false;
uint32_t displayTransfers = 0;
uint32_t displayErrors = 0;
uint8_t commandResult = 255;
uint8_t lastDisplayError = 0;
room::Packet latest;
bool received = false;
bool stale = false;
uint32_t receivedAt = 0;
const char* screenStatus = "Waiting for packets";

uint8_t checkedDisplayTransfer(u8x8_t* screen, uint8_t message, uint8_t count, void* data) {
    if (message == U8X8_MSG_BYTE_START_TRANSFER) {
        Wire.beginTransmission(u8x8_GetI2CAddress(screen) >> 1);
    }
    if (message == U8X8_MSG_BYTE_SEND) {
        if (Wire.write(static_cast<const uint8_t*>(data), count) != count) {
            lastDisplayError = 1;
            ++displayErrors;
            return 0;
        }
    }
    if (message == U8X8_MSG_BYTE_END_TRANSFER) {
        ++displayTransfers;
        const uint8_t result = Wire.endTransmission();
        if (result != 0) {
            lastDisplayError = result;
            ++displayErrors;
            return 0;
        }
    }
    return 1;
}

const char* label(int metric) {
    switch (latest.state[metric]) {
        case room::Building: return "Building history";
        case room::Warming: return "Warming up";
        case room::Missing: return "Unavailable";
        case room::Normal: return metric == room::Temp ? "Within guide" :
                                  metric == room::Humidity ? "Within target" : "No sustained rise";
        case room::Below: return metric == room::Temp ? "Below guide" : "Low";
        case room::Above: return metric == room::Temp ? "Above guide" :
                                 metric == room::Humidity ? "High" : "Elevated";
        case room::AboveTarget: return "Above target";
        case room::CheckLow: return "Persistent low";
        case room::CheckHigh: return metric == room::Voc ? "Check sources" : "Persistent high";
    }
    return "Unavailable";
}

void showReading(const char* status = nullptr) {
    if (status) screenStatus = status;
    if (!displayReady) {
        return;
    }
    display.clearBuffer();
    display.setFont(u8g2_font_6x12_tr);
    const uint32_t now = millis();
    const room::Link link = stale ? room::Stale : room::linkState(received, now - receivedAt);
    const char* connection = !listening ? "RX error" : link == room::Live ? "Live" :
        link == room::Delayed ? "Late" : link == room::Stale ? "Lost" : "Wait";
    display.drawStr(0, 12, (String("ID36 ") + connection).c_str());
    char batteryText[12];
    const int battery = powerReady && power.isBatteryConnect() ? power.getBatteryPercent() : -1;
    if (battery >= 0 && battery <= 100) {
        snprintf(batteryText, sizeof(batteryText), "Bat:%d%%", battery);
    } else {
        snprintf(batteryText, sizeof(batteryText), "Bat:--");
    }
    display.drawStr(128 - display.getStrWidth(batteryText), 12, batteryText);
    const String sequence = String("SEQ: ") + latest.sequence;
    if (!listening || link == room::Waiting) {
        display.drawStr(0, 36, screenStatus);
    } else if (link == room::Stale) {
        display.drawStr(0, 34, "No recent data");
        display.drawStr(0, 54, sequence.c_str());
    } else {
        const bool conditions = !latest.legacy && (now / 5000) % 2;
        const char* names[] = {"T: ", "RH: ", "VOC:"};
        const char* units[] = {" C", " %", ""};
        for (int metric = 0; metric < room::Count; ++metric) {
            if (latest.legacy && metric != room::Voc) continue;
            String line(names[metric]);
            if (conditions) line += label(metric);
            else if (latest.value[metric] == room::absent) line += "--";
            else line += String(latest.value[metric] / 10.0, 1) + units[metric];
            display.drawStr(0, latest.legacy ? 30 : 24 + metric * 12, line.c_str());
        }
        if (latest.legacy) display.drawStr(0, 46, "VOC only");
        display.drawStr(0, 61, conditions ? "5m mean / 20-24 C" : sequence.c_str());
    }
    display.sendBuffer();
}

bool initDisplay() {
    if (!Wire.begin(displaySdaPin, displaySclPin, 100000)) {
        return false;
    }
    for (const uint8_t address : {0x3c, 0x3d}) {
        Wire.beginTransmission(address);
        if (Wire.endTransmission() == 0) {
            Wire.beginTransmission(address);
            Wire.write(0x00);
            Wire.write(0xAE);
            commandResult = Wire.endTransmission();
            if (commandResult != 0) {
                Serial.printf("OLED direct command failed: %u\n", commandResult);
                return false;
            }
            display.setI2CAddress(address << 1);
            display.getU8x8()->byte_cb = checkedDisplayTransfer;
            display.begin();
            display.setContrast(200);
            display.setDrawColor(1);
            Serial.printf("RX OLED at 0x%02X: %s\n", address, displayErrors ? "write failed" : "ready");
            return displayErrors == 0;
        }
    }
    return false;
}


void IRAM_ATTR onPacket() {
    packetReady = true;
}

bool startListening() {
    packetReady = false;
    const int16_t status = radio.startReceive();
    if (status != RADIOLIB_ERR_NONE) {
        Serial.printf("RX start failed: %d\n", status);
        showReading("Radio start failed");
        return false;
    }
    return true;
}
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    powerReady = Wire1.begin(powerSdaPin, powerSclPin) && power.init();
    if (!powerReady) {
        Serial.println("RX setup failed: AXP2101 not detected");
        return;
    }
    power.disableALDO1();
    delay(250);
    power.setALDO1Voltage(3300);
    power.enableALDO1();
    power.setALDO3Voltage(3300);
    power.enableALDO3();
    power.enableBattVoltageMeasure();
    delay(250);

    displayReady = initDisplay();
    showReading("Starting radio...");

    SPI.begin(radioClockPin, radioMisoPin, radioMosiPin, radioSelectPin);
    const int16_t status = radio.begin(DEMO_LORA_MHZ);
    if (status != RADIOLIB_ERR_NONE) {
        Serial.printf("RX setup failed: SX1262 status %d\n", status);
        showReading("Radio setup failed");
        return;
    }
    radio.setDio1Action(onPacket);
    listening = startListening();
    if (listening) {
        Serial.printf("RX listening at %.1f MHz\n", DEMO_LORA_MHZ);
        showReading("Waiting for packets");
    }
}

void loop() {
    static unsigned long lastStatus = 0;
    static uint32_t page = 0;
    static room::Link previous = room::Waiting;
    const unsigned long now = millis();
    if (received && now - receivedAt >= 90000) stale = true;
    const room::Link link = stale ? room::Stale : room::linkState(received, now - receivedAt);
    if (page != now / 5000 || previous != link) {
        page = now / 5000;
        previous = link;
        showReading();
    }
    if (now - lastStatus >= 5000) {
        lastStatus = now;
        Serial.printf("RX status: power=%s, OLED=%s, radio=%s\n",
                      powerReady ? "ready" : "not detected",
                      displayReady ? "ready" : (commandResult == 255 ? "not detected" : "write failed"),
                      listening ? "listening" : "not listening");
        if (powerReady) {
            Serial.printf("OLED: ALDO1=%u mV, command=%u, transfers=%lu, errors=%lu, lastError=%u\n",
                          power.isEnableALDO1() ? power.getALDO1Voltage() : 0,
                          commandResult, displayTransfers, displayErrors, lastDisplayError);
        }
    }
    if (listening && packetReady) {
        String packet;
        const int16_t status = radio.readData(packet);
        if (status == RADIOLIB_ERR_NONE) {
            Serial.printf("TelemetryLora,%s,RSSI=%.1f dBm\n", packet.c_str(), radio.getRSSI());
            room::Packet decoded;
            if (packet.length() < 64 && packet.length() == strlen(packet.c_str()) &&
                room::decode(packet.c_str(), decoded)) {
                latest = decoded;
                receivedAt = millis();
                received = true;
                stale = false;
                showReading();
            }
        } else {
            Serial.printf("RX packet rejected: %d\n", status);
        }
        listening = startListening();
    }
    delay(2);
}
