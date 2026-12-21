#include "loraTX.h"
#include "utilities.h"
#include <RadioLib.h>
#include "../common/packet.h"

namespace {
Module radioModule(RADIO_CS_PIN, RADIO_DIO1_PIN, RADIO_RST_PIN, RADIO_BUSY_PIN);
SX1262 radio(&radioModule);
bool ready = false;
bool sending = false;
uint32_t started = 0;
volatile bool complete = false;

void IRAM_ATTR onSent() {
    complete = true;
}
}

void initLoraTX() {
    const int16_t status = radio.begin(DEMO_LORA_MHZ);
    if (status != RADIOLIB_ERR_NONE) {
        Serial.printf("LoRa disabled: %d; continuing with KIOS\n", status);
        return;
    }
    radio.setDio1Action(onSent);
    ready = true;
}

void pollLoraTX() {
    if (!sending || (!complete && millis() - started < 5000)) return;
    const bool timedOut = !complete;
    const int16_t status = radio.finishTransmit();
    sending = false;
    if (timedOut || status != RADIOLIB_ERR_NONE) {
        Serial.printf("LoRa incomplete: timeout=%d, status=%d\n", timedOut, status);
    }
}

void sendConditions(uint32_t sequence, float temperature, float humidity, float voc) {
    static room::History history;
    const room::Packet reading = history.sample(millis(), sequence, temperature, humidity, voc);
    if (!ready || sending) return;
    char packet[64];
    room::encode(packet, reading);
    complete = false;
    started = millis();
    const int16_t status = radio.startTransmit(packet);
    sending = status == RADIOLIB_ERR_NONE;
    if (!sending) Serial.printf("LoRa start failed: %d\n", status);
}
