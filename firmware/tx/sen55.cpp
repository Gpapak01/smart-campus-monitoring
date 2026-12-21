#include "sen55.h"

bool sen55OK = false;

bool initSEN55(uint32_t timeout_ms)
{
    Serial.println("Initializing SEN55 Sensor...");

    delay(50);

    // Command: start measurement (0x0021)
    uint32_t start = millis();
    while (millis() - start < timeout_ms)
    {
        Wire.beginTransmission(SEN55_ADDRESS);
        Wire.write(0x00);
        Wire.write(0x21);

        if (Wire.endTransmission() == 0)
        {
            Serial.println("SEN55 Initialized. Reading data...");
            delay(1000); // fan startup / ready time
            sen55OK = true;
            return true;
        }

        Serial.println("SEN55 not responding yet... retrying");
        delay(250);
    }

    Serial.println("ERROR: SEN55 init timed out. Continuing without SEN55.");
    sen55OK = false;
    return false;
}


uint8_t calculateCRC(uint8_t data[], uint8_t len)
{
    uint8_t crc = 0xFF;
    for (uint8_t i = 0; i < len; i++)
    {
        crc ^= data[i];
        for (uint8_t j = 0; j < 8; j++)
        {
            if (crc & 0x80)
            {
                crc = (crc << 1) ^ 0x31;
            }
            else
            {
                crc <<= 1;
            }
        }
    }
    return crc;
}

SensorData readSensorData()
{
    uint8_t data[24];
    uint8_t counter = 0;

    // Send command to read measurement data (0x03C4)
    Wire.beginTransmission(SEN55_ADDRESS);
    Wire.write(0x03);
    Wire.write(0xC4);
    
    if (Wire.endTransmission() != 0)
    {
        Serial.println("Error: Failed to send measurement request.");
        delay(1000);
        return {};
    }

    // Wait for the sensor to fill the internal buffer
    delay(20);

    // Read 24 bytes of data
    int bytesRead = Wire.requestFrom(SEN55_ADDRESS, 24);
    if (bytesRead != 24)
    {
        Serial.println("Error: Incorrect number of bytes received.");
        delay(1000);
        return {};
    }

    while (Wire.available())
    {
        data[counter++] = Wire.read();
    }

    // Validate CRC for each data pair
    for (int i = 0; i < 24; i += 3)
    {
        if (calculateCRC(&data[i], 2) != data[i + 2])
        {
            Serial.print("Error: CRC check failed for bytes ");
            Serial.print(i);
            Serial.println(".");
            delay(1000);
            return {};
        }
    }

    // Parse and scale sensor data
    SensorData sensorData;
    sensorData.pm1p0 = float((uint16_t)data[0] << 8 | data[1]) / 10.0;
    sensorData.pm2p5 = float((uint16_t)data[3] << 8 | data[4]) / 10.0;
    sensorData.pm4p0 = float((uint16_t)data[6] << 8 | data[7]) / 10.0;
    sensorData.pm10p0 = float((uint16_t)data[9] << 8 | data[10]) / 10.0;
    sensorData.humidity = float((int16_t)((uint16_t)data[12] << 8 | data[13])) / 100.0;
    sensorData.temperature = float((int16_t)((uint16_t)data[15] << 8 | data[16])) / 200.0;
    sensorData.voc = float((int16_t)((uint16_t)data[18] << 8 | data[19])) / 10.0;
    sensorData.nox = float((int16_t)((uint16_t)data[21] << 8 | data[22])) / 10.0;
    sensorData.valid = true;
    return sensorData;
}
