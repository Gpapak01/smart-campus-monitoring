#include "bme.h"

Adafruit_BME280 bme;


void initBME()
{

    /*
        This function is used to initialize the on-board BME sensor

        Output:
        - It displays if the sensor is connected or errors.

    */

    unsigned status;

    // default settings
    status = bme.begin();

    // You can also pass in a Wire library object like &Wire2
    // status = bme.begin(0x76, &Wire2)
    if (!status)
    {
        Serial.println("Could not find a valid BME280 sensor, check wiring, address, sensor ID!");
        Serial.print("SensorID was: 0x");
        Serial.println(bme.sensorID(), 16);
        Serial.print("        ID of 0xFF probably means a bad address, a BMP 180 or BMP 085\n");
        Serial.print("   ID of 0x56-0x58 represents a BMP 280,\n");
        Serial.print("        ID of 0x60 represents a BME 280.\n");
        Serial.print("        ID of 0x61 represents a BME 680.\n");
                while (1)
            delay(10);
    }
}

String BMETemperature()
{
    /*
    This function is used to get the temperature from the on-board BME sensor.

    Output:
    - Returns temperature.

    */

    return String(bme.readTemperature());
}

String BMEPressure()
{
    /*
        This function is used to get the pressure from the on-board BME sensor.

        Output:
        - Returns pressure.

    */

    return String(bme.readPressure() / 100.0F);
}

String BMEAltitude()
{

    /*
        This function is used to get the altitude from the on-board BME sensor.

        Output:
        - Returns altitude.
    */

    return String(bme.readAltitude(SEALEVELPRESSURE_HPA));
}

String BMEHumidity()
{
    /*
        This function is used to get the humidity from the on-board BME sensor.

        Output:
        - Returns humidity.
    */

    return String(bme.readHumidity());
}
