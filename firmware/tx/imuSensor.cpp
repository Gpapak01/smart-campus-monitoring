#include "imuSensor.h"

SensorQMI8658 qmi;
IMUdata acc;
IMUdata gyr;

SPIClass SDSPI(HSPI);

// Global status flag
static bool imuOK = false;

// Cached accel values (updated together)
static float cachedAx = NAN;
static float cachedAy = NAN;
static float cachedAz = NAN;

// Read accel once when data is ready and update cache
static void readAccelerationOnce()
{
    if (!imuOK) return;
    if (!qmi.getDataReady()) return;

    if (qmi.getAccelerometer(acc.x, acc.y, acc.z))
    {
        cachedAx = float(acc.x);
        cachedAy = float(acc.y);
        cachedAz = float(acc.z);
    }
}

void initIMU()
{
    // Keep SD card CS high so it doesn't fight the SPI bus
    pinMode(SPI_CS, OUTPUT);
    digitalWrite(SPI_CS, HIGH);

    // Start SPI bus used by IMU (pins from utilities.h for the Supreme)
    SDSPI.begin(SPI_SCK, SPI_MISO, SPI_MOSI, IMU_CS);

    // Try to init IMU
    imuOK = qmi.begin(IMU_CS, -1, -1, -1, SDSPI);
    if (!imuOK)
    {
        Serial.println("IMU (QMI8658) NOT FOUND (continuing without IMU)");
        cachedAx = cachedAy = cachedAz = NAN;
        return; // IMPORTANT: don't continue configuring
    }

    Serial.println("IMU OK");

    // For a stationary node, very high ODR is unnecessary.
    qmi.configAccelerometer(
        SensorQMI8658::ACC_RANGE_4G,
        SensorQMI8658::ACC_ODR_125Hz,
        SensorQMI8658::LPF_MODE_0);

    qmi.configGyroscope(
        SensorQMI8658::GYR_RANGE_64DPS,
        SensorQMI8658::GYR_ODR_112_1Hz,
        SensorQMI8658::LPF_MODE_3);

    qmi.enableAccelerometer();
    qmi.enableGyroscope();

    pinMode(IMU_INT, INPUT);
#ifdef IMU_INT2
    pinMode(IMU_INT2, INPUT);
#endif

    // Interrupt setup
    qmi.enableINT(SensorQMI8658::IntPin2);
    qmi.enableDataReadyINT();

    // Prime the cache once (optional)
    readAccelerationOnce();

    Serial.println("IMU ready.");
}

float getAccelerationX()
{
    readAccelerationOnce();
    return cachedAx;
}

float getAccelerationY()
{
    readAccelerationOnce();
    return cachedAy;
}

float getAccelerationZ()
{
    readAccelerationOnce();
    return cachedAz;
}
