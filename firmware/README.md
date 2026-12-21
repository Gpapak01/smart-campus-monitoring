# Study Room node and portable receiver

This folder contains the firmware used for the ID36 study-room demonstration, adapted to keep credentials out of the repository. No hardware or firmware setup is needed to review the code or run the dashboard.

- [Transmitter](tx/main.ino): reads the sensors and updates the node display. [KIOS uploads](tx/kiosUpload.cpp) send telemetry over Wi-Fi. Separately, [LoRa transmission](tx/loraTX.cpp) sends the sequence number, latest temperature, relative humidity and VOC Index, and their condition codes.
- [Shared conditions](common/conditions.h): both boards use the same measurement and state definitions. Only the transmitter maintains the reading history and evaluates the five-minute averages, thresholds and recovery rules.
- [Packet format](common/packet.h): the transmitter encodes the packet. The receiver decodes and validates it and tracks how recently data arrived.
- [Receiver](rx/src/main.cpp): translates condition codes into short messages, alternates between readings and messages, and displays its own battery and connection status. It does not retrieve data from KIOS or repeat the transmitter's calculations.
- [Software checks](test_conditions.cpp): exercise the rules and packet handling with simulated readings.

The transmitter uses blank settings by default, so it skips Wi-Fi and KIOS uploads. The original prototype does not verify the KIOS server certificate. No credentials or compiled images are included in the repository.
