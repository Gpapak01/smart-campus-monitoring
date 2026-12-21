#include "display.h"

DISPLAY_MODEL *u8g2 = nullptr;

void initDisplay()
{
    /*
    This function is used to initialize the display component. It
    displays a message on the screen once the board is on.
    The message is displayed for 2 seconds and then is cleared.

    Output:
    - Initialization and message on the screen.

    */

    // Start communication with the I2C device at address 0x3C.
    Wire.beginTransmission(0x3C);

    // Check if the device responds.
    if (Wire.endTransmission() == 0)
    {
        // If communication is successful, initialize the OLED display.
        // Serial.println("Started OLED"); // This line is commented out and would print a debug message if enabled.

        // Create a new display object of the model specified by DISPLAY_MODEL.
        u8g2 = new DISPLAY_MODEL(U8G2_R0, U8X8_PIN_NONE);

        // Begin the display communication and initialize it.
        u8g2->begin();

        // Clear the display buffer.
        u8g2->clearBuffer();

        // Set the display flip mode to normal orientation.
        u8g2->setFlipMode(0);

        // Set font mode to transparent.
        u8g2->setFontMode(1);

        // Set drawing color to white (1).
        u8g2->setDrawColor(1);

        // Set text direction to left-to-right (0).
        u8g2->setFontDirection(0);

        // Begin the first page of display writing.
        u8g2->firstPage();

        // Start drawing on the current page.
        do
        {
            // Set the font for the main text.
            u8g2->setFont(u8g2_font_inb19_mr);

            // Draw the main text "Display Test" at coordinates (0, 30).
            u8g2->drawStr(0, 30, "Test");

            // Draw two horizontal lines below the text.
            u8g2->drawHLine(2, 35, 47);
            u8g2->drawHLine(3, 36, 47);

            // Draw two vertical lines on the right side of the text.
            u8g2->drawVLine(45, 32, 12);
            u8g2->drawVLine(46, 33, 12);

            // Change the font for the version text.
            u8g2->setFont(u8g2_font_inb19_mf);

            // Draw the version text "V0.1" at coordinates (58, 60).
            u8g2->drawStr(58, 60, "V0.1");
        } while (u8g2->nextPage());

        // Send the buffer to the display.
        u8g2->sendBuffer();

        // Change the font for subsequent text.
        u8g2->setFont(u8g2_font_fur11_tf);

        // Wait for 2 seconds to let the message be displayed.
        delay(2000);
    }

    // Clear the display after showing the message.
    cleanDisplay();
}

void displayMessage(u8g2_uint_t xLocation, u8g2_uint_t yLocation, const char *message)
{
    // Full-buffer mode: draw into buffer and send to screen
    if (!u8g2) return;

    u8g2->setCursor(xLocation, yLocation);
    u8g2->print(message);

    // Push the whole buffer to the display
    u8g2->sendBuffer();
}


void cleanDisplay()
{
    if (!u8g2) return;

    u8g2->clearBuffer();
    u8g2->sendBuffer();   // IMPORTANT: actually clear the physical screen
}
