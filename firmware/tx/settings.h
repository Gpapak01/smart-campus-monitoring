#pragma once

struct WifiCred {
    const char* ssid;
    const char* pass;
};

#if __has_include("credentials.local.h")
#include "credentials.local.h"
#else
#include "credentials.example.h"
#endif

constexpr bool USE_UCY_WIFI = UCY_SSID[0] && UCY_IDENTITY[0] && UCY_PASSWORD[0];
