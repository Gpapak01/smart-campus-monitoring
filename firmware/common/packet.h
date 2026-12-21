#pragma once
#include "conditions.h"
#include <stdio.h>
#include <string.h>

namespace room {
inline void encode(char (&buffer)[64], const Packet& packet) {
    snprintf(buffer, sizeof(buffer), "R1,0036,%lu,%d,%d,%d,%d%d%d",
             (unsigned long)packet.sequence, packet.value[Temp], packet.value[Humidity],
             packet.value[Voc], packet.state[Temp], packet.state[Humidity], packet.state[Voc]);
}

inline bool number(const char*& cursor, uint32_t& result) {
    result = 0;
    const char* start = cursor;
    while (*cursor >= '0' && *cursor <= '9') {
        const unsigned digit = *cursor++ - '0';
        if (result > (UINT32_MAX - digit) / 10) return false;
        result = result * 10 + digit;
    }
    return cursor != start;
}

inline bool decode(const char* cursor, Packet& packet) {
    packet = Packet{};
    packet.legacy = strncmp(cursor, "0036,", 5) == 0;
    if (!packet.legacy && strncmp(cursor, "R1,0036,", 8) != 0) return false;
    cursor += packet.legacy ? 5 : 8;
    if (!number(cursor, packet.sequence) || *cursor++ != ',') return false;
    if (packet.legacy) {
        uint32_t voc;
        if (!number(cursor, voc) || voc > 500) return false;
        packet.value[Voc] = voc * 10;
        if (*cursor == '.' && cursor[1] >= '0' && cursor[1] <= '9') {
            packet.value[Voc] += cursor[1] - '0';
            cursor += 2;
        }
        return !*cursor && valid(Voc, packet.value[Voc]);
    }
    for (int metric = 0; metric < Count; ++metric) {
        const bool negative = *cursor == '-';
        if (negative) ++cursor;
        uint32_t magnitude;
        if (!number(cursor, magnitude) || magnitude > 5000 || *cursor++ != ',') return false;
        packet.value[metric] = negative ? -int(magnitude) : int(magnitude);
    }
    for (int metric = 0; metric < Count; ++metric) {
        const int code = *cursor++ - '0';
        if (code < Building || code > Missing) return false;
        if (code == Missing ? packet.value[metric] != absent : !valid(metric, packet.value[metric])) return false;
        if (code == Warming && metric != Voc) return false;
        if (code == AboveTarget && metric != Humidity) return false;
        if (metric == Voc && (code == Below || code == CheckLow)) return false;
        packet.state[metric] = State(code);
    }
    return !*cursor;
}

enum Link { Waiting, Live, Delayed, Stale };
inline Link linkState(bool received, uint32_t age) {
    return !received ? Waiting : age >= 90000 ? Stale : age >= 60000 ? Delayed : Live;
}
}
