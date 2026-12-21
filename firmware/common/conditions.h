#pragma once
#include <stdint.h>
#include <math.h>

namespace room {
enum Metric { Temp, Humidity, Voc, Count };
enum State { Building, Normal, Below, Above, CheckLow, CheckHigh, AboveTarget, Warming, Missing };
constexpr int absent = -999;

struct Packet {
    uint32_t sequence = 0;
    int value[Count] = {absent, absent, absent};
    State state[Count] = {Building, Building, Building};
    bool legacy = false;
};

inline bool valid(int metric, int value) {
    const int minimum[] = {-200, 0, 10};
    const int maximum[] = {800, 1000, 5000};
    return value >= minimum[metric] && value <= maximum[metric];
}

struct Rule {
    bool active = false;
    unsigned streak = 0;

    void update(bool trigger, bool recovered, unsigned dwell, unsigned clear) {
        streak = (active ? recovered : trigger) ? streak + 1 : 0;
        if (streak >= (active ? clear : dwell)) {
            active = !active;
            streak = 0;
        }
    }
};

struct Minute {
    int total[Count] = {};
    unsigned samples[Count] = {};
};

struct History {
    Minute window[5], current;
    unsigned position = 0;
    Rule high[Count], low[Count];
    State states[Count] = {Building, Building, Warming};
    uint32_t last = 0, elapsed = 0, warmup = 3600000;
    bool started = false;

    State evaluate(int metric) {
        int samples = 0;
        double sum = 0;
        for (const Minute& minute : window) {
            if (!minute.samples[metric]) return Building;
            samples += minute.samples[metric];
            sum += double(minute.total[metric]) / minute.samples[metric];
        }
        if (samples < 9) return Building;
        const double mean = sum / 50.0;
        if (metric == Voc) {
            high[Voc].update(mean > 150, mean <= 130, 10, 5);
            return high[Voc].active ? CheckHigh : mean > 150 ? Above : Normal;
        }
        const bool temp = metric == Temp;
        const bool below = mean < (temp ? 20 : 30);
        const bool above = mean > (temp ? 24 : 60);
        low[metric].update(below, mean >= (temp ? 20.5 : 33), temp ? 15 : 30, temp ? 15 : 10);
        high[metric].update(above, mean <= (temp ? 23.5 : 57), temp ? 15 : 30, temp ? 15 : 10);
        if (below) return low[metric].active ? CheckLow : Below;
        if (above) return high[metric].active ? CheckHigh : Above;
        return !temp && mean > 50 ? AboveTarget : Normal;
    }

    void closeMinute() {
        if (warmup > 60000) current.samples[Voc] = 0;
        if (warmup) warmup -= 60000;
        window[position] = current;
        position = (position + 1) % 5;
        current = Minute{};
        for (int metric = 0; metric < Count; ++metric) {
            states[metric] = metric == Voc && warmup ? Warming : evaluate(metric);
            if (states[metric] == Building) {
                low[metric] = Rule{};
                high[metric] = Rule{};
            }
        }
    }

    Packet sample(uint32_t now, uint32_t sequence, float temperature, float humidity, float voc) {
        if (started && now - last > 600000) *this = History{};
        if (started) elapsed += now - last;
        started = true;
        last = now;
        while (elapsed >= 60000) {
            closeMinute();
            elapsed -= 60000;
        }
        Packet packet;
        packet.sequence = sequence;
        const float raw[] = {temperature, humidity, voc};
        for (int metric = 0; metric < Count; ++metric) {
            packet.state[metric] = Missing;
            if (!isfinite(raw[metric]) || fabs(raw[metric]) > 501) continue;
            const int value = int(roundf(raw[metric] * 10));
            if (!valid(metric, value)) continue;
            packet.value[metric] = value;
            packet.state[metric] = states[metric];
            current.total[metric] += value;
            ++current.samples[metric];
        }
        return packet;
    }
};
}
