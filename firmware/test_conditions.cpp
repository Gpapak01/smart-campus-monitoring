#include "common/packet.h"
#include <cassert>

using namespace room;

int main() {
    History history;
    Packet packet;
    char buffer[64];
    for (unsigned tick = 0; tick <= 150; ++tick) {
        packet = history.sample(tick * 30000, tick, 25, 61, 151);
        const unsigned minutes = tick / 2;
        assert(packet.state[Temp] == (minutes < 5 ? Building : minutes < 19 ? Above : CheckHigh));
        assert(packet.state[Humidity] == (minutes < 5 ? Building : minutes < 34 ? Above : CheckHigh));
        assert(packet.state[Voc] == (minutes < 60 ? Warming : minutes < 64 ? Building :
                                     minutes < 73 ? Above : CheckHigh));
        encode(buffer, packet);
        Packet parsed;
        assert(decode(buffer, parsed) && parsed.sequence == tick);
        for (int metric = 0; metric < Count; ++metric) {
            assert(parsed.state[metric] == packet.state[metric]);
            assert(parsed.value[metric] == packet.value[metric]);
        }
    }
    for (unsigned tick = 151; tick <= 192; ++tick) {
        packet = history.sample(tick * 30000, tick, 23.5, 57, 130);
    }
    assert(!history.high[Temp].active && !history.high[Humidity].active);
    assert(packet.state[Humidity] == AboveTarget && packet.state[Voc] == Normal);
    packet = history.sample(193 * 30000, 193, NAN, 101, 0);
    assert(packet.state[Temp] == Missing && packet.state[Humidity] == Missing && packet.state[Voc] == Missing);
    packet = history.sample(195 * 30000, 195, 21, 40, 100);
    assert(packet.state[Temp] == Normal);
    packet = history.sample(196 * 30000, 196, 21, 40, 100);
    assert(packet.state[Temp] == Building);
    packet = history.sample(220 * 30000, 220, 21, 40, 100);
    assert(packet.state[Voc] == Warming);
    History cold;
    for (unsigned tick = 0; tick <= 70; ++tick) {
        packet = cold.sample(tick * 30000, tick, 19, 29, 100);
    }
    assert(packet.state[Temp] == CheckLow && packet.state[Humidity] == CheckLow);
    History boundaries;
    for (unsigned tick = 0; tick <= 150; ++tick) {
        packet = boundaries.sample(tick * 30000, tick, 24, 50, 150);
    }
    assert(packet.state[Temp] == Normal && packet.state[Humidity] == Normal && packet.state[Voc] == Normal);
    assert(decode("0036,123,100", packet) && packet.legacy && packet.value[Voc] == 1000);
    assert(decode("0036,4294967295,99.5", packet) && packet.value[Voc] == 995);
    assert(!decode("0036,4294967296,100", packet));
    assert(!decode("0020,1,100", packet));
    assert(!decode("R1,0036,2,215,500,1100,10", packet));
    assert(!decode("R1,0036,2,215,500,1100,111x", packet));
    assert(linkState(false, 0) == Waiting && linkState(true, 59999) == Live);
    assert(linkState(true, 60000) == Delayed && linkState(true, 90000) == Stale);
    assert(linkState(true, 0) == Live);
    puts("Condition, recovery, gap, packet and connection tests passed.");
}
