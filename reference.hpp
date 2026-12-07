#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

struct TestCase {
    uint32_t a, b, c;
};

inline uint32_t pack_i8(int a, int b, int c, int d) {
    return uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8) |
           (uint32_t(uint8_t(c)) << 16) | (uint32_t(uint8_t(d)) << 24);
}

inline uint32_t pack_i16(int lo, int hi) {
    return uint32_t(uint16_t(lo)) | (uint32_t(uint16_t(hi)) << 16);
}

inline uint32_t pack_nibbles(int a, int b, int c, int d, int e, int f, int g, int h) {
    return uint32_t(a & 15) | (uint32_t(b & 15) << 4) | (uint32_t(c & 15) << 8) |
           (uint32_t(d & 15) << 12) | (uint32_t(e & 15) << 16) |
           (uint32_t(f & 15) << 20) | (uint32_t(g & 15) << 24) |
           (uint32_t(h & 15) << 28);
}

inline float half_value(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    if (exponent == 31)
        throw std::runtime_error("Special FP16 values are outside this test's scope");
    const float magnitude = exponent == 0 ? std::ldexp(float(fraction), -24)
        : std::ldexp(float(1024 + fraction), exponent - 25);
    return bits & 0x8000 ? -magnitude : magnitude;
}

// FP16 vectors deliberately use small dyadic values: products and sums are exact
// in FP32. This is not an oracle for the instruction's general rounding behavior.
// Integer vectors avoid accumulator overflow so the expected result is exact.
inline uint32_t reference(std::string_view mode, TestCase t) {
    if (mode == "baseline") return t.a + t.b + t.c;
    if (mode == "dot2_f16") {
        float result = half_value(uint16_t(t.a)) * half_value(uint16_t(t.b)) +
                       half_value(uint16_t(t.a >> 16)) * half_value(uint16_t(t.b >> 16)) +
                       std::bit_cast<float>(t.c);
        return std::bit_cast<uint32_t>(result);
    }
    if (mode == "dot2_i16") {
        int64_t sum = std::bit_cast<int32_t>(t.c);
        for (unsigned shift = 0; shift < 32; shift += 16) {
            int a = (t.a >> shift) & 0xffff;
            int b = (t.b >> shift) & 0xffff;
            if (a >= 0x8000) a -= 0x10000;
            if (b >= 0x8000) b -= 0x10000;
            sum += a * b;
        }
        return uint32_t(sum);
    }
    if (mode == "dot2_u16") {
        uint64_t sum = t.c;
        for (unsigned shift = 0; shift < 32; shift += 16)
            sum += uint64_t((t.a >> shift) & 0xffff) * ((t.b >> shift) & 0xffff);
        return uint32_t(sum);
    }
    if (mode == "dot4_i8") {
        int64_t sum = std::bit_cast<int32_t>(t.c);
        for (unsigned shift = 0; shift < 32; shift += 8) {
            int a = (t.a >> shift) & 255;
            int b = (t.b >> shift) & 255;
            if (a >= 128) a -= 256;
            if (b >= 128) b -= 256;
            sum += a * b;
        }
        return uint32_t(sum);
    }
    if (mode == "dot4_u8") {
        uint64_t sum = t.c;
        for (unsigned shift = 0; shift < 32; shift += 8)
            sum += uint64_t((t.a >> shift) & 255) * ((t.b >> shift) & 255);
        return uint32_t(sum);
    }
    if (mode == "dot8_i4") {
        int64_t sum = std::bit_cast<int32_t>(t.c);
        for (unsigned shift = 0; shift < 32; shift += 4) {
            int a = (t.a >> shift) & 15;
            int b = (t.b >> shift) & 15;
            if (a >= 8) a -= 16;
            if (b >= 8) b -= 16;
            sum += a * b;
        }
        return uint32_t(sum);
    }
    if (mode == "dot8_u4") {
        uint64_t sum = t.c;
        for (unsigned shift = 0; shift < 32; shift += 4)
            sum += uint64_t((t.a >> shift) & 15) * ((t.b >> shift) & 15);
        return uint32_t(sum);
    }
    throw std::runtime_error("Unknown probe mode");
}

inline std::vector<TestCase> test_cases(std::string_view mode, bool suite) {
    std::vector<TestCase> cases;
    if (mode == "baseline") {
        cases = {{1, 2, 3}, {0xffffffff, 2, 3}, {0, 0, 17}};
    } else if (mode == "dot2_f16") {
        cases = {
            {0x42004000, 0x45004400, 0x3f800000}, // 2*4 + 3*5 + 1 = 24
            {0, 0x42004000, 0x40800000},
            {0xc2004000, 0x45004400, 0x3f800000}, // 2*4 - 3*5 + 1 = -6
            {0x42004000, 0x00003c00, 0x3f800000},
            {0x42004000, 0x3c000000, 0x3f800000},
            {0xb8003800, 0x38003800, 0x3f800000},
        };
    } else if (mode == "dot2_i16") {
        cases = {
            {pack_i16(3, 4), pack_i16(5, 6), 1},            // 15 + 24 + 1 = 40
            {pack_i16(-2, 3), pack_i16(4, -5), 1},          // -8 - 15 + 1 = -22
            {0, pack_i16(5, 6), 7},
            {pack_i16(300, -300), pack_i16(0, 0), 5},
            {pack_i16(1, 0), pack_i16(2, 0), 0},            // lane 0 only = 2
            {pack_i16(0, 1), pack_i16(0, 2), 0},            // lane 1 only = 2
        };
    } else if (mode == "dot2_u16") {
        cases = {
            {pack_i16(2, 3), pack_i16(4, 5), 1},            // 8 + 15 + 1 = 24
            {pack_i16(1000, 2000), pack_i16(3000, 4000), 0}, // 11,000,000
            {0, pack_i16(4, 5), 7},
            {pack_i16(65535, 65535), pack_i16(1, 1), 0},    // 131070
            {pack_i16(1, 0), pack_i16(2, 0), 0},
            {pack_i16(0, 1), pack_i16(0, 2), 0},
        };
    } else if (mode == "dot4_i8") {
        cases = {
            {pack_i8(1, -2, 3, -4), pack_i8(5, 6, -7, 8), 1}, // -59
            {0, 0, 17},
            {pack_i8(-128, 127, -1, 1), pack_i8(127, -128, -1, 1), 9}, // -32501
            {pack_i8(1, 2, 3, 4), pack_i8(1, 0, 0, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 1, 0, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 0, 1, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 0, 0, 1), 5},
        };
    } else if (mode == "dot4_u8") {
        cases = {
            {pack_i8(1, 2, 3, 4), pack_i8(5, 6, 7, 8), 1}, // 5+12+21+32+1 = 71
            {0, 0, 17},
            {pack_i8(255, 255, 255, 255), pack_i8(255, 255, 255, 255), 0}, // 260100
            {pack_i8(1, 2, 3, 4), pack_i8(1, 0, 0, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 1, 0, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 0, 1, 0), 5},
            {pack_i8(1, 2, 3, 4), pack_i8(0, 0, 0, 1), 5},
        };
    } else if (mode == "dot8_i4") {
        cases = {
            {pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), 1}, // 205
            {pack_nibbles(7, -8, -1, 0, 7, -8, -1, 0), pack_nibbles(7, -8, -1, 0, 7, -8, -1, 0), 0}, // 228
            {0, 0, 17},
            {pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), pack_nibbles(1, 0, 0, 0, 0, 0, 0, 0), 5},
        };
    } else if (mode == "dot8_u4") {
        cases = {
            {pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), 1}, // 205
            {pack_nibbles(15, 15, 15, 15, 15, 15, 15, 15), pack_nibbles(15, 15, 15, 15, 15, 15, 15, 15), 0}, // 1800
            {0, 0, 17},
            {pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8), pack_nibbles(1, 0, 0, 0, 0, 0, 0, 0), 5},
        };
    } else {
        throw std::runtime_error("Unknown probe mode");
    }
    if (!suite) {
        cases.resize(1);
        return cases;
    }
    uint32_t seed = 0x1010;
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    constexpr std::array<uint16_t, 8> halves = {
        0, 0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc200, 0x4400
    };
    for (int i = 0; i < 256; ++i) {
        TestCase t{next(), next(), next()};
        if (mode == "dot2_f16") {
            auto packed = [&] {
                uint32_t lo = halves[next() % halves.size()];
                uint32_t hi = halves[next() % halves.size()];
                return lo | (hi << 16);
            };
            t.a = packed();
            t.b = packed();
            t.c = std::bit_cast<uint32_t>(float(int(t.c % 33) - 16));
        } else if (mode == "dot2_i16") {
            auto lane = [&] { return int16_t(next() % 1001) - 500; };
            t.a = pack_i16(lane(), lane());
            t.b = pack_i16(lane(), lane());
            t.c = uint32_t(int(t.c % 200001) - 100000);
        } else if (mode == "dot2_u16") {
            t.a = pack_i16(int(next() % 1001), int(next() % 1001));
            t.b = pack_i16(int(next() % 1001), int(next() % 1001));
            t.c = next() % 1000001;
        } else if (mode == "dot4_i8") {
            auto lane = [&] { return int8_t(next() % 256); };
            t.a = pack_i8(lane(), lane(), lane(), lane());
            t.b = pack_i8(lane(), lane(), lane(), lane());
            t.c = uint32_t(int(t.c % 2049) - 1024);
        } else if (mode == "dot4_u8") {
            t.c = next() % 1024;
        } else if (mode == "dot8_i4") {
            auto lane = [&] { return int8_t(next() % 16) - 8; };
            t.a = pack_nibbles(lane(), lane(), lane(), lane(), lane(), lane(), lane(), lane());
            t.b = pack_nibbles(lane(), lane(), lane(), lane(), lane(), lane(), lane(), lane());
            t.c = uint32_t(int(t.c % 2049) - 1024);
        } else if (mode == "dot8_u4") {
            auto lane = [&] { return int8_t(next() % 16); };
            t.a = pack_nibbles(lane(), lane(), lane(), lane(), lane(), lane(), lane(), lane());
            t.b = pack_nibbles(lane(), lane(), lane(), lane(), lane(), lane(), lane(), lane());
            t.c = next() % 1024;
        }
        cases.push_back(t);
    }
    return cases;
}
