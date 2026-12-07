#include "reference.hpp"
#include <iostream>

int main() {
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("CPU reference self-test failed");
    };
    check(pack_i8(1, -2, 3, -4) == 0xfc03fe01);
    check(pack_i16(3, 4) == 0x00040003);
    check(pack_nibbles(1, 2, 3, 4, 5, 6, 7, 8) == 0x87654321);
    check(half_value(0x3800) == 0.5f);
    check(half_value(0xc200) == -3.0f);
    check(reference("baseline", {0xffffffff, 2, 3}) == 4);

    // Smoke vectors: first entry of each non-suite list.
    check(reference("dot2_f16", test_cases("dot2_f16", false)[0]) == 0x41c00000); // 24.0
    check(reference("dot2_i16", test_cases("dot2_i16", false)[0]) == 40);
    check(reference("dot2_u16", test_cases("dot2_u16", false)[0]) == 24);
    check(reference("dot4_i8", test_cases("dot4_i8", false)[0]) == uint32_t(-59));
    check(reference("dot4_u8", test_cases("dot4_u8", false)[0]) == 71);
    check(reference("dot8_i4", test_cases("dot8_i4", false)[0]) == 205);
    check(reference("dot8_u4", test_cases("dot8_u4", false)[0]) == 205);

    // Fixed vectors with known expected results.
    check(reference("dot2_i16", {pack_i16(-2, 3), pack_i16(4, -5), 1}) == uint32_t(-22));
    check(reference("dot2_i16", {pack_i16(1, 0), pack_i16(2, 0), 0}) == 2);
    check(reference("dot2_i16", {pack_i16(0, 1), pack_i16(0, 2), 0}) == 2);
    check(reference("dot2_u16", {pack_i16(1000, 2000), pack_i16(3000, 4000), 0}) == 11000000u);
    check(reference("dot2_u16", {pack_i16(65535, 65535), pack_i16(1, 1), 0}) == 131070u);
    check(reference("dot4_i8", test_cases("dot4_i8", true)[2]) == uint32_t(-32501));
    check(reference("dot4_u8", {pack_i8(255, 255, 255, 255), pack_i8(255, 255, 255, 255), 0}) == 260100u);
    check(reference("dot8_i4", {pack_nibbles(7, -8, -1, 0, 7, -8, -1, 0),
                                pack_nibbles(7, -8, -1, 0, 7, -8, -1, 0), 0}) == 228);
    check(reference("dot8_u4", {pack_nibbles(15, 15, 15, 15, 15, 15, 15, 15),
                                pack_nibbles(15, 15, 15, 15, 15, 15, 15, 15), 0}) == 1800u);

    // Deterministic randomized suites: consistency and a few fixed cases.
    for (auto mode : {"baseline", "dot2_f16", "dot2_i16", "dot2_u16",
                      "dot4_i8", "dot4_u8", "dot8_i4", "dot8_u4"}) {
        auto cases = test_cases(mode, true);
        auto repeat = test_cases(mode, true);
        check(cases.size() >= 259);
        for (unsigned i = 0; i < cases.size(); ++i) {
            check(cases[i].a == repeat[i].a && cases[i].b == repeat[i].b &&
                  cases[i].c == repeat[i].c);
            const auto result = reference(mode, cases[i]);
            check(result != 0xdeadbeef);
            check(result != 0x13579bdf);
            if (std::string_view(mode) == "dot2_f16")
                check(std::isfinite(std::bit_cast<float>(result)));
        }
    }
    std::cout << "PASS: packing, CPU references, fixed vectors and deterministic suites\n";
}
