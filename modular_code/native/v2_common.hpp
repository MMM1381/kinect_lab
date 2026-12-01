// Common Kinect v2 bundle contract. No driver headers leak into the writer.
#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace v2 {
constexpr int width = 512, height = 424, pixels = width * height, color_width = 1920,
              color_height = 1080;
using Steady = std::chrono::steady_clock;
inline std::string quote(const std::string &value) {
    std::string out = "\"";
    for (unsigned char c : value) {
        if (c < 32)
            throw std::runtime_error("Invalid control character in device metadata");
        if (c == '"' || c == '\\')
            out += '\\';
        out += static_cast<char>(c);
    }
    return out + '"';
}
struct Sample {
    std::vector<std::uint8_t> bgra;
    std::vector<float> depth, native_depth, xyz;
    std::vector<std::int32_t> uv;
    double color_ms = 0, depth_ms = 0;
    std::uint32_t color_sequence = 0, depth_sequence = 0;
};
// Reject nonstationary/unsynchronized sets, including signed clock wrap deltas.
inline std::int64_t tick_delta(std::uint32_t a, std::uint32_t b) {
    const auto delta = static_cast<std::uint32_t>(a - b);
    return delta <= 0x7fffffffU ? static_cast<std::int64_t>(delta)
                                : static_cast<std::int64_t>(delta) - 0x100000000LL;
}
struct Clock {
    bool started = false;
    std::uint32_t last = 0;
    std::int64_t ticks = 0;
    std::int64_t unwrap(std::uint32_t value) {
        if (!started) {
            started = true;
            last = value;
            ticks = value;
            return ticks;
        }
        const auto delta = tick_delta(value, last);
        if (delta <= 0)
            throw std::runtime_error("Non-increasing depth timestamps");
        last = value;
        ticks += delta;
        return ticks;
    }
};
} // namespace v2
