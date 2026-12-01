#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace kinect {
constexpr int width = 640, height = 480, pixels = width * height;
constexpr std::int64_t device_ticks_per_ms = 60000;

// libfreenect's forward registration applies padding to the LINEAR RGB index.
// See OpenKinect/libfreenect v0.6.4 src/registration.c, freenect_apply_registration.
// Keep arithmetic signed and check bounds before turning it back into (u,v).
inline std::array<std::int32_t, 2> color_pixel(std::uint16_t depth_mm,
        std::int32_t table_x, std::int32_t table_y, std::int32_t shift,
        std::uint16_t start_lines) {
    const std::int64_t fixed_x = std::int64_t(table_x) + shift;
    if (depth_mm == 0 || depth_mm >= 10000 || fixed_x < 0)
        return {-1, -1};
    const std::int64_t x = fixed_x / 256;
    const std::int64_t index = std::int64_t(table_y) * width + x
                            - std::int64_t(start_lines) * height;
    if (x >= width || table_y < 0 || table_y >= height || index < 0 || index >= pixels)
        return {-1, -1};
    return {static_cast<std::int32_t>(index % width), static_cast<std::int32_t>(index / width)};
}

// Same factory zero-plane model as freenect_camera_to_world, expressed in meters
// with Y upward to match the pipeline's physical square-order convention.
inline std::array<float, 3> camera_point(int x, int y, std::uint16_t depth_mm, double focal_px) {
    if (!std::isfinite(focal_px) || focal_px <= 0)
        throw std::runtime_error("Invalid factory depth focal length");
    if (depth_mm == 0 || depth_mm >= 10000) return {0, 0, 0};
    const double z = depth_mm / 1000.0;
    return {static_cast<float>((x - width / 2) * z / focal_px),
            static_cast<float>(-(y - height / 2) * z / focal_px), static_cast<float>(z)};
}

// libfreenect exposes a 60 MHz uint32 device clock, wrapping every ~71.6 seconds.
// See OpenNI2-FreenectDriver/src/VideoStream.hpp in upstream libfreenect.
inline std::int64_t timestamp_difference(std::uint32_t a, std::uint32_t b) {
    std::int64_t delta = std::int64_t(a) - b;
    if (delta > std::numeric_limits<std::int32_t>::max()) delta -= (std::int64_t(1) << 32);
    if (delta < std::numeric_limits<std::int32_t>::min()) delta += (std::int64_t(1) << 32);
    return delta;
}

class Clock {
    bool initialized_ = false;
    std::uint32_t previous_ = 0;
    std::int64_t value_ = 0;
public:
    std::int64_t unwrap(std::uint32_t timestamp) {
        if (!initialized_) {
            initialized_ = true;
            value_ = timestamp;
        } else {
            const auto step = timestamp_difference(timestamp, previous_);
            if (step <= 0) throw std::runtime_error("Device depth timestamps are not strictly increasing");
            value_ += step;
        }
        previous_ = timestamp;
        return value_;
    }
};
} // namespace kinect
