#include "capture_math.hpp"
#include "v2_common.hpp"
#include <iostream>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    using namespace kinect;
    try {
        require(color_pixel(1000, 100*256, 100, 3*256, 0) == std::array<std::int32_t, 2>{103,100}, "Depth-dependent RGB shift");
        // Upstream forward mapping subtracts start_lines*480 from the LINEAR index.
        require(color_pixel(1000, 100*256, 100, 0, 4) == std::array<std::int32_t, 2>{100,97}, "Registration padding");
        require(color_pixel(1000, 0, 0, 0, 4)[0] == -1, "Negative padding index rejected");
        require(color_pixel(1000, -1, 100, 0, 0)[0] == -1, "Negative fractional X rejected");
        require(color_pixel(1000, 640*256, 100, 0, 0)[0] == -1, "RGB column overflow rejected");
        require(color_pixel(1000, 0, 480, 0, 0)[0] == -1, "RGB row overflow rejected");
        require(color_pixel(0, 0, 0, 0, 0)[0] == -1, "Missing depth rejected");
        require(color_pixel(10000, 0, 0, 0, 0)[0] == -1, "Clipped libfreenect depth rejected");
        const auto p = camera_point(420, 140, 1000, 500);
        require(std::abs(p[0]-.2f)<1e-6 && std::abs(p[1]-.2f)<1e-6 && p[2]==1, "Meters and camera axis signs");
        require(camera_point(320,240,0,500)[2]==0, "Invalid XYZ stays missing");
        require(timestamp_difference(5,0xfffffff0u)==21, "Wrapped positive timestamp difference");
        require(timestamp_difference(0xfffffff0u,5)==-21, "Wrapped negative timestamp difference");
        require(timestamp_difference(1200000,0)/device_ticks_per_ms==20, "60 MHz ticks convert to milliseconds");
        Clock clock;
        require(clock.unwrap(0xfffffff0u)==0xfffffff0LL, "Initial timestamp");
        require(clock.unwrap(5)==0x100000005LL, "Unwrapped monotonic timestamp");
        bool rejected = false;
        try { clock.unwrap(5); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Repeated timestamp rejected");
        // Simulate three minutes of continuously serviced 30 Hz depth callbacks,
        // with monitor snapshots only once per minute (multiple uint32 wraps).
        Clock monitor_clock;
        std::int64_t unwrapped = 0;
        for (std::int64_t i=0; i<=5400; ++i)
            unwrapped=monitor_clock.unwrap(static_cast<std::uint32_t>(i*2000000));
        require(unwrapped==10800000000LL, "Continuous monitor survives multiple clock wraps");
        v2::Clock v2_clock;
        require(v2_clock.unwrap(0xfffffff0u)==0xfffffff0LL, "V2 initial timestamp");
        require(v2_clock.unwrap(5)==0x100000005LL, "V2 timestamp wrap");
        require(v2::tick_delta(5,0xfffffff0u)==21, "V2 wrapped pair delta");
        require(v2::tick_delta(160,0)/8.==20, "V2 eighth-millisecond timestamp units");
        rejected=false;
        try { v2_clock.unwrap(5); } catch(const std::runtime_error&) { rejected=true; }
        require(rejected, "V2 repeated timestamp rejected");
        std::cout << "Capture geometry, registration bounds/padding, and clock checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
