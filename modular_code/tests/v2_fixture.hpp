#pragma once
#include "v2_common.hpp"
#include <thread>
namespace v2 {
// Test adapter exercises the production writer with unequal native image grids,
// fractional depths, missing values, and full-resolution RGB correspondences.
class Driver {
    unsigned sequence = 0;

  public:
    static constexpr const char *backend = "libfreenect2";
    static constexpr const char *mapping = "libfreenect2_factory_rectified_v1";
    static constexpr const char *depth_format = "float32_mm_rectified";
    std::vector<std::string> devices() { return {"fixture-v2"}; }
    void open(const std::string &) {}
    std::string metadata() {
        return "\"synthetic\":true,\"driver_version\":\"fixture\",\"depth_intrinsics\":{\"fx\":365,"
               "\"fy\":365,\"cx\":256,\"cy\":212}";
    }
    Sample next() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        Sample s;
        s.color_sequence = s.depth_sequence = ++sequence;
        s.depth_ms = sequence * 1000. / 30;
        s.color_ms = s.depth_ms + 2;
        s.bgra.resize(color_width * color_height * 4);
        for (int y = 0; y < color_height; ++y)
            for (int x = 0; x < color_width; ++x) {
                int p = y * color_width + x;
                s.bgra[p * 4] = 17;
                s.bgra[p * 4 + 1] = y % 256;
                s.bgra[p * 4 + 2] = x % 256;
                s.bgra[p * 4 + 3] = 255;
            }
        s.depth.assign(pixels, 1000.25f);
        s.native_depth = s.depth;
        s.xyz.resize(pixels * 3);
        s.uv.resize(pixels * 2);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                int p = y * width + x;
                s.xyz[p * 3] = (x + .5f - 256) / 365 * 1.00025f;
                s.xyz[p * 3 + 1] = -(y + .5f - 212) / 365 * 1.00025f;
                s.xyz[p * 3 + 2] = 1.00025f;
                s.uv[p * 2] = x * 3 + 150;
                s.uv[p * 2 + 1] = y * 2 + 50;
            }
        s.native_depth[0] = std::numeric_limits<float>::quiet_NaN();
        s.depth[0] = 0;
        s.xyz[0] = s.xyz[1] = s.xyz[2] = std::numeric_limits<float>::quiet_NaN();
        s.uv[0] = s.uv[1] = -1;
        return s;
    }
};
} // namespace v2
