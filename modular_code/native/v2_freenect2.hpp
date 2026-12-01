#pragma once
#include "v2_common.hpp"
#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/logger.h>
#include <memory>
namespace v2 {
class Driver {
    libfreenect2::Freenect2 context;
    libfreenect2::Freenect2Device *device = nullptr;
    libfreenect2::SyncMultiFrameListener listener{libfreenect2::Frame::Color |
                                                  libfreenect2::Frame::Depth};
    std::unique_ptr<libfreenect2::Registration> registration;
    libfreenect2::Frame rectified{width, height, 4}, registered{width, height, 4};
    Clock clock;

  public:
    static constexpr const char *backend = "libfreenect2";
    static constexpr const char *mapping = "libfreenect2_factory_rectified_v1";
    static constexpr const char *depth_format = "float32_mm_rectified";
    Driver() {
        libfreenect2::setGlobalLogger(
            libfreenect2::createConsoleLogger(libfreenect2::Logger::Warning));
    }
    ~Driver() {
        if (device) {
            device->stop();
            device->close();
        }
    }
    std::vector<std::string> devices() {
        std::vector<std::string> out;
        const int n = context.enumerateDevices();
        for (int i = 0; i < n; ++i)
            out.push_back(context.getDeviceSerialNumber(i));
        return out;
    }
    void open(const std::string &serial) {
        // libfreenect2 consumes the pipeline even when open fails.
        auto *pipeline = new libfreenect2::CpuPacketPipeline();
        device = context.openDevice(serial, pipeline);
        if (!device) {
            throw std::runtime_error("Cannot open Kinect v2; check USB 3, power adapter, udev "
                                     "rules and competing applications");
        }
        libfreenect2::Freenect2Device::Config config;
        config.MinDepth = .5f;
        config.MaxDepth = 10.f;
        config.EnableBilateralFilter = false;
        config.EnableEdgeAwareFilter = false;
        device->setConfiguration(config);
        device->setColorFrameListener(&listener);
        device->setIrAndDepthFrameListener(&listener);
        if (!device->start())
            throw std::runtime_error("Kinect v2 stream start failed");
        registration = std::make_unique<libfreenect2::Registration>(device->getIrCameraParams(),
                                                                    device->getColorCameraParams());
    }
    std::string metadata() {
        const auto d = device->getIrCameraParams();
        const auto c = device->getColorCameraParams();
        std::ostringstream out;
        out.precision(17);
        out << "\"driver_version\":" << quote(LIBFREENECT2_VERSION)
            << ",\"firmware_version\":" << quote(device->getFirmwareVersion())
            << ",\"depth_grid\":\"factory_rectified\",\"depth_intrinsics\":{\"fx\":" << d.fx
            << ",\"fy\":" << d.fy << ",\"cx\":" << d.cx << ",\"cy\":" << d.cy << ",\"k1\":" << d.k1
            << ",\"k2\":" << d.k2 << ",\"k3\":" << d.k3 << ",\"p1\":" << d.p1 << ",\"p2\":" << d.p2
            << "},\"color_factory_parameters\":{";
        const auto field = [&out](const char *name, float value) {
            out << quote(name) << ':' << value << ',';
        };
        field("fx", c.fx);
        field("fy", c.fy);
        field("cx", c.cx);
        field("cy", c.cy);
        field("shift_d", c.shift_d);
        field("shift_m", c.shift_m);
        field("mx_x3y0", c.mx_x3y0);
        field("mx_x0y3", c.mx_x0y3);
        field("mx_x2y1", c.mx_x2y1);
        field("mx_x1y2", c.mx_x1y2);
        field("mx_x2y0", c.mx_x2y0);
        field("mx_x0y2", c.mx_x0y2);
        field("mx_x1y1", c.mx_x1y1);
        field("mx_x1y0", c.mx_x1y0);
        field("mx_x0y1", c.mx_x0y1);
        field("mx_x0y0", c.mx_x0y0);
        field("my_x3y0", c.my_x3y0);
        field("my_x0y3", c.my_x0y3);
        field("my_x2y1", c.my_x2y1);
        field("my_x1y2", c.my_x1y2);
        field("my_x2y0", c.my_x2y0);
        field("my_x0y2", c.my_x0y2);
        field("my_x1y1", c.my_x1y1);
        field("my_x1y0", c.my_x1y0);
        field("my_x0y1", c.my_x0y1);
        out << "\"my_x0y0\":" << c.my_x0y0
            << "},\"decoder\":{\"pipeline\":\"cpu\",\"min_depth_m\":0.5,\"max_depth_m\":10,"
            << "\"bilateral_filter\":false,\"edge_aware_filter\":false,\"registration_occlusion_"
               "filter\":false}";
        return out.str();
    }
    Sample next() {
        const auto deadline = Steady::now() + std::chrono::seconds(15);
        while (Steady::now() < deadline) {
            libfreenect2::FrameMap frames;
            if (!listener.waitForNewFrame(frames, 1000))
                continue;
            struct Release {
                libfreenect2::SyncMultiFrameListener &l;
                libfreenect2::FrameMap &f;
                ~Release() { l.release(f); }
            } release{listener, frames};
            const auto *rgb = frames[libfreenect2::Frame::Color];
            const auto *depth = frames[libfreenect2::Frame::Depth];
            if (rgb->status || depth->status)
                continue;
            const auto delta = tick_delta(rgb->timestamp, depth->timestamp);
            if (std::abs(delta) > 160)
                continue; // timestamps are eighth-millisecond ticks
            if (rgb->width != color_width || rgb->height != color_height ||
                rgb->bytes_per_pixel != 4 || depth->width != width || depth->height != height ||
                depth->format != libfreenect2::Frame::Float)
                throw std::runtime_error("Unexpected Kinect v2 native frame format");
            Sample out;
            out.depth_ms = clock.unwrap(depth->timestamp) / 8.;
            out.color_ms = out.depth_ms + delta / 8.;
            out.color_sequence = rgb->sequence;
            out.depth_sequence = depth->sequence;
            out.bgra.assign(rgb->data, rgb->data + color_width * color_height * 4);
            if (rgb->format == libfreenect2::Frame::RGBX) {
                for (int p = 0; p < color_width * color_height; ++p)
                    std::swap(out.bgra[p * 4], out.bgra[p * 4 + 2]);
            } else if (rgb->format != libfreenect2::Frame::BGRX)
                throw std::runtime_error("Unknown Kinect v2 color channel order");
            const auto *original = reinterpret_cast<const float *>(depth->data);
            out.native_depth.assign(original, original + pixels);
            // The upstream registration kernel casts depth to an integer before
            // checking NaN. Sanitize only a temporary working copy, never the archive.
            std::vector<float> sanitized = out.native_depth;
            for (auto &z : sanitized)
                if (!std::isfinite(z) || z <= 0)
                    z = 0;
            libfreenect2::Frame clean{width, height, 4,
                                      reinterpret_cast<unsigned char *>(sanitized.data())};
            std::vector<int> offsets(pixels, -1);
            registration->apply(rgb, &clean, &rectified, &registered, false, nullptr,
                                offsets.data());
            auto *values = reinterpret_cast<float *>(rectified.data);
            out.depth.assign(values, values + pixels);
            out.xyz.resize(pixels * 3);
            out.uv.assign(pixels * 2, -1);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const int p = y * width + x;
                    float px, py, pz;
                    registration->getPointXYZ(&rectified, y, x, px, py, pz);
                    out.xyz[p * 3] = px;
                    out.xyz[p * 3 + 1] = -py;
                    out.xyz[p * 3 + 2] = pz;
                    if (offsets[p] >= 0 && std::isfinite(pz) && pz > 0) {
                        out.uv[p * 2] = offsets[p] % color_width;
                        out.uv[p * 2 + 1] = offsets[p] / color_width;
                    }
                }
            return out;
        }
        throw std::runtime_error(
            "No synchronized Kinect v2 RGB/depth pair within 20 ms; check USB 3 and power");
    }
};
} // namespace v2
