#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "v2_common.hpp"
#include <Kinect.h>
#include <wrl/client.h>
#include <thread>
namespace v2 {
using Microsoft::WRL::ComPtr;
inline void check(HRESULT hr, const char *operation) {
    if (FAILED(hr))
        throw std::runtime_error(std::string(operation) + " failed (HRESULT " +
                                 std::to_string(static_cast<unsigned long>(hr)) + ")");
}
class Driver {
    ComPtr<IKinectSensor> sensor;
    ComPtr<ICoordinateMapper> mapper;
    ComPtr<IMultiSourceFrameReader> reader;
    double last_ms = -1;
    float x_sign = 1, y_sign = 1;
    std::string serial;

  public:
    static constexpr const char *backend = "windows-sdk2";
    static constexpr const char *mapping = "SDK_2.0_per_frame";
    static constexpr const char *depth_format = "uint16_mm";
    ~Driver() {
        reader.Reset();
        mapper.Reset();
        if (sensor)
            sensor->Close();
    }
    std::vector<std::string> devices() {
        check(GetDefaultKinectSensor(&sensor), "Find Kinect v2");
        if (!sensor)
            return {};
        check(sensor->Open(), "Open Kinect v2");
        wchar_t name[256]{};
        const auto deadline = Steady::now() + std::chrono::seconds(3);
        while (Steady::now() < deadline) {
            BOOLEAN available = FALSE;
            if (SUCCEEDED(sensor->get_IsAvailable(&available)) && available &&
                SUCCEEDED(sensor->get_UniqueKinectId(256, name)) && name[0])
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!name[0]) {
            sensor->Close();
            sensor.Reset();
            return {};
        }
        const int n = WideCharToMultiByte(CP_UTF8, 0, name, -1, nullptr, 0, nullptr, nullptr);
        if (n <= 1)
            throw std::runtime_error("Invalid Kinect v2 identity");
        std::vector<char> utf8(n);
        WideCharToMultiByte(CP_UTF8, 0, name, -1, utf8.data(), n, nullptr, nullptr);
        serial = utf8.data();
        return {serial};
    }
    void open(const std::string &expected) {
        if (!sensor || expected != serial)
            throw std::runtime_error("Kinect v2 identity changed");
        check(sensor->get_CoordinateMapper(&mapper), "Coordinate mapper");
        check(sensor->OpenMultiSourceFrameReader(FrameSourceTypes_Color | FrameSourceTypes_Depth,
                                                 &reader),
              "Synchronized RGB/depth reader");
        UINT count = 0;
        PointF *rays = nullptr;
        check(mapper->GetDepthFrameToCameraSpaceTable(&count, &rays), "Factory ray table");
        if (count != pixels || !rays)
            throw std::runtime_error("Invalid Kinect v2 ray table");
        // Normalize SDK raster signs explicitly. Preserve raw maps through the
        // recorded signs; calibration never depends on a mirrored SDK display.
        x_sign = rays[width / 2 + 10].X > rays[width / 2 - 10].X ? 1.f : -1.f;
        y_sign = rays[(height / 2 + 10) * width].Y < rays[(height / 2 - 10) * width].Y ? 1.f : -1.f;
    }
    std::string metadata() {
        CameraIntrinsics d{};
        check(mapper->GetDepthCameraIntrinsics(&d), "Depth intrinsics");
        std::ostringstream out;
        out.precision(17);
        out << "\"driver_version\":\"Microsoft Kinect SDK "
               "2.0\",\"depth_grid\":\"native_distorted\",\"sdk_xyz_signs\":["
            << x_sign << ',' << y_sign << ",1],\"depth_intrinsics\":{\"fx\":" << d.FocalLengthX
            << ",\"fy\":" << d.FocalLengthY << ",\"cx\":" << d.PrincipalPointX
            << ",\"cy\":" << d.PrincipalPointY << ",\"k1\":" << d.RadialDistortionSecondOrder
            << ",\"k2\":" << d.RadialDistortionFourthOrder
            << ",\"k3\":" << d.RadialDistortionSixthOrder << '}';
        return out.str();
    }
    Sample next() {
        const auto deadline = Steady::now() + std::chrono::seconds(15);
        while (Steady::now() < deadline) {
            ComPtr<IMultiSourceFrame> set;
            if (FAILED(reader->AcquireLatestFrame(&set))) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            ComPtr<IColorFrameReference> cr;
            ComPtr<IDepthFrameReference> dr;
            check(set->get_ColorFrameReference(&cr), "Color reference");
            check(set->get_DepthFrameReference(&dr), "Depth reference");
            ComPtr<IColorFrame> color;
            ComPtr<IDepthFrame> depth;
            if (FAILED(cr->AcquireFrame(&color)) || FAILED(dr->AcquireFrame(&depth)))
                continue;
            INT64 ct = 0, dt = 0;
            check(color->get_RelativeTime(&ct), "Color time");
            check(depth->get_RelativeTime(&dt), "Depth time");
            if (dt / 10000. <= last_ms || std::abs(ct - dt) > 200000)
                continue;
            Sample out;
            out.depth_ms = last_ms = dt / 10000.;
            out.color_ms = ct / 10000.;
            std::vector<UINT16> values(pixels);
            check(depth->CopyFrameDataToArray(pixels, values.data()), "Depth transfer");
            out.depth.assign(values.begin(), values.end());
            out.bgra.resize(color_width * color_height * 4);
            check(color->CopyConvertedFrameDataToArray(static_cast<UINT>(out.bgra.size()),
                                                       out.bgra.data(), ColorImageFormat_Bgra),
                  "Color transfer");
            std::vector<CameraSpacePoint> xyz(pixels);
            std::vector<ColorSpacePoint> uv(pixels);
            check(mapper->MapDepthFrameToCameraSpace(pixels, values.data(), pixels, xyz.data()),
                  "Depth XYZ mapping");
            check(mapper->MapDepthFrameToColorSpace(pixels, values.data(), pixels, uv.data()),
                  "Color mapping");
            out.xyz.resize(pixels * 3);
            out.uv.assign(pixels * 2, -1);
            for (int p = 0; p < pixels; ++p) {
                out.xyz[p * 3] = x_sign * xyz[p].X;
                out.xyz[p * 3 + 1] = y_sign * xyz[p].Y;
                out.xyz[p * 3 + 2] = xyz[p].Z;
                if (values[p] && std::isfinite(uv[p].X) && std::isfinite(uv[p].Y) &&
                    uv[p].X >= -.5f && uv[p].Y >= -.5f && uv[p].X < color_width - .5f &&
                    uv[p].Y < color_height - .5f) {
                    out.uv[p * 2] = static_cast<int>(std::floor(uv[p].X + .5f));
                    out.uv[p * 2 + 1] = static_cast<int>(std::floor(uv[p].Y + .5f));
                }
            }
            return out;
        }
        throw std::runtime_error(
            "No synchronized Kinect v2 RGB/depth frames; check USB 3, adapter and SDK runtime");
    }
};
} // namespace v2
