// Kinect v2 writer shared by Linux libfreenect2, Windows SDK 2, and test fixtures.
#include "v2_common.hpp"
#if defined(KINECT_V2_FIXTURE)
#include "v2_fixture.hpp"
#elif defined(_WIN32)
#include "v2_sdk2.hpp"
#else
#include "v2_freenect2.hpp"
#endif
#include <filesystem>
#include <fstream>
#include <iostream>
#include <csignal>
namespace fs = std::filesystem;
volatile std::sig_atomic_t interrupted = 0;
void stop(int) { interrupted = 1; }
template <class T> void write(const fs::path &path, const std::vector<T> &values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write " + path.string());
}
double numeric(const char *text) {
    std::size_t n = 0;
    const double value = std::stod(text, &n);
    if (n != std::strlen(text) || !std::isfinite(value))
        throw std::runtime_error("Expected a finite number");
    return value;
}
int integer(const char *text) {
    const auto n = numeric(text);
    if (n != std::floor(n) || n < 0 || n > 100000)
        throw std::runtime_error("Expected a nonnegative integer");
    return static_cast<int>(n);
}
int main(int argc, char **argv) {
    try {
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        const std::uint16_t endian = 1;
        if (*reinterpret_cast<const std::uint8_t *>(&endian) != 1)
            throw std::runtime_error("Little-endian host required");
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << v2::Driver::backend << "; Kinect v2; capture schema 4\n";
            return 0;
        }
        v2::Driver driver;
        if (argc == 2 && std::string(argv[1]) == "--list") {
            const auto devices = driver.devices();
            std::cout << "Available sensors: " << devices.size() << '\n';
            for (std::size_t i = 0; i < devices.size(); ++i)
                std::cout << i << ' '
                          << v2::quote(std::string(v2::Driver::backend) + ":" + devices[i]) << '\n';
            return 0;
        }
        std::string requested_sensor;
        if(argc>=3 && std::string(argv[argc-2])=="--sensor-id") {
            requested_sensor=argv[argc-1];argc-=2;
        }
        const bool monitor = argc >= 2 && std::string(argv[1]) == "--monitor";
        if ((!monitor && (argc < 2 || argc > 4)) || (monitor && (argc < 3 || argc > 6)))
            throw std::runtime_error(
                "Usage: capture_v2 NEW_DIRECTORY [pairs=12] [index=0], --list, --version, or "
                "--monitor NEW_DIRECTORY [minutes=60] [index=0] [interval_seconds=60]");
        const auto out = fs::absolute(argv[monitor ? 2 : 1]);
        const double minutes = monitor && argc > 3 ? numeric(argv[3]) : 60,
                     interval = monitor && argc > 5 ? numeric(argv[5]) : 60;
        if (monitor && (minutes < .1 || minutes > 120 || interval < 1 || interval > 600))
            throw std::runtime_error("Invalid monitor duration/interval");
        const int pairs = monitor ? static_cast<int>(minutes * 60 / interval) + 1
                                  : (argc > 2 ? integer(argv[2]) : 12);
        int index =
            monitor ? (argc > 4 ? integer(argv[4]) : 0) : (argc > 3 ? integer(argv[3]) : 0);
        if (pairs < 3 || pairs > (monitor ? 1000 : 120))
            throw std::runtime_error("Need 3..120 burst pairs or 3..1000 monitor samples");
        if (fs::exists(out))
            throw std::runtime_error("Output directory already exists");
        const auto devices = driver.devices();
        if(!requested_sensor.empty()) {
            index=-1;
            for(std::size_t i=0;i<devices.size();++i)
                if(std::string(v2::Driver::backend)+":"+devices[i]==requested_sensor) index=static_cast<int>(i);
            if(index<0) throw std::runtime_error("Selected Kinect v2 serial is no longer connected; rescan devices");
        }
        if (index >= static_cast<int>(devices.size()))
            throw std::runtime_error(
                "No Kinect v2 found; check USB 3, power adapter and access rules");
        if (devices[index].empty())
            throw std::runtime_error("Sensor lacks a stable identity");
        driver.open(devices[index]);
        std::cout << "Warming up Kinect v2 streams..." << std::endl;
        const auto warm = v2::Steady::now() + std::chrono::seconds(2);
        do {
            driver.next();
        } while (!interrupted && v2::Steady::now() < warm);
        fs::create_directories(out.parent_path());
        if (!fs::create_directory(out))
            throw std::runtime_error("Output directory already exists");
        std::ostringstream manifest;
        manifest.precision(17);
        manifest << "{\"schema_version\":4,\"sensor_type\":\"kinect_v2\",\"backend\":"
                 << v2::quote(v2::Driver::backend) << ",\"sensor_id\":"
                 << v2::quote(std::string(v2::Driver::backend) + ":" + devices[index])
                 << ",\"camera_serial\":" << v2::quote(devices[index])
                 << ",\"width\":512,\"height\":424,\"color_width\":1920,\"color_height\":1080,"
                    "\"depth_units\":\"mm\",\"depth_format\":"
                 << v2::quote(v2::Driver::depth_format)
                 << ",\"camera_frame\":\"kinect_v2_depth_xright_yup_zforward\",\"mapping\":"
                 << v2::quote(v2::Driver::mapping)
                 << ",\"axis_convention\":\"X right, Y up, Z "
                    "forward\",\"near_mode\":false,\"capture_mode\":"
                 << v2::quote(monitor ? "continuous_stability_monitor" : "burst")
                 << ",\"nominal_interval_seconds\":" << (monitor ? interval : 0) << ','
                 << driver.metadata() << ",\"pairs\":[";
        const auto start = v2::Steady::now();
        double previous = -1;
        for (int i = 0; i < pairs; ++i) {
            if (interrupted)
                throw std::runtime_error("Capture interrupted");
            auto sample = driver.next();
            const auto desired = start + std::chrono::duration<double>(i * interval);
            while (monitor && v2::Steady::now() < desired && !interrupted)
                sample = driver.next();
            if (interrupted)
                throw std::runtime_error("Capture interrupted");
            if (sample.depth_ms <= previous ||
                std::abs(sample.color_ms - sample.depth_ms) > 20.000001)
                throw std::runtime_error("Invalid frame timestamp pairing");
            previous = sample.depth_ms;
            const auto folder = out / ("pair_" + std::to_string(i));
            fs::create_directory(folder);
            write(folder / "color_bgra.raw", sample.bgra);
            write(folder / "xyz_m.raw", sample.xyz);
            write(folder / "depth_to_color.raw", sample.uv);
            if (sample.native_depth.empty()) {
                std::vector<std::uint16_t> depth(sample.depth.begin(), sample.depth.end());
                write(folder / "depth_mm.raw", depth);
            } else {
                write(folder / "depth_mm.raw", sample.depth);
                write(folder / "native_depth_mm.raw", sample.native_depth);
            }
            if (i)
                manifest << ',';
            manifest << "{\"directory\":" << v2::quote(folder.filename().string())
                     << ",\"depth_timestamp_ms\":" << sample.depth_ms
                     << ",\"color_timestamp_ms\":" << sample.color_ms
                     << ",\"depth_sequence\":" << sample.depth_sequence
                     << ",\"color_sequence\":" << sample.color_sequence << ",\"near_mode\":false}";
            std::cout << "Saved pair " << i + 1 << '/' << pairs << std::endl;
        }
        manifest << "]}";
        std::ofstream file(out / "capture.json");
        file << manifest.str();
        file.close();
        if (!file)
            throw std::runtime_error("Cannot write capture manifest");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
