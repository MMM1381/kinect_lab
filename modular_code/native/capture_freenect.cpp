// Linux Kinect v1 acquisition. Native depth stays unregistered and in millimeters.
#include <libfreenect.h>
#include <libfreenect_registration.h>
#include "capture_math.hpp"
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Steady = std::chrono::steady_clock;
using namespace kinect;
volatile std::sig_atomic_t interrupted = 0;
void stop(int) { interrupted = 1; }

void check(int result, const char* operation) {
    if (result < 0) throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(result) + ")");
}

std::string json_string(const std::string& input) {
    std::string output = "\"";
    for (unsigned char c : input) {
        if (c < 32) throw std::runtime_error("Unexpected control character in sensor serial");
        if (c == '"' || c == '\\') output += '\\';
        output += static_cast<char>(c);
    }
    return output + '"';
}

template<class T> void write_raw(const fs::path& path, const std::vector<T>& values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    stream.close();
    if (!stream) throw std::runtime_error("Cannot write " + path.string());
}

struct Context {
    freenect_context* pointer = nullptr;
    Context() {
        check(freenect_init(&pointer, nullptr), "libfreenect initialization");
        freenect_set_log_level(pointer, FREENECT_LOG_WARNING);
        // RGB/depth only: motor/audio firmware is unnecessary for acquisition.
        freenect_select_subdevices(pointer, FREENECT_DEVICE_CAMERA);
    }
    ~Context() { if (pointer) freenect_shutdown(pointer); }
};

std::vector<std::string> serials(Context& context) {
    freenect_device_attributes* attributes = nullptr;
    check(freenect_list_device_attributes(context.pointer, &attributes), "Sensor enumeration");
    std::vector<std::string> result;
    for (auto* p = attributes; p; p = p->next)
        result.emplace_back(p->camera_serial ? p->camera_serial : "");
    freenect_free_device_attributes(attributes);
    return result;
}

template<class T> struct Sample {
    std::vector<T> values;
    std::uint32_t timestamp;
    std::uint64_t sequence;
    std::int64_t unwrapped_ticks;
};
using Color = Sample<std::uint8_t>;
using Depth = Sample<std::uint16_t>;

struct Device {
    freenect_device* pointer = nullptr;
    freenect_registration registration{};
    bool video_started = false, depth_started = false, registration_copied = false;
    std::deque<Color> colors;
    std::deque<Depth> depths;
    std::uint64_t color_count = 0, depth_count = 0;
    Clock depth_clock;
    std::string callback_error;

    ~Device() {
        if (video_started) freenect_stop_video(pointer);
        if (depth_started) freenect_stop_depth(pointer);
        if (registration_copied) freenect_destroy_registration(&registration);
        if (pointer) freenect_close_device(pointer);
    }

    static void color_callback(freenect_device* device, void* buffer, std::uint32_t timestamp) {
        auto& self = *static_cast<Device*>(freenect_get_user(device));
        const auto* data = static_cast<const std::uint8_t*>(buffer);
        self.colors.push_back({std::vector<std::uint8_t>(data, data + pixels * 3), timestamp, ++self.color_count, 0});
        if (self.colors.size() > 8) self.colors.pop_front();
    }

    static void depth_callback(freenect_device* device, void* buffer, std::uint32_t timestamp) {
        auto& self = *static_cast<Device*>(freenect_get_user(device));
        const auto* data = static_cast<const std::uint16_t*>(buffer);
        // Unwrap EVERY streamed depth frame, including monitor frames that are
        // discarded. Snapshot intervals can span several complete clock wraps.
        try {
            const auto ticks = self.depth_clock.unwrap(timestamp);
            self.depths.push_back({std::vector<std::uint16_t>(data, data + pixels), timestamp, ++self.depth_count, ticks});
        } catch (const std::exception& error) {
            self.callback_error = error.what();
        }
        if (self.depths.size() > 8) self.depths.pop_front();
    }

    void open(Context& context, const std::string& serial) {
        check(freenect_open_device_by_camera_serial(context.pointer, &pointer, serial.c_str()),
              "Opening camera (check its power adapter, USB access rules, and competing applications)");
        const auto rgb = freenect_find_video_mode(FREENECT_RESOLUTION_MEDIUM, FREENECT_VIDEO_RGB);
        const auto mm = freenect_find_depth_mode(FREENECT_RESOLUTION_MEDIUM, FREENECT_DEPTH_MM);
        if (!rgb.is_valid || !mm.is_valid || rgb.width != width || rgb.height != height
            || mm.width != width || mm.height != height || rgb.bytes != pixels * 3
            || mm.bytes != pixels * 2 || rgb.framerate != 30 || mm.framerate != 30)
            throw std::runtime_error("Expected 640x480 RGB and native millimeter depth at 30 fps");
        check(freenect_set_video_mode(pointer, rgb), "RGB mode");
        check(freenect_set_depth_mode(pointer, mm), "Native millimeter depth mode");
        check(freenect_set_flag(pointer, FREENECT_MIRROR_VIDEO, FREENECT_OFF), "Unmirrored RGB");
        check(freenect_set_flag(pointer, FREENECT_MIRROR_DEPTH, FREENECT_OFF), "Unmirrored depth");
        freenect_set_user(pointer, this);
        freenect_set_video_callback(pointer, color_callback);
        freenect_set_depth_callback(pointer, depth_callback);
        registration = freenect_copy_registration(pointer);
        registration_copied = true;
        if (!registration.registration_table || !registration.depth_to_rgb_shift || !registration.raw_to_mm_shift)
            throw std::runtime_error("Factory registration tables unavailable");
        check(freenect_start_video(pointer), "Starting RGB stream"); video_started = true;
        check(freenect_start_depth(pointer), "Starting depth stream"); depth_started = true;
    }

    std::pair<Color, Depth> next_pair(Context& context) {
        const auto deadline = Steady::now() + std::chrono::seconds(10);
        auto min_delta=std::numeric_limits<std::int64_t>::max();
        const auto initial_color=color_count, initial_depth=depth_count;
        while (!interrupted && Steady::now() < deadline) {
            if (!callback_error.empty()) throw std::runtime_error(callback_error);
            while (!colors.empty() && !depths.empty()) {
                const auto delta = timestamp_difference(colors.front().timestamp, depths.front().timestamp);
                min_delta=std::min(min_delta,std::abs(delta));
                if (std::abs(delta) <= 20 * device_ticks_per_ms) {
                    auto color = std::move(colors.front()); colors.pop_front();
                    auto depth = std::move(depths.front()); depths.pop_front();
                    return {std::move(color), std::move(depth)};
                }
                if (delta < 0) colors.pop_front(); else depths.pop_front();
            }
            timeval timeout{0, 50000};
            check(freenect_process_events_timeout(context.pointer, &timeout), "USB event processing");
        }
        if(interrupted) throw std::runtime_error("Capture interrupted");
        std::ostringstream details;
        details << "No RGB/depth pair within 20 ms for ten seconds; received " << color_count-initial_color
                << " RGB and " << depth_count-initial_depth << " depth frames";
        if(min_delta!=std::numeric_limits<std::int64_t>::max()) details << "; closest timestamp gap " << min_delta/static_cast<double>(device_ticks_per_ms) << " ms";
        throw std::runtime_error(details.str()+". Check USB/power and competing camera applications");
    }
};

int integer(const char* text) {
    std::size_t end = 0;
    const int result = std::stoi(text, &end);
    if (end != std::strlen(text)) throw std::runtime_error("Expected an integer argument");
    return result;
}
double number(const char* text) {
    std::size_t end = 0;
    const double result = std::stod(text, &end);
    if (end != std::strlen(text) || !std::isfinite(result)) throw std::runtime_error("Expected a finite number");
    return result;
}

int main(int argc, char** argv) {
    try {
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        const std::uint16_t endian = 1;
        if (*reinterpret_cast<const std::uint8_t*>(&endian) != 1)
            throw std::runtime_error("Raw bundle export requires a little-endian host");
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << "libfreenect " << FREENECT_BUILD_VERSION << "; capture schema 3\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--list") {
            Context context;
            const auto devices = serials(context);
            std::cout << "Available sensors: " << devices.size() << '\n';
            for (std::size_t i = 0; i < devices.size(); ++i) std::cout << i << ' ' << devices[i] << '\n';
            return 0;
        }
        std::string requested_sensor;
        if (argc >= 3 && std::string(argv[argc-2]) == "--sensor-id") {
            requested_sensor=argv[argc-1];argc-=2;
        }
        const bool monitor = argc >= 2 && std::string(argv[1]) == "--monitor";
        if ((!monitor && (argc < 2 || argc > 4)) || (monitor && (argc < 3 || argc > 6)))
            throw std::runtime_error("Usage: capture NEW_DIRECTORY [pairs=12] [sensor_index=0], --list, --version, or --monitor NEW_DIRECTORY [minutes=60] [sensor_index=0] [interval_seconds=60]");
        const fs::path out = fs::absolute(argv[monitor ? 2 : 1]);
        const double minutes = monitor && argc > 3 ? number(argv[3]) : 60;
        const double interval = monitor && argc > 5 ? number(argv[5]) : 60;
        if (monitor && (minutes < .1 || minutes > 120 || interval < 1 || interval > 600))
            throw std::runtime_error("Monitor duration must be 0.1..120 minutes and interval 1..600 seconds");
        const int pairs = monitor ? static_cast<int>(minutes * 60 / interval) + 1 : (argc > 2 ? integer(argv[2]) : 12);
        int index = monitor ? (argc > 4 ? integer(argv[4]) : 0) : (argc > 3 ? integer(argv[3]) : 0);
        if (pairs < 3 || pairs > (monitor ? 1000 : 120)) throw std::runtime_error("Need 3..120 burst pairs or 3..1000 monitor samples");
        if (index < 0) throw std::runtime_error("Sensor index must be nonnegative");
        if (fs::exists(out)) throw std::runtime_error("Output directory already exists; choose a new path");
        Context context;
        const auto devices = serials(context);
        if (!requested_sensor.empty()) {
            const auto selected=std::find_if(devices.begin(),devices.end(),[&](const auto& serial) {
                return "libfreenect:"+serial==requested_sensor;
            });
            if(selected==devices.end()) throw std::runtime_error("Selected Kinect serial is no longer connected; rescan devices");
            index=static_cast<int>(selected-devices.begin());
        }
        if (index >= static_cast<int>(devices.size()))
            throw std::runtime_error("No Kinect at requested index; connect a powered Kinect v1 and run --list");
        if (devices[index].empty()) throw std::runtime_error("Sensor has no stable serial number");
        Device device; device.open(context, devices[index]);
        const auto& reg = device.registration;
        const auto& zero = reg.zero_plane_info;
        const double focal = zero.reference_distance / (2 * zero.reference_pixel_size);
        if (!std::isfinite(focal) || focal < 100 || focal > 2000)
            throw std::runtime_error("Invalid factory depth intrinsics");
        std::cout << "Warming up both streams for at least two seconds..." << std::endl;
        const auto warm_until = Steady::now() + std::chrono::seconds(2);
        do { device.next_pair(context); } while (Steady::now() < warm_until);
        // Discard queued warm-up frames; only fresh pairs enter the saved burst.
        device.colors.clear(); device.depths.clear();
        fs::create_directories(out.parent_path());
        if (!fs::create_directory(out)) throw std::runtime_error("Output directory already exists");
        std::vector<std::int32_t> registration_table(pixels * 2);
        std::memcpy(registration_table.data(), reg.registration_table, registration_table.size() * sizeof(std::int32_t));
        write_raw(out / "registration_table.raw", registration_table);
        write_raw(out / "depth_to_rgb_shift.raw", std::vector<std::int32_t>(
            reg.depth_to_rgb_shift, reg.depth_to_rgb_shift + FREENECT_DEPTH_MM_MAX_VALUE));
        std::ostringstream manifest;
        manifest.precision(17);
        manifest << "{\"schema_version\":3,\"backend\":\"libfreenect\",\"driver_version\":\"" << FREENECT_BUILD_VERSION
                 << "\",\"sensor_id\":" << json_string("libfreenect:" + devices[index]) << ",\"camera_serial\":" << json_string(devices[index])
                 << ",\"width\":640,\"height\":480,\"depth_mode\":\"default\",\"depth_format\":\"FREENECT_DEPTH_MM\",\"depth_units\":\"mm\","
                 << "\"camera_frame\":\"kinect_v1_freenect_depth\",\"mapping\":\"libfreenect_factory_per_frame_v1\","
                 << "\"axis_convention\":\"X right, Y up, Z forward\",\"depth_intrinsics\":{\"fx\":" << focal
                 << ",\"fy\":" << focal << ",\"cx\":320,\"cy\":240},\"registration_start_lines\":" << reg.reg_pad_info.start_lines
                 << ",\"device_timestamp_hz\":60000000,\"capture_mode\":\"" << (monitor ? "continuous_stability_monitor" : "burst")
                 << "\",\"nominal_interval_seconds\":" << (monitor ? interval : 0) << ",\"pairs\":[";
        const auto start = Steady::now();
        for (int i = 0; i < pairs; ++i) {
            auto pair = device.next_pair(context);
            const auto desired = start + std::chrono::duration<double>(i * interval);
            while (monitor && Steady::now() < desired) pair = device.next_pair(context);
            const auto& color = pair.first;
            const auto& depth = pair.second;
            const auto depth_time = depth.unwrapped_ticks;
            const auto delta = timestamp_difference(color.timestamp, depth.timestamp);
            std::vector<std::uint8_t> bgra(pixels * 4);
            std::vector<std::int32_t> uv(pixels * 2);
            std::vector<float> xyz(pixels * 3);
            for (int p = 0; p < pixels; ++p) {
                bgra[p*4] = color.values[p*3+2]; bgra[p*4+1] = color.values[p*3+1];
                bgra[p*4+2] = color.values[p*3]; bgra[p*4+3] = 255;
                const auto mm = depth.values[p];
                const auto mapped = color_pixel(mm, reg.registration_table[p][0], reg.registration_table[p][1],
                    mm > 0 && mm < FREENECT_DEPTH_MM_MAX_VALUE ? reg.depth_to_rgb_shift[mm] : 0, reg.reg_pad_info.start_lines);
                uv[p*2] = mapped[0]; uv[p*2+1] = mapped[1];
                const auto point = camera_point(p % width, p / width, mm, focal);
                std::copy(point.begin(), point.end(), xyz.begin() + p*3);
            }
            const auto name = "pair_" + std::to_string(i);
            const auto folder = out / name; fs::create_directory(folder);
            write_raw(folder / "color_bgra.raw", bgra); write_raw(folder / "depth_mm.raw", depth.values);
            write_raw(folder / "depth_to_color.raw", uv); write_raw(folder / "xyz_m.raw", xyz);
            if (i) manifest << ',';
            manifest << "{\"directory\":\"" << name << "\",\"color_timestamp_ms\":" << double(depth_time + delta) / device_ticks_per_ms
                     << ",\"depth_timestamp_ms\":" << double(depth_time) / device_ticks_per_ms
                     << ",\"depth_timestamp_ticks\":" << depth_time << ",\"color_frame_number\":" << color.sequence
                     << ",\"depth_frame_number\":" << depth.sequence << ",\"near_mode\":false}";
            std::cout << "Pair " << i << " delta=" << double(delta) / device_ticks_per_ms << " ms" << std::endl;
        }
        manifest << "]}";
        const auto temporary = out / "capture.json.tmp";
        std::ofstream stream(temporary); stream << manifest.str(); stream.close();
        if (!stream) throw std::runtime_error("Writing capture manifest failed");
        fs::rename(temporary, out / "capture.json");
        std::cout << "Capture complete: " << out << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return interrupted ? 130 : 1;
    }
}
