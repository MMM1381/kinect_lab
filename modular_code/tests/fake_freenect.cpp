// Test-only implementation of libfreenect's public C API. No USB devices used.
#include <libfreenect.h>
#include <libfreenect_registration.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

struct _freenect_device {
    void* user = nullptr;
    freenect_video_cb video = nullptr;
    freenect_depth_cb depth = nullptr;
    std::uint32_t timestamp = 0xffff0000u;
};
struct _freenect_context { freenect_device* device = nullptr; };

extern "C" {
int freenect_init(freenect_context** context, freenect_usb_context*) {
    *context = new freenect_context; return 0;
}
int freenect_shutdown(freenect_context* context) { delete context; return 0; }
void freenect_set_log_level(freenect_context*, freenect_loglevel) {}
void freenect_select_subdevices(freenect_context*, freenect_device_flags) {}
int freenect_list_device_attributes(freenect_context*, freenect_device_attributes** attributes) {
    *attributes = new freenect_device_attributes{nullptr,"synthetic-fixture"}; return 1;
}
void freenect_free_device_attributes(freenect_device_attributes* attributes) { delete attributes; }
int freenect_open_device_by_camera_serial(freenect_context* context, freenect_device** device, const char*) {
    *device = new freenect_device; context->device = *device; return 0;
}
int freenect_close_device(freenect_device* device) { delete device; return 0; }
void freenect_set_user(freenect_device* device, void* user) { device->user = user; }
void* freenect_get_user(freenect_device* device) { return device->user; }
void freenect_set_video_callback(freenect_device* device, freenect_video_cb cb) { device->video = cb; }
void freenect_set_depth_callback(freenect_device* device, freenect_depth_cb cb) { device->depth = cb; }
freenect_frame_mode freenect_find_video_mode(freenect_resolution resolution, freenect_video_format format) {
    freenect_frame_mode mode{};
    mode.resolution=resolution; mode.video_format=format; mode.width=640; mode.height=480;
    mode.bytes=640*480*3; mode.framerate=30; mode.is_valid=1; return mode;
}
freenect_frame_mode freenect_find_depth_mode(freenect_resolution resolution, freenect_depth_format format) {
    freenect_frame_mode mode{};
    mode.resolution=resolution; mode.depth_format=format; mode.width=640; mode.height=480;
    mode.bytes=640*480*2; mode.framerate=30; mode.is_valid=1; return mode;
}
int freenect_set_video_mode(freenect_device*, freenect_frame_mode mode) { return mode.video_format==FREENECT_VIDEO_RGB ? 0 : -1; }
int freenect_set_depth_mode(freenect_device*, freenect_frame_mode mode) { return mode.depth_format==FREENECT_DEPTH_MM ? 0 : -1; }
int freenect_set_flag(freenect_device*, freenect_flag, freenect_flag_value value) { return value==FREENECT_OFF ? 0 : -1; }
int freenect_start_video(freenect_device*) { return 0; }
int freenect_start_depth(freenect_device*) { return 0; }
int freenect_stop_video(freenect_device*) { return 0; }
int freenect_stop_depth(freenect_device*) { return 0; }
freenect_registration freenect_copy_registration(freenect_device*) {
    freenect_registration reg{};
    reg.zero_plane_info.reference_distance=120;
    reg.zero_plane_info.reference_pixel_size=.096f;
    reg.reg_pad_info.start_lines=4;
    reg.registration_table=static_cast<int32_t (*)[2]>(std::calloc(640*480,sizeof(int32_t[2])));
    reg.depth_to_rgb_shift=static_cast<int32_t*>(std::calloc(10000,sizeof(int32_t)));
    reg.raw_to_mm_shift=static_cast<uint16_t*>(std::calloc(2048,sizeof(uint16_t)));
    for (int i=0;i<640*480;++i) {
        reg.registration_table[i][0]=(i%640)*256;
        reg.registration_table[i][1]=i/640+3;
    }
    reg.depth_to_rgb_shift[1000]=5*256;
    return reg;
}
int freenect_destroy_registration(freenect_registration* reg) {
    std::free(reg->registration_table); std::free(reg->depth_to_rgb_shift); std::free(reg->raw_to_mm_shift);
    return 0;
}
int freenect_process_events_timeout(freenect_context* context, timeval*) {
    std::this_thread::sleep_for(std::chrono::milliseconds(33));
    auto* device=context->device;
    device->timestamp+=2000000; // 30 Hz at the Kinect's 60 MHz device clock.
    std::vector<std::uint8_t> rgb(640*480*3);
    std::vector<std::uint16_t> depth(640*480,1000);
    depth[0]=0; depth[1]=10000;
    for (int p=0;p<640*480;++p) {
        rgb[p*3]=p%640%256; rgb[p*3+1]=p/640%256; rgb[p*3+2]=17;
    }
    device->video(device,rgb.data(),device->timestamp+600000); // +10 ms.
    device->depth(device,depth.data(),device->timestamp);
    return 0;
}
}
