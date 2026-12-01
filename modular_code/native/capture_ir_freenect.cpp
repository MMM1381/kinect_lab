#include <libfreenect.h>
#include "capture_math.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <csignal>
#ifndef FREENECT_BUILD_VERSION
#define FREENECT_BUILD_VERSION "unknown"
#endif
volatile std::sig_atomic_t interrupted = 0;
void on_interrupt(int) { interrupted = 1; }

namespace fs=std::filesystem;
struct State {
    std::vector<uint16_t> ir,depth;
    uint32_t ir_time=0,depth_time=0;
    int ir_count=0,depth_count=0;
};
void ir_callback(freenect_device* dev,void* data,uint32_t time) {
    auto& s=*static_cast<State*>(freenect_get_user(dev));
    auto p=static_cast<uint16_t*>(data);s.ir.assign(p,p+640*488);s.ir_time=time;++s.ir_count;
}
void depth_callback(freenect_device* dev,void* data,uint32_t time) {
    auto& s=*static_cast<State*>(freenect_get_user(dev));
    auto p=static_cast<uint16_t*>(data);s.depth.assign(p,p+640*480);s.depth_time=time;++s.depth_count;
}
void check(int value,const char* name) {if(value<0)throw std::runtime_error(name);}
void save(const fs::path& path,const std::vector<uint16_t>& values) {
    std::ofstream out(path,std::ios::binary);out.write(reinterpret_cast<const char*>(values.data()),values.size()*2);
    if(!out)throw std::runtime_error("IR diagnostic write failed");
}
struct Device {
    freenect_context* context=nullptr;freenect_device* device=nullptr;
    bool ir_started=false,depth_started=false;
    ~Device(){if(ir_started)freenect_stop_video(device);if(depth_started)freenect_stop_depth(device);
              if(device) freenect_close_device(device);
              if(context) freenect_shutdown(context);}
};
int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--version") { std::cout<<"libfreenect "<<FREENECT_BUILD_VERSION<<"; native IR/depth schema 1\n";return 0; }
        if(argc!=3 && argc!=4)throw std::runtime_error("Use NEW_DIRECTORY SERIAL [pairs=12]");
        int requested=12;
        if(argc==4) { size_t end=0;requested=std::stoi(argv[3],&end);if(end!=std::string(argv[3]).size())throw std::runtime_error("Invalid pair count"); }
        if(requested<3||requested>120)throw std::runtime_error("Capture 3..120 IR/depth pairs");
        std::signal(SIGINT,on_interrupt);std::signal(SIGTERM,on_interrupt);
        fs::path root=fs::absolute(argv[1]);if(fs::exists(root))throw std::runtime_error("Output already exists");
        Device dev;check(freenect_init(&dev.context,nullptr),"Context failed");
        freenect_set_log_level(dev.context,FREENECT_LOG_WARNING);
        freenect_select_subdevices(dev.context,FREENECT_DEVICE_CAMERA);
        check(freenect_open_device_by_camera_serial(dev.context,&dev.device,argv[2]),"Open failed");
        auto ir=freenect_find_video_mode(FREENECT_RESOLUTION_MEDIUM,FREENECT_VIDEO_IR_10BIT);
        auto depth=freenect_find_depth_mode(FREENECT_RESOLUTION_MEDIUM,FREENECT_DEPTH_MM);
        if(!ir.is_valid||ir.width!=640||ir.height!=488||ir.bytes!=640*488*2||depth.width!=640||depth.height!=480)
            throw std::runtime_error("Unexpected IR/depth raster");
        check(freenect_set_video_mode(dev.device,ir),"IR mode failed");
        check(freenect_set_depth_mode(dev.device,depth),"Depth mode failed");
        check(freenect_set_flag(dev.device,FREENECT_MIRROR_VIDEO,FREENECT_OFF),"IR mirror failed");
        check(freenect_set_flag(dev.device,FREENECT_MIRROR_DEPTH,FREENECT_OFF),"Depth mirror failed");
        State state;freenect_set_user(dev.device,&state);freenect_set_video_callback(dev.device,ir_callback);
        freenect_set_depth_callback(dev.device,depth_callback);
        check(freenect_start_video(dev.device),"Start IR failed");dev.ir_started=true;
        check(freenect_start_depth(dev.device),"Start depth failed");dev.depth_started=true;
        fs::create_directories(root.parent_path());
        if(!fs::create_directory(root))throw std::runtime_error("Output already exists");
        std::ofstream manifest(root/"capture.json.tmp");
        manifest<<"{\"schema_version\":1,\"backend\":\"libfreenect\",\"purpose\":\"IR_depth_calibration\",\"sensor_id\":\"libfreenect:"<<argv[2]
                <<"\",\"ir_size\":[640,488],\"depth_size\":[640,480],\"ir_format\":\"uint16_10bit\","
                  "\"depth_format\":\"FREENECT_DEPTH_MM\",\"timestamp_hz\":60000000,\"pairs\":[";
        auto start=std::chrono::steady_clock::now();int saved=0,last_ir=0,last_depth=0;
        while(saved<requested) {
            if(interrupted)throw std::runtime_error("Capture interrupted; partial data preserved");
            timeval timeout{0,50000};check(freenect_process_events_timeout(dev.context,&timeout),"Events failed");
            double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if(seconds>15)throw std::runtime_error("IR pairing timed out");
            if(seconds<2||state.ir_count==last_ir||state.depth_count==last_depth)continue;
            auto delta=kinect::timestamp_difference(state.ir_time,state.depth_time);
            if(std::abs(delta)>20*60000)continue;
            fs::path target=root/("pair_"+std::to_string(saved));fs::create_directory(target);
            save(target/"ir_10bit.raw",state.ir);save(target/"depth_mm.raw",state.depth);
            if(saved)manifest<<',';
            manifest<<"{\"directory\":\"pair_"<<saved<<"\",\"ir_timestamp_ticks\":"<<state.ir_time
                    <<",\"depth_timestamp_ticks\":"<<state.depth_time<<"}";
            last_ir=state.ir_count;last_depth=state.depth_count;++saved;
        }
        manifest<<"]}";manifest.close();if(!manifest)throw std::runtime_error("Manifest failed");
        fs::rename(root/"capture.json.tmp",root/"capture.json");
        std::cout<<"Saved "<<requested<<" unresampled IR/depth pairs: "<<root<<'\n';
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
