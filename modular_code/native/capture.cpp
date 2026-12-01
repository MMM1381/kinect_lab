// Kinect SDK 1.8, Windows x64. Native grids are never resized or registered in place.
#include <Windows.h>
#include <NuiApi.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <sstream>
#include <cstring>
#include <cmath>

namespace fs = std::filesystem;
constexpr int W=640, H=480, N=W*H;
void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) { std::ostringstream s; s << what << " HRESULT=0x" << std::hex << hr; throw std::runtime_error(s.str()); }
}
struct Sensor {
    INuiSensor* p=nullptr;
    INuiCoordinateMapper* mapper=nullptr;
    ~Sensor() { if(mapper) mapper->Release(); if(p) {p->NuiShutdown();p->Release();} }
};
struct Frame {
    INuiSensor* sensor; HANDLE stream; NUI_IMAGE_FRAME f{}; bool held=false;
    Frame(INuiSensor* s,HANDLE h):sensor(s),stream(h) {}
    void next() {
        if(held) { check(sensor->NuiImageStreamReleaseFrame(stream,&f),"release frame"); held=false; }
        check(sensor->NuiImageStreamGetNextFrame(stream,2000,&f),"get frame"); held=true;
    }
    ~Frame() {if(held) sensor->NuiImageStreamReleaseFrame(stream,&f);}
};
std::vector<BYTE> copyTexture(INuiFrameTexture* t,int rowBytes) {
    NUI_LOCKED_RECT r{};check(t->LockRect(0,&r,nullptr,0),"lock texture");
    if(!r.pBits || r.Pitch<rowBytes) {t->UnlockRect(0);throw std::runtime_error("Invalid texture pitch");}
    std::vector<BYTE> out(size_t(rowBytes)*H);
    for(int y=0;y<H;++y) std::memcpy(out.data()+size_t(y)*rowBytes,r.pBits+size_t(y)*r.Pitch,rowBytes);
    check(t->UnlockRect(0),"unlock texture");return out;
}
template<class T> void write(const fs::path& p,const std::vector<T>& v) {
    std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    if(!f) throw std::runtime_error("Failed writing "+p.string());
}
std::string utf8String(const wchar_t* w) {
    if(!w) return "";
    int len=WideCharToMultiByte(CP_UTF8,0,w,-1,nullptr,0,nullptr,nullptr);
    std::string s(len,'\0');WideCharToMultiByte(CP_UTF8,0,w,-1,s.data(),len,nullptr,nullptr);s.pop_back();
    return s;
}
std::string jsonString(const wchar_t* w) {
    const auto s=utf8String(w);
    std::string out="\"";for(unsigned char c:s) {if(c=='"'||c=='\\') out+='\\';if(c<32) out+=' ';else out+=c;}return out+'"';
}
int main(int argc,char** argv) {
    try {
        Sensor s;int count=0;check(NuiGetSensorCount(&count),"enumerate sensors");
        if(argc==2 && std::string(argv[1])=="--list") {
            std::cout<<"Available sensors: "<<count<<"\n";
            for(int i=0;i<count;++i) {INuiSensor* p=nullptr;check(NuiCreateSensorByIndex(i,&p),"create sensor");
                std::cout<<i<<" "<<jsonString(p->NuiUniqueId())<<" status=0x"<<std::hex<<p->NuiStatus()<<std::dec<<"\n";p->Release();}return 0;
        }
        std::string requested_sensor;
        if(argc>=3 && std::string(argv[argc-2])=="--sensor-id") {requested_sensor=argv[argc-1];argc-=2;}
        bool monitor=argc>=2 && std::string(argv[1])=="--monitor";
        double minutes=60.0,intervalSeconds=60.0;
        int pairs=12,index=0;fs::path destination;
        if(monitor) {
            if(argc<3 || argc>6) throw std::runtime_error("Usage: capture.exe --monitor NEW_DIRECTORY [minutes=60] [sensor_index=0] [interval_seconds=60]");
            destination=argv[2];minutes=argc>3?std::stod(argv[3]):60.0;
            index=argc>4?std::stoi(argv[4]):0;intervalSeconds=argc>5?std::stod(argv[5]):60.0;
            if(!std::isfinite(minutes) || !std::isfinite(intervalSeconds) || minutes<0.1 || minutes>120 || intervalSeconds<1 || intervalSeconds>600)
                throw std::runtime_error("Invalid monitor duration/interval");
            pairs=int(minutes*60.0/intervalSeconds)+1;
            if(pairs<3 || pairs>1000) throw std::runtime_error("Monitor requires 3..1000 samples");
        } else {
            if(argc<2 || argc>4) throw std::runtime_error("Usage: capture.exe NEW_DIRECTORY [pairs=12] [sensor_index=0], or --list, or --monitor");
            destination=argv[1];pairs=argc>2?std::stoi(argv[2]):12;index=argc>3?std::stoi(argv[3]):0;
            if(pairs<3 || pairs>120) throw std::runtime_error("Need 3..120 capture pairs");
        }
        if(!requested_sensor.empty()) {
            index=-1;
            for(int i=0;i<count;++i) {
                INuiSensor* candidate=nullptr;check(NuiCreateSensorByIndex(i,&candidate),"create sensor");
                const bool matches=utf8String(candidate->NuiUniqueId())==requested_sensor;candidate->Release();
                if(matches) {index=i;break;}
            }
            if(index<0) throw std::runtime_error("Selected Kinect serial is no longer connected; rescan devices");
        }
        if(index<0 || index>=count) throw std::runtime_error("Need a connected sensor index");
        fs::path out=fs::absolute(destination);if(fs::exists(out)) throw std::runtime_error("Output directory already exists");
        check(NuiCreateSensorByIndex(index,&s.p),"create sensor");check(s.p->NuiStatus(),"sensor status");
        if(!requested_sensor.empty() && utf8String(s.p->NuiUniqueId())!=requested_sensor) throw std::runtime_error("Kinect identity changed before opening streams; rescan devices");
        check(s.p->NuiInitialize(NUI_INITIALIZE_FLAG_USES_COLOR|NUI_INITIALIZE_FLAG_USES_DEPTH),"initialize");
        HANDLE color=nullptr,depth=nullptr;
        check(s.p->NuiImageStreamOpen(NUI_IMAGE_TYPE_COLOR,NUI_IMAGE_RESOLUTION_640x480,0,2,nullptr,&color),"open color");
        check(s.p->NuiImageStreamOpen(NUI_IMAGE_TYPE_DEPTH,NUI_IMAGE_RESOLUTION_640x480,0,2,nullptr,&depth),"open depth");
        check(s.p->NuiGetCoordinateMapper(&s.mapper),"get coordinate mapper");
        Frame c(s.p,color),d(s.p,depth);
        // Drain both streams for two seconds; match SDK timestamps, never wall time.
        for(int i=0;i<60;++i) {c.next();d.next();}
        fs::create_directories(out);
        std::ofstream meta(out/"capture.json");
        meta<<"{\"schema_version\":2,\"sensor_id\":"<<jsonString(s.p->NuiUniqueId())
            <<",\"width\":640,\"height\":480,\"depth_mode\":\"default\",\"depth_units\":\"mm\","
            <<"\"camera_frame\":\"kinect_v1_sdk_skeleton\",\"mapping\":\"SDK_1.8_per_frame\","
            <<"\"capture_mode\":\""<<(monitor?"continuous_stability_monitor":"burst")<<"\",\"nominal_interval_seconds\":"<<(monitor?intervalSeconds:0)<<",\"initial_discard_frames\":60,\"pairs\":[";
        const LONGLONG monitorStart=d.f.liTimeStamp.QuadPart;
        for(int i=0;i<pairs;++i) {
            // Drain continuously: unlike repeated capture processes, this keeps
            // the same sensor initialized and its streams active throughout.
            const LONGLONG desired=monitorStart+static_cast<LONGLONG>(i*intervalSeconds*1000.0);
            do {c.next();d.next();} while(monitor && d.f.liTimeStamp.QuadPart<desired);
            int retries=0;
            while(std::llabs(c.f.liTimeStamp.QuadPart-d.f.liTimeStamp.QuadPart)>20) {
                if(++retries>120) throw std::runtime_error("Cannot pair RGB/depth within 20 ms");
                if(c.f.liTimeStamp.QuadPart<d.f.liTimeStamp.QuadPart) c.next();else d.next();
            }
            auto bgra=copyTexture(c.f.pFrameTexture,W*4);
            // Ask SDK explicitly for unpacked NUI_DEPTH_IMAGE_PIXEL texture.
            BOOL nearMode=FALSE;INuiFrameTexture* dt=nullptr;
            check(s.p->NuiImageFrameGetDepthImagePixelFrameTexture(depth,&d.f,&nearMode,&dt),"unpacked depth texture");
            std::vector<BYTE> bytes;
            try {bytes=copyTexture(dt,W*sizeof(NUI_DEPTH_IMAGE_PIXEL));} catch(...) {dt->Release();throw;}
            dt->Release();
            std::vector<NUI_DEPTH_IMAGE_PIXEL> pixels(N);std::memcpy(pixels.data(),bytes.data(),bytes.size());
            std::vector<USHORT> mm(N);for(int j=0;j<N;++j) mm[j]=pixels[j].depth;
            std::vector<NUI_COLOR_IMAGE_POINT> uv(N);std::vector<Vector4> xyz(N);
            check(s.mapper->MapDepthFrameToColorFrame(NUI_IMAGE_RESOLUTION_640x480,N,pixels.data(),NUI_IMAGE_TYPE_COLOR,NUI_IMAGE_RESOLUTION_640x480,N,uv.data()),"depth to color");
            check(s.mapper->MapDepthFrameToSkeletonFrame(NUI_IMAGE_RESOLUTION_640x480,N,pixels.data(),N,xyz.data()),"depth to XYZ");
            std::vector<LONG> coords(N*2);std::vector<float> positions(N*3);
            for(int j=0;j<N;++j) {coords[2*j]=uv[j].x;coords[2*j+1]=uv[j].y;
                positions[3*j]=xyz[j].x;positions[3*j+1]=xyz[j].y;positions[3*j+2]=xyz[j].z;}
            std::ostringstream name;name<<"pair_"<<i;auto folder=out/name.str();fs::create_directory(folder);
            write(folder/"color_bgra.raw",bgra);write(folder/"depth_mm.raw",mm);
            write(folder/"depth_to_color.raw",coords);write(folder/"xyz_m.raw",positions);
            if(i) meta<<",";
            meta<<"{\"directory\":\""<<name.str()<<"\",\"color_timestamp_ms\":"<<c.f.liTimeStamp.QuadPart
                <<",\"depth_timestamp_ms\":"<<d.f.liTimeStamp.QuadPart<<",\"color_frame_number\":"<<c.f.dwFrameNumber
                <<",\"depth_frame_number\":"<<d.f.dwFrameNumber<<",\"near_mode\":"<<(nearMode?"true":"false")<<"}";
            std::cout<<"Pair "<<i<<" delta="<<std::llabs(c.f.liTimeStamp.QuadPart-d.f.liTimeStamp.QuadPart)<<" ms"<<(monitor?" (continuous monitor)":"")<<std::endl;
        }
        meta<<"]}";meta.close();if(!meta) throw std::runtime_error("Writing manifest failed");
        std::cout<<"Capture complete: "<<out<<"\n";return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
