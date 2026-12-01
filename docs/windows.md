# Windows setup (draft)

The Windows backend retains the Microsoft Kinect SDK 1.8 capture implementation.
These instructions describe its required setup; the Linux migration was tested
on Ubuntu, so verify the native build and camera operation on the lab's Windows
machine before relying on it. Each Windows setup creates its own calibrations.

## 1. Install the prerequisites

- A 64-bit Windows machine, Kinect v1, and its powered USB adapter.
- Microsoft **Kinect for Windows SDK 1.8**, including its device drivers.
  The [Microsoft SDK download](https://www.microsoft.com/en-us/download/details.aspx?id=40278)
  documents supported systems. Kinect Studio/Developer Toolkit utilities can help
  inspect the sensor; they do not replace the SDK or C++ compiler.
- Visual Studio or Visual Studio Build Tools with **Desktop development with C++**,
  an MSVC x64 toolset, and a Windows SDK. The existing script finds the installation
  through `vswhere.exe`, initializes its developer tools, and compiles using `cl.exe`.
- A recent Miniconda with `conda create --file ... --format environment.yml` support.

Keep the Microsoft SDK's USB drivers for this backend. Linux libfreenect setup
and its USB permissions do not apply to this Windows installation.

## 2. Create the Python environment

Open a Miniconda PowerShell prompt and enter the repository root:

```powershell
conda create --name pointcloudgen --override-channels --channel conda-forge --file environment.yml --format environment.yml
conda activate pointcloudgen
```

If PowerShell execution policy blocks the build script, follow your lab's local
script-execution policy. A Miniconda-enabled terminal must resolve `python` to
this environment.

## 3. Compile and verify

From the repository root:

```powershell
./modular_code/build.ps1
cd modular_code
python -m unittest discover -s tests -v
python -m kinect_pipeline sensors
```

The compiler writes `modular_code/build/capture.exe`. If the SDK is installed
outside its default location, set its directory before building:

```powershell
$env:KINECTSDK10_DIR = 'D:\Microsoft SDKs\Kinect\v1.8'
```

Connect one Kinect first and verify its sensor index. Close Kinect Studio and
other applications that may hold the camera before starting this pipeline.

## 4. Open the browser workspace

From the repository root:

```powershell
python modular_code/run_web.py
```

Flask and Waitress are included in `environment.yml`. The default browser opens
`http://127.0.0.1:8765`; the terminal hosts the local server until Ctrl+C. Use the
same [browser workflow](browser-workspace.md) as Linux: calibrate cameras in a
shared frame, capture each view in turn (multiple USB sensors may remain connected), and register
the robot frame using the ten-position gripper-target workflow. Windows automatically uses the SDK executable.

For an earlier `pointcloudgen` installation, add the new dependencies:

```powershell
conda install --name pointcloudgen --override-channels --channel conda-forge "flask>=3.1,<4" "waitress>=3,<4"
```

Without a Kinect, `python modular_code/run_web.py --demo` exercises the interface
using isolated synthetic data. Saved SDK depth is already unpacked millimeters
and needs no extra three-bit shift. Captures, profiles, and generated outputs stay
local and are ignored by Git. This Windows setup remains a draft until its native
build and hardware acquisition are validated on Windows.

## Kinect v2 / Xbox One (draft)

Install Microsoft **Kinect for Windows SDK 2.0** and its runtime/USB drivers,
Visual Studio C++ x64 tools, and use the v2 power adapter with a USB 3.0 port.
Keep the SDK 1.8 installation as well for v1 cameras. This backend uses Microsoft
drivers; replacing them with libusb drivers is unnecessary.

From the repository root in a Miniconda PowerShell prompt:

```powershell
conda activate pointcloudgen
./modular_code/build.ps1 -Sensor both
./modular_code/build/capture.exe --list
./modular_code/build/capture_v2.exe --list
python modular_code/run_web.py
```

Use `-Sensor v2` to build only the SDK 2 adapter. Set `KINECTSDK20_DIR` if the
SDK is outside `C:\Program Files\Microsoft SDKs\Kinect\v2.0_1409`. Choose
**Kinect v2 · Xbox One** in the slot's **··· → Sensor type** menu. Capture and
calibration then follow the same browser workflow as v1. New hardware requires
new calibration; saved scenes remain available. See the [mixed sensor guide](kinect-v2.md).

The SDK 2 source uses synchronized RGB/depth frames and per-frame coordinate
mapping. It preserves 1920×1080 RGB and 512×424 millimeter depth. This Windows
backend has not yet been built or hardware-tested on a Windows machine.

The current SDK 2 adapter exposes the default v2 sensor. For several v2 sensors
on Windows, keep using USB switching; the Linux libfreenect2 adapter enumerates
and selects multiple attached v2 sensors by serial. Multiple v1 sensors and a
mixed v1/v2 pair can stay connected through their respective adapters.
