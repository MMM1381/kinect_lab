# Mixed Kinect v1 and Kinect v2 setups

A workspace supports one to four slots in any mixture of **Kinect v1 (Xbox 360)**
and **Kinect v2 (Xbox One)**. There is no separate “Kinect 1S” sensor generation;
choose **Kinect v2 · Xbox One** for the Xbox One sensor. Multiple sensors can stay connected. Assign each to a camera slot by serial number
and capture them sequentially, keeping the cameras and scene physically stationary.

| Sensor | RGB retained | Depth retained | Linux | Windows |
| --- | --- | --- | --- | --- |
| Kinect v1 / Xbox 360 | 640×480 RGB | 640×480 uint16 mm | libfreenect 0.6.4 | Kinect SDK 1.8 |
| Kinect v2 / Xbox One | 1920×1080 RGB | 512×424 | libfreenect2 0.2.1, float32 mm | Kinect SDK 2.0, uint16 mm |

V2 offers higher RGB resolution and a different depth technology and field of
view; it does **not** have more depth pixels than this pipeline's v1 mode. Sensor
generation alone does not establish better metric accuracy in a particular setup.
Keep the existing calibration and independent robot-point validation checks.

## Linux installation

Use the existing `pointcloudgen` environment, from the repository root:

```bash
conda activate pointcloudgen
conda install --name pointcloudgen --override-channels --channel conda-forge 'libjpeg-turbo>=2,<4'
python scripts/build_linux.py --with-v2
```

This checksum-verifies and builds both OpenKinect drivers inside Conda, builds
`modular_code/build/capture` and `capture_v2`, and runs native integration tests.
V2 uses CPU depth decoding and TurboJPEG; GPU drivers, CUDA, ROS and Python Kinect
wrappers are unnecessary. The source archives and build outputs remain ignored.
The original build command remains sufficient for an exclusively v1 setup.

Reinstall this repository's updated USB rule file once (administrator access):

```bash
sudo install -m 644 scripts/51-kinect-pointcloudgen.rules /etc/udev/rules.d/51-kinect-pointcloudgen.rules
sudo udevadm control --reload-rules
```

Unplug and reconnect the powered sensor after loading rules. A v2 sensor needs a
**Kinect v2 PC power/USB adapter and a USB 3.0 port/controller**. USB 2.0 does not
work. An Xbox One S console or ordinary USB cable does not replace that adapter.
Use a direct USB connection when diagnosing bandwidth problems.

```bash
modular_code/build/capture --list
modular_code/build/capture_v2 --list
cd modular_code
python -m kinect_pipeline sensors
```

The browser automatically discovers both installed drivers. Unbuilt v2 support
does not prevent v1 acquisition. An installed but failing driver reports its
error. When multiple matching sensors are unassigned, choose the intended serial
number in the camera card or calibration page before capturing. Bound slots
automatically use their saved sensor, regardless of USB enumeration order.
For low-level v2 capture, explicitly select `--backend libfreenect2` (Linux) or
`--backend windows-sdk2` (Windows). The workspace interface dispatches automatically.

## Choose each slot's sensor

1. Restart `python modular_code/run_web.py` after upgrading and refresh the tab.
2. Open the workspace overview. Click **···** on the relevant camera card.
3. Set **Sensor type** to **Kinect v2 · Xbox One**, then **Save camera**.
4. Connect that sensor and take a preview. The slot binds to its stable identity.
5. Calibrate it with the usual physical grid. Other slots can remain Kinect v1.

Existing workspaces default to Kinect v1, retaining their identities and
calibrations. Changing a slot's generation resets that slot's sensor binding and
mounting, closes open grid rounds involving it, and invalidates robot registration.
It preserves other camera profiles and all saved scene/calibration history. If the
last calibrated slot is replaced, a new shared-frame ID is created because no
reference remains to recover the old frame. Use a
stationary reference camera to place a replacement in an existing shared frame.
For an entirely new setup, start a new shared frame as usual.

Selections, object masks, pixel lookup, filtering, polygon cropping, upsampling
and scene export use each frame's actual native RGB/depth dimensions. No RGB or
depth resize is used to make the sensors match. Each view is transformed through
its own calibrated pose before concatenation into the shared point cloud.

## Robot registration preference

The Robot frame page initially selects the highest-priority **usable** camera:
Kinect v2 first, then Kinect v1. A usable profile is stationary, confirmed for the
current visit, in the current shared frame, and passes numerical calibration
checks. A moved or unconfirmed v2 is excluded. The menu remains manually selectable;
a disconnected preferred camera prompts you to connect it, rather than silently
choosing another camera. Every original all-v1 setup continues to work.

The selected camera is used for all ten gripper-target poses and remains the
reference for later ball alignment. Enter tool XYZ in centimeters and review the
median-scale, rotation, and translation fit. Repeat the ten-point workflow after
a robot restart or re-homing; see the [robot-frame guide](robot-frame.md).

## Stored data and acquisition interface

`NativeAcquisition` discovers devices with a sensor type and backend, holds the
same interprocess USB lock for both generations, verifies slot type and identity,
and imports a common `Frame` contract: native RGB, depth in millimeters, XYZ in
meters, depth-to-RGB integer pixel mappings, timestamps and provenance. Calibration
and processing consume these arrays rather than opening drivers themselves.

V2 uses capture schema 4; existing v1 schemas 2/3 are unchanged. On Linux, libfreenect2
rectifies the depth grid for XYZ and factory RGB registration. The original distorted
float depth is retained separately as `native_depth_mm.raw` and inside `frame.npz`,
including missing values. The rectified processing depth remains float32 millimeters,
without integer rounding or a three-bit shift. Only the convenience depth PNG is
rounded; NPZ/raw are canonical. Decoder bilateral/edge filters and registration
occlusion filtering are disabled; optional quality filters run in Processing.

The manifest records factory calibration parameters, driver/firmware information,
decoder settings, sensor identity and per-frame timing. XYZ axes are normalized to
X right, Y up, Z forward. Linux's downward Y is flipped; Windows SDK raster signs
are determined from its factory ray table and recorded. Calibrate each physical
setup on its chosen OS; transferring calibrations between OS backends is unnecessary.

To add a future sensor, supply an acquisition adapter and strict frame/provenance
validation, declare capabilities in `sensors.py`, and test unequal image grids.
The processing stages should continue using array shapes and native correspondences.

## Validation

```bash
cd modular_code
python -m unittest discover -s tests -v
ctest --test-dir build --output-on-failure
python tests/check_lab_browser.py --mixed --browser /snap/bin/chromium
```

Automated tests cover native bundle writing/import, native float depth integrity,
mixed-resolution calibration, raw archive and processing provenance, RGB selection,
presets/session loading, sensor replacement, and robot-camera preference/fallback.
Fixtures and demo data do not validate physical v2 acquisition or absolute robot
accuracy. Linux builds are tested here; the Windows SDK 2 backend still needs its
first build and hardware validation on a Windows machine.

References: [OpenKinect v2 driver and USB requirements](https://github.com/OpenKinect/libfreenect2),
[libfreenect2 frame units and dimensions](https://openkinect.github.io/libfreenect2/classlibfreenect2_1_1Frame.html),
[Microsoft Kinect coordinate mapping](https://github.com/Kinect/Docs/blob/master/Kinect4Windows2.0/k4w2/Programming_Guide/Coordinate_mapping.md).
