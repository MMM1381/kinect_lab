# Kinect calibration and point clouds

The local browser app captures Kinect v1 and v2 RGB-D frames, aligns up to four cameras in a shared frame, registers that frame to a robot, and exports raw, processed, or robot-frame point clouds. The HTTP API is available to other local applications. Linux is the platform used for the practical setup.

## Start on Linux

Run from the repository root in an initialized Conda shell.

```bash
conda create --name pointcloudgen --override-channels --channel conda-forge --file environment-linux.yml --format environment.yml
conda activate pointcloudgen
python scripts/build_linux.py
```

Add `--with-v2` to the build command for Kinect v2 or mixed v1/v2 setups. The builder installs the pinned capture driver sources in the active environment and writes the native executables to `modular_code/build/`. For a reproducible Linux x86-64 environment, use `environment-linux-64.lock.txt` with `conda create --name pointcloudgen --file environment-linux-64.lock.txt --format explicit`. The demo just needs the Python environment.

Install USB rules once as an administrator, then reconnect the powered cameras.

```bash
sudo install -m 644 scripts/51-kinect-pointcloudgen.rules /etc/udev/rules.d/51-kinect-pointcloudgen.rules
sudo udevadm control --reload-rules
python modular_code/run_web.py
```

Open `http://127.0.0.1:8765/`. Use `python modular_code/run_web.py --demo` for synthetic cameras or `--no-open` to launch without opening a browser. The Windows capture sources and build scripts are included. Windows capture still requires validation with the corresponding Microsoft SDK and hardware. [Mixed-sensor setup](docs/kinect-v2.md) · [Windows setup](docs/windows.md)

## Calibrate and capture

1. **Camera setup.** Create a workspace, assign the camera slots and sensor serials, then place the shared 3×3 grid where every camera can see it. Enter its measured center spacing. Keep the grid fixed while capturing each camera. Click corner **0** and the adjacent center **1** along physical +X, review the suggested centers, and save each camera's grid fit.
2. **Refine with tennis balls.** Treat the grid fit as the initial alignment. In **Refine camera calibration with tennis balls**, choose a fixed reference camera and collect at least two accepted rounds, preferably three. Use at least three equal-size balls in a broad triangle, enter the measured circumference, and keep the balls still during each round while capturing all views. Move the balls between rounds to sample different positions and heights. Review the boxes and fit diagnostics, then save the refinement. Use a separate arrangement to check alignment in the working volume. [Shared-frame calibration](docs/shared-frame.md)
3. **Robot frame.** Print the [circle target](modular_code/config/robot_target_95mm.pdf) at actual size, check its scale, and mount it in the gripper. Use the same fixed reference camera for the full registration. Enter the measured center spacing in centimeters (9.5 cm for the supplied target). Move the robot with its own controller to ten stationary poses spread across X, Y, and several heights. Enter the small-circle/tool XYZ readback in **centimeters** at each pose and box the large disk in the first image. Accept each measurement, fit and activate the transform, then check separate physical positions before using it. Kinect records the target while the operator controls the robot. Repeat registration after a robot restart or re-homing. [Robot-frame procedure and frame conventions](docs/robot-frame.md)
4. **Capture and export.** Capture each selected camera with the scene stationary, then save the raw scene. In **Processing**, inspect the alignment and filtering. In **Robot frame**, select the recorded transform and scene to inspect positions and export PLY, NPZ, or HTML. Use **Overlays** to save labelled views and object ID masks for the coordinator. [Browser workflow](docs/browser-workspace.md) · [Processing and optional model setup](docs/point-cloud-processing.md)

The workspace, calibration revisions, captures, and exports are generated under `modular_code/data/lab/` by default. Demo data uses `modular_code/data/lab-demo/`. Set `--data-root` to store them elsewhere. Keep a backup of the full workspace before moving it because some recorded manifests contain absolute paths.

See the [HTTP API and client examples](docs/api.md) or the [command-line pipeline](modular_code/README.md). Run `python -m unittest discover -s tests -v` from `modular_code/` for the Python suite. The native build also runs the synthetic capture tests.
