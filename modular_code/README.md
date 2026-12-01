# Pipeline command reference

Start with the [repository README](../README.md) for Linux installation and the
browser workspace, or [Windows setup](../docs/windows.md) for SDK capture.
For mixed Xbox 360 / Xbox One sensors, see [Kinect v2 setup](../docs/kinect-v2.md).
Run the commands below from `modular_code/` with `pointcloudgen` activated.

## Persistent camera workspace

```bash
python run_web.py             # Local browser UI, Flask + Waitress
python run_web.py --demo      # Isolated synthetic cameras without hardware
python run_lab.py --help      # Same workspace services through individual CLI commands
```

Use the [browser guide](../docs/browser-workspace.md) for camera calibration,
sequential USB switching, layout checking, reference-camera recalibration, scene
fusion, and independent robot-origin registration. Workspace files live in
`data/lab/`; a robot restart does not invalidate these camera profiles.

New scenes save unvoxelized raw measurements and full bursts. Use **Processing**
for live filter toggles, color/XYZ/polygon selection, outlier/plane removal,
optional upsampling, and editable presets. See the
[processing guide](../docs/point-cloud-processing.md). Earlier sessions retain
their existing workflow.

## Legacy direct-to-robot workflow

The following workflow preserves the original combined calibration procedure.
Its profiles are distinct from the persistent shared-frame workspace above.

```bash
python run_workflow.py
python run_workflow.py --strict --no-open
python run_workflow.py --help
```

The operating system chooses `libfreenect` on Linux and `windows-sdk` on Windows.
Use `--backend libfreenect` or `--backend windows-sdk` to make the choice explicit.
Manual physical grid numbering is the default. `--selection auto` is an opt-in
for two-sheet detection; single-grid orientation still requires manual selection.

`config/target.json` contains default spacing and the robot frame name only.
Setup prompts for current physical measurements and saves the measured target
under `data/sessions/<session>/placements/<id>/target.json`. Profiles are stored
in `config/camera_profiles.json`; both profiles and session outputs are local.

The robot convention is left-handed. Grid columns follow robot +X and rows
follow +Y. For two sheets, select the lower sheet before the elevated sheet.
The sheet-offset convention is `sheet2 - sheet1`, with negative offset Z meaning
positive elevation in robot Z. With elevated origin U and offset (dx,dy,dz), the
lower origin is `U - (dx,dy,-dz)`. Keep sheets rigid and parallel.

The workflow records robot-origin, placement, sensor, and camera-pose identity.
Moving a camera requires a new pose/calibration. A robot-origin change invalidates
profiles for the new origin. Setup captures are separate from final scene captures.
Use `q` or Ctrl+C to stop; completed attempts and saved profiles are retained.

## Capture and camera-frame point clouds

```bash
python -m kinect_pipeline sensors
python -m kinect_pipeline capture --out data/calibration_a --pose-id fixed_mount_a
python -m kinect_pipeline cloud --frame data/calibration_a/pair_6/frame.npz --out data/camera_a --scene-id stationary_scene
python -m kinect_pipeline view data/camera_a/cloud.npz --no-open
```

Capture uses 12 pairs by default; `--sensor 0` selects the first camera.
Keep the camera and scene stationary during a burst. Every capture/output path
must be new. `frame.npz` retains native data, mapping, timestamps, and hashes.
The saved `depth_mm.png` is native depth, not RGB-registered depth; a standalone
PNG pair lacks the provenance required for calibration.

Without `--calibration`, `cloud` exports camera-frame points. Robot calibration
is required before merging different views into a common robot frame.

## Individual calibration and fusion

Use a measured target from guided setup, rather than the defaults-only config.
Replace `MEASURED_TARGET.json` with its actual `placements/<id>/target.json` path:

```bash
python -m kinect_pipeline select --frame data/calibration_a/pair_6/frame.npz --grid-count 1 --out data/selection_a.json
python -m kinect_pipeline calibrate --frame data/calibration_a/pair_6/frame.npz --selection data/selection_a.json --target MEASURED_TARGET.json --out data/calibration_a.json
python -m kinect_pipeline cloud --frame data/calibration_a/pair_6/frame.npz --calibration data/calibration_a.json --out data/robot_a --scene-id stationary_scene
python -m kinect_pipeline pixel data/robot_a/cloud.npz 320 240
```

Use `--grid-count 2` for an 18-center target. Selections belong to one exact frame;
the calibration must match that frame's sensor, pose, and camera convention.
An RGB pixel lookup returns an accepted robot coordinate or fails if none exists.

After processing a second calibrated view of the same fixed scene:

```bash
python -m kinect_pipeline merge data/robot_a/cloud.npz data/robot_b/cloud.npz --out data/merged --alignment none
python -m kinect_pipeline view data/merged/merged.npz
```

Fusion requires distinct camera-pose IDs and a shared scene, robot frame, units,
and robot origin. It retains measured voxel representatives and their provenance.
The strict merge checks overlap agreement within 5 mm. Preliminary exports can
use `--diagnostic-alignment`; the failure flags remain in the report.
`--alignment guarded` requests experimental residual foreground ICP; it may
collapse complementary surfaces, so target-calibrated poses are the default.

## Filtering and independent validation

Cloud filtering defaults to `--quality-profile balanced`. Calibration uses
conservative checks. Missing/out-of-range depth, discontinuities, unstable burst
samples, RGB projection failures, and occlusions are rejected. Geometry is never
filled or smoothed to manufacture measurements.

Inspect `report.json`, `accepted_rgb.png`, and `registered_depth_edges.png`.
Calibration reports include fit residuals, held-out checks, grid spacing, and
plane checks. A low fit RMS does not establish accuracy away from the target.

The `checkpoints` command takes a JSON file with `units: "meters"`,
`independent_of_fit: true`, and corresponding `rgb_pixels_xy` and `robot_points_m`
arrays containing at least four independently measured checkpoints:

```bash
python -m kinect_pipeline checkpoints --frame data/calibration_a/pair_6/frame.npz --calibration data/calibration_a.json --points checkpoints.json --out data/checkpoint_report.json
```

Cover the intended work volume, including points away from the calibration
plane. Include uncertainty in robot/TCP and target measurements when assessing
whether the resulting coordinates suit the manipulation task.

## Stability monitoring and saved-session processing

```bash
python monitor_stability.py --out data/warmup_test --minutes 10 --interval-seconds 30
python monitor_stability.py --out data/warmup_test --analyze-only
python -m tools.reprocess_session --session data/sessions/SESSION/session.json --out data/reprocessed --no-open
```

Monitoring keeps one sensor streaming and measures drift on a stationary matte
surface in the native depth ROI; it does not measure absolute accuracy. Other
Kinect projectors should be inactive during this check. The default ROI is
`288 208 64 64`; override it with `--roi X Y W H`. Reports retain measured drift.

Optional object extraction from completed sessions is described in
[OBJECT_EXTRACTION.md](OBJECT_EXTRACTION.md). It selects existing measured rows
using native RGB masks and does not recalibrate the scene.

## Architecture and development

| Location | Responsibility |
| --- | --- |
| `native/capture.cpp` | Windows Kinect SDK 1.8 acquisition |
| `native/capture_freenect.cpp` | Linux libfreenect acquisition |
| `kinect_pipeline/capture_backend.py` | Platform selection and process launch |
| `storage.py` | Native bundles, units, backend geometry, and hash validation |
| `calibration.py`, `placements.py`, `transforms.py` | Measured targets and rigid robot transforms |
| `quality.py`, `fusion.py` | Rejection masks and measured-point merging |
| `workflow.py`, `cli.py` | Guided workflow and individual commands |
| `lab.py`, `shared_calibration.py`, `lab_store.py` | Shared camera frame, robot translation, persistent revisions |
| `acquisition.py`, `jobs.py` | Single-USB hardware access and cancellable background work |
| `webapp.py`, `web/`, `lab_extras.py` | Flask API, browser controls, optional masks/monitoring |
| `raw_scene.py`, `processing.py`, `processing_service.py` | Complete raw archives, deterministic recipes, latest-request previews, presets and result revisions |
| `tools/`, `tests/` | Reusable diagnostics and automated regression checks |

Windows captures use schema 2 and `kinect_v1_sdk_skeleton`; Linux uses schema 3
and `kinect_v1_freenect_depth`. Each backend records its own mapping provenance.
Both expose meters with X right, Y up, Z forward. Calibration is performed on
the platform used for the setup; no cross-platform calibration migration is needed.

```bash
python -m unittest discover -s tests -v
ctest --test-dir build --output-on-failure
node tests/check_viewer_controls.cjs path/to/generated.viewer.html
```

The Linux CMake tests exercise the production writer through a test-only
synthetic driver. This does not select or replace the real driver in the product.
Real-sensor and robot validation remain separate. Session files, raw captures,
compiled binaries, model downloads, and machine-specific profiles must stay out
of commits.
