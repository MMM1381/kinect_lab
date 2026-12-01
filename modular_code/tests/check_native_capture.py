"""Run the real C++ writer against a test driver, then import and process its data."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinect_pipeline import cli
from kinect_pipeline.acquisition import NativeAcquisition
from kinect_pipeline.calibration import diagnostics, target_points
from kinect_pipeline.placements import make_single_placement, make_placement
from kinect_pipeline.storage import import_capture, load_frame, FREENECT_CAMERA_FRAME
from kinect_pipeline.viewer import create_viewer

with tempfile.TemporaryDirectory() as root:
    root = Path(root)
    missing = root / "missing-sensor"
    rejected = subprocess.run(
        [sys.argv[1], str(missing), "3", "0", "--sensor-id", "libfreenect:disconnected"],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0 and not missing.exists()
    assert "serial is no longer connected" in rejected.stderr
    capture = root / "capture"
    # Include discovery, serial normalization, and post-capture validation in
    # the integration path, rather than testing only the native writer/importer.
    with patch("kinect_pipeline.acquisition.capture_executable", return_value=Path(sys.argv[1])):
        acquisition = NativeAcquisition(root / "hardware", backend="libfreenect")
        selected = acquisition.devices()[0]
        selected["index"] = 99
        with patch.object(acquisition, "_devices", return_value=[selected]):
            reference = acquisition.capture(capture, "fixture_mount", 3)
        paths = import_capture(capture, "fixture_mount")
        assert reference == paths[1]
    frame = load_frame(paths[1])
    assert frame.metadata["camera_frame"] == FREENECT_CAMERA_FRAME
    assert frame.metadata["depth_format"] == "FREENECT_DEPTH_MM"
    assert frame.depth_mm[100, 100] == 1000
    assert frame.depth_mm[0, 0] == 0 and frame.depth_mm[0, 1] == 10000
    np.testing.assert_array_equal(frame.rgb[100, 100], [100, 100, 17])
    np.testing.assert_array_equal(frame.color_uv[100, 100], [105, 100])
    np.testing.assert_array_equal(frame.color_uv[0, :2], [[-1, -1], [-1, -1]])
    assert (
        abs(frame.metadata["color_timestamp_ms"] - frame.metadata["depth_timestamp_ms"] - 10) < 1e-6
    )
    times = [load_frame(path).metadata["depth_timestamp_ms"] for path in paths]
    np.testing.assert_allclose(np.diff(times), [100 / 3, 100 / 3], atol=1e-6)
    # Fit both target modes from independent synthetic 3D correspondences, then
    # apply each fitted pose to the imported native cloud and merge two views.
    placements = [
        make_single_placement("flat", [0.2, -0.4, 0.6], [0.057, 0.057], "robot_base", "epoch"),
        make_placement(
            "pair", [0, 0.215, -0.111], [0.2, -0.4, 0.6], [0.057, 0.057], "robot_base", "epoch"
        ),
    ]
    for count, target in zip((1, 2), placements):
        robot = target_points(target)
        transform, report = diagnostics(
            robot - [0.1, 0.2, 0.3], robot, [0.057, 0.057], sheet_count=count
        )
        assert report["numerical_checks_passed"]
        calibration = root / f"calibration_{count}.json"
        data = dict(
            transform.to_dict(),
            schema_version=1,
            source_frame=FREENECT_CAMERA_FRAME,
            target_frame="robot_base",
            sensor_id=frame.metadata["sensor_id"],
            pose_id="fixture_mount",
            robot_origin_id="epoch",
            target_configuration=target,
            robot_points_m=robot.tolist(),
            report=report,
        )
        calibration.write_text(json.dumps(data))
        args = SimpleNamespace(
            frame=paths[1],
            out=root / f"cloud_{count}",
            mask=None,
            calibration=calibration,
            diagnostic_calibration=False,
            scene_id="fixture_scene",
            edge_margin=None,
            temporal_mm=10,
            quality_profile="balanced",
        )
        with redirect_stdout(io.StringIO()):
            cli.cloud(args)
        cloud = args.out / "cloud.npz"
        create_viewer(cloud, open_browser=False)
        with np.load(cloud, allow_pickle=False) as bundle:
            arrays = {key: bundle[key].copy() for key in bundle.files}
        metadata = json.loads(str(arrays["metadata"]))
        assert metadata["frame"] == "robot_base" and metadata["accepted_colored_points"] > 1000
        metadata["pose_id"] = "second_fixture_mount"
        arrays["metadata"] = json.dumps(metadata)
        second = root / f"second_{count}.npz"
        np.savez_compressed(second, **arrays)
        with redirect_stdout(io.StringIO()):
            cli.merge(
                SimpleNamespace(
                    clouds=[cloud, second],
                    out=root / f"merged_{count}",
                    alignment="none",
                    diagnostic_alignment=False,
                    voxel_mm=3,
                    min_views=1,
                )
            )
        assert json.loads((root / f"merged_{count}/report.json").read_text())[
            "overlap_checks_passed"
        ]
    print(
        "Native writer -> bundle import -> 9/18-point rigid calibration -> clouds -> fusion -> viewer passed (synthetic driver)."
    )
