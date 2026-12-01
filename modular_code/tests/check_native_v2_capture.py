"""Production v2 C++ writer -> strict Python import -> mapped native color/cloud."""

from pathlib import Path
import sys
import tempfile
import subprocess
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinect_pipeline.acquisition import NativeAcquisition
from kinect_pipeline.storage import import_capture, load_frame
from kinect_pipeline.quality import assess, color_pixel_map, quality_profile

with tempfile.TemporaryDirectory() as root:
    root = Path(root)
    missing = root / "missing-sensor"
    rejected = subprocess.run(
        [sys.argv[1], str(missing), "3", "0", "--sensor-id", "libfreenect2:disconnected"],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0 and not missing.exists()
    assert "serial is no longer connected" in rejected.stderr
    with patch("kinect_pipeline.acquisition.capture_executable", return_value=Path(sys.argv[1])):
        acquisition = NativeAcquisition(root / "hardware", backend="libfreenect2")
        devices = acquisition.devices()
        assert devices[0]["sensor_id"] == "libfreenect2:fixture-v2"
        devices[0]["index"] = 99
        with patch.object(acquisition, "_devices", return_value=devices):
            reference = acquisition.capture(root / "capture", "fixture-mount", 3)
    paths = import_capture(root / "capture", "fixture-mount")
    f = load_frame(reference)
    assert f.rgb.shape == (1080, 1920, 3) and f.depth_mm.shape == (424, 512)
    assert f.depth_mm[100, 100] == 1000.25 and np.isnan(f.native_depth_mm[0, 0])
    np.testing.assert_array_equal(f.color_uv[100, 100], [450, 250])
    np.testing.assert_array_equal(f.rgb[250, 450], [194, 250, 17])
    accepted, geometry, report = assess(f, [load_frame(p) for p in paths], quality_profile())
    assert accepted.sum() > 200000
    mapping = color_pixel_map(f, accepted, f.xyz_m[accepted])
    assert mapping.shape == (1080, 1920, 3)
    np.testing.assert_allclose(mapping[250, 450], f.xyz_m[100, 100])
    print(
        "Kinect v2 native writer -> float depth and original depth -> RGB mapping -> quality passed (fixture)."
    )
