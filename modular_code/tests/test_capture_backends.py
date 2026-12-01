"""Backend dispatch and native Linux/Windows bundle contracts without hardware."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from kinect_pipeline import capture_backend, cli
from kinect_pipeline.storage import (FREENECT_CAMERA_FRAME, FREENECT_MAPPING,
                                     import_capture, load_frame)
from test_pipeline import frame


def linux_frame(timestamp=0):
    result = frame(timestamp)
    y, x = np.indices((480,640))
    focal = 625.0  # Deliberately differs from the Windows nominal focal length.
    result.xyz_m = np.stack(((x-320)/focal, -(y-240)/focal, np.ones_like(x)), axis=-1).astype(np.float32)
    result.metadata.update(camera_frame=FREENECT_CAMERA_FRAME, mapping=FREENECT_MAPPING,
                           backend='libfreenect', driver_version='0.6.4', depth_units='mm',
                           depth_format='FREENECT_DEPTH_MM',
                           depth_intrinsics=dict(fx=focal, fy=focal, cx=320, cy=240))
    return result


def raw_capture(directory, factory=linux_frame):
    directory.mkdir()
    first = factory()
    manifest = dict(first.metadata, schema_version=3 if factory is linux_frame else 2,
                    width=640, height=480, pairs=[])
    for i in range(3):
        f = factory(i*33)
        pair = directory / f'pair_{i}'
        pair.mkdir()
        bgra = np.concatenate((f.rgb[..., ::-1], np.full((480,640,1),255,np.uint8)), axis=2)
        bgra.tofile(pair/'color_bgra.raw')
        f.depth_mm.astype('<u2').tofile(pair/'depth_mm.raw')
        f.xyz_m.astype('<f4').tofile(pair/'xyz_m.raw')
        f.color_uv.astype('<i4').tofile(pair/'depth_to_color.raw')
        manifest['pairs'].append(dict(directory=pair.name, color_timestamp_ms=i*33+2,
                                      depth_timestamp_ms=i*33, near_mode=False))
    (directory/'capture.json').write_text(json.dumps(manifest))
    return manifest


class BackendTests(unittest.TestCase):
    def test_automatic_selection_and_incompatible_override(self):
        for system, backend in [('Linux','libfreenect'), ('Windows','windows-sdk')]:
            with self.subTest(system=system), patch.object(capture_backend.platform, 'system', return_value=system):
                self.assertEqual(capture_backend.selected_backend(), backend)
                other = 'windows-sdk' if backend == 'libfreenect' else 'libfreenect'
                with self.assertRaisesRegex(ValueError, 'unavailable'):
                    capture_backend.selected_backend(other)
        with patch.object(capture_backend.platform, 'system', return_value='Darwin'):
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                capture_backend.selected_backend()

    def test_subprocess_arguments_preserve_paths_with_spaces(self):
        executable = Path('a path')/'capture'
        destination = Path('new session')
        with patch.object(capture_backend.platform, 'system', return_value='Linux'), \
             patch.object(capture_backend, 'capture_executable', return_value=executable), \
             patch.object(capture_backend.subprocess, 'run') as run:
            capture_backend.run_capture([destination, 12, 0])
        run.assert_called_once_with([str(executable),str(destination),'12','0'], check=True)

    def test_missing_executable_has_platform_build_instruction(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(capture_backend, 'ROOT', Path(root)), \
             patch.object(capture_backend.platform, 'system', return_value='Linux'):
            with self.assertRaisesRegex(ValueError, 'build_linux.py'):
                capture_backend.capture_executable()


class NativeBundleTests(unittest.TestCase):
    def test_linux_geometry_uses_factory_model_and_rejects_axis_flip(self):
        f = linux_frame()
        f.validate()
        f.xyz_m[...,1] *= -1
        with self.assertRaisesRegex(ValueError, 'ray convention'):
            f.validate()

    def test_linux_provenance_and_depth_mode_are_required(self):
        for key, value in [('mapping','SDK_1.8_per_frame'), ('depth_format','FREENECT_DEPTH_11BIT'),
                           ('depth_units','packed'), ('backend','windows-sdk')]:
            f = linux_frame()
            f.metadata[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.validate()

    def test_fractional_timestamp_roundoff_at_pairing_boundary(self):
        f = linux_frame()
        f.metadata.update(depth_timestamp_ms=65530.333333333336,
                          color_timestamp_ms=65550.33333333334)
        f.validate()
        f.metadata['color_timestamp_ms'] += .001
        with self.assertRaisesRegex(ValueError, '20 ms'):
            f.validate()

    def test_double_shift_and_missing_depth_are_rejected(self):
        f = linux_frame()
        f.depth_mm[:] >>= 3
        with self.assertRaisesRegex(ValueError, 'No usable'):
            f.validate()
        f = linux_frame()
        f.depth_mm[10:20,10:20] *= 2
        with self.assertRaisesRegex(ValueError, 'millimeter depth disagree'):
            f.validate()

    def test_raw_bundles_import_on_both_platforms_and_reimport_identically(self):
        for factory in (frame, linux_frame):
            with self.subTest(backend=factory.__name__), tempfile.TemporaryDirectory() as root:
                directory = Path(root)/'capture'
                raw_capture(directory, factory)
                paths = import_capture(directory, 'fixed_mount')
                self.assertEqual(len(paths), 3)
                imported = load_frame(paths[1])
                np.testing.assert_array_equal(imported.depth_mm, factory(33).depth_mm)
                np.testing.assert_array_equal(imported.rgb, factory(33).rgb)
                self.assertEqual(imported.metadata['camera_frame'], factory().metadata['camera_frame'])
                self.assertEqual(import_capture(directory, 'fixed_mount'), paths)

    def test_mismatched_schema_short_files_and_escaping_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)/'capture'
            manifest = raw_capture(directory)
            manifest['schema_version'] = 2
            (directory/'capture.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'schema'):
                import_capture(directory)
            manifest['schema_version'] = 3
            manifest['pairs'][0]['directory'] = '../outside'
            (directory/'capture.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'escapes'):
                import_capture(directory)
            manifest['pairs'][0]['directory'] = 'pair_0'
            (directory/'capture.json').write_text(json.dumps(manifest))
            (directory/'pair_0/depth_mm.raw').write_bytes(b'\0\0')
            with self.assertRaisesRegex(ValueError, 'incorrect byte count'):
                import_capture(directory)

    def test_linux_bundle_runs_through_cloud_export_and_rigid_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)/'capture'
            raw_capture(directory)
            frame_path = import_capture(directory, 'fixed_mount')[1]
            args = SimpleNamespace(frame=frame_path, out=Path(root)/'cloud', mask=None,
                                   calibration=None, scene_id='scene', edge_margin=None,
                                   temporal_mm=10, quality_profile='balanced')
            with redirect_stdout(io.StringIO()):
                cli.cloud(args)
            report = json.loads((args.out/'report.json').read_text())
            self.assertEqual(report['frame'], FREENECT_CAMERA_FRAME)
            self.assertGreater(report['accepted_colored_points'], 1000)
            calibration = Path(root)/'calibration.json'
            calibration.write_text(json.dumps(dict(schema_version=1, source_frame=FREENECT_CAMERA_FRAME,
                units='meters', sensor_id='test', pose_id='fixed_mount', R=np.eye(3).tolist(),
                t=[.1,.2,.3], report=dict(numerical_checks_passed=True))))
            _, transform = cli.read_calibration(calibration, load_frame(frame_path))
            np.testing.assert_allclose(transform.apply([[0,0,1]]), [[.1,.2,1.3]])


if __name__ == '__main__':
    unittest.main()
