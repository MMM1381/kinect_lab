"""Discovery and captured bundles must identify the same physical sensor."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from kinect_pipeline import acquisition, capture_backend
from kinect_pipeline.storage import load_frame
from test_capture_backends import raw_capture


class AcquisitionTests(unittest.TestCase):
    serial = 'B00365700075118B'

    def native(self, root, backend='libfreenect'):
        system = 'Linux' if backend=='libfreenect' else 'Windows'
        with patch.object(capture_backend.platform,'system',return_value=system):
            return acquisition.NativeAcquisition(root,backend=backend)

    def enumeration(self, identity=None):
        serial = self.serial if identity is None else identity
        return subprocess.CompletedProcess([],0,stdout=f'Available sensors: 1\n0 {serial}\n')

    def write_capture(self, directory, sensor_id=None):
        manifest = raw_capture(directory)
        manifest.update(sensor_id=sensor_id or 'libfreenect:'+self.serial,camera_serial=self.serial)
        (directory/'capture.json').write_text(json.dumps(manifest))

    def test_linux_discovery_uses_the_capture_sensor_identity(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture')), \
             patch.object(acquisition.subprocess,'run',return_value=self.enumeration()):
            device = self.native(root).devices()[0]
            self.assertEqual(device['sensor_id'],'libfreenect:'+self.serial)
            self.assertEqual(device['index'],0)

    def test_windows_discovery_preserves_the_complete_sdk_identity(self):
        sensor_id = 'SDK camera "A" with spaces'
        listing = subprocess.CompletedProcess([],0,stdout='Available sensors: 1\n0 '+json.dumps(sensor_id)+' status=0x0\n')
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture.exe')), \
             patch.object(acquisition.subprocess,'run',return_value=listing):
            self.assertEqual(self.native(root,'windows-sdk').devices()[0]['sensor_id'],sensor_id)

    def test_linux_burst_import_matches_discovery_and_reuses_bound_slot(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture')), \
             patch.object(acquisition.subprocess,'run',return_value=self.enumeration()):
            native = self.native(root)
            with patch.object(native,'_run',side_effect=lambda args,progress:self.write_capture(args[0])):
                expected = native.devices()[0]['sensor_id']
                for name in ('first','second'):
                    frame = native.capture(Path(root)/name,'fixed-mount',3,expected_sensor_id=expected)
                    self.assertEqual(frame.parent.name,'pair_1')
                    self.assertEqual(load_frame(frame).metadata['sensor_id'],expected)

    def test_an_actual_sensor_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture')), \
             patch.object(acquisition.subprocess,'run',return_value=self.enumeration()):
            native = self.native(root)
            with patch.object(native,'_run',side_effect=lambda args,progress:self.write_capture(args[0],'libfreenect:other')):
                with self.assertRaisesRegex(ValueError,'sensor identity changed'):
                    native.capture(Path(root)/'capture','fixed-mount',3)

    def test_an_incomplete_burst_reports_the_actual_count(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture')), \
             patch.object(acquisition.subprocess,'run',return_value=self.enumeration()):
            native = self.native(root)
            with patch.object(native,'_run',side_effect=lambda args,progress:self.write_capture(args[0])):
                with self.assertRaisesRegex(ValueError,'Captured 3 frame pairs; expected 4'):
                    native.capture(Path(root)/'capture','fixed-mount',4)

    def test_a_wrong_connected_camera_is_rejected_before_capture(self):
        with tempfile.TemporaryDirectory() as root, \
             patch.object(acquisition,'capture_executable',return_value=Path('capture')), \
             patch.object(acquisition.subprocess,'run',return_value=self.enumeration()):
            native = self.native(root)
            with patch.object(native,'_run') as capture:
                with self.assertRaisesRegex(ValueError,'different camera slot'):
                    native.capture(Path(root)/'capture','fixed-mount',3,expected_sensor_id='libfreenect:other')
                capture.assert_not_called()


if __name__=='__main__':
    unittest.main()
