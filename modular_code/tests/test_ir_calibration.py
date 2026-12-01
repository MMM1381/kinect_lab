"""Native IR raster/clock integrity and drawing-independent paper boundaries."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from kinect_pipeline.ir_calibration import (load_ir_capture, paper_quadrilateral,
                                            rectangle_object_points)


class IRCalibrationTests(unittest.TestCase):
    def capture(self, directory):
        infrared = np.arange(488 * 640, dtype=np.uint16).reshape(488, 640) % 1024
        depth = np.full((480, 640), 1200, np.uint16)
        pairs = []
        for i in range(3):
            folder = directory / f'pair_{i}'
            folder.mkdir()
            infrared.astype('<u2').tofile(folder / 'ir_10bit.raw')
            depth.astype('<u2').tofile(folder / 'depth_mm.raw')
            ticks = (2**32 - 1000000 + i * 2000000) % 2**32
            pairs.append(dict(directory=folder.name, ir_timestamp_ticks=ticks,
                              depth_timestamp_ticks=(ticks + 6000) % 2**32))
        metadata = dict(schema_version=1, purpose='IR_depth_calibration',
                        sensor_id='libfreenect:test', ir_size=[640, 488], depth_size=[640, 480],
                        ir_format='uint16_10bit', depth_format='FREENECT_DEPTH_MM',
                        timestamp_hz=60000000, pairs=pairs)
        (directory / 'capture.json').write_text(json.dumps(metadata))
        return infrared, metadata

    def test_full_ir_raster_and_wrapping_device_clock_are_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            expected, _ = self.capture(folder)
            burst = load_ir_capture(folder, 'libfreenect:test')
            self.assertEqual(burst['ir'].shape, (3, 488, 640))
            np.testing.assert_array_equal(burst['ir'][0], expected)
            self.assertEqual(burst['depth_mm'].shape, (3, 480, 640))
            self.assertEqual(len(burst['source_files']), 7)
            self.assertTrue(all(len(entry['sha256']) == 64 for entry in burst['source_files']))

    def test_wrong_sensor_packed_values_and_unsynchronized_ir_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            original, metadata = self.capture(folder)
            with self.assertRaisesRegex(ValueError, 'another physical sensor'):
                load_ir_capture(folder, 'libfreenect:other')
            corrupted = original.copy()
            corrupted[0, 0] = 1024
            corrupted.tofile(folder / 'pair_0/ir_10bit.raw')
            with self.assertRaisesRegex(ValueError, '10-bit'):
                load_ir_capture(folder)
            original.tofile(folder / 'pair_0/ir_10bit.raw')
            metadata['pairs'][0]['depth_timestamp_ticks'] = (metadata['pairs'][0]['ir_timestamp_ticks'] + 21 * 60000) % 2**32
            (folder / 'capture.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, '20 ms'):
                load_ir_capture(folder)

    def test_paper_boundary_does_not_assume_a_uniform_interior_grid(self):
        image = np.full((480, 640, 3), 30, np.uint8)
        boundary = np.array([[180, 100], [420, 130], [460, 420], [150, 390]], np.int32)
        cv2.fillConvexPoly(image, boundary, (235, 235, 235))
        seeds = [[240, 200], [320, 245], [390, 345]]
        blank = paper_quadrilateral(image, seeds)
        for x, y in seeds:
            cv2.rectangle(image, (x - 20, y - 9), (x + 13, y + 15), (20, 20, 20), -1)
        drawn = paper_quadrilateral(image, seeds)
        np.testing.assert_allclose(drawn, blank, atol=.05)
        points = rectangle_object_points()
        self.assertAlmostEqual(np.linalg.norm(points[1] - points[0]), .210)
        self.assertAlmostEqual(np.linalg.norm(points[2] - points[1]), .297)


if __name__ == '__main__':
    unittest.main()
