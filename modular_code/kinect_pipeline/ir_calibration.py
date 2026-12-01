"""Native Kinect v1 IR/depth observations and factory-cut paper targets."""

import json
from pathlib import Path
import re

import cv2
import numpy as np

from .sensor_calibration import _edge_intersections, file_digest


def load_ir_capture(directory, expected_sensor_id=None):
    """Read the complete 488-row IR image; never silently crop it to depth size."""
    directory = Path(directory)
    metadata_path = directory / 'capture.json'
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get('purpose') not in ('IR_depth_diagnostic', 'IR_depth_calibration')
            or metadata.get('schema_version') not in (None, 1)
            or metadata.get('ir_size') != [640, 488]
            or metadata.get('depth_size') != [640, 480]
            or metadata.get('ir_format') != 'uint16_10bit'
            or metadata.get('depth_format') != 'FREENECT_DEPTH_MM'
            or metadata.get('timestamp_hz') != 60000000):
        raise ValueError('Unsupported native IR/depth calibration capture')
    if expected_sensor_id and metadata['sensor_id'] != expected_sensor_id:
        raise ValueError('IR capture belongs to another physical sensor')
    entries = metadata.get('pairs', [])
    if not 3 <= len(entries) <= 120 or len({p['directory'] for p in entries}) != len(entries):
        raise ValueError('An IR observation requires a complete burst of distinct pairs')
    infrared, depths, sources = [], [], []
    previous = None
    for entry in entries:
        if not re.fullmatch(r'pair_[0-9]+', entry['directory']):
            raise ValueError('Invalid IR pair directory')
        times = [entry[k] for k in ('ir_timestamp_ticks', 'depth_timestamp_ticks')]
        if any(not isinstance(t, int) or not 0 <= t < 2**32 for t in times):
            raise ValueError('Invalid native IR/depth clock')
        delta = (times[0] - times[1] + 2**31) % 2**32 - 2**31
        if abs(delta) > 20 * 60000:
            raise ValueError('IR/depth pair exceeds 20 ms')
        if previous is not None and any((t - old) % 2**32 >= 2**31 or t == old
                                        for t, old in zip(times, previous)):
            raise ValueError('IR/depth timestamps must increase')
        previous = times
        for name, shape, destination in (('ir_10bit.raw', (488, 640), infrared),
                                          ('depth_mm.raw', (480, 640), depths)):
            path = directory / entry['directory'] / name
            if path.stat().st_size != np.prod(shape) * 2:
                raise ValueError('Native IR/depth raster length changed')
            array = np.fromfile(path, dtype='<u2').reshape(shape)
            if name == 'ir_10bit.raw' and np.max(array) > 1023:
                raise ValueError('IR values exceed their native 10-bit range')
            destination.append(array)
            sources.append(dict(path=str(path.resolve()), sha256=file_digest(path)))
    sources.append(dict(path=str(metadata_path.resolve()), sha256=file_digest(metadata_path)))
    return dict(metadata=metadata, ir=np.stack(infrared), depth_mm=np.stack(depths),
                source_files=sources)


def paper_quadrilateral(rgb, points_inside=None):
    """Locate white paper by its outer boundary, ignoring the interior drawing."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    candidates = []
    for threshold in (160, 185, 210):
        white = ((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > threshold)).astype(np.uint8)
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if not 3000 < cv2.contourArea(contour) < rgb.shape[0] * rgb.shape[1] * .7:
                continue
            for fraction in (.015, .025, .04):
                polygon = cv2.approxPolyDP(contour, fraction * cv2.arcLength(contour, True), True)
                if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                    continue
                corners = polygon[:, 0].astype(float)
                if (np.any(corners < 5) or np.any(corners >= np.array(rgb.shape[1::-1]) - 5)
                        or np.min(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)) < 35):
                    continue
                if points_inside is not None and any(cv2.pointPolygonTest(polygon, tuple(map(float, p)), False) < 0
                                                     for p in points_inside):
                    continue
                candidates.append((cv2.contourArea(polygon), corners))
                break
    if not candidates:
        raise ValueError('The complete paper boundary is not visible with enough contrast')
    # Multiple thresholds may return the same sheet; a supplied interior selects
    # the intended sheet when another grid is visible in the scene.
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, seed in candidates:
        try:
            return _edge_intersections(rgb, seed[None], max_outlier_fraction=.25)[0]
        except ValueError:
            continue
    raise ValueError('Paper edges are obscured or insufficiently straight')


def rectangle_object_points(width_m=.210, height_m=.297):
    if not np.isfinite([width_m, height_m]).all() or min(width_m, height_m) <= 0:
        raise ValueError('Measure the physical factory-cut sheet dimensions')
    return np.array([[0, 0, 0], [width_m, 0, 0], [width_m, height_m, 0], [0, height_m, 0]], float)
