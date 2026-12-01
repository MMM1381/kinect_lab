"""Versioned Kinect v1 geometry, applied to copies of preserved native data."""

from copy import deepcopy
import hashlib
import json

import cv2
import numpy as np


def geometry_digest(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_geometry(profile, sensor_id=None, backend=None):
    if (profile.get("schema_version") != 1 or profile.get("kind") != "kinect_v1_geometry"
            or profile.get("backend") != "libfreenect"
            or profile.get("depth_size") != [640, 480]
            or profile.get("image_size") != [640, 480]
            or profile.get("depth_format") != "FREENECT_DEPTH_MM"):
        raise ValueError("Unsupported sensor geometry profile or image mode")
    if sensor_id is not None and profile.get("sensor_id") != sensor_id:
        raise ValueError("Sensor geometry belongs to a different physical Kinect")
    if backend is not None and profile["backend"] != backend:
        raise ValueError("Sensor geometry belongs to another capture backend")
    depth = profile["depth"]
    values = np.array([depth[k] for k in ("fx", "fy", "cx", "cy", "inverse_depth_scale", "inverse_depth_offset")], float)
    if (not np.isfinite(values).all() or not np.all((values[:2] > 200) & (values[:2] < 1500))
            or not 0 <= values[2] < 640 or not 0 <= values[3] < 480
            or not 0.8 <= values[4] <= 1.2 or abs(values[5]) > 0.2):
        raise ValueError("Invalid calibrated depth model")
    rgb = profile["rgb"]
    matrix = np.asarray(rgb["camera_matrix"], float)
    distortion = np.asarray(rgb["distortion"], float)
    rotation = np.asarray(profile["depth_to_rgb_cv"]["rvec"], float)
    translation = np.asarray(profile["depth_to_rgb_cv"]["tvec_m"], float)
    if (matrix.shape != (3, 3) or distortion.shape != (5,) or rotation.shape != (3,)
            or translation.shape != (3,) or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all() or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all() or np.linalg.norm(translation) > 0.15
            or np.any(np.diag(matrix)[:2] < 200) or not np.allclose(matrix[2], [0, 0, 1])):
        raise ValueError("Invalid calibrated RGB registration")
    return profile


def depth_xyz_m(pixels_xy, native_depth_m, profile):
    """Inverse-depth calibration and native rays; output X right, Y up, Z forward."""
    xy = np.asarray(pixels_xy, float)
    raw = np.asarray(native_depth_m, float)
    if xy.shape != (*raw.shape, 2):
        raise ValueError("Native depth pixels and ranges must have matching shapes")
    p = profile["depth"]
    valid = np.isfinite(raw) & (raw > 0) & (raw < 10)
    denominator = p["inverse_depth_scale"] / np.where(valid, raw, 1) + p["inverse_depth_offset"]
    if np.any(valid & (denominator <= 0)):
        raise ValueError("Calibrated depth model produces a nonpositive range")
    z = np.where(valid, 1 / denominator, 0)
    return np.stack(((xy[..., 0] - p["cx"]) * z / p["fx"],
                     -(xy[..., 1] - p["cy"]) * z / p["fy"], z), axis=-1)


def color_pixels(xyz_m, profile, rounded=False):
    """Project calibrated native geometry into RGB; no raster resampling."""
    points = np.asarray(xyz_m, float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Color projection requires an N by 3 point array")
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    output = np.full((len(points), 2), -1.0)
    if valid.any():
        cv_points = points[valid].copy()
        cv_points[:, 1] *= -1
        rgb = profile["rgb"]
        transform = profile["depth_to_rgb_cv"]
        output[valid] = cv2.projectPoints(cv_points, np.asarray(transform["rvec"], float),
                                         np.asarray(transform["tvec_m"], float),
                                         np.asarray(rgb["camera_matrix"], float),
                                         np.asarray(rgb["distortion"], float))[0][:, 0]
    if rounded:
        inside = valid & np.isfinite(output).all(axis=1)
        inside &= ((output >= -0.5) & (output < [639.5, 479.5])).all(axis=1)
        integer = np.full((len(points), 2), -1, np.int32)
        integer[inside] = np.rint(output[inside]).astype(np.int32)
        return integer
    return output


def rgb_ray_native(pixel_xy, profile):
    """Continuous RGB ray expressed in the depth camera, including its origin."""
    rgb = profile["rgb"]
    normalized = cv2.undistortPoints(np.asarray(pixel_xy, float).reshape(1, 1, 2),
                                     np.asarray(rgb["camera_matrix"], float),
                                     np.asarray(rgb["distortion"], float))[0, 0]
    transform = profile["depth_to_rgb_cv"]
    rotation = cv2.Rodrigues(np.asarray(transform["rvec"], float))[0]
    origin = -rotation.T @ np.asarray(transform["tvec_m"], float)
    direction = rotation.T @ np.r_[normalized, 1.0]
    origin[1] *= -1
    direction[1] *= -1
    return origin, direction


class CalibratedFrame:
    """Read-only geometry view; its raw frame and on-disk arrays stay untouched."""

    def __init__(self, raw, profile):
        validate_geometry(profile, raw.metadata["sensor_id"], raw.metadata["backend"])
        self.raw = raw
        self.profile = deepcopy(profile)
        yy, xx = np.indices(raw.depth_mm.shape)
        self.xyz_m = depth_xyz_m(np.stack((xx, yy), axis=-1), raw.depth_mm / 1000, profile).astype(np.float32)
        self.depth_mm = (self.xyz_m[..., 2] * 1000).astype(np.float32)
        self.color_uv = color_pixels(self.xyz_m.reshape(-1, 3), profile, rounded=True).reshape(*raw.depth_mm.shape, 2)
        self.metadata = dict(raw.metadata, sensor_geometry_sha256=geometry_digest(profile),
                             sensor_geometry_id=profile.get("id"), geometry_is_derived=True)
        for array in (self.xyz_m, self.depth_mm, self.color_uv):
            array.flags.writeable = False

    @property
    def rgb(self):
        return self.raw.rgb

    @property
    def native_depth_mm(self):
        return self.raw.depth_mm

    def validate(self):
        self.raw.validate()
        if geometry_digest(self.profile) != self.metadata["sensor_geometry_sha256"]:
            raise ValueError("Calibrated sensor profile changed")


def calibrate_frame(frame, profile=None):
    return CalibratedFrame(frame, profile) if profile else frame
