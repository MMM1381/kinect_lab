"""Sensor identity, units, axis conventions and independent calibration poses."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from kinect_pipeline.sensor_geometry import depth_xyz_m, color_pixels, validate_geometry
from kinect_pipeline.sensor_calibration import (fit_rgb_intrinsics, fit_depth_geometry,
                                               grid_object_points, subpixel_centers,
                                               validate_device_geometry, add_square_corners)


def model():
    return dict(schema_version=1, kind="kinect_v1_geometry", sensor_id="libfreenect:test",
                backend="libfreenect", image_size=[640, 480], depth_size=[640, 480],
                depth_format="FREENECT_DEPTH_MM",
                depth=dict(fx=575., fy=575., cx=320., cy=240., inverse_depth_scale=1., inverse_depth_offset=0.),
                rgb=dict(camera_matrix=[[525., 0, 320.], [0, 528., 240.], [0, 0, 1.]],
                         distortion=[0., 0., 0., 0., 0.]),
                depth_to_rgb_cv=dict(rvec=[0., 0., 0.], tvec_m=[0.024, 0., 0.]))


def synthetic_views(count=10):
    rng = np.random.default_rng(92)
    true = model()
    true["depth"].update(fx=597., fy=597.)
    views = []
    r_depth = np.eye(3)
    translation = np.array([0.024, 0, 0])
    for i in range(count):
        rvec = rng.uniform(-0.6, 0.6, 3)
        tvec = np.array([rng.uniform(-0.30, 0.20), rng.uniform(-0.22, 0.12), rng.uniform(0.85, 1.4)])
        rgb = cv2.projectPoints(grid_object_points(), rvec, tvec,
                                np.asarray(true["rgb"]["camera_matrix"]), np.zeros(5))[0][:, 0]
        rgb += rng.normal(0, 0.015, rgb.shape)
        coords = np.array([[x, y, 0] for y in np.linspace(0.005, 0.109, 9)
                           for x in np.linspace(0.005, 0.109, 9)])
        points_rgb = coords @ cv2.Rodrigues(rvec)[0].T + tvec
        native = (points_rgb - translation) @ r_depth
        uv = native[:, :2] / native[:, 2, None] * 597 + [320, 240]
        sdk_uv = cv2.projectPoints(native, np.zeros(3), translation,
                                   np.asarray(true["rgb"]["camera_matrix"]), np.zeros(5))[0][:, 0]
        z = native[:, 2] + rng.normal(0, 0.0001, len(native))
        views.append(dict(label=f"pose_{i}", sensor_id=true["sensor_id"], backend="libfreenect",
                          image_size=[640, 480], spacing_m=.057, rgb_pixels_xy=rgb.tolist(),
                          native_uvz_m=np.column_stack((uv, z)).tolist(),
                          sdk_color_pixels_xy=sdk_uv.tolist(),
                          factory_depth_intrinsics=dict(fx=575., fy=575., cx=320., cy=240.)))
    return views, true


class GeometryTests(unittest.TestCase):
    def test_metric_depth_and_raster_signs(self):
        profile = model()
        validate_geometry(profile, "libfreenect:test", "libfreenect")
        xy = np.array([[320, 240], [330, 230], [10, 10]])
        points = depth_xyz_m(xy, np.array([1., 2., 0.]), profile)
        np.testing.assert_allclose(points[0], [0, 0, 1])
        self.assertGreater(points[1, 0], 0)
        self.assertGreater(points[1, 1], 0)
        np.testing.assert_array_equal(points[2], 0)
        uv = color_pixels(points, profile)
        self.assertLess(uv[1, 1], 240)
        np.testing.assert_array_equal(uv[2], -1)
        profile["depth"]["inverse_depth_offset"] = .1
        self.assertAlmostEqual(depth_xyz_m(xy[:1], np.array([1.]), profile)[0, 2], 1 / 1.1)

    def test_sensor_backend_mode_and_nonphysical_profiles_rejected(self):
        profile = model()
        for sensor, backend in [("libfreenect:other", "libfreenect"), ("libfreenect:test", "windows-sdk")]:
            with self.assertRaises(ValueError):
                validate_geometry(profile, sensor, backend)
        profile["depth"]["fx"] = float("nan")
        with self.assertRaisesRegex(ValueError, "depth model"):
            validate_geometry(profile)

    def test_multiple_independent_tilted_planes_recover_focal_geometry(self):
        views, true = synthetic_views(16)
        rgb = fit_rgb_intrinsics(views, radial_terms=0)
        self.assertTrue(rgb["numerical_checks_passed"], rgb["warnings"])
        self.assertAlmostEqual(rgb["camera_matrix"][0][0], 525, delta=3)
        self.assertLess(max(rgb["held_out_pose_rms_px"]), .1)
        fitted = fit_depth_geometry(views, rgb, model="focal")
        validate_geometry(fitted, true["sensor_id"], "libfreenect")
        self.assertTrue(fitted["fit"]["numerical_checks_passed"], fitted["fit"]["warnings"])
        self.assertAlmostEqual(fitted["depth"]["fx"], 597, delta=3)
        self.assertLess(max(fitted["fit"]["held_out_pose_rms_mm"]), 1)
        self.assertFalse(fitted["validated_for_activation"])

    def test_too_few_poses_and_failed_rgb_fit_do_not_produce_a_profile(self):
        views, _ = synthetic_views(3)
        with self.assertRaisesRegex(ValueError, "six distinct"):
            fit_rgb_intrinsics(views)
        with self.assertRaisesRegex(ValueError, "uncertainty"):
            fit_depth_geometry(views, dict(numerical_checks_passed=False))

    def test_local_target_contrast_is_independent_of_dark_background(self):
        rng = np.random.default_rng(9)
        rgb = rng.integers(0, 95, (480, 640, 1), dtype=np.uint8).repeat(3, axis=2)
        rgb[155:260, 225:330] = 235
        centers = np.array([[250 + 25 * x, 180 + 25 * y] for y in range(3) for x in range(3)], float)
        for i, (x, y) in enumerate(centers.astype(int)):
            cv2.rectangle(rgb, (x - 8, y - 8), (x + 8, y + 8), (95 + i * 3,) * 3, -1)
        measured = subpixel_centers(rgb, centers)
        np.testing.assert_allclose(measured, centers, atol=0.3)

    def test_validation_rejects_missing_provenance_and_training_frame_reuse(self):
        views, _ = synthetic_views(3)
        profile = model()
        with self.assertRaisesRegex(ValueError, 'frame provenance'):
            validate_device_geometry(profile, views)
        profile['training_frame_sha256'] = ['rgb-only-training-frame']
        for i, view in enumerate(views):
            view['source_frames'] = [dict(sha256=f'unseen-{i}')]
        views[1]['source_frames'][0]['sha256'] = 'rgb-only-training-frame'
        with self.assertRaisesRegex(ValueError, 'independent of'):
            validate_device_geometry(profile, views)

    def test_measured_square_corners_keep_pose_order_and_raw_provenance(self):
        centers = grid_object_points().astype(float)
        offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * .018
        objects = centers[:, None, :].repeat(4, axis=1)
        objects[:, :, :2] += offsets
        homography = np.array([[1050., -130., 230.], [90., 980., 150.], [.5, -.6, 1.]])
        pixels = cv2.perspectiveTransform(objects[:, :, :2].reshape(1, -1, 2), homography)[0].reshape(9, 4, 2)
        seeds = cv2.perspectiveTransform(centers[None, :, :2], homography)[0]
        high = np.full((480 * 8, 640 * 8, 3), 235, np.uint8)
        for square in pixels:
            cv2.fillConvexPoly(high, np.rint(square * 8 + 3.5).astype(np.int32), (30, 30, 30))
        image = cv2.resize(high, (640, 480), interpolation=cv2.INTER_AREA)
        view = dict(spacing_m=.057, rgb_pixels_xy=seeds.tolist(),
                    source_frames=[dict(path='native-frame', sha256='source-hash')])
        with patch('kinect_pipeline.sensor_calibration.load_frame', return_value=SimpleNamespace(rgb=image)), \
                patch('kinect_pipeline.sensor_calibration.file_digest', return_value='source-hash'):
            augmented = add_square_corners(view, .036)
        np.testing.assert_allclose(augmented['rgb_calibration_pixels_xy'], pixels.reshape(36, 2), atol=.5)
        np.testing.assert_allclose(augmented['rgb_calibration_object_points_m'], objects.reshape(36, 3))
        self.assertEqual(augmented['source_frames'], view['source_frames'])
        self.assertNotIn('square_size_m', view)


if __name__ == "__main__":
    unittest.main()
