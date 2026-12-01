"""Native cap selection must survive color-map bias without selecting support."""

import unittest
import numpy as np

from kinect_pipeline.native_sphere import native_ball_rows, support_plane
from kinect_pipeline.processing import default_recipe, validate_recipe


class NativeSphereTests(unittest.TestCase):
    def render(self, color_shift=0):
        yy, xx = np.indices((120, 160))
        rays = np.stack(((xx - 80) / 500, -(yy - 60) / 500, np.ones_like(xx)), axis=-1)
        center = np.array([0, 0, 0.967])
        radius = 0.033
        a = (rays * rays).sum(axis=2)
        b = rays @ center
        discriminant = b * b - a * (center @ center - radius**2)
        z = np.where(discriminant > 0, (b - np.sqrt(np.maximum(discriminant, 0))) / a, 1)
        points = (rays * z[..., None]).reshape(-1, 3)
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        uv = xy + [0, color_shift]
        return points, xy, uv, np.ones(len(points), bool), discriminant.ravel() > 0

    def test_color_shift_does_not_trim_native_cap(self):
        points, xy, uv, mask, sphere = self.render(color_shift=7)
        rows, report = native_ball_rows(points, xy, uv, [60, 40, 101, 81], [0, 0, 0], mask)
        self.assertGreater(len(rows), 500)
        self.assertTrue(sphere[rows].all())
        self.assertGreater(xy[rows, 1].max(), 69)
        self.assertEqual(report["method"], "native_surface_v1")
        self.assertLess(report["plane_rms_mm"], 0.001)

    def test_plane_only_is_not_a_ball(self):
        points, xy, uv, mask, _ = self.render()
        points[:, :2] /= points[:, 2, None]
        points[:, 2] = 1
        with self.assertRaisesRegex(ValueError, "No native ball surface"):
            native_ball_rows(points, xy, uv, [60, 40, 101, 81], [0, 0, 0], mask)

    def test_degenerate_support_and_invalid_recipe_rejected(self):
        with self.assertRaisesRegex(ValueError, "flat support"):
            support_plane(np.zeros((10, 3)), [0, 0, 0])
        recipe = default_recipe()
        self.assertEqual(recipe["steps"]["sphere_alignment"]["selection"], "native_surface")
        del recipe["steps"]["sphere_alignment"]["selection"]
        self.assertEqual(validate_recipe(recipe)["steps"]["sphere_alignment"]["selection"], "rgb")
        recipe["steps"]["sphere_alignment"]["selection"] = "unknown"
        with self.assertRaisesRegex(ValueError, "surface selection"):
            validate_recipe(recipe)

    def test_malformed_native_coordinates_are_rejected_before_indexing(self):
        points, xy, uv, mask, _ = self.render()
        for bad_points, bad_xy, bad_mask in ((points.ravel(), xy, mask),
                                             (points, xy.astype(float), mask),
                                             (points, xy, mask[:, None])):
            with self.assertRaisesRegex(ValueError, 'Invalid native ball search'):
                native_ball_rows(bad_points, bad_xy, uv, [60, 40, 101, 81], [0, 0, 0], bad_mask)

    def test_image_adjacent_separate_surface_is_not_part_of_the_ball(self):
        points, xy, uv, mask, sphere = self.render()
        other = (xy[:, 0] >= 95) & (xy[:, 0] <= 106) & (xy[:, 1] >= 52) & (xy[:, 1] <= 68)
        # A separate raised patch touches the cap in image space, but has a
        # discontinuity in its measured 3D surface. Filling the silhouette must
        # not reintroduce that component as ball evidence.
        points[other, 0] += .015
        points[other, 2] = .95
        rows, _ = native_ball_rows(points, xy, uv, [60, 40, 101, 81], [0, 0, 0], mask,
                                    max_radius_mm=33)
        self.assertGreater(len(rows), 400)
        self.assertFalse(other[rows].any())
        self.assertTrue(sphere[rows].all())


if __name__ == "__main__":
    unittest.main()
