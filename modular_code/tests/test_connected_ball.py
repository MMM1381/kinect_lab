"""Known-center native-depth cap extraction without a uniform background."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kinect_pipeline.multi_ball_alignment import measure_connected_ball


class ConnectedBallTests(unittest.TestCase):
    def render(self, depth_m=.9, ball=True, background='split'):
        yy, xx = np.indices((240, 320))
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        rays = np.column_stack(((xy[:, 0] - 160) / 500,
                                (xy[:, 1] - 120) / 500, np.ones(len(xy))))
        center = np.array([0., 0., depth_m])
        radius_m = .210 / (2 * np.pi)
        aa = np.sum(rays * rays, axis=1)
        bb = rays @ center
        discriminant = bb ** 2 - aa * (center @ center - radius_m ** 2)
        on_ball = discriminant > 0
        depths = np.where(xy[:, 0] < 160, depth_m + .07, depth_m + .3)
        if background == 'flat':
            depths[:] = depth_m
        if ball:
            depths[on_ball] = (bb[on_ball] - np.sqrt(discriminant[on_ball])) / aa[on_ball]
        depths += np.random.default_rng(5).normal(0, .0006, len(depths))
        points = rays * depths[:, None]
        # Deliberately different RGB/depth grids: only SDK coordinates locate
        # the search region, while connectivity uses native pixel indices.
        uv = xy.astype(float) + [7, -4]
        size = radius_m * 500 / depth_m + 3
        box = [167 - size, 116 - size, 167 + size, 116 + size]
        valid = np.ones(len(xy), bool)
        return points, xy, uv, box, valid, center, on_ball

    def test_mixed_backgrounds_fit_measured_cap_at_multiple_depths(self):
        for depth_m in (.75, .9, 1.2):
            with self.subTest(depth_m=depth_m):
                points, xy, uv, box, valid, center, on_ball = self.render(depth_m)
                uv[0] = [np.nan, np.inf]
                fit = measure_connected_ball(points, xy, uv, box, np.zeros(3), valid, 210)
                self.assertLess(np.linalg.norm(np.array(fit['center_m']) - center) * 1000, 2)
                self.assertTrue(on_ball[fit['source_rows']].all())
                self.assertFalse(fit['selection']['support_plane_used'])
                self.assertEqual(fit['selection']['inset_native_px'], 2)

    def test_camera_origin_and_rotated_translated_shared_frame(self):
        points, xy, uv, box, valid, center, _ = self.render()
        R = Rotation.from_euler('xyz', [35, -70, 18], degrees=True).as_matrix()
        origin = np.array([.3, -.5, .2])
        local = measure_connected_ball(points, xy, uv, box, np.zeros(3), valid, 210)
        shared = measure_connected_ball(points @ R.T + origin, xy, uv, box, origin, valid, 210,
                                         camera_rotation=R)
        np.testing.assert_array_equal(shared['source_rows'], local['source_rows'])
        np.testing.assert_allclose(shared['center_m'], np.array(local['center_m']) @ R.T + origin, atol=1e-7)

    def test_flat_patch_missing_depth_and_invalid_raster_are_rejected(self):
        points, xy, uv, box, valid, _, _ = self.render(ball=False, background='flat')
        with self.assertRaises(ValueError):
            measure_connected_ball(points, xy, uv, box, np.zeros(3), valid, 210)
        with self.assertRaisesRegex(ValueError, 'missing'):
            measure_connected_ball(points, xy, uv, box, np.zeros(3), valid & False, 210)
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            measure_connected_ball(points, xy.astype(float), uv, box, np.zeros(3), valid, 210)


if __name__ == '__main__':
    unittest.main()
