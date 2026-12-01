"""Temporal estimation, quantization, native contributors, and downstream provenance."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.temporal_fusion import fuse_view
from kinect_pipeline.processing import default_recipe, validate_recipe, RecipeEngine
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.object_cloud import read_session, masks_to_points
from kinect_pipeline.transforms import RigidTransform
import test_processing as fixtures


class TemporalEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pose = Path(self.tmp.name) / "pose.json"
        self.pose.write_text(json.dumps(dict(R=np.eye(3).tolist(), t=[0, 0, 0])))
        self.settings = default_recipe()["steps"]["temporal_fusion"]

    def view(self, values):
        frames = []
        for values_row in values:
            depth = np.asarray(values_row, float)[None]
            xyz = np.zeros((*depth.shape, 3), np.float32)
            xyz[..., 2] = depth / 1000
            uv = np.zeros((*depth.shape, 2), np.int32)
            uv[..., 0] = np.arange(depth.shape[1]) + 10
            uv[..., 1] = 10
            frames.append(
                SimpleNamespace(
                    depth_mm=depth, xyz_m=xyz, color_uv=uv, rgb=np.zeros((32, 32, 3), np.uint8)
                )
            )
        xy = np.column_stack((np.arange(len(values[0])), np.zeros(len(values[0]), int)))
        return dict(
            burst=frames,
            reference=frames[len(frames) // 2],
            entry=dict(calibration=str(self.pose), camera_id="1"),
            arrays=dict(depth_pixels_xy=xy, points=frames[len(frames) // 2].xyz_m[0].copy()),
        )

    def test_quantized_mad_zero_and_isolated_outlier_are_averaged_correctly(self):
        values = np.full((12, 3), 1000.0)
        values[-2:, 0] = 1004
        values[-1, 1] = 1100
        result = fuse_view(self.view(values), self.settings, dict(enabled=False), Progress())
        self.assertTrue(result["is_temporal"].all())
        np.testing.assert_array_equal(result["temporal_support"], [12, 11, 12])
        self.assertAlmostEqual(result["points"][0, 2], 1.0006666667, places=6)
        self.assertAlmostEqual(result["points"][1, 2], 1.0, places=6)
        self.assertFalse(result["temporal_contributors"][-1, 1])
        self.assertAlmostEqual(result["points"][2, 2], 1.0, places=6)

    def test_separated_surfaces_missing_depth_and_rgb_motion_are_not_hidden(self):
        values = np.full((12, 3), 1000.0)
        values[-5:, 0] = 1100
        values[-5:, 1] = 0
        view = self.view(values)
        view["burst"][0].color_uv[..., 0] += 5
        settings = dict(self.settings, fraction=0.5, max_std_mm=50.0)
        result = fuse_view(view, settings, dict(enabled=False), Progress())
        self.assertFalse(result["is_temporal"][0])
        self.assertFalse(result["color_safe"][2])
        strict = fuse_view(view, self.settings, dict(enabled=False), Progress())
        self.assertFalse(strict["is_temporal"][1])

    def test_median_uses_middle_native_observations_and_settings_are_bounded(self):
        view = self.view(np.array([[1000], [1002], [1004], [1006], [1008], [1010]]))
        result = fuse_view(
            view,
            dict(self.settings, method="median", max_std_mm=10),
            dict(enabled=False),
            Progress(),
        )
        self.assertEqual(
            result["temporal_contributors"][:, 0].tolist(), [False, False, True, True, False, False]
        )
        self.assertAlmostEqual(result["points"][0, 2], 1.005, places=6)
        old = default_recipe()
        del old["steps"]["temporal_fusion"]
        self.assertFalse(validate_recipe(old)["steps"]["temporal_fusion"]["enabled"])
        for key, value in [
            ("fraction", 0),
            ("min_samples", 2),
            ("floor_mm", float("nan")),
            ("method", "smooth"),
        ]:
            recipe = default_recipe()
            recipe["steps"]["temporal_fusion"][key] = value
            with self.assertRaises(ValueError):
                validate_recipe(recipe)


class TemporalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ProcessingTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_toggle_presets_preview_packet_and_verified_sources_with_robot_export(self):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        recipe = default_recipe("raw")
        recipe["steps"]["temporal_fusion"]["enabled"] = True
        recipe["steps"]["upsample"].update(enabled=True, spacing_mm=1.0, max_added=100)
        preview = service.submit(self.wid, self.scene["id"], recipe, "temporal-test")
        service.futures[preview["id"]].result(timeout=60)
        job = service.preview(self.wid, preview["id"])
        self.assertEqual(job["status"], "complete", job.get("error"))
        result = service.results[preview["id"]]
        self.assertTrue(result["is_temporal"].any())
        packet = service.packet(self.wid, preview["id"]).getvalue()
        header = np.frombuffer(packet[:16], "<u4")
        self.assertEqual(header[0], 2)
        self.assertEqual(len(packet), 16 + int(header[1]) * 32)
        saved = service.save(self.wid, preview["id"], "Temporal test scene")
        _, _, _, cloud, views, rows = read_session(self.lab.store.artifact(saved["session"]))
        self.assertTrue(cloud["is_generated"].any())
        self.assertTrue(cloud["is_temporal"].any())
        masks = [np.ones(v["frame"].rgb.shape[:2], bool) for v in views]
        self.assertTrue(masks_to_points(cloud, views, rows, masks)[0].any())
        preset = service.save_preset("Temporal settings", recipe)
        self.assertTrue(preset["recipe"]["steps"]["temporal_fusion"]["enabled"])
        from unittest.mock import patch

        registration = dict(
            shared_frame_id=self.scene["shared_frame_id"],
            translation_m=[0.1, -0.2, 0.3],
            robot_frame="robot_base",
            robot_origin_id="temporal-robot",
            id="temporal-registration",
        )
        with patch.object(self.lab, "robot_registration", return_value=registration):
            exported = self.lab.export_robot(self.wid, saved["id"])
        _, _, _, robot, _, _ = read_session(self.lab.store.artifact(exported["session"]))
        np.testing.assert_allclose(
            robot["points"], cloud["points"] + registration["translation_m"], atol=1e-6
        )
        # Fused view tampering must not silently authorize moving measured points.
        source = Path(views[0]["cloud_path"])
        original = source.read_bytes()
        try:
            with np.load(source, allow_pickle=False) as b:
                arrays = {k: b[k].copy() for k in b.files}
            arrays["points"][0] += 0.02
            np.savez_compressed(source, **arrays)
            with self.assertRaisesRegex(ValueError, "declared native measurements"):
                read_session(self.lab.store.artifact(saved["session"]))
        finally:
            source.write_bytes(original)
        raw = RecipeEngine().run(self.raw, default_recipe("raw"))
        np.testing.assert_array_equal(raw["points"], self.raw.points)
        self.assertFalse(raw["is_temporal"].any())
