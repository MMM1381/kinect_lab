"""Rigid/translation fits, native evidence, reversibility, and export provenance."""

from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.grid_alignment import detect_grid, solve_offsets, solve_rigid, align_raw
from kinect_pipeline.lab import Lab
from kinect_pipeline.object_cloud import read_session, masks_to_points
from kinect_pipeline.processing import default_recipe, RecipeEngine, validate_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline.webapp import create_app
from test_lab import demo_pixels


class GridAcquisition(SimulatedAcquisition):
    """Physical grid in scene captures; a known small rigid pose discrepancy in view 2."""

    scene_mode = False

    def pose(self, camera_id):
        pose = super().pose(camera_id)
        if self.scene_mode and camera_id == "2":
            rotation = Rotation.from_euler("xyz", [0.7, -0.4, 0.3], degrees=True).as_matrix()
            pivot = np.array([0.057, 0.057, 0.0])
            return RigidTransform(
                rotation @ pose.R, rotation @ (pose.t - pivot) + pivot + [0.004, -0.002, 0.001]
            )
        return pose

    def capture(
        self, directory, pose_id, pairs, expected_sensor_id=None, context=None, progress=None
    ):
        self.scene_mode = context["purpose"] == "scene"
        try:
            return super().capture(
                directory,
                pose_id,
                pairs,
                expected_sensor_id,
                dict(context, purpose="grid"),
                progress,
            )
        finally:
            self.scene_mode = False


def seed_grid(root, mixed=False):
    acquisition = GridAcquisition()
    lab = Lab(root, acquisition, run_id="grid-tests")
    workspace = lab.create_workspace("Stationary grid", 2)
    wid = workspace["id"]
    if mixed:
        workspace = lab.configure_camera(wid, "2", "kinect_v2")
    operation = lab.begin_round(wid, "setup", axes_confirmed=True)
    for camera in ("1", "2"):
        acquisition.connect(camera)
        capture = lab.capture(
            wid, camera, "grid", round_id=operation["id"], stationary_confirmed=True, pairs=3
        )
        pixels = demo_pixels(acquisition, workspace, camera)
        if mixed and camera == "2":
            pixels = ((np.asarray(pixels) - [320, 240]) / 625 * 1095 + [960, 540]).tolist()
        observation = lab.observe_grid(wid, operation["id"], capture["id"], pixels)
        lab.activate_calibration(wid, lab.fit_camera(wid, observation["id"])["id"])
    scene = lab.begin_scene(wid, "Grid scene", ["1", "2"])
    for camera in ("1", "2"):
        acquisition.connect(camera)
        lab.capture(wid, camera, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3)
    scene = lab.finish_scene(wid, scene["id"])
    return lab, scene


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.array([[x * 0.057, y * 0.057, 0.123] for y in range(3) for x in range(3)])
        self.delta = np.array([0.008, -0.005, 0.003])
        self.measurements = {
            "1": dict(points_m=self.grid.tolist()),
            "2": dict(points_m=(self.grid - self.delta)[[3, 7, 1, 8, 0, 4, 5, 2, 6]].tolist()),
        }

    def test_translation_matching_and_reference_swap(self):
        first = solve_offsets(self.measurements, "1")
        np.testing.assert_allclose(first["offsets_m"]["1"], 0)
        np.testing.assert_allclose(first["offsets_m"]["2"], self.delta, atol=1e-12)
        self.assertLess(first["views"]["2"]["after_rms_mm"], 1e-8)
        second = solve_offsets(self.measurements, "2")
        np.testing.assert_allclose(second["offsets_m"]["1"], -self.delta, atol=1e-12)
        np.testing.assert_array_equal(second["offsets_m"]["2"], [0, 0, 0])
        self.assertFalse(second["rotation_applied"])
        self.assertFalse(second["physical_accuracy_verified"])

    def test_rotation_and_excessive_shift_are_not_hidden(self):
        rotated = Rotation.from_euler("x", 15, degrees=True).apply(
            self.grid - self.grid.mean(0)
        ) + self.grid.mean(0)
        with self.assertRaisesRegex(ValueError, "single translation"):
            solve_offsets({"1": self.measurements["1"], "2": dict(points_m=rotated.tolist())}, "1")
        shifted = deepcopy(self.measurements)
        shifted["2"]["points_m"] = (self.grid + 0.1).tolist()
        with self.assertRaisesRegex(ValueError, "shift exceeds"):
            solve_offsets(shifted, "1")
        with self.assertRaisesRegex(ValueError, "Reference camera"):
            solve_offsets(self.measurements, "4")

    def test_malformed_and_legacy_recipes(self):
        legacy = default_recipe()
        del legacy["steps"]["grid_alignment"]
        self.assertFalse(validate_recipe(legacy)["steps"]["grid_alignment"]["enabled"])
        for pixels in ({"1": [[1, 2]]}, {"1": [[float("nan"), 0]] * 9}, {"1": [[-1, 0]] * 9}):
            recipe = default_recipe()
            recipe["steps"]["grid_alignment"]["pixels"] = pixels
            with self.assertRaises(ValueError):
                validate_recipe(recipe)

    def test_detector_handles_native_resolution_and_rejects_missing_grid(self):
        for factor in (1, 3):
            image = np.full((480 * factor, 640 * factor, 3), 240, np.uint8)
            expected = []
            for y in range(3):
                for x in range(3):
                    center = np.array([200 + 50 * x, 160 + 45 * y]) * factor
                    cv2.rectangle(
                        image,
                        tuple(center - 12 * factor),
                        tuple(center + 12 * factor),
                        (25, 25, 25),
                        -1,
                    )
                    expected.append(center)
            detected = np.array(detect_grid(image))
            distances = np.linalg.norm(detected[:, None] - np.array(expected)[None], axis=2)
            self.assertLess(distances.min(axis=1).max(), 0.1)
        with self.assertRaisesRegex(ValueError, "not detected"):
            detect_grid(np.full((480, 640, 3), 240, np.uint8))


class RigidTests(unittest.TestCase):
    def setUp(self):
        # Deliberately irregular measured centers: no 57 mm ideal-grid constraint.
        self.reference = np.array(
            [[x * 0.063, y * 0.049, 0.17] for y in range(3) for x in range(3)]
        )
        self.reference += np.random.default_rng(4).normal(0, 0.001, self.reference.shape)
        rotation = Rotation.from_euler("xyz", [1.3, -0.8, 0.5], degrees=True).as_matrix()
        pivot = self.reference.mean(0)
        self.expected = RigidTransform(rotation, pivot - rotation @ pivot + [0.004, -0.003, 0.002])
        self.permutation = np.array([3, 7, 1, 8, 0, 4, 5, 2, 6])
        self.other = self.expected.inverse().apply(self.reference)
        self.measurements = {
            "1": dict(points_m=self.reference.tolist()),
            "2": dict(points_m=self.other[self.permutation].tolist()),
        }

    def test_measured_centers_recover_rotation_without_scale_and_swap_inverts(self):
        report = solve_rigid(self.measurements, "1")
        correction = report["transforms"]["2"]
        np.testing.assert_allclose(correction["R"], self.expected.R, atol=1e-12)
        np.testing.assert_allclose(correction["t"], self.expected.t, atol=1e-12)
        np.testing.assert_array_equal(report["transforms"]["1"]["R"], np.eye(3))
        self.assertLess(report["views"]["2"]["leave_one_out_max_mm"], 1e-8)
        self.assertGreater(report["views"]["2"]["translation_only_rms_mm"], 0.5)
        reverse = solve_rigid(self.measurements, "2")["transforms"]["1"]
        np.testing.assert_allclose(reverse["R"], self.expected.R.T, atol=1e-12)
        np.testing.assert_allclose(reverse["t"], self.expected.inverse().t, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(correction["R"]), 1.0)
        self.assertFalse(report["scale_applied"])

    def test_explicit_order_and_safety_limits(self):
        explicit = {"1": self.measurements["1"], "2": dict(points_m=self.other.tolist())}
        ordered = solve_rigid(explicit, "1", matching="ordered")
        self.assertLess(ordered["views"]["2"]["after_rms_mm"], 1e-8)
        with self.assertRaisesRegex(ValueError, "rotation .* exceeds"):
            solve_rigid(explicit, "1", matching="ordered", max_rotation_deg=0.2)
        with self.assertRaisesRegex(ValueError, "grid-center shift"):
            solve_rigid(explicit, "1", matching="ordered", max_shift_mm=0.1)
        explicit["2"]["points_m"] = (self.other * 1.4).tolist()
        with self.assertRaisesRegex(ValueError, "rigid correction"):
            solve_rigid(explicit, "1", matching="ordered", max_shift_mm=100)

    def test_limits_measure_shift_at_target_not_arbitrary_frame_origin(self):
        moved = {
            k: dict(points_m=(np.asarray(v["points_m"]) + [2, -3, 5]).tolist())
            for k, v in self.measurements.items()
        }
        report = solve_rigid(moved, "1")
        self.assertGreater(np.linalg.norm(report["transforms"]["2"]["t"]), 0.03)
        self.assertLess(np.linalg.norm(report["views"]["2"]["centroid_shift_m"]), 0.03)

    def test_old_settings_keep_translation_and_new_settings_are_validated(self):
        old = default_recipe()
        for field in ("mode", "matching", "max_rotation_deg"):
            old["steps"]["grid_alignment"].pop(field)
        self.assertEqual(validate_recipe(old)["steps"]["grid_alignment"]["mode"], "translation")
        for field, value in [
            ("mode", "scale"),
            ("matching", "guess"),
            ("max_rotation_deg", float("nan")),
            ("max_rotation_deg", 90),
        ]:
            recipe = deepcopy(old)
            recipe["steps"]["grid_alignment"][field] = value
            with self.assertRaises(ValueError):
                validate_recipe(recipe)


class GridPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.lab, cls.scene = seed_grid(cls.temporary.name, mixed=True)
        cls.wid = cls.scene["workspace_id"]
        cls.raw = load_raw(
            cls.lab.store.artifact(cls.scene["raw_manifest"]), cls.scene["raw_manifest_sha256"]
        )
        cls.recipe = default_recipe("raw")
        cls.recipe["steps"]["grid_alignment"].update(
            enabled=True,
            source_scene_id=cls.scene["id"],
            reference_camera_id="1",
            pixels={
                v["entry"]["camera_id"]: detect_grid(v["reference"].rgb) for v in cls.raw.views
            },
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_native_burst_fit_is_reversible_and_reference_is_exact(self):
        before = self.raw.points.copy()
        engine = RecipeEngine()
        aligned = engine.run(self.raw, self.recipe)
        report = aligned["report"]["grid_alignment"]
        np.testing.assert_array_equal(
            aligned["points"][self.raw.source_view == 0], before[self.raw.source_view == 0]
        )
        self.assertLess(report["views"]["2"]["after_rms_mm"], 1.5)
        self.assertGreater(np.linalg.norm(report["offsets_m"]["2"]), 0.002)
        shifted = self.raw.source_view == 1
        np.testing.assert_array_equal(
            aligned["points"][shifted],
            before[shifted] + np.asarray(report["offsets_m"]["2"], np.float32),
        )
        self.assertIn("scene_overlap_before", report)
        recipe = deepcopy(self.recipe)
        recipe["steps"]["grid_alignment"]["reference_camera_id"] = "2"
        swapped = engine.run(self.raw, recipe)
        np.testing.assert_array_equal(
            swapped["points"][self.raw.source_view == 1], before[self.raw.source_view == 1]
        )
        np.testing.assert_allclose(
            swapped["report"]["grid_alignment"]["offsets_m"]["1"],
            -np.array(report["offsets_m"]["2"]),
            atol=1e-9,
        )
        recipe["steps"]["grid_alignment"]["enabled"] = False
        np.testing.assert_array_equal(engine.run(self.raw, recipe)["points"], before)
        np.testing.assert_array_equal(self.raw.points, before)
        wrong = deepcopy(self.recipe["steps"]["grid_alignment"])
        wrong["source_scene_id"] = "other"
        with self.assertRaisesRegex(ValueError, "another capture"):
            align_raw(self.raw, wrong, Progress(), {})

    def test_rigid_preview_uses_one_transform_for_every_original_row(self):
        recipe = deepcopy(self.recipe)
        recipe["steps"]["grid_alignment"]["mode"] = "rigid"
        engine = RecipeEngine()
        result = engine.run(self.raw, recipe)
        report = result["report"]["grid_alignment"]
        self.assertGreater(report["views"]["2"]["rotation_deg"], 0.3)
        self.assertLess(
            report["views"]["2"]["after_rms_mm"], report["views"]["2"]["translation_only_rms_mm"]
        )
        correction = report["transforms"]["2"]
        rows = self.raw.source_view == 1
        expected = (
            RigidTransform(correction["R"], correction["t"])
            .apply(self.raw.points[rows])
            .astype(np.float32)
        )
        np.testing.assert_array_equal(result["points"][rows], expected)
        np.testing.assert_array_equal(result["points"][~rows], self.raw.points[~rows])
        recipe["steps"]["grid_alignment"]["enabled"] = False
        np.testing.assert_array_equal(engine.run(self.raw, recipe)["points"], self.raw.points)

    def test_saved_alignment_interpolation_masks_and_robot_export(self):
        for mode in ("translation", "rigid"):
            with self.subTest(mode=mode):
                self.check_saved_alignment(mode)

    def check_saved_alignment(self, mode):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        recipe = deepcopy(self.recipe)
        recipe["steps"]["grid_alignment"]["mode"] = mode
        recipe["steps"]["temporal_fusion"]["enabled"] = mode == "rigid"
        recipe["steps"]["upsample"].update(enabled=True, spacing_mm=1.0, max_added=100)
        preview = service.submit(self.wid, self.scene["id"], recipe, "grid-save")
        service.futures[preview["id"]].result(timeout=40)
        self.assertEqual(service.preview(self.wid, preview["id"])["status"], "complete")
        saved = service.save(self.wid, preview["id"], "Aligned scene")
        _, _, _, cloud, views, rows = read_session(self.lab.store.artifact(saved["session"]))
        self.assertTrue(cloud["is_generated"].any())
        masks = [np.ones(v["frame"].rgb.shape[:2], bool) for v in views]
        strict, _ = masks_to_points(cloud, views, rows, masks)
        self.assertTrue(strict.any())
        registration = dict(
            shared_frame_id=self.scene["shared_frame_id"],
            translation_m=[0.1, -0.2, 0.3],
            robot_frame="robot_base",
            robot_origin_id="robot-test",
            id="registration-test",
        )
        # Lab's export path translates both per-view and final clouds consistently.
        from unittest.mock import patch

        with patch.object(self.lab, "robot_registration", return_value=registration):
            exported = self.lab.export_robot(self.wid, saved["id"])
        _, _, _, robot, _, _ = read_session(self.lab.store.artifact(exported["session"]))
        np.testing.assert_allclose(
            robot["points"], cloud["points"] + np.array(registration["translation_m"]), atol=1e-6
        )
        preset = service.save_preset("Grid defaults " + mode, recipe, include_geometry=True)
        self.assertFalse(preset["recipe"]["steps"]["grid_alignment"]["enabled"])
        self.assertEqual(preset["recipe"]["steps"]["grid_alignment"]["pixels"], {})
        # A declared translation does not authorize arbitrary movement of points.
        arrays = dict(cloud)
        path = self.lab.store.artifact(saved["cloud"])
        original = path.read_bytes()
        try:
            with np.load(path, allow_pickle=False) as bundle:
                arrays = {k: bundle[k].copy() for k in bundle.files}
            arrays["points"][0] += 0.01
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "moved away"):
                read_session(self.lab.store.artifact(saved["session"]))
        finally:
            path.write_bytes(original)

    def test_grid_api_manual_detection_and_legacy_loading(self):
        app = create_app(self.temporary.name, self.lab.acquisition)
        self.addCleanup(app.extensions["jobs"].shutdown)
        self.addCleanup(app.extensions["processing"].shutdown)
        client = app.test_client()
        headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
        base = f'/api/workspaces/{self.wid}/processing/{self.scene["id"]}'
        settings = client.get(base)
        self.assertEqual(settings.status_code, 200, settings.json)
        self.assertEqual(len(settings.json["grid_views"]), 2)
        self.assertEqual(settings.json["grid_views"][1]["width"], 1920)
        image = client.get(settings.json["grid_views"][1]["image_url"])
        decoded = cv2.imdecode(np.frombuffer(image.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        np.testing.assert_array_equal(decoded, self.raw.views[1]["reference"].rgb)
        self.assertEqual(image.mimetype, "image/png")
        detected = client.post(base + "/grid-detect", json={}, headers=headers).json
        self.assertFalse(detected["errors"])
        pixel = detected["pixels"]["1"][0]
        refined = client.post(
            base + "/grid-refine", json=dict(camera_id="1", pixel=pixel), headers=headers
        )
        self.assertEqual(refined.status_code, 200)
        np.testing.assert_allclose(refined.json["pixel"], pixel)
        invalid = client.post(
            base + "/grid-refine", json=dict(camera_id="9", pixel=pixel), headers=headers
        )
        self.assertEqual(invalid.status_code, 400)
        invalid = client.post(
            base + "/grid-refine", json=dict(camera_id="1", pixel=[-1, 0]), headers=headers
        )
        self.assertEqual(invalid.status_code, 400)
