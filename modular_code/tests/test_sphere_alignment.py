"""Partial-sphere estimation, scene-local shifts, and immutable source provenance."""

from copy import deepcopy
from pathlib import Path
import json, tempfile, unittest
from unittest.mock import patch
import cv2
import numpy as np
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.sphere_alignment import fit_sphere, solve_translations, detect_ball
from kinect_pipeline.processing import RecipeEngine, default_recipe, validate_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.object_cloud import read_session, masks_to_points
from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.storage import load_frame, save_frame
from test_lab import demo_pixels


class BallAcquisition(SimulatedAcquisition):
    """Render a sphere with physically consistent native RGB/depth rays."""

    def capture(
        self, directory, pose_id, pairs, expected_sensor_id=None, context=None, progress=None
    ):
        result = super().capture(directory, pose_id, pairs, expected_sensor_id, context, progress)
        if context["purpose"] == "scene":
            pose = self.pose(context["camera_id"])
            center = pose.inverse().apply([0.16, 0.14, -0.07])
            radius = 0.033
            for path in Path(directory).glob("pair_*/frame.npz"):
                frame = load_frame(path)
                yy, xx = np.indices(frame.depth_mm.shape)
                rays = np.stack(((xx - 320) / 625, -(yy - 240) / 625, np.ones_like(xx)), axis=-1)
                a = (rays * rays).sum(axis=2)
                b = (rays * center).sum(axis=2)
                c = center @ center - radius**2
                discriminant = b * b - a * c
                distance = (b - np.sqrt(np.maximum(discriminant, 0))) / a
                visible = (
                    (discriminant > 0)
                    & (distance > 0)
                    & ((frame.depth_mm == 0) | (distance < frame.depth_mm / 1000))
                )
                frame.depth_mm[visible] = np.rint(distance[visible] * 1000).astype(np.uint16)
                frame.xyz_m = (rays * (frame.depth_mm / 1000)[..., None]).astype(np.float32)
                frame.rgb[visible] = [185, 230, 40]
                save_frame(path, frame)
                cv2.imwrite(str(path.parent / "rgb.png"), frame.rgb[..., ::-1])
        return result


def seed_sphere(root):
    acquisition = BallAcquisition()
    lab = Lab(root, acquisition, run_id="sphere-tests")
    w = lab.create_workspace("Sphere bench", 2)
    wid = w["id"]
    operation = lab.begin_round(wid, "setup", axes_confirmed=True)
    for camera in ["1", "2"]:
        acquisition.connect(camera)
        capture = lab.capture(
            wid, camera, "grid", round_id=operation["id"], stationary_confirmed=True, pairs=3
        )
        observation = lab.observe_grid(
            wid, operation["id"], capture["id"], demo_pixels(acquisition, w, camera)
        )
        lab.activate_calibration(wid, lab.fit_camera(wid, observation["id"])["id"])
    scene = lab.begin_scene(wid, "Ball scene", ["1", "2"])
    for camera in ["1", "2"]:
        acquisition.connect(camera)
        lab.capture(wid, camera, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3)
    return lab, lab.finish_scene(wid, scene["id"])


class SphereFitTests(unittest.TestCase):
    def test_yellow_tennis_ball_can_be_detected_for_native_selection(self):
        image = np.full((120, 160, 3), 25, np.uint8)
        yellow = cv2.cvtColor(np.array([[[20, 220, 240]]], np.uint8), cv2.COLOR_HSV2RGB)[0, 0]
        cv2.circle(image, (80, 60), 18, tuple(map(int, yellow)), -1)
        x0, y0, x1, y1 = detect_ball(image)
        self.assertLess(x0, 63)
        self.assertGreater(x1, 97)
        self.assertLess(y0, 43)
        self.assertGreater(y1, 77)

    def setUp(self):
        self.settings = default_recipe()["steps"]["sphere_alignment"]
        rng = np.random.default_rng(4)
        theta = rng.uniform(0.05, 1.25, 1600)
        phi = rng.uniform(0, 2 * np.pi, 1600)
        self.center = np.array([0.1, -0.2, 1.2])
        self.radius = 0.033
        directions = np.column_stack(
            (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), -np.cos(theta))
        )
        self.points = (
            self.center + self.radius * directions + rng.normal(0, 0.00015, directions.shape)
        )
        self.uv = directions[:, :2] * 30 + 100

    def test_partial_cap_recovers_center_and_optional_measured_radius(self):
        for radius in [0.0, 33.0]:
            result = fit_sphere(self.points, self.uv, dict(self.settings, radius_mm=radius))
            self.assertLess(np.linalg.norm(np.array(result["center_m"]) - self.center), 0.0005)
            self.assertAlmostEqual(result["radius_mm"], 33.0, delta=0.5)
            self.assertLess(result["held_out_center_shift_max_mm"], 0.5)

    def test_flat_small_and_poorly_constrained_selections_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            fit_sphere(self.points[:5], self.uv[:5], self.settings)
        flat = self.points.copy()
        flat[:, 2] = 1.0
        with self.assertRaisesRegex(ValueError, "flat|degenerate"):
            fit_sphere(flat, self.uv, self.settings)
        with self.assertRaisesRegex(ValueError, "center reliably"):
            fit_sphere(self.points, self.uv, dict(self.settings, max_condition=5.0))

    def test_translation_reference_swap_and_wrong_ball_size(self):
        a = dict(center_m=[0.1, 0.2, 0.3], radius_mm=33.0)
        b = dict(center_m=[0.108, 0.196, 0.31], radius_mm=33.5)
        first = solve_translations({"1": a, "2": b}, "1")
        second = solve_translations({"1": a, "2": b}, "2")
        np.testing.assert_allclose(first["offsets_m"]["2"], [-0.008, 0.004, -0.01])
        np.testing.assert_allclose(second["offsets_m"]["1"], -np.array(first["offsets_m"]["2"]))
        np.testing.assert_array_equal(first["offsets_m"]["1"], [0, 0, 0])
        self.assertFalse(first["rotation_applied"])
        with self.assertRaisesRegex(ValueError, "translation exceeds"):
            solve_translations({"1": a, "2": b}, "1", max_shift_mm=1.0)
        with self.assertRaisesRegex(ValueError, "sizes disagree"):
            solve_translations({"1": a, "2": dict(b, radius_mm=45.0)}, "1")

    def test_detection_is_resolution_independent_and_legacy_recipes_stay_off(self):
        for scale in [1, 3]:
            rgb = np.full((480 * scale, 640 * scale, 3), 230, np.uint8)
            cv2.circle(rgb, (300 * scale, 200 * scale), 20 * scale, (185, 230, 40), -1)
            box = detect_ball(rgb)
            self.assertTrue(box[0] < 300 * scale < box[2])
        old = default_recipe()
        del old["steps"]["sphere_alignment"]
        self.assertFalse(validate_recipe(old)["steps"]["sphere_alignment"]["enabled"])
        recipe = default_recipe()
        recipe["steps"]["sphere_alignment"]["enabled"] = True
        recipe["steps"]["grid_alignment"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "cannot be stacked"):
            validate_recipe(recipe)


class SpherePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.lab, cls.scene = seed_sphere(cls.temporary.name)
        cls.wid = cls.scene["workspace_id"]
        cls.raw = load_raw(
            cls.lab.store.artifact(cls.scene["raw_manifest"]), cls.scene["raw_manifest_sha256"]
        )
        cls.recipe = default_recipe("balanced")
        cls.recipe["steps"]["voxel"]["enabled"] = False
        cls.recipe["steps"]["sphere_alignment"].update(
            enabled=True,
            source_scene_id=cls.scene["id"],
            reference_camera_id="1",
            boxes={v["entry"]["camera_id"]: detect_ball(v["reference"].rgb) for v in cls.raw.views},
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_reference_exact_reversible_and_capture_bound(self):
        engine = RecipeEngine()
        result = engine.run(self.raw, self.recipe)
        baseline = deepcopy(self.recipe)
        baseline["steps"]["sphere_alignment"]["enabled"] = False
        off = engine.run(self.raw, baseline)
        reference = result["source_view"] == 0
        np.testing.assert_array_equal(result["points"][reference], off["points"][reference])
        for camera in ["1", "2"]:
            shift = np.array(result["report"]["sphere_alignment"]["offsets_m"][camera], np.float32)
            ids = result["source_view"] == int(camera) - 1
            np.testing.assert_array_equal(result["points"][ids], off["points"][ids] + shift)
        wrong = deepcopy(self.recipe)
        wrong["steps"]["sphere_alignment"]["source_scene_id"] = "other"
        with self.assertRaisesRegex(ValueError, "another capture"):
            engine.run(self.raw, wrong)

    def test_temporal_interpolation_presets_saved_sources_and_robot_export(self):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        recipe = deepcopy(self.recipe)
        recipe["steps"]["temporal_fusion"]["enabled"] = True
        recipe["steps"]["upsample"].update(enabled=True, max_added=100, spacing_mm=1.0)
        job = service.submit(self.wid, self.scene["id"], recipe, "sphere-export")
        service.futures[job["id"]].result(timeout=40)
        preview = service.preview(self.wid, job["id"])
        self.assertEqual(preview["status"], "complete", preview.get("error"))
        saved = service.save(self.wid, job["id"], "Sphere-aligned surface")
        _, _, _, cloud, views, rows = read_session(self.lab.store.artifact(saved["session"]))
        self.assertTrue(cloud["is_generated"].any())
        self.assertTrue(cloud["is_temporal"].any())
        self.assertTrue(
            masks_to_points(
                cloud, views, rows, [np.ones(v["frame"].rgb.shape[:2], bool) for v in views]
            )[0].any()
        )
        preset = service.save_preset("Sphere limits", recipe, include_geometry=True)
        self.assertFalse(preset["recipe"]["steps"]["sphere_alignment"]["enabled"])
        self.assertEqual(preset["recipe"]["steps"]["sphere_alignment"]["boxes"], {})
        registration = dict(
            shared_frame_id=self.scene["shared_frame_id"],
            translation_m=[0.1, -0.2, 0.3],
            robot_frame="robot_base",
            robot_origin_id="sphere-robot",
            id="sphere-registration",
        )
        with patch.object(self.lab, "robot_registration", return_value=registration):
            exported = self.lab.export_robot(self.wid, saved["id"])
        _, _, _, robot, _, _ = read_session(self.lab.store.artifact(exported["session"]))
        np.testing.assert_allclose(
            robot["points"], cloud["points"] + registration["translation_m"], atol=1e-6
        )
        path = self.lab.store.artifact(saved["cloud"])
        original = path.read_bytes()
        try:
            with np.load(path, allow_pickle=False) as b:
                arrays = {k: b[k].copy() for k in b.files}
            meta = json.loads(str(arrays["metadata"]))
            meta["sphere_alignment"]["measurements"]["2"]["center_m"][0] += 0.01
            arrays["metadata"] = json.dumps(meta)
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "fitted centers"):
                read_session(self.lab.store.artifact(saved["session"]))
        finally:
            path.write_bytes(original)
