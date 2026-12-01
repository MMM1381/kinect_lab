"""Mixed Kinect generations through the same acquisition, geometry and web services."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from kinect_pipeline import capture_backend
from kinect_pipeline.acquisition import NativeAcquisition
from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.storage import (
    Frame,
    V2_CAMERA_FRAME,
    V2_MAPPINGS,
    import_capture,
    load_frame,
    save_frame,
)
from kinect_pipeline.calibration import sample_centers, detect_square_center
from kinect_pipeline.quality import assess
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.processing import RecipeEngine, default_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.object_cloud import read_session, masks_to_points
from kinect_pipeline.shared_calibration import grid_points
from kinect_pipeline.webapp import create_app


def v2_frame(timestamp=0, windows=False):
    y, x = np.indices((424, 512))
    depth = np.full((424, 512), 1000 if windows else 1000.25, np.uint16 if windows else np.float32)
    xyz = (
        np.stack(((x + 0.5 - 256) / 365, -(y + 0.5 - 212) / 365, np.ones_like(x)), axis=-1)
        * (depth / 1000)[..., None]
    )
    rgb = np.full((1080, 1920, 3), [40, 120, 190], np.uint8)
    uv = np.stack((x * 3 + 150, y * 2 + 50), axis=-1).astype(np.int32)
    backend = "windows-sdk2" if windows else "libfreenect2"
    meta = dict(
        sensor_type="kinect_v2",
        camera_frame=V2_CAMERA_FRAME,
        backend=backend,
        mapping=V2_MAPPINGS[backend],
        depth_format="uint16_mm" if windows else "float32_mm_rectified",
        depth_units="mm",
        sensor_id=backend + ":test-v2",
        pose_id="mount-v2",
        capture_id="capture-v2",
        frame_id=str(timestamp),
        depth_timestamp_ms=timestamp,
        color_timestamp_ms=timestamp + 2,
        near_mode=False,
        depth_intrinsics=dict(fx=365, fy=365, cx=256, cy=212),
    )
    return Frame(rgb, depth, xyz.astype(np.float32), uv, meta, None if windows else depth.copy())


class KinectV2Tests(unittest.TestCase):
    def test_native_dimensions_depth_precision_and_axis_validation(self):
        for windows in (False, True):
            f = v2_frame(windows=windows)
            f.validate()
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / "frame.npz"
                save_frame(path, f)
                loaded = load_frame(path)
                self.assertEqual(loaded.rgb.shape, (1080, 1920, 3))
                np.testing.assert_array_equal(loaded.depth_mm, f.depth_mm)
                if not windows:
                    self.assertIn("native_depth_mm", loaded.metadata["array_sha256"])
                loaded.xyz_m[..., 1] *= -1
                with self.assertRaisesRegex(ValueError, "ray convention"):
                    loaded.validate()
        for attr, value in [
            ("depth_mm", np.zeros((480, 640), np.float32)),
            ("rgb", np.zeros((424, 512, 3), np.uint8)),
            ("native_depth_mm", None),
        ]:
            f = v2_frame()
            setattr(f, attr, value)
            with self.assertRaises(ValueError):
                f.validate()
        f = v2_frame()
        f.metadata["mapping"] = "SDK_1.8_per_frame"
        with self.assertRaises(ValueError):
            f.validate()

    def test_import_preserves_fractional_and_original_depth_and_rejects_corruption(self):
        for windows in (False, True):
            with tempfile.TemporaryDirectory() as root:
                root = Path(root) / "capture"
                root.mkdir()
                f = v2_frame(windows=windows)
                manifest = dict(
                    f.metadata,
                    schema_version=4,
                    width=512,
                    height=424,
                    color_width=1920,
                    color_height=1080,
                    pairs=[],
                )
                for i in range(3):
                    f = v2_frame(i * 33, windows)
                    folder = root / f"pair_{i}"
                    folder.mkdir()
                    np.concatenate(
                        (f.rgb[..., ::-1], np.full((1080, 1920, 1), 255, np.uint8)), axis=2
                    ).tofile(folder / "color_bgra.raw")
                    f.depth_mm.tofile(folder / "depth_mm.raw")
                    f.xyz_m.tofile(folder / "xyz_m.raw")
                    f.color_uv.tofile(folder / "depth_to_color.raw")
                    if not windows:
                        f.native_depth_mm[0, 0] = np.nan
                        f.native_depth_mm.tofile(folder / "native_depth_mm.raw")
                    manifest["pairs"].append(
                        dict(
                            directory=folder.name,
                            color_timestamp_ms=i * 33 + 2,
                            depth_timestamp_ms=i * 33,
                            near_mode=False,
                        )
                    )
                (root / "capture.json").write_text(json.dumps(manifest))
                paths = import_capture(root, "mount-v2")
                saved = load_frame(paths[1])
                self.assertEqual(saved.depth_mm[1, 1], 1000 if windows else 1000.25)
                if not windows:
                    self.assertTrue(np.isnan(saved.native_depth_mm[0, 0]))
                self.assertEqual(import_capture(root, "mount-v2"), paths)
                (root / "pair_0/depth_to_color.raw").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "byte count"):
                    import_capture(root, "mount-v2")

    def test_auto_discovery_keeps_backend_and_rejects_wrong_slot_model(self):
        def listing(args, **kwargs):
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=(
                    'Available sensors: 1\n0 "libfreenect2:serial-v2"\n'
                    if str(args[0]) == "capture_v2"
                    else "Available sensors: 0\n"
                ),
            )

        with tempfile.TemporaryDirectory() as root, patch.object(
            capture_backend.platform, "system", return_value="Linux"
        ), patch(
            "kinect_pipeline.acquisition.capture_executable",
            side_effect=lambda backend: Path(
                "capture_v2" if backend == "libfreenect2" else "capture"
            ),
        ), patch(
            "kinect_pipeline.acquisition.subprocess.run", side_effect=listing
        ):
            native = NativeAcquisition(root)
            d = native.devices()[0]
            self.assertEqual(d["backend"], "libfreenect2")
            self.assertEqual(d["sensor_type"], "kinect_v2")
            context = dict(
                camera_id="1",
                workspace=dict(
                    cameras={"1": dict(id="1", sensor_id=None, sensor_type="kinect_v1")}
                ),
            )
            with patch.object(native, "_run") as run, self.assertRaisesRegex(
                ValueError, "sensor type"
            ):
                native.capture(Path(root) / "wrong", "mount", 3, context=context)
            run.assert_not_called()
        for system, expected in [("Linux", "libfreenect2"), ("Windows", "windows-sdk2")]:
            with patch.object(capture_backend.platform, "system", return_value=system):
                self.assertEqual(capture_backend.selected_backend(sensor="kinect_v2"), expected)

    def test_high_resolution_color_mapping_and_depth_patch_sampling(self):
        f = v2_frame()
        burst = [v2_frame(i * 33) for i in range(3)]
        accepted, geometry, report = assess(f, burst)
        self.assertGreater(accepted.sum(), 200000)
        # A high-resolution click far beyond the old 640x480 image boundary.
        xyz, details = sample_centers(f, geometry, [[1101, 650]])
        self.assertGreater(details[0]["plane_support"], 12)
        self.assertAlmostEqual(xyz[0, 2], 1.00025, places=6)
        rgb = np.full((1080, 1920, 3), 255, np.uint8)
        rgb[550:630, 1010:1090] = 0
        np.testing.assert_allclose(detect_square_center(rgb, [1050, 590]), [1049.5, 589.5], atol=1)

    def test_auto_supports_single_generation_installations(self):
        for installed in ("libfreenect", "libfreenect2"):

            def executable(backend):
                if backend != installed:
                    raise ValueError("Adapter not built")
                return Path("capture")

            identity = "serial-v1" if installed == "libfreenect" else '"libfreenect2:serial-v2"'
            with tempfile.TemporaryDirectory() as root, patch.object(
                capture_backend.platform, "system", return_value="Linux"
            ), patch(
                "kinect_pipeline.acquisition.capture_executable", side_effect=executable
            ), patch(
                "kinect_pipeline.acquisition.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout="Available sensors: 1\n0 " + identity + "\n"
                ),
            ):
                self.assertEqual(NativeAcquisition(root).devices()[0]["backend"], installed)

    def test_unassigned_capture_requires_selection_across_sensor_generations(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            capture_backend.platform, "system", return_value="Linux"
        ), patch(
            "kinect_pipeline.acquisition.capture_executable", return_value=Path("capture")
        ), patch(
            "kinect_pipeline.acquisition.subprocess.run",
            return_value=subprocess.CompletedProcess(
                [], 0, stdout='Available sensors: 1\n0 "sensor"\n'
            ),
        ):
            native = NativeAcquisition(root)
            self.assertEqual(len(native.devices()), 2)
            with patch.object(native, "_run") as run, self.assertRaisesRegex(
                ValueError, "Choose a sensor"
            ):
                native.capture(Path(root) / "capture", "mount", 3)
            run.assert_not_called()


class MixedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.acquisition = SimulatedAcquisition()
        cls.lab = Lab(cls.tmp.name, cls.acquisition, run_id="mixed-run")
        cls.w = cls.lab.create_workspace("Mixed sensor bench", 2)
        cls.wid = cls.w["id"]
        cls.lab.configure_camera(cls.wid, "2", "kinect_v2")
        cls.operation = cls.lab.begin_round(cls.wid, "setup", axes_confirmed=True)
        cls.profiles = {}
        for camera in ("1", "2"):
            cls.acquisition.connect(camera)
            capture = cls.lab.capture(
                cls.wid,
                camera,
                "grid",
                round_id=cls.operation["id"],
                stationary_confirmed=True,
                pairs=3,
            )
            frame = load_frame(cls.lab.store.artifact(capture["frame"]))
            ci = frame.metadata["color_intrinsics"]
            p = cls.acquisition.pose(camera).inverse().apply(grid_points([0.057, 0.057]))
            pixels = np.column_stack(
                (p[:, 0] / p[:, 2] * ci["fx"] + ci["cx"], -p[:, 1] / p[:, 2] * ci["fy"] + ci["cy"])
            ).tolist()
            observation = cls.lab.observe_grid(cls.wid, cls.operation["id"], capture["id"], pixels)
            profile = cls.lab.fit_camera(cls.wid, observation["id"])
            if not profile["report"]["numerical_checks_passed"]:
                raise AssertionError(profile["report"])
            cls.lab.activate_calibration(cls.wid, profile["id"])
            cls.profiles[camera] = profile
        cls.lab.close_round(cls.wid, cls.operation["id"])
        scene = cls.lab.begin_scene(cls.wid, "Mixed raw scene", ["1", "2"])
        for camera in ("1", "2"):
            cls.acquisition.connect(camera)
            cls.lab.capture(
                cls.wid, camera, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3
            )
        cls.scene = cls.lab.finish_scene(cls.wid, scene["id"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mixed_raw_processing_and_native_mask_provenance(self):
        raw = load_raw(
            self.lab.store.artifact(self.scene["raw_manifest"]), self.scene["raw_manifest_sha256"]
        )
        self.assertEqual(
            [v["reference"].rgb.shape[:2] for v in raw.views], [(480, 640), (1080, 1920)]
        )
        engine = RecipeEngine()
        recipe = default_recipe("balanced")
        recipe["steps"]["voxel"]["enabled"] = False
        recipe["steps"]["upsample"].update(enabled=True, max_added=500)
        result = engine.run(raw, recipe)
        self.assertGreater(result["is_generated"].sum(), 0)
        # Retained measurements and generated parent provenance still validate in
        # a saved mixed-resolution session, object selection and robot export.
        service = ProcessingService(self.lab)
        try:
            preview = service.submit(self.wid, self.scene["id"], recipe, "mixed-editor")
            import time

            deadline = time.monotonic() + 20
            while service.preview(self.wid, preview["id"])["status"] in ("queued", "running"):
                if time.monotonic() > deadline:
                    raise AssertionError("Preview timed out")
                time.sleep(0.05)
            saved = service.save(self.wid, preview["id"], "Mixed processed")
            _, _, _, base, views, rows = read_session(self.lab.store.artifact(saved["session"]))
            masks = [np.ones(v["frame"].rgb.shape[:2], bool) for v in views]
            strict, _ = masks_to_points(base, views, rows, masks, 0, 0)
            self.assertTrue(strict.any())
            self.assertEqual(len(views), 2)
        finally:
            service.shutdown()

    def test_robot_priority_fallback_and_persistence(self):
        self.assertEqual(self.lab.robot_camera_candidates(self.wid), ["2", "1"])
        restored = Lab(self.tmp.name, self.acquisition, run_id="another-visit")
        self.assertEqual(restored.robot_camera_candidates(self.wid), [])
        restored.confirm_mounts(self.wid)
        self.assertEqual(restored.robot_camera_candidates(self.wid), ["2", "1"])
        w = restored.workspace(self.wid)
        self.assertEqual(w["cameras"]["2"]["sensor_type"], "kinect_v2")
        # Restore current test-run mounting confirmation for independent tests.
        self.lab.confirm_mounts(self.wid)
        changed = self.lab.workspace(self.wid)
        changed["cameras"]["2"]["status"] = "moved"
        self.lab.store.save("workspace", changed, replace=True)
        try:
            self.assertEqual(self.lab.robot_camera_candidates(self.wid), ["1"])
        finally:
            changed["cameras"]["2"]["status"] = "ready"
            self.lab.store.save("workspace", changed, replace=True)

    def test_web_sensor_settings_and_full_resolution_selection(self):
        app = create_app(self.tmp.name, self.acquisition)
        client = app.test_client()
        try:
            api = client.get("/api/state?workspace=" + self.wid).json
            self.assertEqual(len(api["sensor_types"]), 2)
            capture = next(c for c in api["captures"] if c["camera_id"] == "2")
            self.assertEqual(capture["rgb_size"], [1920, 1080])
            response = client.post(
                "/api/workspaces/" + self.wid + "/selection",
                json=dict(capture_id=capture["id"], pixels=[[1100, 600]]),
                headers={"X-Lab-Token": app.config["LAB_TOKEN"]},
            )
            self.assertEqual(response.status_code, 200, response.json)
            response = client.post(
                "/api/workspaces/" + self.wid + "/selection",
                json=dict(capture_id=capture["id"], pixels=[[1920, 600]]),
                headers={"X-Lab-Token": app.config["LAB_TOKEN"]},
            )
            self.assertEqual(response.status_code, 400)
        finally:
            app.extensions["processing"].shutdown()
            app.extensions["jobs"].shutdown()

    def test_replacing_last_calibrated_slot_creates_new_shared_frame(self):
        lab = Lab(Path(self.tmp.name) / "last-calibrated", self.acquisition)
        workspace = lab.create_workspace("One surviving camera", 1)
        workspace["cameras"]["1"]["calibration_id"] = "previous-calibration"
        lab.store.save("workspace", workspace, replace=True)
        changed = lab.configure_camera(workspace["id"], "1", "kinect_v2")
        self.assertNotEqual(changed["shared_frame"]["id"], workspace["shared_frame"]["id"])
        self.assertFalse(changed["shared_frame"]["axes_confirmed"])
        # A fresh setup is safe now, since its frame ID cannot label old clouds.
        lab.begin_round(workspace["id"], "setup", axes_confirmed=True)

    def test_sensor_replacement_resets_only_slot_and_preserves_saved_scene(self):
        # Independent workspace so other tests continue using the mixed profile.
        lab = Lab(Path(self.tmp.name) / "replacement", self.acquisition)
        w = lab.create_workspace("Replace one sensor", 2)
        wid = w["id"]
        operation = lab.begin_round(wid, "setup", axes_confirmed=True)
        before = w["cameras"]["1"]["mount_id"]
        old = w["cameras"]["2"]["mount_id"]
        changed = lab.configure_camera(wid, "2", "kinect_v2")
        self.assertEqual(changed["cameras"]["1"]["mount_id"], before)
        self.assertNotEqual(changed["cameras"]["2"]["mount_id"], old)
        self.assertEqual(lab.owned("round", operation["id"], wid)["status"], "closed")
        same = lab.configure_camera(wid, "2", "kinect_v2")
        self.assertEqual(same["cameras"]["2"]["mount_id"], changed["cameras"]["2"]["mount_id"])
        with self.assertRaises(ValueError):
            lab.configure_camera(wid, "2", "azure_kinect")
        # Current and old archived scenes remain independent of live settings.
        read_session(self.lab.store.artifact(self.scene["session"]))


if __name__ == "__main__":
    unittest.main()
