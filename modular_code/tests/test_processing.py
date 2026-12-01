"""Raw preservation, reversible filters, interpolation provenance, and editor persistence."""

from copy import copy, deepcopy
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.raw_scene import load_raw, measured_grid
from kinect_pipeline.processing import RecipeEngine, default_recipe, validate_recipe, polygon_mask, outlier_keep_mask
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.quality import assess, quality_profile
from kinect_pipeline.webapp import create_app
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.lab_extras import Extras
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.segmentation.selection import rows_in_mask
from test_lab import demo_pixels


class ProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.acquisition = SimulatedAcquisition()
        cls.lab = Lab(cls.temporary.name, cls.acquisition, run_id="capture-run")
        cls.workspace = cls.lab.create_workspace("Processing bench", 2)
        cls.wid = cls.workspace["id"]
        operation = cls.lab.begin_round(cls.wid, "setup", axes_confirmed=True)
        for camera in ("1", "2"):
            cls.acquisition.connect(camera)
            capture = cls.lab.capture(
                cls.wid,
                camera,
                "grid",
                round_id=operation["id"],
                stationary_confirmed=True,
                pairs=3,
            )
            observation = cls.lab.observe_grid(
                cls.wid,
                operation["id"],
                capture["id"],
                demo_pixels(cls.acquisition, cls.workspace, camera),
            )
            calibration = cls.lab.fit_camera(cls.wid, observation["id"])
            cls.lab.activate_calibration(cls.wid, calibration["id"])
        scene = cls.lab.begin_scene(cls.wid, "Raw blocks", ["1", "2"])
        for camera in ("1", "2"):
            cls.acquisition.connect(camera)
            cls.lab.capture(
                cls.wid, camera, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3
            )
        cls.scene = cls.lab.finish_scene(cls.wid, scene["id"])
        cls.raw = load_raw(
            cls.lab.store.artifact(cls.scene["raw_manifest"]), cls.scene["raw_manifest_sha256"]
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.engine = RecipeEngine()

    def test_raw_archive_has_every_measurement_and_complete_bursts(self):
        self.assertEqual(
            len(self.raw.points),
            sum(int(measured_grid(v["reference"]).sum()) for v in self.raw.views),
        )
        self.assertEqual(self.scene["scene_kind"], "raw")
        self.assertTrue(all(len(v["entry"]["burst"]) == 3 for v in self.raw.views))
        _, _, _, base, _, _ = read_session(self.lab.store.artifact(self.scene["session"]))
        self.assertFalse(base["meta"]["preprocessing_applied"])
        self.assertIsNone(base["meta"]["voxel_m"])
        result = self.engine.run(self.raw, default_recipe("raw"))
        np.testing.assert_array_equal(result["points"], self.raw.points)
        self.assertEqual(result["report"]["generated_points"], 0)
        before = self.scene["raw_manifest"]
        self.assertEqual(self.lab.finish_scene(self.wid, self.scene["id"])["raw_manifest"], before)

    def test_current_balanced_matches_existing_per_view_quality_policy(self):
        recipe = default_recipe("balanced")
        recipe["steps"]["voxel"]["enabled"] = False
        result = self.engine.run(self.raw, recipe)
        expected = []
        for view in self.raw.views:
            accepted, _, _ = assess(view["reference"], view["burst"], quality_profile("balanced"))
            expected.extend(
                (
                    view["entry"]["raw_offset"]
                    + np.flatnonzero(accepted[view["arrays"]["accepted_depth_mask"]])
                ).tolist()
            )
        np.testing.assert_array_equal(result["source_raw_indices"], expected)

    def test_voxel_toggle_restores_the_complete_source_and_never_moves_points(self):
        recipe = default_recipe("raw")
        recipe["steps"]["voxel"].update(enabled=True, size_mm=6.0)
        reduced = self.engine.run(self.raw, recipe)
        self.assertLess(len(reduced["points"]), len(self.raw.points))
        np.testing.assert_array_equal(
            reduced["points"], self.raw.points[reduced["source_raw_indices"]]
        )
        full = self.engine.run(self.raw, default_recipe("raw"))
        np.testing.assert_array_equal(full["points"], self.raw.points)

    def test_polygon_is_an_inclusive_prism_and_rejects_crossed_edges(self):
        step = dict(
            plane="xy",
            vertices=[[0, 0], [1, 0], [1, 1], [0, 1]],
            min_m=-0.1,
            max_m=0.1,
            invert=False,
        )
        points = np.array([[0, 0, 0], [0.5, 0.5, 0], [1, 0.5, 0], [0.5, 0.5, 0.2], [-0.1, 0, 0]])
        np.testing.assert_array_equal(polygon_mask(points, step), [True, True, True, False, False])
        recipe = default_recipe("raw")
        recipe["steps"]["polygon"].update(step, enabled=True)
        recipe["steps"]["polygon"]["vertices"] = [[0, 0], [1, 1], [0, 1], [1, 0]]
        with self.assertRaises(ValueError):
            validate_recipe(recipe)
        recipe["steps"]["polygon"]["vertices"] = step["vertices"]
        recipe["spatial_frame_id"] = "another-frame"
        with self.assertRaisesRegex(ValueError, "another shared frame"):
            validate_recipe(recipe, self.raw.frame_id)

    def test_color_and_xyz_filters_compose_and_are_reversible(self):
        recipe = default_recipe("raw")
        recipe["steps"]["color"].update(enabled=True, rgb=[32, 132, 153], tolerance=5.0)
        recipe["steps"]["box"].update(
            enabled=True, min_m=[-0.1, -0.1, 0.03], max_m=[0.2, 0.2, 0.12]
        )
        result = self.engine.run(self.raw, recipe)
        self.assertGreater(len(result["points"]), 100)
        self.assertTrue(
            np.all(np.linalg.norm(result["colors"].astype(float) - [32, 132, 153], axis=1) < 1)
        )
        self.assertTrue(np.all(result["points"][:, 2] >= 0.03))
        recipe["steps"]["color"]["enabled"] = False
        recipe["steps"]["box"]["enabled"] = False
        np.testing.assert_array_equal(self.engine.run(self.raw, recipe)["points"], self.raw.points)

    def test_picked_plane_and_both_outlier_methods_remove_the_intended_points(self):
        recipe = default_recipe("raw")
        recipe["steps"]["plane"].update(
            enabled=True,
            mode="picked",
            points=[[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]],
            tolerance_mm=2.0,
        )
        result = self.engine.run(self.raw, recipe)
        self.assertGreater(len(result["points"]), 100)
        self.assertTrue(np.all(np.abs(result["points"][:, 2]) > 0.002))
        recipe["steps"]["plane"]["mode"] = "dominant"
        automatic = self.engine.run(self.raw, recipe)
        self.assertGreater(len(automatic["points"]), 100)
        self.assertTrue(np.all(automatic["points"][:, 2] > 0.03))
        modified = copy(self.raw)
        modified.points = self.raw.points.copy()
        modified.points[0] = [100, 100, 100]
        for method in ("radius", "statistical"):
            recipe = default_recipe("raw")
            recipe["steps"]["outliers"].update(enabled=True, method=method)
            filtered = self.engine.run(modified, recipe)
            self.assertNotIn(0, filtered["source_raw_indices"])
            self.assertGreater(len(filtered["points"]), 1000)

    def test_outliers_use_the_object_mask_for_both_methods(self):
        raw = copy(self.raw)
        raw.points = np.array([
            [0, 0, 1], [.001, 0, 1], [.002, 0, 1], [.003, 0, 1],
            [.100, 0, 1], [.100, .001, 1], [.101, .001, 1], [.102, .001, 1],
        ], dtype=np.float32)
        raw.colors = np.arange(24, dtype=np.uint8).reshape(8, 3)
        raw.source_rows = np.arange(8)
        raw.source_view = np.zeros(8, int)
        recipe = default_recipe("raw")
        all_rows = np.ones(8, bool)
        object_report = {"views": [{"instances": 1}]}
        with (
            patch("kinect_pipeline.processing.quality_selection", return_value=(all_rows, all_rows)),
            patch("kinect_pipeline.processing.scene_overlap", return_value=[]),
            patch("kinect_pipeline.segmentation.selection.select_object") as select_object,
        ):
            for method in ("radius", "statistical"):
                with self.subTest(method=method):
                    recipe["steps"]["object_selection"].update(enabled=False, prompt="object")
                    recipe["steps"]["outliers"].update(
                        enabled=True, method=method, radius_mm=5, min_neighbors=2,
                        neighbors=2, std_ratio=1,
                    )
                    scene = self.engine.run(raw, recipe)
                    self.assertIn(4, scene["source_raw_indices"])
                    recipe["steps"]["object_selection"]["enabled"] = True
                    select_object.return_value = np.arange(8) < 5, object_report
                    isolated = self.engine.run(raw, recipe)
                    np.testing.assert_array_equal(isolated["source_raw_indices"], np.arange(4))
                    np.testing.assert_array_equal(isolated["colors"], raw.colors[:4])
                    self.assertEqual(isolated["report"]["measured_points"], 4)
                    self.assertEqual(isolated["report"]["stages"][-2:], [
                        {"step": "object_selection", "points": 5},
                        {"step": "outliers", "points": 4},
                    ])
                    for count in (0, 2):
                        select_object.return_value = np.arange(8) < count, object_report
                        empty = self.engine.run(raw, recipe)
                        self.assertEqual(len(empty["points"]), 0)
                        self.assertEqual(empty["report"]["stages"][-1], {"step": "outliers", "points": 0})

    def test_final_outliers_keep_interpolated_support_and_ignore_cropped_support(self):
        raw = SimpleNamespace(
            points=np.array([[0, 0, 1], [.030, 0, 1]], dtype=np.float32),
            colors=np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8),
            source_rows=np.array([10, 20]),
            source_view=np.array([0, 0]),
            views=self.raw.views[:1],
            frame_id=self.raw.frame_id,
        )
        recipe = default_recipe("raw")
        recipe["steps"]["polygon"].update(
            enabled=True, invert=True, min_m=0, max_m=2,
            vertices=[[.025, -.01], [.029, -.01], [.029, .01], [.025, .01]],
        )
        recipe["steps"]["voxel"].update(enabled=True, size_mm=1)
        recipe["steps"]["upsample"]["enabled"] = True
        recipe["steps"]["outliers"].update(enabled=True, method="radius", radius_mm=5, min_neighbors=1)
        all_rows = np.ones(2, bool)
        with (
            patch("kinect_pipeline.processing.quality_selection", return_value=(all_rows, all_rows)),
            patch("kinect_pipeline.processing.upsample", return_value=(
                np.array([[0, 1, 1], [1, 0, 0]]),
                np.array([[.9, .1, 0], [.9, .1, 0]], dtype=np.float32),
                [],
            )),
        ):
            result = self.engine.run(raw, recipe)
        np.testing.assert_allclose(result["points"][:, 0], [0, .003], atol=1e-8)
        np.testing.assert_array_equal(result["is_generated"], [False, True])
        np.testing.assert_array_equal(result["source_raw_indices"], [0, -1])
        np.testing.assert_array_equal(result["parents_raw_indices"], [[0, -1, -1], [0, 1, 1]])
        self.assertEqual(result["report"]["measured_points"], 1)
        self.assertEqual(result["report"]["generated_points"], 1)

    def test_upsampling_preserves_originals_and_records_bounded_surface_parents(self):
        recipe = default_recipe("raw")
        recipe["steps"]["upsample"].update(
            enabled=True, spacing_mm=1.0, max_added=6000, max_edge_mm=10.0, depth_jump_mm=5.0
        )
        result = self.engine.run(self.raw, recipe)
        generated = result["is_generated"]
        self.assertGreater(generated.sum(), 100)
        np.testing.assert_array_equal(result["points"][~generated], self.raw.points)
        expected = np.einsum(
            "nij,ni->nj",
            self.raw.points[result["parents_raw_indices"][generated]],
            result["parent_weights"][generated],
        )
        np.testing.assert_allclose(result["points"][generated], expected, atol=1e-7)
        self.assertTrue((result["source_view_point_indices"][generated] == -1).all())
        for parents in result["parents_raw_indices"][generated]:
            self.assertEqual(len(set(self.raw.source_view[parents])), 1)
            self.assertLess(np.ptp(self.raw.points[parents, 2]), 0.006)
        recipe["steps"]["polygon"].update(
            enabled=True,
            vertices=[[-0.1, -0.1], [0.15, -0.1], [0.15, 0], [0, 0], [0, 0.15], [-0.1, 0.15]],
            min_m=-1,
            max_m=1,
        )
        cropped = self.engine.run(self.raw, recipe)
        self.assertTrue(polygon_mask(cropped["points"], recipe["steps"]["polygon"]).all())

    def test_identical_previews_reuse_work_while_changed_settings_supersede(self):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        service.raw = self.raw
        service.raw_key = (self.scene['raw_manifest'],self.scene['raw_manifest_sha256'])
        entered, release = threading.Event(), threading.Event()
        recipe = default_recipe('raw')
        def run(raw, settings, progress, id_mask_revisions):
            entered.set()
            if not release.wait(timeout=5):
                raise AssertionError('Preview was not released')
            progress.check()
            return dict(report={})
        with patch.object(service.engine,'run',side_effect=run) as compute:
            try:
                first = service.submit(self.wid,self.scene['id'],recipe,'dedup-editor')
                self.assertTrue(entered.wait(timeout=3))
                duplicate = service.submit(self.wid,self.scene['id'],deepcopy(recipe),'dedup-editor')
                self.assertEqual(duplicate['id'],first['id'])
                self.assertFalse(service.tokens[first['id']].is_set())
                changed = deepcopy(recipe)
                changed['steps']['voxel'].update(enabled=True,size_mm=5)
                latest = service.submit(self.wid,self.scene['id'],changed,'dedup-editor')
                self.assertNotEqual(latest['id'],first['id'])
                self.assertTrue(service.tokens[first['id']].is_set())
            finally:
                release.set()
            service.futures[latest['id']].result(timeout=5)
            self.assertEqual(service.preview(self.wid,first['id'])['status'],'superseded')
            duplicate = service.submit(self.wid,self.scene['id'],changed,'dedup-editor')
            self.assertEqual(duplicate['id'],latest['id'])
            self.assertEqual(compute.call_count,2)
            # A completed record without a retained cloud must be recomputed.
            service.results.pop(latest['id'])
            reloaded = service.submit(self.wid,self.scene['id'],changed,'dedup-editor')
            self.assertNotEqual(reloaded['id'],latest['id'])
            service.futures[reloaded['id']].result(timeout=5)
            self.assertEqual(compute.call_count,3)

    def test_save_rejects_a_source_snapshot_changed_after_preview(self):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        job = service.submit(self.wid, self.scene["id"], default_recipe("raw"), "integrity-editor")
        service.futures[job["id"]].result(timeout=30)
        snapshot = Path(self.raw.views[0]["entry"]["calibration"])
        original = snapshot.read_bytes()
        try:
            snapshot.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "source files changed"):
                service.save(self.wid, job["id"], "Invalid source result")
        finally:
            snapshot.write_bytes(original)

    def test_saved_overlay_masks_filter_native_rows_before_outlier_removal(self):
        app = create_app(self.temporary.name, self.acquisition)
        service = app.extensions["processing"]
        jobs = app.extensions["jobs"]
        self.addCleanup(service.shutdown)
        self.addCleanup(jobs.shutdown)
        service.raw = self.raw
        service.raw_key = (self.scene["raw_manifest"], self.scene["raw_manifest_sha256"])
        client = app.test_client()
        headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
        base = f"/api/workspaces/{self.wid}"
        overlays = f"{base}/overlays/{self.scene['id']}"
        processing = base + "/processing"
        recipe = default_recipe("raw")
        recipe["steps"]["object_id"].update(enabled=True, object_id=1)

        def post(path, data, expected=200):
            response = client.post(path, json=data, headers=headers)
            self.assertEqual(response.status_code, expected, response.json)
            return response.json

        def preview():
            queued = post(processing + "/preview", dict(scene_id=self.scene["id"],
                          recipe=recipe, editor_id="id-mask-test"), 202)
            preview_id = queued["id"]
            service.futures[preview_id].result(timeout=20)
            job = client.get(processing + "/previews/" + preview_id).json
            self.assertEqual(job["status"], "complete", job.get("error"))
            return preview_id, service.results[preview_id]

        old_preview, unfiltered = preview()
        np.testing.assert_array_equal(unfiltered["points"], self.raw.points)
        self.assertIn("No ID segmentation is available for this capture.", unfiltered["report"]["warnings"])

        class BoxSam:
            def segment(self, rgb, prompt, purpose, progress, *, sam_variant, boxes):
                assert sam_variant == "b" and all(box["origin"] == "manual" for box in boxes)
                masks = np.zeros((len(boxes), *rgb.shape[:2]), bool)
                for mask, box in zip(masks, boxes):
                    x0, y0, x1, y1 = box["box"]
                    mask[y0:y1, x0:x1] = True
                return masks, {"sam_model": "test"}

        service.overlay_masks.segmenter = BoxSam()
        expected = []
        for view in self.raw.views:
            entry = view["entry"]
            route = f"{overlays}/{entry['camera_id']}"
            h, w = view["reference"].rgb.shape[:2]
            x0, y0, x1, y1 = 200, 144, 252, 191
            boxes = [[x0, y0, x1, y1], [300, 190, 340, 230]]
            if entry["camera_id"] == "2":
                boxes.reverse()
            boxes.append([350, 170, 370, 190])
            state = dict(
                boxes=boxes,
                ids=[dict(id=1, x=225 / w, y=168 / h), dict(id=2, x=320 / w, y=209 / h),
                     dict(id=3, x=360 / w, y=180 / h)],
                chevrons={direction: dict(x=0.5, y=0.5, enabled=False)
                          for direction in ("right", "left", "front", "back")},
            )
            post(route + "/state", state)
            job = post(route + "/segment", {}, 202)
            jobs.futures[job["id"]].result(timeout=10)
            self.assertEqual(client.get("/api/jobs/" + job["id"]).json["status"], "complete")
            if entry["camera_id"] == "1":
                bad = deepcopy(state)
                bad["ids"][0]["x"] = 0
                post(route + "/state", bad)
                self.assertIn("center of ID 1", post(route + "/masks", {"job_id": job["id"]}, 400)["error"])
                post(route + "/state", state)
            saved = post(route + "/masks", {"job_id": job["id"]})
            self.assertEqual([item["object_id"] for item in saved["masks"]], [1, 2, 3])
            self.assertEqual(saved["masks"][0]["box_number"], int(entry["camera_id"]))
            mask = cv2.imread(str(self.lab.store.artifact(saved["masks"][0]["path"])), cv2.IMREAD_GRAYSCALE)
            self.assertTrue(np.isin(mask, [0, 255]).all())
            self.assertEqual(int((mask > 0).sum()), (x1 - x0) * (y1 - y0))
            start = entry["raw_offset"]
            colored = self.raw.has_color[start:start + entry["raw_count"]]
            expected.extend(start + np.flatnonzero(rows_in_mask(view, mask > 0, colored)))

        self.assertTrue(expected)
        self.assertEqual(client.get(processing + "/" + self.scene["id"]).json["object_ids"], [1, 2, 3])
        self.assertTrue(all(v["saved_masks"] for v in client.get(overlays).json["views"]))
        masked_preview, masked = preview()
        self.assertNotEqual(old_preview, masked_preview)
        np.testing.assert_array_equal(masked["source_raw_indices"], expected)
        recipe["steps"]["outliers"].update(enabled=True, method="radius", radius_mm=4, min_neighbors=2)
        _, filtered = preview()
        keep = outlier_keep_mask(masked["points"], recipe["steps"]["outliers"], Progress())
        np.testing.assert_array_equal(filtered["source_raw_indices"], np.array(expected)[keep])
        self.assertEqual([s["step"] for s in filtered["report"]["stages"]][-2:], ["object_id", "outliers"])

        episode = post(base + "/episodes", dict(name="Retrieval", scene_id=self.scene["id"]), 201)
        episode_url = f"{base}/episodes/{episode['id']}"

        class UpdateSam(BoxSam):
            def __init__(self):
                self.boxes = []

            def segment(self, rgb, prompt, purpose, progress, *, sam_variant, boxes):
                masks, details = super().segment(rgb, prompt, purpose, progress,
                                                 sam_variant=sam_variant, boxes=boxes)
                self.boxes.append(boxes[0]["box"])
                if len(self.boxes) == 2:
                    masks[:, :, :-1] = False
                return masks, details

        updater = UpdateSam()
        service.overlay_masks.segmenter = updater
        sources = []
        for removed_id in (2, 3):
            next_scene = self.lab.begin_scene(self.wid, f"After ID {removed_id}", ["1", "2"])
            for camera_id in next_scene["camera_ids"]:
                self.acquisition.connect(camera_id)
                self.lab.capture(self.wid, camera_id, "scene", scene_id=next_scene["id"],
                                 stationary_confirmed=True, pairs=3)
            next_scene = self.lab.finish_scene(self.wid, next_scene["id"])
            sources.append(next_scene)
            appended = post(episode_url + "/steps", dict(scene_id=next_scene["id"], removed_id=removed_id))
            self.assertEqual(appended["steps"][-1]["removed_id"], removed_id)
            post(episode_url + "/steps", dict(scene_id=next_scene["id"], removed_id=removed_id), 400)
            post(episode_url + "/update-masks", dict(scene_id=next_scene["id"], object_id=removed_id), 400)
            job = post(episode_url + "/update-masks", dict(scene_id=next_scene["id"], object_id=1), 202)
            jobs.futures[job["id"]].result(timeout=20)
            updated = client.get("/api/jobs/" + job["id"]).json
            self.assertEqual(updated["status"], "complete", updated.get("error"))
            report = updated["result"]
            self.assertEqual(client.get(processing + "/" + next_scene["id"]).json["object_ids"], [1])
            if removed_id == 2:
                self.assertEqual([v["camera_id"] for v in report["skipped"]], ["2"])
                self.assertGreater(report["updated"][0]["pixels"], (252 - 200) * (191 - 144))
            else:
                self.assertFalse(report["skipped"])
                self.assertEqual([v["source_scene_id"] for v in report["updated"]],
                                 [sources[0]["id"], self.scene["id"]])

        self.assertEqual(updater.boxes[0], [184, 129, 268, 206])
        self.assertEqual(updater.boxes[3], updater.boxes[1])
        queued = post(processing + "/preview", dict(scene_id=sources[-1]["id"], recipe=recipe,
                                                    editor_id="episode-test"), 202)
        service.futures[queued["id"]].result(timeout=30)
        updated_view = client.get(processing + "/previews/" + queued["id"]).json
        self.assertEqual(updated_view["status"], "complete", updated_view.get("error"))
        self.assertEqual([v["camera_id"] for v in updated_view["report"]["object_id"]["views"]], ["1", "2"])
        reloaded = client.get(f"/api/state?workspace={self.wid}").json["episodes"][0]
        self.assertEqual([step["available_ids"] for step in reloaded["steps"]], [[1, 2, 3], [1], [1]])

    def test_api_previews_presets_saved_results_and_restart_without_current_calibration(self):
        app = create_app(self.temporary.name, self.acquisition)
        self.addCleanup(app.extensions["jobs"].shutdown)
        self.addCleanup(app.extensions["processing"].shutdown)
        client = app.test_client()
        headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
        base = f"/api/workspaces/{self.wid}/processing"

        def post(path, data):
            response = client.post(path, json=data, headers=headers)
            self.assertLess(response.status_code, 300, response.json)
            return response.json

        settings = client.get(base + "/" + self.scene["id"]).json
        self.assertEqual(settings["source"]["id"], self.scene["id"])
        outliers = settings["recipe"]["steps"]["outliers"]
        self.assertEqual((outliers["method"], outliers["neighbors"], outliers["std_ratio"]),
                         ("statistical", 50, 1.0))
        recipe = default_recipe("raw")
        recipe["steps"]["upsample"].update(enabled=True, spacing_mm=1.0, max_added=1000)
        first = post(
            base + "/preview",
            dict(scene_id=self.scene["id"], recipe=recipe, editor_id="test-editor"),
        )
        recipe["steps"]["upsample"]["max_added"] = 1200
        latest = post(
            base + "/preview",
            dict(scene_id=self.scene["id"], recipe=recipe, editor_id="test-editor"),
        )
        manager = app.extensions["processing"]
        manager.futures[latest["id"]].result(timeout=40)
        preview = client.get(base + "/previews/" + latest["id"]).json
        self.assertEqual(preview["status"], "complete", preview.get("error"))
        self.assertIn(
            client.get(base + "/previews/" + first["id"]).json["status"], ("complete", "superseded")
        )
        with client.get(base + "/previews/" + latest["id"] + "/data") as response:
            header = np.frombuffer(response.data[:16], dtype="<u4")
            self.assertEqual(header[0], 1)
            self.assertGreater(header[1], 0)
        preset = post("/api/processing/presets", dict(name="Bench dense", recipe=preview["recipe"]))
        updated = post(
            "/api/processing/presets",
            dict(
                id=preset["id"],
                revision=preset["revision"],
                name="Bench dense edited",
                recipe=preview["recipe"],
            ),
        )
        self.assertEqual(updated["revision"], 2)
        stale = client.post(
            "/api/processing/presets",
            json=dict(id=preset["id"], revision=1, name="Stale", recipe=recipe),
            headers=headers,
        )
        self.assertEqual(stale.status_code, 400)
        saved = post(base + "/save", dict(preview_id=latest["id"], name="Dense blocks"))
        self.assertEqual(saved["scene_kind"], "processed")
        _, _, _, cloud, _, _ = read_session(self.lab.store.artifact(saved["session"]))
        self.assertTrue(cloud["is_generated"].any())
        post("/api/processing/presets/" + preset["id"] + "/delete", dict(revision=2))
        self.assertFalse(
            any(
                p["id"] == preset["id"]
                for p in client.get("/api/processing/presets").json["presets"]
            )
        )
        self.assertEqual(client.get(base + "/" + saved["id"]).json["recipe"], saved["recipe"])
        self.assertEqual(saved["recipe"]["steps"]["upsample"]["max_added"], 1200)
        manager.shutdown()
        with self.assertRaisesRegex(ValueError, "application is stopping"):
            manager.submit(self.wid, self.scene["id"], recipe, "after-shutdown")

    def test_processed_masks_and_robot_exports_preserve_interpolation_provenance(self):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        recipe = default_recipe("raw")
        recipe["steps"]["upsample"].update(enabled=True, spacing_mm=1.0, max_added=1200)
        job = service.submit(self.wid, self.scene["id"], recipe, "provenance-editor")
        service.futures[job["id"]].result(timeout=30)
        saved = service.save(self.wid, job["id"], "Interpolated provenance scene")
        self.acquisition.connect("1")
        capture = self.lab.capture(self.wid, "1", "anchor", pairs=3)
        anchor = self.lab.anchor(
            self.wid, capture["id"], demo_pixels(self.acquisition, self.workspace, "1")[0]
        )
        offset = np.array([0.12, -0.21, 0.34])
        self.lab.register_robot(
            self.wid,
            anchor["id"],
            np.asarray(anchor["shared_point_m"]) + offset,
            axes_confirmed=True,
            tcp_confirmed=True,
        )
        exported = self.lab.export_robot(self.wid, saved["id"])
        _, _, _, robot, _, _ = read_session(self.lab.store.artifact(exported["session"]))
        self.assertTrue(robot["is_generated"].any())

        class FakeModel:
            def segment(self, rgb, spec):
                mask = np.ones(rgb.shape[:2], bool)
                return mask, [mask], {"detections": []}

        extras = Extras(self.lab)
        extras.backend = lambda device, allow_download: FakeModel()
        review = extras.prepare_masks(self.wid, saved["id"], "jello_red_pink", progress=Progress())
        for index in range(len(review["views"])):
            extras.review_mask(self.wid, review["id"], index, "accepted")
        extracted = extras.finish_extraction(self.wid, review["id"], progress=Progress())
        result = extras.export_object(self.wid, extracted["id"], progress=Progress())
        with np.load(self.lab.store.artifact(result["cloud"]), allow_pickle=False) as cloud:
            self.assertTrue(cloud["is_generated"].any())
            self.assertIn("parents_raw_indices", cloud)
            np.testing.assert_array_equal(cloud["points"], robot["points"][cloud["source_indices"]])

    def test_processed_pixel_lookup_excludes_filtered_measurements(self):
        app = create_app(self.temporary.name, self.acquisition)
        self.addCleanup(app.extensions["jobs"].shutdown)
        self.addCleanup(app.extensions["processing"].shutdown)
        client = app.test_client()
        headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
        recipe = default_recipe("raw")
        recipe["steps"]["box"].update(enabled=True, min_m=[0, 0, -0.01], max_m=[0.1, 0.1, 0.15])
        manager = app.extensions["processing"]
        job = manager.submit(self.wid, self.scene["id"], recipe, "pixel-editor")
        manager.futures[job["id"]].result(timeout=30)
        saved = manager.save(self.wid, job["id"], "Cropped lookup")
        view = self.raw.views[0]
        uv = view["arrays"]["color_pixels_xy"][0].tolist()
        response = client.post(
            f"/api/workspaces/{self.wid}/pixel",
            json=dict(scene_id=saved["id"], camera_id="1", pixel=uv),
            headers=headers,
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertFalse(response.json["accepted"])


if __name__ == "__main__":
    unittest.main()
