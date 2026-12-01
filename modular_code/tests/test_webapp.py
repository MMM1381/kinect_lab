"""Flask contracts, background jobs, restart recovery, and browser-facing workflow."""

from base64 import b64encode
from io import BytesIO
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import cv2
import numpy as np

from kinect_pipeline.webapp import create_app
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.lab import record
from kinect_pipeline.object_cloud import read_session


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.app = create_app(self.temporary.name, SimulatedAcquisition())
        self.addCleanup(self.app.extensions["jobs"].shutdown)
        self.client = self.app.test_client()
        self.headers = {"X-Lab-Token": self.app.config["LAB_TOKEN"]}
        self.workspace = self.post("/api/workspaces", dict(name="Web bench", camera_count=1))
        self.wid = self.workspace["id"]

    def post(self, path, data):
        response = self.client.post(path, json=data, headers=self.headers)
        self.assertLess(response.status_code, 300, response.json)
        return response.json

    def action(self, action, **data):
        return self.post(f"/api/workspaces/{self.wid}/action", dict(action=action, **data))

    def job(self, action, **data):
        job = self.post(f"/api/workspaces/{self.wid}/jobs", dict(action=action, **data))
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            value = self.client.get("/api/jobs/" + job["id"]).json
            if value["status"] not in ("queued", "running"):
                self.assertEqual(value["status"], "complete", value.get("error"))
                self.app.extensions["jobs"].futures[job["id"]].result(timeout=2)
                return value["result"]
            time.sleep(0.02)
        self.fail("Background job did not finish")

    def test_local_requests_artifact_boundaries_and_selection_validation(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        with self.client.get("/static/app.js") as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.client.post("/api/workspaces", json=dict(name="Denied")).status_code, 403
        )
        self.assertEqual(self.client.get("/api/files/../../etc/passwd").status_code, 400)
        self.assertEqual(
            self.client.post(
                f"/api/workspaces/{self.wid}/action",
                json={"action": "unknown"},
                headers=self.headers,
            ).status_code,
            400,
        )
        capture = self.job("capture", camera_id="1", purpose="preview", pairs=3)
        result = self.client.post(
            f"/api/workspaces/{self.wid}/selection",
            headers=self.headers,
            json=dict(capture_id=capture["id"], pixels=[[999, 20]]),
        )
        self.assertEqual(result.status_code, 400)

    def test_image_overlays_resolve_saved_views_and_preserve_original_rgb(self):
        store = self.app.extensions["lab"].store
        image = np.random.default_rng(12).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        captures = {}
        originals = []
        for camera_id in ("1", "2"):
            capture = record(self.wid, camera_id=camera_id)
            folder = store.directory(self.wid, "captures", capture["id"]) / "pair_6"
            folder.mkdir(parents=True)
            source = folder / "rgb.png"
            self.assertTrue(cv2.imwrite(str(source), image))
            originals.append((source, source.read_bytes()))
            capture["frame"] = store.relative(folder / "frame.npz")
            store.save("capture", capture)
            captures[camera_id] = capture["id"]

        # Older scenes have no raw schema version or raw manifest.
        scene = store.save("scene", record(
            self.wid, status="complete", captures=captures, camera_ids=["2", "1"]
        ))
        base = f"/api/workspaces/{self.wid}/overlays/{scene['id']}"
        views = self.client.get(base).json["views"]
        self.assertEqual([view["camera_id"] for view in views], ["2", "1"])
        with self.client.get(views[0]["image_url"]) as response:
            self.assertEqual(response.data, originals[1][1])

        state = dict(ids=[dict(id=7, x=0.25, y=0.75)], chevrons={
            direction: dict(x=0.5, y=0.5, enabled=False)
            for direction in ("right", "left", "front", "back")
        })
        # Drafts from before the movable target still load.
        self.post(base + "/2/state", state)
        self.assertEqual(self.client.get(base).json["views"][0]["state"], state)
        state["target"] = dict(x=0.7, y=0.2)
        self.post(base + "/2/state", state)
        self.assertEqual(self.client.get(base).json["views"][0]["state"], state)
        bad_target = self.client.post(base + "/2/state", headers=self.headers,
                                      json=dict(state, target=dict(x=1.1, y=0.2)))
        self.assertEqual(bad_target.status_code, 400)
        self.assertIsNone(self.client.get(base).json["views"][1]["state"])
        source, original = originals[1]
        self.assertEqual(json.loads(source.with_name(".overlay_state.json").read_text()),
                         {"rgb.png": state})

        image[100:180, 200:260] = (255, 0, 0)
        render = cv2.imencode(".png", image)[1].tobytes()
        result = self.post(base + "/2/render", {
            "image_data": "data:image/png;base64," + b64encode(render).decode("ascii")
        })
        output = store.root / result["path"]
        self.assertEqual(output, source.parent.with_name("pair_6_overlaid") / "rgb.png")
        self.assertEqual(output.read_bytes(), render)
        self.assertEqual(source.read_bytes(), original)

        names = {"1": "front", "2": "LEFT"}
        self.post(base + "/export-names", {"names": names})
        self.assertEqual(self.client.get(base + "/export-zip?folder=06").status_code, 400)
        self.post(base + "/1/render", {"image_data": "data:image/png;base64," + b64encode(original).decode("ascii")})
        with self.client.get(base + "/export-zip?folder=06") as response:
            self.assertEqual(response.status_code, 200)
            with ZipFile(BytesIO(response.data)) as archive:
                self.assertCountEqual(archive.namelist(), ["06/front.png", "06/left.png"])
                self.assertEqual(archive.read("06/left.png"), render)
                self.assertEqual(archive.read("06/front.png"), original)
        next_scene = store.save("scene", record(self.wid, status="complete", captures=captures, camera_ids=["1", "2"]))
        next_url = f"/api/workspaces/{self.wid}/overlays/{next_scene['id']}"
        self.assertEqual([item["export_name"] for item in self.client.get(next_url).json["views"]], ["front", "left"])
        self.assertEqual(self.client.get(base + "/export-zip?folder=../bad").status_code, 400)
        self.assertEqual(self.client.post(base + "/export-names", headers=self.headers,
                                          json={"names": {"1": "front", "2": "FRONT"}}).status_code, 400)
        with tempfile.TemporaryDirectory() as chosen_folder:
            chosen = Path(chosen_folder)
            with patch("kinect_pipeline.webapp.choose_export_directory", return_value={"folder": "", "replace": []}):
                self.assertTrue(self.post(base + "/export-folder", {})["cancelled"])
            with patch("kinect_pipeline.webapp.choose_export_directory", return_value={"folder": chosen_folder, "replace": []}) as picker:
                saved = self.post(base + "/export-folder", {})
                picker.assert_called_once_with(["left.png", "front.png"])
                self.assertCountEqual(saved["files"], ["front.png", "left.png"])
                self.assertEqual((chosen / "front.png").read_bytes(), original)
                self.assertEqual((chosen / "left.png").read_bytes(), render)
                self.assertEqual(self.client.post(base + "/export-folder", headers=self.headers, json={}).status_code, 400)
                self.assertEqual((chosen / "left.png").read_bytes(), render)

        bad_render = self.client.post(base + "/2/render", headers=self.headers, json={
            "image_data": "data:image/png;base64," + b64encode(render[:30]).decode("ascii")
        })
        self.assertEqual(bad_render.status_code, 400)
        self.assertEqual(output.read_bytes(), render)
        self.assertEqual(self.client.post(base + "/3/state", json=state,
                                          headers=self.headers).status_code, 400)
        other_base = base.replace(self.wid, "other-workspace")
        self.assertEqual(self.client.get(other_base).status_code, 400)

    def test_overlay_export_crops_before_resizing_and_remembers_the_camera_mount(self):
        store = self.app.extensions["lab"].store
        rgb = np.random.default_rng(72).integers(0, 256, (48, 64, 3), dtype=np.uint8)

        def scene_url(camera="1", mount="mount-a", shared_frame="frame-a", image=rgb):
            capture = record(self.wid, camera_id=camera, pose_id=mount, shared_frame_id=shared_frame)
            folder = store.directory(self.wid, "captures", capture["id"]) / "pair_6"
            folder.mkdir(parents=True)
            path = folder / "rgb.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            capture["frame"] = store.relative(folder / "frame.npz")
            store.save("capture", capture)
            scene = store.save("scene", record(
                self.wid, status="complete", captures={camera: capture["id"]}, camera_ids=[camera]
            ))
            return f"/api/workspaces/{self.wid}/overlays/{scene['id']}", path

        base, source = scene_url()
        original = source.read_bytes()
        crop = [12, 8, 44, 24]
        layer = np.zeros((32, 64, 4), np.uint8)
        layer[10, 16] = [0, 0, 255, 255]
        layer[10, 17] = [0, 0, 255, 128]
        encoded = cv2.imencode(".png", layer)[1].tobytes()
        payload = dict(overlay_layer="data:image/png;base64," + b64encode(encoded).decode("ascii"),
                       export_crop=crop, export_scale=2)
        result = self.post(base + "/1/render", payload)
        self.assertEqual((result["width"], result["height"]), (64, 32))
        expected = cv2.resize(rgb[8:24, 12:44], (64, 32), interpolation=cv2.INTER_LANCZOS4)
        expected[10, 16] = [0, 0, 255]
        expected[10, 17] = (
            np.array([0, 0, 255]) * 128 + expected[10, 17].astype(int) * 127 + 127
        ) // 255
        output = store.artifact(result["path"])
        np.testing.assert_array_equal(cv2.imread(str(output)), expected)
        self.assertEqual(source.read_bytes(), original)

        next_view = self.client.get(scene_url()[0]).json["views"][0]
        self.assertEqual(next_view["suggested_crop"], crop)
        self.assertIsNone(next_view["state"])
        for different_view in (
            scene_url(camera="2"), scene_url(mount="mount-b"), scene_url(shared_frame="frame-b"),
            scene_url(image=rgb[:-1]),
        ):
            self.assertIsNone(self.client.get(different_view[0]).json["views"][0]["suggested_crop"])
        for bad_payload in (
            dict(payload, export_scale=3), dict(payload, export_crop=[12, 8, 70, 24]),
        ):
            self.assertEqual(self.client.post(base + "/1/render", json=bad_payload,
                                              headers=self.headers).status_code, 400)
        np.testing.assert_array_equal(cv2.imread(str(output)), expected)

    def test_end_to_end_ui_services_and_application_restart(self):
        operation = self.action("round", kind="setup", axes_confirmed=True)
        capture = self.job(
            "capture",
            camera_id="1",
            purpose="grid",
            round_id=operation["id"],
            stationary_confirmed=True,
            pairs=3,
        )
        pixels = self.post(
            f"/api/workspaces/{self.wid}/demo-labels", dict(capture_id=capture["id"])
        )["pixels"]
        refined = self.post(
            f"/api/workspaces/{self.wid}/refine", dict(capture_id=capture["id"], pixel=pixels[0])
        )["pixel"]
        self.assertLess(np.linalg.norm(np.asarray(refined) - pixels[0]), 1)
        self.post(
            f"/api/workspaces/{self.wid}/selection", dict(capture_id=capture["id"], pixels=pixels)
        )
        state = self.client.get("/api/state?workspace=" + self.wid).json
        self.assertEqual(state["captures"][0]["selection_draft"], pixels)
        observation = self.job(
            "observe", round_id=operation["id"], capture_id=capture["id"], pixels=pixels
        )
        self.action("activate", calibration_id=observation["calibration"]["id"])
        self.action("close-round", round_id=operation["id"])
        reference = self.job("capture", camera_id="1", purpose="anchor", pairs=3)
        anchor = self.job("anchor", capture_id=reference["id"], pixel=pixels[0])
        robot = (np.asarray(anchor["shared_point_m"]) + [0.1, 0.2, 0.3]) * 1000
        self.action(
            "register-robot",
            anchor_id=anchor["id"],
            robot_xyz=robot.tolist(),
            units="mm",
            axes_confirmed=True,
            tcp_confirmed=True,
        )
        scene = self.action("scene", name="Blocks", camera_ids=["1"])
        self.job(
            "capture",
            camera_id="1",
            purpose="scene",
            scene_id=scene["id"],
            stationary_confirmed=True,
            pairs=3,
        )
        result = self.job("finish-scene", scene_id=scene["id"])
        exported = self.job("export-robot", scene_id=scene["id"])
        store = self.app.extensions["lab"].store
        _, _, _, cloud, _, _ = read_session(store.artifact(exported["session"]))
        self.assertEqual(cloud["meta"]["frame_kind"], "robot")
        with self.client.get("/api/files/" + result["viewer"]) as response:
            self.assertEqual(response.status_code, 200)

        # Exercise browser mask review without downloading optional model weights.
        class FakeModel:
            def segment(self, rgb, spec):
                mask = np.zeros(rgb.shape[:2], bool)
                mask[150:330, 180:460] = True
                return mask, [mask], {"detections": []}

            def segment_box(self, rgb, spec, box):
                mask = np.zeros(rgb.shape[:2], bool)
                x0, y0, x1, y1 = map(int, box)
                mask[y0:y1, x0:x1] = True
                return mask, [mask], {"detections": [], "corrected_box": box}

        self.app.extensions["extras"].backend = lambda device, allow_download: FakeModel()
        object_id = self.client.get("/api/state").json["objects"][0]["id"]
        review = self.job("prepare-masks", scene_id=scene["id"], object_id=object_id)
        with self.assertLogs(level="ERROR"):
            denied = self.post(
                f"/api/workspaces/{self.wid}/jobs", dict(action="extract", review_id=review["id"])
            )
            manager = self.app.extensions["jobs"]
            manager.futures[denied["id"]].result(timeout=10)
        self.assertEqual(self.client.get("/api/jobs/" + denied["id"]).json["status"], "failed")
        corrected = self.job(
            "correct-box", review_id=review["id"], index=0, box=[180, 150, 460, 330]
        )
        self.assertEqual(corrected["views"][0]["status"], "pending")
        self.action("mask-decision", review_id=review["id"], index=0, decision="accepted")
        extracted = self.job("extract", review_id=review["id"], inset=1, radius_cm=0)
        self.assertEqual(extracted["status"], "complete")
        object_export = self.job("export-object", extraction_id=extracted["id"])
        with np.load(store.artifact(object_export["cloud"]), allow_pickle=False) as obj:
            np.testing.assert_array_equal(obj["points"], cloud["points"][obj["source_indices"]])
            self.assertGreater(len(obj["points"]), 0)
        self.action("robot-restarted")
        response = self.client.post(
            f"/api/workspaces/{self.wid}/action",
            headers=self.headers,
            json=dict(
                action="register-robot",
                anchor_id=anchor["id"],
                robot_xyz=robot.tolist(),
                units="mm",
                axes_confirmed=True,
                tcp_confirmed=True,
            ),
        )
        self.assertEqual(response.status_code, 400)
        self.app.extensions["jobs"].shutdown()
        restored = create_app(self.temporary.name, SimulatedAcquisition())
        self.addCleanup(restored.extensions["jobs"].shutdown)
        state = restored.test_client().get("/api/state?workspace=" + self.wid).json
        self.assertFalse(state["workspace"]["mounts_confirmed"])
        self.assertFalse(state["workspace"]["robot_current"])
        self.assertEqual(
            state["workspace"]["cameras"]["1"]["calibration_id"], observation["calibration"]["id"]
        )

    def test_cancellation_and_interrupted_job_recovery(self):
        manager = self.app.extensions["jobs"]

        def work(progress):
            for _ in range(100):
                progress.check()
                time.sleep(0.01)
            return {"done": True}

        job = manager.submit(self.wid, "test", {}, work)
        self.post("/api/jobs/" + job["id"] + "/cancel", {})
        manager.futures[job["id"]].result(timeout=3)
        self.assertEqual(self.client.get("/api/jobs/" + job["id"]).json["status"], "cancelled")
        stale = record(
            self.wid,
            status="running",
            action="capture",
            messages=[],
            payload={},
            result=None,
            error=None,
        )
        self.app.extensions["lab"].store.save("job", stale)
        manager.shutdown()
        restored = create_app(self.temporary.name, SimulatedAcquisition())
        self.addCleanup(restored.extensions["jobs"].shutdown)
        self.assertEqual(
            restored.test_client().get("/api/jobs/" + stale["id"]).json["status"], "interrupted"
        )


if __name__ == "__main__":
    unittest.main()
