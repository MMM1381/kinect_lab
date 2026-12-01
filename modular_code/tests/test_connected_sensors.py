"""Multiple USB devices, explicit slot assignment, and serial-based acquisition."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kinect_pipeline import acquisition
from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.storage import load_frame
from kinect_pipeline.webapp import create_app
from test_capture_backends import raw_capture


def device(serial, index=0, kind="kinect_v1", backend="libfreenect"):
    return dict(sensor_id=backend + ":" + serial, index=index, sensor_type=kind, backend=backend)


class NativeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.native = acquisition.NativeAcquisition(self.tmp.name, backend="libfreenect")
        self.devices = [device("first"), device("second", 1)]

    def test_bound_camera_captures_its_serial_with_another_device_attached(self):
        def write(arguments, progress):
            folder = Path(arguments[0])
            manifest = raw_capture(folder)
            manifest["sensor_id"] = "libfreenect:second"
            (folder / "capture.json").write_text(json.dumps(manifest))

        with patch.object(self.native, "_devices", return_value=self.devices), patch.object(
            self.native, "_run", side_effect=write
        ) as run:
            directory = Path(self.tmp.name) / "capture"
            frame = self.native.capture(directory, "mount", 3, "libfreenect:second")
        self.assertEqual(load_frame(frame).metadata["sensor_id"], "libfreenect:second")
        self.assertEqual(
            run.call_args.args[0], [directory, 3, 1, "--sensor-id", "libfreenect:second"]
        )

    def test_ambiguous_unassigned_capture_never_opens_an_arbitrary_device(self):
        with patch.object(self.native, "_devices", return_value=self.devices), patch.object(
            self.native, "_run"
        ) as run:
            with self.assertRaisesRegex(ValueError, "Choose a sensor"):
                self.native.capture(Path(self.tmp.name) / "no-capture", "mount", 3)
            run.assert_not_called()

    def test_disconnected_bound_sensor_never_falls_back_to_another(self):
        with patch.object(self.native, "_devices", return_value=self.devices[:1]), patch.object(
            self.native, "_run"
        ) as run:
            with self.assertRaisesRegex(ValueError, "not connected"):
                self.native.capture(
                    Path(self.tmp.name) / "no-capture", "mount", 3, "libfreenect:second"
                )
            run.assert_not_called()

    def test_unassigned_slot_can_use_the_only_unused_matching_sensor(self):
        context = dict(
            camera_id="2",
            workspace=dict(
                cameras={
                    "1": dict(id="1", sensor_id="libfreenect:first"),
                    "2": dict(id="2", sensor_id=None, sensor_type="kinect_v1"),
                }
            ),
        )
        self.assertEqual(self.native._select_device(self.devices, context=context), self.devices[1])
        devices = [self.devices[0], device("v2", 0, "kinect_v2", "libfreenect2")]
        context["workspace"]["cameras"]["1"]["sensor_id"] = None
        self.assertEqual(self.native._select_device(devices, context=context), devices[0])

    def test_monitor_selects_one_bound_device_without_requiring_disconnection(self):
        with patch.object(self.native, "_devices", return_value=self.devices), patch.object(
            self.native, "_run"
        ) as run, patch.object(acquisition, "import_capture", return_value=[]) as imported:
            directory = Path(self.tmp.name) / "monitor"
            self.native.monitor(directory, "mount", 1, 10, "libfreenect:second")
            self.assertEqual(
                run.call_args.args[0],
                ["--monitor", directory, 1, 1, 10, "--sensor-id", "libfreenect:second"],
            )
            imported.assert_called_once_with(directory, "mount")


class Inventory(SimulatedAcquisition):
    def __init__(self):
        super().__init__()
        self.connect("all")

    def devices(self):
        return [
            dict(
                index=i,
                sensor_id="DEMO-" + str(i + 1),
                backend="synthetic",
                sensor_type="kinect_v2" if i == 2 else "kinect_v1",
            )
            for i in range(4)
        ]


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.acquisition = Inventory()
        self.lab = Lab(self.tmp.name, self.acquisition)
        self.w = self.lab.create_workspace("Attached cameras", 2)
        self.wid = self.w["id"]

    def test_first_assignment_keeps_mount_and_open_setup_round(self):
        operation = self.lab.begin_round(self.wid, "setup", axes_confirmed=True)
        updated = self.lab.assign_sensor(self.wid, "1", "DEMO-1")
        self.assertEqual(updated["cameras"]["1"]["sensor_id"], "DEMO-1")
        self.assertEqual(updated["cameras"]["1"]["mount_id"], self.w["cameras"]["1"]["mount_id"])
        self.assertEqual(self.lab.owned("round", operation["id"], self.wid)["status"], "open")
        # Sensor two can be captured while all four demo USB devices are present.
        self.lab.assign_sensor(self.wid, "2", "DEMO-2")
        capture = self.lab.capture(self.wid, "2", pairs=3)
        self.assertEqual(capture["sensor_id"], "DEMO-2")
        other = Lab(Path(self.tmp.name) / "arbitrary", self.acquisition)
        w = other.create_workspace("Arbitrary labels", 1)
        other.assign_sensor(w["id"], "1", "DEMO-2")
        captured = other.capture(w["id"], "1", pairs=3)
        self.assertEqual(captured["sensor_id"], "DEMO-2")

    def test_new_shared_frame_releases_stale_assignments_and_closes_old_rounds(self):
        # Slot 2 reserves a stale sensor; an unused slot reserves the sensor the
        # user wants for slot 2. A new frame must free both identities.
        workspace = self.lab.create_workspace("Stale layout", 3)
        wid = workspace["id"]
        for slot, identity in [("1", "DEMO-1"), ("2", "DEMO-4"), ("3", "DEMO-2")]:
            self.lab.assign_sensor(wid, slot, identity)
        operation = self.lab.begin_round(wid, "setup", ["1", "2"], axes_confirmed=True)
        before = self.lab.workspace(wid)
        for camera in before["cameras"].values():
            camera["last_capture_id"] = "historical-preview"
        self.lab.store.save("workspace", before, replace=True)
        historical = self.lab.store.get("round", operation["id"])
        reset = self.lab.reset_shared_frame(wid)
        self.assertNotEqual(reset["shared_frame"]["id"], before["shared_frame"]["id"])
        for slot, camera in reset["cameras"].items():
            self.assertIsNone(camera["sensor_id"])
            self.assertIsNone(camera["last_capture_id"])
            self.assertIsNone(camera["calibration_id"])
            self.assertEqual(camera["name"], before["cameras"][slot]["name"])
            self.assertEqual(camera["sensor_type"], before["cameras"][slot]["sensor_type"])
            self.assertNotEqual(camera["mount_id"], before["cameras"][slot]["mount_id"])
        closed = self.lab.store.get("round", operation["id"])
        self.assertEqual(closed["status"], "closed")
        self.assertEqual(closed["observations"], historical["observations"])
        current = self.lab.begin_round(wid, "setup", ["1", "2"], axes_confirmed=True)
        self.lab.assign_sensor(wid, "1", "DEMO-1")
        self.lab.assign_sensor(wid, "2", "DEMO-2")
        capture = self.lab.capture(
            wid, "2", "grid", round_id=current["id"], stationary_confirmed=True, pairs=3
        )
        self.assertEqual(capture["sensor_id"], "DEMO-2")

    def test_duplicate_model_mismatch_and_missing_sensor_are_rejected(self):
        self.lab.assign_sensor(self.wid, "1", "DEMO-1")
        for identity, message in [
            ("DEMO-1", "already assigned"),
            ("DEMO-3", "matching sensor type"),
            ("missing", "not connected"),
        ]:
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, message):
                self.lab.assign_sensor(self.wid, "2", identity)

    def test_replacement_is_explicit_and_preserves_other_camera_profile(self):
        self.lab.assign_sensor(self.wid, "1", "DEMO-1")
        workspace = self.lab.assign_sensor(self.wid, "2", "DEMO-2")
        for camera in workspace["cameras"].values():
            camera.update(
                calibration_id="saved-profile-" + camera["id"],
                status="ready",
                confirmed_run_id=self.lab.run_id,
            )
        self.lab.store.save("workspace", workspace, replace=True)
        with self.assertRaisesRegex(ValueError, "requires recalibration"):
            self.lab.assign_sensor(self.wid, "1", "DEMO-4")
        changed = self.lab.assign_sensor(self.wid, "1", "DEMO-4", replace=True)
        self.assertNotEqual(
            changed["cameras"]["1"]["mount_id"], workspace["cameras"]["1"]["mount_id"]
        )
        self.assertIsNone(changed["cameras"]["1"]["calibration_id"])
        self.assertEqual(changed["cameras"]["2"], workspace["cameras"]["2"])
        self.assertEqual(changed["shared_frame"]["id"], workspace["shared_frame"]["id"])
        self.assertEqual(
            self.lab.assign_sensor(self.wid, "1", "DEMO-4")["cameras"]["1"], changed["cameras"]["1"]
        )
        cleared = self.lab.assign_sensor(self.wid, "1", None, replace=True)
        self.assertIsNone(cleared["cameras"]["1"]["sensor_id"])

    def test_assignment_survives_restart_and_api_rejects_duplicate(self):
        app = create_app(self.tmp.name, self.acquisition)
        client = app.test_client()
        headers = {"X-Lab-Token": app.config["LAB_TOKEN"]}
        path = "/api/workspaces/" + self.wid + "/action"
        try:
            response = client.post(
                path,
                json=dict(action="assign-sensor", camera_id="1", sensor_id="DEMO-1"),
                headers=headers,
            )
            self.assertEqual(response.status_code, 200, response.json)
            response = client.post(
                path,
                json=dict(action="assign-sensor", camera_id="2", sensor_id="DEMO-1"),
                headers=headers,
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(len(client.get("/api/devices").json["devices"]), 4)
            invalid = client.post(
                "/api/demo/connect", json=dict(camera_id="invalid"), headers=headers
            )
            self.assertEqual(invalid.status_code, 400)
            with patch.object(app.extensions["jobs"], "busy", return_value=True):
                cached = client.get("/api/devices").json
                self.assertTrue(cached["busy"])
                self.assertTrue(cached["demo_all_connected"])
            self.assertEqual(len(client.get("/api/devices").json["devices"]), 4)
            restarted = Lab(self.tmp.name, self.acquisition)
            self.assertEqual(restarted.workspace(self.wid)["cameras"]["1"]["sensor_id"], "DEMO-1")
        finally:
            app.extensions["processing"].shutdown()
            app.extensions["jobs"].shutdown()


if __name__ == "__main__":
    unittest.main()
