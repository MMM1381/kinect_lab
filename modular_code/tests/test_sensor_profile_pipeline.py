"""Sensor geometry snapshots must survive archival, processing and replacement."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.sensor_geometry import geometry_digest, calibrate_frame
from kinect_pipeline.storage import load_frame, save_frame
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.processing import default_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.cli import cloud, read_calibration
from test_lab import demo_pixels
from test_sensor_geometry import model


class SensorProfilePipelineTests(unittest.TestCase):
    def test_calibrated_source_is_immutable_and_temporal_estimates_reconstruct(self):
        with tempfile.TemporaryDirectory() as directory:
            acquisition = SimulatedAcquisition()
            lab = Lab(directory, acquisition, run_id="sensor-model-test")
            workspace = lab.create_workspace("Sensor model", 1)
            wid = workspace["id"]
            lab.assign_sensor(wid, "1", "DEMO-1")
            profile = model()
            profile.update(id="a" * 32, sensor_id="DEMO-1", validated_for_activation=True,
                           fit=dict(numerical_checks_passed=True),
                           rgb_validation=dict(numerical_checks_passed=True),
                           independent_validation=dict(numerical_checks_passed=True))
            profile["depth"].update(fx=625., fy=625., inverse_depth_scale=.999)
            profile["rgb"]["camera_matrix"] = [[625., 0, 320.], [0, 625., 240.], [0, 0, 1.]]
            profile["depth_to_rgb_cv"]["tvec_m"] = [0., 0., 0.]
            root = Path(directory) / "sensor_profiles"
            root.mkdir()
            (root / f"{profile['id']}.json").write_text(json.dumps(profile))
            lab.configure_sensor_geometry(wid, "1", profile["id"])
            operation = lab.begin_round(wid, "setup", axes_confirmed=True)
            capture = lab.capture(wid, "1", "grid", round_id=operation["id"],
                                  stationary_confirmed=True, pairs=3)
            raw_path = lab.store.artifact(capture["frame"])
            raw_bytes = raw_path.read_bytes()
            original = load_frame(raw_path)
            corrected, _ = lab.frames(capture)
            self.assertTrue(corrected.metadata["geometry_is_derived"])
            self.assertGreater(np.max(abs(corrected.xyz_m - original.xyz_m)), .0005)
            with self.assertRaisesRegex(ValueError, "native frame"):
                save_frame(Path(directory) / "must_not_save.npz", corrected)
            observation = lab.observe_grid(wid, operation["id"], capture["id"],
                                            demo_pixels(acquisition, lab.workspace(wid), "1"))
            fitted = lab.fit_camera(wid, observation["id"])
            self.assertEqual(fitted["sensor_geometry_sha256"], geometry_digest(profile))
            lab.activate_calibration(wid, fitted["id"])
            scene = lab.begin_scene(wid, "Profile scene", ["1"])
            lab.capture(wid, "1", "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3)
            source = lab.finish_scene(wid, scene["id"])
            raw = load_raw(lab.store.artifact(source["raw_manifest"]), source["raw_manifest_sha256"])
            self.assertTrue(raw.views[0]["reference"].metadata["geometry_is_derived"])
            entry = raw.views[0]['entry']
            cli_output = Path(directory) / 'cli-cloud'
            cloud(SimpleNamespace(frame=entry['frame'], calibration=entry['calibration'],
                                  out=cli_output, mask=None, quality_profile='balanced',
                                  edge_margin=3, temporal_mm=4, diagnostic_calibration=False,
                                  scene_id=source['id']))
            with np.load(cli_output / 'cloud.npz', allow_pickle=False) as result:
                metadata = json.loads(str(result['metadata']))
                self.assertEqual(metadata['sensor_geometry_sha256'], geometry_digest(profile))
                self.assertGreater(len(result['points']), 1000)
            altered = json.loads(Path(entry['calibration']).read_text())
            altered['sensor_geometry']['depth']['fx'] += 1
            changed_path = Path(directory) / 'changed-calibration.json'
            changed_path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, 'snapshot changed'):
                read_calibration(changed_path, original)
            service = ProcessingService(lab)
            try:
                recipe = default_recipe("balanced", multi_view=False)
                recipe["steps"]["temporal_fusion"]["enabled"] = True
                preview = service.submit(wid, source["id"], recipe, "sensor-model")
                service.futures[preview["id"]].result(timeout=45)
                result = service.preview(wid, preview["id"])
                self.assertEqual(result["status"], "complete", result.get("error"))
                saved = service.save(wid, preview["id"], "Calibrated temporal source")
                read_session(lab.store.artifact(saved["session"]))
                self.assertEqual(raw_path.read_bytes(), raw_bytes)
                lab.configure_sensor_geometry(wid, "1", None)
                self.assertIsNone(lab.workspace(wid)["cameras"]["1"]["calibration_id"])
                # The old source remains reconstructible after changing active geometry.
                read_session(lab.store.artifact(saved["session"]))
            finally:
                service.shutdown()

    def test_unvalidated_or_wrong_sensor_profile_cannot_be_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Lab(directory, SimulatedAcquisition())
            wid = lab.create_workspace("Sensor validation", 1)["id"]
            lab.assign_sensor(wid, "1", "DEMO-1")
            root = Path(directory) / "sensor_profiles"
            root.mkdir()
            profile = model()
            profile.update(id="b" * 32, sensor_id="DEMO-1", validated_for_activation=False)
            path = root / f"{profile['id']}.json"
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "passed validation"):
                lab.configure_sensor_geometry(wid, "1", profile["id"])
            profile.update(validated_for_activation=True, fit=dict(numerical_checks_passed=True))
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "passed validation"):
                lab.configure_sensor_geometry(wid, "1", profile["id"])
            profile.update(validated_for_activation=True, fit=dict(numerical_checks_passed=True),
                           sensor_id="another-sensor")
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "different physical"):
                lab.configure_sensor_geometry(wid, "1", profile["id"])


if __name__ == "__main__":
    unittest.main()
