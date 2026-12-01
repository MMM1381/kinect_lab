"""Terminal state transitions and calibration reuse guards; no Kinect required."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from kinect_pipeline import workflow
from kinect_pipeline.calibration import target_points
from kinect_pipeline.storage import CAMERA_FRAME, write_json
from kinect_pipeline.target_detection import order_grid, infer_orientation
from test_pipeline import target_fixture
from kinect_pipeline.placements import make_placement


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.target = make_placement('existing',[0,.215,-.111],[-.005,.030,-.517],[.057,.057],'robot_base','epoch')
        write_json(self.root/'target.json', self.target)
        self.calibration = self.root/'previous.json'
        self.data = dict(schema_version=1, units='meters', source_frame=CAMERA_FRAME,
                         target_frame=self.target['robot_frame'], target_configuration=self.target,
                         sensor_id='sensor', pose_id='fixed_mount', robot_origin_id='epoch', R=np.eye(3).tolist(), t=[0,0,0],
                         report=dict(numerical_checks_passed=True, reflection_preferred=False,
                                     point_errors_m=[.001]*18, fit_rms_m=.001))
        write_json(self.calibration, self.data)
        self.registry = workflow.Registry(self.root/'profiles.json'); self.registry.put('cam', self.calibration)
        self.registry.data['robot_origin_id']='epoch'; self.registry.save()
        self.args = SimpleNamespace(target=self.root/'target.json', calibrations=self.root/'profiles.json',
                                    import_session=None, output_root=self.root/'sessions', pairs=12,
                                    voxel_mm=3, strict=False, no_open=True, selection='manual')

    def terminal(self, answers):
        answers = iter(answers)
        return workflow.Console(lambda prompt: next(answers), lambda text: None)

    def test_registry_rejects_modified_calibration_and_target(self):
        profile = self.registry.data['cameras']['cam']
        changed = dict(self.target, robot_frame='different_robot')
        with self.assertRaises(ValueError): workflow.validate_profile(profile, changed)
        self.calibration.write_text('{}')
        with self.assertRaises(ValueError): workflow.validate_profile(profile, self.target)

    def test_registry_history_keeps_previous_mount(self):
        updated = dict(self.data, pose_id='new_mount')
        path = self.root/'new.json'; write_json(path, updated)
        self.registry.put('cam', path)
        self.assertEqual(self.registry.data['cameras']['cam']['pose_id'], 'new_mount')
        self.assertEqual(self.registry.data['history'][0]['pose_id'], 'fixed_mount')

    def run_flow(self, answers, capture_errors=False):
        def fake_cloud(args):
            args.out.mkdir()
            write_json(args.out/'report.json', {'accepted_colored_points': 10, 'thresholds':{'profile':'balanced'}})
        def fake_calibrate(frame, target, directory, mode, console):
            data = dict(self.data, pose_id='new_mount',target_configuration=target,robot_origin_id=target['robot_origin_id'])
            path = directory/'calibration.json'; write_json(path, data)
            return path, data
        with patch.object(workflow, 'capture', return_value=self.root/'frame.npz') as capture, \
             patch.object(workflow, 'load_frame', return_value=SimpleNamespace(metadata={'sensor_id':'sensor'})), \
             patch.object(workflow, 'calibrate_view', side_effect=fake_calibrate) as calibrate, \
             patch.object(workflow.cli, 'cloud', side_effect=fake_cloud), \
             patch.object(workflow, 'finish_session') as finish:
            if capture_errors: capture.side_effect = [ValueError('sensor disconnected'), self.root/'frame.npz']
            result = workflow.run(self.args, self.terminal(answers))
            manifest=finish.call_args.args[1] if finish.called else json.loads(next(self.args.output_root.glob('*/session.json')).read_text())
            return result, capture, calibrate, manifest

    def test_reuse_requires_mount_confirmation_and_keeps_pose(self):
        result, capture, calibrate, manifest = self.run_flow(['no','no','1','cam','yes','0',''])
        self.assertEqual(result, 0); calibrate.assert_not_called()
        self.assertEqual(capture.call_args.args[1], 'fixed_mount')
        self.assertTrue(manifest['views'][0]['calibration_reused'])

    def test_moved_camera_forces_recalibration(self):
        _, capture, calibrate, manifest = self.run_flow(['no','no','1','cam','no','yes','1','yes','0',''])
        calibrate.assert_called_once()
        self.assertNotEqual(capture.call_args.args[1], 'fixed_mount')
        self.assertFalse(manifest['views'][0]['calibration_reused'])

    def test_unknown_named_camera_is_calibrated_before_cloud(self):
        _, _, calibrate, manifest = self.run_flow(['no','no','1','new_camera','yes','1','yes','0',''])
        calibrate.assert_called_once()
        registry = workflow.Registry(self.args.calibrations)
        self.assertIn('new_camera', registry.data['cameras'])
        self.assertFalse(manifest['views'][0]['calibration_reused'])

    def test_calibration_mode_finishes_on_done(self):
        result, _, calibrate, manifest = self.run_flow(['yes','no','new_placement','2','yes','1','-.005 -.400 -.517','yes','yes','cam','0','','done','done','no'])
        self.assertEqual(result,0); calibrate.assert_called_once()
        self.assertEqual(len(manifest['calibrations']),1)
        self.assertEqual(manifest['views'],[])
        self.assertEqual(manifest['status'],'setup_complete')

    def test_operator_quit_preserves_stopped_session(self):
        self.assertEqual(workflow.run(self.args, self.terminal(['yes','no','q'])),130)
        session = next(self.args.output_root.glob('*/session.json'))
        self.assertEqual(json.loads(session.read_text())['status'],'stopped')

    def test_failed_capture_retries_without_replacing_earlier_attempt(self):
        result, capture, calibrate, manifest = self.run_flow(['yes','no','new_placement','2','yes','1','-.005 -.400 -.517','yes','yes','cam','0','','yes','','done','done','no'], capture_errors=True)
        self.assertEqual(result,0); self.assertEqual(capture.call_count,2)
        calibrate.assert_called_once()
        self.assertEqual([a['status'] for a in manifest['attempts']],['failed','complete'])
        self.assertNotEqual(manifest['attempts'][0]['directory'],manifest['attempts'][1]['directory'])

    def test_failed_strict_calibration_cannot_be_reused(self):
        data = dict(self.data, report=dict(self.data['report'], numerical_checks_passed=False))
        write_json(self.calibration, data); self.registry.put('cam', self.calibration)
        profile = self.registry.data['cameras']['cam']
        workflow.validate_profile(profile,self.target,strict=False)
        with self.assertRaises(ValueError): workflow.validate_profile(profile,self.target,strict=True)

    def test_discrete_orientation_handles_missing_measured_centers(self):
        robot = target_points(self.target)
        permutation = np.r_[np.rot90(np.arange(9).reshape(3,3)).ravel(),
                            np.rot90(np.arange(9).reshape(3,3)).ravel()+9]
        indices = np.delete(np.arange(18), [2,12])
        camera = robot[permutation[indices]]-[.2,.1,1]
        mapped, audit = infer_orientation(camera, indices, self.target)
        np.testing.assert_array_equal(mapped, permutation[indices])
        self.assertLess(audit['best_rms_m'],1e-10)

    def test_grid_order_does_not_depend_on_image_row_sorting(self):
        grid = np.array([[x,y] for y in range(3) for x in range(3)],float)
        image = grid @ np.array([[18,12],[-15,14]])+[300,300]
        ordered = order_grid(image[[4,7,2,6,0,8,5,1,3]])
        # Rows/columns must have consistent affine increments, with all measured centers used.
        arranged = ordered.reshape(3,3,2)
        np.testing.assert_allclose(np.diff(arranged,axis=0)[0], np.diff(arranged,axis=0)[1])
        np.testing.assert_allclose(np.diff(arranged,axis=1)[:,0], np.diff(arranged,axis=1)[:,1])


if __name__ == '__main__': unittest.main()
