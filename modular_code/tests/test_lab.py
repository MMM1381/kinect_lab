"""Persistent camera frames, reference-camera transfer, robot origins, and scene provenance."""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from kinect_pipeline.lab import Lab
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.shared_calibration import grid_points
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.shared_calibration import compare_layout
from kinect_pipeline.acquisition import hardware_lock, Progress


def demo_pixels(acquisition,workspace,camera_id,kind='setup'):
    from scipy.spatial.transform import Rotation
    from kinect_pipeline.transforms import RigidTransform
    points=grid_points(workspace['shared_frame']['spacing_m'])
    if kind in ('verify','recalibrate'):
        points=RigidTransform(Rotation.from_euler('z',13,degrees=True).as_matrix(),[.018,-.012,0]).apply(points)
    points=acquisition.pose(camera_id).inverse().apply(points)
    return np.column_stack((points[:,0]/points[:,2]*625+320,-points[:,1]/points[:,2]*625+240)).tolist()


class LabTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.acquisition=SimulatedAcquisition()
        self.lab=Lab(self.temporary.name,self.acquisition,run_id='test-run')
        self.workspace=self.lab.create_workspace('Test bench',2)
        self.wid=self.workspace['id']

    def observe(self,round_info,camera):
        self.acquisition.connect(camera)
        capture=self.lab.capture(self.wid,camera,'grid',round_id=round_info['id'],stationary_confirmed=True,pairs=3)
        pixels=demo_pixels(self.acquisition,self.workspace,camera,round_info['kind'])
        return self.lab.observe_grid(self.wid,round_info['id'],capture['id'],pixels)

    def calibrate_all(self):
        operation=self.lab.begin_round(self.wid,'setup',axes_confirmed=True)
        for camera in ('1','2'):
            observation=self.observe(operation,camera)
            profile=self.lab.fit_camera(self.wid,observation['id'])
            self.assertTrue(profile['report']['numerical_checks_passed'],profile['report'])
            self.lab.activate_calibration(self.wid,profile['id'])
        self.lab.close_round(self.wid,operation['id'])

    def robot(self):
        self.acquisition.connect('1')
        capture=self.lab.capture(self.wid,'1','anchor',pairs=3)
        anchor=self.lab.anchor(self.wid,capture['id'],demo_pixels(self.acquisition,self.workspace,'1')[0])
        robot=np.asarray(anchor['shared_point_m'])+[.12,-.21,.34]
        with self.assertRaises(ValueError):
            self.lab.register_robot(self.wid,anchor['id'],robot,axes_confirmed=False,tcp_confirmed=True)
        registration=self.lab.register_robot(self.wid,anchor['id'],robot*1000,units='mm',axes_confirmed=True,tcp_confirmed=True)
        np.testing.assert_allclose(registration['translation_m'],[.12,-.21,.34],atol=1e-10)
        with self.assertRaises(ValueError): self.lab.check_robot(self.wid,anchor['id'],robot)
        other=self.lab.anchor(self.wid,capture['id'],demo_pixels(self.acquisition,self.workspace,'1')[-1])
        other_robot=np.asarray(other['shared_point_m'])+[.12,-.21,.34]
        check=self.lab.check_robot(self.wid,other['id'],other_robot+[.01,0,0])
        self.assertAlmostEqual(check['distance_m'],.01)
        return registration

    def test_sensor_binding_and_confirmation_guards(self):
        with self.assertRaises(ValueError): self.lab.create_workspace('Too many',5)
        with self.assertRaises(ValueError): self.lab.begin_round(self.wid,'setup')
        self.lab.capture(self.wid,'1',pairs=3)
        with self.assertRaises(ValueError): self.lab.capture(self.wid,'2',pairs=3)
        with self.assertRaises(ValueError): self.lab.capture(self.wid,'1','scene',pairs=3)

    def test_camera_profiles_survive_robot_restart_and_application_restart(self):
        self.calibrate_all(); registration=self.robot()
        original=self.lab.workspace(self.wid)
        self.lab.robot_changed(self.wid)
        for camera in ('1','2'): self.lab.profile(self.lab.workspace(self.wid),camera)
        with self.assertRaises(ValueError): self.lab.robot_registration(self.lab.workspace(self.wid))
        restored=Lab(self.temporary.name,self.acquisition,run_id='tomorrow')
        with self.assertRaises(ValueError): restored.profile(restored.workspace(self.wid),'1')
        restored.confirm_mounts(self.wid)
        for camera in ('1','2'):
            self.assertEqual(restored.profile(restored.workspace(self.wid),camera)['id'],original['cameras'][camera]['calibration_id'])
        with self.assertRaises(ValueError): restored.robot_registration(restored.workspace(self.wid))
        old_anchor=restored.store.get('anchor',registration['anchor_id'])
        with self.assertRaisesRegex(ValueError,'fresh'):
            restored.anchor(self.wid,old_anchor['capture_id'],old_anchor['rgb_pixel_xy'])
        with self.assertRaisesRegex(ValueError,'fresh'):
            restored.register_robot(self.wid,old_anchor['id'],registration['robot_point_m'],
                                    axes_confirmed=True,tcp_confirmed=True)
        restored.robot_changed(self.wid,unchanged=True)
        self.assertEqual(restored.robot_registration(restored.workspace(self.wid))['id'],registration['id'])
        profile=restored.profile(restored.workspace(self.wid),'1')
        restored.store.artifact(profile['path']).write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):
            restored.profile(restored.workspace(self.wid),'1')

    def test_moved_camera_uses_relocated_grid_and_preserves_other_profile_and_robot_offset(self):
        self.calibrate_all(); registration=self.robot()
        original=self.lab.workspace(self.wid)
        reference_id=original['cameras']['1']['calibration_id']
        self.acquisition.move('2')
        operation=self.lab.begin_round(self.wid,'recalibrate',['2'],reference_camera_id='1')
        self.observe(operation,'1')
        observation=self.observe(operation,'2')
        profile=self.lab.fit_camera(self.wid,observation['id'])
        self.assertTrue(profile['report']['numerical_checks_passed'])
        self.lab.activate_calibration(self.wid,profile['id'])
        current=self.lab.workspace(self.wid)
        self.assertEqual(current['shared_frame']['id'],original['shared_frame']['id'])
        self.assertEqual(current['cameras']['1']['calibration_id'],reference_id)
        self.assertEqual(self.lab.robot_registration(current)['id'],registration['id'])
        np.testing.assert_allclose(profile['t'],self.acquisition.pose('2').t,atol=.004)
        np.testing.assert_allclose(profile['R'],self.acquisition.pose('2').R,atol=.004)

    def test_layout_check_detects_moved_camera_without_rewriting_profiles(self):
        self.calibrate_all()
        operation=self.lab.begin_round(self.wid,'verify')
        for camera in ('1','2'): self.observe(operation,camera)
        report=self.lab.verify_layout(self.wid,operation['id'])
        self.assertEqual(report['status'],'consistent')
        before=self.lab.workspace(self.wid)['cameras']
        self.acquisition.move('2')
        operation=self.lab.begin_round(self.wid,'verify')
        for camera in ('1','2'): self.observe(operation,camera)
        report=self.lab.verify_layout(self.wid,operation['id'])
        self.assertEqual(report['status'],'review'); self.assertTrue(report['ambiguous'])
        self.assertEqual(before['1']['calibration_id'],self.lab.workspace(self.wid)['cameras']['1']['calibration_id'])
        self.assertEqual(before['2']['calibration_id'],self.lab.workspace(self.wid)['cameras']['2']['calibration_id'])

    def test_shared_scene_and_robot_export_preserve_extraction_provenance(self):
        self.calibrate_all(); self.robot()
        scene=self.lab.begin_scene(self.wid,'Blocks',['1','2'])
        for camera in ('1','2'):
            self.acquisition.connect(camera)
            self.lab.capture(self.wid,camera,'scene',scene_id=scene['id'],stationary_confirmed=True,pairs=3)
        scene=self.lab.finish_scene(self.wid,scene['id'])
        _,_,_,shared,_,_=read_session(self.lab.store.artifact(scene['session']))
        self.assertEqual(shared['meta']['frame_kind'],'shared')
        exported=self.lab.export_robot(self.wid,scene['id'])
        _,_,_,robot,_,_=read_session(self.lab.store.artifact(exported['session']))
        self.assertEqual(robot['meta']['frame_kind'],'robot')
        np.testing.assert_allclose(robot['points'],shared['points']+[.12,-.21,.34],atol=1e-7)
        self.lab.robot_changed(self.wid)
        with self.assertRaises(ValueError): self.lab.export_robot(self.wid,scene['id'])

    def test_new_shared_frame_invalidates_old_camera_and_robot_registrations(self):
        self.calibrate_all(); self.robot()
        before=self.lab.workspace(self.wid)['shared_frame']['id']
        self.lab.reset_shared_frame(self.wid)
        self.assertNotEqual(before,self.lab.workspace(self.wid)['shared_frame']['id'])
        with self.assertRaises(ValueError): self.lab.profile(self.lab.workspace(self.wid),'1')
        with self.assertRaises(ValueError): self.lab.robot_registration(self.lab.workspace(self.wid))

    def test_partial_capture_sequences_require_physical_resume_after_server_restart(self):
        operation=self.lab.begin_round(self.wid,'setup',axes_confirmed=True)
        observation=self.observe(operation,'1')
        profile=self.lab.fit_camera(self.wid,observation['id'])
        self.lab.activate_calibration(self.wid,profile['id'])
        self.lab=Lab(self.temporary.name,self.acquisition,run_id='another-visit')
        self.lab.confirm_mounts(self.wid)
        self.acquisition.connect('2')
        with self.assertRaisesRegex(ValueError,'same pose'):
            self.lab.capture(self.wid,'2','grid',round_id=operation['id'],stationary_confirmed=True,pairs=3)
        self.lab.resume(self.wid,'round',operation['id'])
        observation=self.observe(operation,'2')
        profile=self.lab.fit_camera(self.wid,observation['id'])
        self.lab.activate_calibration(self.wid,profile['id'])
        scene=self.lab.begin_scene(self.wid,'Partial scene',['1','2'])
        self.acquisition.connect('1')
        self.lab.capture(self.wid,'1','scene',scene_id=scene['id'],stationary_confirmed=True,pairs=3)
        self.lab=Lab(self.temporary.name,self.acquisition,run_id='following-visit')
        self.lab.confirm_mounts(self.wid);self.acquisition.connect('2')
        with self.assertRaisesRegex(ValueError,'physical scene'):
            self.lab.capture(self.wid,'2','scene',scene_id=scene['id'],stationary_confirmed=True,pairs=3)
        self.lab.resume(self.wid,'scene',scene['id'])
        self.lab.capture(self.wid,'2','scene',scene_id=scene['id'],stationary_confirmed=True,pairs=3)
        self.assertEqual(set(self.lab.store.get('scene',scene['id'])['captures']),{'1','2'})


class SharedMathTests(unittest.TestCase):
    def test_consensus_suggests_one_outlier_without_claiming_absolute_motion(self):
        definition=dict(spacing_m=[.057,.057],sheet_count=1,second_offset_m=[0,.215,.111])
        points=grid_points()
        observations={str(i):dict(camera_points_m=(points+([.02,0,0] if i==4 else [0,0,0])).tolist(),
                                   point_indices=list(range(9))) for i in range(1,5)}
        calibrations={str(i):dict(R=np.eye(3).tolist(),t=[0,0,0]) for i in range(1,5)}
        report=compare_layout(observations,calibrations,definition)
        self.assertEqual(report['suspect_cameras'],['4']); self.assertFalse(report['ambiguous'])
        for observation in observations.values():
            observation['camera_points_m']=(points+[.1,.2,.3]).tolist()
        report=compare_layout(observations,calibrations,definition)
        self.assertEqual(report['status'],'consistent'); self.assertFalse(report['physical_accuracy_verified'])

    def test_hardware_access_is_exclusive_and_cancellation_is_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            with hardware_lock(root):
                with self.assertRaises(ValueError):
                    with hardware_lock(root): pass
        with self.assertRaises(InterruptedError): Progress(cancelled=lambda:True).check()


if __name__=='__main__': unittest.main()
