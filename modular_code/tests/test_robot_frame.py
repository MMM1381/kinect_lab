"""Metric target geometry, guided lifecycle, rigid exports and exact point lookup."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from kinect_pipeline.robot_target import target_candidates, measure_target, solve_robot_points
from kinect_pipeline.robot_service import RobotService
from kinect_pipeline.robot_coordinates import (registration_transform, cloud_robot_transform,
    RobotCoordinateTransform, fit_robot_coordinates, metadata_robot_transform, fit_median_scale_robot)
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline.lab import Lab, record
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.processing import default_recipe, RecipeEngine
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.webapp import create_app
from test_sphere_alignment import seed_sphere
from test_multi_ball_alignment import features

TARGETS=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.12,.13,.04],[.03,.04,.08],
                  [.15,.02,.12],[.10,.15,.12],[.02,.15,.05],[.17,.12,.02],[.07,.08,.16]])
TRUE=RigidTransform(Rotation.from_euler('xyz',[3,-2,5],degrees=True).as_matrix(),[.15,-.12,.10])


def target_frame(color=(15,15,15), tilt=True):
    yy,xx=np.indices((480,640));rays=np.stack(((xx-320)/625,-(yy-240)/625,np.ones_like(xx)),axis=-1)
    center=np.array([.04,.02,1.1]);rotation=Rotation.from_euler('xy',[35,15] if tilt else [0,0],degrees=True).as_matrix()
    normal=rotation[:,2];depth=center@normal/(rays@normal)
    depth_mm=np.rint(depth*1000).astype(np.uint16)
    xyz=(rays*(depth_mm/1000)[...,None]).astype('float32')
    angle=np.linspace(0,2*np.pi,360)
    circle=center+.03*(np.cos(angle)[:,None]*rotation[:,0]+np.sin(angle)[:,None]*rotation[:,1])
    # Deliberately different RGB/depth grids: a mapping offset must be respected.
    edge=np.column_stack((circle[:,0]/circle[:,2]*625+332,-circle[:,1]/circle[:,2]*625+233))
    rgb=np.full((480,640,3),238,np.uint8);cv2.fillConvexPoly(rgb,np.rint(edge).astype('int32'),color)
    frame=SimpleNamespace(rgb=rgb,xyz_m=xyz,depth_mm=depth_mm,color_uv=np.stack((xx+12,yy-7),axis=-1).astype('int32'))
    box=[* (edge.min(0)-6),* (edge.max(0)+6)]
    return frame,center,box


class TargetTests(unittest.TestCase):
    def test_planar_samples_cannot_certify_robot_handedness(self):
        points=TARGETS.copy();points[:,2]=0
        samples=[dict(shared_center_m=p.tolist(),robot_target_m=TRUE.apply(p).tolist()) for p in points]
        _,report=solve_robot_points(samples)
        self.assertLess(report['rms_mm'],1e-6)
        self.assertFalse(report['handedness_observable'])
        self.assertFalse(report['numerical_checks_passed'])

    def test_opposite_handedness_and_uniform_scale_are_separate_from_rotation(self):
        basis=np.diag([-1.,1.,1.])
        expected=RobotCoordinateTransform(TRUE.R @ basis,TRUE.t)
        samples=[dict(shared_center_m=p.tolist(),robot_target_m=expected.apply(p).tolist()) for p in TARGETS]
        fitted,report=solve_robot_points(samples)
        np.testing.assert_allclose(fitted.R,expected.R,atol=1e-12)
        np.testing.assert_allclose(fitted.rotation,TRUE.R,atol=1e-12)
        np.testing.assert_allclose(fitted.inverse().apply(fitted.apply(TARGETS)),TARGETS,atol=1e-12)
        self.assertTrue(report['handedness_change'])
        self.assertTrue(report['numerical_checks_passed'])
        self.assertTrue(report['scale_applied'])
        self.assertAlmostEqual(report['scale'],1.)
        np.testing.assert_allclose(metadata_robot_transform({'robot_transform':fitted.to_dict()}).R,expected.R)
        with self.assertRaisesRegex(ValueError,'determinant'):
            RigidTransform(expected.R,expected.t)
        with self.assertRaisesRegex(ValueError,'scale'):
            RobotCoordinateTransform(expected.R*1.05,expected.t)
        damaged=fitted.to_dict();damaged['source_basis_change']=np.eye(3).tolist()
        with self.assertRaisesRegex(ValueError,'disagrees'):
            metadata_robot_transform({'robot_transform':damaged})
        for axis in range(3):
            other_basis=np.eye(3);other_basis[axis,axis]=-1
            other=fit_robot_coordinates(TARGETS,TRUE.apply(TARGETS @ other_basis))
            np.testing.assert_allclose(other.source_basis_change,other_basis)
            np.testing.assert_allclose(other.rotation,TRUE.R,atol=1e-12)
        for sample in samples:
            sample['robot_target_m']=(np.array(sample['robot_target_m'])*.9).tolist()
        _,scaled=solve_robot_points(samples)
        self.assertTrue(scaled['numerical_checks_passed'])
        self.assertAlmostEqual(scaled['scale'],.9)

    def test_median_210_scales_then_fixed_scale_fit_and_nested_holdout(self):
        expected=RobotCoordinateTransform(TRUE.R @ np.diag([1.,1.,-1.]),TRUE.t,.94)
        target=expected.apply(TARGETS)
        target+=np.random.default_rng(14).normal(0,.0005,target.shape)
        samples=[dict(shared_center_m=p.tolist(),robot_target_m=q.tolist()) for p,q in zip(TARGETS,target)]
        mapping,report=solve_robot_points(samples)
        folds=report['scale_estimation']
        self.assertEqual(folds['valid_groups'],210)
        self.assertEqual(folds['training_count'],6)
        self.assertEqual(folds['validation_count'],4)
        self.assertFalse(folds['validation_used_for_scale_selection'])
        self.assertAlmostEqual(mapping.scale,float(np.median(folds['scales'])))
        self.assertAlmostEqual(mapping.scale,.94,delta=.004)
        np.testing.assert_allclose(mapping.t,target.mean(0)-mapping.scale*(mapping.R @ TARGETS.mean(0)))
        np.testing.assert_allclose(mapping.inverse().apply(mapping.apply(TARGETS)),TARGETS,atol=1e-12)
        self.assertEqual(report['external_validation']['status'],'pending')
        samples[0]['robot_target_m'][0]+=.01
        _,changed=solve_robot_points(samples)
        self.assertAlmostEqual(report['leave_one_out_scale_factors'][0],changed['leave_one_out_scale_factors'][0])
        self.assertNotAlmostEqual(report['scale'],changed['scale'],places=5)

    def test_black_disk_with_blue_paper_cast_and_sensor_noise(self):
        frame, center, box = target_frame()
        disk = frame.rgb[..., 0] < 100
        frame.rgb[:] = [185, 205, 245]
        frame.rgb[disk] = [18, 40, 65]
        noise = np.random.default_rng(42).normal(0, 5, frame.rgb.shape)
        frame.rgb = np.clip(frame.rgb.astype(float) + noise, 0, 255).astype('uint8')
        candidates = target_candidates(frame.rgb, box=box)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]['appearance']['kind'], 'dark')
        measured = measure_target([frame] * 12, candidates[0])
        np.testing.assert_allclose(measured['camera_center_m'], center, atol=.0015)
        automatic = target_candidates(frame.rgb, measured['appearance'])
        self.assertEqual(len(automatic), 1)
        np.testing.assert_allclose(automatic[0]['ellipse'][0], candidates[0]['ellipse'][0])
        legacy = target_candidates(frame.rgb, {'kind': 'dark', 'max_value': 100})
        self.assertEqual(len(legacy), 1)

    def test_tinted_disk_hypotheses_do_not_create_duplicate_candidates(self):
        frame, _, box = target_frame(color=(18, 40, 65))
        self.assertEqual(len(target_candidates(frame.rgb, box=box)), 1)
        with self.assertRaisesRegex(ValueError, 'No complete target disk'):
            target_candidates(frame.rgb, box=[* (np.array(box[:2]) + 15), * (np.array(box[2:]) - 15)])

    def test_black_red_green_blue_perspective_centers_and_native_mapping(self):
        for color in [(15,15,15),(220,25,25),(20,170,35),(25,50,220)]:
            with self.subTest(color=color):
                frame,center,box=target_frame(color)
                candidate=target_candidates(frame.rgb,box=box)[0]
                result=measure_target([frame]*12,candidate)
                np.testing.assert_allclose(result['camera_center_m'],center,atol=.0015)
                self.assertLess(abs(result['radius_mm']-30),1.5)
                self.assertTrue(target_candidates(frame.rgb,result['appearance']))
                self.assertEqual(result['appearance']['kind'],'dark' if color==(15,15,15) else 'color')

    def test_missing_depth_and_missing_disk_are_rejected(self):
        frame,_,box=target_frame();candidate=target_candidates(frame.rgb,box=box)[0]
        frame.depth_mm[:]=0
        with self.assertRaisesRegex(ValueError,'depth'):
            measure_target([frame]*12,candidate)
        with self.assertRaisesRegex(ValueError,'disk'):
            target_candidates(np.full((480,640,3),238,np.uint8),box=box)

    def test_rigid_fit_no_scale_and_outlier_diagnostics(self):
        samples=[dict(shared_center_m=p.tolist(),robot_target_m=TRUE.apply(p).tolist()) for p in TARGETS]
        mapping,report=solve_robot_points(samples)
        np.testing.assert_allclose(mapping.R,TRUE.R,atol=1e-12)
        np.testing.assert_allclose(mapping.t,TRUE.t,atol=1e-12)
        self.assertTrue(report['numerical_checks_passed'])
        samples[0]['robot_target_m'][0]+=.04
        _,bad=solve_robot_points(samples)
        self.assertFalse(bad['numerical_checks_passed'])
        self.assertGreater(bad['max_error_mm'],15)
        with self.assertRaisesRegex(ValueError,'ten'):
            solve_robot_points(samples[:9])
        samples[0]=deepcopy(samples[1])
        with self.assertRaisesRegex(ValueError,'1.5 cm'):
            solve_robot_points(samples)


class RobotFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.lab,cls.scene=seed_sphere(cls.temp.name);cls.wid=cls.scene['workspace_id']
        cls.lab.acquisition.connect('1');cls.lab.acquisition.target_color_rgb=(15,15,15)
        cls.service=RobotService(cls.lab);session=cls.service.start(cls.wid,'1',9.5)
        for index,target in enumerate(TARGETS,1):
            small=(TRUE.apply(target)+[0,0,.095])*100
            session=cls.service.capture(cls.wid,session['id'],index,small)
            if index==1:
                center=cls.lab.acquisition.pose('1').inverse().apply(target)
                pixel=np.array([625*center[0]/center[2]+320,-625*center[1]/center[2]+240]);r=625*.025/center[2]
                session=cls.service.measure(cls.wid,session['id'],[* (pixel-r-8),* (pixel+r+8)])
            assert session['pending']['measurement'],session['pending']['error']
            np.testing.assert_allclose(session['pending']['robot_target_m'],TRUE.apply(target),atol=1e-12)
            session=cls.service.accept(cls.wid,session['id'])
        cls.session=cls.service.fit(cls.wid,session['id'])
        cls.registration=cls.service.activate(cls.wid,session['id'])
        cls.baseline=deepcopy(cls.lab.workspace(cls.wid))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.lab.store.save('workspace',deepcopy(self.baseline),replace=True)
        self.lab.store.save('robot_calibration',deepcopy(self.session),replace=True)

    def test_full_capture_fit_export_and_point_coordinates(self):
        self.assertTrue(self.session['report']['numerical_checks_passed'])
        self.assertLess(self.session['report']['rms_mm'],2)
        self.assertEqual(len(self.session['samples']),10)
        self.assertEqual(self.session['appearance']['kind'],'dark')
        mapping=registration_transform(self.registration)
        np.testing.assert_allclose(mapping.apply(TARGETS),TRUE.apply(TARGETS),atol=.003)
        exported=self.lab.export_robot(self.wid,self.scene['id'])
        _,_,_,base,_,_=read_session(self.lab.store.artifact(exported['session']))
        with np.load(self.lab.store.artifact(self.scene['cloud'])) as original:
            np.testing.assert_allclose(base['points'],mapping.apply(original['points']),atol=2e-7)
        info=self.service.cloud_info(self.wid,self.scene['id'])
        point=self.service.point(self.wid,self.scene['id'],15,info['registration_id'],info['cloud_sha256'])
        np.testing.assert_allclose(point['xyz_m'],base['points'][15],atol=2e-7)
        np.testing.assert_allclose(point['xyz_cm'],np.asarray(point['xyz_m'])*100)
        packet=self.service.packet(self.wid,self.scene['id'],info['registration_id'],info['cloud_sha256']).getvalue()
        self.assertEqual(len(packet),16+min(info['points'],500000)*20)

    def test_left_handed_export_archive_and_offline_point_inspection(self):
        # A proper camera pose stays unchanged; only the robot coordinate basis changes.
        registration=dict(self.registration,source_basis_change=np.diag([-1.,1.,1.]).tolist(),scale=.94)
        self.lab.store.save('robot_registration',registration,replace=True)
        try:
            app=Lab(self.lab.store.root,self.lab.acquisition,run_id='offline-application')
            robot=RobotService(app)
            with self.assertRaisesRegex(ValueError,'origin'):
                app.robot_registration(app.workspace(self.wid))
            info=robot.cloud_info(self.wid,self.scene['id'])
            self.assertLess(np.linalg.det(info['transform']['R']),0)
            point=robot.point(self.wid,self.scene['id'],15,info['registration_id'],info['cloud_sha256'])
            exported=app.export_robot(self.wid,self.scene['id'],saved_only=True)
            _,_,_,cloud,_,_=read_session(app.store.artifact(exported['session']))
            np.testing.assert_allclose(point['xyz_m'],cloud['points'][15],atol=2e-7)
            cap=self.session['samples']['10']['capture_id']
            scene=robot.archive_capture(self.wid,cap,'Saved target capture')
            self.assertEqual(scene['source_capture_id'],cap)
            raw=load_raw(app.store.artifact(scene['raw_manifest']),scene['raw_manifest_sha256'])
            self.assertEqual(len(raw.views),1)
            self.assertEqual(len(raw.views[0]['burst']),12)
            app.robot_changed(self.wid)
            with self.assertRaisesRegex(ValueError,'origin changed'):
                robot.cloud_info(self.wid,scene['id'])
        finally:
            self.lab.store.save('robot_registration',self.registration,replace=True)

    def test_processed_temporal_multiball_and_interpolation_rotation_provenance(self):
        registration=dict(self.registration,source_basis_change=np.diag([-1.,1.,1.]).tolist(),scale=.94)
        self.lab.store.save('robot_registration',registration,replace=True)
        raw=load_raw(self.lab.store.artifact(self.scene['raw_manifest']),self.scene['raw_manifest_sha256'])
        recipe=default_recipe('raw')
        recipe['steps']['temporal_fusion']['enabled']=True
        recipe['steps']['upsample']['enabled']=True
        recipe['steps']['multi_ball_alignment'].update(enabled=True,source_scene_id=self.scene['id'],reference_camera_id='2',
            boxes={c:[[100,100,150,150],[200,200,250,250],[300,100,350,150]] for c in ('1','2')})
        centers=np.array([[0,0,0],[.15,0,.03],[.02,.15,.10]])
        correction=RigidTransform(Rotation.from_euler('z',.8,degrees=True).as_matrix(),[.004,-.003,.002])
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=features(correction.inverse().apply(centers))+features(centers)):
            result=RecipeEngine().run(raw,recipe)
        processing=ProcessingService(self.lab)
        try:
            preview=record(self.wid,scene_id=self.scene['id'],status='complete',editor_id='robot-test')
            self.lab.store.save('processing_preview',preview)
            processing.results[preview['id']]=result;processing.latest[(self.wid,'robot-test')]=preview['id']
            scene=processing.save(self.wid,preview['id'],'Old opposite-reference processed scene')
            exported=self.lab.export_robot(self.wid,scene['id'])
            _,_,_,cloud,_,_=read_session(self.lab.store.artifact(exported['session']))
            expected=cloud_robot_transform(registration,dict(multi_ball_alignment=result['report']['multi_ball_alignment']))
            np.testing.assert_allclose(cloud['points'],expected.apply(result['points']),atol=3e-7)
            self.assertTrue(cloud['is_temporal'].any())
            with self.assertRaisesRegex(ValueError,'reference camera'):
                processing.submit(self.wid,self.scene['id'],recipe,'locked-reference')
        finally:
            processing.shutdown()
            self.lab.store.save('robot_registration',self.registration,replace=True)

    def test_epoch_restart_resume_and_stale_cloud_requests(self):
        info=self.service.cloud_info(self.wid,self.scene['id'])
        app=Lab(self.lab.store.root,self.lab.acquisition,run_id='new-application')
        app.confirm_mounts(self.wid)
        robot=RobotService(app)
        with self.assertRaisesRegex(ValueError,'origin'):
            robot.resume(self.wid,self.session['id'],False)
        complete=deepcopy(self.session);complete['status']='complete'
        self.lab.store.save('robot_calibration',complete,replace=True)
        robot.resume(self.wid,self.session['id'],True)
        self.assertEqual(app.robot_registration(app.workspace(self.wid))['id'],self.registration['id'])
        app.robot_changed(self.wid)
        with self.assertRaisesRegex(ValueError,'origin changed'):
            app.robot_changed(self.wid,unchanged=True)
        with self.assertRaises(ValueError):robot.resume(self.wid,self.session['id'],True)
        with self.assertRaises(ValueError):robot.point(self.wid,self.scene['id'],0,info['registration_id'],info['cloud_sha256'])

    def test_new_session_and_reference_changes_retire_registration(self):
        workspace=self.lab.workspace(self.wid)
        profile=self.lab.store.get('calibration',workspace['cameras']['1']['calibration_id'])
        replacement=dict(profile,id='replacement-calibration')
        self.lab.store.save('calibration',replacement)
        workspace['cameras']['1']['calibration_id']=replacement['id']
        self.lab.store.save('workspace',workspace,replace=True)
        with self.assertRaisesRegex(ValueError,'calibration changed'):
            self.lab.robot_registration(workspace)
        self.lab.store.save('workspace',deepcopy(self.baseline),replace=True)
        self.service.start(self.wid,'1',9.5)
        self.assertIsNone(self.lab.workspace(self.wid)['robot_registration_id'])
        with self.assertRaisesRegex(ValueError,'No previous'):
            self.lab.robot_changed(self.wid,unchanged=True)

    def test_historical_fit_selection_does_not_activate_or_require_current_shared_frame(self):
        snapshot=self.service.save_snapshot(self.wid,self.session['id'])
        self.lab.reset_shared_frame(self.wid)
        with self.assertRaises(ValueError):
            self.service.cloud_info(self.wid,self.scene['id'])
        info=self.service.cloud_info(self.wid,self.scene['id'],snapshot['id'])
        point=self.service.point(self.wid,self.scene['id'],0,snapshot['id'],info['cloud_sha256'],snapshot['id'])
        self.assertEqual(point['registration_id'],snapshot['id'])
        exported=self.lab.export_robot(self.wid,self.scene['id'],saved_only=True,fit_id=snapshot['id'])
        read_session(self.lab.store.artifact(exported['session']))
        self.assertIsNone(self.lab.workspace(self.wid)['robot_registration_id'])
        with self.assertRaisesRegex(ValueError,'Historical'):
            self.lab.export_robot(self.wid,self.scene['id'],fit_id=snapshot['id'])
        with self.assertRaisesRegex(ValueError,'registration changed'):
            self.service.point(self.wid,self.scene['id'],0,'stale',info['cloud_sha256'],snapshot['id'])

    def test_api_guards_units_reference_and_pdf(self):
        app=create_app(self.lab.store.root,self.lab.acquisition)
        app.extensions['lab'].run_id=self.lab.run_id
        headers={'X-Lab-Token':app.config['LAB_TOKEN']};client=app.test_client()
        prefix=f'/api/workspaces/{self.wid}/robot-frame'
        try:
            info=client.get(prefix+'/cloud/'+self.scene['id']).get_json()
            response=client.post(prefix+'/point',json=dict(scene_id=self.scene['id'],index=0,registration_id=info['registration_id'],cloud_sha256=info['cloud_sha256']),headers=headers)
            self.assertEqual(response.status_code,200,response.get_json())
            self.assertEqual(client.post(prefix+'/start',json=dict(camera_id='1',offset_cm=9.5)).status_code,403)
            self.assertEqual(client.post(prefix+'/start',json=dict(camera_id='1',offset_cm=False),headers=headers).status_code,400)
            pdf=client.get('/api/robot-frame/target.pdf')
            self.assertEqual(pdf.mimetype,'application/pdf');pdf.close()
            with self.assertRaisesRegex(ValueError,'registration changed'):
                self.service.point(self.wid,self.scene['id'],0,'wrong',info['cloud_sha256'])
            settings=client.get(f'/api/workspaces/{self.wid}/processing/{self.scene["id"]}').get_json()
            self.assertEqual(settings['robot_reference_camera_id'],'1')
        finally:app.extensions['jobs'].shutdown();app.extensions['processing'].shutdown()


if __name__=='__main__':unittest.main()
