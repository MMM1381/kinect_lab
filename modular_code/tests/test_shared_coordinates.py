"""Reversible shared-frame bases and invariant robot/source-row coordinates."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

import test_processing
from kinect_pipeline.lab import record
from kinect_pipeline.processing import RecipeEngine, default_recipe, validate_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.shared_coordinates import rebase_recipe, rebase_arrays, shared_cloud_output
from kinect_pipeline.robot_coordinates import RobotCoordinateTransform, with_robot_transform, cloud_robot_transform
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.raw_scene import digest
from kinect_pipeline.robot_service import RobotService
from kinect_pipeline.webapp import create_app
from test_multi_ball_alignment import features
from kinect_pipeline.transforms import RigidTransform


class SharedCoordinatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = test_processing.ProcessingTests
        fixture.setUpClass()
        cls.lab, cls.raw, cls.scene, cls.wid = fixture.lab, fixture.raw, fixture.scene, fixture.wid
        cls.baseline = deepcopy(cls.lab.workspace(cls.wid))

    @classmethod
    def tearDownClass(cls):
        test_processing.ProcessingTests.tearDownClass()

    def setUp(self):
        self.lab.store.save('workspace', deepcopy(self.baseline), replace=True)

    def save_result(self, recipe, result):
        service = ProcessingService(self.lab)
        self.addCleanup(service.shutdown)
        value = record(self.wid, scene_id=self.scene['id'], editor_id='basis-test', status='complete')
        self.lab.store.save('processing_preview', value)
        service.results[value['id']] = result
        service.latest[(self.wid, 'basis-test')] = value['id']
        return service.save(self.wid, value['id'], 'Basis test')

    def test_legacy_defaults_and_explicit_validation(self):
        old = default_recipe('raw'); old.pop('shared_frame_handedness')
        self.assertEqual(validate_recipe(old)['shared_frame_handedness'], 'right')
        with self.assertRaisesRegex(ValueError, 'handed'):
            self.lab.set_shared_handedness(self.wid, 'sideways')
        before = self.lab.workspace(self.wid)
        after = self.lab.set_shared_handedness(self.wid, 'left')
        self.assertEqual(after['shared_frame']['id'], before['shared_frame']['id'])
        self.assertEqual(after['cameras'], before['cameras'])
        self.assertEqual(after['robot_anchor_epoch'], before['robot_anchor_epoch'])

    def test_bases_only_flip_z_without_mutating_native_archive(self):
        recipe = default_recipe('raw'); engine = RecipeEngine()
        original = self.raw.points.copy()
        right = engine.run(self.raw, recipe)
        left = engine.run(self.raw, rebase_recipe(recipe, 'left'))
        np.testing.assert_array_equal(left['points'], right['points'] * [1, 1, -1])
        np.testing.assert_array_equal(left['source_raw_indices'], right['source_raw_indices'])
        np.testing.assert_array_equal(left['colors'], right['colors'])
        np.testing.assert_array_equal(self.raw.points, original)
        restored = engine.run(self.raw, rebase_recipe(left['recipe'], 'right'))
        np.testing.assert_array_equal(restored['points'], right['points'])

    def test_crops_polygons_plane_side_and_voxels_keep_the_same_physical_rows(self):
        for footprint in ('xy', 'xz', 'yz'):
            with self.subTest(footprint=footprint):
                recipe = default_recipe('raw')
                recipe['steps']['box'].update(enabled=True, min_m=[-.15, -.15, -.02], max_m=[.18, .18, .10])
                recipe['steps']['polygon'].update(enabled=True, plane=footprint,
                    vertices=[[-.15, -.15], [.18, -.15], [.18, .18], [-.15, .18]], min_m=-.15, max_m=.18)
                recipe['steps']['plane'].update(enabled=True, mode='picked', axis='z',
                    points=[[0,0,0], [.1,0,0], [0,.1,0]], remove_negative=True, tolerance_mm=3.)
                recipe['steps']['voxel'].update(enabled=True, size_mm=5.)
                engine = RecipeEngine(); right = engine.run(self.raw, recipe)
                self.assertGreater(len(right['points']), 100)
                left_recipe = rebase_recipe(recipe, 'left')
                left = engine.run(self.raw, left_recipe)
                np.testing.assert_array_equal(right['source_raw_indices'], left['source_raw_indices'])
                np.testing.assert_array_equal(left['points'], right['points'] * [1,1,-1])
                self.assertEqual(rebase_recipe(left_recipe, 'right'), recipe)

    def test_saved_left_temporal_interpolated_cloud_preserves_sources_and_robot_output(self):
        recipe = default_recipe('raw')
        recipe['steps']['temporal_fusion']['enabled'] = True
        recipe['steps']['upsample'].update(enabled=True, spacing_mm=1., max_added=200)
        recipe = rebase_recipe(recipe, 'left')
        result = RecipeEngine().run(self.raw, recipe)
        self.assertGreater(result['is_generated'].sum(), 0)
        scene = self.save_result(recipe, result)
        _,_,_,base,_,_ = read_session(self.lab.store.artifact(scene['session']))
        self.assertEqual(base['meta']['shared_frame_handedness'], 'left')
        np.testing.assert_array_equal(base['points'], result['points'])
        expected = RobotCoordinateTransform(Rotation.from_euler('xyz', [3,5,-9], degrees=True).as_matrix()
                                            @ np.diag([1.,1.,-1.]), np.array([.1,-.2,-.4]), .95)
        registration = with_robot_transform(record(self.wid, shared_frame_id=self.raw.frame_id,
            robot_origin_id='test-origin', robot_frame='robot_base', synthetic=True), expected)
        self.lab.store.save('robot_registration', registration)
        workspace = self.lab.workspace(self.wid)
        workspace.update(robot_registration_id=registration['id'], robot_confirmed_run_id=self.lab.run_id)
        self.lab.store.save('workspace', workspace, replace=True)
        output = self.lab.export_robot(self.wid, scene['id'])
        _,_,_,robot,_,_ = read_session(self.lab.store.artifact(output['session']))
        canonical_points = result['points'] * [1,1,-1]
        np.testing.assert_allclose(robot['points'], expected.apply(canonical_points), atol=2e-7)
        info = RobotService(self.lab).cloud_info(self.wid, scene['id'])
        picked = RobotService(self.lab).point(self.wid, scene['id'], 5, info['registration_id'], info['cloud_sha256'])
        np.testing.assert_allclose(picked['xyz_m'], robot['points'][5], atol=2e-7)
        self.lab.set_shared_handedness(self.wid, 'left')
        np.testing.assert_allclose(cloud_robot_transform(registration, base['meta']).apply(base['points']), robot['points'], atol=2e-7)

    def test_multiball_corrections_are_applied_before_the_shared_basis(self):
        recipe = default_recipe('raw')
        recipe['steps']['multi_ball_alignment'].update(enabled=True, source_scene_id=self.scene['id'],
            reference_camera_id='1', boxes={c:[[100,100,150,150],[200,200,250,250],[300,100,350,150]] for c in ('1','2')})
        centers = np.array([[0,0,0],[.15,0,.03],[.02,.15,.1]])
        correction = RigidTransform(Rotation.from_euler('z', 1., degrees=True).as_matrix(), [.005,-.002,.003])
        engine = RecipeEngine()
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball', side_effect=features(centers)+features(correction.inverse().apply(centers))):
            right = engine.run(self.raw, recipe)
            left = engine.run(self.raw, rebase_recipe(recipe, 'left'))
        np.testing.assert_array_equal(left['points'], right['points'] * [1,1,-1])
        scene = self.save_result(left['recipe'], left)
        _,_,_,base,_,_ = read_session(self.lab.store.artifact(scene['session']))
        np.testing.assert_array_equal(base['points'], left['points'])

    def test_existing_saved_scene_can_export_both_bases_without_rewriting_sources(self):
        original_hash = digest(self.lab.store.artifact(self.scene['cloud']))
        left = shared_cloud_output(self.lab, self.wid, self.scene['id'], 'left', 'cloud')
        viewer = shared_cloud_output(self.lab, self.wid, self.scene['id'], 'left', 'viewer')
        self.assertIn('left-handed', viewer.read_text())
        with np.load(left, allow_pickle=False) as bundle:
            np.testing.assert_array_equal(bundle['points'], self.raw.points * [1,1,-1])
            restored = rebase_arrays({k:bundle[k] for k in bundle.files}, 'right')
            np.testing.assert_array_equal(restored['points'], self.raw.points)
        self.assertEqual(digest(self.lab.store.artifact(self.scene['cloud'])), original_hash)
        self.assertEqual(shared_cloud_output(self.lab,self.wid,self.scene['id'],'right','cloud'), self.lab.store.artifact(self.scene['cloud']))

    def test_api_basis_switch_and_processing_geometry_conversion(self):
        app = create_app(self.lab.store.root, self.lab.acquisition)
        self.addCleanup(app.extensions['processing'].shutdown); self.addCleanup(app.extensions['jobs'].shutdown)
        client = app.test_client(); headers = {'X-Lab-Token':app.config['LAB_TOKEN']}
        response = client.post(f'/api/workspaces/{self.wid}/action', json=dict(action='shared-handedness', handedness='left'), headers=headers)
        self.assertEqual(response.status_code, 200)
        response = client.get(f'/api/workspaces/{self.wid}/processing/{self.scene["id"]}')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['recipe']['shared_frame_handedness'], 'left')
        cloud = client.get(f'/api/workspaces/{self.wid}/shared-cloud/{self.scene["id"]}/cloud?handedness=left')
        self.assertEqual(cloud.status_code, 200); cloud.close()
        recipe = default_recipe('raw'); recipe['steps']['box']['min_m'][2] = -.02
        response = client.post('/api/processing/handedness', json=dict(recipe=recipe,handedness='left'),headers=headers)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json['steps']['box']['max_m'][2], .02)
        self.assertEqual(client.post('/api/processing/handedness',json=dict(recipe=recipe,handedness='invalid'),headers=headers).status_code,400)


if __name__ == '__main__':
    unittest.main()
