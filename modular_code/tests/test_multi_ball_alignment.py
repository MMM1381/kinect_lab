"""Rigid ball matching, editor recipes, and saved scene provenance."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from kinect_pipeline.acquisition import Progress
from kinect_pipeline.multi_ball_alignment import solve_alignment
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.processing import default_recipe, validate_recipe, RecipeEngine
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.raw_scene import load_raw, digest
from kinect_pipeline.study_import import import_study
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline.webapp import create_app
from test_sphere_alignment import seed_sphere


def features(points):
    return [dict(center_m=p.tolist(), radius_mm=210/(2*np.pi),
                 selection=dict(method='native_cap_v1')) for p in points]


class MultiBallTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[0, 0, 0], [.3, 0, .01], [.1, .25, .15], [.3, .25, .02]])
        self.correction = RigidTransform(Rotation.from_euler('z', 1, degrees=True).as_matrix(), [.005, -.007, .004])
        self.source = self.correction.inverse().apply(self.target)

    def test_arbitrary_order_four_balls_and_reference_swap(self):
        order = [2, 0, 3, 1]
        measured = {'1': features(self.target), '2': features(self.source[order])}
        report = solve_alignment(measured, '1')
        self.assertEqual(report['ball_count'], 4)
        np.testing.assert_array_equal(report['transforms']['1']['R'], np.eye(3))
        np.testing.assert_array_equal(report['transforms']['1']['t'], np.zeros(3))
        np.testing.assert_allclose(report['transforms']['2']['R'], self.correction.R, atol=1e-12)
        np.testing.assert_allclose(report['transforms']['2']['t'], self.correction.t, atol=1e-12)
        reverse = solve_alignment(measured, '2')
        np.testing.assert_allclose(reverse['transforms']['1']['R'], self.correction.inverse().R, atol=1e-12)
        np.testing.assert_allclose(reverse['transforms']['1']['t'], self.correction.inverse().t, atol=1e-12)

    def test_missing_collinear_and_wrong_correspondences_are_rejected(self):
        for target, source, message in [
            (self.target[:2], self.source[:2], 'at least three'),
            (np.array([[0,0,0], [.1,0,0], [.3,0,0]]), np.array([[0,0,0], [.1,0,0], [.3,0,0]]), 'triangle'),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                solve_alignment({'1': features(target), '2': features(source)}, '1')
        for source in (self.source[:2],self.source+1):
            report=solve_alignment({'1':features(self.target),'2':features(source)},'1')
            self.assertTrue(report['views']['2']['skipped'])
            np.testing.assert_array_equal(report['transforms']['2']['R'],np.eye(3))
            np.testing.assert_array_equal(report['transforms']['2']['t'],np.zeros(3))

    def test_recipe_compatibility_and_mutual_exclusion(self):
        old = default_recipe('raw')
        del old['steps']['multi_ball_alignment']
        self.assertFalse(validate_recipe(old)['steps']['multi_ball_alignment']['enabled'])
        recipe = default_recipe('raw')
        recipe['steps']['multi_ball_alignment'].update(enabled=True,reference_camera_id='1', boxes={'1': [[1,2,3,4]]})
        with self.assertRaisesRegex(ValueError, 'three balls'):
            validate_recipe(recipe)
        recipe['steps']['multi_ball_alignment']['boxes'] = {}
        recipe['steps']['sphere_alignment']['enabled'] = True
        with self.assertRaisesRegex(ValueError, 'stacked'):
            validate_recipe(recipe)

    def test_partial_ball_recipe_uses_small_sam_without_changing_object_models(self):
        recipe=default_recipe('raw')
        recipe['steps']['multi_ball_alignment'].update(enabled=True,reference_camera_id='1',sam_variant='h',
            boxes={'1':[[1,1,10,10]]*4,'2':[[1,1,10,10]]*2})
        recipe['steps']['object_selection']['sam_variant']='h'
        checked=validate_recipe(recipe)
        self.assertEqual(checked['steps']['multi_ball_alignment']['sam_variant'],'b')
        self.assertEqual(checked['steps']['object_selection']['sam_variant'],'h')


class MultiBallPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.lab, cls.scene = seed_sphere(cls.temporary.name)
        cls.raw = load_raw(cls.lab.store.artifact(cls.scene['raw_manifest']), cls.scene['raw_manifest_sha256'])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def recipe(self):
        recipe = default_recipe('raw')
        recipe['steps']['multi_ball_alignment'].update(
            enabled=True, source_scene_id=self.scene['id'], reference_camera_id='1',
            boxes={c: [[100,100,150,150], [200,200,250,250], [300,100,350,150]] for c in ('1','2')})
        return recipe

    def test_engine_save_reload_presets_and_immutable_reference(self):
        recipe = self.recipe()
        target = np.array([[.1,.1,0], [.3,.1,0], [.2,.3,.1]])
        correction = RigidTransform(Rotation.from_euler('z', .7, degrees=True).as_matrix(), [.005,-.003,.004])
        values = features(target)+features(correction.inverse().apply(target))
        engine = RecipeEngine()
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball', side_effect=values):
            result = engine.run(self.raw, recipe)
        count = self.raw.views[0]['entry']['raw_count']
        np.testing.assert_array_equal(result['points'][:count], self.raw.points[:count])
        np.testing.assert_allclose(result['points'][count:], correction.apply(self.raw.points[count:]), atol=1e-7)
        self.assertFalse(result['is_generated'].any())
        service = ProcessingService(self.lab)
        try:
            # Exercise actual save/read contracts, not just the report layout.
            from kinect_pipeline.lab import record
            preview = record(self.scene['workspace_id'], scene_id=self.scene['id'], status='complete', editor_id='test-editor')
            self.lab.store.save('processing_preview', preview)
            service.results[preview['id']] = result
            service.latest[(self.scene['workspace_id'], 'test-editor')] = preview['id']
            saved = service.save(self.scene['workspace_id'], preview['id'], 'Multi-ball test')
            read_session(self.lab.store.artifact(saved['session']))
            preset = service.save_preset('Balls preset', recipe)
            step = preset['recipe']['steps']['multi_ball_alignment']
            self.assertFalse(step['enabled'])
            self.assertEqual(step['boxes'], {})
            self.assertEqual(step['circumference_mm'], 210.)
            disabled = engine.run(self.raw, default_recipe('raw'))
            np.testing.assert_array_equal(disabled['points'], self.raw.points)
        finally:
            service.shutdown()

    def test_wrong_scene_is_rejected_before_fitting(self):
        recipe = self.recipe()
        recipe['steps']['multi_ball_alignment']['source_scene_id'] = 'another-scene'
        with self.assertRaisesRegex(ValueError, 'another scene'):
            RecipeEngine().run(self.raw, recipe)

    def test_scene_engine_uses_sam_only_for_failed_ball_and_caches_alignment(self):
        recipe = self.recipe()
        target = np.array([[.1,.1,0], [.3,.1,0], [.2,.3,.1]])
        correction = RigidTransform(Rotation.from_euler('z', .7, degrees=True).as_matrix(), [.005,-.003,.004])
        source = correction.inverse().apply(target)
        depth_fits = features(target)+[ValueError('No dominant flat support')]+features(source[1:])
        segmenter = Mock()
        shape = self.raw.views[1]['reference'].rgb.shape[:2]
        segmenter.segment.return_value = (np.ones((1,*shape),bool),
            dict(detections=[dict(id=1,accepted=True)],sam_variant='b'))
        engine = RecipeEngine(segmenter)
        original = self.raw.points.copy()
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=depth_fits) as depth:
            with patch('kinect_pipeline.multi_ball_alignment.measure_connected_ball',side_effect=ValueError('Unreliable cap')) as connected, \
                    patch('kinect_pipeline.multi_ball_alignment.measure_masked_ball',return_value=features(source[:1])[0]) as fallback:
                result = engine.run(self.raw,recipe)
                repeated = engine.run(self.raw,recipe)
        self.assertEqual(depth.call_count,6)
        self.assertEqual(fallback.call_count,1)
        self.assertEqual(connected.call_count,1)
        segmenter.segment.assert_called_once()
        arguments = segmenter.segment.call_args.kwargs
        self.assertEqual(arguments['sam_variant'],'b')
        self.assertEqual(arguments['boxes'],[dict(id=1,box=recipe['steps']['multi_ball_alignment']['boxes']['2'][0],origin='manual')])
        report = result['report']['multi_ball_alignment']
        self.assertEqual(report['selection_method'],'native_depth_connected_cap_sam_b_fallback_v3')
        self.assertEqual(report['measurements']['2'][0]['selection']['fit_method'],'sam_b_fallback')
        self.assertEqual(report['measurements']['2'][0]['selection']['depth_fit_error'],'No dominant flat support')
        self.assertEqual(report['measurements']['2'][1]['selection']['fit_method'],'native_depth')
        count = self.raw.views[0]['entry']['raw_count']
        np.testing.assert_array_equal(result['points'][:count],original[:count])
        np.testing.assert_allclose(result['points'][count:],correction.apply(original[count:]),atol=1e-7)
        np.testing.assert_array_equal(self.raw.points,original)
        np.testing.assert_array_equal(result['points'],repeated['points'])

    def test_study_import_keeps_bursts_and_preserves_edited_drafts_on_repeat(self):
        folder = self.lab.store.root/'validation'/'study'
        entries = self.raw.manifest['views']
        profiles = [json.loads(Path(v['calibration']).read_text()) for v in entries]
        first, second = [RigidTransform(p['R'], p['t']) for p in profiles]
        relative = RigidTransform(first.R.T @ second.R, first.R.T @ (second.t-first.t))
        for camera, profile in zip(('1', '2'), profiles):
            path = folder/'reference'/f'camera_{camera}'/'calibration.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(profile))
        (folder/'calibration_candidates.json').write_text(json.dumps(dict(models=[dict(
            id='grid_lower__01', transform=relative.to_dict(), fit=dict(point_rms_mm=1.))])))
        (folder/'protocol.json').write_text(json.dumps(dict(calibration_source_sha256=digest(folder/'calibration_candidates.json'))))
        labels = ['full_1', 'full_2']
        (folder/'accepted_scenes.json').write_text(json.dumps(dict(scene_01=dict(full_capture_labels=labels))))
        (folder/'captures.json').write_text(json.dumps([
            dict(camera_id=camera, label=label, frame=entry['frame'], frame_sha256=digest(entry['frame']),
                 sensor_id=profile['sensor_id'], pose_id=profile['pose_id'])
            for camera, label, entry, profile in zip(('1','2'), labels, entries, profiles)]))
        (folder/'annotations.json').write_text(json.dumps(dict(scene_01={
            c: dict(balls=self.recipe()['steps']['multi_ball_alignment']['boxes'][c]) for c in ('1','2')})))
        before = [digest(v['calibration']) for v in entries]
        imported = import_study(self.lab, folder)
        scene = self.lab.store.get('scene', imported['scenes'][0]['id'])
        raw = load_raw(self.lab.store.artifact(scene['raw_manifest']), scene['raw_manifest_sha256'])
        self.assertEqual([len(v['burst']) for v in raw.views], [3,3])
        self.assertEqual(before, [digest(v['calibration']) for v in entries])
        draft = self.lab.store.list('processing_draft', imported['workspace_id'])[0]
        draft['recipe']['steps']['multi_ball_alignment']['circumference_mm'] = 220
        self.lab.store.save('processing_draft', draft, replace=True)
        repeated = import_study(self.lab, folder)
        self.assertEqual(imported, repeated)
        self.assertEqual(self.lab.store.get('processing_draft', draft['id'])['recipe']['steps']['multi_ball_alignment']['circumference_mm'], 220)

    def test_web_settings_disable_hidden_legacy_steps(self):
        from kinect_pipeline.lab import record
        recipe = default_recipe('raw')
        recipe['steps']['sphere_alignment']['enabled'] = True
        self.lab.store.save('processing_draft', record(self.scene['workspace_id'], scene_id=self.scene['id'], recipe=recipe))
        app = create_app(self.lab.store.root, self.lab.acquisition)
        try:
            response = app.test_client().get(f'/api/workspaces/{self.scene["workspace_id"]}/processing/{self.scene["id"]}')
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertFalse(response.get_json()['recipe']['steps']['sphere_alignment']['enabled'])
            self.assertFalse(response.get_json()['recipe']['steps']['grid_alignment']['enabled'])
        finally:
            app.extensions['processing'].shutdown()
            app.extensions['jobs'].shutdown()


if __name__ == '__main__':
    unittest.main()
