"""Prompted mask selection, isolated environment, provenance and API regressions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import numpy as np

from kinect_pipeline.acquisition import Progress
from kinect_pipeline.object_cloud import read_session
from kinect_pipeline.processing import RecipeEngine, default_recipe, validate_recipe
from kinect_pipeline.processing_service import ProcessingService
from kinect_pipeline.segmentation.selection import rows_in_mask
from kinect_pipeline.segmentation.service import SegmentationService, model_python
from kinect_pipeline.segmentation.ball_suggestions import common_ball_boxes
from kinect_pipeline.raw_scene import digest, load_raw
from kinect_pipeline.webapp import create_app
from test_sphere_alignment import seed_sphere


class PromptedSelectionTests(unittest.TestCase):
    def test_dino_proposals_do_not_load_or_run_sam(self):
        from kinect_pipeline.segmentation.worker import Backend

        backend=Backend.__new__(Backend)
        backend.dino_path='dino';backend.devices={'dino':'cpu'}
        backend.detect=Mock(return_value=[dict(id=1,origin='dino',box=[2,3,12,14],dino_score=.8)])
        backend.segment=Mock(side_effect=AssertionError('SAM must stay unused'))
        masks,details=backend.propose(np.zeros((20,25,3),np.uint8),'tennis ball','balls')
        self.assertEqual(masks.shape,(0,20,25))
        self.assertIsNone(details['sam_model'])
        self.assertIsNone(details['sam_device'])
        self.assertEqual(details['detections'][0]['box_xyxy_rgb'],[2,3,12,14])
        backend.segment.assert_not_called()

    def test_dino_identity_does_not_require_or_hash_a_sam_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dino=root/'dino';dino.mkdir()
            (dino/'config.json').write_text('{}')
            (dino/'model.safetensors').write_bytes(b'test')
            service=SegmentationService(root/'data')
            with patch.dict('os.environ',{'KINECT_DINO_MODEL':str(dino),'KINECT_SAM_CHECKPOINT':str(root/'missing.pth')}):
                identity=service._identity(need_sam=False)
            self.assertIsNone(identity['sam'])
            self.assertIsNone(identity['sam_variant'])
            self.assertNotIn(str(root/'missing.pth'),identity['files'])
            service.shutdown()

    def test_auto_worker_retries_only_the_exhausted_stage_on_cpu(self):
        from kinect_pipeline.segmentation.worker import Backend

        class OutOfMemoryError(RuntimeError):
            pass
        backend=Backend.__new__(Backend)
        backend.torch=SimpleNamespace(OutOfMemoryError=OutOfMemoryError,cuda=Mock())
        backend.requested_device='auto';backend.devices={};backend.cuda_failed=set()
        backend.dino_path='large';backend.sam_path='b'
        backend.dino=Mock();backend.sam=Mock()
        backend.sam.parameters=lambda:iter([SimpleNamespace(is_cuda=False)])
        backend._load=Mock();backend._device=Mock(return_value='cuda')
        infer=Mock(side_effect=[OutOfMemoryError(),('masks','details')])
        with patch('kinect_pipeline.segmentation.worker.emit'):
            self.assertEqual(backend._run('dino',infer,100),('masks','details'))
        self.assertEqual(backend.devices['dino'],'cpu')
        backend.dino.to.assert_any_call('cpu')
        backend.sam.to.assert_not_called()
        self.assertEqual(infer.call_count,2)

    def test_auto_device_selection_accounts_for_weights_and_available_memory(self):
        from kinect_pipeline.segmentation.worker import Backend

        backend=Backend.__new__(Backend)
        tensor=SimpleNamespace(numel=lambda:100,element_size=lambda:4,is_cuda=False)
        backend.sam=SimpleNamespace(parameters=lambda:iter([tensor]))
        backend.sam_path='h';backend.cuda_failed=set();backend.requested_device='auto'
        backend.torch=SimpleNamespace(cuda=Mock())
        backend.torch.cuda.is_available.return_value=True
        backend.torch.cuda.mem_get_info.return_value=(1000,2000)
        self.assertEqual(backend._device('sam',200),'cuda')
        backend.torch.cuda.mem_get_info.return_value=(500,2000)
        self.assertEqual(backend._device('sam',200),'cpu')
        backend.requested_device='cpu'
        self.assertEqual(backend._device('sam',200),'cpu')

    def test_native_mapping_inset_and_unreliable_color(self):
        mask = np.zeros((12, 14), bool)
        mask[3:9, 5:11] = True
        xy = np.array([[0,0], [1,0], [2,0], [0,1], [1,1]])
        uv = np.array([[[7,6], [5,4], [-1,-1]], [[8,6], [13,11], [0,0]]])
        view = dict(reference=SimpleNamespace(rgb=np.zeros((12,14,3), np.uint8), color_uv=uv),
                    arrays=dict(depth_pixels_xy=xy))
        # Source depth pixel (0,0) maps to object RGB pixel (7,6), not (0,0).
        np.testing.assert_array_equal(rows_in_mask(view, mask, np.array([1,1,1,0,1],bool)),
                                      [True,False,False,False,False])
        with self.assertRaisesRegex(ValueError, 'native RGB'):
            rows_in_mask(view, np.zeros((3,3),bool), np.ones(5,bool))

    def test_old_recipes_default_off_and_prompt_validation(self):
        recipe = default_recipe('raw')
        del recipe['steps']['object_selection']
        self.assertFalse(validate_recipe(recipe)['steps']['object_selection']['enabled'])
        recipe['steps']['object_selection'] = dict(enabled=True, prompt='   ')
        with self.assertRaisesRegex(ValueError, 'Describe'):
            validate_recipe(recipe)
        recipe['steps']['object_selection']['prompt'] = 'x'*301
        with self.assertRaisesRegex(ValueError, '300'):
            validate_recipe(recipe)

    def test_box_ids_model_choices_and_scene_binding(self):
        recipe=default_recipe('raw')
        step=recipe['steps']['object_selection']
        step.update(enabled=True,prompt='cup',dino_variant='large',sam_variant='h',
                    source_scene_id='scene-a',boxes={'1':[dict(id=7,box=[1,2,20,30],origin='manual')]})
        self.assertEqual(validate_recipe(recipe)['steps']['object_selection'],step)
        step['boxes']['1'].append(dict(id=7,box=[2,3,21,31],origin='dino'))
        with self.assertRaisesRegex(ValueError,'unique'):
            validate_recipe(recipe)
        step['boxes']['1']=[]
        step['sam_variant']='unknown'
        with self.assertRaisesRegex(ValueError,'Tiny/Large'):
            validate_recipe(recipe)

    def test_cached_replay_needs_no_torch_and_checks_mask_identity(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as temporary:
            service = SegmentationService(temporary)
            identity = dict(dino='test', sam='test', files={}, device='cpu')
            service._identity = Mock(return_value=identity)
            rgb = np.zeros((10,12,3),np.uint8)
            key = sha256(json.dumps(dict(rgb=sha256(rgb.tobytes()).hexdigest(),shape=rgb.shape,
                                        prompt='cup',purpose='object',boxes=None,models=identity),sort_keys=True).encode()).hexdigest()
            folder=service.cache/key;folder.mkdir(parents=True)
            np.savez_compressed(folder/'masks.npz',masks=np.ones((1,10,12),bool),details=json.dumps(dict(detections=[])))
            (folder/'result.json').write_text(json.dumps(dict(key=key,rgb_sha256='rgb',masks_path=str((folder/'masks.npz').relative_to(service.root)),masks_sha256=digest(folder/'masks.npz'))))
            with patch.object(service,'_start',side_effect=AssertionError('must reuse cache')):
                masks,_=service.segment(rgb,'cup')
                self.assertEqual(masks.shape,(1,10,12))
                (folder/'masks.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'Cached segmentation changed'):
                    service.segment(rgb,'cup')
            service.shutdown()

    def test_explicit_model_python_is_not_the_web_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'python';path.touch()
            with patch.dict('os.environ',{'KINECT_MODEL_PYTHON':str(path)}):
                self.assertEqual(model_python(),path.resolve())

    def test_shared_ball_suggestions_drop_unmatched_background_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'calibration.json'
            path.write_text(json.dumps(dict(R=np.eye(3).tolist(),t=[0,0,0])))
            yy,xx=np.indices((30,40));uv=np.stack((xx,yy),axis=-1)
            xyz=np.stack((xx/100,yy/100,np.ones_like(xx)),axis=-1)
            frame=SimpleNamespace(color_uv=uv,depth_mm=np.ones((30,40),np.uint16)*1000,xyz_m=xyz)
            views=[(dict(camera_id=c,calibration=str(path),calibration_sha256=digest(path)),frame) for c in ('1','2')]
            detections=[dict(box_xyxy_rgb=b) for b in [[1,1,11,11],[18,1,28,11],[8,17,18,27]]]
            reports={'1':dict(detections=detections+[dict(box_xyxy_rgb=[29,18,39,28])]),'2':dict(detections=detections)}
            boxes,matched=common_ball_boxes(views,reports)
            self.assertTrue(matched)
            self.assertEqual(len(boxes['1']),3)
            self.assertEqual(boxes['1'],boxes['2'])
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'calibration changed'):
                common_ball_boxes(views,reports)


    def test_pairwise_ball_suggestions_preserve_different_missing_balls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'calibration.json'
            path.write_text(json.dumps(dict(R=np.eye(3).tolist(),t=[0,0,0])))
            yy,xx=np.indices((30,40));uv=np.stack((xx,yy),axis=-1)
            xyz=np.stack((xx/100,yy/100,np.ones_like(xx)),axis=-1)
            frame=SimpleNamespace(color_uv=uv,depth_mm=np.ones((30,40),np.uint16)*1000,xyz_m=xyz)
            views=[(dict(camera_id=c,calibration=str(path),calibration_sha256=digest(path)),frame) for c in ('1','2','3')]
            detections=[dict(box_xyxy_rgb=b) for b in [[1,1,11,11],[18,1,28,11],[8,17,18,27],[29,18,39,28]]]
            reports={'1':dict(detections=detections),'2':dict(detections=detections[:3]),
                     '3':dict(detections=[detections[i] for i in (0,1,3)])}
            boxes,matched=common_ball_boxes(views,reports)
            self.assertTrue(matched)
            self.assertEqual({c:len(b) for c,b in boxes.items()},{'1':4,'2':3,'3':3})


class PromptedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.lab,cls.scene=seed_sphere(cls.temporary.name)
        cls.raw=load_raw(cls.lab.store.artifact(cls.scene['raw_manifest']),cls.scene['raw_manifest_sha256'])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_ball_suggestions_use_only_dino_in_every_view(self):
        service=ProcessingService(self.lab)
        service.segmenter.shutdown()
        service.segmenter=Mock()
        service.segmenter.detect.return_value=dict(detections=[dict(id=1,box_xyxy_rgb=[290,200,350,260])],sam_model=None)
        try:
            result=service.suggest_balls(self.scene['workspace_id'],self.scene['id'],Progress())
            self.assertEqual(service.segmenter.detect.call_count,2)
            service.segmenter.segment.assert_not_called()
            self.assertEqual(set(result['boxes']),{'1','2'})
            self.assertTrue(all(report['sam_model'] is None for report in result['reports'].values()))
        finally:
            service.shutdown()

    def test_after_alignment_selection_and_generated_parents_are_from_masks(self):
        recipe=default_recipe('raw')
        recipe['steps']['object_selection'].update(enabled=True,prompt='tennis ball')
        recipe['steps']['upsample']['enabled']=True
        mask=np.zeros(self.raw.views[0]['reference'].rgb.shape[:2],bool)
        mask[200:260,290:350]=True
        class Fake:
            def segment(self,rgb,prompt,purpose,progress,**kwargs):
                return mask[None],dict(detections=[],key='test')
        engine=RecipeEngine(Fake())
        result=engine.run(self.raw,recipe)
        accepted=np.concatenate([rows_in_mask(v,mask,self.raw.has_color[v['entry']['raw_offset']:v['entry']['raw_offset']+v['entry']['raw_count']]) for v in self.raw.views])
        valid=result['parents_raw_indices']>=0
        self.assertTrue(accepted[result['parents_raw_indices'][valid]].all())
        self.assertGreater(len(result['points']),0)
        np.testing.assert_array_equal(result['points'][~result['is_generated']],self.raw.points[result['source_raw_indices'][~result['is_generated']]])
        self.assertEqual(result['report']['object_selection']['prompt'],'tennis ball')
        disabled=default_recipe('raw')
        with patch.object(engine.segmenter,'segment',side_effect=AssertionError('disabled')):
            np.testing.assert_array_equal(engine.run(self.raw,disabled)['points'],self.raw.points)

    def test_missing_detections_return_no_geometry(self):
        recipe=default_recipe('raw');recipe['steps']['object_selection'].update(enabled=True,prompt='missing')
        class Empty:
            def segment(self,rgb,*args,**kwargs):
                return np.zeros((0,*rgb.shape[:2]),bool),dict(detections=[])
        result=RecipeEngine(Empty()).run(self.raw,recipe)
        self.assertEqual(len(result['points']),0)
        self.assertIn('Missing views', ' '.join(result['report']['warnings']))

    def test_manual_and_deleted_boxes_are_exact_scene_specific_overrides(self):
        recipe=default_recipe('raw');step=recipe['steps']['object_selection']
        boxes={'1':[], '2':[dict(id=9,box=[290,200,350,260],origin='manual')]}
        step.update(enabled=True,prompt='ball',dino_variant='large',sam_variant='h',
                    source_scene_id=self.scene['id'],boxes=boxes)
        mask=np.zeros(self.raw.views[0]['reference'].rgb.shape[:2],bool);mask[200:260,290:350]=True
        calls=[]
        class Fake:
            def segment(self,rgb,*args,**kwargs):
                calls.append(kwargs)
                return (mask[None] if kwargs['boxes'] else np.zeros((0,*mask.shape),bool)),dict(detections=[])
        result=RecipeEngine(Fake()).run(self.raw,recipe)
        self.assertTrue(len(result['points'])>0)
        self.assertTrue((result['source_view']==1).all())
        self.assertEqual(calls[0]['boxes'],[])
        self.assertEqual(calls[1]['boxes'][0]['id'],9)
        self.assertEqual(calls[1]['sam_variant'],'h')
        step['source_scene_id']='another-scene'
        with self.assertRaisesRegex(ValueError,'another scene'):
            RecipeEngine(Fake()).run(self.raw,recipe)
        service=ProcessingService(self.lab)
        try:
            step['source_scene_id']=self.scene['id']
            saved=service.save_preset('Manual box preset',recipe)['recipe']['steps']['object_selection']
            self.assertEqual(saved['boxes'],{})
            self.assertIsNone(saved['source_scene_id'])
            self.assertEqual(saved['sam_variant'],'h')
            self.assertEqual(saved['dino_variant'],'large')
        finally:service.shutdown()

    def test_save_preserves_masks_and_prompt_preset_without_model_execution(self):
        from kinect_pipeline.lab import record

        service=ProcessingService(self.lab)
        recipe=default_recipe('raw');recipe['steps']['object_selection'].update(enabled=True,prompt='ball')
        folder=self.lab.store.root/'model_cache'/'fake';folder.mkdir(parents=True,exist_ok=True)
        path=folder/'masks.npz'
        np.savez_compressed(path,masks=np.ones((1,*self.raw.views[0]['reference'].rgb.shape[:2]),bool),details='{}')
        details=dict(masks_path=self.lab.store.relative(path),masks_sha256=digest(path),detections=[])
        class Fake:
            def segment(self,*args,**kwargs):
                return np.ones((1,*args[0].shape[:2]),bool),details
        try:
            result=RecipeEngine(Fake()).run(self.raw,recipe)
            job=record(self.scene['workspace_id'],scene_id=self.scene['id'],status='complete',editor_id='mask-test')
            self.lab.store.save('processing_preview',job)
            service.results[job['id']]=result
            service.latest[(self.scene['workspace_id'],'mask-test')]=job['id']
            saved=service.save(self.scene['workspace_id'],job['id'],'Object mask result')
            for view in saved['processing_report']['object_selection']['views']:
                target=self.lab.store.artifact(view['masks_path'])
                self.assertNotEqual(target,path)
                self.assertEqual(digest(target),details['masks_sha256'])
            read_session(self.lab.store.artifact(saved['session']))
            preset=service.save_preset('Prompt preset',recipe)
            self.assertEqual(preset['recipe']['steps']['object_selection'],recipe['steps']['object_selection'])
            self.assertEqual(result['report']['object_selection']['views'][0]['masks_path'],details['masks_path'])
        finally:
            service.shutdown()

    def test_async_routes_use_scene_ownership_and_progress_jobs(self):
        app=create_app(self.lab.store.root)
        service=app.extensions['processing'];jobs=app.extensions['jobs']
        client=app.test_client();headers={'X-Lab-Token':app.config['LAB_TOKEN']}
        prefix=f"/api/workspaces/{self.scene['workspace_id']}/processing/{self.scene['id']}"
        try:
            with patch.object(service,'suggest_balls',return_value=dict(boxes={'1':[],'2':[]})) as suggestion:
                self.assertEqual(client.post(prefix+'/ball-suggest',json={}).status_code,403)
                response=client.post(prefix+'/ball-suggest',json={'circumference_mm':210},headers=headers)
                self.assertEqual(response.status_code,202)
                job=response.get_json();jobs.futures[job['id']].result(timeout=10)
                complete=client.get('/api/jobs/'+job['id']).get_json()
                self.assertEqual(complete['status'],'complete')
                self.assertEqual(complete['result']['boxes'],{'1':[],'2':[]})
                self.assertEqual(suggestion.call_args.args[3],210)
                self.assertEqual(suggestion.call_args.args[4:],('tiny','b'))
            self.assertEqual(client.post(prefix+'/ball-suggest',json={'circumference_mm':False},headers=headers).status_code,400)
            self.assertEqual(client.post(prefix+'/object-masks',json={'prompt':''},headers=headers).status_code,400)
            with patch.object(service,'object_masks',return_value=dict(views=[])):
                response=client.post(prefix+'/object-masks',json={'prompt':'a box'},headers=headers)
                self.assertEqual(response.status_code,202)
                jobs.futures[response.get_json()['id']].result(timeout=10)
            self.assertEqual(client.post(prefix.replace(self.scene['workspace_id'],'wrong')+'/ball-suggest',json={},headers=headers).status_code,400)
            self.assertEqual(client.get(prefix+'/segmentation-image/1?key=../../file').status_code,400)
        finally:
            jobs.shutdown();service.shutdown()


if __name__=='__main__':
    unittest.main()
