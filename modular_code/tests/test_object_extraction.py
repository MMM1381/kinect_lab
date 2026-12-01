"""Saved-session mapping, immutable rows, and bounded expansion without GPU/models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from kinect_pipeline.object_cloud import masks_to_points,bounded_expand,read_session
from kinect_pipeline.segmentation.catalog import Catalog
from kinect_pipeline.segmentation.models import choose_mask
from kinect_pipeline.extract_objects import extract,review_mask
from kinect_pipeline.storage import save_frame,write_json
from test_pipeline import frame


class ObjectExtractionTests(unittest.TestCase):
    def test_native_rgb_correspondence_selects_exact_final_rows(self):
        points=np.array([[.1,.2,.3],[.4,.5,.6],[.7,.8,.9]],np.float32)
        base={'points':points,'source_view':np.array([1,0,1])}
        views=[{'frame':frame(),'cloud':{'color_pixels_xy':np.array([[107,100]])}},
               {'frame':frame(),'cloud':{'color_pixels_xy':np.array([[200,100],[300,100]])}}]
        rows=np.array([0,0,1]);masks=[np.zeros((480,640),bool) for _ in views]
        masks[0][100,107]=True;masks[1][100,300]=True
        strict,_=masks_to_points(base,views,rows,masks,0,0)
        np.testing.assert_array_equal(np.flatnonzero(strict),[1,2])
        # Deliberately different RGB/depth columns: native mapping, not same-index lookup.
        self.assertFalse(masks[0][100,100])
        np.testing.assert_array_equal(points[1],np.array([.4,.5,.6],np.float32))

    def test_expansion_counts_original_seeds_without_chain_growth(self):
        points=np.array([[0,0,0],[0,.001,0],[.004,0,0],[.008,0,0]],np.float32)
        seed=np.array([True,True,False,False]);allowed=np.ones(4,bool)
        selected,counts=bounded_expand(points,seed,allowed,.005,2)
        np.testing.assert_array_equal(selected,[True,True,True,False])
        self.assertEqual(counts[2],2);self.assertEqual(counts[3],0)
        allowed[2]=False
        selected,_=bounded_expand(points,seed,allowed,.005,2)
        np.testing.assert_array_equal(selected,seed)

    def test_radius_units_and_empty_seed_do_not_leak(self):
        points=np.array([[0,0,0],[.011,0,0]],np.float32)
        selected,_=bounded_expand(points,np.array([True,False]),np.ones(2,bool),.01,1)
        np.testing.assert_array_equal(selected,[True,False])
        selected,_=bounded_expand(points,np.zeros(2,bool),np.ones(2,bool),.1,1)
        self.assertFalse(selected.any())

    def test_mask_candidate_ranking_rejects_empty_low_confidence(self):
        masks=np.zeros((3,480,640),bool);masks[1,100:120,100:120]=True;masks[2,100:120,100:120]=True
        choice=choose_mask(masks,[.99,.1,.9],[100,100,120,120],.5)
        self.assertEqual(choice[2],.9)
        self.assertIsNone(choose_mask(masks,[.99,.1,.2],[100,100,120,120],.5))

    def test_catalog_preserves_prompt_and_handles_ambiguous_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'catalog.json'
            write_json(path,{'objects':[{'id':'blue_box','name':'blue box','prompt':'EXACT blue prompt','box_threshold':.35},
                                       {'id':'red_box','name':'red box','prompt':'red prompt'}]})
            catalog=Catalog(path);spec=catalog.resolve('blue')
            self.assertEqual(spec['prompt'],'EXACT blue prompt');self.assertEqual(spec['box_threshold'],.35)
            with self.assertRaises(ValueError):catalog.resolve('box')

    def make_session(self,root):
        frame_path=root/'frame.npz';save_frame(frame_path,frame())
        from kinect_pipeline.storage import load_frame
        f=load_frame(frame_path);points=f.xyz_m[[100,100],[100,101]]
        colors=f.rgb[[100,100],[107,108]];metadata={'frame':'robot_base','units':'meters','scene_id':'scene',
                 'sensor_id':'test','pose_id':'test','source_frame_hashes':f.metadata['array_sha256'],'robot_origin_id':'origin'}
        cloud=root/'cloud.npz';np.savez(cloud,points=points,colors=colors,color_pixels_xy=np.array([[107,100],[108,100]]),metadata=json.dumps(metadata))
        session=root/'session.json';write_json(session,{'status':'complete','scene_id':'scene','final_cloud':str(cloud),
                         'views':[{'camera':'cam','frame':str(frame_path),'cloud':str(cloud)}]})
        return session,cloud

    def test_export_is_bit_exact_subset_and_session_stays_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session,cloud=self.make_session(root);before=session.read_bytes();cloud_before=cloud.read_bytes()
            spec={'id':'object','name':'object','prompt':'object'};catalog=root/'catalog.json';write_json(catalog,{'objects':[spec]})
            class Backend:
                def segment(self,rgb,spec):
                    mask=np.zeros((480,640),bool);mask[100,108]=True
                    return mask,[mask],{}
            output,report=extract(session,spec,Backend(),catalog,inset=0,no_open=True)
            with np.load(output/'object_cloud.npz') as data,np.load(cloud) as original:
                np.testing.assert_array_equal(data['source_indices'],[1])
                np.testing.assert_array_equal(data['points'],original['points'][data['source_indices']])
                np.testing.assert_array_equal(data['colors'],original['colors'][data['source_indices']])
            self.assertEqual(session.read_bytes(),before);self.assertEqual(cloud.read_bytes(),cloud_before)
            self.assertTrue(report['exact_source_subset'])

    def test_changed_frame_mapping_and_setup_only_session_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session,cloud=self.make_session(root)
            data=dict(np.load(cloud));meta=json.loads(str(data['metadata']));meta['source_frame_hashes']['rgb']='wrong';data['metadata']=json.dumps(meta);np.savez(cloud,**data)
            with self.assertRaisesRegex(ValueError,'hashes'):read_session(session)
            write_json(session,{'status':'setup_complete','views':[]})
            with self.assertRaises(ValueError):read_session(session)

    def test_cached_masks_are_reusable_and_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session,_=self.make_session(root)
            spec={'id':'object','name':'object','prompt':'object'};catalog=root/'catalog.json';write_json(catalog,{'objects':[spec]})
            class Backend:
                def segment(self,rgb,spec):
                    mask=np.zeros((480,640),bool);mask[100,108]=True
                    return mask,[mask],{}
            output,_=extract(session,spec,Backend(),catalog,inset=0,no_open=True)
            reused,report=extract(session,spec,None,catalog,inset=0,no_open=True,masks_dir=output)
            self.assertEqual(report['points'],1);self.assertNotEqual(output,reused)
            (output/'view_01/mask.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'content'):
                extract(session,spec,None,catalog,inset=0,no_open=True,masks_dir=output)

    def test_review_can_skip_an_incorrect_detection(self):
        mask=np.ones((480,640),bool)
        with patch('cv2.imshow'),patch('cv2.waitKey',return_value=ord('n')),patch('cv2.destroyAllWindows'):
            result,_,details=review_mask(np.zeros((480,640,3),np.uint8),{},mask,[mask],{},None)
        self.assertFalse(result.any());self.assertEqual(details['review'],'operator_skipped')

    def test_review_corrected_box_uses_sam2_without_changing_prompt(self):
        mask=np.zeros((480,640),bool);backend=unittest.mock.Mock()
        backend.segment_box.return_value=(mask,[mask],{'detection_method':'manual_box'})
        rgb=np.zeros((480,640,3),np.uint8);spec={'prompt':'same prompt'}
        with patch('cv2.imshow'),patch('cv2.waitKey',side_effect=[ord('b'),ord('y')]),patch('cv2.destroyAllWindows'),patch('cv2.getWindowProperty',return_value=1),patch('cv2.selectROI',return_value=(20,30,10,15)):
            _,_,details=review_mask(rgb,spec,mask,[],{},backend)
        self.assertEqual(backend.segment_box.call_args.args[2],[20,30,30,45])
        self.assertIs(backend.segment_box.call_args.args[1],spec)
        self.assertEqual(details['review'],'operator_accepted')


if __name__=='__main__':unittest.main()
