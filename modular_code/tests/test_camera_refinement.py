"""Two-click grid numbering and accumulated ball-only camera calibration."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from kinect_pipeline.camera_refinement import CameraRefinement, fit_ball_rounds, round_pairs
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.grid_alignment import suggest_grid_from_two
from kinect_pipeline.lab import Lab, record
from kinect_pipeline.multi_ball_alignment import BALL_FIT_POLICY_VERSION, measure_masked_ball, solve_alignment
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.storage import load_frame
from kinect_pipeline.transforms import RigidTransform, fit_rigid
from kinect_pipeline.webapp import create_app
from kinect_pipeline.shared_calibration import solve_camera, grid_points, grid_seed_usable
from kinect_pipeline.raw_scene import digest
from kinect_pipeline.storage import write_json, FREENECT_CAMERA_FRAME
from test_lab import demo_pixels


def features(points):
    return [dict(center_m=p.tolist(),radius_mm=210/(2*np.pi)) for p in points]


class FakeSegmenter:
    """Only identify the explicitly synthetic yellow disks; no model installs."""
    def detect(self,rgb,*args,**kwargs):
        mask=(rgb[...,0]>120)&(rgb[...,1]>170)&(rgb[...,2]<100)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        detections=[]
        for contour in contours:
            if cv2.contourArea(contour)<20:continue
            x,y,w,h=cv2.boundingRect(contour)
            box=[max(0,x-2),max(0,y-2),min(rgb.shape[1],x+w+2),min(rgb.shape[0],y+h+2)]
            detections.append(dict(id=len(detections)+1,box_xyxy_rgb=box,accepted=True))
        return dict(detections=detections,detection_method='dino_boxes',sam_model=None)

    def segment(self,rgb,*args,**kwargs):
        if kwargs.get('sam_variant') != 'b':
            raise AssertionError('Calibration must use SAM ViT-B')
        mask=(rgb[...,0]>120)&(rgb[...,1]>170)&(rgb[...,2]<100)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        records=kwargs.get('boxes')
        if records is None:
            records=[]
            for contour in contours:
                if cv2.contourArea(contour)<20:continue
                x,y,w,h=cv2.boundingRect(contour)
                records.append(dict(id=len(records)+1,box=[max(0,x-2),max(0,y-2),min(rgb.shape[1],x+w+2),min(rgb.shape[0],y+h+2)]))
        masks=[];detections=[]
        for item in records:
            x1,y1,x2,y2=np.rint(item['box']).astype(int)
            instance=np.zeros_like(mask);instance[y1:y2,x1:x2]=mask[y1:y2,x1:x2]
            masks.append(instance)
            detections.append(dict(id=item['id'],box_xyxy_rgb=item['box'],accepted=bool(instance.any())))
        return np.array(masks,bool).reshape(-1,*rgb.shape[:2]),dict(detections=detections,sam_variant='b')


class MaskedBallTests(unittest.TestCase):
    def cap(self):
        yy,xx=np.mgrid[:100,:100]
        xy=np.column_stack((xx.ravel(),yy.ravel()))
        uv=xy.astype(float)
        offset=(xy-50)*.0008
        radius=210/(2000*np.pi)
        interior=np.sum(offset**2,axis=1)<(radius*.98)**2
        # Outside the ball is deliberately nonplanar and must never be fitted.
        points=np.column_stack((offset,1.+.1*np.sin(xy[:,0])))
        points[interior,2]=1.-np.sqrt(radius**2-np.sum(offset[interior]**2,axis=1))
        return points,xy,uv,interior.reshape(100,100),radius

    def test_sam_mask_fits_native_cap_without_any_flat_support(self):
        points,xy,uv,mask,radius=self.cap()
        valid=np.ones(len(points),bool)
        # Bad/unmapped RGB coordinates must not wrap into the mask.
        uv[0]=[-1,-1];uv[1]=[np.nan,np.inf];uv[2]=[100,50]
        fit=measure_masked_ball(points,xy,uv,[5,5,95,95],np.zeros(3),valid,210,mask)
        np.testing.assert_allclose(fit['center_m'],[0,0,1],atol=1e-6)
        self.assertAlmostEqual(fit['radius_mm'],radius*1000)
        self.assertFalse(fit['selection']['support_plane_used'])
        self.assertGreater(fit['selection']['inset_px'],0)
        self.assertTrue(np.isin(fit['source_rows'],np.flatnonzero(mask)).all())
        self.assertTrue((np.asarray(fit['source_rows'])>2).all())

    def test_empty_mask_missing_depth_and_flat_patch_remain_rejected(self):
        points,xy,uv,mask,_=self.cap()
        args=(points,xy,uv,[5,5,95,95],np.zeros(3))
        with self.assertRaisesRegex(ValueError,'SAM did not find'):
            measure_masked_ball(*args,np.ones(len(points),bool),210,np.zeros_like(mask))
        with self.assertRaisesRegex(ValueError,'lacks reliable depth'):
            measure_masked_ball(*args,np.zeros(len(points),bool),210,mask)
        points[:,2]=1
        with self.assertRaisesRegex(ValueError,'flat or degenerate'):
            measure_masked_ball(*args,np.ones(len(points),bool),210,mask)

    def test_reviewed_boxes_use_b_and_missing_masks_keep_their_box_ids(self):
        with tempfile.TemporaryDirectory() as root:
            profile=Path(root)/'calibration.json';write_json(profile,dict(t=[0,0,0]))
            frame=SimpleNamespace(rgb=np.zeros((100,100,3),np.uint8),color_uv=np.zeros((1,1,2)))
            view=dict(entry=dict(camera_id='2',calibration=str(profile),raw_offset=0),
                      reference=frame,arrays=dict(depth_pixels_xy=np.array([[0,0]])))
            raw=SimpleNamespace(views=[view],points=np.zeros((1,3)))
            segmenter=Mock()
            # SAM may omit a rejected box. Ball 2 must never silently become ball 1.
            segmenter.segment.return_value=(np.ones((1,100,100),bool),dict(detections=[dict(id=2,accepted=True)]))
            service=CameraRefinement(SimpleNamespace(store=None),segmenter)
            boxes={'2':[[5,5,45,45],[50,50,95,95]]}
            with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=ValueError('No support')):
                with patch('kinect_pipeline.multi_ball_alignment.measure_masked_ball',return_value=dict(center_m=[0,0,1],selection={})):
                    measured,reports=service.measure_balls(raw,boxes,210,np.ones(1,bool),Progress())
            self.assertEqual(len(measured['2']),1)
            self.assertEqual(measured['2'][0]['selection']['box_id'],2)
            self.assertEqual(reports['2']['failed_ball_fits'][0]['box_id'],1)
            arguments=segmenter.segment.call_args.kwargs
            self.assertEqual(arguments['sam_variant'],'b')
            self.assertEqual(arguments['boxes'],[dict(id=i+1,box=b,origin='manual') for i,b in enumerate(boxes['2'])])
            segmenter.segment.return_value=(np.ones((2,100,100),bool),dict(detections=[dict(id=1,accepted=True)]*2))
            with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=ValueError('No support')):
                measured,reports=service.measure_balls(raw,boxes,210,np.ones(1,bool),Progress())
            self.assertEqual(measured['2'],[])
            self.assertIn('failed box IDs',reports['2']['failed_ball_fits'][0]['error'])


class DepthFirstBallTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        profile=Path(temporary.name)/'calibration.json';write_json(profile,dict(t=[0,0,0]))
        frame=SimpleNamespace(rgb=np.zeros((100,100,3),np.uint8),color_uv=np.zeros((1,1,2)))
        view=dict(entry=dict(camera_id='2',calibration=str(profile),raw_offset=0),
                  reference=frame,arrays=dict(depth_pixels_xy=np.array([[0,0]])))
        self.raw=SimpleNamespace(views=[view],points=np.zeros((1,3)))
        self.boxes={'2':[[i*20,5,i*20+15,25] for i in range(4)]}
        self.segmenter=Mock();self.service=CameraRefinement(SimpleNamespace(store=None),self.segmenter)

    def fitted(self,marker):
        return dict(center_m=[marker,0,1],rms_mm=.5,source_rows=[0],selection=dict(method='native_cap_v1'))

    def test_all_depth_successes_skip_sam_and_preserve_fits(self):
        expected=[self.fitted(i) for i in range(4)]
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=expected) as depth, \
                patch('kinect_pipeline.multi_ball_alignment.measure_connected_ball',side_effect=AssertionError('Original fits must be retained')) as connected:
            measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.assertEqual(depth.call_count,4)
        self.segmenter.segment.assert_not_called()
        self.assertEqual(reports,{})
        for i,fit in enumerate(measured['2']):
            self.assertIs(fit,expected[i])
            self.assertEqual(fit['selection']['fit_method'],'native_depth')
            self.assertNotIn('sam_variant',fit['selection'])

    def test_connected_depth_recovers_all_boxes_without_sam(self):
        expected=[self.fitted(i) for i in range(4)]
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=ValueError('Mixed support')), \
                patch('kinect_pipeline.multi_ball_alignment.measure_connected_ball',side_effect=expected) as connected:
            measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.assertEqual(connected.call_count,4)
        self.segmenter.segment.assert_not_called()
        self.assertEqual(reports,{})
        for i,fit in enumerate(measured['2']):
            self.assertIs(fit,expected[i])
            self.assertEqual(fit['selection']['fit_method'],'connected_depth_fallback')
            self.assertEqual(fit['selection']['depth_fit_error'],'Mixed support')

    def test_three_levels_keep_ids_and_only_remaining_box_reaches_sam(self):
        first,second,third,last=[self.fitted(i) for i in range(1,5)]
        self.segmenter.segment.return_value=(np.ones((1,100,100),bool),dict(detections=[dict(id=4,accepted=True)]))
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=[first,ValueError('Mixed background'),third,ValueError('No support')]), \
                patch('kinect_pipeline.multi_ball_alignment.measure_connected_ball',side_effect=[second,ValueError('No cap')]) as connected, \
                patch('kinect_pipeline.multi_ball_alignment.measure_masked_ball',return_value=last):
            measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.assertEqual(connected.call_count,2)
        self.segmenter.segment.assert_called_once()
        self.assertEqual(self.segmenter.segment.call_args.kwargs['boxes'],[dict(id=4,box=self.boxes['2'][3],origin='manual')])
        self.assertEqual([fit['selection']['box_id'] for fit in measured['2']],[1,2,3,4])
        self.assertEqual([fit['selection']['fit_method'] for fit in measured['2']],
                         ['native_depth','connected_depth_fallback','native_depth','sam_b_fallback'])
        self.assertEqual(last['selection']['connected_depth_fit_error'],'No cap')
        self.assertEqual(reports['2']['failed_ball_fits'],[])

    def test_only_failed_boxes_reach_b_without_reordering_successes(self):
        first,third=self.fitted(1),self.fitted(3)
        failures=[first,ValueError('Missing support'),third,ValueError('Unstable cap')]
        masks=np.zeros((2,100,100),bool)
        masks[0,:,:50]=True;masks[1,:,50:]=True
        report=dict(detections=[dict(id=4,accepted=True),dict(id=2,accepted=True)],sam_variant='b')
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=failures) as depth:
            def segment(*args,**kwargs):
                self.assertEqual(depth.call_count,4)  # Every depth fit runs first.
                return masks,report
            self.segmenter.segment.side_effect=segment
            with patch('kinect_pipeline.multi_ball_alignment.measure_masked_ball',side_effect=[self.fitted(2),self.fitted(4)]) as fallback:
                measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        arguments=self.segmenter.segment.call_args.kwargs
        self.assertEqual(arguments['sam_variant'],'b')
        self.assertEqual(arguments['boxes'],[dict(id=i+1,box=self.boxes['2'][i],origin='manual') for i in (1,3)])
        self.assertEqual(fallback.call_count,2)
        np.testing.assert_array_equal(fallback.call_args_list[0].args[-1],masks[1])
        np.testing.assert_array_equal(fallback.call_args_list[1].args[-1],masks[0])
        self.assertEqual([b['center_m'][0] for b in measured['2']],[1,2,3,4])
        self.assertIs(measured['2'][0],first);self.assertIs(measured['2'][2],third)
        self.assertEqual([b['selection']['fit_method'] for b in measured['2']],
                         ['native_depth','sam_b_fallback','native_depth','sam_b_fallback'])
        self.assertEqual(measured['2'][1]['selection']['depth_fit_error'],'Missing support')
        self.assertEqual(measured['2'][3]['selection']['box_id'],4)
        self.assertEqual(reports['2']['detections'],report['detections'])
        self.assertEqual(reports['2']['failed_ball_fits'],[])

    def test_both_failures_are_reported_and_unexpected_errors_do_not_trigger_sam(self):
        self.segmenter.segment.side_effect=ValueError('Model unavailable')
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=ValueError('No support')):
            measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.assertEqual(measured['2'],[])
        self.assertEqual(len(reports['2']['failed_ball_fits']),4)
        error=reports['2']['failed_ball_fits'][0]['error']
        self.assertIn('Depth: No support.',error)
        self.assertIn('Connected depth:',error)
        self.assertIn('SAM: Model unavailable',error)
        self.segmenter.reset_mock()
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=InterruptedError('Cancelled')):
            with self.assertRaises(InterruptedError):
                self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.segmenter.segment.assert_not_called()

    def test_one_failed_ball_keeps_the_three_good_depth_fits(self):
        good=[self.fitted(i) for i in (1,3,4)]
        self.segmenter.segment.return_value=(np.zeros((0,100,100),bool),dict(detections=[]))
        with patch('kinect_pipeline.multi_ball_alignment.measure_ball',side_effect=[good[0],ValueError('No support'),*good[1:]]):
            measured,reports=self.service.measure_balls(self.raw,self.boxes,210,np.ones(1,bool),Progress())
        self.assertEqual([b['selection']['box_id'] for b in measured['2']],[1,3,4])
        self.assertEqual(reports['2']['failed_ball_fits'][0]['box_id'],2)


class TwoClickGridTests(unittest.TestCase):
    def image(self):
        image=np.full((480,640,3),240,np.uint8)
        H=np.array([[70.,14.,170.],[-10.,65.,110.],[.07,.035,1.]])
        centers=[]
        for y in range(3):
            for x in range(3):
                corners=np.array([[[x-.28,y-.28],[x+.28,y-.28],[x+.28,y+.28],[x-.28,y+.28]]],np.float32)
                cv2.fillConvexPoly(image,np.rint(cv2.perspectiveTransform(corners,H)[0]).astype(np.int32),(15,15,15))
                centers.append(cv2.perspectiveTransform(np.array([[[x,y]]],np.float32),H)[0,0])
        return image,np.array(centers).reshape(3,3,2)

    def test_all_eight_corner_and_x_directions(self):
        image,centers=self.image()
        for turns in range(4):
            for flipped in (False,True):
                ordered=np.rot90(centers,turns)
                if flipped:ordered=ordered[:,::-1]
                expected=ordered.reshape(9,2)
                with self.subTest(turns=turns,flipped=flipped):
                    actual=suggest_grid_from_two(image,expected[:2])
                    np.testing.assert_allclose(actual,expected,atol=1.5)

    def test_center_row_endpoints_and_missing_grid_do_not_guess(self):
        image,centers=self.image()
        for anchors in ([centers[1,0],centers[1,1]],[centers[0,0],centers[0,2]],[centers[0,0]]*2):
            with self.assertRaises(ValueError):suggest_grid_from_two(image,anchors)
        with self.assertRaises(ValueError):suggest_grid_from_two(np.full_like(image,240),centers[0,:2])

    def test_two_visible_grids_use_the_clicked_sheet(self):
        image=np.full((480,640,3),245,np.uint8)
        boards=[]
        for ox in (100,380):
            points=[]
            for y in range(3):
                for x in range(3):
                    p=[ox+45*x,130+45*y];points.append(p)
                    cv2.rectangle(image,(p[0]-13,p[1]-13),(p[0]+13,p[1]+13),(15,15,15),-1)
            boards.append(points)
        for board in boards:np.testing.assert_allclose(suggest_grid_from_two(image,board[:2]),board,atol=.1)


class AccumulatedFitTests(unittest.TestCase):
    def test_final_uses_all_centers_with_round_and_ball_holdouts(self):
        correction=RigidTransform(Rotation.from_euler('xyz',[1,-.7,.5],degrees=True).as_matrix(),[.004,-.003,.002])
        rounds=[]
        for i in range(3):
            target=np.array([[0,0,0],[.18,.01,.03],[.03,.18,.05]])+[.025*i,-.015*i,.06*i]
            source=correction.inverse().apply(target)+np.random.default_rng(i).normal(0,.0002,(3,3))
            rounds.append(dict(measurement=solve_alignment({'1':features(target),'2':features(source)},'1')))
        report=fit_ball_rounds(rounds,['1','2'],'1')
        source,target=(np.concatenate([round_pairs(r,'2','1')[i] for r in rounds]) for i in (0,1))
        expected=fit_rigid(source,target)
        np.testing.assert_allclose(report['transforms']['2']['R'],expected.R)
        np.testing.assert_allclose(report['transforms']['2']['t'],expected.t)
        np.testing.assert_array_equal(report['transforms']['1']['R'],np.eye(3))
        np.testing.assert_array_equal(report['transforms']['1']['t'],np.zeros(3))
        self.assertEqual(report['ball_observations'],9)
        self.assertEqual(len(report['views']['2']['leave_one_ball_out_mm']),9)
        self.assertEqual(len(report['views']['2']['leave_one_round_out']),3)
        self.assertFalse(report['grid_points_used_for_final_fit'])
        self.assertFalse(report['scale_applied'])
        self.assertTrue(report['final_fit_uses_all_points'])
        self.assertTrue(report['numerical_checks_passed'])

    def test_three_points_do_not_claim_held_out_rotation_validation(self):
        target=np.array([[0,0,0],[.18,.01,0],[.03,.18,0]])
        value=dict(measurement=solve_alignment({'1':features(target),'2':features(target+.004)},'1'))
        report=fit_ball_rounds([value],['1','2'],'1')
        self.assertIsNone(report['views']['2']['leave_one_ball_out_rms_mm'])
        self.assertEqual(report['views']['2']['leave_one_round_out'],[])
        self.assertTrue(report['warnings'])


class CoarseGridTests(unittest.TestCase):
    def profile(self,lab,workspace,camera):
        points=grid_points().copy()
        points[:,2]=np.array([0,.06,-.04,-.05,.04,.07,.02,-.06,.03])
        fitted,report,expected=solve_camera(dict(camera_points_m=points.tolist(),point_indices=list(range(9))),workspace['shared_frame'])
        self.assertGreater(report['fit_rms_m'],.015)
        self.assertFalse(report['numerical_checks_passed'])
        profile=record(workspace['id'],schema_version=2,camera_id=camera,pose_id=workspace['cameras'][camera]['mount_id'],
            sensor_id='DEMO-'+camera,source_frame=FREENECT_CAMERA_FRAME,target_frame='shared:'+workspace['shared_frame']['id'],
            frame_kind='shared',shared_frame_id=workspace['shared_frame']['id'],units='meters',
            R=fitted.R.tolist(),t=fitted.t.tolist(),report=report,observation_id='grid-initialization',synthetic=True)
        path=lab.store.directory(workspace['id'],'calibrations',profile['id'])/'calibration.json'
        path.parent.mkdir(parents=True);write_json(path,profile)
        profile.update(path=lab.store.relative(path),sha256=digest(path));lab.store.save('calibration',profile)
        return profile

    def test_large_grid_residuals_can_activate_and_initialize_ball_rounds(self):
        with tempfile.TemporaryDirectory() as root:
            lab=Lab(root,SimulatedAcquisition());w=lab.create_workspace('Rough grid',2)
            for camera in ('1','2'):
                profile=self.profile(lab,w,camera)
                lab.activate_calibration(w['id'],profile['id'])
                self.assertFalse(lab.profile(lab.workspace(w['id']),camera,strict=True)['report']['numerical_checks_passed'])
            session=CameraRefinement(lab,FakeSegmenter()).start(w['id'],['1','2'],'1')
            self.assertEqual(session['status'],'collecting')

    def test_reflections_invalid_rotations_and_nonfinite_errors_remain_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            lab=Lab(root,SimulatedAcquisition());w=lab.create_workspace('Invalid grid',1)
            profile=self.profile(lab,w,'1')
            bad=deepcopy(profile);bad['report']['reflection_preferred']=True
            self.assertFalse(grid_seed_usable(bad))
            bad=deepcopy(profile);bad['R']=np.diag([-1,1,1]).tolist()
            self.assertFalse(grid_seed_usable(bad))
            bad=deepcopy(profile);bad['report']['fit_rms_m']=float('nan')
            self.assertFalse(grid_seed_usable(bad))
            bad=deepcopy(profile);bad['report']['numerical_validation_domain']='measured_ball_centers'
            self.assertFalse(grid_seed_usable(bad))


class RefinementFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.acquisition=SimulatedAcquisition()
        cls.lab=Lab(cls.temp.name,cls.acquisition,run_id='calibration-tests')
        cls.workspace=cls.lab.create_workspace('Three cameras',3);cls.wid=cls.workspace['id']
        operation=cls.lab.begin_round(cls.wid,'setup',axes_confirmed=True)
        for camera in ('1','2','3'):
            cls.acquisition.connect(camera)
            capture=cls.lab.capture(cls.wid,camera,'grid',round_id=operation['id'],stationary_confirmed=True,pairs=3)
            observed=cls.lab.observe_grid(cls.wid,operation['id'],capture['id'],demo_pixels(cls.acquisition,cls.workspace,camera))
            cls.lab.activate_calibration(cls.wid,cls.lab.fit_camera(cls.wid,observed['id'])['id'])
        cls.lab.close_round(cls.wid,operation['id']);cls.baseline=deepcopy(cls.lab.workspace(cls.wid))

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def setUp(self):
        self.lab.store.save('workspace',deepcopy(self.baseline),replace=True)
        self.service=CameraRefinement(self.lab,FakeSegmenter())

    def test_partial_save_only_replaces_the_camera_with_three_valid_matches(self):
        value=self.service.start(self.wid,['1','2','3'],'1',210)
        original=deepcopy(self.lab.workspace(self.wid))
        target=np.array([[0,0,0],[.2,0,.02],[0,.2,.05],[.2,.2,.12]])
        source=target+[.005,-.004,.003]
        measured=solve_alignment({'1':features(target),'2':features(source),'3':features(source[:2])},'1')
        value.update(rounds=[dict(measurement=measured,evidence={})],pending=None,status='ready')
        value['report']=fit_ball_rounds(value['rounds'],value['camera_ids'],'1')
        value=self.service.write(value)
        self.assertTrue(value['report']['partial_refinement'])
        self.assertTrue(value['report']['numerical_checks_passed'])
        self.service.save(self.wid,value['id'])
        current=self.lab.workspace(self.wid)
        for camera in ('1','3'):
            self.assertEqual(current['cameras'][camera]['calibration_id'],original['cameras'][camera]['calibration_id'])
        self.assertNotEqual(current['cameras']['2']['calibration_id'],original['cameras']['2']['calibration_id'])
        self.assertEqual(len(self.lab.profile(current,'2')['camera_points_m']),4)

    def test_capture_suggests_boxes_without_requesting_sam(self):
        segmenter=Mock(wraps=FakeSegmenter())
        self.service.segmenter=segmenter
        session=self.service.start(self.wid,['1','2'],'1',210)
        self.acquisition.connect('1')
        session=self.service.capture(self.wid,session['id'],'1',True)
        self.assertEqual(len(session['pending']['boxes']['1']),3)
        segmenter.detect.assert_called_once()
        segmenter.segment.assert_not_called()

    def test_unsaved_legacy_report_is_rechecked_without_activating_profiles(self):
        value=self.service.start(self.wid,['1','2'],'1',210)
        target=np.array([[0,0,0],[.24,.01,.02],[.02,.23,.08],[.23,.24,.15]])
        measured=solve_alignment({'1':features(target),'2':features(target*1.08)},'1')
        for view in measured['views'].values():view.pop('reference_ball_indices')
        value.update(rounds=[dict(measurement=measured,evidence={})],pending=None,status='ready')
        value['report']=fit_ball_rounds(value['rounds'],value['camera_ids'],'1')
        self.assertGreater(value['report']['views']['2']['rms_mm'],8)
        value['report'].pop('policy_version');value['report']['numerical_checks_passed']=False
        value=self.service.write(value)
        revision=value['revision']
        refreshed=self.service.session(self.wid,value['id'])
        self.assertGreater(refreshed['revision'],revision)
        self.assertTrue(refreshed['report']['numerical_checks_passed'])
        self.assertEqual(refreshed['status'],'ready')
        current=self.lab.workspace(self.wid)
        self.assertEqual({c:current['cameras'][c]['calibration_id'] for c in ('1','2')},value['initial_profile_ids'])

    def test_three_camera_two_round_capture_fit_save_restore_and_restart(self):
        session=self.service.start(self.wid,['1','2','3'],'1',210)
        initial=deepcopy(self.lab.workspace(self.wid))
        for turn in range(2):
            if turn:session=self.service.next_round(self.wid,session['id'])
            for camera in ('1','2','3'):
                self.acquisition.connect(camera)
                session=self.service.capture(self.wid,session['id'],camera,True)
                self.assertEqual(len(session['pending']['boxes'][camera]),3,session['pending']['suggestion_errors'])
            # Manual edits use the same rectangles/validation as suggestions.
            session=self.service.boxes(self.wid,session['id'],session['pending']['boxes'])
            session=self.service.fit(self.wid,session['id'])
            self.assertEqual(session['status'],'review')
            self.assertEqual(session['pending']['measurement']['selection_method'],'native_depth_connected_cap_sam_b_fallback_v3')
            for measured in session['pending']['measurement']['measurements'].values():
                self.assertTrue(all(b['selection']['fit_method'] in ('native_depth','connected_depth_fallback','sam_b_fallback') for b in measured))
            self.assertTrue(session['pending']['report']['numerical_checks_passed'],session['pending']['report'])
            if turn:self.assertIn('prediction_from_previous_rounds',session['pending'])
            session=self.service.accept(self.wid,session['id'])
        self.assertEqual(session['report']['ball_observations'],6)
        for c in ('1','2','3'):self.assertEqual(self.lab.workspace(self.wid)['cameras'][c]['calibration_id'],initial['cameras'][c]['calibration_id'])
        reviewed=self.service.review_last(self.wid,session['id']);self.assertEqual(len(reviewed['rounds']),1)
        session=self.service.accept(self.wid,session['id'])
        evidence=session['rounds'][0]['evidence']['1']['burst'][0]['path']
        path=Path(evidence);original_bytes=path.read_bytes()
        try:
            path.write_bytes(original_bytes+b'changed')
            with self.assertRaisesRegex(ValueError,'changed after measurement'):self.service.save(self.wid,session['id'])
        finally:path.write_bytes(original_bytes)
        saved=self.service.save(self.wid,session['id'])
        current=self.lab.workspace(self.wid)
        self.assertEqual(current['cameras']['1']['calibration_id'],initial['cameras']['1']['calibration_id'])
        self.assertEqual(current['shared_frame']['id'],initial['shared_frame']['id'])
        for camera in ('2','3'):
            profile=self.lab.profile(current,camera,strict=True)
            self.assertEqual(profile['method'],'camera_ball_refinement_v1')
            self.assertEqual(profile['grid_calibration_id'],initial['cameras'][camera]['calibration_id'])
            self.assertEqual(len(profile['camera_points_m']),6)
            self.lab.calibration_file(profile)
        self.service.restore_grid(self.wid,saved['id'])
        for camera in ('1','2','3'):
            self.assertEqual(self.lab.workspace(self.wid)['cameras'][camera]['calibration_id'],initial['cameras'][camera]['calibration_id'])
            self.assertEqual(self.lab.workspace(self.wid)['cameras'][camera]['mount_id'],initial['cameras'][camera]['mount_id'])

    def test_required_grid_reference_staleness_and_stationary_guards(self):
        with self.assertRaises(ValueError):self.service.start(self.wid,['1'],'1')
        with self.assertRaises(ValueError):self.service.start(self.wid,['1','2'],'3')
        session=self.service.start(self.wid,['1','2'],'1')
        with self.assertRaisesRegex(ValueError,'stationary'):self.service.capture(self.wid,session['id'],'1',False)
        with self.assertRaisesRegex(ValueError,'all selected'):self.service.fit(self.wid,session['id'])
        self.lab.mark_moved(self.wid,'2')
        with self.assertRaises(ValueError):self.service.next_round(self.wid,session['id'])
        self.lab.store.save('workspace',deepcopy(self.baseline),replace=True)
        w=self.lab.workspace(self.wid);w['robot_reference_camera_id']='1';self.lab.store.save('workspace',w,replace=True)
        with self.assertRaisesRegex(ValueError,'reference'):self.service.start(self.wid,['1','2'],'2')

    def test_restart_can_discard_a_changed_partial_scene_without_losing_accepted_rounds(self):
        value=self.service.start(self.wid,['1','2'],'1')
        # A previously saved capture is enough to exercise partial-round lifecycle guards.
        value['pending']['captures']={'1':self.lab.store.list('capture',self.wid)[0]['id']}
        value=self.service.write(value)
        restored=Lab(self.temp.name,self.acquisition,run_id='another-run')
        service=CameraRefinement(restored,FakeSegmenter())
        restored.confirm_mounts(self.wid)
        with self.assertRaisesRegex(ValueError,'partly captured'):service.resume(self.wid,value['id'],False)
        discarded=service.next_round(self.wid,value['id'],discard=True)
        self.assertEqual(discarded['pending']['captures'],{})
        self.assertEqual(discarded['application_run_id'],'another-run')
        self.assertEqual(discarded['rounds'],value['rounds'])

    def test_suggestion_changes_invalidate_the_previous_measurement(self):
        value=self.service.start(self.wid,['1','2'],'1')
        capture=next(c for c in self.lab.store.list('capture',self.wid) if c['camera_id']=='1')
        value['pending'].update(captures={'1':capture['id']},measurement={'old':True},
                                report={'old':True,'policy_version':BALL_FIT_POLICY_VERSION})
        value['status']='review';value=self.service.write(value)
        value=self.service.suggest(self.wid,value['id'],['1'])
        self.assertEqual(value['status'],'collecting')
        self.assertIsNone(value['pending']['measurement']);self.assertIsNone(value['pending']['report'])
        with self.assertRaisesRegex(ValueError,'Measure and review'):self.service.accept(self.wid,value['id'])

    def test_api_grid_suggestions_and_no_mount_or_robot_reset_on_optional_start(self):
        app=create_app(self.lab.store.root,self.acquisition);app.extensions['lab'].run_id=self.lab.run_id
        self.addCleanup(app.extensions['processing'].shutdown);self.addCleanup(app.extensions['jobs'].shutdown)
        client=app.test_client();headers={'X-Lab-Token':app.config['LAB_TOKEN']}
        response=client.post(f'/api/workspaces/{self.wid}/camera-refinement/start',json=dict(camera_ids=['1','2'],reference_camera_id='1',circumference_mm=210),headers=headers)
        self.assertEqual(response.status_code,201,response.json)
        state=client.get(f'/api/workspaces/{self.wid}/camera-refinement').json
        self.assertEqual(state['session']['status'],'collecting')
        self.assertEqual(state['workspace']['robot_anchor_epoch'],self.baseline['robot_anchor_epoch'])
        self.assertEqual(state['workspace']['cameras'],self.baseline['cameras'])
        operation=self.lab.begin_round(self.wid,'verify')
        self.acquisition.connect('1')
        capture=self.lab.capture(self.wid,'1','grid',round_id=operation['id'],stationary_confirmed=True,pairs=3)
        expected=demo_pixels(self.acquisition,self.workspace,'1','verify')
        response=client.post(f'/api/workspaces/{self.wid}/grid-suggest',json=dict(capture_id=capture['id'],anchors=expected[:2]),headers=headers)
        self.assertEqual(response.status_code,200,response.json)
        np.testing.assert_allclose(response.json['pixels'],expected,atol=1.5)
        self.lab.close_round(self.wid,operation['id'])
        self.assertEqual(client.post(f'/api/workspaces/{self.wid}/grid-suggest',json=dict(capture_id=capture['id'],anchors=expected[:2]),headers=headers).status_code,400)


if __name__=='__main__':unittest.main()
