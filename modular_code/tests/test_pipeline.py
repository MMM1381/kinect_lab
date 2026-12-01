"""Behavioral checks for registration, frame safety, rigid fitting and fusion."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from kinect_pipeline.storage import Frame, CAMERA_FRAME, save_frame, load_frame
from kinect_pipeline.quality import assess, QualityConfig, color_pixel_map
from kinect_pipeline.transforms import RigidTransform, fit_rigid
from kinect_pipeline.calibration import target_points, diagnostics, sample_centers, sheet_plane, ray_fit_limit_m
from kinect_pipeline.fusion import voxel_merge, overlap_report
from kinect_pipeline.cli import read_calibration

def frame(timestamp=0):
    y,x=np.indices((480,640));depth=np.full((480,640),1000,np.uint16)
    xyz=np.stack(((x-320)/571.26,-(y-240)/571.26,np.ones_like(x)),axis=-1).astype(np.float32)
    rgb=np.zeros((480,640,3),np.uint8);rgb[:,:,0]=np.arange(640,dtype=np.uint16)%256
    uv=np.stack((x+7,y),axis=-1).astype(np.int32)
    return Frame(rgb,depth,xyz,uv,{'camera_frame':CAMERA_FRAME,'mapping':'SDK_1.8_per_frame',
                 'sensor_id':'test','capture_id':'test','pose_id':'test','frame_id':str(timestamp),
                 'depth_timestamp_ms':timestamp,'color_timestamp_ms':timestamp+2,'near_mode':False})

def target_fixture():
    # Deliberately independent of the user's editable physical measurements.
    return {'units':'meters','spacing_m':[.057,.057],'sheet2_offset_m':[0,.215,-.111],
            'robot_anchors_m':{'sheet1_0':[-.005,-.185,-.628],
                               'sheet1_2':[.109,-.185,-.628],
                               'sheet1_6':[-.005,-.071,-.628],
                               'sheet2_0':[-.005,.030,-.517]}}

class PipelineTests(unittest.TestCase):
    def test_diagnostic_pose_requires_explicit_flag_and_preserves_failure(self):
        data={'schema_version':1,'source_frame':CAMERA_FRAME,'units':'meters',
              'sensor_id':'test','pose_id':'test','R':np.eye(3).tolist(),'t':[0,0,0],
              'report':{'numerical_checks_passed':False,'reflection_preferred':False}}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'calibration.json';path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):read_calibration(path,frame())
            calibration,_=read_calibration(path,frame(),diagnostic=True)
            self.assertFalse(calibration['report']['numerical_checks_passed'])
            data['report']['reflection_preferred']=True;path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):read_calibration(path,frame(),diagnostic=True)

    def test_mapping_quantization_limit_accounts_for_both_color_axes(self):
        coefficients=np.array([[.002,0],[0,.002],[0,0]])
        limit,bound=ray_fit_limit_m(coefficients,1.3)
        self.assertAlmostEqual(bound,.0026);self.assertAlmostEqual(limit,.0026)
        limit,_=ray_fit_limit_m(coefficients,.8)
        self.assertAlmostEqual(limit,.002)
        with self.assertRaises(ValueError):ray_fit_limit_m(coefficients,1.6)

    def test_sdk_registered_color_and_xyz_are_separate(self):
        frames=[frame(i*33) for i in range(3)];ref=frames[1]
        accepted,_,_=assess(ref,frames)
        self.assertTrue(accepted[100,100]);self.assertFalse(accepted[100,635])
        points=ref.xyz_m[accepted];mapped=color_pixel_map(ref,accepted,points)
        np.testing.assert_equal(mapped[100,107],ref.xyz_m[100,100])
        np.testing.assert_equal(mapped[100,100],ref.xyz_m[100,93])
        self.assertEqual(ref.rgb[100,107,0],107)

    def test_no_geometry_at_missing_or_unstable_depth_and_edges(self):
        frames=[frame(i*33) for i in range(3)]
        for f in frames:
            f.depth_mm[100,100]=0;f.xyz_m[100,100]=0
        frames[0].depth_mm[200,200]=1030;frames[0].xyz_m[200,200,2]=1.03
        accepted,geometry,_=assess(frames[1],frames)
        self.assertFalse(geometry[100,100]);self.assertFalse(geometry[100,102])
        self.assertFalse(geometry[200,200]);self.assertFalse(accepted[200,200])

    def test_color_collision_chooses_foreground(self):
        frames=[frame(i*33) for i in range(3)]
        for f in frames:
            f.color_uv[100,101]=f.color_uv[100,100]
            f.depth_mm[100,101]=1002;f.xyz_m[100,101,2]=1.002
        accepted,_,_=assess(frames[1],frames)
        self.assertTrue(accepted[100,100]);self.assertFalse(accepted[100,101])

    def test_mask_inset_excludes_foreground_boundary(self):
        frames=[frame(i*33) for i in range(3)]
        mask=np.zeros((480,640),np.uint8);mask[90:120,90:120]=255
        accepted,_,_=assess(frames[1],frames,foreground=mask)
        self.assertTrue(accepted[100,100]);self.assertFalse(accepted[100,83])

    def test_frame_integrity_and_units(self):
        f=frame()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame.npz';save_frame(path,f)
            loaded=load_frame(path);loaded.depth_mm[10,10]=2000
            with self.assertRaises(ValueError):loaded.validate()
            with np.load(path,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
            data['rgb'][0,0,0]=255;np.savez_compressed(path,**data)
            with self.assertRaises(ValueError):load_frame(path)
        f.metadata['color_timestamp_ms']=100
        with self.assertRaises(ValueError):f.validate()

    def test_rigid_fit_roundtrip_and_reject_scale(self):
        rng=np.random.default_rng(0);points=rng.normal(size=(18,3))
        r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        known=RigidTransform(r,[.1,.2,.3]);estimated=fit_rigid(points,known.apply(points))
        np.testing.assert_allclose(estimated.apply(points),known.apply(points),atol=1e-12)
        np.testing.assert_allclose(estimated.inverse().apply(estimated.apply(points)),points,atol=1e-12)
        with self.assertRaises(ValueError):RigidTransform(np.eye(3)*1.01,[0,0,0])
        with self.assertRaises(ValueError):fit_rigid(np.ones((4,3)),np.ones((4,3)))

    def test_target_and_wrong_order_diagnostics(self):
        config=target_fixture()
        target=target_points(config)
        known=RigidTransform(np.eye(3),[.2,.1,1])
        camera=known.inverse().apply(target)
        _,report=diagnostics(camera,target,config['spacing_m'])
        self.assertTrue(report['numerical_checks_passed'])
        wrong=camera.copy();wrong[[0,8]]=wrong[[8,0]]
        _,report=diagnostics(wrong,target,config['spacing_m'])
        self.assertFalse(report['numerical_checks_passed'])

    def test_reflection_is_reported_and_never_fitted_as_rotation(self):
        config=target_fixture()
        robot=target_points(config);camera=robot*np.array([-1,1,1])
        _,report=diagnostics(camera,robot,config['spacing_m'])
        self.assertTrue(report['reflection_preferred']);self.assertFalse(report['numerical_checks_passed'])
        self.assertLess(report['unconstrained_rms_m'],1e-10)

    def test_missing_grid_center_keeps_original_correspondences(self):
        config=target_fixture();target=target_points(config)
        indices=np.delete(np.arange(18),2)
        camera=target[indices]-[.2,.1,1]
        transform,report=diagnostics(camera,target[indices],config['spacing_m'],point_indices=indices)
        self.assertTrue(report['numerical_checks_passed'])
        self.assertEqual(report['excluded_point_indices'],[2])
        self.assertIsNone(report['boards'][0]['x_spacing_m'][0][1])
        np.testing.assert_allclose(transform.apply(camera),target[indices],atol=1e-10)
        with self.assertRaises(ValueError):
            diagnostics(camera[1:],target[indices][1:],config['spacing_m'],point_indices=indices[1:])

    def test_inconsistent_anchor_offset_sign_is_rejected(self):
        config=target_fixture();config['sheet2_offset_m'][1]=-.215
        with self.assertRaises(ValueError):target_points(config)

    def test_local_plane_sampling_does_not_use_color_pixel_as_depth(self):
        frames=[frame(i*33) for i in range(3)]
        _,geometry,_=assess(frames[1],frames)
        measured,details=sample_centers(frames[1],geometry,[[107,100]])
        np.testing.assert_allclose(measured[0],frames[1].xyz_m[100,100],atol=1e-8)
        self.assertEqual(details[0]['depth_pixel_xy'],[100,100])

    def test_subpixel_sampling_estimates_center_between_native_pixels(self):
        frames=[frame(i*33) for i in range(3)]
        _,geometry,_=assess(frames[1],frames)
        measured,_=sample_centers(frames[1],geometry,[[107.5,100.5]])
        expected=(frames[1].xyz_m[100,100]+frames[1].xyz_m[101,101])/2
        np.testing.assert_allclose(measured[0],expected,atol=3e-8)

    def test_measured_sheet_plane_uses_observed_surface(self):
        f=frame();g=np.ones((480,640),bool)
        pixels=[[100,100],[200,100],[200,200],[100,200]]
        plane=sheet_plane(f,g,pixels)
        self.assertGreater(plane['support'],100)
        self.assertLess(plane['residual_p95_m'],1e-8)
        measured,_=sample_centers(f,g,[[107.5,100.5]],plane)
        self.assertAlmostEqual(measured[0,2],1)

    def test_coarse_plane_correction_limit_accepts_10_mm_but_rejects_16_mm(self):
        f = frame()
        geometry = np.ones(f.depth_mm.shape, bool)
        pixel = [[327, 240]]
        plane = sheet_plane(f, geometry, [[300, 210], [350, 210], [350, 270], [300, 270]])
        f.depth_mm[240, 320] = 1010
        f.xyz_m[240, 320, 2] = 1.010
        with self.assertRaisesRegex(ValueError, 'plane correction exceeds 5 mm'):
            sample_centers(f, geometry, pixel, plane)
        measured, details = sample_centers(f, geometry, pixel, plane, max_plane_correction_m=.015)
        self.assertAlmostEqual(measured[0, 2], 1)
        self.assertAlmostEqual(details[0]['plane_correction_m'], .010)

        f.depth_mm[240, 320] = 1016
        f.xyz_m[240, 320, 2] = 1.016
        with self.assertRaisesRegex(ValueError, 'plane correction exceeds 15 mm'):
            sample_centers(f, geometry, pixel, plane, max_plane_correction_m=.015)

    def test_sensor_change_and_duplicate_time_rejected(self):
        frames=[frame(i*33) for i in range(3)]
        frames[2].metadata['sensor_id']='other'
        with self.assertRaises(ValueError):assess(frames[1],frames)
        with self.assertRaises(ValueError):assess(frames[0],[frames[0]]*3)

    def test_fusion_distinct_view_support_and_real_samples(self):
        a=np.array([[.001,.001,.001],[.002,.001,.001]])
        b=np.array([[.0015,.001,.001]])
        colors=[np.zeros_like(a,dtype=np.uint8),np.ones_like(b,dtype=np.uint8)]
        pts,_,support,_=voxel_merge([a,b],colors,.01,2)
        self.assertEqual(len(pts),1);self.assertEqual(support[0],2)
        self.assertTrue(any(np.array_equal(pts[0],p) for p in np.vstack([a,b])))
        self.assertLess(overlap_report(a,b)['p95_distance_m'],.005)

if __name__=='__main__':unittest.main()
