"""Registration recovery, rejection, and native pixel/provenance invariants."""
import json
from pathlib import Path
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from kinect_pipeline.cli import merge
from kinect_pipeline.registration import align_pair, RegistrationConfig, write_aligned_cloud
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline.calibration import diagnostics


def fixture():
    x,y=np.meshgrid(np.linspace(-.22,.22,90),np.linspace(-.22,.22,90))
    table=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    faces=[]
    a,b=np.meshgrid(np.linspace(-.045,.045,24),np.linspace(.02,.12,24))
    for sign in [-1,1]:
        faces.append(np.c_[np.full(a.size,sign*.045),a.ravel(),b.ravel()])
        faces.append(np.c_[a.ravel(),np.full(a.size,sign*.045),b.ravel()])
    object_points=np.vstack(faces)
    points=np.vstack((table,object_points))
    colors=np.vstack((np.tile([30,145,45],(len(table),1)),np.tile([230,80,35],(len(object_points),1)))).astype(np.uint8)
    return points,colors


class RegistrationTests(unittest.TestCase):
    def test_recovers_known_small_rigid_error(self):
        target,colors=fixture()
        offset=RigidTransform(Rotation.from_euler('xyz',[.4,-.5,.3],degrees=True).as_matrix(),[.012,-.009,.005])
        source=offset.apply(target)
        correction,report=align_pair(source,target,colors,colors,center=[0,0,0])
        self.assertTrue(report['applied'],report)
        self.assertLess(np.sqrt(np.mean(np.sum((correction.apply(source)-target)**2,axis=1))),.003)
        self.assertAlmostEqual(np.linalg.det(correction.R),1)
        self.assertLess(report['feature_validation_after_m'],report['feature_validation_before_m'])

    def test_calibration_warns_about_scale_without_applying_it(self):
        x,y=np.meshgrid(np.arange(3)*.057,np.arange(3)*.057)
        target=np.c_[x.ravel(),y.ravel(),np.zeros(9)]
        camera=target*1.05+[0,0,.8]
        transform,report=diagnostics(camera,target,[.057,.057],sheet_count=1)
        self.assertTrue(report['geometry_warnings'])
        self.assertFalse(report['scale_applied'])
        self.assertAlmostEqual(report['diagnostic_similarity_scale'],1/1.05)
        self.assertAlmostEqual(np.linalg.det(transform.R),1)

    def test_flat_plane_refused(self):
        p,c=fixture();p=p[:8100];c=c[:8100]
        transform,report=align_pair(p+[.01,.01,.005],p,c,c,center=[0,0,0])
        self.assertFalse(report['applied']);np.testing.assert_array_equal(transform.R,np.eye(3))

    def test_bounds_refuse_even_a_fit_improvement(self):
        p,c=fixture()
        transform,report=align_pair(p+[.02,0,.008],p,c,c,center=[0,0,0],config=RegistrationConfig(max_translation_m=.002))
        self.assertFalse(report['applied']);self.assertIn('bounds',report['reason'])
        np.testing.assert_array_equal(transform.t,[0,0,0])

    def test_invalid_config_and_empty(self):
        for value in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):RegistrationConfig(voxel_m=value)
        _,report=align_pair(np.empty((0,3)),np.empty((0,3)),np.empty((0,3)),np.empty((0,3)))
        self.assertFalse(report['applied'])

    def test_xyz_maps_transform_together_and_masks_stay_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'raw.npz';output=root/'aligned/cloud.npz'
            points=np.array([[.1,.2,.3],[.3,.4,.5]],np.float32)
            xyz=np.full((2,2,3),np.nan,np.float32);xyz[0,0]=points[0];xyz[1,1]=points[1]
            colors=np.array([[1,2,3],[4,5,6]],np.uint8);pixels=np.array([[0,0],[1,1]])
            mask=np.eye(2,dtype=bool)
            np.savez_compressed(source,points=points,colors=colors,color_pixel_xyz=xyz,
                color_pixels_xy=pixels,depth_pixels_xy=pixels,accepted_depth_mask=mask,metadata=json.dumps({'units':'meters','robot_origin_id':'epoch'}))
            transform=RigidTransform(Rotation.from_euler('z',2,degrees=True).as_matrix(),[.01,0,0])
            write_aligned_cloud(source,output,transform,{'applied':True})
            with np.load(output) as saved:
                np.testing.assert_array_equal(saved['points'],saved['color_pixel_xyz'][pixels[:,1],pixels[:,0]])
                np.testing.assert_array_equal(saved['colors'],colors)
                np.testing.assert_array_equal(saved['accepted_depth_mask'],mask)
                self.assertTrue(np.isnan(saved['color_pixel_xyz'][0,1]).all())
                self.assertEqual(json.loads(str(saved['metadata']))['robot_origin_id'],'epoch')
            with np.load(source) as raw:np.testing.assert_array_equal(raw['points'],points)


class MergeRegistrationTests(unittest.TestCase):
    def test_merge_persists_corrected_sources_and_refuses_double_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);points,colors=fixture();paths=[]
            for i,offset in enumerate(([0,0,0],[.012,-.009,.005])):
                path=root/f'view_{i}.npz';paths.append(path)
                metadata=dict(frame='robot_base',units='meters',scene_id='static',robot_origin_id='epoch',
                    pose_id=str(i),calibration_sha256='test',calibration_report={'numerical_checks_passed':True})
                np.savez_compressed(path,points=(points+offset).astype(np.float32),colors=colors,metadata=json.dumps(metadata))
            args=SimpleNamespace(clouds=paths,out=root/'merge',voxel_mm=3,min_views=1,diagnostic_alignment=True,alignment='guarded',alignment_center=[0,0,0])
            with redirect_stdout(io.StringIO()):merge(args)
            report=json.loads((args.out/'report.json').read_text())
            self.assertTrue(report['scene_alignments'][0]['applied'])
            self.assertEqual(report['inputs'][0],str(paths[0].resolve()))
            self.assertNotEqual(report['inputs'][1],str(paths[1].resolve()))
            with np.load(args.out/'merged.npz') as final:
                for i,path in enumerate(report['inputs']):
                    with np.load(path) as view:
                        selected=final['source_view']==i
                        distance,index=cKDTree(view['points']).query(final['points'][selected])
                        np.testing.assert_array_equal(distance,np.zeros(len(distance)))
                        np.testing.assert_array_equal(final['colors'][selected],view['colors'][index])
            args.clouds=list(map(Path,report['inputs']));args.out=root/'again'
            with self.assertRaisesRegex(ValueError,'Already refined'):merge(args)
            self.assertFalse(args.out.exists())
            # Frame/origin guards run before any refinement.
            args.clouds=paths
            with np.load(paths[1]) as f:arrays={k:f[k].copy() for k in f.files}
            m=json.loads(str(arrays['metadata']));m['robot_origin_id']='other';arrays['metadata']=json.dumps(m)
            np.savez_compressed(paths[1],**arrays)
            with self.assertRaisesRegex(ValueError,'origins'):merge(args)
