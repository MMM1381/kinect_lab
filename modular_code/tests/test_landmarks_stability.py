"""Physical-correspondence, complementary-surface and continuous-monitor checks."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from kinect_pipeline.landmark_registration import fit_landmarks
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline import workflow
from kinect_pipeline.storage import save_frame
from tools.monitor_stability import analyze
from kinect_pipeline.geometry_checks import circle
from test_pipeline import frame


class LandmarkTests(unittest.TestCase):
    def fixtures(self):
        x,y=np.meshgrid(np.linspace(-.1,.1,5),np.linspace(-.1,.1,5))
        target=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.11)]
        transform=RigidTransform(Rotation.from_euler('z',.4,degrees=True).as_matrix(),[.012,.007,.004])
        return transform.inverse().apply(target),target

    def test_shared_landmarks_recover_known_pose(self):
        source,target=self.fixtures()
        transform,report=fit_landmarks(source,target,[0,0,0])
        self.assertTrue(report['applied'],report)
        self.assertLess(np.max(np.linalg.norm(transform.apply(source)-target,axis=1)),1e-6)

    def test_insufficient_correspondences_refused(self):
        source,target=self.fixtures();_,report=fit_landmarks(source[:8],target[:8],[0,0,0])
        self.assertFalse(report['applied'])

    def test_unmatched_held_points_cannot_disappear_from_validation(self):
        source,target=self.fixtures();target=target.copy();target[::3]+=[.05,0,0]
        _,report=fit_landmarks(source,target,[0,0,0])
        self.assertFalse(report['applied']);self.assertIn('held',report['reason'])

    def test_weak_landmark_spread_refused(self):
        source,target=self.fixtures();source[:,1]*=.001;target[:,1]*=.001
        _,report=fit_landmarks(source,target,[0,0,0]);self.assertFalse(report['applied'])

    def test_default_workflow_retains_calibrated_poses(self):
        with patch.object(workflow,'run',return_value=0) as run:
            workflow.main([])
            self.assertEqual(run.call_args.args[0].alignment,'none')

    def test_known_radius_preserves_disjoint_opposite_arcs(self):
        rng=np.random.default_rng(1);radius=.0165;pair=[]
        for lo,hi in [(np.pi,1.5*np.pi),(0,.5*np.pi)]:
            theta=rng.uniform(lo,hi,500);z=rng.uniform(-.09,.01,500)
            pair.append(np.c_[radius*np.cos(theta),radius*np.sin(theta),z])
        pair[1]+=[.012,.007,0]
        fits=[circle(p,radius=radius) for p in pair]
        shift=np.array(fits[0]['center_xy_m'])-fits[1]['center_xy_m']
        pair[1][:,:2]+=shift
        # A physically correct cylinder still has disjoint front/back observations.
        self.assertGreater(np.median(cKDTree(pair[0]).query(pair[1])[0]),.02)
        self.assertGreater(np.ptp(np.vstack(pair)[:,0]),.032)
        np.testing.assert_allclose(shift,[-.012,-.007],atol=1e-5)


class StabilityTests(unittest.TestCase):
    def test_depth_drift_is_measured_not_filtered_out(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for i,delta in enumerate([0,5,9]):
                f=frame(timestamp=i*60000)
                f.depth_mm[:]+=delta;f.xyz_m*=1+delta/1000
                folder=root/f'pair_{i}';folder.mkdir();save_frame(folder/'frame.npz',f)
            result=analyze(root)
            self.assertEqual(result['samples'][-1]['mean_depth_delta_mm'],9)
            self.assertEqual(result['samples'][-1]['minutes'],2)

    def test_native_depth_roi_bounds_checked(self):
        with self.assertRaises(ValueError):analyze(Path('.'),(639,470,20,20))
