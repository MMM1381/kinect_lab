"""Independent camera matching and accumulated calibration with missing balls."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from kinect_pipeline.camera_refinement import fit_ball_rounds, round_pairs
from kinect_pipeline.multi_ball_alignment import solve_alignment
from kinect_pipeline.transforms import RigidTransform, fit_rigid


def balls(points):
    return [dict(center_m=p.tolist(),selection=dict(box_id=i+1)) for i,p in enumerate(points)]


class PartialBallAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.target=np.array([[0,0,0],[.24,.01,.02],[.02,.23,.08],[.23,.24,.15]])
        self.correction=RigidTransform(Rotation.from_euler('xyz',[1,-.5,.7],degrees=True).as_matrix(),[.004,-.003,.005])
        self.source=self.correction.inverse().apply(self.target)

    def test_different_missing_balls_do_not_require_a_global_intersection(self):
        measured={'1':balls(self.target),'2':balls(self.source[[3,0,1]]),'3':balls(self.source[[0,2,3]])}
        report=solve_alignment(measured,'1')
        for camera,indices in [('2',[0,1,3]),('3',[0,2,3])]:
            self.assertEqual(report['views'][camera]['matched_ball_count'],3)
            self.assertEqual(report['views'][camera]['reference_ball_indices'],indices)
            self.assertFalse(report['views'][camera]['skipped'])
            np.testing.assert_allclose(report['transforms'][camera]['R'],self.correction.R,atol=1e-12)
            np.testing.assert_allclose(report['transforms'][camera]['t'],self.correction.t,atol=1e-12)
        fitted=fit_ball_rounds([dict(measurement=report)],list(measured),'1')
        self.assertTrue(fitted['numerical_checks_passed'])
        self.assertEqual(fitted['ball_observations_per_camera'],{'1':4,'2':3,'3':3})
        self.assertEqual(fitted['refined_camera_ids'],['2','3'])

    def test_one_camera_with_two_matches_does_not_block_the_other(self):
        measured={'1':balls(self.target),'2':balls(self.source[[3,0,1]]),'3':balls(self.source[:2])}
        report=solve_alignment(measured,'1')
        self.assertFalse(report['views']['2']['skipped'])
        self.assertTrue(report['views']['3']['skipped'])
        np.testing.assert_array_equal(report['transforms']['3']['R'],np.eye(3))
        np.testing.assert_array_equal(report['transforms']['3']['t'],np.zeros(3))
        fitted=fit_ball_rounds([dict(measurement=report)],list(measured),'1')
        self.assertTrue(fitted['partial_refinement'])
        self.assertTrue(fitted['numerical_checks_passed'])
        self.assertEqual(fitted['refined_camera_ids'],['2'])
        self.assertIn('3',fitted['skipped_cameras'])

    def test_failed_reference_ball_only_removes_that_correspondence(self):
        measured={'1':balls(self.target[[0,2,3]]),'2':balls(self.source)}
        report=solve_alignment(measured,'1')
        self.assertEqual(report['views']['2']['matched_ball_count'],3)
        self.assertFalse(report['views']['2']['skipped'])
        np.testing.assert_allclose(report['transforms']['2']['R'],self.correction.R,atol=1e-12)

    def test_pairs_from_incomplete_rounds_can_constrain_an_accumulated_fit(self):
        rounds=[]
        for indices in ([0,1],[2,3]):
            report=solve_alignment({'1':balls(self.target),'2':balls(self.source[indices])},'1')
            self.assertTrue(report['views']['2']['skipped'])
            rounds.append(dict(measurement=report))
        pooled=fit_ball_rounds(rounds,['1','2'],'1')
        self.assertTrue(pooled['views']['2']['refinement_applied'])
        self.assertEqual(pooled['views']['2']['points'],4)
        source,target=(np.concatenate([round_pairs(r,'2','1')[i] for r in rounds]) for i in (0,1))
        expected=fit_rigid(source,target)
        np.testing.assert_allclose(pooled['transforms']['2']['R'],expected.R)
        np.testing.assert_allclose(pooled['transforms']['2']['t'],expected.t)

    def test_ambiguous_pair_is_skipped_without_losing_three_clear_pairs(self):
        target=np.vstack(([[0,0,0],[.08,0,0]],self.target[1:]+[.2,.2,.1]))
        source=np.vstack(([[.04,0,0]],target[2:]))
        report=solve_alignment({'1':balls(target),'2':balls(source)},'1')
        self.assertEqual(report['views']['2']['matched_ball_count'],3)
        self.assertFalse(report['views']['2']['skipped'])
        self.assertTrue(any('ambiguous' in warning for warning in report['warnings']))

    def test_looser_save_limit_keeps_errors_and_heldouts_visible(self):
        report=solve_alignment({'1':balls(self.target),'2':balls(self.target*1.08)},'1')
        result=fit_ball_rounds([dict(measurement=report)],['1','2'],'1')
        self.assertGreater(result['views']['2']['rms_mm'],8)
        self.assertLess(result['views']['2']['rms_mm'],20)
        self.assertTrue(result['numerical_checks_passed'])
        self.assertEqual(result['save_limits']['rms_mm'],20)
        self.assertEqual(len(result['views']['2']['leave_one_ball_out_mm']),4)
        self.assertTrue(result['warnings'])

    def test_no_usable_camera_keeps_all_poses_and_cannot_save_refinement(self):
        report=solve_alignment({'1':balls(self.target),'2':balls(self.source[:2]),'3':[]},'1')
        result=fit_ball_rounds([dict(measurement=report)],['1','2','3'],'1')
        self.assertFalse(result['numerical_checks_passed'])
        self.assertEqual(result['refined_camera_ids'],[])
        self.assertIsNone(report['views']['3']['center_rms_mm'])


if __name__=='__main__':
    unittest.main()
