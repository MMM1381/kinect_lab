"""Planar rigid calibration: normal sign, omitted centers, and workflow prompts."""
import unittest
import numpy as np
from kinect_pipeline.placements import make_single_placement,prompt_placement
from kinect_pipeline.calibration import target_points,diagnostics
from kinect_pipeline.transforms import RigidTransform
from kinect_pipeline.workflow import Console
import test_workflow as workflow_tests


class SingleGridTests(unittest.TestCase):
    def placement(self):
        return make_single_placement('flat',[.2,-.4,.6],[.057,.057],'robot_base','epoch')

    def test_nine_centers_share_height_and_start_at_measured_anchor(self):
        target=target_points(self.placement())
        self.assertEqual(target.shape,(9,3))
        np.testing.assert_allclose(target[0],[.2,-.4,.6])
        np.testing.assert_allclose(target[8],[.314,-.286,.6])
        np.testing.assert_allclose(target[:,2],.6)

    def test_planar_fit_recovers_transform_and_off_plane_z_direction(self):
        target=target_points(self.placement())
        rotation=np.array([[0,-1,0],[0,0,1],[-1,0,0]],float)
        known=RigidTransform(rotation,[.1,-.2,.4])
        camera=known.inverse().apply(target)
        fitted,report=diagnostics(camera,target,[.057,.057],sheet_count=1)
        self.assertTrue(report['numerical_checks_passed'])
        self.assertFalse(report['reflection_preferred']);self.assertFalse(report['reflection_test_applicable'])
        probe=known.inverse().apply([[.23,-.37,.8]])
        np.testing.assert_allclose(fitted.apply(probe),[[.23,-.37,.8]],atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(fitted.R),1)

    def test_noisy_plane_does_not_report_arbitrary_svd_normal_as_reflection(self):
        rng=np.random.default_rng(4);target=target_points(self.placement())
        for i in range(8):
            camera=target-[.2,.1,1]+rng.normal(0,.0002,target.shape)
            _,report=diagnostics(camera,target,[.057,.057],sheet_count=1)
            self.assertFalse(report['reflection_preferred'])
            self.assertLess(report['fit_rms_m'],.001)

    def test_eight_reliable_centers_are_supported_but_seven_rejected(self):
        target=target_points(self.placement());indices=np.delete(np.arange(9),4)
        _,report=diagnostics(target[indices]-[1,2,3],target[indices],[.057,.057],point_indices=indices,sheet_count=1)
        self.assertEqual(report['excluded_point_indices'],[4]);self.assertTrue(report['numerical_checks_passed'])
        with self.assertRaises(ValueError):
            diagnostics(target[indices[:-1]],target[indices[:-1]],[.057,.057],point_indices=indices[:-1],sheet_count=1)

    def test_single_mode_prompts_for_one_anchor_and_no_sheet_offset(self):
        answers=iter(['','yes','.2 -.4 .6','yes','yes']);prompts=[]
        console=Console(lambda message:(prompts.append(message),next(answers))[1],lambda text:None)
        placement=prompt_placement(console,'flat',{'spacing_m':[.057,.057],'robot_frame':'robot_base'},'epoch')
        self.assertEqual(placement['calibration_mode'],'single_grid')
        self.assertNotIn('sheet2_offset_m',placement)
        self.assertFalse(any('Offset option' in p for p in prompts))


class SingleGridWorkflowTests(unittest.TestCase):
    setUp=workflow_tests.WorkflowTests.setUp
    terminal=workflow_tests.WorkflowTests.terminal
    run_flow=workflow_tests.WorkflowTests.run_flow

    def test_single_placement_default_is_shared_across_cameras(self):
        answers=['yes','no','flat','','yes','.1 .2 .3','yes','yes',
                 'camA','0','','camB','0','','done','done','no']
        result,_,calibrate,manifest=self.run_flow(answers)
        self.assertEqual(result,0);self.assertEqual(calibrate.call_count,2)
        a,b=[call.args[1] for call in calibrate.call_args_list]
        self.assertEqual(a['placement_id'],b['placement_id'])
        self.assertEqual(a['calibration_mode'],'single_grid')
        self.assertEqual(target_points(a).shape,(9,3))
        self.assertEqual(manifest['status'],'setup_complete')


if __name__=='__main__':unittest.main()
