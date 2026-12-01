"""Placement geometry and robot-origin identity guards."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from kinect_pipeline.placements import make_placement
from kinect_pipeline.calibration import target_points
from kinect_pipeline import workflow,cli
from kinect_pipeline.storage import write_json
import test_workflow as workflow_tests


class PlacementGeometryTests(unittest.TestCase):
    def test_both_sheet_types_and_robot_height(self):
        upper=np.array([.3,-.4,.5])
        for sign in (-1,1):
            offset=[0,sign*.215,-.111]
            placement=make_placement('sheet',offset,upper,[.057,.057],'robot_base','origin')
            points=target_points(placement)
            np.testing.assert_allclose(points[9],upper)
            np.testing.assert_allclose(points[9]-points[0],[0,sign*.215,.111])
            np.testing.assert_allclose(points[2]-points[0],[.114,0,0])
            np.testing.assert_allclose(points[6]-points[0],[0,.114,0])
            np.testing.assert_allclose(points[17]-points[9],[.114,.114,0])

    def test_custom_offset_spacing_and_nonzero_origin(self):
        placement=make_placement('custom',[.02,.13,-.08],[1,2,3],[.04,.06],'robot_base','epoch')
        points=target_points(placement)
        np.testing.assert_allclose(points[0],[.98,1.87,2.92])
        np.testing.assert_allclose(points[9],[1,2,3])
        np.testing.assert_allclose(points[17],[1.08,2.12,3])

    def test_invalid_measurements_rejected(self):
        for offset in ([0,.2,0],[0,.2,.1],[0,float('nan'),-.1]):
            with self.assertRaises(ValueError):make_placement('bad',offset,[0,0,0],[.057,.057],'robot','epoch')

    def test_manual_selection_is_command_default(self):
        with patch.object(workflow,'run',return_value=0) as run:
            workflow.main([])
        self.assertEqual(run.call_args.args[0].selection,'manual')

    def test_merge_refuses_distinct_robot_origins_before_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);paths=[]
            for i,origin in enumerate(('epoch_A','epoch_B')):
                metadata={'frame':'robot_base','units':'meters','scene_id':'scene','pose_id':str(i),
                          'calibration_sha256':'hash','robot_origin_id':origin,
                          'calibration_report':{'numerical_checks_passed':True}}
                path=root/f'{i}.npz';np.savez(path,points=np.array([[0,0,0]],np.float32),
                    colors=np.array([[1,2,3]],np.uint8),metadata=json.dumps(metadata));paths.append(path)
            with self.assertRaisesRegex(ValueError,'robot origins'):
                cli.merge(SimpleNamespace(clouds=paths,out=root/'merge',voxel_mm=3,min_views=1,diagnostic_alignment=True))


class PlacementWorkflowTests(unittest.TestCase):
    setUp=workflow_tests.WorkflowTests.setUp
    terminal=workflow_tests.WorkflowTests.terminal
    run_flow=workflow_tests.WorkflowTests.run_flow
    def test_robot_restart_invalidates_existing_profiles(self):
        origin=workflow.choose_robot_origin(self.registry,self.terminal(['yes']))
        self.assertNotEqual(origin,'epoch')
        with self.assertRaisesRegex(ValueError,'robot origin'):
            workflow.validate_profile(self.registry.data['cameras']['cam'],robot_origin_id=origin)

    def test_legacy_untracked_calibration_is_not_reused(self):
        data=dict(self.data);data.pop('robot_origin_id')
        write_json(self.calibration,data);self.registry.put('cam',self.calibration)
        with self.assertRaisesRegex(ValueError,'robot origin'):
            workflow.validate_profile(self.registry.data['cameras']['cam'],robot_origin_id='epoch')

    def test_multiple_cameras_share_one_measurement_per_placement(self):
        answers=['yes','no',
            'left_sheet','2','yes','1','0 -.4 -.517','yes','yes',
            'camA','0','','camB','0','','next',
            'right_sheet','2','yes','2','.2 .4 -.517','yes','yes',
            'camC','0','','done','done','no']
        result,_,calibrate,manifest=self.run_flow(answers)
        self.assertEqual(result,0);self.assertEqual(calibrate.call_count,3)
        self.assertEqual(len(manifest['sheet_placements']),2)
        a,b,c=[call.args[1] for call in calibrate.call_args_list]
        self.assertEqual(a['placement_id'],b['placement_id'])
        self.assertNotEqual(a['placement_id'],c['placement_id'])
        self.assertEqual(a['robot_origin_id'],c['robot_origin_id'])
        self.assertEqual(manifest['views'],[])


if __name__=='__main__':unittest.main()
