"""Refit saved robot targets and create an offline inspection cloud without hardware."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinect_pipeline.acquisition import hardware_lock
from kinect_pipeline.lab import Lab, DEFAULT_ROOT
from kinect_pipeline.robot_service import RobotService
from kinect_pipeline.robot_coordinates import registration_transform


def recover(root, workspace_id, session_id, compare_session=None, capture_id=None, cloud_name='Robot calibration inspection'):
    # Use the same process lock as the web server before changing saved records.
    with hardware_lock(Path(root) / 'server'):
        lab = Lab(root)
        robot = RobotService(lab)
        folder = lab.store.root / 'validation' / 'robot_median_scale'
        folder.mkdir(parents=True, exist_ok=True)
        backup = folder / 'before_recovery.sqlite3'
        if not backup.exists():
            with sqlite3.connect(lab.store.database) as source, sqlite3.connect(backup) as target:
                source.backup(target)
        comparison = None
        comparison_snapshot = None
        if compare_session:
            comparison = robot.fit(workspace_id, compare_session, saved_only=True)
            comparison_snapshot = robot.save_snapshot(workspace_id,compare_session)
        fitted = robot.fit(workspace_id, session_id, saved_only=True)
        registration = robot.activate(workspace_id, session_id, saved_only=True)
        capture_id = capture_id or fitted['samples']['10']['capture_id']
        existing = next((s for s in lab.store.list('scene', workspace_id)
                         if s.get('source_capture_id') == capture_id and s['name'] == cloud_name
                         and s['status'] == 'complete'), None)
        scene = existing or robot.archive_capture(workspace_id, capture_id, cloud_name)
        exported = lab.export_robot(workspace_id, scene['id'], saved_only=True)
        result = dict(workspace_id=workspace_id, session_id=session_id, registration_id=registration['id'],
                      report=fitted['report'], comparison_report=comparison['report'] if comparison else None,
                      comparison_registration=comparison_snapshot,
                      scene=scene, export=exported, origin_scope='saved_calibration',
                      note='One stationary burst only; target poses were not concatenated. Live origin remains unconfirmed.')
        if comparison:
            comparison_capture=comparison['samples']['10']['capture_id']
            comparison_scene=next((s for s in lab.store.list('scene',workspace_id)
                                  if s.get('source_capture_id')==comparison_capture and s['status']=='complete'),None)
            comparison_scene=comparison_scene or robot.archive_capture(workspace_id,comparison_capture,
                'Earlier robot run - saved capture',saved_snapshot=True)
            comparison_export=lab.export_robot(workspace_id,comparison_scene['id'],saved_only=True,
                                               fit_id=comparison_snapshot['id'])
            result.update(comparison_scene=comparison_scene,comparison_export=comparison_export)
            profile=lab.owned('calibration',fitted['calibration_id'],workspace_id)
            other_profile=lab.owned('calibration',comparison['calibration_id'],workspace_id)
            if (profile['sensor_id'],profile['source_frame']) == (other_profile['sensor_id'],other_profile['source_frame']):
                camera=np.array([comparison['samples'][str(i)]['camera_center_m'] for i in range(1,11)])
                target=np.array([comparison['samples'][str(i)]['robot_target_m'] for i in range(1,11)])
                shared=camera @ np.asarray(profile['R']).T + profile['t']
                errors=np.linalg.norm(registration_transform(registration).apply(shared)-target,axis=1)*1000
                result['transfer_validation']=dict(test_session_id=comparison['id'],
                    rms_mm=float(np.sqrt(np.mean(errors**2))),max_mm=float(errors.max()),errors_mm=errors.tolist(),
                    translation_refitted=False,
                    note='Comparison is meaningful only if the physical camera mounting and robot origin were unchanged.')
        (folder / 'recovery.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--compare-session')
    parser.add_argument('--capture')
    parser.add_argument('--cloud-name', default='Robot calibration inspection')
    args = parser.parse_args()
    print(json.dumps(recover(args.data_root, args.workspace, args.session, args.compare_session,
                             args.capture, args.cloud_name), indent=2))


if __name__ == '__main__':
    main()
