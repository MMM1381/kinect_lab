"""Guided ten-position registration and robot-coordinate cloud inspection."""
from io import BytesIO
import json
import struct
import time
import urllib.error
import urllib.request
import numpy as np

from .acquisition import Progress
from .lab import record, finite_vector
from .lab_store import identifier
from .raw_scene import digest
from .shared_calibration import transform
from .robot_coordinates import cloud_robot_transform, fit_robot_coordinates
from .robot_target import target_candidates, measure_target, solve_robot_points

# Preset auto-calibration waypoints in robot-frame millimeters, exact order.
ROBOT_WAYPOINTS_MM = [
    (-10, -10, -400),
    (10, 10, -450),
    (-150, 0, -500),
    (0, -150, -500),
    (0, 150, -500),
    (150, 0, -500),
    (150, 150, -400),
    (-150, -150, -400),
    (-150, 150, -400),
    (150, -150, -400),
]

DELTA_URL_DEFAULT = 'http://127.0.0.1:8000'


def delta_request(url, method, path, body=None, timeout=30):
    """Small stdlib HTTP proxy for the Delta panel REST API (no CORS)."""
    payload = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        str(url).rstrip('/') + path, data=payload, method=method,
        headers={'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors='replace')
        try:
            detail = json.loads(detail)
            detail = detail.get('error', detail)
            if isinstance(detail, dict):
                detail = detail.get('message', detail)
        except ValueError:
            pass
        raise ValueError(f'Delta panel error {error.code}: {detail}')
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ValueError(f'Delta panel unreachable at {url}: {error}')


class RobotService:
    def __init__(self, lab):
        self.lab=lab
        self.store=lab.store

    def start(self, workspace_id, camera_id, offset_mm):
        if isinstance(offset_mm,bool) or not isinstance(offset_mm,(int,float)) or not np.isfinite(offset_mm) or not 1<=offset_mm<=1000:
            raise ValueError('Enter the circle-center distance in millimeters, between 1 and 1000')
        workspace=self.lab.workspace(workspace_id)
        profile=self.lab.profile(workspace,str(camera_id),strict=True)
        value=record(workspace_id,method='robot_target_rigid_v1',reference_camera_id=str(camera_id),
                     reference_pose_id=profile['pose_id'],calibration_id=profile['id'],
                     shared_frame_id=workspace['shared_frame']['id'],offset_mm=float(offset_mm),
                     offset_robot_m=[0.,0.,-float(offset_mm)/1000],application_run_id=self.lab.run_id,
                     robot_anchor_epoch=identifier(),samples={},pending=None,appearance=None,radius_mm=None,
                     status='collecting',fit=None,report=None,auto=None,synthetic=workspace['synthetic'])
        with self.store.transaction() as tx:
            current=tx.get('workspace',workspace_id)
            current.update(robot_reference_camera_id=str(camera_id),robot_calibration_session_id=value['id'],
                           robot_anchor_epoch=value['robot_anchor_epoch'],robot_confirmed_run_id=None,
                           robot_registration_id=None)
            tx.put('robot_calibration',value)
            tx.put('workspace',current,replace=True)
        return value

    def session(self, workspace_id, session_id, current=True, allow_previous_run=False, saved_only=False):
        value=self.lab.owned('robot_calibration',session_id,workspace_id)
        workspace=self.lab.workspace(workspace_id)
        if current:
            if (workspace.get('robot_calibration_session_id')!=session_id
                    or value['robot_anchor_epoch']!=workspace.get('robot_anchor_epoch')
                    or value['shared_frame_id']!=workspace['shared_frame']['id']):
                raise ValueError('This robot calibration is stale. Start again after a robot reset or shared-frame change')
            if value['application_run_id']!=self.lab.run_id and not allow_previous_run:
                raise ValueError('Confirm the robot origin is unchanged before resuming this calibration')
            profile=self.lab.profile(workspace,value['reference_camera_id'],strict=True,saved_only=saved_only)
            if profile['id']!=value['calibration_id'] or profile['pose_id']!=value['reference_pose_id']:
                raise ValueError('The reference camera changed. Start a new robot calibration')
        return value

    def resume(self, workspace_id, session_id, unchanged):
        if unchanged is not True:
            raise ValueError('Confirm that the robot has not restarted or changed its origin')
        value=self.session(workspace_id,session_id,allow_previous_run=True)
        value['application_run_id']=self.lab.run_id
        if value['status']=='complete':
            workspace=self.lab.workspace(workspace_id)
            registration=self.lab.robot_registration(dict(workspace,robot_confirmed_run_id=self.lab.run_id))
            if registration.get('session_id')!=session_id:
                raise ValueError('A different robot registration is active; start a new calibration')
            with self.store.transaction() as tx:
                workspace=tx.get('workspace',workspace_id)
                workspace['robot_confirmed_run_id']=self.lab.run_id
                tx.put('workspace',workspace,replace=True)
        return self.store.save('robot_calibration',value,replace=True)

    def capture(self, workspace_id, session_id, point_index, small_xyz_mm, progress=None):
        progress=progress or Progress()
        value=self.session(workspace_id,session_id)
        if value['status']=='complete':
            raise ValueError('Start a new calibration to collect a new robot origin')
        if type(point_index) is not int or not 1<=point_index<=10:
            raise ValueError('Choose a target position from 1 to 10')
        if point_index!=1 and value['appearance'] is None:
            raise ValueError('Capture and mark the first disk before moving to the next position')
        robot=finite_vector(small_xyz_mm)/1000
        if np.max(np.abs(robot))>1:
            raise ValueError('Check that the entered tool coordinates are in millimeters')
        if self.lab.acquisition.synthetic:
            self.lab.acquisition.robot_target_robot_m=(robot+value['offset_robot_m']).tolist()
        captured=self.lab.capture(workspace_id,value['reference_camera_id'],'robot_target',pairs=12,progress=progress)
        progress.check()
        paths=sorted(self.store.artifact(captured['frame']).parent.parent.glob('pair_*/frame.npz'))
        evidence=[dict(path=self.store.relative(path),sha256=digest(path)) for path in paths]
        value=self.session(workspace_id,session_id)
        value['pending']=dict(point_index=point_index,capture_id=captured['id'],small_xyz_mm=(robot*1000).tolist(),
                              robot_target_m=(robot+value['offset_robot_m']).tolist(),burst=evidence,
                              measurement=None,error=None)
        value.update(fit=None,report=None,status='collecting')
        self.store.save('robot_calibration',value,replace=True)
        if value['appearance'] is not None:
            return self.measure(workspace_id,session_id,progress=progress)
        return value

    def measure(self, workspace_id, session_id, box=None, progress=None):
        progress=progress or Progress()
        value=self.session(workspace_id,session_id)
        if not value['pending']:
            raise ValueError('Capture the current robot position first')
        if value['appearance'] is None and box is None:
            raise ValueError('Draw a rough bounding box around the first target disk')
        captured=self.lab.owned('capture',value['pending']['capture_id'],workspace_id)
        reference,frames=self.lab.frames(captured)
        profile=self.lab.owned('calibration',value['calibration_id'],workspace_id)
        model=transform(profile)
        progress.log('Detecting the target disk and measuring its board plane…')
        measurements=[];failures=[]
        try:
            for candidate in target_candidates(reference.rgb,value['appearance'],box):
                progress.check()
                try:
                    measured=measure_target(frames,candidate)
                    measured['shared_center_m']=model.apply(measured['camera_center_m']).tolist()
                    if value['radius_mm'] is not None and abs(measured['radius_mm']-value['radius_mm'])>max(3,value['radius_mm']*.2):
                        continue
                    measurements.append(measured)
                except ValueError as error:
                    failures.append(str(error))
            previous=[s for key,s in value['samples'].items() if int(key)!=value['pending']['point_index']]
            if len(measurements)>1 and previous:
                target=np.asarray(value['pending']['robot_target_m'])
                scores=[]
                for measured in measurements:
                    distances=[abs(np.linalg.norm(np.asarray(measured['shared_center_m'])-s['shared_center_m'])
                                   -np.linalg.norm(target-s['robot_target_m'])) for s in previous]
                    scores.append(float(np.sqrt(np.mean(np.square(distances)))))
                if len(previous)>=4 and np.linalg.matrix_rank(np.asarray([s['shared_center_m'] for s in previous])-
                                                              np.mean([s['shared_center_m'] for s in previous],axis=0))==3:
                    try:
                        predicted=fit_robot_coordinates([s['shared_center_m'] for s in previous],[s['robot_target_m'] for s in previous])
                        scores=[float(np.linalg.norm(predicted.apply(m['shared_center_m'])-target)) for m in measurements]
                    except ValueError:
                        pass
                order=np.argsort(scores)
                if scores[order[0]]<.02 and scores[order[1]]-scores[order[0]]>.01:
                    measurements=[measurements[order[0]]]
            if len(measurements)!=1:
                raise ValueError('Several possible disks were found; draw a box around the intended target' if measurements
                                 else failures[0] if failures else 'The target could not be measured; draw a box or recapture')
            value['pending'].update(measurement=measurements[0],error=None)
        except ValueError as error:
            value['pending'].update(measurement=None,error=str(error))
        progress.check()
        # A capture is useful even if detection failed; retain it for box correction.
        self.session(workspace_id,session_id)
        return self.store.save('robot_calibration',value,replace=True)

    def accept(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id)
        pending=value['pending']
        if not pending or not pending['measurement']:
            raise ValueError('Measure and review the disk before accepting this position')
        if value['appearance'] is None:
            value['appearance']=pending['measurement']['appearance']
            value['radius_mm']=pending['measurement']['radius_mm']
        index=str(pending['point_index'])
        value['samples'][index]=dict(pending,**pending['measurement'])
        value.update(pending=None,fit=None,report=None,status='ready_to_fit' if len(value['samples'])==10 else 'collecting')
        return self.store.save('robot_calibration',value,replace=True)

    def fit(self, workspace_id, session_id, progress=None, saved_only=False):
        progress=progress or Progress()
        value=self.session(workspace_id,session_id,current=not saved_only)
        if value['pending']:
            raise ValueError('Accept or discard the pending capture before fitting')
        samples=[value['samples'][str(i)] for i in range(1,11) if str(i) in value['samples']]
        for sample in samples:
            progress.check()
            for item in sample['burst']:
                if digest(self.store.artifact(item['path']))!=item['sha256']:
                    raise ValueError('A saved robot calibration capture changed; retake that position')
        progress.log('Estimating scale from every valid 6/4 split, then fitting rotation and translation on all ten points…')
        fitted,report=solve_robot_points(samples)
        progress.check()
        if value.get('report') and value['report'].get('model')!='robot_median_scale_v1':
            value.setdefault('fit_history',[]).append(dict(fit=value.get('fit'),report=value['report']))
        value.update(fit=fitted.to_dict(),report=report,status='fitted' if report['numerical_checks_passed'] else 'needs_review')
        return self.store.save('robot_calibration',value,replace=True)

    def activate(self, workspace_id, session_id, saved_only=False):
        value=self.session(workspace_id,session_id,allow_previous_run=saved_only,saved_only=saved_only)
        if value['status']!='fitted' or not value['fit'] or not value['report']['numerical_checks_passed']:
            raise ValueError('Fit all ten positions and resolve failed numerical checks before activation')
        registration=self.registration_record(value,saved_only)
        self.registration_artifact(registration)
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            workspace.update(robot_registration_id=registration['id'],robot_confirmed_run_id=None if saved_only else self.lab.run_id)
            tx.put('robot_registration',registration)
            tx.put('workspace',workspace,replace=True)
            value['status']='complete';tx.put('robot_calibration',value,replace=True)
        return registration

    def registration_record(self, value, saved_only=True):
        first=value['samples']['1']
        return record(value['workspace_id'],method='robot_target_median_scale_v1',shared_frame_id=value['shared_frame_id'],
                            name='Calibration '+value['created_at'],calibration_created_at=value['created_at'],
                            robot_origin_id=identifier(),robot_frame='robot_base',session_id=value['id'],
                            robot_anchor_epoch=value['robot_anchor_epoch'],
                            reference_camera_id=value['reference_camera_id'],reference_pose_id=value['reference_pose_id'],
                            calibration_id=value['calibration_id'],rotation=value['fit']['rotation'],translation_m=value['fit']['t'],
                            scale=value['fit'].get('scale',1.),
                            source_basis_change=value['fit']['source_basis_change'],robot_handedness='left',
                            origin_scope='saved_calibration' if saved_only else 'current_robot',
                            shared_point_m=first['shared_center_m'],robot_point_m=first['robot_target_m'],
                            offset_robot_m=value['offset_robot_m'],report=value['report'],physical_accuracy_verified=False,
                            synthetic=value['synthetic'])

    def registration_artifact(self, registration):
        path=self.store.directory(registration['workspace_id'],'robot_fits',registration['id'])/'fit.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(registration,indent=2,allow_nan=False),encoding='utf-8')
        registration.update(fit_artifact=self.store.relative(path),fit_sha256=digest(path))

    def save_snapshot(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id,current=False)
        if not value.get('fit') or not value.get('report',{}).get('numerical_checks_passed'):
            raise ValueError('Fit all ten positions and pass numerical checks before saving a snapshot')
        registration=self.registration_record(value)
        self.registration_artifact(registration)
        return self.store.save('robot_registration',registration)

    def discard(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id)
        value['pending']=None
        return self.store.save('robot_calibration',value,replace=True)

    def _delta_move_and_wait(self, delta_url, xyz_mm, duration_s, progress):
        """Submit the panel's 'Delta only' move and poll until it finishes."""
        result = delta_request(delta_url, 'POST', '/v1/motions/delta', dict(
            kind='delta', position_mm=dict(x=xyz_mm[0], y=xyz_mm[1], z=xyz_mm[2]),
            duration_s=duration_s,
        ))
        operation = result.get('id')
        if not operation:
            raise ValueError('Delta move was submitted without an operation id')
        deadline = time.monotonic() + 600
        while True:
            progress.check()
            if time.monotonic() > deadline:
                raise ValueError(f'Delta operation {operation} is still active; check the Delta panel')
            state = delta_request(delta_url, 'GET', f'/v1/operations/{operation}')
            status = state.get('status')
            if status == 'completed':
                return state
            if status in ('failed', 'cancelled'):
                error = state.get('error') or {}
                message = error.get('message', error) if isinstance(error, dict) else error
                raise ValueError(f'Delta operation {operation} {status}: {message}')
            time.sleep(0.5)

    def run_auto(self, workspace_id, session_id, delta_url=DELTA_URL_DEFAULT, duration_s=6.0, settle_s=1.5, progress=None):
        """One-click ten-position calibration: move Delta to each preset waypoint,
        settle, capture/measure, and continue; pause for manual marking on failure."""
        progress = progress or Progress()
        value = self.session(workspace_id, session_id)
        if value['status'] == 'complete':
            raise ValueError('This calibration already has its ten positions')
        if value.get('pending'):
            if value['pending'].get('measurement'):
                self.accept(workspace_id, session_id)
            else:
                raise ValueError('Mark the disk for the captured position, then resume the auto run')
        if not isinstance(delta_url, str) or not delta_url.startswith(('http://', 'https://')):
            raise ValueError('Enter the Delta panel URL, such as http://127.0.0.1:8000')
        for number in (float(duration_s), float(settle_s)):
            if not np.isfinite(number) or number <= 0:
                raise ValueError('Duration and settle time must be positive')

        def phase(status, point_index=None, message=None):
            current = self.session(workspace_id, session_id)
            current['auto'] = dict(status=status, point_index=point_index, message=message,
                                   waypoint_mm=list(ROBOT_WAYPOINTS_MM[point_index - 1]) if point_index else None)
            return self.store.save('robot_calibration', current, replace=True)

        moving = False
        try:
            for index in range(1, 11):
                value = self.session(workspace_id, session_id)
                if str(index) in value['samples']:
                    continue
                x, y, z = ROBOT_WAYPOINTS_MM[index - 1]
                progress.check()
                progress.log(f'Position {index}/10: Moving Delta to ({x}, {y}, {z}) mm…')
                phase('running', index, f'Position {index}/10: Moving Delta to ({x}, {y}, {z}) mm…')
                moving = True
                self._delta_move_and_wait(delta_url, [x, y, z], duration_s, progress)
                moving = False
                progress.log('Waiting to settle…')
                deadline = time.monotonic() + settle_s
                while time.monotonic() < deadline:
                    progress.check()
                    time.sleep(0.1)
                progress.log('Capturing & detecting disk…')
                self.capture(workspace_id, session_id, index, [x, y, z], progress)
                value = self.session(workspace_id, session_id)
                pending = value.get('pending') or {}
                if pending.get('point_index') != index:
                    raise ValueError('The captured position does not match the auto waypoint')
                if pending.get('measurement'):
                    self.accept(workspace_id, session_id)
                    progress.log(f'Position {index}/10: disk detected and accepted.')
                    continue
                phase('paused', index,
                      f'Position {index}/10: disk not auto-detected — mark the circle manually, '
                      'then click Resume auto-calibration.')
                return value
            progress.check()
            progress.log('All ten positions captured. Fitting ten-position transform…')
            self.fit(workspace_id, session_id, progress)
            value = self.session(workspace_id, session_id)
            value['auto'] = dict(status='done', point_index=None, message=None,
                                 waypoint_mm=None,
                                 summary='Auto-calibration finished: ten positions captured and the transform fitted.')
            return self.store.save('robot_calibration', value, replace=True)
        except BaseException:
            if moving:
                try:
                    delta_request(delta_url, 'POST', '/v1/stop', {})
                except Exception:
                    pass
            try:
                current = self.session(workspace_id, session_id)
                current['auto'] = dict(status='stopped', point_index=None, message=None,
                                       waypoint_mm=None, summary='Auto-calibration stopped.')
                self.store.save('robot_calibration', current, replace=True)
            except Exception:
                pass
            raise

    def scene(self, workspace_id, scene_id, registration_id=None, cloud_sha256=None, fit_id=None):
        registration=(self.lab.saved_robot_registration(workspace_id,fit_id) if fit_id else
                      self.lab.robot_registration(self.lab.workspace(workspace_id),saved_only=True))
        if registration_id is not None and registration['id']!=registration_id:
            raise ValueError('Robot registration changed. Reload the robot cloud before picking points')
        scene=self.lab.owned('scene',scene_id,workspace_id)
        if scene['status']!='complete' or scene['shared_frame_id']!=registration['shared_frame_id']:
            raise ValueError('Choose a completed cloud from this shared frame')
        path=self.store.artifact(scene['cloud']);sha=digest(path)
        if cloud_sha256 is not None and cloud_sha256!=sha:
            raise ValueError('The saved cloud changed. Reload it before selecting points')
        with np.load(path,allow_pickle=False) as data:
            arrays={k:data[k].copy() for k in data.files}
        metadata=json.loads(str(arrays['metadata']))
        if metadata.get('frame_kind')!='shared':
            raise ValueError('Choose a shared-frame scene; already transformed exports cannot be transformed twice')
        mapping=cloud_robot_transform(registration,metadata)
        return scene,registration,arrays,mapping,sha

    def cloud_info(self, workspace_id, scene_id, fit_id=None):
        scene,registration,arrays,mapping,sha=self.scene(workspace_id,scene_id,fit_id=fit_id)
        return dict(scene_id=scene_id,name=scene['name'],registration_id=registration['id'],cloud_sha256=sha,
                    points=len(arrays['points']),frame='robot_base',units='meters',transform=mapping.to_dict(),
                    origin_scope='saved_calibration',robot_origin_id=registration['robot_origin_id'],fit_id=fit_id)

    def archive_capture(self, workspace_id, capture_id, name, saved_snapshot=False):
        """Build one raw scene from an existing burst without claiming live mounting/origin confirmation."""
        from .raw_scene import archive_scene
        workspace=self.lab.workspace(workspace_id)
        capture=self.lab.owned('capture',capture_id,workspace_id)
        camera_id=capture['camera_id']
        profile=(self.lab.owned('calibration',capture['calibration_id'],workspace_id) if saved_snapshot else
                 self.lab.profile(workspace,camera_id,strict=True,saved_only=True))
        self.lab.calibration_file(profile)
        if not profile['report']['numerical_checks_passed']:
            raise ValueError('The capture camera snapshot has not passed numerical checks')
        if (capture['calibration_id']!=profile['id'] or capture['pose_id']!=profile['pose_id']
                or capture['shared_frame_id']!=profile['shared_frame_id']):
            raise ValueError('The saved capture must match the current calibration snapshot and shared frame')
        value=record(workspace_id,name=name,camera_ids=[camera_id],captures={camera_id:capture_id},
                     calibrations={camera_id:profile['id']},status='collecting',scene_kind='raw',raw_schema_version=1,
                     shared_frame_id=capture['shared_frame_id'],quality_profile='balanced',voxel_mm=3.,strict=True,
                     synthetic=capture['synthetic'],source_capture_id=capture_id,source_purpose=capture['purpose'])
        self.store.save('scene',value)
        return archive_scene(self.lab,workspace_id,value)

    def packet(self, workspace_id, scene_id, registration_id, cloud_sha256, fit_id=None):
        if not isinstance(registration_id,str) or not registration_id or not isinstance(cloud_sha256,str) or len(cloud_sha256)!=64:
            raise ValueError('Load the current robot cloud before requesting its points')
        _,_,arrays,mapping,_=self.scene(workspace_id,scene_id,registration_id,cloud_sha256,fit_id)
        total=len(arrays['points']);rows=np.linspace(0,total-1,min(total,500000),dtype=np.uint32) if total else np.array([],np.uint32)
        flags=arrays.get('is_generated',np.zeros(total,bool))[rows].astype(np.uint8)
        flags |= arrays.get('has_color',np.ones(total,bool))[rows].astype(np.uint8)<<1
        flags |= arrays.get('is_temporal',np.zeros(total,bool))[rows].astype(np.uint8)<<2
        return BytesIO(struct.pack('<4I',1,len(rows),total,500000)+mapping.apply(arrays['points'][rows]).astype('<f4').tobytes()
                       +arrays['colors'][rows].tobytes()+flags.tobytes()+rows.astype('<u4').tobytes())

    def point(self, workspace_id, scene_id, index, registration_id, cloud_sha256, fit_id=None):
        if not isinstance(registration_id,str) or not registration_id or not isinstance(cloud_sha256,str) or len(cloud_sha256)!=64:
            raise ValueError('Reload the robot cloud before selecting points')
        _,registration,arrays,mapping,_=self.scene(workspace_id,scene_id,registration_id,cloud_sha256,fit_id)
        if type(index) is not int or not 0<=index<len(arrays['points']):
            raise ValueError('Choose a point index inside the selected cloud')
        point=mapping.apply(arrays['points'][index])
        return dict(index=index,xyz_m=point.tolist(),xyz_cm=(point*100).tolist(),xyz_mm=(point*1000).tolist(),
                    rgb=arrays['colors'][index].tolist(),frame='robot_base',registration_id=registration['id'],
                    robot_origin_id=registration['robot_origin_id'],
                    interpolated=bool(arrays.get('is_generated',np.zeros(len(arrays['points']),bool))[index]))
