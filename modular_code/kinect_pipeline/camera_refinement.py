"""Optional multi-round ball calibration after the mandatory shared-grid fit."""
from copy import deepcopy
import json
import numpy as np

from .acquisition import Progress
from .lab import record
from .lab_store import identifier, now
from .multi_ball_alignment import (BALL_SELECTION_METHOD, measure_balls, solve_alignment, ball_geometry_error,
    BALL_FIT_POLICY_VERSION, BALL_MAX_RMS_MM, BALL_MAX_ERROR_MM, BALL_MAX_ROTATION_DEG)
from .processing import default_recipe, quality_selection
from .raw_scene import RawData, measured_grid, mapped_colors, digest
from .segmentation.options import validate_boxes
from .shared_calibration import transform, grid_seed_usable
from .storage import write_json, load_frame
from .temporal_fusion import apply_fusion
from .transforms import RigidTransform, fit_rigid


def round_pairs(value, camera, reference):
    report = value['measurement']
    target = np.asarray([b['center_m'] for b in report['measurements'][reference]],float).reshape(-1,3)
    source = np.asarray([b['center_m'] for b in report['measurements'][camera]],float).reshape(-1,3)
    view = report['views'][camera]
    # Older accepted rounds used every reference center, in the same order.
    reference_indices = view.get('reference_ball_indices',list(range(len(target))))
    return source[view['matched_ball_indices']],target[reference_indices]


def error_metrics(source, target, model):
    errors = np.linalg.norm(model.apply(source)-target,axis=1)*1000
    return dict(rms_mm=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                max_mm=float(errors.max()) if len(errors) else None,errors_mm=errors.tolist())


def fit_ball_rounds(rounds, cameras, reference):
    """Fit all valid correspondences per camera; folds remain diagnostic only."""
    if not rounds:
        raise ValueError('Accept at least one measured ball round')
    identity = RigidTransform(np.eye(3),np.zeros(3))
    models, reports, warnings = {}, {}, []
    for camera in cameras:
        pairs = [round_pairs(r,camera,reference) for r in rounds]
        source,target = (np.concatenate([p[i] for p in pairs]) for i in (0,1))
        problem = ball_geometry_error(source,target)
        model = identity if camera == reference or problem else fit_rigid(source,target)
        fitted = error_metrics(source,target,model)
        leave_ball,leave_round = [],[]
        if camera != reference and problem is None and len(source) >= 4:
            for i in range(len(source)):
                keep = np.arange(len(source)) != i
                try:
                    fold = fit_rigid(source[keep],target[keep])
                except ValueError:
                    leave_ball = []
                    break
                leave_ball.append(float(np.linalg.norm(fold.apply(source[i])-target[i])*1000))
        if camera != reference and len(rounds) >= 2:
            for i,(held_source,held_target) in enumerate(pairs):
                train_source,train_target = (np.concatenate([p[k] for j,p in enumerate(pairs) if j != i]) for k in (0,1))
                try:
                    fold = fit_rigid(train_source,train_target)
                    leave_round.append(dict(round_index=i+1,**error_metrics(held_source,held_target,fold)))
                except ValueError:
                    leave_round.append(dict(round_index=i+1,rms_mm=None,reason='Other rounds do not constrain rotation'))
        held_rms = float(np.sqrt(np.mean(np.square(leave_ball)))) if leave_ball else None
        angle = float(np.degrees(np.arccos(np.clip((np.trace(model.R)-1)/2,-1,1))))
        if problem is None and (fitted['rms_mm'] > BALL_MAX_RMS_MM or fitted['max_mm'] > BALL_MAX_ERROR_MM or angle > BALL_MAX_ROTATION_DEG):
            problem = f'Fit exceeds {BALL_MAX_RMS_MM:g} mm RMS, {BALL_MAX_ERROR_MM:g} mm max error or {BALL_MAX_ROTATION_DEG:g}° rotation limits'
        passed = problem is None
        applied = camera != reference and passed
        reports[camera] = dict(**fitted,before_rms_mm=error_metrics(source,target,identity)['rms_mm'],
            points=len(source),rotation_deg=angle,
            shift_mm=float(np.linalg.norm(model.apply(source.mean(0))-source.mean(0))*1000) if len(source) else 0.,
            leave_one_ball_out_rms_mm=held_rms,leave_one_ball_out_mm=leave_ball,leave_one_round_out=leave_round,
            refinement_applied=applied,skipped=camera != reference and not passed,
            skip_reason=problem,numerical_checks_passed=passed)
        models[camera] = (model if passed else identity).to_dict()
        if camera != reference:
            if not passed:
                warnings.append(f'Camera {camera}: keeping its starting calibration. {problem}.')
            elif fitted['rms_mm'] > 8 or fitted['max_mm'] > 15:
                warnings.append(f'Camera {camera}: fitted errors exceed the preferred 8 mm RMS / 15 mm maximum targets; saving is allowed up to {BALL_MAX_RMS_MM:g} / {BALL_MAX_ERROR_MM:g} mm.')
            if held_rms is not None and held_rms > 12:
                warnings.append(f'Camera {camera}: leave-one-ball-out RMS is {held_rms:.2f} mm. Held-out errors are advisory; validate the merge independently.')
    reference_points = np.concatenate([round_pairs(r,reference,reference)[1] for r in rounds])
    spread = np.linalg.svd(reference_points-reference_points.mean(0),compute_uv=False)/np.sqrt(len(reference_points))
    if len(reference_points) == 3:
        warnings.append('One three-ball arrangement cannot provide held-out rotation checks. Add another round with different positions and heights.')
    elif spread[2] < .01:
        warnings.append('Ball centers lie close to one plane. Vary both positions and heights in another round.')
    refined = [c for c in cameras if reports[c]['refinement_applied']]
    skipped = {c:reports[c]['skip_reason'] for c in cameras if reports[c]['skipped']}
    failures = [dict(round_index=i+1,camera_id=c,**failure) for i,r in enumerate(rounds)
                for c,items in r['measurement'].get('measurement_failures',{}).items() for failure in items]
    return dict(method='accumulated_ball_camera_calibration_v1',policy_version=BALL_FIT_POLICY_VERSION,
        reference_camera_id=reference,rounds=len(rounds),ball_observations=len(reference_points),
        ball_observations_per_camera={c:v['points'] for c,v in reports.items()},transforms=models,views=reports,
        refined_camera_ids=refined,skipped_cameras=skipped,partial_refinement=bool(skipped),measurement_failures=failures,
        save_limits=dict(rms_mm=BALL_MAX_RMS_MM,max_mm=BALL_MAX_ERROR_MM,rotation_deg=BALL_MAX_ROTATION_DEG),
        spread_mm=(spread*1000).tolist(),height_span_mm=float(np.ptp(reference_points[:,2])*1000),
        grid_points_used_for_final_fit=False,scale_applied=False,final_fit_uses_all_points=True,
        validation_used_for_point_selection=False,numerical_checks_passed=bool(refined),physical_accuracy_verified=False,
        validation_scope='Leave-one-ball/round-out checks reuse these captures; no independent physical validation.',warnings=warnings)


class CameraRefinement:
    def __init__(self, lab, segmenter):
        self.lab, self.store, self.segmenter = lab, lab.store, segmenter

    def start(self, workspace_id, camera_ids, reference, circumference_mm=210):
        workspace = self.lab.workspace(workspace_id)
        if not isinstance(camera_ids, list) or not 2 <= len(camera_ids) <= 4 or len(set(camera_ids)) != len(camera_ids):
            raise ValueError('Choose two to four distinct calibrated camera slots')
        if reference not in camera_ids:
            raise ValueError('Include the fixed reference camera')
        if workspace.get('robot_reference_camera_id') not in (None, reference):
            raise ValueError('Keep the workspace robot reference camera fixed')
        if isinstance(circumference_mm,bool) or not isinstance(circumference_mm,(int,float)) or not np.isfinite(circumference_mm) or not 60 <= circumference_mm <= 600:
            raise ValueError('Enter the measured circumference of every ball, in millimeters (60–600)')
        profiles = {c:self.lab.profile(workspace,c,strict=True) for c in camera_ids}
        seeds = {c:self.lab.owned('calibration',p.get('grid_calibration_id',p['id']),workspace_id) for c,p in profiles.items()}
        for camera, seed in seeds.items():
            if not seed.get('observation_id') or not grid_seed_usable(seed) or seed['pose_id'] != profiles[camera]['pose_id']:
                raise ValueError('Complete a valid grid initialization for every selected camera first')
            self.lab.calibration_file(seed)
        value = record(workspace_id, method='multi_round_ball_refinement_v1', shared_frame_id=workspace['shared_frame']['id'],
            camera_ids=camera_ids, reference_camera_id=reference, circumference_mm=float(circumference_mm),
            initial_profile_ids={c:p['id'] for c,p in profiles.items()},
            grid_profile_ids={c:p['id'] for c,p in seeds.items()}, rounds=[],pending=None,report=None,
            status='collecting',revision=0,application_run_id=self.lab.run_id,synthetic=workspace['synthetic'])
        # The unchanged reference may already be refined from an earlier session.
        # Its active pose defines the target frame; every other camera starts from its grid pose.
        value['grid_profile_ids'][reference] = profiles[reference]['id']
        value['pending'] = self.new_pending(1)
        with self.store.transaction() as tx:
            current = tx.get('workspace', workspace_id)
            if any(current['cameras'][c]['calibration_id'] != profiles[c]['id'] for c in camera_ids):
                raise ValueError('Camera calibration changed; start again')
            current['camera_refinement_session_id'] = value['id']
            tx.put('camera_refinement',value); tx.put('workspace',current,replace=True)
        return value

    @staticmethod
    def new_pending(index):
        return dict(id=identifier(),index=index,captures={},boxes={},suggestion_errors={},suggestion_reports={},manual_boxes=[],measurement=None,report=None)

    def session(self, workspace_id, session_id, *, require_run=True):
        value = self.lab.owned('camera_refinement',session_id,workspace_id)
        workspace = self.lab.workspace(workspace_id)
        if (workspace.get('camera_refinement_session_id') != session_id
                or workspace['shared_frame']['id'] != value['shared_frame_id']):
            raise ValueError('This refinement belongs to an earlier setup; start again')
        expected = value.get('saved_profile_ids',value['initial_profile_ids'])
        for camera in value['camera_ids']:
            profile = self.lab.profile(workspace,camera,strict=True,saved_only=not require_run)
            if profile['id'] != expected[camera]:
                raise ValueError('A selected camera calibration changed; start a new refinement')
        if workspace.get('robot_reference_camera_id') not in (None,value['reference_camera_id']):
            raise ValueError('The fixed robot reference changed; start again with that camera')
        if require_run and value['application_run_id'] != self.lab.run_id:
            raise ValueError('Resume the refinement after confirming unchanged mountings and any partially captured scene')
        if value['status'] in ('ready','review','collecting'):
            updated = False
            if value['rounds'] and (value.get('report') or {}).get('policy_version') != BALL_FIT_POLICY_VERSION:
                value['report'] = fit_ball_rounds(value['rounds'],value['camera_ids'],value['reference_camera_id'])
                updated = True
            pending = value.get('pending')
            if pending and pending.get('measurement') and (pending.get('report') or {}).get('policy_version') != BALL_FIT_POLICY_VERSION:
                pending['report'] = fit_ball_rounds(value['rounds']+[pending],value['camera_ids'],value['reference_camera_id'])
                updated = True
            if updated:
                value = self.write(value)
        return value

    def write(self, value):
        with self.store.transaction() as tx:
            previous = tx.get('camera_refinement',value['id'])
            if previous['revision'] != value['revision']:
                raise ValueError('This refinement changed in another request; reload it')
            value['revision'] += 1
            return tx.put('camera_refinement',value,replace=True)

    @staticmethod
    def collecting(value):
        if value['status'] in ('saved','cancelled','restored') or value['pending'] is None:
            raise ValueError('Start another round before capturing or editing its balls')
        return value['pending']

    def capture(self, workspace_id, session_id, camera, stationary, progress=None):
        progress = progress or Progress()
        value = self.session(workspace_id,session_id); pending = self.collecting(value)
        if camera not in value['camera_ids']:
            raise ValueError('Choose a camera in this refinement')
        if stationary is not True:
            raise ValueError('Keep all balls and camera mounts stationary between this round’s captures')
        if self.lab.acquisition.synthetic:
            self.lab.acquisition.camera_ball_round=pending['index']
        capture = self.lab.capture(workspace_id,camera,'camera_balls',pairs=12,progress=progress)
        progress.check(); self.session(workspace_id,session_id)
        pending['captures'][camera] = capture['id']; pending['boxes'].pop(camera,None)
        pending['suggestion_reports'].pop(camera,None)
        pending['manual_boxes']=[c for c in pending['manual_boxes'] if c!=camera]
        pending.update(measurement=None,report=None)
        pending.pop('prediction_from_previous_rounds',None);pending.pop('evidence',None)
        value['status'] = 'collecting'
        value = self.write(value)
        # Captures are retained even if the optional model worker is unavailable.
        try:
            return self.suggest(workspace_id,session_id,[camera],progress)
        except (ValueError,OSError) as error:
            progress.check()
            value = self.session(workspace_id,session_id)
            value['pending']['suggestion_errors'][camera] = str(error)
            return self.write(value)

    def capture_all(self, workspace_id, session_id, progress=None):
        """One-click capture and tennis-ball detection for every connected Kinect.

        Cameras whose assigned sensors are not connected are reported and left
        to the existing per-camera capture button.
        """
        progress = progress or Progress()
        value = self.session(workspace_id,session_id); pending = self.collecting(value)
        workspace = self.lab.workspace(workspace_id)
        devices = {device['sensor_id'] for device in self.lab.acquisition.devices()}
        connected, missing = [], []
        for camera in value['camera_ids']:
            sensor = workspace['cameras'][camera].get('sensor_id')
            (connected if sensor and sensor in devices else missing).append(camera)
        progress.log('Connected Kinects: '+', '.join(connected) if connected else 'none')
        if missing:
            progress.log('Missing/disconnected Kinects: '+', '.join(missing)+' — capture them individually later if needed')
        if not connected:
            raise ValueError('No connected Kinects for this refinement; connect an assigned sensor first')
        for camera in connected:
            progress.check()
            progress.log(f'Camera {camera}: capturing tennis-ball round…')
            self.capture(workspace_id,session_id,camera,True,progress)
        progress.check()
        # Rerun detection over all captured views to match ball boxes across cameras.
        self.suggest(workspace_id,session_id,None,progress)
        value = self.session(workspace_id,session_id)
        value['pending']['connectivity'] = dict(connected=connected,missing=missing)
        value = self.write(value)
        return value

    def suggest(self, workspace_id, session_id, cameras=None, progress=None):
        progress = progress or Progress()
        value = self.session(workspace_id,session_id); pending = self.collecting(value)
        cameras = list(pending['captures']) if cameras is None else cameras
        if not cameras or any(c not in pending['captures'] for c in cameras):
            raise ValueError('Capture each requested view before detecting balls')
        for camera in cameras:
            capture = self.lab.owned('capture',pending['captures'][camera],workspace_id)
            frame = load_frame(self.store.artifact(capture['frame']))
            if frame.metadata['array_sha256'] != capture['array_sha256']:
                raise ValueError('The saved ball image changed')
            progress.log(f'Camera {camera}: suggesting tennis-ball boxes with DINO…')
            report = self.segmenter.detect(frame.rgb,'tennis ball','balls',progress,dino_variant='tiny')
            progress.check()
            pending['boxes'][camera] = [d['box_xyxy_rgb'] for d in report['detections']]
            pending['suggestion_reports'][camera] = report
            pending['manual_boxes']=[c for c in pending['manual_boxes'] if c!=camera]
            pending['suggestion_errors'].pop(camera,None)
        if set(pending['suggestion_reports'])==set(value['camera_ids']) and not pending['manual_boxes']:
            from .segmentation.ball_suggestions import common_ball_boxes
            views=[]
            for camera in value['camera_ids']:
                capture=self.lab.owned('capture',pending['captures'][camera],workspace_id)
                profile=self.lab.owned('calibration',value['grid_profile_ids'][camera],workspace_id)
                frame=load_frame(self.store.artifact(capture['frame']))
                views.append((dict(camera_id=camera,calibration=str(self.lab.calibration_file(profile)),
                                   calibration_sha256=profile['sha256']),frame))
            pending['boxes'],pending['common_suggestions_matched']=common_ball_boxes(views,pending['suggestion_reports'],value['circumference_mm'])
        self.session(workspace_id,session_id)
        pending.update(measurement=None,report=None)
        pending.pop('prediction_from_previous_rounds',None);pending.pop('evidence',None)
        value['status']='collecting'
        value = self.write(value)
        return value

    def boxes(self, workspace_id, session_id, boxes):
        value = self.session(workspace_id,session_id); pending = self.collecting(value)
        if not isinstance(boxes,dict) or set(boxes) != set(pending['captures']):
            raise ValueError('Review boxes for the captured views in this round')
        for camera, selections in boxes.items():
            cap = self.lab.owned('capture',pending['captures'][camera],workspace_id)
            w,h = cap['rgb_size']
            if not isinstance(selections,list):raise ValueError('Use a list of ball rectangles')
            validate_boxes([dict(id=i+1,box=b,origin='manual') for i,b in enumerate(selections)],w,h)
            if selections!=pending['boxes'].get(camera) and camera not in pending['manual_boxes']:
                pending['manual_boxes'].append(camera)
        pending.update(boxes=deepcopy(boxes),measurement=None,report=None)
        pending.pop('prediction_from_previous_rounds',None);pending.pop('evidence',None)
        value['status'] = 'collecting'
        return self.write(value)

    def raw_round(self, value, progress):
        """Reuse native bursts without creating a scene or changing active poses."""
        chunks=[]; views=[]; grids=[]; offset=0
        for index,camera in enumerate(value['camera_ids']):
            capture = self.lab.owned('capture',value['pending']['captures'][camera],value['workspace_id'])
            profile = self.lab.owned('calibration',value['grid_profile_ids'][camera],value['workspace_id'])
            self.lab.calibration_file(profile)
            frame,frames = self.lab.frames(capture)
            if (capture['pose_id'] != profile['pose_id'] or capture['sensor_id'] != profile['sensor_id']
                    or capture['source_frame'] != profile['source_frame']
                    or capture.get('sensor_geometry_sha256') != profile.get('sensor_geometry_sha256')):
                raise ValueError('Capture and grid seed use different camera mounting or sensor geometry')
            times=[f.metadata['depth_timestamp_ms'] for f in frames]
            if (len(frames)<3 or any(b<=a for a,b in zip(times,times[1:])) or max(times)-min(times)>5000
                    or any(any(f.metadata[k]!=frame.metadata[k] for k in ('sensor_id','pose_id','capture_id','camera_frame')) for f in frames)):
                raise ValueError('Ball fitting needs a short ordered burst from one unchanged sensor capture')
            valid=measured_grid(frame); yy,xx=np.nonzero(valid)
            points=transform(profile).apply(frame.xyz_m[valid]).astype(np.float32)
            rgb,colored=mapped_colors(frame,valid)
            arrays=dict(points=points,depth_pixels_xy=np.column_stack((xx,yy)).astype(np.int32),
                        accepted_depth_mask=valid,has_color=colored[valid])
            paths=sorted(self.store.artifact(capture['frame']).parent.parent.glob('pair_*/frame.npz'),key=lambda p:int(p.parent.name.split('_')[-1]))
            entry=dict(camera_id=camera,raw_offset=offset,raw_count=len(points),
                calibration=str(self.lab.calibration_file(profile)),calibration_sha256=profile['sha256'],
                capture_id=capture['id'],burst=[dict(path=str(p),sha256=digest(p)) for p in paths])
            arrays['metadata']=json.dumps(dict(calibration_report=profile['report']))
            views.append(dict(entry=entry,reference=frame,burst=frames,arrays=arrays))
            grid=np.full(valid.shape,-1,np.int64);grid[valid]=offset+np.arange(len(points));grids.append(grid)
            chunks.append((points,rgb[valid],colored[valid],np.full(len(points),index,np.int16),np.arange(len(points))))
            offset+=len(points);progress.check()
        arrays=[np.concatenate([c[i] for c in chunks]) for i in range(5)]
        return RawData(dict(scene_id=value['pending']['id'],shared_frame_id=value['shared_frame_id']),views,*arrays,grids)

    def measure_balls(self, raw, boxes, circumference_mm, mask, progress):
        return measure_balls(raw, boxes, circumference_mm, mask, progress, self.segmenter)

    def fit(self, workspace_id, session_id, progress=None):
        progress = progress or Progress()
        value = self.session(workspace_id,session_id); pending = self.collecting(value)
        if set(pending['captures']) != set(value['camera_ids']):
            raise ValueError('Capture all selected cameras before measuring this round')
        if len(pending['boxes'].get(value['reference_camera_id'],[])) < 3:
            raise ValueError('Mark at least three reference-camera balls; other views may have different counts')
        raw = self.raw_round(value,progress)
        pending['evidence']={view['entry']['camera_id']:deepcopy(view['entry']) for view in raw.views}
        recipe=default_recipe('balanced'); fusion=recipe['steps']['temporal_fusion']
        raw,sources,_=apply_fusion(raw,fusion,recipe['steps']['depth'],progress,{})
        mask=quality_selection(raw,recipe,progress,geometry_only=True)[0]
        mask &= np.concatenate([s['is_temporal'] for s in sources])
        measurements,reports = self.measure_balls(raw,pending['boxes'],value['circumference_mm'],mask,progress)
        measurement = solve_alignment(measurements,value['reference_camera_id'],reports)
        measurement.update(selection_method=BALL_SELECTION_METHOD,segmentation_reports=reports)
        pending['measurement'] = measurement
        pending['measured_at'] = now()
        pending['report'] = fit_ball_rounds(value['rounds']+[pending],value['camera_ids'],value['reference_camera_id'])
        if value['rounds']:
            prior = fit_ball_rounds(value['rounds'],value['camera_ids'],value['reference_camera_id'])
            pending['prediction_from_previous_rounds'] = {}
            for camera in value['camera_ids']:
                source,target=round_pairs(pending,camera,value['reference_camera_id'])
                model=prior['transforms'][camera]
                pending['prediction_from_previous_rounds'][camera]=error_metrics(source,target,RigidTransform(model['R'],model['t']))
        progress.check();self.session(workspace_id,session_id)
        value['status']='review'
        return self.write(value)

    def accept(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id);pending=self.collecting(value)
        if value['status']!='review' or not pending.get('measurement'):
            raise ValueError('Measure and review the round first')
        value['rounds'].append(pending);value['pending']=None
        value['report']=fit_ball_rounds(value['rounds'],value['camera_ids'],value['reference_camera_id'])
        value['status']='ready'
        return self.write(value)

    def next_round(self, workspace_id, session_id, discard=False):
        value=self.session(workspace_id,session_id,require_run=not discard)
        if discard:
            for camera in value['camera_ids']:
                self.lab.profile(self.lab.workspace(workspace_id),camera,strict=True)
            value['application_run_id']=self.lab.run_id
        if value['status'] in ('saved','cancelled','restored'):
            raise ValueError('Start a new refinement for additional rounds')
        if value['pending'] and not discard:
            raise ValueError('Accept or discard this round before starting another')
        value['pending']=self.new_pending(len(value['rounds'])+1);value['status']='collecting'
        return self.write(value)

    def review_last(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id)
        if value['status']!='ready' or value['pending'] or not value['rounds']:
            raise ValueError('Finish the current round before reviewing an accepted round')
        value['pending']=value['rounds'].pop()
        value['status']='review'
        value['report']=fit_ball_rounds(value['rounds'],value['camera_ids'],value['reference_camera_id']) if value['rounds'] else None
        return self.write(value)

    def resume(self, workspace_id, session_id, unchanged):
        value=self.session(workspace_id,session_id,require_run=False)
        if value['pending'] and value['pending']['captures'] and unchanged is not True:
            raise ValueError('Confirm the partly captured ball arrangement is unchanged, or discard that round')
        for camera in value['camera_ids']:
            self.lab.profile(self.lab.workspace(workspace_id),camera,strict=True)
        value['application_run_id']=self.lab.run_id
        return self.write(value)

    def cancel(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id,require_run=False)
        if value['status']=='saved':
            raise ValueError('Use Restore grid calibration to undo a saved refinement')
        value['status']='cancelled'
        return self.write(value)

    def save(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id)
        if value['status']!='ready' or value['pending'] or not value['report']['numerical_checks_passed']:
            raise ValueError('Accept the round, resolve failed fit checks, then save the complete ball fit')
        for accepted in value['rounds']:
            for camera,evidence in accepted['evidence'].items():
                if digest(evidence['calibration'])!=evidence['calibration_sha256'] or any(digest(f['path'])!=f['sha256'] for f in evidence['burst']):
                    raise ValueError('A saved calibration or burst changed after measurement; review that round')
        proposed={};reference=value['reference_camera_id']
        for camera in value['camera_ids']:
            if camera==reference or not value['report']['views'][camera].get('refinement_applied',False):
                proposed[camera]=value['initial_profile_ids'][camera];continue
            seed=self.lab.owned('calibration',value['grid_profile_ids'][camera],workspace_id)
            correction=value['report']['transforms'][camera]; model=RigidTransform(correction['R'],correction['t'])
            original=transform(seed); metrics=value['report']['views'][camera]
            source,target=(np.concatenate([round_pairs(r,camera,reference)[i] for r in value['rounds']]) for i in (0,1))
            profile=deepcopy(seed)
            profile.update(id=identifier(),created_at=now(),method='camera_ball_refinement_v1',
                grid_calibration_id=seed['id'],refinement_session_id=session_id,
                reference_calibration_id=value['initial_profile_ids'][reference],
                camera_points_m=original.inverse().apply(source).tolist(),shared_points_m=target.tolist(),
                R=(model.R@original.R).tolist(),t=model.apply(original.t).tolist())
            profile['report']=dict(fit_rms_m=metrics['rms_mm']/1000,fit_max_m=metrics['max_mm']/1000,
                leave_one_out_max_m=max(metrics['leave_one_ball_out_mm'],default=0)/1000 if metrics['leave_one_ball_out_mm'] else None,
                reflection_preferred=False,numerical_checks_passed=metrics['numerical_checks_passed'],
                numerical_validation_domain='measured_ball_centers',physical_accuracy_verified=False,
                grid_initialization_report=seed['report'],ball_calibration=value['report'],
                note='All accepted ball centers determine this fit. Grid centers only initialize correspondence and the unchanged reference frame.')
            path=self.store.directory(workspace_id,'calibrations',profile['id'])/'calibration.json'
            path.parent.mkdir(parents=True,exist_ok=False)
            profile.pop('path',None);profile.pop('sha256',None);write_json(path,profile)
            profile.update(path=self.store.relative(path),sha256=digest(path));proposed[camera]=profile
        self.session(workspace_id,session_id)
        with self.store.transaction() as tx:
            current=tx.get('workspace',workspace_id);saved=tx.get('camera_refinement',session_id)
            if (saved['revision']!=value['revision'] or current.get('robot_reference_camera_id') not in (None,reference)
                    or any(current['cameras'][c]['calibration_id']!=value['initial_profile_ids'][c] for c in value['camera_ids'])):
                raise ValueError('Camera calibration changed while saving; reload the refinement')
            ids={}
            for camera,profile in proposed.items():
                if isinstance(profile,str):ids[camera]=profile
                else:
                    tx.put('calibration',profile);ids[camera]=profile['id']
                    current['cameras'][camera].update(calibration_id=profile['id'],confirmed_run_id=self.lab.run_id,status='ready')
            value.update(saved_profile_ids=ids,status='saved',revision=value['revision']+1)
            current['last_check_id']=None
            tx.put('camera_refinement',value,replace=True);tx.put('workspace',current,replace=True)
        return value

    def restore_grid(self, workspace_id, session_id):
        value=self.session(workspace_id,session_id)
        if value['status']!='saved':raise ValueError('Only a saved refinement can restore its starting profiles')
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            for camera in value['camera_ids']:
                if workspace['cameras'][camera]['calibration_id']!=value['saved_profile_ids'][camera]:
                    raise ValueError('Camera calibration changed after this refinement')
                if camera!=value['reference_camera_id']:
                    workspace['cameras'][camera]['calibration_id']=value['initial_profile_ids'][camera]
            workspace['last_check_id']=None
            value.update(status='restored',revision=value['revision']+1)
            tx.put('workspace',workspace,replace=True);tx.put('camera_refinement',value,replace=True)
        return value
