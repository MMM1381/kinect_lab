"""Persistent shared camera coordinates and independent rigid robot registration."""
from contextlib import redirect_stdout
import io
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import sqlite3
import numpy as np

from . import cli
from .acquisition import NativeAcquisition, Progress
from .calibration import DEFAULT_MAX_PLANE_CORRECTION_M, detect_square_center, sample_burst_centers
from .lab_store import LabStore, identifier, now
from .quality import QualityConfig, assess
from .shared_calibration import grid_points, solve_camera, locate_board, compare_layout, transform, grid_seed_usable
from .storage import load_frame, write_json, save_ply
from .viewer import create_viewer
from .sensors import SENSORS, camera_type, sensor_type, rgb_size
from .sensor_geometry import calibrate_frame, validate_geometry, geometry_digest

DEFAULT_ROOT = Path(__file__).resolve().parents[1]/'data/lab'


def record(workspace_id=None, **values):
    return dict(id=identifier(),created_at=now(),workspace_id=workspace_id,**values)


def finite_vector(value, size=3):
    array = np.asarray(value, float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'Enter {size} finite numbers')
    return array


class Lab:
    def __init__(self, root=DEFAULT_ROOT, acquisition=None, run_id=None):
        self.store = LabStore(root)
        self.acquisition = acquisition or NativeAcquisition(self.store.root)
        self.run_id = run_id or identifier()

    def owned(self, kind, item_id, workspace_id):
        item = self.store.get(kind,item_id)
        if item.get('workspace_id') != workspace_id:
            raise ValueError('This item belongs to another workspace')
        return item

    def workspace(self, workspace_id):
        workspace = self.store.get('workspace',workspace_id)
        for camera in workspace['cameras'].values():
            camera.setdefault('sensor_type',camera_type(camera))
            camera.setdefault('sensor_geometry_id',None)
            camera.setdefault('sensor_geometry_sha256',None)
        return workspace

    def sensor_geometry(self, profile_id, sensor_id=None, expected_sha256=None):
        if (not isinstance(profile_id,str) or len(profile_id)!=32
                or any(c not in '0123456789abcdef' for c in profile_id)):
            raise ValueError('Invalid sensor geometry profile identity')
        path=self.store.artifact(f'sensor_profiles/{profile_id}.json')
        model=json.loads(path.read_text(encoding='utf-8'))
        validate_geometry(model,sensor_id,'libfreenect')
        if (model.get('id')!=profile_id or not model.get('validated_for_activation')
                or not model.get('fit',{}).get('numerical_checks_passed')
                or not model.get('rgb_validation',{}).get('numerical_checks_passed')
                or not model.get('independent_validation',{}).get('numerical_checks_passed')):
            raise ValueError('This sensor geometry has not passed validation')
        if expected_sha256 and geometry_digest(model)!=expected_sha256:
            raise ValueError('The saved sensor geometry profile changed')
        return model

    def sensor_geometries(self):
        result=[]
        for path in (self.store.root/'sensor_profiles').glob('*.json'):
            try:
                model=self.sensor_geometry(path.stem)
            except (ValueError,KeyError,TypeError,json.JSONDecodeError):
                continue
            result.append(dict(id=model['id'],sensor_id=model['sensor_id'],
                               label=model.get('name','Calibrated Kinect v1'),
                               sha256=geometry_digest(model),fit=model['fit']))
        return sorted(result,key=lambda value:value['label'])

    def configure_sensor_geometry(self, workspace_id, camera_id, profile_id):
        workspace=self.workspace(workspace_id)
        camera=workspace['cameras'][str(camera_id)]
        model=self.sensor_geometry(profile_id,camera['sensor_id']) if profile_id else None
        if model and (not camera['sensor_id'] or camera_type(camera)!='kinect_v1'):
            raise ValueError('Assign the matching Kinect v1 before selecting sensor geometry')
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            camera=workspace['cameras'][str(camera_id)]
            if camera.get('sensor_geometry_id')==profile_id:
                return workspace
            if model and camera['sensor_id']!=model['sensor_id']:
                raise ValueError('The assigned Kinect changed; reopen Camera settings')
            sensor_id=camera['sensor_id']
            self._replace_camera(tx,workspace,camera)
            camera.update(sensor_id=sensor_id,sensor_geometry_id=profile_id,
                          sensor_geometry_sha256=geometry_digest(model) if model else None)
            return tx.put('workspace',workspace,replace=True)

    def configure_camera(self, workspace_id, camera_id, kind):
        kind = sensor_type(kind)
        with self.store.transaction() as tx:
            workspace = tx.get('workspace',workspace_id)
            camera = workspace['cameras'][str(camera_id)]
            if camera_type(camera) != kind:
                self._replace_camera(tx,workspace,camera)
                camera['sensor_type']=kind
            return tx.put('workspace',workspace,replace=True)

    def _replace_camera(self, tx, workspace, camera):
        """Retire one physical mounting while keeping immutable scene history."""
        had_calibration = bool(camera['calibration_id'])
        camera.update(sensor_id=None,mount_id=identifier(),status='uncalibrated',
                      calibration_id=None,confirmed_run_id=None,last_capture_id=None)
        camera.update(sensor_geometry_id=None,sensor_geometry_sha256=None)
        workspace.update(robot_registration_id=None,robot_confirmed_run_id=None,
                         robot_anchor_epoch=identifier(),last_check_id=None)
        lost_shared_frame = had_calibration and not any(
            c['calibration_id'] for c in workspace['cameras'].values())
        if lost_shared_frame:
            workspace['shared_frame'].update(id=identifier(),axes_confirmed=False)
        for value in tx.list('round',workspace['id']):
            if value['status']=='open' and (lost_shared_frame or camera['id'] in value['camera_ids']):
                value['status']='closed';tx.put('round',value,replace=True)

    def assign_sensor(self, workspace_id, camera_id, sensor_id, replace=False):
        camera_id=str(camera_id)
        if sensor_id is not None and (not isinstance(sensor_id,str) or not sensor_id):
            raise ValueError('Choose a connected sensor, or clear its assignment')
        workspace=self.workspace(workspace_id)
        if workspace['cameras'][camera_id]['sensor_id']==sensor_id:
            return workspace
        device=None
        if sensor_id is not None:
            matching=[d for d in self.acquisition.devices() if d['sensor_id']==sensor_id]
            if len(matching)!=1:
                raise ValueError('The selected sensor is not connected; rescan USB devices')
            device=matching[0]
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            camera=workspace['cameras'][camera_id]
            if device and device.get('sensor_type',camera_type(camera))!=camera_type(camera):
                raise ValueError('Choose the matching sensor type in Camera settings first')
            if sensor_id and any(c['id']!=camera_id and c['sensor_id']==sensor_id
                                 for c in workspace['cameras'].values()):
                raise ValueError('This sensor is already assigned to another camera slot')
            if camera['sensor_id']==sensor_id:
                return workspace
            if camera['sensor_id'] or camera['calibration_id']:
                if not replace:
                    raise ValueError('Replacing a sensor requires recalibration; use Camera settings to confirm the replacement')
                self._replace_camera(tx,workspace,camera)
            camera['sensor_id']=sensor_id
            return tx.put('workspace',workspace,replace=True)

    def robot_camera_candidates(self, workspace_id):
        workspace = self.workspace(workspace_id)
        candidates = []
        for camera in workspace['cameras'].values():
            try:
                self.profile(workspace,camera['id'],strict=True)
            except ValueError:
                continue
            candidates.append(camera)
        return [c['id'] for c in sorted(candidates,key=lambda c:-SENSORS[camera_type(c)]['robot_priority'])]

    def create_workspace(self, name, camera_count=4, spacing_m=(.057,.057), sheet_count=1,
                         second_offset_m=(0,.215,.111), handedness='right'):
        from .shared_coordinates import validate_handedness
        validate_handedness(handedness)
        if not isinstance(name,str) or not name.strip() or len(name)>120:
            raise ValueError('Give the workspace a name (up to 120 characters)')
        if isinstance(camera_count,bool) or int(camera_count)!=camera_count or not 1<=camera_count<=4:
            raise ValueError('A workspace supports one to four cameras')
        grid_points(spacing_m,sheet_count,second_offset_m)
        workspace = record(name=name.strip(),schema_version=1,synthetic=bool(self.acquisition.synthetic),
                           cameras={},robot_registration_id=None,robot_confirmed_run_id=None,last_check_id=None,
                           robot_anchor_epoch=identifier())
        workspace['shared_frame'] = dict(id=identifier(),spacing_m=list(map(float,spacing_m)),
            sheet_count=sheet_count,second_offset_m=list(map(float,second_offset_m)),
            axes='X follows columns, Y follows rows',handedness=handedness,axes_confirmed=False)
        for i in range(1,int(camera_count)+1):
            workspace['cameras'][str(i)] = dict(id=str(i),name=f'Camera {i}',sensor_id=None,mount_id=identifier(),
                sensor_type='kinect_v1',status='uncalibrated',calibration_id=None,confirmed_run_id=None,last_capture_id=None)
        return self.store.save('workspace',workspace)

    def set_shared_handedness(self, workspace_id, handedness):
        from .shared_coordinates import validate_handedness
        validate_handedness(handedness)
        with self.store.transaction() as tx:
            workspace = tx.get('workspace', workspace_id)
            workspace['shared_frame'].update(handedness=handedness, axes='X follows columns, Y follows rows')
            return tx.put('workspace', workspace, replace=True)

    def profile(self, workspace, camera_id, strict=False, saved_only=False):
        camera = workspace['cameras'].get(str(camera_id))
        if camera is None:
            raise ValueError('Camera slot not found')
        if camera['status']!='ready' or not camera['calibration_id']:
            raise ValueError(f'{camera["name"]} needs calibration')
        if not saved_only and camera['confirmed_run_id']!=self.run_id:
            raise ValueError('Confirm the saved camera mountings are unchanged before using them')
        profile = self.owned('calibration',camera['calibration_id'],workspace['id'])
        if profile['shared_frame_id']!=workspace['shared_frame']['id'] or profile['pose_id']!=camera['mount_id']:
            raise ValueError('Camera calibration belongs to a different shared frame or mounting')
        if profile.get('sensor_geometry_sha256')!=camera.get('sensor_geometry_sha256'):
            raise ValueError('Camera calibration uses another sensor geometry; recalibrate this camera')
        if strict and not profile['report']['numerical_checks_passed'] and not grid_seed_usable(profile):
            raise ValueError('This operation requires a camera calibration passing numerical checks')
        self.calibration_file(profile)
        return profile

    def calibration_file(self, profile):
        path=self.store.artifact(profile['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=profile['sha256']:
            raise ValueError('Saved calibration file changed; restore it or recalibrate')
        return path

    def confirm_mounts(self, workspace_id):
        with self.store.transaction() as tx:
            workspace = tx.get('workspace',workspace_id)
            for camera in workspace['cameras'].values():
                if camera['status']=='ready':
                    camera['confirmed_run_id']=self.run_id
            return tx.put('workspace',workspace,replace=True)

    def mark_moved(self, workspace_id, camera_id):
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            camera=workspace['cameras'][str(camera_id)]
            if camera['status']!='moved':
                camera.update(status='moved',mount_id=identifier(),confirmed_run_id=None)
            return tx.put('workspace',workspace,replace=True)

    def delete_workspace(self, workspace_id):
        return self.store.delete_workspace(workspace_id)

    def discard_capture(self, workspace_id, camera_id, round_id=None, scene_id=None, unbind_sensor=False):
        """Remove a captured image for a camera slot so it can be retaken.

        Supports active grid/setup/verify/recalibrate rounds (round_id +
        camera_id) and in-progress scenes (scene_id + camera_id). When the
        capture is not referenced by any other saved calibration or scene, its
        record and on-disk files are removed. Pass unbind_sensor=True to clear
        the slot's sensor assignment.
        """
        workspace = self.workspace(workspace_id)
        camera_id = str(camera_id)
        if camera_id not in workspace["cameras"]:
            raise ValueError("Camera slot not found")

        capture_id = None
        if round_id:
            value = self.owned("round", round_id, workspace_id)
            if value["status"] != "open":
                raise ValueError("This grid operation is closed")
            if camera_id not in value["camera_ids"]:
                raise ValueError("Camera is not in this round")
            observation_id = value.get("observations", {}).get(camera_id)
        elif scene_id:
            scene = self.owned("scene", scene_id, workspace_id)
            if scene["status"] not in ("collecting", "failed"):
                raise ValueError("Only collecting scenes can discard captures")
            if camera_id not in scene["camera_ids"]:
                raise ValueError("Camera is not in this scene")
            capture_id = scene["captures"].get(camera_id)
            observation_id = None
        else:
            raise ValueError("Provide round_id or scene_id")

        if capture_id is None:
            # For rounds, find the capture linked to this camera
            if round_id:
                for item in self.store.list("capture", workspace_id):
                    if item.get("camera_id") == camera_id and item.get("round_id") == round_id:
                        capture_id = item["id"]
                        break
            if capture_id is None:
                raise ValueError("No capture for this camera slot")

        capture = self.owned("capture", capture_id, workspace_id)

        # Determine whether this capture is referenced elsewhere before deleting files.
        referenced = False
        for item in self.store.list("capture", workspace_id):
            if item["id"] == capture_id:
                continue
            if item.get("round_id") == capture.get("round_id") or item.get("scene_id") == capture.get("scene_id"):
                referenced = True
                break
        for item in self.store.list("scene", workspace_id):
            if capture_id in item.get("captures", {}).values():
                referenced = True
                break
        for item in self.store.list("robot_calibration", workspace_id):
            for sample in item.get("samples", {}).values():
                for burst in sample.get("burst", []):
                    if burst.get("path") and capture_id in burst["path"]:
                        referenced = True
                        break
                if referenced:
                    break
            if referenced:
                break

        with self.store.transaction() as tx:
            # Remove from round observations or scene captures.
            if round_id:
                value = tx.get("round", round_id)
                if value.get("observations", {}).get(camera_id):
                    obs_id = value["observations"].pop(camera_id)
                    try:
                        tx.connection.execute("DELETE FROM records WHERE kind='observation' AND id=?", (obs_id,))
                    except sqlite3.Error:
                        pass
                tx.put("round", value, replace=True)
            else:
                scene = tx.get("scene", scene_id)
                scene["captures"].pop(camera_id, None)
                tx.put("scene", scene, replace=True)

            # Delete the capture record and its on-disk directory if unreferenced.
            tx.connection.execute("DELETE FROM records WHERE kind='capture' AND id=?", (capture_id,))
            if not referenced:
                directory = (self.store.root / capture["frame"]).resolve().parent
                if directory.is_relative_to(self.store.root) and directory.is_dir():
                    shutil.rmtree(directory, ignore_errors=True)

            # Optionally unbind the sensor from this slot.
            if unbind_sensor:
                camera = workspace["cameras"][camera_id]
                camera.update(sensor_id=None, last_capture_id=None)
                tx.put("workspace", workspace, replace=True)

        return dict(discarded=capture_id, camera_id=camera_id)

    def reset_shared_frame(self, workspace_id):
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            workspace['shared_frame'].update(id=identifier(),axes_confirmed=False)
            workspace.update(robot_registration_id=None,robot_confirmed_run_id=None,last_check_id=None)
            workspace['robot_anchor_epoch']=identifier()
            for camera in workspace['cameras'].values():
                camera.update(status='uncalibrated',calibration_id=None,mount_id=identifier(),
                              confirmed_run_id=None,sensor_id=None,last_capture_id=None)
                camera.update(sensor_geometry_id=None,sensor_geometry_sha256=None)
            for value in tx.list('round',workspace_id):
                if value['status']=='open':
                    value['status']='closed';tx.put('round',value,replace=True)
            tx.put('workspace',workspace,replace=True)
            return workspace

    def begin_round(self, workspace_id, kind, camera_ids=None, reference_camera_id=None, axes_confirmed=False):
        workspace=self.workspace(workspace_id)
        cameras=list(map(str,workspace['cameras'] if camera_ids is None else camera_ids))
        if not cameras or len(set(cameras))!=len(cameras) or any(c not in workspace['cameras'] for c in cameras):
            raise ValueError('Select distinct camera slots')
        if kind not in ('setup','recalibrate','verify'):
            raise ValueError('Unknown grid operation')
        reference=None
        if kind=='setup':
            if any(c['calibration_id'] for c in workspace['cameras'].values()):
                raise ValueError('Use a stationary reference camera, or explicitly start a new shared frame')
            if not axes_confirmed:
                raise ValueError('Confirm square 0 and the physical grid +X/+Y directions')
        elif kind=='verify':
            if len(cameras)<2:
                raise ValueError('Select at least two cameras to compare their layout')
            for camera in cameras:
                self.profile(workspace,camera,strict=True)
        else:
            reference_camera_id=str(reference_camera_id)
            if len(cameras)!=1 or reference_camera_id==cameras[0]:
                raise ValueError('Choose one moved camera and a different stationary reference')
            reference=self.profile(workspace,reference_camera_id,strict=True)
            cameras=[reference_camera_id,cameras[0]]
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            if kind=='setup':
                workspace['shared_frame']['axes_confirmed']=True
            if kind=='recalibrate':
                moved=workspace['cameras'][cameras[1]]
                if moved['status']!='moved':
                    moved.update(status='moved',mount_id=identifier(),confirmed_run_id=None)
            tx.put('workspace',workspace,replace=True)
            value=record(workspace_id,kind=kind,shared_frame_id=workspace['shared_frame']['id'],camera_ids=cameras,
                reference_camera_id=reference_camera_id,reference_calibration_id=reference['id'] if reference else None,
                observations={},status='open',application_run_id=self.run_id)
            return tx.put('round',value)

    def close_round(self, workspace_id, round_id):
        value=self.owned('round',round_id,workspace_id)
        value['status']='closed'
        return self.store.save('round',value,replace=True)

    def resume(self, workspace_id, kind, item_id):
        value=self.owned(kind,item_id,workspace_id)
        if kind not in ('round','scene') or value['shared_frame_id']!=self.workspace(workspace_id)['shared_frame']['id']:
            raise ValueError('Only current-frame grid rounds and scenes can be resumed')
        value['application_run_id']=self.run_id
        return self.store.save(kind,value,replace=True)

    def capture(self, workspace_id, camera_id, purpose='preview', round_id=None, scene_id=None,
                stationary_confirmed=False, pairs=12, progress=None):
        progress=progress or Progress()
        workspace=self.workspace(workspace_id)
        if bool(workspace['synthetic'])!=bool(self.acquisition.synthetic):
            raise ValueError('Synthetic and real workspaces must stay separate')
        camera_id=str(camera_id)
        camera=workspace['cameras'][camera_id]
        sensor_geometry=(self.sensor_geometry(camera['sensor_geometry_id'],camera['sensor_id'],
                                             camera.get('sensor_geometry_sha256'))
                         if camera.get('sensor_geometry_id') else None)
        if purpose not in ('preview','grid','anchor','scene','robot_target','camera_balls'):
            raise ValueError('Unknown capture purpose')
        if not isinstance(pairs,int) or isinstance(pairs,bool) or not 3<=pairs<=120:
            raise ValueError('Capture between 3 and 120 frame pairs')
        profile=None
        if camera['status']=='ready' and camera['confirmed_run_id']==self.run_id:
            profile=self.profile(workspace,camera_id)
        if purpose in ('scene','anchor','robot_target','camera_balls') and profile is None:
            raise ValueError('Calibrate this camera and confirm its mounting first')
        context=dict(workspace=workspace,camera_id=camera_id,purpose=purpose)
        if purpose=='grid':
            value=self.owned('round',round_id,workspace_id)
            if value['status']!='open' or value['shared_frame_id']!=workspace['shared_frame']['id'] or camera_id not in value['camera_ids']:
                raise ValueError('This grid operation is closed or belongs to another shared frame')
            if value.get('application_run_id')!=self.run_id:
                raise ValueError('Confirm the grid has stayed in exactly the same pose before resuming this round')
            context['round']=value
        if purpose=='scene':
            scene=self.owned('scene',scene_id,workspace_id)
            if (scene['status'] not in ('collecting','failed') or camera_id not in scene['camera_ids']
                    or scene['shared_frame_id']!=workspace['shared_frame']['id']
                    or scene['calibrations'][camera_id]!=profile['id']):
                raise ValueError('Start a new scene after changing camera calibrations or the shared frame')
            if scene.get('application_run_id')!=self.run_id:
                raise ValueError('Confirm the physical scene is unchanged before continuing earlier captures')
        if purpose in ('grid','scene') and not stationary_confirmed:
            raise ValueError('Confirm the grid/scene has not moved between USB-switched captures')
        value=record(workspace_id,camera_id=camera_id,purpose=purpose,round_id=round_id,scene_id=scene_id,
                     shared_frame_id=workspace['shared_frame']['id'],pose_id=camera['mount_id'],
                     calibration_id=profile['id'] if profile else None,synthetic=workspace['synthetic'],
                     application_run_id=self.run_id,robot_anchor_epoch=workspace.get('robot_anchor_epoch'))
        value.update(sensor_geometry=sensor_geometry,
                     sensor_geometry_sha256=geometry_digest(sensor_geometry) if sensor_geometry else None)
        directory=self.store.directory(workspace_id,'captures',value['id'])
        directory.parent.mkdir(parents=True,exist_ok=True)
        frame_path=self.acquisition.capture(directory,camera['mount_id'],pairs,camera['sensor_id'],context,progress)
        progress.check()
        frame=load_frame(frame_path)
        value.update(frame=self.store.relative(frame_path),sensor_id=frame.metadata['sensor_id'],
                     source_frame=frame.metadata['camera_frame'],array_sha256=frame.metadata['array_sha256'],
                     sensor_type=frame.metadata.get('sensor_type','kinect_v1'),rgb_size=rgb_size(frame),
                     depth_size=[frame.depth_mm.shape[1],frame.depth_mm.shape[0]])
        if value['sensor_type'] != camera_type(camera):
            raise ValueError('Captured sensor type differs from the configured camera slot')
        with self.store.transaction() as tx:
            current=tx.get('workspace',workspace_id)
            current_camera=current['cameras'][camera_id]
            if current_camera['mount_id']!=value['pose_id'] or current['shared_frame']['id']!=value['shared_frame_id']:
                raise ValueError('Camera or shared frame changed during capture; capture again')
            if current_camera['sensor_id'] and current_camera['sensor_id']!=value['sensor_id']:
                raise ValueError('Connected sensor differs from the saved camera slot')
            if any(c['id']!=camera_id and c['sensor_id']==value['sensor_id'] for c in current['cameras'].values()):
                raise ValueError('This Kinect is already assigned to another camera slot; switch the USB connection')
            current_camera.update(sensor_id=value['sensor_id'],last_capture_id=value['id'])
            tx.put('capture',value)
            tx.put('workspace',current,replace=True)
            if purpose=='scene':
                scene=tx.get('scene',scene_id)
                scene['captures'][camera_id]=value['id']
                tx.put('scene',scene,replace=True)
        return value

    def frames(self, capture):
        reference=self.store.artifact(capture['frame'])
        paths=sorted(reference.parent.parent.glob('pair_*/frame.npz'),key=lambda p:int(p.parent.name.split('_')[-1]))
        frames=[load_frame(p) for p in paths]
        frame=load_frame(reference)
        if (frame.metadata['array_sha256']!=capture['array_sha256'] or frame.metadata['pose_id']!=capture['pose_id']
                or frame.metadata['sensor_id']!=capture['sensor_id'] or frame.metadata['camera_frame']!=capture['source_frame']):
            raise ValueError('Capture data changed after it was saved')
        model=capture.get('sensor_geometry')
        if model and geometry_digest(model)!=capture.get('sensor_geometry_sha256'):
            raise ValueError('The capture sensor geometry snapshot changed')
        if model:
            frames=[calibrate_frame(f,model) for f in frames]
            frame=next(f for f,p in zip(frames,paths) if p==reference)
        return frame,frames

    def refine_click(self, workspace_id, capture_id, pixel):
        capture=self.owned('capture',capture_id,workspace_id)
        frame=load_frame(self.store.artifact(capture['frame']))
        pixel=finite_vector(pixel,2)
        if np.any(pixel<0) or np.any(pixel>=rgb_size(frame)):
            raise ValueError('Click inside the original RGB image')
        return detect_square_center(frame.rgb,pixel)

    def observe_grid(self, workspace_id, round_id, capture_id, pixels, progress=None):
        progress=progress or Progress()
        workspace=self.workspace(workspace_id)
        value=self.owned('round',round_id,workspace_id)
        capture=self.owned('capture',capture_id,workspace_id)
        if (value['status']!='open' or capture['round_id']!=round_id or capture['purpose']!='grid'
                or value['shared_frame_id']!=workspace['shared_frame']['id']):
            raise ValueError('Select a capture from the current grid operation')
        count=9*workspace['shared_frame']['sheet_count']
        if not isinstance(pixels,list) or len(pixels)!=count:
            raise ValueError(f'Label all {count} squares, using at most one skipped center per grid')
        indices=[i for i,p in enumerate(pixels) if p is not None]
        if any(sum(i//9==sheet for i in indices)<8 for sheet in range(count//9)):
            raise ValueError('At least eight reliable centers per grid are required')
        selected=np.asarray([finite_vector(pixels[i],2) for i in indices])
        frame,frames=self.frames(capture)
        if capture['pose_id']!=workspace['cameras'][capture['camera_id']]['mount_id']:
            raise ValueError('Camera mounting changed after this capture; start a new grid round')
        if np.any(selected<0) or np.any(selected>=rgb_size(frame)):
            raise ValueError('Selections must use original RGB pixel coordinates')
        if len({tuple(p) for p in selected})!=len(selected):
            raise ValueError('Select each physical square once')
        progress.log('Checking native depth and refining the selected centers across the burst…')
        geometry=[assess(f,frames,QualityConfig())[1] for f in frames]
        # Initial grid poses provide a coarse prior for matching balls across cameras.
        max_plane_correction_m = .015 if value['kind']=='setup' else DEFAULT_MAX_PLANE_CORRECTION_M
        points,sampling=sample_burst_centers(frames,geometry,selected,
                                             max_plane_correction_m=max_plane_correction_m)
        progress.check()
        if value['kind']=='verify' or (value['kind']=='recalibrate' and capture['camera_id']==value['reference_camera_id']):
            profile=self.profile(workspace,capture['camera_id'],strict=True)
            if capture['calibration_id']!=profile['id']:
                raise ValueError('Reference calibration changed after capture')
            locate_board(dict(point_indices=indices,camera_points_m=points.tolist()),profile,workspace['shared_frame'])
        observation=record(workspace_id,round_id=round_id,camera_id=capture['camera_id'],capture_id=capture_id,
            calibration_id=capture['calibration_id'],point_indices=indices,rgb_pixels_xy=selected.tolist(),
            camera_points_m=points.tolist(),sampling=sampling,shared_frame_id=value['shared_frame_id'])
        with self.store.transaction() as tx:
            value=tx.get('round',round_id)
            if value['status']!='open':
                raise ValueError('Grid operation was closed during processing')
            tx.put('observation',observation)
            value['observations'][capture['camera_id']]=observation['id']
            tx.put('round',value,replace=True)
        return observation

    def fit_camera(self, workspace_id, observation_id, progress=None):
        workspace=self.workspace(workspace_id)
        observation=self.owned('observation',observation_id,workspace_id)
        value=self.owned('round',observation['round_id'],workspace_id)
        capture=self.owned('capture',observation['capture_id'],workspace_id)
        if value['status']!='open' or value['shared_frame_id']!=workspace['shared_frame']['id']:
            raise ValueError('This grid operation is no longer current')
        pose,reference_report=None,None
        if value['kind']=='recalibrate':
            reference_id=value['reference_camera_id']
            if observation['camera_id']==reference_id:
                raise ValueError('The reference observation locates the grid; it does not replace the reference camera profile')
            reference=self.profile(workspace,reference_id,strict=True)
            reference_observation=self.owned('observation',value['observations'].get(reference_id),workspace_id)
            if reference['id']!=value['reference_calibration_id'] or reference_observation['calibration_id']!=reference['id']:
                raise ValueError('Reference calibration changed; begin a fresh grid operation')
            pose,reference_report=locate_board(reference_observation,reference,workspace['shared_frame'])
        elif value['kind']!='setup':
            raise ValueError('Layout verification cannot replace a calibration')
        fitted,report,expected=solve_camera(observation,workspace['shared_frame'],pose)
        profile=record(workspace_id,schema_version=2,source_frame=capture['source_frame'],
            target_frame='shared:'+workspace['shared_frame']['id'],frame_kind='shared',
            shared_frame_id=workspace['shared_frame']['id'],camera_id=observation['camera_id'],
            sensor_id=capture['sensor_id'],pose_id=capture['pose_id'],units='meters',
            R=fitted.R.tolist(),t=fitted.t.tolist(),report=report,
            target_configuration=workspace['shared_frame'],shared_points_m=expected.tolist(),
            camera_points_m=observation['camera_points_m'],observation_id=observation_id,
            reference_calibration_id=value['reference_calibration_id'],reference_report=reference_report,
            synthetic=workspace['synthetic'])
        profile.update(sensor_geometry=capture.get('sensor_geometry'),
                       sensor_geometry_sha256=capture.get('sensor_geometry_sha256'))
        directory=self.store.directory(workspace_id,'calibrations',profile['id'])
        directory.mkdir(parents=True,exist_ok=False)
        write_json(directory/'calibration.json',profile)
        profile['path']=self.store.relative(directory/'calibration.json')
        profile['sha256']=hashlib.sha256((directory/'calibration.json').read_bytes()).hexdigest()
        return self.store.save('calibration',profile)

    def activate_calibration(self, workspace_id, calibration_id, allow_preliminary=False):
        profile=self.owned('calibration',calibration_id,workspace_id)
        self.calibration_file(profile)
        report=profile['report']
        if (report['reflection_preferred'] or (not grid_seed_usable(profile) and
                (report['fit_rms_m']>.015 or (not report['numerical_checks_passed'] and not allow_preliminary)))):
            raise ValueError('Calibration failed checks; retain it as a diagnostic or explicitly allow a preliminary fit')
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            camera=workspace['cameras'][profile['camera_id']]
            if profile['pose_id']!=camera['mount_id'] or profile['shared_frame_id']!=workspace['shared_frame']['id']:
                raise ValueError('Camera or shared frame changed after this calibration was measured')
            camera.update(calibration_id=profile['id'],status='ready',confirmed_run_id=self.run_id)
            return tx.put('workspace',workspace,replace=True)

    def verify_layout(self, workspace_id, round_id, tolerance_m=.005, angle_deg=2.):
        workspace=self.workspace(workspace_id)
        value=self.owned('round',round_id,workspace_id)
        if value['kind']!='verify' or value['status']!='open' or value['shared_frame_id']!=workspace['shared_frame']['id']:
            raise ValueError('Use an open layout-check operation')
        observations={c:self.owned('observation',value['observations'].get(c),workspace_id) for c in value['camera_ids']}
        calibrations={c:self.profile(workspace,c,strict=True) for c in value['camera_ids']}
        if any(o['calibration_id']!=calibrations[c]['id'] for c,o in observations.items()):
            raise ValueError('A calibration changed during verification; check the layout again')
        report=record(workspace_id,round_id=round_id,shared_frame_id=workspace['shared_frame']['id'],
                      calibration_ids={c:p['id'] for c,p in calibrations.items()},
                      **compare_layout(observations,calibrations,workspace['shared_frame'],tolerance_m,angle_deg))
        with self.store.transaction() as tx:
            tx.put('layout_check',report)
            workspace=tx.get('workspace',workspace_id); workspace['last_check_id']=report['id']
            tx.put('workspace',workspace,replace=True)
        return report

    def anchor(self, workspace_id, capture_id, pixel, progress=None):
        workspace=self.workspace(workspace_id)
        capture=self.owned('capture',capture_id,workspace_id)
        profile=self.profile(workspace,capture['camera_id'],strict=True)
        if (capture.get('application_run_id')!=self.run_id
                or capture.get('robot_anchor_epoch')!=workspace.get('robot_anchor_epoch')):
            raise ValueError('Take a fresh reference capture for this visit and robot origin')
        if capture['calibration_id']!=profile['id']:
            raise ValueError('Camera calibration changed after the anchor capture')
        center=self.refine_click(workspace_id,capture_id,pixel)
        frame,frames=self.frames(capture)
        geometry=[assess(f,frames,QualityConfig())[1] for f in frames]
        points,sampling=sample_burst_centers(frames,geometry,[center])
        if progress: progress.check()
        value=record(workspace_id,capture_id=capture_id,calibration_id=profile['id'],
            shared_frame_id=workspace['shared_frame']['id'],rgb_pixel_xy=center,
            shared_point_m=transform(profile).apply(points)[0].tolist(),sampling=sampling,
            application_run_id=self.run_id,robot_anchor_epoch=workspace.get('robot_anchor_epoch'))
        return self.store.save('anchor',value)

    def register_robot(self, workspace_id, anchor_id, robot_xyz, units='m', axes_confirmed=False, tcp_confirmed=False):
        workspace=self.workspace(workspace_id)
        anchor=self.owned('anchor',anchor_id,workspace_id)
        if anchor['shared_frame_id']!=workspace['shared_frame']['id']:
            raise ValueError('Reference point belongs to an older shared frame')
        if anchor.get('application_run_id')!=self.run_id or anchor.get('robot_anchor_epoch')!=workspace.get('robot_anchor_epoch'):
            raise ValueError('Measure a fresh reference point after the robot or application restarts')
        if not axes_confirmed or not tcp_confirmed or not workspace['shared_frame']['axes_confirmed']:
            raise ValueError('Confirm matching axis directions and that robot TCP XYZ identifies the exact selected surface point')
        if units not in ('m','mm'):
            raise ValueError('Choose meters or millimeters for robot XYZ')
        robot=finite_vector(robot_xyz)/(1000 if units=='mm' else 1)
        reference=self.owned('capture',anchor['capture_id'],workspace_id)['camera_id']
        if workspace.get('robot_reference_camera_id') not in (None,reference):
            raise ValueError('Use the workspace robot reference camera')
        registration=record(workspace_id,reference_camera_id=reference,shared_frame_id=anchor['shared_frame_id'],robot_origin_id=identifier(),
            robot_frame='robot_base',anchor_id=anchor_id,shared_point_m=anchor['shared_point_m'],
            robot_point_m=robot.tolist(),translation_m=(robot-np.asarray(anchor['shared_point_m'])).tolist(),
            rotation=np.eye(3).tolist(),physical_accuracy_verified=False,synthetic=workspace['synthetic'])
        with self.store.transaction() as tx:
            tx.put('robot_registration',registration)
            workspace=tx.get('workspace',workspace_id)
            workspace.update(robot_registration_id=registration['id'],robot_confirmed_run_id=self.run_id,robot_reference_camera_id=reference)
            tx.put('workspace',workspace,replace=True)
        return registration

    def saved_robot_registration(self, workspace_id, registration_id):
        """An immutable historical fit for explicit offline inspection only."""
        registration=self.owned('robot_registration',registration_id,workspace_id)
        if registration.get('fit_artifact'):
            path=self.store.artifact(registration['fit_artifact'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=registration['fit_sha256']:
                raise ValueError('The saved robot-fit artifact changed')
        if registration.get('report') and not registration['report']['numerical_checks_passed']:
            raise ValueError('The saved robot fit has not passed numerical checks')
        if registration.get('calibration_id'):
            profile=self.owned('calibration',registration['calibration_id'],workspace_id)
            if (profile['shared_frame_id']!=registration['shared_frame_id']
                    or profile['pose_id']!=registration['reference_pose_id']):
                raise ValueError('The saved robot fit and camera snapshot disagree')
            self.calibration_file(profile)
        from .robot_coordinates import registration_transform
        registration_transform(registration)
        return registration

    def robot_registration(self, workspace, saved_only=False):
        if not workspace['robot_registration_id'] or (not saved_only and workspace['robot_confirmed_run_id']!=self.run_id):
            raise ValueError('Complete the ten-point Robot frame calibration for the current robot origin; resume only if the robot has not reset')
        registration=self.owned('robot_registration',workspace['robot_registration_id'],workspace['id'])
        if registration['shared_frame_id']!=workspace['shared_frame']['id']:
            raise ValueError('Robot registration belongs to another shared frame')
        if (registration.get('robot_anchor_epoch') is not None
                and registration['robot_anchor_epoch']!=workspace.get('robot_anchor_epoch')):
            raise ValueError('The robot origin changed; start a new robot calibration')
        reference=registration.get('reference_camera_id')
        if reference:
            profile=self.profile(workspace,reference,strict=True,saved_only=saved_only)
            if registration.get('reference_pose_id') and profile['pose_id']!=registration['reference_pose_id']:
                raise ValueError('The robot reference camera moved; recalibrate the robot frame')
            if registration.get('calibration_id') and profile['id']!=registration['calibration_id']:
                raise ValueError('The reference camera calibration changed; recalibrate the robot frame')
        return registration

    def robot_changed(self, workspace_id, unchanged=False):
        with self.store.transaction() as tx:
            workspace=tx.get('workspace',workspace_id)
            if unchanged and not workspace['robot_registration_id']:
                raise ValueError('No previous robot registration exists')
            if unchanged:
                self.robot_registration(dict(workspace,robot_confirmed_run_id=self.run_id))
            workspace['robot_confirmed_run_id']=self.run_id if unchanged else None
            if not unchanged: workspace['robot_anchor_epoch']=identifier()
            return tx.put('workspace',workspace,replace=True)

    def check_robot(self, workspace_id, anchor_id, robot_xyz, units='m'):
        workspace=self.workspace(workspace_id)
        registration=self.robot_registration(workspace)
        anchor=self.owned('anchor',anchor_id,workspace_id)
        if anchor['shared_frame_id']!=registration['shared_frame_id'] or units not in ('m','mm'):
            raise ValueError('Checkpoint must use the current shared frame and explicit units')
        if np.linalg.norm(np.asarray(anchor['shared_point_m'])-registration['shared_point_m'])<.005:
            raise ValueError('Choose a different physical point for an independent checkpoint')
        expected=finite_vector(robot_xyz)/(1000 if units=='mm' else 1)
        from .robot_coordinates import registration_transform
        error=registration_transform(registration).apply(anchor['shared_point_m'])-expected
        return self.store.save('robot_check',record(workspace_id,registration_id=registration['id'],anchor_id=anchor_id,
            error_m=error.tolist(),distance_m=float(np.linalg.norm(error)),passed=bool(np.linalg.norm(error)<.005),
            note='Independent checkpoint agreement only; no rotation or translation was refitted.'))

    def begin_scene(self, workspace_id, name, camera_ids, quality_profile='balanced', voxel_mm=3., strict=True):
        workspace=self.workspace(workspace_id)
        cameras=list(map(str,camera_ids))
        if not cameras or len(cameras)>4 or len(set(cameras))!=len(cameras):
            raise ValueError('Select one to four distinct cameras')
        if quality_profile not in ('balanced','conservative') or not np.isfinite(voxel_mm) or voxel_mm<=0:
            raise ValueError('Choose a filtering profile and positive voxel size')
        calibrations={c:self.profile(workspace,c,strict=strict)['id'] for c in cameras}
        value=record(workspace_id,name=str(name).strip()[:120] or 'Scene',camera_ids=cameras,captures={},
            calibrations=calibrations,status='collecting',shared_frame_id=workspace['shared_frame']['id'],
            quality_profile=quality_profile,voxel_mm=float(voxel_mm),strict=bool(strict),synthetic=workspace['synthetic'],
            application_run_id=self.run_id,raw_schema_version=1,scene_kind='raw')
        return self.store.save('scene',value)

    def finish_scene(self, workspace_id, scene_id, progress=None):
        progress=progress or Progress()
        scene=self.owned('scene',scene_id,workspace_id)
        if scene.get('raw_schema_version')==1 and scene['status']=='complete':
            from .raw_scene import digest
            if digest(self.store.artifact(scene['raw_manifest']))!=scene['raw_manifest_sha256']:
                raise ValueError('Raw source manifest changed')
            return scene
        workspace=self.workspace(workspace_id)
        if scene['shared_frame_id']!=workspace['shared_frame']['id']:
            raise ValueError('This scene belongs to an older shared frame')
        if set(scene['captures'])!=set(scene['camera_ids']):
            raise ValueError('Capture every selected camera before merging')
        if scene.get('raw_schema_version')==1:
            from .raw_scene import archive_scene
            return archive_scene(self,workspace_id,scene,progress)
        directory=self.store.directory(workspace_id,'scenes',scene_id)/identifier()
        directory.mkdir(parents=True)
        views=[]
        for camera_id in scene['camera_ids']:
            progress.check(); progress.log(f'Processing {workspace["cameras"][camera_id]["name"]}…')
            capture=self.owned('capture',scene['captures'][camera_id],workspace_id)
            profile=self.owned('calibration',scene['calibrations'][camera_id],workspace_id)
            if capture['calibration_id']!=profile['id'] or profile['shared_frame_id']!=scene['shared_frame_id']:
                raise ValueError('Scene captures do not share the saved calibration snapshot')
            output=directory/f'camera_{camera_id}'
            with redirect_stdout(io.StringIO()):
                cli.cloud(SimpleNamespace(frame=self.store.artifact(capture['frame']),out=output,
                    calibration=self.calibration_file(profile),mask=None,scene_id=scene_id,
                    diagnostic_calibration=not scene['strict'],edge_margin=None,temporal_mm=10,
                    quality_profile=scene['quality_profile']))
            views.append(dict(camera=workspace['cameras'][camera_id]['name'],camera_id=camera_id,
                frame=str(self.store.artifact(capture['frame'])),cloud=str(output/'cloud.npz'),
                calibration=str(self.store.artifact(profile['path'])),calibration_id=profile['id'],capture_id=capture['id']))
        final=Path(views[0]['cloud'])
        if len(views)>1:
            progress.check(); progress.log('Merging measured points in the shared frame…')
            with redirect_stdout(io.StringIO()):
                cli.merge(SimpleNamespace(clouds=[Path(v['cloud']) for v in views],out=directory/'merged',
                    alignment='none',diagnostic_alignment=not scene['strict'],voxel_mm=scene['voxel_mm'],min_views=1))
            final=directory/'merged/merged.npz'
        viewer=create_viewer(final,open_browser=False)
        manifest=dict(status='complete',scene_id=scene_id,shared_frame_id=scene['shared_frame_id'],
            final_cloud=str(final),views=views,synthetic=scene['synthetic'],physical_accuracy_verified=False)
        write_json(directory/'session.json',manifest)
        progress.check()
        with self.store.transaction() as tx:
            current=tx.get('scene',scene_id)
            if current['captures']!=scene['captures']:
                raise ValueError('Scene changed while processing; process its current captures again')
            current.update(status='complete',session=self.store.relative(directory/'session.json'),
                           cloud=self.store.relative(final),ply=self.store.relative(final.with_suffix('.ply')),
                           viewer=self.store.relative(viewer))
            return tx.put('scene',current,replace=True)

    def translate_cloud(self, source, destination, registration, inputs=None):
        with np.load(source,allow_pickle=False) as bundle:
            arrays={key:bundle[key].copy() for key in bundle.files}
        metadata=json.loads(str(arrays['metadata']))
        if metadata.get('frame_kind')!='shared' or metadata.get('shared_frame_id')!=registration['shared_frame_id']:
            raise ValueError('Robot export requires matching shared coordinates; already-translated clouds are refused')
        from .robot_coordinates import registration_transform, RobotCoordinateTransform
        from .shared_coordinates import shared_basis
        canonical=registration_transform(registration)
        mapping=RobotCoordinateTransform(canonical.R @ shared_basis(metadata.get('shared_frame_handedness','right')),
                                         canonical.t, canonical.scale)
        for key in ('points','color_pixel_xyz'):
            if key in arrays:
                arrays[key]=mapping.apply(arrays[key].astype(float)).astype(np.float32)
        if 'normals' in arrays:
            arrays['normals']=(arrays['normals'] @ mapping.R.T).astype(np.float32)
        metadata.update(frame=registration['robot_frame'],frame_kind='robot',robot_origin_id=registration['robot_origin_id'],
            robot_registration_id=registration['id'],robot_offset_m=registration['translation_m'],
            robot_transform=canonical.to_dict(),source_shared_cloud=str(source))
        if inputs is not None:
            metadata['inputs']=list(map(str,inputs))
        arrays['metadata']=json.dumps(metadata)
        destination.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(destination,**arrays)
        save_ply(destination.with_suffix('.ply'),arrays['points'],arrays['colors'])
        create_viewer(destination,open_browser=False)
        return destination

    def export_robot(self, workspace_id, scene_id, progress=None, saved_only=False, fit_id=None):
        progress=progress or Progress()
        workspace=self.workspace(workspace_id)
        if fit_id and not saved_only:
            raise ValueError('Historical robot fits are available only for saved-coordinate inspection')
        registration=(self.saved_robot_registration(workspace_id,fit_id) if fit_id
                      else self.robot_registration(workspace,saved_only=saved_only))
        scene=self.owned('scene',scene_id,workspace_id)
        if scene['status']!='complete' or scene['shared_frame_id']!=registration['shared_frame_id']:
            raise ValueError('Choose a completed scene in the current shared frame')
        from .object_cloud import read_session
        from .robot_coordinates import cloud_robot_transform, with_robot_transform, canonical_robot_transform
        _,_,_,base,_,_=read_session(self.store.artifact(scene['session']))
        mapping=cloud_robot_transform(registration,base['meta'])
        registration=with_robot_transform(registration,canonical_robot_transform(mapping,base['meta']))
        value=record(workspace_id,scene_id=scene_id,registration_id=registration['id'],synthetic=scene['synthetic'],
                     robot_transform=mapping.to_dict(),origin_scope='saved_calibration' if saved_only else 'current_robot')
        directory=self.store.directory(workspace_id,'robot_exports',value['id'])
        session=json.loads(self.store.artifact(scene['session']).read_text())
        views=[]
        for i,view in enumerate(session['views']):
            progress.check()
            cloud=self.translate_cloud(Path(view['cloud']),directory/f'camera_{i+1}'/'cloud.npz',registration)
            views.append(dict(view,cloud=str(cloud),cloud_sha256=hashlib.sha256(cloud.read_bytes()).hexdigest()))
        final=directory/'merged.npz'
        self.translate_cloud(self.store.artifact(scene['cloud']),final,registration,[Path(v['cloud']) for v in views] if len(views)>1 else None)
        write_json(directory/'session.json',dict(session,views=views,final_cloud=str(final),
            final_cloud_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
            robot_origin_id=registration['robot_origin_id'],robot_registration_id=registration['id']))
        value.update(cloud=self.store.relative(final),ply=self.store.relative(final.with_suffix('.ply')),
            viewer=self.store.relative(final.with_suffix('.viewer.html')),session=self.store.relative(directory/'session.json'))
        progress.check()
        return self.store.save('export',value)
