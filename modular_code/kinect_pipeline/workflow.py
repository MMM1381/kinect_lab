"""Interactive Kinect v1 capture, calibration registry, and multi-view reconstruction."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from . import cli
from .calibration import diagnostics, sample_burst_centers, select_centers, target_points, grid_count
from .quality import QualityConfig, assess
from .capture_backend import BACKENDS, run_capture, selected_backend
from .storage import CAMERA_FRAMES, import_capture, load_frame, write_json
from .target_detection import detect_grids, infer_orientation
from .transforms import RigidTransform
from .viewer import create_viewer
from .placements import prompt_placement

ROOT = Path(__file__).resolve().parents[1]


class Console:
    def __init__(self, read=input, tell=print):
        self.read, self.tell = read, tell

    def ask(self, message, default=None):
        suffix = f' [{default}]' if default is not None else ''
        answer = self.read(message+suffix+': ').strip()
        if answer.lower() in ('q', 'quit'):
            raise KeyboardInterrupt
        return answer or (str(default) if default is not None else '')

    def yes(self, message, default=False):
        while True:
            value = self.ask(message+' (yes/no)', 'yes' if default else 'no').lower()
            if value in ('y', 'yes'): return True
            if value in ('n', 'no'): return False
            self.tell('Please enter yes or no; q exits safely.')

    def number(self, message, default=1, minimum=1):
        while True:
            try:
                value = int(self.ask(message, default))
                if minimum <= value <= 100: return value
            except ValueError:
                pass
            self.tell(f'Enter an integer from {minimum} to 100.')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_profile(profile, target=None, strict=False, robot_origin_id=None):
    path = Path(profile['calibration'])
    if digest(path) != profile['sha256']:
        raise ValueError('Saved calibration file has changed')
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or data.get('units') != 'meters' or data.get('source_frame') not in CAMERA_FRAMES:
        raise ValueError('Unsupported calibration convention')
    if target is not None and (data.get('target_configuration') != target or data.get('target_frame') != target['robot_frame']):
        raise ValueError('Target dimensions or robot frame differ from the saved calibration')
    if robot_origin_id is not None and (data.get('robot_origin_id') != robot_origin_id or profile.get('robot_origin_id') != robot_origin_id):
        raise ValueError('Calibration belongs to a different or untracked robot origin; recalibrate')
    target_points(data['target_configuration'])
    if data['report'].get('reflection_preferred'):
        raise ValueError('Calibration has an unresolved reflection')
    if data['report']['fit_rms_m'] > .015:
        raise ValueError('Calibration RMS exceeds 15 mm; verify geometry and square ordering')
    if strict and not data['report']['numerical_checks_passed']:
        raise ValueError('Saved calibration failed strict 5 mm checks')
    RigidTransform(data['R'], data['t'])
    if any(data[key] != profile[key] for key in ('sensor_id', 'pose_id')):
        raise ValueError('Profile sensor or mounting identity disagrees with its calibration')
    return data


class Registry:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'schema_version': 1, 'cameras': {}}
        if self.data.get('schema_version') != 1 or not isinstance(self.data.get('cameras'), dict):
            raise ValueError('Unsupported camera registry')

    def put(self, name, calibration):
        calibration = Path(calibration).resolve()
        data = json.loads(calibration.read_text(encoding='utf-8'))
        RigidTransform(data['R'], data['t'])
        if data['report'].get('reflection_preferred'):
            raise ValueError('Cannot save a reflected calibration')
        old = self.data['cameras'].get(name)
        profile = {'calibration': str(calibration), 'sha256': digest(calibration),
                   'sensor_id': data['sensor_id'], 'pose_id': data['pose_id'],
                   'robot_origin_id':data.get('robot_origin_id'),
                   'placement_id':data.get('target_configuration',{}).get('placement_id'),
                   'calibration_mode':data.get('target_configuration',{}).get('calibration_mode','two_sheets'),
                   'fit_rms_mm': data['report']['fit_rms_m']*1000}
        if old:
            self.data.setdefault('history', []).append({'name': name, **old})
        self.data['cameras'][name] = profile
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name+'.'+uuid4().hex+'.tmp')
        write_json(temporary, self.data)
        temporary.replace(self.path)

    def import_session(self, path, target=None):
        path = Path(path).resolve()
        session = json.loads(path.read_text(encoding='utf-8'))
        for view in session.get('calibrations') or session.get('views',[]):
            name = view.get('camera') or f"view_{view['view']}"
            if name in self.data['cameras']: continue
            calibration = (path.parent / view['calibration']).resolve()
            data = json.loads(calibration.read_text(encoding='utf-8'))
            candidate = {'calibration': str(calibration), 'sha256': digest(calibration),
                         'sensor_id': data['sensor_id'], 'pose_id': data['pose_id']}
            validate_profile(candidate, target)
            self.put(name, calibration)


def capture(directory, pose_id, sensor, pairs, backend='auto'):
    run_capture([directory, pairs, sensor], backend)
    paths = import_capture(directory, pose_id)
    if len(paths) != pairs: raise ValueError('Incomplete capture burst')
    return next(p for p in paths if p.parent.name == f'pair_{pairs//2}')


def calibrate_view(frame_path, target, directory, selection_mode, console):
    frame = load_frame(frame_path)
    sheet_count=grid_count(target);total=9*sheet_count
    automatic = selection_mode == 'auto'
    if sheet_count==1 and automatic:
        console.tell('Single-grid physical X/Y orientation is ambiguous from a symmetric image; using manual selection.')
        automatic=False
    selection_path = directory/'selection.json'
    if automatic:
        try:
            pixels = detect_grids(frame)
            indices = np.arange(18)
            reasons = {}
        except ValueError as error:
            console.tell(f'Automatic detection: {error}')
            if not console.yes('Open manual square selection instead?', True): raise
            automatic = False
    if not automatic:
        console.tell('Select the SINGLE grid.' if sheet_count==1 else 'Select LOWER sheet first, then ELEVATED sheet. Physical grid order on each:')
        console.tell('0=min X/min Y, 1=middle X/min Y, 2=max X/min Y; then the middle-Y row 3,4,5; then max-Y row 6,7,8.')
        console.tell('Image left/right is irrelevant. Follow robot +X across each row, then robot +Y to the next row.')
        console.tell('Click inside each black square. U undoes; S skips one uncertain center per sheet; Enter saves.')
        select_centers(frame, selection_path,sheet_count=sheet_count)
        selection = json.loads(selection_path.read_text())
        if selection['sensor_id']!=frame.metadata['sensor_id'] or selection['array_sha256']!=frame.metadata['array_sha256']:
            raise ValueError('Manual selection does not belong to this exact capture')
        pixels = selection['rgb_pixels_xy']
        indices = np.array(selection.get('point_indices', list(range(total))))
        reasons = selection.get('exclusion_reasons', {})
    frames = cli.burst(frame_path)
    geometries = [assess(f, frames, QualityConfig())[1] for f in frames]
    measured, sampling, valid, kept_pixels = [], [], [], []
    # Exclusions are based ONLY on image/depth quality before any robot fit.
    for index, pixel in zip(indices, pixels):
        try:
            points, detail = sample_burst_centers(frames, geometries, [pixel])
            measured.append(points[0]); sampling.append(detail[0]); valid.append(int(index)); kept_pixels.append(pixel)
        except ValueError as error:
            reasons[str(index)] = str(error)
            console.tell(f'Excluded center {index}: {error}')
    indices = np.asarray(valid, int)
    if any(np.sum(indices//9 == sheet) < 8 for sheet in range(sheet_count)):
        write_json(directory/'sampling_failure.json', {'exclusion_reasons': reasons})
        raise ValueError('Fewer than eight reliable centers on a sheet. Stabilize/change the camera view and retry.')
    measured = np.asarray(measured)
    audit = None
    if automatic:
        mapped, audit = infer_orientation(measured, indices, target)
        # Re-index exclusions and observations into the physical target grid.
        # Infer all missing indices using a second complete permutation match.
        grid = np.arange(9).reshape(3,3)
        variants = [np.rot90(np.fliplr(grid) if flip else grid,k).ravel() for flip in (False,True) for k in range(4)]
        permutation = next(np.r_[a,b+9] for a in variants for b in variants
                           if np.array_equal(np.r_[a,b+9][indices], mapped))
        reasons = {str(int(permutation[int(k)])): v for k,v in reasons.items()}
        indices = mapped
    order = np.argsort(indices); indices = indices[order]; measured = measured[order]
    sampling = [sampling[i] for i in order]; kept_pixels = [np.asarray(kept_pixels[i]).tolist() for i in order]
    selection = {'rgb_pixels_xy': kept_pixels, 'point_indices': indices.tolist(), 'exclusion_reasons': reasons,
                 'sensor_id': frame.metadata['sensor_id'], 'array_sha256': frame.metadata['array_sha256'],
                 'orientation_audit': audit, 'method': 'automatic discrete grid inference' if automatic else 'operator physical numbering'}
    write_json(directory/'selection_used.json', selection)
    transform, report = diagnostics(measured, target_points(target)[indices], target['spacing_m'], point_indices=indices,sheet_count=sheet_count)
    report.update(exclusion_reasons=reasons, target_measurements_verified=bool(target.get('measurements_verified', False)), plane_mode='local')
    result = {**transform.to_dict(), 'schema_version': 1, 'source_frame': frame.metadata['camera_frame'],
              'robot_origin_id':target.get('robot_origin_id'),
              'target_frame': target['robot_frame'], 'sensor_id': frame.metadata['sensor_id'],
              'pose_id': frame.metadata['pose_id'], 'source_hashes': frame.metadata['array_sha256'],
              'target_configuration': target, 'camera_points_m': measured.tolist(),
              'robot_points_m': target_points(target)[indices].tolist(), 'sampling': sampling, 'report': report}
    output = directory/'calibration.json'; write_json(output, result)
    image = frame.rgb[...,::-1].copy()
    for index,pixel in zip(indices,kept_pixels):
        xy = tuple(np.rint(pixel).astype(int)); cv2.circle(image, xy, 3, (0,255,255), -1)
        cv2.putText(image, f'{index//9+1}:{index%9}', xy, cv2.FONT_HERSHEY_SIMPLEX, .4, (0,0,255), 1)
    cv2.imwrite(str(directory/'calibration_labels.png'), image)
    console.tell(f"Calibration: {len(indices)} centers; RMS {report['fit_rms_m']*1000:.2f} mm; max {report['fit_max_m']*1000:.2f} mm; leave-one-out max {report['leave_one_out_max_m']*1000:.2f} mm.")
    if sheet_count==1:
        console.tell('Planar calibration: normal sign follows physical X/Y order and the configured left-handed convention. Check points away from this plane to verify Z accuracy.')
    for warning in report.get('geometry_warnings',[]):console.tell('Calibration warning: '+warning)
    if report['reflection_preferred']: raise ValueError('Unresolved reflection: verify physical square order and target dimensions')
    if report['fit_rms_m'] > .015: raise ValueError('Calibration RMS exceeds 15 mm; verify square order and target geometry')
    return output, result


def finish_session(session, manifest, args, console):
    views = manifest['views']
    clouds = [Path(v['cloud']) for v in views]
    if len(clouds) > 1:
        if getattr(args,'alignment','none')=='guarded':
            console.tell('Experimental foreground ICP: complementary faces can collapse. Inspect object dimensions; a lower nearest-neighbor score is insufficient.')
        with redirect_stdout(io.StringIO()):
            cli.merge(SimpleNamespace(clouds=clouds, out=session/'merged', voxel_mm=args.voxel_mm,
                                      min_views=1, diagnostic_alignment=not args.strict,
                                      alignment=getattr(args,'alignment','none'),
                                      alignment_center=np.mean(json.loads(Path(views[0]['calibration']).read_text())['robot_points_m'],axis=0)))
        final = session/'merged/merged.npz'
        merge_report = json.loads((session/'merged/report.json').read_text())
        for view,path in zip(views,merge_report['inputs']):
            if str(Path(view['cloud']).resolve())!=path:
                view['original_cloud']=view['cloud'];view['cloud']=path
        for correction in merge_report.get('scene_alignments',[]):
            state='applied' if correction['applied'] else 'kept original pose'
            console.tell(f'View {correction["view"]+1} refinement: {state}; {correction["reason"]}.')
            if correction['applied']:
                console.tell(f'  Correction: {correction["center_shift_m"]*1000:.1f} mm, {correction["rotation_deg"]:.2f} degrees; object-patch error {correction["feature_validation_before_m"]*1000:.1f} -> {correction["feature_validation_after_m"]*1000:.1f} mm.')
        console.tell(f'Merged {merge_report["points"]:,} points from {len(clouds)} views.')
        for check in merge_report['overlap_checks']:
            forward, reverse = check['forward'], check['reverse']
            total = forward['overlap_samples']+reverse['overlap_samples']
            if total:
                rms = np.sqrt(sum((r['rms_distance_m'] or 0)**2*r['overlap_samples'] for r in (forward,reverse))/total)*1000
                console.tell(f'View {check["view"]+1} vs earlier views: overlap RMS {rms:.2f} mm (nearest neighbors within 30 mm).')
        if not merge_report['overlap_checks_passed']:
            console.tell('Preliminary merge: surface overlap failed strict 5 mm checks. See merged/report.json.')
    else:
        final = clouds[0]
    reports = [json.loads(Path(v['calibration']).read_text())['report'] for v in views]
    # Weight by actual center counts, including incomplete grids.
    errors = np.concatenate([np.asarray(r['point_errors_m']) for r in reports])
    manifest.update(status='complete', final_cloud=str(final.resolve()),
                    pooled_calibration_rms_mm=float(np.sqrt(np.mean(errors**2))*1000),
                    physical_accuracy_verified=False)
    write_json(session/'session.json', manifest)
    viewer = create_viewer(final, open_browser=not args.no_open)
    manifest['viewer'] = str(viewer); write_json(session/'session.json', manifest)
    console.tell('\nComplete. Final files:')
    console.tell(f'  Cloud: {final.resolve()}')
    console.tell(f'  PLY:   {final.with_suffix(".ply").resolve()}')
    console.tell(f'  Viewer: {viewer}')
    console.tell(f'  Session report: {(session/"session.json").resolve()}')
    console.tell(f'  Pooled calibration RMS: {manifest["pooled_calibration_rms_mm"]:.2f} mm')
    console.tell('Viewer: left-drag rotates; right-drag pans; wheel zooms; F fits.')
    console.tell('PLY is usable in Open3D/CloudCompare/MeshLab. NPZ retains colors and provenance.')
    console.tell('RMS is a fit diagnostic; physical robot accuracy and complete surface coverage are not verified.')


def choose_robot_origin(registry, console):
    previous = registry.data.get('robot_origin_id')
    if previous and not console.yes('Has the robot restarted, re-homed, or changed origin since the last setup?', True):
        console.tell('Keeping the previously measured robot-origin session.')
        return previous
    origin = uuid4().hex
    console.tell('New robot-origin session. Previous calibrations cannot be reused in this frame.')
    registry.data['robot_origin_id'] = origin
    registry.save()
    return origin


def add_placement(session, manifest, template, name, console):
    while True:
        try:
            placement = prompt_placement(console,name,template,manifest['robot_origin_id'])
            break
        except ValueError as error:
            console.tell(str(error))
    manifest['sheet_placements'].append(placement)
    directory = session/'placements'/placement['placement_id']; directory.mkdir(parents=True)
    write_json(directory/'target.json',placement)
    write_json(session/'session.json',manifest)
    return placement


def capture_camera(args, session, manifest, registry, console, name, placement=None, cloud=False):
    origin = manifest['robot_origin_id']
    saved = None; profile = registry.data['cameras'].get(name)
    if placement is None:
        try:
            if profile is None:raise ValueError('No saved calibration for this camera')
            saved = validate_profile(profile,strict=args.strict,robot_origin_id=origin)
            if saved['target_frame']!=manifest['robot_frame']:
                raise ValueError('Saved calibration uses a different robot frame name')
            if any(v['pose_id']==saved['pose_id'] for v in manifest['views']):
                raise ValueError('This mounting was already captured in this scene')
        except (ValueError,KeyError,OSError) as error:
            console.tell(f'Cannot reuse {name}: {error}')
        if saved is not None:
            console.tell(f'Saved {name}: RMS {profile["fit_rms_mm"]:.2f} mm; placement {saved["target_configuration"].get("placement_name","legacy")}')
            if not console.yes('Same physical camera and EXACT mounting/pose as its calibration?',False):
                saved = None
        if saved is None:
            if not console.yes('Calibrate this camera now?',True):return False
            placement = select_placement_for_capture(args,session,manifest,console)
    sensor = console.number('Active Kinect sensor index (0 for one connected Kinect)',0,0)
    selection_mode = args.selection
    while True:
        if placement is not None:
            console.tell(f'Calibration uses placement {placement["placement_name"]}; restore its {grid_count(placement)} grid(s) to the measured position.')
        console.ask(f'Activate {name}, keep the robot origin and scene fixed, support the camera, then press Enter')
        number = len(manifest['attempts'])+1
        attempt = session/f'attempt_{number:03d}';attempt.mkdir()
        record = {'camera':name,'directory':str(attempt),'status':'running','purpose':'scene' if cloud else 'calibration'}
        manifest['attempts'].append(record);write_json(session/'session.json',manifest)
        try:
            pose = saved['pose_id'] if saved is not None else uuid4().hex
            frame_path = capture(attempt/'capture',pose,sensor,args.pairs,backend=getattr(args,'backend','auto'))
            frame = load_frame(frame_path)
            if saved is not None and frame.metadata['sensor_id']!=saved['sensor_id']:
                console.tell('Sensor identity differs: recalibration is required.')
                saved = None
                placement = select_placement_for_capture(args,session,manifest,console)
                import_capture(attempt/'capture',uuid4().hex)
                frame = load_frame(frame_path)
            if saved is None:
                calibration,data = calibrate_view(frame_path,placement,attempt,selection_mode,console)
                if not data['report']['numerical_checks_passed']:
                    console.tell('Strict 5 mm calibration checks failed; the proper fitted pose and report are saved.')
                    if args.strict:raise ValueError('Strict mode requires passing calibration checks')
                # Calibration metadata must identify the origin even for external
                # calibration implementations; this is not a geometric rebase.
                if data.get('robot_origin_id')!=origin:raise ValueError('Calibration lacks the current robot-origin identity')
                registry.put(name,calibration)
                manifest['calibrations'].append({'camera':name,'calibration':str(calibration.resolve()),
                    'placement_id':placement['placement_id'],'robot_origin_id':origin})
            else:
                calibration = Path(profile['calibration']);data = saved
            if cloud:
                with redirect_stdout(io.StringIO()):
                    cli.cloud(SimpleNamespace(frame=frame_path,out=attempt/'cloud',calibration=calibration,
                        mask=None,scene_id=manifest['scene_id'],diagnostic_calibration=not args.strict,
                        edge_margin=None,temporal_mm=10,quality_profile=getattr(args,'quality_profile','balanced')))
                report = json.loads((attempt/'cloud/report.json').read_text())
                console.tell(f'{report["accepted_colored_points"]:,} points passed {report["thresholds"]["profile"]} checks.')
                manifest['views'].append({'camera':name,'frame':str(frame_path.resolve()),
                    'cloud':str((attempt/'cloud/cloud.npz').resolve()),'calibration':str(calibration.resolve()),
                    'calibration_reused':saved is not None,'mounting_confirmed_by_operator':saved is not None,
                    'pose_id':data['pose_id'],'robot_origin_id':origin,
                    'placement_id':data['target_configuration'].get('placement_id'),
                    'fit_rms_mm':data['report']['fit_rms_m']*1000})
            record['status']='complete';write_json(session/'session.json',manifest)
            console.tell(f'{name} saved.');return True
        except (ValueError,OSError,KeyError,subprocess.CalledProcessError,cv2.error) as error:
            record.update(status='failed',error=str(error));write_json(session/'session.json',manifest)
            console.tell(f'Attempt failed: {error}')
            if not console.yes('Retry this camera with a fresh capture?',True):return False
            if saved is not None and console.yes('Did the camera move while fixing the problem?',False):
                saved=None;placement=select_placement_for_capture(args,session,manifest,console)
            if saved is None and selection_mode=='auto' and console.yes('Use manual physical selection for the retry?',True):
                selection_mode='manual'


def select_placement_for_capture(args,session,manifest,console):
    placements=manifest['sheet_placements']
    if placements:
        for i,p in enumerate(placements,1):
            origin=p['board_origin_robot_m'] if grid_count(p)==1 else p['sheet2_origin_robot_m']
            console.tell(f'{i}: {p["placement_name"]}, {grid_count(p)} grid(s), anchor {origin}')
        value=console.ask('Select placement number, or new for different sheet coordinates','1')
        if value.isdigit() and 1<=int(value)<=len(placements):
            placement=placements[int(value)-1]
            if console.yes('The grid(s) are still at these measured coordinates and aligned with robot X/Y?',False):
                return placement
    name=console.ask('New sheet placement name',f'placement_{len(placements)+1}')
    return add_placement(session,manifest,json.loads(args.target.read_text()),name,console)


def run(args, console=None):
    console=console or Console()
    console.tell('Capture backend: '+selected_backend(getattr(args,'backend','auto')))
    template=json.loads(args.target.read_text(encoding='utf-8'))
    # Only grid spacing and robot frame name are defaults. Old anchor coordinates
    # and offsets in a static target/input.txt never determine new placements.
    registry=Registry(args.calibrations)
    console.tell('Kinect sheet-placement workflow. Enter accepts defaults; q/Ctrl+C stops safely.')
    recalibrate=console.yes('Recalibrate cameras for this run?',True)
    if args.import_session:registry.import_session(args.import_session,None)
    origin=choose_robot_origin(registry,console)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6]
    session=args.output_root.resolve()/stamp;session.mkdir(parents=True,exist_ok=False)
    manifest={'schema_version':2,'status':'running','scene_id':stamp,'robot_origin_id':origin,'robot_frame':template['robot_frame'],
        'sheet_placements':[],'calibrations':[],'views':[],'attempts':[],
        'strict':args.strict,'registry':str(registry.path)}
    write_json(session/'session.json',manifest)
    try:
        if recalibrate:
            console.tell('SETUP: placement measurements are entered once, then shared by its cameras.')
            console.tell('Setup images calibrate cameras only; final scene clouds are captured AFTER setup.')
            while True:
                name=console.ask('Sheet placement name, or done to finish setup',f'placement_{len(manifest["sheet_placements"])+1}')
                if name.lower()=='done':break
                placement=add_placement(session,manifest,template,name,console)
                while True:
                    default=f'camera_{len(manifest["calibrations"])+1}'
                    camera=console.ask(f'Camera for {name}, or done/next for another placement',default)
                    if camera.lower() in ('done','next'):break
                    if camera in ('q','quit'):raise KeyboardInterrupt
                    capture_camera(args,session,manifest,registry,console,camera,placement,cloud=False)
            if not console.yes('Setup finished. Generate final scene point clouds now?',True):
                manifest['status']='setup_complete';write_json(session/'session.json',manifest)
                console.tell(f'Calibrations saved: {registry.path}')
                console.tell(f'Placement targets and reports: {session}')
                console.tell('Run the same command and select no recalibration to capture an unchanged mounting/origin.')
                return 0
        console.tell('SCENE CAPTURE: finalize the scene and keep all objects fixed between cameras.')
        console.tell('Remove sheets only when reusing unchanged cameras. If moving the Kinect, keep its measured sheets fixed for recalibration.')
        count=console.number('Number of cameras/views to capture',max(1,len({r['camera'] for r in manifest['calibrations']}) or 3))
        usable=[]
        for name,profile in registry.data['cameras'].items():
            try:
                data=validate_profile(profile,strict=args.strict,robot_origin_id=origin)
                if data['target_frame']!=template['robot_frame']:raise ValueError('Robot frame name differs')
                usable.append(name)
                placement=data['target_configuration']
                if placement.get('placement_id') and all(p['placement_id']!=placement['placement_id'] for p in manifest['sheet_placements']):
                    manifest['sheet_placements'].append(placement)
            except (ValueError,KeyError,OSError) as error:console.tell(f'{name} requires recalibration: {error}')
        console.tell(f'{len(usable)} reusable profiles in the current robot origin: '+', '.join(usable))
        if len(usable)<count:console.tell('Missing or stale cameras will prompt for calibration and sheet placement.')
        while len(manifest['views'])<count:
            n=len(manifest['views']);default=usable[n] if n<len(usable) else f'camera_{n+1}'
            name=console.ask(f'Scene camera {n+1}/{count}',default)
            if not name or any(v['camera']==name for v in manifest['views']):
                console.tell('Use a distinct nonempty camera name.');continue
            capture_camera(args,session,manifest,registry,console,name,cloud=True)
        finish_session(session,manifest,args,console)
    except (KeyboardInterrupt,EOFError):
        manifest['status']='stopped';write_json(session/'session.json',manifest)
        console.tell(f'Stopped. Captures and completed calibration profiles remain in {session}');return 130
    except Exception as error:
        manifest.update(status='failed',error=str(error));write_json(session/'session.json',manifest)
        console.tell(f'Run failed; diagnostics remain in {session}');raise
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=BACKENDS, default='auto', help='Automatically choose Linux libfreenect or Windows SDK')
    parser.add_argument('--target', type=Path, default=ROOT/'config/target.json', help='Defaults for spacing and robot frame name only; placement coordinates are prompted')
    parser.add_argument('--calibrations', type=Path, default=ROOT/'config/camera_profiles.json')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/sessions')
    parser.add_argument('--import-session', type=Path, help='Import existing per-view calibration paths without overwriting profile names')
    parser.add_argument('--selection', choices=('auto', 'manual'), default='manual', help='Manual physical numbering by default; automatic orientation is opt-in')
    parser.add_argument('--pairs', type=int, default=12)
    parser.add_argument('--voxel-mm', type=float, default=3)
    parser.add_argument('--alignment',choices=('guarded','none'),default='none',help='Default none; guarded is experimental foreground ICP and may collapse complementary faces')
    parser.add_argument('--quality-profile', choices=('balanced','conservative'), default='balanced', help='Cloud filtering; calibration retains conservative checks')
    parser.add_argument('--strict', action='store_true', help='Require passing calibration and overlap 5 mm checks')
    parser.add_argument('--no-open', action='store_true', help='Save viewer without opening a browser')
    args = parser.parse_args(argv)
    if args.pairs < 3 or not np.isfinite(args.voxel_mm) or args.voxel_mm <= 0:
        parser.error('Use at least 3 pairs and a positive finite voxel size')
    try:
        return run(args)
    except (KeyboardInterrupt, EOFError):
        print('\nStopped before capture.'); return 130
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'ERROR: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
