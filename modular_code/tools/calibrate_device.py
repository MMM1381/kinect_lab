"""Capture stationary single-grid poses for per-sensor Kinect v1 calibration."""

import argparse
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kinect_pipeline.acquisition import NativeAcquisition, Progress
from kinect_pipeline.storage import load_frame, write_json
from kinect_pipeline.sensor_calibration import (observe_capture, fit_rgb_intrinsics,
                                               fit_depth_geometry, validate_device_geometry,
                                               file_digest, add_square_corners)
from kinect_pipeline.lab_store import now


def capture_pose(dataset, label, pairs=12, camera_id=None, rgb_only=False):
    dataset = Path(dataset).resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", label):
        raise ValueError("Use a short pose label containing letters, digits, hyphens or underscores")
    if not 3 <= pairs <= 120:
        raise ValueError("Capture 3..120 frame pairs")
    device_file=dataset/'devices.json'
    sources = json.loads((device_file if device_file.exists() else dataset / "baseline_captures.json").read_text())
    if camera_id is not None:
        sources=[s for s in sources if s['camera_id']==str(camera_id)]
    if not sources or any((s.get('backend') if 'frame' not in s else load_frame(s["frame"]).metadata.get("backend"))
                          != "libfreenect" for s in sources):
        raise ValueError("This calibration capture tool requires real libfreenect Kinect v1 sources")
    outputs = [dataset / f"{label}_camera_{s['camera_id']}" for s in sources]
    if any(path.exists() for path in outputs):
        raise ValueError("This pose label already has capture data; use a new label")
    manifest = dataset / "calibration_captures.json"
    records = json.loads(manifest.read_text()) if manifest.exists() else []
    acquisition = NativeAcquisition(Path(__file__).resolve().parents[1] / "data/lab", "libfreenect")
    progress = Progress(log=lambda message: print(message[-400:], flush=True))
    for source, output in zip(sources, outputs):
        reference = load_frame(source["frame"]) if 'frame' in source else None
        sensor_id=reference.metadata['sensor_id'] if reference else source['sensor_id']
        pose_id=reference.metadata['pose_id'] if reference else source['pose_id']
        print(f"Capturing {label}, camera {source['camera_id']}…", flush=True)
        frame = acquisition.capture(output, pose_id, pairs, sensor_id, progress=progress)
        records.append(dict(source, label=label, frame=str(frame), purpose="sensor_intrinsics",rgb_only=bool(rgb_only)))
        write_json(manifest, records)
    print(f"Pose saved: {manifest}", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initialize=commands.add_parser('init',help='Create a dataset for the connected Kinect v1 sensors')
    initialize.add_argument('--dataset',type=Path,required=True)
    capture = commands.add_parser("capture", help="Capture one stationary board pose from every sensor")
    capture.add_argument("--dataset", type=Path, required=True)
    capture.add_argument("--label", required=True)
    capture.add_argument("--pairs", type=int, default=12)
    capture.add_argument('--camera',help='Capture one camera slot only')
    capture.add_argument('--rgb-only',action='store_true',help='Near RGB target; do not use its unavailable depth for fitting')
    collect = commands.add_parser("collect", help="Measure grid centers and native board samples")
    collect.add_argument("--dataset", type=Path, required=True)
    collect.add_argument("--label", help="Measure only one captured pose")
    collect.add_argument("--exclude", nargs=5, action="append", default=[],
                         metavar=("CAMERA", "X0", "Y0", "X1", "Y1"))
    collect.add_argument("--roi", nargs=6, action="append", default=[],
                         metavar=("LABEL", "CAMERA", "X0", "Y0", "X1", "Y1"))
    corners = commands.add_parser('corners', help='Measure all 36 black-square corners in accepted poses')
    corners.add_argument('--dataset', type=Path, required=True)
    corners.add_argument('--square-mm', type=float, required=True, help='Measured side of a black square')
    corners.add_argument('--label', help='Augment only one captured pose')
    fit = commands.add_parser("fit-rgb", help="Estimate and cross-validate RGB intrinsics")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--radial-terms", type=int, choices=(0, 1, 2), default=1)
    device=commands.add_parser('fit-device',help='Fit and cross-validate per-device depth geometry')
    device.add_argument('--dataset',type=Path,required=True)
    device.add_argument('--radial-terms',type=int,choices=(0,1,2),default=1)
    device.add_argument('--model',choices=('rigid','focal','metric'),default='focal')
    validation=commands.add_parser('validate',help='Validate independent observations and optionally publish profiles')
    validation.add_argument('--profiles',type=Path,required=True)
    validation.add_argument('--observations',type=Path,required=True)
    validation.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.command == 'init':
        if args.dataset.exists():
            raise ValueError('Use a new dataset directory')
        acquisition=NativeAcquisition(Path(__file__).resolve().parents[1]/'data/lab','libfreenect')
        devices=acquisition.devices()
        if not devices:
            raise ValueError('Connect at least one powered Kinect v1')
        args.dataset.mkdir(parents=True)
        write_json(args.dataset/'devices.json',[dict(d,camera_id=str(i+1),pose_id=uuid4().hex)
                                                for i,d in enumerate(devices)])
    elif args.command == "capture":
        capture_pose(args.dataset, args.label, args.pairs,args.camera,args.rgb_only)
    elif args.command == "collect":
        path = args.dataset / "calibration_observations.json"
        observations = json.loads(path.read_text()) if path.exists() else []
        observations = [o for o in observations if o.get("observation_method") == "subpixel_local_v1"]
        captured = json.loads((args.dataset / "calibration_captures.json").read_text())
        exclusions = {value[0]: list(map(int, value[1:])) for value in args.exclude}
        rois = {(value[0], value[1]): list(map(int, value[2:])) for value in args.roi}
        for capture in captured:
            if args.label and capture["label"] != args.label:
                continue
            if any(o["label"] == capture["label"] and o["camera_id"] == capture["camera_id"]
                   for o in observations):
                continue
            print(f"Measuring {capture['label']}, camera {capture['camera_id']}…", flush=True)
            try:
                observation = observe_capture(
                    capture, exclusions.get(capture["camera_id"]),
                    roi_rgb_box=rois.get((capture["label"], capture["camera_id"])),
                )
            except ValueError as error:
                print(f"Rejected: {error}", flush=True)
                continue
            observations.append(observation)
            write_json(path, observations)
            motion=observation['rgb_motion_max_px']
            motion_label=f'{motion:.3f} px' if motion is not None else 'single RGB exposure'
            print(f"Accepted: {len(observation['native_uvz_m'])} native samples; "
                  f"RGB motion {motion_label}", flush=True)
    elif args.command == 'corners':
        path = args.dataset / 'calibration_observations.json'
        observations = json.loads(path.read_text())
        for i, view in enumerate(observations):
            if args.label and view['label'] != args.label:
                continue
            print(f"Measuring corners: {view['label']}, camera {view['camera_id']}…", flush=True)
            try:
                observations[i] = add_square_corners(view, args.square_mm / 1000)
                if not observations[i]['rgb_corner_checks_passed']:
                    print('Kept centers: black-square boundaries disagree with the measured side', flush=True)
            except ValueError as error:
                observations[i] = dict(view, rgb_corner_checks_passed=False,
                                       rgb_corner_rejection=str(error))
                print(f'Kept center measurements: {error}', flush=True)
            write_json(path, observations)
    elif args.command in ("fit-rgb",'fit-device'):
        observations = json.loads((args.dataset / "calibration_observations.json").read_text())
        for source in {f['path']:f['sha256'] for o in observations for f in o['source_frames']}.items():
            if file_digest(source[0])!=source[1]:
                raise ValueError('A calibration source frame changed')
        reports = {}
        profiles={}
        for sensor_id in sorted({o["sensor_id"] for o in observations}):
            views = [o for o in observations if o["sensor_id"] == sensor_id]
            print(f"Fitting {sensor_id}: {len(views)} poses…", flush=True)
            reports[sensor_id] = fit_rgb_intrinsics(views, args.radial_terms)
            report = reports[sensor_id]
            print(f"RMS {report['rms_px']:.3f} px; warnings: {report['warnings']}", flush=True)
            if args.command=='fit-device' and report['numerical_checks_passed']:
                profile=fit_depth_geometry([v for v in views if v.get('native_uvz_m')],report,args.model)
                profile.update(id=uuid4().hex,created_at=now(),
                               name=f"Kinect v1 {sensor_id.split(':')[-1]} · {args.model}")
                profiles[sensor_id]=profile
                print(f"Depth plane RMS {profile['fit']['train_plane_rms_mm']:.3f} mm; "
                      f"warnings: {profile['fit']['warnings']}",flush=True)
        write_json(args.dataset / "rgb_intrinsics.json", reports)
        if args.command=='fit-device':
            write_json(args.dataset/f'candidate_profiles_{args.model}_r{args.radial_terms}.json',profiles)
    elif args.command=='validate':
        profiles=json.loads(args.profiles.read_text())
        observations=json.loads(args.observations.read_text())
        for source in {f['path']:f['sha256'] for o in observations for f in o['source_frames']}.items():
            if file_digest(source[0])!=source[1]:
                raise ValueError('A validation source frame changed')
        for sensor_id,profile in profiles.items():
            views=[o for o in observations if o['sensor_id']==sensor_id]
            result=validate_device_geometry(profile,views)
            profile['independent_validation']=result
            print(sensor_id,result,flush=True)
        if args.publish:
            if not profiles or any(not profile['independent_validation']['numerical_checks_passed']
                                   for profile in profiles.values()):
                raise ValueError('Sensor geometry failed independent validation; no profiles were published')
            root=Path(__file__).resolve().parents[1]/'data/lab/sensor_profiles'
            for profile in profiles.values():
                identity=profile.get('id','')
                if not re.fullmatch('[0-9a-f]{32}',identity):
                    raise ValueError('Invalid sensor profile identity; no profiles were published')
                if (root/f'{identity}.json').exists():
                    raise ValueError('A profile identity is already published; fit a new version')
            root.mkdir(parents=True,exist_ok=True)
            for profile in profiles.values():
                profile['validated_for_activation']=True
                path=root/f"{profile['id']}.json"
                write_json(path,profile)
                print('Published',path,flush=True)
        write_json(args.profiles.with_name(args.profiles.stem+'_validated.json'),profiles)


if __name__ == "__main__":
    main()
