"""Cross-platform Kinect command line. Run with python -m kinect_pipeline."""
import tempfile
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from .storage import load_frame, import_capture, write_json, save_ply, CAMERA_FRAMES
from .quality import QualityConfig, assess, color_pixel_map, quality_profile
from .calibration import target_points, sample_centers, sample_burst_centers, diagnostics, select_centers, grid_count
from .transforms import RigidTransform

from .capture_backend import BACKENDS, run_capture
from .sensor_geometry import calibrate_frame, geometry_digest


def burst(frame_path, sensor_geometry=None):
    paths=sorted(Path(frame_path).parent.parent.glob('pair_*/frame.npz'))
    return [calibrate_frame(load_frame(p),sensor_geometry) for p in paths]

def new_directory(path):
    path=Path(path);path.mkdir(parents=True,exist_ok=False);return path

def read_calibration(path, frame, diagnostic=False):
    c=json.loads(Path(path).read_text())
    model=c.get('sensor_geometry')
    expected=c.get('sensor_geometry_sha256')
    if bool(model)!=bool(expected) or (model and geometry_digest(model)!=expected):
        raise ValueError('Calibration sensor geometry snapshot changed')
    if c.get('schema_version') not in (1,2) or c['source_frame']!=frame.metadata['camera_frame'] or c['units']!='meters':
        raise ValueError('Unsupported calibration format')
    if c.get('schema_version')==2 and (c.get('frame_kind')!='shared' or not c.get('shared_frame_id') or c.get('target_frame')!='shared:'+c['shared_frame_id']):
        raise ValueError('Malformed shared-frame calibration')
    for key in ('sensor_id','pose_id'):
        if c[key]!=frame.metadata[key]:
            raise ValueError(f'Calibration {key} differs: moving the Kinect requires a new pose/calibration')
    if not c['report']['numerical_checks_passed'] and not diagnostic:
        raise ValueError('Calibration failed its numerical checks; do not apply it')
    if 'R' not in c or 't' not in c:
        raise ValueError('Calibration has no pose estimate: correspondence sampling failed')
    if c['report'].get('reflection_preferred',False):
        raise ValueError('Calibration has an unresolved reflection; diagnostic mode cannot apply it')
    return c,RigidTransform(c['R'],c['t'])

def quality_config(args):
    return quality_profile(getattr(args,'quality_profile','conservative'),args.edge_margin,args.temporal_mm)

def cloud(args):
    frame=load_frame(args.frame);config=quality_config(args)
    calibration=transform=None
    if args.calibration:
        calibration,transform=read_calibration(args.calibration,frame,args.diagnostic_calibration)
        frame=calibrate_frame(frame,calibration.get('sensor_geometry'))
    mask=cv2.imread(str(args.mask),cv2.IMREAD_GRAYSCALE) if args.mask else None
    if args.mask and mask is None:raise ValueError('Cannot read foreground mask')
    accepted,geometry,report=assess(frame,burst(args.frame,calibration.get('sensor_geometry') if calibration else None),config,mask)
    yy,xx=np.nonzero(accepted);uv=frame.color_uv[yy,xx]
    points=frame.xyz_m[yy,xx];colors=frame.rgb[uv[:,1],uv[:,0]]
    if not len(points):raise ValueError('No points pass quality checks')
    frame_name=frame.metadata['camera_frame'];calibration_id=None
    if args.calibration:
        points=transform.apply(points).astype(np.float32)
        frame_name=calibration['target_frame']
        calibration_id=hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest()
    output=new_directory(args.out)
    pixel_xyz=color_pixel_map(frame,accepted,points)
    report.update({'frame':frame_name,'units':'meters','sensor_id':frame.metadata['sensor_id'],
                   'pose_id':frame.metadata['pose_id'],'capture_id':frame.metadata['capture_id'],
                   'scene_id':args.scene_id,'source_frame_hashes':frame.metadata['array_sha256'],
                   'calibration_sha256':calibration_id,
                   'sensor_geometry_sha256':calibration.get('sensor_geometry_sha256') if calibration else None,
                   'frame_kind':calibration.get('frame_kind','robot') if calibration else 'camera',
                   'shared_frame_id':calibration.get('shared_frame_id') if calibration else None,
                   'calibration_id':calibration.get('id') if calibration else None,
                   'synthetic':bool(frame.metadata.get('synthetic',False)),
                   'physical_accuracy_verified':False})
    if calibration:
        report['robot_origin_id']=calibration.get('robot_origin_id')
        report['sheet_placement_id']=calibration.get('target_configuration',{}).get('placement_id')
        report['calibration_report']=calibration['report']
        report['calibration_workspace_center_m']=np.mean(calibration.get('shared_points_m',calibration.get('robot_points_m')),axis=0).tolist()
        report['calibration_numerical_checks_passed']=calibration['report']['numerical_checks_passed']
        report['diagnostic_calibration_applied']=not calibration['report']['numerical_checks_passed']
    np.savez_compressed(output/'cloud.npz',points=points,colors=colors,
                        depth_pixels_xy=np.column_stack((xx,yy)),color_pixels_xy=uv,
                        color_pixel_xyz=pixel_xyz,accepted_depth_mask=accepted,
                        geometry_mask=geometry,metadata=json.dumps(report))
    save_ply(output/'cloud.ply',points,colors)
    cv2.imwrite(str(output/'accepted_depth_mask.png'),accepted.astype(np.uint8)*255)
    color_mask=np.isfinite(pixel_xyz).all(axis=2)
    cv2.imwrite(str(output/'mapped_color_mask.png'),color_mask.astype(np.uint8)*255)
    preview=frame.rgb[...,::-1].copy();preview[~color_mask]=(preview[~color_mask]*.2).astype(np.uint8)
    cv2.imwrite(str(output/'accepted_rgb.png'),preview)
    edges=np.zeros(frame.depth_mm.shape,np.uint8)
    d=frame.depth_mm.astype(float)
    for axis in (0,1):
        hit=np.abs(np.diff(d,axis=axis))>config.jump_mm
        sl=[slice(None)]*2;sl[axis]=slice(None,-1);edges[tuple(sl)]|=hit.astype(np.uint8)
    ey,ex=np.nonzero(edges);eu=frame.color_uv[ey,ex]
    ok=np.all((eu>=0)&(eu<[frame.rgb.shape[1],frame.rgb.shape[0]]),axis=1)
    overlay=frame.rgb[...,::-1].copy();overlay[eu[ok,1],eu[ok,0]]=(255,0,255)
    cv2.imwrite(str(output/'registered_depth_edges.png'),overlay)
    write_json(output/'report.json',report)
    print(json.dumps({k:report[k] for k in ('frame','valid_depth','geometry_safe','accepted_colored_points','physical_accuracy_verified')},indent=2))

def calibrate(args):
    frame=load_frame(args.frame);target=json.loads(args.target.read_text())
    model=None
    if getattr(args,'sensor_geometry',None):
        model=json.loads(args.sensor_geometry.read_text())
        if not model.get('validated_for_activation'):
            raise ValueError('Validate the sensor geometry before routine camera calibration')
        frame=calibrate_frame(frame,model)
    expected=target_points(target)
    sheets=grid_count(target);total=9*sheets
    selection=json.loads(args.selection.read_text())
    if selection['sensor_id']!=frame.metadata['sensor_id'] or selection['array_sha256']!=frame.metadata['array_sha256']:
        raise ValueError('Selection does not belong to this exact RGB/depth frame')
    pixels=selection['rgb_pixels_xy']
    indices=np.asarray(selection.get('point_indices',list(range(total))))
    if (np.asarray(pixels).shape!=(len(indices),2) or indices.dtype.kind not in 'iu'
        or len(set(indices.tolist()))!=len(indices) or np.any((indices<0)|(indices>=total))
        or any(np.sum(indices//9==sheet)<8 for sheet in range(sheets))):
        raise ValueError('Need at least eight ordered measured centers per sheet with original point indices')
    if len(indices)!=total and args.plane_mode!='local':
        raise ValueError('Incomplete grids require local measured planes')
    expected=expected[indices]
    frames=burst(args.frame,model)
    geometries=[assess(f,frames,quality_config(args))[1] for f in frames]
    try:
        measured,sampling=sample_burst_centers(frames,geometries,pixels,args.plane_mode)
    except ValueError as e:
        if args.out.exists():raise ValueError('Use a new calibration output filename') from e
        args.out.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.out,{'schema_version':1,'source_frame':frame.metadata['camera_frame'],'target_frame':target['robot_frame'],
                            'units':'meters','sensor_id':frame.metadata['sensor_id'],'pose_id':frame.metadata['pose_id'],
                            'target_configuration':target,'report':{'numerical_checks_passed':False,
                            'physical_accuracy_verified':False,'failure_stage':'correspondence_sampling','error':str(e)}})
        raise
    transform,report=diagnostics(measured,expected,target['spacing_m'],point_indices=indices,sheet_count=sheets)
    report['exclusion_reasons']=selection.get('exclusion_reasons',{})
    report['target_measurements_verified']=bool(target.get('measurements_verified',False))
    report['plane_mode']=args.plane_mode
    result={**transform.to_dict(),'schema_version':1,'source_frame':frame.metadata['camera_frame'],
            'robot_origin_id':target.get('robot_origin_id'),
            'target_frame':target['robot_frame'],'sensor_id':frame.metadata['sensor_id'],
            'pose_id':frame.metadata['pose_id'],'source_hashes':frame.metadata['array_sha256'],
            'target_configuration':target,'camera_points_m':measured.tolist(),
            'robot_points_m':expected.tolist(),'sampling':sampling,'report':report}
    result.update(sensor_geometry=model,sensor_geometry_sha256=geometry_digest(model) if model else None)
    if args.out.exists():raise ValueError('Use a new calibration output filename')
    args.out.parent.mkdir(parents=True,exist_ok=True);write_json(args.out,result)
    print(json.dumps(report,indent=2))
    if not report['numerical_checks_passed']:
        raise ValueError('Calibration saved for diagnosis but rejected: 5 mm checks failed')

def merge(args):
    from .fusion import overlap_report,voxel_merge
    sets=[];colors=[];metadata=[]
    for path in args.clouds:
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['metadata']));p=f['points'].copy();c=f['colors'].copy()
        if m['frame'] in CAMERA_FRAMES or not m.get('calibration_sha256'):
            raise ValueError('Fusion requires each view positioned in a common robot frame')
        if not m.get('calibration_report',{}).get('numerical_checks_passed',False) and not args.diagnostic_alignment:
            raise ValueError('A view has unverified calibration; strict fusion refuses it')
        if p.ndim!=2 or p.shape[1]!=3 or c.shape!=p.shape or not len(p):
            raise ValueError('Invalid cloud shape')
        if m.get('frame_kind')=='shared' and (not m.get('shared_frame_id') or m['frame']!='shared:'+m['shared_frame_id']):
            raise ValueError('Shared clouds require an explicit matching frame identity')
        if metadata and (m.get('shared_frame_id')!=metadata[0].get('shared_frame_id') or bool(m.get('synthetic'))!=bool(metadata[0].get('synthetic'))):
            raise ValueError('Fusion refuses different shared frames or mixed synthetic/real data')
        if metadata and any(m[k]!=metadata[0][k] for k in ('frame','units','scene_id')):
            raise ValueError('Fusion requires identical robot frame, units, and static scene ID')
        if metadata and m.get('robot_origin_id')!=metadata[0].get('robot_origin_id'):
            raise ValueError('Fusion refuses different or mixed tracked/untracked robot origins')
        if any(m['pose_id']==other['pose_id'] for other in metadata):
            raise ValueError('Repeated pose IDs are not independent views')
        metadata.append(m);sets.append(p);colors.append(c)
    alignment_mode=getattr(args,'alignment','none')
    if alignment_mode not in ('guarded','none'):raise ValueError('Invalid scene alignment mode')
    alignments=[];transforms=[]
    input_paths=list(args.clouds)
    if alignment_mode=='guarded':
        from .registration import align_pair
        if any(m.get('scene_alignment',{}).get('applied') for m in metadata):
            raise ValueError('Already refined clouds: use original views or --alignment none')
        center=getattr(args,'alignment_center',None)
        if center is None:center=metadata[0].get('calibration_workspace_center_m')
        for i in range(1,len(sets)):
            transform,alignment=align_pair(sets[i],sets[0],colors[i],colors[0],center=center)
            alignment.update(view=i,reference_view=0,reference_cloud=str(args.clouds[0].resolve()))
            alignments.append(alignment);transforms.append(transform)
            if alignment['applied']:sets[i]=transform.apply(sets[i]).astype(sets[i].dtype)
    checks=[]
    for i in range(1,len(sets)):
        forward=overlap_report(sets[i],np.vstack(sets[:i]))
        reverse=overlap_report(np.vstack(sets[:i]),sets[i])
        checks.append({'view':i,'forward':forward,'reverse':reverse})
        sufficient=min(forward['overlap_samples'],reverse['overlap_samples'])>=100
        acceptable=sufficient and max(forward['p95_distance_m'],reverse['p95_distance_m'])<.005
        checks[-1]['numerical_checks_passed']=bool(acceptable)
        if not acceptable and not args.diagnostic_alignment:
            raise ValueError(f'View {i} overlap is insufficient or p95 disagreement exceeds 5 mm: {checks[-1]}')
    points,rgb,support,source=voxel_merge(sets,colors,args.voxel_mm/1000,args.min_views)
    if not len(points):raise ValueError('No voxels meet independent-view support')
    output=new_directory(args.out)
    if alignment_mode=='guarded':
        from .registration import write_aligned_cloud
        for i,(transform,alignment) in enumerate(zip(transforms,alignments),1):
            if alignment['applied']:
                path=output/'aligned_views'/f'view_{i+1:02d}'/'cloud.npz'
                persisted=write_aligned_cloud(args.clouds[i],path,transform,alignment)
                if not np.array_equal(persisted,sets[i]):raise ValueError('Aligned source persistence differs')
                input_paths[i]=path
    report={'frame':metadata[0]['frame'],'units':'meters','scene_id':metadata[0]['scene_id'],
            'frame_kind':metadata[0].get('frame_kind','robot'),'shared_frame_id':metadata[0].get('shared_frame_id'),
            'synthetic':bool(metadata[0].get('synthetic',False)),
            'robot_origin_id':metadata[0].get('robot_origin_id'),
            'views':len(sets),'points':len(points),'voxel_m':args.voxel_mm/1000,
            'min_views':args.min_views,'overlap_checks':checks,'inputs':[str(p.resolve()) for p in input_paths],
            'original_inputs':[str(p.resolve()) for p in args.clouds],
            'alignment_mode':alignment_mode,'scene_alignments':alignments,
            'physical_accuracy_verified':False,'complete_surface_verified':False,
            'diagnostic_alignment':args.diagnostic_alignment,
            'calibration_checks_passed_for_all_views':all(m['calibration_report']['numerical_checks_passed'] for m in metadata),
            'overlap_checks_passed':all(c['numerical_checks_passed'] for c in checks),
            'input_calibration_reports':[m['calibration_report'] for m in metadata],
            'note':'Measured surfaces only. Guarded refinement fixes reference view 0; robot accuracy remains unverified.'}
    np.savez_compressed(output/'merged.npz',points=points,colors=rgb,view_support=support,
                        source_view=source,metadata=json.dumps(report))
    save_ply(output/'merged.ply',points,rgb);write_json(output/'report.json',report)
    print(json.dumps(report,indent=2))

def checkpoints(args):
    frame=load_frame(args.frame);calibration,transform=read_calibration(args.calibration,frame)
    frame=calibrate_frame(frame,calibration.get('sensor_geometry'))
    data=json.loads(args.points.read_text())
    if data.get('units')!='meters':raise ValueError('Checkpoints must use meters')
    if data.get('independent_of_fit') is not True:
        raise ValueError('Checkpoints must be independent of calibration fit points')
    pixels=np.asarray(data['rgb_pixels_xy'],float);robot=np.asarray(data['robot_points_m'],float)
    if len(pixels)<4 or pixels.shape!=(len(robot),2) or robot.shape!=(len(pixels),3) or not np.isfinite(robot).all():
        raise ValueError('Need at least four independent checkpoints across the work volume')
    _,geometry,_=assess(frame,burst(args.frame,calibration.get('sensor_geometry')),quality_config(args))
    points,details=sample_centers(frame,geometry,pixels)
    errors=np.linalg.norm(transform.apply(points)-robot,axis=1)
    result={'errors_m':errors.tolist(),'max_error_m':float(errors.max()),
            'rms_error_m':float(np.sqrt(np.mean(errors**2))),
            'checkpoints_within_5mm':bool(errors.max()<.005),'sampling':details,
            'target_measurements_verified':calibration['report']['target_measurements_verified'],
            'physical_accuracy_verified':False,
            'note':'Measured checkpoint agreement. Robot/TCP measurement uncertainty and workspace coverage must also be assessed.'}
    if args.out.exists():raise ValueError('Use a new checkpoint report filename')
    write_json(args.out,result);print(json.dumps(result,indent=2))
    if not result['checkpoints_within_5mm']:raise ValueError('Independent 5 mm validation failed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('sensors',help='List attached Kinect sensors from installed backends');p.add_argument('--backend',choices=BACKENDS,default='auto')
    p=sub.add_parser('capture');p.add_argument('--backend',choices=BACKENDS,default='auto');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=12);p.add_argument('--sensor',type=int,default=0)
    p.add_argument('--pose-id',required=True,help='New ID whenever Kinect position changes')
    p=sub.add_parser('import');p.add_argument('directory',type=Path);p.add_argument('--pose-id')
    p=sub.add_parser('select');p.add_argument('--frame',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--grid-count',type=int,choices=(1,2),default=2,help='Number of grids in the target used by the low-level calibrate command')
    p=sub.add_parser('calibrate');p.add_argument('--frame',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True);p.add_argument('--target',type=Path,required=True,help='Measured placements/<id>/target.json from setup; config/target.json contains defaults only')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--plane-mode',choices=('local','sheet'),default='local')
    p.add_argument('--sensor-geometry',type=Path,help='Validated per-device Kinect v1 geometry profile')
    p=sub.add_parser('cloud');p.add_argument('--frame',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--calibration',type=Path);p.add_argument('--mask',type=Path);p.add_argument('--scene-id',required=True)
    p.add_argument('--diagnostic-calibration',action='store_true',help='Apply a proper fitted pose despite failed accuracy checks; retain failure flags')
    p=sub.add_parser('pixel');p.add_argument('cloud',type=Path);p.add_argument('u',type=int);p.add_argument('v',type=int)
    p=sub.add_parser('view',help='Open an offline interactive point-cloud viewer')
    p.add_argument('cloud',type=Path,help='cloud.npz or merged.npz')
    p.add_argument('--out',type=Path,help='Optional HTML output path')
    p.add_argument('--no-open',action='store_true',help='Generate HTML without opening the browser')
    p=sub.add_parser('merge');p.add_argument('clouds',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--voxel-mm',type=float,default=3);p.add_argument('--min-views',type=int,default=1)
    p.add_argument('--alignment',choices=('none','guarded'),default='none',help='Experimental foreground ICP; may collapse complementary faces; defaults to none')
    p.add_argument('--diagnostic-alignment',action='store_true',help='Export a preliminary merge despite failed calibration/overlap checks; retain all reports')
    p=sub.add_parser('checkpoints');p.add_argument('--frame',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--points',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    for name in ('calibrate','cloud','checkpoints'):
        parser=sub.choices[name];parser.add_argument('--edge-margin',type=int,default=None)
        parser.add_argument('--temporal-mm',type=float,default=10)
        parser.add_argument('--quality-profile',choices=('balanced','conservative'),default='balanced' if name=='cloud' else 'conservative')
    args=ap.parse_args()
    try:
        if args.command=='sensors':
            if args.backend=='auto':
                from .acquisition import NativeAcquisition
                for device in NativeAcquisition(Path(tempfile.gettempdir())/'kinect-pointcloudgen-hardware').devices():print(json.dumps(device))
            else:run_capture(['--list'],args.backend)
        elif args.command=='capture':
            run_capture([args.out,args.pairs,args.sensor],args.backend)
            paths=import_capture(args.out,args.pose_id);print(f'Imported {len(paths)} exact frame bundles')
        elif args.command=='import':
            paths=import_capture(args.directory,args.pose_id);print(f'Imported {len(paths)} exact frame bundles')
        elif args.command=='select':
            if args.out.exists():raise ValueError('Use a new selection filename')
            args.out.parent.mkdir(parents=True,exist_ok=True);select_centers(load_frame(args.frame),args.out,sheet_count=args.grid_count)
        elif args.command=='calibrate':calibrate(args)
        elif args.command=='cloud':cloud(args)
        elif args.command=='merge':
            if len(args.clouds)<2:raise ValueError('Need at least two different views')
            merge(args)
        elif args.command=='checkpoints':checkpoints(args)
        elif args.command=='view':
            from .viewer import create_viewer
            print(create_viewer(args.cloud,args.out,not args.no_open))
        elif args.command=='pixel':
            with np.load(args.cloud,allow_pickle=False) as f:
                if not (0<=args.u<f['color_pixel_xyz'].shape[1] and 0<=args.v<f['color_pixel_xyz'].shape[0]):raise ValueError('Pixel outside native RGB grid')
                xyz=f['color_pixel_xyz'][args.v,args.u];meta=json.loads(str(f['metadata']))
            if not np.isfinite(xyz).all():raise ValueError('This RGB pixel has no accepted depth measurement')
            print(json.dumps({'xyz_m':xyz.tolist(),'frame':meta['frame'],'units':'meters'}))
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e:
        ap.exit(1,f'ERROR: {e}\n')
