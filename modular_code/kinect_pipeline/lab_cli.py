"""Command-line access to the same workspace services used by the browser."""
import argparse
import json
from pathlib import Path
import sys
from .acquisition import Progress
from .lab import Lab, DEFAULT_ROOT
from .calibration import select_centers
from .storage import load_frame
from .sensors import SENSORS


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=DEFAULT_ROOT)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='List saved workspaces')
    p=sub.add_parser('new'); p.add_argument('name'); p.add_argument('--cameras',type=int,default=4)
    p.add_argument('--spacing-mm',type=float,nargs=2,default=[57,57])
    for command in ('show','confirm-mounts','robot-restarted','reuse-robot-origin'):
        p=sub.add_parser(command); p.add_argument('workspace')
    p=sub.add_parser('camera-type');p.add_argument('workspace');p.add_argument('camera');p.add_argument('sensor_type',choices=SENSORS)
    p=sub.add_parser('assign-sensor');p.add_argument('workspace');p.add_argument('camera');p.add_argument('sensor_id',help='Connected sensor ID, or none to clear');p.add_argument('--replace',action='store_true')
    p=sub.add_parser('mark-moved'); p.add_argument('workspace'); p.add_argument('camera')
    p=sub.add_parser('round'); p.add_argument('workspace'); p.add_argument('kind',choices=('setup','verify','recalibrate'))
    p.add_argument('--cameras',nargs='+'); p.add_argument('--reference'); p.add_argument('--axes-confirmed',action='store_true')
    p=sub.add_parser('capture'); p.add_argument('workspace'); p.add_argument('camera')
    p.add_argument('--purpose',choices=('preview','grid','anchor','scene'),default='preview')
    p.add_argument('--round'); p.add_argument('--scene'); p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--stationary-confirmed',action='store_true')
    p=sub.add_parser('select-grid'); p.add_argument('workspace'); p.add_argument('round'); p.add_argument('capture')
    p=sub.add_parser('fit'); p.add_argument('workspace'); p.add_argument('observation')
    p=sub.add_parser('activate'); p.add_argument('workspace'); p.add_argument('calibration')
    p.add_argument('--allow-preliminary',action='store_true')
    p=sub.add_parser('verify'); p.add_argument('workspace'); p.add_argument('round')
    p=sub.add_parser('anchor'); p.add_argument('workspace'); p.add_argument('capture'); p.add_argument('pixel',nargs=2,type=float)
    p=sub.add_parser('register-robot'); p.add_argument('workspace'); p.add_argument('anchor')
    p.add_argument('xyz',nargs=3,type=float); p.add_argument('--units',choices=('m','mm'),required=True)
    p.add_argument('--axes-confirmed',action='store_true'); p.add_argument('--tcp-confirmed',action='store_true')
    p=sub.add_parser('scene'); p.add_argument('workspace'); p.add_argument('name'); p.add_argument('cameras',nargs='+')
    p.add_argument('--preliminary',action='store_true')
    for command in ('merge','export-robot'):
        p=sub.add_parser(command); p.add_argument('workspace'); p.add_argument('scene')
    args=parser.parse_args(argv)
    # A CLI invocation is a separate process. Explicit confirmation commands save
    # a CLI run token; interactive/browser launches use their own fresh token.
    lab=Lab(args.data_root,run_id='explicit-cli-session')
    progress=Progress(log=lambda message:print(message,file=sys.stderr))
    try:
        command=args.command
        if command=='list': result=lab.store.list('workspace')
        elif command=='new': result=lab.create_workspace(args.name,args.cameras,[v/1000 for v in args.spacing_mm])
        elif command=='show': result=lab.workspace(args.workspace)
        elif command=='confirm-mounts': result=lab.confirm_mounts(args.workspace)
        elif command=='camera-type': result=lab.configure_camera(args.workspace,args.camera,args.sensor_type)
        elif command=='assign-sensor': result=lab.assign_sensor(args.workspace,args.camera,None if args.sensor_id=='none' else args.sensor_id,args.replace)
        elif command=='mark-moved': result=lab.mark_moved(args.workspace,args.camera)
        elif command=='robot-restarted': result=lab.robot_changed(args.workspace)
        elif command=='reuse-robot-origin': result=lab.robot_changed(args.workspace,unchanged=True)
        elif command=='round': result=lab.begin_round(args.workspace,args.kind,args.cameras,args.reference,args.axes_confirmed)
        elif command=='capture': result=lab.capture(args.workspace,args.camera,args.purpose,args.round,args.scene,
            args.stationary_confirmed,args.pairs,progress)
        elif command=='select-grid':
            capture=lab.owned('capture',args.capture,args.workspace)
            output=lab.store.directory(args.workspace,'selections',capture['id'])/'selection.json'
            output.parent.mkdir(parents=True,exist_ok=True)
            count=lab.workspace(args.workspace)['shared_frame']['sheet_count']
            select_centers(load_frame(lab.store.artifact(capture['frame'])),output,sheet_count=count)
            selection=json.loads(output.read_text()); pixels=[None]*(9*count)
            for i,p in zip(selection['point_indices'],selection['rgb_pixels_xy']): pixels[i]=p
            result=lab.observe_grid(args.workspace,args.round,args.capture,pixels,progress)
        elif command=='fit': result=lab.fit_camera(args.workspace,args.observation,progress)
        elif command=='activate': result=lab.activate_calibration(args.workspace,args.calibration,args.allow_preliminary)
        elif command=='verify': result=lab.verify_layout(args.workspace,args.round)
        elif command=='anchor': result=lab.anchor(args.workspace,args.capture,args.pixel,progress)
        elif command=='register-robot': result=lab.register_robot(args.workspace,args.anchor,args.xyz,args.units,args.axes_confirmed,args.tcp_confirmed)
        elif command=='scene': result=lab.begin_scene(args.workspace,args.name,args.cameras,strict=not args.preliminary)
        elif command=='merge': result=lab.finish_scene(args.workspace,args.scene,progress)
        elif command=='export-robot': result=lab.export_robot(args.workspace,args.scene,progress)
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0
    except (ValueError,OSError,KeyError) as error:
        parser.exit(1,f'ERROR: {error}\n')


if __name__=='__main__': raise SystemExit(main())
