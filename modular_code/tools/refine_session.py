"""Refine existing robot-frame views without recapture or changing calibration."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from kinect_pipeline import cli
from kinect_pipeline.storage import write_json
from kinect_pipeline.viewer import create_viewer


def refine(session_path, output, no_open=False):
    session_path=Path(session_path).resolve();output=Path(output).resolve()
    source=json.loads(session_path.read_text())
    if source.get('status')!='complete' or len(source.get('views',[]))<2:
        raise ValueError('Need a completed multi-view capture session')
    views=[dict(v) for v in source['views']]
    paths=[Path(v.get('original_cloud',v['cloud'])) for v in views]
    calibration=json.loads(Path(views[0]['calibration']).read_text())
    output.mkdir(parents=True,exist_ok=False)
    with redirect_stdout(io.StringIO()):
        cli.merge(SimpleNamespace(clouds=paths,out=output/'merged',voxel_mm=3,min_views=1,
                   diagnostic_alignment=True,alignment='guarded',
                   alignment_center=np.mean(calibration['robot_points_m'],axis=0)))
    report=json.loads((output/'merged/report.json').read_text())
    for view,path,original in zip(views,report['inputs'],paths):
        view.update(cloud=path,original_cloud=str(original.resolve()))
    final=output/'merged/merged.npz'
    viewer=create_viewer(final,open_browser=not no_open)
    result=dict(source,views=views,source_session=str(session_path),final_cloud=str(final),viewer=str(viewer),
                physical_accuracy_verified=False)
    write_json(output/'session.json',result)
    for check in report['scene_alignments']:
        print('View',check['view']+1,check['reason'])
        if check['applied']:
            print('  Object patch RMS: %.2f -> %.2f mm' % (check['feature_validation_before_m']*1000,check['feature_validation_after_m']*1000))
    print('Final cloud:',final);print('Interactive viewer:',viewer)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True,help='Existing session.json')
    parser.add_argument('--out',type=Path,required=True,help='New output directory')
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--experimental-foreground-icp',action='store_true',help='Explicitly request the legacy fit despite its known complementary-face failure')
    args=parser.parse_args()
    if not args.experimental_foreground_icp:
        parser.error('Legacy foreground ICP can collapse opposite faces. See REGISTRATION_DIAGNOSIS.md; explicit --experimental-foreground-icp is required for this experiment.')
    refine(args.session,args.out,args.no_open)


if __name__=='__main__':main()
