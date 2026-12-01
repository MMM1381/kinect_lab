"""Rebuild a saved workflow session with a selected cloud policy, without recapture."""
import argparse
from contextlib import redirect_stdout
import io
import json
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from kinect_pipeline import cli
from kinect_pipeline.storage import write_json
from kinect_pipeline.viewer import create_viewer


def reprocess(session_path, output, profile='balanced', strict=False, no_open=False, alignment='none'):
    session_path=Path(session_path).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    source=json.loads(session_path.read_text())
    result={'schema_version':1,'status':'running','source_session':str(session_path),
            'scene_id':source['scene_id'],'quality_profile':profile,'views':[]}
    try:
        for i,view in enumerate(source['views'],1):
            cloud_dir=output/f'view_{i:02d}'
            with redirect_stdout(io.StringIO()):
                cli.cloud(SimpleNamespace(frame=Path(view['frame']),calibration=Path(view['calibration']),
                          out=cloud_dir,mask=None,scene_id=source['scene_id'],diagnostic_calibration=not strict,
                          edge_margin=None,temporal_mm=10,quality_profile=profile))
            result['views'].append({**view,'cloud':str(cloud_dir/'cloud.npz')})
            report=json.loads((cloud_dir/'report.json').read_text())
            print(view['camera'],f'{report["accepted_colored_points"]:,} accepted points')
            write_json(output/'session.json',result)
        paths=[Path(v['cloud']) for v in result['views']]
        if len(paths)>1:
            with redirect_stdout(io.StringIO()):
                cli.merge(SimpleNamespace(clouds=paths,out=output/'merged',voxel_mm=3,min_views=1,diagnostic_alignment=not strict,alignment=alignment,
                      alignment_center=np.mean(json.loads(Path(result['views'][0]['calibration']).read_text())['robot_points_m'],axis=0)))
            merge_report=json.loads((output/'merged/report.json').read_text())
            for view,path in zip(result['views'],merge_report['inputs']):
                if str(Path(view['cloud']).resolve())!=path:
                    view['original_cloud']=view['cloud'];view['cloud']=path
            final=output/'merged/merged.npz'
        else:final=paths[0]
        viewer=create_viewer(final,open_browser=not no_open)
        result.update(status='complete',final_cloud=str(final),viewer=str(viewer),physical_accuracy_verified=False)
        write_json(output/'session.json',result)
        print('Final cloud:',final); print('Viewer:',viewer)
        return result
    except Exception as error:
        result.update(status='failed',error=str(error));write_json(output/'session.json',result)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--quality-profile',choices=('balanced','conservative'),default='balanced')
    parser.add_argument('--alignment',choices=('guarded','none'),default='none')
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--no-open',action='store_true')
    args=parser.parse_args()
    reprocess(args.session,args.out,args.quality_profile,args.strict,args.no_open,args.alignment)


if __name__=='__main__':main()
