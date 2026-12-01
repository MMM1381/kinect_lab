"""Hold one Kinect stream active and measure depth stability without restarting it."""
import argparse
import json
from pathlib import Path
import numpy as np
from kinect_pipeline.capture_backend import BACKENDS, run_capture
from kinect_pipeline.storage import import_capture,load_frame,write_json


def analyze(directory,roi=(288,208,64,64)):
    directory=Path(directory).resolve();x,y,w,h=roi
    paths=sorted(directory.glob('pair_*/frame.npz'),key=lambda p:int(p.parent.name.split('_')[-1]))
    if len(paths)<3:raise ValueError('Need at least three monitor samples')
    reference=load_frame(paths[0])
    dh,dw=reference.depth_mm.shape
    if min(x,y)<0 or min(w,h)<8 or x+w>dw or y+h>dh:raise ValueError('ROI must lie in the native DEPTH grid')
    baseline=reference.depth_mm[y:y+h,x:x+w].astype(float)
    rows=[]
    for path in paths:
        frame=load_frame(path)
        if frame.metadata['sensor_id']!=reference.metadata['sensor_id']:raise ValueError('Mixed sensors')
        values=frame.depth_mm[y:y+h,x:x+w].astype(float)
        valid=(baseline>=800)&(baseline<=4000)&(values>=800)&(values<=4000)
        if valid.mean()<.8:raise ValueError('Depth ROI has too many missing measurements; use a large flat matte target')
        delta=values[valid]-baseline[valid]
        rows.append({'minutes':(frame.metadata['depth_timestamp_ms']-reference.metadata['depth_timestamp_ms'])/60000,
                     'median_depth_delta_mm':float(np.median(delta)),
                     'mean_depth_delta_mm':float(delta.mean()),'p95_abs_delta_mm':float(np.percentile(np.abs(delta),95)),
                     'valid_fraction':float(valid.mean()),'frame':str(path)})
    result={'sensor_id':reference.metadata['sensor_id'],'native_depth_roi_xywh':list(roi),'samples':rows,
            'physical_accuracy_verified':False,'note':'Continuous-stream relative stability on a stationary target, not absolute depth accuracy. Local stability does not verify the whole image or guarantee future warm-up behavior.'}
    write_json(directory/'stability_report.json',result)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4));ax.plot([r['minutes'] for r in rows],[r['mean_depth_delta_mm'] for r in rows],'.-',label='Mean same-pixel depth change')
        ax.set_xlabel('Active streaming time since first sample (minutes)');ax.set_ylabel('Depth change from first sample (mm)');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(directory/'stability_plot.png',dpi=150);plt.close(fig)
    except ImportError:pass
    print('Report:',directory/'stability_report.json')
    print('Depth change at final sample: %.2f mm' % rows[-1]['mean_depth_delta_mm'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New output directory, or existing completed monitor with --analyze-only')
    parser.add_argument('--backend',choices=BACKENDS,default='auto')
    parser.add_argument('--sensor',type=int,default=0)
    parser.add_argument('--minutes',type=float,default=60)
    parser.add_argument('--interval-seconds',type=float,default=60)
    parser.add_argument('--roi',type=int,nargs=4,default=[288,208,64,64],metavar=('X','Y','W','H'))
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    if not args.analyze_only:
        print('Keep one Kinect fixed and a large rigid matte plane filling the central depth ROI (at 0.8-4 m).')
        print('Keep other depth emitters inactive. Do not move the scene, unplug or restart this sensor.')
        print('The sensor stays initialized and streams continuously; only periodic snapshots are saved.')
        run_capture(['--monitor',args.out,args.minutes,args.sensor,args.interval_seconds],args.backend)
        import_capture(args.out,pose_id='stability_test_fixed_mount')
    analyze(args.out,args.roi)

if __name__=='__main__':main()
