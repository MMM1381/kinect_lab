"""Compare cloud quality policies on saved bursts; optional diagnostic RGB polygons."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from kinect_pipeline.cli import burst
from kinect_pipeline.quality import assess, quality_profile
from kinect_pipeline.storage import load_frame, write_json


def project_mask(frame, mask):
    uv = frame.color_uv[mask]
    inside = np.all((uv >= 0) & (uv < [640,480]),axis=1)
    image = np.zeros((480,640),bool)
    image[uv[inside,1],uv[inside,0]] = True
    return image


def audit(sessions, output, regions=None):
    output = Path(output); output.mkdir(parents=True,exist_ok=False)
    reports = []
    for path in sessions:
        path = Path(path).resolve(); session = json.loads(path.read_text())
        for view in session['views']:
            frame = load_frame(view['frame']); frames = burst(view['frame'])
            identifier = f'{path.parent.name}_{view["camera"]}'
            policies = {}; maps = {}; native_stages = {}
            for policy in ('conservative','balanced'):
                accepted,geometry,report,stages = assess(frame,frames,quality_profile(policy),return_stages=True)
                policies[policy] = report
                native_stages[policy] = stages
                maps[policy] = {k:project_mask(frame,v) for k,v in stages.items()}
                yy,xx = np.nonzero(accepted)
                # This verifies cloud coordinates are original SDK samples.
                report['nonfinite_accepted_xyz'] = int((~np.isfinite(frame.xyz_m[yy,xx]).all(axis=1)).sum())
                masked = frame.rgb[...,::-1].copy()
                masked[~maps[policy]['accepted']] = (masked[~maps[policy]['accepted']]*.15).astype(np.uint8)
                cv2.imwrite(str(output/f'{identifier}_{policy}.png'),masked)
            original = frame.rgb[...,::-1].copy()
            raw = original.copy(); raw[~maps['balanced']['valid_depth']] = (0,0,255)
            old = cv2.imread(str(output/f'{identifier}_conservative.png'))
            new = cv2.imread(str(output/f'{identifier}_balanced.png'))
            tiles = [original,raw,old,new]
            labels = ['Original RGB','Red: no in-range SDK depth mapped here','Previous conservative filter','Balanced: measured pixels only']
            for image,label in zip(tiles,labels):
                cv2.rectangle(image,(0,0),(640,26),(25,25,25),-1)
                cv2.putText(image,label,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            cv2.imwrite(str(output/f'{identifier}_comparison.png'),np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:]))))
            regional = {}
            for name,polygon in (regions or {}).get(identifier,{}).items():
                roi = np.zeros((480,640),np.uint8)
                cv2.fillPoly(roi,[np.asarray(polygon,np.int32)],1); roi = roi.astype(bool)
                regional[name] = {'rgb_polygon_pixels':int(roi.sum()), 'policies':{}}
                uv=frame.color_uv; inside=np.all((uv>=0)&(uv<[640,480]),axis=2)
                native=np.zeros_like(inside);native[inside]=roi[uv[inside,1],uv[inside,0]]
                for policy in policies:
                    stages=native_stages[policy];a=stages['accepted']
                    regional[name]['policies'][policy] = {
                        'native_measured_samples':int((native & stages['valid_depth']).sum()),
                        'accepted_native_samples':int((native & a).sum()),
                        **{f'{k}_rgb_pixels':int((roi & maps[policy][k]).sum())
                           for k in ('valid_depth','spatial_safe','temporal_safe','geometry_safe','accepted')}}
            reports.append({'session':str(path),'camera':view['camera'],'identifier':identifier,
                            'policies':policies,'regions':regional})
        merged=Path(session['final_cloud'])
        with np.load(merged,allow_pickle=False) as cloud:
            points=cloud['points']; meta=json.loads(str(cloud['metadata']))
            write_json(output/f'{path.parent.name}_original_cloud_audit.json',
                       {'path':str(merged),'points':len(points),'finite':bool(np.isfinite(points).all()),
                        'frame':meta['frame'],'units':meta['units'],
                        'bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
                        'minimum_view_support':meta.get('min_views',1),
                        'note':'Voxel merge retains measured representatives; min_views=1 does not require repeated visibility.'})
    write_json(output/'report.json',{'views':reports,
               'region_note':'Manually drawn RGB polygons are diagnostic annotations only, never used by filtering. Count comparisons are not ground-truth completeness or accuracy.'})
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--regions',type=Path)
    args=parser.parse_args()
    regions=json.loads(args.regions.read_text()) if args.regions else None
    reports=audit(args.sessions,args.out,regions)
    for r in reports:
        print(r['identifier'],{k:v['accepted_colored_points'] for k,v in r['policies'].items()})
    print((args.out/'report.json').resolve())


if __name__=='__main__':main()
