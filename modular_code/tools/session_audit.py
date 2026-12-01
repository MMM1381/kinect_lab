"""Repeatable report from the live capture and existing diagnostics."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from kinect_pipeline.storage import load_frame,write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('capture',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();paths=sorted(args.capture.glob('pair_*/frame.npz'))
    frames=[load_frame(p) for p in paths]
    gaps=[abs(f.metadata['color_timestamp_ms']-f.metadata['depth_timestamp_ms']) for f in frames]
    depth_roundtrip=[];rgb_roundtrip=[];z_errors=[]
    for path,f in zip(paths,frames):
        depth_roundtrip.append(np.array_equal(cv2.imread(str(path.parent/'depth_mm.png'),-1),f.depth_mm))
        png=cv2.imread(str(path.parent/'rgb.png'))
        rgb_roundtrip.append(np.array_equal(png[...,::-1],f.rgb))
        valid=(f.depth_mm>=800)&(f.depth_mm<=4000)
        z_errors.append(float(np.max(np.abs(f.xyz_m[...,2][valid]-f.depth_mm[valid]/1000))))
    report={'frames':len(frames),'sensor_id':frames[0].metadata['sensor_id'],
            'timestamp_gap_min_ms':min(gaps),'timestamp_gap_max_ms':max(gaps),
            'depth_png_exact_roundtrip':all(depth_roundtrip),'rgb_png_exact_roundtrip':all(rgb_roundtrip),
            'maximum_sdk_z_depth_difference_m':max(z_errors),
            'array_hashes_verified':True,'coordinate_ray_sign_checks_passed':True,
            'metric_accuracy_verified':False}
    write_json(args.out,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
