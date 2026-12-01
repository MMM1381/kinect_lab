"""Describe measured sheet displacement independent of supplied robot anchors.

    Input is a saved calibration diagnostic, including a rejected fit. This tool
    never updates target dimensions or applies a robot transform.
    """
import argparse
import json
from pathlib import Path
import numpy as np
from kinect_pipeline.storage import write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('calibration',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--reverse-both-sheets',action='store_true',help='Use when the human confirmed the inverse of the prior square order')
    args=ap.parse_args();data=json.loads(args.calibration.read_text())
    points=np.asarray(data['camera_points_m'],float).reshape(2,9,3)
    if args.reverse_both_sheets:points=points[:,::-1]
    grids=points.reshape(2,3,3,3)
    x_edges=np.diff(grids,axis=2).reshape(-1,3)
    y_edges=np.diff(grids,axis=1).reshape(-1,3)
    x=x_edges.mean(0);x/=np.linalg.norm(x)
    y=y_edges.mean(0);y-=x*(x@y);y/=np.linalg.norm(y)
    n=np.cross(x,y)
    delta=points[1].mean(0)-points[0].mean(0)
    displacement=np.array([delta@x,delta@y,delta@n])
    report={'mean_sheet2_minus_sheet1_in_measured_grid_basis_m':displacement.tolist(),
            'basis_camera_columns_xyz':np.column_stack((x,y,n)).tolist(),
            'origin_distance_measured_m':float(np.linalg.norm(points[1,0]-points[0,0])),
            'x_spacing_median_m':float(np.median(np.linalg.norm(x_edges,axis=1))),
            'y_spacing_median_m':float(np.median(np.linalg.norm(y_edges,axis=1))),
            'note':'Measured local basis +Z = +X cross +Y. Approximate SDK geometry; cannot replace independent robot measurements.'}
    write_json(args.out,report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
