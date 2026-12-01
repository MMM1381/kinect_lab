"""Keep DINO box suggestions that refer to the same balls across camera views.

This is a coarse correspondence check, not a new alignment or sphere estimator.
The existing reviewed-box native-depth fit remains authoritative.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..transforms import RigidTransform
from ..raw_scene import digest


def common_ball_boxes(views, reports, circumference_mm=210):
    positions, candidates = {}, {}
    radius_m = circumference_mm/(2000*np.pi)
    for entry, frame in views:
        camera = entry["camera_id"]
        points, indices = [], []
        uv = frame.color_uv
        for index, detection in enumerate(reports[camera]["detections"]):
            x1,y1,x2,y2 = detection["box_xyxy_rgb"]
            cx,cy=(x1+x2)/2,(y1+y2)/2
            core = ((np.abs(uv[...,0]-cx) < (x2-x1)*.2)
                    & (np.abs(uv[...,1]-cy) < (y2-y1)*.2)
                    & (frame.depth_mm > 0) & (frame.depth_mm < 10000)
                    & np.isfinite(frame.xyz_m).all(axis=2))
            if core.sum() < 5:
                continue
            point = np.median(frame.xyz_m[core],axis=0)
            point += point/max(np.linalg.norm(point),1e-6)*radius_m*.8
            points.append(point)
            indices.append(index)
        if digest(entry["calibration"]) != entry["calibration_sha256"]:
            raise ValueError("Saved camera calibration changed; restore its original snapshot")
        profile=json.loads(Path(entry["calibration"]).read_text())
        transform=RigidTransform(profile["R"], profile["t"])
        positions[camera]=transform.apply(np.asarray(points).reshape(-1,3))
        candidates[camera]=indices
    # Keep pairwise evidence rather than the intersection across every camera.
    # A missing ball in one view must not remove useful detections in two others.
    shared = {camera:set() for camera in positions}
    cameras = list(positions)
    for i,camera in enumerate(cameras):
        for other in cameras[i+1:]:
            distance = np.linalg.norm(positions[camera][:,None,:]-positions[other][None,:,:],axis=2)
            ri,ci = linear_sum_assignment(distance)
            keep = distance[ri,ci] <= .08
            shared[camera].update(ri[keep].tolist());shared[other].update(ci[keep].tolist())
    if not any(len(indices)>=3 for indices in shared.values()):
        return {c:[d['box_xyxy_rgb'] for d in r['detections']] for c,r in reports.items()},False
    boxes = {}
    for camera,report in reports.items():
        indices = [candidates[camera][i] for i in sorted(shared[camera])]
        boxes[camera] = [report['detections'][i]['box_xyxy_rgb'] for i in indices] if indices else [d['box_xyxy_rgb'] for d in report['detections']]
    return boxes,True
