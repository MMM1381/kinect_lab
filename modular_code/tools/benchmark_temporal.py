"""Compare temporal estimators on repeated stationary captures and a visible grid/sphere.

Shape fits are free; these are repeatability/shape diagnostics, not absolute accuracy.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gc
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from kinect_pipeline.lab import Lab, DEFAULT_ROOT
from kinect_pipeline.raw_scene import load_raw
from kinect_pipeline.processing import default_recipe, quality_selection
from kinect_pipeline.temporal_fusion import fuse_view
from kinect_pipeline.grid_alignment import detect_grid
from kinect_pipeline.acquisition import Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--scenes",
        nargs="+",
        required=True,
        help="At least three completed raw scene IDs, all stationary and in the same layout",
    )
    parser.add_argument(
        "--sphere-rois",
        type=Path,
        required=True,
        help="JSON mapping camera ID to [left,top,right,bottom] in native RGB pixels; selects the green ball",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.scenes) < 3:
        parser.error("Use at least three independent repeated captures")
    lab = Lab(args.data_root)
    scenes = [lab.store.get("scene", i) for i in args.scenes]
    roi_boxes = json.loads(args.sphere_rois.read_text())
    settings = default_recipe()["steps"]["temporal_fusion"]
    repeat_count = len(scenes)
    if len({s["shared_frame_id"] for s in scenes}) != 1 or any(
        s["calibrations"] != scenes[0]["calibrations"] for s in scenes
    ):
        parser.error("Captures must use the same saved camera layout/calibrations")
    cameras = scenes[0]["camera_ids"]
    if any(s["camera_ids"] != cameras for s in scenes):
        parser.error("Use the same camera set and order in every scene")
    records = {}
    coverage = []
    for repeat, scene in enumerate(scenes):
        raw = load_raw(lab.store.artifact(scene["raw_manifest"]), scene["raw_manifest_sha256"])
        base = default_recipe("balanced")
        base["steps"]["voxel"]["enabled"] = False
        quality, _ = quality_selection(raw, base, Progress())
        for vi, view in enumerate(raw.views):
            camera = view["entry"]["camera_id"]
            xy = view["arrays"]["depth_pixels_xy"]
            h, w = view["reference"].depth_mm.shape
            source_ids = np.flatnonzero(raw.source_view == vi)
            safe = quality[source_ids]
            color_h, color_w = view["reference"].rgb.shape[:2]
            if len(view["burst"]) < 30:
                raise ValueError("Each benchmark capture needs at least 30 frame pairs")
            uv = view["reference"].color_uv[xy[:, 1], xy[:, 0]]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < color_w) & (uv[:, 1] >= 0) & (uv[:, 1] < color_h)
            hsv = cv2.cvtColor(view["reference"].rgb, cv2.COLOR_RGB2HSV)
            ballmask = cv2.inRange(hsv, np.array([24, 70, 60]), np.array([90, 255, 255]))
            region = np.zeros_like(ballmask)
            left, top, right, bottom = map(int, roi_boxes[camera])
            if not (0 <= left < right <= color_w and 0 <= top < bottom <= color_h):
                raise ValueError("Sphere ROI lies outside native RGB")
            region[top:bottom, left:right] = 1
            ballmask = cv2.erode(ballmask * region, np.ones((3, 3), np.uint8), iterations=2) > 0
            centers = np.array(detect_grid(view["reference"].rgb), np.float32)
            gridmask = np.zeros((color_h, color_w), np.uint8)
            cv2.fillConvexPoly(gridmask, np.rint(cv2.convexHull(centers)).astype(np.int32), 1)
            gridmask = cv2.erode(gridmask, np.ones((3, 3), np.uint8), iterations=2) > 0
            rois = {}
            for name, rgbmask in [("ball", ballmask), ("grid", gridmask)]:
                valid = np.zeros(len(xy), bool)
                valid[inside] = rgbmask[uv[inside, 1], uv[inside, 0]]
                raster = np.zeros((h, w), bool)
                raster[xy[:, 1], xy[:, 0]] = valid
                rois[name] = raster
            for method, frames in [
                ("single", 30),
                ("median", 12),
                ("robust_mean", 12),
                ("median", 30),
                ("robust_mean", 30),
            ]:
                name = method if method == "single" else f"{method}_{frames}"
                if method == "single":
                    points = view["arrays"]["points"]
                    ok = safe.copy()
                    summary = {}
                else:
                    sample = dict(
                        view, burst=view["burst"][9:21] if frames == 12 else view["burst"]
                    )
                    step = dict(settings, method=method)
                    fused = fuse_view(sample, step, base["steps"]["depth"], Progress())
                    points = fused["points"]
                    ok = safe & fused["is_temporal"] & fused["color_safe"]
                    summary = fused["report"]
                raster = np.full((h, w, 3), np.nan, np.float32)
                mask = np.zeros((h, w), bool)
                raster[xy[:, 1], xy[:, 0]] = points
                mask[xy[:, 1], xy[:, 0]] = ok
                records[(repeat, camera, name)] = dict(points=raster, valid=mask, rois=rois)
                coverage.append(
                    dict(
                        repeat=repeat + 1,
                        camera=camera,
                        mode=name,
                        retained=int(ok.sum()),
                        baseline=int(safe.sum()),
                        summary=summary,
                    )
                )
                print("ESTIMATED", repeat + 1, camera, name, int(ok.sum()), flush=True)
            del fused
        del raw
        gc.collect()
    methods = ["single", "median_12", "robust_mean_12", "median_30", "robust_mean_30"]
    metrics = []
    sphere = {}
    for camera in cameras:
        common = np.logical_and.reduce(
            [records[(r, camera, m)]["valid"] for r in range(repeat_count) for m in methods]
        )
        # Exact same native pixels and ROIs for every method and independent capture.
        rois = {
            region: common
            & np.logical_and.reduce(
                [records[(r, camera, "single")]["rois"][region] for r in range(repeat_count)]
            )
            for region in ["ball", "grid"]
        }
        rois["all"] = common
        for mode in methods:
            points = np.stack([records[(r, camera, mode)]["points"] for r in range(repeat_count)])
            sd = np.sqrt(np.sum(np.var(points, axis=0, ddof=1), axis=2)) * 1000
            entry = dict(
                camera=camera,
                mode=mode,
                common_pixels=int(common.sum()),
                repeatability_p50_mm=float(np.median(sd[common])),
                repeatability_p95_mm=float(np.percentile(sd[common], 95)),
            )
            for region in ["grid", "ball"]:
                mask = rois[region]
                entry[region + "_pixels"] = int(mask.sum())
                entry[region + "_repeatability_rms_mm"] = float(np.sqrt(np.mean(sd[mask] ** 2)))
                residuals = []
                radii = []
                centers = []
                conditions = []
                for r in range(repeat_count):
                    p = points[r][mask].astype(float)
                    if len(p) < 30:
                        raise ValueError(
                            f"Insufficient common pixels in camera {camera} {region} ROI"
                        )
                    if region == "grid":
                        _, _, vt = np.linalg.svd(p - p.mean(0), full_matrices=False)
                        res = (p - p.mean(0)) @ vt[-1]
                    else:
                        design = np.column_stack((2 * p, np.ones(len(p))))
                        coeff = np.linalg.lstsq(design, (p * p).sum(axis=1), rcond=None)[0]
                        initial = np.r_[
                            coeff[:3], np.sqrt(max(coeff[3] + coeff[:3] @ coeff[:3], 0.0001))
                        ]
                        fit = least_squares(
                            lambda x: np.linalg.norm(p - x[:3], axis=1) - x[3],
                            initial,
                            loss="soft_l1",
                            f_scale=0.002,
                        )
                        res = np.linalg.norm(p - fit.x[:3], axis=1) - fit.x[3]
                        radii.append(float(fit.x[3] * 1000))
                        centers.append(fit.x[:3].tolist())
                        conditions.append(float(np.linalg.cond(fit.jac)))
                    residuals.append(float(np.sqrt(np.mean(res**2)) * 1000))
                entry[region + "_shape_rms_mm"] = float(np.mean(residuals))
                entry[region + "_shape_rms_by_repeat_mm"] = residuals
                if region == "ball":
                    entry["ball_radius_mm"] = radii
                    entry["ball_centers_shared_m"] = centers
                    entry["ball_fit_condition"] = conditions
                    sphere[(camera, mode)] = np.array(centers)
            metrics.append(entry)
            print("METRIC", json.dumps(entry), flush=True)
    from itertools import combinations

    gaps = {
        f"{a}:{b}": {
            m: (np.linalg.norm(sphere[(a, m)] - sphere[(b, m)], axis=1) * 1000).tolist()
            for m in methods
        }
        for a, b in combinations(cameras, 2)
    }
    result = dict(
        scene_ids=[s["id"] for s in scenes],
        coverage=coverage,
        metrics=metrics,
        ball_center_intercamera_gap_mm=gaps,
        settings=settings,
        sphere_rois=roi_boxes,
        baseline_quality="Balanced, no voxel reduction, no grid refinement, no interpolation",
        note="At least three independent 30-frame captures per camera. 12-frame results use the central 12 samples (indices 9..20) of each burst, centered on the same time as 30-frame estimates. Same native pixel intersection across all modes/captures. Shapes fitted freely, no known radius/plane used; not absolute accuracy. Grid alignment, voxel reduction and interpolation disabled.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("BALL CENTER GAPS", json.dumps(gaps), flush=True)


if __name__ == "__main__":
    main()
