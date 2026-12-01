"""Scene-local rigid alignment from three or more manually located equal balls."""

from copy import copy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .native_sphere import connected_ball_rows, native_ball_rows, support_plane
from .segmentation.options import validate_boxes
from .sphere_alignment import fit_sphere
from .transforms import RigidTransform, fit_rigid


def sphere_settings(circumference_mm):
    radius = circumference_mm / (2 * np.pi)
    return dict(radius_mm=radius, min_radius_mm=radius * .7, max_radius_mm=radius * 1.3,
                min_points=80, robust_scale_mm=1.5, max_rms_mm=3.,
                max_center_shift_mm=5., max_condition=100.)


def measure_ball(points, xy, uv, box, origin, valid, circumference_mm):
    """Use the box as a location hint, without an RGB silhouette or fitted pixels."""
    settings = sphere_settings(circumference_mm)
    radius = settings['radius_mm'] / 1000
    box = np.asarray(box, float)
    valid = np.asarray(valid, bool) & np.isfinite(points).all(axis=1)
    core = valid & np.all(abs(uv - (box[:2] + box[2:]) / 2)
                          <= (box[2:] - box[:2]) * .2, axis=1)
    if core.sum() < 5:
        raise ValueError('The middle of this ball box lacks reliable depth')

    def fitted(rows, selection):
        fit = fit_sphere(points[rows], xy[rows], settings)
        fit['source_rows'] = rows[fit.pop('inlier_rows')].tolist()
        return dict(fit, rgb_box=box.tolist(), selection=selection)

    try:
        rows, selection = native_ball_rows(points, xy, uv, box, origin, valid,
                                           max_radius_mm=settings['radius_mm'])
        return fitted(rows, selection)
    except ValueError as first_error:
        # A platform edge can dominate the complete surrounding ring. Search
        # its four separate sides for a measured flat support instead.
        foreground = np.median(points[core], axis=0)
        direction = foreground - origin
        direction /= np.linalg.norm(direction)
        width, height = box[2:] - box[:2]
        windows = [
            box + [-.6*width, .2*height, -width, -.2*height],
            box + [width, .2*height, .6*width, -.2*height],
            box + [.2*width, -.6*height, -.2*width, -height],
            box + [.2*width, height, -.2*width, .6*height],
        ]
        candidates = []
        for window in windows:
            area = valid & np.all(uv >= window[:2], axis=1) & np.all(uv < window[2:], axis=1)
            try:
                center, normal, selection = support_plane(
                    points[area], origin, foreground_m=foreground, max_height_m=2*radius+.005)
                heights = (points-center) @ normal
                cap_depth = (points-foreground) @ direction
                inside = valid & np.all(uv >= box[:2]-6, axis=1) & np.all(uv < box[2:]+6, axis=1)
                inside &= (heights > .004) & (heights < 2*radius+.005)
                inside &= np.linalg.norm(points-foreground, axis=1) <= 2*radius+.005
                inside &= (cap_depth > -.005) & (cap_depth < radius+.005)
                selection.update(method='native_cap_local_support_v1')
                candidates.append(fitted(np.flatnonzero(inside), selection))
            except ValueError:
                continue
        if not candidates:
            raise ValueError(f'{first_error}. Draw the complete ball and leave visible flat support nearby') from first_error
        centers = np.array([f['center_m'] for f in candidates])
        if np.linalg.norm(centers[:, None]-centers[None], axis=2).max() > .005:
            raise ValueError('Nearby support surfaces give conflicting ball centers; tighten the box or clear its support')
        return min(candidates, key=lambda f: f['rms_mm'])


def measure_connected_ball(points, xy, uv, box, origin, valid, circumference_mm, camera_rotation=None):
    """Depth-only fallback for balls against mixed or nonplanar backgrounds."""
    settings = sphere_settings(circumference_mm)
    origin = np.asarray(origin, float)
    rotation = np.eye(3) if camera_rotation is None else np.asarray(camera_rotation, float)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or rotation.shape != (3, 3)
            or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)):
        raise ValueError('Invalid camera frame for connected ball fitting')
    # Keep the same native-camera estimator used in the experiment. In
    # particular, a componentwise seed median depends on the coordinate axes.
    native = (points - origin) @ rotation
    rows, selection = connected_ball_rows(native, xy, uv, box, np.zeros(3), valid, settings['radius_mm'])
    fit = fit_sphere(native[rows], xy[rows], settings)
    fit['source_rows'] = rows[fit.pop('inlier_rows')].tolist()
    measured = native[fit['source_rows']]
    centered = measured - measured.mean(axis=0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    plane_rms_mm = float(np.sqrt(np.mean((centered @ normal) ** 2)) * 1000)
    if plane_rms_mm < 1.3 * fit['rms_mm']:
        raise ValueError('The proposed cap is as flat as a plane; no reliable spherical curvature')
    selection['competing_plane_rms_mm'] = plane_rms_mm
    selection['foreground_camera_m'] = selection.pop('foreground_m')
    fit['center_m'] = (np.asarray(fit['center_m']) @ rotation.T + origin).tolist()
    return dict(fit, rgb_box=np.asarray(box, float).tolist(), selection=selection)


def measure_masked_ball(points, xy, uv, box, origin, valid, circumference_mm, rgb_mask):
    """Fit measured native depth inside a SAM silhouette, without a support plane."""
    settings = sphere_settings(circumference_mm)
    radius_m = settings['radius_mm'] / 1000
    box = np.asarray(box, float)
    rgb_mask = np.asarray(rgb_mask)
    if rgb_mask.dtype != bool or rgb_mask.ndim != 2 or not rgb_mask.any():
        raise ValueError('SAM did not find a ball mask; box the whole ball with a small margin')
    height, width = rgb_mask.shape
    if (box.shape != (4,) or not np.isfinite(box).all()
            or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
        raise ValueError('Draw a nonempty ball box inside the native RGB image')
    # Never include another object outside the reviewed prompt. Erode the
    # silhouette to avoid mixed depth and RGB/depth registration at its edge.
    roi = np.zeros_like(rgb_mask)
    left, top = np.floor(box[:2]).astype(int)
    right, bottom = np.ceil(box[2:]).astype(int)
    roi[top:bottom, left:right] = rgb_mask[top:bottom, left:right]
    inset_px = max(1, round(min(box[2:]-box[:2]) * .04))
    interior = cv2.erode(roi.astype(np.uint8), np.ones((2*inset_px+1,)*2, np.uint8)).astype(bool)
    mapped = (np.isfinite(uv).all(axis=1) & np.all(uv >= 0, axis=1)
              & (uv[:,0] < width) & (uv[:,1] < height))
    pixel = np.rint(np.where(mapped[:, None], uv, -1)).astype(np.int64)
    mapped &= (pixel[:,0] >= 0) & (pixel[:,0] < width) & (pixel[:,1] >= 0) & (pixel[:,1] < height)
    selected = np.zeros(len(points), bool)
    selected[mapped] = interior[pixel[mapped,1], pixel[mapped,0]]
    selected &= np.asarray(valid, bool) & np.isfinite(points).all(axis=1)
    core = selected & np.all(abs(uv-(box[:2]+box[2:])/2) <= (box[2:]-box[:2])*.2, axis=1)
    if core.sum() < 5:
        raise ValueError('The middle of this SAM ball mask lacks reliable depth; check visibility and the box')
    foreground = np.median(points[core], axis=0)
    direction = foreground - origin
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance) or distance < 1e-6:
        raise ValueError('Ball depth is too close to the camera origin')
    direction /= distance
    # Select the visible cap near the measured central surface. This removes
    # background leaks without estimating any surrounding support surface.
    cap_depth = (points-foreground) @ direction
    selected &= np.linalg.norm(points-foreground, axis=1) <= 2*radius_m+.005
    selected &= (cap_depth > -.005) & (cap_depth < radius_m+.005)
    rows = np.flatnonzero(selected)
    fit = fit_sphere(points[rows], xy[rows], settings)
    fit['source_rows'] = rows[fit.pop('inlier_rows')].tolist()
    return dict(fit, rgb_box=box.tolist(), selection=dict(
        method='sam_mask_native_cap_v1', support_plane_used=False,
        mask_pixels=int(roi.sum()), interior_pixels=int(interior.sum()),
        inset_px=inset_px, selected_depth_samples=len(rows)))


BALL_FIT_POLICY_VERSION = 2
BALL_MAX_RMS_MM = 20.
BALL_MAX_ERROR_MM = 40.
BALL_MAX_ROTATION_DEG = 15.
BALL_SELECTION_METHOD = 'native_depth_connected_cap_sam_b_fallback_v3'


def measure_balls(raw, boxes, circumference_mm, mask, progress, segmenter=None):
    """Original depth, connected depth cap, then ViT-B only for remaining boxes."""
    measurements, reports = {}, {}
    for view in raw.views:
        entry = view['entry']; camera = entry['camera_id']; frame = view['reference']
        records = [dict(id=i+1,box=b,origin='manual') for i,b in enumerate(boxes.get(camera,[]))]
        try:
            validate_boxes(records, frame.rgb.shape[1], frame.rgb.shape[0])
        except ValueError as error:
            raise ValueError(f'Camera {camera}: {error}') from error
        xy = view['arrays']['depth_pixels_xy']
        uv = frame.color_uv[xy[:,1],xy[:,0]]
        profile = json.loads(Path(entry['calibration']).read_text())
        origin = np.array(profile['t'])
        start = entry['raw_offset']; end = start+len(xy)
        fits = [None]*len(records)
        failed, depth_errors, connected_errors, rejected = [], {}, {}, []
        for item in records:
            number = item['id']; progress.check()
            progress.log(f'Camera {camera}: depth-fitting ball {number}/{len(records)}…')
            try:
                fit = measure_ball(raw.points[start:end],xy,uv,item['box'],origin,
                                   mask[start:end],circumference_mm)
            except ValueError as error:
                depth_errors[number] = str(error)
                progress.log(f'Camera {camera}, ball {number}: trying connected depth cap after original depth fit failed ({error})')
            else:
                fit['selection'].update(fit_method='native_depth',box_id=number)
                fits[number-1] = fit
                continue
            progress.check()
            try:
                fit = measure_connected_ball(raw.points[start:end],xy,uv,item['box'],origin,
                                             mask[start:end],circumference_mm,
                                             camera_rotation=profile.get('R',np.eye(3)))
            except ValueError as error:
                failed.append(item); connected_errors[number] = str(error)
                progress.log(f'Camera {camera}, ball {number}: both depth methods failed; trying SAM ViT-B ({error})')
                continue
            fit['selection'].update(fit_method='connected_depth_fallback',box_id=number,
                                    depth_fit_error=depth_errors[number])
            fits[number-1] = fit
        if failed:
            progress.check()
            progress.log(f'Camera {camera}: SAM ViT-B fallback for boxes '+', '.join(str(b['id']) for b in failed)+'…')
            report = {}; by_id = {}; model_error = None
            try:
                if segmenter is None:
                    raise ValueError('Model worker unavailable; use the web UI with the existing pytorch environment')
                instances, report = segmenter.segment(frame.rgb,'tennis ball','balls',progress,
                    dino_variant='tiny',sam_variant='b',boxes=failed)
                detections = report['detections']
                if (instances.dtype != bool or instances.shape != (len(detections),*frame.rgb.shape[:2])
                        or len({d['id'] for d in detections}) != len(detections)
                        or any(d['id'] not in connected_errors for d in detections)):
                    raise ValueError('SAM masks do not match the native RGB image and failed box IDs')
                by_id = {d['id']:(m,d) for m,d in zip(instances,detections)}
            except (ValueError,OSError) as error:
                model_error = str(error)
            for item in failed:
                number = item['id']; progress.check()
                try:
                    if model_error:
                        raise ValueError(model_error)
                    segmented = by_id.get(number)
                    if segmented is None or not segmented[1].get('accepted') or not segmented[0].any():
                        raise ValueError('SAM ViT-B did not find a reliable mask inside this box')
                    progress.log(f'Camera {camera}: fitting masked ball {number}/{len(records)}…')
                    fit = measure_masked_ball(raw.points[start:end],xy,uv,item['box'],origin,
                                             mask[start:end],circumference_mm,segmented[0])
                except ValueError as error:
                    reason = f'Depth: {depth_errors[number]}. Connected depth: {connected_errors[number]}. SAM: {error}'
                    rejected.append(dict(box_id=number,error=reason))
                    progress.log(f'Camera {camera}: skipped ball {number} ({reason})')
                    continue
                fit['selection'].update(fit_method='sam_b_fallback',sam_variant='b',box_id=number,
                                        depth_fit_error=depth_errors[number],
                                        connected_depth_fit_error=connected_errors[number])
                fits[number-1] = fit
            reports[camera] = dict(report,failed_ball_fits=rejected)
        measurements[camera] = [fit for fit in fits if fit is not None]
    return measurements, reports


def match_ball_centers(source, target):
    """Gated rectangular matching with explicit unmatched and ambiguous balls."""
    distance = np.linalg.norm(target[:,None]-source[None],axis=2)
    count = len(target)
    # Unmatched penalties exceed the sum of all valid distances. This maximizes
    # valid correspondences before minimizing their coarse-pose distances.
    costs = np.full((count,len(source)+count),1+count*.08)
    costs[:,:len(source)] = np.where(distance <= .08,distance,1e6)
    rows, columns = linear_sum_assignment(costs)
    valid = columns < len(source)
    rows, columns = rows[valid],columns[valid]
    best = float(costs[linear_sum_assignment(costs)].sum())
    ambiguous = []
    for row,column in zip(rows,columns):
        alternate = costs.copy();alternate[row,column] = 1e6
        if float(alternate[linear_sum_assignment(alternate)].sum())-best < .005:
            ambiguous.append(int(row))
    keep = ~np.isin(rows,ambiguous)
    return rows[keep],columns[keep],ambiguous


def ball_geometry_error(source, target):
    if len(source) < 3:
        return f'Only {len(source)} valid matching balls; at least three are needed'
    for points in (source,target):
        if np.linalg.svd(points-points.mean(0),compute_uv=False)[1] < .025:
            return 'Matched balls are too close to a line; spread them across a wider triangle'
    return None


def solve_alignment(measurements, reference, measurement_reports=None):
    """Fit each camera from its own valid reference matches; skip unusable cameras."""
    if reference not in measurements or len(measurements) < 2:
        raise ValueError('Choose a fixed reference camera in this scene')
    def centers(balls):
        result = np.asarray([b['center_m'] for b in balls],float).reshape(-1,3)
        if not np.isfinite(result).all():
            raise ValueError('Ball centers must be finite measured coordinates')
        return result
    target = centers(measurements[reference])
    problem = ball_geometry_error(target,target)
    if problem:
        raise ValueError(f'Reference camera {reference}: {problem}')
    reports, transforms, warnings = {}, {}, []
    identity = RigidTransform(np.eye(3),np.zeros(3))
    for camera,balls in measurements.items():
        points = centers(balls)
        if camera == reference:
            rr = cc = np.arange(len(target));ambiguous = []
        else:
            rr,cc,ambiguous = match_ball_centers(points,target)
        source, paired_target = points[cc],target[rr]
        problem = ball_geometry_error(source,paired_target)
        correction = identity
        if camera != reference and problem is None:
            proposed = fit_rigid(source,paired_target)
            errors = np.linalg.norm(proposed.apply(source)-paired_target,axis=1)*1000
            angle = float(np.degrees(np.arccos(np.clip((np.trace(proposed.R)-1)/2,-1,1))))
            if np.sqrt(np.mean(errors**2)) > BALL_MAX_RMS_MM or errors.max() > BALL_MAX_ERROR_MM or angle > BALL_MAX_ROTATION_DEG:
                problem = f'Fit exceeds {BALL_MAX_RMS_MM:g} mm RMS, {BALL_MAX_ERROR_MM:g} mm max error or {BALL_MAX_ROTATION_DEG:g}° rotation limits'
            else:
                correction = proposed
        residuals = np.linalg.norm(correction.apply(source)-paired_target,axis=1)*1000
        rms = float(np.sqrt(np.mean(residuals**2))) if len(source) else None
        skipped = camera != reference and problem is not None
        if skipped:
            warnings.append(f'Camera {camera}: keeping its existing pose. {problem}.')
        if ambiguous:
            warnings.append(f'Camera {camera}: excluded {len(ambiguous)} ambiguous ball correspondences.')
        transforms[camera] = correction.to_dict()
        reports[camera] = dict(matched_ball_indices=cc.tolist(),reference_ball_indices=rr.tolist(),
            matched_ball_count=len(source),valid_ball_count=len(points),skipped=skipped,skip_reason=problem if skipped else None,
            center_rms_mm=rms,residuals_mm=residuals.tolist(),
            before_rms_mm=float(np.sqrt(np.mean(np.sum((source-paired_target)**2,axis=1)))*1000) if len(source) else None,
            rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(correction.R)-1)/2,-1,1)))),
            centroid_shift_mm=float(np.linalg.norm(correction.apply(source.mean(0))-source.mean(0))*1000) if len(source) else 0.)
    failures = {c:r['failed_ball_fits'] for c,r in (measurement_reports or {}).items() if r.get('failed_ball_fits')}
    for camera,failed in failures.items():
        warnings.append(f'Camera {camera}: skipped unreliable ball boxes '+', '.join(str(b['box_id']) for b in failed)+'.')
    return dict(method='multi_ball_rigid_v1',reference_camera_id=reference,ball_count=len(target),
        measurements=measurements,transforms=transforms,views=reports,measurement_failures=failures,warnings=warnings,
        rotation_applied=any(c != reference and not r['skipped'] for c,r in reports.items()),scale_applied=False,
        physical_accuracy_verified=False,
        validation_scope='Fitted-center residuals measure agreement of reference balls, not independent scene accuracy')


def align_multi_ball(raw, step, mask, progress, cache, source_key, segmenter=None):
    if step['source_scene_id'] != raw.manifest['scene_id']:
        raise ValueError('Ball boxes belong to another scene; mark the balls in this capture')
    cameras = {view['entry']['camera_id'] for view in raw.views}
    if set(step['boxes']) - cameras:
        raise ValueError('Ball boxes identify a camera outside this scene')
    key = (id(raw.manifest), BALL_SELECTION_METHOD, json.dumps([step, source_key], sort_keys=True))
    if cache.get('key') != key:
        measurements, reports = measure_balls(raw, step['boxes'], step['circumference_mm'], mask, progress, segmenter)
        report = solve_alignment(measurements, step['reference_camera_id'],reports)
        report.update(selection_method=BALL_SELECTION_METHOD,segmentation_reports=reports)
        cache.clear()
        cache.update(key=key, report=report)
    report = dict(cache['report'])
    aligned = copy(raw)
    aligned.points = raw.points.copy()
    for view in raw.views:
        entry = view['entry']
        camera = entry['camera_id']
        if camera == step['reference_camera_id']:
            continue
        start, count = entry['raw_offset'], entry['raw_count']
        model = report['transforms'][camera]
        aligned.points[start:start+count] = RigidTransform(model['R'], model['t']).apply(raw.points[start:start+count])
    return aligned, report
