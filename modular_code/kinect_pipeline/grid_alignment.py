"""Scene-local rigid corrections from a stationary grid; raw poses never change."""

from copy import copy
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from .calibration import sample_burst_centers
from .quality import assess, QualityConfig
from .transforms import RigidTransform, fit_rigid


def detect_grid(rgb, *, calibration=False, anchors=None):
    """Find a unique 3x3 cluster of isolated black quadrilaterals, without numbering."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    candidates = []
    scale = max(rgb.shape[1] / 640, rgb.shape[0] / 480)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 35 * scale**2 < area < 4000 * scale**2:
            continue
        polygon = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        rect = cv2.minAreaRect(polygon)
        w, h = rect[1]
        if (min(w, h) <= 0 or max(w, h) / min(w, h) > (5 if calibration else 2.5)
                or area / (w * h) < (0.45 if calibration else 0.65)):
            continue
        p = polygon[:, 0].astype(float)
        try:
            ab = np.linalg.solve(np.column_stack((p[2] - p[0], -(p[3] - p[1]))), p[1] - p[0])
        except np.linalg.LinAlgError:
            continue
        if np.all((ab > 0) & (ab < 1)):
            candidates.append((p[0] + ab[0] * (p[2] - p[0]), area))
    if len(candidates) < 9:
        raise ValueError("Nine grid squares were not detected. Mark their centers manually.")
    centers = np.asarray([c[0] for c in candidates])
    areas = np.asarray([c[1] for c in candidates])
    anchor_ids = None
    if anchors is not None:
        anchors = np.asarray(anchors, float)
        if anchors.shape != (2, 2) or not np.isfinite(anchors).all():
            raise ValueError('Select square 0 and its adjacent square 1 along +X')
        distance = np.linalg.norm(anchors[:, None] - centers[None], axis=2)
        anchor_ids = distance.argmin(axis=1)
        if len(set(anchor_ids)) != 2 or distance[np.arange(2), anchor_ids].max() > 6 * scale:
            raise ValueError('Both clicks must mark different detected black squares')
    tree = cKDTree(centers)
    groups = {}
    for origin in range(len(centers)):
        neighbors = tree.query(centers[origin], k=min(9, len(centers)))[1][1:]
        for ia in neighbors:
            for ib in neighbors:
                if ia >= ib:
                    continue
                a, b = centers[ia] - centers[origin], centers[ib] - centers[origin]
                la, lb = np.linalg.norm(a), np.linalg.norm(b)
                if (min(la, lb) < 5 * scale
                        or not (0.2 if calibration else 0.5) < la / lb < (5 if calibration else 2)
                        or abs(a @ b) / (la * lb) > (0.9 if calibration else 0.6)):
                    continue
                expected = np.array(
                    [centers[origin] + x * a + y * b for y in (-1, 0, 1) for x in (-1, 0, 1)]
                )
                distance, ids = tree.query(expected)
                if (
                    len(set(ids)) != 9
                    or distance.max() > (0.35 if calibration else 0.22) * min(la, lb)
                    or areas[ids].max() / areas[ids].min() > 3
                ):
                    continue
                H, _ = cv2.findHomography(
                    np.array([[x, y] for y in range(3) for x in range(3)], np.float32),
                    centers[ids].astype(np.float32),
                    0,
                )
                if H is None:
                    continue
                projected = cv2.perspectiveTransform(
                    np.array([[[x, y] for y in range(3) for x in range(3)]], np.float32), H
                )[0]
                rms = float(np.sqrt(np.mean(np.sum((projected - centers[ids]) ** 2, axis=1))))
                if rms > 2 * scale:
                    continue
                key = tuple(sorted(ids))
                if anchor_ids is not None and not set(anchor_ids).issubset(key):
                    continue
                previous = groups.get(key)
                if previous is None or rms < previous[0]:
                    groups[key] = (rms, ids)
    if not groups:
        raise ValueError("No reliable 3x3 grid found. Mark the nine square centers manually.")
    ranked = sorted(groups.values(), key=lambda g: g[0])
    if len(ranked) > 1 and ranked[1][0] < max(1.0, ranked[0][0] * 2):
        raise ValueError(
            "Several possible grids were found. Mark the intended nine centers manually."
        )
    return centers[ranked[0][1]].tolist()


def suggest_grid_from_two(rgb, anchors):
    """Number an edge row from 0→1, then rows inward; never guess a normal sign."""
    from .calibration import detect_square_center

    anchors = np.asarray(anchors, float)
    if anchors.shape != (2, 2) or not np.isfinite(anchors).all():
        raise ValueError('Select square 0 and its adjacent square 1 along +X')
    centers = np.asarray(detect_grid(rgb, calibration=True, anchors=anchors)).reshape(3, 3, 2)
    choices = []
    for turns in range(4):
        rotated = np.rot90(centers, turns)
        for ordered in (rotated, rotated[:, ::-1]):
            error = np.linalg.norm(ordered[0, :2] - anchors, axis=1)
            if error.max() <= 6 * max(rgb.shape[1]/640, rgb.shape[0]/480):
                choices.append((float(error.sum()), ordered.reshape(9, 2)))
    if len(choices) != 1:
        raise ValueError('Start at a corner (square 0), then its adjacent middle square along +X (square 1). You can also finish manually.')
    points = [detect_square_center(rgb, p) for p in choices[0][1]]
    points[:2] = anchors.tolist()
    return points


def measure_grid(view, pixels, progress):
    if len(pixels) != 9:
        raise ValueError("Mark exactly nine grid-square centers for each view")
    frames = view["burst"]
    geometry = []
    for frame in frames:
        progress.check()
        geometry.append(assess(frame, frames, QualityConfig())[1])
    if any(
        not (0 <= p[0] < frames[0].rgb.shape[1] and 0 <= p[1] < frames[0].rgb.shape[0])
        for p in pixels
    ):
        raise ValueError("Grid selections lie outside the native RGB image")
    measured, sampling = sample_burst_centers(frames, geometry, pixels)
    pose = json.loads(Path(view["entry"]["calibration"]).read_text(encoding="utf-8"))
    points = RigidTransform(pose["R"], pose["t"]).apply(measured)
    # A sparse or nearly collinear selection cannot represent the 3x3 target.
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    if (
        np.min(distances + np.eye(9) * 100) < 0.008
        or np.linalg.svd(points - points.mean(0), compute_uv=False)[1] < 0.01
    ):
        raise ValueError("Selected grid centers are repeated or do not span the sheet")
    return dict(points_m=points.tolist(), sampling=sampling, rgb_pixels=pixels)


def match_centers(ref, points, matching="shared_frame"):
    """Use explicit same-square labels, or the existing calibrated orientation prior."""
    if matching == "ordered":
        return np.arange(9)
    if matching != "shared_frame":
        raise ValueError("Unknown grid correspondence method")
    distances = np.linalg.norm(
        (ref - ref.mean(0))[:, None] - (points - points.mean(0))[None], axis=2
    )
    _, columns = linear_sum_assignment(distances)
    if any(np.sort(row)[1] - np.sort(row)[0] < 0.008 for row in distances):
        raise ValueError(
            "Grid correspondence is ambiguous; use the same physical click order in each view"
        )
    return columns


def solve_offsets(
    measurements, reference, max_shift_mm=30.0, max_residual_mm=5.0, matching="shared_frame"
):
    """All centers are already in the calibrated shared frame. No rotation solve."""
    if reference not in measurements:
        raise ValueError("Reference camera must be included in the raw scene")
    ref = np.asarray(measurements[reference]["points_m"], float)
    if ref.shape != (9, 3) or not np.isfinite(ref).all():
        raise ValueError("Invalid reference grid measurements")
    offsets = {reference: [0.0, 0.0, 0.0]}
    views = {}
    for camera, measurement in measurements.items():
        p = np.asarray(measurement["points_m"], float)
        if p.shape != (9, 3) or not np.isfinite(p).all():
            raise ValueError("Invalid grid measurements")
        # Calibrated positions provide the correspondence prior. Centering
        # removes translation without allowing orientation or scale changes.
        columns = match_centers(ref, p, matching)
        ordered = p[columns]
        delta = ref - ordered
        translation = np.mean(delta, axis=0)
        if camera == reference:
            translation[:] = 0
        residual = delta - translation
        norms = np.linalg.norm(residual, axis=1)
        # For a translation mean, holding out one center multiplies its
        # residual by N/(N-1); no residual-dependent sample rejection.
        loo = np.linalg.norm(residual * 9 / 8, axis=1)
        before = np.linalg.norm(delta, axis=1)
        if np.linalg.norm(translation) * 1000 > max_shift_mm:
            raise ValueError(
                f"Camera {camera}: grid shift exceeds {max_shift_mm:g} mm; check calibration or raise the reviewed limit"
            )
        if (
            np.sqrt(np.mean(loo**2)) * 1000 > max_residual_mm
            or norms.max() * 1000 > 2 * max_residual_mm
        ):
            raise ValueError(
                f"Camera {camera}: grid does not support a single translation (held-out RMS {np.sqrt(np.mean(loo**2))*1000:.2f} mm); check labels, rotation, or depth distortion"
            )
        # Diagnostic only: this rotation never changes any cloud point.
        rotation = fit_rigid(ordered, ref).R
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
        offsets[camera] = translation.tolist()
        views[camera] = dict(
            diagnostic_rotation_deg=angle,
            translation_m=translation.tolist(),
            matched_indices=columns.tolist(),
            before_rms_mm=float(np.sqrt(np.mean(before**2)) * 1000),
            after_rms_mm=float(np.sqrt(np.mean(norms**2)) * 1000),
            after_max_mm=float(norms.max() * 1000),
            leave_one_out_rms_mm=float(np.sqrt(np.mean(loo**2)) * 1000),
            leave_one_out_max_mm=float(loo.max() * 1000),
        )
    return dict(
        max_shift_mm=float(max_shift_mm),
        max_residual_mm=float(max_residual_mm),
        method="nine_grid_translation_v1",
        matching=matching,
        reference_camera_id=reference,
        offsets_m=offsets,
        views=views,
        rotation_applied=False,
        scale_applied=False,
        validation_scope="Grid leave-one-center-out, not independent physical accuracy",
        physical_accuracy_verified=False,
    )


def rotation_degrees(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def solve_rigid(
    measurements,
    reference,
    max_shift_mm=30.0,
    max_residual_mm=5.0,
    max_rotation_deg=5.0,
    matching="shared_frame",
):
    """Fit measured centers to the reference measurements, without target dimensions.

    p_corrected_shared = R @ p_original_shared + t. Equivalently this fits
    native camera-to-reference coordinates and composes the reference's saved
    camera-to-shared pose. The reference's shared/robot anchor remains fixed.
    """
    if reference not in measurements:
        raise ValueError("Reference camera must be included in the raw scene")
    ref = np.asarray(measurements[reference]["points_m"], float)
    if ref.shape != (9, 3) or not np.isfinite(ref).all():
        raise ValueError("Invalid reference grid measurements")
    transforms, views = {}, {}
    for camera, measurement in measurements.items():
        points = np.asarray(measurement["points_m"], float)
        if points.shape != (9, 3) or not np.isfinite(points).all():
            raise ValueError("Invalid grid measurements")
        columns = match_centers(ref, points, matching)
        ordered = points[columns]
        transform = fit_rigid(ordered, ref)
        if camera == reference:
            transform = RigidTransform(np.eye(3), np.zeros(3))
        angle = rotation_degrees(transform.R)
        shift = ref.mean(0) - ordered.mean(0)
        if angle > max_rotation_deg:
            raise ValueError(
                f"Camera {camera}: rotation {angle:.2f}° exceeds {max_rotation_deg:g}°; inspect square order and calibration"
            )
        if np.linalg.norm(shift) * 1000 > max_shift_mm:
            raise ValueError(
                f"Camera {camera}: grid-center shift exceeds {max_shift_mm:g} mm; inspect the selections and calibration"
            )
        residual = np.linalg.norm(transform.apply(ordered) - ref, axis=1)
        translation_residual = np.linalg.norm(ordered + shift - ref, axis=1)
        loo, rotation_spread = [], []
        for held_out in range(9):
            keep = np.arange(9) != held_out
            fitted = fit_rigid(ordered[keep], ref[keep])
            loo.append(
                float(
                    np.linalg.norm(
                        fitted.apply(ordered[held_out : held_out + 1])[0] - ref[held_out]
                    )
                )
            )
            rotation_spread.append(rotation_degrees(fitted.R @ transform.R.T))
        loo = np.asarray(loo)
        if (
            np.sqrt(np.mean(loo**2)) * 1000 > max_residual_mm
            or residual.max() * 1000 > 2 * max_residual_mm
        ):
            raise ValueError(
                f"Camera {camera}: grid does not support a rigid correction (held-out RMS {np.sqrt(np.mean(loo**2))*1000:.2f} mm); check labels or depth distortion"
            )
        transforms[camera] = transform.to_dict()
        views[camera] = dict(
            rotation_deg=angle,
            rotation=transform.R.tolist(),
            translation_m=transform.t.tolist(),
            pivot_m=ordered.mean(0).tolist(),
            centroid_shift_m=shift.tolist(),
            matched_indices=columns.tolist(),
            before_rms_mm=float(np.sqrt(np.mean(np.sum((ordered - ref) ** 2, axis=1))) * 1000),
            translation_only_rms_mm=float(np.sqrt(np.mean(translation_residual**2)) * 1000),
            translation_only_leave_one_out_rms_mm=float(
                np.sqrt(np.mean((translation_residual * 9 / 8) ** 2)) * 1000
            ),
            after_rms_mm=float(np.sqrt(np.mean(residual**2)) * 1000),
            after_max_mm=float(residual.max() * 1000),
            leave_one_out_rms_mm=float(np.sqrt(np.mean(loo**2)) * 1000),
            leave_one_out_max_mm=float(loo.max() * 1000),
            leave_one_out_rotation_spread_deg=max(rotation_spread),
        )
    return dict(
        method="nine_grid_rigid_v1",
        matching=matching,
        reference_camera_id=reference,
        transforms=transforms,
        views=views,
        rotation_applied=True,
        scale_applied=False,
        max_shift_mm=float(max_shift_mm),
        max_residual_mm=float(max_residual_mm),
        max_rotation_deg=float(max_rotation_deg),
        validation_scope="Grid leave-one-center-out, not independent physical accuracy",
        physical_accuracy_verified=False,
    )


def align_raw(raw, step, progress, cache):
    if step.get("source_scene_id") != raw.manifest["scene_id"]:
        raise ValueError(
            "Grid selections belong to another capture. Configure the grid for this raw scene."
        )
    if len(raw.views) < 2:
        raise ValueError("Grid alignment needs at least two camera views")
    key = hashlib.sha256(json.dumps(step.get("pixels", {}), sort_keys=True).encode()).hexdigest()
    cache_key = (id(raw.manifest), key)
    if cache_key not in cache:
        measurements = {}
        for view in raw.views:
            camera = view["entry"]["camera_id"]
            pixels = step["pixels"].get(camera)
            if not pixels:
                raise ValueError(
                    f"Mark or detect the grid in camera {camera} before enabling alignment"
                )
            progress.log(f"Measuring grid through the saved burst for camera {camera}…")
            measurements[camera] = measure_grid(view, pixels, progress)
        cache.clear()
        cache[cache_key] = measurements
    measurements = cache[cache_key]
    if step.get("mode", "translation") == "rigid":
        report = solve_rigid(
            measurements,
            step["reference_camera_id"],
            step["max_shift_mm"],
            step["max_residual_mm"],
            step["max_rotation_deg"],
            step["matching"],
        )
        report["view_transforms"] = [
            report["transforms"][v["entry"]["camera_id"]] for v in raw.views
        ]
        aligned = copy(raw)
        aligned.points = raw.points.copy()
        for index, view in enumerate(raw.views):
            camera = view["entry"]["camera_id"]
            if camera == step["reference_camera_id"]:
                continue
            correction = report["transforms"][camera]
            rows = raw.source_view == index
            aligned.points[rows] = (
                RigidTransform(correction["R"], correction["t"])
                .apply(raw.points[rows])
                .astype(np.float32)
            )
    else:
        report = solve_offsets(
            measurements,
            step["reference_camera_id"],
            step["max_shift_mm"],
            step["max_residual_mm"],
            step["matching"],
        )
        report["view_offsets_m"] = [report["offsets_m"][v["entry"]["camera_id"]] for v in raw.views]
        aligned = copy(raw)
        shifts = np.asarray(report["view_offsets_m"], np.float32)
        aligned.points = raw.points + shifts[raw.source_view]
    report["measurements"] = measurements
    return aligned, report
