"""Scene-local translation from a shared ball, fitted independently in each view."""

from copy import copy
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares


def green_components(rgb, minimum_hue=24):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, np.array([minimum_hue, 70, 60]), np.array([90, 255, 255]))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return green, contours


def detect_ball(rgb):
    """Suggest a unique green/yellow circular target; never silently choose between balls."""
    _, contours = green_components(rgb, minimum_hue=18)
    scale = max(rgb.shape[1] / 640, rgb.shape[0] / 480)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        if (
            area < 40 * scale**2
            or area > 20000 * scale**2
            or perimeter <= 0
            or not 0.6 < w / h < 1.65
            or 4 * np.pi * area / perimeter**2 < 0.4
        ):
            continue
        candidates.append(
            (
                area,
                [
                    max(0, x - 3),
                    max(0, y - 3),
                    min(rgb.shape[1], x + w + 3),
                    min(rgb.shape[0], y + h + 3),
                ],
            )
        )
    candidates.sort(reverse=True)
    if not candidates:
        raise ValueError("No reliable green/yellow ball found. Draw a tight box around the ball.")
    if len(candidates) > 1 and candidates[1][0] > 0.35 * candidates[0][0]:
        raise ValueError(
            "Several green/yellow targets are plausible. Draw a box around the intended ball."
        )
    return candidates[0][1]


def ball_mask(rgb, box, green_only=True, inset_px=2):
    box = np.asarray(box, float)
    h, w = rgb.shape[:2]
    if (
        box.shape != (4,)
        or not np.isfinite(box).all()
        or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
    ):
        raise ValueError("Draw a nonempty ball box inside the native RGB image")
    left, top = np.floor(box[:2]).astype(int)
    right, bottom = np.ceil(box[2:]).astype(int)
    roi = np.zeros((h, w), np.uint8)
    roi[top:bottom, left:right] = 1
    if green_only:
        green, _ = green_components(rgb)
        green *= roi
        contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No green/yellow ball pixels inside this box")
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        if len(contours) > 1 and cv2.contourArea(contours[1]) > 0.35 * cv2.contourArea(contours[0]):
            raise ValueError("The box contains multiple green objects; select only one ball")
        roi[:] = 0
        cv2.drawContours(roi, [contours[0]], -1, 1, -1)
    else:
        roi[:] = 0
        cv2.ellipse(
            roi,
            ((left + right) // 2, (top + bottom) // 2),
            (max(1, (right - left) // 2), max(1, (bottom - top) // 2)),
            0,
            0,
            360,
            1,
            -1,
        )
    if inset_px:
        roi = cv2.erode(roi, np.ones((2 * int(inset_px) + 1,) * 2, np.uint8))
    return roi.astype(bool)


def fit_sphere(points, pixels, step):
    """Robust partial-sphere fit with held-out spatial patches and no cross-view fit."""
    points = np.asarray(points, float)
    pixels = np.asarray(pixels, float)
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or pixels.shape != (len(points), 2)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid sphere surface samples")
    if len(points) < step["min_points"]:
        raise ValueError(f"Sphere needs at least {step['min_points']} reliable depth pixels")
    lo, hi = step["min_radius_mm"] / 1000, step["max_radius_mm"] / 1000
    fixed = step["radius_mm"] / 1000

    def solve(p):
        origin = p.mean(0)
        q = p - origin
        design = np.column_stack((2 * q, np.ones(len(q))))
        coeff, _, rank, _ = np.linalg.lstsq(design, np.sum(q * q, axis=1), rcond=None)
        if rank < 4:
            raise ValueError("Sphere samples are flat or degenerate; select a larger visible cap")
        radius = np.sqrt(max(float(coeff[3] + coeff[:3] @ coeff[:3]), lo**2))
        initial = coeff[:3] if fixed else np.r_[coeff[:3], np.clip(radius, lo + 1e-7, hi - 1e-7)]
        lower = q.min(0) - hi
        upper = q.max(0) + hi
        if not fixed:
            lower = np.r_[lower, lo]
            upper = np.r_[upper, hi]
        initial = np.clip(initial, lower + 1e-8, upper - 1e-8)

        def residual(x):
            return np.linalg.norm(q - x[:3], axis=1) - (fixed if fixed else x[3])

        fit = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=step["robust_scale_mm"] / 1000,
            max_nfev=300,
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError("Sphere fitting did not converge")
        r = fixed if fixed else float(fit.x[3])
        if not fixed and (r - lo < 1e-6 or hi - r < 1e-6):
            raise ValueError(
                "Sphere radius reached its allowed bound; inspect the ROI or radius limits"
            )
        condition = float(np.linalg.cond(fit.jac))
        if not np.isfinite(condition) or condition > step["max_condition"]:
            raise ValueError(
                "Visible sphere cap does not constrain its center reliably; show more of the ball or supply a measured radius"
            )
        return fit.x[:3] + origin, r, condition

    center, radius, _ = solve(points)
    residual = np.linalg.norm(points - center, axis=1) - radius
    mad = np.median(abs(residual - np.median(residual)))
    limit = max(2 * step["robust_scale_mm"] / 1000, 3 * 1.4826 * mad)
    inliers = abs(residual) <= limit
    if inliers.mean() < 0.8 or inliers.sum() < step["min_points"]:
        raise ValueError(
            "Too much of the selected region disagrees with a sphere; tighten the ball box"
        )
    center, radius, condition = solve(points[inliers])
    errors = abs(np.linalg.norm(points - center, axis=1) - radius)
    rms = float(np.sqrt(np.mean(errors[inliers] ** 2)) * 1000)
    if (
        rms > step["max_rms_mm"]
        or np.percentile(errors[inliers], 95) * 1000 > 2 * step["max_rms_mm"]
    ):
        raise ValueError(f"Sphere surface residual is too large ({rms:.2f} mm RMS)")
    # Leave out contiguous quadrants, not random neighboring depth pixels.
    uv = pixels[inliers]
    p = points[inliers]
    mid = np.median(uv, axis=0)
    patches = (uv[:, 0] >= mid[0]).astype(int) + 2 * (uv[:, 1] >= mid[1]).astype(int)
    center_shifts = []
    held_errors = []
    for patch in range(4):
        held = patches == patch
        if held.sum() < 5 or (~held).sum() < max(30, step["min_points"] // 2):
            raise ValueError("Sphere samples do not cover enough image area for spatial validation")
        c, r, _ = solve(p[~held])
        center_shifts.append(float(np.linalg.norm(c - center) * 1000))
        held_errors.extend((abs(np.linalg.norm(p[held] - c, axis=1) - r) * 1000).tolist())
    held_rms = float(np.sqrt(np.mean(np.asarray(held_errors) ** 2)))
    if max(center_shifts) > step["max_center_shift_mm"] or held_rms > 2 * step["max_rms_mm"]:
        raise ValueError(
            f"Sphere center is unstable across held-out patches (max shift {max(center_shifts):.2f} mm); inspect the selected cap"
        )
    return dict(
        center_m=center.tolist(),
        radius_mm=float(radius * 1000),
        radius_fixed=bool(fixed),
        samples=len(points),
        inlier_samples=int(inliers.sum()),
        inlier_rows=np.flatnonzero(inliers).tolist(),
        rms_mm=rms,
        p95_mm=float(np.percentile(errors[inliers], 95) * 1000),
        condition=condition,
        held_out_rms_mm=held_rms,
        held_out_center_shift_max_mm=max(center_shifts),
        physical_accuracy_verified=False,
    )


def solve_translations(measurements, reference, max_shift_mm=30.0, max_radius_difference_mm=5.0):
    if reference not in measurements:
        raise ValueError("Choose a sphere reference camera in this raw scene")
    centers = {camera: np.asarray(m["center_m"], float) for camera, m in measurements.items()}
    if any(c.shape != (3,) or not np.isfinite(c).all() for c in centers.values()):
        raise ValueError("Invalid sphere center")
    radii = [m["radius_mm"] for m in measurements.values()]
    if not np.isfinite(radii).all() or min(radii) <= 0:
        raise ValueError("Invalid sphere radius")
    if max(radii) - min(radii) > max_radius_difference_mm:
        raise ValueError(
            "Fitted ball sizes disagree across cameras; inspect the selections or supply a measured radius"
        )
    offsets = {camera: (centers[reference] - center).tolist() for camera, center in centers.items()}
    if any(np.linalg.norm(delta) * 1000 > max_shift_mm for delta in offsets.values()):
        raise ValueError(
            f"Sphere translation exceeds {max_shift_mm:g} mm; inspect the ROI and camera calibration"
        )
    return dict(
        method="sphere_translation_v1",
        reference_camera_id=reference,
        offsets_m=offsets,
        measurements=measurements,
        max_shift_mm=float(max_shift_mm),
        rotation_applied=False,
        scale_applied=False,
        physical_accuracy_verified=False,
        validation_scope="One sphere center constrains translation only; zero fitted-center residual is by construction",
    )


def align_sphere(raw, step, mask, progress, cache, source_key):
    if step["source_scene_id"] != raw.manifest["scene_id"]:
        raise ValueError(
            "Ball selections belong to another capture; select the ball in this raw scene"
        )
    if len(raw.views) < 2:
        raise ValueError("Sphere alignment needs at least two camera views")
    key = (id(raw.manifest), json.dumps([step, source_key], sort_keys=True))
    if cache.get("key") != key:
        measured = {}
        for index, view in enumerate(raw.views):
            progress.check()
            camera = view["entry"]["camera_id"]
            box = step["boxes"].get(camera)
            if not box:
                raise ValueError(f"Select the ball in camera {camera} before enabling alignment")
            progress.log(f"Fitting the visible sphere in camera {camera}…")
            uv = view["arrays"]["color_pixels_xy"]
            start = view["entry"]["raw_offset"]
            end = start + len(uv)
            selection = dict(method="rgb_silhouette_v1")
            if step.get("selection", "rgb") == "native_surface":
                from .native_sphere import native_ball_rows

                pose = json.loads(Path(
                    view["entry"]["calibration"]).read_text(encoding="utf-8"))
                xy = view["arrays"]["depth_pixels_xy"]
                sdk_uv = view["reference"].color_uv[xy[:, 1], xy[:, 0]]
                rows, selection = native_ball_rows(
                    raw.points[start:end], xy, sdk_uv, box, pose["t"], mask[start:end],
                    step["inset_px"], step["radius_mm"] or step["max_radius_mm"],
                )
                fit_pixels = xy
            else:
                region = ball_mask(view["reference"].rgb, box, step["green_only"], step["inset_px"])
                h, w = region.shape
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                candidates = np.zeros(len(uv), bool)
                candidates[inside] = region[uv[inside, 1], uv[inside, 0]]
                candidates &= mask[start:end] & view["arrays"]["has_color"]
                rows = np.flatnonzero(candidates)
                fit_pixels = uv
            if len(rows) > 4000:
                rows = rows[np.linspace(0, len(rows) - 1, 4000, dtype=int)]
            fit = fit_sphere(raw.points[start + rows], fit_pixels[rows], step)
            fit["source_rows"] = rows[fit.pop("inlier_rows")].tolist()
            fit["rgb_box"] = box
            fit["selection"] = selection
            measured[camera] = fit
        report = solve_translations(
            measured,
            step["reference_camera_id"],
            step["max_shift_mm"],
            step["max_radius_difference_mm"],
        )
        cache.clear()
        cache.update(key=key, report=report)
    report = dict(cache["report"])
    report["view_offsets_m"] = [report["offsets_m"][v["entry"]["camera_id"]] for v in raw.views]
    aligned = copy(raw)
    aligned.points = raw.points + np.asarray(report["view_offsets_m"], np.float32)[raw.source_view]
    return aligned, report
