"""Measured multi-pose calibration of one Kinect v1; board poses are independent."""

from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.optimize import least_squares

from .grid_alignment import detect_grid
from .quality import assess, QualityConfig
from .storage import load_frame
from .sensor_geometry import depth_xyz_m, rgb_ray_native, validate_geometry


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid_object_points(spacing_m=0.057):
    return np.array([[x * spacing_m, y * spacing_m, 0]
                     for y in range(3) for x in range(3)], np.float32)


def _subpixel_squares(rgb, seeds):
    """Use diagonal intersections of measured black-square corners."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    seeds = np.asarray(seeds)
    lo = np.maximum(0, np.floor(seeds.min(axis=0) - 15).astype(int))
    hi = np.minimum(gray.shape[::-1], np.ceil(seeds.max(axis=0) + 16).astype(int))
    threshold, _ = cv2.threshold(gray[lo[1]:hi[1], lo[0]:hi[0]], 0, 255,
                                  cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    boundaries = []
    for seed in seeds:
        possibilities = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 35 < area < 4000 or cv2.pointPolygonTest(contour, tuple(map(float, seed)), False) < 0:
                continue
            corners = None
            for fraction in (0.025, 0.04, 0.06):
                polygon = cv2.approxPolyDP(contour, fraction * cv2.arcLength(contour, True), True)
                if len(polygon) == 4 and cv2.isContourConvex(polygon):
                    corners = polygon.astype(np.float32)
                    break
            if corners is None:
                continue
            refined = cv2.cornerSubPix(gray, corners.copy(), (2, 2), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.005))
            if (np.max(np.linalg.norm(refined - corners, axis=2)) > 2.0
                    or cv2.contourArea(refined) < 0.65 * cv2.contourArea(corners)):
                refined = corners
            p = refined[:, 0].astype(float)
            try:
                ab = np.linalg.solve(np.column_stack((p[2] - p[0], -(p[3] - p[1]))), p[1] - p[0])
            except np.linalg.LinAlgError:
                continue
            if np.all((ab > 0) & (ab < 1)):
                possibilities.append((area, p[0] + ab[0] * (p[2] - p[0]), p))
        if not possibilities:
            raise ValueError("A calibration square has no isolated four-corner boundary")
        _, center, boundary = min(possibilities, key=lambda value: value[0])
        output.append(center)
        boundaries.append(boundary)
    return np.asarray(output), np.asarray(boundaries)


def subpixel_centers(rgb, seeds):
    return _subpixel_squares(rgb, seeds)[0]


def _edge_intersections(rgb, boundaries, max_outlier_fraction=0.):
    """Intersect straight image edges, avoiding rounded contour-corner bias."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32),
                            (0, 0), .7)
    output = []
    offsets = np.linspace(-4, 4, 65)
    for boundary in boundaries:
        lines = []
        for start, end in zip(boundary, np.roll(boundary, -1, axis=0)):
            length = np.linalg.norm(end - start)
            if length < 8:
                raise ValueError('Black-square edges are too short for subpixel line fitting')
            tangent = (end - start) / length
            normal = np.array([-tangent[1], tangent[0]])
            along = np.linspace(.2 * length, .8 * length, max(10, int(length * .6)))
            positions = start + along[:, None, None] * tangent + offsets[None, :, None] * normal
            intensity = cv2.remap(gray, positions[:, :, 0].astype(np.float32),
                                  positions[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
            left = np.median(intensity[:, :6], axis=1)
            right = np.median(intensity[:, -6:], axis=1)
            middle = (left + right) / 2
            locations, distances = [], []
            for j, profile in enumerate(intensity):
                if abs(right[j] - left[j]) < 35:
                    continue
                signed = (profile - middle[j]) * np.sign(right[j] - left[j])
                crossings = np.flatnonzero((signed[:-1] <= 0) & (signed[1:] > 0))
                if not len(crossings):
                    continue
                k = min(crossings, key=lambda value: abs(offsets[value]))
                fraction = -signed[k] / (signed[k + 1] - signed[k])
                locations.append(offsets[k] + fraction * (offsets[k + 1] - offsets[k]))
                distances.append(along[j])
            if len(locations) < 8:
                raise ValueError('Black-square edge contrast is insufficient')
            location = np.asarray(locations)
            design = np.column_stack((distances, np.ones(len(locations))))
            coefficients = np.linalg.lstsq(design, location, rcond=None)[0]
            if max_outlier_fraction:
                robust = least_squares(lambda value: design @ value - location, coefficients,
                                        loss='soft_l1', f_scale=.2, max_nfev=50)
                good = abs(location - design @ robust.x) <= .7
                if good.sum() < max(8, np.ceil((1 - max_outlier_fraction) * len(good))):
                    raise ValueError('Too much of the measured paper edge is obscured')
                design, location = design[good], location[good]
                coefficients = np.linalg.lstsq(design, location, rcond=None)[0]
            slope, intercept = coefficients
            residual = location - design @ [slope, intercept]
            if np.percentile(abs(residual), 95) > .7:
                raise ValueError('A printed square edge is not sufficiently straight')
            lines.append((start + normal * intercept, tangent + normal * slope))
        corners = []
        for i in range(4):
            first, direction = lines[i - 1]
            second, other = lines[i]
            try:
                amount = np.linalg.solve(np.column_stack((direction, -other)), second - first)[0]
            except np.linalg.LinAlgError as error:
                raise ValueError('Adjacent square edges are parallel') from error
            corners.append(first + amount * direction)
        corners = np.asarray(corners)
        if np.max(np.linalg.norm(corners - boundary, axis=1)) > 4:
            raise ValueError('Square edge intersections are too far from their measured boundaries')
        output.append(corners)
    return np.asarray(output)


def add_square_corners(view, square_size_m):
    """Add metric corner measurements to an accepted pose, using its saved frames.

    The physical black squares must be square. Their measured side is independent
    of the already measured center spacing; no dimensions are inferred from RGB.
    """
    spacing = view['spacing_m']
    if not 0.005 < square_size_m < spacing * 0.9:
        raise ValueError('Measure the black square side; it must be smaller than the center spacing')
    centers = np.asarray(view['rgb_pixels_xy'], float)
    objects = grid_object_points(spacing).astype(float)
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * square_size_m / 2
    corner_objects = objects[:, None, :].repeat(4, axis=1)
    corner_objects[:, :, :2] += offsets
    homography, _ = cv2.findHomography(objects[:, :2], centers)
    predicted = cv2.perspectiveTransform(corner_objects[:, :, :2].reshape(1, -1, 2),
                                        homography)[0].reshape(9, 4, 2)
    paths = [f['path'] for f in view['source_frames']]
    if view.get('rgb_only'):
        paths = [view.get('rgb_reference_frame', paths[len(paths) // 2])]
    observations = []
    for path in paths:
        if file_digest(path) != next(f['sha256'] for f in view['source_frames'] if f['path'] == path):
            raise ValueError('A calibration source frame changed')
        frame = load_frame(path)
        _, boundaries = _subpixel_squares(frame.rgb, centers)
        boundaries = _edge_intersections(frame.rgb, boundaries)
        ordered = []
        for expected, measured in zip(predicted, boundaries):
            rows, columns = linear_sum_assignment(np.linalg.norm(expected[:, None] - measured[None], axis=2))
            ordered.append(measured[columns[np.argsort(rows)]])
        observations.append(ordered)
    observations = np.asarray(observations)
    median = np.median(observations, axis=0)
    motion = float(np.max(np.linalg.norm(observations - median, axis=3)))
    if motion > 1.5:
        raise ValueError(f'Square corners moved during the burst ({motion:.2f} pixels)')
    # A blurred, tiny black patch can have a stable center while its detected
    # boundary shrinks. Do not turn those biased boundaries into extra evidence.
    unwarped = cv2.perspectiveTransform(median.reshape(1, -1, 2),
                                       np.linalg.inv(homography))[0].reshape(9, 4, 2)
    sides = np.linalg.norm(unwarped - np.roll(unwarped, 1, axis=1), axis=2)
    median_error = float(np.max(abs(np.median(sides, axis=0) - square_size_m)))
    p95_error = float(np.percentile(abs(sides - square_size_m), 95))
    passed = median_error <= square_size_m * .05 and p95_error <= square_size_m * .10
    return dict(view, rgb_calibration_object_points_m=corner_objects.reshape(-1, 3).tolist(),
                rgb_calibration_pixels_xy=median.reshape(-1, 2).tolist(),
                square_size_m=float(square_size_m), rgb_corner_motion_max_px=motion,
                rgb_corner_checks_passed=bool(passed),
                rgb_corner_side_median_error_mm=median_error * 1000,
                rgb_corner_side_p95_error_mm=p95_error * 1000,
                rgb_corner_method='measured_black_square_edge_intersections_v2')


def _rgb_correspondences(view):
    if view.get('rgb_corner_checks_passed'):
        return (np.asarray(view['rgb_calibration_object_points_m'], np.float32),
                np.asarray(view['rgb_calibration_pixels_xy'], np.float32))
    return grid_object_points(view['spacing_m']), np.asarray(view['rgb_pixels_xy'], np.float32)


def observe_capture(capture, exclude_rgb_box=None, spacing_m=0.057, max_samples=600,
                    roi_rgb_box=None):
    """Record native measurements, never assume two boards share a normal/height."""
    reference_path = Path(capture["frame"])
    reference = load_frame(reference_path)
    if reference.metadata.get("backend") != "libfreenect":
        raise ValueError("Sensor geometry calibration currently supports libfreenect Kinect v1 only")
    detection = reference.rgb.copy()
    if roi_rgb_box is not None:
        x0, y0, x1, y1 = map(int, roi_rgb_box)
        detection[:] = 255
        detection[y0:y1, x0:x1] = reference.rgb[y0:y1, x0:x1]
    if exclude_rgb_box is not None:
        x0, y0, x1, y1 = map(int, exclude_rgb_box)
        detection[y0:y1, x0:x1] = 255
    seeds = np.asarray(detect_grid(detection, calibration=True))
    paths = sorted(reference_path.parent.parent.glob("pair_*/frame.npz"),
                   key=lambda p: int(p.parent.name.split("_")[-1]))
    frames = [load_frame(path) for path in paths]
    if len(frames) < 3 or any(f.metadata["sensor_id"] != reference.metadata["sensor_id"]
                              or f.metadata["capture_id"] != reference.metadata["capture_id"] for f in frames):
        raise ValueError("Calibration requires a complete stationary burst from one sensor")
    rgb_only=bool(capture.get('rgb_only'))
    centers = np.stack([subpixel_centers(frame.rgb, seeds) for frame in
                        ([reference] if rgb_only else frames)])
    pixels = np.median(centers, axis=0)
    motion = float(np.max(np.linalg.norm(centers - pixels, axis=2)))
    if motion > 1.5:
        raise ValueError(f"Calibration target moved during its burst ({motion:.2f} pixels)")
    common=dict(camera_id=capture['camera_id'],label=capture['label'],
                sensor_id=reference.metadata['sensor_id'],backend='libfreenect',
                image_size=[640,480],depth_size=[640,480],depth_format='FREENECT_DEPTH_MM',
                spacing_m=float(spacing_m),rgb_pixels_xy=pixels.tolist(),
                factory_depth_intrinsics=reference.metadata['depth_intrinsics'],
                rgb_motion_max_px=None if rgb_only else motion,observation_method='subpixel_local_v1',
                rgb_pose_source='single_reference_image' if rgb_only else 'stationary_burst_median',
                rgb_reference_frame=str(reference_path),
                source_frames=[dict(path=str(path),sha256=file_digest(path)) for path in paths])
    if capture.get('rgb_only'):
        return dict(common,native_uvz_m=[],sdk_color_pixels_xy=[],rgb_only=True)
    geometry = assess(reference, frames, QualityConfig())[1]
    hull = cv2.convexHull(pixels.astype(np.float32))
    roi = np.zeros(reference.rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, hull.astype(np.int32), 1)
    roi = cv2.erode(roi, np.ones((5, 5), np.uint8))
    yy, xx = np.nonzero(geometry)
    uv = reference.color_uv[yy, xx]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
    yy, xx, uv = yy[inside], xx[inside], uv[inside]
    keep = roi[uv[:, 1], uv[:, 0]] > 0
    yy, xx, uv = yy[keep], xx[keep], uv[keep]
    depth = np.stack([f.depth_mm[yy, xx] for f in frames]).astype(float)
    median = np.median(depth, axis=0)
    support = (depth > 800) & (depth < 4000) & (abs(depth - median) <= 5)
    count = support.sum(axis=0)
    average = np.where(support, depth, 0).sum(axis=0) / np.maximum(count, 1)
    spread = np.sqrt(np.where(support, (depth - average) ** 2, 0).sum(axis=0) / np.maximum(count - 1, 1))
    keep = (count >= np.ceil(len(frames) * 0.9)) & (spread <= 3)
    yy, xx, uv, average = yy[keep], xx[keep], uv[keep], average[keep]
    if len(xx) < 100:
        raise ValueError("Too few stable native depth samples on this board pose")
    rows = np.linspace(0, len(xx) - 1, min(max_samples, len(xx)), dtype=int)
    return dict(common,
        native_uvz_m=np.column_stack((xx[rows], yy[rows], average[rows] / 1000)).tolist(),
        sdk_color_pixels_xy=uv[rows].tolist(),
    )


def _rgb_fit(views, radial_terms=0, initial=None):
    objects, pixels = zip(*[_rgb_correspondences(v) for v in views])
    intrinsic = (np.array([[525., 0, 320], [0, 525., 240], [0, 0, 1]])
                 if initial is None else np.array(initial, float).copy())
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    if radial_terms < 2:
        flags |= cv2.CALIB_FIX_K2
    if radial_terms < 1:
        flags |= cv2.CALIB_FIX_K1
    return cv2.calibrateCameraExtended(objects, pixels, (640, 480), intrinsic, np.zeros(5), flags=flags,
                                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9))


def fit_rgb_intrinsics(views, radial_terms=1, cross_validate=True):
    if len(views) < 6:
        raise ValueError("Capture at least six distinct tilted board poses; ten or more are preferred")
    if len({(v["sensor_id"], v["backend"], tuple(v["image_size"])) for v in views}) != 1:
        raise ValueError("RGB calibration cannot mix sensors, backends or image modes")
    result = _rgb_fit(views, radial_terms)
    rms, intrinsic, distortion, rotations, translations, deviations, _, per_view = result
    held = []
    if cross_validate:
        for i, view in enumerate(views):
            train = _rgb_fit(views[:i] + views[i + 1:], radial_terms, intrinsic)
            objects, pixels = _rgb_correspondences(view)
            ok, rvec, tvec = cv2.solvePnP(objects, pixels, train[1], train[2])
            if not ok:
                raise ValueError("Held-out board pose could not be estimated")
            projected = cv2.projectPoints(objects, rvec, tvec,
                                          train[1], train[2])[0][:, 0]
            held.append(float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1)))))
    std = deviations.ravel()[:4]
    warnings = []
    if (max(std[:2] / [intrinsic[0, 0], intrinsic[1, 1]]) > 0.05 or max(std[2:]) > 12
            or not np.isfinite(std).all()):
        warnings.append("Intrinsic parameters remain uncertain; add varied tilts and image positions")
    if not (350 < intrinsic[0, 0] < 800 and 350 < intrinsic[1, 1] < 800
            and 240 < intrinsic[0, 2] < 400 and 160 < intrinsic[1, 2] < 320):
        warnings.append("Estimated intrinsics are outside the supported Kinect v1 range")
    if rms > 0.6 or (held and max(held) > 1.0):
        warnings.append("RGB target reprojection failed validation")
    return dict(
        camera_matrix=intrinsic.tolist(), distortion=distortion.ravel().tolist(),
        radial_terms=int(radial_terms), rms_px=float(rms),
        parameter_std_px=std.tolist(), per_view_rms_px=per_view.ravel().tolist(),
        held_out_pose_rms_px=held, warnings=warnings, numerical_checks_passed=not warnings,
        source_frame_sha256=sorted({f['sha256'] for view in views
                                   for f in view.get('source_frames', [])}),
        board_poses=[dict(label=v["label"], rvec=r.ravel().tolist(), tvec_m=t.ravel().tolist())
                     for v, r, t in zip(views, rotations, translations)],
    )


def fit_depth_geometry(views, rgb, model="rigid", cross_validate=True):
    """Fit native samples to RGB-observed metric planes with independent poses."""
    if not rgb["numerical_checks_passed"]:
        raise ValueError("RGB intrinsics must pass uncertainty and reprojection checks first")
    if model not in ("rigid", "focal", "metric") or len(views) < 6:
        raise ValueError("Use rigid, focal or metric calibration with at least six poses")
    factory = views[0]["factory_depth_intrinsics"]
    base = dict(schema_version=1, kind="kinect_v1_geometry", sensor_id=views[0]["sensor_id"],
                backend="libfreenect", image_size=[640, 480], depth_size=[640, 480],
                depth_format="FREENECT_DEPTH_MM", rgb={k: rgb[k] for k in ("camera_matrix", "distortion")},
                depth=dict(factory, inverse_depth_scale=1.0, inverse_depth_offset=0.0),
                depth_to_rgb_cv=dict(rvec=[0., 0., 0.], tvec_m=[0., 0., 0.]))
    planes = []
    poses={p['label']:p for p in rgb['board_poses']}
    for view in views:
        pose=poses[view['label']]
        rotation = cv2.Rodrigues(np.asarray(pose["rvec"], float))[0]
        normal = rotation[:, 2]
        planes.append((normal, float(normal @ np.asarray(pose["tvec_m"]))))
    xyz = []
    uv = []
    for view in views:
        samples = np.asarray(view["native_uvz_m"])
        p = depth_xyz_m(samples[:, :2], samples[:, 2], base)
        p[:, 1] *= -1
        xyz.append(p)
        uv.append(view["sdk_color_pixels_xy"])
    ok, rvec, tvec = cv2.solvePnP(np.concatenate(xyz), np.concatenate(uv).astype(float),
                                 np.asarray(rgb["camera_matrix"]), np.asarray(rgb["distortion"]))
    if not ok:
        raise ValueError("Could not initialize RGB/depth registration")
    extra = {"rigid": 0, "focal": 1, "metric": 4}[model]
    initial = np.r_[np.zeros(extra), rvec.ravel(), tvec.ravel()]
    lower = np.r_[([-0.15] if model == "focal" else [-0.15, -0.15, -0.07, -0.08] if model == "metric" else []),
                  [-0.2] * 3, [-0.08] * 3]
    upper = np.r_[([0.15] if model == "focal" else [0.15, 0.15, 0.07, 0.08] if model == "metric" else []),
                  [0.2] * 3, [0.08] * 3]
    initial = np.clip(initial, lower + 1e-8, upper - 1e-8)

    def unpack(parameters):
        profile = json.loads(json.dumps(base))
        depth = profile["depth"]
        if model == "focal":
            depth.update(fx=factory["fx"] * np.exp(parameters[0]), fy=factory["fy"] * np.exp(parameters[0]))
        elif model == "metric":
            depth.update(fx=factory["fx"] * np.exp(parameters[0]), fy=factory["fy"] * np.exp(parameters[1]),
                         inverse_depth_scale=float(np.exp(parameters[2])), inverse_depth_offset=float(parameters[3]))
        profile["depth_to_rgb_cv"] = dict(rvec=parameters[extra:extra + 3].tolist(),
                                           tvec_m=parameters[extra + 3:].tolist())
        return profile

    def residual(parameters, indices):
        profile = unpack(parameters)
        rotation = cv2.Rodrigues(parameters[extra:extra + 3])[0]
        translation = parameters[extra + 3:]
        result = []
        for i in indices:
            samples = np.asarray(views[i]["native_uvz_m"])
            points = depth_xyz_m(samples[:, :2], samples[:, 2], profile)
            points[:, 1] *= -1
            n, offset = planes[i]
            result.append(((points @ rotation.T + translation) @ n - offset) * 1000)
        return np.concatenate(result)

    def solve(indices, start):
        return least_squares(residual, start, args=(indices,), bounds=(lower, upper),
                             loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=300)

    fit = solve(list(range(len(views))), initial)
    if not fit.success:
        raise ValueError("Sensor geometry optimization did not converge")
    held = []
    if cross_validate:
        for i in range(len(views)):
            trial = solve([j for j in range(len(views)) if j != i], fit.x)
            held.append(float(np.sqrt(np.mean(residual(trial.x, [i]) ** 2))))
    jac = fit.jac / np.maximum(np.linalg.norm(fit.jac, axis=0), 1e-12)
    condition = float(np.linalg.cond(jac))
    rms = float(np.sqrt(np.mean(residual(fit.x, list(range(len(views)))) ** 2)))
    warnings = []
    if condition > 1e5:
        warnings.append("Depth parameters are weakly constrained; add board orientations and ranges")
    if np.any(np.minimum(fit.x - lower, upper - fit.x) < 1e-5):
        warnings.append("A sensor parameter reached its allowed bound")
    if rms > 3 or (held and max(held) > 5):
        warnings.append("Depth planes failed independent-pose validation")
    profile = unpack(fit.x)
    profile.update(fit=dict(model=model, train_plane_rms_mm=rms, held_out_pose_rms_mm=held,
                            normalized_jacobian_condition=condition, warnings=warnings,
                            numerical_checks_passed=not warnings),
                   physical_accuracy_verified=False,
                   source_observation_sha256=hashlib.sha256(json.dumps(views, sort_keys=True).encode()).hexdigest(),
                   validated_for_activation=False)
    profile["rgb_validation"]={k:rgb[k] for k in ("rms_px","parameter_std_px",
                                                   "held_out_pose_rms_px","numerical_checks_passed")}
    profile["training_frame_sha256"]=sorted(set(rgb.get('source_frame_sha256', [])) |
                                            {f["sha256"] for view in views
                                             for f in view.get("source_frames",[])})
    samples=np.concatenate([view["native_uvz_m"] for view in views])
    profile["measured_domain"]=dict(native_pixels_min=samples[:,:2].min(axis=0).tolist(),
                                      native_pixels_max=samples[:,:2].max(axis=0).tolist(),
                                      native_range_m=[float(samples[:,2].min()),float(samples[:,2].max())])
    return profile


def measured_board_centers(view, profile):
    """Intersect continuous RGB rays with an independently measured depth plane."""
    validate_geometry(profile,view["sensor_id"],view["backend"])
    samples=np.asarray(view["native_uvz_m"])
    points=depth_xyz_m(samples[:,:2],samples[:,2],profile)
    center=points.mean(axis=0)
    _,_,vt=np.linalg.svd(points-center,full_matrices=False)
    normal=vt[-1]
    residual=abs((points-center)@normal)
    if np.percentile(residual,95)>.006:
        raise ValueError('The measured board is not planar within 6 mm')
    result=[]
    for pixel in view["rgb_pixels_xy"]:
        origin,ray=rgb_ray_native(pixel,profile)
        denominator=normal@ray
        if abs(denominator)<1e-8:
            raise ValueError('RGB ray is parallel to the measured board')
        result.append(origin+ray*((normal@(center-origin))/denominator))
    return np.asarray(result)


def validate_device_geometry(profile, views):
    """Unseen capture validation; never silently activate a training-only fit."""
    if len(views)<2:
        raise ValueError('Validate on at least two independently captured board poses')
    training=set(profile.get('training_frame_sha256',[]))
    if not training or any(not view.get('source_frames') for view in views):
        raise ValueError('Independent validation requires training and validation frame provenance')
    if any(f['sha256'] in training for view in views for f in view.get('source_frames',[])):
        raise ValueError('Validation frames must be independent of the calibration fit')
    rows=[]
    for view in views:
        validate_geometry(profile,view['sensor_id'],view['backend'])
        samples=np.asarray(view['native_uvz_m'])
        if (samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 100
                or not np.isfinite(samples).all() or np.any(samples[:, 2] <= 0)):
            raise ValueError('Independent validation needs measured native board samples')
        points=depth_xyz_m(samples[:,:2],samples[:,2],profile)
        points[:,1]*=-1
        transform=profile['depth_to_rgb_cv']
        rotation=cv2.Rodrigues(np.asarray(transform['rvec'],float))[0]
        rgb=profile['rgb']
        objects,pixels=_rgb_correspondences(view)
        success,rvec,tvec=cv2.solvePnP(objects,pixels,
                                       np.asarray(rgb['camera_matrix']),np.asarray(rgb['distortion']))
        if not success:
            raise ValueError('Could not locate the validation board in RGB')
        normal=cv2.Rodrigues(rvec)[0][:,2]
        errors=((points@rotation.T+transform['tvec_m'])@normal-float(normal@tvec.ravel()))*1000
        measured=measured_board_centers(view,profile).reshape(3,3,3)
        spacing=np.r_[np.linalg.norm(np.diff(measured,axis=0),axis=2).ravel(),
                      np.linalg.norm(np.diff(measured,axis=1),axis=2).ravel()]
        rows.append(dict(label=view['label'],plane_rms_mm=float(np.sqrt(np.mean(errors**2))),
                         plane_p95_mm=float(np.percentile(abs(errors),95)),
                         spacing_max_error_mm=float(max(abs(spacing-view['spacing_m']))*1000)))
    passed=bool(profile['fit']['numerical_checks_passed']
                and profile.get('rgb_validation',{}).get('numerical_checks_passed')
                and all(row['plane_rms_mm']<3.5 and row['plane_p95_mm']<6
                        and row['spacing_max_error_mm']<4 for row in rows))
    return dict(numerical_checks_passed=passed,views=rows,physical_accuracy_verified=False)
