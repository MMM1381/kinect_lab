"""Select measured ball surfaces on the native depth raster."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def support_plane(points_m, camera_origin_m, threshold_m=0.003, foreground_m=None,
                  max_height_m=0.105):
    """Deterministic robust plane; an unrelated sparse patch is not support."""
    points = np.asarray(points_m, float)
    if len(points) < 80 or not np.isfinite(points).all():
        raise ValueError("Native ball selection needs a visible flat support around the ball")
    sample = points[np.linspace(0, len(points) - 1, min(len(points), 1800), dtype=int)]
    rng = np.random.default_rng(0)
    triples = sample[rng.integers(0, len(sample), size=(384, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-5
    if not usable.any():
        raise ValueError("The visible ball support does not span a plane")
    normals = normals[usable] / lengths[usable, None]
    offsets = np.einsum("ij,ij->i", normals, triples[usable, 0])
    if foreground_m is not None:
        direction = np.asarray(camera_origin_m) - sample.mean(axis=0)
        direction /= np.linalg.norm(direction)
        sign = np.where(normals @ direction >= 0, 1.0, -1.0)
        normals *= sign[:, None]
        offsets *= sign
        height = normals @ np.asarray(foreground_m) - offsets
        possible = ((height > threshold_m) & (height < max_height_m)
                    & (normals @ direction > 0.25))
        normals, offsets = normals[possible], offsets[possible]
        if not len(normals):
            raise ValueError("No native ball surface with a flat support below it")
    distances = abs(sample @ normals.T - offsets)
    best = np.argmax((distances < threshold_m).sum(axis=0))
    keep = distances[:, best] < threshold_m
    if keep.mean() < (0.2 if foreground_m is not None else 0.55) or keep.sum() < 80:
        raise ValueError("No dominant flat support around the ball; use RGB selection or clear its surroundings")
    for _ in range(3):
        center = sample[keep].mean(axis=0)
        _, singular, vt = np.linalg.svd(sample[keep] - center, full_matrices=False)
        if singular[1] / np.sqrt(keep.sum()) < 0.008:
            raise ValueError("The ball support is too narrow to determine its plane")
        normal = vt[-1]
        keep = abs((sample - center) @ normal) < threshold_m
        if keep.sum() < 80:
            raise ValueError("Insufficient consistent ball support")
    if normal @ (np.asarray(camera_origin_m) - center) < 0:
        normal = -normal
    rms = float(np.sqrt(np.mean(((sample[keep] - center) @ normal) ** 2)))
    return center, normal, dict(
        support_samples=int(keep.sum()),
        support_fraction=float(keep.mean()),
        plane_rms_mm=rms * 1000,
        plane_center_m=center.tolist(),
        plane_normal=normal.tolist(),
    )


def native_ball_rows(points_m, depth_pixels_xy, sdk_color_uv, rgb_box, camera_origin_m,
                     geometry_mask, inset_px=2, max_radius_mm=50):
    """RGB locates a search area; color never decides which cap pixels to fit.

    Inputs are measured (optionally temporally fused) source rows. Selection does
    not manufacture points, close depth holes, or use a fitted sphere residual.
    """
    points = np.asarray(points_m)
    xy = np.asarray(depth_pixels_xy)
    uv = np.asarray(sdk_color_uv)
    valid = np.asarray(geometry_mask, bool)
    box = np.asarray(rgb_box, float)
    if (points.ndim != 2 or points.shape[1] != 3 or xy.shape != (len(points), 2)
            or valid.shape != (len(points),) or uv.shape != xy.shape
            or not np.issubdtype(xy.dtype, np.integer)
            or box.shape != (4,) or not np.isfinite(box).all()
            or np.any(box[:2] < 0) or np.any(box[2:] <= box[:2])):
        raise ValueError("Invalid native ball search inputs")
    valid = valid & np.isfinite(points).all(axis=1)
    coarse = valid & (uv[:, 0] >= box[0]) & (uv[:, 0] < box[2])
    coarse &= (uv[:, 1] >= box[1]) & (uv[:, 1] < box[3])
    if coarse.sum() < 30:
        raise ValueError("The ball box has insufficient measured native depth")
    center_px = np.median(xy[coarse], axis=0)
    extent = np.percentile(xy[coarse], 98, axis=0) - np.percentile(xy[coarse], 2, axis=0)
    radius_px = max(5.0, float(max(extent)) / 2)
    box_center = (box[:2] + box[2:]) / 2
    box_radius = (box[2:] - box[:2]) * 0.2
    center_samples = valid & np.all(abs(uv - box_center) <= box_radius, axis=1)
    if center_samples.sum() < 5:
        raise ValueError("The center of the ball box has insufficient native depth")
    foreground = np.median(points[center_samples], axis=0)
    distance_px = np.linalg.norm(xy - center_px, axis=1)
    ring = valid & (distance_px > 1.35 * radius_px) & (distance_px < 2.5 * radius_px)
    plane_center, normal, report = support_plane(
        points[ring], camera_origin_m, foreground_m=foreground,
        max_height_m=2 * max_radius_mm / 1000 + 0.005,
    )
    height = (points - plane_center) @ normal
    minimum = max(0.004, 2.5 * report["plane_rms_mm"] / 1000)
    candidate = valid & (distance_px < 2.5 * radius_px)
    candidate &= (height > minimum) & (height < 2 * max_radius_mm / 1000 + minimum)
    # Image adjacency alone can connect a ball to a background edge. A visible
    # point on this object cannot be farther than its maximum diameter from
    # another observed point near the center of its search box.
    locality_m = 2 * max_radius_mm / 1000 + .005
    candidate &= np.linalg.norm(points - foreground, axis=1) <= locality_m
    direction = foreground - np.asarray(camera_origin_m)
    direction /= np.linalg.norm(direction)
    cap_depth = (points - foreground) @ direction
    candidate &= (cap_depth >= -.005) & (cap_depth <= max_radius_mm / 1000 + .005)
    lo = np.maximum(0, np.floor(center_px - 2.6 * radius_px).astype(int))
    hi = np.ceil(center_px + 2.6 * radius_px).astype(int) + 1
    width, height_px = hi - lo
    if width * height_px > 1000000:
        raise ValueError("The native ball search is too large; tighten the ball box")
    raster = np.zeros((height_px, width), np.uint8)
    local = xy - lo
    source_rows = np.flatnonzero(candidate)
    if not len(source_rows):
        raise ValueError('No native ball surface found above its support')
    indices = np.full(raster.shape, -1, np.int32)
    indices[local[candidate, 1], local[candidate, 0]] = np.arange(len(source_rows))
    pairs = []
    for first, second in ((indices[:-1], indices[1:]),
                          (indices[:, :-1], indices[:, 1:]),
                          (indices[:-1, :-1], indices[1:, 1:]),
                          (indices[:-1, 1:], indices[1:, :-1])):
        usable = (first >= 0) & (second >= 0)
        pairs.append(np.column_stack((first[usable], second[usable])))
    pairs = np.concatenate(pairs)
    distances = np.linalg.norm(points[source_rows[pairs[:, 0]]] - points[source_rows[pairs[:, 1]]], axis=1)
    max_step_m = max(.004, 3 * float(np.median(distances))) if len(distances) else .004
    pairs = pairs[distances <= max_step_m]
    graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(source_rows), len(source_rows))).tocsr()
    count, labels = connected_components(graph, directed=False)
    areas = np.bincount(labels)
    centroids = np.column_stack([np.bincount(labels, weights=xy[source_rows, axis]) / areas
                                 for axis in (0, 1)])
    possibilities = []
    for label in np.flatnonzero(areas >= 30):
        area = areas[label]
        centroid = centroids[label]
        delta = np.linalg.norm(centroid - center_px)
        if area >= 30 and delta < 1.2 * radius_px:
            possibilities.append((delta, -int(area), label))
    if not possibilities:
        raise ValueError("No native ball surface found above its support; check the box and support")
    possibilities.sort()
    if len(possibilities) > 1 and possibilities[1][0] < possibilities[0][0] + 0.4 * radius_px:
        raise ValueError("Several raised objects overlap the ball search; tighten the box or separate them")
    chosen_rows = source_rows[labels == possibilities[0][2]]
    selected = np.zeros_like(raster, bool)
    selected[local[chosen_rows, 1], local[chosen_rows, 0]] = True
    if (selected[0].any() or selected[-1].any() or selected[:, 0].any()
            or selected[:, -1].any() or selected.sum() > 5 * radius_px**2):
        raise ValueError("The native search does not isolate a ball; inspect its support and surroundings")
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    footprint = np.zeros_like(raster)
    cv2.drawContours(footprint, contours, -1, 1, -1)
    if inset_px:
        footprint = cv2.erode(footprint, np.ones((2 * int(inset_px) + 1,) * 2, np.uint8))
    rows = chosen_rows[footprint[local[chosen_rows, 1], local[chosen_rows, 0]] > 0]
    report.update(method="native_surface_v1", samples=len(rows), inset_native_px=int(inset_px),
                  minimum_height_mm=minimum * 1000, maximum_surface_distance_mm=locality_m * 1000,
                  connectivity_max_step_mm=max_step_m * 1000,
                  rgb_used_for="coarse search only")
    return rows, report


def connected_ball_rows(points_m, depth_pixels_xy, sdk_color_uv, rgb_box,
                        camera_origin_m, geometry_mask, radius_mm):
    """Select a connected front cap without assuming one surrounding plane.

    The box locates the ball through the SDK RGB mapping. Connectivity and the
    two-pixel inset use the native depth grid; no points are synthesized and no
    fitted-sphere residual is used to choose the cap.
    """
    points = np.asarray(points_m)
    xy = np.asarray(depth_pixels_xy)
    uv = np.asarray(sdk_color_uv)
    valid = np.asarray(geometry_mask, bool)
    box = np.asarray(rgb_box, float)
    origin = np.asarray(camera_origin_m, float)
    if (points.ndim != 2 or points.shape[1] != 3 or xy.shape != (len(points), 2)
            or uv.shape != xy.shape or valid.shape != (len(points),)
            or not np.issubdtype(xy.dtype, np.integer) or np.any(xy < 0)
            or box.shape != (4,) or not np.isfinite(box).all()
            or np.any(box[:2] < 0) or np.any(box[2:] <= box[:2])
            or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(radius_mm) or radius_mm <= 0):
        raise ValueError('Invalid connected ball search inputs')
    radius_m = radius_mm / 1000
    valid = valid & np.isfinite(points).all(axis=1) & np.isfinite(uv).all(axis=1)
    core = valid & np.all(abs(uv - (box[:2] + box[2:]) / 2)
                          <= (box[2:] - box[:2]) * .2, axis=1)
    if core.sum() < 5:
        raise ValueError('Central native ball samples are missing')
    foreground = np.median(points[core], axis=0)
    direction = foreground - origin
    distance_m = np.linalg.norm(direction)
    if not np.isfinite(distance_m) or distance_m < 1e-6:
        raise ValueError('Ball depth is too close to the camera origin')
    direction /= distance_m
    projected = (points - foreground) @ direction
    candidate = valid & np.all(uv >= box[:2] - 2, axis=1) & np.all(uv < box[2:] + 2, axis=1)
    candidate &= np.linalg.norm(points - foreground, axis=1) <= 2 * radius_m + .005
    candidate &= (projected >= -.005) & (projected <= .4 * radius_m)
    rows = np.flatnonzero(candidate)
    if len(rows) < 80:
        raise ValueError('Fewer than 80 reliable candidate cap samples')
    lo, hi = xy[rows].min(axis=0) - 3, xy[rows].max(axis=0) + 4
    if np.prod(hi - lo) > 1000000:
        raise ValueError('The native ball search is too large; tighten the ball box')
    local = xy - lo
    indices = np.full(tuple((hi - lo)[::-1]), -1, np.int32)
    indices[local[rows, 1], local[rows, 0]] = np.arange(len(rows))
    pairs = []
    for first, second in ((indices[:-1], indices[1:]),
                          (indices[:, :-1], indices[:, 1:]),
                          (indices[:-1, :-1], indices[1:, 1:]),
                          (indices[:-1, 1:], indices[1:, :-1])):
        keep = (first >= 0) & (second >= 0)
        pairs.append(np.column_stack((first[keep], second[keep])))
    pairs = np.concatenate(pairs)
    distances = np.linalg.norm(points[rows[pairs[:, 0]]] - points[rows[pairs[:, 1]]], axis=1)
    max_step_m = max(.004, 3 * float(np.median(distances))) if len(distances) else .004
    pairs = pairs[distances <= max_step_m]
    graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(rows), len(rows))).tocsr()
    _, labels = connected_components(graph, directed=False)
    areas = np.bincount(labels)
    votes = np.bincount(labels, weights=core[rows])
    possible = np.flatnonzero((areas >= 80) & (votes >= 5))
    if not len(possible):
        raise ValueError('No connected front cap reaches the central ball samples')
    selected = rows[labels == possible[np.argmax(votes[possible])]]
    footprint = np.zeros_like(indices, np.uint8)
    footprint[local[selected, 1], local[selected, 0]] = 1
    contours, _ = cv2.findContours(footprint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(footprint)
    cv2.drawContours(filled, contours, -1, 1, -1)
    filled = cv2.erode(filled, np.ones((5, 5), np.uint8))
    selected = selected[filled[local[selected, 1], local[selected, 0]] > 0]
    return selected, dict(method='native_connected_front_cap_v1', support_plane_used=False,
                          depth_fraction=.4, inset_native_px=2, samples=len(selected),
                          connectivity_max_step_mm=max_step_m * 1000,
                          foreground_m=foreground.tolist(), rgb_used_for='coarse search only')
