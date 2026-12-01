"""Deterministic recipes over immutable measurements, with explicit derived-point parents."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .acquisition import Progress
from .quality import dilate
from .fusion import overlap_report
from .shared_coordinates import validate_handedness

PROCESSING_VERSION = 2
ORDER = (
    "depth",
    "temporal",
    "edges",
    "registration",
    "temporal_fusion",
    "grid_alignment",
    "sphere_alignment",
    "multi_ball_alignment",
    "object_id",
    "color",
    "box",
    "polygon",
    "plane",
    "object_selection",
    "voxel",
    "upsample",
    "outliers",
)


def default_recipe(mode="balanced", multi_view=True):
    recipe = dict(
        version=1,
        spatial_frame_id=None,
        shared_frame_handedness='right',
        steps={
            "object_id": dict(enabled=False, object_id=None),
            "object_selection": dict(enabled=False, prompt="", dino_variant="tiny", sam_variant="b",
                                     source_scene_id=None, boxes={}),
            "multi_ball_alignment": dict(
                enabled=False, source_scene_id=None, reference_camera_id="",
                circumference_mm=210.0, boxes={},
                dino_variant="tiny", sam_variant="b",
            ),
            "depth": dict(enabled=True, min_m=0.8, max_m=4.0),
            "temporal": dict(enabled=True, method="balanced", tolerance_mm=10.0, fraction=0.9),
            "edges": dict(enabled=True, jump_mm=20.0, margin_px=1),
            "registration": dict(enabled=True, margin_px=1, colored_only=True),
            "temporal_fusion": dict(
                enabled=False,
                method="robust_mean",
                fraction=0.9,
                min_samples=3,
                sigma=3.0,
                floor_mm=5.0,
                max_std_mm=3.0,
                reject_multimodal=True,
                surface_gap_mm=15.0,
                minority_fraction=0.15,
                color_motion_px=1.5,
            ),
            "sphere_alignment": dict(
                enabled=False,
                selection="native_surface",
                source_scene_id=None,
                reference_camera_id="",
                boxes={},
                green_only=True,
                inset_px=2,
                min_points=80,
                radius_mm=0.0,
                min_radius_mm=20.0,
                max_radius_mm=50.0,
                robust_scale_mm=1.5,
                max_rms_mm=2.0,
                max_center_shift_mm=5.0,
                max_condition=100.0,
                max_shift_mm=30.0,
                max_radius_difference_mm=5.0,
            ),
            "grid_alignment": dict(
                enabled=False,
                mode="translation",
                matching="shared_frame",
                max_rotation_deg=5.0,
                source_scene_id=None,
                reference_camera_id="",
                pixels={},
                max_shift_mm=30.0,
                max_residual_mm=5.0,
            ),
            "color": dict(
                enabled=False,
                method="picked",
                rgb=[128, 128, 128],
                tolerance=20.0,
                hue_min=0.0,
                hue_max=360.0,
                saturation_min=0.0,
                saturation_max=1.0,
                value_min=0.0,
                value_max=1.0,
                invert=False,
            ),
            "box": dict(enabled=False, min_m=[-1.0, -1.0, -1.0], max_m=[1.0, 1.0, 1.0]),
            "polygon": dict(
                enabled=False, plane="xy", vertices=[], min_m=-1.0, max_m=1.0, invert=False
            ),
            "plane": dict(
                enabled=False,
                mode="dominant",
                axis="z",
                axis_sign=1,
                points=[],
                tolerance_mm=5.0,
                angle_deg=20.0,
                min_fraction=0.15,
                remove_negative=False,
            ),
            "outliers": dict(
                enabled=False,
                method="statistical",
                radius_mm=10.0,
                min_neighbors=5,
                neighbors=50,
                std_ratio=1.0,
            ),
            "voxel": dict(enabled=bool(multi_view), size_mm=3.0),
            "upsample": dict(
                enabled=False,
                spacing_mm=2.0,
                max_edge_mm=15.0,
                depth_jump_mm=10.0,
                planarity_mm=3.0,
                angle_deg=25.0,
                max_added=250000,
            ),
        },
    )
    if mode == "conservative":
        recipe["steps"]["temporal"]["method"] = "conservative"
        recipe["steps"]["edges"]["margin_px"] = 2
        recipe["steps"]["registration"]["margin_px"] = 2
    elif mode == "raw":
        for step in recipe["steps"].values():
            step["enabled"] = False
    elif mode != "balanced":
        raise ValueError("Unknown built-in recipe")
    return recipe


def recipe_hash(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_recipe(value, frame_id=None):
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or set(value) - {"version", "steps", "spatial_frame_id", "shared_frame_handedness"}
    ):
        raise ValueError("Unsupported processing recipe version or fields")
    if not isinstance(value.get("steps"), dict) or set(value["steps"]) - set(ORDER):
        raise ValueError("Unknown processing step; update the application to read this recipe")
    result = default_recipe()
    result['shared_frame_handedness'] = validate_handedness(value.get('shared_frame_handedness', 'right'))
    result["spatial_frame_id"] = value.get("spatial_frame_id")
    if result["spatial_frame_id"] is not None and not isinstance(result["spatial_frame_id"], str):
        raise ValueError("Invalid shared-frame identity")
    for name, patch in value["steps"].items():
        if not isinstance(patch, dict) or set(patch) - set(result["steps"][name]):
            raise ValueError(f"Unknown settings in {name}")
        result["steps"][name].update(deepcopy(patch))
        if name == "sphere_alignment" and "selection" not in patch:
            result["steps"][name]["selection"] = "rgb"
    steps = result["steps"]

    def number(value, low, high, label, integer=False):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
            or (integer and int(value) != value)
        ):
            raise ValueError(
                f'{label} must be {"an integer " if integer else ""}between {low} and {high}'
            )

    def vector(value, size, label):
        a = np.asarray(value, float)
        if a.shape != (size,) or not np.isfinite(a).all() or np.max(np.abs(a), initial=0) > 10000:
            raise ValueError(f"{label} requires {size} finite coordinates")
        return a

    for name, s in steps.items():
        if type(s["enabled"]) is not bool:
            raise ValueError(f"{name}: enabled must be true or false")
    obj = steps["object_selection"]
    if not isinstance(obj["prompt"], str) or len(obj["prompt"]) > 300:
        raise ValueError("Object description must be at most 300 characters")
    obj["prompt"] = obj["prompt"].strip()
    from .segmentation.options import validate_models, validate_boxes

    validate_models(obj["dino_variant"], obj["sam_variant"])
    if obj["source_scene_id"] is not None and (
            not isinstance(obj["source_scene_id"], str) or len(obj["source_scene_id"]) > 100):
        raise ValueError("Invalid object-selection source scene")
    if not isinstance(obj["boxes"], dict) or len(obj["boxes"]) > 4:
        raise ValueError("Object boxes must identify at most four camera views")
    for camera, boxes in obj["boxes"].items():
        if not isinstance(camera, str) or not camera or len(camera) > 100:
            raise ValueError("Invalid camera for object boxes")
        validate_boxes(boxes)
    if obj["enabled"] and not obj["prompt"]:
        raise ValueError("Describe the object to keep")
    multi = steps["multi_ball_alignment"]
    validate_models(multi["dino_variant"], multi["sam_variant"])
    multi['sam_variant'] = 'b'
    number(multi["circumference_mm"], 60, 600, "Shared ball circumference")
    if multi["source_scene_id"] is not None and (
        not isinstance(multi["source_scene_id"], str) or len(multi["source_scene_id"]) > 100
    ):
        raise ValueError("Invalid multi-ball source scene")
    if not isinstance(multi["reference_camera_id"], str) or len(multi["reference_camera_id"]) > 100:
        raise ValueError("Choose a multi-ball reference camera")
    if not isinstance(multi["boxes"], dict) or len(multi["boxes"]) > 4:
        raise ValueError("Ball boxes must identify at most four camera views")
    for camera, boxes in multi["boxes"].items():
        if not isinstance(camera, str) or not isinstance(boxes, list) or len(boxes) > 32:
            raise ValueError("Use up to 32 ball boxes per camera")
        for box in boxes:
            a = vector(box, 4, "Ball box")
            if np.any(a < 0) or a[0] >= a[2] or a[1] >= a[3]:
                raise ValueError("Draw a nonempty box around each complete ball")
        if multi["enabled"] and camera == multi['reference_camera_id'] and len(boxes) < 3:
            raise ValueError("Mark at least three balls in the reference camera view")
    if multi["enabled"] and (steps["grid_alignment"]["enabled"] or steps["sphere_alignment"]["enabled"]):
        raise ValueError("Alignment corrections cannot be stacked")
    for s, key in [
        (steps["color"], "invert"),
        (steps["polygon"], "invert"),
        (steps["registration"], "colored_only"),
        (steps["plane"], "remove_negative"),
    ]:
        if type(s[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    number(steps["depth"]["min_m"], 0.1, 9.999, "Minimum depth")
    number(steps["depth"]["max_m"], 0.1, 9.999, "Maximum depth")
    if steps["depth"]["min_m"] >= steps["depth"]["max_m"]:
        raise ValueError("Minimum depth must be below maximum depth")
    t = steps["temporal"]
    if t["method"] not in ("balanced", "conservative"):
        raise ValueError("Unknown temporal method")
    number(t["tolerance_mm"], 0.1, 500, "Temporal tolerance")
    number(t["fraction"], 0.1, 1, "Burst agreement")
    number(steps["edges"]["jump_mm"], 0.1, 2000, "Depth jump")
    for name in ("edges", "registration"):
        number(steps[name]["margin_px"], 0, 12, "Pixel margin", True)
    fusion = steps["temporal_fusion"]
    if fusion["method"] not in ("median", "robust_mean"):
        raise ValueError("Unknown temporal estimator")
    if type(fusion["reject_multimodal"]) is not bool:
        raise ValueError("Temporal surface protection must be true or false")
    number(fusion["fraction"], 0.5, 1, "Temporal support fraction")
    number(fusion["min_samples"], 3, 120, "Minimum temporal samples", True)
    number(fusion["sigma"], 1, 10, "Temporal rejection multiplier")
    number(fusion["floor_mm"], 0.1, 20, "Temporal noise floor at one meter")
    number(fusion["max_std_mm"], 0.1, 50, "Maximum temporal spread")
    number(fusion["surface_gap_mm"], 5, 100, "Separated surface gap")
    number(fusion["minority_fraction"], 0.1, 0.4, "Minimum second-surface fraction")
    number(fusion["color_motion_px"], 0, 8, "Maximum RGB mapping motion")
    sphere = steps["sphere_alignment"]
    if sphere["selection"] not in ("rgb", "native_surface"):
        raise ValueError("Unknown ball surface selection method")
    if steps["grid_alignment"]["enabled"] and sphere["enabled"]:
        raise ValueError(
            "Choose either grid or tennis-ball alignment; corrections cannot be stacked"
        )
    if sphere["source_scene_id"] is not None and (
        not isinstance(sphere["source_scene_id"], str) or len(sphere["source_scene_id"]) > 100
    ):
        raise ValueError("Invalid ball source capture")
    if (
        not isinstance(sphere["reference_camera_id"], str)
        or len(sphere["reference_camera_id"]) > 100
    ):
        raise ValueError("Choose a sphere reference camera")
    if type(sphere["green_only"]) is not bool:
        raise ValueError("Ball color selection must be true or false")
    if not isinstance(sphere["boxes"], dict) or len(sphere["boxes"]) > 4:
        raise ValueError("Ball selections must identify at most four camera views")
    for camera, box in sphere["boxes"].items():
        a = vector(box, 4, "Ball box")
        if not isinstance(camera, str) or np.any(a < 0) or a[0] >= a[2] or a[1] >= a[3]:
            raise ValueError("Draw a nonempty ball box in each native RGB image")
    number(sphere["inset_px"], 0, 12, "Ball boundary inset", True)
    number(sphere["min_points"], 30, 2000, "Minimum sphere samples", True)
    number(sphere["radius_mm"], 0, 500, "Measured sphere radius")
    number(sphere["min_radius_mm"], 5, 500, "Minimum sphere radius")
    number(sphere["max_radius_mm"], 5, 500, "Maximum sphere radius")
    if sphere["min_radius_mm"] >= sphere["max_radius_mm"] or (
        sphere["radius_mm"]
        and not sphere["min_radius_mm"] <= sphere["radius_mm"] <= sphere["max_radius_mm"]
    ):
        raise ValueError("Use valid sphere radius limits containing the optional measured radius")
    number(sphere["robust_scale_mm"], 0.1, 10, "Sphere robust fit scale")
    number(sphere["max_rms_mm"], 0.1, 10, "Sphere residual limit")
    number(sphere["max_center_shift_mm"], 0.1, 20, "Sphere spatial stability limit")
    number(sphere["max_condition"], 5, 1000, "Sphere condition limit")
    number(sphere["max_shift_mm"], 0.1, 100, "Sphere translation limit")
    number(sphere["max_radius_difference_mm"], 0.1, 20, "Sphere radius agreement limit")
    grid = steps["grid_alignment"]
    if grid["mode"] not in ("translation", "rigid") or grid["matching"] not in (
        "shared_frame",
        "ordered",
    ):
        raise ValueError("Choose a supported grid correction and correspondence method")
    number(grid["max_rotation_deg"], 0.01, 20, "Grid rotation limit")
    if grid["source_scene_id"] is not None and (
        not isinstance(grid["source_scene_id"], str) or len(grid["source_scene_id"]) > 100
    ):
        raise ValueError("Invalid grid source capture")
    if not isinstance(grid["reference_camera_id"], str) or len(grid["reference_camera_id"]) > 100:
        raise ValueError("Choose a grid reference camera")
    if not isinstance(grid["pixels"], dict) or len(grid["pixels"]) > 4:
        raise ValueError("Grid labels must identify at most four camera views")
    for camera, pixels in grid["pixels"].items():
        if not isinstance(camera, str) or not isinstance(pixels, list) or len(pixels) not in (0, 9):
            raise ValueError("Each camera needs exactly nine grid centers")
        for pixel in pixels:
            a = vector(pixel, 2, "Grid pixel")
            if np.any(a < 0):
                raise ValueError("Grid pixels must be inside the native image")
    number(grid["max_shift_mm"], 0.1, 100, "Grid translation limit")
    number(grid["max_residual_mm"], 0.1, 20, "Grid residual limit")
    c = steps["color"]
    if c["method"] not in ("picked", "hsv"):
        raise ValueError("Unknown color method")
    rgb = vector(c["rgb"], 3, "Picked RGB")
    if np.any(rgb < 0) or np.any(rgb > 255):
        raise ValueError("Picked RGB must be 0–255")
    number(c["tolerance"], 0.1, 200, "Lab color tolerance")
    for key in ("hue_min", "hue_max"):
        number(c[key], 0, 360, "Hue")
    for key in ("saturation_min", "saturation_max", "value_min", "value_max"):
        number(c[key], 0, 1, "Saturation/brightness")
    if c["saturation_min"] > c["saturation_max"] or c["value_min"] > c["value_max"]:
        raise ValueError("Invalid color interval")
    b = steps["box"]
    if np.any(vector(b["min_m"], 3, "Box minimum") >= vector(b["max_m"], 3, "Box maximum")):
        raise ValueError("Box minimum must be below maximum on every axis")
    p = steps["polygon"]
    if p["plane"] not in ("xy", "xz", "yz"):
        raise ValueError("Choose XY, XZ or YZ")
    if not isinstance(p["vertices"], list) or len(p["vertices"]) > 128:
        raise ValueError("Use at most 128 polygon vertices")
    for v in p["vertices"]:
        vector(v, 2, "Polygon vertex")
    number(p["min_m"], -10000, 10000, "Crop height")
    number(p["max_m"], -10000, 10000, "Crop height")
    if p["min_m"] >= p["max_m"]:
        raise ValueError("Crop minimum must be below maximum height")
    if p["enabled"]:
        validate_polygon(p["vertices"])
    plane = steps["plane"]
    if type(plane['axis_sign']) is not int or plane['axis_sign'] not in (-1, 1):
        raise ValueError('Invalid plane axis direction')
    if plane["mode"] not in ("dominant", "picked") or plane["axis"] not in ("x", "y", "z"):
        raise ValueError("Invalid plane mode or axis")
    if not isinstance(plane["points"], list) or len(plane["points"]) not in (0, 3):
        raise ValueError("Pick exactly three plane points")
    for point in plane["points"]:
        vector(point, 3, "Plane point")
    if plane["enabled"] and plane["mode"] == "picked":
        plane_from_points(plane["points"], plane["axis"])
    number(plane["tolerance_mm"], 0.1, 100, "Plane tolerance")
    number(plane["angle_deg"], 1, 90, "Plane angle")
    number(plane["min_fraction"], 0.01, 1, "Plane support")
    o = steps["outliers"]
    if o["method"] not in ("radius", "statistical"):
        raise ValueError("Unknown outlier method")
    number(o["radius_mm"], 0.1, 1000, "Neighbor radius")
    number(o["min_neighbors"], 1, 1000, "Minimum neighbors", True)
    number(o["neighbors"], 2, 200, "Statistical neighbors", True)
    number(o["std_ratio"], 0.1, 10, "Standard deviation ratio")
    number(steps["voxel"]["size_mm"], 0.1, 100, "Voxel size")
    labeled_id = steps["object_id"]["object_id"]
    if labeled_id is not None:
        number(labeled_id, 0, 999, "Object ID", True)
        steps["object_id"]["object_id"] = int(labeled_id)
    u = steps["upsample"]
    for key in ("spacing_mm", "max_edge_mm", "depth_jump_mm", "planarity_mm"):
        number(u[key], 0.1, 1000, key)
    number(u["angle_deg"], 1, 90, "Surface angle")
    number(u["max_added"], 1, 2000000, "Generated-point limit", True)
    spatial = b["enabled"] or p["enabled"] or (plane["enabled"] and plane["mode"] == "picked")
    if frame_id and spatial:
        if result["spatial_frame_id"] not in (None, frame_id):
            raise ValueError(
                "This crop belongs to another shared frame. Clear or redraw its geometry for this capture."
            )
        result["spatial_frame_id"] = frame_id
    return result


def validate_polygon(vertices):
    a = np.asarray(vertices, float)
    if a.ndim != 2 or a.shape[1:] != (2,) or len(a) < 3:
        raise ValueError("Pick at least three polygon vertices")
    if len(np.unique(a, axis=0)) != len(a):
        raise ValueError("Polygon vertices must be distinct")
    area = np.sum(a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1))
    if abs(area) < 1e-10:
        raise ValueError("Polygon has no enclosed area")

    def cross(u, v):
        return u[0] * v[1] - u[1] * v[0]

    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if j == i + 1 or (i == 0 and j == len(a) - 1):
                continue
            p, q, r, s = a[i], a[(i + 1) % len(a)], a[j], a[(j + 1) % len(a)]
            if (
                cross(q - p, r - p) * cross(q - p, s - p) <= 0
                and cross(s - r, p - r) * cross(s - r, q - r) <= 0
            ):
                if np.all(
                    np.maximum(np.minimum(p, q), np.minimum(r, s))
                    <= np.minimum(np.maximum(p, q), np.maximum(r, s)) + 1e-12
                ):
                    raise ValueError("Polygon edges cross; move or undo a vertex")


def polygon_mask(points, step):
    axes = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[step["plane"]]
    xy = points[:, axes[:2]]
    inside = np.zeros(len(points), bool)
    boundary = np.zeros(len(points), bool)
    vertices = np.asarray(step["vertices"])
    x, y = xy[:, 0], xy[:, 1]
    for p, q in zip(vertices, np.roll(vertices, -1, axis=0)):
        dx, dy = q - p
        boundary |= (
            (np.abs((x - p[0]) * dy - (y - p[1]) * dx) <= 1e-9 * max(1, np.hypot(dx, dy)))
            & (x >= min(p[0], q[0]) - 1e-9)
            & (x <= max(p[0], q[0]) + 1e-9)
            & (y >= min(p[1], q[1]) - 1e-9)
            & (y <= max(p[1], q[1]) + 1e-9)
        )
        if dy != 0:
            inside ^= ((p[1] > y) != (q[1] > y)) & (x < (dx * (y - p[1]) / dy + p[0]))
    selected = (
        (inside | boundary)
        & (points[:, axes[2]] >= step["min_m"])
        & (points[:, axes[2]] <= step["max_m"])
    )
    return ~selected if step["invert"] else selected


def plane_from_points(points, axis):
    a = np.asarray(points, float)
    if a.shape != (3, 3):
        raise ValueError("Pick three points on the plane")
    normal = np.cross(a[1] - a[0], a[2] - a[0])
    length = np.linalg.norm(normal)
    if length < 1e-8:
        raise ValueError("Plane points must not lie on a line")
    normal /= length
    if normal["xyz".index(axis)] < 0:
        normal *= -1
    return normal, float(-normal @ a[0])


def color_mask(colors, has_color, step):
    if step["method"] == "picked":
        lab = cv2.cvtColor(
            colors.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB
        ).reshape(-1, 3)
        target = cv2.cvtColor(
            np.asarray(step["rgb"], np.float32).reshape(1, 1, 3) / 255, cv2.COLOR_RGB2LAB
        )[0, 0]
        selected = np.linalg.norm(lab - target, axis=1) <= step["tolerance"]
    else:
        hsv = cv2.cvtColor(
            colors.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2HSV
        ).reshape(-1, 3)
        h, s, v = hsv.T
        hue = (
            (h >= step["hue_min"]) & (h <= step["hue_max"])
            if step["hue_min"] <= step["hue_max"]
            else (h >= step["hue_min"]) | (h <= step["hue_max"])
        )
        selected = (
            hue
            & (s >= step["saturation_min"])
            & (s <= step["saturation_max"])
            & (v >= step["value_min"])
            & (v <= step["value_max"])
        )
    return has_color & (~selected if step["invert"] else selected)


def quality_selection(raw, recipe, progress, geometry_only=False):
    steps = recipe["steps"]
    masks = []
    colored = []
    for view in raw.views:
        progress.check()
        f, frames = view["reference"], view["burst"]
        grid_valid = view["arrays"]["accepted_depth_mask"]
        d = f.depth_mm.astype(np.float32)
        valid = grid_valid.copy()
        if steps["depth"]["enabled"]:
            valid &= (d >= steps["depth"]["min_m"] * 1000) & (d <= steps["depth"]["max_m"] * 1000)
        seed = ~valid
        for axis in (0, 1):
            hit = np.abs(np.diff(d, axis=axis)) > steps["edges"]["jump_mm"]
            a = [slice(None)] * 2
            b = a.copy()
            a[axis] = slice(None, -1)
            b[axis] = slice(1, None)
            seed[tuple(a)] |= hit
            seed[tuple(b)] |= hit
        edge = dilate(seed, int(steps["edges"]["margin_px"]))
        margin = int(steps["edges"]["margin_px"])
        if margin:
            edge[:margin] = True
            edge[-margin:] = True
            edge[:, :margin] = True
            edge[:, -margin:] = True
        mask = valid.copy()
        if steps["edges"]["enabled"]:
            mask &= ~edge
        temporal = steps["temporal"]
        if temporal["enabled"]:
            stack = np.stack([other.depth_mm for other in frames]).astype(np.float32)
            measured = (stack > 0) & (stack < 10000)
            if steps["depth"]["enabled"]:
                measured &= (stack >= steps["depth"]["min_m"] * 1000) & (
                    stack <= steps["depth"]["max_m"] * 1000
                )
            if temporal["method"] == "balanced":
                count = measured.sum(axis=0)
                ordered = np.sort(np.where(measured, stack, np.inf), axis=0)
                lo = np.take_along_axis(ordered, np.maximum((count - 1) // 2, 0)[None], axis=0)[0]
                hi = np.take_along_axis(ordered, np.maximum(count // 2, 0)[None], axis=0)[0]
                median = np.where(count > 0, (lo + hi) / 2, 0)
                consistent = measured & (np.abs(stack - median) <= temporal["tolerance_mm"] / 2)
                mask &= (consistent.mean(axis=0) >= temporal["fraction"]) & (
                    np.abs(d - median) <= temporal["tolerance_mm"] / 2
                )
            else:
                lo = np.min(np.where(measured, stack, np.inf), axis=0)
                hi = np.max(np.where(measured, stack, -np.inf), axis=0)
                mask &= (measured.mean(axis=0) >= temporal["fraction"]) & (
                    (hi - lo) <= temporal["tolerance_mm"]
                )
        color_h, color_w = f.rgb.shape[:2]
        u, v = f.color_uv[..., 0], f.color_uv[..., 1]
        inside = (u >= 0) & (u < color_w) & (v >= 0) & (v < color_h)
        has_color = view["arrays"]["has_color"].copy()
        if steps["registration"]["enabled"] and not geometry_only:
            yy, xx = np.nonzero(valid & inside)
            cell = v[yy, xx] * color_w + u[yy, xx]
            order = np.lexsort((xx, yy, d[yy, xx], cell))
            selected = order[np.r_[True, np.diff(cell[order]) != 0]] if len(order) else order
            winner = np.zeros_like(valid)
            winner[yy[selected], xx[selected]] = True
            source = seed if temporal["method"] == "balanced" else edge
            risk = np.zeros((color_h, color_w), bool)
            ry, rx = np.nonzero(source & inside)
            risk[v[ry, rx], u[ry, rx]] = True
            risk = dilate(risk, int(steps["registration"]["margin_px"]))
            safe = np.zeros_like(valid)
            safe[inside] = ~risk[v[inside], u[inside]]
            color_ok = inside & winner & safe
            has_color &= color_ok[grid_valid]
            if steps["registration"]["colored_only"]:
                mask &= color_ok
        masks.append(mask[grid_valid])
        colored.append(has_color)
    return np.concatenate(masks), np.concatenate(colored)


def voxel_rows(points, size):
    keys = np.floor(points / size).astype(np.int64)
    _, groups = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(groups)
    centers = np.column_stack([np.bincount(groups, weights=points[:, i]) / count for i in range(3)])
    distances = np.linalg.norm(points - centers[groups], axis=1)
    order = np.lexsort((distances, groups))
    return order[np.r_[True, np.diff(groups[order]) != 0]]


def remove_plane(points, step, progress):
    tolerance = step["tolerance_mm"] / 1000
    sign = step.get('axis_sign', 1)
    if step["mode"] == "picked":
        normal, offset = plane_from_points(step["points"], step["axis"])
        normal, offset = normal * sign, offset * sign
    else:
        sample = points[np.linspace(0, len(points) - 1, min(len(points), 15000), dtype=int)]
        if len(sample) < 3:
            raise ValueError("Too few points to find a plane")
        rng = np.random.default_rng(0)
        best = -1
        normal = None
        offset = 0
        for i in range(100):
            progress.check()
            try:
                n, d = plane_from_points(
                    sample[rng.choice(len(sample), 3, replace=False)], step["axis"]
                )
            except ValueError:
                continue
            n, d = n * sign, d * sign
            if n["xyz".index(step["axis"])] * sign < np.cos(np.radians(step["angle_deg"])):
                continue
            count = np.count_nonzero(np.abs(sample @ n + d) <= tolerance)
            if count > best:
                best, normal, offset = count, n, d
        if normal is None or best / len(sample) < step["min_fraction"]:
            raise ValueError(
                "No supported plane found. Adjust its axis/tolerance or pick three plane points."
            )
        inliers = sample[np.abs(sample @ normal + offset) <= tolerance]
        center = inliers.mean(axis=0)
        _, _, vectors = np.linalg.svd(inliers - center, full_matrices=False)
        refined = vectors[-1]
        if refined["xyz".index(step["axis"])] * sign < 0:
            refined = -refined
        if refined["xyz".index(step["axis"])] * sign >= np.cos(np.radians(step["angle_deg"])):
            normal, offset = refined, float(-refined @ center)
    distance = points @ normal + offset
    keep = distance > tolerance if step["remove_negative"] else np.abs(distance) > tolerance
    return keep, dict(normal=normal.tolist(), offset_m=float(offset))


def upsample(raw, selected, step, progress):
    """Subdivide only retained, supported native quads. Never bridge a depth hole."""
    retained = np.zeros(len(raw.points), bool)
    retained[selected] = True
    parents = []
    weights = []
    warnings = []
    remaining = int(step["max_added"])
    spacing = step["spacing_mm"] / 1000
    gap = step["max_edge_mm"] / 1000
    for view_index, grid in enumerate(raw.grids):
        progress.check()
        cells = np.column_stack(
            (
                grid[:-1, :-1].ravel(),
                grid[:-1, 1:].ravel(),
                grid[1:, :-1].ravel(),
                grid[1:, 1:].ravel(),
            )
        )
        cells = cells[(cells >= 0).all(axis=1)]
        cells = cells[retained[cells].all(axis=1)]
        if not len(cells):
            continue
        p = raw.points[cells].astype(float)
        first = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        second = np.cross(p[:, 2] - p[:, 3], p[:, 1] - p[:, 3])
        norm = np.linalg.norm(first, axis=1)
        norm2 = np.linalg.norm(second, axis=1)
        flat = np.abs(np.einsum("ij,ij->i", first, p[:, 3] - p[:, 0])) / np.maximum(norm, 1e-12)
        agreement = np.einsum("ij,ij->i", first, second) / np.maximum(norm * norm2, 1e-12)
        frame = raw.views[view_index]["reference"]
        valid = raw.views[view_index]["arrays"]["accepted_depth_mask"]
        depths = np.zeros(len(raw.points), np.float32)
        entry = raw.views[view_index]["entry"]
        start = entry["raw_offset"]
        stop = start + entry["raw_count"]
        depths[start:stop] = frame.depth_mm[valid]
        jump = np.ptp(depths[cells], axis=1)
        edges = np.stack(
            [
                np.linalg.norm(p[:, a] - p[:, b], axis=1)
                for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (1, 2))
            ],
            axis=1,
        )
        ok = (
            (norm > 1e-10)
            & (norm2 > 1e-10)
            & (flat <= step["planarity_mm"] / 1000)
            & (agreement >= np.cos(np.radians(step["angle_deg"])))
            & (jump <= step["depth_jump_mm"])
            & (edges.max(axis=1) <= gap)
        )
        cells = cells[ok]
        if not len(cells):
            continue
        triangles = np.concatenate((cells[:, [0, 1, 2]], cells[:, [1, 3, 2]]))
        p = raw.points[triangles]
        longest = np.maximum.reduce(
            [np.linalg.norm(p[:, a] - p[:, b], axis=1) for a, b in ((0, 1), (0, 2), (1, 2))]
        )
        divisions = np.ceil(longest / spacing).astype(int)
        if np.any(divisions > 8):
            warnings.append(
                "Subdivision is capped at 8 per native triangle; increase target spacing for predictable cost."
            )
        divisions = np.minimum(divisions, 8)
        for n in range(2, 9):
            candidates = triangles[divisions == n]
            if not len(candidates):
                continue
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    k = n - i - j
                    if max(i, j, k) == n:
                        continue
                    progress.check()
                    if remaining <= 0:
                        break
                    take = (
                        candidates
                        if len(candidates) <= remaining
                        else candidates[np.linspace(0, len(candidates) - 1, remaining, dtype=int)]
                    )
                    parents.append(take)
                    weights.append(np.tile([i / n, j / n, k / n], (len(take), 1)))
                    remaining -= len(take)
                if remaining <= 0:
                    break
            if remaining <= 0:
                break
        if remaining <= 0:
            break
    if not parents:
        warnings.append(
            "No additional samples: the target spacing is already met or no complete surface cells pass the support limits."
        )
        return np.empty((0, 3), np.int64), np.empty((0, 3), np.float32), warnings
    parents = np.concatenate(parents)
    weights = np.concatenate(weights).astype(np.float32)
    xyz = np.einsum("nij,ni->nj", raw.points[parents], weights).astype(np.float32)
    # Collapse duplicate GENERATED edge samples only, at micrometer precision.
    # Original measurements are never deduplicated by this stage.
    _, unique = np.unique(np.rint(xyz / 1e-6).astype(np.int64), axis=0, return_index=True)
    parents, weights = parents[unique], weights[unique]
    if remaining <= 0:
        warnings.append(
            "Generated-point budget reached; increase the limit to cover additional surface regions."
        )
    return parents, weights, warnings


def outlier_keep_mask(points, step, progress):
    """Score neighborhoods using only the supplied cloud."""
    radius = step["method"] == "radius"
    neighbors = step["min_neighbors"] if radius else step["neighbors"]
    if len(points) <= neighbors:
        return np.zeros(len(points), bool)

    progress.check()
    tree = cKDTree(points)
    scores = np.empty(len(points), dtype=np.int64 if radius else float)
    for start in range(0, len(points), 20000):
        progress.check()
        rows = slice(start, start + 20000)
        if radius:
            scores[rows] = tree.query_ball_point(
                points[rows], step["radius_mm"] / 1000, return_length=True, workers=1
            ) - 1
        else:
            distances, _ = tree.query(points[rows], k=int(neighbors) + 1, workers=1)
            scores[rows] = distances[:, 1:].mean(axis=1)
    if radius:
        return scores >= neighbors
    return scores <= scores.mean() + step["std_ratio"] * scores.std()


def scene_overlap(raw, mask, progress):
    """Bidirectional scene diagnostics before spatial/color selection."""
    checks = []
    for index in range(1, len(raw.views)):
        progress.check()
        progress.log("Checking camera overlap…")
        a = raw.points[mask & (raw.source_view == index)]
        b = raw.points[mask & (raw.source_view < index)]
        if not len(a) or not len(b):
            checks.append(
                dict(
                    view=index, numerical_checks_passed=False, reason="No retained overlap samples"
                )
            )
            continue
        forward, reverse = overlap_report(a, b), overlap_report(b, a)
        passed = (
            min(forward["overlap_samples"], reverse["overlap_samples"]) >= 100
            and max(forward["p95_distance_m"], reverse["p95_distance_m"]) < 0.005
        )
        checks.append(
            dict(view=index, forward=forward, reverse=reverse, numerical_checks_passed=bool(passed))
        )
    return checks


class RecipeEngine:
    """A bounded source-dependent cache. Recipes are pure; inputs never mutate."""

    def __init__(self, segmenter=None, overlay_masks=None):
        self.segmenter = segmenter
        self.overlay_masks = overlay_masks
        self.quality_key = None
        self.quality_value = None
        self.overlap = []
        self.grid_cache = {}
        self.fusion_cache = {}
        self.sphere_cache = {}
        self.multi_ball_cache = {}
        self.sphere_geometry_mask = None

    def run(self, raw, recipe, progress=None, id_mask_revisions=()):
        progress = progress or Progress()
        recipe = validate_recipe(recipe, raw.frame_id)
        started = time.monotonic()
        steps = recipe["steps"]
        reports = []
        warnings = []
        original_raw = raw
        grid_report = None
        sphere_report = None
        multi_ball_report = None
        object_report = None
        id_report = None
        fusion_sources = None
        fusion_report = None
        if steps["temporal_fusion"]["enabled"]:
            from .temporal_fusion import apply_fusion

            raw, fusion_sources, fusion_report = apply_fusion(
                raw, steps["temporal_fusion"], steps["depth"], progress, self.fusion_cache
            )
        alignment_input = raw
        progress.log("Applying depth, burst, edge, and RGB registration filters…")
        source_settings = {k: steps[k] for k in (*ORDER[:4], "temporal_fusion")}
        key = (
            id(original_raw),
            recipe_hash(
                dict(
                    source_settings,
                    grid_alignment=steps["grid_alignment"],
                    sphere_alignment=steps["sphere_alignment"],
                    multi_ball_alignment=steps["multi_ball_alignment"],
                )
            ),
        )
        refresh = self.quality_key != key
        if refresh:
            self.quality_value = quality_selection(raw, recipe, progress)
            if (steps["multi_ball_alignment"]["enabled"] or (
                    steps["sphere_alignment"]["enabled"]
                    and steps["sphere_alignment"]["selection"] == "native_surface")):
                self.sphere_geometry_mask = quality_selection(
                    raw, recipe, progress, geometry_only=True
                )[0]
                if fusion_sources:
                    self.sphere_geometry_mask &= np.concatenate(
                        [v["is_temporal"] for v in fusion_sources]
                    )
            else:
                self.sphere_geometry_mask = None
            if fusion_sources:
                mask, has_color = self.quality_value
                mask &= np.concatenate([v["is_temporal"] for v in fusion_sources])
                has_color &= np.concatenate([v["color_safe"] for v in fusion_sources])
                if steps["registration"]["enabled"] and steps["registration"]["colored_only"]:
                    mask &= has_color
                self.quality_value = mask, has_color
        if steps["grid_alignment"]["enabled"]:
            from .grid_alignment import align_raw

            raw, grid_report = align_raw(raw, steps["grid_alignment"], progress, self.grid_cache)
        if steps["sphere_alignment"]["enabled"]:
            from .sphere_alignment import align_sphere

            raw, sphere_report = align_sphere(
                raw,
                steps["sphere_alignment"],
                self.sphere_geometry_mask
                if self.sphere_geometry_mask is not None else self.quality_value[0],
                progress,
                self.sphere_cache,
                source_settings,
            )
        if steps["multi_ball_alignment"]["enabled"]:
            from .multi_ball_alignment import align_multi_ball

            raw, multi_ball_report = align_multi_ball(
                raw, steps["multi_ball_alignment"], self.sphere_geometry_mask,
                progress, self.multi_ball_cache, source_settings, segmenter=self.segmenter,
            )
            warnings.extend(multi_ball_report.get('warnings',[]))
        if refresh:
            mask = self.quality_value[0]
            self.overlap = scene_overlap(raw, mask, progress)
            self.overlap_before = (
                scene_overlap(alignment_input, mask, progress)
                if grid_report or sphere_report or multi_ball_report
                else self.overlap
            )
            self.quality_key = key
        mask, has_color = self.quality_value
        selected = np.flatnonzero(mask)
        colors = raw.colors.copy()
        colors[~has_color] = 128
        reports.append(dict(step="sensor_quality", points=len(selected)))
        if fusion_report:
            reports.append(dict(step="temporal_fusion", points=len(selected)))
            for view in fusion_report["views"]:
                if view["rejected_spread"] > view["reference_pixels"] / 2:
                    warnings.append(
                        f"Camera {view['camera_id']}: over half the reference pixels exceed the temporal spread limit. Inspect the burst or recapture before relaxing the limit."
                    )
            warnings.append(
                "Temporal estimates reduce repeatable-capture noise, not calibration bias. Keep the camera and scene stationary; spread is not certified physical accuracy."
            )
        if sphere_report:
            reports.append(dict(step="sphere_alignment", points=len(selected)))
            sphere_report["scene_overlap_before"] = self.overlap_before
            sphere_report["scene_overlap_after"] = self.overlap
            warnings.append(
                "Sphere alignment translates views using one fitted center. Center agreement is zero by construction; check other objects. Partial-sphere bias and rotation errors can remain."
            )
        if multi_ball_report:
            reports.append(dict(step="multi_ball_alignment", points=len(selected)))
            multi_ball_report["scene_overlap_before"] = self.overlap_before
            multi_ball_report["scene_overlap_after"] = self.overlap
            warnings.append("Multi-ball residuals describe the fitted reference balls. Inspect other objects to assess scene alignment.")
        if grid_report:
            reports.append(dict(step="grid_alignment", points=len(selected)))
            grid_report["scene_overlap_before"] = self.overlap_before
            grid_report["scene_overlap_after"] = self.overlap
            if grid_report["rotation_applied"]:
                if any(
                    v["leave_one_out_rms_mm"] >= v["translation_only_leave_one_out_rms_mm"]
                    for k, v in grid_report["views"].items()
                    if k != grid_report["reference_camera_id"]
                ):
                    warnings.append(
                        "Rigid alignment does not improve held-out grid error over translation alone; compare both modes before saving."
                    )
                if any(
                    v["leave_one_out_rotation_spread_deg"] > 0.5
                    for v in grid_report["views"].values()
                ):
                    warnings.append(
                        "Grid rotation changes by more than 0.5° when one center is held out. Check the centers and points away from the sheet."
                    )
                warnings.append(
                    "Grid refinement fits measured centers with rotation and translation, without enforcing target spacing. A planar target does not certify accuracy away from the sheet or remove depth distortion."
                )
            else:
                if any(
                    np.linalg.norm(v["translation_m"]) * 1000 < v["after_rms_mm"]
                    for k, v in grid_report["views"].items()
                    if k != grid_report["reference_camera_id"]
                ):
                    warnings.append(
                        "The fitted grid shift is smaller than the remaining grid disagreement; improvement may not be repeatable."
                    )
                if any(v["diagnostic_rotation_deg"] > 1 for v in grid_report["views"].values()):
                    warnings.append(
                        "The grid suggests more than 1° of relative rotation. Translation cannot correct this; inspect camera calibration and points away from the sheet."
                    )
                warnings.append(
                    "Grid refinement aligns this captured target by translation only. It does not certify accuracy elsewhere or correct rotation/depth distortion."
                )
        calibration_passed = all(
            json.loads(str(v["arrays"]["metadata"]))["calibration_report"][
                "numerical_checks_passed"
            ]
            for v in raw.views
        )
        if not calibration_passed:
            warnings.append(
                "This capture includes a preliminary camera calibration. Inspect its calibration diagnostics before robot use."
            )
        if not all(c["numerical_checks_passed"] for c in self.overlap):
            warnings.append(
                "Camera overlap is insufficient or p95 disagreement exceeds 5 mm before spatial/color selection. Check the camera layout and calibration; filtering does not correct alignment."
            )
        # All camera fitting, temporal reconstruction and cross-camera alignment
        # use the unchanged canonical frame. Spatial filters and picked XYZ use
        # the requested output basis, so their coordinates match the preview.
        if recipe['shared_frame_handedness'] == 'left':
            raw = replace(raw, points=raw.points * np.array([1, 1, -1], dtype=raw.points.dtype))
        if steps["object_id"]["enabled"]:
            object_id = steps["object_id"]["object_id"]
            if not id_mask_revisions:
                warnings.append("No ID segmentation is available for this capture.")
            elif object_id is None:
                warnings.append("Choose a saved object ID to filter this capture.")
            else:
                progress.log(f"Selecting native measurements for ID {object_id}…")
                keep, id_report = self.overlay_masks.select(
                    raw, object_id, id_mask_revisions, has_color, progress,
                )
                selected = selected[keep[selected]]
                reports.append(dict(step="object_id", points=len(selected)))
        plane_model = None
        for name in ("color", "box", "polygon", "plane", "object_selection", "voxel"):
            if not steps[name]["enabled"] or not len(selected):
                continue
            progress.check()
            progress.log(f"Applying {name}…")
            p = raw.points[selected]
            s = steps[name]
            if name == "color":
                keep = color_mask(colors[selected], has_color[selected], s)
            elif name == "box":
                keep = ((p >= s["min_m"]) & (p <= s["max_m"])).all(axis=1)
            elif name == "polygon":
                keep = polygon_mask(p, s)
            elif name == "plane":
                keep, plane_model = remove_plane(p, s, progress)
            elif name == "voxel":
                canonical = p * [1, 1, -1] if recipe['shared_frame_handedness'] == 'left' else p
                keep = voxel_rows(canonical, s["size_mm"] / 1000)
            elif name == "object_selection":
                from .segmentation.selection import select_object

                object_mask, object_report = select_object(raw, s, has_color, self.segmenter, progress)
                keep = object_mask[selected]
                if any(not v["instances"] for v in object_report["views"]):
                    warnings.append("The object was not detected in every camera. Missing views contribute no points; inspect the masks.")
            selected = selected[keep]
            reports.append(dict(step=name, points=len(selected)))
        progress.check()
        parents = np.column_stack((selected, np.full((len(selected), 2), -1, dtype=np.int64)))
        weights = np.column_stack((np.ones(len(selected)), np.zeros((len(selected), 2)))).astype(
            np.float32
        )
        generated = np.zeros(len(selected), bool)
        if steps["upsample"]["enabled"] and len(selected):
            progress.log("Interpolating supported surfaces; original points stay fixed…")
            added_parents, added_weights, notes = upsample(
                raw, selected, steps["upsample"], progress
            )
            warnings.extend(notes)
            parents = np.concatenate((parents, added_parents))
            weights = np.concatenate((weights, added_weights))
            generated = np.r_[generated, np.ones(len(added_parents), bool)]
            if steps["voxel"]["enabled"]:
                warnings.append(
                    "Voxel reduction before native-surface interpolation can leave fewer complete cells. Disable it to densify the full measured surface."
                )
        points = np.einsum("nij,ni->nj", raw.points[np.maximum(parents, 0)], weights).astype(
            np.float32
        )
        # Preserve originals bit-for-bit, including their measured RGB.
        points[: len(selected)] = raw.points[selected]
        rgb = (
            np.rint(np.einsum("nij,ni->nj", colors[np.maximum(parents, 0)].astype(float), weights))
            .clip(0, 255)
            .astype(np.uint8)
        )
        color_ok = np.all(has_color[np.maximum(parents, 0)] | (weights == 0), axis=1)
        rgb[~color_ok] = 128
        sources = raw.source_view[np.maximum(parents[:, 0], 0)]
        rows = np.r_[raw.source_rows[selected], np.full(generated.sum(), -1, np.int64)]
        raw_indices = np.r_[selected, np.full(generated.sum(), -1, np.int64)]
        # Interpolated triangles can straddle a concave or inverted selection.
        # Apply selection boundaries to generated positions and colors as well.
        keep = np.ones(len(points), bool)
        if generated.any():
            p = points[generated]
            safe = np.ones(len(p), bool)
            if steps["box"]["enabled"]:
                safe &= ((p >= steps["box"]["min_m"]) & (p <= steps["box"]["max_m"])).all(axis=1)
            if steps["polygon"]["enabled"]:
                safe &= polygon_mask(p, steps["polygon"])
            if steps["color"]["enabled"]:
                safe &= color_mask(rgb[generated], color_ok[generated], steps["color"])
            if plane_model is not None:
                distance = p @ plane_model["normal"] + plane_model["offset_m"]
                tolerance = steps["plane"]["tolerance_mm"] / 1000
                safe &= (
                    distance > tolerance
                    if steps["plane"]["remove_negative"]
                    else np.abs(distance) > tolerance
                )
            keep[generated] = safe
        if steps["outliers"]["enabled"]:
            progress.log("Applying outliers…")
            if keep.all():
                keep = outlier_keep_mask(points, steps["outliers"], progress)
            else:
                keep[keep] = outlier_keep_mask(points[keep], steps["outliers"], progress)
            reports.append(dict(step="outliers", points=int(keep.sum())))
        points, rgb, color_ok, sources, rows, raw_indices, parents, weights, generated = (
            a[keep]
            for a in (
                points,
                rgb,
                color_ok,
                sources,
                rows,
                raw_indices,
                parents,
                weights,
                generated,
            )
        )
        progress.check()
        temporal_flags = np.zeros(len(points), bool)
        temporal_support = np.zeros(len(points), np.uint16)
        temporal_spread = np.zeros(len(points), np.float32)
        temporal_fraction = np.zeros(len(points), np.float32)
        if fusion_sources:
            native = ~generated
            indices = raw_indices[native]
            temporal_flags[native] = True
            temporal_support[native] = np.concatenate(
                [v["temporal_support"] for v in fusion_sources]
            )[indices]
            temporal_spread[native] = np.concatenate(
                [v["temporal_spread_mm"] for v in fusion_sources]
            )[indices]
            frame_counts = np.concatenate(
                [np.full(len(v["points"]), v["report"]["frames"]) for v in fusion_sources]
            )
            temporal_fraction[native] = temporal_support[native] / frame_counts[indices]
        return dict(
            temporal_sources=fusion_sources,
            is_temporal=temporal_flags,
            temporal_support=temporal_support,
            temporal_spread_mm=temporal_spread,
            temporal_support_fraction=temporal_fraction,
            points=points,
            colors=rgb,
            has_color=color_ok,
            source_view=sources,
            source_view_point_indices=rows,
            source_raw_indices=raw_indices,
            parents_raw_indices=parents,
            parent_weights=weights,
            is_generated=generated,
            recipe=recipe,
            report=dict(
                shared_frame_handedness=recipe['shared_frame_handedness'],
                input_points=len(raw.points),
                measured_points=int((~generated).sum()),
                single_frame_points=int((~generated & ~temporal_flags).sum()),
                temporal_points=int(temporal_flags.sum()),
                temporal_fusion=fusion_report,
                generated_points=int(generated.sum()),
                points=len(points),
                stages=reports,
                elapsed_seconds=round(time.monotonic() - started, 3),
                warnings=list(dict.fromkeys(warnings)),
                plane=plane_model,
                grid_alignment=grid_report,
                sphere_alignment=sphere_report,
                multi_ball_alignment=multi_ball_report,
                object_selection=object_report,
                object_id=id_report,
                calibration_checks_passed_for_all_views=calibration_passed,
                overlap_checks=self.overlap,
                overlap_checks_passed=all(c["numerical_checks_passed"] for c in self.overlap),
            ),
        )
