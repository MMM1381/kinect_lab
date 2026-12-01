"""Export a matched scene and target through the running Kinect service."""

import json
from uuid import uuid4

import numpy as np

from .processing import default_recipe, outlier_keep_mask, quality_selection
from .raw_scene import digest, load_raw, mapped_colors, measured_grid
from .robot_coordinates import cloud_robot_transform, registration_transform
from .storage import save_ply
from .transforms import RigidTransform


def registration_info(lab, workspace_id):
    workspace = lab.workspace(workspace_id)
    registration = lab.robot_registration(workspace)
    return {
        "run_id": lab.run_id,
        "synthetic": bool(lab.acquisition.synthetic),
        "shared_frame_id": registration["shared_frame_id"],
        "robot_registration_id": registration["id"],
        "robot_origin_id": registration["robot_origin_id"],
    }


def placement_pixel(lab, workspace_id, capture_id, pixel, registration_id):
    info = registration_info(lab, workspace_id)
    capture = lab.owned("capture", capture_id, workspace_id)
    workspace = lab.workspace(workspace_id)
    profile = lab.profile(workspace, capture["camera_id"])
    if (
        registration_id != info["robot_registration_id"]
        or capture["purpose"] != "preview"
        or capture["application_run_id"] != info["run_id"]
        or capture["shared_frame_id"] != info["shared_frame_id"]
        or capture["calibration_id"] != profile["id"]
        or capture["pose_id"] != workspace["cameras"][capture["camera_id"]]["mount_id"]
        or capture.get("sensor_geometry_sha256")
        != profile.get("sensor_geometry_sha256")
    ):
        raise ValueError("Capture a fresh placement image in the current registration")
    if (
        not isinstance(pixel, list)
        or len(pixel) != 2
        or any(type(v) is not int for v in pixel)
    ):
        raise ValueError("Choose one native RGB pixel")
    frame, _ = lab.frames(capture)
    u, v = pixel
    height, width = frame.rgb.shape[:2]
    if not (0 <= u < width and 0 <= v < height):
        raise ValueError("Pixel must lie inside the native RGB image")
    _, colored = mapped_colors(frame, measured_grid(frame))
    matches = colored & (frame.color_uv == [u, v]).all(axis=2)
    if not matches.any():
        raise ValueError(
            "This pixel has no measured depth. Click a nearby visible surface."
        )
    shared = RigidTransform(profile["R"], profile["t"]).apply(frame.xyz_m[matches][0])
    registration = lab.robot_registration(workspace)
    point_m = registration_transform(registration).apply(shared)
    if info != registration_info(lab, workspace_id):
        raise ValueError("The robot registration changed during pixel lookup")
    return {
        **info,
        "capture_id": capture_id,
        "camera_id": capture["camera_id"],
        "pixel": pixel,
        "xyz_m": point_m.tolist(),
        "frame": "robot_base",
        "units": "m",
    }


def robot_points(
    processing, workspace_id, scene_id, registration_id, progress, *, historical=False
):
    lab, store = processing.lab, processing.lab.store
    scene = processing.source(workspace_id, scene_id)
    info = registration_info(lab, workspace_id)
    if (
        scene["id"] != scene_id
        or registration_id != info["robot_registration_id"]
        or scene["shared_frame_id"] != info["shared_frame_id"]
        or (not historical and scene["application_run_id"] != info["run_id"])
    ):
        raise ValueError("Choose a raw scene in the current robot registration")
    registration = lab.robot_registration(lab.workspace(workspace_id))
    raw = load_raw(
        store.artifact(scene["raw_manifest"]), scene["raw_manifest_sha256"], progress
    )
    if raw.manifest["scene_id"] != scene_id:
        raise ValueError("Raw archive belongs to another scene")
    with np.load(store.artifact(scene["cloud"]), allow_pickle=False) as cloud:
        metadata = json.loads(str(cloud["metadata"]))
    if metadata.get("shared_frame_handedness", "right") != "right":
        raise ValueError("Expected canonical raw per-camera cloud coordinates")
    points = (
        cloud_robot_transform(registration, metadata)
        .apply(raw.points)
        .astype(np.float32)
    )
    if not np.isfinite(points).all() or info != registration_info(lab, workspace_id):
        raise ValueError("Scene coordinates or registration changed during export")
    return scene, info, raw, points


def export_scene(
    processing, workspace_id, scene_id, registration_id, historical, progress
):
    scene, info, raw, points = robot_points(
        processing,
        workspace_id,
        scene_id,
        registration_id,
        progress,
        historical=historical,
    )
    store = processing.lab.store
    folder = store.directory(workspace_id, "retrieval_exports", uuid4().hex)
    folder.mkdir(parents=True)
    metadata = {
        **info,
        "schema_version": 1,
        "frame": "robot_base",
        "units": "m",
        "scene_id": scene_id,
        "raw_manifest_sha256": scene["raw_manifest_sha256"],
        "scene_run_id": scene["application_run_id"],
        "scope": "episode_archive",
    }
    path = folder / "scene.ply"
    save_ply(path, points, raw.colors)
    return {
        **metadata,
        "scene": store.relative(path),
        "scene_sha256": digest(path),
        "point_count": len(points),
    }


def retrieval_recipe(object_id):
    recipe = default_recipe(mode="raw")
    steps = recipe["steps"]
    steps["depth"].update(enabled=True, min_m=0.8, max_m=4.0)
    steps["temporal"].update(enabled=True, method="balanced", tolerance_mm=10.0, fraction=0.9)
    steps["edges"].update(enabled=True, jump_mm=20.0, margin_px=1)
    steps["registration"].update(enabled=True, margin_px=1, colored_only=True)
    steps["object_id"].update(enabled=True, object_id=object_id)
    steps["outliers"].update(enabled=True, method="statistical", neighbors=50, std_ratio=1.0)
    return recipe


def filter_retrieval(raw, masks, object_id, revisions, recipe, progress):
    progress.log("Applying Kinect depth, burst, edge, and color-boundary filters…")
    keep, has_color = quality_selection(raw, recipe, progress)
    scene_rows = np.flatnonzero(keep)
    progress.log(f"Selecting measured points for ID {object_id}…")
    selected, annotation = masks.select(raw, object_id, revisions, has_color, progress)
    selected = selected[scene_rows]
    rows = np.flatnonzero(selected)
    progress.log("Applying statistical outlier removal to the target…")
    outliers = recipe["steps"]["outliers"]
    rows = rows[outlier_keep_mask(raw.points[scene_rows[rows]], outliers, progress)]
    return scene_rows, selected, rows, annotation


def export_pair(
    processing,
    workspace_id,
    scene_id,
    object_id,
    registration_id,
    mask_revision_ids,
    progress,
):
    lab, store = processing.lab, processing.lab.store
    if type(object_id) is not int or not 0 <= object_id <= 999:
        raise ValueError("Choose a completed raw scene and an overlay object ID")
    scene, info, raw, points = robot_points(
        processing, workspace_id, scene_id, registration_id, progress
    )
    masks = processing.overlay_masks
    revisions = [
        value["id"]
        for value in masks.current(scene).values()
        if any(mask["object_id"] == object_id for mask in value["masks"])
    ]
    if not isinstance(mask_revision_ids, list) or sorted(revisions) != sorted(
        mask_revision_ids
    ):
        raise ValueError(
            "The target masks changed. Reload and review the latest masks."
        )
    recipe = retrieval_recipe(object_id)
    scene_rows, selected, rows, annotation = filter_retrieval(
        raw, masks, object_id, revisions, recipe, progress
    )
    if len(rows) < 51 or selected.all():
        raise ValueError("The saved masks do not isolate enough target points after the Kinect filters")
    if info != registration_info(lab, workspace_id):
        raise ValueError("The camera or robot registration changed during export")
    points, colors = points[scene_rows], raw.colors[scene_rows]
    metadata = dict(
        schema_version=1,
        frame="robot_base",
        units="m",
        scene_id=scene_id,
        object_id=object_id,
        raw_manifest_sha256=scene["raw_manifest_sha256"],
        scope="current_kinect_capture",
        coordinate_source="current_kinect_registration",
        **info,
    )
    encoded = json.dumps(metadata, allow_nan=False)
    folder = store.directory(workspace_id, "retrieval_exports", uuid4().hex)
    folder.mkdir(parents=True)
    scene_path, target_path = folder / "scene.npz", folder / "target.npz"
    np.savez_compressed(
        scene_path,
        points=points,
        colors=colors,
        target_mask=selected,
        metadata=encoded,
    )
    np.savez_compressed(
        target_path,
        points=points[rows],
        colors=colors[rows],
        scene_rows=rows,
        metadata=encoded,
    )
    sample = rows[np.linspace(0, len(rows) - 1, min(len(rows), 2500), dtype=int)]
    center = np.median(points[rows], axis=0)
    nearby = np.flatnonzero(
        ~selected & (np.abs(points - center) <= [0.35, 0.35, 0.30]).all(axis=1)
    )
    context = nearby[np.linspace(0, len(nearby) - 1, min(len(nearby), 2000), dtype=int)]
    return dict(
        **metadata,
        annotation=annotation,
        filter=recipe["steps"]["outliers"],
        processing_recipe=recipe,
        raw_scene_points=len(raw.points),
        masked_points_before_outliers=int(selected.sum()),
        target_points=len(rows),
        scene_points=len(points),
        scene=store.relative(scene_path),
        target=store.relative(target_path),
        scene_sha256=digest(scene_path),
        target_sha256=digest(target_path),
        preview=np.column_stack((points[sample], colors[sample])).round(5).tolist(),
        scene_preview=points[context].round(5).tolist(),
    )
