"""Select immutable rows from saved scene clouds using per-view native RGB masks."""

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .storage import load_frame
from .transforms import RigidTransform


def read_cloud(path):
    with np.load(path, allow_pickle=False) as bundle:
        data = {k: bundle[k].copy() for k in bundle.files}
    points = data["points"]
    colors = data["colors"]
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or colors.shape != points.shape
        or not np.isfinite(points).all()
    ):
        raise ValueError("Malformed or nonfinite scene cloud")
    if points.dtype != np.float32 or colors.dtype != np.uint8:
        raise ValueError("Expected current pipeline float32 XYZ / uint8 RGB")
    data["meta"] = json.loads(str(data["metadata"]))
    return data


def read_session(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "session.json"
    session = json.loads(path.read_text(encoding="utf-8"))
    if session.get("status") != "complete" or not session.get("views"):
        raise ValueError("Select a completed scene-capture session")

    def resolve(value):
        candidate = Path(value)
        return (
            candidate.resolve() if candidate.is_absolute() else (path.parent / candidate).resolve()
        )

    final = resolve(session["final_cloud"])
    base = read_cloud(final)
    if base["meta"].get("units") != "meters":
        raise ValueError("Scene cloud must use meters")
    views = []
    for entry in session["views"]:
        frame_path = resolve(entry["frame"])
        cloud_path = resolve(entry["cloud"])
        frame = load_frame(frame_path)
        cloud = read_cloud(cloud_path)
        meta = cloud["meta"]
        if meta.get("sensor_geometry_sha256"):
            from .sensor_geometry import calibrate_frame, geometry_digest
            from .raw_scene import digest

            calibration_path=resolve(entry['calibration'])
            if digest(calibration_path)!=meta['calibration_sha256']:
                raise ValueError('Sensor geometry calibration snapshot changed')
            calibration=json.loads(calibration_path.read_text())
            model=calibration.get('sensor_geometry')
            if not model or geometry_digest(model)!=meta['sensor_geometry_sha256']:
                raise ValueError('Source cloud uses a different sensor geometry model')
            frame=calibrate_frame(frame,model)
        if meta.get("temporal_fusion"):
            from .temporal_fusion import verify_source

            verify_source(cloud)
        for key in ("frame", "units", "scene_id", "robot_origin_id", "shared_frame_id"):
            if meta.get(key) != base["meta"].get(key):
                raise ValueError(f"View and merged cloud differ in {key}")
        if meta.get("source_frame_hashes") != frame.metadata["array_sha256"]:
            raise ValueError("Cloud and RGB frame hashes differ")
        if any(meta.get(k) != frame.metadata[k] for k in ("sensor_id", "pose_id")):
            raise ValueError("Cloud and frame belong to different camera mounts")
        uv = cloud["color_pixels_xy"]
        mapped = (
            ((uv >= 0) & (uv < [frame.rgb.shape[1], frame.rgb.shape[0]])).all(axis=1)
            if uv.shape == (len(cloud["points"]), 2)
            else np.zeros(len(cloud["points"]), bool)
        )
        uncolored = (
            (uv == -1).all(axis=1)
            if uv.shape == (len(cloud["points"]), 2)
            else np.zeros(len(cloud["points"]), bool)
        )
        allowed = (
            mapped | (uncolored & ~cloud.get("has_color", np.ones(len(cloud["points"]), bool)))
            if meta.get("raw_schema_version") == 1
            else mapped
        )
        if uv.shape != (len(cloud["points"]), 2) or uv.dtype.kind not in "iu" or not allowed.all():
            raise ValueError("Missing or invalid source RGB correspondence")
        views.append(
            {
                "entry": entry,
                "frame_path": frame_path,
                "cloud_path": cloud_path,
                "frame": frame,
                "cloud": cloud,
            }
        )
    if len(views) > 1:
        if "source_view" not in base:
            raise ValueError(
                "Merged cloud lacks source-view provenance; reprocess the session first"
            )
        source = base["source_view"]
        inputs = base["meta"].get("inputs", [])
        if [str(Path(p).resolve()) for p in inputs] != [str(v["cloud_path"]) for v in views]:
            raise ValueError("Merged cloud input order differs from session view order")
    else:
        source = base.get("source_view", np.zeros(len(base["points"]), int))
    if (
        source.shape != (len(base["points"]),)
        or source.dtype.kind not in "iu"
        or np.any((source < 0) | (source >= len(views)))
    ):
        raise ValueError("Invalid source-view provenance")
    grid_alignment = base["meta"].get("grid_alignment")
    sphere_alignment = base["meta"].get("sphere_alignment")
    multi_alignment = base["meta"].get("multi_ball_alignment")
    recipe_steps = base["meta"].get("processing_recipe", {}).get("steps", {})
    if sum(a is not None for a in (grid_alignment, sphere_alignment, multi_alignment)) > 1:
        raise ValueError("Saved scene contains stacked grid and sphere corrections")
    is_sphere = sphere_alignment is not None
    if is_sphere and recipe_steps.get("grid_alignment",{}).get("enabled"):
        raise ValueError("Saved sphere scene also enables grid alignment")
    if recipe_steps.get("sphere_alignment", {}).get("enabled") and not is_sphere:
        raise ValueError("Saved sphere recipe lacks translation provenance")
    if recipe_steps.get("multi_ball_alignment", {}).get("enabled") and multi_alignment is None:
        raise ValueError("Saved multi-ball recipe lacks rigid transform provenance")
    alignment = multi_alignment if multi_alignment is not None else sphere_alignment if is_sphere else grid_alignment
    grid_step = recipe_steps.get("multi_ball_alignment" if multi_alignment is not None else "sphere_alignment" if is_sphere else "grid_alignment", {})
    offsets = np.zeros((len(views), 3), np.float32)
    rigid_corrections = None
    if multi_alignment is not None:
        from .multi_ball_alignment import solve_alignment

        if (not isinstance(alignment, dict) or alignment.get("method") != "multi_ball_rigid_v1"
                or grid_step.get("enabled") is not True
                or grid_step.get("source_scene_id") != base["meta"].get("raw_source_scene_id")
                or grid_step.get("reference_camera_id") != alignment.get("reference_camera_id")
                or alignment.get("scale_applied") is not False
                or alignment.get("rotation_applied") is not True
                or recipe_steps.get("grid_alignment", {}).get("enabled")
                or recipe_steps.get("sphere_alignment", {}).get("enabled")):
            raise ValueError("Invalid saved multi-ball alignment provenance")
        expected = solve_alignment(alignment["measurements"], alignment["reference_camera_id"])
        camera_ids = [v["entry"]["camera_id"] for v in views]
        if set(expected["transforms"]) != set(camera_ids):
            raise ValueError("Multi-ball corrections do not match the saved views")
        rigid_corrections = []
        for camera in camera_ids:
            value = alignment["transforms"][camera]
            correction = RigidTransform(value["R"], value["t"])
            checked = expected["transforms"][camera]
            if (not np.allclose(correction.R, checked["R"], atol=1e-10, rtol=0)
                    or not np.allclose(correction.t, checked["t"], atol=1e-10, rtol=0)):
                raise ValueError("Saved multi-ball transform differs from its fitted measurements")
            balls = alignment["measurements"][camera]
            if len(balls) != len(grid_step.get("boxes", {}).get(camera, [])) or any(
                not np.isclose(b["radius_mm"], grid_step["circumference_mm"]/(2*np.pi)) for b in balls
            ):
                raise ValueError("Saved multi-ball measurements differ from their selections or circumference")
            rigid_corrections.append(correction)
    elif isinstance(alignment, dict) and alignment.get("method") == "nine_grid_rigid_v1":
        camera_ids = [v["entry"]["camera_id"] for v in views]
        limit = alignment.get("max_shift_mm", 0)
        angle_limit = alignment.get("max_rotation_deg", 0)
        if (
            alignment.get("rotation_applied") is not True
            or alignment.get("scale_applied") is not False
            or grid_step.get("mode") != "rigid"
            or grid_step.get("enabled") is not True
            or grid_step.get("source_scene_id") != base["meta"].get("raw_source_scene_id")
            or grid_step.get("reference_camera_id") != alignment.get("reference_camera_id")
            or grid_step.get("matching") != alignment.get("matching")
            or alignment.get("reference_camera_id") not in camera_ids
            or not isinstance(limit, (int, float))
            or isinstance(limit, bool)
            or not np.isfinite(limit)
            or not 0.1 <= limit <= 100
            or not isinstance(angle_limit, (int, float))
            or isinstance(angle_limit, bool)
            or not np.isfinite(angle_limit)
            or not 0.01 <= angle_limit <= 20
        ):
            raise ValueError("Invalid saved rigid grid provenance")
        declared = alignment.get("view_transforms")
        if not isinstance(declared, list) or len(declared) != len(views):
            raise ValueError("Invalid per-view rigid grid transforms")
        rigid_corrections = []
        for index, camera in enumerate(camera_ids):
            value = declared[index]
            correction = RigidTransform(value["R"], value["t"])
            mapped = alignment.get("transforms", {}).get(camera, {})
            if not np.array_equal(correction.R, np.asarray(mapped.get("R"))) or not np.array_equal(
                correction.t, np.asarray(mapped.get("t"))
            ):
                raise ValueError("Saved rigid grid transforms differ from their camera assignments")
            angle = np.degrees(np.arccos(np.clip((np.trace(correction.R) - 1) / 2, -1, 1)))
            view_report = alignment["views"][camera]
            pivot = np.asarray(view_report["pivot_m"], float)
            shift = np.asarray(view_report["centroid_shift_m"], float)
            if (
                pivot.shape != (3,)
                or shift.shape != (3,)
                or not np.isfinite(pivot).all()
                or not np.isfinite(shift).all()
                or angle > angle_limit + 1e-5
                or np.linalg.norm(shift) * 1000 > limit + 1e-5
                or not np.allclose(correction.apply(pivot) - pivot, shift, atol=1e-8, rtol=1e-6)
            ):
                raise ValueError("Saved rigid grid correction exceeds its reviewed limits")
            if camera == alignment["reference_camera_id"] and (
                not np.array_equal(correction.R, np.eye(3)) or np.any(correction.t != 0)
            ):
                raise ValueError("Saved rigid grid correction moved the fixed reference")
            rigid_corrections.append(correction)
    elif alignment is not None:
        if not isinstance(alignment, dict):
            raise ValueError("Invalid saved grid translation provenance")
        offsets = np.asarray(alignment.get("view_offsets_m"), np.float32)
        camera_ids = [v["entry"]["camera_id"] for v in views]
        limit = alignment.get("max_shift_mm", 0)
        if (
            alignment.get("method")
            != ("sphere_translation_v1" if is_sphere else "nine_grid_translation_v1")
            or grid_step.get("mode", "translation") != "translation"
            or alignment.get("rotation_applied") is not False
            or alignment.get("scale_applied") is not False
            or offsets.shape != (len(views), 3)
            or not np.isfinite(offsets).all()
            or not isinstance(limit, (int, float))
            or isinstance(limit, bool)
            or not np.isfinite(limit)
            or not 0.1 <= limit <= 100
            or alignment.get("reference_camera_id") not in camera_ids
            or np.any(offsets[camera_ids.index(alignment["reference_camera_id"])] != 0)
            or np.any(np.linalg.norm(offsets, axis=1) > limit / 1000 + 1e-7)
            or grid_step.get("enabled") is not True
            or grid_step.get("source_scene_id") != base["meta"].get("raw_source_scene_id")
            or grid_step.get("reference_camera_id") != alignment["reference_camera_id"]
        ):
            raise ValueError("Invalid saved grid translation provenance")
        declared = np.asarray(
            [alignment.get("offsets_m", {}).get(camera, []) for camera in camera_ids], np.float32
        )
        if declared.shape != offsets.shape or not np.array_equal(declared, offsets):
            raise ValueError("Saved grid offsets differ from the per-view translations")
    elif grid_step.get("enabled"):
        raise ValueError("Saved grid recipe lacks its translation provenance")

    if is_sphere:
        centers = {
            camera: np.asarray(alignment["measurements"][camera]["center_m"], float)
            for camera in camera_ids
        }
        if any(c.shape != (3,) or not np.isfinite(c).all() for c in centers.values()):
            raise ValueError("Invalid saved sphere centers")
        expected = np.asarray(
            [centers[alignment["reference_camera_id"]] - centers[c] for c in camera_ids], np.float32
        )
        if not np.array_equal(expected, offsets):
            raise ValueError("Sphere translations do not match their fitted centers")

    from .robot_coordinates import metadata_robot_transform
    robot_mapping = metadata_robot_transform(base["meta"])

    def corrected(points, index):
        view_mapping = metadata_robot_transform(views[index]['cloud']['meta'])
        if (not np.array_equal(view_mapping.R, robot_mapping.R)
                or not np.array_equal(view_mapping.t, robot_mapping.t)
                or getattr(view_mapping, 'scale', 1.) != getattr(robot_mapping, 'scale', 1.)):
            points = robot_mapping.apply(view_mapping.inverse().apply(points.astype(float))).astype(np.float32)
        if rigid_corrections is None:
            return points + (getattr(robot_mapping,'scale',1.) * (robot_mapping.R @ offsets[index])).astype(np.float32)
        correction = rigid_corrections[index]
        if np.array_equal(correction.R, np.eye(3)) and np.all(correction.t == 0):
            return points
        # Source and final clouds were both mapped by B. The scene correction
        # in robot coordinates is B A B^-1, including rotation and translation.
        shared = robot_mapping.inverse().apply(points.astype(float))
        return robot_mapping.apply(correction.apply(shared)).astype(np.float32)

    source_rows = np.full(len(source), -1, np.int64)
    generated = base.get("is_generated", np.zeros(len(source), bool))
    if generated.shape != (len(source),) or generated.dtype != bool:
        raise ValueError("Invalid generated-point flags")
    direct = (
        base.get("source_view_point_indices")
        if base["meta"].get("raw_schema_version") == 1
        else None
    )
    for index, view in enumerate(views):
        ids = np.flatnonzero((source == index) & ~generated)
        if not len(ids):
            continue
        if direct is not None:
            if direct.shape != (len(source),) or direct.dtype.kind not in "iu":
                raise ValueError("Invalid measured source rows")
            rows = direct[ids]
            if np.any(rows < 0) or np.any(rows >= len(view["cloud"]["points"])):
                raise ValueError("Source row outside original view")
            expected = corrected(view["cloud"]["points"][rows], index)
            temporal = base.get("is_temporal", np.zeros(len(source), bool))
            expected_temporal = view["cloud"].get(
                "is_temporal", np.zeros(len(view["cloud"]["points"]), bool)
            )[rows]
            if (
                temporal.shape != (len(source),)
                or temporal.dtype != bool
                or not np.array_equal(temporal[ids], expected_temporal)
            ):
                raise ValueError("Temporal estimate flags differ from verified source rows")
            if expected_temporal.any():
                for field in ("temporal_support", "temporal_spread_mm"):
                    values = base.get(field)
                    if (
                        values is None
                        or values.shape != (len(source),)
                        or not np.isfinite(values).all()
                        or not np.array_equal(values[ids], view["cloud"][field][rows])
                    ):
                        raise ValueError("Temporal diagnostics differ from verified source rows")
            matches = (
                np.allclose(base["points"][ids], expected, atol=5e-7, rtol=1e-6)
                if alignment
                else np.array_equal(base["points"][ids], expected)
            )
            if not matches:
                raise ValueError("A measured result row moved away from its original source")
        else:
            distance, rows = cKDTree(view["cloud"]["points"]).query(base["points"][ids], workers=1)
            if np.any(distance != 0):
                raise ValueError(
                    "A final-cloud representative is not an exact measured source point"
                )
        colored = base.get("has_color", np.ones(len(source), bool))[ids]
        if not np.array_equal(base["colors"][ids][colored], view["cloud"]["colors"][rows][colored]):
            raise ValueError("Representative colors differ from source view")
        source_rows[ids] = rows
    if generated.any():
        parents = base.get("parents_raw_indices")
        weights = base.get("parent_weights")
        original = np.concatenate([corrected(v["cloud"]["points"], i) for i, v in enumerate(views)])
        if (
            parents is None
            or weights is None
            or parents.shape != (len(source), 3)
            or weights.shape != parents.shape
            or parents.dtype.kind not in "iu"
            or not np.isfinite(weights).all()
            or np.any(parents[generated] < 0)
            or np.any(parents[generated] >= len(original))
            or np.any(weights[generated] < 0)
            or not np.allclose(weights[generated].sum(axis=1), 1, atol=1e-6)
        ):
            raise ValueError("Invalid interpolated-point parent provenance")
        expected = np.einsum("nij,ni->nj", original[parents[generated]], weights[generated])
        if not np.allclose(expected, base["points"][generated], atol=5e-7, rtol=1e-6):
            raise ValueError(
                "Interpolated points differ from their recorded supporting measurements"
            )
    base["source_view"] = source
    return path, session, final, base, views, source_rows


def masks_to_points(base, views, source_rows, masks, inset_pixels=1, expansion_pixels=2):
    if len(masks) != len(views) or inset_pixels < 0 or expansion_pixels < 0:
        raise ValueError("Invalid view masks or margins")
    strict = np.zeros(len(base["points"]), bool)
    allowed = np.zeros_like(strict)
    raw_strict = []
    raw_allowed = []
    for i, (view, mask) in enumerate(zip(views, masks)):
        mask = np.asarray(mask)
        if mask.shape != view["frame"].rgb.shape[:2] or mask.dtype != bool:
            raise ValueError("Masks must be bool arrays on the source native RGB grid")
        binary = mask.astype(np.uint8)
        core = (
            cv2.erode(
                binary,
                np.ones((2 * inset_pixels + 1,) * 2, np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        envelope = cv2.dilate(binary, np.ones((2 * expansion_pixels + 1,) * 2, np.uint8)) > 0
        uv = view["cloud"]["color_pixels_xy"]
        valid = ((uv >= 0) & (uv < [view["frame"].rgb.shape[1], view["frame"].rgb.shape[0]])).all(
            axis=1
        ) & view["cloud"].get("has_color", np.ones(len(uv), bool))
        a = np.zeros(len(uv), bool)
        b = a.copy()
        a[valid] = core[uv[valid, 1], uv[valid, 0]]
        b[valid] = envelope[uv[valid, 1], uv[valid, 0]]
        raw_strict.append(a)
        raw_allowed.append(b)
        ids = np.flatnonzero((base["source_view"] == i) & (source_rows >= 0))
        strict[ids] = a[source_rows[ids]]
        allowed[ids] = b[source_rows[ids]]
    generated = base.get("is_generated", np.zeros(len(strict), bool))
    if generated.any():
        parents = base["parents_raw_indices"][generated]
        weights = base["parent_weights"][generated]
        strict[generated] = np.all(np.concatenate(raw_strict)[parents] | (weights == 0), axis=1)
        allowed[generated] = np.all(np.concatenate(raw_allowed)[parents] | (weights == 0), axis=1)
    strict &= base.get("has_color", np.ones(len(strict), bool))
    allowed &= base.get("has_color", np.ones(len(strict), bool))
    return strict, allowed


def bounded_expand(points, strict, allowed, radius_m=0, min_neighbors=5):
    if not np.isfinite(radius_m) or radius_m < 0 or min_neighbors < 1:
        raise ValueError("Invalid expansion radius or neighbor count")
    selected = strict.copy()
    counts = np.zeros(len(points), np.int32)
    if radius_m == 0 or not strict.any():
        return selected, counts
    seeds = points[strict]
    # Fixed seed set; no chaining. Each unique final-cloud row contributes once.
    tree = cKDTree(seeds)
    ids = np.flatnonzero(allowed & ~strict)
    for start in range(0, len(ids), 20000):
        chunk = ids[start : start + 20000]
        counts[chunk] = tree.query_ball_point(
            points[chunk], radius_m, return_length=True, workers=1
        )
    selected |= (counts >= min_neighbors) & allowed
    return selected, counts
