"""Versioned, unfiltered scene archives. Native burst bundles remain immutable."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

from .acquisition import Progress
from .storage import load_frame, save_ply, write_json
from .transforms import RigidTransform
from .sensor_geometry import calibrate_frame, geometry_digest
from .viewer import create_viewer

RAW_VERSION = 1


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def measured_grid(frame):
    """A no-return/sentinel value is not a point; user quality filters come later."""
    return (
        (frame.depth_mm > 0)
        & (frame.depth_mm < 10000)
        & np.isfinite(frame.xyz_m).all(axis=2)
        & (frame.xyz_m[..., 2] > 0)
        & (np.abs(frame.xyz_m[..., 2] - frame.depth_mm / 1000.0) < 0.002)
    )


def mapped_colors(frame, valid):
    u, v = frame.color_uv[..., 0], frame.color_uv[..., 1]
    color_h,color_w = frame.rgb.shape[:2]
    inside = valid & (u >= 0) & (u < color_w) & (v >= 0) & (v < color_h)
    yy, xx = np.nonzero(inside)
    cell = v[yy, xx] * color_w + u[yy, xx]
    order = np.lexsort((xx, yy, frame.depth_mm[yy, xx], cell))
    chosen = order[np.r_[True, np.diff(cell[order]) != 0]] if len(order) else order
    colored = np.zeros_like(valid)
    colored[yy[chosen], xx[chosen]] = True
    rgb = np.full((*valid.shape, 3), 128, np.uint8)
    rgb[inside] = frame.rgb[v[inside], u[inside]]
    rgb[~colored] = 128
    return rgb, colored


def archive_scene(lab, workspace_id, scene, progress=None):
    """Snapshot every burst frame and calibration; concatenate without reduction."""
    from .lab_store import identifier

    progress = progress or Progress()
    root = lab.store.directory(workspace_id, "raw_scenes", scene["id"]) / identifier()
    root.mkdir(parents=True)
    views, chunks = [], []
    offset = 0
    for view_index, camera_id in enumerate(scene["camera_ids"]):
        progress.check()
        progress.log(f"Archiving raw measurements from camera {camera_id}…")
        capture = lab.owned("capture", scene["captures"][camera_id], workspace_id)
        profile = lab.owned("calibration", scene["calibrations"][camera_id], workspace_id)
        if capture["calibration_id"] != profile["id"]:
            raise ValueError("Capture does not match the scene calibration snapshot")
        if capture.get("sensor_geometry_sha256") != profile.get("sensor_geometry_sha256"):
            raise ValueError("Scene capture and camera calibration use different sensor geometry")
        calibration = lab.calibration_file(profile)
        frame, burst = lab.frames(capture)
        frame_path = lab.store.artifact(capture["frame"])
        paths = sorted(
            frame_path.parent.parent.glob("pair_*/frame.npz"),
            key=lambda p: int(p.parent.name.split("_")[-1]),
        )
        if len(paths) < 3 or len(paths) != len(burst):
            raise ValueError("The complete native burst must be available for a raw scene")
        valid = measured_grid(frame)
        yy, xx = np.nonzero(valid)
        if not len(yy):
            raise ValueError("No finite measured depth points in this camera capture")
        pose = RigidTransform(profile["R"], profile["t"])
        points = pose.apply(frame.xyz_m[valid]).astype(np.float32)
        rgb, colored = mapped_colors(frame, valid)
        uv = frame.color_uv[valid].copy()
        has_color = colored[valid]
        uv[~has_color] = -1
        pixel_xyz = np.full(frame.rgb.shape, np.nan, np.float32)
        pixel_xyz[uv[has_color, 1], uv[has_color, 0]] = points[has_color]
        metadata = dict(
            frame="shared:" + scene["shared_frame_id"],
            units="meters",
            frame_kind="shared",
            shared_frame_handedness='right',
            shared_frame_id=scene["shared_frame_id"],
            scene_id=scene["id"],
            sensor_id=capture["sensor_id"],
            sensor_type=frame.metadata.get("sensor_type","kinect_v1"),
            native_depth_size=[frame.depth_mm.shape[1],frame.depth_mm.shape[0]],
            native_color_size=[frame.rgb.shape[1],frame.rgb.shape[0]],
            pose_id=capture["pose_id"],
            source_frame_hashes=frame.metadata["array_sha256"],
            calibration_sha256=digest(calibration),
            calibration_id=profile["id"],
            sensor_geometry_sha256=profile.get("sensor_geometry_sha256"),
            calibration_report=profile["report"],
            synthetic=scene["synthetic"],
            raw_schema_version=RAW_VERSION,
            physical_accuracy_verified=False,
            contains_interpolated_points=False,
            preprocessing_applied=False,
        )
        folder = root / f"camera_{camera_id}"
        folder.mkdir()
        snapshot = folder / "calibration.json"
        snapshot.write_bytes(calibration.read_bytes())
        cloud = folder / "raw.npz"
        arrays = dict(
            points=points,
            colors=rgb[valid],
            has_color=has_color,
            depth_pixels_xy=np.column_stack((xx, yy)).astype(np.int32),
            color_pixels_xy=uv,
            color_pixel_xyz=pixel_xyz,
            accepted_depth_mask=valid,
            geometry_mask=valid,
            metadata=json.dumps(metadata),
        )
        np.savez_compressed(cloud, **arrays)
        chunks.append(arrays)
        views.append(
            dict(
                camera=lab.workspace(workspace_id)["cameras"][camera_id]["name"],
                camera_id=camera_id,
                frame=str(frame_path),
                cloud=str(cloud),
                calibration=str(snapshot),
                calibration_sha256=digest(snapshot),
                calibration_id=profile["id"],
                capture_id=capture["id"],
                raw_offset=offset,
                raw_count=len(points),
                burst=[dict(path=str(p), sha256=digest(p)) for p in paths],
                reference_sha256=digest(frame_path),
                cloud_sha256=digest(cloud),
            )
        )
        offset += len(points)
    progress.check()
    points = np.concatenate([c["points"] for c in chunks])
    colors = np.concatenate([c["colors"] for c in chunks])
    source_view = np.concatenate(
        [np.full(len(c["points"]), i, np.int16) for i, c in enumerate(chunks)]
    )
    metadata = dict(
        json.loads(chunks[0]["metadata"]),
        inputs=[v["cloud"] for v in views],
        views=len(views),
        points=len(points),
        voxel_m=None,
        calibration_checks_passed_for_all_views=all(
            json.loads(c["metadata"])["calibration_report"]["numerical_checks_passed"]
            for c in chunks
        ),
        input_calibration_reports=[json.loads(c["metadata"])["calibration_report"] for c in chunks],
        note="Finite native measurements, transformed to the saved shared frame. No quality filtering or voxel reduction.",
    )
    final = root / "raw.npz"
    np.savez_compressed(
        final,
        points=points,
        colors=colors,
        source_view=source_view,
        source_view_point_indices=np.concatenate([np.arange(len(c["points"])) for c in chunks]),
        has_color=np.concatenate([c["has_color"] for c in chunks]),
        metadata=json.dumps(metadata),
    )
    save_ply(final.with_suffix(".ply"), points, colors)
    viewer = create_viewer(final, open_browser=False)
    manifest = dict(
        status="complete",
        raw_schema_version=RAW_VERSION,
        scene_id=scene["id"],
        shared_frame_id=scene["shared_frame_id"],
        synthetic=scene["synthetic"],
        final_cloud=str(final),
        final_cloud_sha256=digest(final),
        views=views,
        physical_accuracy_verified=False,
    )
    write_json(root / "source.json", manifest)
    # The usual session contract keeps raw and later processed scenes usable by
    # object masks, pixel lookup, robot exports, and the existing history viewer.
    write_json(root / "session.json", manifest)
    progress.check()
    value = dict(
        scene,
        status="complete",
        scene_kind="raw",
        raw_schema_version=RAW_VERSION,
        raw_manifest=lab.store.relative(root / "source.json"),
        raw_manifest_sha256=digest(root / "source.json"),
        session=lab.store.relative(root / "session.json"),
        cloud=lab.store.relative(final),
        ply=lab.store.relative(final.with_suffix(".ply")),
        viewer=lab.store.relative(viewer),
    )
    with lab.store.transaction() as tx:
        if tx.get("scene", scene["id"])["captures"] != scene["captures"]:
            raise ValueError(
                "Scene changed during raw archival; archive its current captures again"
            )
        return tx.put("scene", value, replace=True)


@dataclass
class RawData:
    manifest: dict
    views: list
    points: np.ndarray
    colors: np.ndarray
    has_color: np.ndarray
    source_view: np.ndarray
    source_rows: np.ndarray
    grids: list

    @property
    def frame_id(self):
        return self.manifest["shared_frame_id"]


def load_raw(manifest_path, expected_hash, progress=None):
    progress = progress or Progress()
    path = Path(manifest_path)
    if digest(path) != expected_hash:
        raise ValueError("Raw source manifest changed; restore the original archive")
    manifest = json.loads(path.read_text())
    if manifest.get("raw_schema_version") != RAW_VERSION:
        raise ValueError("The processing editor requires a new raw-format capture")
    if digest(manifest["final_cloud"]) != manifest["final_cloud_sha256"]:
        raise ValueError("The archived raw scene cloud changed")
    views, points, colors, colored, sources, rows, grids = [], [], [], [], [], [], []
    offset = 0
    for index, entry in enumerate(manifest["views"]):
        progress.check()
        progress.log(f'Loading preserved burst {index+1}/{len(manifest["views"])}…')
        if (
            digest(entry["calibration"]) != entry["calibration_sha256"]
            or digest(entry["cloud"]) != entry["cloud_sha256"]
        ):
            raise ValueError("Raw cloud or saved calibration changed")
        frames = []
        calibration = json.loads(Path(entry["calibration"]).read_text())
        sensor_geometry = calibration.get("sensor_geometry")
        if sensor_geometry and geometry_digest(sensor_geometry) != calibration.get("sensor_geometry_sha256"):
            raise ValueError("Archived sensor geometry snapshot changed")
        for item in entry["burst"]:
            progress.check()
            if digest(item["path"]) != item["sha256"]:
                raise ValueError("A preserved burst frame changed")
            frames.append(calibrate_frame(load_frame(item["path"]), sensor_geometry))
        reference = next(
            (
                f
                for f, item in zip(frames, entry["burst"])
                if Path(item["path"]) == Path(entry["frame"])
            ),
            None,
        )
        if reference is None or len(frames) < 3:
            raise ValueError("Raw archive lacks its complete reference burst")
        times = [f.metadata["depth_timestamp_ms"] for f in frames]
        if (
            len(set(times)) != len(times)
            or any(b <= a for a, b in zip(times, times[1:]))
            or max(times) - min(times) > 5000
        ):
            raise ValueError("Temporal processing requires a short, ordered stationary burst")
        if any(
            f.metadata["sensor_id"] != reference.metadata["sensor_id"]
            or f.metadata["pose_id"] != reference.metadata["pose_id"]
            or f.metadata["capture_id"] != reference.metadata["capture_id"]
            for f in frames
        ):
            raise ValueError("Raw burst mixes sensors or mountings")
        with np.load(entry["cloud"], allow_pickle=False) as bundle:
            arrays = {k: bundle[k].copy() for k in bundle.files}
        cloud_meta = json.loads(str(arrays["metadata"]))
        if cloud_meta.get("sensor_geometry_sha256") != calibration.get("sensor_geometry_sha256"):
            raise ValueError("Raw cloud uses another sensor geometry profile")
        count = len(arrays["points"])
        if entry["raw_offset"] != offset or entry["raw_count"] != count:
            raise ValueError("Raw source-row offsets changed")
        grid = np.full(reference.depth_mm.shape, -1, np.int64)
        xy = arrays["depth_pixels_xy"]
        grid[xy[:, 1], xy[:, 0]] = offset + np.arange(count)
        grids.append(grid)
        views.append(dict(entry=entry, reference=reference, burst=frames, arrays=arrays))
        points.append(arrays["points"])
        colors.append(arrays["colors"])
        colored.append(arrays["has_color"])
        sources.append(np.full(count, index, np.int16))
        rows.append(np.arange(count, dtype=np.int64))
        offset += count
    return RawData(
        manifest,
        views,
        np.concatenate(points),
        np.concatenate(colors),
        np.concatenate(colored),
        np.concatenate(sources),
        np.concatenate(rows),
        grids,
    )
