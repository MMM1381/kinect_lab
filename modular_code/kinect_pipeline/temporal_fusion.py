"""Native-pixel temporal estimates with explicit, verifiable burst contributors."""

from copy import copy
import json
from pathlib import Path
import numpy as np
from .raw_scene import digest
from .storage import load_frame
from .transforms import RigidTransform
from .sensor_geometry import calibrate_frame

CHUNK = 30000


def selected_xyz(frames, xy, contributors):
    """Equal weights over declared native XYZ observations, never across pixels."""
    xyz = np.stack([f.xyz_m[xy[:, 1], xy[:, 0]] for f in frames]).astype(float)
    count = contributors.sum(axis=0)
    depth = np.stack([f.depth_mm[xy[:, 1], xy[:, 0]] for f in frames])
    valid = (
        np.isfinite(xyz).all(axis=2)
        & (depth > 0)
        & (depth < 10000)
        & (xyz[..., 2] > 0)
        & (abs(xyz[..., 2] - depth / 1000) < 0.002)
    )
    if np.any(contributors & ~valid):
        raise ValueError("Temporal contributor is not a valid native measurement")
    # Invalid XYZ must not leak through zero times NaN.
    total = np.where(contributors[..., None], xyz, 0).sum(axis=0)
    return total / np.maximum(count[:, None], 1)


def fuse_view(view, step, depth_step, progress):
    frames = view["burst"]
    xy = view["arrays"]["depth_pixels_xy"]
    count = len(xy)
    total = len(frames)
    contributors = np.zeros((total, count), bool)
    support = np.zeros(count, np.uint16)
    spread = np.zeros(count, np.float32)
    accepted = np.zeros(count, bool)
    color_safe = np.zeros(count, bool)
    output = view["arrays"]["points"].copy()
    pose = json.loads(Path(view["entry"]["calibration"]).read_text(encoding="utf-8"))
    transform = RigidTransform(pose["R"], pose["t"])
    rejected_modes = rejected_spread = observations = rejected_observations = 0
    frame_valid = np.zeros(total, np.int64)
    for start in range(0, count, CHUNK):
        progress.check()
        stop = min(start + CHUNK, count)
        pixels = xy[start:stop]
        yy, xx = pixels[:, 1], pixels[:, 0]
        depths = np.stack([f.depth_mm[yy, xx] for f in frames]).astype(float)
        xyz = np.stack([f.xyz_m[yy, xx] for f in frames])
        measured = (
            (depths > 0)
            & (depths < 10000)
            & np.isfinite(xyz).all(axis=2)
            & (xyz[..., 2] > 0)
            & (np.abs(xyz[..., 2] - depths / 1000) < 0.002)
        )
        if depth_step["enabled"]:
            measured &= (depths >= depth_step["min_m"] * 1000) & (
                depths <= depth_step["max_m"] * 1000
            )
        frame_valid += measured.sum(axis=1)
        n = measured.sum(axis=0)
        order = np.argsort(np.where(measured, depths, np.inf), axis=0)
        ordered = np.take_along_axis(depths, order, axis=0)
        lower = np.maximum((n - 1) // 2, 0)
        upper = np.maximum(n // 2, 0)
        cols = np.arange(stop - start)
        median = (ordered[lower, cols] + ordered[upper, cols]) / 2
        deviation = np.where(measured, abs(depths - median), np.inf)
        mad_sorted = np.sort(deviation, axis=0)
        mad = (mad_sorted[lower, cols] + mad_sorted[upper, cols]) / 2
        # A nonzero, distance-aware floor handles MAD=0 at quantized pixels.
        tolerance = np.maximum(
            step["floor_mm"] * np.maximum(1.0, (median / 1000) ** 2), step["sigma"] * 1.4826 * mad
        )
        inliers = measured & (abs(depths - median) <= tolerance)
        k = inliers.sum(axis=0)
        average = np.where(inliers, depths, 0).sum(axis=0) / np.maximum(k, 1)
        std = np.sqrt(
            np.where(inliers, (depths - average) ** 2, 0).sum(axis=0) / np.maximum(k - 1, 1)
        )
        # Two well-supported, separated surfaces are not averaged together.
        sorted_valid = np.sort(np.where(measured, depths, np.inf), axis=0)
        with np.errstate(invalid="ignore"):
            gaps = np.diff(sorted_valid, axis=0)
        left = np.arange(1, total)[:, None]
        right = n[None] - left
        minority = np.maximum(2, np.ceil(step["minority_fraction"] * n))[None]
        multimodal = np.any(
            (gaps > step["surface_gap_mm"]) & (left >= minority) & (right >= minority), axis=0
        )
        enough = k >= np.maximum(step["min_samples"], np.ceil(step["fraction"] * total))
        ok = (
            enough
            & (std <= step["max_std_mm"])
            & (~multimodal if step["reject_multimodal"] else True)
        )
        chosen = inliers.copy()
        if step["method"] == "median":
            selected_order = np.argsort(np.where(inliers, depths, np.inf), axis=0)
            chosen[:] = False
            chosen[selected_order[np.maximum((k - 1) // 2, 0), cols], cols] = True
            chosen[selected_order[np.maximum(k // 2, 0), cols], cols] = True
        chosen[:, ~ok] = False
        native = selected_xyz(frames, pixels, chosen)
        output[start:stop][ok] = transform.apply(native[ok]).astype(np.float32)
        uv = np.stack([f.color_uv[yy, xx] for f in frames])
        reference_uv = view["reference"].color_uv[yy, xx]
        h, w = view["reference"].rgb.shape[:2]
        mapped = (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
        consistent_uv = mapped & (
            np.linalg.norm(uv - reference_uv[None], axis=2) <= step["color_motion_px"]
        )
        color_safe[start:stop] = np.all(~inliers | consistent_uv, axis=0) & ok
        contributors[:, start:stop] = chosen
        support[start:stop] = k
        spread[start:stop] = std
        accepted[start:stop] = ok
        rejected_modes += int((enough & multimodal).sum())
        rejected_spread += int((enough & (std > step["max_std_mm"])).sum())
        observations += int(measured.sum())
        rejected_observations += int((measured & ~inliers).sum())
    summary = dict(
        camera_id=view["entry"]["camera_id"],
        frames=total,
        reference_pixels=count,
        accepted_pixels=int(accepted.sum()),
        rejected_pixels=int((~accepted).sum()),
        rejected_multimodal=rejected_modes,
        rejected_spread=rejected_spread,
        rejected_observations=rejected_observations,
        valid_observations=observations,
        median_support=float(np.median(support[accepted])) if accepted.any() else 0.0,
        spread_p50_mm=float(np.median(spread[accepted])) if accepted.any() else None,
        spread_p95_mm=float(np.percentile(spread[accepted], 95)) if accepted.any() else None,
        uncertain_color_pixels=int((accepted & ~color_safe).sum()),
        per_frame_valid_fraction=(frame_valid / max(count, 1)).tolist(),
    )
    return dict(
        points=output,
        temporal_contributors=contributors,
        temporal_support=support,
        temporal_spread_mm=spread,
        is_temporal=accepted,
        color_safe=color_safe,
        report=summary,
    )


def apply_fusion(raw, step, depth_step, progress, cache):
    key = (id(raw), json.dumps([step, depth_step], sort_keys=True))
    if cache.get("key") != key:
        sources = []
        for view in raw.views:
            progress.log(
                f"Fusing preserved native measurements for camera {view['entry']['camera_id']}…"
            )
            sources.append(fuse_view(view, step, depth_step, progress))
        cache.clear()
        cache.update(key=key, sources=sources)
    sources = cache["sources"]
    derived = copy(raw)
    derived.points = np.concatenate([s["points"] for s in sources])
    report = dict(
        method="native_pixel_temporal_v1",
        estimator=step["method"],
        views=[s["report"] for s in sources],
        physical_accuracy_verified=False,
        reference_footprint_only=True,
    )
    return derived, sources, report


def write_sources(entries, sources, folder, step):
    """Save derived per-view source rows; keep original archives and mappings."""
    result = []
    for index, (entry, source) in enumerate(zip(entries, sources)):
        with np.load(entry["cloud"], allow_pickle=False) as bundle:
            arrays = {k: bundle[k].copy() for k in bundle.files}
        metadata = json.loads(str(arrays["metadata"]))
        metadata.update(
            preprocessing_applied=True,
            temporal_fusion=dict(
                method="native_pixel_temporal_v1",
                settings=step,
                burst=entry["burst"],
                calibration=entry["calibration"],
                calibration_sha256=entry["calibration_sha256"],
                raw_cloud=entry["cloud"],
                raw_cloud_sha256=entry["cloud_sha256"],
                weights="equal over temporal_contributors; median selects the middle one or two depth observations",
                reference_footprint_only=True,
                physical_accuracy_verified=False,
            ),
        )
        for key in (
            "points",
            "temporal_contributors",
            "temporal_support",
            "temporal_spread_mm",
            "is_temporal",
        ):
            arrays[key] = source[key]
        # This remains the reference RGB lookup, with uncertain color suppressed.
        arrays["has_color"] &= source["color_safe"]
        arrays["colors"][~arrays["has_color"]] = 128
        arrays["color_pixel_xyz"][:] = np.nan
        colored = arrays["has_color"]
        uv = arrays["color_pixels_xy"][colored]
        arrays["color_pixel_xyz"][uv[:, 1], uv[:, 0]] = arrays["points"][colored]
        arrays["metadata"] = json.dumps(metadata)
        target = folder / f"camera_{index+1}" / "temporal.npz"
        target.parent.mkdir(parents=True)
        np.savez_compressed(target, **arrays)
        result.append(dict(entry, cloud=str(target), cloud_sha256=digest(target)))
    return result


def verify_source(cloud):
    """Reconstruct saved estimates from hash-verified original burst observations."""
    evidence = cloud["meta"].get("temporal_fusion")
    if not evidence:
        return
    if evidence.get("method") != "native_pixel_temporal_v1":
        raise ValueError("Unknown temporal source version")
    if (
        digest(evidence["raw_cloud"]) != evidence["raw_cloud_sha256"]
        or digest(evidence["calibration"]) != evidence["calibration_sha256"]
    ):
        raise ValueError("Original temporal source or calibration changed")
    with np.load(evidence["raw_cloud"], allow_pickle=False) as bundle:
        xy = bundle["depth_pixels_xy"].copy()
        original = bundle["points"].copy()
        if not np.array_equal(cloud["depth_pixels_xy"], xy) or not np.array_equal(
            cloud["color_pixels_xy"], bundle["color_pixels_xy"]
        ):
            raise ValueError("Temporal estimate changed native pixel provenance")
    frames = []
    for entry in evidence["burst"]:
        if digest(entry["path"]) != entry["sha256"]:
            raise ValueError("Temporal parent frame changed")
        frame = load_frame(entry["path"])
        if (
            frame.metadata["sensor_id"] != cloud["meta"]["sensor_id"]
            or frame.metadata["pose_id"] != cloud["meta"]["pose_id"]
        ):
            raise ValueError("Temporal burst mixes sensors or mountings")
        frames.append(frame)
    selected = cloud["temporal_contributors"]
    flags = cloud["is_temporal"]
    support = cloud["temporal_support"]
    if (
        selected.dtype != bool
        or selected.shape != (len(frames), len(xy))
        or flags.dtype != bool
        or flags.shape != (len(xy),)
        or support.shape != flags.shape
        or np.any(selected.sum(0) > support)
        or np.any(support > len(frames))
        or not np.array_equal(selected.any(0), flags)
    ):
        raise ValueError("Invalid temporal contributor provenance")
    pose = json.loads(Path(evidence["calibration"]).read_text(encoding="utf-8"))
    frames = [calibrate_frame(frame, pose.get("sensor_geometry")) for frame in frames]
    transform = RigidTransform(pose["R"], pose["t"])
    expected = original.copy()
    for start in range(0, len(xy), CHUNK):
        stop = min(start + CHUNK, len(xy))
        valid = flags[start:stop]
        p = selected_xyz(frames, xy[start:stop], selected[:, start:stop])
        expected[start:stop][valid] = transform.apply(p[valid]).astype(np.float32)
    from .robot_coordinates import metadata_robot_transform
    expected = metadata_robot_transform(cloud["meta"]).apply(expected.astype(float)).astype(np.float32)
    if not np.allclose(expected, cloud["points"], atol=5e-7, rtol=1e-6):
        raise ValueError("Temporal estimates differ from their declared native measurements")
