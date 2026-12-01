"""Box-prompted SAM masks and capture-local object IDs on native RGB grids."""

import json
from threading import Lock

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .lab import record
from .lab_store import identifier
from .overlays import box_records
from .raw_scene import digest
from .segmentation.selection import rows_in_mask
from .storage import load_frame, write_json


MASK_COLORS = (
    "#29c8a5", "#ff9d5c", "#a792ff", "#56b8ff",
    "#f16f98", "#e1cf59", "#70d279", "#e78ddd",
)


def assign_masks(masks, markers, boxes):
    """Match IDs to masks, using the prompt boxes to resolve overlapping masks."""
    if not len(masks) == len(markers) == len(boxes):
        raise ValueError("Place one ID inside each mask.")
    if not markers:
        return {}

    height, width = masks.shape[1:]
    positions = np.array([(marker["x"] * width, marker["y"] * height) for marker in markers])
    x, y = np.minimum(positions.astype(int), [width - 1, height - 1]).T
    inside = masks[:, y, x].T
    for marker, matches in zip(markers, inside):
        if not matches.any():
            raise ValueError(f"Place the center of ID {marker['id']} inside its mask.")

    bounds = np.asarray(boxes, dtype=float)
    low, high = bounds[:, :2], bounds[:, 2:]
    centers = (low + high) / 2
    displacement = (positions[:, None] - centers) / np.maximum(high - low, 1)
    costs = np.where(inside, np.sum(displacement**2, axis=-1), np.inf)
    try:
        ids, indices = linear_sum_assignment(costs)
    except ValueError as error:
        raise ValueError("The ID markers cannot be matched one-to-one with the masks. Check their placement.") from error
    return {int(index): markers[row]["id"] for row, index in zip(ids, indices)}


def _write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path.name}")


def _write_preview(path, masks, shape):
    preview = np.zeros((*shape, 4), np.uint8)
    for index, mask in enumerate(masks):
        color = bytes.fromhex(MASK_COLORS[index % len(MASK_COLORS)][1:])
        preview[mask] = (*reversed(color), 104)
    _write_png(path, preview)


class OverlayMasks:
    def __init__(self, overlays, segmenter):
        self.overlays = overlays
        self.lab = overlays.lab
        self.store = overlays.store
        self.segmenter = segmenter
        self.publish_lock = Lock()

    def current(self, scene):
        """Get the latest published mask revision for each camera."""
        revisions = {}
        for value in self.store.list("overlay_masks", scene["workspace_id"]):
            camera_id = value["camera_id"]
            if (value["scene_id"] == scene["id"] and camera_id not in revisions
                    and value["capture_id"] == scene["captures"].get(camera_id)):
                revisions[camera_id] = value
        return revisions

    @staticmethod
    def object_ids(revisions):
        return sorted({mask["object_id"] for revision in revisions.values() for mask in revision["masks"]})

    def reference(self, scene, camera_id):
        capture = self.overlays.capture(scene, camera_id)
        image_path = self.overlays.image(capture)
        frame_path = self.store.artifact(capture["frame"])
        reference_sha256 = digest(frame_path)
        image_sha256 = digest(image_path)
        rgb = load_frame(frame_path).rgb
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or not np.array_equal(image[..., ::-1], rgb):
            raise ValueError("The displayed RGB image differs from the saved reference frame")
        return rgb, dict(scene_id=scene["id"], camera_id=camera_id, capture_id=capture["id"],
                         shape=list(rgb.shape[:2]), image_sha256=image_sha256,
                         reference_sha256=reference_sha256)

    def infer(self, rgb, boxes, progress):
        height, width = rgb.shape[:2]
        prompts = box_records(boxes, width, height)
        if not prompts:
            raise ValueError("Draw at least one box around a visible object")
        masks, details = self.segmenter.segment(
            rgb, "object", "object", progress, sam_variant="b", boxes=prompts,
        )
        if masks.dtype != bool or masks.shape != (len(prompts), height, width):
            raise ValueError("SAM must return one native RGB mask per box")
        progress.check()
        return masks, dict(boxes=[prompt["box"] for prompt in prompts], sam_variant="b",
                           sam_model=details.get("sam_model"))

    def generate(self, scene, camera_id, boxes, progress):
        rgb, reference = self.reference(scene, camera_id)
        masks, model = self.infer(rgb, boxes, progress)
        folder = self.store.directory(scene["workspace_id"], "overlay_candidates", identifier())
        folder.mkdir(parents=True)
        candidates = folder / "candidates.npz"
        np.savez_compressed(candidates, masks=masks)
        preview_path = folder / "preview.png"
        _write_preview(preview_path, masks, rgb.shape[:2])
        return dict(
            **reference, **model,
            candidates=self.store.relative(candidates), candidates_sha256=digest(candidates),
            preview=self.store.relative(preview_path),
            empty_boxes=[i + 1 for i, mask in enumerate(masks) if not mask.any()],
        )

    def save(self, scene, camera_id, job_id):
        job = self.lab.owned("job", job_id, scene["workspace_id"])
        if job["action"] != "overlay-sam" or job["status"] != "complete":
            raise ValueError("Generate SAM masks for this view before saving")
        result = job["result"]
        capture = self.overlays.capture(scene, camera_id)
        if (result["scene_id"], result["camera_id"], result["capture_id"]) != (
            scene["id"], camera_id, capture["id"],
        ):
            raise ValueError("These SAM masks belong to a different capture or camera")
        image = self.overlays.image(capture)
        if (digest(image) != result["image_sha256"]
                or digest(self.store.artifact(capture["frame"])) != result["reference_sha256"]):
            raise ValueError("The original RGB reference changed after SAM inference")
        state = self.overlays.read_state(image)
        if not state or state.get("boxes") != result["boxes"]:
            raise ValueError("The boxes changed. Generate SAM masks from the current boxes.")
        if result["empty_boxes"]:
            boxes = ", ".join(map(str, result["empty_boxes"]))
            raise ValueError(f"SAM returned an empty mask for boxes {boxes}. Redraw those boxes.")
        candidates = self.store.artifact(result["candidates"])
        if digest(candidates) != result["candidates_sha256"]:
            raise ValueError("The generated masks changed. Run SAM again.")
        with np.load(candidates, allow_pickle=False) as arrays:
            masks = arrays["masks"]
        assignments = assign_masks(masks, state["ids"], result["boxes"])
        with self.publish_lock:
            existing = self.current(scene).get(camera_id)
            if existing and not any("episode_update" in mask for mask in existing["masks"]):
                existing = None
            return self._publish(scene, result, masks, assignments, existing)

    def publish_update(self, scene, result, mask, object_id, provenance):
        with self.publish_lock:
            existing = self.current(scene).get(result["camera_id"])
            return self._publish(scene, result, [mask], {0: object_id}, existing, provenance)

    def _publish(self, scene, result, masks, assignments, existing=None, provenance=None):
        value = record(
            scene["workspace_id"], masks=[],
            **{key: result[key] for key in (
                "scene_id", "camera_id", "capture_id", "shape", "boxes", "image_sha256",
                "reference_sha256", "sam_variant", "sam_model",
            )},
        )
        folder = self.store.directory(scene["workspace_id"], "overlay_masks", scene["id"]) / value["id"]
        folder.mkdir(parents=True)
        if existing:
            if existing["reference_sha256"] != value["reference_sha256"]:
                raise ValueError("Existing masks use a different reference image")
            value["masks"].extend(m for m in existing["masks"] if m["object_id"] not in assignments.values())
        for index, object_id in sorted(assignments.items(), key=lambda item: item[1]):
            path = folder / f"id_{object_id}.png"
            _write_png(path, masks[index].astype(np.uint8) * 255)
            value["masks"].append(dict(
                object_id=object_id, box_number=index + 1,
                box_xyxy=result["boxes"][index],
                path=self.store.relative(path), sha256=digest(path),
            ))
            if provenance is not None:
                value["masks"][-1]["episode_update"] = provenance
        value["masks"].sort(key=lambda item: item["object_id"])
        if provenance is None and not existing:
            value["preview"] = result["preview"]
        else:
            preview = folder / "preview.png"
            _write_preview(preview, (self.read_mask(m, value["shape"]) for m in value["masks"]), value["shape"])
            value["preview"] = self.store.relative(preview)
        write_json(folder / "manifest.json", value)
        value["manifest"] = self.store.relative(folder / "manifest.json")
        return self.store.save("overlay_masks", value)

    def read_mask(self, mask, shape):
        path = self.store.artifact(mask["path"])
        if digest(path) != mask["sha256"]:
            raise ValueError("A saved ID mask changed. Restore it or save the annotation again.")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != tuple(shape):
            raise ValueError("A saved ID mask does not match its native RGB grid")
        return image > 0

    def select(self, raw, object_id, revision_ids, has_color, progress):
        revisions = {
            view["camera_id"]: view
            for view in (self.store.get("overlay_masks", revision_id) for revision_id in revision_ids)
        }
        selected = np.zeros(len(raw.points), bool)
        report = []
        for view in raw.views:
            progress.check()
            entry = view["entry"]
            revision = revisions.get(entry["camera_id"])
            if not revision:
                continue
            mask = next((m for m in revision["masks"] if m["object_id"] == object_id), None)
            if not mask:
                continue
            if (revision["scene_id"] != raw.manifest["scene_id"]
                    or revision["capture_id"] != entry["capture_id"]
                    or revision["reference_sha256"] != entry["reference_sha256"]):
                raise ValueError("Saved ID masks do not match the preserved RGB reference")
            image = self.read_mask(mask, view["reference"].rgb.shape[:2])
            start, count = entry["raw_offset"], entry["raw_count"]
            rows = slice(start, start + count)
            selected[rows] = rows_in_mask(view, image, has_color[rows])
            report.append(dict(
                camera_id=entry["camera_id"], revision_id=revision["id"],
                selected_native_rows=int(selected[rows].sum()), **mask,
            ))
        if not report:
            raise ValueError(f"ID {object_id} has no saved masks for this capture")
        return selected, dict(object_id=object_id, views=report)
