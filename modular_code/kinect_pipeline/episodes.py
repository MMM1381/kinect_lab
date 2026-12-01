"""Ordered raw captures and SAM mask updates for stationary objects."""

import math

import cv2
import numpy as np

from .lab import record
from .lab_store import now


def expanded_box(mask, percent):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h:
        raise ValueError("The prior mask is empty")
    height, width = mask.shape
    dx = max(12, math.ceil(w * percent / 100)) if percent else 0
    dy = max(12, math.ceil(h * percent / 100)) if percent else 0
    return [max(0, x - dx), max(0, y - dy), min(width, x + w + dx), min(height, y + h + dy)]


def saved_box(entry, revision, mask):
    if entry.get("box_xyxy") is not None:
        return entry["box_xyxy"]
    number, boxes = entry.get("box_number"), revision.get("boxes", [])
    if type(number) is int and 1 <= number <= len(boxes):
        return boxes[number - 1]
    return expanded_box(mask, 0)


def clip_to_box(mask, box):
    x0, y0, x1, y1 = box
    clipped = np.zeros_like(mask)
    clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return clipped


def anchored_mask(candidate, prior, box, *, restrict_prior=False):
    clipped = clip_to_box(candidate, box)
    if restrict_prior:
        prior = clip_to_box(prior, box)
    prior_size = np.count_nonzero(prior)
    if not prior_size:
        return np.zeros_like(clipped), 0.0
    _, components = cv2.connectedComponents(clipped.astype(np.uint8))
    anchored = np.unique(components[prior & clipped])
    mask = np.isin(components, anchored)
    coverage = np.count_nonzero(prior & mask) / prior_size
    return mask, coverage


class Episodes:
    def __init__(self, processing):
        self.processing = processing
        self.masks = processing.overlay_masks
        self.lab = processing.lab
        self.store = self.lab.store

    def create(self, workspace_id, scene_id, name):
        source = self.processing.source(workspace_id, scene_id)
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise ValueError("Enter an episode name up to 120 characters")
        return self.store.save("episode", record(
            workspace_id, name=name.strip(), shared_frame_id=source["shared_frame_id"],
            steps=[dict(scene_id=source["id"], removed_id=None)],
        ))

    def append(self, workspace_id, episode_id, scene_id, removed_id):
        return self._append(workspace_id, episode_id, scene_id, removed_id)

    def observe(self, workspace_id, episode_id, scene_id):
        return self._append(workspace_id, episode_id, scene_id, None, observation=True)

    def _append(self, workspace_id, episode_id, scene_id, removed_id, observation=False):
        episode = self.lab.owned("episode", episode_id, workspace_id)
        start = self.processing.source(workspace_id, episode["steps"][0]["scene_id"])
        scene = self.processing.source(workspace_id, scene_id)
        if scene["shared_frame_id"] != episode["shared_frame_id"]:
            raise ValueError("Add a capture from the episode's shared camera frame")
        initial_ids = self.masks.object_ids(self.masks.current(start))
        with self.store.transaction() as tx:
            episode = tx.get("episode", episode_id)
            steps = episode["steps"]
            if any(step["scene_id"] == scene["id"] for step in steps):
                raise ValueError("This capture is already in the episode")
            if scene["created_at"] < tx.get("scene", steps[-1]["scene_id"])["created_at"]:
                raise ValueError("Choose a capture taken after the preceding episode step")
            object_ids = episode.get("object_ids", initial_ids)
            if not observation and (type(removed_id) is not int or removed_id not in set(object_ids) - {s["removed_id"] for s in steps}):
                raise ValueError("Choose a remaining episode ID that was removed before this capture")
            episode["object_ids"] = object_ids
            steps.append(dict(scene_id=scene["id"], removed_id=removed_id))
            episode["updated_at"] = now()
            return tx.put("episode", episode, replace=True)

    def workspace_state(self, workspace_id):
        episodes = self.store.list("episode", workspace_id)
        if not episodes:
            return []
        scene_ids = {step["scene_id"] for episode in episodes for step in episode["steps"]}
        current = {scene_id: {} for scene_id in scene_ids}
        for value in self.store.list("overlay_masks", workspace_id):
            if value["scene_id"] in current:
                current[value["scene_id"]].setdefault(value["camera_id"], value)
        for episode in episodes:
            for step in episode["steps"]:
                step["available_ids"] = self.masks.object_ids(current[step["scene_id"]])
            episode.setdefault("object_ids", episode["steps"][0]["available_ids"])
        return episodes

    def prepare_update(self, workspace_id, episode_id, scene_id, object_id, expansion):
        episode = self.lab.owned("episode", episode_id, workspace_id)
        steps = episode["steps"]
        if len(steps) < 2 or steps[-1]["scene_id"] != scene_id:
            raise ValueError("Add a fresh capture and update the latest episode step")
        if type(object_id) is not int or not 0 <= object_id <= 999:
            raise ValueError("Choose an object ID to update")
        if type(expansion) is not int or (expansion != 0 and not 10 <= expansion <= 100):
            raise ValueError(
                "Choose 0% to reuse the saved box, or an expansion between 10% and 100% per side"
            )
        scenes = [self.processing.source(workspace_id, step["scene_id"]) for step in steps]
        if object_id not in episode["object_ids"] or object_id in {s["removed_id"] for s in steps}:
            raise ValueError("Choose a remaining ID from the initial annotations")
        return episode, scenes

    def _prior(self, history, camera_id, capture, shape, object_id, reuse_box=False):
        for scene, revisions in history:
            revision = revisions.get(camera_id)
            if not revision or revision["shape"] != shape:
                continue
            prior_capture = self.masks.overlays.capture(scene, camera_id)
            if not capture.get("pose_id") or capture["pose_id"] != prior_capture.get("pose_id"):
                continue
            mask = next((item for item in revision["masks"] if item["object_id"] == object_id), None)
            if mask and (not reuse_box or not mask.get("episode_update", {}).get("expansion_percent")):
                return scene, revision, mask
        return None

    def update(self, episode, scenes, object_id, expansion, progress):
        latest = scenes[-1]
        reuse_box = expansion == 0
        history = [(scene, self.masks.current(scene)) for scene in reversed(scenes[:-1])]
        ready, pending = [], []
        for camera_id in latest["camera_ids"]:
            progress.check()
            progress.log(f"Updating ID {object_id} in camera {camera_id}…")
            capture = self.masks.overlays.capture(latest, camera_id)
            if not any(camera_id in revisions for _, revisions in history):
                pending.append(dict(camera_id=camera_id, reason="No prior mask for this camera. Annotate this view if the object is visible."))
                continue
            rgb, reference = self.masks.reference(latest, camera_id)
            prior = self._prior(history, camera_id, capture, reference["shape"], object_id, reuse_box)
            if prior is None:
                pending.append(dict(camera_id=camera_id, reason="No earlier mask for this ID on a matching camera mounting and RGB grid."))
                continue
            source, revision, entry = prior
            previous_mask = self.masks.read_mask(entry, reference["shape"])
            box = saved_box(entry, revision, previous_mask) if reuse_box else expanded_box(previous_mask, expansion)
            masks, model = self.masks.infer(rgb, [box], progress)
            mask, coverage = anchored_mask(
                masks[0], previous_mask, model["boxes"][0], restrict_prior=reuse_box
            )
            if coverage < 0.5:
                pending.append(dict(camera_id=camera_id, reason=f"SAM retained {coverage:.0%} of the previous visible mask. Review this view in Image overlays."))
                continue
            provenance = dict(episode_id=episode["id"], source_scene_id=source["id"],
                              source_revision_id=revision["id"], expansion_percent=expansion,
                              prior_mask_coverage=round(coverage, 4))
            ready.append((dict(reference, **model), mask, provenance))
        progress.check()
        updated = []
        for reference, mask, provenance in ready:
            revision = self.masks.publish_update(latest, reference, mask, object_id, provenance)
            updated.append(dict(camera_id=reference["camera_id"], revision_id=revision["id"],
                                pixels=int(mask.sum()), **provenance))
        return dict(object_id=object_id, scene_id=latest["id"], updated=updated, skipped=pending)
