"""Latest-request previews, immutable result revisions, and editable local presets."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json
import struct
import threading
import numpy as np

from .acquisition import Progress
from .lab import record
from .lab_store import now
from .processing import (
    PROCESSING_VERSION,
    RecipeEngine,
    default_recipe,
    recipe_hash,
    validate_recipe,
)
from .raw_scene import digest, load_raw
from .storage import load_frame, save_ply, write_json
from .viewer import create_viewer
from .segmentation.service import SegmentationService
from .overlays import Overlays
from .overlay_masks import OverlayMasks

PREVIEW_LIMIT = 500000
ARRAY_KEYS = (
    "points",
    "colors",
    "has_color",
    "source_view",
    "source_view_point_indices",
    "source_raw_indices",
    "parents_raw_indices",
    "parent_weights",
    "is_generated",
    "is_temporal",
    "temporal_support",
    "temporal_spread_mm",
    "temporal_support_fraction",
)


class ProcessingService:
    def __init__(self, lab):
        self.lab = lab
        self.store = lab.store
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cloud-preview")
        self.lock = threading.RLock()
        self.closing = False
        self.latest = {}
        self.tokens = {}
        self.futures = {}
        self.results = {}
        self.raw_key = None
        self.raw = None
        self.segmenter = SegmentationService(self.store.root)
        self.overlay_masks = OverlayMasks(Overlays(lab), self.segmenter)
        self.engine = RecipeEngine(self.segmenter, self.overlay_masks)
        for preview in self.store.list("processing_preview"):
            if preview["status"] in ("queued", "running"):
                preview.update(
                    status="interrupted",
                    error="Server restarted. Reapply the saved draft.",
                    finished_at=now(),
                )
                self.store.save("processing_preview", preview, replace=True)

    def source(self, workspace_id, scene_id):
        scene = self.lab.owned("scene", scene_id, workspace_id)
        if scene.get("scene_kind") == "processed":
            scene = self.lab.owned("scene", scene["raw_source_scene_id"], workspace_id)
        if (
            scene.get("raw_schema_version") != 1
            or scene.get("scene_kind") != "raw"
            or scene["status"] != "complete"
        ):
            raise ValueError(
                "Choose a completed new-format raw capture. Earlier processed sessions are not imported into this editor."
            )
        return scene

    def defaults(self, scene):
        value = default_recipe(scene["quality_profile"], len(scene["camera_ids"]) > 1)
        value['shared_frame_handedness'] = self.lab.workspace(scene['workspace_id'])['shared_frame'].get('handedness', 'right')
        value["steps"]["voxel"]["size_mm"] = scene["voxel_mm"]
        return value

    def grid_sources(self, workspace_id, scene_id):
        """Verified reference images, without loading every full-resolution burst."""
        source = self.source(workspace_id, scene_id)
        path = self.store.artifact(source["raw_manifest"])
        if digest(path) != source["raw_manifest_sha256"]:
            raise ValueError("Raw source manifest changed; restore the original archive")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        result = []
        for entry in manifest["views"]:
            frame_path = self.store.artifact(entry["frame"])
            if digest(frame_path) != entry["reference_sha256"]:
                raise ValueError("The preserved reference image changed")
            frame = load_frame(frame_path)
            result.append((entry, frame))
        return source, result

    def submit(self, workspace_id, scene_id, recipe, editor_id):
        if not isinstance(editor_id, str) or not 1 <= len(editor_id) <= 100:
            raise ValueError("Invalid processing editor identity")
        source = self.source(workspace_id, scene_id)
        recipe = validate_recipe(recipe, source["shared_frame_id"])
        reference = self.lab.workspace(workspace_id).get("robot_reference_camera_id")
        for name in ("multi_ball_alignment", "grid_alignment", "sphere_alignment"):
            step = recipe["steps"][name]
            if reference and step["enabled"] and step["reference_camera_id"] != reference:
                raise ValueError("Alignment must keep the workspace robot reference camera fixed")
        key = (workspace_id, editor_id)
        revisions = self.overlay_masks.current(source) if recipe["steps"]["object_id"]["enabled"] else {}
        revision_ids = [revisions[camera_id]["id"] for camera_id in sorted(revisions)]
        fingerprint = recipe_hash(dict(recipe=recipe, id_mask_revisions=revision_ids))
        with self.lock:
            if self.closing:
                raise ValueError(
                    "The application is stopping. Restart it before requesting another preview."
                )
            previous = self.latest.get(key)
            if previous:
                current = self.store.get("processing_preview", previous)
                if (current["scene_id"] == source["id"] and current["recipe_hash"] == fingerprint
                        and (current["status"] in ("queued", "running")
                             or (current["status"] == "complete" and previous in self.results))):
                    return current
                self.tokens[previous].set()
                if self.futures[previous].cancel():
                    old = self.store.get("processing_preview", previous)
                    old.update(status="superseded", finished_at=now())
                    self.store.save("processing_preview", old, replace=True)
            preview = record(
                workspace_id,
                scene_id=source["id"],
                editor_id=editor_id,
                recipe=recipe,
                recipe_hash=fingerprint,
                id_mask_revisions=revision_ids,
                status="queued",
                message="Waiting to apply settings…",
                result=None,
                error=None,
                report=None,
            )
            self.store.save("processing_preview", preview)
            self.latest[key] = preview["id"]
            token = threading.Event()
            self.tokens[preview["id"]] = token
            # Draft state belongs to the capture, not browser local storage.
            drafts = [
                d
                for d in self.store.list("processing_draft", workspace_id)
                if d["scene_id"] == source["id"]
            ]
            draft = drafts[0] if drafts else record(workspace_id, scene_id=source["id"])
            draft.update(recipe=recipe, updated_at=now())
            self.store.save("processing_draft", draft, replace=bool(drafts))
            self.futures[preview["id"]] = self.executor.submit(
                self._execute, preview["id"], source, token
            )
            return preview

    def _message(self, preview_id, message):
        with self.store.transaction() as tx:
            value = tx.get("processing_preview", preview_id)
            value["message"] = str(message)
            tx.put("processing_preview", value, replace=True)

    def _execute(self, preview_id, source, token):
        try:
            progress = Progress(
                log=lambda message: self._message(preview_id, message), cancelled=token.is_set
            )
            progress.check()
            value = self.store.get("processing_preview", preview_id)
            value.update(status="running", started_at=now())
            self.store.save("processing_preview", value, replace=True)
            key = (source["raw_manifest"], source["raw_manifest_sha256"])
            if self.raw_key != key:
                self.raw = None
                self.raw_key = None
                self.engine = RecipeEngine(self.segmenter, self.overlay_masks)
                raw = load_raw(self.store.artifact(source["raw_manifest"]), key[1], progress)
                self.raw, self.raw_key = raw, key
            result = self.engine.run(self.raw, value["recipe"], progress, value["id_mask_revisions"])
            progress.check()
            with self.lock:
                progress.check()
                if self.latest.get((value["workspace_id"], value["editor_id"])) != preview_id:
                    raise InterruptedError("A newer preview replaced these settings")
                self.results[preview_id] = result
                # A preview is ephemeral; only explicit saves write full clouds.
                # Retain the latest result for each editor, bounded to four editors.
                for old_id in list(self.results):
                    if old_id not in self.latest.values() or len(self.results) > 4:
                        self.results.pop(old_id, None)
                value.update(
                    status="complete",
                    message="Settings applied",
                    report=result["report"],
                    finished_at=now(),
                )
                self.store.save("processing_preview", value, replace=True)
        except InterruptedError:
            value = self.store.get("processing_preview", preview_id)
            value.update(status="superseded", finished_at=now())
            self.store.save("processing_preview", value, replace=True)
        except Exception as error:
            value = self.store.get("processing_preview", preview_id)
            value.update(status="failed", error=str(error), message=str(error), finished_at=now())
            self.store.save("processing_preview", value, replace=True)

    def preview(self, workspace_id, preview_id):
        return self.lab.owned("processing_preview", preview_id, workspace_id)

    def suggest_balls(self, workspace_id, scene_id, progress, circumference_mm=210, dino_variant="tiny", sam_variant="b"):
        source, views = self.grid_sources(workspace_id, scene_id)
        boxes, reports = {}, {}
        for entry, frame in views:
            progress.check()
            progress.log(f'Suggesting balls in {entry["camera"]}…')
            details = self.segmenter.detect(frame.rgb, "tennis ball", "balls", progress,
                                            dino_variant=dino_variant)
            boxes[entry["camera_id"]] = [d["box_xyxy_rgb"] for d in details["detections"]]
            reports[entry["camera_id"]] = details
        from .segmentation.ball_suggestions import common_ball_boxes

        boxes, matched = common_ball_boxes(views, reports, circumference_mm)
        return dict(source_scene_id=source["id"], boxes=boxes, reports=reports, shared_candidates_matched=matched)

    def object_masks(self, workspace_id, scene_id, prompt, progress, dino_variant="tiny", sam_variant="b", boxes=None, camera_id=None):
        source, views = self.grid_sources(workspace_id, scene_id)
        boxes = boxes or {}
        cameras = {e["camera_id"] for e, _ in views}
        if set(boxes) - cameras or (camera_id is not None and camera_id not in cameras):
            raise ValueError("Choose a camera in this raw scene")
        reports = []
        for entry, frame in views:
            if camera_id is not None and entry["camera_id"] != camera_id:
                continue
            progress.check()
            masks, details = self.segmenter.segment(frame.rgb, prompt, "object", progress,
                                                    dino_variant=dino_variant, sam_variant=sam_variant,
                                                    boxes=boxes.get(entry["camera_id"]))
            reports.append(dict(details, camera_id=entry["camera_id"], camera=entry["camera"],
                                instances=int(masks.reshape(len(masks), -1).any(axis=1).sum()) if len(masks) else 0,
                                mask_pixels=int(masks.any(axis=0).sum())))
        return dict(source_scene_id=source["id"], views=reports)

    def segmentation_image(self, workspace_id, scene_id, camera_id, key, draw_boxes=True):
        import cv2
        from hashlib import sha256
        import re

        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Choose a completed segmentation result")
        _, views = self.grid_sources(workspace_id, scene_id)
        frame = next((f for e, f in views if e["camera_id"] == camera_id), None)
        if frame is None:
            raise ValueError("Choose a camera in this raw scene")
        folder = self.segmenter.cache / key
        manifest = json.loads(self.store.artifact(folder / "result.json").read_text())
        path = self.store.artifact(folder / "masks.npz")
        if (manifest["rgb_sha256"] != sha256(np.ascontiguousarray(frame.rgb).tobytes()).hexdigest()
                or digest(path) != manifest["masks_sha256"]):
            raise ValueError("Segmentation result does not match this reference image")
        with np.load(path, allow_pickle=False) as data:
            mask = data["masks"].any(axis=0)
            details = json.loads(str(data["details"]))
        image = frame.rgb[..., ::-1].copy()
        image[mask] = (.5*image[mask]+.5*np.array([100,240,60])).astype(np.uint8)
        for detection in details["detections"] if draw_boxes else []:
            x1, y1, x2, y2 = np.rint(detection["box_xyxy_rgb"]).astype(int)
            cv2.rectangle(image, (x1,y1), (x2,y2), (80,220,255), 1)
            cv2.putText(image, str(detection.get("id", "")), (x1,max(16,y1-3)), cv2.FONT_HERSHEY_SIMPLEX,.5,(80,220,255),1)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Mask overlay could not be encoded")
        return png.tobytes()

    def _result(self, workspace_id, preview_id):
        value = self.preview(workspace_id, preview_id)
        with self.lock:
            result = self.results.get(preview_id)
            if value["status"] != "complete" or result is None:
                raise ValueError(
                    "This preview is no longer in memory. Reapply its settings before saving or viewing."
                )
            return value, result

    def packet(self, workspace_id, preview_id):
        value, result = self._result(workspace_id, preview_id)
        total = len(result["points"])
        rows = (
            np.linspace(0, total - 1, min(total, PREVIEW_LIMIT), dtype=np.uint32)
            if total
            else np.empty(0, np.uint32)
        )
        flags = result["is_generated"][rows].astype(np.uint8) | (
            result["has_color"][rows].astype(np.uint8) << 1
        )
        temporal = bool(result["report"].get("temporal_fusion"))
        if temporal:
            flags |= result["is_temporal"][rows].astype(np.uint8) << 2
        extra = (
            (
                result["temporal_support"][rows].astype("<f4").tobytes()
                + result["temporal_support_fraction"][rows].astype("<f4").tobytes()
                + result["temporal_spread_mm"][rows].astype("<f4").tobytes()
            )
            if temporal
            else b""
        )
        return BytesIO(
            struct.pack("<4I", 2 if temporal else 1, len(rows), total, PREVIEW_LIMIT)
            + result["points"][rows].astype("<f4").tobytes()
            + result["colors"][rows].tobytes()
            + flags.tobytes()
            + rows.astype("<u4").tobytes()
            + extra
        )

    def save(self, workspace_id, preview_id, name):
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            raise ValueError("Name the processed result (up to 120 characters)")
        value, result = self._result(workspace_id, preview_id)
        if self.latest.get((workspace_id, value["editor_id"])) != preview_id:
            raise ValueError(
                "Newer settings are pending. Wait for the current preview before saving."
            )
        if not len(result["points"]):
            raise ValueError("The current filters leave no points to save")
        source = self.source(workspace_id, value["scene_id"])
        # Validate source manifest on save even when numerical previews came from cache.
        if digest(self.store.artifact(source["raw_manifest"])) != source["raw_manifest_sha256"]:
            raise ValueError("Raw manifest changed after this preview")
        manifest = json.loads(self.store.artifact(source["raw_manifest"]).read_text())
        if digest(manifest["final_cloud"]) != manifest["final_cloud_sha256"]:
            raise ValueError("Raw scene cloud changed after this preview")
        for view in manifest["views"]:
            files = [
                (view["calibration"], view["calibration_sha256"]),
                (view["cloud"], view["cloud_sha256"]),
            ]
            files.extend((item["path"], item["sha256"]) for item in view["burst"])
            if any(digest(path) != expected for path, expected in files):
                raise ValueError(
                    "Raw source files changed after this preview; restore the original archive"
                )
        scene = record(
            workspace_id,
            **{k: v for k, v in source.items() if k not in ("id", "workspace_id", "created_at")}
        )
        scene.update(
            name=name.strip(),
            scene_kind="processed",
            raw_source_scene_id=source["id"],
            processing_version=PROCESSING_VERSION,
            recipe=deepcopy(result["recipe"]),
            processing_report=deepcopy(result["report"]),
        )
        folder = self.store.directory(workspace_id, "processed_scenes", scene["id"])
        folder.mkdir(parents=True)
        if scene["processing_report"].get("object_selection"):
            import shutil

            for index, view in enumerate(scene["processing_report"]["object_selection"]["views"]):
                source_mask = self.store.artifact(view["masks_path"])
                if digest(source_mask) != view["masks_sha256"]:
                    raise ValueError("Object masks changed after preview; detect again")
                target = folder / f"object_masks_{index+1:02d}.npz"
                shutil.copyfile(source_mask, target)
                view["masks_path"] = self.store.relative(target)
        session = json.loads(self.store.artifact(source["session"]).read_text())
        with np.load(self.store.artifact(source["cloud"]), allow_pickle=False) as cloud:
            metadata = json.loads(str(cloud["metadata"]))
        metadata.update(
            shared_frame_handedness=scene['recipe']['shared_frame_handedness'],
            canonical_shared_frame_handedness='right',
            processing_version=PROCESSING_VERSION,
            processing_recipe=scene["recipe"],
            processing_report=scene["processing_report"],
            grid_alignment=scene["processing_report"].get("grid_alignment"),
            sphere_alignment=scene["processing_report"].get("sphere_alignment"),
            multi_ball_alignment=scene["processing_report"].get("multi_ball_alignment"),
            object_selection=scene["processing_report"].get("object_selection"),
            temporal_fusion=scene["processing_report"].get("temporal_fusion"),
            preprocessing_applied=True,
            contains_interpolated_points=bool(result["is_generated"].any()),
            measured_point_provenance="parents_raw_indices address concatenated raw view rows",
            raw_manifest_sha256=source["raw_manifest_sha256"],
            raw_source_scene_id=source["id"],
        )
        metadata["overlap_checks_passed"] = scene["processing_report"]["overlap_checks_passed"]
        if result.get("temporal_sources"):
            from .temporal_fusion import write_sources

            session["views"] = write_sources(
                session["views"],
                result["temporal_sources"],
                folder,
                scene["recipe"]["steps"]["temporal_fusion"],
            )
            metadata["inputs"] = [v["cloud"] for v in session["views"]]
            metadata["measured_point_provenance"] = (
                "Original native row topology; temporal rows reconstruct from preserved burst contributors. parents_raw_indices address concatenated source rows."
            )
        final = folder / "cloud.npz"
        np.savez_compressed(
            final, **{k: result[k] for k in ARRAY_KEYS}, metadata=json.dumps(metadata)
        )
        save_ply(final.with_suffix(".ply"), result["points"], result["colors"])
        viewer = create_viewer(final, open_browser=False)
        write_json(folder / "recipe.json", scene["recipe"])
        write_json(folder / "report.json", scene["processing_report"])
        write_json(
            folder / "session.json",
            dict(
                session,
                final_cloud=str(final),
                processing_version=PROCESSING_VERSION,
                final_cloud_sha256=digest(final),
                raw_source_scene_id=source["id"],
                recipe=scene["recipe"],
            ),
        )
        scene.update(
            session=self.store.relative(folder / "session.json"),
            cloud=self.store.relative(final),
            ply=self.store.relative(final.with_suffix(".ply")),
            viewer=self.store.relative(viewer),
            recipe_path=self.store.relative(folder / "recipe.json"),
            report_path=self.store.relative(folder / "report.json"),
        )
        return self.store.save("scene", scene)

    def save_preset(self, name, recipe, preset_id=None, include_geometry=False, revision=None):
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ValueError("Give the preset a name up to 100 characters")
        recipe = validate_recipe(recipe)
        # Image coordinates and fitted offsets are specific to one acquisition.
        # Presets retain limits but never carry grid evidence into a new capture.
        recipe["steps"]["grid_alignment"].update(
            enabled=False, source_scene_id=None, reference_camera_id="", pixels={}
        )
        recipe["steps"]["sphere_alignment"].update(
            enabled=False, source_scene_id=None, reference_camera_id="", boxes={}
        )
        recipe["steps"]["multi_ball_alignment"].update(
            enabled=False, source_scene_id=None, reference_camera_id="", boxes={}
        )
        recipe["steps"]["object_selection"].update(source_scene_id=None, boxes={})
        recipe["steps"]["object_id"] = default_recipe()["steps"]["object_id"]
        if not include_geometry:
            defaults = default_recipe()
            for step in ("box", "polygon"):
                recipe["steps"][step] = defaults["steps"][step]
            if recipe["steps"]["plane"]["mode"] == "picked":
                recipe["steps"]["plane"] = defaults["steps"]["plane"]
            recipe["spatial_frame_id"] = None
        elif (
            recipe["steps"]["box"]["enabled"]
            or recipe["steps"]["polygon"]["enabled"]
            or recipe["steps"]["plane"]["mode"] == "picked"
            and recipe["steps"]["plane"]["enabled"]
        ) and not recipe["spatial_frame_id"]:
            raise ValueError(
                "Apply the geometry to a capture before saving a frame-specific preset"
            )
        with self.store.transaction() as tx:
            value = tx.get("processing_preset", preset_id) if preset_id else record()
            if preset_id and value["revision"] != revision:
                raise ValueError(
                    "This preset changed in another tab. Reload its latest revision before overwriting."
                )
            if any(
                p["name"].casefold() == name.strip().casefold() and p["id"] != value["id"]
                for p in tx.list("processing_preset")
            ):
                raise ValueError(
                    "A preset with this name already exists; choose it and overwrite, or use another name"
                )
            value.update(
                name=name.strip(),
                recipe=recipe,
                include_geometry=bool(include_geometry),
                revision=value.get("revision", 0) + 1,
                updated_at=now(),
            )
            return tx.put("processing_preset", value, replace=bool(preset_id))

    def delete_preset(self, preset_id, revision):
        with self.store.transaction() as tx:
            value = tx.get("processing_preset", preset_id)
            if value["revision"] != revision:
                raise ValueError("This preset changed. Reload before deleting it.")
            tx.connection.execute(
                "DELETE FROM records WHERE kind=? AND id=?", ("processing_preset", preset_id)
            )
        return dict(deleted=preset_id)

    def shutdown(self):
        with self.lock:
            self.closing = True
            for token in self.tokens.values():
                token.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.segmenter.shutdown()
