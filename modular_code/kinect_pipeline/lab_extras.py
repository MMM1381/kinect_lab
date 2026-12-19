"""Browser-friendly monitoring, saved-scene processing, and mask review."""

import hashlib
import json
from pathlib import Path
import re
import numpy as np
import cv2
from .lab import record
from .sensors import SENSORS, camera_type
from .acquisition import Progress
from .storage import write_json
from .object_cloud import read_session
from .segmentation.catalog import Catalog

CATALOG = Path(__file__).resolve().parents[1] / "config/object_prompts.json"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Extras:
    def __init__(self, lab, segmenter=None):
        self.lab = lab
        self.segmenter = segmenter

    def spec_for(self, object_id=None, prompt=None):
        """Catalog entry by ID, or a first-class custom free-text prompt spec."""
        if prompt is not None:
            prompt = " ".join(str(prompt).split())
            if not prompt or len(prompt) > 300:
                raise ValueError("Describe the object using 1–300 characters")
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", prompt.casefold()).strip("_")[:60] or "object"
            defaults = Catalog(CATALOG).data.get("defaults", {})
            return dict(
                id=slug,
                name=prompt,
                prompt=prompt,
                custom=True,
                expected_instances=1,
                max_objects=1,
                box_threshold=0.4,
                text_threshold=defaults.get("text_threshold", 0.15),
                sam_mask_threshold=defaults.get("sam_mask_threshold", 0.0),
                sam_min_iou=defaults.get("sam_min_iou", 0.0),
            )
        return Catalog(CATALOG).resolve(object_id)

    def _segment(self, rgb, spec, progress=None, box=None):
        if self.segmenter is None:
            raise ValueError("The segmentation model worker is unavailable in this environment")
        kwargs = dict(dino_variant="large", sam_variant="b")
        if box is not None:
            kwargs["boxes"] = [dict(id=1, box=box, origin="manual")]
        masks, details = self.segmenter.segment(
            rgb, spec["prompt"], "object", progress, **kwargs
        )
        union = masks.any(axis=0) if len(masks) else np.zeros(rgb.shape[:2], bool)
        return union, [np.asarray(item, bool) for item in masks], details

    def reprocess(
        self,
        workspace_id,
        scene_id,
        quality_profile="balanced",
        voxel_mm=3.0,
        strict=True,
        progress=None,
    ):
        scene = self.lab.owned("scene", scene_id, workspace_id)
        if (
            scene["status"] != "complete"
            or quality_profile not in ("balanced", "conservative")
            or not np.isfinite(voxel_mm)
            or voxel_mm <= 0
        ):
            raise ValueError("Choose a completed scene and valid filtering settings")
        updated = dict(
            scene,
            id=record()["id"],
            created_at=record()["created_at"],
            name=scene["name"] + " · reprocessed",
            status="collecting",
            quality_profile=quality_profile,
            voxel_mm=voxel_mm,
            strict=bool(strict),
            source_scene_id=scene_id,
        )
        for key in ("session", "cloud", "ply", "viewer"):
            updated.pop(key, None)
        self.lab.store.save("scene", updated)
        return self.lab.finish_scene(workspace_id, updated["id"], progress)

    def monitor(
        self,
        workspace_id,
        camera_id,
        minutes=10.0,
        interval_seconds=30.0,
        roi=(288, 208, 64, 64),
        progress=None,
    ):
        from tools.monitor_stability import analyze

        progress = progress or Progress()
        workspace = self.lab.workspace(workspace_id)
        if workspace["synthetic"]:
            raise ValueError("Thermal stability monitoring requires a real connected Kinect")
        camera = workspace["cameras"][str(camera_id)]
        if not camera["sensor_id"]:
            raise ValueError("Capture a preview to assign the physical Kinect first")
        if (
            not np.isfinite([minutes, interval_seconds]).all()
            or not 0.1 <= minutes <= 120
            or not 1 <= interval_seconds <= 600
            or not 3 <= int(minutes * 60 / interval_seconds) + 1 <= 1000
        ):
            raise ValueError(
                "Choose 0.1–120 minutes, 1–600 seconds between samples, and at least three samples"
            )
        depth_w,depth_h = SENSORS[camera_type(camera)]["depth_size"]
        x, y, w, h = map(int, roi)
        if min(x, y) < 0 or min(w, h) < 8 or x + w > depth_w or y + h > depth_h:
            raise ValueError("Choose a native-depth ROI inside this sensor grid, at least 8×8 pixels")
        value = record(
            workspace_id,
            camera_id=str(camera_id),
            minutes=minutes,
            interval_seconds=interval_seconds,
        )
        directory = self.lab.store.directory(workspace_id, "monitors", value["id"])
        directory.parent.mkdir(parents=True, exist_ok=True)
        progress.log(
            "Keep the selected Kinect connected, stationary, and streaming for the entire monitor."
        )
        self.lab.acquisition.monitor(
            directory, camera["mount_id"], minutes, interval_seconds, camera["sensor_id"], progress
        )
        result = analyze(directory, (x, y, w, h))
        value.update(
            report=self.lab.store.relative(directory / "stability_report.json"), result=result
        )
        if (directory / "stability_plot.png").exists():
            value["plot"] = self.lab.store.relative(directory / "stability_plot.png")
        return self.lab.store.save("monitor", value)

    def _save_mask(self, review, index, frame, spec, mask, details):
        if mask.shape != frame.rgb.shape[:2] or mask.dtype != bool:
            raise ValueError("Segmentation must return a mask on the source native RGB grid")
        directory = (
            self.lab.store.directory(review["workspace_id"], "mask_reviews", review["id"])
            / f"view_{index+1:02d}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(directory / "mask.png"), mask.astype(np.uint8) * 255)
        overlay = frame.rgb[..., ::-1].copy()
        overlay[mask] = (overlay[mask] * 0.5 + np.array([30, 220, 255]) * 0.5).astype(np.uint8)
        cv2.imwrite(str(directory / "overlay.png"), overlay)
        write_json(directory / "detections.json", details)
        write_json(
            directory / "mask_provenance.json",
            dict(
                rgb_sha256=frame.metadata["array_sha256"]["rgb"],
                object_id=spec["id"],
                mask_sha256=file_hash(directory / "mask.png"),
                spec_sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
            ),
        )
        return self.lab.store.relative(directory / "overlay.png")

    def prepare_masks(
        self, workspace_id, scene_id, object_id=None, prompt=None, device="cpu", allow_download=False, progress=None
    ):
        progress = progress or Progress()
        scene = self.lab.owned("scene", scene_id, workspace_id)
        if scene["status"] != "complete":
            raise ValueError("Select a completed scene")
        spec = self.spec_for(object_id, prompt)
        path, session, _, _, views, _ = read_session(self.lab.store.artifact(scene["session"]))
        review = record(
            workspace_id,
            scene_id=scene_id,
            session=self.lab.store.relative(path),
            object_id=spec["id"],
            spec=spec,
            device=device,
            allow_download=bool(allow_download),
            views=[],
            status="review",
        )
        for i, view in enumerate(views):
            progress.check()
            progress.log(f'Segmenting {view["entry"]["camera"]}…')
            mask, instances, details = self._segment(view["frame"].rgb, spec, progress)
            overlay = self._save_mask(review, i, view["frame"], spec, mask, details)
            # Masks are accepted automatically; Skip / Correct with box remain
            # available as optional overrides per view.
            review["views"].append(
                dict(
                    camera=view["entry"]["camera"],
                    index=i,
                    overlay=overlay,
                    status="accepted",
                    mask_pixels=int(mask.sum()),
                    rgb_size=[view["frame"].rgb.shape[1],view["frame"].rgb.shape[0]],
                )
            )
        progress.check()
        return self.lab.store.save("mask_review", review)

    def review_mask(self, workspace_id, review_id, index, decision):
        review = self.lab.owned("mask_review", review_id, workspace_id)
        if decision not in ("accepted", "skipped") or not 0 <= index < len(review["views"]):
            raise ValueError("Choose accept or skip for this mask")
        view = review["views"][index]
        if decision == "skipped":
            _, _, _, _, views, _ = read_session(self.lab.store.artifact(review["session"]))
            view["overlay"] = self._save_mask(
                review,
                index,
                views[index]["frame"],
                review["spec"],
                np.zeros(views[index]["frame"].rgb.shape[:2], bool),
                {"review": "operator_skipped"},
            )
            view["mask_pixels"] = 0
        view["status"] = decision
        return self.lab.store.save("mask_review", review, replace=True)

    def correct_box(self, workspace_id, review_id, index, box, progress=None):
        progress = progress or Progress()
        review = self.lab.owned("mask_review", review_id, workspace_id)
        if not 0 <= index < len(review["views"]):
            raise ValueError("Mask view not found")
        _, _, _, _, views, _ = read_session(self.lab.store.artifact(review["session"]))
        bounds = [views[index]["frame"].rgb.shape[1],views[index]["frame"].rgb.shape[0]]
        box = np.asarray(box, float)
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or np.any(box[:2] < 0)
            or np.any(box[2:] > bounds)
            or np.any(box[2:] <= box[:2])
        ):
            raise ValueError("Draw a box inside the original RGB image")
        progress.log("Running prompted segmentation for the corrected box…")
        mask, instances, details = self._segment(
            views[index]["frame"].rgb, review["spec"], progress, box=box.tolist()
        )
        progress.check()
        review["views"][index].update(
            overlay=self._save_mask(
                review, index, views[index]["frame"], review["spec"], mask, details
            ),
            mask_pixels=int(mask.sum()),
            status="accepted",
        )
        return self.lab.store.save("mask_review", review, replace=True)

    def finish_extraction(
        self, workspace_id, review_id, radius_cm=0.0, min_neighbors=5, inset=1, progress=None
    ):
        from .extract_objects import extract

        progress = progress or Progress()
        review = self.lab.owned("mask_review", review_id, workspace_id)
        if not review["views"] or any(v["status"] == "pending" for v in review["views"]):
            raise ValueError("Resolve every pending view before exporting the object")
        decisions = iter(review["views"])

        def approved(rgb, spec, mask, instances, details, backend):
            progress.check()
            decision = next(decisions)["status"]
            return (
                mask,
                instances,
                dict(
                    details,
                    review="operator_accepted" if decision == "accepted" else "operator_skipped",
                ),
            )

        output, result = extract(
            self.lab.store.artifact(review["session"]),
            review["spec"],
            None,
            CATALOG,
            inset=int(inset),
            radius_cm=float(radius_cm),
            min_neighbors=int(min_neighbors),
            no_open=True,
            masks_dir=self.lab.store.directory(workspace_id, "mask_reviews", review_id),
            review=True,
            reviewer=approved,
        )
        progress.check()
        value = record(
            workspace_id,
            scene_id=review["scene_id"],
            review_id=review_id,
            object_id=review["object_id"],
            status=result["status"],
            report=self.lab.store.relative(output / "report.json"),
        )
        if (output / "object_cloud.npz").exists():
            value.update(
                cloud=self.lab.store.relative(output / "object_cloud.npz"),
                ply=self.lab.store.relative(output / "object_cloud.ply"),
                viewer=self.lab.store.relative(output / "object_cloud.viewer.html"),
            )
        return self.lab.store.save("extraction", value)

    def export_object(self, workspace_id, extraction_id, progress=None):
        progress = progress or Progress()
        extraction = self.lab.owned("extraction", extraction_id, workspace_id)
        if not extraction.get("cloud"):
            raise ValueError("This extraction contains no object points")
        registration = self.lab.robot_registration(self.lab.workspace(workspace_id))
        scene_export = next(
            (
                e
                for e in self.lab.store.list("export", workspace_id)
                if e["scene_id"] == extraction["scene_id"]
                and e["registration_id"] == registration["id"]
            ),
            None,
        )
        if scene_export is None:
            scene_export = self.lab.export_robot(workspace_id, extraction["scene_id"], progress)
        from .robot_coordinates import metadata_robot_transform, with_robot_transform
        with np.load(self.lab.store.artifact(scene_export['cloud']),allow_pickle=False) as source:
            mapping=metadata_robot_transform(json.loads(str(source['metadata'])))
        registration=with_robot_transform(registration,mapping)
        value = record(
            workspace_id,
            scene_id=extraction["scene_id"],
            extraction_id=extraction_id,
            registration_id=registration["id"],
            source_scene_export_id=scene_export["id"],
        )
        directory = self.lab.store.directory(workspace_id, "object_exports", value["id"])
        output = self.lab.translate_cloud(
            self.lab.store.artifact(extraction["cloud"]),
            directory / "object_cloud.npz",
            registration,
        )
        with np.load(output, allow_pickle=False) as bundle:
            arrays = {key: bundle[key].copy() for key in bundle.files}
        metadata = json.loads(str(arrays["metadata"]))
        metadata["source_cloud_sha256"] = file_hash(self.lab.store.artifact(scene_export["cloud"]))
        arrays["metadata"] = json.dumps(metadata)
        np.savez_compressed(output, **arrays)
        with np.load(self.lab.store.artifact(scene_export["cloud"]), allow_pickle=False) as bundle:
            if not np.array_equal(arrays["points"], bundle["points"][arrays["source_indices"]]):
                raise ValueError("Translated object no longer matches its translated source rows")
        from .viewer import create_viewer

        create_viewer(output, open_browser=False)
        value.update(
            cloud=self.lab.store.relative(output),
            ply=self.lab.store.relative(output.with_suffix(".ply")),
            viewer=self.lab.store.relative(output.with_suffix(".viewer.html")),
        )
        progress.check()
        return self.lab.store.save("object_export", value)
