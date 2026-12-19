"""Local Flask API. Numerical work lives in Lab; requests never prompt in a terminal."""

import json
from io import BytesIO
from pathlib import Path
import re
import secrets
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException

from .jobs import Jobs
from .lab import Lab, DEFAULT_ROOT
from .lab_extras import Extras, CATALOG
from .segmentation.catalog import Catalog
from .segmentation.service import segmentation_status
from .shared_calibration import grid_points
from .processing import default_recipe, validate_recipe, ORDER
from .processing_service import ProcessingService
from .robot_service import RobotService
from .sensors import SENSORS
from .storage import load_frame
from .shared_coordinates import rebase_recipe, shared_cloud_output, shared_basis
from .camera_refinement import CameraRefinement
from .overlay_masks import MASK_COLORS
from .overlays import choose_export_directory
from .episodes import Episodes
from .retrieval import export_pair as export_retrieval_pair, export_scene as export_retrieval_scene, placement_pixel, registration_info


def create_app(data_root=DEFAULT_ROOT, acquisition=None):
    app = Flask(__name__, template_folder="web/templates", static_folder="web/static")
    app.config.update(MAX_CONTENT_LENGTH=2 * 1024 * 1024, LAB_TOKEN=secrets.token_urlsafe(32))
    lab = Lab(data_root, acquisition)
    jobs = Jobs(lab.store)
    processing = ProcessingService(lab)
    extras = Extras(lab, processing.segmenter)
    robot = RobotService(lab)
    refinement = CameraRefinement(lab, processing.segmenter)
    overlay_masks = processing.overlay_masks
    overlays = overlay_masks.overlays
    episodes = Episodes(processing)
    app.extensions.update(lab=lab, jobs=jobs, extras=extras, processing=processing, robot=robot, camera_refinement=refinement)
    device_cache = dict(devices=[], error=None, busy=False)
    if lab.acquisition.synthetic:
        saved = lab.store.list("demo_state")
        if saved:
            lab.acquisition.movement = saved[0]["movement"]
            lab.acquisition.connected = saved[0]["connected"]
            lab.acquisition.all_connected = saved[0].get("all_connected",False)

    def save_demo():
        from .lab import record

        saved = lab.store.list("demo_state")
        value = saved[0] if saved else record()
        value.update(movement=lab.acquisition.movement, connected=lab.acquisition.connected,
                     all_connected=lab.acquisition.all_connected)
        lab.store.save("demo_state", value, replace=bool(saved))

    @app.before_request
    def protect_local_actions():
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            if request.headers.get("X-Lab-Token") != app.config["LAB_TOKEN"]:
                return jsonify(error="Reload the local application tab before sending actions"), 403
            if not request.is_json:
                return jsonify(error="Send this action as JSON"), 415
            if request.endpoint == "overlay_render":
                # A native 1920×1080 Kinect v2 PNG can exceed the standard JSON limit.
                request.max_content_length = 16 * 1024 * 1024
            if not isinstance(request.get_json(), dict):
                return jsonify(error="Send a JSON object for this action"), 400

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        if not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    @app.errorhandler(TypeError)
    @app.errorhandler(OSError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    @app.get("/")
    def index():
        return render_template("index.html", token=app.config["LAB_TOKEN"])

    def idle():
        if jobs.busy():
            raise ValueError("Finish or cancel the current operation before changing the workspace")

    @app.get("/api/devices")
    def devices():
        if jobs.busy():
            return dict(device_cache, busy=True,
                        demo_all_connected=bool(getattr(lab.acquisition,"all_connected",False)))
        try:
            device_cache.update(devices=lab.acquisition.devices(), error=None, busy=False)
        except (ValueError, OSError) as error:
            device_cache.update(devices=[], error=str(error), busy=False)
        return dict(device_cache,demo_all_connected=bool(getattr(lab.acquisition,"all_connected",False)))

    def file_url(relative):
        from urllib.parse import quote

        return "/api/files/" + quote(relative.replace("\\", "/"), safe="/")

    @app.get("/api/state")
    def state():
        workspaces = lab.store.list("workspace")
        segmentation = segmentation_status()
        value = dict(
            workspaces=[
                dict(
                    id=w["id"], name=w["name"], created_at=w["created_at"], synthetic=w["synthetic"]
                )
                for w in workspaces
            ],
            workspace=None,
            demo=bool(lab.acquisition.synthetic),
            run_id=lab.run_id,
            sensor_types=[dict(id=k, **{n:v for n,v in spec.items() if n != "backends"}) for k,spec in SENSORS.items()],
            sensor_geometries=lab.sensor_geometries(),
            busy=jobs.busy(),
            models_available=segmentation["available"],
            segmentation=segmentation,
            objects=Catalog(CATALOG).objects,
        )
        workspace_id = request.args.get("workspace")
        if not workspace_id:
            return value
        workspace = lab.workspace(workspace_id)
        workspace["mounts_confirmed"] = all(
            c["status"] != "ready" or c["confirmed_run_id"] == lab.run_id
            for c in workspace["cameras"].values()
        )
        try:
            lab.robot_registration(workspace)
            workspace["robot_current"] = True
        except ValueError:
            workspace["robot_current"] = False
        try:
            lab.robot_registration(workspace,saved_only=True)
            workspace["robot_inspection_available"] = True
        except ValueError:
            workspace["robot_inspection_available"] = False
        for camera in workspace["cameras"].values():
            camera["mount_confirmed"] = camera["confirmed_run_id"] == lab.run_id
        workspace["robot_camera_candidates"] = lab.robot_camera_candidates(workspace_id)
        workspace["preferred_robot_camera_id"] = next(iter(workspace["robot_camera_candidates"]),None)
        value["workspace"] = workspace
        for kind in (
            "capture",
            "calibration",
            "round",
            "scene",
            "robot_registration",
            "layout_check",
            "anchor",
            "export",
            "monitor",
            "mask_review",
            "extraction",
            "object_export",
            "robot_check",
            "job",
            "processing_draft",
            "robot_calibration",
        ):
            items = lab.store.list(kind, workspace_id)
            if kind == "job":
                items = items[:80]
            if kind == "calibration":
                items = [
                    {
                        key: item[key]
                        for key in (
                            "id",
                            "created_at",
                            "camera_id",
                            "pose_id",
                            "shared_frame_id",
                            "observation_id",
                            "report",
                            "path",
                            "synthetic",
                        )
                    }
                    for item in items
                ]
            if kind == "capture":
                for item in items:
                    item.setdefault("rgb_size",SENSORS[item.get("sensor_type","kinect_v1")]["color_size"])
                    item["image"] = file_url(
                        str(Path(item["frame"]).parent / "rgb.png").replace("\\", "/")
                    )
            value[kind + "s"] = items
        value["episodes"] = episodes.workspace_state(workspace_id)
        return value

    @app.get("/api/processing/presets")
    def presets():
        return dict(
            presets=[
                dict(p, recipe=validate_recipe(p["recipe"]))
                for p in lab.store.list("processing_preset")
            ],
            builtins=[
                dict(id=mode, name=label, recipe=default_recipe(mode))
                for mode, label in [
                    ("balanced", "Current Balanced"),
                    ("conservative", "Current Conservative"),
                    ("raw", "Raw measurements"),
                ]
            ],
            order=list(ORDER),
        )

    @app.post('/api/processing/handedness')
    def processing_handedness():
        data = request.get_json()
        return validate_recipe(rebase_recipe(validate_recipe(data['recipe']), data['handedness']))

    @app.post("/api/processing/presets")
    def save_preset():
        data = request.get_json()
        return processing.save_preset(
            data["name"],
            data["recipe"],
            data.get("id"),
            bool(data.get("include_geometry")),
            data.get("revision"),
        )

    @app.post("/api/processing/presets/<preset_id>/delete")
    def delete_preset(preset_id):
        return processing.delete_preset(preset_id, request.get_json().get("revision"))

    @app.get("/api/workspaces/<workspace_id>/processing/<scene_id>")
    def processing_settings(workspace_id, scene_id):
        item = lab.owned("scene", scene_id, workspace_id)
        source = processing.source(workspace_id, scene_id)
        draft = next(
            (
                d
                for d in lab.store.list("processing_draft", workspace_id)
                if d["scene_id"] == source["id"]
            ),
            None,
        )
        recipe = (
            item.get("recipe")
            if item.get("scene_kind") == "processed"
            else draft["recipe"] if draft else processing.defaults(source)
        )
        _, views = processing.grid_sources(workspace_id, scene_id)
        workspace = lab.workspace(workspace_id)
        preferred = workspace.get("robot_reference_camera_id")
        registration_id = workspace.get("robot_registration_id")
        if not preferred and registration_id:
            registration = lab.store.get("robot_registration", registration_id)
            if registration["shared_frame_id"] == source["shared_frame_id"]:
                preferred = registration.get("reference_camera_id")
                if not preferred and registration.get("anchor_id"):
                    anchor = lab.store.get("anchor", registration["anchor_id"])
                    preferred = lab.store.get("capture", anchor["capture_id"])["camera_id"]
        choices = [
            dict(
                camera_id=e["camera_id"],
                name=e["camera"],
                image_url=f"/api/workspaces/{workspace_id}/processing/{source['id']}/grid-image/{e['camera_id']}",
                width=f.rgb.shape[1],
                height=f.rgb.shape[0],
            )
            for e, f in views
        ]
        if preferred not in [v["camera_id"] for v in choices]:
            preferred = choices[0]["camera_id"]
        recipe = validate_recipe(rebase_recipe(validate_recipe(recipe), workspace['shared_frame'].get('handedness', 'right')))
        # Retain legacy algorithms and saved results, but do not silently run
        # hidden alignment controls when reopening an old editor draft.
        recipe["steps"]["grid_alignment"]["enabled"] = False
        recipe["steps"]["sphere_alignment"]["enabled"] = False
        locked = workspace.get("robot_reference_camera_id")
        if locked:
            recipe["steps"]["multi_ball_alignment"]["reference_camera_id"] = locked
        return dict(
            robot_reference_camera_id=locked,
            source=source,
            recipe=recipe,
            object_ids=overlay_masks.object_ids(overlay_masks.current(source)),
            grid_views=choices,
            grid_reference_camera_id=preferred,
            default_preset=(
                source["quality_profile"]
                if not draft and item.get("scene_kind") != "processed"
                else None
            ),
            results=[
                s
                for s in lab.store.list("scene", workspace_id)
                if s.get("raw_source_scene_id") == source["id"]
            ],
        )

    @app.get("/api/workspaces/<workspace_id>/processing/<scene_id>/grid-image/<camera_id>")
    def processing_grid_image(workspace_id, scene_id, camera_id):
        import cv2

        _, views = processing.grid_sources(workspace_id, scene_id)
        frame = next((f for e, f in views if e["camera_id"] == camera_id), None)
        if frame is None:
            raise ValueError("Choose a camera in this raw scene")
        # Display the same hash-verified native RGB array used for fitting,
        # rather than an optional PNG sidecar that can be replaced or deleted.
        ok, png = cv2.imencode(".png", frame.rgb[..., ::-1])
        if not ok:
            raise ValueError("Reference image could not be encoded")
        return Response(png.tobytes(), mimetype="image/png")

    @app.post("/api/workspaces/<workspace_id>/processing/<scene_id>/grid-detect")
    def processing_grid_detect(workspace_id, scene_id):
        from .grid_alignment import detect_grid

        _, views = processing.grid_sources(workspace_id, scene_id)
        pixels, errors = {}, {}
        for entry, frame in views:
            camera = entry["camera_id"]
            try:
                pixels[camera] = detect_grid(frame.rgb)
            except ValueError as error:
                errors[camera] = str(error)
        return dict(pixels=pixels, errors=errors)

    @app.post("/api/workspaces/<workspace_id>/processing/<scene_id>/ball-suggest")
    def processing_ball_suggest(workspace_id, scene_id):
        processing.source(workspace_id, scene_id)
        circumference = request.get_json().get("circumference_mm", 210)
        recipe = default_recipe("raw")
        settings = recipe["steps"]["multi_ball_alignment"]
        settings.update(circumference_mm=circumference,
                        dino_variant=request.get_json().get("dino_variant", "tiny"),
                        sam_variant=request.get_json().get("sam_variant", "b"))
        validate_recipe(recipe)
        return jobs.submit(workspace_id, "suggest-ball-boxes", dict(scene_id=scene_id),
                           lambda progress: processing.suggest_balls(workspace_id, scene_id, progress, circumference, settings["dino_variant"], settings["sam_variant"])), 202

    @app.post("/api/workspaces/<workspace_id>/processing/<scene_id>/object-masks")
    def processing_object_masks(workspace_id, scene_id):
        from .segmentation.service import normalize_prompt

        processing.source(workspace_id, scene_id)
        data = request.get_json()
        prompt = normalize_prompt(data.get("prompt"))
        recipe = default_recipe("raw")
        settings = recipe["steps"]["object_selection"]
        settings.update(prompt=prompt, dino_variant=data.get("dino_variant", "tiny"),
                        sam_variant=data.get("sam_variant", "b"), boxes=data.get("boxes", {}))
        validate_recipe(recipe)
        return jobs.submit(workspace_id, "review-object-masks", dict(scene_id=scene_id, prompt=prompt),
                           lambda progress: processing.object_masks(workspace_id, scene_id, prompt, progress, settings["dino_variant"], settings["sam_variant"], settings["boxes"], data.get("camera_id"))), 202

    @app.get("/api/workspaces/<workspace_id>/processing/<scene_id>/segmentation-image/<camera_id>")
    def processing_segmentation_image(workspace_id, scene_id, camera_id):
        return Response(processing.segmentation_image(workspace_id, scene_id, camera_id, request.args.get("key"), request.args.get("boxes") != "0"),
                        mimetype="image/png")

    @app.post('/api/workspaces/<workspace_id>/processing/<scene_id>/sphere-detect')
    def processing_sphere_detect(workspace_id, scene_id):
        from .sphere_alignment import detect_ball
        _,views=processing.grid_sources(workspace_id,scene_id)
        boxes,errors={},{}
        for entry,frame in views:
            try:
                boxes[entry["camera_id"]] = detect_ball(frame.rgb)
            except ValueError as error:
                errors[entry["camera_id"]] = str(error)
        return dict(boxes=boxes, errors=errors)

    @app.post("/api/workspaces/<workspace_id>/processing/<scene_id>/grid-refine")
    def processing_grid_refine(workspace_id, scene_id):
        from .calibration import detect_square_center

        data = request.get_json()
        _, views = processing.grid_sources(workspace_id, scene_id)
        frame = next((f for e, f in views if e["camera_id"] == data["camera_id"]), None)
        if frame is None:
            raise ValueError("Choose a camera in this raw scene")
        pixel = np.asarray(data["pixel"], float)
        if (
            pixel.shape != (2,)
            or not np.isfinite(pixel).all()
            or not (0 <= pixel[0] < frame.rgb.shape[1] and 0 <= pixel[1] < frame.rgb.shape[0])
        ):
            raise ValueError("Click inside the native RGB image")
        return dict(pixel=detect_square_center(frame.rgb, pixel))

    @app.post("/api/workspaces/<workspace_id>/processing/preview")
    def processing_preview(workspace_id):
        data = request.get_json()
        return (
            processing.submit(workspace_id, data["scene_id"], data["recipe"], data["editor_id"]),
            202,
        )

    @app.get("/api/workspaces/<workspace_id>/processing/previews/<preview_id>")
    def processing_progress(workspace_id, preview_id):
        return processing.preview(workspace_id, preview_id)

    @app.get("/api/workspaces/<workspace_id>/processing/previews/<preview_id>/data")
    def processing_data(workspace_id, preview_id):
        return send_file(
            processing.packet(workspace_id, preview_id), mimetype="application/octet-stream"
        )

    @app.post("/api/workspaces/<workspace_id>/processing/save")
    def processing_save(workspace_id):
        data = request.get_json()
        return processing.save(workspace_id, data["preview_id"], data["name"]), 201

    @app.post("/api/workspaces")
    def new_workspace():
        idle()
        data = request.get_json()
        return (
            lab.create_workspace(
                data.get("name", ""),
                data.get("camera_count", 4),
                [float(v) / 1000 for v in data.get("spacing_mm", [57, 57])],
                int(data.get("sheet_count", 1)),
                [float(v) / 1000 for v in data.get("second_offset_mm", [0, 215, 111])],
                data.get('handedness', 'right'),
            ),
            201,
        )

    @app.post("/api/workspaces/<workspace_id>/delete")
    def delete_workspace(workspace_id):
        idle()
        remaining = lab.delete_workspace(workspace_id)
        return dict(
            workspaces=lab.store.list("workspace"),
            remaining=remaining,
            next_workspace_id=remaining[0] if remaining else None,
        )

    @app.post("/api/workspaces/<workspace_id>/action")
    def action(workspace_id):
        data = request.get_json()
        name = data.get("action")
        if name != 'shared-handedness':
            idle()
        lab.workspace(workspace_id)
        if name == 'shared-handedness':
            return lab.set_shared_handedness(workspace_id, data['handedness'])
        if name == "confirm-mounts":
            return lab.confirm_mounts(workspace_id)
        if name == "assign-sensor":
            return lab.assign_sensor(workspace_id,str(data['camera_id']),data.get('sensor_id'),
                                     data.get('replace') is True)
        if name == "mark-moved":
            result = lab.mark_moved(workspace_id, str(data["camera_id"]))
            if lab.acquisition.synthetic:
                lab.acquisition.move(str(data["camera_id"]))
                save_demo()
            return result
        if name == "discard-capture":
            return lab.discard_capture(
                workspace_id,
                str(data["camera_id"]),
                data.get("round_id"),
                data.get("scene_id"),
                bool(data.get("unbind_sensor")),
            )
        if name == "reset-frame":
            if data.get("confirmation") != "NEW SHARED FRAME":
                raise ValueError("Type NEW SHARED FRAME to begin a new calibration epoch")
            return lab.reset_shared_frame(workspace_id)
        if name == "robot-restarted":
            return lab.robot_changed(workspace_id)
        if name == "reuse-robot":
            return lab.robot_changed(workspace_id, unchanged=True)
        if name == "round":
            return lab.begin_round(
                workspace_id,
                data["kind"],
                data.get("camera_ids"),
                data.get("reference_camera_id"),
                bool(data.get("axes_confirmed")),
            )
        if name == "close-round":
            return lab.close_round(workspace_id, data["round_id"])
        if name == "resume-round":
            return lab.resume(workspace_id, "round", data["round_id"])
        if name == "resume-scene":
            return lab.resume(workspace_id, "scene", data["scene_id"])
        if name == "activate":
            return lab.activate_calibration(
                workspace_id, data["calibration_id"], bool(data.get("allow_preliminary"))
            )
        if name == "register-robot":
            return lab.register_robot(
                workspace_id,
                data["anchor_id"],
                data["robot_xyz"],
                data.get("units", "m"),
                bool(data.get("axes_confirmed")),
                bool(data.get("tcp_confirmed")),
            )
        if name == "check-robot":
            return lab.check_robot(
                workspace_id, data["anchor_id"], data["robot_xyz"], data.get("units", "m")
            )
        if name == "scene":
            return lab.begin_scene(
                workspace_id,
                data.get("name", "Scene"),
                data["camera_ids"],
                data.get("quality_profile", "balanced"),
                float(data.get("voxel_mm", 3)),
                bool(data.get("strict", True)),
            )
        if name == "mask-decision":
            return extras.review_mask(
                workspace_id, data["review_id"], int(data["index"]), data["decision"]
            )
        if name == "configure-camera":
            return lab.configure_camera(workspace_id,str(data["camera_id"]),data["sensor_type"])
        if name == "configure-sensor-geometry":
            return lab.configure_sensor_geometry(workspace_id,str(data["camera_id"]),data.get("profile_id") or None)
        if name == "rename-camera":
            name = str(data["name"]).strip()
            if not name or len(name) > 60:
                raise ValueError("Use a camera name up to 60 characters")
            with lab.store.transaction() as tx:
                workspace = tx.get("workspace", workspace_id)
                workspace["cameras"][str(data["camera_id"])]["name"] = name
                return tx.put("workspace", workspace, replace=True)
        raise ValueError("Unknown workspace action")

    @app.post("/api/workspaces/<workspace_id>/selection")
    def selection(workspace_id):
        data = request.get_json()
        capture = lab.owned("capture", data["capture_id"], workspace_id)
        bounds = capture.get("rgb_size",[640,480])
        pixels = data.get("pixels", [])
        if not isinstance(pixels, list) or len(pixels) > 18:
            raise ValueError("Invalid selection draft")
        for pixel in pixels:
            if pixel is None:
                continue
            p = np.asarray(pixel, float)
            if (
                p.shape != (2,)
                or not np.isfinite(p).all()
                or np.any(p < 0)
                or np.any(p >= bounds)
            ):
                raise ValueError("Selection is outside the native RGB image")
        capture["selection_draft"] = pixels
        return lab.store.save("capture", capture, replace=True)

    @app.post("/api/workspaces/<workspace_id>/refine")
    def refine(workspace_id):
        data = request.get_json()
        return dict(pixel=lab.refine_click(workspace_id, data["capture_id"], data["pixel"]))

    @app.post('/api/workspaces/<workspace_id>/grid-suggest')
    def suggest_numbered_grid(workspace_id):
        from .grid_alignment import suggest_grid_from_two
        data = request.get_json()
        capture = lab.owned('capture', data['capture_id'], workspace_id)
        operation = lab.owned('round', capture.get('round_id'), workspace_id)
        if (capture['purpose'] != 'grid' or operation['status'] != 'open'
                or capture['shared_frame_id'] != lab.workspace(workspace_id)['shared_frame']['id']):
            raise ValueError('Choose a capture from the current open grid round')
        frame = load_frame(lab.store.artifact(capture['frame']))
        if frame.metadata['array_sha256'] != capture['array_sha256']:
            raise ValueError('The saved grid image changed')
        return dict(pixels=suggest_grid_from_two(frame.rgb, data['anchors']))

    def run_action(workspace_id, action, data, progress):
        if action == "capture":
            return lab.capture(
                workspace_id,
                str(data["camera_id"]),
                data.get("purpose", "preview"),
                data.get("round_id"),
                data.get("scene_id"),
                bool(data.get("stationary_confirmed")),
                int(data.get("pairs", 12)),
                progress,
            )
        if action == "observe":
            observation = lab.observe_grid(
                workspace_id, data["round_id"], data["capture_id"], data["pixels"], progress
            )
            value = lab.owned("round", data["round_id"], workspace_id)
            result = dict(observation_id=observation["id"], camera_id=observation["camera_id"])
            if (
                value["kind"] == "setup"
                or value["kind"] == "recalibrate"
                and observation["camera_id"] != value["reference_camera_id"]
            ):
                result["calibration"] = lab.fit_camera(workspace_id, observation["id"], progress)
            return result
        if action == "verify":
            return lab.verify_layout(
                workspace_id,
                data["round_id"],
                float(data.get("tolerance_mm", 5)) / 1000,
                float(data.get("angle_deg", 2)),
            )
        if action == "anchor":
            return lab.anchor(workspace_id, data["capture_id"], data["pixel"], progress)
        if action == "finish-scene":
            return lab.finish_scene(workspace_id, data["scene_id"], progress)
        if action == "retrieval-pair":
            return export_retrieval_pair(
                processing, workspace_id, data["scene_id"], data["object_id"], data["registration_id"],
                data["mask_revision_ids"], progress,
            )
        if action == "retrieval-cloud":
            return export_retrieval_scene(
                processing, workspace_id, data["scene_id"], data["registration_id"],
                data.get("historical") is True, progress,
            )
        if action == "episode-masks":
            episode, scenes = episodes.prepare_update(
                workspace_id, data["episode_id"], data["scene_id"], data["object_id"], data.get("expansion", 30)
            )
            return episodes.update(episode, scenes, data["object_id"], data.get("expansion", 30), progress)
        if action == "export-robot":
            return lab.export_robot(workspace_id, data["scene_id"], progress,saved_only=data.get('saved_only') is True,fit_id=data.get('fit_id'))
        if action == "reprocess":
            return extras.reprocess(
                workspace_id,
                data["scene_id"],
                data.get("quality_profile", "balanced"),
                float(data.get("voxel_mm", 3)),
                bool(data.get("strict", True)),
                progress,
            )
        if action == "monitor":
            return extras.monitor(
                workspace_id,
                str(data["camera_id"]),
                float(data.get("minutes", 10)),
                float(data.get("interval_seconds", 30)),
                data.get("roi", [288, 208, 64, 64]),
                progress,
            )
        if action == "prepare-masks":
            return extras.prepare_masks(
                workspace_id,
                data["scene_id"],
                data.get("object_id"),
                data.get("prompt"),
                data.get("device", "cpu"),
                bool(data.get("allow_download")),
                progress,
            )
        if action == "correct-box":
            return extras.correct_box(
                workspace_id, data["review_id"], int(data["index"]), data["box"], progress
            )
        if action == "extract":
            return extras.finish_extraction(
                workspace_id,
                data["review_id"],
                float(data.get("radius_cm", 0)),
                int(data.get("min_neighbors", 5)),
                int(data.get("inset", 1)),
                progress,
            )
        if action == "export-object":
            return extras.export_object(workspace_id, data["extraction_id"], progress)
        raise ValueError("Unknown operation")

    @app.post("/api/workspaces/<workspace_id>/jobs")
    def submit(workspace_id):
        lab.workspace(workspace_id)
        data = request.get_json()
        name = data.get("action")
        return (
            jobs.submit(
                workspace_id,
                name,
                data,
                lambda progress: run_action(workspace_id, name, data, progress),
            ),
            202,
        )

    @app.get('/api/workspaces/<workspace_id>/camera-refinement')
    def camera_refinement_state(workspace_id):
        workspace=lab.workspace(workspace_id)
        session_id=workspace.get('camera_refinement_session_id')
        value=lab.owned('camera_refinement',session_id,workspace_id) if session_id else None
        if value and value['shared_frame_id']!=workspace['shared_frame']['id']:
            value=None
        stale_reason=None
        if value and value['status'] not in ('cancelled','restored'):
            try:refinement.session(workspace_id,value['id'],require_run=False)
            except ValueError as error:stale_reason=str(error)
        eligible=[]
        for camera in workspace['cameras']:
            try:
                lab.profile(workspace,camera,strict=True,saved_only=True)
                eligible.append(camera)
            except ValueError:
                pass
        views=[]
        if value and value['pending']:
            for camera,capture_id in value['pending']['captures'].items():
                capture=lab.owned('capture',capture_id,workspace_id)
                views.append(dict(camera_id=camera,name=workspace['cameras'][camera]['name'],
                    width=capture['rgb_size'][0],height=capture['rgb_size'][1],
                    image_url=f'/api/workspaces/{workspace_id}/camera-refinement/{value["id"]}/image/{camera}?capture={capture_id}'))
        preferred=workspace.get('robot_reference_camera_id') or next(iter(sorted(eligible,key=lambda c:-SENSORS[workspace['cameras'][c].get('sensor_type','kinect_v1')]['robot_priority'])),None)
        return dict(session=value,workspace=workspace,eligible=eligible,views=views,run_id=lab.run_id,busy=jobs.busy(),stale_reason=stale_reason,preferred_reference=preferred)

    @app.post('/api/workspaces/<workspace_id>/camera-refinement/start')
    def camera_refinement_start(workspace_id):
        idle(); data=request.get_json()
        return refinement.start(workspace_id,data['camera_ids'],str(data['reference_camera_id']),data.get('circumference_mm',210)),201

    @app.post('/api/workspaces/<workspace_id>/camera-refinement/<session_id>/action')
    def camera_refinement_action(workspace_id,session_id):
        idle();data=request.get_json();name=data.get('action')
        if name=='boxes':return refinement.boxes(workspace_id,session_id,data['boxes'])
        if name=='accept':return refinement.accept(workspace_id,session_id)
        if name=='next':return refinement.next_round(workspace_id,session_id)
        if name=='review-last':return refinement.review_last(workspace_id,session_id)
        if name=='discard-round':return refinement.next_round(workspace_id,session_id,discard=True)
        if name=='save':return refinement.save(workspace_id,session_id)
        if name=='cancel':return refinement.cancel(workspace_id,session_id)
        if name=='restore-grid':return refinement.restore_grid(workspace_id,session_id)
        if name=='resume':return refinement.resume(workspace_id,session_id,data.get('unchanged'))
        raise ValueError('Unknown camera-refinement action')

    @app.post('/api/workspaces/<workspace_id>/camera-refinement/<session_id>/jobs')
    def camera_refinement_job(workspace_id,session_id):
        data=request.get_json();name=data.get('action')
        refinement.session(workspace_id,session_id)
        def run(progress):
            if name=='capture':return refinement.capture(workspace_id,session_id,str(data['camera_id']),data.get('stationary_confirmed'),progress)
            if name=='capture-all':return refinement.capture_all(workspace_id,session_id,progress)
            if name=='suggest':return refinement.suggest(workspace_id,session_id,data.get('camera_ids'),progress)
            if name=='fit':return refinement.fit(workspace_id,session_id,progress)
            raise ValueError('Unknown camera-refinement operation')
        return jobs.submit(workspace_id,'camera-balls-'+str(name),data,run),202

    @app.get('/api/workspaces/<workspace_id>/camera-refinement/<session_id>/image/<camera>')
    def camera_refinement_image(workspace_id,session_id,camera):
        import cv2
        value=lab.owned('camera_refinement',session_id,workspace_id)
        pending=value.get('pending')
        if not pending or camera not in pending['captures'] or request.args.get('capture')!=pending['captures'][camera]:
            raise ValueError('This capture is no longer the current ball-round image')
        capture=lab.owned('capture',pending['captures'][camera],workspace_id)
        frame=load_frame(lab.store.artifact(capture['frame']))
        if frame.metadata['array_sha256']!=capture['array_sha256']:raise ValueError('Saved camera image changed')
        ok,png=cv2.imencode('.png',frame.rgb[...,::-1])
        if not ok:raise ValueError('Image could not be encoded')
        return Response(png.tobytes(),mimetype='image/png')

    @app.get("/api/robot-frame/target.pdf")
    def robot_target_pdf():
        return send_file(Path(__file__).resolve().parents[1]/'config/robot_target_95mm.pdf',mimetype='application/pdf',download_name='robot_target_95mm.pdf')

    @app.post("/api/workspaces/<workspace_id>/robot-frame/start")
    def robot_start(workspace_id):
        idle()
        data=request.get_json()
        return robot.start(workspace_id,str(data["camera_id"]),data["offset_mm"]),201

    @app.post("/api/workspaces/<workspace_id>/robot-frame/<session_id>/action")
    def robot_action(workspace_id, session_id):
        idle()
        data=request.get_json();name=data.get("action")
        if name=="resume":
            return robot.resume(workspace_id,session_id,data.get("unchanged"))
        if name=="accept":
            return robot.accept(workspace_id,session_id)
        if name=="discard":
            return robot.discard(workspace_id,session_id)
        if name=="activate":
            return robot.activate(workspace_id,session_id)
        raise ValueError("Unknown robot calibration action")

    @app.post("/api/workspaces/<workspace_id>/robot-frame/<session_id>/jobs")
    def robot_job(workspace_id, session_id):
        data=request.get_json();name=data.get("action")
        robot.session(workspace_id,session_id)
        def run(progress):
            if name=="capture":
                return robot.capture(workspace_id,session_id,data["point_index"],data["small_xyz_mm"],progress)
            if name=="measure":
                return robot.measure(workspace_id,session_id,data.get("box"),progress)
            if name=="fit":
                return robot.fit(workspace_id,session_id,progress)
            if name=="auto-run":
                return robot.run_auto(workspace_id,session_id,data.get("delta_url","http://127.0.0.1:8000"),
                                      data.get("duration_s",6),data.get("settle_s",1.5),progress)
            raise ValueError("Unknown robot calibration operation")
        return jobs.submit(workspace_id,"robot-"+str(name),data,run),202

    @app.get("/api/workspaces/<workspace_id>/robot-frame/<session_id>/image")
    def robot_image(workspace_id, session_id):
        import cv2
        value=robot.session(workspace_id,session_id,current=False)
        item=value.get("pending")
        if request.args.get("point"):
            item=value["samples"].get(request.args["point"])
        if not item:
            raise ValueError("Capture a target image first")
        captured=lab.owned("capture",item["capture_id"],workspace_id)
        frame=load_frame(lab.store.artifact(captured['frame']))
        if frame.metadata['array_sha256']!=captured['array_sha256']:
            raise ValueError('The preserved target image changed')
        ok,png=cv2.imencode('.png',frame.rgb[...,::-1])
        if not ok: raise ValueError("Target image could not be encoded")
        return Response(png.tobytes(),mimetype='image/png')

    @app.get("/api/workspaces/<workspace_id>/robot-frame/cloud/<scene_id>")
    def robot_cloud_info(workspace_id, scene_id):
        return robot.cloud_info(workspace_id,scene_id,request.args.get('fit_id'))

    @app.get("/api/workspaces/<workspace_id>/robot-frame/cloud/<scene_id>/data")
    def robot_cloud_data(workspace_id, scene_id):
        if not request.args.get('registration_id') or not request.args.get('cloud_sha256'):
            raise ValueError('Load robot cloud information first')
        return Response(robot.packet(workspace_id,scene_id,request.args['registration_id'],request.args['cloud_sha256'],request.args.get('fit_id')),mimetype='application/octet-stream')

    @app.post("/api/workspaces/<workspace_id>/robot-frame/point")
    def robot_point(workspace_id):
        data=request.get_json()
        return robot.point(workspace_id,data['scene_id'],data['index'],data['registration_id'],data['cloud_sha256'],data.get('fit_id'))

    @app.get("/api/jobs/<job_id>")
    def job(job_id):
        return lab.store.get("job", job_id)

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel(job_id):
        return jobs.cancel(job_id)

    @app.get("/api/files/<path:relative>")
    def artifact(relative):
        path = lab.store.artifact(relative)
        if path.suffix.lower() not in (".png", ".jpg", ".json", ".npz", ".ply", ".html", ".raw"):
            raise ValueError("This file type is not an application artifact")
        return send_file(
            path, as_attachment=request.args.get("download") == "1", download_name=path.name
        )

    def overlay_mask_links(revision):
        return dict(
            revision, preview_url=file_url(revision["preview"]),
            masks=[dict(mask, url=file_url(mask["path"])) for mask in revision["masks"]],
        )

    @app.get("/api/workspaces/<workspace_id>/overlays/<scene_id>")
    def overlay_views(workspace_id, scene_id):
        capture = overlays.views(workspace_id, scene_id)
        scene = overlays.source(workspace_id, scene_id)
        saved = overlay_masks.current(scene)
        export_names = lab.workspace(workspace_id).get("overlay_export_names", {})
        candidates = {}
        for job in lab.store.list("job", workspace_id):
            if (job["action"] == "overlay-sam" and job["status"] == "complete"
                    and job["payload"]["scene_id"] == scene["id"]):
                result = job["result"]
                candidates.setdefault(result["camera_id"], dict(
                    result, job_id=job["id"], preview_url=file_url(result["preview"]),
                ))
        for view in capture["views"]:
            view["image_url"] = file_url(view["image"])
            view["render_url"] = file_url(view["render"]) if view["render"] else None
            revision = saved.get(view["camera_id"])
            view["saved_masks"] = overlay_mask_links(revision) if revision else None
            view["candidate_masks"] = candidates.get(view["camera_id"])
            view["export_name"] = export_names.get(view["camera_id"], f"camera_{view['camera_id']}")
        capture["mask_colors"] = MASK_COLORS
        return capture

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/export-names")
    def overlay_export_names(workspace_id, scene_id):
        cameras = overlays.source(workspace_id, scene_id)["camera_ids"]
        names = request.get_json().get("names")
        if not isinstance(names, dict) or set(names) != set(cameras):
            raise ValueError("Provide a filename for every view in this capture")
        names = {camera: overlay_export_name(name, "view") for camera, name in names.items()}
        if len(set(names.values())) != len(names):
            raise ValueError("Give each camera view a different filename")
        with lab.store.transaction() as tx:
            workspace = tx.get("workspace", workspace_id)
            workspace.setdefault("overlay_export_names", {}).update(names)
            tx.put("workspace", workspace, replace=True)
        return {"names": names}

    @app.get("/api/workspaces/<workspace_id>/overlays/<scene_id>/export-zip")
    def overlay_export_zip(workspace_id, scene_id):
        folder = overlay_export_name(request.args.get("folder"), "folder")
        result = BytesIO()
        with ZipFile(result, "w") as archive:
            for path, name in named_overlay_files(workspace_id, scene_id):
                archive.write(path, f"{folder}/{name}")
        result.seek(0)
        return send_file(result, mimetype="application/zip", as_attachment=True, download_name=f"{folder}.zip")

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/export-folder")
    def overlay_export_folder(workspace_id, scene_id):
        files = named_overlay_files(workspace_id, scene_id)
        chosen = choose_export_directory([name for _, name in files])
        if not chosen["folder"]:
            return {"cancelled": True}
        folder = Path(chosen["folder"]).resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("The chosen folder is no longer available")
        destinations = [folder / name for _, name in files]
        for path in destinations:
            if path.is_dir() or ((path.exists() or path.is_symlink()) and path.name not in chosen["replace"]):
                raise ValueError(f"The chosen folder contains an unapproved destination named {path.name}")
        with TemporaryDirectory(dir=folder) as staging:
            staging = Path(staging)
            previous = staging / "previous"
            previous.mkdir()
            for source, name in files:
                shutil.copyfile(source, staging / name)
            for path in destinations:
                if path.exists() or path.is_symlink():
                    shutil.copy2(path, previous / path.name, follow_symlinks=False)
            saved = []
            try:
                for path in destinations:
                    (staging / path.name).replace(path)
                    saved.append(path)
            except OSError:
                for path in reversed(saved):
                    original = previous / path.name
                    if original.exists() or original.is_symlink():
                        original.replace(path)
                    else:
                        path.unlink()
                raise
        return {"folder": str(folder), "files": [name for _, name in files]}

    def named_overlay_files(workspace_id, scene_id):
        names = lab.workspace(workspace_id).get("overlay_export_names", {})
        files = []
        for view in overlays.views(workspace_id, scene_id)["views"]:
            camera = view["camera_id"]
            if not view["render"] or camera not in names:
                raise ValueError("Render all named views before exporting")
            name = overlay_export_name(names[camera], "view")
            files.append((lab.store.artifact(view["render"]), f"{name}.png"))
        if len({name for _, name in files}) != len(files):
            raise ValueError("Give each camera view a different filename")
        return files

    def overlay_export_name(name, kind):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name.strip()):
            raise ValueError(f"Use letters, numbers, underscores or hyphens for the {kind} name")
        return name.strip().lower()

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/<camera_id>/state")
    def overlay_state(workspace_id, scene_id, camera_id):
        return overlays.save_state(workspace_id, scene_id, camera_id, request.get_json())

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/<camera_id>/render")
    def overlay_render(workspace_id, scene_id, camera_id):
        result = overlays.save_render(workspace_id, scene_id, camera_id, request.get_json())
        return dict(**result, url=file_url(result["path"]))

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/<camera_id>/segment")
    def overlay_segment(workspace_id, scene_id, camera_id):
        scene = overlays.source(workspace_id, scene_id)
        capture = overlays.capture(scene, camera_id)
        state = overlays.read_state(overlays.image(capture)) or {}
        boxes = state.get("boxes")
        if not boxes:
            raise ValueError("Draw at least one box around a visible object")
        return jobs.submit(
            workspace_id, "overlay-sam", dict(scene_id=scene["id"], camera_id=camera_id),
            lambda progress: overlay_masks.generate(scene, camera_id, boxes, progress),
        ), 202

    @app.post("/api/workspaces/<workspace_id>/overlays/<scene_id>/<camera_id>/masks")
    def overlay_save_masks(workspace_id, scene_id, camera_id):
        scene = overlays.source(workspace_id, scene_id)
        revision = overlay_masks.save(scene, camera_id, request.get_json()["job_id"])
        return overlay_mask_links(revision)

    @app.post("/api/workspaces/<workspace_id>/episodes")
    def create_episode(workspace_id):
        data = request.get_json()
        return episodes.create(workspace_id, data["scene_id"], data["name"]), 201

    @app.post("/api/workspaces/<workspace_id>/episodes/<episode_id>/steps")
    def append_episode_step(workspace_id, episode_id):
        idle()
        data = request.get_json()
        return episodes.append(workspace_id, episode_id, data["scene_id"], data["removed_id"])

    @app.post("/api/workspaces/<workspace_id>/episodes/<episode_id>/observations")
    def observe_episode(workspace_id, episode_id):
        idle()
        return episodes.observe(workspace_id, episode_id, request.get_json()["scene_id"])

    @app.get("/api/workspaces/<workspace_id>/retrieval-registration")
    def retrieval_registration(workspace_id):
        return registration_info(lab, workspace_id)

    @app.post("/api/workspaces/<workspace_id>/retrieval-placement-pixel")
    def retrieval_placement_pixel(workspace_id):
        data = request.get_json()
        return placement_pixel(lab, workspace_id, data["capture_id"], data["pixel"], data["registration_id"])

    @app.post("/api/workspaces/<workspace_id>/episodes/<episode_id>/update-masks")
    def update_episode_masks(workspace_id, episode_id):
        data = request.get_json()
        scene_id, object_id, expansion = data["scene_id"], data["object_id"], data.get("expansion", 30)
        episode, scenes = episodes.prepare_update(workspace_id, episode_id, scene_id, object_id, expansion)
        return jobs.submit(
            workspace_id, "episode-masks", dict(episode_id=episode_id, scene_id=scene_id, object_id=object_id),
            lambda progress: episodes.update(episode, scenes, object_id, expansion, progress),
        ), 202

    @app.get('/api/workspaces/<workspace_id>/shared-cloud/<scene_id>/<kind>')
    def shared_output(workspace_id, scene_id, kind):
        handedness = request.args.get('handedness', lab.workspace(workspace_id)['shared_frame'].get('handedness', 'right'))
        path = shared_cloud_output(lab, workspace_id, scene_id, handedness, kind)
        return send_file(path, as_attachment=request.args.get('download') == '1', download_name=path.name)

    @app.post("/api/workspaces/<workspace_id>/pixel")
    def pixel(workspace_id):
        data = request.get_json()
        item = lab.owned(
            "export" if data.get("export_id") else "scene",
            data.get("export_id") or data["scene_id"],
            workspace_id,
        )
        session = json.loads(lab.store.artifact(item["session"]).read_text())
        view = next(
            (v for v in session["views"] if v.get("camera_id") == str(data["camera_id"])), None
        )
        if view is None:
            raise ValueError("This scene does not contain that camera")
        processed = session.get("processing_version", 0) >= 1
        kind = "single_frame"
        temporal_support = None
        temporal_spread = None
        u, v = map(int, data["pixel"])
        with np.load(view["cloud"], allow_pickle=False) as bundle:
            height, width = bundle["color_pixel_xyz"].shape[:2]
            if not 0 <= u < width or not 0 <= v < height:
                raise ValueError("Pixel must lie inside the native RGB image")
            point = bundle["color_pixel_xyz"][v, u]
            metadata = json.loads(str(bundle["metadata"]))
            if processed:
                uv = bundle["color_pixels_xy"]
                rows = np.flatnonzero((uv == [u, v]).all(axis=1) & bundle["has_color"])
        if processed:
            point = np.full(3, np.nan)
            with np.load(session["final_cloud"], allow_pickle=False) as bundle:
                metadata = json.loads(str(bundle["metadata"]))
                if len(rows):
                    matches = (
                        (bundle["source_view"] == session["views"].index(view))
                        & (bundle["source_view_point_indices"] == rows[0])
                        & ~bundle["is_generated"]
                        & bundle["has_color"]
                    )
                    accepted = np.flatnonzero(matches)
                    if len(accepted):
                        point = bundle["points"][accepted[0]]
                        if "is_temporal" in bundle and bundle["is_temporal"][accepted[0]]:
                            kind = "temporal_estimate"
                            temporal_support = int(bundle["temporal_support"][accepted[0]])
                            temporal_spread = float(bundle["temporal_spread_mm"][accepted[0]])
        if metadata.get('frame_kind') == 'shared':
            handedness = data.get('handedness', lab.workspace(workspace_id)['shared_frame'].get('handedness', 'right'))
            point = point @ shared_basis(metadata.get('shared_frame_handedness', 'right')) @ shared_basis(handedness)
            metadata['shared_frame_handedness'] = handedness
        return dict(
            measurement_kind=kind,
            shared_frame_handedness=metadata.get('shared_frame_handedness') if metadata.get('frame_kind') == 'shared' else None,
            temporal_support=temporal_support,
            temporal_spread_mm=temporal_spread,
            accepted=bool(np.isfinite(point).all()),
            xyz_m=point.tolist() if np.isfinite(point).all() else None,
            frame=metadata["frame"],
            units="meters",
        )

    @app.post("/api/demo/connect")
    def demo_connect():
        idle()
        if not lab.acquisition.synthetic:
            raise ValueError("Synthetic controls are available only in demo mode")
        lab.acquisition.connect(str(request.get_json().get("camera_id", "")))
        save_demo()
        return dict(connected=lab.acquisition.connected)

    @app.post("/api/workspaces/<workspace_id>/demo-labels")
    def demo_labels(workspace_id):
        if not lab.acquisition.synthetic:
            raise ValueError("Synthetic labels are available only in demo mode")
        data = request.get_json()
        capture = lab.owned("capture", data["capture_id"], workspace_id)
        workspace = lab.workspace(workspace_id)
        points = grid_points(workspace["shared_frame"]["spacing_m"])
        if capture.get("round_id"):
            value = lab.owned("round", capture["round_id"], workspace_id)
            if value["kind"] in ("verify", "recalibrate"):
                from scipy.spatial.transform import Rotation
                from .transforms import RigidTransform

                points = RigidTransform(
                    Rotation.from_euler("z", 13, degrees=True).as_matrix(), [0.018, -0.012, 0]
                ).apply(points)
        points = lab.acquisition.pose(capture["camera_id"]).inverse().apply(points)
        frame = load_frame(lab.store.artifact(capture['frame']))
        ci=frame.metadata.get('color_intrinsics',dict(fx=625,fy=625,cx=320,cy=240))
        return dict(
            pixels=np.column_stack(
                (points[:, 0] / points[:, 2] * ci['fx'] + ci['cx'], -points[:, 1] / points[:, 2] * ci['fy'] + ci['cy'])
            ).tolist()
        )

    return app
