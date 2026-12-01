"""Read saved RGB views and store the legacy overlay tool's PNGs and drafts."""

from base64 import b64decode
from binascii import Error as Base64Error
import json
from hashlib import sha256
import math
from pathlib import Path
import subprocess
import sys
from struct import unpack
from tempfile import NamedTemporaryFile
from threading import Lock

import cv2
import numpy as np

from .segmentation.options import validate_boxes
from .lab_store import now


_PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_DIRECTIONS = ("right", "left", "front", "back")
MAX_EXPORT_PIXELS = 12_000_000


def choose_export_directory(filenames):
    """Open a native dialog on the same desktop as the local Kinect service."""
    picker = '''
import json, os, sys
import tkinter as tk
from tkinter import filedialog, messagebox

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
folder = filedialog.askdirectory(parent=root, title="Save camera views to folder", mustexist=True)
existing = [name for name in sys.argv[1:] if folder and os.path.lexists(os.path.join(folder, name))]
if existing and not messagebox.askyesno("Replace camera views?", "Replace these files?\\n\\n" + "\\n".join(existing), parent=root):
    folder = ""
print(json.dumps({"folder": folder, "replace": existing}))
root.destroy()
'''
    try:
        result = subprocess.run([sys.executable, "-c", picker, *filenames],
                                capture_output=True, text=True, timeout=300, check=True)
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("The desktop folder picker could not open or timed out. Use Save for a ZIP download.") from error
    return json.loads(result.stdout)


def export_crop(value, width=None, height=None):
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 4
            or any(type(edge) is not int for edge in value)):
        raise ValueError("Use a crop in native RGB pixel coordinates")
    x0, y0, x1, y1 = value
    if (x0 < 0 or y0 < 0 or x1 - x0 < 4 or y1 - y0 < 4
            or (width is not None and (x1 > width or y1 > height))):
        raise ValueError("Draw a crop at least four pixels wide and high inside the native RGB image")
    return value


def export_scale(value):
    if type(value) is not int or value not in (1, 2, 3, 4):
        raise ValueError("Choose an export scale from 1× to 4×")
    return value


def _png_size(header):
    if len(header) < 24 or not header.startswith(_PNG_HEADER):
        raise ValueError("Expected a PNG image")
    return unpack(">II", header[16:24])


def _image_size(image):
    with image.open("rb") as original:
        return _png_size(original.read(24))


def _position(marker):
    for axis in ("x", "y"):
        value = marker[axis]
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
            raise ValueError("Overlay positions must be fractions from 0 to 1")
    return dict(x=marker["x"], y=marker["y"])


def _marker_state(state):
    ids = state["ids"]
    chevrons = state["chevrons"]
    if not isinstance(ids, list) or len(ids) > 1000 or set(chevrons) != set(_DIRECTIONS):
        raise ValueError("Invalid overlay markers")
    seen = set()
    clean_ids = []
    for marker in ids:
        marker_id = marker["id"]
        if type(marker_id) is not int or not 0 <= marker_id <= 999 or marker_id in seen:
            raise ValueError("Overlay IDs must be unique integers from 0 to 999")
        seen.add(marker_id)
        clean_ids.append(dict(id=marker_id, **_position(marker)))
    clean_chevrons = {}
    for name in _DIRECTIONS:
        marker = chevrons[name]
        if type(marker["enabled"]) is not bool:
            raise ValueError("Invalid chevron visibility")
        clean_chevrons[name] = dict(**_position(marker), enabled=marker["enabled"])
    clean = dict(ids=clean_ids, chevrons=clean_chevrons)
    if "target" in state:
        clean["target"] = _position(state["target"])
    if "boxes" in state:
        clean["boxes"] = [record["box"] for record in box_records(state["boxes"])]
    if "export_crop" in state:
        clean["export_crop"] = export_crop(state["export_crop"])
    if "export_scale" in state:
        clean["export_scale"] = export_scale(state["export_scale"])
    return clean


def box_records(boxes, width=None, height=None):
    if not isinstance(boxes, list):
        raise ValueError("Draw boxes around objects in this camera view")
    return validate_boxes(
        [dict(id=i, box=box, origin="manual") for i, box in enumerate(boxes, 1)],
        width, height,
    )


def _atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


class Overlays:
    def __init__(self, lab):
        self.lab = lab
        self.store = lab.store
        self.state_lock = Lock()

    def source(self, workspace_id, scene_id):
        scene = self.lab.owned("scene", scene_id, workspace_id)
        if scene.get("scene_kind") == "processed":
            scene = self.lab.owned("scene", scene["raw_source_scene_id"], workspace_id)
        if scene["status"] != "complete" or not scene.get("captures"):
            raise ValueError("Choose a completed capture with saved camera views")
        return scene

    def capture(self, scene, camera_id):
        if camera_id not in scene["captures"]:
            raise ValueError("This capture does not contain that camera")
        capture = self.lab.owned("capture", scene["captures"][camera_id], scene["workspace_id"])
        if capture["camera_id"] != camera_id:
            raise ValueError("The saved camera view does not match the capture")
        return capture

    def image(self, capture):
        return self.store.artifact(Path(capture["frame"]).with_name("rgb.png"))

    def read_state(self, image):
        state = self._read_states(image.with_name(".overlay_state.json")).get(image.name)
        return _marker_state(state) if state is not None else None

    def _output(self, image):
        folder = image.parent.with_name(image.parent.name + "_overlaid")
        output = folder / image.name
        self.store.relative(output)
        if folder.is_symlink() or output.is_symlink():
            raise ValueError("The overlay output must be beside the original image folder")
        return output

    @staticmethod
    def _read_states(path):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    @staticmethod
    def _crop_record_id(scene, capture, size):
        pose_id = capture.get("pose_id")
        frame_id = capture.get("shared_frame_id") or scene.get("shared_frame_id")
        if not pose_id or not frame_id:
            return None
        scope = [scene["workspace_id"], frame_id, capture["camera_id"], pose_id, *size]
        return "overlay-crop-" + sha256(json.dumps(scope).encode()).hexdigest()

    def views(self, workspace_id, scene_id):
        scene = self.source(workspace_id, scene_id)
        cameras = self.lab.workspace(workspace_id)["cameras"]
        crops = {item["id"]: item["crop"] for item in self.store.list("overlay_crop", workspace_id)}
        result = []
        for camera_id in scene["camera_ids"]:
            capture = self.capture(scene, camera_id)
            image = self.image(capture)
            output = self._output(image)
            result.append(dict(
                camera_id=camera_id,
                name=cameras.get(camera_id, {}).get("name", f"Camera {camera_id}"),
                image=self.store.relative(image),
                state=self.read_state(image),
                suggested_crop=crops.get(self._crop_record_id(scene, capture, _image_size(image))),
                render=self.store.relative(output) if output.is_file() else None,
            ))
        return dict(scene_id=scene["id"], views=result)

    def save_state(self, workspace_id, scene_id, camera_id, payload):
        image = self.image(self.capture(self.source(workspace_id, scene_id), camera_id))
        state = _marker_state(payload)
        if state.get("export_crop"):
            export_crop(state["export_crop"], *_image_size(image))
        path = image.with_name(".overlay_state.json")
        with self.state_lock:
            saved = self._read_states(path)
            saved[image.name] = state
            _atomic_write(path, json.dumps(saved, indent=2).encode("utf-8"))
        return dict(ok=True)

    def save_render(self, workspace_id, scene_id, camera_id, payload):
        scene = self.source(workspace_id, scene_id)
        capture = self.capture(scene, camera_id)
        image = self.image(capture)
        size = _image_size(image)
        transformed = "overlay_layer" in payload
        data_url = payload.get("overlay_layer" if transformed else "image_data")
        prefix = "data:image/png;base64,"
        if not isinstance(data_url, str) or not data_url.startswith(prefix):
            raise ValueError("Expected a PNG data URL")
        try:
            data = b64decode(data_url[len(prefix):], validate=True)
        except Base64Error as error:
            raise ValueError("Invalid PNG encoding") from error
        crop = export_crop(payload.get("export_crop"), *size) if transformed else None
        scale = export_scale(payload.get("export_scale")) if transformed else 1
        x0, y0, x1, y1 = crop or [0, 0, *size]
        dimensions = ((x1 - x0) * scale, (y1 - y0) * scale)
        if dimensions[0] * dimensions[1] > MAX_EXPORT_PIXELS:
            raise ValueError("Choose a smaller crop or scale. Exports are limited to 12 megapixels.")
        if _png_size(data[:24]) != dimensions:
            raise ValueError("The overlay PNG must match the export dimensions")
        layer = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if layer is None:
            raise ValueError("The overlay PNG is invalid")
        if transformed:
            if layer.shape != (*dimensions[::-1], 4) or layer.dtype != np.uint8:
                raise ValueError("Expected an 8-bit RGBA overlay layer")
            rgb = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if rgb is None:
                raise ValueError("The original RGB image could not be decoded")
            cropped = rgb[y0:y1, x0:x1]
            rendered = (cv2.resize(cropped, dimensions, interpolation=cv2.INTER_LANCZOS4)
                        if scale > 1 else cropped.copy())
            x, y, w, h = cv2.boundingRect(layer[:, :, 3].copy())
            if w and h:
                region = rendered[y:y+h, x:x+w]
                foreground = layer[y:y+h, x:x+w]
                alpha = foreground[:, :, 3:].astype(np.uint16)
                region[:] = (foreground[:, :, :3] * alpha + region * (255 - alpha) + 127) // 255
            ok, png = cv2.imencode(".png", rendered)
            if not ok:
                raise ValueError("The processed overlay PNG could not be encoded")
            data = png.tobytes()
        output = self._output(image)
        output.parent.mkdir(exist_ok=True)
        _atomic_write(output, data)
        if crop:
            crop_id = self._crop_record_id(scene, capture, size)
            if crop_id:
                value = dict(id=crop_id, workspace_id=workspace_id, created_at=now(), crop=crop)
                with self.store.transaction() as tx:
                    exists = any(item["id"] == crop_id for item in tx.list("overlay_crop", workspace_id))
                    tx.put("overlay_crop", value, replace=exists)
        return dict(path=self.store.relative(output), width=dimensions[0], height=dimensions[1])
