"""Stable recipe model names and native-image box validation; no ML dependencies."""
from copy import deepcopy
import numpy as np

DINO_MODELS = {
    "tiny": "IDEA-Research/grounding-dino-tiny",
    "large": "openmmlab-community/mm_grounding_dino_large_all",
}
SAM_CHECKPOINTS = {"b": "sam_vit_b_01ec64.pth", "h": "sam_vit_h_4b8939.pth"}


def validate_models(dino_variant, sam_variant):
    if (not isinstance(dino_variant, str) or not isinstance(sam_variant, str)
            or dino_variant not in DINO_MODELS or sam_variant not in SAM_CHECKPOINTS):
        raise ValueError("Choose DINO Tiny/Large and SAM ViT-B/ViT-H")


def validate_boxes(boxes, width=None, height=None):
    if not isinstance(boxes, list) or len(boxes) > 32:
        raise ValueError("Use at most 32 object boxes per camera")
    ids = set()
    for item in boxes:
        if not isinstance(item, dict) or set(item) != {"id", "box", "origin"}:
            raise ValueError("Each object box needs an ID, rectangle and origin")
        if type(item["id"]) is not int or not 1 <= item["id"] <= 1000000 or item["id"] in ids:
            raise ValueError("Object box IDs must be unique positive integers within each view")
        ids.add(item["id"])
        if item["origin"] not in ("dino", "manual"):
            raise ValueError("Object box origin must be dino or manual")
        a = np.asarray(item["box"], float)
        if (a.shape != (4,) or not np.isfinite(a).all() or np.any(a < 0)
                or a[0] >= a[2] or a[1] >= a[3] or np.max(a) > 10000):
            raise ValueError("Draw a nonempty box around the complete object")
        if width is not None and (a[2] > width or a[3] > height):
            raise ValueError("Object box extends outside the native RGB image")
    return deepcopy(boxes)
