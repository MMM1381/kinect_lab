"""Native RGB masks select measured source rows after alignment, before sampling."""
import cv2
import numpy as np


def rows_in_mask(view, mask, has_color):
    frame = view["reference"]
    if mask.shape != frame.rgb.shape[:2] or mask.dtype != bool:
        raise ValueError("Object mask must match the source camera's native RGB grid")
    # A fixed one-pixel inset avoids assigning a foreground silhouette to nearby
    # background depth. Never infer RGB coordinates from native depth indices.
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    xy = view["arrays"]["depth_pixels_xy"]
    uv = frame.color_uv[xy[:, 1], xy[:, 0]]
    inside = ((uv >= 0) & (uv < [mask.shape[1], mask.shape[0]])).all(axis=1)
    keep = np.zeros(len(xy), bool)
    keep[inside] = core[uv[inside, 1], uv[inside, 0]]
    return keep & has_color


def select_object(raw, step, has_color, segmenter, progress):
    if segmenter is None:
        raise ValueError("Object filtering needs the model worker. Open this raw capture in the web processing editor.")
    if step["boxes"] and step["source_scene_id"] != raw.manifest["scene_id"]:
        raise ValueError("Object boxes belong to another scene; clear or redraw them")
    if set(step["boxes"]) - {v["entry"]["camera_id"] for v in raw.views}:
        raise ValueError("Object boxes identify a camera outside this scene")
    masks, reports = [], []
    for view in raw.views:
        progress.check()
        entry = view["entry"]
        progress.log(f'Segmenting object in {entry["camera"]}…')
        instances, details = segmenter.segment(view["reference"].rgb, step["prompt"], "object", progress,
                                              dino_variant=step["dino_variant"], sam_variant=step["sam_variant"],
                                              boxes=step["boxes"].get(entry["camera_id"]))
        union = instances.any(axis=0)
        start, count = entry["raw_offset"], entry["raw_count"]
        keep = rows_in_mask(view, union, has_color[start:start+count])
        masks.append(keep)
        reports.append(dict(details, camera_id=entry["camera_id"], camera=entry["camera"],
                            reference_sha256=entry["reference_sha256"], mask_pixels=int(union.sum()),
                            instances=int(instances.reshape(len(instances), -1).any(axis=1).sum()) if len(instances) else 0,
                            selected_native_rows=int(keep.sum())))
    return np.concatenate(masks), dict(method="dino_sam_native_rgb_v1", prompt=step["prompt"], views=reports,
                                      mask_inset_px=1, source_scene_id=raw.manifest["scene_id"],
                                      dino_variant=step["dino_variant"], sam_variant=step["sam_variant"],
                                      note="Union of matching instances in each view; no cross-view instance identity tracking.")
