# Object clouds from saved sessions

For the current browser workflow with **DINO + local SAM**, automatic ball
suggestions and a free-text object filter, use the
[processing guide](../docs/point-cloud-processing.md#set-up-dino-and-the-local-sam-models).
It reuses the existing `pytorch` environment through a separate worker.
The instructions below describe the older catalog-based **SAM2** extraction tool.

Activate `pointcloudgen` with the optional model dependencies installed, then run
from the repository root on Linux or Windows:

```powershell
python modular_code/extract_object.py
```

Choose a completed session number, then an object number/name. No Kinect,
calibration, recapture, or grasp-generation step runs. Interactive mode reviews
each native RGB mask: **Y** accepts, **N** skips that view, **B** draws a corrected
box and reruns SAM2, **Q** cancels safely. Review is useful even with previously
tuned prompts: detection can choose a similar package in a new scene. A missing
detection or rejected view contributes no object points; other views can still
contribute.

For a specified session/object, optionally retaining mask review:

```powershell
python modular_code/extract_object.py --session modular_code/data/sessions/SESSION --object vitamin_c_bottle --review
```

Batch commands with both arguments do not prompt for review by default. Use
`--review` to enable it or `--no-review` explicitly for unattended runs. Review
requires OpenCV's image window on a graphical desktop; session/object selection
is in the terminal. Fully interactive mode includes an optional expansion prompt, off by
default.

## Install the optional model backend

Activate `pointcloudgen`, then run from `modular_code/`:

```bash
python -m pip install -r requirements-segmentation.txt
```

The core capture/calibration workflow does not require these packages. Add
`--allow-download` to extraction when model weights are not cached locally;
weights are downloaded to the user's Hugging Face cache, outside this repository.
First-time model inference requires separate verification on the target machine.

## Models and object settings

The model backend uses
`openmmlab-community/mm_grounding_dino_large_all` and
`facebook/sam2.1-hiera-small`. Only DINO detection, SAM2 prompted segmentation,
and its box/mask candidate ranking are included. SAM1 fallback, keypoints,
cropping for grasp generation, simulation, and robot grasp execution are omitted.

`config/object_prompts.json` stores the object prompts, per-object detection
thresholds, and expected instance counts. The default DINO text threshold is 0.15,
SAM2 mask threshold is 0, and `sam_min_iou=0` applies no additional IoU rejection.
Review prompts for the objects used in your lab. The catalog accepts per-object
`text_threshold`, `sam_mask_threshold`, `sam_min_iou`, and `max_objects` overrides.
`expected_instances` is a maximum/default detection count, not a visibility
guarantee. Multiple detected instances of one catalog object are combined; this
does not establish persistent per-instance identities between views.

Model loads use existing local Hugging Face snapshots by default, with no Hub
probe required. `--allow-download` explicitly permits fetching missing weights.
`--device auto` chooses CUDA when available; `--device cpu` is supported. The
`pointcloudgen` core environment needs the optional dependencies in
`requirements-segmentation.txt` before model inference. Install a PyTorch build
suited to the machine; CPU inference is supported. Use
`--catalog path/to/object_prompts.json` to load a different object catalog.

## Mapping and expansion

Each mask is returned on the original **640x480 RGB grid**. Saved
`color_pixels_xy` connects measured cloud rows to these RGB pixels; native depth
pixels are never treated as RGB coordinates. Source RGB hashes, camera poses,
frame names, units, robot origins, and merged source-view order are checked.

The final merged cloud's measured representative provenance determines each
row's source camera and exact source RGB pixel. Selection uses that camera's
mask, inset by one RGB pixel by default. The result is a strict subset of the
chosen session's final cloud, with original row indices recorded. No new
voxelization, calibration transform, average, smoothing, hole filling, or point
movement occurs. Previously filtered-out points cannot be recovered by this
extraction operation. A row whose source camera missed the object is omitted;
other views' detections do not synthesize a replacement for that row.

Optional proximity expansion:

```powershell
python modular_code/extract_object.py --session modular_code/data/sessions/SESSION --object vitamin_c_bottle --expand-cm 0.5 --min-neighbors 5 --review
```

This means a 5 mm radius and at least five ORIGINAL strict seed points within
that radius. Expansion makes exactly one pass against the fixed seed set; newly
added points cannot grow the object farther. Candidates must already exist in
the initial scene cloud and project into the same source view's mask, enlarged
by at most `--expansion-pixels` (default two RGB pixels). This prevents unlimited
growth across the table, but touching objects/support surfaces can still be
included near a mask boundary. Expansion is geometric evidence, not certified
object membership. Use zero radius to disable, `--mask-inset 0` for no mask inset,
or `--expansion-pixels 0` to restrict expansion to the original mask itself.

## Saved outputs

```
SESSION/separated_objects/OBJECT_ID/TIMESTAMP_ID/
  object_cloud.npz
  object_cloud.ply
  object_cloud.viewer.html
  report.json
  view_01/
    mask.png, mask_core.png, instance_01.png, overlay.png
    detections.json, mask_provenance.json
  view_02/ ...
```

Each extraction writes a new folder. Original captures, scene clouds,
calibrations, and session manifests are unchanged. Empty detections write a
`not_found` report/masks instead of fabricating an object cloud. Cancelled/failed
attempts retain their status and available diagnostics.

Open the HTML to rotate/pan/zoom, or import PLY into your preferred point-cloud
tool. NPZ contains exact `points`, `colors`, `source_indices` into the scene
cloud, `source_view`, `source_view_point_indices`, `is_strict_seed`, and
`seed_neighbors`, plus existing view-support fields when available. For example:

```python
import numpy as np
with np.load('object_cloud.npz') as obj, np.load('merged.npz') as scene:
    assert np.array_equal(obj['points'], scene['points'][obj['source_indices']])
    assert np.array_equal(obj['colors'], scene['colors'][obj['source_indices']])
```

Reuse an extraction's saved masks without running models again:

```powershell
python modular_code/extract_object.py --session modular_code/data/sessions/SESSION --object vitamin_c_bottle --masks-dir PREVIOUS_EXTRACTION_FOLDER --expand-cm 0.5 --no-open
```

Mask reuse verifies RGB identity, object ID, mask-file hashes, and prompt/settings
hashes. It can use the same native RGB with a reprocessed cloud, while preserving
the new chosen cloud's exact rows. Reviewed masks may be reused, but manual SAM2
box correction requires models, so rerun without `--masks-dir` for that action.

`--list-sessions` and `--list-objects` show available choices without loading
models. `--sessions-root` selects another saved-session directory; `--no-open`
saves the viewer without launching it. Legacy merged clouds without representative
source-view metadata are rejected; reprocess their original captures first.

Model API references: [large DINO model](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all)
and [SAM2 documentation](https://huggingface.co/docs/transformers/model_doc/sam2).
