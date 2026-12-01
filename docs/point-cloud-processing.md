# Raw captures and interactive processing

Start the application in `pointcloudgen`:

```bash
python modular_code/run_web.py
```

Use `--demo` to practice with synthetic cameras and separate demo storage.

## Capture first

Create a **new scene** in **Capture & merge**, capture the selected cameras one
USB connection at a time, and choose **Save raw scene**. Keep objects stationary
between views. Open **Process point cloud**, or choose **Processing** in the sidebar.

New scenes preserve complete RGB/depth bursts, native XYZ and RGB mappings, frame
timestamps, sensor/mount identities, and copies of their calibration transforms.
The raw combined cloud contains every finite native depth return from the selected
reference frame of each view. It is concatenated without quality filtering or
voxel reduction. The other burst frames remain available for temporal checks and
future processing methods. Missing depth, invalid sentinels, and nonfinite XYZ
are not geometric points; their original raster values still remain in the bundles.
Points without reliable RGB are shown in gray.

The new editor accepts this versioned raw format. Earlier processed sessions stay
in History and are not migrated into the editor. Start a new scene to use the new
format, including when an older capture round is still open.

## Adjust a processing recipe

The **Left-handed shared frame** switch reverses Z while preserving X, Y and
the grid origin. It works on existing raw captures and saved processing revisions.
The preview updates automatically; the completion status names the applied
handedness. Spatial selections follow the same physical region when switching.
Save the processed result to retain the chosen convention in its cloud and recipe.
Robot-coordinate exports account for the shared convention automatically.

Select a raw capture at the top of the Processing page. Its initial recipe is
**Current Balanced**, with the existing depth, temporal, edge, and color-boundary
policy. Multi-camera defaults include a **3 mm voxel reduction** step, now visible
and optional here. **Current Conservative** uses the stricter burst/edge policy.
**Raw measurements** disables optional processing and restores the full source.

Each processing card has its own enable switch. Expand a card to edit parameters.
The viewer keeps its angle and zoom while applying changes automatically after a
short pause. Status text shows loading, applying, completion time, and errors. A
newer request replaces an older pending preview; stale results are never displayed
over newer settings. **Apply now** applies the current recipe immediately.

Point counts distinguish raw measurements, retained measurements, and interpolated
points. For very large results the browser displays at most 500,000 sampled points;
the displayed/full counts identify that limit. Filtering and saving always use
the complete dataset. Changing **Point size** only changes the display.

| Step | Meaning and controls |
| --- | --- |
| Depth range | Minimum/maximum camera distance in meters; it does not extend the sensor's operating range. |
| Burst stability | Median consensus or full-burst range, tolerance in millimeters, and required valid fraction. Balanced defaults use 10 mm and 90% agreement. |
| Depth-edge protection | Depth-jump threshold in millimeters and native-grid inset in pixels. |
| Color-boundary protection | RGB-boundary margin and whether to retain gray points without reliable color. |
| Temporal fusion | Optional median or outlier-rejected mean of per-pixel native burst measurements. Support, spread, separated-surface and color-mapping guards precede spatial processing. |
| Multi-ball alignment | Scene-local rotation and translation from three or more equal-size balls. DINO suggests editable boxes in each RGB view; one reference camera stays fixed. |
| Color filter | Pick an RGB color in the cloud and adjust Lab distance, or use hue/saturation/brightness intervals. Hue is 0–360° and can wrap through red; saturation/brightness are 0–1. Invert excludes matching colors. Uncolored points do not qualify as a color match. |
| XYZ crop | Shared-frame X/Y/Z bounds, in meters. |
| Polygon crop | An editable footprint in XY, XZ, or YZ, extruded between height limits along the remaining axis. Invert keeps points outside the volume. |
| Plane removal | Find a supported dominant plane near a chosen axis, or pick three non-collinear points. Set plane thickness in millimeters. The negative-side option is relative to the chosen positive normal axis. |
| Outlier removal | Radius/minimum-other-neighbor filtering, or statistical neighbor-distance filtering with a deviation multiplier. |
| Object by description | Grounding DINO detects a text prompt; local SAM segments each region on the native RGB image. Keeps corresponding source points after alignment and spatial filters, before voxel reduction and upsampling. |
| Voxel reduction | Keeps an actual measured representative per spatial cell; the raw source is untouched. |
| Surface upsampling | Interpolates supported native surface cells, with spacing, maximum edge, depth-jump, planarity, angle, and generated-point budget controls. |

Calibration and pre-selection overlap diagnostics remain attached to results. An
overlap warning does not prevent saving the raw archive or exploring filters.
Filtering and interpolation do not correct camera alignment. Grid refinement can
address small translational and rotational differences. Use the layout check/recalibration
workflow after camera movement or when a single translation does not fit.

## Estimate surfaces from the captured burst

Open a raw capture in **Processing** and enable **Temporal fusion**. Disabled
restores the original reference-frame XYZ. Existing recipes keep it disabled.
Choose **Median** as a robust baseline, or **Outlier-rejected mean** to average
consistent observations. Both keep the saved camera calibration and native
reference pixel footprint. This is temporal estimation, without spatial smoothing,
voxel reduction, surface upsampling, or filling missing reference pixels.

The estimator rejects invalid native measurements, finds a median-centered
cluster, and applies a rejection threshold based on MAD with a nonzero noise
floor. The default floor is **5 mm at 1 m**, increasing with squared distance;
this prevents a zero MAD at quantized pixels from rejecting all neighboring
valid depth levels. Default controls require **90%** support and at least **3**
observations, with accepted-sample standard deviation at most **3 mm**.
The median averages the native XYZ observations at the middle one or two accepted
depths; the mean averages all accepted native XYZ observations at that pixel.

**Reject separated foreground/background depths** protects against two surfaces
being averaged together. Defaults reject gaps above **15 mm** when both sides
have at least two observations and at least **15%** of valid readings. The RGB
mapping guard defaults to **1.5 native color pixels** of motion relative to the
reference mapping. Uncertain color becomes gray; **Color-boundary protection →
Keep only points with reliable color** also removes those points. Reference RGB
is preserved, with per-frame mappings checked rather than copied to invented
pixel coordinates. Burst stability, depth, edge, and registration filters remain
independently active; their combined result can retain fewer points than the
fusion report’s supported-pixel count.

Use the display selector to inspect **Temporal support**, **Temporal spread**,
or **Single-frame / temporal / interpolated colors**. Support is the number of
observations in the accepted cluster, even when the median estimator uses only
its middle samples. Spread is sample standard deviation before averaging, not
a calibrated confidence probability or the uncertainty of the resulting mean.
Click a point to see its support count and spread. Preview status reports when
changes finish; toggling, presets, saving, and loading work as with other steps.

Every saved estimate records its native pixel, contributing burst frames,
calibration snapshot, and exact contributor selection. Derived per-view source
files live inside that processed revision; original captures stay untouched.
Source reconstruction is checked during object selection and robot export,
including when grid refinement is also enabled. Interpolated points retain their
source-row parents, whose temporal estimates in turn retain native contributors.
NPZ exports distinguish `is_temporal` from `is_generated`; standalone viewers
identify temporal estimates in their labels.

For stationary scenes, try **30 frame pairs** in the capture dialog, then compare
against 12 using repeated independent captures. Keep grid refinement, voxel
reduction, and upsampling off while comparing. Check coverage as well as noise:
stricter filtering can produce a misleading improvement by discarding difficult
pixels. Compare the same native pixels and visible regions, and report any moving
people or objects during capture. Camera and scene motion invalidates this
same-pixel stationary-scene model. The application warns when most pixels fail
the spread limit. Temporal fusion reduces random variation; it cannot establish
absolute accuracy or remove stable calibration/depth bias.

For a reproducible grid/tennis-ball comparison, capture at least three stationary
30-pair raw scenes with the same calibrations. Supply a JSON mapping of camera ID
to the ball’s native RGB rectangle `[left, top, right, bottom]`. From
`modular_code/`, run (replace the IDs and paths):

```bash
python tools/benchmark_temporal.py --scenes RAW_ID_A RAW_ID_B RAW_ID_C \
  --sphere-rois data/ball_rois.json --output data/temporal_metrics.json
```

The tool detects the nine-square sheet and green ball inside each supplied box.
It compares single-frame, median, and mean estimates on the exact same native
pixel intersection across methods and captures, and reports coverage separately.
The 12-frame comparison uses the central 12 observations of each 30-frame burst;
it is not a separate set of 12-frame captures. Free plane/sphere fits quantify
shape residuals without imposing grid spacing or a sphere radius. The report also
includes sphere-center disagreement between cameras. None of these shape fits
changes point coordinates or certifies physical accuracy.

## Align views using three or more balls

1. Keep the cameras and scene stationary between captures. Use at least three
   equal-size balls, separated across a broad triangle. Visible flat support helps
   the original depth fit, but is not required for the connected-depth or SAM
   fallbacks. Mark the visible reference balls in each camera view. Counts may differ; more
   balls are supported.
2. Open the raw scene in **Processing**. Enable **Temporal fusion** if you want
   alignment and cloud geometry to use the burst estimates, as in the saved study.
3. Expand **Multi-ball alignment · rotation + translation**. Choose the fixed
   reference camera and enter the circumference shared by all balls, in millimeters
   (default **210 mm**, giving a **33.42 mm** radius).
4. Choose **DINO Tiny/Large** for suggestions; ball masks use **SAM ViT-B**. Then
   choose **Suggest / edit ball boxes…**. Empty scenes request DINO box suggestions
   automatically. Check every camera. **Suggest / replace boxes** reruns detection
   using cached image results when available. You can also drag a rectangle around the
   **whole visible ball**, just outside its outer edge. A small margin and background
   at the corners are expected. Do not draw inside the silhouette or include another
   object. Choose each camera in turn. Drawing order does not matter.
5. Use **Delete ball N**, **Undo last box**, or **Clear this view** to correct
   selections. Keep at least three valid balls in the reference view. Other views may have different counts; each is refined only with three valid reference matches.
6. Choose **Apply multi-ball alignment**. Surface extraction, fixed-radius sphere
   fitting, ball matching and rigid alignment run automatically. Progress appears
   above the cloud; the preview reports when settings have applied.
7. Inspect other scene objects, toggle the alignment to compare, then **Save
   processed result**. The report shows rotation, shift at the balls, and ball-center
   RMS before and after alignment. This is fit agreement, not independent accuracy.

The RGB rectangles locate search regions. Each ball first uses the original native
depth and local-support fit. If that fails, a connected native-depth front cap is
tried without requiring one surrounding support plane. Only boxes that fail both
depth methods are passed to SAM ViT-B; its mask selects measured depth pixels.
Successful earlier fits are retained. Balls that fail all three methods are skipped in
that camera only. Each camera uses its own valid reference correspondences; it
keeps its original pose if fewer than three constrain a rigid fit. All three methods
keep sphere residual and stability checks, and each ball records its method and
any failure reasons.
DINO locates tennis balls without loading or running SAM for box suggestions.
A coarse native-depth correspondence check
keeps candidates shared across views when at least three agree. Suggestions remain
editable; they do not bypass sphere-fit or alignment checks. SAM masks select
native measurements; they do not synthesize depth. If all fits fail, the message
identifies the camera and ball and includes all three failure reasons. Correct that box,
check depth visibility, or remove that physical
ball's box from every view while keeping at least three well-spread balls.
Matching uses the saved camera poses as a rough prior and rejects ambiguous or
inconsistent selections. The reference camera stays fixed; the other views receive
rotation and translation with no scale change. Permanent calibration and raw bursts
stay unchanged. Boxes are saved with scene drafts and processed revisions, and are
excluded from presets. Presets retain the circumference but require new scene boxes.

The previous single-ball and grid alignment implementations remain available in
Python for older saved sessions. Their controls are hidden, and opening an old
editor recipe disables those hidden corrections before generating a new preview.

## Set up DINO and the local SAM models

The browser server and geometry processing stay in **pointcloudgen**. Model
inference runs in the existing **pytorch** Conda environment, with one persistent
worker shared by ball suggestions and object filtering. Do not install another
PyTorch/CUDA stack into pointcloudgen.

From the repository root, cache DINO once (internet needed only for this step):

```bash
conda run -n pytorch python modular_code/tools/setup_segmentation.py --dino all
conda activate pointcloudgen
python modular_code/run_web.py
```

The setup script caches both detector options:

- **Tiny:** `IDEA-Research/grounding-dino-tiny` in `models/grounding-dino-tiny/`.
- **Large:** `openmmlab-community/mm_grounding_dino_large_all` in
  `models/grounding-dino-large/`.

Use `--dino tiny` or `--dino large` to fetch just one. It reuses your original
`models/sam_vit_b_01ec64.pth` and `models/sam_vit_h_4b8939.pth` checkpoints.
It installs no Python packages. The existing pytorch environment must provide
PyTorch, Transformers (4.57–5.x), NumPy and Pillow. Model weights are ignored by Git.
SAM checkpoints are loaded strictly through Transformers. **Tiny + ViT-B** remains
the default. Both the ball-suggestion card and object filter offer model selectors;
choices are saved in recipes and presets. Larger models need more memory and time
and can produce different masks; inspect their results.

A sibling Conda environment named `pytorch` is found automatically on Linux and
Windows. For a different installation, set `KINECT_MODEL_PYTHON` to its Python:

```bash
export KINECT_MODEL_PYTHON=/path/to/envs/pytorch/bin/python
```

In Windows PowerShell, use
`$env:KINECT_MODEL_PYTHON = 'C:\Miniconda3\envs\pytorch\python.exe'`.
Optional path overrides are `KINECT_DINO_MODEL` (Tiny), `KINECT_DINO_LARGE_MODEL`,
`KINECT_SAM_CHECKPOINT` (B), and `KINECT_SAM_H_CHECKPOINT`.
`KINECT_MODEL_DEVICE` accepts `auto`, `cpu` or `cuda`.
Automatic mode evaluates available GPU memory for each stage, offloads the other
model when necessary, and retries an exhausted CUDA stage on CPU. The selected
model is preserved. DINO and SAM can use different devices. Progress reports the
device and any fallback. Explicit `cuda` mode reports memory errors directly.

First use loads the models; later image requests reuse them. Progress identifies
loading, detection, segmentation and completion. Inference uses local files only.
RGB content, prompt, selected models, reviewed boxes and model/source fingerprints
key a persistent mask cache in
`data/lab/model_cache/`; changing geometry settings does not rerun the models.
SAM also retains image features for up to four images in the worker, making box
edits much faster than encoding the image again. Switching SAM releases features
from the previous model. Missing weights/environment produce an actionable message; manual boxes and other
processing steps remain usable. Worker diagnostics are in `model_cache/worker.log`.

## Keep an object by its description

1. Apply multi-ball alignment and any desired geometric cleaning first.
2. Expand **Object by description · DINO + SAM**, choose DINO Tiny/Large and SAM
   ViT-B/ViT-H, and enter a description such as `a spray bottle` or `a Rubik cube`.
   Typing stages the description without starting inference. Choose **Apply now**
   to filter directly, or open the box editor below to review detections first.
3. Choose **Detect / edit object boxes…**. Initial detection supplies numbered
   boxes in each camera; green shows the SAM masks. Inspect every view.
4. Use **Delete box N** to remove a false detection. Surviving IDs remain stable.
   Drag a box around the complete object to add a manual region; SAM segments it
   directly. Changes rebuild that camera's masks automatically with progress.
5. **Clear this view** intentionally selects no points from that view. Deleted
   boxes stay deleted. **Replace this view’s boxes · DINO** explicitly detects a
   fresh set using the selected detector, replacing that view's edits.
6. Choose **Apply object filter**, inspect the cloud, then save a processed result.
   You can disable the step to restore points.

IDs are local to each camera, not cross-camera instance IDs. Multiple kept boxes
are combined within each view. A manual box may contain background at its corners;
SAM estimates the object silhouette inside the search region. Check masks on
cluttered or touching objects and refine the description or boxes as needed.

Model selectors also appear inside the editor. Changing SAM rebuilds masks for
the current boxes; changing DINO chooses the detector used by **Replace**. Existing
reviewed boxes override text detection until explicitly replaced. Editing the
description clears the previous object's boxes; apply the completed description
to detect its new targets. USB status polling preserves the active processing
form, viewer and preview. Repeating Apply with identical settings reuses the
current preview instead of cancelling its model inference. Missing detector
weights do not prevent SAM-only manual boxes when that SAM checkpoint is available.

The filter uses saved RGB-to-depth mappings for each camera, a one-pixel mask inset,
and reliable source color correspondence. It runs after alignment and geometric
filters, before voxel reduction and interpolation. Interpolation uses only retained
parent measurements. Boxes, IDs, origins, model choices and masks belong to the raw
scene and survive draft/result reloads. Applying boxes from another scene is rejected.
Presets retain the prompt and model choices but omit scene-specific boxes. Saved
processed revisions include exact mask arrays, hashes, detections and model identities.

Model API references: [Grounding DINO](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
[MM Grounding DINO Large](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all),
and [Meta SAM](https://github.com/facebookresearch/segment-anything).

### Open the saved qualitative scenes

The four captured experimental scenes can be registered without connected cameras:

```bash
conda activate pointcloudgen
python modular_code/tools/import_study_scenes.py \
  modular_code/data/lab/validation/qualitative_scenes_20261031_092827
python modular_code/run_web.py
```

Select **Saved ball-alignment scenes**, open **Point-cloud processing**, and choose
**Random Scene 01–04**. The import keeps the full original RGB/depth bursts, snapshots
of the one-sheet upfront calibration, and editable copies of the previously marked
ball boxes. Temporal fusion and multi-ball alignment are enabled in those imported
drafts, with no voxel reduction. The original study files and other workspaces are
preserved. Repeating the import reuses the workspace and keeps edited drafts.
Keep the study folder inside the application data root; archive paths refer to the
original native bundles, so retain that folder when backing up this workspace.

## Draw a polygon

1. Expand **Polygon crop**, choose its footprint plane, and select **Draw / edit**.
   The viewer faces the selected plane.
2. Click at least three cloud points around the desired footprint. Gold markers,
   a shaded footprint, and volume edges show the selection.
3. Set the height minimum/maximum along the remaining axis. For XY, these are Z
   limits. The crop includes its boundary.
4. Choose **Close & apply**. Points inside the volume remain.
5. Use **Draw / edit** again to drag gold vertices. Coordinates can also be edited
   numerically; undo, remove, or clear vertices as needed. Crossing edges are
   rejected with an explanation. Disabling the card restores excluded points.

The crop lives in the capture's saved shared camera frame. A later robot-origin
translation does not move it. A preset containing geometry from another shared
frame is rejected; clear the frame-specific selections and redraw them.

## Add density

Enable **Surface upsampling** after selecting and cleaning the desired region.
Usually disable voxel reduction first, so complete native surface cells remain
available. Set a target spacing and a point budget appropriate for the output.

The algorithm subdivides supported native triangles within retained four-pixel
cells. It rejects missing neighbors, excessive depth jumps/edge lengths, and poor
local planarity or normal agreement. It adds barycentric surface samples and keeps
all retained measurements at their source positions, followed by any explicitly
enabled grid correction. Polygon, XYZ, color, and
plane selections also constrain generated points. Subdivision is capped at eight
per triangle, with a notification when the requested spacing or point budget limits
coverage. Unobserved holes and occluded surfaces are not reconstructed.

Upsampling increases point count; it adds no sensor resolution or physical accuracy.
Choose **Measured only**, **Interpolated only**, or **Measured / interpolated
colors** to inspect point origins. NPZ exports preserve generated-point flags,
supporting raw-point indices, and interpolation weights. Smoothing that moves
existing points is not part of this upsampling step.

## Presets and saved results

- **Save as preset** creates a named reusable recipe.
- Select a saved preset and use **Edit / overwrite** to update its name/settings.
  Unsaved changes are identified beside the selector.
- **Delete** removes the selected custom preset after confirmation.
- Presets are available across local workspaces. By default, spatial selections
  are omitted. Check **Include geometry** to preserve the XYZ crop, polygon, and
  picked-plane definition with their shared-frame identity. Automatic plane
  filtering remains part of a general preset.
- Give the output a name and choose **Save processed result** once the latest
  preview is applied. This writes a new full-resolution scene revision, its exact
  recipe, diagnostics, PLY, NPZ, and standalone HTML viewer.

Saved revisions keep their settings when a preset is overwritten or deleted.
Load a prior raw capture or saved processing revision to continue editing it.
Draft recipes survive browser refreshes and application restarts; previews are
recomputed from the preserved source. Processing old raw captures does not require
connected cameras or confirmation of today's camera mountings.

Saved processed scenes are also available in History, object extraction, and robot
exports. Object selection preserves exact rows of the selected processed scene,
including parent provenance for interpolated samples. Pixel lookup returns retained
measured source pixels, not fabricated pixel measurements for interpolated points.
Robot export applies the saved ten-point robot-frame mapping, including scale,
rotation, and translation, to a separate copy in the matching calibration context.

## Storage and development

Keep the whole `data/lab/` tree together. Raw scenes live under
`workspaces/<id>/raw_scenes/`; source bundles remain under `captures/`. Processed
revisions live under `processed_scenes/`. Do not delete source bursts or calibration
snapshots if you want reprocessing and source verification. Source hashes are
checked on load/save. Back up while the server is stopped and restore at the same
absolute path because manifests currently contain absolute source paths.

`raw_scene.py` defines source archive version 1; `processing.py` defines recipe and
engine version 1. Steps have stable identifiers and a documented order. Adding a
filter does not require changing capture: add its validated settings, numerical
operation, editor controls, and regression checks. Keep new steps disabled in old
recipes and bump the processing version when changing numerical semantics. Never
silently reinterpret a saved recipe. Operations that create or move geometry must
provide explicit point-origin/support metadata.

Run checks from `modular_code/`, with `pointcloudgen` active:

```bash
python -m unittest discover -s tests -v
python tests/check_processing_browser.py --browser /snap/bin/chromium
# Focused multi-ball checks:
python -m unittest discover -s tests -p test_multi_ball_alignment.py -v
python -m unittest discover -s tests -p test_prompted_processing.py -v
# Optional archived-scene browser check (use IDs printed by the importer):
python tests/check_multi_ball_browser.py --data-root data/lab \
  --workspace WORKSPACE_ID --scene RAW_SCENE_ID --output data/browser-check
# Focused temporal fusion checks:
python -m unittest discover -s tests -p test_temporal_fusion.py -v
python tests/check_temporal_browser.py --browser /snap/bin/chromium
```

The browser check requires `requirements-dev.txt` and Chromium; omit `--browser`
when using Playwright's installed Chromium. It checks live filtering, 3D color
picking, polygon selection/dragging, upsampling, preset CRUD, saved result reload,
and the desktop layout at high DPI. Hardware streaming and physical calibration
accuracy are separate checks.
