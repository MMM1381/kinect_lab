# Shared camera coordinates and robot registration

The workspace workflow separates two calibrations. All transforms use meters.
The lab robot uses left-handed coordinates. Physical grid columns define shared
+X and rows define shared +Y. The ten-position robot registration estimates the
relative handedness and records an explicit basis conversion when needed; camera
pose rotations remain proper rigid transforms.

## Shared-frame handedness

Use **Left-handed shared frame** in camera setup, layout checks, saved scenes,
or Processing. Off selects right-handed coordinates; on selects left-handed
coordinates. The origin, X and Y stay fixed; only Z changes sign. The preference
is saved with the workspace and can be changed after capturing or calibrating.
Saved-scene views and PLY/NPZ/HTML downloads follow the switch. Native captures
and camera calibration snapshots remain unchanged; no recapture is required.

Processing previews use the selected coordinates. Existing XYZ bounds, polygons,
and picked planes are converted with the switch to retain their physical selection.
Save a processed revision to retain its handedness with its recipe and geometry.
Camera fitting and ball alignment use a fixed internal basis; the requested
handedness is applied explicitly at output. The ten-point robot mapping accounts
for that basis, so switching shared handedness does not move robot-coordinate
points or require fitting the robot again. Existing records without a handedness
field retain their original right-handed interpretation.

## Camera calibration

Create a workspace for one to four fixed camera mountings. A single 3×3 grid is
the default. Its square 0 center defines `(0,0,0)` and measured center spacing
defines `(column*dx, row*dy, 0)`. Initial setup requires the same grid to remain
stationary while each camera is connected by USB, captured, and labelled.
The robot need not be powered or moved. Each camera saves a rigid rotation and
translation into the workspace's persistent shared frame.

### Two-click grid selection

With **Suggest remaining squares** enabled, click square **0 at a corner**,
then its **adjacent middle square 1 along physical +X**. The app detects the
remaining seven centers, continuing that outer row as 0–1–2 and numbering the
two rows inward along +Y. Either grid orientation is supported; image left/right
does not define the axes. Review every numbered dot before validating. Click a
numbered dot, then its correct black square to move it; Escape cancels correction.
Use **Suggest remaining squares** to retry, or disable suggestions and mark
centers manually. Missing or ambiguous grids fall back to manual selection.

### Optional ball-calibration rounds

After saving grid initializations for at least two cameras, stay in
**Camera setup** and open **Refine camera calibration with tennis balls**.
Grid RMS, maximum, and held-out error targets are advisory: a valid proper grid
fit can be saved as a rough initialization even when those targets are exceeded.
The reported quality flags remain visible; ball-refinement checks still apply.
This step can be skipped. Select the participating cameras, one fixed reference,
and the measured circumference shared by all balls (210 mm by default).
An existing robot-reference camera must stay the reference.

1. Place at least three equal balls in a broad triangle. Different heights and
   positions help cover the useful volume. Nearby flat support is not required.
2. Capture each camera sequentially. Keep all targets stationary within the round;
   USB switching is supported. DINO Tiny suggests boxes using the existing
   model worker. Captures remain usable if inference fails.
3. Review every view. Delete incorrect boxes or draw replacements around each
   whole ball with a small margin. Counts may differ; drawing order can differ. Each camera needs three valid matches to the reference, or it keeps its starting pose.
   Each reviewed ball is fitted using the original native-depth method first.
   If that fails, a connected native-depth front cap is tried without requiring
   a surrounding support plane. Only boxes that fail both depth methods are
   passed to SAM ViT-B; suggestions do not run SAM. Successful earlier fits are
   retained. The SAM fallback uses measured depth inside the mask and excludes
   silhouette edges. All three methods keep the sphere residual and stability
   checks, and each ball records its method. A ball that fails all three is skipped only
   in that camera; other valid matches remain usable.
   The existing `pytorch` environment runs inference on GPU when memory permits,
   with CPU fallback.
4. Measure and review the round, then accept it. Add another round after moving
   the balls. Earlier accepted measurements are retained. The last accepted round
   can be reopened to correct its boxes without capturing again.
5. Save when satisfied. Every accepted ball center contributes to the final rigid
   fit; grid centers initialize correspondence and the reference frame only.
   The reference profile, shared origin, and output handedness stay unchanged.

Metrics include fitted RMS/max error, leave-one-ball-out checks when at least four
centers are available, and whole-round holdouts after two rounds. Later rounds also
show prediction errors using only earlier rounds. These diagnostics never select
or discard points from the final fit and do not certify physical accuracy.
Collect a separate arrangement afterward for an independent check.

Save limits are **20 mm RMS**, **40 mm maximum residual**, and **15° rotation**.
The preferred 8 mm RMS / 15 mm maximum targets and held-out errors remain visible
as warnings. Each camera uses all its accumulated valid correspondences. Saving
a partial refinement updates eligible cameras only; the reference and skipped
camera profiles are retained. Previously accepted, unsaved rounds are rechecked
against the current limits without activating them automatically.

Active camera profiles change only on **Save refined camera calibration**.
Discarding an unfinished refinement preserves them; **Restore starting camera
calibration** returns a saved refinement to its pre-session profiles. Raw captures,
grid seeds, and calibration revisions are retained. After a server restart, confirm
mountings and resume; if a partially captured arrangement moved, discard that
unfinished round and begin another while keeping accepted rounds.

Unplugging USB preserves calibration. Camera movement invalidates that camera's
mounting. Recalibrate it using a different, unchanged calibrated camera: place
the grid where both cameras can see it, capture the reference, select the moved camera without
moving the grid, and capture the moved camera. The reference locates the new
grid pose in shared coordinates; only the moved camera profile is replaced.

The optional eighteen-center target uses two parallel grids with an explicitly
measured displacement in shared XYZ. Default nine-point setup avoids requiring
both sheets to be visible from every camera.

## Robot registration

The **Robot frame** tab now supports a [ten-position target workflow](robot-frame.md)
that estimates median scale from all six-point subsets, then fits the remaining
shared-to-robot rotation and translation on all ten positions. It locks the selected
camera as the alignment reference and supports scaled exports and exact point picking.
Use the gripper board with its measured circle-center distance. Enter the
small-circle/tool XYZ readback in centimeters at each of ten stationary poses.
Review and save the fit, then remove the board before capturing objects.

```text
robot_xyz = scale * rotation * basis_change * shared_xyz + translation
```

A robot restart or re-homing requires a new ten-point robot calibration. Camera
profiles can be reused while their mountings stay fixed. Recalibrating the robot
reference camera also requires renewing its robot-frame mapping. Replacing the
shared frame starts a new calibration context; historical fits remain available
for explicit saved-coordinate inspection with their matching clouds.

## Persistence and verification

Workspace metadata and immutable calibration revisions are stored in
`modular_code/data/lab/lab.sqlite3`. Captures, calibration JSON, scenes, and exports
are ordinary files under `data/lab/workspaces/<id>/`. These local files are ignored
by Git. Back up the whole data root while the app is stopped and restore at the
same absolute path. Database artifact paths are relative, but processing manifests
also contain absolute source paths.

On a new application run, explicitly confirm unchanged camera mountings. Resuming
a partial grid round or scene also requires confirming that its physical contents
have stayed stationary since the earlier captures. Robot
registration uses the ten-point workflow after a robot reset. Resume an unfinished
ten-point session only while the robot frame and reference camera remain unchanged.
A layout check uses all corresponding grid centers, reports
point differences and angular disagreement, and never silently replaces profiles.
It detects relative disagreement; common movement of all cameras is unobservable.
Wrong numbering, moved paper, and unreliable depth can also cause disagreement.

Scenes snapshot their camera calibration revisions and merge in shared coordinates.
Robot export produces separate transformed view/merged clouds and pixel maps,
preserving source-row provenance for object extraction. Shared originals stay intact.
Different shared-frame identities and real/synthetic mixtures cannot be merged.

## Command-line access

From the repository root, with `pointcloudgen` active:

```bash
python modular_code/run_lab.py --help
python modular_code/run_lab.py new "Delta bench" --cameras 4
python modular_code/run_lab.py list
```

Commands print JSON identifiers used by subsequent commands. Use `round`,
`capture`, `select-grid`, `fit`, and `activate` for camera setup; `scene`,
`capture --purpose scene`, `merge`, and `export-robot` for scene processing. Use
the browser **Robot frame** tab for ten-point robot calibration.
`confirm-mounts`, `mark-moved`, and `robot-restarted` track physical changes.
For sequential CLI invocations the confirmation token lasts until an explicit
change is reported; run `robot-restarted` after each robot restart.

The older `run_workflow.py` direct-to-robot workflow remains available for existing
setups. Its profile files are not reinterpreted as new shared-frame calibrations.
