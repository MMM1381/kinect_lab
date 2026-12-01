# Browser workspace

Activate `pointcloudgen` and run `python modular_code/run_web.py` from the repository
root. Keep this terminal running. A normal browser tab opens at
`http://127.0.0.1:8765`; `--no-open` prints the URL without opening a tab, and
`--port 8766` selects another local port. The app binds only to this computer.
Flask handles requests and Waitress serves the page on Linux and Windows.

## 1. Create the camera workspace

Choose **New workspace**, enter a descriptive bench name, and select one to four
camera slots. Use **One grid · 9 centers** unless the setup specifically needs
two parallel sheets. Enter measured center-to-center X/Y spacing, in millimeters;
the default is 57 mm. Two-sheet mode also needs the measured second-grid origin
minus first-grid origin in shared XYZ. These dimensions belong to the workspace;
create another workspace if the physical target changes.

Label the physical Kinect units and their mountings consistently with the camera
slots. The first successful capture binds each slot to its sensor serial number.
Subsequent captures reject a different Kinect. USB disconnection does not mean
the mounting moved and does not invalidate calibration.


## Connected sensor assignment

Multiple Kinects can remain attached by USB. The application opens and streams
only the selected camera during each capture or monitor; jobs remain sequential.

- On an unassigned camera card or calibration page, choose **Connected sensor** by
  serial number. Use **Preview** to confirm its physical view. Already assigned
  sensors are excluded from other slots' choices.
- With only one matching unused sensor, capture can assign it automatically.
  With several candidates, selection is required; the application never guesses.
- A bound slot uses its saved serial even when USB indices change. If that sensor
  is unplugged, reconnect it; capture does not substitute another attached sensor.
- To replace a sensor or correct a slot assignment, open **··· → Assigned sensor**.
  Choose another connected sensor or **Unassigned**, then **Save camera**. Replacing
  or clearing an assignment retires that slot's mounting and calibration, preserving
  history and other camera profiles. Replacing the last calibrated view starts a
  new shared frame. Selecting the same serial leaves calibration unchanged.
- Use the USB refresh icon after changing connections. The header reports how many
  sensors are attached, and each card shows whether its assigned sensor is present.

**Start a new shared frame** clears every slot’s sensor assignment, current
calibration, mounting confirmation, and last-capture selection. It closes old grid
rounds and resets robot registration. Camera names, sensor types, target geometry,
and all saved captures/calibration history remain available. Assign the connected
sensors again for the new layout; choosing the same workspace on another day does
not reset its assignments.

If capture is disabled, the camera panel explains whether the assigned sensor is
missing, its type does not match, or matching sensors are reserved by other slots.
Use **Rescan USB** after checking USB/power, or **Camera settings** to correct an
assignment. A green motor/adapter alone does not establish camera detection; the
camera must appear in the application’s detected sensor list.

The original single-cable workflow still works. In demo mode, choose **All four
connected** in the yellow USB selector to practice assignment without hardware.

## 2. Calibrate cameras without the robot

1. Place the paper grid where the selected cameras can see it. Keep it stationary
   throughout this initial round. The robot can stay off.
2. Identify the grid axes in the lab. Columns follow the robot's fixed physical
   **+X** and rows follow **+Y**. The **Left-handed shared frame** switch selects
   the shared Z direction; the robot mapping remains a separate calibration.
3. Open **Camera setup → Start camera setup** and confirm the physical axes.
4. Connect the sensors and select Camera 1's step. Assign its **Connected sensor**
   by serial number if needed, then choose **Capture grid**.
   Leave power connected to the other Kinects. Wait until capture finishes before
   switching USB; the native backend performs stream warm-up on each capture.
5. Click corner square 0, then adjacent middle square 1 along +X. The remaining
   seven centers are suggested automatically. Review this physical order,
   regardless of image rotation:

   ```text
   min Y:  0  1  2     columns advance along +X
           3  4  5
   max Y:  6  7  8     rows advance along +Y
   ```

   Square 0 is the shared origin. Select that same physical square first in every
   view. Clicking refines the square center; it does not use arbitrary corners.
   Click a numbered dot, then its correct black square to fix a suggestion.
   Disable automatic suggestions to select every center manually.
   Zoom with the wheel or +/−, pan with right-drag or Shift-drag, and choose **Fit**
   to reset. Selections always use the original 640×480 RGB coordinates.
6. Use **Undo** (`U`) to correct a label. **Skip square** (`S`) permits one missing
   center per grid; at least eight reliable centers are required. For 18 centers,
   label the first/lower sheet, then the second/elevated sheet, in the same order.
7. Choose **Validate calibration**, inspect errors and geometry warnings, and
   **Save camera calibration**. A low fit error alone does not prove physical
   accuracy away from the plane.
8. Choose **Next camera** and repeat; multiple sensors can remain connected.
   If using a single USB cable, switch it now. Do not move the grid or camera
   mountings. Finish the round after saving the selected profiles.

The same tab then offers optional **Refine camera calibration with tennis balls**.
Choose a fixed reference and the shared ball circumference, capture every camera,
and review the automatic DINO/SAM boxes. Delete false detections or draw missing
boxes. Accept each measured round, rearrange the balls for another round, and
save when satisfied. All accepted centers determine the final rigid fit; grid
centers only initialize the frame. The reference profile stays fixed. RMS/max and
held-out-ball/round diagnostics appear after fitting. Details and restart/recovery
steps are in the [shared-frame guide](shared-frame.md#optional-ball-calibration-rounds).

The overview shows four camera cards, last captures, fit errors, calibration
status, and the currently connected serial. A powered but USB-disconnected camera
can still have a valid saved calibration.

## 3. Return on another day

Select the existing workspace and **Confirm unchanged cameras** after checking
their mountings. Profiles and calibration revisions are saved automatically.
After a robot restart or re-homing, repeat the ten-point **Robot frame** calibration.
An unfinished ten-point session can be resumed only if the robot has not reset and
the camera mounting is unchanged. Saved fits remain available for offline inspection.

For an optional relative camera test, place a grid in any convenient new location
and open **Check layout**. Capture and label it from the selected cameras one at
a time, without moving the paper. **Compare camera layout** reports differences
for corresponding centers and grid orientation. Defaults are 5 mm maximum point
disagreement and 2° angular disagreement; these are diagnostic thresholds, not
a guarantee of manipulation accuracy.

A unique agreeing majority can suggest an outlier. A split comparison cannot
identify a reliable reference automatically. Wrong numbering, paper movement,
and poor depth also cause disagreement. Movement of every camera together cannot
be detected from relative agreement. A check never changes calibration profiles;
reports become historical when the relevant profiles change.

## 4. Recalibrate one moved camera

Mark its mounting as moved through the camera card's **···** menu, or choose
**Recalibrate**. Select a different, unchanged calibrated camera as the reference.
Place the grid where those two cameras can see it; its old position is unnecessary.

Capture and label the **stationary reference first**, then select and capture
the moved camera while keeping the new grid fixed. Validate and save the target
calibration. Only that camera's mounting profile changes. Other camera profiles,
the shared frame, and its robot offset stay valid. If no unchanged reliable
reference remains, use **Start a new shared frame** and recalibrate all cameras;
this also requires a new robot registration.

## 5. Calibrate the robot frame

Open **Robot frame** and follow the [ten-position target workflow](robot-frame.md):

1. Select one unchanged calibrated camera as the fixed robot/merge reference.
2. Enter the target's circle-center distance in centimeters and start calibration.
3. At each of ten stationary poses, enter the small-circle/tool XYZ readback in
   centimeters and capture the board. Mark the large disk in the first image;
   subsequent views detect it automatically. Review and accept each point.
4. Fit the transform: the median scale from all valid six-point subsets is fixed,
   then rotation and translation are fitted on all ten points. Review the error
   report and save the robot frame. Additional validation points stay separate.
5. Remove the gripper board, capture the scene, apply ball alignment and object
   selection, then select the saved result in **Robot frame** for point picking
   or robot-coordinate export.

Repeat this ten-point calibration after a robot restart or re-homing. Camera
profiles remain saved. An existing shared cloud can be inspected offline using
its matching saved robot fit without confirming a current physical robot frame.

## 6. Capture and export a scene

In **Capture & merge**, choose **New scene** and select the cameras. New scenes
preserve raw measurements and full bursts. Capture each selected sensor in turn
and advancing its step. Keep objects and mountings stationary. Choose **Save raw
scene** after every selected view is saved. No voxel reduction or optional quality
filtering is applied to this archive.

Open **Process point cloud** or **Processing** to choose the filtering/sampling
recipe with a live preview. Each step can be enabled independently, including the
existing quality policy, color ranges, XYZ/polygon crops, outliers, plane removal,
voxel reduction, and supported-surface upsampling. Save/edit/delete named presets,
or save a full-resolution processed scene revision. See the complete
[point-cloud processing guide](point-cloud-processing.md).

Download **PLY**, **NPZ**, or standalone **HTML** for raw or processed scenes.
**Export robot coordinates** creates a separate translated result for the current
matching robot registration. Shared originals and raw measurements remain available.
**History** opens saved scenes and calibration revisions. Earlier legacy sessions
retain their existing viewer/reprocessing workflow and are not imported into the
new raw editor.

## Optional tools

- **Image overlays:** choose a saved scene and camera view to place object IDs on
  its original RGB image. Add missing IDs with **ID count** or insert one ID,
  then drag the markers into place. Reuse each object's ID across camera views.
  The direction chevrons can be moved or toggled. Drag the yellow circle to aim
  them. The circle starts at the center and is visible only in the editor. The
  editor autosaves marker and target positions to `.overlay_state.json` in the
  source image folder. **Save Render**
  writes the current camera's PNG into the sibling folder
  (for example, `pair_6_overlaid/rgb.png` beside `pair_6/rgb.png`).
  Use **Download PNG** to retrieve the saved render. Older scenes saved in the
  workspace also work when their original RGB images are present.
  To annotate objects, choose **Draw boxes** and drag around each visible object
  in the current view. Choose **Generate SAM masks**, then place one ID marker's
  center inside each colored mask. Overlapping masks are accepted when the
  markers can be assigned one per mask. The assignment favors markers near
  the centers of their prompt boxes. **Save ID masks** publishes one
  native-resolution binary PNG per object ID and camera. Repeat for the other
  views using the same IDs for the same objects. **Save Render** writes a
  separate image with the overlay markers, independent of the mask preview.
  Toggle off the direction chevrons for an IDs-only image.
  For a closer VLM image, choose **Draw export crop** and drag a rectangle on the
  native image. Pick a **PNG export scale** from 1× to 4×. **Save Render** crops
  the RGB image, enlarges it with Lanczos interpolation, then adds crisp markers.
  IDs outside the crop are omitted and enabled chevrons outside it move just
  inside the export edges. The original images and SAM masks stay on the native
  grid. The last exported crop is suggested for other captures from the same
  camera mounting, shared frame, and RGB dimensions. Clear or redraw the crop
  for an individual view.
- **Object by ID in Processing:** enable the last filter and choose a saved ID
  from the selected raw capture. The filter maps each native RGB mask through
  that camera's recorded depth-to-RGB correspondence. Views without a mask for
  the ID contribute no points. Cloud filters, including outlier removal, run on
  the selected points after ID extraction. If the capture has no saved ID
  masks, this filter leaves the cloud alone. Use **Save processed result** to
  export the full filtered cloud. API callers can use the existing Processing
  preview and save endpoints with `steps.object_id = {"enabled": true, "object_id": 1}`
  in the recipe.
- **Retrieval episodes:** create an episode from the initial saved raw capture.
  In **Image overlays**, draw the first set of boxes, assign IDs, and save the
  masks. Use **Open object cloud in Processing** for the first object. After
  removing it, save a fresh raw capture, then use **Add post-removal capture**
  to attach it and record the removed ID. Choose the next remaining ID and
  select **Update masks**. Keep the remaining objects and camera mountings
  stationary between captures.
  For each camera, SAM uses an expanded box around the most recent earlier
  mask for that ID on the same mounting and RGB grid. The default margin is
  30% per side, with a minimum of 12 native pixels. A result must cover at
  least half of the prior visible region. The episode lists any skipped
  cameras. Use **Image overlays** to annotate a newly visible object in a view
  that has no prior mask or to correct a rejected mask.
  **Open object cloud in Processing** selects the ID in the new capture so the
  cloud comes from the latest measurements. Use **Save processed result** to
  export it. The episode remains saved when you leave the workspace.

- **Object extraction:** install the optional dependencies in
  [OBJECT_EXTRACTION.md](../modular_code/OBJECT_EXTRACTION.md). Select a saved scene
  and catalog object, choose CPU/automatic/CUDA, and explicitly allow a model
  download if needed. Generate masks, review each overlay, accept or skip every
  view, and optionally draw a corrected box. Exported object points remain an
  exact subset of the measured source cloud, including robot-frame exports.
- **Diagnostics:** a continuous stability monitor uses one stationary connected
  real Kinect and a native-depth ROI. Leave it connected for the whole operation.
  It measures drift rather than absolute accuracy. Other powered units should
  not interfere with its infrared view. Monitoring is disabled in demo mode.

## Saved work and recovery

The default data root is `modular_code/data/lab/`; `--data-root /path/to/lab` selects
another location. Stop the app before backing up the entire directory. Restore
at the same absolute path; processing manifests contain absolute source paths.
Keep `lab.sqlite3` together with its `workspaces/` artifacts.

Browser refreshes preserve selection drafts and reconnect to active background
jobs. Closing a tab does not stop the server. **Cancel operation** requests
cooperative cancellation; a numerical step may finish first. Completed artifacts
are preserved. A server restart marks unfinished jobs interrupted; start a new
capture for an incomplete burst. Continuing an earlier grid round or partial
scene requires an explicit confirmation that its physical contents stayed fixed.
If they changed, leave the round or create a new scene.

## Practice without hardware

Run `python modular_code/run_web.py --demo`. Use the yellow **USB connected**
selector to simulate plugging one camera at a time. **Fill demo labels** supplies
known synthetic points; real capture always requires operator labeling. The demo
supports the default nine-point target, reference-camera movement, robot offset,
and scene fusion. It uses separate data under `data/lab-demo/` and never certifies
real depth accuracy, driver behavior, or robot safety.

## Software checks

With `pointcloudgen` active, run from `modular_code/`:

```bash
python -m unittest discover -s tests -v
ctest --test-dir build --output-on-failure
```

The optional full browser regression needs Playwright and Chromium:

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python tests/check_lab_browser.py
python tests/check_processing_browser.py
```

An existing Chromium can be used with `--browser /snap/bin/chromium`. Screenshots
are written to the printed/default temporary output directory. The test exercises
four-camera USB switching, high-DPI grid selection with zoom/pan/resize, refresh
recovery, layout checking, one-camera recalibration, robot registration, fusion,
and export. Real Kinect streaming, Windows compilation, and physical robot
accuracy must be tested on the corresponding hardware.

## Mixed Kinect generations

Each camera card’s **··· → Sensor type** menu selects Kinect v1 (Xbox 360) or
Kinect v2 (Xbox One). Existing profiles default to v1. Changing type replaces that
slot’s mounting and requires calibration; saved captures remain available. Robot
registration prefers a confirmed, numerically validated v2 profile, with manual
selection and v1 fallback. See [Kinect v2 setup and data format](kinect-v2.md).
