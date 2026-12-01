# Guided robot-frame calibration

Use **Robot frame** in the browser sidebar to register one calibrated, stationary
camera to the robot's current coordinate system. The camera becomes the fixed
reference for subsequent point-cloud alignment. Camera calibration remains a
separate operation; the target board is removed before object work.

## Print the target

Choose **Print target board (PDF)** in the new tab, or print
`modular_code/config/robot_target_95mm.pdf`. Use A4 **100% / Actual size**; disable
Fit/Shrink and borderless enlargement. Verify the 100 mm scale bar with a ruler.

The cut panel is **100 x 150 mm**. It has an **18 mm diameter** grip-location ring
and a **50 mm diameter** black disk, with aligned centers **95 mm apart**. The gap
between circle edges is 61 mm. Attach it flat to a rigid backing. The centerline,
down arrow and PLUMB mark help alignment: a weighted thread provides a vertical
reference; inspect side tilt too. Remove the thread before image capture.

For this print, enter **9.5 cm** as the center distance. The physical mounting must
put the disk center at `[0, 0, -0.095]` meters from the small-circle/tool point in
robot axes. The small-circle position must be the point reported by the robot;
account for any flange/tool/contact offset outside this workflow. The printed
marks alone do not verify that mechanical relationship.

The board can be regenerated, with ReportLab installed, using:

```bash
python modular_code/tools/make_robot_target.py
```

## Collect ten positions

1. Restore the workspace and confirm unchanged camera mountings. Open **Robot
   frame**, select a camera with a valid calibration, and enter the circle-center
   distance in **centimeters**. Choose **Start calibration**.
2. Move the robot to the prompted position, wait for the board to settle, and
   enter the small-circle/end-effector **X, Y and Z in centimeters**. Choose
   **Capture position**. The application captures only the selected reference
   camera; it never commands robot motion.
3. In the first image, drag a rough box around the **large disk**, with a small
   margin of plain board. It learns the black or colored target's appearance for
   this session. A new session can use a different color.
4. Review the marked center and depth diagnostics. Choose **Accept point & move
   next**, then move the robot to the next location. Later captures detect the
   target automatically. If detection fails or is ambiguous, draw a corrected
   box in the saved image, or discard and recapture it.
5. Spread the ten positions across the intended X/Y working area and several
   heights. Keep positions at least 1.5 cm apart. The positions need not be fixed
   predefined waypoints. Each must have a clear, stationary view of the board.
6. After accepting the final point, choose **Fit ten-position transform**.
   Inspect per-position errors, RMS, maximum error, and leave-one-out predictions.
   Use the table to retake a bad position, then fit again.
7. Choose **Use this robot frame** after numerical checks pass. Validate the
   result against independent physical points before relying on its accuracy.

The detector fits a flat board from stable native burst measurements, maps the
RGB disk contour onto that plane, and fits its physical circle center. It does
not assume that an image ellipse's center is the projected circle center.
Calibration estimates one uniform scale from all **210 six-point training / four-point
diagnostic splits**. Each scale is fitted using only its six training points.
The median of the valid scales is fixed, then rotation and translation are fitted
using all ten points. Only geometrically degenerate groups are skipped;
validation RMS never selects or weights the scales. A separate
orthogonal basis change handles opposite handedness between shared and robot
coordinates. This is inferred from the noncoplanar measured positions; entered
robot coordinates and camera pose rotations are preserved. The
entered robot target point is always the entered small-circle point plus
`[0, 0, -distance]`. Internal coordinates and saved clouds use meters.

The saved mapping is `robot_xyz = scale * rotation * basis_change * shared_xyz + translation`.
Camera calibration and shared raw clouds remain unchanged. Robot previews,
selected points, pixel mappings, and exports use the same saved scale.
The report shows the selected scale, its distribution across the groups, and
the final ten-point RMS. Leave-one-out diagnostics re-estimate scale from the
other nine points. The four-point resampling errors are diagnostics, not an
independent validation set: all ten points eventually contribute to fitting.
Five additional validation positions remain pending and must be evaluated
against the frozen fit without re-estimating scale, rotation, or translation.

Numerical activation limits are 8 mm RMS, 15 mm maximum error and 12 mm
leave-one-out RMS. Near-collinear or tightly clustered positions are rejected;
mostly planar samples cannot determine handedness and block activation. These checks do not certify the TCP
offset, robot kinematics, depth accuracy or grasp accuracy. No samples are silently
dropped to improve the fit.

## Inspect and export clouds

After activation, select any completed raw or processed cloud in the current
shared frame under **Cloud in robot coordinates**. Existing captures work without
recapture. Later captures in that shared frame use the same registration.

Saved robot frames can also be inspected and exported offline, with the cameras
and robot disconnected. The **Saved robot frame** badge means coordinates refer
to the recorded calibration origin; it does not confirm a live robot origin or
camera mounting. Live operations retain their separate confirmation checks.

Use **Saved calibration run** to switch between historical fits. The comparison
table shows each run's scale, RMS, and maximum error. Only clouds in the selected
fit's shared frame are listed. Selecting a historical fit changes inspection and
export only; it never activates that origin or changes the current camera reference.
**Download selected fit JSON** saves its transform and fitting diagnostics.

- Rotate/pan/zoom the cloud and click points. Selected rows show robot X/Y/Z in
  **centimeters**, with interpolated points identified separately.
- Several points can be selected; **Download selected points (CSV)** saves them
  with row indices, units and interpolation flags.
- **Export robot PLY / NPZ / HTML** saves a separate transformed revision and
  download links. Shared/raw originals remain available.
- Large cloud previews are sampled to 500,000 points. A clicked preview point
  addresses the exact original saved row; full-resolution exports are preserved.

The new reference camera is enforced for subsequent alignment previews. Older
processed clouds that aligned to a different camera are brought back to the
registered camera's anchor using their saved per-camera corrections before robot
mapping. Missing correction evidence is rejected rather than guessed. Scaled robot
exports preserve RGB/depth mappings, temporal contributors and interpolation
parents; masks and point provenance remain readable after export.

## Restarts and changed hardware

Choose **Robot restarted / origin changed** after a reset. The old registration
and incomplete target session cannot be reused for the new origin. Start a new
ten-position calibration; camera profiles and saved scenes remain available.

Drafts and captures survive application restarts. Resume only after confirming
that the robot has stayed on with the same origin and the reference camera has
not moved. Camera/shared-frame changes invalidate the corresponding registration.
Switching workspaces never shares target observations or robot transforms.

## Recover an existing ten-point dataset

With the web server stopped, saved captures can be refitted without hardware:

```bash
python modular_code/tools/recover_robot_frame.py --workspace WORKSPACE_ID --session SESSION_ID
```

This verifies the preserved burst hashes, saves a fit passing the same numerical
limits, and creates **Robot calibration inspection** from the final position's
single burst. It saves a separate robot-coordinate export and a database backup.
Use `--compare-session OTHER_SESSION_ID` to refit another dataset separately,
save both runs and their clouds for the selector, and report transfer errors.
Use `--capture CAPTURE_ID` to choose a different burst with
the same calibration snapshot. Moving robot poses are never concatenated.

Open **Robot frame** and choose the resulting cloud to inspect its saved robot
coordinates. No live origin or camera-mounting confirmation is set by recovery.

## Focused software checks

With `pointcloudgen` active, from `modular_code/`:

```bash
PYTHONPATH=.:tests python -m unittest -v test_robot_frame
PYTHONPATH=.:tests python tests/check_robot_frame_browser.py --output data/robot-browser-check
```

The browser check uses isolated synthetic captures, including first-box learning,
ten positions, fitting, activation, 3D picking, export and restart invalidation.
Real Kinect/robot validation requires the printed target and the lab hardware.
