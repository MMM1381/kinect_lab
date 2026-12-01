# Kinect HTTP API

The server listens on loopback at `http://127.0.0.1:8765/` by default. GET requests can read state without a token. For POST requests, read the current `<meta name="lab-token" …>` from `GET /`, then send its content as `X-Lab-Token` with an `application/json` object. Fetch the page again after a restart or a 403. Re-read state before resubmitting a capture whose outcome is unknown.

```bash
curl -fsS http://127.0.0.1:8765/api/state
curl -fsS http://127.0.0.1:8765/api/devices
```

For a script, resolve workspace, camera, scene, and registration IDs from the service. In the paths below, `W` is the workspace ID, `S` is the scene ID, and `C` is the camera ID.

| Request | Purpose and inputs |
| --- | --- |
| `GET /api/state?workspace=W` | Read the workspace, its camera slots and their active calibrations, scenes, and current jobs. |
| `POST /api/workspaces` | Create a workspace. Send `name`, `camera_count`, and `spacing_mm` as `[x_spacing, y_spacing]`. |
| `POST /api/workspaces/W/action` | Workspace operations use an `action` field. For a new scene send `{"action":"scene","name":"Trial 1","camera_ids":["1","2"]}`, using IDs returned for the workspace. |
| `POST /api/workspaces/W/jobs` | Submit an action and receive HTTP 202 with a job ID. Common actions are `capture`, `finish-scene`, `export-robot`, `retrieval-cloud`, and `retrieval-pair`. |
| `GET /api/jobs/J` and `POST /api/jobs/J/cancel` | Poll or cancel an accepted job. Read `result` on `complete` or `error` on `failed`, `cancelled`, or `interrupted`. Send `{}` when cancelling. |
| `GET /api/files/RELATIVE_PATH` | Download a returned artifact path under the server's data root. Add `?download=1` for an attachment. Use the URL directly if the response already supplies one. |
| `GET /api/workspaces/W/overlays/S` | List views, and use each view's approved overlay/mask revision for an ID-specific export. |
| `GET /api/workspaces/W/retrieval-registration` | Read the active registration and robot-origin IDs before asking for robot-frame data. |
| `POST /api/workspaces/W/retrieval-placement-pixel` | Send `capture_id`, native RGB `pixel: [u,v]`, and `registration_id` for measured robot XYZ. |

To capture a view, submit a job with `action: "capture"`, `purpose: "scene"`, `camera_id`, `scene_id`, `stationary_confirmed: true`, and optionally `pairs` (default 12). Capture selected cameras sequentially and poll each job. Then submit `{"action":"finish-scene","scene_id":"S"}`. Use the actual scene ID in place of `S`.

For the whole scene in robot coordinates, submit `retrieval-cloud` with `scene_id` and `registration_id`. For matching target and surrounding arrays, submit this job body using the selected scene's saved mask revisions.

```json
{
  "action": "retrieval-pair",
  "scene_id": "SCENE_ID",
  "registration_id": "REGISTRATION_ID",
  "object_id": 1,
  "mask_revision_ids": ["CAMERA_1_MASK_REVISION_ID"]
}
```

Read artifact paths and hashes from the job result. Robot-frame XYZ values are in meters. NPZ stores numeric XYZ and RGB arrays and metadata. The target export also identifies its row indices in the matching full scene. Preserve capture, mask, and registration IDs across requests and check the returned metadata before consuming points.

The browser uses these same endpoints. For calibration payloads, see the camera calls in [camera_refinement.js](../modular_code/kinect_pipeline/web/static/camera_refinement.js) and robot calls in [robot_frame.js](../modular_code/kinect_pipeline/web/static/robot_frame.js). The complete Flask route definitions are in [webapp.py](../modular_code/kinect_pipeline/webapp.py).
