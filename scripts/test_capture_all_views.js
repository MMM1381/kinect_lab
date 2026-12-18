// Mock verification for the "Capture all views" sequential driver.
// Run with:  gjs scripts/test_capture_all_views.js [path/to/app.js]
// The real driver functions are extracted from web/static/app.js and executed
// against mocked API/DOM helpers. No browser, no Kinect, no network is used.
"use strict";
const GLib = imports.gi.GLib;
const System = imports.system;

const APP_PATH =
  ARGV[0] ||
  "/home/omniman/Desktop/projects/pipeline/kinect_lab-master/modular_code/kinect_pipeline/web/static/app.js";

let failures = 0;
function check(name, condition, detail) {
  if (condition) print("  ok   " + name);
  else {
    failures += 1;
    print("  FAIL " + name + (detail ? " -- " + detail : ""));
  }
}
function gjsSetTimeout(fn, ms) {
  GLib.timeout_add(GLib.PRIORITY_DEFAULT, Math.max(1, Math.floor(ms)), () => {
    try {
      fn();
    } catch (error) {
      print("Timer callback error: " + error);
    }
    return GLib.SOURCE_REMOVE;
  });
}
const later = (ms) => new Promise((resolve) => gjsSetTimeout(resolve, ms));

function between(text, startMarker, endMarker) {
  const start = text.indexOf(startMarker);
  if (start < 0) throw Error("Start marker not found: " + startMarker);
  const end = text.indexOf(endMarker, start);
  if (end < 0) throw Error("End marker not found: " + endMarker);
  return text.slice(start, end);
}

let stateBlock = "";
let driverBlock = "";
function readBlocks() {
  const [ok, bytes] = GLib.file_get_contents(APP_PATH);
  if (!ok) throw Error("Cannot read " + APP_PATH);
  const source = new TextDecoder().decode(bytes);
  // Module-level auto-capture state (const autoCapture, let autoSaveScene).
  stateBlock = between(
    source,
    "// Sequential one-camera-at-a-time scene capture",
    "\nconst info = {",
  );
  // Helper functions + captureAllSceneViews (everything before handle()).
  driverBlock = between(
    source,
    "const cameraName = (id) =>",
    "async function handle(name, element) {",
  );
  if (!/function captureAllSceneViews/.test(driverBlock))
    throw Error("captureAllSceneViews was not found in app.js");
  if (!/AUTO_CAPTURE_SETTLE_MS/.test(stateBlock + driverBlock))
    throw Error("AUTO_CAPTURE_SETTLE_MS was not found in app.js");
}

function loadDriver(mocks) {
  const names = [
    "camera",
    "currentScene",
    "connected",
    "api",
    "refresh",
    "showJob",
    "render",
    "renderShell",
    "remember",
    "toast",
    "startJob",
    "scan",
    "$",
    "esc",
    "button",
    "S",
    "setTimeout",
  ];
  const body =
    stateBlock +
    "\n" +
    driverBlock +
    "\nfunction __getAutoSave() { return autoSaveScene; }\n" +
    "function __setAutoSave(value) { autoSaveScene = value; }\n" +
    "return { captureAllSceneViews, stopAutoCapture, autoCaptureFailed, autoCaptureNotice, autoCaptureControls, sceneCaptureBlocker, getAutoSave: __getAutoSave, setAutoSave: __setAutoSave, state: autoCapture };\n";
  const factory = new Function(...names, body);
  return factory(...names.map((name) => mocks[name]));
}

function makeEnv(options = {}) {
  const devices = options.devices || ["1", "2", "3", "4"];
  const cameras = {};
  ["1", "2", "3", "4"].forEach((id) => {
    cameras[id] = {
      id,
      name: `Camera ${id}`,
      sensor_id: (options.unassigned || []).includes(id)
        ? null
        : `libfreenect:${id}`,
      sensor_type: "kinect_v1",
    };
  });
  const scene = {
    id: "scene",
    status: "collecting",
    camera_ids: ["1", "2", "3", "4"],
    captures: { ...(options.initialCaptures || {}) },
    application_run_id: options.runId || "run-1",
    raw_schema_version: 1,
  };
  const S = {
    wid: "ws",
    sceneId: "scene",
    camera: "1",
    captureId: null,
    busy: false,
    view: "scene",
    jobId: null,
    data: { run_id: "run-1", demo: false, busy: false },
  };
  const events = [];
  const jobs = new Map();
  let jobSeq = 0;
  let active = 0;
  let maxActive = 0;
  let queueBusyOnce = !!options.queueBusyOnce;
  const env = {
    S,
    scene,
    cameras,
    devices,
    events,
    jobs,
    saveCalls: [],
    failCamera: options.failCamera || null,
    onCaptureStart: null,
    jobMs: options.jobMs === undefined ? 40 : options.jobMs,
    get maxActive() {
      return maxActive;
    },
  };
  const camera = (id) => cameras[id];
  const connected = (id) =>
    !!(cameras[id] && cameras[id].sensor_id && devices.includes(id));
  const api = (path, data) =>
    new Promise((resolve, reject) => {
      if (
        path === "/api/workspaces/ws/jobs" &&
        data &&
        data.action === "capture"
      ) {
        if (queueBusyOnce) {
          queueBusyOnce = false;
          gjsSetTimeout(
            () =>
              reject(
                Error(
                  "Finish or cancel the current operation before starting another",
                ),
              ),
            3,
          );
          return;
        }
        const job = {
          id: "job-" + ++jobSeq,
          action: "capture",
          status: "queued",
          error: null,
          result: null,
          payload: data,
        };
        jobs.set(job.id, job);
        active += 1;
        maxActive = Math.max(maxActive, active);
        events.push({
          type: "start",
          camera: data.camera_id,
          at: Date.now(),
          jobId: job.id,
        });
        if (env.onCaptureStart) env.onCaptureStart(data.camera_id);
        gjsSetTimeout(() => {
          if (env.failCamera === data.camera_id) {
            job.status = "failed";
            job.error = `Simulated USB failure on Camera ${data.camera_id}`;
          } else {
            job.status = "complete";
            job.result = {
              id: "capture-" + data.camera_id,
              camera_id: data.camera_id,
            };
            scene.captures[data.camera_id] = job.result.id;
          }
          active -= 1;
          events.push({
            type: job.status,
            camera: data.camera_id,
            at: Date.now(),
            jobId: job.id,
          });
        }, env.jobMs);
        gjsSetTimeout(() => resolve({ ...job, status: "queued" }), 3);
        return;
      }
      const match = /^\/api\/jobs\/(.+)$/.exec(path);
      if (match && jobs.has(match[1])) {
        const job = jobs.get(match[1]);
        gjsSetTimeout(() => resolve({ ...job }), 3);
        return;
      }
      gjsSetTimeout(() => reject(Error("Unexpected API call: " + path)), 3);
    });
  env.driver = loadDriver({
    camera,
    currentScene: () => scene,
    connected,
    api,
    refresh: async () => {
      env.refreshes = (env.refreshes || 0) + 1;
    },
    showJob: (job) => {
      env.lastJob = job;
    },
    render: () => {
      env.renders = (env.renders || 0) + 1;
    },
    renderShell: () => {
      env.shells = (env.shells || 0) + 1;
    },
    remember: () => {},
    toast: (message, error) =>
      events.push({ type: "toast", message, error: !!error }),
    startJob: async (name, payload) => {
      env.saveCalls.push({ name, payload });
      events.push({ type: "save", name, payload });
      return { id: "save-job", action: name, status: "queued" };
    },
    scan: async () => {},
    $: () => ({ hidden: false }),
    esc: (value) => String(value ?? ""),
    button: (text, action) =>
      `<button data-action="${action}">${text}</button>`,
    S,
    setTimeout: gjsSetTimeout,
  });
  return env;
}

const startedCameras = (env) =>
  env.events.filter((event) => event.type === "start").map((e) => e.camera);
const finishEvent = (env, camera) =>
  env.events.find(
    (event) =>
      (event.type === "complete" || event.type === "failed") &&
      event.camera === camera,
  );
const startEvent = (env, camera, index = 0) =>
  env.events.filter(
    (event) => event.type === "start" && event.camera === camera,
  )[index];

async function scenarioSequentialAllViews() {
  print("\n1. Sequential capture: Camera 1 -> 2 -> 3 -> 4, then auto-save");
  const env = makeEnv({ queueBusyOnce: true });
  await env.driver.captureAllSceneViews();
  check(
    "camera order is 1,2,3,4",
    JSON.stringify(startedCameras(env)) === JSON.stringify(["1", "2", "3", "4"]),
    JSON.stringify(startedCameras(env)),
  );
  check(
    "one capture job at a time (max concurrent = 1)",
    env.maxActive === 1,
    "maxActive=" + env.maxActive,
  );
  let ordered = true;
  let settleOk = true;
  for (let i = 1; i < 4; i += 1) {
    const previousEnd = finishEvent(env, String(i)).at;
    const nextStart = startEvent(env, String(i + 1)).at;
    if (nextStart < previousEnd) ordered = false;
    if (nextStart - previousEnd < 300) settleOk = false;
  }
  check("each camera starts only after the previous camera resolved", ordered);
  check(
    "a settle pause (>= 300 ms) separates the cameras",
    settleOk,
  );
  check(
    "all 4 views are stored in the scene",
    Object.keys(env.scene.captures).length === 4,
    JSON.stringify(env.scene.captures),
  );
  check(
    "auto-save runs exactly once after all views succeed",
    env.saveCalls.length === 1 &&
      env.saveCalls[0].name === "finish-scene" &&
      env.saveCalls[0].payload.scene_id === "scene",
    JSON.stringify(env.saveCalls),
  );
  check(
    "auto-save starts after the last camera completed",
    env.events.findIndex((event) => event.type === "save") >
      env.events.findIndex(
        (event) => event.type === "complete" && event.camera === "4",
      ),
  );
  check(
    "transient queue-busy reply was retried, no error toast",
    env.events.filter((event) => event.type === "toast" && event.error)
      .length === 0,
  );
  check(
    "driver unlocked: running=false, S.busy=false, S.jobId=null",
    env.driver.state.running === false &&
      env.S.busy === false &&
      env.S.jobId === null,
  );
  check(
    "status message reports the automatic save",
    /Saving raw scene/.test(env.driver.state.message),
    env.driver.state.message,
  );
  check(
    "controls show Capture all views + auto-save checkbox, no Stop while idle",
    /Capture all views/.test(env.driver.autoCaptureControls(false)) &&
      /id="auto-save-scene"/.test(env.driver.autoCaptureControls(false)) &&
      !/stop-auto-capture/.test(env.driver.autoCaptureControls(false)),
  );
}

async function scenarioCancel() {
  print("\n2. Stop requested during Camera 2");
  const env = makeEnv();
  env.onCaptureStart = (camera) => {
    if (camera === "2")
      gjsSetTimeout(() => env.driver.stopAutoCapture(), 10);
  };
  await env.driver.captureAllSceneViews();
  check(
    "only Camera 1 and Camera 2 were started (Camera 3 never starts)",
    JSON.stringify(startedCameras(env)) === JSON.stringify(["1", "2"]),
    JSON.stringify(startedCameras(env)),
  );
  check(
    "the in-flight Camera 2 finished and its capture is kept",
    JSON.stringify(Object.keys(env.scene.captures).sort()) ===
      JSON.stringify(["1", "2"]) && finishEvent(env, "2").type === "complete",
    JSON.stringify(env.scene.captures),
  );
  check("no auto-save after a stop", env.saveCalls.length === 0);
  check(
    "no failure is recorded for a clean stop",
    env.driver.state.error === null,
  );
  check(
    "status explains where the run stopped",
    /Stopped after Camera 2/.test(env.driver.state.message),
    env.driver.state.message,
  );
  check(
    "driver unlocked after stop",
    env.driver.state.running === false && env.S.busy === false && env.S.jobId === null,
  );
}

async function scenarioFailure() {
  print("\n3. Camera 3 fails: stop immediately, highlight, no auto-save");
  const env = makeEnv({ failCamera: "3" });
  await env.driver.captureAllSceneViews();
  check(
    "Cameras 1,2,3 started; Camera 4 never started",
    JSON.stringify(startedCameras(env)) === JSON.stringify(["1", "2", "3"]),
    JSON.stringify(startedCameras(env)),
  );
  check(
    "earlier captures are kept",
    JSON.stringify(Object.keys(env.scene.captures).sort()) ===
      JSON.stringify(["1", "2"]),
    JSON.stringify(env.scene.captures),
  );
  check(
    "the failed camera is identified",
    !!env.driver.state.error && env.driver.state.error.camera === "3",
    JSON.stringify(env.driver.state.error),
  );
  check(
    "error message names Camera 3 and the failure",
    /Camera 3/.test(env.driver.state.error?.message || "") &&
      /failed/.test(env.driver.state.error?.message || ""),
    env.driver.state.error?.message,
  );
  check(
    "only the failed camera is highlighted",
    !!env.driver.autoCaptureFailed("3", env.scene) &&
      !env.driver.autoCaptureFailed("1", env.scene),
  );
  check(
    "scene notice renders an error alert",
    /notice error/.test(env.driver.autoCaptureNotice(env.scene)),
  );
  check(
    "an error toast is shown",
    env.events.some((event) => event.type === "toast" && event.error),
  );
  check("no auto-save on failure", env.saveCalls.length === 0);
  check(
    "driver unlocked after failure",
    env.driver.state.running === false && env.S.busy === false && env.S.jobId === null,
  );
  // Retrying "Capture all views" only captures the remaining views.
  env.failCamera = null;
  await env.driver.captureAllSceneViews();
  check(
    "retry captures only the remaining views (3 and 4)",
    JSON.stringify(startedCameras(env)) ===
      JSON.stringify(["1", "2", "3", "3", "4"]),
    JSON.stringify(startedCameras(env)),
  );
  check(
    "retry completes the scene and auto-saves once",
    Object.keys(env.scene.captures).length === 4 && env.saveCalls.length === 1,
  );
}

async function scenarioAutoSaveUnchecked() {
  print("\n4. Auto-save unchecked: capture all views, never save automatically");
  const env = makeEnv();
  env.driver.setAutoSave(false);
  await env.driver.captureAllSceneViews();
  check(
    "all four views captured in order",
    JSON.stringify(startedCameras(env)) === JSON.stringify(["1", "2", "3", "4"]),
    JSON.stringify(startedCameras(env)),
  );
  check("no save job was started", env.saveCalls.length === 0);
  check(
    "status asks the operator to save manually",
    /Save raw scene/.test(env.driver.state.message),
    env.driver.state.message,
  );
  check(
    "checkbox markup is part of the auto-capture controls",
    /id="auto-save-scene"/.test(env.driver.autoCaptureControls(false)),
  );
}

async function scenarioGuards() {
  print("\n5. Preconditions and re-capturing an already captured scene");
  let env = makeEnv({ devices: ["1", "2", "4"] });
  let error = null;
  try {
    await env.driver.captureAllSceneViews();
  } catch (caught) {
    error = caught;
  }
  check(
    "missing USB camera aborts before any capture starts",
    !!error &&
      /Cannot capture all views/.test(error.message) &&
      /Camera 3/.test(error.message),
    error && error.message,
  );
  check(
    "no capture job and no running state when blocked",
    startedCameras(env).length === 0 && env.driver.state.running === false,
  );

  env = makeEnv({ unassigned: ["2"] });
  error = null;
  try {
    await env.driver.captureAllSceneViews();
  } catch (caught) {
    error = caught;
  }
  check(
    "camera without an assigned sensor aborts early",
    !!error && /Camera 2 has no assigned sensor/.test(error.message),
    error && error.message,
  );
  check("still no capture job started", startedCameras(env).length === 0);

  env = makeEnv({ runId: "different-run" });
  error = null;
  try {
    await env.driver.captureAllSceneViews();
  } catch (caught) {
    error = caught;
  }
  check(
    "scene from an earlier application run requires confirmation first",
    !!error && /application restarted/.test(error.message),
    error && error.message,
  );
  check("no capture job started for a stale run", startedCameras(env).length === 0);

  env = makeEnv({
    initialCaptures: { "1": "c1", "2": "c2", "3": "c3", "4": "c4" },
  });
  let noticeDuringRun = "";
  env.onCaptureStart = (camera) => {
    if (camera === "1")
      noticeDuringRun = env.driver.autoCaptureNotice(env.scene);
  };
  await env.driver.captureAllSceneViews();
  check(
    "all-captured scene re-captures every view in order",
    JSON.stringify(startedCameras(env)) === JSON.stringify(["1", "2", "3", "4"]),
    JSON.stringify(startedCameras(env)),
  );
  check(
    "status makes the full re-capture explicit",
    /Auto-capturing Camera 1 \(1 \/ 4\)/.test(noticeDuringRun) &&
      /already captured/.test(noticeDuringRun),
    noticeDuringRun,
  );
  check("auto-save runs after the full re-capture", env.saveCalls.length === 1);
}

async function main() {
  print("KinectLab 'Capture all views' mock verification (gjs)");
  print("Source: " + APP_PATH);
  readBlocks();
  print(
    "Extracted " +
      stateBlock.split("\n").length +
      " state lines and " +
      driverBlock.split("\n").length +
      " driver lines from app.js",
  );
  await scenarioSequentialAllViews();
  await scenarioCancel();
  await scenarioFailure();
  await scenarioAutoSaveUnchecked();
  await scenarioGuards();
  print("");
  if (failures) print("FAILED: " + failures + " check(s) did not pass");
  else print("All checks passed");
  return failures;
}

const loop = new GLib.MainLoop(null, false);
let exitCode = 0;
main()
  .then((failed) => {
    exitCode = failed ? 1 : 0;
    loop.quit();
  })
  .catch((error) => {
    print("Test error: " + error + "\n" + (error && error.stack));
    exitCode = 2;
    loop.quit();
  });
loop.run();
System.exit(exitCode);
