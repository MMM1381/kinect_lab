"use strict";
const $ = (s) => document.querySelector(s),
  esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
// Also remove the retired entry from a cached server-rendered shell.
document.querySelector('nav [data-view="robot"]')?.remove();
const token = $('meta[name="lab-token"]').content;
const colors = ["#507eaa", "#b48a43", "#6c9470", "#9676a3"];
const S = {
  data: null,
  wid: null,
  view: "overview",
  roundId: null,
  camera: "1",
  captureId: null,
  sceneId: null,
  processingSceneId: null,
  processingObjectId: null,
  episodeId: null,
  overlaySceneId: null,
  overlayCameraId: null,
  anchorId: null,
  reviewId: null,
  maskIndex: 0,
  jobId: null,
  points: [],
  autoGrid: true,
  editPoint: null,
  devices: [],
  busy: false,
  usbRenderPending: false,
  robotXYZ: ["", "", ""],
  robotUnits: "m",
  robotCameraOverride: null,
  resultId: null,
  resultKind: "scene",
};
let selectionBusy = false,
  canvasApi = null,
  polling = false,
  toastTimer,
  processingEditor = null,
  overlayEditor = null,
  cameraRefinementPanel = null,
  robotFramePanel = null;
// Sequential one-camera-at-a-time scene capture (Capture & merge page).
const AUTO_CAPTURE_SETTLE_MS = 350;
let autoSaveScene = true;
const autoCapture = {
  running: false,
  cancel: false,
  recaptureAll: false,
  queue: [],
  index: 0,
  total: 0,
  current: null,
  error: null,
  message: "",
};
const info = {
  overview: [
    "THE BIG PICTURE",
    "Camera workspace",
    "Calibrate once. Come back to a familiar setup.",
  ],
  setup: [
    "ONE SHARED FRAME",
    "Camera setup",
    "One grid. Select each camera and capture in turn.",
  ],
  verify: [
    "BEFORE YOU BEGIN",
    "Check camera layout",
    "Compare the same physical grid in shared coordinates.",
  ],
  robot_frame: ["ROBOT COORDINATES", "Robot-frame calibration", "One fixed camera. Ten positions. Inspect clouds in the robot frame."],
  scene: [
    "MEASURED SURFACES",
    "Capture & merge",
    "Keep the scene fixed while capturing each camera in turn.",
  ],
  processing: [
    "FROM MEASUREMENTS TO RESULTS",
    "Point-cloud processing",
    "Reversible filters. Live previews. Raw measurements always available.",
  ],
  overlays: [
    "SAVED RGB VIEWS",
    "Image overlays",
    "Tag objects in each camera view of a saved capture.",
  ],
  episodes: [
    "SEQUENTIAL CAPTURES",
    "Retrieval episodes",
    "Update object masks as removals reveal more of the scene.",
  ],
  objects: [
    "FROM SCENE TO OBJECT",
    "Object extraction",
    "Review each RGB mask and preserve the original measured points.",
  ],
  history: [
    "YOUR WORK, SAVED",
    "Workspace history",
    "Capture sessions and calibration revisions stay available between visits.",
  ],
  diagnostics: [
    "A CLOSER LOOK",
    "Diagnostics",
    "Inspect depth stability, filtering settings, and calibration details.",
  ],
};
const ws = () => S.data?.workspace,
  list = (kind) => S.data?.[kind] || [],
  camera = (id) => ws()?.cameras[id],
  cap = (id) => list("captures").find((c) => c.id === id),
  round = () => list("rounds").find((r) => r.id === S.roundId);
const artifact = (p) =>
  "/api/files/" + String(p).split(/[\\/]/).map(encodeURIComponent).join("/");
const date = (s) =>
  s
    ? new Date(s).toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
const mm = (n) => (Number.isFinite(n) ? (n * 1000).toFixed(2) : "—");
const attr = (action, extra = "") => `data-action="${action}" ${extra}`;
const button = (
  text,
  action,
  style = "secondary",
  extra = "",
  disabled = false,
) =>
  `<button class="button ${style}" ${attr(action, extra)} ${disabled ? "disabled" : ""}>${text}</button>`;
const badge = (text, style = "") =>
  `<span class="badge ${style}">${esc(text)}</span>`;
const field = (label, input, help = "") =>
  `<label class="field">${label}${input}${help ? `<small>${help}</small>` : ""}</label>`;
const check = (id, text, checked = false) =>
  `<label class="check-field"><input type="checkbox" id="${id}" ${checked ? "checked" : ""}><span>${text}</span></label>`;
const options = (items, selected) =>
  items
    .map(
      ([v, n]) =>
        `<option value="${esc(v)}" ${String(v) === String(selected) ? "selected" : ""}>${esc(n)}</option>`,
    )
    .join("");
const cameraOptions = (selected, readyOnly = false) =>
  options(
    Object.values(ws()?.cameras || {})
      .filter((c) => !readyOnly || c.status === "ready")
      .map((c) => [c.id, c.name]),
    selected,
  );

async function api(path, data, { keepalive = false } = {}) {
  const response = await fetch(path, {
    keepalive,
    method: data === undefined ? "GET" : "POST",
    headers:
      data === undefined
        ? {}
        : { "Content-Type": "application/json", "X-Lab-Token": token },
    body: data === undefined ? undefined : JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok)
    throw Error(result.error || `Request failed (${response.status})`);
  return result;
}
const action = (name, values = {}) =>
  api(`/api/workspaces/${S.wid}/action`, { action: name, ...values });
function toast(message, error = false) {
  clearTimeout(toastTimer);
  $("#toast").textContent = message;
  $("#toast").className = error ? "error" : "";
  $("#toast").hidden = false;
  toastTimer = setTimeout(
    () => ($("#toast").hidden = true),
    error ? 12000 : 5000,
  );
}
function remember() {
  if (S.wid)
    localStorage.setItem(
      "kinect-ui-" + S.wid,
      JSON.stringify(
        Object.fromEntries(
          [
            "view",
            "roundId",
            "camera",
            "captureId",
            "sceneId",
            "processingSceneId",
            "episodeId",
            "overlaySceneId",
            "overlayCameraId",
            "anchorId",
            "reviewId",
            "maskIndex",
            "robotXYZ",
            "robotUnits",
            "resultId",
            "resultKind",
            "autoGrid",
          ].map((k) => [k, S[k]]),
        ),
      ),
    );
}
function restore(id) {
  S.wid = id;
  const saved = JSON.parse(localStorage.getItem("kinect-ui-" + id) || "{}");
  Object.assign(
    S,
    {
      view: "overview",
      roundId: null,
      captureId: null,
      sceneId: null,
      processingSceneId: null,
      processingObjectId: null,
      episodeId: null,
      overlaySceneId: null,
      overlayCameraId: null,
      anchorId: null,
      reviewId: null,
      resultId: null,
      camera: "1",
      robotCameraOverride: null,
      points: [],
      autoGrid: true,
      editPoint: null,
      robotXYZ: ["", "", ""],
    },
    saved,
  );
  if (S.view === "robot") S.view = "robot_frame";
  if (!info[S.view]) S.view = "overview";
  localStorage.setItem("kinect-workspace", id);
}
async function refresh(renderPage = true) {
  S.data = await api("/api/state" + (S.wid ? "?workspace=" + S.wid : ""));
  S.busy = S.data.busy;
  renderShell();
  if (renderPage) render();
}
async function scan() {
  const signature = devices => JSON.stringify(devices.map(d => [d.sensor_id,d.sensor_type || '']).sort());
  const previous = signature(S.devices);
  const result = await api("/api/devices");
  S.devices = [...result.devices].sort((a,b)=>a.sensor_id.localeCompare(b.sensor_id));
  const device = S.devices[0];
  $("#usb-dot").className =
    "status-dot " +
    (S.devices.length ? "connected" : result.error ? "error" : "");
  $("#usb-status").textContent = result.busy
    ? "Camera operation in progress"
    : result.error
      ? result.error
      : S.devices.length > 1
        ? `${S.devices.length} Kinects connected · capture one selected view at a time`
        : device
          ? `${Object.values(ws()?.cameras || {}).find((c) => c.sensor_id === device.sensor_id)?.name || device.label || "Connected Kinect"} · ${device.sensor_id}`
          : "No USB camera connected";
  $("#usb-status").title = S.devices
    .map((d) => `${d.label || "Kinect"}: ${d.sensor_id}`)
    .join("\n");
  if (S.data?.demo)
    $("#demo-camera").value = result.demo_all_connected
      ? "all"
      : device?.sensor_id?.replace("DEMO-", "") || "";
  if (
    S.data?.workspace &&
    previous !== signature(S.devices)
  ) {
    if ($('#dialog').open) S.usbRenderPending=true;
    else render();
  }
}
function availableSensors(id, kind = null) {
  const c = camera(id);
  return S.devices.filter(
    (d) =>
      (!d.sensor_type ||
        d.sensor_type === (kind || c.sensor_type || "kinect_v1")) &&
      !Object.values(ws().cameras).some(
        (other) => other.id !== id && other.sensor_id === d.sensor_id,
      ),
  );
}
function connected(id) {
  const c = camera(id);
  if (c.sensor_id)
    return S.devices.some(
      (d) =>
        d.sensor_id === c.sensor_id &&
        (!d.sensor_type || d.sensor_type === (c.sensor_type || "kinect_v1")),
    );
  return id === S.camera && availableSensors(id).length === 1;
}
function sensorOptions(id, kind = null, settings = false) {
  const c = camera(id),
    sameType = !kind || kind === (c.sensor_type || "kinect_v1");
  const devices = availableSensors(id, kind);
  const rows = [["", settings ? "Unassigned" : "Choose connected sensor…"]];
  if (
    sameType &&
    c.sensor_id &&
    !devices.some((d) => d.sensor_id === c.sensor_id)
  )
    rows.push([c.sensor_id, `${c.sensor_id} · disconnected`]);
  rows.push(
    ...devices.map((d) => [
      d.sensor_id,
      `${d.label || "Kinect"} · ${d.sensor_id}`,
    ]),
  );
  return options(rows, sameType ? c.sensor_id || "" : "");
}
function sensorPicker(id, locked = false) {
  const c = camera(id),
    busy = S.busy || locked;
  if (S.data.demo && S.devices.length < 2 && !c.sensor_id) return "";
  if (c.sensor_id) {
    const assigned = S.devices.find((d) => d.sensor_id === c.sensor_id);
    const mismatch =
      assigned?.sensor_type &&
      assigned.sensor_type !== (c.sensor_type || "kinect_v1");
    const unavailable = !assigned || mismatch;
    return `<div class="sensor-assignment"><div class="actions"><small class="muted">Sensor: <code>${esc(c.sensor_id)}</code></small>${button("Switch sensor", "unbind-sensor", "secondary small", `data-camera="${esc(id)}"`, busy)}</div>${unavailable ? `<div class="notice mt" role="status">${mismatch ? "Capture is disabled: this sensor’s type does not match the camera slot." : "Capture is disabled: the assigned Kinect is not detected. Check its USB and power connections, then rescan."}<div class="actions mt">${button("Rescan USB", "check-usb", "secondary small", "", busy)}${button("Camera settings", "camera-details", "secondary small", `data-camera="${esc(id)}"`, busy)}</div></div>` : ""}</div>`;
  }
  const available = availableSensors(id);
  const compatible = S.devices.filter(
    (d) => !d.sensor_type || d.sensor_type === (c.sensor_type || "kinect_v1"),
  );
  const assignedElsewhere = compatible.filter((d) =>
    Object.values(ws().cameras).some(
      (other) => other.id !== id && other.sensor_id === d.sensor_id,
    ),
  );
  const explanation =
    available.length > 1
      ? "Choose its serial number to enable capture. Preview it to confirm the camera view."
      : available.length
        ? "One matching unused sensor is selected automatically when capturing."
        : assignedElsewhere.length
          ? "Capture is disabled: matching connected sensors are assigned to other slots. Free an assignment in Camera settings, or start a new shared frame to reset all assignments."
          : "Capture is disabled: no matching sensor is detected. Check its USB and power connections and the slot’s sensor type.";
  return `<div class="sensor-assignment">${field("Connected sensor", `<select data-sensor-camera="${esc(id)}" ${busy ? "disabled" : ""}>${sensorOptions(id)}</select>`, explanation)}${!available.length ? button("Rescan USB", "check-usb", "secondary small", "", busy) : ""}</div>`;
}

function renderShell() {
  if (S.view === "robot") S.view = "robot_frame";
  $("#workspace-select").innerHTML =
    '<option value="">Choose a workspace</option>' +
    options(
      S.data.workspaces.map((w) => [w.id, w.name]),
      S.wid,
    );
  $("#workspace-select").disabled = S.busy || autoCapture.running;
  const deleteBtn = document.querySelector('[data-action="delete-workspace"]');
  if (deleteBtn) deleteBtn.disabled = !ws() || S.busy || autoCapture.running;
  $("#workspace-title").textContent = ws()?.name || "Your workspace";
  $("#demo-banner").hidden = !S.data.demo;
  const title = info[S.view] || info.overview;
  $("#page-kicker").textContent = title[0];
  $("#page-title").textContent = title[1];
  $("#page-subtitle").textContent = title[2];
  document
    .querySelectorAll("nav button")
    .forEach((b) => {
      b.classList.toggle("active", b.dataset.view === S.view);
      b.disabled = autoCapture.running;
    });
  $("#page-actions").innerHTML =
    ws() && S.view === "overview"
      ? button("＋ New capture", "new-scene", "primary", "", S.busy)
      : "";
}
function mountingNotice() {
  return ws() && !ws().mounts_confirmed
    ? `<div class="notice">Saved camera profiles are ready to restore. Confirm that their physical mountings have stayed unchanged. ${button("Confirm unchanged cameras", "confirm-mounts", "secondary small", "", S.busy)}</div>`
    : "";
}
function sharedHandedness() { return ws()?.shared_frame.handedness || 'right'; }
function handednessSwitch() {
  return `<section class="panel mb shared-handedness"><label class="check-field"><input id="shared-handedness" type="checkbox" role="switch" aria-label="Left-handed shared frame" ${sharedHandedness()==='left'?'checked':''} ${S.busy?'disabled':''}><span><strong>Left-handed shared frame</strong> · ${sharedHandedness()==='left'?'Left-handed':'Right-handed'}</span></label><p class="muted">X follows grid columns; Y follows rows. Switching reverses only Z, including saved cloud views and downloads. Camera calibration and robot coordinates stay valid.</p></section>`;
}
function sharedOutput(scene, kind, download=false) {
  return `/api/workspaces/${S.wid}/shared-cloud/${scene.id}/${kind}?handedness=${sharedHandedness()}${download?'&download=1':''}`;
}
function render() {
  remember();
  // USB/state polling must not discard edits, the viewer or an active preview.
  // Source changes within this workspace are handled by the processing editor.
  if (S.view === 'processing' && processingEditor?.alive &&
      processingEditor.options.workspaceId === S.wid && processingEditor.root.isConnected) return;
  if (S.view === "overlays" && overlayEditor?.workspaceId === S.wid) return;
  overlayEditor?.destroy();
  overlayEditor = null;
  processingEditor?.destroy();
  processingEditor = null;
  robotFramePanel?.destroy();
  robotFramePanel = null;
  cameraRefinementPanel?.destroy();
  cameraRefinementPanel = null;
  if (canvasApi) {
    canvasApi.destroy();
    canvasApi = null;
  }
  const content = $("#content");
  if (!ws()) {
    content.innerHTML = welcome();
    return;
  }
  const pages = {
    overview: overview,
    setup: () => gridPage("setup"),
    verify: () => gridPage("verify"),
    robot_frame: () => '<section id="robot-frame-panel"></section>',
    scene: scenePage,
    history: historyPage,
    diagnostics: diagnosticsPage,
    objects: objectsPage,
    processing: () => '<section id="processing-editor"></section>',
    overlays: () => '<section id="overlay-editor" class="panel"></section>',
    episodes: episodePage,
  };
  content.innerHTML =
    (["processing", "overlays", "episodes"].includes(S.view) ? "" : mountingNotice()) +
    (['setup','verify','scene','diagnostics'].includes(S.view) ? handednessSwitch() : '') +
    (pages[S.view] || overview)();
  if (S.view === "overlays") {
    overlayEditor = mountOverlayEditor($("#overlay-editor"), {
      workspaceId: S.wid,
      scenes: list("scenes")
        .filter(scene => scene.status === "complete" && scene.scene_kind !== "processed" &&
          Object.keys(scene.captures || {}).length)
        .map(scene => ({
          id: scene.id,
          name: scene.name,
          label: `${scene.name} · ${scene.camera_ids.length} views · ${date(scene.created_at)}`,
        })),
      sceneId: S.overlaySceneId,
      cameraId: S.overlayCameraId,
      api,
      artifact,
      onJob: adoptJob,
      onSelection: (sceneId, cameraId) => {
        S.overlaySceneId = sceneId;
        S.overlayCameraId = cameraId;
        remember();
      },
    });
  }
  if (S.view === 'setup') {
    content.insertAdjacentHTML('beforeend','<section id="camera-refinement-panel" class="mt"></section>');
    cameraRefinementPanel=new CameraRefinementPanel($('#camera-refinement-panel'), {
      workspaceId:S.wid,api,toast,modal,connected,afterChange:()=>refresh(false),onJob:adoptJob,
    });
  }
  const stage = $("#selection-canvas");
  if (stage) mountCanvas(stage);
  if (S.view === "robot_frame") {
    robotFramePanel = new RobotFramePanel($("#robot-frame-panel"), {
      workspaceId: S.wid, api, toast, connected,
      afterChange: () => refresh(false), onJob: adoptJob,
    });
  }
  if (S.view === "processing") {
    processingEditor = new ProcessingEditor($("#processing-editor"), {
      workspaceId: S.wid,
      sceneId: S.processingSceneId || S.sceneId,
      objectId: S.processingObjectId,
      api,
      modal,
      toast,
      onSource: (id) => {
        S.processingSceneId = id;
        remember();
      },
      onSaved: async (result) => {
        S.sceneId = result.id;
        S.processingSceneId = result.id;
        remember();
        await refresh(false);
      },
    });
    S.processingObjectId = null;
  }
}

function episodeSources() {
  return list("scenes").filter(scene =>
    scene.scene_kind === "raw" && scene.raw_schema_version === 1 && scene.status === "complete"
  );
}

function currentEpisode() {
  const episodes = list("episodes");
  return episodes.find(episode => episode.id === S.episodeId) || episodes[0];
}

function episodeRemaining(episode) {
  const removed = new Set(episode.steps.map(step => step.removed_id));
  return episode.object_ids.filter(id => !removed.has(id));
}

function episodeNextCaptures(episode) {
  const used = new Set(episode.steps.map(step => step.scene_id));
  const last = list("scenes").find(scene => scene.id === episode.steps.at(-1).scene_id);
  return episodeSources().filter(scene => scene.shared_frame_id === episode.shared_frame_id &&
    !used.has(scene.id) && (!last || scene.created_at >= last.created_at));
}

function episodePage() {
  const episode = currentEpisode();
  const newButton = button("New episode", "new-episode", "primary", "", S.busy || !episodeSources().length);
  if (!episode) {
    return `<section class="panel"><h2>Start a retrieval episode</h2>
      <p class="muted mt mb">Save an initial raw capture in Capture &amp; merge. It establishes the camera views and object IDs for the episode.</p>${newButton}</section>`;
  }
  const latest = episode.steps.at(-1);
  const remaining = episodeRemaining(episode);
  const nextCaptures = episodeNextCaptures(episode);
  const job = list("jobs").find(j => j.action === "episode-masks" &&
    j.payload.episode_id === episode.id && j.payload.scene_id === latest.scene_id);
  const selected = remaining.includes(job?.payload.object_id) ? job.payload.object_id : "";
  const hasSteps = episode.steps.length > 1;
  const idOptions = '<option value="">Choose an ID</option>' + options(remaining.map(id => [id, `ID ${id}`]), selected);
  const rows = episode.steps.map((step, index) => {
    const scene = list("scenes").find(scene => scene.id === step.scene_id);
    const label = index === 0 ? "Initial capture" : `After removing ID ${step.removed_id}`;
    const masks = step.available_ids.length ? `Masks: ${step.available_ids.map(id => `ID ${id}`).join(", ")}` : "No saved masks";
    return `<div class="history-row"><span><strong>${esc(scene?.name || step.scene_id)}</strong>
      <small>${label} · ${date(scene?.created_at)} · ${masks}</small></span>
      ${button("Image overlays", "episode-open-overlays", "secondary small", `data-id="${esc(step.scene_id)}"`)}</div>`;
  }).join("");
  const update = job?.status === "complete" ? job.result : null;
  const report = update ? `<div class="soft-note mt">
    <strong>ID ${update.object_id} updated in ${update.updated.length} of ${update.updated.length + update.skipped.length} views</strong>
    ${update.updated.map(view => `<p>${esc(camera(view.camera_id)?.name || view.camera_id)} · ${view.pixels.toLocaleString()} mask pixels</p>`).join("")}
    ${update.skipped.map(view => `<p>${esc(camera(view.camera_id)?.name || view.camera_id)} · ${esc(view.reason)}</p>`).join("")}
    </div>` : "";
  return `<section class="panel"><div class="section-line">${field("Episode", `<select id="episode-select">${options(list("episodes").map(item => [item.id, item.name]), episode.id)}</select>`)}${newButton}</div>${rows}
    <div class="actions mt">${button("New capture", "new-scene", "secondary", "", S.busy || !remaining.length)}
    ${button("Add post-removal capture", "episode-append", "secondary", "", S.busy || !nextCaptures.length || !remaining.length)}</div>
    <p class="muted mt">${!episode.object_ids.length ? "Annotate the initial capture and save its ID masks." :
      !remaining.length ? "All annotated IDs have been recorded as removed." :
      !nextCaptures.length ? "Save a new raw capture after the next removal, then attach it here." : ""}</p></section>
    <section class="panel"><h2>Point cloud for the next object</h2>
    <div class="form-grid">${field("Object ID", `<select id="episode-object-id">${idOptions}</select>`)}
    ${field("Expand SAM box per side (%)", '<input id="episode-expansion" type="number" min="10" max="100" step="1" value="30">')}</div>
    <div class="actions">${button("Update masks", "episode-refresh-masks", "primary", "", S.busy || !hasSteps || !remaining.length)}
    ${button("Open object cloud in Processing", "episode-process-object", "secondary", "", S.busy || !remaining.length)}</div>
    <p class="muted mt">${hasSteps ? "SAM uses the latest earlier mask on each matching camera. Use this when the remaining objects and cameras stayed in place." :
      "Use the saved masks for the initial capture. Add a post-removal capture to refresh masks."}</p>${report}</section>`;
}
function welcome() {
  return `<section class="welcome"><div><div class="eyebrow mb">WELCOME TO YOUR LAB</div><h2>A shared view of your workspace.</h2><p>Bring up to four Kinect cameras into one coordinate system. Save the setup, capture a scene, and connect it to your robot when you need to.</p>${button("Create your first workspace", "new-workspace", "primary")}</div><div class="welcome-steps"><div><b>01</b><span><strong>Calibrate the cameras</strong><small>One grid. No robot measurements.</small></span></div><div><b>02</b><span><strong>Calibrate the robot frame</strong><small>Ten target positions with one fixed camera.</small></span></div><div><b>03</b><span><strong>Capture and process a scene</strong><small>Align the views, select an object, export robot coordinates.</small></span></div></div></section>`;
}
function checkIsCurrent(report) {
  return (
    report?.shared_frame_id === ws().shared_frame.id &&
    !!report.calibration_ids &&
    Object.entries(report.calibration_ids).every(
      ([id, revision]) =>
        camera(id)?.status === "ready" &&
        camera(id)?.calibration_id === revision,
    )
  );
}
function profileFor(id) {
  return list("calibrations").find((p) => p.id === camera(id)?.calibration_id);
}
function overview() {
  const cameras = Object.values(ws().cameras),
    ready = cameras.filter((c) => c.status === "ready").length,
    confirmed = ws().mounts_confirmed;
  const cards = cameras
    .map((c) => {
      const capture = cap(c.last_capture_id),
        profile = profileFor(c.id),
        isConnected = connected(c.id);
      const status =
        c.status === "ready"
          ? "Calibration saved"
          : c.status === "moved"
            ? "Needs recalibration"
            : "Not calibrated";
      return `<article class="camera-card ${isConnected ? "connected" : ""}" style="--camera:${colors[Number(c.id) - 1]}"><div class="card-heading"><span class="camera-number">0${c.id}</span><h3>${esc(c.name)}</h3>${badge(isConnected ? "USB connected" : "USB disconnected", isConnected ? "good" : "")}</div><div class="snapshot">${capture ? `<img src="${capture.image}" alt="Last capture from ${esc(c.name)}"><span class="image-label">LAST CAPTURE</span>` : "<span>▣</span><small>No capture yet</small>"}</div><div class="camera-details"><strong>${status}</strong>${profile ? `<span>RMS ${mm(profile.report.fit_rms_m)} mm</span>` : badge("Setup needed", "warn")}</div>${sensorPicker(c.id)}<div class="actions">${button("Preview", "preview", "secondary", `data-camera="${c.id}"`, S.busy || !isConnected)}${button(c.status === "ready" ? "Recalibrate" : "Calibrate", "camera-calibrate", c.status === "ready" ? "secondary" : "primary", `data-camera="${c.id}"`, S.busy)}${button("···", "camera-details", "secondary", `data-camera="${c.id}"`, S.busy)}</div><div class="capture-age">${esc(S.data.sensor_types?.find((t) => t.id === (c.sensor_type || "kinect_v1"))?.label || "Kinect v1 · Xbox 360")}<br>${capture ? date(capture.created_at) : isConnected ? "Ready for a preview." : "Connect or assign a sensor to take a preview."}</div></article>`;
    })
    .join("");
  return `<div class="overview-layout"><section><div class="section-line"><h2>Your cameras <span class="muted">${cameras.length} slots</span></h2><span class="muted">Multiple USB connections supported</span></div><div class="camera-grid">${cards}</div><div class="stat-strip"><div><small>Shared frame</small><strong>${ready ? `${ready} / ${cameras.length} cameras` : "Not established"}</strong></div><div><small>Latest layout check</small><strong>${list("layout_checks")[0] ? esc(!checkIsCurrent(list("layout_checks")[0]) ? "Check needed" : list("layout_checks")[0].status === "consistent" ? "Cameras agree" : "Review needed") : "Not checked yet"}</strong></div><div><small>Saved scenes</small><strong>${list("scenes").filter((s) => s.status === "complete").length} complete</strong></div></div></section><aside><div class="panel readiness"><div class="eyebrow">WORKSPACE READINESS</div>${readiness(confirmed && ready > 0, "Camera mountings", ready ? (confirmed ? "Confirmed for this visit" : "Confirmation needed") : "Calibrate your first camera")}${readiness(ready === cameras.length, "Shared coordinates", `${ready} of ${cameras.length} cameras calibrated`)}${readiness(ws().robot_current, "Robot frame", ws().robot_current ? "Robot-frame mapping current" : "Use the ten-point Robot frame workflow")}<div class="soft-note">Shared point clouds work independently of the robot. Open Robot frame to complete the ten-point calibration before using current robot coordinates.</div></div><div class="next-step"><div class="eyebrow">YOUR NEXT STEP</div><h3>${ready ? "Ready for a fresh scene?" : "Bring the cameras together"}</h3><p>${ready ? "Return to a saved setup. Check the grid or start capturing your next scene." : "Place the grid, choose its physical X/Y directions, and capture each camera in turn."}</p>${button(ready ? "Check camera layout" : "Set up cameras", "nav", "primary", `data-view="${ready ? "verify" : "setup"}"`)}</div></aside></div>`;
}
function readiness(ready, title, description) {
  return `<div class="readiness-row ${ready ? "ready" : ""}"><span class="check-icon">${ready ? "✓" : "·"}</span><span><strong>${title}</strong><small>${esc(description)}</small></span></div>`;
}
function pickCapture(purpose, roundId = null, sceneId = null) {
  const fits = (c) =>
    c &&
    c.camera_id === S.camera &&
    c.purpose === purpose &&
    (purpose !== "anchor" ||
      (c.application_run_id === S.data.run_id &&
        c.robot_anchor_epoch === ws().robot_anchor_epoch)) &&
    (!roundId || c.round_id === roundId) &&
    (!sceneId || c.scene_id === sceneId);
  const selected = cap(S.captureId),
    value = fits(selected) ? selected : list("captures").find(fits);
  S.captureId = value?.id || null;
  S.editPoint = null;
  S.points = value?.selection_draft || [];
  return value;
}
function stepDone(r, id) {
  if (!r.observations[id]) return false;
  if (r.kind === "verify" || r.reference_camera_id === id) return true;
  const p = list("calibrations").find(
    (p) => p.observation_id === r.observations[id],
  );
  return p?.id === camera(id).calibration_id && camera(id).status === "ready";
}
function gridPage(kind) {
  let r = round();
  if (
    !r ||
    (kind === "verify" ? r.kind !== "verify" : r.kind === "verify") ||
    r.status !== "open" ||
    r.shared_frame_id !== ws().shared_frame.id
  ) {
    r = list("rounds").find(
      (r) =>
        r.status === "open" &&
        r.shared_frame_id === ws().shared_frame.id &&
        (kind === "verify" ? r.kind === "verify" : r.kind !== "verify"),
    );
    S.roundId = r?.id || null;
  }
  if (!r) {
    const existing = Object.values(ws().cameras).some((c) => c.calibration_id),
      checkMode = kind === "verify",
      fullyReady = Object.values(ws().cameras).every((c)=>c.status === "ready");
    let report = checkMode
      ? list("layout_checks").find(
          (c) => c.shared_frame_id === ws().shared_frame.id,
        )
      : null;
    return `${report ? layoutReport(report) : ""}<div class="panel"><div class="eyebrow mb">${checkMode ? "VERIFY SAVED POSITIONS" : fullyReady ? "CAMERA CALIBRATION READY" : existing ? "UPDATE ONE CAMERA" : "FIRST-TIME SETUP"}</div><h2>${checkMode ? "Do the cameras still agree?" : fullyReady ? "Your shared camera frame is ready." : existing ? "Use an unchanged camera as your reference." : "Define your shared coordinate frame."}</h2><p class="muted mt">${checkMode ? "Place the grid where the selected cameras can see it. Capture them one at a time, without moving the paper. The check compares numbered centers and orientation." : fullyReady ? "Keep this calibration, or add optional tennis-ball rounds below. Recalibrate an individual camera only when needed." : existing ? "The paper can be placed somewhere new. Capture it with an unchanged calibrated camera, then the camera you want to calibrate." : "Square 0 defines the origin. Columns follow physical +X and rows follow +Y. Keep the grid stationary until initial setup is finished."}</p><div class="actions mt">${button(checkMode ? "Start layout check" : existing ? "Recalibrate a camera" : "Start camera setup", checkMode ? "start-check" : existing ? "recalibrate-dialog" : "start-setup", "primary", "", S.busy)}${existing && !checkMode ? button("Start a new shared frame", "reset-frame", "secondary", "", S.busy) : ""}</div>${checkMode ? '<div class="soft-note">This checks relative agreement. It cannot detect all cameras moving together or establish robot-axis alignment.</div>' : '<div class="soft-note">Use the same physical square numbering from every viewpoint. Image left/right does not determine the grid axes.</div>'}</div>`;
  }
  if (!r.camera_ids.includes(S.camera)) S.camera = r.camera_ids[0];
  const capture = pickCapture("grid", r.id),
    observationId = r.observations[S.camera],
    profile = list("calibrations").find(
      (p) => p.observation_id === observationId,
    );
  const reference =
    r.kind === "recalibrate" && r.reference_camera_id === S.camera;
  const allDone = r.camera_ids.every((c) => stepDone(r, c));
  return `<div class="task-layout"><aside class="task-steps"><div class="eyebrow">${r.kind === "recalibrate" ? "REFERENCE → MOVED CAMERA" : r.kind === "verify" ? "LAYOUT CHECK" : "INITIAL SETUP"}</div><p>Keep the grid in the same place through this entire round.</p>${r.camera_ids.map((id) => `<button class="step-button ${id === S.camera ? "active" : ""}" data-action="grid-camera" data-camera="${id}"><span>${stepDone(r, id) ? "✓" : id}</span><span><strong>${esc(camera(id).name)}</strong><small>${r.reference_camera_id === id ? "Stationary reference" : stepDone(r, id) ? "Saved" : connected(id) ? "USB connected" : "Connect when prompted"}</small></span></button>`).join("")}<div class="numbering">${Array.from({ length: 9 }, (_, i) => `<span>${i}</span>`).join("")}</div><p>Columns: +X<br>Rows: +Y<br>Square 0: physical origin</p>${button("Leave grid round", "close-round", "secondary small", "", S.busy)}</aside><section class="panel"><div class="section-line"><h2>${esc(camera(S.camera).name)} ${reference ? badge("Reference", "good") : ""}</h2>${badge(connected(S.camera) ? "USB connected" : "Connect this Kinect", connected(S.camera) ? "good" : "warn")}</div><p class="muted mb">${reference ? "Capture the stationary reference first. Its saved calibration will locate this grid in shared coordinates." : "Select this camera’s sensor. Capture, label the physical squares, and review the result."}</p>${sensorPicker(S.camera)}${capture ? selectionPanel(capture, "grid") : `<div class="empty-state"><h2>Ready for a grid capture</h2><p>Connect ${esc(camera(S.camera).name)} by USB. All other cameras can remain powered.</p></div>`}<div class="actions mt">${button(capture ? "Capture again" : "Capture grid", "capture-grid", "secondary", "", S.busy || !connected(S.camera))}${capture ? button(reference ? "Save reference observation" : r.kind === "verify" ? "Save grid observation" : "Validate calibration", "observe-grid", "primary", "", S.busy || S.points.length !== ws().shared_frame.sheet_count * 9) : ""}${capture ? button("Delete capture", "delete-capture", "secondary small", `data-camera="${esc(S.camera)}" data-round-id="${esc(r.id)}"`, S.busy) : ""}${capture ? button("Delete & switch camera", "switch-capture-camera", "secondary small", `data-camera="${esc(S.camera)}" data-round-id="${esc(r.id)}"`, S.busy) : ""}</div>${profile ? calibrationResult(profile) : observationId ? `<div class="notice info mt">${reference ? "Reference observation saved. Select the moved camera for the next capture." : "Grid observation saved."} ${button("Next camera", "next-grid-camera", "secondary small", "", S.busy)}</div>` : ""}${allDone ? `<div class="notice info mt">All selected cameras have completed this round. ${button(r.kind === "verify" ? "Compare camera layout" : "Finish camera setup", r.kind === "verify" ? "verify-layout" : "close-round", "primary small", "", S.busy)}</div>` : ""}</section></div>`;
}
function selectionPanel(capture, mode) {
  S.selectionMode = mode;
  const total = ws().shared_frame.sheet_count * 9;
  const n = S.points.length;
  const [imageW, imageH] = capture.rgb_size || [640, 480];
  return `<div class="image-toolbar"><span class="muted">${date(capture.created_at)} · native RGB selection</span><span class="native-pixel" id="pixel-position">${imageW} × ${imageH}</span></div><div class="image-stage"><canvas id="selection-canvas" width="${imageW}" height="${imageH}" data-native-width="${imageW}" data-native-height="${imageH}" data-image="${capture.image}" aria-label="Select calibration square centers"></canvas></div><div class="image-tools">${button("Undo", "undo", "secondary small", "", S.busy || !n)}${mode === "grid" ? button("Skip square", "skip", "secondary small", "", S.busy || n >= total) : ""}${button("Reset", "reset-points", "secondary small", "", S.busy || !n)}${mode === "grid" ? button("Suggest remaining squares", "suggest-grid", "secondary small", "", S.busy || n%9===1 || n<2) : ""}<span class="spacer"></span>${S.data.demo ? button("Fill demo labels", "demo-labels", "secondary small", "", S.busy) : ""}${button("−", "zoom-out", "secondary small")}${button("＋", "zoom-in", "secondary small")}${button("Fit", "zoom-fit", "secondary small")}</div><label class="check-field"><input id="auto-grid" type="checkbox" ${S.autoGrid?"checked":""}><span>Suggest remaining squares after corner 0 and adjacent square 1 along +X. Click a numbered dot to correct it.</span></label><div class="selection-info" id="selection-instruction">${selectionInstruction(mode)}<small>Wheel zooms · right-drag or Shift + drag pans · U undoes${mode === "grid" ? " · S skips one square per grid" : ""}</small></div>`;
}
function selectionInstruction(mode) {
  const n = S.points.length,
    total = ws().shared_frame.sheet_count * 9;
  if (n === total)
    return `${n} labels complete. Review their physical order, then validate.`;
  return `Select square ${n % 9}${total === 18 ? ` · ${n < 9 ? "lower" : "elevated"} grid` : ""}${n % 9 === 0 ? " — physical min X / min Y" : ""}. (${n} / ${total})`;
}
function calibrationResult(profile) {
  const r = profile.report,
    active = camera(profile.camera_id).calibration_id === profile.id,
    coarse = ['calibration_plane_only','two_target_planes'].includes(r.numerical_validation_domain) && !r.reflection_preferred && Number.isFinite(r.fit_rms_m) && Number.isFinite(r.fit_max_m),
    usable = r.numerical_checks_passed || coarse;
  return `<div class="results">${metric("Fit RMS", mm(r.fit_rms_m) + " mm", r.numerical_checks_passed)}${metric("Maximum error", mm(r.fit_max_m) + " mm", r.numerical_checks_passed)}${metric("Held-out max", mm(r.leave_one_out_max_m) + " mm", r.numerical_checks_passed)}</div>${active ? `<div class="notice info">Calibration saved into the existing shared frame. ${button("Next camera", "next-grid-camera", "secondary small", "", S.busy)}</div>` : `<div class="notice ${r.numerical_checks_passed ? "info" : ""}">${r.numerical_checks_passed ? "Numerical checks passed. Save this camera profile to use it." : coarse ? "Grid errors exceed the quality target. You can save this rough initialization and refine it with the optional tennis-ball rounds." : "This fit needs review. Check physical numbering, spacing, depth, and reference stability."}</div><div class="actions">${button("Save camera calibration", "activate", "primary", `data-id="${profile.id}"`, S.busy || !usable)}${!r.numerical_checks_passed && !coarse ? button("Use preliminary fit…", "activate-preliminary", "secondary", `data-id="${profile.id}"`, S.busy || r.reflection_preferred || r.fit_rms_m > 0.015) : ""}</div>`}<details><summary>Calibration details and geometry warnings</summary><pre class="calibration-details">${esc(JSON.stringify(r, null, 2))}</pre></details>`;
}
function metric(label, value, good = true) {
  return `<div class="metric ${good ? "good" : "warn"}"><small>${label}</small><strong>${value}</strong></div>`;
}
function layoutReport(report) {
  return `${!checkIsCurrent(report) ? '<div class="notice">Camera settings have changed since this report. Run a new layout check for the current setup.</div>' : ""}<div class="panel mb"><div class="section-line"><h2>${report.status === "consistent" ? "The cameras agree on this grid" : "Review camera agreement"}</h2>${badge(date(report.created_at), report.status === "consistent" ? "good" : "warn")}</div><table class="table"><thead><tr><th>Camera pair</th><th>RMS</th><th>Maximum</th><th>Angle</th><th>Result</th></tr></thead><tbody>${report.pairs.map((p) => `<tr><td>${esc(camera(p.camera_a).name)} ↔ ${esc(camera(p.camera_b).name)}</td><td>${mm(p.rms_m)} mm</td><td>${mm(p.max_m)} mm</td><td>${p.rotation_deg.toFixed(2)}°</td><td>${badge(p.consistent ? "Agrees" : "Review", p.consistent ? "good" : "warn")}</td></tr>`).join("")}</tbody></table><div class="soft-note">${report.suspect_cameras.length ? `Possible outlier: ${report.suspect_cameras.map((c) => esc(camera(c).name)).join(", ")}. Confirm a stationary reference before recalibrating. ` : report.ambiguous ? "The comparison cannot identify a reliable reference automatically. " : ""}${esc(report.note)}</div></div>`;
}
function currentScene() {
  return list("scenes").find((s) => s.id === S.sceneId) || list("scenes")[0];
}
function scenePage() {
  const scene = currentScene();
  if (!scene)
    return `<div class="panel"><h2>Your next scene starts here.</h2><p class="muted mt">Choose the cameras to include. Capture each selected camera in turn, then merge in shared coordinates. You can leave multiple sensors connected.</p><div class="actions mt">${button("Start a scene capture", "new-scene", "primary", "", S.busy)}</div></div>`;
  S.sceneId = scene.id;
  if (!scene.camera_ids.includes(S.camera)) S.camera = scene.camera_ids[0];
  const pixelSize = cap(scene.captures[S.camera])?.rgb_size ||
    S.data.sensor_types?.find((t) => t.id === camera(S.camera).sensor_type)
      ?.color_size || [640, 480];
  const complete = scene.status === "complete",
    captured = scene.captures[S.camera] ? cap(scene.captures[S.camera]) : null,
    locked = S.busy || autoCapture.running;
  let result =
    S.resultKind === "export"
      ? list("exports").find(
          (e) => e.id === S.resultId && e.scene_id === scene.id,
        )
      : null;
  result = result || scene;
  return `<div class="section-line"><div class="actions"><h2>${esc(scene.name)}</h2>${badge(complete ? "Saved scene" : "Collecting views", complete ? "good" : "warn")}</div><div class="actions"><select id="scene-select" aria-label="Capture session" ${autoCapture.running ? "disabled" : ""}>${options(
    list("scenes").map((s) => [s.id, s.name + " · " + date(s.created_at)]),
    scene.id,
  )}</select>${button("New scene", "new-scene", "secondary small", "", locked)}</div></div><div class="task-layout"><aside class="task-steps"><div class="eyebrow">SCENE VIEWS</div><p>${Object.keys(scene.captures).length} / ${scene.camera_ids.length} captured</p>${scene.camera_ids.map((id) => {
    const failed = autoCaptureFailed(id, scene),
      capturing = autoCapture.running && autoCapture.current === id && !scene.captures[id];
    return `<button class="step-button ${id === S.camera ? "active" : ""} ${failed ? "failed" : ""}" data-action="scene-camera" data-camera="${id}" ${autoCapture.running ? "disabled" : ""}><span>${failed ? "!" : scene.captures[id] ? "✓" : id}</span><span><strong>${esc(camera(id).name)}</strong><small>${failed ? "Capture failed · retry this view" : capturing ? "Capturing now…" : scene.captures[id] ? "Capture saved" : connected(id) ? "USB connected" : "Connect this camera"}</small></span></button>`;
  }).join("")}<div class="soft-note">Use these same scene objects and camera mountings for every view.</div></aside><section class="panel">${
    complete
      ? `<div class="image-toolbar"><h2>${S.resultKind === "export" && result !== scene ? "Robot coordinates" : "Shared coordinates"}</h2>${badge(scene.synthetic ? "Synthetic scene" : scene.scene_kind === "raw" ? "Raw · no filters" : scene.scene_kind === "processed" ? "Processed revision" : scene.strict ? "Strict checks" : "Preliminary export", scene.synthetic || !scene.strict ? "warn" : "good")}</div><iframe class="scene-viewer" src="${result === scene ? sharedOutput(scene, 'viewer') : artifact(result.viewer)}" title="Interactive point cloud" sandbox="allow-scripts allow-downloads"></iframe><div class="actions">${button("Shared view", "show-shared", "secondary small")}${button("Export robot coordinates", "export-robot", "primary small", "", S.busy || !ws().robot_current)}${list("exports").find((e) => e.scene_id === scene.id) ? button("Latest robot view", "show-robot", "secondary small") : ""}${downloads(result)}${scene.raw_schema_version === 1 ? button("Process point cloud", "process-scene", "primary small", "", S.busy) : button("Reprocess…", "reprocess", "secondary small", "", S.busy)}</div><div class="soft-note">${S.resultKind === "export" && result !== scene ? "Robot output is a separate transformed copy. Shared-coordinate originals are preserved." : "These points use the saved shared camera frame. Use the ten-point Robot frame workflow to export these shared points in robot coordinates."}</div><details><summary>RGB pixel coordinate lookup</summary><div class="form-grid">${field(
          "Source camera",
          `<select id="pixel-camera">${options(
            scene.camera_ids.map((id) => [id, camera(id).name]),
            S.camera,
          )}</select>`,
        )}${field("RGB pixel (u, v)", `<div class="inline-unit"><input id="pixel-u" type="number" min="0" max="${pixelSize[0] - 1}" value="${Math.floor(pixelSize[0] / 2)}"><input id="pixel-v" type="number" min="0" max="${pixelSize[1] - 1}" value="${Math.floor(pixelSize[1] / 2)}"></div>`)}</div>${button("Look up XYZ", "pixel", "secondary small")}<p class="muted mt" id="pixel-output">Returns an accepted source-view point, or reports missing depth.</p></details>`
      : autoCaptureNotice(scene) + `<h2>${esc(camera(S.camera).name)}</h2>${sensorPicker(S.camera, autoCapture.running)}<p class="muted mt mb">${captured ? "This view is saved. Select the next camera, keeping the scene fixed." : "Select this camera’s sensor and keep the scene unchanged."}</p>${captured ? `<img class="mask-overlay" src="${captured.image}" alt="Captured scene">` : '<div class="empty-state">A saved capture will appear here.</div>'}<div class="actions mt">${button(captured ? "Retake this view" : "Capture this view", "capture-scene", "primary", "", locked || !connected(S.camera))}${captured ? button("Delete capture", "delete-capture", "secondary small", `data-camera="${esc(S.camera)}" data-scene-id="${esc(scene.id)}"`, locked) : ""}${captured ? button("Delete & switch camera", "switch-capture-camera", "secondary small", `data-camera="${esc(S.camera)}" data-scene-id="${esc(scene.id)}"`, locked) : ""}${button("Next camera", "next-scene-camera", "secondary", "", locked)}${button(scene.raw_schema_version === 1 ? "Save raw scene" : "Merge captured views (legacy)", "merge-scene", "primary", "", locked || Object.keys(scene.captures).length !== scene.camera_ids.length)}</div>${autoCaptureControls(locked)}`
  }</section></div>`;
}
function downloads(result) {
  if (result.camera_ids && result.shared_frame_id && !result.registration_id) return ["ply", "cloud", "viewer"].map((kind, i) => `<a class="button secondary small" href="${sharedOutput(result, kind, true)}">↓ ${["PLY", "NPZ", "HTML"][i]}</a>`).join("");
  return `${result.ply ? `<a class="button secondary small" href="${artifact(result.ply)}?download=1">↓ PLY</a>` : ""}${result.cloud ? `<a class="button secondary small" href="${artifact(result.cloud)}?download=1">↓ NPZ</a>` : ""}${result.viewer ? `<a class="button secondary small" href="${artifact(result.viewer)}?download=1">↓ HTML</a>` : ""}`;
}
function historyPage() {
  return `<div class="two-column"><section class="panel"><h2>Capture sessions</h2>${
    list("scenes").length
      ? list("scenes")
          .map(
            (s) =>
              `<div class="history-row"><span><strong>${esc(s.name)}</strong><small>${date(s.created_at)} · ${s.camera_ids.length} views · ${esc(s.status)}</small></span><div class="actions">${button(s.status === "complete" ? "Open" : "Continue", "open-scene", "secondary small", `data-id="${s.id}"`, S.busy)}${s.status === "complete" ? downloads(s) : ""}</div></div>`,
          )
          .join("")
      : '<p class="muted mt">Your saved scenes will appear here.</p>'
  }</section><section class="panel"><h2>Camera calibration revisions</h2>${
    list("calibrations").length
      ? list("calibrations")
          .map(
            (p) =>
              `<div class="history-row"><span><strong>${esc(camera(p.camera_id)?.name || "Camera")} ${camera(p.camera_id)?.calibration_id === p.id ? badge("Current", "good") : ""}</strong><small>${date(p.created_at)} · RMS ${mm(p.report.fit_rms_m)} mm</small></span><a class="button secondary small" href="${artifact(p.path)}?download=1">↓ JSON</a></div>`,
          )
          .join("")
      : '<p class="muted mt">Calibration revisions are kept when a camera is recalibrated.</p>'
  }</section></div><section class="panel mt"><h2>Recent operations</h2>${
    list("jobs").length
      ? list("jobs")
          .slice(0, 16)
          .map(
            (j) =>
              `<div class="history-row"><span><strong>${esc(jobTitle(j))}</strong><small>${date(j.created_at)} · ${esc(j.error || j.status)}</small></span>${button("Details", "job-details", "secondary small", `data-id="${j.id}"`)}</div>`,
          )
          .join("")
      : '<p class="muted mt">No operations yet.</p>'
  }</section>`;
}
function diagnosticsPage() {
  const monitor = list("monitors")[0];
  return `<div class="two-column"><section class="panel"><h2>Continuous depth stability</h2><p class="muted mt">Keep one camera connected and stationary, facing a large matte plane at 0.8–4 m. Other depth emitters should be inactive. Monitoring measures drift, not absolute accuracy.</p>${S.data.demo ? '<div class="notice mt">This check requires a real Kinect. Demo cameras do not model thermal behavior.</div>' : ""}${field("Camera", `<select id="monitor-camera">${cameraOptions(S.camera)}</select>`)}<div class="form-grid">${field("Duration (minutes)", '<input id="monitor-minutes" type="number" min="0.1" max="120" step="0.1" value="10">')}${field("Sample interval (seconds)", '<input id="monitor-interval" type="number" min="1" max="600" value="30">')}</div>${field("Native depth ROI: X, Y, width, height", '<input id="monitor-roi" value="288, 208, 64, 64">')}${button("Start stability monitor", "monitor", "primary", "", S.busy || S.data.demo)}${monitor?.plot ? `<img class="diagnostic-image" src="${artifact(monitor.plot)}" alt="Measured depth drift"><a href="${artifact(monitor.report)}?download=1">Download monitor report</a>` : ""}</section><section class="panel"><h2>Coordinate and quality settings</h2><div class="soft-note">Grid center spacing: ${ws().shared_frame.spacing_m.map(mm).join(" × ")} mm<br>Target: ${ws().shared_frame.sheet_count * 9} centers<br>Axes: physical columns +X, rows +Y; ${sharedHandedness()}-handed Z.<br>Camera calibration uses rigid rotation and translation. Robot frame uses ten positions to fit median scale, rotation, and translation.</div><p class="muted mt">Cloud filtering is selected for each scene. Strict mode requires calibration and overlap checks; preliminary outputs retain failure flags.</p><div class="actions mt">${button("Check layout", "nav", "secondary", 'data-view="verify"')}${button("New shared frame…", "reset-frame", "secondary", "", S.busy)}</div><details><summary>Workspace identifiers and storage</summary><pre class="calibration-details">${esc(JSON.stringify({ workspace: ws().id, shared_frame: ws().shared_frame.id, synthetic: ws().synthetic }, null, 2))}</pre></details><p class="muted">A new shared frame invalidates its camera and robot registrations. Use it when no unchanged reference camera remains.</p></section></div>`;
}
function objectsPage() {
  const scenes = list("scenes").filter((s) => s.status === "complete"),
    review =
      list("mask_reviews").find((r) => r.id === S.reviewId) ||
      list("mask_reviews")[0];
  if (review) {
    S.reviewId = review.id;
    S.maskIndex = Math.min(S.maskIndex, review.views.length - 1);
  }
  const result = list("extractions").find((e) => e.review_id === review?.id),
    view = review?.views[S.maskIndex];
  if (view) S.selectionMode = "box";
  const seg = S.data.segmentation || {},
    segNotice = !S.data.models_available
      ? `<div class="notice">${esc(seg.message || "Optional segmentation packages are not installed. Core capture and calibration are ready. Install requirements-segmentation.txt to generate masks; previously reviewed masks can still be exported.")}</div>`
      : "";
  return `${segNotice}<div class="two-column"><section class="panel"><h2>Choose a saved scene and object</h2>${field(
    "Scene",
    `<select id="object-scene">${options(
      scenes.map((s) => [s.id, s.name]),
      S.sceneId,
    )}</select>`,
  )}${field(
    "Object prompt",
    `<input id="object-prompt" list="object-suggestions" placeholder="e.g. red toy car, blue mug" autocomplete="off" value="${esc(review?.spec?.name || "")}"><datalist id="object-suggestions">${S.data.objects.map((o) => `<option value="${esc(o.id)}">${esc(o.name)}</option>`).join("")}</datalist>`,
  )}${field("Seed inset (RGB pixels)", '<input id="object-inset" type="number" min="0" value="1">')}${button("Generate masks", "prepare-masks", "primary", "", S.busy || !scenes.length || !S.data.models_available)}<p class="muted mt">Type any free-text object description; catalog entries are suggestions only.</p><details><summary>Reuse an existing mask review</summary><select id="review-select">${options(
    list("mask_reviews").map((r) => [
      r.id,
      r.spec.name + " · " + date(r.created_at),
    ]),
    S.reviewId,
  )}</select></details>${result ? `<div class="soft-note">Object export: ${esc(result.status)}<br>Points are an exact subset of the selected source scene.</div><div class="actions mt">${downloads(result)}${result.cloud ? button("Export object to robot", "export-object", "secondary small", `data-id="${result.id}"`, S.busy || !ws().robot_current) : ""}</div>${list("object_exports").find((e) => e.extraction_id === result.id) ? downloads(list("object_exports").find((e) => e.extraction_id === result.id)) : ""}${result.viewer ? `<iframe class="scene-viewer" src="${artifact(result.viewer)}" title="Extracted object" sandbox="allow-scripts allow-downloads"></iframe>` : ""}` : ""}</section><section class="panel"><h2>Review every source view</h2>${view ? `<p class="muted mt mb">${esc(review.spec.name)} · ${view.mask_pixels.toLocaleString()} mask pixels</p><div class="mask-thumbs">${review.views.map((v) => `<button class="${v.index === S.maskIndex ? "active" : ""}" data-action="mask-view" data-index="${v.index}">${esc(v.camera)} ${v.status === "pending" ? "" : v.status === "accepted" ? "✓" : "—"}</button>`).join("")}</div><div class="image-stage"><canvas id="selection-canvas" width="${(view.rgb_size || [640, 480])[0]}" height="${(view.rgb_size || [640, 480])[1]}" data-native-width="${(view.rgb_size || [640, 480])[0]}" data-native-height="${(view.rgb_size || [640, 480])[1]}" data-image="${artifact(view.overlay)}?v=${Date.now()}" aria-label="Draw corrected object box"></canvas></div><p class="muted mt">Masks are accepted automatically. Skip or drag a box only when this view is wrong.</p><div class="actions mt">${button("Accept mask", "accept-mask", "primary", "", S.busy)}${button("Skip this view", "skip-mask", "secondary", "", S.busy)}</div><div class="form-grid">${field("Optional expansion radius (cm)", '<input id="object-radius" type="number" min="0" step="0.1" value="0">')}${field("Minimum original seed neighbors", '<input id="object-neighbors" type="number" min="1" value="5">')}</div>${button("Export reviewed object", "finish-extraction", "primary", "", S.busy || review.views.some((v) => v.status === "pending"))}<div class="soft-note">Expansion is a single pass around original measured seed points. It does not fill holes or create new geometry.</div>` : '<div class="empty-state">Generate masks to review their overlays here. Masks are accepted automatically; Skip and box correction stay available as overrides.</div>'}</section></div>`;
}

function modal(title, body, submitText, onSubmit) {
  const d = $("#dialog");
  $("#dialog-title").textContent = title;
  $("#dialog-body").innerHTML = body;
  $("#dialog-submit").textContent = submitText;
  $("#dialog-submit").hidden = !onSubmit;
  $("#dialog-submit").disabled = false;
  $("#dialog-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      $("#dialog-submit").disabled = true;
      await onSubmit(new FormData(e.target));
      d.close();
    } catch (error) {
      toast(error.message, true);
    } finally {
      $("#dialog-submit").disabled = false;
    }
  };
  d.showModal();
}
function checkboxCameras(readyOnly = false) {
  return Object.values(ws().cameras)
    .map(
      (c) =>
        `<label class="check-field"><input type="checkbox" name="cameras" value="${c.id}" ${!readyOnly || c.status === "ready" ? "checked" : ""} ${readyOnly && c.status !== "ready" ? "disabled" : ""}><span>${esc(c.name)}</span></label>`,
    )
    .join("");
}
function newWorkspace() {
  modal(
    "Create a workspace",
    `${field("Workspace name", '<input name="name" required maxlength="120" placeholder="e.g. Delta robot bench" autofocus>')}<div class="form-grid">${field("Camera slots", '<select name="camera_count"><option>4</option><option>3</option><option>2</option><option>1</option></select>')}${field("Target mode", `<select name="sheet_count"><option value="1">One grid · 9 centers</option><option value="2" ${S.data.demo ? "disabled" : ""}>Two grids · 18 centers${S.data.demo ? " · real capture only" : ""}</option></select>`)}${field("Center spacing X (mm)", '<input name="dx" type="number" min="1" step="any" value="57" required>')}${field("Center spacing Y (mm)", '<input name="dy" type="number" min="1" step="any" value="57" required>')}</div><details><summary>Two-sheet displacement, if using 18 centers</summary><p class="muted">Measured second-grid origin minus first-grid origin in shared XYZ (mm). Both grids must be parallel and visible.</p><div class="form-grid">${field("ΔX", '<input name="ox" type="number" step="any" value="0">')}${field("ΔY", '<input name="oy" type="number" step="any" value="215">')}${field("ΔZ", '<input name="oz" type="number" step="any" value="111">')}</div></details>`,
    "Create workspace",
    async (f) => {
      const result = await api("/api/workspaces", {
        name: f.get("name"),
        camera_count: Number(f.get("camera_count")),
        sheet_count: Number(f.get("sheet_count")),
        spacing_mm: [Number(f.get("dx")), Number(f.get("dy"))],
        second_offset_mm: [
          Number(f.get("ox")),
          Number(f.get("oy")),
          Number(f.get("oz")),
        ],
      });
      restore(result.id);
      S.view = "setup";
      await refresh();
    },
  );
}
async function startRound(kind) {
  modal(
    kind === "verify" ? "Check camera agreement" : "Set up shared coordinates",
    `<p class="muted">${kind === "setup" ? "Place the grid and keep it stationary until the selected cameras have been calibrated. Square 0 must be the same physical square in every view." : "Place the grid where these cameras can see it. Keep it fixed while capturing each camera sequentially."}</p>${checkboxCameras(kind === "verify")}${kind === "setup" ? '<label class="check-field"><input name="axes" type="checkbox" required><span>I identified square 0 and physical +X/+Y. The handedness switch determines the shared Z direction.</span></label>' : ""}`,
    "Begin grid round",
    async (f) => {
      const result = await action("round", {
        kind,
        camera_ids: f.getAll("cameras"),
        axes_confirmed: kind === "setup",
      });
      S.roundId = result.id;
      S.camera = result.camera_ids[0];
      S.captureId = null;
      await refresh();
    },
  );
}
function recalibrateDialog(target) {
  modal(
    "Calibrate through a stationary reference",
    `<p class="muted">Place the grid where both cameras can see it. The reference locates its new position; only the target camera calibration changes.</p>${field("Camera to calibrate", `<select name="target">${cameraOptions(target || S.camera)}</select>`)}${field("Unchanged reference camera", `<select name="reference">${cameraOptions(Object.values(ws().cameras).find((c) => c.status === "ready" && c.id !== target)?.id, true)}</select>`)}<label class="check-field"><input type="checkbox" required><span>The reference camera has not moved, and the grid will stay stationary between both captures.</span></label>`,
    "Start recalibration",
    async (f) => {
      const result = await action("round", {
        kind: "recalibrate",
        camera_ids: [f.get("target")],
        reference_camera_id: f.get("reference"),
      });
      S.roundId = result.id;
      S.camera = result.camera_ids[0];
      S.captureId = null;
      S.view = "setup";
      await refresh();
    },
  );
}
function newScene() {
  modal(
    "Start a raw scene capture",
    `${field("Scene name", '<input name="name" required maxlength="120" placeholder="e.g. Manipulation objects" autofocus>')}${checkboxCameras(true)}<div class="soft-note">All native burst frames and the calibration snapshot are preserved. Camera views are combined without quality filtering or voxel reduction. Choose filters and sampling later in Point-cloud processing.</div><label class="check-field"><input name="preliminary" type="checkbox"><span>Allow a preliminary camera calibration with diagnostic failure flags preserved.</span></label>`,
    "Create scene",
    async (f) => {
      const result = await action("scene", {
        name: f.get("name"),
        camera_ids: f.getAll("cameras"),
        quality_profile: "balanced",
        voxel_mm: 3,
        strict: !f.has("preliminary"),
      });
      S.sceneId = result.id;
      S.camera = result.camera_ids[0];
      S.resultKind = "scene";
      S.view = "scene";
      await refresh();
    },
  );
}

async function startJob(name, payload) {
  const result = await api(`/api/workspaces/${S.wid}/jobs`, {
    action: name,
    ...payload,
  });
  return adoptJob(result);
}
function adoptJob(result) {
  S.jobId = result.id;
  S.busy = true;
  renderShell();
  render();
  showJob(result);
  pollJob();
  return result;
}
function jobTitle(job) {
  return (
    {
      capture: "Capturing camera",
      "robot-capture": "Capturing robot target",
      "robot-auto-run": "Auto-running 10-point calibration",
      "robot-measure": "Measuring target disk",
      "robot-fit": "Fitting robot frame",
      "camera-balls-capture": "Capturing ball calibration and suggesting boxes",
      "camera-balls-capture-all": "Capturing & processing all connected Kinects",
      "camera-balls-fit": "Fitting camera poses from all ball rounds",
      "camera-balls-suggest": "Suggesting calibration ball boxes",
      observe: "Validating grid observations",
      verify: "Comparing camera layout",
      anchor: "Measuring shared reference",
      "finish-scene": "Archiving raw scene measurements",
      "export-robot": "Exporting robot coordinates",
      reprocess: "Reprocessing saved scene",
      monitor: "Monitoring depth stability",
      "prepare-masks": "Generating object masks",
      "overlay-sam": "Generating overlay masks with SAM",
      "episode-masks": "Updating episode masks with SAM",
      "correct-box": "Correcting object mask",
      extract: "Exporting reviewed object",
      "export-object": "Exporting robot object coordinates",
    }[job.action] || job.action
  );
}
function showJob(job) {
  $("#job-panel").hidden = false;
  $("#job-title").textContent = jobTitle(job);
  $("#job-message").textContent =
    job.messages.at(-1)?.message || "Starting operation…";
}
async function pollJob() {
  if (polling) return;
  polling = true;
  try {
    while (S.jobId) {
      const job = await api("/api/jobs/" + S.jobId);
      showJob(job);
      if (
        ["complete", "failed", "cancelled", "interrupted"].includes(job.status)
      ) {
        S.jobId = null;
        S.busy = false;
        $("#job-panel").hidden = true;
        await refresh(false);
        if (job.status === "complete") {
          const r = job.result,
            p = job.payload;
          if (job.action === "capture") {
            S.captureId = r.id;
            if (p.purpose === "anchor") {
              S.anchorId = null;
              S.view = "robot_frame";
            }
            if (p.purpose === "scene") S.view = "scene";
          }
          if (job.action === "anchor") {
            S.anchorId = r.id;
            S.robotXYZ = ["", "", ""];
          }
          if (job.action === "finish-scene" || job.action === "reprocess") {
            S.sceneId = r.id;
            S.resultKind = "scene";
            S.view = "scene";
          }
          if (job.action === "export-robot") {
            S.resultId = r.id;
            S.resultKind = "export";
          }
          if (job.action === "verify") {
            await action("close-round", { round_id: p.round_id });
            S.roundId = null;
          }
          if (job.action === "prepare-masks") {
            S.reviewId = r.id;
            S.maskIndex = 0;
            S.view = "objects";
          }
          if (job.action === "capture" && p.purpose === "preview") {
            const c = cap(r.id);
            modal(
              `${camera(r.camera_id).name} preview`,
              `<p class="muted mb"><code>${esc(c.sensor_id)}</code></p><img class="mask-overlay" src="${c.image}" alt="Saved camera preview"><p class="muted mt">${date(c.created_at)} · saved stationary burst</p>`,
              null,
              null,
            );
          }
          toast("Operation complete.");
        } else toast(job.error || "Operation stopped", true);
        await refresh();
        await scan();
        break;
      }
      await new Promise((r) => setTimeout(r, 500));
    }
  } catch (error) {
    toast(error.message, true);
    setTimeout(() => {
      polling = false;
      pollJob();
    }, 2000);
  } finally {
    polling = false;
  }
}
async function savePoints() {
  remember();
  await api(`/api/workspaces/${S.wid}/selection`, {
    capture_id: S.captureId,
    pixels: S.points,
  });
  const c = cap(S.captureId);
  if (c) c.selection_draft = S.points.slice();
  if ($("#selection-instruction"))
    $("#selection-instruction").innerHTML =
      selectionInstruction(S.selectionMode) +
      "<small>Wheel zooms · right-drag or Shift + drag pans · U undoes · S skips one square per grid</small>";
  canvasApi?.draw();
  updateSelectionControls();
}
function updateSelectionControls() {
  if (!ws()) return;
  const n = S.points.length,
    total =
      ws().shared_frame.sheet_count * 9;
  for (const [name, disabled] of [
    ["undo", !n],
    ["reset-points", !n],
    ["suggest-grid", n < 2 || n % 9 === 1],
    [
      "skip",
      n >= total || S.points.slice(Math.floor(n / 9) * 9).includes(null),
    ],
    ["observe-grid", n !== total],
  ]) {
    const b = document.querySelector('[data-action="' + name + '"]');
    if (b) b.disabled = S.busy || selectionBusy || disabled;
  }
}
async function addPoint(pixel) {
  if (S.busy || selectionBusy) return;
  const cid = S.captureId,
    total =
      ws().shared_frame.sheet_count * 9;
  if (S.points.length >= total && S.editPoint === null) {
    toast("All labels are complete. Undo a selection to change it.");
    return;
  }
  selectionBusy = true;
  try {
    const result = await api(`/api/workspaces/${S.wid}/refine`, {
      capture_id: cid,
      pixel,
    });
    if (S.captureId !== cid) return;
    if (
      S.points.some(
        (p,i) => i !== S.editPoint &&
          p && Math.hypot(p[0] - result.pixel[0], p[1] - result.pixel[1]) < 5,
      )
    )
      throw Error("This square has already been selected.");
    const editing = S.editPoint !== null;
    if (editing) { S.points[S.editPoint] = result.pixel; S.editPoint = null; }
    else S.points.push(result.pixel);
    await savePoints();
    if (!editing && S.autoGrid && S.points.length % 9 === 2 && S.points.slice(-2).every(Boolean)) {
      try { await fillGridSuggestions(); }
      catch (error) { toast(error.message+' Manual selection is still available.', true); }
    }
  } finally {
    selectionBusy = false;
    updateSelectionControls();
  }
}

async function fillGridSuggestions() {
  const cid = S.captureId;
  const start = Math.floor((S.points.length - 1) / 9) * 9;
  const anchors = S.points.slice(start, start + 2);
  if (anchors.length !== 2 || anchors.some((p)=>!p)) throw Error('Select corner 0 and adjacent square 1 first.');
  toast('Finding and numbering the remaining grid squares…');
  const result = await api(`/api/workspaces/${S.wid}/grid-suggest`, {capture_id:cid, anchors});
  if (S.captureId !== cid || JSON.stringify(S.points.slice(start,start+2)) !== JSON.stringify(anchors)) return;
  S.points.splice(start, 9, ...result.pixels);
  await savePoints();
  toast('Grid suggested. Review 0→1 along +X and the inward rows along +Y. Click a numbered dot to correct it.');
}

function mountCanvas(canvas) {
  const imageW = Number(canvas.dataset.nativeWidth || canvas.width),
    imageH = Number(canvas.dataset.nativeHeight || canvas.height);
  const context = canvas.getContext("2d"),
    image = new Image();
  let zoom = 1,
    pan = [0, 0],
    drag = null,
    box = null;
  function size() {
    const rect = canvas.getBoundingClientRect(),
      dpr = window.devicePixelRatio || 1;
    if (
      canvas.width !== Math.round(rect.width * dpr) ||
      canvas.height !== Math.round(rect.height * dpr)
    ) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    return {
      w: rect.width,
      h: rect.height,
      dpr,
      k: Math.min(rect.width / imageW, rect.height / imageH) * zoom,
    };
  }
  function nativeAt(event) {
    const rect = canvas.getBoundingClientRect(),
      v = size();
    return [
      (event.clientX - rect.left - (v.w - imageW * v.k) / 2 - pan[0]) / v.k,
      (event.clientY - rect.top - (v.h - imageH * v.k) / 2 - pan[1]) / v.k,
    ];
  }
  function draw() {
    const { w, h, dpr, k } = size(),
      ox = (w - imageW * k) / 2 + pan[0],
      oy = (h - imageH * k) / 2 + pan[1];
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.fillStyle = "#202b28";
    context.fillRect(0, 0, w, h);
    if (image.complete && image.naturalWidth)
      context.drawImage(image, ox, oy, imageW * k, imageH * k);
    if (S.selectionMode !== "box")
      S.points.forEach((p, i) => {
        if (!p) return;
        const x = ox + p[0] * k,
          y = oy + p[1] * k;
        context.beginPath();
        context.arc(x, y, 11, 0, Math.PI * 2);
        context.fillStyle = i === 0 ? "#e8b356" : "#1a8974";
        context.fill();
        context.lineWidth = 2;
        context.strokeStyle = "#fff";
        context.stroke();
        context.fillStyle = "#fff";
        context.font = "bold 11px system-ui";
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.fillText(String(i % 9), x, y + 0.5);
        if (S.editPoint === i) { context.strokeStyle='#ffd86f'; context.beginPath(); context.arc(x,y,16,0,Math.PI*2); context.stroke(); }
      });
    if (box) {
      context.strokeStyle = "#f3c16e";
      context.lineWidth = 2;
      context.strokeRect(
        ox + box[0] * k,
        oy + box[1] * k,
        (box[2] - box[0]) * k,
        (box[3] - box[1]) * k,
      );
    }
  }
  function setZoom(value, event) {
    const native = event ? nativeAt(event) : [320, 240],
      rect = canvas.getBoundingClientRect(),
      x = event ? event.clientX - rect.left : rect.width / 2,
      y = event ? event.clientY - rect.top : rect.height / 2;
    zoom = Math.max(1, Math.min(5, value));
    const { w, h, k } = size();
    pan = [
      x - (w - imageW * k) / 2 - native[0] * k,
      y - (h - imageH * k) / 2 - native[1] * k,
    ];
    if (zoom === 1) pan = [0, 0];
    draw();
  }
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.onwheel = (e) => {
    e.preventDefault();
    setZoom(zoom * Math.exp(-e.deltaY * 0.0015), e);
  };
  canvas.onpointerdown = (e) => {
    if (S.busy || selectionBusy) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {
      x: e.clientX,
      y: e.clientY,
      pan: [...pan],
      start: nativeAt(e),
      panning: e.button !== 0 || e.shiftKey,
    };
  };
  canvas.onpointermove = (e) => {
    const p = nativeAt(e);
    if ($("#pixel-position"))
      $("#pixel-position").textContent =
        `u ${Math.round(p[0])} · v ${Math.round(p[1])}`;
    if (!drag) return;
    if (drag.panning) {
      pan = [
        drag.pan[0] + e.clientX - drag.x,
        drag.pan[1] + e.clientY - drag.y,
      ];
      draw();
    } else if (S.selectionMode === "box") {
      box = [
        Math.max(0, Math.min(drag.start[0], p[0])),
        Math.max(0, Math.min(drag.start[1], p[1])),
        Math.min(imageW, Math.max(drag.start[0], p[0])),
        Math.min(imageH, Math.max(drag.start[1], p[1])),
      ];
      draw();
    }
  };
  canvas.onpointerup = async (e) => {
    const previous = drag;
    drag = null;
    if (!previous || previous.panning) return;
    try {
      if (S.selectionMode === "box") {
        if (box && box[2] - box[0] > 3 && box[3] - box[1] > 3)
          await startJob("correct-box", {
            review_id: S.reviewId,
            index: S.maskIndex,
            box,
          });
        box = null;
      } else if (
        Math.hypot(e.clientX - previous.x, e.clientY - previous.y) < 5
      ) {
        const p = nativeAt(e);
        if (p[0] >= 0 && p[1] >= 0 && p[0] < imageW && p[1] < imageH) {
          const existing = S.points.findIndex((q)=>q && Math.hypot(p[0]-q[0],p[1]-q[1])*size().k < 13);
          if (S.editPoint === null && existing >= 0) {
            S.editPoint = existing; toast(`Correct square ${existing%9}: click its actual black square. Escape cancels.`);
          } else await addPoint(p);
        }
      }
      draw();
    } catch (error) {
      toast(error.message, true);
    }
  };
  canvas.onpointercancel = () => {
    drag = null;
    box = null;
    draw();
  };
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  image.onload = draw;
  image.onerror = () => toast("The saved image could not be loaded.", true);
  image.src = canvas.dataset.image;
  canvasApi = {
    draw,
    zoom: (factor) => setZoom(zoom * factor),
    fit: () => {
      zoom = 1;
      pan = [0, 0];
      draw();
    },
    destroy: () => observer.disconnect(),
  };
  draw();
}
function numbers(ids) {
  return ids.map((id) => {
    const value = $(id)?.value;
    if (value === undefined || value === "")
      throw Error("Enter all measured coordinates.");
    const n = Number(value);
    if (!Number.isFinite(n)) throw Error("Coordinates must be finite numbers.");
    return n;
  });
}
async function captureFor(purpose) {
  if (purpose === "grid" && round()?.application_run_id !== S.data.run_id) {
    modal(
      "Resume this saved grid round?",
      `<p class="muted">Resume only if this paper grid has stayed in exactly the same physical pose since the earlier captures. If it moved, leave the round and calibrate through an unchanged reference camera.</p><label class="check-field"><input type="checkbox" required><span>The grid has remained completely stationary since the first capture in this round.</span></label>`,
      "Resume unchanged grid",
      async () => {
        await action("resume-round", { round_id: S.roundId });
        await refresh();
      },
    );
    return;
  }
  if (
    purpose === "scene" &&
    currentScene()?.application_run_id !== S.data.run_id
  ) {
    modal(
      "Continue the same physical scene?",
      `<p class="muted">Continue only if the objects and camera mountings have not changed since the previous scene captures. Otherwise start a new scene.</p><label class="check-field"><input type="checkbox" required><span>The scene and mountings are unchanged.</span></label>`,
      "Continue this scene",
      async () => {
        await action("resume-scene", { scene_id: S.sceneId });
        await refresh();
      },
    );
    return;
  }
  await startJob("capture", {
    camera_id: S.camera,
    purpose,
    round_id: purpose === "grid" ? S.roundId : null,
    scene_id: purpose === "scene" ? S.sceneId : null,
    stationary_confirmed: true,
    pairs: S.data.demo ? 3 : 12,
  });
}
const cameraName = (id) => camera(id)?.name || String(id);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function autoCaptureFailed(id, scene) {
  const error = autoCapture.error;
  return error && error.camera === id && !scene.captures[id] ? error : null;
}
function autoCaptureControls(locked) {
  const checkbox = `<label class="check-field"><input type="checkbox" id="auto-save-scene" ${autoSaveScene ? "checked" : ""} ${autoCapture.running ? "disabled" : ""}><span>Auto-save raw scene when done</span></label>`;
  return `<div class="actions mt auto-capture-controls">${button("Capture all views", "capture-all-views", "primary", "", locked || autoCapture.running)}${checkbox}${autoCapture.running ? button(autoCapture.cancel ? "Stopping…" : "Stop", "stop-auto-capture", "danger", "", autoCapture.cancel) : ""}</div>`;
}
function autoCaptureNotice(scene) {
  const a = autoCapture;
  if (a.running) {
    const status = a.cancel
      ? `Stopping after ${esc(cameraName(a.current))} finishes…`
      : `Auto-capturing ${esc(cameraName(a.current))} (${a.index} / ${a.total})…`;
    const progress = a.recaptureAll
      ? `All ${a.total} views were already captured, so this run re-captures every view.`
      : `${Object.keys(scene.captures).length} / ${scene.camera_ids.length} views captured.`;
    return `<div class="notice ${a.cancel ? "" : "info"}" role="status" id="auto-capture-status">${status} ${progress} Keep the scene and USB connections unchanged.</div>`;
  }
  const failed = a.error && !scene.captures[a.error.camera] ? a.error : null;
  if (failed)
    return `<div class="notice error" role="alert" id="auto-capture-status">${esc(failed.message)}</div>`;
  return a.message
    ? `<div class="notice info" role="status" id="auto-capture-status">${esc(a.message)}</div>`
    : "";
}
function sceneCaptureBlocker(id) {
  const c = camera(id),
    name = cameraName(id);
  if (!c?.sensor_id)
    return `${name} has no assigned sensor — choose its connected Kinect first.`;
  if (!connected(id))
    return `${name}: assigned Kinect ${c.sensor_id} is not USB connected.`;
  return "";
}
async function submitSceneCaptureJob(cameraId) {
  const payload = {
    action: "capture",
    camera_id: cameraId,
    purpose: "scene",
    round_id: null,
    scene_id: S.sceneId,
    stationary_confirmed: true,
    pairs: S.data.demo ? 3 : 12,
  };
  // The single-slot job queue can report busy for a moment right after a job
  // turns terminal; retry only that message instead of failing the sequence.
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await api(`/api/workspaces/${S.wid}/jobs`, payload);
    } catch (error) {
      if (
        attempt >= 8 ||
        !/Finish or cancel the current operation/.test(error.message)
      )
        throw error;
      await pause(250);
    }
  }
}
async function runSceneCaptureJob(cameraId) {
  const job = await submitSceneCaptureJob(cameraId);
  S.jobId = job.id;
  S.busy = true;
  showJob(job);
  try {
    let current = job;
    while (
      !["complete", "failed", "cancelled", "interrupted"].includes(current.status)
    ) {
      await pause(500);
      current = await api("/api/jobs/" + job.id);
      showJob(current);
    }
    if (current.status === "complete" && current.result)
      S.captureId = current.result.id;
    return current;
  } finally {
    if (S.jobId === job.id) S.jobId = null;
    S.busy = false;
    $("#job-panel").hidden = true;
  }
}
function stopAutoCapture() {
  if (!autoCapture.running) return;
  autoCapture.cancel = true;
  toast(
    "Stopping after the current camera capture finishes. Already captured views are kept.",
  );
  render();
}
async function captureAllSceneViews() {
  if (autoCapture.running) return;
  if (S.busy) throw Error("Wait for the current operation to finish.");
  const scene = currentScene();
  if (!scene) return;
  S.sceneId = scene.id;
  if (scene.status === "complete")
    throw Error("This scene is already saved. Start a new scene to capture it again.");
  if (scene.application_run_id !== S.data.run_id)
    throw Error(
      "The application restarted after these captures began. Use “Capture this view” once to confirm the scene and mountings are unchanged, then run Capture all views.",
    );
  const ids = scene.camera_ids.slice();
  if (!ids.length) throw Error("This scene has no camera views to capture.");
  const missing = ids.filter((id) => !scene.captures[id]);
  const targets = missing.length ? missing : ids.slice(); // all captured → re-capture all
  await scan().catch(() => {});
  const blocked = targets.map((id) => sceneCaptureBlocker(id)).filter(Boolean);
  if (blocked.length)
    throw Error(
      `Cannot capture all views: ${blocked.join(" ")} Connect each Kinect or assign its sensor, then try again.`,
    );
  Object.assign(autoCapture, {
    running: true,
    cancel: false,
    recaptureAll: !missing.length,
    queue: targets,
    index: 0,
    total: targets.length,
    current: null,
    error: null,
    message: "",
  });
  renderShell();
  render();
  let failure = null,
    stopped = false,
    saveAfter = false;
  try {
    for (let i = 0; i < targets.length; i += 1) {
      const id = targets[i];
      if (autoCapture.cancel) {
        stopped = true;
        break;
      }
      autoCapture.index = i + 1;
      autoCapture.current = id;
      S.camera = id;
      S.captureId = null;
      remember();
      render();
      let job;
      try {
        job = await runSceneCaptureJob(id);
      } catch (error) {
        failure = {
          camera: id,
          message: `Auto-capture stopped: ${cameraName(id)} capture failed — ${error.message}`,
        };
        break;
      }
      await refresh();
      if (job.status !== "complete") {
        failure = {
          camera: id,
          message: `Auto-capture stopped: ${cameraName(id)} capture ${
            job.status === "cancelled" ? "was cancelled" : "failed"
          } — ${job.error || job.status}`,
        };
        break;
      }
      if (autoCapture.cancel) {
        stopped = true;
        break;
      }
      if (i < targets.length - 1) await pause(AUTO_CAPTURE_SETTLE_MS);
    }
    if (!failure && !stopped) {
      const current = currentScene();
      if (current && current.camera_ids.every((id) => current.captures[id])) {
        if (autoSaveScene) saveAfter = true;
        else
          autoCapture.message = `All ${current.camera_ids.length} views captured. Review them, then click “Save raw scene”.`;
      } else {
        failure = {
          camera: current?.camera_ids.find((id) => !current.captures[id]) || null,
          message:
            "Auto-capture finished but at least one view is still missing. Check the camera list and retry.",
        };
      }
    }
  } finally {
    autoCapture.running = false;
    autoCapture.current = null;
    if (failure) {
      autoCapture.error = failure;
      autoCapture.message = "";
      toast(failure.message, true);
    } else if (stopped) {
      autoCapture.error = null;
      const current = currentScene(),
        total = current ? current.camera_ids.length : autoCapture.total,
        count = current ? Object.keys(current.captures).length : 0;
      autoCapture.message = `Stopped after ${cameraName(
        autoCapture.queue[Math.max(0, autoCapture.index - 1)],
      )}. ${count} / ${total} views captured; already captured views were kept.`;
    } else if (saveAfter) {
      autoCapture.error = null;
      const count = currentScene()?.camera_ids.length || autoCapture.total;
      autoCapture.message = `All ${count} views captured. Saving raw scene…`;
    }
    renderShell();
    render();
  }
  if (failure || stopped) {
    await refresh().catch(() => {});
    return;
  }
  if (saveAfter) {
    S.view = "scene";
    await startJob("finish-scene", { scene_id: S.sceneId });
    return;
  }
  await refresh().catch(() => {});
}
async function handle(name, element) {
  if (selectionBusy && ['undo','skip','reset-points','demo-labels','observe-grid'].includes(name)) return;
  if (
    autoCapture.running &&
    !["stop-auto-capture", "job-details", "cancel-job", "close-dialog", "check-usb"].includes(name)
  ) {
    toast(
      autoCapture.cancel
        ? "Stopping after the current camera capture finishes."
        : "Auto-capture is running. Wait for it to finish or use Stop.",
    );
    return;
  }
  const id = element.dataset.id,
    c = element.dataset.camera;
  if (name === "nav") {
    if (S.view === "overlays" && element.dataset.view !== "overlays") await overlayEditor?.flush();
    S.view = element.dataset.view === "robot" ? "robot_frame" : element.dataset.view;
    renderShell();
    render();
    return;
  }
  if (name === "new-workspace") {
    newWorkspace();
    return;
  }
  if (name === "delete-workspace") {
    const w = ws();
    modal(
      `Delete workspace "${esc(w.name)}"?`,
      `<p class="muted">This deletes all saved captures, calibrations, and scenes for this workspace.</p>`,
      "Delete",
      async () => {
        const result = await api(`/api/workspaces/${S.wid}/delete`, {}, { keepalive: true });
        const next = result.next_workspace_id || null;
        if (next) {
          restore(next);
        } else {
          S.wid = null;
          localStorage.removeItem("kinect-workspace");
        }
        S.view = "overview";
        await refresh();
        await scan();
        toast("Workspace deleted.");
      },
    );
    return;
  }
  if (name === "close-dialog") {
    $("#dialog").close();
    return;
  }
  if (name === "check-usb") {
    await scan();
    if (S.view === "overview") render();
    return;
  }
  if (!ws()) throw Error("Create or open a workspace first.");
  if (name === "new-episode") {
    modal("Create a retrieval episode",
      field("Episode name", '<input name="name" maxlength="120" required autofocus>') +
      field("Initial capture", `<select name="scene_id" required>${options(episodeSources().map(scene => [scene.id, `${scene.name} · ${date(scene.created_at)}`]), S.sceneId)}</select>`),
      "Create episode", async (form) => {
        const episode = await api(`/api/workspaces/${S.wid}/episodes`, Object.fromEntries(form));
        S.episodeId = episode.id;
        await refresh();
      });
    return;
  }
  if (name === "episode-append") {
    const episode = currentEpisode();
    modal("Add a post-removal capture",
      field("Removed object", `<select name="removed_id" required><option value="">Choose an ID</option>${options(episodeRemaining(episode).map(id => [id, `ID ${id}`]))}</select>`) +
      field("Capture after removal", `<select name="scene_id" required>${options(episodeNextCaptures(episode).map(scene => [scene.id, `${scene.name} · ${date(scene.created_at)}`]))}</select>`),
      "Add capture", async (form) => {
        await api(`/api/workspaces/${S.wid}/episodes/${episode.id}/steps`, {
          scene_id: form.get("scene_id"), removed_id: Number(form.get("removed_id")),
        });
        await refresh();
      });
    return;
  }
  if (name === "episode-open-overlays") {
    S.overlaySceneId = id;
    S.overlayCameraId = null;
    S.view = "overlays";
    renderShell();
    render();
    return;
  }
  if (name === "episode-refresh-masks" || name === "episode-process-object") {
    const episode = currentEpisode(), latest = episode.steps.at(-1);
    const selected = $("#episode-object-id").value;
    if (selected === "") throw Error("Choose the next object ID.");
    const objectId = Number(selected);
    if (name === "episode-refresh-masks") {
      const expansion = $("#episode-expansion");
      if (!expansion.value || !expansion.reportValidity()) return;
      adoptJob(await api(`/api/workspaces/${S.wid}/episodes/${episode.id}/update-masks`, {
        scene_id: latest.scene_id, object_id: objectId, expansion: expansion.valueAsNumber,
      }));
    } else {
      if (!latest.available_ids.includes(objectId)) throw Error("Save or update masks for this ID in the latest capture first.");
      S.processingSceneId = latest.scene_id;
      S.processingObjectId = objectId;
      S.view = "processing";
      renderShell();
      render();
    }
    return;
  }
  if (name === "confirm-mounts") {
    await action(name);
    await refresh();
    return;
  }
  if (name === "preview") {
    S.camera = c;
    await startJob("capture", {
      camera_id: c,
      purpose: "preview",
      pairs: S.data.demo ? 3 : 12,
    });
    return;
  }
  if (name === "camera-calibrate") {
    S.camera = c;
    S.view = "setup";
    if (Object.values(ws().cameras).some((c) => c.calibration_id)) {
      recalibrateDialog(c);
    } else {
      renderShell();
      render();
      if (!round()) await startRound("setup");
    }
    return;
  }
  if (name === "start-setup") {
    await startRound("setup");
    return;
  }
  if (name === "start-check") {
    await startRound("verify");
    return;
  }
  if (name === "recalibrate-dialog") {
    recalibrateDialog(S.camera);
    return;
  }
  if (name === "grid-camera" || name === "scene-camera") {
    S.camera = c;
    S.captureId = null;
    render();
    return;
  }
  if (name === "capture-grid") {
    await captureFor("grid");
    return;
  }
  if (name === "capture-scene") {
    autoCapture.error = null;
    autoCapture.message = "";
    await captureFor("scene");
    return;
  }
  if (name === "capture-all-views") {
    await captureAllSceneViews();
    return;
  }
  if (name === "stop-auto-capture") {
    stopAutoCapture();
    return;
  }
  if (name === "delete-capture" || name === "switch-capture-camera") {
    await action("discard-capture", {
      camera_id: c,
      round_id: element.dataset.roundId || null,
      scene_id: element.dataset.sceneId || null,
      unbind_sensor: name === "switch-capture-camera",
    });
    S.captureId = null;
    S.points = [];
    if (name === "switch-capture-camera") await scan();
    await refresh();
    return;
  }
  if (name === "unbind-sensor") {
    await action("assign-sensor", {
      camera_id: c,
      sensor_id: null,
      replace: true,
    });
    await scan();
    await refresh();
    return;
  }
  if (name === "next-grid-camera") {
    const r = round(),
      next =
        r.camera_ids.find((id) => !stepDone(r, id)) ||
        r.camera_ids[
          (r.camera_ids.indexOf(S.camera) + 1) % r.camera_ids.length
        ];
    S.camera = next;
    S.captureId = null;
    render();
    await scan();
    toast(
      "Select " +
        camera(next).name +
        " for the next capture. Reconnect its USB only if needed.",
    );
    return;
  }
  if (name === "next-scene-camera") {
    const scene = currentScene();
    S.camera =
      scene.camera_ids.find((id) => !scene.captures[id]) ||
      scene.camera_ids[
        (scene.camera_ids.indexOf(S.camera) + 1) % scene.camera_ids.length
      ];
    render();
    await scan();
    return;
  }
  if (name === "suggest-grid") {
    if (selectionBusy) return;
    selectionBusy=true;updateSelectionControls();
    try { await fillGridSuggestions(); } finally { selectionBusy=false;updateSelectionControls(); }
    return;
  }
  if (name === "observe-grid") {
    await startJob("observe", {
      round_id: S.roundId,
      capture_id: S.captureId,
      pixels: S.points,
    });
    return;
  }
  if (name === "activate") {
    await action("activate", { calibration_id: id });
    await refresh();
    return;
  }
  if (name === "activate-preliminary") {
    modal(
      "Use a preliminary calibration?",
      `<div class="notice">This fit did not pass the strict numerical checks. Diagnostic flags will remain attached to its outputs. Reference-camera operations still require a passing calibration.</div><label class="check-field"><input type="checkbox" required><span>Use this proper rigid fit for preliminary work.</span></label>`,
      "Activate preliminary fit",
      async () => {
        await action("activate", {
          calibration_id: id,
          allow_preliminary: true,
        });
        await refresh();
      },
    );
    return;
  }
  if (name === "close-round") {
    await action("close-round", { round_id: S.roundId });
    S.roundId = null;
    S.captureId = null;
    await refresh();
    return;
  }
  if (name === "verify-layout") {
    await startJob("verify", { round_id: S.roundId });
    return;
  }
  if (name === "undo") {
    if (S.busy) return;
    S.editPoint = null;
    S.points.pop();
    await savePoints();
    return;
  }
  if (name === "skip") {
    if (S.busy) return;
    const start = Math.floor(S.points.length / 9) * 9;
    if (S.points.slice(start).includes(null))
      throw Error("Only one skipped square per grid is supported.");
    S.points.push(null);
    await savePoints();
    return;
  }
  if (name === "reset-points") {
    S.editPoint = null;
    S.points = [];
    S.anchorId = null;
    await savePoints();
    return;
  }
  if (name === "demo-labels") {
    const result = await api(`/api/workspaces/${S.wid}/demo-labels`, {
      capture_id: S.captureId,
    });
    S.points = result.pixels;
    await savePoints();
    return;
  }
  if (name === "zoom-in") {
    canvasApi?.zoom(1.25);
    return;
  }
  if (name === "zoom-out") {
    canvasApi?.zoom(0.8);
    return;
  }
  if (name === "zoom-fit") {
    canvasApi?.fit();
    return;
  }
  if (name === "robot-restarted") {
    await action(name);
    await refresh();
    return;
  }
  if (name === "new-scene") {
    newScene();
    return;
  }
  if (name === "merge-scene") {
    await startJob("finish-scene", { scene_id: S.sceneId });
    return;
  }
  if (name === "export-robot") {
    await startJob("export-robot", { scene_id: S.sceneId });
    return;
  }
  if (name === "show-shared") {
    S.resultKind = "scene";
    S.resultId = null;
    render();
    return;
  }
  if (name === "show-robot") {
    const result = list("exports").find((e) => e.scene_id === S.sceneId);
    if (result) {
      S.resultKind = "export";
      S.resultId = result.id;
      render();
    }
    return;
  }
  if (name === "open-scene") {
    S.sceneId = id;
    S.resultKind = "scene";
    S.view = "scene";
    renderShell();
    render();
    return;
  }
  if (name === "process-scene") {
    S.processingSceneId = S.sceneId;
    S.view = "processing";
    renderShell();
    render();
    return;
  }
  if (name === "reprocess") {
    modal(
      "Reprocess the saved captures",
      `<p class="muted">A new scene result will be written. The original capture and processed scene stay available.</p>${field("Cloud filtering", '<select name="quality"><option value="balanced">Balanced</option><option value="conservative">Conservative</option></select>')}${field("Voxel size (mm)", '<input name="voxel" type="number" min="0.1" step="0.1" value="3" required>')}<label class="check-field"><input name="preliminary" type="checkbox"><span>Allow preliminary output with failed overlap flags retained.</span></label>`,
      "Reprocess",
      async (f) =>
        startJob("reprocess", {
          scene_id: S.sceneId,
          quality_profile: f.get("quality"),
          voxel_mm: Number(f.get("voxel")),
          strict: !f.has("preliminary"),
        }),
    );
    return;
  }
  if (name === "pixel") {
    const result = await api(`/api/workspaces/${S.wid}/pixel`, {
      scene_id: S.sceneId,
      export_id: S.resultKind === "export" ? S.resultId : null,
      camera_id: $("#pixel-camera").value,
      pixel: numbers(["#pixel-u", "#pixel-v"]),
    });
    $("#pixel-output").textContent = result.accepted
      ? "XYZ (m): " +
        result.xyz_m.map((v) => v.toFixed(5)).join(", ") +
        " · " +
        (S.resultKind === "export" ? "robot frame" : "shared frame") +
        (result.measurement_kind === "temporal_estimate"
          ? ` · temporal estimate · ${result.temporal_support} supporting frames · ${result.temporal_spread_mm.toFixed(2)} mm sample SD`
          : "")
      : "This RGB pixel has no accepted depth measurement.";
    return;
  }
  if (name === "camera-details") {
    const ca = camera(c),
      p = profileFor(c);
    modal(
      ca.name,
      `<p class="muted">Sensor: <code>${esc(ca.sensor_id || "Not assigned yet")}</code></p>${p ? `<div class="results">${metric("Fit RMS", mm(p.report.fit_rms_m) + " mm", p.report.numerical_checks_passed)}</div><p class="muted">Saved ${date(p.created_at)}</p>` : ""}${field("Camera name", `<input name="name" value="${esc(ca.name)}" maxlength="60" required>`)}${field(
        "Sensor type",
        `<select name="sensor_type">${options(
          (S.data.sensor_types || []).map((t) => [t.id, t.label]),
          ca.sensor_type || "kinect_v1",
        )}</select>`,
        "Changing type clears this slot’s sensor binding and calibration and closes its open grid round. Saved captures and history remain available. Robot registration must be renewed. Replacing the last calibrated camera starts a new shared frame.",
      )}${field("Assigned sensor", `<select name="sensor_id" data-settings-camera="${esc(c)}">${sensorOptions(c, null, true)}</select>`, "Changing or clearing an existing sensor retires this slot’s calibration and mounting. Other camera profiles and saved captures remain available.")}${field(
        "Sensor geometry",
        `<select name="sensor_geometry_id">${options([
          ["", "Factory geometry"],
          ...(S.data.sensor_geometries || []).filter((g) => g.sensor_id === ca.sensor_id).map((g) => [g.id, g.label]),
        ], ca.sensor_geometry_id || "")}</select>`,
        "Validated profiles belong to the assigned physical sensor and are reused across sessions. Changing geometry requires camera recalibration and renewed robot registration.",
      )}<div class="actions mt">${button("Mark mounting as moved", "mark-moved", "danger small", `data-camera="${c}"`)}${p ? `<a class="button secondary small" href="${artifact(p.path)}?download=1">Calibration JSON</a>` : ""}</div>`,
      "Save camera",
      async (f) => {
        await action("configure-camera", {
          camera_id: c,
          sensor_type: f.get("sensor_type"),
        });
        const selected = f.get("sensor_id") || null;
        if (
          selected !==
          (f.get("sensor_type") === ca.sensor_type ? ca.sensor_id : null)
        )
          await action("assign-sensor", {
            camera_id: c,
            sensor_id: selected,
            replace: true,
          });
        let geometryId = f.get("sensor_geometry_id") || null;
        if (geometryId && !(S.data.sensor_geometries || []).some(
          (g) => g.id === geometryId && g.sensor_id === selected,
        )) geometryId = null;
        await action("configure-sensor-geometry", { camera_id: c, profile_id: geometryId });
        await action("rename-camera", { camera_id: c, name: f.get("name") });
        await scan();
        await refresh();
      },
    );
    return;
  }
  if (name === "mark-moved") {
    await action(name, { camera_id: c });
    $("#dialog").close();
    await refresh();
    toast(
      camera(c).name +
        " now needs recalibration. Other camera profiles remain saved.",
    );
    return;
  }
  if (name === "reset-frame") {
    modal(
      "Start a new shared frame?",
      `<div class="notice">Sensor assignments and current capture selections will be cleared. Choose each camera’s sensor again, then recalibrate the cameras and robot registration. Camera names, sensor types, previous captures, and calibration history are preserved.</div>${field("Type NEW SHARED FRAME", '<input name="confirmation" required autocomplete="off">')}`,
      "Start new frame",
      async (f) => {
        await action("reset-frame", { confirmation: f.get("confirmation") });
        S.roundId = null;
        S.captureId = null;
        S.anchorId = null;
        S.view = "setup";
        await refresh();
        await scan();
        toast(
          "New shared frame created. Assign sensors to the camera slots before calibration.",
        );
      },
    );
    return;
  }
  if (name === "monitor") {
    const roi = $("#monitor-roi").value.split(/[ ,]+/).map(Number);
    await startJob("monitor", {
      camera_id: $("#monitor-camera").value,
      minutes: numbers(["#monitor-minutes"])[0],
      interval_seconds: numbers(["#monitor-interval"])[0],
      roi,
    });
    return;
  }
  if (name === "prepare-masks") {
    const prompt = $("#object-prompt").value.trim();
    const catalogItem = S.data.objects.find((o) => o.id === prompt);
    await startJob("prepare-masks", {
      scene_id: $("#object-scene").value,
      object_id: catalogItem ? catalogItem.id : undefined,
      prompt: catalogItem ? undefined : prompt,
    });
    return;
  }
  if (name === "mask-view") {
    S.maskIndex = Number(element.dataset.index);
    render();
    return;
  }
  if (name === "accept-mask" || name === "skip-mask") {
    await action("mask-decision", {
      review_id: S.reviewId,
      index: S.maskIndex,
      decision: name === "accept-mask" ? "accepted" : "skipped",
    });
    await refresh(false);
    const review = list("mask_reviews").find((r) => r.id === S.reviewId);
    const next = review.views.find((v) => v.status === "pending");
    if (next) S.maskIndex = next.index;
    render();
    return;
  }
  if (name === "finish-extraction") {
    await startJob("extract", {
      review_id: S.reviewId,
      radius_cm: numbers(["#object-radius"])[0],
      min_neighbors: numbers(["#object-neighbors"])[0],
      inset: numbers(["#object-inset"])[0],
    });
    return;
  }
  if (name === "export-object") {
    await startJob("export-object", { extraction_id: id });
    return;
  }
  if (name === "job-details") {
    const job = list("jobs").find((j) => j.id === id);
    modal(
      jobTitle(job),
      `<p class="muted">${esc(job.status)} · ${date(job.created_at)}</p><pre class="calibration-details">${esc(job.error || job.messages.map((m) => m.message).join("\n") || "Completed.")}</pre>`,
      null,
      null,
    );
    return;
  }
  if (name === "cancel-job") {
    if (S.jobId) await api("/api/jobs/" + S.jobId + "/cancel", {});
    toast(
      "Cancellation requested. The current numerical step may need to finish first.",
    );
    return;
  }
}
document.addEventListener("click", async (e) => {
  const el = e.target.closest("[data-action]");
  if (!el || el.disabled) return;
  e.preventDefault();
  try {
    await handle(el.dataset.action, el);
  } catch (error) {
    toast(error.message, true);
  }
});
document.addEventListener("change", async (e) => {
  try {
    if (e.target.id === "episode-select") {
      S.episodeId = e.target.value;
      render();
      return;
    }
    if (e.target.id === "auto-grid") { S.autoGrid=e.target.checked; remember(); return; }
    if (e.target.id === "auto-save-scene") { autoSaveScene = e.target.checked; return; }
    if (e.target.id === "shared-handedness") {
      await action("shared-handedness", {handedness: e.target.checked ? "left" : "right"});
      await refresh();
      toast("Shared frame updated. X and Y are unchanged; Z is reversed. Robot coordinates are unchanged.");
      return;
    }
    if (e.target.matches("select[data-sensor-camera]")) {
      if (autoCapture.running) return;
      const id = e.target.dataset.sensorCamera;
      if (!e.target.value) return;
      await action("assign-sensor", {
        camera_id: id,
        sensor_id: e.target.value,
      });
      await refresh();
      await scan();
      toast(`${camera(id).name} assigned. Take a preview to confirm its view.`);
      return;
    }
    if (
      e.target.name === "sensor_type" &&
      $("#dialog select[name=sensor_id]")
    ) {
      const picker = $("#dialog select[name=sensor_id]");
      picker.innerHTML = sensorOptions(
        picker.dataset.settingsCamera,
        e.target.value,
        true,
      );
    }
    if (e.target.id === "workspace-select") {
      if (S.busy || autoCapture.running) throw Error("Wait for the current operation to finish.");
      try {
        await overlayEditor?.flush();
      } catch (error) {
        e.target.value = S.wid;
        throw error;
      }
      remember();
      restore(e.target.value);
      await refresh();
      await scan();
    }
    if (e.target.id === "demo-camera") {
      await api("/api/demo/connect", { camera_id: e.target.value });
      await scan();
      render();
    }
    if (e.target.id === "pixel-camera") {
      const scene = currentScene(),
        id = e.target.value;
      const dimensions = cap(scene.captures[id])?.rgb_size ||
        S.data.sensor_types?.find((t) => t.id === camera(id).sensor_type)
          ?.color_size || [640, 480];
      ["u", "v"].forEach((axis, index) => {
        const input = $("#pixel-" + axis);
        input.max = dimensions[index] - 1;
        input.value = Math.floor(dimensions[index] / 2);
      });
    }
    if (e.target.id === "scene-select") {
      if (autoCapture.running) return;
      S.sceneId = e.target.value;
      S.resultKind = "scene";
      autoCapture.error = null;
      autoCapture.message = "";
      render();
    }
    if (e.target.id === "review-select") {
      S.reviewId = e.target.value;
      S.maskIndex = 0;
      render();
    }
  } catch (error) {
    toast(error.message, true);
  }
});
$('#dialog').addEventListener('close',()=>{
  if (S.usbRenderPending) { S.usbRenderPending=false;render(); }
});
document.addEventListener("keydown", async (e) => {
  if (e.key === "Escape" && S.editPoint !== null) { S.editPoint=null; canvasApi?.draw(); return; }
  if (
    ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) ||
    $("#dialog").open ||
    !$("#selection-canvas") ||
    S.selectionMode === "box"
  )
    return;
  try {
    if (e.key.toLowerCase() === "u") {
      e.preventDefault();
      await handle("undo", document.body);
    }
    if (e.key.toLowerCase() === "s" && S.selectionMode === "grid") {
      e.preventDefault();
      await handle("skip", document.body);
    }
  } catch (error) {
    toast(error.message, true);
  }
});
async function boot() {
  try {
    const initial = await api("/api/state");
    S.data = initial;
    const saved = localStorage.getItem("kinect-workspace");
    const selected =
      initial.workspaces.find((w) => w.id === saved) || initial.workspaces[0];
    if (selected) restore(selected.id);
    await refresh();
    await scan();
    if (S.view === "overview") render();
    const active = list("jobs").find((j) =>
      ["running", "queued"].includes(j.status),
    );
    if (active) {
      S.jobId = active.id;
      pollJob();
    }
    setInterval(() => scan().catch(() => {}), 4000);
  } catch (error) {
    toast(error.message, true);
    $("#content").innerHTML =
      '<div class="empty-state">The local application could not be loaded. Refresh this tab after the server is ready.</div>';
  }
}
boot();
