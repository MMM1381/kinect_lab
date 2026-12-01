"use strict";

// Marker geometry and canvas rendering ported from the standalone overlay tool.
const CHEVRON_DEFS = {
  right: { rgb: "rgb(255,0,0)", defaultPos: [0.92, 0.5] },
  left: { rgb: "rgb(0,200,0)", defaultPos: [0.08, 0.5] },
  front: { rgb: "rgb(0,60,255)", defaultPos: [0.5, 0.93] },
  back: { rgb: "rgb(210,0,210)", defaultPos: [0.5, 0.07] },
};
const CHEVRON_OUTLINE = "rgb(18,18,18)";
// The unrotated chevron points right, with its tip at the origin.
const CHEVRON_SIZE_SCALE = 2.4;
const CHEVRON_POLY = [[0, 0], [-18, -13], [-9.9, 0], [-18, 13]].map(
  ([x, y]) => [x * CHEVRON_SIZE_SCALE, y * CHEVRON_SIZE_SCALE]
);
// The SVG viewBox is sized to the scaled polygon.
const CHEVRON_PAD = 2;
const CHEVRON_XS = CHEVRON_POLY.map((p) => p[0]);
const CHEVRON_YS = CHEVRON_POLY.map((p) => p[1]);
const CHEVRON_MINX = Math.min(...CHEVRON_XS), CHEVRON_MAXX = Math.max(...CHEVRON_XS);
const CHEVRON_MINY = Math.min(...CHEVRON_YS), CHEVRON_MAXY = Math.max(...CHEVRON_YS);
const CHEVRON_BOX_W = (CHEVRON_MAXX - CHEVRON_MINX) + CHEVRON_PAD * 2;
const CHEVRON_BOX_H = (CHEVRON_MAXY - CHEVRON_MINY) + CHEVRON_PAD * 2;
const CHEVRON_OFFSET_X = -CHEVRON_MINX + CHEVRON_PAD; // tip's x within the box
const CHEVRON_OFFSET_Y = -CHEVRON_MINY + CHEVRON_PAD; // tip's y within the box

// Both preview and export scale marker sizes from the legacy reference width.
const REFERENCE_WIDTH = 1024;

function mountOverlayEditor(root, { workspaceId, scenes, sceneId, cameraId, api, artifact, onJob, onSelection }) {
  /** Rotation in degrees toward the target, accounting for the image's aspect ratio. */
  function chevronRotation(x, y) {
    const dx = (state.target.x - x) * naturalSize.w;
    const dy = (state.target.y - y) * naturalSize.h;
    return direction(dx, dy);
  }

  function direction(dx, dy) {
    if (Math.abs(dx) < 1e-6 && Math.abs(dy) < 1e-6) return 0;
    return (Math.atan2(dy, dx) * 180) / Math.PI;
  }

  function emptyState() {
    return {
      ids: [],
      boxes: [],
      export_crop: null,
      export_scale: 1,
      target: { x: 0.5, y: 0.5 },
      chevrons: Object.fromEntries(Object.entries(CHEVRON_DEFS).map(([name, { defaultPos: [x, y] }]) =>
        [name, { x, y, enabled: true }],
      )),
    };
  }

  function deepClone(o) { return JSON.parse(JSON.stringify(o)); }

  root.append(document.getElementById("overlay-editor-template").content.cloneNode(true));
  const find = (name) => root.querySelector(`[data-overlay="${name}"]`);
  const capturePicker = find("capture");
  const viewPicker = find("view");
  const photoEl = find("photo");
  const markerLayer = find("markers");
  const countInput = find("count");
  const singleIdInput = find("single-id");
  const stage = find("stage");
  const boxLayer = find("box-layer");
  const maskPreview = find("mask-preview");
  const canvas = find("canvas");
  const status = find("status");
  const listeners = new AbortController();
  const base = `/api/workspaces/${workspaceId}/overlays`;
  let scene = null;
  let views = [];
  let maskColors = [];
  let currentIndex = -1;
  let state = emptyState();
  let history = { past: [], future: [] };
  let selectedMarkerKey = null;
  let naturalSize = { w: 0, h: 0 };
  let autosaveTimer;
  let pendingSave;
  let editVersion = 0;
  let savedVersion = 0;
  let busy = false;
  let drawMode = null;

  const on = (element, event, callback) =>
    element.addEventListener(event, callback, { signal: listeners.signal });
  const viewPath = () => `${base}/${encodeURIComponent(scene)}/${encodeURIComponent(views[currentIndex].camera_id)}`;

  function showStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle("overlay-error", error);
  }

  function updateControls() {
    capturePicker.disabled = busy || scenes.length === 0;
    viewPicker.disabled = busy || views.length === 0;
    find("previous").disabled = busy || currentIndex <= 0;
    find("next").disabled = busy || currentIndex < 0 || currentIndex + 1 >= views.length;
    find("tools").disabled = busy || !naturalSize.w;
    find("save-all").disabled = busy || !naturalSize.w;
    find("save-as").disabled = busy || !naturalSize.w;
    find("segment").disabled = !state.boxes.length;
    const candidate = currentCandidate();
    find("save-masks").disabled = !candidate || Boolean(candidate.empty_boxes.length);
  }

  async function run(operation) {
    if (busy) return;
    busy = true;
    updateControls();
    try {
      await operation();
    } catch (error) {
      capturePicker.value = scene || "";
      viewPicker.value = views[currentIndex]?.camera_id || "";
      showStatus(error.message, true);
    } finally {
      busy = false;
      updateControls();
    }
  }

  function selectCapture(id, preferredCamera) {
    return run(async () => {
      await flush();
      showStatus("Loading saved camera views…");
      const result = await api(`${base}/${encodeURIComponent(id)}`);
      if (listeners.signal.aborted) return;
      scene = result.scene_id;
      capturePicker.value = scene;
      views = result.views;
      maskColors = result.mask_colors;
      find("export-folder").value = (scenes.find(item => item.id === scene)?.name || "episode")
        .trim().replace(/[^a-zA-Z0-9_-]+/g, "-").replace(/^[^a-zA-Z0-9]+/, "").slice(0, 64) || "episode";
      find("export-names").replaceChildren(...views.map(view => {
        const label = document.createElement("label");
        label.className = "field";
        label.textContent = view.name;
        const input = document.createElement("input");
        input.value = view.export_name;
        input.maxLength = 64;
        input.dataset.camera = view.camera_id;
        label.append(input);
        return label;
      }));
      viewPicker.replaceChildren(...views.map(view => new Option(view.name, view.camera_id)));
      await loadView(Math.max(0, views.findIndex(view => view.camera_id === preferredCamera)));
    });
  }

  function go(delta) {
    selectView(currentIndex + delta);
  }

  function selectView(index) {
    if (index < 0 || index >= views.length || (index === currentIndex && naturalSize.w)) return;
    return run(async () => {
      await flush();
      await loadView(index);
    });
  }

  async function loadView(index) {
    currentIndex = index;
    const view = views[index];
    viewPicker.value = view.camera_id;
    onSelection(scene, view.camera_id);
    state = {
      ...emptyState(),
      export_crop: view.suggested_crop,
      export_scale: view.suggested_crop ? 2 : 1,
      ...view.state,
    };
    history = { past: [], future: [] };
    selectedMarkerKey = null;
    editVersion = savedVersion = 0;
    naturalSize = { w: 0, h: 0 };
    stage.hidden = true;
    maskPreview.hidden = true;
    drawMode = null;
    updateDownload(view);
    updateChevronButtons();
    showStatus("Loading RGB image…");
    photoEl.alt = view.name;
    photoEl.src = view.image_url;
    try {
      await photoEl.decode();
    } catch {
      throw Error(`Could not load the saved RGB image for ${view.name}.`);
    }
    if (listeners.signal.aborted) return;
    naturalSize = { w: photoEl.naturalWidth, h: photoEl.naturalHeight };
    stage.hidden = false;
    renderMarkers();
    renderMaskTools();
    showStatus(view.render ? `Saved PNG at ${view.render}` : "");
  }

  function updateDownload(view) {
    const link = find("download");
    link.hidden = !view.render_url;
    if (view.render_url) {
      link.href = view.render_url;
      link.download = `${view.export_name || `camera_${view.camera_id}`}.png`;
    }
  }

  function scheduleAutosave() {
    editVersion++;
    clearTimeout(autosaveTimer);
    autosaveTimer = setTimeout(() => flush().catch(error => showStatus(error.message, true)), 400);
    renderCropControls();
  }

  async function flush() {
    clearTimeout(autosaveTimer);
    while (savedVersion !== editVersion) {
      if (!pendingSave) {
        const version = editVersion;
        const snapshot = deepClone(state);
        const view = views[currentIndex];
        pendingSave = api(`${viewPath()}/state`, snapshot, { keepalive: true })
          .then(() => {
            view.state = snapshot;
            savedVersion = version;
          })
          .finally(() => { pendingSave = null; });
      }
      await pendingSave;
    }
  }

  function saveRender() {
    return run(async () => {
      await flush();
      showStatus("Rendering PNG…");
      const result = await renderCurrentView();
      renderCropControls();
      showStatus(`Saved PNG at ${result.path} · ${result.width} × ${result.height}`);
    });
  }

  async function renderCurrentView() {
    const { export_crop, export_scale } = state;
    const transformed = Boolean(export_crop || export_scale > 1);
    const png = renderPng(transformed);
    const payload = transformed
      ? { overlay_layer: png, export_crop, export_scale }
      : { image_data: png };
    const result = await api(`${viewPath()}/render`, payload);
    const view = views[currentIndex];
    view.render = result.path;
    view.render_url = result.url;
    if (export_crop) view.suggested_crop = [...export_crop];
    updateDownload(view);
    return result;
  }

  function saveAll(toFolder = false) {
    return run(async () => {
      await flush();
      const folder = find("export-folder").value.trim();
      if (!toFolder && !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(folder)) throw Error("Enter an episode folder name using letters, numbers, underscores or hyphens.");
      const names = Object.fromEntries([...find("export-names").querySelectorAll("input")]
        .map(input => [input.dataset.camera, input.value]));
      const url = `${base}/${encodeURIComponent(scene)}`;
      const saved = await api(`${url}/export-names`, { names });
      for (const view of views) view.export_name = saved.names[view.camera_id];
      const original = currentIndex;
      for (let index = 0; index < views.length; index++) {
        if (currentIndex !== index) await loadView(index);
        if (listeners.signal.aborted) return;
        showStatus(`Saving view ${index + 1} of ${views.length}…`);
        await renderCurrentView();
      }
      if (currentIndex !== original) await loadView(original);
      if (toFolder) {
        showStatus("Choose a folder in the desktop dialog…");
        const result = await api(`${url}/export-folder`, {});
        showStatus(result.cancelled ? "Folder save cancelled." : `Saved ${result.files.length} PNGs in ${result.folder}.`);
        return;
      }
      const response = await fetch(`${url}/export-zip?folder=${encodeURIComponent(folder)}`);
      if (!response.ok) throw Error((await response.json()).error);
      const fileUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = fileUrl;
      link.download = `${folder.toLowerCase()}.zip`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(fileUrl), 1000);
      showStatus(`Saved ${views.length} views in ${link.download}.`);
    });
  }

  function matchingBoxes(revision) {
    return revision && JSON.stringify(revision.boxes) === JSON.stringify(state.boxes);
  }

  function currentCandidate() {
    const candidate = views[currentIndex]?.candidate_masks;
    return matchingBoxes(candidate) ? candidate : null;
  }

  function renderMaskTools() {
    const drawingBoxes = drawMode === "masks";
    const saved = views[currentIndex]?.saved_masks;
    const candidate = currentCandidate();
    const episodeMasks = saved?.masks.some(mask => mask.episode_update);
    const preview = candidate || (matchingBoxes(saved) || episodeMasks ? saved : null);
    stage.classList.toggle("overlay-drawing-boxes", Boolean(drawMode));
    find("draw-boxes").setAttribute("aria-pressed", drawingBoxes);
    find("draw-boxes").textContent = drawingBoxes ? "Done drawing boxes" : "Draw boxes";
    maskPreview.hidden = !preview || !find("show-masks").checked;
    if (preview && maskPreview.getAttribute("src") !== preview.preview_url) maskPreview.src = preview.preview_url;
    if (!preview) maskPreview.removeAttribute("src");

    const summary = find("mask-summary");
    if (drawingBoxes) summary.textContent = "Drag a box around each visible object.";
    else if (candidate?.empty_boxes.length) {
      summary.textContent = `SAM returned empty masks for boxes ${candidate.empty_boxes.join(", ")}. Redraw those boxes and generate again.`;
    } else if (candidate) {
      summary.textContent = "Place the center of one ID inside each mask, then save the ID masks.";
    } else if (state.boxes.length) summary.textContent = "Generate SAM masks from these boxes.";
    else summary.textContent = "";

    paintBoxes();
    renderCropControls();
    find("boxes").replaceChildren(...state.boxes.map((_, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button secondary small";
      button.textContent = `Remove box ${index + 1}`;
      button.style.borderColor = maskColors[index % maskColors.length];
      button.addEventListener("click", () => {
        pushHistory();
        state.boxes.splice(index, 1);
        renderMaskTools();
        scheduleAutosave();
      });
      return button;
    }));
    find("saved-masks").replaceChildren(...(saved?.masks || []).map(mask => {
      const link = document.createElement("a");
      link.className = "button secondary small";
      link.href = mask.url;
      link.download = `camera_${saved.camera_id}_id_${mask.object_id}.png`;
      link.textContent = `Download ID ${mask.object_id} mask`;
      return link;
    }));
    updateControls();
  }

  function paintBoxes() {
    const { w, h } = naturalSize;
    boxLayer.replaceChildren(...state.boxes.map((box, index) => {
      const element = document.createElement("div");
      element.className = "overlay-box";
      element.style.setProperty("--box-color", maskColors[index % maskColors.length]);
      element.textContent = index + 1;
      positionBox(element, box, w, h);
      return element;
    }));
    if (state.export_crop) {
      const element = document.createElement("div");
      element.className = "overlay-box overlay-export-crop";
      positionBox(element, state.export_crop, w, h);
      boxLayer.appendChild(element);
    }
  }

  function exportBounds() {
    return state.export_crop || [0, 0, naturalSize.w, naturalSize.h];
  }

  function outsideCrop(marker, [x0, y0, x1, y1]) {
    const x = marker.x * naturalSize.w, y = marker.y * naturalSize.h;
    return x < x0 || x >= x1 || y < y0 || y >= y1;
  }

  function renderCropControls() {
    const drawing = drawMode === "crop";
    const button = find("draw-crop");
    button.setAttribute("aria-pressed", drawing);
    button.textContent = drawing ? "Cancel crop drawing" : "Draw export crop";
    find("clear-crop").disabled = !state.export_crop;
    const suggestion = views[currentIndex]?.suggested_crop;
    find("use-crop").hidden = !suggestion || JSON.stringify(suggestion) === JSON.stringify(state.export_crop);
    find("export-scale").value = String(state.export_scale);
    const [x0, y0, x1, y1] = exportBounds();
    const dimensions = `${(x1 - x0) * state.export_scale} × ${(y1 - y0) * state.export_scale} px`;
    const excluded = state.export_crop ? state.ids.filter(marker => outsideCrop(marker, state.export_crop)) : [];
    find("crop-summary").textContent = drawing
      ? "Drag around the part of the image to include in the PNG."
      : `PNG export: ${dimensions} (${state.export_crop ? "cropped" : "full frame"}).` +
        (excluded.length ? ` IDs outside the crop: ${excluded.map(marker => marker.id).join(", ")}.` : "");
  }

  function setCrop(crop) {
    pushHistory();
    if (crop && !state.export_crop && state.export_scale === 1) state.export_scale = 2;
    state.export_crop = crop;
    drawMode = null;
    renderMaskTools();
    scheduleAutosave();
  }

  function positionBox(element, [x0, y0, x1, y1], w, h) {
    element.style.left = `${100 * x0 / w}%`;
    element.style.top = `${100 * y0 / h}%`;
    element.style.width = `${100 * (x1 - x0) / w}%`;
    element.style.height = `${100 * (y1 - y0) / h}%`;
  }

  function drawBox(event) {
    if (busy || !drawMode || !event.isPrimary || event.button !== 0) return;
    const cropping = drawMode === "crop";
    if (!cropping && state.boxes.length >= 32) {
      showStatus("Use at most 32 boxes per camera.", true);
      return;
    }
    const { w, h } = naturalSize;
    const position = (ev) => {
      const rect = photoEl.getBoundingClientRect();
      return [
        Math.round(w * Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width))),
        Math.round(h * Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height))),
      ];
    };
    const [startX, startY] = position(event);
    const bounds = (ev) => {
      const [x, y] = position(ev);
      return [Math.min(x, startX), Math.min(y, startY), Math.max(x, startX), Math.max(y, startY)];
    };
    const draft = document.createElement("div");
    draft.className = cropping ? "overlay-box overlay-export-crop" : "overlay-box";
    boxLayer.appendChild(draft);
    boxLayer.setPointerCapture(event.pointerId);
    const move = (ev) => positionBox(draft, bounds(ev), w, h);
    const finish = (ev) => {
      const box = bounds(ev);
      if (box[2] - box[0] < 4 || box[3] - box[1] < 4) {
        showStatus(cropping ? "Draw a larger export crop." : "Drag a box around the complete visible object.", true);
        return;
      }
      if (cropping) {
        showStatus("");
        setCrop(box);
        return;
      }
      pushHistory();
      state.boxes.push(box);
      showStatus("");
      renderMaskTools();
      scheduleAutosave();
    };
    boxLayer.addEventListener("pointermove", move);
    boxLayer.addEventListener("pointerup", finish, { once: true });
    boxLayer.addEventListener("lostpointercapture", () => {
      draft.remove();
      boxLayer.removeEventListener("pointermove", move);
      boxLayer.removeEventListener("pointerup", finish);
    }, { once: true });
    event.preventDefault();
  }

  function generateMasks() {
    return run(async () => {
      await flush();
      drawMode = null;
      renderMaskTools();
      showStatus("Generating masks from the drawn boxes…");
      const submitted = await api(`${viewPath()}/segment`, {});
      onJob(submitted);
      while (!listeners.signal.aborted) {
        const job = await api(`/api/jobs/${submitted.id}`);
        if (listeners.signal.aborted) return;
        if (job.status === "complete") {
          const result = job.result;
          views[currentIndex].candidate_masks = {
            ...result, job_id: job.id, preview_url: artifact(result.preview),
          };
          find("show-masks").checked = true;
          showStatus("");
          renderMaskTools();
          return;
        }
        if (["failed", "cancelled", "interrupted"].includes(job.status)) {
          throw Error(job.error || "SAM mask generation stopped.");
        }
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    });
  }

  function saveMasks() {
    return run(async () => {
      await flush();
      const result = await api(`${viewPath()}/masks`, { job_id: currentCandidate().job_id });
      views[currentIndex].saved_masks = result;
      renderMaskTools();
      showStatus(`Saved masks for ${result.masks.map(mask => `ID ${mask.object_id}`).join(", ")}.`);
    });
  }

  function renderPng(transformed) {
    const bounds = exportBounds();
    const [x0, y0, x1, y1] = bounds;
    const factor = state.export_scale;
    const w = (x1 - x0) * factor, h = (y1 - y0) * factor;
    if (w * h > 12_000_000) throw Error("Choose a smaller crop or scale. Exports are limited to 12 megapixels.");
    const exportPosition = (marker) => [
      (marker.x * naturalSize.w - x0) * factor,
      (marker.y * naturalSize.h - y0) * factor,
    ];
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!transformed) ctx.drawImage(photoEl, 0, 0, w, h);

    const scale = w / REFERENCE_WIDTH;

    // IDs use a blue rounded box with white bold text.
    for (const obj of state.ids) {
      if (state.export_crop && outsideCrop(obj, bounds)) continue;
      const [cx, cy] = exportPosition(obj);
      const fontSize = 22 * scale;
      ctx.font = `700 ${fontSize}px Consolas, monospace`;
      const label = String(obj.id);
      const metrics = ctx.measureText(label);
      const textW = metrics.width;
      const textH = fontSize;
      const padX = 6 * scale, padY = 5 * scale;
      const boxW = textW + padX * 2;
      const boxH = textH + padY * 2;
      const bx = cx - boxW / 2, by = cy - boxH / 2;

      roundRect(ctx, bx, by, boxW, boxH, 4 * scale);
      ctx.fillStyle = "rgb(0,0,255)";
      ctx.fill();
      ctx.lineWidth = Math.max(1, 1 * scale);
      ctx.strokeStyle = "rgba(255,255,255,0.6)";
      ctx.stroke();

      ctx.fillStyle = "white";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, cx, cy + 1 * scale);
    }

    // Chevrons use a colored arrowhead with a dark outline.
    const [tx, ty] = exportPosition(state.target);
    for (const dir of Object.keys(state.chevrons)) {
      const c = state.chevrons[dir];
      if (!c.enabled) continue;
      const def = CHEVRON_DEFS[dir];
      let [cx, cy] = exportPosition(c);
      if (state.export_crop && outsideCrop(c, bounds)) {
        // Keep directional markers visible when the original image edges are cropped away.
        cx = Math.max(w * 0.08, Math.min(w * 0.92, cx));
        cy = Math.max(h * 0.08, Math.min(h * 0.92, cy));
      }
      const angle = state.export_crop ? direction(tx - cx, ty - cy) : chevronRotation(c.x, c.y);
      drawChevronOnCanvas(ctx, cx, cy, def.rgb, angle, scale);
    }
    return canvas.toDataURL("image/png");
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawChevronOnCanvas(ctx, cx, cy, rgb, rotDeg, scale) {
    const rad = (rotDeg * Math.PI) / 180;
    const cos = Math.cos(rad), sin = Math.sin(rad);
    const pts = CHEVRON_POLY.map(([x, y]) => {
      const sx = x * scale, sy = y * scale;
      return [cx + sx * cos - sy * sin, cy + sx * sin + sy * cos];
    });
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.fillStyle = rgb;
    ctx.fill();
    ctx.lineWidth = Math.max(1, 1 * scale);
    ctx.strokeStyle = CHEVRON_OUTLINE;
    ctx.stroke();
  }

  function pushHistory() {
    history.past.push(deepClone(state));
    if (history.past.length > 200) history.past.shift();
    history.future = [];
  }

  function undo() {
    if (history.past.length === 0) return;
    history.future.push(deepClone(state));
    state = history.past.pop();
    selectedMarkerKey = null;
    renderMarkers();
    renderMaskTools();
    updateChevronButtons();
    scheduleAutosave();
  }

  function redo() {
    if (history.future.length === 0) return;
    history.past.push(deepClone(state));
    state = history.future.pop();
    selectedMarkerKey = null;
    renderMarkers();
    renderMaskTools();
    updateChevronButtons();
    scheduleAutosave();
  }

  // ── ID controls ──────────────────────────────────────────────────────────

  function applyCount() {
    const n = countInput.valueAsNumber;
    if (!countInput.checkValidity() || !Number.isFinite(n)) return;
    pushHistory();
    const existingIds = new Set(state.ids.map((o) => o.id));
    let stackIndex = state.ids.length;
    for (let i = 1; i <= n; i++) {
      if (!existingIds.has(i)) {
        state.ids.push(defaultIdPosition(i, stackIndex));
        stackIndex++;
      }
    }
    renderMarkers();
    scheduleAutosave();
  }

  function addSingleId() {
    const n = singleIdInput.valueAsNumber;
    if (!singleIdInput.checkValidity() || !Number.isFinite(n)) return;
    if (state.ids.some((o) => o.id === n)) return; // already present
    pushHistory();
    state.ids.push(defaultIdPosition(n, state.ids.length));
    renderMarkers();
    scheduleAutosave();
    singleIdInput.value = "";
  }

  function defaultIdPosition(id, stackIndex) {
    // Stack new IDs down the left edge so they don't overlap.
    const y = 0.08 + (stackIndex % 12) * 0.07;
    return { id, x: 0.05, y: Math.min(y, 0.95) };
  }

  function deleteSelected() {
    if (!selectedMarkerKey) return;
    pushHistory();
    if (selectedMarkerKey.startsWith("id:")) {
      const id = parseInt(selectedMarkerKey.slice(3), 10);
      state.ids = state.ids.filter((o) => o.id !== id);
    } else if (selectedMarkerKey.startsWith("chevron:")) {
      const dir = selectedMarkerKey.slice(8);
      state.chevrons[dir].enabled = false;
    }
    selectedMarkerKey = null;
    renderMarkers();
    updateChevronButtons();
    scheduleAutosave();
  }

  // ── Chevron controls ─────────────────────────────────────────────────────

  function toggleChevron(dir) {
    pushHistory();
    state.chevrons[dir].enabled = !state.chevrons[dir].enabled;
    renderMarkers();
    updateChevronButtons();
    scheduleAutosave();
  }

  function updateChevronButtons() {
    root.querySelectorAll(".chevron-toggle").forEach((btn) => {
      const dir = btn.dataset.dir;
      btn.classList.toggle("enabled", state.chevrons[dir].enabled);
      btn.setAttribute("aria-pressed", state.chevrons[dir].enabled);
    });
  }

  // ── Rendering markers (interactive DOM layer) ───────────────────────────

  function renderMarkers() {
    markerLayer.innerHTML = "";
    if (!naturalSize.w) return;

    const displayWidth = photoEl.clientWidth || naturalSize.w;
    const dispScale = displayWidth / REFERENCE_WIDTH;

    for (const obj of state.ids) {
      const el = document.createElement("div");
      el.className = "marker id-marker-wrap";
      el.style.left = `${obj.x * 100}%`;
      el.style.top = `${obj.y * 100}%`;
      el.dataset.key = `id:${obj.id}`;
      if (selectedMarkerKey === el.dataset.key) el.classList.add("selected");
      el.innerHTML = idMarkerHTML(obj.id, dispScale);
      attachDrag(el, (fx, fy) => { obj.x = fx; obj.y = fy; });
      markerLayer.appendChild(el);
    }

    const chevronPreviews = [];
    for (const dir of Object.keys(state.chevrons)) {
      const c = state.chevrons[dir];
      if (!c.enabled) continue;
      const def = CHEVRON_DEFS[dir];
      const el = document.createElement("div");
      el.className = "marker chevron-marker";
      el.style.left = `${c.x * 100}%`;
      el.style.top = `${c.y * 100}%`;
      el.style.transform = `translate(${-CHEVRON_OFFSET_X * dispScale}px, ${-CHEVRON_OFFSET_Y * dispScale}px)`;
      el.dataset.key = `chevron:${dir}`;
      if (selectedMarkerKey === el.dataset.key) el.classList.add("selected");
      el.innerHTML = chevronSVG(def.rgb, chevronTransform(c), dispScale);
      chevronPreviews.push({ group: el.querySelector("g"), position: c });
      attachDrag(el, (fx, fy) => { c.x = fx; c.y = fy; });
      markerLayer.appendChild(el);
    }

    const target = document.createElement("div");
    target.className = "marker overlay-target";
    target.title = "Drag to aim the chevrons";
    target.style.left = `${state.target.x * 100}%`;
    target.style.top = `${state.target.y * 100}%`;
    attachDrag(target, (x, y) => {
      state.target = { x, y };
      for (const { group, position } of chevronPreviews) {
        group.setAttribute("transform", chevronTransform(position));
      }
    });
    markerLayer.appendChild(target);
  }

  // Use the same base font size, padding and corner radius as the PNG render.
  function idMarkerHTML(id, scale) {
    const fontSize = 22 * scale;
    const padX = 6 * scale, padY = 5 * scale;
    const radius = 4 * scale;
    return `<div class="id-marker" style="
      font-size:${fontSize}px;
      padding:${padY}px ${padX}px;
      border-radius:${radius}px;
      border-width:${Math.max(1, scale)}px;
    ">${id}</div>`;
  }

  function chevronTransform(position) {
    return `rotate(${chevronRotation(position.x, position.y)} ${CHEVRON_OFFSET_X} ${CHEVRON_OFFSET_Y})`;
  }

  function chevronSVG(rgb, rotation, scale) {
    const w = CHEVRON_BOX_W * scale, h = CHEVRON_BOX_H * scale;
    const pts = CHEVRON_POLY.map(([x, y]) => `${x + CHEVRON_OFFSET_X},${y + CHEVRON_OFFSET_Y}`).join(" ");
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${CHEVRON_BOX_W} ${CHEVRON_BOX_H}" style="overflow:visible">
      <g transform="${rotation}">
        <polygon points="${pts}" fill="${rgb}" stroke="${CHEVRON_OUTLINE}" stroke-width="${Math.max(1, 1.2 * scale)}" />
      </g>
    </svg>`;
  }

  // ── Dragging ─────────────────────────────────────────────────────────────

  function attachDrag(el, onMove) {
    el.addEventListener("pointerdown", (event) => {
      if (busy || !event.isPrimary || event.button !== 0) return;
      markerLayer.querySelector(".selected")?.classList.remove("selected");
      selectedMarkerKey = el.dataset.key || null;
      el.classList.toggle("selected", selectedMarkerKey !== null);
      el.classList.add("dragging");
      el.setPointerCapture(event.pointerId);
      let moved = false;

      const move = (ev) => {
        if (ev.pointerId !== event.pointerId) return;
        if (!moved) {
          pushHistory();
          moved = true;
        }
        const rect = photoEl.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
        const fy = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
        onMove(fx, fy);
        el.style.left = `${fx * 100}%`;
        el.style.top = `${fy * 100}%`;
      };
      el.addEventListener("pointermove", move);
      el.addEventListener("lostpointercapture", () => {
        el.classList.remove("dragging");
        el.removeEventListener("pointermove", move);
        if (moved) {
          // Update the chevron's orientation only after the drag ends.
          renderMarkers();
          scheduleAutosave();
        }
      }, { once: true });
    });
  }

  // deselect when clicking empty area
  markerLayer.addEventListener("pointerdown", (e) => {
    if (e.target === markerLayer) {
      selectedMarkerKey = null;
      renderMarkers();
    }
  });

  // ── Keyboard shortcuts ───────────────────────────────────────────────────

  function onKeyDown(e) {
    if (busy || !naturalSize.w || document.querySelector("dialog[open]")) return;
    if (markerLayer.querySelector(".dragging")) return;
    if (e.target.matches("input, textarea, select, [contenteditable]")) return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
      e.preventDefault();
      redo();
      return;
    }
    if (e.key === "ArrowRight") { e.preventDefault(); go(1); return; }
    if (e.key === "ArrowLeft") { e.preventDefault(); go(-1); return; }
    if (e.key === "Delete" || e.key === "Backspace") {
      if (selectedMarkerKey) { e.preventDefault(); deleteSelected(); }
    }
  }

  on(capturePicker, "change", () => selectCapture(capturePicker.value));
  on(viewPicker, "change", () => selectView(viewPicker.selectedIndex));
  on(find("previous"), "click", () => go(-1));
  on(find("next"), "click", () => go(1));
  on(find("apply"), "click", applyCount);
  on(find("insert"), "click", addSingleId);
  on(countInput, "keydown", event => { if (event.key === "Enter") applyCount(); });
  on(singleIdInput, "keydown", event => { if (event.key === "Enter") addSingleId(); });
  on(find("undo"), "click", undo);
  on(find("redo"), "click", redo);
  on(find("save"), "click", saveRender);
  on(find("save-all"), "click", () => saveAll());
  on(find("save-as"), "click", () => saveAll(true));
  on(find("draw-boxes"), "click", () => {
    drawMode = drawMode === "masks" ? null : "masks";
    renderMaskTools();
  });
  on(find("draw-crop"), "click", () => {
    drawMode = drawMode === "crop" ? null : "crop";
    renderMaskTools();
  });
  on(find("clear-crop"), "click", () => setCrop(null));
  on(find("use-crop"), "click", () => setCrop([...views[currentIndex].suggested_crop]));
  on(find("export-scale"), "change", (event) => {
    pushHistory();
    state.export_scale = Number(event.target.value);
    scheduleAutosave();
  });
  on(find("segment"), "click", generateMasks);
  on(find("save-masks"), "click", saveMasks);
  on(find("show-masks"), "change", renderMaskTools);
  on(boxLayer, "pointerdown", drawBox);
  for (const toggle of root.querySelectorAll(".chevron-toggle")) {
    on(toggle, "click", () => toggleChevron(toggle.dataset.dir));
  }
  on(document, "keydown", onKeyDown);
  on(window, "pagehide", () => { flush().catch(() => {}); });
  const resize = new ResizeObserver(() => {
    if (!markerLayer.querySelector(".dragging")) renderMarkers();
  });
  resize.observe(photoEl);

  capturePicker.replaceChildren(...scenes.map(item => new Option(item.label, item.id)));
  const preferred = scenes.find(item => item.id === sceneId) || scenes[0];
  if (preferred) {
    capturePicker.value = preferred.id;
    selectCapture(preferred.id, preferred.id === sceneId ? cameraId : null);
  } else {
    capturePicker.add(new Option("No saved captures", ""));
    showStatus("Save a scene in Capture & merge to edit its RGB views.");
    updateControls();
  }
  return {
    workspaceId,
    flush,
    destroy() {
      listeners.abort();
      resize.disconnect();
      flush().catch(() => {});
    },
  };
}
