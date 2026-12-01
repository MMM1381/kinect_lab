"use strict";
window.ProcessingEditor = class ProcessingEditor {
  static cache = new Map();
  constructor(root, options) {
    this.root = root;
    this.options = options;
    this.api = options.api;
    this.alive = true;
    this.sequence = 0;
    this.previewId = null;
    this.applied = null;
    this.appliedObjectId = null;
    this.timer = null;
    this.promptPending = false;
    this.viewer = null;
    this.saving = false;
    this.presetId = "";
    this.presetBaseline = null;
    this.drawMode = "inspect";
    this.editorId =
      sessionStorage.getItem("pointcloud-editor-id") || crypto.randomUUID();
    sessionStorage.setItem("pointcloud-editor-id", this.editorId);
    this.root.innerHTML =
      '<div class="empty-state">Loading raw captures and processing settings…</div>';
    this.boot().catch((e) => this.fail(e));
  }
  esc(value) {
    return String(value ?? "").replace(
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
  }
  $(selector) {
    return this.root.querySelector(selector);
  }
  endpoint(suffix) {
    return `/api/workspaces/${this.options.workspaceId}/processing${suffix}`;
  }
  async boot() {
    const state = await this.api(
      "/api/state?workspace=" + this.options.workspaceId,
    );
    this.scenes = state.scenes;
    this.sources = state.scenes.filter(
      (s) =>
        s.scene_kind === "raw" &&
        s.status === "complete" &&
        s.raw_schema_version === 1,
    );
    if (!this.alive) return;
    if (!this.sources.length) {
      this.root.innerHTML =
        '<div class="panel"><h2>Capture a raw scene to begin</h2><p class="muted mt">New captures preserve complete bursts and calibration snapshots. After capturing each camera, save the raw scene and open it here. Earlier processed sessions remain available in History.</p></div>';
      return;
    }
    const requested = state.scenes.find((s) => s.id === this.options.sceneId);
    this.itemId =
      requested?.raw_schema_version === 1 && requested.status === "complete"
        ? requested.id
        : this.sources[0].id;
    await this.load(this.itemId);
  }
  async load(itemId) {
    const generation = (this.loadSequence = (this.loadSequence || 0) + 1);
    const config = await this.api(this.endpoint("/" + itemId));
    this.catalog = await this.api("/api/processing/presets");
    if (!this.alive || generation !== this.loadSequence) return;
    if (this.source?.id !== config.source.id) this.lastPacket = null;
    this.source = config.source;
    this.results = config.results;
    this.gridViews = config.grid_views;
    this.gridReference = config.grid_reference_camera_id;
    this.robotReference = config.robot_reference_camera_id;
    this.objectIds = config.object_ids || [];
    this.itemId = itemId;
    const key = this.options.workspaceId + ":" + itemId;
    const cached = ProcessingEditor.cache.get(key);
    this.recipe = this.editableRecipe(cached?.recipe || config.recipe);
    const basisChanged = this.recipe.shared_frame_handedness !== config.recipe.shared_frame_handedness;
    if (basisChanged) {
      this.recipe = await this.api('/api/processing/handedness', {recipe:this.recipe, handedness:config.recipe.shared_frame_handedness});
      if (!this.alive || generation !== this.loadSequence) return;
    }
    if (this.robotReference) this.recipe.steps.multi_ball_alignment.reference_camera_id = this.robotReference;
    this.presetId =
      cached?.presetId ??
      (config.default_preset ? "builtin:" + config.default_preset : "");
    this.presetBaseline =
      cached?.presetBaseline ??
      (config.default_preset ? JSON.stringify(this.recipe) : null);
    if (this.objectIds.includes(this.options.objectId)) {
      this.recipe.steps.object_id = { enabled: true, object_id: this.options.objectId };
    }
    this.options.objectId = null;
    this.pose = cached?.pose;
    if (basisChanged && this.pose) this.pose = {...this.pose, target:this.pose.target.map((v,i)=>i===2?-v:v)};
    this.applied = null;
    this.appliedObjectId = null;
    this.previewId = null;
    this.promptPending = false;
    this.render();
    this.schedule(0);
    this.options.onSource?.(itemId);
  }
  editableRecipe(value) {
    const recipe = structuredClone(value);
    recipe.shared_frame_handedness ||= 'right';
    recipe.steps.plane.axis_sign ??= 1;
    recipe.steps.grid_alignment.enabled = false;
    recipe.steps.sphere_alignment.enabled = false;
    recipe.steps.multi_ball_alignment ||= {
      enabled: false, source_scene_id: null, reference_camera_id: "",
      circumference_mm: 210, boxes: {},
    };
    recipe.steps.multi_ball_alignment = { dino_variant: "tiny", ...recipe.steps.multi_ball_alignment, sam_variant: "b" };
    recipe.steps.object_selection = { enabled: false, prompt: "", dino_variant: "tiny", sam_variant: "b", source_scene_id: null, boxes: {}, ...recipe.steps.object_selection };
    recipe.steps.object_id ||= { enabled: false, object_id: null };
    if (recipe.steps.object_id.enabled && !this.objectIds.includes(recipe.steps.object_id.object_id)) {
      recipe.steps.object_id.object_id = null;
    }
    return recipe;
  }
  sourceOptions() {
    return this.sources
      .map(
        (s) =>
          `<option value="${s.id}" ${s.id === this.source.id ? "selected" : ""}>${this.esc(s.name)} · ${new Date(s.created_at).toLocaleString()}</option>`,
      )
      .join("");
  }
  presetOptions() {
    return (
      '<option value="">Capture draft / custom settings</option><optgroup label="Built-in">' +
      this.catalog.builtins
        .map(
          (p) =>
            `<option value="builtin:${p.id}" ${this.presetId === "builtin:" + p.id ? "selected" : ""}>${this.esc(p.name)}</option>`,
        )
        .join("") +
      '</optgroup><optgroup label="Saved presets">' +
      this.catalog.presets
        .map(
          (p) =>
            `<option value="${p.id}" ${this.presetId === p.id ? "selected" : ""}>${this.esc(p.name)}</option>`,
        )
        .join("") +
      "</optgroup>"
    );
  }
  number(step, key, label, unit = "", min = "", max = "", stride = "any") {
    const value = this.recipe.steps[step][key];
    return `<label class="field">${label}${unit ? ` <span class="muted">(${unit})</span>` : ""}<input type="number" data-step="${step}" data-key="${key}" value="${value}" min="${min}" max="${max}" step="${stride}"></label>`;
  }
  select(step, key, label, choices) {
    return `<label class="field">${label}<select data-step="${step}" data-key="${key}">${choices.map(([id, name]) => `<option value="${id}" ${this.recipe.steps[step][key] === id ? "selected" : ""}>${name}</option>`).join("")}</select></label>`;
  }
  modelControls(step) {
    return `<div class="form-grid">${this.select(step, "dino_variant", "DINO detector", [["tiny", "Tiny"], ["large", "Large · MM Grounding DINO"]])}${this.select(step, "sam_variant", "SAM segmenter", [["b", "ViT-B"], ["h", "ViT-H · larger"]])}</div><small>GPU when memory permits; CPU fallback is automatic. Larger models take longer.</small>`;
  }
  check(step, key, label) {
    return `<label class="check-field"><input type="checkbox" data-step="${step}" data-key="${key}" ${this.recipe.steps[step][key] ? "checked" : ""}><span>${label}</span></label>`;
  }
  step(id, title, description, body) {
    const enabled = this.recipe.steps[id].enabled;
    const unavailable =
      ["grid_alignment", "sphere_alignment", "multi_ball_alignment"].includes(id) &&
      this.gridViews.length < 2;
    return `<details class="processing-step ${enabled ? "enabled" : ""}" ${enabled || ["temporal_fusion", "multi_ball_alignment", "color", "polygon", "upsample"].includes(id) ? "open" : ""}><summary><input type="checkbox" aria-label="Enable ${title}" ${unavailable ? "disabled" : ""} data-step="${id}" data-key="enabled" ${enabled ? "checked" : ""}><span>${title}</span><span class="step-state">${enabled ? "On" : "Off"}</span></summary><div class="processing-step-body"><p>${description}</p>${body}</div></details>`;
  }
  controls() {
    const n = (...args) => this.number(...args),
      s = (...args) => this.select(...args),
      c = (...args) => this.check(...args);
    const normalLabel = (axis) => (this.recipe.steps.plane.axis===axis && this.recipe.steps.plane.axis_sign===-1 ? '−' : '+') + axis.toUpperCase();
    const xyz = (key, label) =>
      `<div class="form-grid processing-xyz">${["X", "Y", "Z"].map((axis, index) => `<label class="field">${label} ${axis} (m)<input type="number" step="any" data-step="box" data-key="${key}" data-index="${index}" value="${this.recipe.steps.box[key][index]}"></label>`).join("")}</div>`;
    return [
      this.step(
        "depth",
        "Depth range",
        "Distance from each camera. Disabling this restores all finite native measurements.",
        `<div class="form-grid">${n("depth", "min_m", "Minimum", "m", 0.1, 9.999)}${n("depth", "max_m", "Maximum", "m", 0.1, 9.999)}</div>`,
      ),
      this.step(
        "temporal",
        "Burst stability",
        "Keep measurements supported by the captured burst.",
        s("temporal", "method", "Method", [
          ["balanced", "Median consensus"],
          ["conservative", "Full burst range"],
        ]) +
          `<div class="form-grid">${n("temporal", "tolerance_mm", "Depth tolerance", "mm", 0.1, 500)}${n("temporal", "fraction", "Required fraction", "0–1", 0.1, 1, 0.05)}</div>`,
      ),
      this.step(
        "edges",
        "Depth-edge protection",
        "Reject uncertain samples near a depth discontinuity.",
        `<div class="form-grid">${n("edges", "jump_mm", "Depth jump", "mm", 0.1, 2000)}${n("edges", "margin_px", "Edge margin", "pixels", 0, 12, 1)}</div>`,
      ),
      this.step(
        "registration",
        "Color-boundary protection",
        "Protect RGB assignment at occlusions. Unreliable color is shown in gray when retained.",
        n(
          "registration",
          "margin_px",
          "RGB boundary margin",
          "pixels",
          0,
          12,
          1,
        ) +
          c(
            "registration",
            "colored_only",
            "Keep only points with reliable color",
          ),
      ),
      this.step(
        "temporal_fusion",
        "Temporal fusion",
        "Estimate each retained native pixel from the preserved burst. Disabled means original single-frame geometry. Existing burst-stability and edge filters remain independently active. No spatial averaging or hole filling.",
        s("temporal_fusion", "method", "Estimator", [
          ["median", "Median"],
          ["robust_mean", "Outlier-rejected mean"],
        ]) +
          `<div class="form-grid">${n("temporal_fusion", "fraction", "Required support", "0–1", 0.5, 1, 0.05)}${n("temporal_fusion", "max_std_mm", "Maximum sample spread", "mm", 0.1, 50)}${n("temporal_fusion", "floor_mm", "Rejection floor at 1 m", "mm", 0.1, 20)}${n("temporal_fusion", "sigma", "Rejection multiplier", "", 1, 10)}</div>` +
          c(
            "temporal_fusion",
            "reject_multimodal",
            "Reject separated foreground/background depths",
          ) +
          `<details><summary>Advanced temporal controls</summary>${n("temporal_fusion", "min_samples", "Minimum observations", "", 3, 120, 1)}${n("temporal_fusion", "surface_gap_mm", "Separated surface gap", "mm", 5, 100)}${n("temporal_fusion", "minority_fraction", "Second surface fraction", "0–1", 0.1, 0.4, 0.05)}${n("temporal_fusion", "color_motion_px", "RGB map motion limit", "pixels", 0, 8, 0.5)}</details><small>Rejection floor grows with squared camera distance. Spread describes input samples, not certified accuracy of the estimate. Use the display selector for support and spread overlays.</small>`,
      ),
      this.step(
        "multi_ball_alignment",
        "Multi-ball alignment · rotation + translation",
        "Suggest or mark the same three or more equal-size balls in every view. Keep one camera fixed and align the other views before spatial crops or voxel reduction.",
        this.select("multi_ball_alignment", "dino_variant", "DINO detector", [["tiny", "Tiny"], ["large", "Large · MM Grounding DINO"]]) + '<small>Ball masks use SAM ViT-B · GPU when available.</small>' + s("multi_ball_alignment", "reference_camera_id", "Fixed reference camera", [
          ["", "Choose reference…"],
          ...this.gridViews.map((v) => [this.esc(v.camera_id), this.esc(v.name)]),
        ]) + n("multi_ball_alignment", "circumference_mm", "Circumference of every ball", "mm", 60, 600) +
        `<button type="button" class="button secondary small" data-proc="multi-ball-setup" ${this.gridViews.length < 2 ? "disabled" : ""}>Suggest / edit ball boxes…</button><small>${this.gridViews.map((v) => `${this.esc(v.name)}: ${this.recipe.steps.multi_ball_alignment.boxes[v.camera_id]?.length || 0} balls`).join(" · ")}</small><small>Cover each whole ball with a small margin and use a broad triangle. Original depth fitting runs first, then a connected depth cap. SAM ViT-B runs only if both depth methods fail. Unreliable balls are skipped; each camera needs three valid reference matches. Counts can differ. Boxes belong to this scene and are excluded from presets.</small>`,
      ),
      this.step(
        "color",
        "Color filter",
        "Keep or exclude colors. A picked color uses perceptual Lab distance.",
        s("color", "method", "Selection", [
          ["picked", "Picked color"],
          ["hsv", "Hue / saturation / brightness"],
        ]) +
          `<div class="processing-color-row"><input id="proc-color" aria-label="Picked color" type="color" value="${this.rgbHex()}"><button type="button" class="button secondary small" data-proc="pick-color">Pick in cloud</button><span id="proc-rgb">${this.recipe.steps.color.rgb.join(", ")}</span></div>` +
          n(
            "color",
            "tolerance",
            "Picked-color tolerance",
            "Lab ΔE",
            0.1,
            200,
          ) +
          `<div class="form-grid">${n("color", "hue_min", "Hue start", "degrees", 0, 360)}${n("color", "hue_max", "Hue end", "degrees", 0, 360)}${n("color", "saturation_min", "Saturation min", "0–1", 0, 1, 0.05)}${n("color", "saturation_max", "Saturation max", "0–1", 0, 1, 0.05)}${n("color", "value_min", "Brightness min", "0–1", 0, 1, 0.05)}${n("color", "value_max", "Brightness max", "0–1", 0, 1, 0.05)}</div>` +
          c("color", "invert", "Exclude matching colors"),
      ),
      this.step(
        "box",
        "XYZ crop",
        "An axis-aligned box in the capture’s shared camera coordinates.",
        xyz("min_m", "Min") + xyz("max_m", "Max"),
      ),
      this.step(
        "polygon",
        "Polygon crop",
        "Pick points to outline a region, then set its height limits. Drag a gold vertex to move it.",
        s("polygon", "plane", "Footprint plane", [
          ["xy", "XY · height along Z"],
          ["xz", "XZ · height along Y"],
          ["yz", "YZ · height along X"],
        ]) +
          `<div class="actions"><button type="button" class="button secondary small" data-proc="draw-polygon">Draw / edit</button><button type="button" class="button secondary small" data-proc="undo-vertex">Undo vertex</button><button type="button" class="button secondary small" data-proc="clear-polygon">Clear</button><button type="button" class="button primary small" data-proc="apply-polygon">Close & apply</button></div><div id="proc-vertices"></div><div class="form-grid">${n("polygon", "min_m", "Height minimum", "m")}${n("polygon", "max_m", "Height maximum", "m")}</div>` +
          c("polygon", "invert", "Keep outside this volume"),
      ),
      this.step(
        "plane",
        "Plane removal",
        "Remove a dominant plane, or pick three non-collinear points on the plane to remove.",
        s("plane", "mode", "Plane definition", [
          ["dominant", "Find dominant plane"],
          ["picked", "Three picked points"],
        ]) +
          s("plane", "axis", "Normal axis", [
            ["z", normalLabel('z')],
            ["y", normalLabel('y')],
            ["x", normalLabel('x')],
          ]) +
          `<div class="actions"><button type="button" class="button secondary small" data-proc="pick-plane">Pick three points</button><span id="proc-plane-count">${this.recipe.steps.plane.points.length} / 3</span></div><div class="form-grid">${n("plane", "tolerance_mm", "Plane thickness", "mm", 0.1, 100)}${n("plane", "angle_deg", "Axis angle limit", "degrees", 1, 90)}${n("plane", "min_fraction", "Minimum support", "0–1", 0.01, 1, 0.05)}</div>` +
          c(
            "plane",
            "remove_negative",
            `Also remove the ${this.recipe.steps.plane.axis_sign===-1?'positive':'negative'} side of the plane`,
          ),
      ),
      this.step(
        "object_selection",
        "Object by description · DINO + SAM",
        "Keep the named object from each camera’s RGB mask after alignment and geometric filters, before voxel reduction or interpolation. Matching instances are combined.",
        this.modelControls("object_selection") + `<label class="field">Object description<input type="text" maxlength="300" data-step="object_selection" data-key="prompt" value="${this.esc(this.recipe.steps.object_selection.prompt)}" placeholder="e.g. a red tea box"></label><button type="button" class="button secondary small" data-proc="object-masks">Detect / edit object boxes…</button><small>Finish the description, then choose Apply now or Detect / edit object boxes. Editing the description clears the previous object boxes. Reviewed boxes override detection until you replace them with DINO. Missing detections contribute no points. Inspect every camera’s mask before saving; raw captures stay available.</small>`,
      ),
      this.step(
        "voxel",
        "Voxel reduction",
        "Optional density reduction here, after raw capture. Disabling it restores the original points.",
        n("voxel", "size_mm", "Cell size", "mm", 0.1, 100),
      ),
      this.step(
        "upsample",
        "Surface upsampling",
        "Add interpolated points within supported native surfaces. Gaps and depth edges stay unfilled; original measurements stay fixed.",
        `<div class="form-grid">${n("upsample", "spacing_mm", "Target spacing", "mm", 0.1, 1000)}${n("upsample", "max_edge_mm", "Maximum edge", "mm", 0.1, 1000)}${n("upsample", "depth_jump_mm", "Maximum depth jump", "mm", 0.1, 1000)}${n("upsample", "planarity_mm", "Planarity tolerance", "mm", 0.1, 1000)}${n("upsample", "angle_deg", "Surface angle limit", "degrees", 1, 90)}${n("upsample", "max_added", "Generated-point budget", "", 1, 2000000, 1000)}</div><small>Disable voxel reduction to interpolate the complete native surface.</small>`,
      ),
      this.step(
        "outliers",
        "Outlier removal",
        "Remove isolated or statistically distant points using neighbors in the final cloud.",
        s("outliers", "method", "Method", [
          ["radius", "Radius neighbors"],
          ["statistical", "Statistical distance"],
        ]) +
          `<div class="form-grid">${n("outliers", "radius_mm", "Search radius", "mm", 0.1, 1000)}${n("outliers", "min_neighbors", "Minimum other neighbors", "", 1, 1000, 1)}${n("outliers", "neighbors", "Statistical neighbors", "", 2, 200, 1)}${n("outliers", "std_ratio", "Std. deviation multiplier", "", 0.1, 10)}</div>`,
      ),
      this.step(
        "object_id",
        "Object by ID",
        "Select the object using saved RGB masks from Image overlays. Selection runs before cloud filters, including outlier removal. Views without a mask for this ID contribute no points.",
        this.objectIds.length
          ? s("object_id", "object_id", "Saved object ID", [
              ["", "Choose an ID…"], ...this.objectIds.map(id => [id, `ID ${id}`]),
            ])
          : "<small>No ID segmentation is available for this capture.</small>",
      ),
    ].join("");
  }
  rgbHex() {
    return (
      "#" +
      this.recipe.steps.color.rgb
        .map((v) => Math.round(v).toString(16).padStart(2, "0"))
        .join("")
    );
  }
  render() {
    this.viewer?.destroy();
    this.root.innerHTML = `<div class="processing-toolbar panel"><label class="field">Raw capture<select id="proc-source">${this.sourceOptions()}</select></label><label class="field">Processing preset<select id="proc-preset">${this.presetOptions()}</select></label><div class="actions"><button class="button secondary small" data-proc="save-preset">Save as preset</button><button class="button secondary small" data-proc="update-preset">Edit / overwrite</button><button class="button danger small" data-proc="delete-preset">Delete</button></div><label class="check-field"><input id="proc-handedness" type="checkbox" role="switch" aria-label="Left-handed shared frame" ${this.recipe.shared_frame_handedness==='left'?'checked':''}><span>Left-handed shared frame</span></label><span id="proc-dirty" class="badge">Custom settings</span></div><div class="processing-layout"><section class="processing-main"><div class="processing-stage"><canvas id="proc-canvas" aria-label="Interactive processing point cloud"></canvas><div class="processing-view-tools"><button class="button secondary small" data-proc="fit">Fit</button><button class="button secondary small" data-proc="top">Top / crop plane</button><select id="proc-display" aria-label="Point provenance display"><option value="all">RGB · all points</option><option value="measured">Single-frame only</option><option value="temporal">Temporal estimates only</option><option value="support">Temporal support · red 0% → green 100%</option><option value="spread">Temporal spread · green 0 → red limit</option><option value="generated">Interpolated only</option><option value="provenance">Single-frame / temporal / interpolated colors</option></select><label>Point size <input id="proc-size" aria-label="Display point size" type="range" min="1" max="7" value="2"></label></div><div id="proc-pick-hint" class="processing-pick-hint">Left-drag rotates · right-drag pans · wheel zooms · click inspects a point</div></div><div id="proc-status" role="status" aria-live="polite" class="processing-status">Preparing live preview…</div><div id="proc-counts" class="processing-counts"></div><div id="proc-temporal-report"></div><div id="proc-grid-report"></div><div id="proc-sphere-report"></div><div id="proc-multi-ball-report"></div><div id="proc-object-report"></div><div id="proc-warnings"></div><div id="proc-point" class="soft-note" hidden></div><section class="panel mt"><div class="section-line"><h2>Save a full-resolution result</h2><button class="button primary" data-proc="save-result" disabled>Save processed result</button></div><p class="muted">Raw captures stay available. Each result saves its exact recipe and measured/interpolated provenance.</p><div class="field"><label for="proc-result-name">Result name</label><input id="proc-result-name" maxlength="120" value="${this.esc(this.source.name)} · processed"></div><div id="proc-saved-results"></div></section></section><aside class="processing-controls"><div class="section-line"><h2>Processing steps</h2><button class="button secondary small" data-proc="apply-now">Apply now</button></div><p class="muted mb">Changes apply automatically after a short pause.</p><fieldset id="proc-controls">${this.controls()}</fieldset></aside></div>`;
    this.viewer = new CloudCanvas(this.$("#proc-canvas"), {
      onPick: (point) => this.picked(point),
      onVertexMove: (index, point, final) =>
        this.moveVertex(index, point, final),
    });
    if (this.lastPacket) this.viewer.setPacket(this.lastPacket, true);
    if (this.pose) this.viewer.pose(this.pose);
    this.root.onclick = (e) => this.click(e).catch((error) => this.fail(error));
    this.root.oninput = (e) => this.input(e);
    this.root.onchange = (e) =>
      this.change(e).catch((error) => this.fail(error));
    this.vertices();
    this.selection();
    this.presetState();
    this.savedResults();
    if (this.robotReference) {
      const picker = this.$('select[data-step=multi_ball_alignment][data-key=reference_camera_id]');
      picker.disabled = true;
      picker.title = "Fixed by the workspace robot-frame reference camera";
    }
  }
  selection() {
    if (!this.viewer) return;
    this.viewer.polygon = this.recipe.steps.polygon.vertices.length
      ? this.recipe.steps.polygon
      : null;
    this.viewer.planePoints =
      this.recipe.steps.plane.mode === "picked"
        ? this.recipe.steps.plane.points
        : [];
    this.viewer.pickMode = this.drawMode;
    this.viewer.draw();
  }
  vertices() {
    const element = this.$("#proc-vertices");
    if (!element) return;
    const axes = this.recipe.steps.polygon.plane.toUpperCase();
    element.innerHTML =
      this.recipe.steps.polygon.vertices
        .map(
          (point, index) =>
            `<div class="processing-vertex"><b>${index + 1}</b>${point.map((coordinate, axis) => `<label>${axes[axis]} <input type="number" step="any" data-vertex="${index}" data-axis="${axis}" value="${Number(coordinate.toFixed(5))}"></label>`).join("")}<button type="button" class="icon-button" data-proc="remove-vertex" data-index="${index}" aria-label="Remove vertex ${index + 1}">×</button></div>`,
        )
        .join("") ||
      "<small>No vertices. Choose Draw / edit, then click points in the cloud.</small>";
  }
  presetState() {
    const preset = this.catalog.presets.find((p) => p.id === this.presetId);
    const dirty =
      this.presetBaseline &&
      JSON.stringify(this.recipe) !== this.presetBaseline;
    const badge = this.$("#proc-dirty");
    if (badge)
      badge.textContent = dirty
        ? "Preset · unsaved changes"
        : this.presetId
          ? "Preset applied"
          : "Custom settings";
    this.$("[data-proc=update-preset]").disabled = !preset || this.saving;
    this.$("[data-proc=delete-preset]").disabled = !preset || this.saving;
  }
  savedResults() {
    const element = this.$("#proc-saved-results");
    if (!element) return;
    element.innerHTML = this.results.length
      ? '<label class="field">Load a saved processing revision<select id="proc-result"><option value="">Select a saved result…</option>' +
        this.results
          .map(
            (r) =>
              `<option value="${r.id}">${this.esc(r.name)} · ${new Date(r.created_at).toLocaleString()}</option>`,
          )
          .join("") +
        "</select></label>" +
        this.results
          .slice(0, 5)
          .map(
            (r) =>
              `<div class="history-row"><span><strong>${this.esc(r.name)}</strong><small>${r.processing_report.measured_points.toLocaleString()} measured · ${r.processing_report.generated_points.toLocaleString()} interpolated</small></span><div class="actions">${["ply", "cloud", "viewer"].map((key, i) => `<a class="button secondary small" href="/api/files/${r[key].split(/[\\/]/).map(encodeURIComponent).join("/")}?download=1">${["PLY", "NPZ", "HTML"][i]}</a>`).join("")}</div></div>`,
          )
          .join("")
      : '<p class="muted mt">Saved processing revisions will appear here.</p>';
  }
  status(message, kind = "pending") {
    if (!this.alive || !this.$("#proc-status")) return;
    this.$("#proc-status").className = "processing-status " + kind;
    this.$("#proc-status").textContent = message;
  }
  fail(error) {
    if (!this.alive) return;
    if (!this.$("#proc-status")) {
      this.root.innerHTML = `<div class="notice error">${this.esc(error.message || String(error))}</div>`;
      return;
    }
    this.status(error.message || String(error), "error");
    if (String(error.message).includes("another shared frame"))
      this.$("#proc-warnings").innerHTML =
        '<div class="notice mt">Clear the saved spatial selections before drawing in this capture’s frame. <button class="button secondary small" data-proc="clear-spatial">Clear frame-specific selections</button></div>';
    if (this.$("[data-proc=save-result]"))
      this.$("[data-proc=save-result]").disabled = true;
  }
  remember() {
    if (!this.source || !this.recipe) return;
    ProcessingEditor.cache.set(this.options.workspaceId + ":" + this.itemId, {
      recipe: structuredClone(this.recipe),
      presetId: this.presetId,
      presetBaseline: this.presetBaseline,
      pose: this.viewer?.pose(),
    });
  }
  schedule(delay = 400) {
    clearTimeout(this.timer);
    this.sequence++;
    this.remember();
    this.presetState();
    this.selection();
    if (this.$("[data-proc=save-result]"))
      this.$("[data-proc=save-result]").disabled = true;
    if (this.promptPending && delay !== 0) {
      this.status('Description changed. Choose Apply now or Detect / edit object boxes when ready.');
      return;
    }
    this.promptPending = false;
    this.status("Changes pending…");
    const sequence = this.sequence;
    this.timer = setTimeout(
      () =>
        this.preview(sequence).catch((e) => {
          if (sequence === this.sequence) this.fail(e);
        }),
      delay,
    );
  }
  async preview(sequence) {
    if (!this.alive || sequence !== this.sequence) return;
    const recipe = this.editableRecipe(this.recipe);
    this.status("Applying settings…");
    const submitted = await this.api(this.endpoint("/preview"), {
      scene_id: this.source.id,
      recipe,
      editor_id: this.editorId,
    });
    while (this.alive && sequence === this.sequence) {
      const job = await this.api(this.endpoint("/previews/" + submitted.id));
      if (!this.alive || sequence !== this.sequence) return;
      if (job.status === "complete") {
        const response = await fetch(
          this.endpoint("/previews/" + submitted.id + "/data"),
        );
        if (!response.ok)
          throw Error(
            (await response.json()).error || "Preview could not be loaded",
          );
        const packet = await response.arrayBuffer();
        if (!this.alive || sequence !== this.sequence) return;
        const r = job.report;
        const objectId = r.object_id?.object_id ?? null;
        const refit = r.points > 0 && objectId !== this.appliedObjectId;
        const pose = this.viewer.pose(),
          hasCloud = this.viewer.hasCloud;
        this.lastPacket = packet;
        this.viewer.spreadMaxMM = this.recipe.steps.temporal_fusion.max_std_mm;
        this.viewer.setPacket(packet, refit || (!hasCloud && !this.pose));
        if (!refit && hasCloud) this.viewer.pose(pose);
        else if (!refit && this.pose) this.viewer.pose(this.pose);
        this.appliedObjectId = objectId;
        this.previewId = submitted.id;
        this.recipe = this.editableRecipe(job.recipe);
        this.applied = JSON.stringify(this.recipe);
        this.selection();
        this.remember();
        this.status(
          `Applied · ${this.recipe.shared_frame_handedness}-handed · ${r.points.toLocaleString()} points · ${r.elapsed_seconds.toFixed(2)} s`,
          "applied",
        );
        this.gridReport(null);
        this.sphereReport(null);
        this.multiBallReport(r.multi_ball_alignment);
        this.objectReport(r.object_selection);
        this.temporalReport(r.temporal_fusion);
        this.$("#proc-counts").innerHTML =
          `<div><small>Raw measurements</small><strong>${r.input_points.toLocaleString()}</strong></div><div><small>Kept single-frame / temporal</small><strong>${(r.single_frame_points ?? r.measured_points).toLocaleString()} / ${(r.temporal_points || 0).toLocaleString()}</strong></div><div><small>Interpolated</small><strong>${r.generated_points.toLocaleString()}</strong></div><div><small>Displayed / full result</small><strong>${this.viewer.count.toLocaleString()} / ${r.points.toLocaleString()}</strong></div>`;
        this.$("#proc-warnings").innerHTML =
          r.warnings
            .map((w) => `<div class="notice mt">${this.esc(w)}</div>`)
            .join("") +
          (this.viewer.count < r.points
            ? '<div class="soft-note">The display is sampled for browser performance. All filters and saved exports use the full result.</div>'
            : "");
        this.$("[data-proc=save-result]").disabled = !r.points;
        return;
      }
      if (job.status === "failed") throw Error(job.error);
      if (["superseded", "interrupted"].includes(job.status))
        throw Error(
          "Preview was replaced or interrupted. Choose Apply now to reload the current settings.",
        );
      this.status(job.message || "Applying settings…");
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }
  input(event) {
    if (this.saving) return;
    const element = event.target;
    if (element.id === "proc-size") {
      this.viewer.size = Number(element.value);
      this.viewer.draw();
      return;
    }
    if (element.id === "proc-color") {
      this.recipe.steps.color.rgb = element.value
        .slice(1)
        .match(/../g)
        .map((v) => parseInt(v, 16));
      this.$("#proc-rgb").textContent = this.recipe.steps.color.rgb.join(", ");
      this.schedule();
      return;
    }
    if (element.dataset.vertex !== undefined) {
      if (!element.value || !Number.isFinite(Number(element.value))) return;
      this.recipe.steps.polygon.vertices[Number(element.dataset.vertex)][
        Number(element.dataset.axis)
      ] = Number(element.value);
      this.schedule();
      return;
    }
    if (!element.dataset.step) return;
    const { step, key, index } = element.dataset;
    let value =
      element.type === "checkbox"
        ? element.checked
        : (element.tagName === "SELECT" || element.type === "text")
          ? element.value
          : Number(element.value);
    if (
      element.type === "number" &&
      (element.value === "" || !Number.isFinite(value))
    ) {
      this.sequence++;
      clearTimeout(this.timer);
      this.status("Enter a valid number before applying changes.", "error");
      this.$("[data-proc=save-result]").disabled = true;
      return;
    }
    if (step === "multi_ball_alignment" && key === "enabled" && value &&
        (this.recipe.steps.multi_ball_alignment.source_scene_id !== this.source.id ||
         (this.recipe.steps.multi_ball_alignment.boxes[this.recipe.steps.multi_ball_alignment.reference_camera_id || this.gridReference]?.length || 0) < 3)) {
      element.checked = false;
      this.multiBallDialog();
      return;
    }
    if (step === 'object_selection' && key === 'prompt') {
      if (this.recipe.steps.object_selection.prompt !== value) {
        Object.assign(this.recipe.steps.object_selection, {prompt:value,source_scene_id:null,boxes:{}});
        this.promptPending = true;
      }
      this.schedule();
      return;
    }
    if (step === "object_id" && key === "object_id") {
      value = value === "" ? null : Number(value);
    }
    if (index !== undefined)
      this.recipe.steps[step][key][Number(index)] = value;
    else this.recipe.steps[step][key] = value;
    if (step === 'plane' && (key === 'axis' || key === 'mode')) this.recipe.steps.plane.axis_sign = 1;
    if (key === "enabled") {
      const details = element.closest("details");
      if (step === "object_id" && value) details.open = true;
      details.classList.toggle("enabled", value);
      details.querySelector(".step-state").textContent = value ? "On" : "Off";
    }
    if (step === "polygon" && key === "plane") {
      this.recipe.steps.polygon.vertices = [];
      this.recipe.steps.polygon.enabled = false;
      this.$("input[data-step=polygon][data-key=enabled]").checked = false;
      this.vertices();
    }
    this.schedule();
  }
  async change(event) {
    if (this.saving) return;
    const e = event.target;
    if (e.id === 'proc-handedness') {
      const handedness = e.checked ? 'left' : 'right';
      this.sequence++; clearTimeout(this.timer);
      this.status('Updating shared-frame handedness…');
      await this.api(`/api/workspaces/${this.options.workspaceId}/action`, {action:'shared-handedness', handedness});
      this.recipe = await this.api('/api/processing/handedness', {recipe:this.recipe, handedness});
      if (!this.alive) return;
      this.pose = this.viewer.pose();
      this.pose.target[2] *= -1;
      this.lastPacket = null;
      this.render(); this.schedule(0);
      return;
    }
    if (e.id === "proc-display") {
      this.viewer.mode = e.value;
      this.viewer.draw();
      return;
    }
    if (e.id === "proc-source" || e.id === "proc-result") {
      if (!e.value) return;
      this.remember();
      this.sequence++;
      clearTimeout(this.timer);
      this.pose = null;
      await this.load(e.value);
      return;
    }
    if (e.id === "proc-preset") {
      this.presetId = e.value;
      const preset = e.value.startsWith("builtin:")
        ? this.catalog.builtins.find((p) => "builtin:" + p.id === e.value)
        : this.catalog.presets.find((p) => p.id === e.value);
      if (preset) {
        const handedness = this.recipe.shared_frame_handedness;
        this.recipe = await this.api('/api/processing/handedness', {recipe:this.editableRecipe(preset.recipe), handedness});
        if (!this.alive) return;
        if (e.value.startsWith("builtin:"))
          this.recipe.steps.voxel.enabled =
            this.source.camera_ids.length > 1 && e.value !== "builtin:raw";
        this.presetBaseline = JSON.stringify(this.recipe);
        this.pose = this.viewer.pose();
        this.render();
        this.schedule(0);
      } else {
        this.presetBaseline = null;
        this.presetState();
      }
    }
  }
  setMode(mode, message) {
    this.drawMode = mode;
    this.viewer.pickMode = mode;
    this.$("#proc-pick-hint").textContent = message;
  }
  picked(point) {
    if (this.saving) return;
    const message = `XYZ (m): ${point.xyz.map((v) => v.toFixed(5)).join(", ")} · RGB ${point.rgb.join(", ")} · ${point.generated ? "interpolated" : point.temporal ? `temporal estimate · ${point.support} supporting frames · ${point.spread.toFixed(2)} mm sample SD` : "single-frame measured"}`;
    this.$("#proc-point").textContent = message;
    this.$("#proc-point").hidden = false;
    if (this.drawMode === "color") {
      if (!point.hasColor) {
        this.status(
          "This point has no reliable RGB. Pick a colored point.",
          "error",
        );
        return;
      }
      this.recipe.steps.color.rgb = point.rgb;
      this.recipe.steps.color.method = "picked";
      this.$("#proc-color").value = this.rgbHex();
      this.$("#proc-rgb").textContent = point.rgb.join(", ");
      this.$("select[data-step=color][data-key=method]").value = "picked";
      this.setMode(
        "inspect",
        "Color picked. Adjust tolerance and enable the color filter.",
      );
      this.schedule();
    } else if (this.drawMode === "polygon") {
      if (this.recipe.steps.polygon.vertices.length >= 128) {
        this.fail(Error("Use at most 128 vertices"));
        return;
      }
      const axes = { xy: [0, 1], xz: [0, 2], yz: [1, 2] }[
        this.recipe.steps.polygon.plane
      ];
      this.recipe.steps.polygon.vertices.push(axes.map((i) => point.xyz[i]));
      this.recipe.spatial_frame_id = this.source.shared_frame_id;
      this.vertices();
      this.selection();
      this.remember();
      if (this.recipe.steps.polygon.enabled) this.schedule();
    } else if (this.drawMode === "plane") {
      this.recipe.steps.plane.axis_sign = 1;
      const points = this.recipe.steps.plane.points;
      if (points.length === 3) points.length = 0;
      points.push(point.xyz);
      this.recipe.spatial_frame_id = this.source.shared_frame_id;
      this.$("#proc-plane-count").textContent = points.length + " / 3";
      this.selection();
      this.remember();
      if (points.length === 3) {
        this.recipe.steps.plane.enabled = true;
        this.$("input[data-step=plane][data-key=enabled]").checked = true;
        this.setMode(
          "inspect",
          "Three plane points selected. Applying plane removal…",
        );
        this.schedule();
      }
    }
  }
  moveVertex(index, point, final) {
    if (this.saving) return;
    const axes = { xy: [0, 1], xz: [0, 2], yz: [1, 2] }[
      this.recipe.steps.polygon.plane
    ];
    this.recipe.steps.polygon.vertices[index] = axes.map((i) =>
      point.xyz ? point.xyz[i] : point[i],
    );
    this.vertices();
    this.selection();
    if (final) this.schedule();
  }
  async click(event) {
    const button = event.target.closest("[data-proc]");
    if (!button || button.disabled || this.saving) return;
    event.preventDefault();
    const action = button.dataset.proc;
    if (action === "multi-ball-setup") this.multiBallDialog();
    if (action === "object-masks") this.objectMaskDialog();

    if (action === "fit") this.viewer.fit();
    if (action === "top") this.viewer.top(this.recipe.steps.polygon.plane);
    if (action === "apply-now") this.schedule(0);
    if (action === "clear-spatial") {
      const defaults = this.catalog.builtins.find((p) => p.id === "raw").recipe
        .steps;
      for (const id of ["box", "polygon"])
        this.recipe.steps[id] = structuredClone(defaults[id]);
      if (this.recipe.steps.plane.mode === "picked")
        this.recipe.steps.plane = structuredClone(defaults.plane);
      this.recipe.spatial_frame_id = null;
      this.pose = this.viewer.pose();
      this.render();
      this.schedule(0);
    }
    if (action === "pick-color")
      this.setMode(
        "color",
        "Click a colored point to pick its RGB. Drag to rotate the cloud.",
      );
    if (action === "draw-polygon") {
      this.viewer.top(this.recipe.steps.polygon.plane);
      this.setMode(
        "polygon",
        "Click points around the footprint. Drag gold vertices to edit. Choose Close & apply when finished.",
      );
    }
    if (action === "undo-vertex") {
      this.recipe.steps.polygon.vertices.pop();
      this.vertices();
      this.selection();
      this.remember();
      if (this.recipe.steps.polygon.enabled) this.schedule();
    }
    if (action === "remove-vertex") {
      this.recipe.steps.polygon.vertices.splice(
        Number(button.dataset.index),
        1,
      );
      this.vertices();
      this.selection();
      this.remember();
      if (this.recipe.steps.polygon.enabled) this.schedule();
    }
    if (action === "clear-polygon") {
      this.recipe.steps.polygon.vertices = [];
      this.recipe.steps.polygon.enabled = false;
      this.$("input[data-step=polygon][data-key=enabled]").checked = false;
      this.vertices();
      this.schedule();
    }
    if (action === "apply-polygon") {
      if (this.recipe.steps.polygon.vertices.length < 3)
        throw Error("Pick at least three polygon vertices.");
      this.recipe.steps.polygon.enabled = true;
      this.$("input[data-step=polygon][data-key=enabled]").checked = true;
      this.setMode(
        "inspect",
        "Polygon crop is active. Choose Draw / edit to move its vertices.",
      );
      this.schedule(0);
    }
    if (action === "pick-plane") {
      this.recipe.steps.plane.mode = "picked";
      this.recipe.steps.plane.points = [];
      this.recipe.steps.plane.enabled = false;
      this.$("select[data-step=plane][data-key=mode]").value = "picked";
      this.$("input[data-step=plane][data-key=enabled]").checked = false;
      this.$("#proc-plane-count").textContent = "0 / 3";
      this.setMode(
        "plane",
        "Click three non-collinear points on the plane to remove.",
      );
      this.selection();
    }
    if (action === "save-preset" || action === "update-preset")
      this.presetDialog(action === "update-preset");
    if (action === "delete-preset") this.deletePreset();
    if (action === "save-result") {
      if (!this.previewId || this.applied !== JSON.stringify(this.recipe))
        throw Error("Wait for the current settings to finish applying.");
      this.saving = true;
      this.$("#proc-controls").disabled = true;
      for (const id of ["proc-source", "proc-preset", "proc-result-name"])
        this.$("#" + id).disabled = true;
      button.disabled = true;
      this.status("Saving full-resolution result and recipe…");
      try {
        const saved = await this.api(this.endpoint("/save"), {
          preview_id: this.previewId,
          name: this.$("#proc-result-name").value,
        });
        this.results.unshift(saved);
        this.savedResults();
        await this.options.onSaved?.(saved);
        this.status(
          "Saved “" + saved.name + "” with its exact recipe.",
          "applied",
        );
      } finally {
        this.saving = false;
        this.$("#proc-controls").disabled = false;
        for (const id of ["proc-source", "proc-preset", "proc-result-name"])
          this.$("#" + id).disabled = false;
        button.disabled = false;
        this.presetState();
      }
    }
  }
  temporalReport(report) {
    const root = this.$("#proc-temporal-report");
    if (!report) {
      root.innerHTML = "";
      return;
    }
    root.innerHTML = `<section class="panel mt"><h2>Temporal fusion applied</h2><p class="muted">${report.estimator === "median" ? "Median" : "Outlier-rejected mean"} · reference native pixel footprint · camera poses unchanged.</p><div class="grid-table"><table><thead><tr><th>Camera</th><th>Frames</th><th>Supported pixels</th><th>Median support</th><th>Input spread p95 (mm)</th></tr></thead><tbody>${report.views.map((v) => `<tr><td>${this.esc(this.gridViews.find((c) => c.camera_id === v.camera_id)?.name || v.camera_id)}</td><td>${v.frames}</td><td>${v.accepted_pixels.toLocaleString()} / ${v.reference_pixels.toLocaleString()}</td><td>${v.median_support.toFixed(0)}</td><td>${v.spread_p95_mm == null ? "—" : v.spread_p95_mm.toFixed(2)}</td></tr>`).join("")}</tbody></table></div><p class="muted mt">Counts precede the other enabled filters and crops. Support overlay shows accepted observations; spread overlay maps 0 mm (green) to the configured ${this.recipe.steps.temporal_fusion.max_std_mm} mm limit (red). Gray points have no temporal diagnostic. Single-frame measurements are sage, temporal estimates blue, and interpolation gold in provenance mode.</p></section>`;
  }
  multiBallReport(report) {
    const root = this.$("#proc-multi-ball-report");
    if (!report) { root.innerHTML = ""; return; }
    const name = id => this.esc(this.gridViews.find(v=>v.camera_id===id)?.name||id);
    const number = v => Number.isFinite(v)?v.toFixed(2):'—';
    const rows = Object.entries(report.views).map(([id,v])=>`<tr><td>${name(id)}<small> · ${id===report.reference_camera_id?'Fixed reference':v.skipped?'Kept original pose':'Aligned'}</small></td><td>${v.matched_ball_count??report.ball_count} / ${v.valid_ball_count??report.ball_count}</td><td>${number(v.rotation_deg)}</td><td>${number(v.centroid_shift_mm)}</td><td>${number(v.before_rms_mm)} → ${number(v.center_rms_mm)}</td></tr>`).join('');
    const failures = Object.entries(report.measurement_failures||{}).flatMap(([id,items])=>items.map(f=>`<li>${name(id)}, box ${f.box_id}: ${this.esc(f.error)}</li>`)).join('');
    root.innerHTML = `<section class="panel mt"><h2>Multi-ball alignment applied</h2><p>${report.ball_count} valid reference balls · ${name(report.reference_camera_id)} stays fixed · each other camera uses its available matches, with no scale change.</p><div class="grid-table"><table><thead><tr><th>Camera</th><th>Matched / valid balls</th><th>Rotation (°)</th><th>Shift at balls (mm)</th><th>Center RMS before → after (mm)</th></tr></thead><tbody>${rows}</tbody></table></div>${failures?`<details class="mt"><summary>Skipped ball measurements</summary><ul>${failures}</ul></details>`:''}<p class="muted mt">Cameras need at least three reliable, well-spread reference matches. A skipped camera keeps its original pose. Residuals measure agreement of fitted balls; inspect other objects to judge the merge. Permanent camera calibration stays unchanged.</p></section>`;
  }
  multiBallDialog() {
    if (this.gridViews.length < 2) throw Error("Multi-ball alignment needs at least two camera views.");
    const settings = this.recipe.steps.multi_ball_alignment;
    openBallBoxDialog({
      views:this.gridViews, boxes:settings.source_scene_id===this.source.id?settings.boxes:{},
      modal:this.options.modal, reference:settings.reference_camera_id||this.gridReference,
      lockedReference:this.robotReference, isAlive:()=>this.alive,
      suggest:(message,valid)=>this.modelJob("ball-suggest", {circumference_mm:settings.circumference_mm,dino_variant:settings.dino_variant,sam_variant:settings.sam_variant},message,valid),
      onApply:async (boxes,reference)=>{
        Object.assign(settings,{boxes,source_scene_id:this.source.id,reference_camera_id:reference,enabled:true});
        this.recipe.steps.grid_alignment.enabled=false;this.recipe.steps.sphere_alignment.enabled=false;
        this.pose=this.viewer?.pose();this.render();this.schedule(0);
      },
    });
  }
  async modelJob(action, payload, message, valid) {
    const job = await this.api(this.endpoint(`/${this.source.id}/${action}`), payload);
    while (valid()) {
      const current = await this.api("/api/jobs/" + job.id);
      if (!valid()) break;
      message.textContent = current.messages.at(-1)?.message || "Preparing model worker…";
      if (current.status === "complete") return current.result;
      if (["failed", "cancelled", "interrupted"].includes(current.status)) throw Error(current.error || current.status);
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
    await this.api(`/api/jobs/${job.id}/cancel`, {});
    throw Error("Detection cancelled.");
  }
  objectReport(report) {
    const root = this.$("#proc-object-report");
    root.innerHTML = report ? `<section class="panel mt"><h2>Object filter applied</h2><p>${this.esc(report.prompt)}</p><p class="muted">${report.views.map((v) => `${this.esc(v.camera)}: ${v.instances} masks · ${v.selected_native_rows.toLocaleString()} native rows`).join(" · ")}</p><button type="button" class="button secondary small" data-proc="object-masks">Review image masks…</button></section>` : "";
  }
  objectMaskDialog() {
    const settings = structuredClone(this.recipe.steps.object_selection);
    const prompt = settings.prompt.trim();
    if (!prompt) throw Error("Enter an object description first.");
    const boxes = structuredClone(settings.source_scene_id === this.source.id ? settings.boxes : {});
    const reports = new Map(), images = new Map(), nextIds = new Map();
    for (const view of this.gridViews) nextIds.set(view.camera_id, Math.max(0, ...(boxes[view.camera_id] || []).map((b) => b.id))+1);
    let selected = this.gridViews[0].camera_id, busy = false, drag = null, timer = null;
    const choices = this.gridViews.map((v) => `<option value="${this.esc(v.camera_id)}">${this.esc(v.name)}</option>`).join("");
    this.options.modal("Detect and edit object boxes", `<div class="grid-picker"><p>Prompt: <strong>${this.esc(prompt)}</strong>. Delete an unwanted numbered box, or drag a box around a whole object to segment it with SAM. IDs belong to each camera view.</p><div class="object-editor-layout"><aside class="object-editor-tools"><div class="form-grid"><label class="field">Camera<select id="object-mask-view">${choices}</select></label><label class="field">DINO detector<select id="object-dino"><option value="tiny">Tiny</option><option value="large">Large · MM Grounding DINO</option></select></label><label class="field">SAM segmenter<select id="object-sam"><option value="b">ViT-B</option><option value="h">ViT-H · larger</option></select></label></div><div class="actions"><button type="button" class="button secondary small" id="object-redetect">Replace this view’s boxes · DINO</button><button type="button" class="button secondary small" id="object-clear">Clear this view</button></div><p id="object-mask-message" role="status" class="soft-note mt"></p><p id="object-mask-counts" class="muted mt"></p><small>Green shows retained mask pixels. Changing SAM rebuilds masks for the current boxes. Use Replace to run the selected DINO again. Clearing a view intentionally excludes it; it does not trigger detection.</small></aside><div class="object-editor-image"><canvas id="object-mask-image" aria-label="Draw and edit numbered object boxes"></canvas><div id="object-boxes" class="actions mt"></div></div></div></div>`, "Apply object filter", async () => {
      if (busy || timer || this.gridViews.some((v) => !reports.has(v.camera_id))) throw Error("Wait for all edited masks to finish.");
      this.recipe.steps.object_selection = { ...settings, enabled: true, prompt, source_scene_id: this.source.id, boxes };
      this.pose = this.viewer?.pose();
      this.render();
      this.schedule(0);
    });
    const body = document.querySelector("#dialog-body"), canvas = body.querySelector("#object-mask-image"), ctx = canvas.getContext("2d");
    const message = body.querySelector("#object-mask-message"), submit = document.querySelector("#dialog-submit");
    const dino = body.querySelector("#object-dino"), sam = body.querySelector("#object-sam");
    dino.value = settings.dino_variant; sam.value = settings.sam_variant;
    const valid = () => canvas.isConnected && document.querySelector("#dialog").open && this.alive;
    const controls = () => {
      if (!valid()) return;
      body.querySelectorAll("button").forEach((b) => { b.disabled = busy; });
      dino.disabled = sam.disabled = busy;
      submit.disabled = busy || !!timer || this.gridViews.some((v) => !reports.has(v.camera_id));
    };
    const paint = () => {
      if (!valid()) return;
      const view = this.gridViews.find((v) => v.camera_id === selected), report = reports.get(selected);
      canvas.width = view.width; canvas.height = view.height;
      const key = selected + ":" + (report?.key || "rgb");
      let image = images.get(key);
      if (!image) {
        image = new Image(); images.set(key, image); image.onload = paint;
        image.onerror = () => { if (valid()) message.textContent = "Image could not be loaded. Reopen this scene’s editor."; };
        image.src = report ? this.endpoint(`/${this.source.id}/segmentation-image/${encodeURIComponent(selected)}?key=${report.key}&boxes=0`) : view.image_url;
      }
      if (image.complete && image.naturalWidth) ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const draw = (box, label, color) => {
        ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = 2*view.width/640;
        ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);
        ctx.font = `${16*view.width/640}px sans-serif`; ctx.fillText(label,box[0]+3,Math.max(18,box[1]-4));
      };
      (boxes[selected] || []).forEach((item) => draw(item.box, String(item.id), item.origin === "manual" ? "#80eecc" : "#ffdf60"));
      if (drag) draw([Math.min(drag[0],drag[2]),Math.min(drag[1],drag[3]),Math.max(drag[0],drag[2]),Math.max(drag[1],drag[3])],"+","#80eecc");
      const list = body.querySelector("#object-boxes");
      list.innerHTML = (boxes[selected] || []).map((b) => `<button type="button" class="button secondary small" data-delete-object="${b.id}" data-object-box="${b.box.join(",")}">Delete box ${b.id}${b.origin === "manual" ? " · manual" : ""}</button>`).join("");
      list.querySelectorAll("[data-delete-object]").forEach((button) => {
        button.disabled = busy;
        button.onclick = () => {
          if (busy) return;
          boxes[selected] = boxes[selected].filter((b) => b.id !== Number(button.dataset.deleteObject));
          changed();
        };
      });
      body.querySelector("#object-mask-counts").textContent = this.gridViews.map((v) => `${v.name}: ${boxes[v.camera_id]?.length ?? "?"} boxes · ${reports.get(v.camera_id)?.instances ?? "pending"} masks`).join(" · ");
      controls();
    };
    const run = async (redetect = false, camera = null) => {
      if (busy || !valid()) return;
      busy = true; drag = null; message.textContent = "Preparing masks…"; controls();
      let completed = false;
      const requestBoxes = structuredClone(boxes);
      if (redetect) delete requestBoxes[camera];
      try {
        const result = await this.modelJob("object-masks", { prompt, dino_variant: settings.dino_variant, sam_variant: settings.sam_variant, boxes: requestBoxes, camera_id: camera }, message, valid);
        if (!valid()) return;
        for (const view of result.views) {
          reports.set(view.camera_id, view);
          boxes[view.camera_id] = view.detections.map((d) => ({ id: d.id, box: d.box_xyxy_rgb, origin: d.origin }));
          nextIds.set(view.camera_id, Math.max(nextIds.get(view.camera_id), ...boxes[view.camera_id].map((b) => b.id+1)));
        }
        completed = true;
        message.textContent = "Masks applied. Check every view; drag to add a box or delete one by ID. Empty views contribute no points.";
      } catch (error) {
        if (valid()) message.textContent = error.message;
      } finally {
        busy = false; paint();
        if (completed && valid() && this.gridViews.some((v) => !reports.has(v.camera_id))) run();
      }
    };
    const changed = () => {
      reports.delete(selected);
      clearTimeout(timer);
      timer = setTimeout(() => { timer = null; const missing = this.gridViews.filter((v) => !reports.has(v.camera_id)); run(false,missing.length === 1 ? missing[0].camera_id : null); },300);
      message.textContent = "Box changed; rebuilding this view’s SAM masks…";
      paint();
    };
    body.querySelector("#object-mask-view").onchange = (event) => { selected = event.target.value; drag = null; paint(); };
    body.querySelector("#object-redetect").onclick = () => { clearTimeout(timer); timer = null; reports.delete(selected); run(true,selected); };
    body.querySelector("#object-clear").onclick = () => { if (!busy) { boxes[selected] = []; changed(); } };
    const modelsChanged = () => {
      settings.dino_variant = dino.value; settings.sam_variant = sam.value;
      clearTimeout(timer); timer = null; reports.clear(); run();
    };
    dino.onchange = sam.onchange = modelsChanged;
    const position = (event) => {
      const rect = canvas.getBoundingClientRect();
      return [Math.max(0,Math.min(canvas.width,(event.clientX-rect.left)*canvas.width/rect.width)),Math.max(0,Math.min(canvas.height,(event.clientY-rect.top)*canvas.height/rect.height))];
    };
    canvas.onpointerdown = (event) => {
      if (event.button !== 0 || busy) return;
      if (!(selected in boxes)) { message.textContent = "Detect or clear this view before adding boxes."; return; }
      const p = position(event); drag = [...p,...p]; canvas.setPointerCapture(event.pointerId); event.preventDefault();
    };
    canvas.onpointermove = (event) => { if (drag) { drag.splice(2,2,...position(event)); paint(); } };
    canvas.onpointerup = (event) => {
      if (!drag) return;
      drag.splice(2,2,...position(event));
      const box = [Math.min(drag[0],drag[2]),Math.min(drag[1],drag[3]),Math.max(drag[0],drag[2]),Math.max(drag[1],drag[3])]; drag = null;
      if (box[2]-box[0] >= 4 && box[3]-box[1] >= 4 && boxes[selected].length < 32) {
        boxes[selected].push({ id: nextIds.get(selected), box, origin: "manual" }); nextIds.set(selected,nextIds.get(selected)+1); changed();
      } else { message.textContent = "Draw a box around the whole object; at most 32 per view."; paint(); }
    };
    canvas.onpointercancel = () => { drag = null; paint(); };
    paint(); run();
  }
  sphereReport(report) {
    const root = this.$("#proc-sphere-report");
    if (!report) {
      root.innerHTML = "";
      return;
    }
    const name = (id) =>
      this.esc(this.gridViews.find((v) => v.camera_id === id)?.name || id);
    const overlap = (checks) =>
      checks.map((c) =>
        c.forward?.p95_distance_m != null && c.reverse?.p95_distance_m != null
          ? (
              1000 *
              Math.max(c.forward.p95_distance_m, c.reverse.p95_distance_m)
            ).toFixed(2)
          : "insufficient",
      );
    const before = overlap(report.scene_overlap_before),
      after = overlap(report.scene_overlap_after);
    root.innerHTML = `<section class="panel mt"><h2>Tennis-ball alignment applied</h2><p class="muted">${name(report.reference_camera_id)} stays fixed. The same XYZ translation applies to every point of each other view.</p><div class="grid-table"><table><thead><tr><th>Camera</th><th>ΔX / ΔY / ΔZ (mm)</th><th>Radius (mm)</th><th>Surface RMS (mm)</th><th>Held-out center shift (mm)</th><th>Depth samples</th></tr></thead><tbody>${Object.entries(
      report.measurements,
    )
      .map(
        ([id, m]) =>
          `<tr><td>${name(id)}${id === report.reference_camera_id ? " · fixed" : ""}</td><td>${report.offsets_m[id].map((x) => (x * 1000).toFixed(2)).join(" / ")}</td><td>${m.radius_mm.toFixed(2)}${m.radius_fixed ? " · fixed" : " · fitted"}</td><td>${m.rms_mm.toFixed(2)}</td><td>${m.held_out_center_shift_max_mm.toFixed(2)}</td><td>${m.inlier_samples} / ${m.samples}</td></tr>`,
      )
      .join(
        "",
      )}</tbody></table></div><p class="muted mt">Whole-scene overlap p95 before → after: ${after.map((value, i) => `${before[i]} → ${value} mm`).join(" · ")}. These nearest-neighbor diagnostics depend on visibility. Ball centers coincide by construction, which is not an independent accuracy check. Partial-surface bias can remain; compare the grid and other objects before saving. Camera profiles and raw captures stay unchanged.</p></section>`;
  }
  sphereDialog() {
    if (this.gridViews.length < 2)
      throw Error("Ball alignment needs at least two views.");
    const settings = this.recipe.steps.sphere_alignment;
    const boxes = structuredClone(
      settings.source_scene_id === this.source.id ? settings.boxes : {},
    );
    let selected = this.gridViews[0].camera_id,
      busy = false,
      drag = null;
    const choices = this.gridViews
      .map(
        (v) =>
          `<option value="${this.esc(v.camera_id)}">${this.esc(v.name)}</option>`,
      )
      .join("");
    this.options.modal(
      "Align views with the tennis ball",
      `<div class="grid-picker"><p>The same ball and scene must stay stationary between camera captures. Inspect every view. Draw a tight box around the ball’s complete visible silhouette; green/yellow segmentation is controlled in the processing card. Applying ball alignment switches off grid alignment.</p><div class="form-grid mt"><label class="field">View to inspect<select id="sphere-view">${choices}</select></label><label class="field">Fixed reference camera<select id="sphere-reference">${choices}</select></label></div><div class="actions"><button type="button" id="sphere-detect" class="button secondary small">Auto-detect all balls</button><button type="button" id="sphere-clear" class="button secondary small">Clear this view</button></div><p id="sphere-message" role="status" aria-live="polite" class="soft-note mt"></p><canvas id="sphere-image" aria-label="Ball selection rectangle"></canvas><p id="sphere-counts" class="muted"></p><p class="muted">Free-radius fits use the configured limits; supply a measured radius in the processing card if available. Fits with insufficient support, poor geometry, or unstable centers are rejected.</p></div>`,
      "Apply ball alignment",
      async () => {
        if (busy) throw Error("Wait for detection to finish.");
        if (this.gridViews.some((v) => !boxes[v.camera_id]))
          throw Error("Select the ball in every camera view.");
        settings.boxes = boxes;
        settings.reference_camera_id = reference.value;
        settings.source_scene_id = this.source.id;
        settings.enabled = true;
        this.recipe.steps.grid_alignment.enabled = false;
        this.pose = this.viewer.pose();
        this.render();
        this.schedule(0);
      },
    );
    const body = document.querySelector("#dialog-body"),
      canvas = body.querySelector("#sphere-image"),
      ctx = canvas.getContext("2d");
    const reference = body.querySelector("#sphere-reference"),
      message = body.querySelector("#sphere-message");
    reference.value = settings.reference_camera_id || this.gridReference;
    const images = new Map();
    const paint = () => {
      if (!canvas.isConnected || !this.alive) return;
      const view = this.gridViews.find((v) => v.camera_id === selected);
      canvas.width = view.width;
      canvas.height = view.height;
      const image = images.get(selected);
      if (!image) {
        const img = new Image();
        images.set(selected, img);
        img.onload = paint;
        img.onerror = () =>
          (message.textContent = "Reference image could not be loaded.");
        img.src = view.image_url;
      } else if (image.complete && image.naturalWidth)
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const box = drag
        ? [
            Math.min(drag[0], drag[2]),
            Math.min(drag[1], drag[3]),
            Math.max(drag[0], drag[2]),
            Math.max(drag[1], drag[3]),
          ]
        : boxes[selected];
      if (box) {
        ctx.strokeStyle = "#ffdf60";
        ctx.lineWidth = (2 * view.width) / 640;
        ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
      }
      body.querySelector("#sphere-counts").textContent = this.gridViews
        .map(
          (v) =>
            `${v.name}: ${boxes[v.camera_id] ? "selected" : "not selected"}`,
        )
        .join(" · ");
    };
    body.querySelector("#sphere-view").onchange = (e) => {
      selected = e.target.value;
      drag = null;
      paint();
    };
    body.querySelector("#sphere-clear").onclick = () => {
      delete boxes[selected];
      paint();
    };
    body.querySelector("#sphere-detect").onclick = async () => {
      if (busy) return;
      busy = true;
      for (const b of body.querySelectorAll("button,select")) b.disabled = true;
      message.textContent = "Finding green/yellow balls in the saved images…";
      try {
        const result = await this.api(
          this.endpoint(`/${this.source.id}/sphere-detect`),
          {},
        );
        Object.assign(boxes, result.boxes);
        message.textContent = Object.keys(result.errors).length
          ? Object.entries(result.errors)
              .map(([id, error]) => `Camera ${id}: ${error}`)
              .join(" · ")
          : "Inspect each box, then apply alignment.";
      } catch (error) {
        message.textContent = error.message;
      } finally {
        busy = false;
        if (canvas.isConnected) {
          for (const b of body.querySelectorAll("button,select"))
            b.disabled = false;
          paint();
        }
      }
    };
    const position = (e) => {
      const r = canvas.getBoundingClientRect();
      return [
        Math.max(
          0,
          Math.min(
            canvas.width,
            ((e.clientX - r.left) * canvas.width) / r.width,
          ),
        ),
        Math.max(
          0,
          Math.min(
            canvas.height,
            ((e.clientY - r.top) * canvas.height) / r.height,
          ),
        ),
      ];
    };
    canvas.onpointerdown = (e) => {
      if (busy || e.button !== 0) return;
      const p = position(e);
      drag = [...p, ...p];
      canvas.setPointerCapture(e.pointerId);
      e.preventDefault();
    };
    canvas.onpointermove = (e) => {
      if (!drag) return;
      const p = position(e);
      drag[2] = p[0];
      drag[3] = p[1];
      paint();
    };
    canvas.onpointerup = (e) => {
      if (!drag) return;
      const p = position(e);
      drag[2] = p[0];
      drag[3] = p[1];
      const box = [
        Math.min(drag[0], drag[2]),
        Math.min(drag[1], drag[3]),
        Math.max(drag[0], drag[2]),
        Math.max(drag[1], drag[3]),
      ];
      drag = null;
      if (box[2] - box[0] >= 4 && box[3] - box[1] >= 4) {
        boxes[selected] = box;
        message.textContent =
          "Ball region selected. Inspect every camera view.";
      } else
        message.textContent = "Drag a box around the complete visible ball.";
      paint();
    };
    canvas.onpointercancel = () => {
      drag = null;
      paint();
    };
    message.textContent =
      "Auto-detect the green ball, or drag a tight box in each view.";
    paint();
  }
  gridReport(report) {
    const root = this.$("#proc-grid-report");
    if (!report) {
      root.innerHTML = "";
      return;
    }
    const name = (id) =>
      this.esc(this.gridViews.find((v) => v.camera_id === id)?.name || id);
    const f = (value) => value.toFixed(2);
    const overlap = (checks) =>
      checks.map((c) =>
        c.forward?.p95_distance_m != null && c.reverse?.p95_distance_m != null
          ? Math.max(
              c.forward.p95_distance_m || 0,
              c.reverse.p95_distance_m || 0,
            ) * 1000
          : null,
      );
    const before = overlap(report.scene_overlap_before),
      after = overlap(report.scene_overlap_after);
    const rigid = report.rotation_applied;
    root.innerHTML = `<section class="panel mt"><h2>Grid alignment applied</h2><p class="muted">${name(report.reference_camera_id)} stays fixed. ${rigid ? "Rotation + translation" : "Translation only"} fitted to measured centers; camera profiles stay unchanged.</p><div class="grid-table"><table><thead><tr><th>Camera</th><th>${rigid ? "Shift at grid center" : "ΔX / ΔY / ΔZ"} (mm)</th>${rigid ? "<th>Rotation (°)</th><th>Translation-only RMS (mm)</th>" : ""}<th>Grid RMS before → after (mm)</th><th>Held-out ${rigid ? "RMS / " : ""}max (mm)</th></tr></thead><tbody>${Object.entries(
      report.views,
    )
      .map(
        ([id, v]) =>
          `<tr><td>${name(id)}${id === report.reference_camera_id ? " · fixed" : ""}</td><td>${(v.centroid_shift_m || v.translation_m).map((x) => f(x * 1000)).join(" / ")}</td>${rigid ? `<td>${f(v.rotation_deg)}</td><td>${f(v.translation_only_rms_mm)}</td>` : ""}<td>${f(v.before_rms_mm)} → ${f(v.after_rms_mm)}</td><td>${rigid ? f(v.leave_one_out_rms_mm) + " / " : ""}${f(v.leave_one_out_max_mm)}</td></tr>`,
      )
      .join("")}</tbody></table></div>${
      rigid
        ? `<p class="muted mt">Held-out RMS, translation → rigid: ${Object.entries(
            report.views,
          )
            .filter(([id]) => id !== report.reference_camera_id)
            .map(
              ([id, v]) =>
                `${name(id)} ${f(v.translation_only_leave_one_out_rms_mm)} → ${f(v.leave_one_out_rms_mm)} mm`,
            )
            .join(
              " · ",
            )}. Largest change in fitted rotation when one center is omitted: ${f(Math.max(...Object.values(report.views).map((v) => v.leave_one_out_rotation_spread_deg)))}°. Grid shift is measured at the sheet center; the saved R/t transform applies to the whole view without scale changes.</p>`
        : ""
    }<p class="muted mt">Whole-scene overlap p95 before → after: ${after.map((v, i) => (before[i] == null || v == null ? "insufficient overlap" : `${f(before[i])} → ${f(v)} mm`)).join(" · ")}. Nearest-neighbor diagnostics depend on visibility; the held-out grid check reuses this capture and is not an independent accuracy measurement.</p></section>`;
  }
  gridDialog() {
    if (this.gridViews.length < 2)
      throw Error("Grid alignment needs at least two camera views.");
    const settings = this.recipe.steps.grid_alignment;
    let pixels = structuredClone(
      settings.source_scene_id === this.source.id ? settings.pixels : {},
    );
    let selected = this.gridViews[0].camera_id,
      busy = false;
    const choices = this.gridViews
      .map(
        (v) =>
          `<option value="${this.esc(v.camera_id)}">${this.esc(v.name)}</option>`,
      )
      .join("");
    this.options.modal(
      "Align views with the captured grid",
      `<div class="grid-picker"><p>The same sheet must stay still between camera captures. Check all nine dots in each view. Click inside a black square to refine its center; automatic matching uses the saved shared frame as an orientation prior. For explicit matches, choose same physical click order and click the same square as number 1, 2, … 9 in every view. The fit uses measured 3D centers, never the nominal 57 mm spacing.</p><div class="form-grid mt"><label class="field">View to inspect<select id="grid-view">${choices}</select></label><label class="field">Fixed reference camera<select id="grid-reference">${choices}</select></label></div><label class="field">Square correspondence<select id="grid-matching"><option value="shared_frame">Automatic · use current calibration</option><option value="ordered">Same physical click order · manual</option></select></label><div class="actions"><button type="button" class="button secondary small" id="grid-detect">Auto-detect all views</button><button type="button" class="button secondary small" id="grid-undo">Undo last dot</button><button type="button" class="button secondary small" id="grid-clear">Clear this view</button></div><p id="grid-message" role="status" aria-live="polite" class="soft-note mt"></p><canvas id="grid-image" aria-label="Captured grid selection"></canvas><p id="grid-counts" class="muted"></p><p class="muted">The complete saved burst is used for depth measurements. Excessive shifts, ambiguous matches, unstable depth, or nonuniform errors are rejected. Review the preview diagnostics before saving.</p></div>`,
      "Apply grid alignment",
      async () => {
        if (busy) throw Error("Wait for grid detection to finish.");
        if (this.gridViews.some((v) => pixels[v.camera_id]?.length !== 9))
          throw Error("Mark or detect nine centers in every camera view.");
        settings.pixels = pixels;
        settings.matching = matching.value;
        this.recipe.steps.sphere_alignment.enabled = false;
        settings.reference_camera_id = reference.value;
        settings.source_scene_id = this.source.id;
        settings.enabled = true;
        this.pose = this.viewer.pose();
        this.render();
        this.schedule(0);
      },
    );
    const body = document.querySelector("#dialog-body"),
      canvas = body.querySelector("#grid-image"),
      ctx = canvas.getContext("2d");
    const message = body.querySelector("#grid-message"),
      reference = body.querySelector("#grid-reference"),
      matching = body.querySelector("#grid-matching");
    matching.value = settings.matching || "shared_frame";
    const detectState = () => {
      body.querySelector("#grid-detect").disabled =
        matching.value === "ordered";
    };
    reference.value = settings.reference_camera_id || this.gridReference;
    const images = new Map();
    const paint = () => {
      if (!canvas.isConnected || !this.alive) return;
      const view = this.gridViews.find((v) => v.camera_id === selected);
      canvas.width = view.width;
      canvas.height = view.height;
      const image = images.get(selected);
      if (!image) {
        const img = new Image();
        images.set(selected, img);
        img.onload = paint;
        img.onerror = () => {
          message.textContent = "Reference image could not be loaded.";
        };
        img.src = view.image_url;
      } else if (image.complete && image.naturalWidth) {
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        const scale = canvas.width / 640;
        (pixels[selected] || []).forEach((p, i) => {
          ctx.beginPath();
          ctx.arc(p[0], p[1], 4 * scale, 0, 2 * Math.PI);
          ctx.strokeStyle = "#ffdf60";
          ctx.lineWidth = 1.5 * scale;
          ctx.stroke();
          ctx.font = `bold ${12 * scale}px sans-serif`;
          ctx.fillStyle = "#ffdf60";
          ctx.strokeStyle = "#000";
          ctx.lineWidth = 2 * scale;
          ctx.strokeText(String(i + 1), p[0] + 5 * scale, p[1] - 5 * scale);
          ctx.fillText(String(i + 1), p[0] + 5 * scale, p[1] - 5 * scale);
        });
      }
      body.querySelector("#grid-counts").textContent = this.gridViews
        .map((v) => `${v.name}: ${pixels[v.camera_id]?.length || 0}/9`)
        .join(" · ");
    };
    const work = async (action) => {
      if (busy) return;
      busy = true;
      for (const button of body.querySelectorAll("button, select"))
        button.disabled = true;
      message.textContent = "Checking the saved reference images…";
      try {
        await action();
      } catch (error) {
        message.textContent = error.message;
      } finally {
        busy = false;
        if (canvas.isConnected) {
          for (const button of body.querySelectorAll("button, select"))
            button.disabled = false;
          detectState();
          paint();
        }
      }
    };
    body.querySelector("#grid-view").onchange = (event) => {
      selected = event.target.value;
      paint();
    };
    matching.onchange = () => {
      pixels = {};
      detectState();
      message.textContent =
        matching.value === "ordered"
          ? "Selections cleared. Click the same physical nine squares in the same order in each view. Automatic detection is disabled in this mode."
          : "Selections cleared. Automatic matching uses your saved calibration; inspect the target and preview.";
      paint();
    };
    body.querySelector("#grid-detect").onclick = () =>
      work(async () => {
        const detected = await this.api(
          this.endpoint(`/${this.source.id}/grid-detect`),
          {},
        );
        Object.assign(pixels, detected.pixels);
        message.textContent = Object.keys(detected.errors).length
          ? Object.entries(detected.errors)
              .map(([id, error]) => `Camera ${id}: ${error}`)
              .join(" · ")
          : "Nine centers detected in every view. Inspect the dots before applying.";
      });
    body.querySelector("#grid-undo").onclick = () => {
      pixels[selected]?.pop();
      paint();
    };
    body.querySelector("#grid-clear").onclick = () => {
      pixels[selected] = [];
      paint();
    };
    canvas.onclick = (event) =>
      work(async () => {
        if (pixels[selected]?.length >= 9)
          throw Error(
            "Nine centers already marked. Undo or clear to change them.",
          );
        const rect = canvas.getBoundingClientRect();
        const refined = await this.api(
          this.endpoint(`/${this.source.id}/grid-refine`),
          {
            camera_id: selected,
            pixel: [
              ((event.clientX - rect.left) * canvas.width) / rect.width,
              ((event.clientY - rect.top) * canvas.height) / rect.height,
            ],
          },
        );
        if (
          (pixels[selected] || []).some(
            (p) =>
              Math.hypot(p[0] - refined.pixel[0], p[1] - refined.pixel[1]) < 5,
          )
        )
          throw Error("That square is already marked.");
        (pixels[selected] ||= []).push(refined.pixel);
        message.textContent =
          "Square center marked. Select all nine squares in each view.";
      });
    message.textContent =
      matching.value === "ordered"
        ? "Click the same physical nine squares in the same order in every view."
        : "Choose Auto-detect all views, or mark each black square manually. Numbers are per-view labels; matching uses the current calibration.";
    detectState();
    paint();
  }
  presetDialog(overwrite) {
    const previous = overwrite
      ? this.catalog.presets.find((p) => p.id === this.presetId)
      : null;
    if (overwrite && !previous) return;
    this.options.modal(
      overwrite ? "Edit / overwrite preset" : "Save processing preset",
      `<label class="field">Preset name<input name="name" maxlength="100" required value="${this.esc(previous?.name || "")}"></label><label class="check-field"><input name="geometry" type="checkbox" ${previous?.include_geometry ? "checked" : ""}><span>Include XYZ crop, polygon, and picked-plane geometry. Spatial selections are tied to this capture’s shared frame.</span></label><p class="muted">Grid, ball and object boxes are always excluded because they belong to one capture. Saved cloud revisions keep their own settings when this preset changes.</p>`,
      overwrite ? "Overwrite preset" : "Save preset",
      async (form) => {
        const recipe = this.editableRecipe(this.recipe);
        recipe.spatial_frame_id = this.source.shared_frame_id;
        const saved = await this.api("/api/processing/presets", {
          id: previous?.id,
          revision: previous?.revision,
          name: form.get("name"),
          recipe,
          include_geometry: form.has("geometry"),
        });
        this.catalog = await this.api("/api/processing/presets");
        this.presetId = saved.id;
        // A preset without spatial geometry intentionally differs from an active crop.
        this.presetBaseline = JSON.stringify(saved.recipe);
        this.$("#proc-preset").innerHTML = this.presetOptions();
        this.presetState();
        this.remember();
        this.options.toast("Preset saved.");
      },
    );
  }
  deletePreset() {
    const preset = this.catalog.presets.find((p) => p.id === this.presetId);
    if (!preset) return;
    this.options.modal(
      "Delete processing preset?",
      `<p>Delete “${this.esc(preset.name)}”?</p><p class="muted mt">Saved clouds and the current processing settings are preserved.</p>`,
      "Delete preset",
      async () => {
        await this.api("/api/processing/presets/" + preset.id + "/delete", {
          revision: preset.revision,
        });
        this.catalog = await this.api("/api/processing/presets");
        this.presetId = "";
        this.presetBaseline = null;
        this.$("#proc-preset").innerHTML = this.presetOptions();
        this.presetState();
        this.remember();
        this.options.toast("Preset deleted.");
      },
    );
  }
  destroy() {
    this.remember();
    this.alive = false;
    this.sequence++;
    clearTimeout(this.timer);
    this.viewer?.destroy();
    this.root.onclick = this.root.oninput = this.root.onchange = null;
  }
};
