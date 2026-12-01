"use strict";
// Shared native-image ball box editor for scene processing and camera calibration.
window.openBallBoxDialog = function(options) {
  const esc = (v) => String(v??" ").replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const boxes = structuredClone(options.boxes || {});
  for (const view of options.views) boxes[view.camera_id] ||= [];
  let selected = options.views[0].camera_id, drag = null, detecting = false;
  const choices = options.views.map((v) => `<option value="${esc(v.camera_id)}">${esc(v.name)}</option>`).join("");
  const fittingHint = options.fittingHint || "Original depth fitting runs first, then a connected depth cap. SAM ViT-B runs only if both depth methods fail. Unreliable balls are skipped. Each camera needs three valid matches to the reference to be refined.";
  options.modal(
    options.title || "Mark three or more balls",
    `<div class="grid-picker"><p>Drag a separate box around each <strong>whole visible ball</strong>, with a small margin outside its outer edge. Background at the corners is fine. Mark every visible reference ball; cameras may have different counts and drawing order does not matter. All balls must have the configured circumference.</p><div class="form-grid mt"><label class="field">View to inspect<select id="multi-ball-view">${choices}</select></label><label class="field">Fixed reference camera<select id="multi-ball-reference">${choices}</select></label></div><div class="actions"><button type="button" class="button secondary small" id="multi-ball-suggest">Suggest / replace boxes · DINO</button><button type="button" class="button secondary small" id="multi-ball-undo">Undo last box</button><button type="button" class="button secondary small" id="multi-ball-clear">Clear this view</button></div><p id="multi-ball-message" role="status" aria-live="polite" class="soft-note mt"></p><canvas id="multi-ball-image" aria-label="Draw ball bounding boxes"></canvas><div id="multi-ball-boxes" class="actions mt"></div><p id="multi-ball-counts" class="muted mt"></p><p class="muted">Keep at least three balls spread across a triangle. ${esc(fittingHint)} Use Delete to remove an incorrect box, then draw its replacement. Fitting, matching and rigid alignment run automatically after Apply.</p></div>`,
    options.submitLabel || "Apply multi-ball alignment",
    async () => {
      const fixed = reference.value || options.reference;
      if (options.views.some(v=>v.camera_id===fixed) && (boxes[fixed]?.length || 0)<3)
        throw Error("Mark at least three balls in the reference view. Other views may have different counts.");
      await options.onApply(boxes, fixed);
    },
  );
  const body = document.querySelector("#dialog-body"), canvas = body.querySelector("#multi-ball-image"), ctx = canvas.getContext("2d");
  const reference = body.querySelector("#multi-ball-reference"), message = body.querySelector("#multi-ball-message");
  reference.value = options.lockedReference || options.reference;
  reference.disabled = !!options.lockedReference;
  if (options.showReference === false) reference.closest("label").hidden = true;
  const images = new Map();
  const paint = () => {
    if (!canvas.isConnected || !options.isAlive()) return;
    const view = options.views.find((v) => v.camera_id === selected);
    canvas.width = view.width; canvas.height = view.height;
    let image = images.get(selected);
    if (!image) {
      image = new Image(); images.set(selected, image);
      image.onload = paint;
      image.onerror = () => { message.textContent = "Reference image could not be loaded."; };
      image.src = view.image_url;
    }
    if (image.complete && image.naturalWidth) ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const draw = (box, label, color) => {
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2*view.width/640;
      ctx.strokeRect(box[0], box[1], box[2]-box[0], box[3]-box[1]);
      ctx.font = `${16*view.width/640}px sans-serif`;
      ctx.fillText(label, box[0]+3, Math.max(18, box[1]-4));
    };
    (boxes[selected] || []).forEach((box, i) => draw(box, String(i+1), "#ffdf60"));
    if (drag) draw([Math.min(drag[0],drag[2]), Math.min(drag[1],drag[3]), Math.max(drag[0],drag[2]), Math.max(drag[1],drag[3])], "+", "#80eecc");
    body.querySelector("#multi-ball-counts").textContent = options.views.map((v) => `${v.name}: ${boxes[v.camera_id]?.length || 0} balls`).join(" · ");
    const list = body.querySelector("#multi-ball-boxes");
    list.innerHTML = (boxes[selected] || []).map((_, i) => `<button type="button" class="button secondary small" data-delete-ball="${i}">Delete ball ${i+1}</button>`).join("");
    list.querySelectorAll("[data-delete-ball]").forEach((button) => { button.disabled = detecting; button.onclick = () => { if (detecting) return; boxes[selected].splice(Number(button.dataset.deleteBall), 1); paint(); }; });
  };
  body.querySelector("#multi-ball-view").onchange = (event) => { selected = event.target.value; drag = null; paint(); };
  body.querySelector("#multi-ball-undo").onclick = () => { boxes[selected]?.pop(); paint(); };
  body.querySelector("#multi-ball-clear").onclick = () => { boxes[selected] = []; drag = null; paint(); };
  const position = (event) => {
    const rect = canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(canvas.width,(event.clientX-rect.left)*canvas.width/rect.width)), Math.max(0,Math.min(canvas.height,(event.clientY-rect.top)*canvas.height/rect.height))];
  };
  canvas.onpointerdown = (event) => {
    if (event.button !== 0 || detecting) return;
    const p = position(event); drag = [...p, ...p];
    canvas.setPointerCapture(event.pointerId); event.preventDefault();
  };
  canvas.onpointermove = (event) => { if (drag) { drag.splice(2,2,...position(event)); paint(); } };
  canvas.onpointerup = (event) => {
    if (!drag) return;
    drag.splice(2,2,...position(event));
    const box = [Math.min(drag[0],drag[2]),Math.min(drag[1],drag[3]),Math.max(drag[0],drag[2]),Math.max(drag[1],drag[3])];
    drag = null;
    if (box[2]-box[0] >= 4 && box[3]-box[1] >= 4) {
      boxes[selected] ||= [];
      if (boxes[selected].length < 32) boxes[selected].push(box);
      message.textContent = "Box added. Mark the visible reference balls in each view, then Apply. Counts can differ.";
    } else message.textContent = "Drag a box around the whole ball.";
    paint();
  };
  canvas.onpointercancel = () => { drag = null; paint(); };
  const suggest = async () => {
    if (detecting) return;
    detecting = true;
    message.textContent = "Requesting ball suggestions…";
    drag = null;
    const submit = document.querySelector("#dialog-submit");
    const valid = () => canvas.isConnected && document.querySelector("#dialog").open && options.isAlive();
    submit.disabled = true;
    canvas.style.pointerEvents = "none";
    body.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      const result = await options.suggest(message, valid);
      if (!valid()) return;
      for (const view of options.views) boxes[view.camera_id] = result.boxes[view.camera_id] || [];
      paint();
      const counts = options.views.map((v) => boxes[v.camera_id].length);
      message.textContent = "Suggestions ready. Check every view, delete false detections or draw missing balls." +
        (counts.some((n) => n < 3) ? " A camera with fewer than three valid reference matches will keep its current pose." : " Counts can differ; each camera uses its valid reference matches.");
    } catch (error) {
      if (valid()) message.textContent = "Automatic suggestions failed: " + error.message + " You can still draw boxes by hand.";
    } finally {
      detecting = false;
      if (canvas.isConnected) {
        canvas.style.pointerEvents = "";
        body.querySelectorAll("button").forEach((b) => { b.disabled = false; });
        submit.disabled = false;
      }
    }
  };
  body.querySelector("#multi-ball-suggest").onclick = suggest;
  message.textContent = "Draw three or more ball boxes in each camera view, or request suggestions.";
  paint();
  if (options.autoSuggest !== false && options.views.every((v) => !(boxes[v.camera_id]?.length))) suggest();
};
