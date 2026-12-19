"use strict";
window.CameraRefinementPanel = class CameraRefinementPanel {
  constructor(root, options) {
    this.root=root;this.options=options;this.api=options.api;this.alive=true;
    this.key='camera-refinement-ui-'+options.workspaceId;
    try { this.draft=JSON.parse(localStorage.getItem(this.key)||'{}'); } catch { this.draft={}; }
    this.load().catch(e=>this.error(e));
  }
  esc(value) { return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]); }
  endpoint(suffix='') { return `/api/workspaces/${this.options.workspaceId}/camera-refinement${suffix}`; }
  error(error) { if(this.alive)this.options.toast(error.message||String(error),true); }
  remember() { localStorage.setItem(this.key,JSON.stringify(this.draft)); }
  async load() {
    const state=await this.api(this.endpoint());if(!this.alive)return;
    this.state=state;this.session=state.session;
    const cameras=this.session?.camera_ids||state.eligible;
    if(!cameras.includes(this.draft.camera))this.draft.camera=cameras[0];
    const pending=this.session?.pending;
    if(pending?.captures[this.draft.camera]) this.draft.camera=cameras.find(c=>!pending.captures[c])||this.draft.camera;
    this.remember();this.render();
    const reviewKey=pending?.id+':'+Object.values(pending?.captures||{}).sort().join(',');
    if (pending && this.session.status==='collecting' && !state.busy && this.session.application_run_id===state.run_id
        && cameras.every(c=>pending.captures[c]) && this.draft.reviewedRound!==reviewKey && !document.querySelector('#dialog').open) this.editBoxes();
  }
  button(label,action,disabled=false,style='secondary') { return `<button type="button" class="button ${style} small" data-cr="${action}" ${disabled?'disabled':''}>${label}</button>`; }
  name(id) { return this.esc(this.state.workspace.cameras[id]?.name||id); }
  async action(name,extra={}) {
    await this.api(this.endpoint(`/${this.session.id}/action`),{action:name,...extra});
    await this.options.afterChange();await this.load();
  }
  async job(name,extra={}) {
    const job=await this.api(this.endpoint(`/${this.session.id}/jobs`),{action:name,...extra});
    this.options.onJob(job);
  }
  metrics(report,prediction) {
    if(!report)return '';
    const number=v=>Number.isFinite(v)?v.toFixed(2):'—';
    const pooled=folds=>{const errors=folds.flatMap(f=>f.errors_mm||[]);return errors.length?Math.sqrt(errors.reduce((a,x)=>a+x*x,0)/errors.length):null;};
    const rows=Object.entries(report.views).map(([id,v])=>`<tr><td>${this.name(id)}<small> · ${id===report.reference_camera_id?'Fixed reference':v.skipped?'Kept starting profile':'Refined'}</small></td><td>${v.points}</td><td>${number(v.before_rms_mm)} mm</td><td>${number(v.rms_mm)} / ${number(v.max_mm)} mm</td><td>${number(v.leave_one_ball_out_rms_mm)} mm</td><td>${number(pooled(v.leave_one_round_out))} mm</td><td>${number(v.rotation_deg)}° / ${number(v.shift_mm)} mm</td></tr>`).join('');
    const failures=(report.measurement_failures||[]).map(f=>`<li>Round ${f.round_index}, ${this.name(f.camera_id)}, box ${f.box_id}: ${this.esc(f.error)}</li>`).join('');
    return `<section class="panel mt"><div class="section-line"><h3>All-round ball fit · ${report.rounds} ${report.rounds===1?'round':'rounds'}</h3><span class="badge ${report.numerical_checks_passed?'good':'warn'}">${this.session?.status==='saved'?'Saved':report.numerical_checks_passed?(report.partial_refinement?'Partial refinement ready':'Ready to save'):'Review fit / add matches'}</span></div><p>Each camera uses <strong>all of its valid reference matches</strong> across accepted rounds. Cameras without three reliable, well-spread matches keep their starting profiles. Grid points and scale are excluded.</p><div class="grid-table"><table><thead><tr><th>Camera</th><th>Matched centers</th><th>Grid-seed RMS</th><th>Fit RMS / max</th><th>Leave one ball out RMS</th><th>Leave one round out RMS</th><th>Rotation / shift</th></tr></thead><tbody>${rows}</tbody></table></div>${prediction?`<p class="soft-note mt">New-round prediction using only earlier rounds: ${Object.entries(prediction).filter(([id])=>id!==report.reference_camera_id).map(([id,m])=>`${this.name(id)} ${number(m.rms_mm)} mm RMS`).join(' · ')}.</p>`:''}<p class="muted mt">Save limits: ${report.save_limits?.rms_mm??20} mm RMS, ${report.save_limits?.max_mm??40} mm maximum error, ${report.save_limits?.rotation_deg??15}° rotation. Held-out errors are advisory; a dash means insufficient data for that check. Height span: ${number(report.height_span_mm)} mm. The final fit uses every accepted valid correspondence; these checks do not certify physical accuracy.</p>${report.warnings.map(m=>`<div class="notice mt">${this.esc(m)}</div>`).join('')}${failures?`<details class="mt"><summary>Skipped ball measurements</summary><ul>${failures}</ul></details>`:''}<details class="mt"><summary>Per-round held-out checks</summary>${Object.entries(report.views).filter(([id])=>id!==report.reference_camera_id).map(([id,v])=>`<p>${this.name(id)}: ${v.leave_one_round_out.map(f=>`round ${f.round_index}: ${number(f.rms_mm)} mm`).join(' · ')||'Add another round to check transfer.'}</p>`).join('')}</details></section>`;
  }
  render() {
    const s=this.session,w=this.state.workspace,busy=this.state.busy;
    const current=s&&s.shared_frame_id===w.shared_frame.id&&!this.state.stale_reason&&!['cancelled','restored'].includes(s.status);
    const eligible=this.state.eligible;
    const options=(ids,selected)=>ids.map(id=>`<option value="${this.esc(id)}" ${id===selected?'selected':''}>${this.name(id)}</option>`).join('');
    let html=`<section class="panel"><div class="eyebrow mb">OPTIONAL · AFTER GRID CALIBRATION</div><h2>Refine camera calibration with tennis balls</h2><p class="muted mt">The grid defines the shared frame first. Keep one reference camera fixed, then use three or more equal-size balls to refine the other camera poses. Rearrange balls between rounds, including different heights. Keep every target still until all views of one round are captured.</p>`;
    if(!current) {
      if(this.state.stale_reason)html+=`<div class="notice mt">Previous refinement: ${this.esc(this.state.stale_reason)}. Start a new refinement after completing any required camera calibration.</div>`;
      const locked=w.robot_reference_camera_id;
      const reference=locked||(eligible.includes(this.draft.reference)?this.draft.reference:this.state.preferred_reference)||eligible[0];
      html+=eligible.length<2?'<p class="soft-note mt">Save grid initialization for at least two cameras to enable this optional step. You can keep using grid calibration alone.</p>':`<div class="form-grid mt"><label class="field">Fixed reference camera<select id="cr-reference" ${locked?'disabled':''}>${options(eligible,reference)}</select></label><label class="field">Circumference of every ball (mm)<input id="cr-circumference" type="number" min="60" max="600" step="any" value="${this.esc(this.draft.circumference||210)}"></label></div><div class="actions">${eligible.map(id=>`<label class="check-field"><input data-cr-camera="${this.esc(id)}" type="checkbox" checked ${id===locked?'disabled':''}><span>${this.name(id)}</span></label>`).join('')}</div><div class="actions mt">${this.button('Start optional ball rounds','start',busy,'primary')}<span class="muted">Or skip this step and keep the current grid calibration.</span></div>`;
    } else {
      const resumed=s.application_run_id===this.state.run_id;
      const pending=s.pending;
      html+=`<p class="soft-note mt">Reference: <strong>${this.name(s.reference_camera_id)}</strong> · ${s.circumference_mm} mm circumference · ${s.rounds.length} accepted ${s.rounds.length===1?'round':'rounds'}. Camera profiles change only when you save.</p>`;
      if(!resumed)html+=`<div class="notice mt">The application restarted. Confirm camera mountings above, then resume.${pending&&Object.keys(pending.captures).length?'<label class="check-field"><input type="checkbox" id="cr-unchanged"><span>The partly captured ball arrangement has not moved</span></label>':''}${this.button('Resume refinement','resume',busy)}</div>`;
      if(s.status==='saved')html+=`<div class="notice info mt">Ball refinement saved. The reference camera profile and shared-frame origin are unchanged. New captures use the refined poses.</div><div class="actions mt">${this.button('Restore starting camera calibration','restore-grid',busy||!resumed)}${this.button('Start new ball rounds','restart',busy||!resumed)}</div>`;
      else if(pending) {
        const camera=this.draft.camera||s.camera_ids[0],connected=this.options.connected(camera);
        const captured=pending.captures[camera],all=s.camera_ids.every(c=>pending.captures[c]);
        html+=`<h3 class="mt">Ball round ${pending.index}</h3><div class="notice info mt">${all?'All camera views are captured. Review the suggested boxes, then measure this round.':'Place three or more balls in a broad triangle. Capture each selected camera in turn; keep the balls and mounts stationary between views.'}</div><label class="field mt">Camera to capture<select id="cr-camera">${options(s.camera_ids,camera)}</select></label><p class="muted">${s.camera_ids.map(c=>`${this.name(c)}: ${pending.captures[c]?'captured · '+(pending.boxes[c]?.length||0)+' boxes':(this.options.connected(c)?'USB connected · capture needed':'USB missing · capture needed')}`).join(' · ')}</p>${captured?`<img class="mask-overlay mt" src="${this.state.views.find(v=>v.camera_id===camera)?.image_url}" alt="Ball calibration capture">`:''}${pending.suggestion_errors[camera]?`<div class="notice mt">Suggestions unavailable: ${this.esc(pending.suggestion_errors[camera])}. You can draw boxes manually.</div>`:''}<label class="check-field"><input type="checkbox" id="cr-stationary" checked><span>All targets and camera mounts remain stationary within this round</span></label><div class="actions mt">${this.button('Capture & process all connected Kinects','capture-all',busy||!resumed,'primary')}${this.button(captured?'Retake this camera':'Capture this camera','capture',busy||!resumed||!connected)}${this.button('Review / edit ball boxes','boxes',busy||!resumed||!this.state.views.length)}${this.button('Measure round & preview fit','fit',busy||!resumed||!all)}${this.button('Discard this round','discard-round',busy)}</div>${!connected?'<p class="muted">Connect this camera’s assigned Kinect. USB connections can be switched between captures.</p>':''}`;
        if(s.status==='review')html+=`<div class="actions mt">${this.button('Accept this round','accept',busy||!resumed,'primary')}<span class="muted">Review the metrics below before accepting. More rounds can be added afterward.</span></div>`;
      } else html+=`<div class="actions mt">${this.button('Add another ball round','next',busy||!resumed)}${this.button('Review / correct last round','review-last',busy||!resumed)}${this.button('Save refined camera calibration','save',busy||!resumed||!s.report?.numerical_checks_passed,'primary')}</div>`;
      if(s.status!=='saved')html+=`<div class="actions mt">${this.button('Discard refinement · keep active profiles','cancel',busy)}</div>`;
    }
    html+='</section>';
    if(current)html+=this.metrics(s.pending?.report||s.report,s.pending?.prediction_from_previous_rounds);
    this.root.innerHTML=html;
    this.root.onclick=e=>this.click(e).catch(error=>this.error(error));
    this.root.onchange=e=>{if(e.target.id==='cr-camera'){this.draft.camera=e.target.value;this.remember();this.render();}if(e.target.id==='cr-reference'){this.draft.reference=e.target.value;this.remember();}};
  }
  async click(event) {
    const button=event.target.closest('[data-cr]');if(!button||button.disabled)return;
    const action=button.dataset.cr;
    if(action==='start') {
      const cameras=[...this.root.querySelectorAll('[data-cr-camera]:checked')].map(e=>e.dataset.crCamera);
      const reference=this.root.querySelector('#cr-reference').value;
      const circumference=Number(this.root.querySelector('#cr-circumference').value);
      this.draft.reference=reference;this.draft.circumference=circumference;this.remember();
      await this.api(this.endpoint('/start'),{camera_ids:cameras,reference_camera_id:reference,circumference_mm:circumference});
      await this.options.afterChange();await this.load();return;
    }
    if(action==='restart') {
      const s=this.session;
      await this.api(this.endpoint('/start'),{camera_ids:s.camera_ids,reference_camera_id:s.reference_camera_id,circumference_mm:s.circumference_mm});
      await this.options.afterChange();await this.load();return;
    }
    if(action==='capture-all')return this.job('capture-all');
    if(action==='capture')return this.job('capture',{camera_id:this.draft.camera,stationary_confirmed:this.root.querySelector('#cr-stationary').checked});
    if(action==='fit')return this.job('fit');
    if(action==='boxes')return this.editBoxes();
    if(action==='resume')return this.action('resume',{unchanged:!!this.root.querySelector('#cr-unchanged')?.checked});
    await this.action(action);
    if(action==='save')this.options.toast('Camera refinement saved. New captures use the all-round ball fit.');
  }
  editBoxes() {
    const s=this.session;
    this.draft.reviewedRound=s.pending.id+':'+Object.values(s.pending.captures).sort().join(',');this.remember();
    const allViews=s.camera_ids.every(c=>s.pending.captures[c]);
    openBallBoxDialog({views:this.state.views,boxes:s.pending.boxes,modal:this.options.modal,
      reference:s.reference_camera_id,lockedReference:s.reference_camera_id,showReference:false,
      fittingHint:'Original depth fitting runs first, then a connected depth cap. SAM ViT-B runs only if both depth methods fail. Unreliable balls are skipped. Each camera uses its own valid matches to the fixed reference; counts may differ.',
      isAlive:()=>this.alive,autoSuggest:false,title:'Review ball-calibration boxes',submitLabel:allViews?'Use boxes & measure round':'Save reviewed boxes',
      onApply:async boxes=>{await this.action('boxes',{boxes});if(allViews)await this.job('fit');},
      suggest:async (message,valid)=>{
        const job=await this.api(this.endpoint(`/${s.id}/jobs`),{action:'suggest'});
        while(valid()) {
          const current=await this.api('/api/jobs/'+job.id);if(!valid())break;
          message.textContent=current.messages.at(-1)?.message||'Detecting balls…';
          if(current.status==='complete')return {boxes:current.result.pending.boxes};
          if(['failed','cancelled','interrupted'].includes(current.status))throw Error(current.error||current.status);
          await new Promise(resolve=>setTimeout(resolve,500));
        }
        await this.api(`/api/jobs/${job.id}/cancel`,{});throw Error('Detection cancelled.');
      },
    });
  }
  destroy() { this.alive=false;this.remember(); }
};
