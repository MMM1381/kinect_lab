"use strict";
window.RobotFramePanel = class RobotFramePanel {
  constructor(root, options) {
    this.root=root; this.options=options; this.api=options.api; this.alive=true; this.viewer=null; this.selection=[];
    this.key="robot-frame-ui-"+options.workspaceId;
    try { this.draft=JSON.parse(localStorage.getItem(this.key)||"{}"); } catch { this.draft={}; }
    this.draft.xyz ||= ["","",""];
    this.root.innerHTML='<div class="empty-state">Loading robot-frame calibration…</div>';
    this.load().catch((e)=>this.error(e));
  }
  esc(value) { return String(value??"").replace(/[&<>"']/g,(c)=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]); }
  endpoint(suffix="") { return `/api/workspaces/${this.options.workspaceId}/robot-frame${suffix}`; }
  saveDraft() { localStorage.setItem(this.key,JSON.stringify(this.draft)); }
  async load() {
    this.state=await this.api("/api/state?workspace="+this.options.workspaceId);
    if (!this.alive) return;
    this.workspace=this.state.workspace;
    this.session=this.state.robot_calibrations.find((s)=>s.id===this.workspace.robot_calibration_session_id);
    if (this.session?.id !== this.draft.session_id) {
      this.draft.session_id=this.session?.id; this.draft.point=1; this.draft.xyz=["","",""]; this.draft.retake=false;
      while(this.session?.samples[String(this.draft.point)]&&this.draft.point<10)this.draft.point++;
      this.saveDraft();
    }
    if(this.draft.lastActiveFit!==this.workspace.robot_registration_id){
      this.draft.fitId=this.workspace.robot_registration_id||'';this.draft.lastActiveFit=this.workspace.robot_registration_id;
    }
    this.registration=this.state.robot_registrations.find((s)=>s.id===this.draft.fitId)
      ||this.state.robot_registrations.find((s)=>s.id===this.workspace.robot_registration_id)
      ||this.state.robot_registrations[0];
    this.draft.fitId=this.registration?.id||'';
    const scenes=this.state.scenes.filter((c)=>c.status==='complete'&&c.shared_frame_id===(this.registration?.shared_frame_id||this.workspace.shared_frame.id));
    if(!scenes.some((c)=>c.id===this.draft.scene)){this.draft.scene=scenes[0]?.id||'';this.saveDraft();}
    this.render();
  }
  error(error) { if (this.alive) this.options.toast(error.message||String(error),true); }
  button(label, action, disabled=false) { return `<button type="button" class="button secondary small" data-rf="${action}" ${disabled?"disabled":""}>${label}</button>`; }
  async action(name, extra={}) {
    await this.api(this.endpoint(`/${this.session.id}/action`),{action:name,...extra});
    await this.options.afterChange(); await this.load();
  }
  async job(name, extra={}) {
    this.saveDraft();
    const job=await this.api(this.endpoint(`/${this.session.id}/jobs`),{action:name,...extra});
    if(name==="auto-run"){this.autoJobId=job.id;this.options.onJob(job);await this.options.afterChange();await this.load();return;}
    this.options.onJob(job);
  }
  render() {
    this.viewer?.destroy(); this.viewer=null;
    this.cloudInfo=null; this.selection=[]; this.cloudSequence=(this.cloudSequence||0)+1;
    const w=this.workspace,s=this.session,busy=this.state.busy;
    const eligible=w.robot_camera_candidates || [];
    const current=s && s.robot_anchor_epoch===w.robot_anchor_epoch && s.shared_frame_id===w.shared_frame.id;
    const resumed=current && s.application_run_id===this.state.run_id;
    const live=!!w.robot_current&&this.registration?.id===w.robot_registration_id,active=!!this.registration;
    const cameraName=(id)=>this.esc(w.cameras[id]?.name||id);
    let next=1; while (s?.samples[String(next)] && next<10) next++;
    const index=Number(this.draft.point || next);
    const point=(s?.pending?.point_index)||index;
    const options=(items,value)=>items.map(([id,label])=>`<option value="${this.esc(id)}" ${String(id)===String(value)?"selected":""}>${this.esc(label)}</option>`).join("");
    const setup=`<details class="panel mb" ${!s||!current?"open":""}><summary>Start a new ten-position calibration</summary><p class="muted mt">Use one unchanged calibrated camera. The large disk is below the small-circle gripper point by [0, 0, −distance] in robot axes. All entries here are in millimeters.</p><p><a class="button secondary small" href="/api/robot-frame/target.pdf" target="_blank" rel="noopener">Print target board (PDF)</a> <span class="muted">18 mm grip ring · 50 mm disk · 95 mm between centers. Print at 100% and check the scale bar.</span></p><div class="form-grid mt"><label class="field">Fixed reference camera<select id="rf-camera">${options(eligible.map((id)=>[id,w.cameras[id].name]),this.draft.camera||w.robot_reference_camera_id||eligible[0])}</select></label><label class="field">Circle-center distance (mm)<input id="rf-offset" type="number" min="1" max="1000" step="any" value="${this.esc(this.draft.offset||"")}" placeholder="95 for supplied board"></label></div><p class="muted">Starting a new calibration clears the active robot-frame mapping. Saved fits, camera calibration and clouds remain available.</p>${this.button("Start calibration","start",busy||!eligible.length)}</details>`;
    const report=s?.report;
    const sharedLeft=w.shared_frame.handedness==='left';
    const diagnostics=report?`<section class="panel mb"><h2>Current workspace calibration fit</h2><div class="results"><div class="metric"><small>Fit RMS</small><strong>${report.rms_mm.toFixed(2)} mm</strong></div><div class="metric"><small>Maximum</small><strong>${report.max_error_mm.toFixed(2)} mm</strong></div><div class="metric"><small>Leave-one-out RMS</small><strong>${report.leave_one_out_rms_mm.toFixed(2)} mm</strong></div></div><p class="muted">${sharedLeft?"Shared output is left-handed; its Z basis change is included automatically in robot conversion.":report.handedness_change?"Opposite handedness: explicit axis basis change, then rotation.":"Matching handedness."} Stored fit rotation after basis conversion: ${report.rotation_deg.toFixed(3)}°. ${report.scale_applied?`Median scale: ${report.scale.toFixed(6)} from ${report.scale_estimation.valid_groups}/${report.scale_estimation.total_groups} six-point groups; rotation and translation fitted on all ten points.`:"No scale correction."} Previous proper-rotation RMS: ${(report.proper_rigid_rms_mm??report.rms_mm).toFixed(2)} mm. These are calibration checks; independent physical accuracy is not certified.</p>${report.scale_applied?`<p class="soft-note">Scale range (middle 80% of groups): ${report.scale_estimation.p10.toFixed(6)}–${report.scale_estimation.p90.toFixed(6)}. Five additional validation points: not collected yet. Resampling these ten points is not independent validation.</p>`:""}${report.warnings.filter((m)=>!sharedLeft||!m.startsWith("Shared and robot coordinates have opposite handedness.")).map((m)=>`<div class="notice">${this.esc(m)}</div>`).join("")}<p>${s.status==="complete"?"Robot frame saved.":report.numerical_checks_passed?"Numerical checks passed. Review the errors below and save the robot frame.":"Checks failed. Retake inaccurate or poorly distributed positions and fit again."}</p>${this.button("Use this robot frame","activate",busy||!resumed||s.status!=="fitted")}</section>`:"";
    const rows=s?Array.from({length:10},(_,i)=>{
      const sample=s.samples[String(i+1)];
      const mm=sample?(sample.small_xyz_mm??sample.small_xyz_cm.map((v)=>v*10)):null;
      return `<tr><td>${i+1}</td><td>${sample?mm.map((v)=>v.toFixed(3)).join(" / "):"Not captured"}</td><td>${sample?sample.plane_rms_mm.toFixed(2):"—"}</td><td>${report?report.errors_mm[i].toFixed(2):"—"}</td><td><button type="button" class="subtle" data-retake-rf="${i+1}" ${busy||!resumed||s.status==="complete"?"disabled":""}>${sample?"Retake":"Select"}</button></td></tr>`;
    }).join(""):"";
    const pending=s?.pending;
    const collecting=!s||Object.keys(s.samples).length<10||this.draft.retake;
    const resumeNotice = current && !resumed
      ? `<div class="notice">Kinect restarted. Confirm the reference camera is still mounted in the same position and the robot origin is unchanged.<label class="check-field"><input id="rf-unchanged" type="checkbox"><span>Robot has not restarted or re-homed</span></label>${this.button("Resume this calibration","resume",busy)}</div>`
      : "";
    const auto=s?.auto;
    const autoBlock=(s&&current&&s.status!=="complete")?`<section class="panel mb"><div class="section-line"><h2>Auto-run 10-point calibration</h2><span class="badge ${auto?.status==="running"?"good":auto?.status==="paused"?"warn":""}">${auto?.status==="running"?"Running":auto?.status==="paused"?"Paused at position "+(auto.point_index||""):auto?.status==="done"?"Done":"Ready"}</span></div><label class="field mt">Delta panel URL<input id="rf-delta-url" value="${this.esc(this.draft.deltaUrl||"http://127.0.0.1:8000")}"></label><p id="rf-auto-status" class="soft-note mt">${auto?.message||auto?.summary?this.esc(auto.message||auto.summary):"Drives the Delta through the ten preset waypoints (mm), waits for settling, then captures and detects each disk. Manual entry stays available."}</p><div class="actions mt">${this.button("Auto-run 10-point calibration","auto-run",busy||!resumed||auto?.status==="running")}${auto?.status==="paused"?this.button("Resume auto-calibration","auto-resume",busy||!resumed):""}${auto?.status==="running"||(busy&&this.autoJobId)?this.button("Stop / Pause","stop-auto",false):""}</div></section>`:"";
    const wizard=s&&current?`<section class="panel mb"><div class="section-line"><h2>${s.status==="complete"?"Calibration saved":`Position ${point} of 10`}</h2><span class="badge">${Object.keys(s.samples).length} / 10 saved</span></div><p>Reference: <strong>${cameraName(s.reference_camera_id)}</strong> · disk offset: <strong>[0, 0, −${s.offset_mm??(s.offset_cm*10)}] mm</strong>.</p>${resumeNotice}${autoBlock}${s.status!=="complete"?`<div class="notice info"><strong>${pending?"Keep the robot stationary while reviewing this capture.":!collecting?"All ten positions are saved.":`Move the robot to position ${point}.`}</strong> ${pending?"Accept the measured disk before moving again.":!collecting?"Fit the transform below, or retake a position from the table.":"Choose a new position, wait for the board to settle, and enter the small-circle/end-effector coordinates. Spread positions across X/Y and several heights; exact predefined waypoints are not required."}</div>${!pending&&collecting?`<div class="form-grid robot-coordinate-inputs mt">${["X","Y","Z"].map((axis,i)=>`<label class="field">Small-circle ${axis} (mm)<input type="number" step="any" id="rf-${axis.toLowerCase()}" data-rf-axis="${i}" value="${this.esc(this.draft.xyz[i])}" placeholder="${axis} from robot"></label>`).join("")}</div><div class="actions mt">${this.button(`Capture position ${point}`,"capture",busy||!resumed||!this.options.connected(s.reference_camera_id))}</div>${!this.options.connected(s.reference_camera_id)?'<p class="muted">Connect the selected reference camera and rescan USB before capturing.</p>':""}`:pending?`<p class="muted">Small-circle XYZ: ${(pending.small_xyz_mm??pending.small_xyz_cm.map((v)=>v*10)).map((v)=>v.toFixed(3)).join(" / ")} mm.</p><div class="robot-target-stage"><canvas id="rf-target" aria-label="Draw rough target disk bounding box"></canvas></div><p id="rf-target-hint" class="soft-note mt">${pending.error?this.esc(pending.error):pending.measurement?"Disk measured. Review the gold center and accept, or draw a replacement box.":"Draw a rough box around the complete target disk with a small margin. The first capture learns its black or colored appearance for this session."}</p>${pending.measurement?`<p>Shared target XYZ (mm): ${pending.measurement.shared_center_m.map((v,i)=>(v*1000*(sharedLeft&&i===2?-1:1)).toFixed(3)).join(" / ")} · board-plane RMS: ${pending.measurement.plane_rms_mm.toFixed(2)} mm · ${pending.measurement.depth_samples} depth samples.</p>`:""}<div class="actions mt">${this.button(pending.point_index===10?"Accept final point":"Accept point & move next","accept",busy||!resumed||!pending.measurement)}${this.button("Discard this capture","discard",busy||!resumed)}</div>`:`<p class="soft-note">All ten positions are saved. Fit the transform, or select a row below to retake a position.</p>`}<div class="actions mt">${this.button("Fit ten-position transform","fit",busy||!resumed||Object.keys(s.samples).length!==10||!!pending)}</div>`:""}</section>`:s?'<div class="notice mb">The previous session belongs to an earlier robot origin, camera mounting or shared frame. Start a new calibration.</div>':"";
    const fitOptions=options(this.state.robot_registrations.map((r)=>[r.id,`${new Date(r.calibration_created_at||r.created_at).toLocaleString()} · ${(r.session_id||r.id).slice(0,8)} · scale ${(r.scale??1).toFixed(6)} · RMS ${r.report?.rms_mm?.toFixed(2)??'—'} mm`]),this.registration?.id);
    const comparison=`<details class="mt"><summary>Compare saved calibration fits</summary><table class="table"><thead><tr><th>Run</th><th>Scale</th><th>Fit RMS (mm)</th><th>Maximum (mm)</th><th>Method</th></tr></thead><tbody>${this.state.robot_registrations.map((r)=>`<tr><td>${this.esc(new Date(r.calibration_created_at||r.created_at).toLocaleString())} · ${this.esc((r.session_id||r.id).slice(0,8))}</td><td>${(r.scale??1).toFixed(6)}</td><td>${r.report?.rms_mm?.toFixed(2)??'—'}</td><td>${r.report?.max_error_mm?.toFixed(2)??'—'}</td><td>${r.report?.model==='robot_median_scale_v1'?'Median 6/4 scale':'Earlier fit'}</td></tr>`).join('')}</tbody></table></details>`;
    this.root.innerHTML=setup+wizard+diagnostics+(s?`<details class="panel mb"><summary>All ten positions and fit errors</summary><table class="table"><thead><tr><th>Position</th><th>Small-circle XYZ (mm)</th><th>Plane RMS (mm)</th><th>Fit error (mm)</th><th></th></tr></thead><tbody>${rows}</tbody></table></details>`:"")+`<section class="panel"><div class="section-line"><h2>Cloud in robot coordinates</h2><span class="badge ${active?"good":"warn"}">${live?"Current robot frame":active?"Saved robot frame":"Robot frame needed"}</span></div><p class="muted">Choose a saved cloud and click points to read robot positions. ${active&&!live?"Offline inspection uses the robot origin saved with this calibration; it does not confirm the current physical robot origin.":"Save a separate PLY/NPZ export when needed."}</p>${this.registration?`<p class="muted">Registration ${this.esc(this.registration.id.slice(0,8))} · reference ${cameraName(this.registration.reference_camera_id||w.robot_reference_camera_id)}. ${this.button("Robot restarted / origin changed","restart",busy)}</p>`:""}<label class="field">Saved calibration run<select id="rf-fit">${fitOptions}</select></label>${this.registration?`<p class="soft-note">Selected cloud fit: scale ${(this.registration.scale??1).toFixed(6)} · RMS ${this.registration.report?.rms_mm?.toFixed(2)??"—"} mm · saved robot origin ${this.esc(this.registration.robot_origin_id.slice(0,8))}.</p>`:""}${this.registration?.fit_artifact?`<a class="button secondary small mb" href="/api/files/${this.registration.fit_artifact.split("/").map(encodeURIComponent).join("/")}?download=1">Download selected fit JSON</a>`:""}${comparison}<label class="field mt">Saved cloud<select id="rf-cloud" ${!active?"disabled":""}><option value="">Choose a saved cloud…</option>${options(this.state.scenes.filter((c)=>c.status==="complete"&&c.shared_frame_id===(this.registration?.shared_frame_id||w.shared_frame.id)).map((c)=>[c.id,c.name]),this.draft.scene||"")}</select></label><div class="robot-cloud-stage mt"><canvas id="rf-cloud-canvas" aria-label="Select robot-coordinate cloud points"></canvas></div><p id="rf-cloud-status" class="soft-note mt">${active?"Select a cloud to inspect.":"Complete the ten-point Robot frame calibration before transforming clouds."}</p><div class="actions mt">${this.button("Fit view","fit-view")}${this.button("Export robot PLY / NPZ / HTML","export",!active||busy)}${this.button("Clear selected points","clear-points")}${this.button("Download selected points (CSV)","csv")}</div><div id="rf-export-links" class="actions mt"></div><div id="rf-selected" class="mt"></div></section>`;
    this.root.onclick=(e)=>this.click(e).catch((error)=>this.error(error));
    this.root.oninput=(e)=>{if(e.target.dataset.rfAxis!==undefined){this.draft.xyz[Number(e.target.dataset.rfAxis)]=e.target.value;this.saveDraft();}};
    this.root.onchange=(e)=>{if(e.target.id==="rf-fit"){if(e.target.value===this.registration?.id)return;this.cloudSequence=(this.cloudSequence||0)+1;this.cloudInfo=null;this.selection=[];this.viewer?.setPacket(new Uint32Array([1,0,0,500000]).buffer);this.selectedTable();this.draft.fitId=e.target.value;this.draft.scene="";this.saveDraft();this.load().catch((error)=>this.error(error));}if(e.target.id==="rf-cloud"){this.draft.scene=e.target.value;this.saveDraft();this.loadCloud().catch((error)=>this.error(error));}};
    if(pending) this.targetCanvas();
    this.viewer=new CloudCanvas(this.root.querySelector('#rf-cloud-canvas'),{onPick:(p)=>this.pick(p).catch((e)=>this.error(e))});
    if(active&&this.draft.scene) this.loadCloud().catch((e)=>this.error(e));
  }
  async click(event) {
    const retake=event.target.closest('[data-retake-rf]');
    if(retake&&!retake.disabled){this.draft.point=Number(retake.dataset.retakeRf);this.draft.retake=true;this.draft.xyz=["","",""];this.saveDraft();this.render();return;}
    const button=event.target.closest('[data-rf]'); if(!button||button.disabled)return;
    const name=button.dataset.rf;
    if(name==='start'){
      this.draft.camera=this.root.querySelector('#rf-camera').value;this.draft.offset=this.root.querySelector('#rf-offset').value;
      if(!this.draft.offset)throw Error('Enter the circle-center distance in millimeters.');
      await this.api(this.endpoint('/start'),{camera_id:this.draft.camera,offset_mm:Number(this.draft.offset)});
      this.draft.point=1;this.draft.xyz=["","",""];this.saveDraft();await this.options.afterChange();await this.load();
    }
    if(name==='capture'){
      if(this.draft.xyz.some((v)=>v===''||!Number.isFinite(Number(v))))throw Error('Enter small-circle X, Y and Z in millimeters.');
      await this.job('capture',{point_index:Number(this.draft.point||this.nextPoint()),small_xyz_mm:this.draft.xyz.map(Number)});
    }
    if(name==='auto-run'||name==='auto-resume'){
      this.draft.deltaUrl=this.root.querySelector('#rf-delta-url').value;this.saveDraft();
      const offset=Number(this.root.querySelector('#rf-offset').value);
      if(!Number.isFinite(offset)||offset<=0)throw Error('Enter the circle-center distance in millimeters.');
      const current=this.session&&this.session.robot_anchor_epoch===this.workspace.robot_anchor_epoch&&this.session.shared_frame_id===this.workspace.shared_frame.id;
      if(!this.session||!current){
        this.draft.camera=this.root.querySelector('#rf-camera').value;
        await this.api(this.endpoint('/start'),{camera_id:this.draft.camera,offset_mm:offset});
        this.draft.point=1;this.draft.xyz=["","",""];this.saveDraft();
        await this.options.afterChange();await this.load();
      }
      await this.job('auto-run',{delta_url:this.draft.deltaUrl,duration_s:6,settle_s:1.5});
    }
    if(name==='stop-auto'){
      if(this.autoJobId)await this.api('/api/jobs/'+this.autoJobId+'/cancel',{});
      this.autoJobId=null;await this.options.afterChange();await this.load();
    }
    if(name==='accept'){
      const index=this.session.pending.point_index;this.draft.retake=false;this.draft.point=Math.min(10,index+1);this.draft.xyz=["","",""];this.saveDraft();await this.action('accept');
    }
    if(name==='discard')await this.action('discard');
    if(name==='resume')await this.action('resume',{unchanged:!!this.root.querySelector('#rf-unchanged').checked});
    if(name==='fit')await this.job('fit');
    if(name==='activate')await this.action('activate');
    if(name==='restart'){await this.api(`/api/workspaces/${this.options.workspaceId}/action`,{action:'robot-restarted'});await this.options.afterChange();await this.load();}
    if(name==='fit-view')this.viewer?.fit();
    if(name==='clear-points'){this.selection=[];this.selectedTable();}
    if(name==='export'){
      if(!this.draft.scene)throw Error('Choose a saved cloud first.');
      const job=await this.api(`/api/workspaces/${this.options.workspaceId}/jobs`,{action:'export-robot',scene_id:this.draft.scene,saved_only:true,fit_id:this.registration.id});this.options.onJob(job);
    }
    if(name==='csv'){
      const text='point_index,x_mm,y_mm,z_mm,interpolated\n'+this.selection.map((p)=>[p.index,...p.xyz_mm,p.interpolated].join(',')).join('\n');
      const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/csv'}));a.download='robot_points_mm.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    }
  }
  nextPoint(){let n=1;while(this.session.samples[String(n)]&&n<10)n++;return n;}
  targetCanvas(){
    const canvas=this.root.querySelector('#rf-target'),ctx=canvas.getContext('2d'),pending=this.session.pending;
    const capture=this.state.captures.find((c)=>c.id===pending.capture_id);const [width,height]=capture.rgb_size;
    canvas.width=width;canvas.height=height;let drag=null;
    const image=new Image();image.src=this.endpoint(`/${this.session.id}/image?capture=${encodeURIComponent(pending.capture_id)}`);
    const paint=()=>{if(!this.alive||!canvas.isConnected)return;if(image.complete&&image.naturalWidth)ctx.drawImage(image,0,0,width,height);if(pending.measurement){const p=pending.measurement.rgb_center;ctx.strokeStyle='#d68a21';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(p[0]-10,p[1]);ctx.lineTo(p[0]+10,p[1]);ctx.moveTo(p[0],p[1]-10);ctx.lineTo(p[0],p[1]+10);ctx.stroke();}if(drag){ctx.strokeStyle='#20b78a';ctx.strokeRect(drag[0],drag[1],drag[2]-drag[0],drag[3]-drag[1]);}};
    image.onload=paint;image.onerror=()=>this.error(Error('The target reference image could not be loaded.'));
    const pos=(e)=>{const r=canvas.getBoundingClientRect();return[Math.max(0,Math.min(width,(e.clientX-r.left)*width/r.width)),Math.max(0,Math.min(height,(e.clientY-r.top)*height/r.height))];};
    canvas.onpointerdown=(e)=>{if(this.state.busy||e.button!==0)return;const p=pos(e);drag=[...p,...p];canvas.setPointerCapture(e.pointerId);};
    canvas.onpointermove=(e)=>{if(drag){drag.splice(2,2,...pos(e));paint();}};
    canvas.onpointerup=(e)=>{if(!drag)return;drag.splice(2,2,...pos(e));const box=[Math.min(drag[0],drag[2]),Math.min(drag[1],drag[3]),Math.max(drag[0],drag[2]),Math.max(drag[1],drag[3])];drag=null;this.job('measure',{box}).catch((error)=>this.error(error));};
    canvas.onpointercancel=()=>{drag=null;paint();};
  }
  async loadCloud(){
    const sequence=(this.cloudSequence||0)+1;this.cloudSequence=sequence;
    this.cloudInfo=null;this.selection=[];
    this.viewer.setPacket(new Uint32Array([1,0,0,500000]).buffer);this.selectedTable();
    this.root.querySelector('#rf-export-links').innerHTML='';
    const status=this.root.querySelector('#rf-cloud-status');
    status.textContent=this.draft.scene?'Transforming saved cloud into the current robot frame…':'Select a cloud to inspect.';
    if(!this.draft.scene)return;
    const scene=this.draft.scene;
    const info=await this.api(this.endpoint(`/cloud/${scene}?fit_id=${encodeURIComponent(this.registration.id)}`));
    const response=await fetch(this.endpoint(`/cloud/${scene}/data?registration_id=${info.registration_id}&cloud_sha256=${info.cloud_sha256}&fit_id=${encodeURIComponent(info.fit_id||info.registration_id)}`));
    if(!response.ok)throw Error((await response.json()).error||'Robot cloud could not be loaded.');
    const packet=await response.arrayBuffer();if(!this.alive||sequence!==this.cloudSequence)return;
    this.cloudInfo=info;this.selection=[];this.viewer.setPacket(packet,true);this.selectedTable();
    status.textContent=`Saved robot frame · ${info.points.toLocaleString()} points · click to read XYZ in mm. Displayed ${this.viewer.count.toLocaleString()} points; picking uses exact saved row IDs.`;
    const exported=this.state.exports.find((e)=>e.scene_id===scene&&e.registration_id===info.registration_id);
    this.root.querySelector('#rf-export-links').innerHTML=exported?['ply','cloud','viewer'].map((key)=>`<a class="button secondary small" href="/api/files/${exported[key].split('/').map(encodeURIComponent).join('/')}?download=1">Download ${key==='cloud'?'NPZ':key==='viewer'?'HTML':'PLY'}</a>`).join(''):'';
  }
  async pick(point){
    if(!this.cloudInfo)return;
    const info=this.cloudInfo;
    const selected=await this.api(this.endpoint('/point'),{scene_id:info.scene_id,index:point.row,registration_id:info.registration_id,cloud_sha256:info.cloud_sha256,fit_id:info.fit_id||info.registration_id});
    if(!this.alive||this.cloudInfo!==info)return;
    if(!this.selection.some((p)=>p.index===selected.index))this.selection.push(selected);this.selectedTable();
  }
  selectedTable(){
    const root=this.root.querySelector('#rf-selected');if(!root)return;
    root.innerHTML=this.selection.length?`<table class="table"><thead><tr><th>Point row</th><th>X (mm)</th><th>Y (mm)</th><th>Z (mm)</th><th>Source</th></tr></thead><tbody>${this.selection.map((p)=>`<tr><td>${p.index}</td>${p.xyz_mm.map((v)=>`<td>${v.toFixed(4)}</td>`).join('')}<td>${p.interpolated?'Interpolated':'Measured / temporal'}</td></tr>`).join('')}</tbody></table>`:'<p class="muted">Selected point coordinates will appear here. Numeric precision is not a guarantee of physical accuracy.</p>';
    if(this.viewer){this.viewer.markers=this.selection.map((p)=>p.xyz_m);this.viewer.draw();}
  }
  destroy(){this.alive=false;this.saveDraft();this.viewer?.destroy();}
};
