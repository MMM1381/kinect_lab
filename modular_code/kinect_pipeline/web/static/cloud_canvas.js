/* Persistent WebGL point viewer: orbit, native point picking, and editable crop volumes. */
"use strict";
window.CloudCanvas = class CloudCanvas {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.gl = canvas.getContext("webgl", { antialias: true });
    if (!this.gl)
      throw Error(
        "WebGL is unavailable. Enable browser hardware acceleration.",
      );
    this.count = 0;
    this.points = new Float32Array();
    this.colors = new Uint8Array();
    this.flags = new Uint8Array();
    this.support = this.spread = this.supportCount = new Float32Array();
    this.spreadMaxMM = 3;
    this.mode = "all";
    this.pickMode = "inspect";
    this.size = 2;
    this.polygon = null;
    this.planePoints = [];
    this.vertices = [];
    this.target = [0, 0, 0];
    this.radius = 1;
    this.distance = 3;
    this.yaw = 0;
    this.pitch = 0.65;
    this.dead = false;
    this.drag = null;
    this.matrix = null;
    const gl = this.gl;
    const shader = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw Error(gl.getShaderInfoLog(s));
      return s;
    };
    this.program = gl.createProgram();
    gl.attachShader(
      this.program,
      shader(
        gl.VERTEX_SHADER,
        "attribute vec3 point;attribute vec3 color;attribute float flag;attribute float support;attribute float spread;uniform float spreadMax;uniform mat4 matrix;uniform float size;uniform float mode;varying vec3 rgb;void main(){gl_Position=matrix*vec4(point,1.0);gl_PointSize=size;rgb=color;float g=mod(flag,2.0);float t=mod(floor(flag/4.0),2.0);if((mode==1.0&&(g>0.5||t>0.5))||(mode==2.0&&g<0.5)||(mode==4.0&&t<0.5))gl_Position=vec4(2.0,2.0,2.0,1.0);if(mode==3.0)rgb=g>0.5?vec3(1.0,.65,.2):(t>0.5?vec3(.3,.65,1.0):vec3(.55,.72,.7));if(mode==5.0)rgb=t>0.5?mix(vec3(1.,.25,.15),vec3(.1,.85,.55),support):vec3(.45);if(mode==6.0)rgb=t>0.5?mix(vec3(.1,.85,.55),vec3(1.,.25,.15),clamp(spread/spreadMax,0.,1.)):vec3(.45);}",
      ),
    );
    gl.attachShader(
      this.program,
      shader(
        gl.FRAGMENT_SHADER,
        "precision mediump float;varying vec3 rgb;uniform bool overlay;uniform float alpha;void main(){if(!overlay&&distance(gl_PointCoord,vec2(.5))>.5)discard;gl_FragColor=vec4(rgb,alpha);}",
      ),
    );
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS))
      throw Error(gl.getProgramInfoLog(this.program));
    gl.useProgram(this.program);
    this.locations = Object.fromEntries(
      ["matrix", "size", "mode", "overlay", "alpha", "spreadMax"].map((k) => [
        k,
        gl.getUniformLocation(this.program, k),
      ]),
    );
    this.attributes = Object.fromEntries(
      ["point", "color", "flag", "support", "spread"].map((k) => [
        k,
        gl.getAttribLocation(this.program, k),
      ]),
    );
    this.buffers = Array.from({ length: 5 }, () => gl.createBuffer());
    this.overlayBuffers = Array.from({ length: 5 }, () => gl.createBuffer());
    canvas.oncontextmenu = (e) => e.preventDefault();
    canvas.onpointerdown = (e) => {
      canvas.setPointerCapture(e.pointerId);
      const vertex =
        this.pickMode === "polygon" && e.button === 0
          ? this.closestVertex(e)
          : -1;
      this.drag = {
        x: e.clientX,
        y: e.clientY,
        startX: e.clientX,
        startY: e.clientY,
        button: e.button,
        vertex,
      };
    };
    canvas.onpointermove = (e) => {
      if (!this.drag) return;
      const d = this.drag,
        dx = e.clientX - d.x,
        dy = e.clientY - d.y;
      d.x = e.clientX;
      d.y = e.clientY;
      if (d.vertex >= 0) {
        const position = this.intersectCropPlane(e);
        if (position) this.callbacks.onVertexMove?.(d.vertex, position, false);
      } else if (d.button !== 0 || e.shiftKey) this.pan(dx, dy);
      else {
        this.yaw -= dx * 0.006;
        this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.006));
        this.draw();
      }
    };
    canvas.onpointerup = (e) => {
      const drag = this.drag;
      this.drag = null;
      if (!drag) return;
      if (drag.vertex >= 0) {
        const point = this.intersectCropPlane(e);
        if (point) this.callbacks.onVertexMove?.(drag.vertex, point, true);
      } else if (
        drag.button === 0 &&
        Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) < 5
      ) {
        const point = this.pick(e);
        if (point) this.callbacks.onPick?.(point);
      }
    };
    canvas.onpointercancel = () => (this.drag = null);
    canvas.onwheel = (e) => {
      e.preventDefault();
      this.distance = Math.max(
        this.radius * 0.005,
        Math.min(
          this.radius * 100,
          this.distance * Math.exp(Math.max(-1, Math.min(1, e.deltaY * 0.001))),
        ),
      );
      this.draw();
    };
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(canvas);
    this.draw();
  }
  static dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  static cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  static normalized(a) {
    const n = Math.hypot(...a) || 1;
    return a.map((v) => v / n);
  }
  basis() {
    const up = [0, 0, 1],
      horizontal = [-Math.sin(this.yaw), -Math.cos(this.yaw), 0];
    const offset = horizontal.map(
      (v, i) => v * Math.cos(this.pitch) + up[i] * Math.sin(this.pitch),
    );
    const eye = this.target.map((v, i) => v + offset[i] * this.distance),
      forward = offset.map((v) => -v);
    const right = CloudCanvas.normalized(CloudCanvas.cross(forward, up)),
      screenUp = CloudCanvas.cross(right, forward);
    return { eye, forward, right, screenUp };
  }
  pose(value) {
    if (value) {
      for (const key of ["target", "radius", "distance", "yaw", "pitch"])
        this[key] = Array.isArray(value[key]) ? [...value[key]] : value[key];
      this.draw();
    }
    return {
      target: [...this.target],
      radius: this.radius,
      distance: this.distance,
      yaw: this.yaw,
      pitch: this.pitch,
    };
  }
  setPacket(buffer, reset = false) {
    const header = new Uint32Array(buffer, 0, 4);
    if (
      ![1, 2].includes(header[0]) ||
      buffer.byteLength !== 16 + header[1] * (header[0] === 2 ? 32 : 20)
    )
      throw Error("Malformed cloud preview packet");
    const n = header[1];
    this.total = header[2];
    this.count = n;
    this.points = new Float32Array(buffer, 16, n * 3);
    this.colors = new Uint8Array(buffer, 16 + n * 12, n * 3);
    this.flags = new Uint8Array(buffer, 16 + n * 15, n);
    this.rows = new Uint32Array(buffer, 16 + n * 16, n);
    this.supportCount =
      header[0] === 2
        ? new Float32Array(buffer, 16 + n * 20, n)
        : new Float32Array(n);
    this.support =
      header[0] === 2
        ? new Float32Array(buffer, 16 + n * 24, n)
        : new Float32Array(n);
    this.spread =
      header[0] === 2
        ? new Float32Array(buffer, 16 + n * 28, n)
        : new Float32Array(n);
    const gl = this.gl;
    [this.points, this.colors, this.flags, this.support, this.spread].forEach(
      (array, i) => {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[i]);
        gl.bufferData(gl.ARRAY_BUFFER, array, gl.STATIC_DRAW);
      },
    );
    if (reset || !this.hasCloud) this.fit();
    this.hasCloud = this.hasCloud || n > 0;
    this.draw();
  }
  fit() {
    const low = [Infinity, Infinity, Infinity],
      high = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < this.points.length; i++) {
      const k = i % 3;
      low[k] = Math.min(low[k], this.points[i]);
      high[k] = Math.max(high[k], this.points[i]);
    }
    if (this.count) {
      this.target = low.map((v, i) => (v + high[i]) / 2);
      this.radius = Math.max(
        Math.hypot(...low.map((v, i) => high[i] - v)) / 2,
        0.001,
      );
    }
    this.yaw = 0;
    this.pitch = 0.65;
    const rect = this.canvas.getBoundingClientRect(),
      aspect = rect.width / Math.max(1, rect.height);
    this.distance =
      (this.radius /
        Math.sin(Math.atan(Math.tan(Math.PI / 6) * Math.min(1, aspect)))) *
      1.15;
    this.draw();
  }
  top(plane = "xy") {
    this.yaw = plane === "yz" ? -Math.PI / 2 : 0;
    this.pitch = plane === "xy" ? 1.5 : 0;
    this.draw();
  }
  pan(dx, dy) {
    const b = this.basis(),
      s =
        (2 * this.distance * Math.tan(Math.PI / 6)) /
        Math.max(1, this.canvas.clientHeight);
    this.target = this.target.map(
      (v, i) => v - dx * s * b.right[i] + dy * s * b.screenUp[i],
    );
    this.draw();
  }
  bind(buffers) {
    const gl = this.gl;
    [
      ["point", 3, gl.FLOAT, false],
      ["color", 3, gl.UNSIGNED_BYTE, true],
      ["flag", 1, gl.UNSIGNED_BYTE, false],
      ["support", 1, gl.FLOAT, false],
      ["spread", 1, gl.FLOAT, false],
    ].forEach(([name, size, type, normalized], i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[i]);
      gl.enableVertexAttribArray(this.attributes[name]);
      gl.vertexAttribPointer(
        this.attributes[name],
        size,
        type,
        normalized,
        0,
        0,
      );
    });
  }
  draw() {
    if (this.dead) return;
    const gl = this.gl,
      canvas = this.canvas,
      ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio)),
      h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.055, 0.085, 0.085, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const { eye, forward: f, right: r, screenUp: u } = this.basis(),
      dot = CloudCanvas.dot;
    const view = [
      r[0],
      u[0],
      -f[0],
      0,
      r[1],
      u[1],
      -f[1],
      0,
      r[2],
      u[2],
      -f[2],
      0,
      -dot(r, eye),
      -dot(u, eye),
      dot(f, eye),
      1,
    ];
    const n = Math.max(this.radius * 0.0001, 1e-5),
      far = Math.max(
        this.distance + Math.hypot(...this.target) + this.radius * 5,
        n * 100,
      ),
      t = 1 / Math.tan(Math.PI / 6);
    const projection = [
      t / (w / h),
      0,
      0,
      0,
      0,
      t,
      0,
      0,
      0,
      0,
      (far + n) / (n - far),
      -1,
      0,
      0,
      (2 * far * n) / (n - far),
      0,
    ];
    const matrix = Array(16).fill(0);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        for (let k = 0; k < 4; k++)
          matrix[c * 4 + r] += projection[k * 4 + r] * view[c * 4 + k];
    this.matrix = matrix;
    gl.uniformMatrix4fv(this.locations.matrix, false, new Float32Array(matrix));
    gl.uniform1f(this.locations.size, this.size * ratio);
    gl.uniform1f(
      this.locations.mode,
      {
        all: 0,
        measured: 1,
        generated: 2,
        provenance: 3,
        temporal: 4,
        support: 5,
        spread: 6,
      }[this.mode] || 0,
    );
    gl.uniform1f(this.locations.spreadMax, this.spreadMaxMM);
    gl.uniform1i(this.locations.overlay, 0);
    gl.uniform1f(this.locations.alpha, 1);
    if (this.count) {
      this.bind(this.buffers);
      gl.drawArrays(gl.POINTS, 0, this.count);
    }
    this.drawSelection(ratio);
  }
  overlay(points, color, mode, alpha = 1) {
    if (!points.length) return;
    const gl = this.gl;
    const arrays = [
      new Float32Array(points.flat()),
      new Uint8Array(points.flatMap(() => color)),
      new Uint8Array(points.length),
      new Float32Array(points.length),
      new Float32Array(points.length),
    ];
    arrays.forEach((array, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayBuffers[i]);
      gl.bufferData(gl.ARRAY_BUFFER, array, gl.DYNAMIC_DRAW);
    });
    this.bind(this.overlayBuffers);
    gl.uniform1f(this.locations.mode, 0);
    gl.uniform1i(this.locations.overlay, mode === gl.POINTS ? 0 : 1);
    gl.uniform1f(this.locations.alpha, alpha);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(mode, 0, points.length);
    gl.disable(gl.BLEND);
  }
  drawSelection(ratio) {
    const gl = this.gl;
    this.vertices = [];
    if (this.polygon?.vertices?.length) {
      const axes = { xy: [0, 1, 2], xz: [0, 2, 1], yz: [1, 2, 0] }[
        this.polygon.plane
      ];
      const at = (v, height) => {
        const p = [0, 0, 0];
        p[axes[0]] = v[0];
        p[axes[1]] = v[1];
        p[axes[2]] = height;
        return p;
      };
      this.vertices = this.polygon.vertices.map((v) =>
        at(v, this.target[axes[2]]),
      );
      const low = this.polygon.vertices.map((v) => at(v, this.polygon.min_m)),
        high = this.polygon.vertices.map((v) => at(v, this.polygon.max_m));
      gl.disable(gl.DEPTH_TEST);
      this.overlay(
        this.triangulate(this.polygon.vertices).flatMap((triangle) =>
          triangle.map((i) => this.vertices[i]),
        ),
        [100, 205, 165],
        gl.TRIANGLES,
        0.075,
      );
      this.overlay([...low, low[0]], [86, 211, 169], gl.LINE_STRIP, 0.8);
      this.overlay([...high, high[0]], [86, 211, 169], gl.LINE_STRIP, 0.8);
      this.overlay(
        low.flatMap((p, i) => [p, high[i]]),
        [86, 211, 169],
        gl.LINES,
        0.45,
      );
      this.overlay(
        [...this.vertices, this.vertices[0]],
        [247, 194, 101],
        gl.LINE_STRIP,
      );
      gl.uniform1f(this.locations.size, 9 * ratio);
      this.overlay(this.vertices, [247, 194, 101], gl.POINTS);
      gl.enable(gl.DEPTH_TEST);
    }
    if (this.markers?.length) {
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(this.locations.size, 10 * ratio);
      this.overlay(this.markers, [255, 201, 90], gl.POINTS);
      gl.enable(gl.DEPTH_TEST);
    }
    if (this.planePoints.length) {
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(this.locations.size, 10 * ratio);
      this.overlay(this.planePoints, [117, 193, 247], gl.POINTS);
      this.overlay(this.planePoints, [117, 193, 247], gl.LINE_STRIP);
      gl.enable(gl.DEPTH_TEST);
    }
  }
  triangulate(vertices) {
    if (vertices.length < 3) return [];
    const cross = (a, b, c) =>
      (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let area = 0;
    vertices.forEach((p, i) => {
      const q = vertices[(i + 1) % vertices.length];
      area += p[0] * q[1] - p[1] * q[0];
    });
    const direction = area >= 0 ? 1 : -1,
      indices = vertices.map((_, i) => i),
      triangles = [];
    while (indices.length > 3) {
      let found = false;
      for (let j = 0; j < indices.length; j++) {
        const a = indices[(j + indices.length - 1) % indices.length],
          b = indices[j],
          c = indices[(j + 1) % indices.length];
        if (cross(vertices[a], vertices[b], vertices[c]) * direction <= 1e-12)
          continue;
        const inside = indices.some(
          (i) =>
            i !== a &&
            i !== b &&
            i !== c &&
            cross(vertices[a], vertices[b], vertices[i]) * direction >= 0 &&
            cross(vertices[b], vertices[c], vertices[i]) * direction >= 0 &&
            cross(vertices[c], vertices[a], vertices[i]) * direction >= 0,
        );
        if (!inside) {
          triangles.push([a, b, c]);
          indices.splice(j, 1);
          found = true;
          break;
        }
      }
      if (!found) return triangles;
    }
    if (indices.length === 3) triangles.push(indices);
    return triangles;
  }
  project(point) {
    const m = this.matrix;
    if (!m) return null;
    const [x, y, z] = point,
      w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0) return null;
    const px = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
      py = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
      pz = (m[2] * x + m[6] * y + m[10] * z + m[14]) / w;
    if (Math.abs(px) > 1 || Math.abs(py) > 1 || Math.abs(pz) > 1) return null;
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: ((px + 1) * rect.width) / 2,
      y: ((1 - py) * rect.height) / 2,
      z: pz,
    };
  }
  pick(event) {
    const rect = this.canvas.getBoundingClientRect(),
      x = event.clientX - rect.left,
      y = event.clientY - rect.top;
    let best = -1,
      depth = Infinity;
    for (let i = 0; i < this.count; i++) {
      const gen = (this.flags[i] & 1) !== 0,
        temporal = (this.flags[i] & 4) !== 0;
      if (
        (this.mode === "measured" && (gen || temporal)) ||
        (this.mode === "generated" && !gen) ||
        (this.mode === "temporal" && !temporal)
      )
        continue;
      const p = this.project(this.points.subarray(i * 3, i * 3 + 3));
      if (p && Math.hypot(p.x - x, p.y - y) < 9 && p.z < depth) {
        best = i;
        depth = p.z;
      }
    }
    if (best < 0) return null;
    return {
      xyz: Array.from(this.points.subarray(best * 3, best * 3 + 3)),
      rgb: Array.from(this.colors.subarray(best * 3, best * 3 + 3)),
      temporal: !!(this.flags[best] & 4),
      support: this.supportCount[best],
      spread: this.spread[best],
      generated: !!(this.flags[best] & 1),
      hasColor: !!(this.flags[best] & 2),
      row: this.rows[best],
    };
  }
  closestVertex(event) {
    const rect = this.canvas.getBoundingClientRect();
    return this.vertices.findIndex((v) => {
      const p = this.project(v);
      return (
        p &&
        Math.hypot(
          p.x - event.clientX + rect.left,
          p.y - event.clientY + rect.top,
        ) < 12
      );
    });
  }
  intersectCropPlane(event) {
    if (!this.polygon) return null;
    const { eye, forward, right, screenUp } = this.basis(),
      rect = this.canvas.getBoundingClientRect();
    const x = (2 * (event.clientX - rect.left)) / rect.width - 1,
      y = 1 - (2 * (event.clientY - rect.top)) / rect.height;
    const ray = forward.map(
      (v, i) =>
        v +
        ((right[i] * x * rect.width) / rect.height) * Math.tan(Math.PI / 6) +
        screenUp[i] * y * Math.tan(Math.PI / 6),
    );
    const axis = { xy: 2, xz: 1, yz: 0 }[this.polygon.plane];
    if (Math.abs(ray[axis]) < 1e-6) return null;
    const distance = (this.target[axis] - eye[axis]) / ray[axis];
    if (distance <= 0) return null;
    return eye.map((v, i) => v + distance * ray[i]);
  }
  destroy() {
    this.dead = true;
    this.observer.disconnect();
    for (const buffer of [...this.buffers, ...this.overlayBuffers])
      this.gl.deleteBuffer(buffer);
    this.gl.deleteProgram(this.program);
    this.canvas.onpointerdown =
      this.canvas.onpointermove =
      this.canvas.onpointerup =
      this.canvas.onpointercancel =
      this.canvas.onwheel =
        null;
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
};
