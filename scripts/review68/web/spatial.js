"use strict";
// One right-handed world. Camera operations never modify trajectory data.
const Vec = {
  add: (a, b) => a.map((x, i) => x + b[i]),
  sub: (a, b) => a.map((x, i) => x - b[i]),
  scale: (a, f) => a.map((x) => x * f),
  dot: (a, b) => a.reduce((v, x, i) => v + x * b[i], 0),
  unit: (a) => Vec.scale(a, 1 / Math.hypot(...a)),
  mix: (a, b, t) => a.map((x, i) => x + (b[i] - x) * t),
};
const Spatial = {
  slerp(a, b, t) {
    let u = Vec.unit(a),
      v = Vec.unit(b);
    if (Vec.dot(u, v) < 0) v = Vec.scale(v, -1);
    const theta = Math.acos(Math.min(1, Vec.dot(u, v)));
    if (theta < 1e-6) return Vec.unit(Vec.mix(u, v, t));
    return Vec.unit(
      Vec.add(
        Vec.scale(u, Math.sin((1 - t) * theta)),
        Vec.scale(v, Math.sin(t * theta)),
      ),
    );
  },
  blend(a, b, t) {
    return [
      ...Vec.mix(a.slice(0, 3), b.slice(0, 3), t),
      ...this.slerp(a.slice(3), b.slice(3), t),
    ];
  },
  axes(q) {
    const [x, y, z, w] = Vec.unit(q);
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
      [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
      [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
    ];
  },
  error(a, b) {
    if (!a || !b) return [null, null];
    let u = Vec.unit(a.slice(3)),
      v = Vec.unit(b.slice(3));
    if (Vec.dot(u, v) < 0) v = Vec.scale(v, -1);
    return [
      Math.hypot(...Vec.sub(a.slice(0, 3), b.slice(0, 3))) * 1000,
      (720 / Math.PI) *
        Math.atan2(Math.hypot(...Vec.sub(u, v)), Math.hypot(...Vec.add(u, v))),
    ];
  },
};
function surface(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = Math.min(2, window.devicePixelRatio || 1);
  if (
    canvas.width !== Math.round(w * d) ||
    canvas.height !== Math.round(h * d)
  ) {
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
  }
  const g = canvas.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h, d };
}
class Scene {
  constructor(canvas, redraw) {
    this.canvas = canvas;
    this.redraw = redraw;
    this.reset();
    canvas.oncontextmenu = (e) => e.preventDefault();
    canvas.onpointerdown = (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.drag = {
        x: e.clientX,
        y: e.clientY,
        pan: e.button === 2 || e.shiftKey || e.button === 1,
      };
    };
    canvas.onpointermove = (e) => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x,
        dy = e.clientY - this.drag.y;
      if (this.drag.pan) {
        this.pan[0] += dx;
        this.pan[1] += dy;
      } else {
        this.yaw -= dx * 0.009;
        this.pitch = Math.max(-1.57, Math.min(1.57, this.pitch + dy * 0.008));
      }
      this.drag.x = e.clientX;
      this.drag.y = e.clientY;
      this.redraw();
    };
    canvas.onpointerup = canvas.onlostpointercapture = () => {
      this.drag = null;
    };
    canvas.onwheel = (e) => {
      e.preventDefault();
      const prev = this.zoom;
      this.zoom = Math.max(
        0.05,
        Math.min(500, prev * Math.exp(-0.0014 * e.deltaY)),
      );
      const at = [
        e.offsetX - canvas.clientWidth / 2,
        e.offsetY - canvas.clientHeight / 2,
      ];
      this.pan = this.pan.map(
        (p, i) => at[i] - ((at[i] - p) * this.zoom) / prev,
      );
      this.redraw();
    };
  }
  reset() {
    this.yaw = 0.88;
    this.pitch = 0.28;
    this.zoom = 1;
    this.pan = [0, 0];
    this.center = [0, 0, 0];
    this.span = 1;
  }
  fit(points, min = 0.04) {
    if (!points.length) return;
    const lo = [Infinity, Infinity, Infinity],
      hi = [-Infinity, -Infinity, -Infinity];
    for (const p of points)
      for (let i = 0; i < 3; i++) {
        lo[i] = Math.min(lo[i], p[i]);
        hi[i] = Math.max(hi[i], p[i]);
      }
    this.center = Vec.mix(lo, hi, 0.5);
    const a = Math.cos(this.yaw),
      b = Math.sin(this.yaw),
      c = Math.cos(this.pitch),
      s = Math.sin(this.pitch);
    const right = [a, b, 0],
      up = [-b * s, a * s, c];
    let xmax = -Infinity,
      ymax = -Infinity,
      xmin = Infinity,
      ymin = Infinity;
    for (const p of points) {
      const d = Vec.sub(p, this.center),
        x = Vec.dot(d, right),
        y = Vec.dot(d, up);
      xmax = Math.max(x, xmax);
      xmin = Math.min(x, xmin);
      ymax = Math.max(y, ymax);
      ymin = Math.min(y, ymin);
    }
    this.center = Vec.add(
      this.center,
      Vec.add(
        Vec.scale(right, (xmin + xmax) / 2),
        Vec.scale(up, (ymin + ymax) / 2),
      ),
    );
    const w = this.canvas.clientWidth,
      h = this.canvas.clientHeight;
    this.span = Math.max(
      min,
      Math.max((xmax - xmin) / (w - 76), (ymax - ymin) / (h - 137)) *
        Math.min(w - 42, h - 104),
    );
    this.zoom = 1;
    this.pan = [0, 0];
  }
  prepare() {
    const { g, w, h, d } = surface(this.canvas);
    const a = Math.cos(this.yaw),
      b = Math.sin(this.yaw),
      c = Math.cos(this.pitch),
      s = Math.sin(this.pitch);
    const right = [a, b, 0],
      up = [-b * s, a * s, c],
      back = [b * c, -a * c, s];
    const scale = (Math.min(w - 42, h - 104) * this.zoom) / this.span;
    const project = (p) => {
      const x = p[0] - this.center[0],
        y = p[1] - this.center[1],
        z = p[2] - this.center[2];
      return [
        w / 2 + this.pan[0] + scale * (a * x + b * y),
        h / 2 + this.pan[1] - scale * (-b * s * x + a * s * y + c * z),
        x * back[0] + y * back[1] + z * back[2],
      ];
    };
    const line = (a, b, color, width = 1, dash = []) => {
      g.beginPath();
      g.moveTo(a[0], a[1]);
      g.lineTo(b[0], b[1]);
      g.strokeStyle = color;
      g.lineWidth = width;
      g.setLineDash(dash);
      g.stroke();
    };
    const step = Math.pow(10, Math.floor(Math.log10(180 / scale)));
    const z = scale > 1400 ? Math.round(this.center[2] / step) * step : 0;
    const base = this.center.map((v) => Math.round(v / step) * step);
    const n = Math.min(42, Math.ceil(Math.max(w, h) / (step * scale)));
    for (let i = -n; i <= n; i++)
      for (let j = 0; j <= 1; j++) {
        const p = [base[0], base[1], z],
          q = p.slice();
        p[j] += i * step;
        q[j] += i * step;
        p[1 - j] -= n * step;
        q[1 - j] += n * step;
        line(project(p), project(q), i % 5 ? "#dfe8ee66" : "#c6d5de88", 0.8);
      }
    const axisColors = ["#d63448", "#148c5a", "#3458d3"];
    const triad = (pos, dirs, size, labels) => {
      for (let i = 0; i < 3; i++) {
        const axis = dirs[i];
        const p = [
          pos[0] + size * Vec.dot(axis, right),
          pos[1] - size * Vec.dot(axis, up),
        ];
        line(pos, p, axisColors[i], labels ? 2.2 : 1.8);
        g.beginPath();
        g.arc(p[0], p[1], 1.8, 0, 2 * Math.PI);
        g.fillStyle = axisColors[i];
        g.fill();
        if (labels) g.fillText("XYZ"[i], p[0] + 4, p[1] - 2);
      }
    };
    g.font = "600 12px sans-serif";
    const origin = project([0, 0, 0]);
    const world = Spatial.axes([0, 0, 0, 1]);
    if (
      origin[0] > 30 &&
      origin[0] < w - 30 &&
      origin[1] > 60 &&
      origin[1] < h - 50
    ) {
      triad(origin, world, 36, true);
      g.fillStyle = "#566f81";
      g.fillText("O", origin[0] - 13, origin[1] + 3);
    }
    triad([w - 67, 84], world, 33, true);
    const size = step * scale,
      mm = step * 1000;
    line([17, 71], [17 + size, 71], "#4b6274", 1.5);
    for (const x of [17, 17 + size]) line([x, 67], [x, 75], "#4b6274", 1.5);
    g.font = "12px sans-serif";
    g.fillStyle = "#435d71";
    g.fillText(
      "base_link   ·   " +
        Number(mm.toPrecision(3)) +
        " mm / 格   ·   Z = " +
        Math.round(z * 1000) +
        " mm",
      17,
      90,
    );
    return { g, w, h, d, scale, project, line, triad, right, up, back };
  }
}
