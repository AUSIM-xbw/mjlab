"use strict";
// Rigid transforms in base_link. The q slots are measured, including the
// locked structural roll and head. No IK, target, receipt or time shift here.
function multiplyQ([x, y, z, w], [a, b, c, d]) {
  return [
    w * a + x * d + y * c - z * b,
    w * b + y * d + z * a - x * c,
    w * c + z * d + x * b - y * a,
    w * d - x * a - y * b - z * c,
  ];
}
function applyRotation(R, v) {
  return [0, 1, 2].map((i) => R[0][i] * v[0] + R[1][i] * v[1] + R[2][i] * v[2]);
}
function forwardLinks(q19) {
  const transforms = [];
  for (const link of MZ2603.links) {
    const parent = transforms[link.parent];
    let p = link.p,
      q = link.q;
    if (link.axis) {
      const half = q19[link.index] / 2;
      q = multiplyQ(q, [
        ...Vec.scale(link.axis, Math.sin(half)),
        Math.cos(half),
      ]);
    }
    if (parent) {
      p = Vec.add(parent.p, applyRotation(parent.R, p));
      q = multiplyQ(parent.q, q);
    }
    transforms.push({ p, q, R: Spatial.axes(q), link });
  }
  return transforms;
}
function boundsOf(links) {
  const out = [];
  for (const { p, R, link } of links)
    for (const m of link.meshes) {
      for (let i = 0; i < 8; i++) {
        const v = [0, 1, 2].map((j) => m.bounds[(i >> j) & 1][j]);
        out.push(Vec.add(p, applyRotation(R, v)));
      }
    }
  return out;
}
// Draw a separate depth-tested layer for each robot. A front link of one
// controller cannot hide the wrist of another. All use exactly one camera.
class MeshView {
  constructor() {
    this.canvas = document.createElement("canvas");
    this.geometry = new Map();
    for (const link of MZ2603.links)
      for (const m of link.meshes) {
        const raw = Uint8Array.fromBase64
          ? Uint8Array.fromBase64(m.vertices)
          : Uint8Array.from(atob(m.vertices), (x) => x.charCodeAt(0));
        this.geometry.set(m, new Float32Array(raw.buffer));
      }
    this.gl = this.canvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
    });
    if (this.gl && !this.gl.isContextLost()) {
      this.canvas.addEventListener(
        "webglcontextlost",
        () => {
          this.fallback();
          requestAnimationFrame(drawSpace);
        },
        { once: true },
      );
      try {
        this.setup();
      } catch (e) {
        console.warn(e);
        this.fallback();
      }
    } else this.fallback();
  }
  fallback() {
    this.gl = null;
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d");
  }
  setup() {
    const gl = this.gl;
    const p = gl.createProgram();
    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
        throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p, shader);
    }
    compile(
      gl.VERTEX_SHADER,
      `#version 300 es
      layout(location=0) in vec3 position;
      layout(location=1) in vec3 normal;
      uniform mat3 R;
      uniform mat3 camera;
      uniform vec3 anchor;
      uniform vec2 extent;
      out vec3 N;
      out vec3 eye;
      void main(){
        vec3 local=camera*(R*position);
        gl_Position=vec4(anchor.xy+local.xy*extent,-(anchor.z+local.z)*0.16,1.);
        N=R*normal;
        eye=camera*N;
      }`,
    );
    compile(
      gl.FRAGMENT_SHADER,
      `#version 300 es
      precision highp float;
      in vec3 N;
      in vec3 eye;
      uniform vec3 tint;
      out vec4 result;
      void main(){
        vec3 n=normalize(N);
        vec3 v=normalize(eye);
        float sky=max(n.z*0.5+0.5,0.);
        float key=max(dot(v,normalize(vec3(-.53,.68,.52))),0.);
        float fill=max(dot(v,normalize(vec3(.8,.25,.4))),0.);
        float gloss=pow(max(dot(v,normalize(vec3(-.3,.3,.91))),0.),20.);
        float rim=pow(1.-abs(v.z),3.);
        vec3 col=tint*(.46+sky*.26+key*.32+fill*.19);
        col=mix(col,vec3(1.),.027+key*.27+gloss*.36+sky*.055);
        col=mix(col,tint*.48,rim*.85);
        result=vec4(col,1.);
      }`,
    );
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS))
      throw Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    this.program = p;
    this.u = {};
    for (const name of ["R", "camera", "anchor", "extent", "tint"])
      this.u[name] = gl.getUniformLocation(p, name);
    this.buffers = new Map();
    for (const [m, data] of this.geometry) {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      this.buffers.set(m, buf);
    }
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
  }
  layer(links, camera, color) {
    const { w, h, project, right, up, back, scale } = camera;
    const gl = this.gl;
    if (!gl) {
      this.software(links, camera, color);
      return;
    }
    const u = this.u;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform3fv(u.tint, color);
    gl.uniform2f(u.extent, (2 * scale) / w, (2 * scale) / h);
    gl.uniformMatrix3fv(
      u.camera,
      false,
      [0, 1, 2].flatMap((i) => [right[i], up[i], back[i]]),
    );
    for (const { link, p, R } of links) {
      const a = project(p);
      gl.uniform3f(u.anchor, (2 * a[0]) / w - 1, 1 - (2 * a[1]) / h, a[2]);
      gl.uniformMatrix3fv(u.R, false, R.flat());
      for (const m of link.meshes) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.get(m));
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
        gl.drawArrays(gl.TRIANGLES, 0, m.triangles * 3);
      }
    }
  }
  // Z-buffered STL fallback for machines where WebGL is disabled.
  software(links, camera, color) {
    const { project, right, up, back, scale } = camera;
    const w = this.canvas.width,
      h = this.canvas.height,
      ctx = this.ctx;
    if (!this.image || this.image.width !== w || this.image.height !== h) {
      this.image = ctx.createImageData(w, h);
      this.depth = new Float32Array(w * h);
    }
    const pixels = this.image.data,
      Z = this.depth;
    Z.fill(-Infinity);
    pixels.fill(0);
    const xyz = new Float64Array(9);
    for (const { link, p, R } of links) {
      const [u, v, d] = project(p);
      const X = R.map((x) => Vec.dot(right, x)),
        Y = R.map((x) => Vec.dot(up, x)),
        D = R.map((x) => Vec.dot(back, x));
      for (const m of link.meshes) {
        const verts = this.geometry.get(m);
        for (let k = 0; k < verts.length; k += 18) {
          for (let j = 0; j < 3; j++) {
            const idx = k + j * 6,
              a = verts[idx],
              b = verts[idx + 1],
              c = verts[idx + 2];
            xyz[j * 3] = u + scale * (X[0] * a + X[1] * b + X[2] * c);
            xyz[j * 3 + 1] = v - scale * (Y[0] * a + Y[1] * b + Y[2] * c);
            xyz[j * 3 + 2] = d + D[0] * a + D[1] * b + D[2] * c;
          }
          const x0 = xyz[0],
            y0 = xyz[1],
            x1 = xyz[3],
            y1 = xyz[4],
            x2 = xyz[6],
            y2 = xyz[7];
          const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
          if (Math.abs(den) < 1e-6) continue;
          const minX = Math.max(0, Math.ceil(Math.min(x0, x1, x2))),
            maxX = Math.min(w - 1, Math.floor(Math.max(x0, x1, x2)));
          const minY = Math.max(0, Math.ceil(Math.min(y0, y1, y2))),
            maxY = Math.min(h - 1, Math.floor(Math.max(y0, y1, y2)));
          const nx = verts[k + 3],
            ny = verts[k + 4],
            nz = verts[k + 5];
          const light = Math.max(
            0,
            -0.53 * (X[0] * nx + X[1] * ny + X[2] * nz) +
              0.68 * (Y[0] * nx + Y[1] * ny + Y[2] * nz) +
              0.52 * (D[0] * nx + D[1] * ny + D[2] * nz),
          );
          for (let y = minY; y <= maxY; y++)
            for (let x = minX; x <= maxX; x++) {
              const a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den;
              if (a < 0 || a > 1) continue;
              const b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den;
              if (b < 0 || a + b > 1) continue;
              const z = a * xyz[2] + b * xyz[5] + (1 - a - b) * xyz[8],
                index = y * w + x;
              if (z <= Z[index]) continue;
              Z[index] = z;
              for (let l = 0; l < 3; l++)
                pixels[index * 4 + l] =
                  255 * (color[l] * (0.63 + light * 0.28) + light * 0.24);
              pixels[index * 4 + 3] = 255;
            }
        }
      }
    }
    ctx.putImageData(this.image, 0, 0);
  }
  draw(camera, robots, opacity) {
    const { g, w, h, d } = camera;
    if (this.gl?.isContextLost()) this.fallback();
    const ratio = this.gl ? d : 1;
    if (
      this.canvas.width !== Math.round(w * ratio) ||
      this.canvas.height !== Math.round(h * ratio)
    ) {
      this.canvas.width = Math.round(w * ratio);
      this.canvas.height = Math.round(h * ratio);
    }
    let layers = 0;
    for (const { links, color } of robots) {
      const rgb = color
        .slice(1)
        .match(/../g)
        .map((x) => parseInt(x, 16) / 255);
      this.layer(links, camera, rgb);
      // Weights chosen to leave a visible silhouette in unshared regions.
      g.globalAlpha = opacity / (1 + layers * 0.3);
      g.drawImage(this.canvas, 0, 0, w, h);
      layers++;
    }
    g.globalAlpha = 1;
  }
}
