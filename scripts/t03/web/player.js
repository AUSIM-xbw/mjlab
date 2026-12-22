"use strict";
const $ = (id) => document.getElementById(id);
const mesh = new MeshView();
const stage = new Scene($("scene"), drawSpace);
const tint = ["#206cc6", "#e48812", "#c72d76"];
const poseView = {
  iso: [0.88, 0.28],
  front: [Math.PI / 2, 0],
  side: [0, 0],
  top: [Math.PI / 2, Math.PI / 2],
};
const layers = [],
  menu = new Map(PLAYLIST.map((c) => [c.key, c]));
let clip = null,
  feedback = {},
  playing = false,
  cursor = 0,
  epoch = 0,
  file = null,
  seen = 0,
  pending = "";
const wristIndex = ["L", "R"].map((hand) =>
  MZ2603.links.findIndex((x) => x.name === hand + "arm09_link"),
);
const side = { left: "左", right: "右", both: "双手" };
const types = {
  fixed: "固定",
  better: "改善",
  worse: "退化",
  typical: "常规",
  center: "中心",
  outer: "外侧",
  static: "静止",
};
function title(c) {
  if (c.kind === "V68")
    return (
      types[c.category] +
      "  ·  " +
      c.id +
      "  " +
      side[c.hand] +
      "  " +
      (c.from_ms / 1000).toFixed(3) +
      " s" +
      (c.source === "fixed" ? "" : "  /  " + c.source)
    );
  return c.id + "   ·   " + (types[c.category] || c.category);
}
function chooseGroup(kind, key) {
  $("kind").value = kind;
  const list = PLAYLIST.filter((c) => c.kind === kind);
  $("clip").replaceChildren(...list.map((c) => new Option(title(c), c.key)));
  if (key) $("clip").value = key;
  loadClip();
}
function loadClip() {
  stop();
  pending = $("clip").value;
  feedback = {};
  clip = null;
  if (file) file.remove();
  $("message").textContent = "正在读取回放";
  file = document.createElement("script");
  file.src = "data/" + pending + ".js";
  file.onerror = () => {
    $("message").textContent = "片段读取失败，请检查解压目录";
  };
  document.head.appendChild(file);
}
function attachMotion(key, packed) {
  if (key !== pending) return;
  const c = menu.get(key);
  if (!c) throw Error(key);
  const data = {};
  for (const [model, s] of Object.entries(packed)) {
    const v = Uint8Array.fromBase64
      ? Uint8Array.fromBase64(s)
      : Uint8Array.from(atob(s), (k) => k.charCodeAt(0));
    const z = new Float32Array(v.buffer);
    if (
      z.length % c.width ||
      z.length > c.width * c.frames ||
      !z.every(Number.isFinite)
    )
      throw Error(model);
    data[model] = z;
  }
  feedback = data;
  clip = c;
  const standard = [
    "P1/A1",
    "P1/H50",
    c.models.includes("P1/B0-P1") ? "P1/B0-P1" : "P1/T02-0512",
  ];
  layers.forEach(({ select }, i) => {
    const value = select.value;
    select.replaceChildren(...c.models.map((m) => new Option(m, m)));
    select.value = c.models.includes(value)
      ? value
      : c.models.includes(standard[i])
        ? standard[i]
        : c.models[i];
  });
  $("message").textContent = "";
  $("slider").max = c.frames - 1;
  $("region").style.left =
    (100 * (c.from_ms - c.first_ms)) / (c.last_ms - c.first_ms) + "%";
  $("region").style.width =
    (100 * (c.to_ms - c.from_ms)) / (c.last_ms - c.first_ms) + "%";
  $("focus").textContent =
    "主窗 " +
    (c.from_ms / 1000).toFixed(3) +
    " – " +
    (c.to_ms / 1000).toFixed(3) +
    " s";
  $("total").textContent = (c.last_ms / 1000).toFixed(3) + " s";
  $("source").textContent = [
    c.kind,
    c.id,
    c.session,
    "输入 SHA-256  " + c.input_sha256,
  ]
    .filter(Boolean)
    .join("  ·  ");
  history.replaceState(null, "", "#" + key);
  cursor = Math.round((c.from_ms - c.first_ms) / 5);
  refit();
}
function frame(model, t) {
  const s = feedback[model],
    i = t * clip.width;
  return s && i >= 0 && i < s.length ? s.subarray(i, i + clip.width) : null;
}
function refit(arms = false) {
  if (!clip) return;
  stage.reset();
  [stage.yaw, stage.pitch] = poseView[$("view").value];
  const bounds = [];
  for (const { select, check } of layers)
    if (check.checked) {
      for (let j = 0; j <= 8; j++) {
        const f = frame(select.value, Math.round(((clip.frames - 1) * j) / 8));
        if (f) {
          const links = forwardLinks(f);
          bounds.push(
            ...boundsOf(
              arms === true
                ? links.filter((t) => t.link.name.includes("arm"))
                : links,
            ),
          );
        }
      }
    }
  stage.fit(bounds);
  stage.zoom = 1.13;
  drawSpace();
}
function drawSpace() {
  if (!clip) return;
  const ms = clip.first_ms + cursor * 5;
  $("slider").value = cursor;
  $("time").textContent = (ms / 1000).toFixed(3) + " s";
  $("step").textContent = cursor + 1 + " / " + clip.frames + " 帧";
  const camera = stage.prepare();
  const robots = [];
  for (const [i, layer] of layers.entries()) {
    const model = layer.select.value;
    const v = frame(model, cursor);
    layer.box.classList.toggle("off", !layer.check.checked);
    const val = v
      ? [
          v[19].toFixed(2),
          v[20].toFixed(2),
          v[0].toFixed(3),
          ms ? v[23].toFixed(3) : "—",
        ]
      : ["缺帧", "缺帧", "—", "—"];
    layer.cells.forEach((e, j) => (e.textContent = val[j]));
    if (!layer.check.checked || !v) continue;
    const links = forwardLinks(v);
    robots.push({ links, color: tint[i] });
    if ($("trail").checked)
      for (const wrist of wristIndex) {
        let p = camera.project(links[wrist].p);
        for (let j = cursor - 4; j >= Math.max(cursor - 64, 0); j -= 4) {
          const old = frame(model, j);
          if (!old) break;
          const q = camera.project(forwardLinks(old)[wrist].p);
          camera.line(p, q, tint[i] + "aa", 1.8);
          p = q;
        }
      }
  }
  seen = robots.length;
  mesh.draw(camera, robots, Number($("opacity").value) / 100);
  $("rig").textContent =
    "200 Hz  ·  " +
    MZ2603.meshCount +
    " STL  ·  " +
    (mesh.gl ? "WebGL 2" : "软件渲染");
}
function stop() {
  playing = false;
  $("play").textContent = "播放";
}
function jump(t) {
  stop();
  if (!clip) return;
  cursor = Math.min(clip.frames - 1, Math.max(0, t));
  drawSpace();
}
function animate(now) {
  if (!playing || !clip) return;
  const t = Math.max(
    0,
    Math.floor(((now - epoch) * parseFloat($("speed").value)) / 5),
  );
  if (t >= clip.frames && !$("loop").checked) {
    jump(clip.frames - 1);
    return;
  }
  if (t % clip.frames !== cursor) {
    cursor = t % clip.frames;
    drawSpace();
  }
  requestAnimationFrame(animate);
}
function play() {
  if (!clip) return;
  if (playing) {
    stop();
    return;
  }
  if (cursor === clip.frames - 1) cursor = 0;
  playing = true;
  $("play").textContent = "暂停";
  epoch = performance.now() - (cursor * 5) / parseFloat($("speed").value);
  requestAnimationFrame(animate);
}
function change(step) {
  const el = $("clip");
  el.selectedIndex =
    (el.selectedIndex + step + el.options.length) % el.options.length;
  loadClip();
}
for (let i = 0; i < 3; i++) {
  const box = document.createElement("div");
  box.className = "layer";
  box.style.setProperty("--accent", tint[i]);
  box.innerHTML =
    '<div class="select"><input type="checkbox" checked><select></select></div><dl>' +
    ["左手 mm", "右手 mm", "腰 yaw rad", "修正 rad/s²"]
      .map((k) => "<div><dt>" + k + "</dt><dd>—</dd></div>")
      .join("") +
    "</dl>";
  const select = box.querySelector("select"),
    check = box.querySelector("input");
  select.setAttribute("aria-label", "策略 " + (i + 1));
  check.setAttribute("aria-label", "显示图层 " + (i + 1));
  select.onchange = check.onchange = drawSpace;
  $("layers").appendChild(box);
  layers.push({ box, select, check, cells: box.querySelectorAll("dd") });
}
$("kind").replaceChildren(
  ...Array.from(new Set(PLAYLIST.map((c) => c.kind)), (k) => new Option(k, k)),
);
$("kind").onchange = () => chooseGroup($("kind").value);
$("clip").onchange = loadClip;
$("prev").onclick = () => change(-1);
$("next").onclick = () => change(1);
$("view").onchange = $("fit").onclick = () => refit();
$("focusArms").onclick = () => refit(true);
$("opacity").oninput = $("trail").onchange = drawSpace;
$("slider").oninput = () => jump(Number($("slider").value));
$("jump").onclick = () => {
  if (clip) jump((clip.from_ms - clip.first_ms) / 5);
};
$("back").onclick = () => jump(cursor - 1);
$("forward").onclick = () => jump(cursor + 1);
$("play").onclick = play;
$("speed").onchange = () => {
  if (playing)
    epoch = performance.now() - (cursor * 5) / parseFloat($("speed").value);
};
window.onkeydown = (e) => {
  if (e.target.matches("input,select,button")) return;
  if (e.key === " ") {
    e.preventDefault();
    play();
  } else if (e.key === "ArrowLeft") jump(cursor - 1);
  else if (e.key === "ArrowRight") jump(cursor + 1);
};
window.onresize = refit;
const first =
  menu.get(decodeURIComponent(location.hash.slice(1))) || PLAYLIST[0];
chooseGroup(first.kind, first.key);
