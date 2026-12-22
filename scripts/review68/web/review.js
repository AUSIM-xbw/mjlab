"use strict";
const D = window.REVIEW68,
  $ = (id) => document.getElementById(id);
const colors = ["#394553", "#00845b", "#2463d3", "#ed532d"];
const roles = ["Target", ...D.models],
  hands = ["left", "right"],
  cn = { both: "双手", left: "左手", right: "右手" };
const labels = {
  position_mm: "同步位置 mm",
  angle_deg: "同步姿态 °",
  delay_ms: "时延 ms",
  aligned_mm: "对齐位置 mm",
  aligned_deg: "对齐姿态 °",
  J5: "J5 · rad/s³",
  B30: "B30 · rad/s",
  impact_mm_s2: "换向冲击 mm/s²",
  turn_j5: "换向 J5",
  jitter_mm: "保持波动 mm",
  bias_mm: "保持偏差 mm",
  moving_mm: "运动手误差 mm",
  overshoot_mm: "超调 mm",
  extra_crossings: "多余过零",
  settled_ms: "最终停稳 ms",
  not_settled: "未停稳",
  along_error_rms_mm_s: "沿向误差 mm/s",
  lateral_rms_mm_s: "横向速度 mm/s",
  relative_stall: "相对近停 · 沿向 mm/s",
  absolute_stall: "绝对近停 · 沿向 mm/s",
  linear_still: "线速静止",
  linear_slow: "低线速",
  linear_medium: "中线速",
  linear_fast: "高线速",
  angular_still: "角速静止",
  angular_slow: "低角速",
  angular_medium: "中角速",
  angular_fast: "高角速",
  pure_rotation: "纯旋转",
  transition: "到点过渡",
  hold: "稳定保持",
  start: "启动",
  deceleration: "减速",
  after_stop: "停止后",
  turn: "换向",
  steady: "稳定运动",
  slow_steady: "方向稳定慢移",
  legacy_move: "旧近停门槛",
  near: "近区",
  far: "远区",
  high: "高区",
  low: "低区",
  held_hand: "单手保持",
  moving_hand: "单手运动",
  both_move: "双手同时运动",
  better: "改善",
  worse: "退化",
  policies: "两策略差 · 教师好",
  all_hard: "三方困难",
  typical: "匹配对照",
  status: "状态与保护",
  stall: "近停",
  contact: "接触",
  corrected: "动作修正",
  guard: "保护",
  refused: "拒包",
  state_limit: "实测越限",
  command_limit: "指令越限",
  low_pitch: "低俯仰",
  negative_pitch: "负俯仰",
  overspeed: "指令超速",
  overacceleration: "加速度超限",
  detached: "积分脱离",
  sustained: "持续脱离",
  failure: "失败",
  termination: "提前终止",
  ik_failure: "IK 无解",
  window: "定长窗",
  group: "目标区间",
  behavior: "行为诊断",
  all: "全部",
  total: "总分",
  common8: "历史 K00 共同八项",
  position: "位置",
  rotation: "旋转",
  velocity: "速度",
  large_error: "大误差",
  state_jerk: "实测 J5",
  velocity_bend: "速度弯折",
  acceleration_mismatch: "动作不匹配",
  waist_effort: "腰部力矩",
  preview: "远端片段",
};
const title = (k) => labels[k] || k;
const metrics = [
  "position_mm",
  "angle_deg",
  "delay_ms",
  "aligned_mm",
  "aligned_deg",
];
const fmt = (x, n = 2) =>
  x === null || x === "" || !Number.isFinite(+x) ? "—" : (+x).toFixed(n);
const delta = (x, n = 2, tol = 0) =>
  x == null
    ? "—"
    : `<span class="${x < -tol ? "good" : x > tol ? "bad" : ""}">${x > 0 ? "+" : ""}${fmt(x, n)}</span>`;
const badge = (i) =>
  `<i class="swatch ${i === 0 ? "dash" : ""}" style="--color:${colors[i]}"></i>${roles[i]}`;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const choices = (node, items, fn = title) => {
  node.innerHTML = items
    .map((x) => `<option value="${x}">${fn(x)}</option>`)
    .join("");
};
const htmlTable = (heads, rows) =>
  `<div class="scroll"><table><thead><tr>${heads.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const tr = (cells, data = "") =>
  `<tr ${data}>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`;
const notice = (text) => `<div class="note">${text}</div>`;
const params = new URLSearchParams(location.hash.slice(1));
const pairs = [
    [2, 1],
    [1, 0],
    [2, 0],
  ],
  pairName = (i) => pairs[i].map((j) => roles[j + 1]).join(" − ");
const sides = () => (side === "both" ? [0, 1] : [hands.indexOf(side)]);
const source = D.tracks.filter(
  (r) =>
    r.scope === "official" && r.hand === "both" && r.controller === D.models[0],
);
const groups = [...new Set(D.coverage.map((x) => x.group))];
const handleError = (e) => {
  $("error").hidden = false;
  $("error").textContent =
    "回放加载失败 · " +
    (e.message || e) +
    "　请核对同目录 data 文件与浏览器支持。";
};
window.addEventListener("error", (e) => handleError(e.error || e));
window.addEventListener("unhandledrejection", (e) => handleError(e.reason));
const selected = (id, k, v) =>
  document
    .querySelectorAll(`#${id} [data-${k}]`)
    .forEach((b) => b.classList.toggle("active", b.dataset[k] === String(v)));
const lite = D.lite;
const previews = D.preview.map((id) => D.clips.find((x) => x.event_id === id));
let side = "both",
  aligned = false,
  tick = 0,
  start = 0,
  end = 0,
  active = null,
  mode = "summary",
  file = null,
  track = null,
  items = [],
  overview = null;
let playing = false,
  clock,
  shown = [true, true, true, true],
  reverse = false,
  byTime = false,
  sortKey = "difference";
let request = "",
  navPage = 0,
  pathCache,
  plotCache,
  dragStart;
let initial = true;
const scene = new Scene($("scene"), drawSpace);
const meshView = new MeshView();
let previewTick = 0,
  previewPlaying = false,
  viewMode = "robot",
  lastRobot = [];
function articulation(j, t) {
  let q, aux;
  if (overview) {
    const row = overview.joints[j][t];
    if (!row) return null;
    q = row.slice(0, 16);
    aux = row.slice(16);
  } else {
    q = at(j + "_q", t, 0, 16);
    aux = at(j + "_aux", t, 0, 3);
  }
  if (!q || !aux) return null;
  return [q[0], q[1], aux[0], ...q.slice(2), aux[1], aux[2]];
}
function bodies(t) {
  const out = [];
  for (let i = 0; i < 3; i++)
    if (shown[i + 1]) {
      const q = articulation(i, t);
      if (q)
        out.push({ role: i + 1, links: forwardLinks(q), color: colors[i + 1] });
    }
  return out;
}
function previewPause() {
  previewPlaying = false;
  $("previewPlay").textContent = "▶ 概览播放";
}
function previewPlay() {
  if (previewPlaying || !overview) {
    previewPause();
    syncHash();
    return;
  }
  if (previewTick >= overview.ticks.length - 1) previewTick = 0;
  const base = performance.now() - overview.ticks[previewTick] * 5;
  previewPlaying = true;
  $("previewPlay").textContent = "Ⅱ 暂停";
  function step(now) {
    if (!previewPlaying || !overview) return;
    const old = previewTick;
    while (
      previewTick + 1 < overview.ticks.length &&
      overview.ticks[previewTick + 1] * 5 <= now - base
    )
      previewTick++;
    if (old !== previewTick) render();
    if (previewTick === overview.ticks.length - 1) {
      previewPause();
      syncHash();
    } else requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}
const pick = (id, v) => {
  if ([...$(id).options].some((o) => o.value === String(v))) $(id).value = v;
};
const stat = (r, k) => fmt(r[k], 3);
const filterSide = () => $("side").value;
const scope = () => $("scope").value;
const colName = (v) => `<b>${v}</b>`;
function syncHash() {
  if (!track) return;
  const p = new URLSearchParams({
    id: track.id,
    t: tick * 5,
    from: start * 5,
    to: end * 5,
    hand: side,
    align: +aligned,
    tab: mode,
  });
  if (active) p.set("event", active.event_id);
  if (file?.key.startsWith("fixed-")) p.set("fixed", file.key);
  for (const k of [
    "scope",
    "side",
    "pair",
    "metric",
    "behavior",
    "category",
    "kind",
    "label",
    "attribute",
    "group",
    "joint",
    "signal",
    "trail",
    "search",
  ]) {
    if ($(k).value) p.set(k, $(k).value);
  }
  p.set("mesh", +$("robot").checked);
  p.set("paths", +$("paths").checked);
  p.set("camera", $("camera").value);
  p.set("framing", viewMode);
  p.set("sort", sortKey);
  p.set("reverse", +reverse);
  p.set("roles", shown.map(Number).join(""));
  if (previewPlaying) return;
  history.replaceState(null, "", "#" + p.toString());
}
function summary() {
  const rows = D.summary.filter(
    (x) => x.scope === scope() && x.hand === filterSide(),
  );
  const heads = [
    "控制器",
    ...metrics.map((k) => `<button data-go="${k}">${title(k)}</button>`),
    "完成",
    "有效帧",
    "修正拍",
    "低俯仰",
    "可信 pitch RMS",
  ];
  const vals = rows.map((r, i) =>
    tr([
      badge(i + 1),
      ...metrics.map((k) => colName(stat(r, k))),
      `${r.complete}/${source.length}`,
      fmt(100 * r.coverage, 2) + "%",
      r.corrected_ticks,
      fmt((r.low_pitch_ticks / r.regular_ticks) * 100, 1) + "%",
      fmt(r.pitch_rms) + " N·m",
    ]),
  );
  const a = rows[2],
    b = rows[1];
  const note = `${pairName(0)}　${metrics.map((k) => title(k) + " " + (a[k] == null || b[k] == null ? "—" : delta(a[k] - b[k], 3))).join("　 ·　 ")}`;
  const names = ["waist", "left", "right"];
  const jointRows = [];
  for (let i = 1; i < 4; i++)
    for (const name of names) {
      const row = [
        badge(i),
        { waist: "腰", left: "左臂", right: "右臂" }[name],
      ];
      for (const k of ["J5", "B30"]) {
        const a = D.joints.filter(
          (x) =>
            x.controller === roles[i] && x.group === name && x.metric === k,
        );
        const n = a.reduce((s, r) => s + Number(r.n), 0);
        const rms = Math.sqrt(a.reduce((s, r) => s + r.n * r.rms ** 2, 0) / n);
        const peak = a.sort((x, y) => y.short_rms - x.short_rms)[0];
        row.push(
          fmt(rms, 4),
          peak
            ? `<button data-jump="${peak.id}" data-ms="${peak.short_start_ms}" data-group="${name}" data-axis="${peak.worst_axis}" data-signal="${k}">${peak.worst_axis}　#${peak.id} · ${peak.short_start_ms} ms</button>`
            : "—",
        );
      }
      jointRows.push(tr(row));
    }
  return (
    htmlTable(heads, vals) +
    notice(note) +
    `<details><summary>实测平滑性与完整性　·　J5 / B30 和最差 100 ms 窗</summary>` +
    htmlTable(
      [
        "控制器",
        "部位",
        "J5 RMS",
        "最差短窗所在轨迹与该段最差轴",
        "B30 RMS",
        "最差短窗所在轨迹与该段最差轴",
      ],
      jointRows,
    ) +
    htmlTable(
      [
        "控制器",
        "失败",
        "早停",
        "拒包",
        "无解",
        "保护",
        "接触",
        "实测越限",
        "指令越限",
        "持续脱离",
        "可信 yaw RMS",
      ],
      rows.map((r, i) =>
        tr([
          badge(i + 1),
          r.failed,
          r.early,
          r.rejected,
          r.no_solution ?? "—",
          r.guard_ticks,
          r.contact_ticks,
          r.state_limit_ticks,
          r.command_limit_ticks,
          r.sustained_ticks,
          fmt(r.yaw_rms),
        ]),
      ),
    ) +
    `<p class="hint">平滑性和安全计数始终用全段原始反馈。时延为每轨迹每手等权。${scope() === "common" ? "共同有效要求三方同步及各自对齐插值的左右端均有效，沿用整段时延。" : "误差按原始 50 Hz 帧汇总，末尾延长段只用于时移采样。"} 点击指标名进入轨迹差值分布。</p></details>`
  );
}
function trackList() {
  const metric = $("metric").value,
    side = filterSide(),
    [a, b] = pairs[+$("pair").value],
    tol = D.thresholds.tolerance[metric];
  const rows = D.tracks.filter((x) => x.hand === side && x.scope === scope());
  const entries = source.filter(matchSearch).map((s) => {
    const models = D.models.map((name) =>
      rows.find((x) => x.controller === name && x.id === s.id),
    );
    const values = models.map((r) => r[metric]);
    const failed = models.some((m) => !m.complete);
    const difference =
      values[a] == null || values[b] == null || failed
        ? null
        : values[a] - values[b];
    return { ...s, values, failed, difference, coverage: models[0].coverage };
  });
  const stat = D.directions.find(
    (r) =>
      r.hand === side &&
      r.scope === scope() &&
      r.first === roles[a + 1] &&
      r.second === roles[b + 1] &&
      r.metric === metric,
  );
  const sortable = (e) =>
    sortKey === "difference"
      ? e.difference
      : sortKey.startsWith("value")
        ? e.values[+sortKey.slice(-1)]
        : e[sortKey];
  entries.sort(
    (x, y) =>
      (reverse ? 1 : -1) *
      ((sortable(x) ?? -Infinity) - (sortable(y) ?? -Infinity)),
  );
  const vals = entries.filter((x) => x.difference !== null),
    max = Math.max(tol, ...vals.map((x) => Math.abs(x.difference)));
  let chart = `<div class="bar" aria-label="逐轨迹差值分布">`;
  for (const row of [...vals].sort((x, y) => x.difference - y.difference)) {
    const v = row.difference;
    chart += `<button data-id="${row.id}" style="--tone:${v < -tol ? "#168362" : v > tol ? "#dd6348" : "#9ab0bd"};height:${(Math.abs(v) * 100) / max}%" title="#${row.id}　${fmt(v, 3)}"></button>`;
  }
  const data = entries.map((r) =>
    tr(
      [
        `<b>#${r.id}</b>`,
        r.session,
        fmt(r.seconds),
        ...r.values.map((x) => fmt(x, 3)),
        delta(r.difference, 3, tol),
        fmt(r.coverage * 100) + "%",
        r.failed ? "失败" : "完整",
      ],
      `data-id="${r.id}" class="${track?.id === r.id ? "current" : ""}"`,
    ),
  );
  const top = `<div class="hist">${chart}</div><div><b>${source.length} 段 · 改善 / 持平 / 退化</b>　严格 ${stat.strict_better} / ${stat.strict_equal} / ${stat.strict_worse}　容差 ±${tol}　${stat.better} / ${stat.equal} / ${stat.worse}　缺测 ${stat.missing}　失败 ${stat.failed}<br>左差右好 ${stat.left_bad_right_good}　左好右差 ${stat.left_good_right_bad}　最大改善或最小差 <button data-id="${stat.min_id}">#${stat.min_id} ${delta(stat.min_delta, 3)}</button>　最大差 <button data-id="${stat.max_id}">#${stat.max_id} ${delta(stat.max_delta, 3)}</button></div></div>`;
  return (
    top +
    htmlTable(
      ["轨迹", "源会话", "秒", ...roles.slice(1), "差值", "覆盖", "状态"].map(
        (s, i) =>
          i === 1 || i === 8
            ? s
            : `<span data-sort="${["id", "", "seconds", "value0", "value1", "value2", "difference", "coverage"][i]}">${s} ↕</span>`,
      ),
      data,
    ) +
    `<p class="hint">每柱一段，按差值从小到大排列，柱高为差值绝对值。绿为改善，灰为工程持平，红为退化。统计取全部轨迹，搜索只筛选显示。点表头排序，点任一行或柱进入回放。</p>`
  );
}
const matchSearch = (r) =>
  `${r.id} ${r.session}`
    .toLowerCase()
    .includes($("search").value.trim().toLowerCase());
function behaviorList() {
  const g = $("behavior").value;
  const rows = D.behavior.filter(
    (x) =>
      (g === "all" || g === x.group) &&
      (filterSide() === "both" || x.hand === filterSide()) &&
      x.scope === (scope() === "common" ? "common" : "raw"),
  );
  const [a, b] = pairs[+$("pair").value];
  const k = $("metric").value;
  const lines = [];
  for (const r of rows.filter((r) => r.controller === D.models[0])) {
    const same = rows.filter((y) => y.hand === r.hand && y.group === r.group);
    const values = same.map((x) => x[k]);
    const diff =
      values[a] == null || values[b] == null ? null : values[a] - values[b];
    lines.push(
      tr(
        [
          title(r.group),
          cn[r.hand],
          r.trajectories,
          r.sessions,
          r.segments,
          fmt(r.seconds, 3),
          fmt(100 * r.fraction, 3) + "%",
          ...values.map((x) => fmt(x, 3)),
          delta(diff, 3),
          r.status === "ok" ? "充分" : r.status === "NA" ? "无样本" : "低覆盖",
        ],
        `data-groupname="${r.group}" data-side="${r.hand}"`,
      ),
    );
  }
  const info =
    g !== "all"
      ? rows.map((r) =>
          tr([
            badge(roles.indexOf(r.controller)),
            cn[r.hand],
            r.episodes,
            fmt(r.bias_mm),
            fmt(r.jitter_mm, 3),
            fmt(r.moving_mm),
            r.relative_n ?? "—",
            fmt(r.relative_per_min),
            fmt(r.relative_forward_peak_mm_s),
            fmt(r.lateral_rms_mm_s),
            fmt(r.displacement_ratio, 3),
            fmt(r.settled_ms),
            r.not_settled_n ?? "—",
            fmt(r.not_settled, 3),
            fmt(r.extra_crossings, 3),
          ]),
        )
      : [];
  return (
    htmlTable(
      [
        "行为",
        "手",
        "轨迹",
        "会话",
        "片段",
        "有效秒",
        "覆盖",
        ...D.models,
        "差值",
        "样本",
      ],
      lines,
    ) +
    (info.length
      ? htmlTable(
          [
            "控制器",
            "手",
            "诊断窗",
            "偏差 mm",
            "波动 mm",
            "运动手 mm",
            "近停",
            "次/分",
            "向前追赶峰",
            "横速 RMS",
            "位移率",
            "停稳 ms",
            "可判定窗",
            "未稳率",
            "额外过零",
          ],
          info,
        )
      : "") +
    `<p class="hint">点行为行查看专题统计和同窗片段。速度为 mm/s，对齐使用整段固定时延。不同分组可重叠，低覆盖为少于 5 个会话或 10 秒。— 表示不可用。</p>` +
    (g !== "all"
      ? `<button id="openGroup">定位 ${title(g)} 的真实片段 →</button>`
      : "")
  );
}

function eventTable(pool, n = 80) {
  return htmlTable(
    [
      "轨迹 · 手",
      "类型",
      "指标",
      "区间 ms",
      "定位 ms",
      ...D.models,
      "候选 − 基线",
      "运动标签",
      "有效",
      "定位",
    ],
    pool
      .slice(0, n)
      .map((r) =>
        tr(
          [
            `<b>#${r.id} · ${cn[r.hand]}</b>`,
            title(r.category || r.kind) + (r.source ? " · " + r.source : ""),
            title(r.metric),
            `${r.start_ms} – ${r.end_ms}`,
            r.worst_ms,
            ...["teacher", "baseline", "candidate"].map((k) => fmt(r[k], 3)),
            r.kind === "status" || r.kind === "stall"
              ? fmt(r.delta, 3)
              : delta(r.delta, 3),
            r.labels.split(" ").slice(0, 3).map(title).join(" · "),
            fmt(100 * r.coverage, 0) + "%",
            !lite || r.preview ? "回放 ↗" : "概览 ↗",
          ],
          `data-event="${r.event_id}" class="${active?.event_id === r.event_id ? "current" : ""}"`,
        ),
      ),
  );
}
function eventList() {
  const filter = $("category").value,
    k = $("metric").value;
  let pool =
    filter === "preview"
      ? previews
      : D.clips.filter((x) => filter === "all" || filter === x.category);
  pool = pool.filter(
    (r) =>
      (k === "all" || k === r.metric) &&
      matchSearch(r) &&
      (filterSide() === "both" || filterSide() === r.hand),
  );
  if (filter !== "preview")
    pool.sort((x, y) => (reverse ? -1 : 1) * (x.rank - y.rank));
  return (
    eventTable(pool, pool.length) +
    `<p class="hint">共 ${pool.length} 个代表片段。定长窗取均值，J5、B30 取 RMS。状态行显示该窗发生比例，近停行显示向前速度。候选减基线，时延与误差负值为改善。筛选独立于历史 K00。${lite ? "仅标记回放的片段有逐拍信号。" : "点击下方本段事件可查全部窗口。"}</p>`
  );
}
function dashboard(configure = false) {
  selected("nav", "tab", mode);
  if (configure) {
    const last = $("metric").value;
    const fields =
      mode === "events"
        ? ["all", ...new Set(D.clips.map((x) => x.metric))]
        : mode === "behavior"
          ? [
              ...metrics.filter((x) => x !== "delay_ms"),
              "jitter_mm",
              "overshoot_mm",
              "along_error_rms_mm_s",
              "lateral_rms_mm_s",
              "extra_crossings",
            ]
          : metrics;
    choices($("metric"), fields);
    pick("metric", mode === "events" ? "all" : last || "aligned_mm");
  }
  $("filters").hidden = mode === "summary";
  $("pair").hidden = mode === "events";
  $("category").hidden = mode !== "events";
  $("scope").hidden = mode === "events";
  $("behavior").hidden = mode !== "behavior";
  $("sort").hidden = mode !== "tracks";
  $("search").hidden = mode === "behavior";
  $("sort").textContent = reverse ? "改善在前 ↑" : "退化在前 ↓";
  $("view").innerHTML = {
    summary,
    tracks: trackList,
    behavior: behaviorList,
    events: eventList,
  }[mode]();
  if ($("openGroup"))
    $("openGroup").onclick = () => {
      const g = $("behavior").value;
      const match = D.coverage.find(
        (x) =>
          x.group === g &&
          x.trajectories &&
          (filterSide() === "both" || x.hand === filterSide()),
      );
      if (!match) {
        $("openGroup").textContent = "当前门槛无可用片段";
        return;
      }
      const id = match.ids.split(" ").includes(String(track?.id))
        ? track.id
        : match.ids.split(" ")[0];
      setSide(match.hand);
      if (lite) {
        const clip = previews.find(
          (x) => x.labels.split(" ").includes(g) && x.hand === side,
        );
        navigate(clip?.id || id, clip);
      } else navigate(id, null, g);
    };
  if (!initial) syncHash();
}
function localEvents() {
  if (!file && !overview) return;
  const kind = $("kind").value,
    label = $("label").value,
    k = $("attribute").value;
  const pool = items.filter(
    (x) =>
      (kind === "all" || kind === x.kind) &&
      (k === "all" || k === x.metric) &&
      (label === "all" || x.labels.split(" ").includes(label)) &&
      (x.hand === side || x.hand === "both" || side === "both"),
  );
  pool.sort((a, b) =>
    byTime
      ? Math.abs(a.worst_ms - tick * 5) - Math.abs(b.worst_ms - tick * 5)
      : Math.abs(+b.delta) - Math.abs(+a.delta),
  );
  const n = 80;
  navPage = clamp(navPage, 0, Math.max(0, Math.ceil(pool.length / n) - 1));
  $("count").textContent = pool.length
    ? `${navPage * n + 1}–${Math.min(pool.length, navPage * n + n)} / ${pool.length}`
    : "无匹配";
  $("cases").innerHTML =
    eventTable(pool.slice(navPage * n, navPage * n + n)) +
    `<div class="row"><button id="prevPage">上一页</button><button id="nextPage">下一页</button><span>定长窗定位差值同向极值，行为窗定位诊断峰，状态窗定位起点或修正峰。${lite ? "精简版详见 events.csv.gz。" : ""}</span></div>`;
  $("prevPage").onclick = () => {
    navPage--;
    localEvents();
  };
  $("nextPage").onclick = () => {
    navPage++;
    localEvents();
  };
  $("near").textContent = byTime ? "按差值绝对值排序" : "按距游标排序";
}
function setSide(x) {
  if (!cn[x]) return;
  side = x;
  selected("hands", "hand", x);
  pathCache = null;
  plotCache = null;
}
function setAligned(q) {
  aligned = q;
  selected("timing", "align", +q);
  pathCache = null;
  plotCache = null;
}
function useScript(name) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    const dir = name.startsWith("fixed-") ? "matched_windows/data" : "data";
    tag.src = `${dir}/${name}.js`;
    tag.onload = () => {
      tag.remove();
      resolve();
    };
    tag.onerror = () => {
      tag.remove();
      reject(new Error(`${dir}/${name}.js`));
    };
    document.head.appendChild(tag);
  });
}
async function decode(spec, compressed) {
  const [type, shape, encoded] = spec;
  let array = Uint8Array.fromBase64
    ? Uint8Array.fromBase64(encoded)
    : Uint8Array.from(atob(encoded), (x) => x.charCodeAt(0));
  let buffer = array.buffer;
  if (compressed)
    buffer = await new Response(
      new Blob([array]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).arrayBuffer();
  const C = {
    "<f4": Float32Array,
    "<f8": Float64Array,
    "|i1": Int8Array,
    "|b1": Uint8Array,
    "<i4": Int32Array,
    "|u1": Uint8Array,
    "<i2": Int16Array,
  }[type];
  if (!C) throw new Error("未知数据类型 " + type);
  const values = new C(buffer),
    width = shape.slice(1).reduce((x, y) => x * y, 1);
  if (values.length !== shape[0] * width) throw new Error("波形长度不符");
  return { values, width, n: shape[0] };
}
let pending;
window.accept68 = (data) => {
  if (data.key !== request) return;
  pending = (async () => {
    const fields = {};
    for (const [k, v] of Object.entries(data.fields))
      fields[k] = await decode(v, data.compressed);
    if (data.key === request) file = { ...data, fields };
  })();
};
window.overview68 = (id, data) => {
  if (request !== id + "-overview") return;
  pending = (async () => {
    for (const k of ["joints", "xyz"]) {
      const rows = [];
      for (const field of data[k]) {
        const { width, n, values } = await decode(field, false);
        rows.push(
          Array.from({ length: n }, (_, i) =>
            Array.from(values.subarray(i * width, (i + 1) * width)),
          ),
        );
      }
      data[k] = rows;
    }
    if (request === id + "-overview") overview = data;
  })();
};
window.events68 = (id, data) => {
  if (track.id !== id) return;
  items = data;
  for (const row of items)
    for (const k of [
      "start_ms",
      "end_ms",
      "worst_ms",
      "coverage",
      "teacher",
      "baseline",
      "candidate",
      "delta",
    ]) {
      row[k] = row[k] === "" ? null : +row[k];
    }
};
function datum(name, t, i = 0) {
  if (!file) return null;
  const a = file.fields[name],
    n = t - file.offset;
  return a && n >= 0 && n < a.n && i >= 0 && i < a.width
    ? a.values[n * a.width + i]
    : null;
}
function at(name, t, offset, length) {
  const a = file?.fields[name],
    n = t - (file?.offset || 0);
  if (!a || n < 0 || n >= a.n) return null;
  const i = n * a.width + offset;
  return Array.from(a.values.subarray(i, i + length));
}
function lag(r, h) {
  if (!r) return 0;
  return track.lags[r - 1][h];
}
function wrist(r, h, t, shift = aligned) {
  if (!file || t < file.offset || t > file.end) return null;
  if (!r) return at("target", t, h * 7, 7);
  const key = r - 1 + "_";
  const dt = shift ? lag(r, h) : 0;
  if (dt === null) return null;
  const k = t + Math.floor(dt / 5),
    frac = (dt % 5) / 5;
  if (
    shift &&
    (!datum(key + "valid", k) || !datum(key + "valid", k + (frac ? 1 : 0)))
  )
    return null;
  const p = at(key + "pose", k, h * 7, 7);
  if (!p || !frac) return p;
  const q = at(key + "pose", k + 1, h * 7, 7);
  return q ? Spatial.blend(p, q, frac) : null;
}
function activePath() {
  if (overview) return null;
  const key = [track.id, aligned, file?.key].join("/");
  if (pathCache?.key === key) return pathCache.paths;
  const paths = roles.map((_, r) =>
    hands.map((_, h) => {
      const pts = [];
      for (let i = file.offset; i <= file.end; i++)
        pts.push(wrist(r, h, i)?.slice(0, 3) || null);
      return pts;
    }),
  );
  pathCache = { key, paths };
  return paths;
}
function focus(which = viewMode) {
  if (!file && !overview) return;
  viewMode = which;
  let points = [];
  if ((which === "robot" || which === "arms") && $("robot").checked) {
    const a = overview ? 0 : start,
      b = overview ? overview.ticks.length - 1 : end;
    const samples = new Set([a, b, overview ? previewTick : tick]);
    for (let k = 0; k <= 12; k++)
      samples.add(Math.round(a + ((b - a) * k) / 12));
    for (const t of samples)
      for (const body of bodies(t))
        points.push(
          ...boundsOf(which === "arms" ? body.links.slice(1) : body.links),
        );
  }
  if (overview) {
    for (const [r, path] of overview.xyz.entries())
      if (shown[r])
        for (const h of sides())
          points.push(...path.map((p) => p.slice(h * 3, h * 3 + 3)));
  } else if (file) {
    let a = start,
      b = end;
    if (which === "all") {
      a = file.offset;
      b = file.end;
    }
    if (which === "focus") {
      a = tick;
      b = tick;
    }
    const paths = activePath();
    for (let r = 0; r < 4; r++)
      if (shown[r])
        for (const h of sides()) {
          const path = paths[r][h];
          for (let i = a; i <= b; i++)
            if (path[i - file.offset]) points.push(path[i - file.offset]);
        }
  }
  scene.fit(points, which === "focus" ? 0.035 : 0.065);
  drawSpace();
}
function setBounds(a, b, current) {
  if (!file) return;
  start = clamp(Math.round(a), file.offset, file.end - 1);
  end = clamp(Math.round(b), start + 1, file.end);
  tick = clamp(Math.round(current), start, end);
  $("from").value = start * 5;
  $("to").value = end * 5;
  $("scrub").min = start;
  $("scrub").max = end;
  plotCache = null;
  renderReward();
}
async function navigate(id, event = null, group = null, restore = false) {
  pause();
  previewPause();
  const row = source.find((x) => x.id === +id);
  if (!row) throw new Error("轨迹不存在");

  track = {
    ...row,
    lags: D.models.map((name) =>
      hands.map(
        (h) =>
          D.tracks.find(
            (x) =>
              x.id === row.id &&
              x.controller === name &&
              x.scope === "official" &&
              x.hand === h,
          ).delay_ms,
      ),
    ),
  };
  if (event && event.hand !== "both") setSide(event.hand);
  $("track").value = row.id;
  $("session").textContent = row.session + " · " + fmt(row.seconds, 2) + " s";
  // Fixed historical windows have independent 200 Hz packets in the preview.
  // Only a validated key for the current recording can select a local script.
  let key = String(row.id);
  if (lite) {
    key = event?.preview ? event.event_id : `${row.id}-overview`;
    const fixed = restore && !event ? params.get("fixed") : null;
    if (fixed && /^fixed-[0-9]+-(left|right)-[0-9]+$/.test(fixed) &&
        fixed.startsWith(`fixed-${row.id}-`)) {
      key = fixed;
    }
  }
  const token = (request = key);
  $("error").hidden = true;
  $("message").textContent = "正在读取 #" + row.id + " …";
  if (file?.key !== key) {
    $("scene")
      .getContext("2d")
      .clearRect(0, 0, $("scene").width, $("scene").height);
    $("pose").textContent = "";
    $("cursor").textContent = "";
    $("machine").textContent = "";
    file = null;
    overview = null;
    items = [];
    pending = null;
    pathCache = null;
    plotCache = null;
    await Promise.all([
      useScript(key),
      ...(lite ? [] : [useScript(`${row.id}-events`)]),
    ]);
    if (request !== token) return;
    await pending;
    if (request !== token) return;
    if (!file && !overview) throw new Error("空回放 " + key);
    if (lite) items = D.clips.filter((x) => x.id === row.id);
  }
  $("overviewPlayer").hidden = !overview;
  for (const el of ["signals", "transport", "timing"])
    $(el).hidden = !!overview;
  for (const el of ["trail", "axes", "tails", "links", "focus"])
    $(el).disabled = !!overview;
  choices($("kind"), ["all", ...new Set(items.map((x) => x.kind))]);
  choices($("label"), [
    "all",
    ...new Set(items.flatMap((x) => x.labels.split(" ")).filter(Boolean)),
  ]);
  choices($("attribute"), ["all", ...new Set(items.map((x) => x.metric))]);
  if (group) {
    pick("label", group);
    const pool = items.filter(
      (x) =>
        x.labels.split(" ").includes(group) &&
        (side === "both" || side === x.hand),
    );
    const exact = pool.filter(
      (x) => x.kind === "group" || x.kind === "behavior",
    );
    event =
      (exact.length ? exact : pool).sort(
        (a, b) =>
          b.coverage - a.coverage || Math.abs(b.delta) - Math.abs(a.delta),
      )[0] || null;
  }
  active = event;
  navPage = 0;
  scene.reset();
  viewMode = restore && params.has("framing") ? params.get("framing") : "robot";
  if (restore) {
    if (params.has("hand")) setSide(params.get("hand"));
    $("robot").checked = params.get("mesh") !== "0";
    $("paths").checked = params.get("paths") !== "0";
    pick("camera", params.get("camera"));
  } else pick("camera", "oblique");
  setCamera();
  if (file) {
    let a = file.offset,
      b = file.end,
      t = Math.floor((a + b) / 2);
    if (event) {
      a = Math.max(a, (event.start_ms - D.thresholds.context_ms) / 5);
      b = Math.min(b, (event.end_ms + D.thresholds.context_ms) / 5);
      t = event.worst_ms / 5;
    }
    if (restore) {
      if (params.has("from")) a = +params.get("from") / 5;
      if (params.has("to")) b = +params.get("to") / 5;
      if (params.has("t")) t = +params.get("t") / 5;
      for (const k of ["kind", "label", "attribute"]) pick(k, params.get(k));
      if (params.get("hand")) setSide(params.get("hand"));
    }
    setBounds(a, b, t);
    if (!restore && active) pick("trail", "window");
  } else {
    start = 0;
    end = Math.round(row.seconds * 200);
    const target =
      restore && params.has("t")
        ? +params.get("t") / 5
        : event
          ? event.worst_ms / 5
          : 0;
    previewTick = overview.ticks.reduce(
      (ix, u, i) =>
        Math.abs(u - target) < Math.abs(overview.ticks[ix] - target) ? i : ix,
      0,
    );
    $("previewTime").max = overview.ticks.length - 1;
  }
  focus();
  localEvents();
  render();
  if (!initial && !document.fullscreenElement)
    $("viewer").scrollIntoView({ block: "start" });
  initial = false;
}

function drawSpace() {
  if (!file && !overview) return;
  const camera = scene.prepare();
  const { g, w, h, project, line, triad } = camera;
  if (overview) {
    tick = overview.ticks[previewTick];
    $("previewTime").value = previewTick;
  }
  lastRobot = $("robot").checked ? bodies(overview ? previewTick : tick) : [];
  if (lastRobot.length)
    meshView.draw(camera, lastRobot, Number($("opacity").value) / 100);
  $("scene").dataset.robots = lastRobot.length;
  $("machine").textContent = lastRobot.length
    ? "实测 q · " +
      lastRobot.length +
      " 台整机 · " +
      tick * 5 +
      " ms" +
      (aligned && !overview ? " · 仅腕标做时延对齐" : "")
    : "末端轨迹";
  $("bodyfit").classList.toggle("active", viewMode === "robot");
  $("armfit").classList.toggle("active", viewMode === "arms");
  $("handfit").classList.toggle("active", viewMode === "window");
  const paths = activePath();
  const style = $("trail").value;
  function drawPath(r, hand, a, b, alpha, width) {
    g.globalAlpha = alpha;
    g.strokeStyle = colors[r];
    g.lineWidth = width;
    g.lineCap = "round";
    g.setLineDash(r === 0 ? [7, 5] : []);
    let path = null;
    if (overview) path = overview.xyz[r];
    else if (paths) path = paths[r][hand];
    if (!path) return;
    g.beginPath();
    let inside = false;
    const low = overview ? 0 : a - file.offset,
      high = overview ? path.length - 1 : b - file.offset;
    for (let k = low; k <= high; k++) {
      const pos = path[k];
      if (!pos) {
        inside = false;
        continue;
      }
      const [x, y] = project(
        overview ? pos.slice(hand * 3, hand * 3 + 3) : pos,
      );
      if (inside) g.lineTo(x, y);
      else g.moveTo(x, y);
      inside = true;
    }
    g.stroke();
    g.setLineDash([]);
    g.globalAlpha = 1;
  }
  const handLabels = [];
  for (const hand of sides()) {
    const all = style === "all",
      past = style === "past",
      tail = style === "tail";
    const a = all ? file?.offset : tail ? Math.max(start, tick - 50) : start;
    const b = all ? file?.end : past || tail ? tick : end;
    const length = b - a;
    for (const r of [1, 2, 3, 0])
      if (shown[r] && $("paths").checked) {
        const fine = length > 1600;
        drawPath(
          r,
          hand,
          a,
          b,
          overview ? 0.77 : fine ? 0.42 : 0.83,
          fine ? 1.15 : 2,
        );
        if (!overview && $("tails").checked && !tail)
          drawPath(r, hand, Math.max(start, tick - 50), tick, 0.95, 3.3);
      }
    const first = shown.findIndex(Boolean);
    if (first < 0) continue;
    if (overview) {
      for (const r of [0, 1, 2, 3])
        if (shown[r]) {
          const row = overview.xyz[r][previewTick];
          if (!row) continue;
          const [x, y] = project(row.slice(hand * 3, hand * 3 + 3));
          g.beginPath();
          g.arc(x, y, 7 - r * 0.7, 0, 2 * Math.PI);
          g.fillStyle = colors[r];
          g.strokeStyle = "#fff";
          g.lineWidth = 1.5;
          g.fill();
          g.stroke();
        }
      const p = overview.xyz[first][previewTick];
      if (p)
        handLabels.push({ hand, p: project(p.slice(hand * 3, hand * 3 + 3)) });
      continue;
    }
    const points = roles.map((_, r) => wrist(r, hand, tick));
    if ($("links").checked && points[0] && shown[0])
      for (let r = 1; r < 4; r++)
        if (points[r] && shown[r]) {
          line(project(points[0]), project(points[r]), colors[r], 1.7, [3, 3]);
        }
    for (let r = 0; r < 4; r++)
      if (shown[r] && points[r]) {
        const pos = project(points[r]);
        if ($("axes").checked)
          triad(
            pos,
            Spatial.axes(points[r].slice(3)),
            r === 0 ? 35 : 24,
            false,
          );
        g.beginPath();
        if (r === 0) {
          g.moveTo(pos[0], pos[1] - 8);
          g.lineTo(pos[0] + 8, pos[1]);
          g.lineTo(pos[0], pos[1] + 8);
          g.lineTo(pos[0] - 8, pos[1]);
          g.closePath();
        } else g.arc(pos[0], pos[1], 6.8 - 0.55 * r, 0, 2 * Math.PI);
        g.fillStyle = colors[r];
        g.strokeStyle = "#fff";
        g.lineWidth = 1.6;
        g.fill();
        g.stroke();
      }
    const anchor = points.find((p, r) => p && shown[r]);
    if (anchor) handLabels.push({ hand, p: project(anchor) });
  }
  for (const { hand, p } of handLabels) {
    const x = clamp(p[0] + (hand ? 28 : -84), 8, w - 69),
      y = clamp(p[1] + (hand ? 31 : -54), 55, h - 70);
    if (p[0] < 0 || p[1] < 0 || p[0] > w || p[1] > h) continue;
    line(p, [x + 27, y + 11], "#577186", 1);
    g.beginPath();
    g.roundRect(x, y, 55, 22, 5);
    g.fillStyle = "#20394be8";
    g.fill();
    g.fillStyle = "white";
    g.font = "600 12px sans-serif";
    g.fillText(hand ? "R 右手" : "L 左手", x + 9, y + 15);
  }
  $("scene").dataset.paths = String(
    $("paths").checked ? shown.filter(Boolean).length * sides().length : 0,
  );
  $("scene").dataset.tick = String(tick);
}
const signalNames = {
  q: "实测 q · rad",
  v: "实测 v · rad/s",
  qcmd: "q_cmd · rad",
  vcmd: "v_cmd · rad/s",
  qnom: "名义 q · rad",
  vnom: "名义 v · rad/s",
  raw: "原始请求 a · rad/s²",
  selected: "选中 a · rad/s²",
  applied: "执行 a · rad/s²",
  effort: "前馈 effort · N·m",
  yaw: "腰 yaw · rad",
  pitch: "腰 pitch · rad",
  yawTau: "腰 yaw 反馈 · N·m",
  pitchTau: "腰 pitch 反馈 · N·m",
  J5: "实测 J5 · rad/s³",
  B30: "实测 B30 · rad/s",
  contact: "穿透 · mm",
  guard: "保护",
  accepted: "接纳",
  corrected: "动作修正",
  limit: "越限",
  spin: "腕部角速 · °/s",
  x: "腕 X · mm",
  y: "腕 Y · mm",
  z: "腕 Z · mm",
  reward: "历史 K00",
};
const groupAxes = {
  waist: [0, 1],
  left: [2, 3, 4, 5, 6, 7, 8],
  right: [9, 10, 11, 12, 13, 14, 15],
};
function setJoints() {
  choices($("joint"), groupAxes[$("group").value], (i) => D.axes[i]);
  plotCache = null;
}
function flag(r, t, key) {
  return datum(`${r - 1}_flags`, t, D.flags.indexOf(key));
}
function signal(r, t, k, h = 0) {
  const j = +$("joint").value,
    key = r - 1 + "_";
  const get = (name, idx = 0, s = t) => datum(key + name, s, idx);
  if (["speed", "spin", "x", "y", "z"].includes(k)) {
    const p = wrist(r, h, t, false);
    if (!p) return null;
    if (k.length === 1) return p["xyz".indexOf(k)] * 1000;
    const prev = wrist(r, h, t - 1, false);
    if (!prev) return null;
    return Spatial.error(p, prev)[k === "speed" ? 0 : 1] * 200;
  }
  if (["position", "angle"].includes(k))
    return r
      ? Spatial.error(wrist(0, h, t), wrist(r, h, t))[k === "angle" ? 1 : 0]
      : null;
  if (!r) return null;
  if (k === "J5" || k === "B30") {
    const n = k === "J5" ? 1 : 6;
    const x = [t, t - n, t - 2 * n].map((i) => get("v", j, i));
    return x.includes(null)
      ? null
      : (x[0] - 2 * x[1] + x[2]) * (n === 1 ? 40000 : 1);
  }
  if (k === "limit") {
    const a = [
      "command_limit",
      "state_limit",
      "overspeed",
      "overacceleration",
    ].map((name) => flag(r, t, name));
    return a.includes(null) ? null : Math.max(...a);
  }
  switch (k) {
    case "accepted":
      return r === 1
        ? get("admit")
        : get("host") == null
          ? null
          : +(get("host") === t);
    case "qcmd":
      return get("cmd", j);
    case "vcmd":
      return get("cmd", 16 + j);
    case "qnom":
      return get("pre", j);
    case "vnom":
      return get("pre", 16 + j);
    case "effort":
      return get("cmd", 32 + j);
    case "applied":
      return get("cmd", 48 + j);
    case "pitch":
      return get("q", 1);
    case "yaw":
      return get("q", 0);
    case "yawTau":
      return get("waist", 0, t - 1);
    case "pitchTau":
      return get("waist", 1, t - 1);
    case "contact":
      return get("contact", 0, t - 1);
    case "reward":
      return get("reward", 0, t - 1);
    case "guard":
    case "corrected":
      return flag(r, t, k);
    default:
      return get(k, j);
  }
}
function readout() {
  const target = hands.map((_, h) => wrist(0, h, tick));
  const data = roles.slice(1).map((name, j) => {
    const r = j + 1;
    const d = hands.map((_, h) => Spatial.error(target[h], wrist(r, h, tick)));
    const stat =
      r === 1
        ? ["—", "精确", "近似", "无解"][datum("0_ik", tick)] || "—"
        : fmt(datum(j + "_host", tick, 1), 0);
    const on = D.flags.filter((k) => flag(r, tick, k)).map(title);
    return tr([
      badge(r),
      ...d.flatMap((a) => a.map((x) => fmt(x, 3))),
      ...[
        "q",
        "v",
        "qnom",
        "vnom",
        "qcmd",
        "vcmd",
        "raw",
        "selected",
        "applied",
        "effort",
        "yaw",
        "pitch",
        "pitchTau",
      ].map((k) => fmt(signal(r, tick, k), 4)),
      fmt(signal(r, tick, "accepted"), 0),
      stat,
      on.join(" · ") || "—",
    ]);
  });
  $("readout").innerHTML = htmlTable(
    [
      "角色",
      "左 mm",
      "左 °",
      "右 mm",
      "右 °",
      "q",
      "v",
      "名义 q",
      "名义 v",
      "q_cmd",
      "v_cmd",
      "原始 a",
      "选中 a",
      "执行 a",
      "前馈 Nm",
      "腰 yaw",
      "腰 pitch",
      "pitch 实测 Nm",
      "接纳",
      "IK / 宿主码",
      "状态",
    ],
    data,
  );
}
function card() {
  if (overview) {
    $("cursor").textContent = "概览 · " + tick * 5 + " ms";
    $("pose").innerHTML =
      "<p>整机使用同刻实测关节角，按约 10 Hz 抽样，额外保留峰值和转折。完整逐拍信号请打开本机全量版。</p>" +
      previews
        .filter((e) => e.id === track.id)
        .map(
          (e) =>
            `<button data-event="${e.event_id}">回放 ${title(e.metric)} · ${e.worst_ms} ms</button>`,
        )
        .join("");
    $("labels").innerHTML = "";
    $("sampling").textContent = "概览不提供逐帧读数或对齐采样。";
    return;
  }
  $("cursor").textContent = `${tick * 5} ms · 帧 ${tick}`;
  $("pose").innerHTML = sides()
    .map((h) => {
      const p = wrist(0, h, tick);
      const rows = roles.slice(1).map((_, i) => {
        const actual = wrist(i + 1, h, tick);
        const [d, a] = Spatial.error(p, actual),
          dt = lag(i + 1, h);
        const sample = actual ? tick * 5 + (aligned ? dt : 0) : null;
        return tr(
          [badge(i + 1), fmt(d), fmt(a), fmt(sample, 0), fmt(dt, 0)],
          `data-handread="${h}" data-role="${i + 1}" data-distance="${d ?? ""}" data-angle="${a ?? ""}" data-sample="${sample ?? ""}"`,
        );
      });
      return (
        `<div><b>${cn[hands[h]]} · Target</b><div class="coords">XYZ　${p
          .slice(0, 3)
          .map((x) => fmt(x * 1000, 1))
          .join(" / ")} mm</div>` +
        htmlTable(["实测", "mm", "°", "采样 ms", "lag"], rows) +
        "</div>"
      );
    })
    .join("");
  const labelIndex = Math.min(tick, file.end - 1);
  const labelsNow = sides().flatMap((h) =>
    file.groups
      .filter(
        (k, i) => datum(`labels${h}`, labelIndex, i) && k !== "legacy_move",
      )
      .map(title),
  );
  $("labels").innerHTML = [...new Set(labelsNow)]
    .map((x) => `<span>${x}</span>`)
    .join("");
  const valid = sides().every((h) => datum("common", tick, h));
  $("sampling").innerHTML =
    `原始 50 Hz ${tick % 4 ? `帧 ${Math.floor(tick / 4)} → ${Math.ceil(tick / 4)}` : `帧 ${tick / 4}`}　·　${valid ? "共同有效" : "<b class='bad'>共同掩码外</b>"}<br>` +
    (aligned
      ? "FK(t + lag) 离线插值。各手取样时刻可不同，不能当作同一整机状态。整机仍跟随原时钟。"
      : "Target(t) 与实测 FK(t)。lag 为整段拟合值，单位 ms。");
}
function renderReward() {
  if (!file || !$("reward").open) return;
  const rows = D.terms.map((key, i) => {
    const means = [],
      ns = [];
    for (let j = 0; j < 3; j++) {
      let n = 0,
        s = 0,
        ok = 0;
      for (let t = start; t < end; t++) {
        const x = datum(j + "_reward", t, i);
        if (x == null) continue;
        s += x;
        n++;
        if (i < 2 || datum(j + "_applicable", t, i - 2)) ok++;
      }
      means.push(n === end - start ? s / n : null);
      ns.push(ok);
    }
    const diff = (a, b) =>
      means[a] == null || means[b] == null ? "—" : fmt(means[a] - means[b], 6);
    return tr([
      title(key),
      ...means.map((x) => fmt(x, 6)),
      diff(2, 1),
      diff(1, 0),
      diff(2, 0),
      ns.join(" / "),
    ]);
  });
  $("terms").innerHTML =
    notice(
      `源时钟 (${start * 5}, ${end * 5}] ms · 双手共用，连续历史，按区间全部转移求带权均值。共同八项去除动作不匹配，另保留失败项。教师上游动作含内部保护。离线分差无法证明训练因果。`,
    ) +
    htmlTable(
      [
        "分项",
        ...D.models,
        ...pairs.map((_, i) => pairName(i)),
        "有效拍（同序）",
      ],
      rows,
    );
}
function paintPlots() {
  if (!file) return;
  const canvas = $("plots");
  const { g, w, h, d } = surface(canvas);
  const axis = $("signal").value;
  const left = w > 600 ? 125 : 68,
    right = w - 22,
    span = right - left;
  const xpos = (t) => left + ((t - start) / (end - start)) * span;
  const key = [
    file.key,
    start,
    end,
    w,
    h,
    side,
    axis,
    aligned,
    $("joint").value,
    ...shown,
  ].join("/");
  const panels = [
    ["position", "位置 mm"],
    ["angle", "姿态 °"],
    ["speed", "原始手速 mm/s"],
    [axis, signalNames[axis]],
  ];
  if (plotCache?.key !== key) {
    const layer = document.createElement("canvas");
    layer.width = canvas.width;
    layer.height = canvas.height;
    const ctx = layer.getContext("2d");
    ctx.scale(d, d);
    if (active) {
      const a = clamp(xpos(active.start_ms / 5), left, right),
        b = clamp(xpos(active.end_ms / 5), left, right);
      ctx.fillStyle = "#f6aa6022";
      ctx.fillRect(a, 4, b - a, h - 28);
    }
    const size = (h - 24) / 4;
    panels.forEach(([k, label], i) => {
      const lines = [];
      let lo = Infinity,
        hi = -Infinity;
      const both = [
        "position",
        "angle",
        "speed",
        "spin",
        "x",
        "y",
        "z",
      ].includes(k);
      for (let r = 0; r < 4; r++)
        if (shown[r])
          for (const hand of both ? sides() : [0]) {
            if (!r && (!both || i < 2)) continue;
            const samples = [];
            for (let j = start; j <= end; j++) {
              const v = signal(r, j, k, hand);
              samples.push(v);
              if (v != null) {
                lo = Math.min(lo, v);
                hi = Math.max(hi, v);
              }
            }
            lines.push({ r, samples, hand });
          }
      if (!isFinite(lo)) {
        lo = 0;
        hi = 1;
      }
      if (lo === hi) {
        hi += 0.5;
        lo -= 0.5;
      }
      const y = i * size + 12,
        ypos = (x) => y + ((hi - x) / (hi - lo)) * (size - 22);
      ctx.fillStyle = "#365265";
      ctx.font = "12px sans-serif";
      ctx.fillText(
        (aligned && i < 2 ? "对齐 " : "") + label,
        0,
        y + 9,
        left - 7,
      );
      ctx.fillText(fmt(hi, 2), 0, y + 27, left - 6);
      ctx.fillStyle = "#657f91";
      ctx.fillText(fmt(lo, 2), 0, y + size - 22, left - 6);
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#dfE8ee";
      for (let j = 0; j < 3; j++) {
        ctx.beginPath();
        ctx.moveTo(left, y + (j * (size - 22)) / 2);
        ctx.lineTo(right, y + (j * (size - 22)) / 2);
        ctx.stroke();
      }
      for (const { r, samples, hand } of lines) {
        ctx.beginPath();
        ctx.strokeStyle = colors[r];
        ctx.lineWidth = 1.5;
        ctx.setLineDash(!r ? [7, 4] : hand && side === "both" ? [3, 2] : []);
        let open = false;
        samples.forEach((v, j) => {
          if (v == null) {
            open = false;
            return;
          }
          if (open) ctx.lineTo(xpos(start + j), ypos(v));
          else ctx.moveTo(xpos(start + j), ypos(v));
          open = true;
        });
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });
    ctx.font = "11px monospace";
    ctx.fillStyle = "#517086";
    ctx.textAlign = "center";
    const count = Math.max(2, Math.min(8, Math.floor(span / 80)));
    for (let i = 0; i <= count; i++)
      ctx.fillText(
        String(Math.round(start + ((end - start) * i) / count) * 5),
        left + (i * span) / count,
        h - 7,
      );
    plotCache = { key, layer };
  }
  g.drawImage(plotCache.layer, 0, 0, w, h);
  g.strokeStyle = "#102d41";
  g.lineWidth = 1.4;
  g.beginPath();
  g.moveTo(xpos(tick), 5);
  g.lineTo(xpos(tick), h - 20);
  g.stroke();
  if (dragStart != null) {
    g.fillStyle = "#00897928";
    g.fillRect(xpos(dragStart), 5, xpos(tick) - xpos(dragStart), h - 26);
  }
  canvas.dataset.tick = tick;
  canvas.getTick = (e) =>
    clamp(
      Math.round(start + ((e.offsetX - left) * (end - start)) / span),
      start,
      end,
    );
}

function render() {
  if (!file && !overview) return;
  $("message").classList.toggle(
    "partial",
    Boolean(active && active.coverage < 1),
  );
  $("message").textContent = overview
    ? "整机概览 · 约 10 Hz，逐拍信号见代表片段或全量版。" +
      (active
        ? active.event_id +
          " · 片段 " +
          active.start_ms +
          " – " +
          active.end_ms +
          " ms"
        : "")
    : (active
        ? `${active.event_id}　${title(active.category || active.kind)} · ${title(active.metric)}　${active.start_ms} – ${active.end_ms} ms　定位 ${active.worst_ms} ms　窗内 ${D.models[2]} − ${D.models[1]} = ${fmt(active.delta, 3)}　共同有效 ${fmt(100 * active.coverage, 1)}%`
        : file.key.startsWith("fixed-")
          ? "固定时窗 · 200 Hz 整机回放，保留原时间与上下文。"
          : "整段回放 · 目标深灰虚线，双腕共享同一个基座坐标系。") +
      (lite ? "　·　精简版仅含此片段及上下文" : "");
  drawSpace();
  card();
  if (file) {
    $("time").value = tick * 5;
    $("scrub").value = tick;
    paintPlots();
    readout();
  }
  if (!playing && dragStart == null) syncHash();
}
function pause() {
  playing = false;
  $("play").textContent = "▶ 播放";
}
function play() {
  if (!file) return;
  if (playing) {
    pause();
    syncHash();
    return;
  }
  if (tick === end) tick = start;
  playing = true;
  $("play").textContent = "Ⅱ 暂停";
  clock = performance.now();
  const step = (now) => {
    if (!playing) return;
    const stepMs = 5 / Number($("rate").value),
      count = Math.floor((now - clock) / stepMs);
    if (count > 0) {
      clock += count * stepMs;
      tick += count;
      if (tick > end) {
        if ($("loop").checked)
          tick = start + ((tick - start) % (end - start + 1));
        else {
          tick = end;
          pause();
        }
      }
      render();
    }
    if (playing) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function seek(value) {
  if (!file) return;
  pause();
  value = clamp(Math.round(value), file.offset, file.end);
  if (value < start || value > end) setBounds(file.offset, file.end, value);
  tick = value;
  render();
}
function zoomTime(a, b) {
  if (!file) return;
  pause();
  setBounds(a, b, tick);
  focus();
  render();
}
function restoreRange() {
  if (!file) return;
  active = null;
  pick("trail", "window");
  zoomTime(file.offset, file.end);
}
function setCamera() {
  const views = {
    oblique: [0.88, 0.28],
    front: [Math.PI / 2, 0],
    side: [0, 0],
    top: [Math.PI / 2, Math.PI / 2],
  };
  [scene.yaw, scene.pitch] = views[$("camera").value];
}
function register() {
  $("robot").onchange = () => {
    focus($("robot").checked ? "robot" : "window");
    render();
  };
  $("paths").onchange = render;
  $("opacity").oninput = drawSpace;
  $("bodyfit").onclick = () => {
    $("robot").checked = true;
    focus("robot");
    render();
  };
  $("armfit").onclick = () => {
    $("robot").checked = true;
    focus("arms");
    render();
  };
  $("jumpViewer").onclick = () =>
    $("viewer").scrollIntoView({ block: "start", behavior: "smooth" });
  function expandView() {
    const expanded =
      document.fullscreenElement || $("viewer").classList.contains("expanded");
    $("expand").textContent = expanded ? "退出放大" : "放大回放";
    requestAnimationFrame(() => {
      plotCache = null;
      focus();
      render();
    });
  }
  $("expand").onclick = async () => {
    const viewer = $("viewer");
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    if (!viewer.classList.contains("expanded") && viewer.requestFullscreen) {
      try {
        await viewer.requestFullscreen();
        return;
      } catch {}
    }
    viewer.classList.toggle("expanded");
    expandView();
  };
  document.addEventListener("fullscreenchange", expandView);
  $("handfit").onclick = () => {
    focus("window");
    syncHash();
  };
  $("camera").onchange = () => {
    setCamera();
    focus();
    syncHash();
  };
  $("previewTime").oninput = () => {
    previewPause();
    previewTick = +$("previewTime").value;
    render();
  };
  $("previewPlay").onclick = previewPlay;
  $("roles").innerHTML = roles
    .map(
      (_, i) =>
        `<button data-role="${i}" aria-pressed="${shown[i]}" class="${shown[i] ? "" : "off"}">${badge(i)}</button>`,
    )
    .join("");
  $("roles").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const r = +b.dataset.role;
    shown[r] = !shown[r];
    b.classList.toggle("off", !shown[r]);
    b.setAttribute("aria-pressed", String(shown[r]));
    plotCache = null;
    render();
  };
  $("hands").onclick = (e) => {
    if (!e.target.dataset.hand) return;
    setSide(e.target.dataset.hand);
    focus();
    localEvents();
    render();
  };
  $("timing").onclick = (e) => {
    if (!e.target.dataset.align) return;
    setAligned(e.target.dataset.align === "1");
    render();
  };
  $("nav").onclick = (e) => {
    const tab = e.target.dataset.tab;
    if (!tab) return;
    mode = tab;
    dashboard(true);
  };
  for (const id of ["pair", "scope", "side", "metric", "category", "behavior"])
    $(id).onchange = () => dashboard();
  $("search").oninput = () => dashboard();
  $("sort").onclick = () => {
    reverse = !reverse;
    sortKey = "difference";
    dashboard();
  };
  document.addEventListener("click", async (e) => {
    const cell = e.target.closest(
      "[data-go],[data-id],[data-event],[data-sort],[data-jump],[data-groupname]",
    );
    if (!cell) return;
    const a = cell.dataset;
    if (a.go) {
      mode = "tracks";
      dashboard(true);
      pick("metric", a.go);
      dashboard();
    } else if (a.sort) {
      reverse = sortKey === a.sort ? !reverse : false;
      sortKey = a.sort;
      dashboard();
    } else if (a.id) {
      setSide(filterSide());
      await navigate(+a.id);
    } else if (a.groupname) {
      pick("behavior", a.groupname);
      pick("side", a.side);
      dashboard();
    } else if (a.jump) {
      setSide(a.group === "waist" ? "both" : a.group);
      pick("group", a.group);
      setJoints();
      pick("joint", D.axes.indexOf(a.axis));
      pick("signal", a.signal);
      await navigate(a.jump);
      if (file) {
        tick = +a.ms / 5 + 10;
        zoomTime(tick - 90, tick + 90);
      }
    } else if (a.event) {
      const obj = (cell.closest("#cases") ? items : D.clips).find(
        (x) => x.event_id === a.event,
      );
      if (!obj) return;
      if (obj.hand === "both") setSide("both");
      await navigate(+obj.id, obj);
    }
  });
  $("track").onchange = () => navigate(+$("track").value);
  $("fit").onclick = () => {
    focus("all");
    syncHash();
  };
  $("focus").onclick = $("scene").ondblclick = () => {
    if (!overview) {
      focus("focus");
      syncHash();
    }
  };
  $("reset").onclick = () => {
    scene.reset();
    pick("camera", "oblique");
    focus($("robot").checked ? "robot" : "window");
    syncHash();
  };
  $("play").onclick = play;
  $("back").onclick = () => seek(tick - 1);
  $("next").onclick = () => seek(tick + 1);
  $("time").onchange = () => seek(+$("time").value / 5);
  $("scrub").oninput = () => seek(+$("scrub").value);
  $("cut").onclick = () => zoomTime(+$("from").value / 5, +$("to").value / 5);
  $("zoom").onclick = () => {
    const r = Math.max(4, Math.floor((end - start) / 4));
    zoomTime(tick - r, tick + r);
  };
  $("full").onclick = restoreRange;
  $("group").onchange = () => {
    setJoints();
    render();
  };
  for (const k of ["joint", "signal", "axes", "links", "tails", "trail"])
    $(k).onchange = render;
  for (const k of ["kind", "label", "attribute"])
    $(k).onchange = () => {
      navPage = 0;
      localEvents();
      syncHash();
    };
  $("reward").ontoggle = renderReward;
  $("near").onclick = () => {
    byTime = !byTime;
    navPage = 0;
    localEvents();
  };
  const chart = $("plots");
  chart.onpointerdown = (e) => {
    if (!file) return;
    pause();
    chart.setPointerCapture(e.pointerId);
    dragStart = chart.getTick(e);
    tick = dragStart;
    render();
  };
  chart.onpointermove = (e) => {
    if (dragStart !== null && file) {
      tick = chart.getTick(e);
      render();
    }
  };
  chart.onpointerup = (e) => {
    if (dragStart === null || !file) return;
    const a = dragStart,
      b = chart.getTick(e);
    dragStart = null;
    if (Math.abs(a - b) > 2) zoomTime(Math.min(a, b), Math.max(a, b));
    else seek(b);
  };
  chart.onpointercancel = () => {
    dragStart = null;
  };
  $("copy").onclick = async () => {
    syncHash();
    try {
      await navigator.clipboard.writeText(location.href);
      $("copy").textContent = "已复制链接";
      setTimeout(() => ($("copy").textContent = "复制定位链接"), 1500);
    } catch {
      window.prompt("复制当前链接", location.href);
    }
  };
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("viewer").classList.contains("expanded")) {
      $("viewer").classList.remove("expanded");
      expandView();
      return;
    }
    if (e.target.closest("input,select,button,summary") || !file) return;
    if (e.key === "ArrowLeft") seek(tick - 1);
    else if (e.key === "ArrowRight") seek(tick + 1);
    else if (e.key === " ") play();
    else return;
    e.preventDefault();
  });
  addEventListener("resize", () => {
    plotCache = null;
    render();
  });
}
async function init() {
  $("edition").textContent = lite
    ? "精简版 · " + previews.length + " 段实测回放"
    : "全量版 · 200 Hz";
  const stats = [
    [source.length, "目标轨迹"],
    [new Set(source.map((x) => x.session)).size, "源会话"],
    [
      `${D.matrix.filter((x) => x.complete).length} / ${D.matrix.length}`,
      "完整闭环",
    ],
    [
      fmt(
        source.reduce((s, r) => s + r.seconds, 0),
        2,
      ) + " s",
      "源时长",
    ],
  ];
  $("status").innerHTML = stats
    .map(([v, label]) => `<div><b>${v}</b>${label}</div>`)
    .join("");
  choices(
    $("track"),
    source.map((x) => x.id),
    (id) => `#${id}　${fmt(source.find((x) => x.id === id).seconds, 2)} s`,
  );
  choices($("behavior"), ["all", ...groups]);
  choices($("pair"), [0, 1, 2], pairName);
  choices($("signal"), Object.keys(signalNames), (k) => signalNames[k]);
  pick("signal", "raw");
  choices($("category"), [
    "preview",
    "all",
    "worse",
    "better",
    "policies",
    "all_hard",
    "typical",
    "status",
    "stall",
  ]);
  if (["summary", "events", "tracks", "behavior"].includes(params.get("tab")))
    mode = params.get("tab");
  for (const k of [
    "scope",
    "side",
    "pair",
    "behavior",
    "category",
    "group",
    "signal",
    "trail",
  ])
    pick(k, params.get(k));
  $("search").value = params.get("search") || "";
  if (/^[01]{4}$/.test(params.get("roles")))
    shown = [...params.get("roles")].map((x) => x === "1");
  reverse = params.get("reverse") === "1";
  sortKey = params.get("sort") || "difference";
  setJoints();
  pick("joint", params.get("joint"));
  register();
  dashboard(true);
  pick("metric", params.get("metric"));
  dashboard();
  setAligned(params.get("align") === "1");
  const first = previews[0] || D.clips[0];
  const id =
    source.find((x) => x.id === +params.get("id"))?.id ||
    first?.id ||
    source[0].id;
  const event = params.has("id")
    ? D.clips.find((x) => x.id === id && x.event_id === params.get("event"))
    : first;
  setSide(params.get("hand") || event?.hand || "both");
  await navigate(id, event, null, true);
  if (params.get("event") && !event && !lite) {
    active = items.find((x) => x.event_id === params.get("event"));
    render();
  }
  if (params.has("t")) $("viewer").scrollIntoView();
}
init().catch(handleError);
