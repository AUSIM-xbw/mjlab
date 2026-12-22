"""Rebuild B0_TRACK from an entire measured episode before sampling any window."""

import shutil
import sys
from html import escape
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from mz2603_candidate import verify_binding
from review68 import check_archives, check_preview, report
from review68.shared import (
  ROLES,
  ROOT,
  check,
  load,
  names,
  read,
  read_table,
  save,
  sealed,
  sha,
  table,
)

from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_teleop import b0_track
from mjlab.tasks.mz2603_teleop.commands import h50_root
from mjlab.tasks.mz2603_teleop.native import acceleration_limits, assets
from mjlab.tasks.mz2603_teleop.posture import shoulder_centers
from mjlab.tasks.mz2603_teleop.standard_motion.audit import prefix
from mjlab.tasks.mz2603_teleop.standard_motion.benchmark import windows
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry, controller_names
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import load_synthetic

OLD = ROOT / "reports/mz2603_validation68_review_20261216"
FIXED = (
  "20000-01314",
  "1460000-00327",
  "1250000-03674",
  "2500000-02689",
  "2340000-02711",
)
ADDED = (
  "b0_track_recipe.json",
  "reward_reconciliation.json",
  "reward_terms_b0_track.csv",
  "reward_index.csv",
)


def window_page(dest, index):
  """Use the original viewer with a time range and no synthetic analysis event."""
  entries = []
  for row in index:
    params = {
      "id": row["id"],
      "hand": row["hand"],
      "t": row["start_ms"],
      "from": row["context_start_ms"],
      "to": row["context_end_ms"],
      "fixed": row["event_id"],
      "framing": "arms",
    }
    row["replay"] = "../index.html#" + urlencode(params)
    hand = "左手" if row["hand"] == "left" else "右手"
    entries.append(
      f"<tr><td>{escape(row['source_event_id'])}</td><td>{hand}</td>"
      f"<td>{row['start_ms']} – {row['end_ms']}</td>"
      f"<td>{params['from']} – {params['to']}</td><td>{row['coverage']:.1%}</td>"
      f'<td><a data-window="{escape(row["event_id"])}" '
      f'href="{escape(row["replay"])}">查看三机叠画 →</a></td>'
      f'<td><a href="{escape(row["samples"])}">逐拍 CSV.gz</a></td></tr>'
    )
  (dest / "index.html").write_text(
    f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MZ2603 · 五个固定时窗</title><link rel="stylesheet" href="../review.css">
<style>
main {{ max-width: 1100px; padding: 36px 0 }}
a {{ color: var(--accent2); font-weight: 600; text-underline-offset: 4px }}
h1 {{ margin: 8px 0 }}
td, th {{ padding: 14px 12px }}
</style></head>
<body><header><div class="mast"><b><span class="mark">M</span>MZ2603</b>
<span id="edition">Validation68 · RL-B0</span></div></header>
<main><a href="../index.html">← 返回整机与双腕轨迹复评</a>
<h1>五个固定时窗</h1>
<p>从三方完整闭环中取同一手侧和源时间。旧编号仅用于回查，自动选片单独保留。
打开后停在时窗起点，播放或逐帧查看 200 Hz 的实测整机运动。</p>
<section><div class="scroll"><table><thead><tr>
<th>旧样例编号</th><th>手侧</th><th>时窗 / ms</th><th>含上下文 / ms</th>
<th>三方覆盖率</th><th>3D 回放</th><th>波形</th></tr></thead>
<tbody>{"".join(entries)}</tbody></table></div></section>
<p><a href="index.csv">时窗索引与文件摘要</a>　·　<a href="clip_signals.csv">三方信号统计</a></p>
</main></body></html>
""",
    encoding="utf-8",
  )


def match(run, manifest, review):
  out = run / "report"
  dest = out / "matched_windows"
  for item in ("samples", "data"):
    (dest / item).mkdir(parents=True, exist_ok=True)
  old = read_table(OLD / "qa/clip_signals.csv")
  clips = {x["event_id"]: x for x in read(OLD / "review.json")["clips"]}
  by_id = {x["id"]: x for x in manifest["rows"]}
  cache = {int(r["id"]): r["sha256"] for r in read_table(out / "derived.csv")}
  index = []
  signals = []
  for source in FIXED:
    prior = clips[source]
    fields = ("id", "session", "hand", "start_ms", "end_ms")
    hits = [r for r in old if r["event_id"] == source]
    if len(hits) != 3 or not all(
      all(r[k] == str(prior[k]) for k in fields) for r in hits
    ):
      raise ValueError("Historical window mismatch")
    row = by_id[prior["id"]]
    if row["session"] != prior["session"]:
      raise ValueError("Different recording")
    idx = row["id"]
    key = f"fixed-{idx}-{prior['hand']}-{prior['start_ms']}"
    d = load(check(out / f"derived/{idx}.npz", cache[idx]))
    arrays = report.wave_arrays(run, manifest, row, d)
    a, b = prior["context_start_ms"] // 5, prior["context_end_ms"] // 5
    lo, hi = prior["start_ms"] // 5, prior["end_ms"] // 5
    coverage = min(
      max(0, min(hi, len(arrays[f"{i}_q"]) - 1) - lo) for i in range(3)
    ) / (hi - lo)
    clip = dict(
      {k: prior[k] for k in fields},
      source_event_id=source,
      event_id=key,
      input_sha256=row["input_sha256"],
      coverage=coverage,
      context_start_ms=a * 5,
      context_end_ms=b * 5,
      full_context=all(len(arrays[f"{i}_q"]) > b for i in range(3)),
    )
    report.packet(dest / "data", key, arrays, d["label_names"].tolist(), d, a, b, True)
    report.snippets(dest / "samples", key, row, arrays, a, b, review)
    signals.extend(
      dict(s, source_event_id=source)
      for s in check_preview.evidence(dest, review, clip)
    )
    clip["samples"] = f"samples/{key}.csv.gz"
    clip["sha256"] = sha(dest / clip["samples"])
    index.append(clip)
  window_page(dest, index)
  table(dest / "index.csv", index)
  table(dest / "clip_signals.csv", signals)
  return index


def fk_check(g, w):
  ids = [g.model.body(n).id for n in ("base_link", "Larm02_Link", "Rarm02_Link")]
  take = np.unique(np.linspace(0, len(w["receipt"]) - 1, 17, dtype=int))
  frames = []
  for t in take:
    g.fk(w["body_state"][t + 1, :19])
    frames.append(np.c_[g.data.xpos[ids], g.data.xquat[ids]])
  error = np.linalg.norm(
    shoulder_centers(np.stack(frames)) - w["shoulders"][take], axis=2
  )
  if not np.isfinite(error).all() or error.max() > 2e-6:
    raise ValueError(f"Shoulder FK mismatch {error.max()}")
  return len(take) * 2, float(error.max() * 1000)


def summary(scores, base, key, a, b, meta):
  x = scores["total"][a:b]
  common = scores["common_without_mismatch"][a:b]
  residual = scores["residual"][a:b]
  fields = dict(
    base,
    window=key,
    start_ms=a * 5,
    end_ms=b * 5,
    frames=len(x),
    expected=b - a,
    covered=len(x) == b - a,
    total_mean=x.mean() if len(x) else None,
    common_without_mismatch=common.mean() if len(x) else None,
    max_abs_residual=abs(residual).max() if len(x) else None,
    **meta,
  )
  for term, values in scores["weighted"].items():
    y = values[a:b]
    mask = scores["masks"][term][a:b]
    yield dict(
      fields,
      term=term,
      valid=int(mask.sum()),
      coefficient=b0_track.COEF[term],
      signed_mean=y.mean() if len(y) else None,
      valid_mean=y[mask].mean() if mask.any() else None,
    )


def reconcile(parent, suite):
  validation = suite == "validation68"
  run = parent / suite
  out = run / "report"
  m = sealed(run / "manifest.json")
  v = read(out / "verification.json")
  binding = m["models"]["candidate"] if validation else m["controllers"]["candidate"]
  proof = v["proof"] if validation else v["policy_frozen"]
  verify_binding(binding, proof)
  models = names(m) if validation else controller_names(m)
  specs = m["rows"] if validation else m["cases"]
  cfg = read(out / "thresholds.json")
  review = read(out / "review.json") if validation else None
  fixed = match(run, m, review) if validation else []
  if validation:
    archive = Path(m["locations"]["lab"]) / "artifacts"
    if (archive / "mz2603_buffer68_20261214/policies/H50").is_dir() and (
      archive / "mz2603_teacher_a1_union_20261215/validation68/A1/Teacher"
    ).is_dir():
      (out / "qa").mkdir(exist_ok=True)
      check_archives.compare(
        run, archive, False, out / "qa/wave_regression.csv", references_only=True
      )
  geo = Geometry()
  rule = DetachmentRule.from_config()
  amax = acceleration_limits(assets(h50_root())[1])
  output, records = [], []
  wave_dir = run / "b0_track_frames"
  wave_dir.mkdir(exist_ok=True)
  initial = read(parent / "train/initial.json")
  for name, values in (("amax", amax), ("lower", rule.lower), ("upper", rule.upper)):
    np.testing.assert_array_equal(values, initial[name])
  for spec in specs:
    idx = spec["id"]
    n = spec["samples"] - 1
    ep = (read_npz if validation else load_synthetic)(
      check(run / spec["input"], spec["input_sha256"])
    )
    ranges = []
    if validation:
      assert review is not None
      ranges.append(("track", 0, n, {}))
      for clip in [*review["clips"], *fixed]:
        if clip["id"] == idx:
          ranges.append(
            (
              clip["event_id"],
              clip["start_ms"] // 5,
              clip["end_ms"] // 5,
              dict(hand=clip["hand"], source_event_id=clip.get("source_event_id")),
            )
          )
    else:
      primary = cfg["primary_window"][spec["scenario"]]
      for key, (a, b) in windows(spec, cfg).items():
        ranges.append((key, a, b, dict(primary=key == primary)))
    ranges.extend(
      [("episode_with_tail", 0, spec["ticks"], {}), ("tail", n, spec["ticks"], {})]
    )
    for role, tag in zip(ROLES, models, strict=True):
      path = run / "waves" / (role if validation else tag) / f"{idx}.npz"
      meta = read(path.with_suffix(".json"))
      digest = (
        m["models"][role]["sha256"] if validation else m["controllers"]["models"][tag]
      )
      if meta["model_sha256"] != digest or meta["input_sha256"] != spec["input_sha256"]:
        raise ValueError("Unpaired input or model")
      raw = load(check(path, meta["sha256"]))
      w = prefix(raw)
      base = dict(
        role=role,
        controller=tag,
        id=idx,
        session=spec.get("session"),
        complete=meta["complete"],
        failure=meta["failure"],
      )
      count = len(w["receipt"])
      if not count:
        records.append(dict(base, frames=0, wave_sha256=meta["sha256"]))
        continue
      checks, err = fk_check(geo, w)
      scores = b0_track.rescore(ep, w, rule, amax)
      if scores["ref"][n:, :, 7].any():
        raise ValueError("Tail contains a target")
      dest = wave_dir / f"{role}-{idx}.npz"
      np.savez_compressed(
        dest,
        total=scores["total"],
        common_without_mismatch=scores["common_without_mismatch"],
        valid=np.column_stack(list(scores["masks"].values())),
        **scores["weighted"],
      )
      records.append(
        dict(
          base,
          wave=str(path.relative_to(run)),
          wave_sha256=meta["sha256"],
          frames=count,
          raw_frames=len(raw["receipt"]),
          input_sha256=spec["input_sha256"],
          fk_samples=checks,
          fk_max_mm=err,
          failed_ticks=int(w["failed"].sum()),
          frame_file=str(dest.relative_to(run)),
          sha256=sha(dest),
          max_residual=abs(scores["residual"]).max(),
        )
      )
      for key, a, b, detail in ranges:
        output.extend(summary(scores, base, key, a, b, detail))
    print(suite, idx, len(records), flush=True)
  if len(records) != len(specs) * 3:
    raise ValueError("Incomplete matrix")
  save(out / ADDED[0], b0_track.recipe())
  table(out / ADDED[2], output)
  table(out / ADDED[3], records)
  result = dict(
    manifest=sha(run / "manifest.json"),
    endpoint=binding,
    models=models,
    proof=proof,
    shoulder_source="base_link, Larm02_Link, Rarm02_Link post-physics before reset",
    independent_fk="MuJoCo named joints, measured q19 at feedback k+1",
    shoulder_samples=sum(r.get("fk_samples", 0) for r in records),
    max_shoulder_mm=max(r.get("fk_max_mm", 0) for r in records),
    shoulder_atol_mm=0.002,
    max_abs_residual=max(r.get("max_residual", 0) for r in records),
    atol=b0_track.TOLERANCE,
    frames=sum(r["frames"] for r in records),
    waveforms=len(records),
    windows=len(output) // len(b0_track.TERMS),
    raw="A1 request already includes native protection. Earlier request unavailable. Policies use deterministic raw means.",
    common_without_mismatch="All signed terms except mismatch. Failure still replaces ordinary terms.",
    old_recipe="reward_terms.csv, B0, common8 and page diagnostics use historical K00",
    valid_column_order=b0_track.TERMS,
    timing="decision in [start,end), state at t+5 ms, first velocity requires adjacent 5 ms stamps",
    files={p: sha(out / p) for p in ADDED if p != ADDED[1]},
    matched_windows=fixed,
  )
  save(out / ADDED[1], result)
  if validation:
    for name in ADDED:
      shutil.copyfile(out / name, parent / "validation68-preview" / name)
    shutil.copytree(
      out / "matched_windows",
      parent / "validation68-preview/matched_windows",
      dirs_exist_ok=True,
    )


if __name__ == "__main__":
  reconcile(Path(sys.argv[1]), sys.argv[2])
