"""Build a portable analysis archive, keeping the physical waveforms on the training host."""

import csv
import gzip
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .common import (
  HERE,
  ROOT,
  episode,
  load,
  read,
  rows,
  save,
  sha,
  table,
  wavepath,
)
from .figures import figures
from .run import manifest, result_dir
from .verify import verify


def clips(folder, dest, cases, models, out):
  presets = {
    "570000": (4600, 500),
    "2950000": (12725, 300),
    "S01_control": (210, 400),
    "S02_p20": (200, 430),
    "S02_r5": (200, 220),
    "S03_r_Z_1Hz": (400, 400),
    "S05_0.5Hz": (1040, 160),
    "S05_1.25Hz": (340, 400),
    "S07_cross_rot_L": (210, 660),
    "S08_100mm": (0, 120),
    "S08_continuous100_L": (170, 440),
    "B3_05_posture": (210, 450),
    "B3_random1": (1300, 490),
    "B4_dynamic_R_stress": (440, 550),
    "B4_far_R": (930, 720),
    "B4_high_R": (900, 610),
    "B4_twist_L": (1110, 240),
    "B4_conflict_R": (355, 180),
  }
  index = []
  for c in cases:
    name = c["id"]
    for model in models:
      p = wavepath(dest, model, c)
      meta = read(p.with_suffix(".json"))
      if name not in presets and meta["complete"]:
        continue
      a, d = presets.get(name, (max(0, meta["ticks"] - 150), 150))
      if not meta["complete"]:
        a = max(0, meta["ticks"] - 200)
        d = 200
      b = min(c["samples"], meta["ticks"], a + d)
      if a >= b:
        continue
      ep = episode(folder, c)
      w = load(p)
      t = np.arange(a, b)
      z = w["body_state"][t]
      cols = {
        "t": t,
        "decision_ns": w["decision_ns"][t],
        "last_source_ns": w["last_source_ns"][t],
        "native_preview": w["native_preview"][t],
        "bypass": w["bypass"][t],
        "guard": w["guard"][t],
        "outer": w["outer_reason"][t],
        "contact_mm": w["contact_mm"][t],
      }
      for label, x in [
        ("target", ep.poses[t, :2].reshape(len(t), 14)),
        ("fk", z[:, 38:52]),
        ("q", z[:, :19]),
        ("v", z[:, 19:38]),
        ("cmd", w["receipt"][t, 0]),
        ("request", w["request"][t]),
        ("a", w["receipt"][t, 3]),
        ("waist_nm", w["waist_nm"][t]),
      ]:
        for j, y in enumerate(x.T):
          cols[f"{label}_{j}"] = y
      f = out / "clips" / f"{name}_{model}.csv.gz"
      f.parent.mkdir(exist_ok=True)
      with gzip.open(f, "wt") as stream:
        writer = csv.writer(stream)
        writer.writerow(cols)
        writer.writerows(zip(*cols.values(), strict=True))
      index.append(
        dict(
          id=name,
          suite=c["suite"],
          model=model,
          start=a,
          end=b,
          file=str(f.relative_to(out)),
          reason=meta["reason"] or "preset",
          wave_sha256=meta["sha256"],
        )
      )
  table(out / "clips/index.csv", index)


def git(*args):
  return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def systematic(cases, out):
  """Link the three B3 perturbations back to the same hand of the base task."""
  tasks = {
    c["id"]: c for c in cases if c["suite"] == "B3" and "variant" in c["parameters"]
  }
  active = {
    (x["id"], x["controller"], x["hand"]): x
    for x in rows(out / "tables/windows.csv.gz")
    if x["id"] in tasks and x["window"] == "active"
  }
  contrasts = []
  for (key, model, hand), x in active.items():
    c = tasks[key]
    param = c["parameters"]
    base = c["pair"] + "_base"
    y = active.get((base, model, hand))
    if y is None or key == base:
      continue
    j = 0 if hand == "left" else 1
    z = dict(
      id=key,
      base=base,
      controller=model,
      hand=hand,
      role=x["role"],
      variant=param["variant"],
      speed=param["speed"],
      **{
        f"d{axis}_mm": 1000 * d for axis, d in zip("xyz", param["offset"], strict=True)
      },
      max_dq0_rad=max(map(abs, param["delta_q"])),
      initial_mm=c["initial_mm"][j],
      initial_deg=c["initial_deg"][j],
      path_check_mm=c["path_check_mm"],
      path_check_deg=c["path_check_deg"],
      ticks=x["ticks"],
      base_ticks=y["ticks"],
      start=x["start"],
      end=x["end"],
      base_start=y["start"],
      base_end=y["end"],
    )
    for f in ("M2", "M3"):
      z.update({f: x[f], "base_" + f: y[f]})
      if x[f] and y[f]:
        z["delta_" + f] = float(x[f]) - float(y[f])
    contrasts.append(z)
  if contrasts:
    table(out / "tables/B3_variants.csv", contrasts)


def stream_evidence(evidence, out):
  probe = evidence / "stream"
  if not (probe / "stream.npz").exists():
    return
  packets = load(probe / "stream.npz")
  at = {ns: j for j, ns in enumerate(packets["available_ns"])}
  timeline = []
  for p in sorted(probe.glob("waves/*/probe/stream.npz")):
    w = load(p)
    for k, t in enumerate(w["decision_ns"]):
      j = at.get(t)
      q, v, _, a = w["receipt"][k]
      timeline.append(
        dict(
          controller=p.parents[1].name,
          tick=k,
          decision_ns=t,
          source_ns=packets["stamp_ns"][j] if j is not None else None,
          outer=w["outer_reason"][j] if j is not None else None,
          admitted=w["admitted"][k],
          last_source_ns=w["last_source_ns"][k],
          preview=w["preview_count"][k],
          native=w["native_preview"][k],
          bypass=w["bypass"][k],
          guard=w["guard"][k],
          dq_max_rad=np.max(abs(q - w["pre"][k, 0])),
          v_max_rad_s=np.max(abs(v)),
          a_max_rad_s2=np.max(abs(a)),
        )
      )
  if timeline:
    table(out / "calibration/stream.csv.gz", timeline)


def overview(folder, dest, models, cases, out, v):
  m = manifest(folder)
  p = dest.parent
  info = v["code"]
  lines = [
    "# MZ2603 · Benchmark V1 · A1 / H50",
    f"""
冻结版 {m["version"]}，{dest.name}。分支 {info["branch"]}，提交 {info["commit"]}，工作树{"有差异，见 manifests/code.json" if info["status"] else "干净"}。本机目录 {p}。

P1 标称仿真，空载固定底座，腰 roll 锁定。MuJoCo {v["packages"]["mujoco"]["version"]}，Torch {v["packages"]["torch"]["version"]}，1 ms 物理步长、200 Hz 控制。教师为 A1@P1 原生 IK + MPC。H50 为发布版 384→16 确定性 MLP，张量与初始封装等价。文件、张量、执行器及实测增益见 manifests/dependencies.json 和 manifests/runtime。H50 教师查询 {v["H50_teacher_calls"]} 次。未训练、未更新归一化、未开独立 Test，未做选模或晋级。

## 实测完成度

满时长执行和动作达标分别见 tables/denominators.csv 与 tables/behavior_status.csv。外围拒收不作正常恢复失败。每手和共同支持域见 tables/hands.csv，指标与时钟定义见 tables/FIELDS.md。

| 控制器 | 套件 | 运行/预期 | 满时长 | 提前终止 | 未收目标 | 部分收包 |
|---|---|---:|---:|---:|---:|---:|""",
  ]
  for x in v["by_controller"]:
    lines.append(
      "| {controller} | {suite} | {actual}/{expected} | {full} | {early} | {not_received} | {partial} |".format(
        **x
      )
    )
  lines += ["", "## 锁定时延和共同域", ""]
  for model in models:
    z = v["locks"][model]
    lines.append(
      f"- {model} 的 Calibration8 锁定值为 {z['tau_ms']:.6f} ms，实际应用保留未取整值。"
    )
  lines += [
    "",
    "两边截至决策时刻均无未来包。A1 使用 t−25 到 t−10 ms 的预测参考，H50 可读 t 的当前包。原生可见信息不同，不能严格归因。旧波形复用 0。B1 主口径 50 Hz，其余 200 Hz。M1 与锁定值分列。下表按案例等权，误差列为双手等权，分层结果不合成总分。",
    "",
    "| 套件 | 证据层 | 控制器 | 有效例/总例 | M1 平移 ms | M1 角 ms | M2 mm | M3 ° |",
    "|---|---|---|---:|---:|---:|---:|---:|",
  ]

  def fmt(x):
    return f"{float(x):.3f}" if x else "NA"

  for x in rows(out / "tables/suite.csv"):
    if x["domain"] == "common" and x["primary"] == "True":
      lines.append(
        "| {suite} | {stratum} | {controller} | {eligible_cases}/{cases} | ".format(**x)
        + " | ".join(fmt(x[k]) for k in ["M1_p", "M1_r", "M2", "M3"])
        + " |"
      )
  if (out / "RESEARCH.md").is_file():
    lines += ["", "[实测差异、样本窗与待验假设](RESEARCH.md) 汇总四个讨论问题。"]
  lines += [
    "",
    "## 复查",
    "",
    f"抽查 {v['spot_checks']} 条手别记录。独立插值复算的最大均值差为 {v['max_recomputed_mm']:.3g} mm 和 {v['max_recomputed_deg']:.3g}°。输入摘要、原始文件和校验见 manifests/physical.csv、verification.json 和 SHA256SUMS。",
  ]
  if (out / "cleanup/cleanup.md").exists():
    lines.append("清盘实绩和历史不可恢复项见 [清盘账单](cleanup/cleanup.md)。")
  opts = f"--out '{p}' --level {dest.name} --models " + " ".join(models)
  if len(cases) != sum(m["L2"].values()) - 8:
    opts += " --cases " + " ".join(c["id"] for c in cases)
  name = "S05_1.25Hz" if any(c["id"] == "S05_1.25Hz" for c in cases) else cases[0]["id"]
  lines += [
    "",
    "在训练机对应提交的工作树中执行以下命令。原始波形留本机，查看器按需生成。",
    "",
    "\u0060\u0060\u0060bash",
    f'cd "{ROOT}"',
    f"scripts/benchmark_v1.sh score {opts}",
    f'scripts/benchmark_v1.sh view --out "{p}" --level {dest.name} --cases {name} --start 1 --end 4',
    "\u0060\u0060\u0060",
    "",
  ]
  (out / "HANDOFF.md").write_text("\n".join(lines))


def copy(src, dst):
  dst.parent.mkdir(exist_ok=True, parents=True)
  if src.is_file():
    shutil.copyfile(src, dst)
  else:
    shutil.copytree(src, dst)


def prepare(folder, dest, models, cases, out):
  root = dest.parent
  m = manifest(folder)
  res = result_dir(dest, models, cases, m)
  copy(res / "tables", out / "tables")
  systematic(cases, out)
  copy(HERE / "FIELDS.md", out / "tables/FIELDS.md")
  copy(folder, out / "manifests")
  for script in ("generate.py", "delay.py"):
    original = root / "verification" / script
    if original.exists():
      copy(original, out / "manifests/at_freeze" / script)
  copy(dest / "calibration", out / "calibration")
  copy(dest / "runtime", out / "manifests/runtime")
  copy(HERE / "protocol.json", out / "manifests/protocol.json")
  copy(root / "commands.log", out / "manifests/commands.log")
  evidence = root / "verification"
  stream_evidence(evidence, out)
  for file, name in [
    ("startup/dependencies.json", "manifests/dependencies.json"),
    ("startup/clock.csv", "calibration/clock.csv"),
    ("analytic.json", "verification/analytic.json"),
    ("stream/test.json", "verification/stream.json"),
    ("smoke_counts.json", "verification/smoke_counts.json"),
    ("viewer_L2.json", "verification/viewer.json"),
    ("viewer_L2.png", "verification/viewer.png"),
    ("viewer_B4.json", "verification/viewer_B4.json"),
    ("viewer_B4.png", "verification/viewer_B4.png"),
    ("limits.csv", "verification/limits.csv"),
    ("check_limits.py", "verification/check_limits.py"),
    ("L1.csv", "verification/L1.csv"),
    ("revised.json", "calibration/revised.json"),
    ("revision-fits.csv", "calibration/revision-fits.csv"),
    ("revision-loss.csv.gz", "calibration/revision-loss.csv.gz"),
  ]:
    if (evidence / file).exists():
      copy(evidence / file, out / name)
  for file in [
    "regress.log",
    "generate.log",
    "runh.log",
    "runa.log",
    "cala.log",
    "calh.log",
    "make-check.log",
    "type.log",
    "ty-v1.log",
    "limits.log",
    "tested.log",
    "generator-check.log",
    "inputs.log",
  ]:
    if (root / "logs" / file).exists():
      copy(root / "logs" / file, out / "verification" / file)
  for file in ["RESEARCH.md", "execution.md", "Codex_MZ2603_Benchmark_V1_A1_H50.md"]:
    if (root / file).is_file():
      copy(root / file, out / file)
  if (root / "cleanup/cleanup.md").exists():
    for file in [
      "cleanup.md",
      "before.json",
      "immediate.json",
      "after.json",
      "deleted.csv.gz",
      "retained.csv.gz",
      "plan.csv.gz",
      "plan.digest",
      "preexisting_missing.csv.gz",
      "dependencies.json",
      "post_probe.json",
      "archive_check.log",
    ]:
      if (root / "cleanup" / file).is_file():
        copy(root / "cleanup" / file, out / "cleanup" / file)
  code = dict(
    branch=git("branch", "--show-current"),
    commit=git("rev-parse", "HEAD"),
    status=git("status", "--porcelain"),
    checkout=ROOT,
    files={
      str(p.relative_to(ROOT)): sha(p)
      for p in [
        *HERE.glob("*.py"),
        *HERE.glob("*.json"),
        *HERE.glob("*.js"),
        *HERE.glob("*.cjs"),
        HERE.parent / "benchmark_v1.sh",
      ]
    },
  )
  save(out / "manifests/code.json", code)
  v = verify(folder, dest, models, cases, out)
  v["code"] = code
  for f in ("analytic", "stream", "viewer", "smoke_counts"):
    if (out / "verification" / f"{f}.json").exists():
      v[f] = read(out / "verification" / f"{f}.json")
  if (out / "verification/L1.csv").exists():
    v["L1_executed"] = len(rows(out / "verification/L1.csv"))
  if (out / "verification/regress.log").is_file():
    v["regression"] = (out / "verification/regress.log").read_text().splitlines()[-1]
  for name in ("tested", "ty-v1", "generator-check", "limits"):
    log = out / "verification" / f"{name}.log"
    if log.is_file():
      v[name] = log.read_text().splitlines()[-1]
  if (out / "cleanup/after.json").exists():
    v["deleted_allocated_bytes"] = read(out / "cleanup/after.json")["deleted_bytes"]
  clips(folder, dest, cases, models, out)
  figures(folder, dest, out / "figures", cases, models)
  overview(folder, dest, models, cases, out, v)
  v["integrity"] = (
    "SHA256SUMS covers all other entries. ZIP CRC and every member digest are checked before release."
  )
  save(out / "verification.json", v)
  print("prepared", v["actual"], v["spot_checks"], flush=True)


def pack(out, name):
  path = out.parent / (name + ".zip")
  entries = [
    f for f in sorted(out.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"
  ]
  sums = {f.relative_to(out).as_posix(): sha(f) for f in entries}
  index = out / "SHA256SUMS"
  index.write_text("".join(f"{h}  {k}\n" for k, h in sums.items()))
  temp = path.with_suffix(".part")
  with zipfile.ZipFile(
    temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
  ) as z:
    for p in [*entries, index]:
      z.write(p, p.relative_to(out).as_posix())
  with zipfile.ZipFile(temp) as z:
    assert z.namelist() == [*sums, "SHA256SUMS"]
    assert z.read("SHA256SUMS") == index.read_bytes()
    for entry, h in sums.items():
      assert hashlib.sha256(z.read(entry)).hexdigest() == h
  temp.replace(path)
  path.with_suffix(".zip.sha256").write_text(f"{sha(path)}  {path.name}\n")
  print(path, path.stat().st_size, len(sums), sha(path), flush=True)
  return path


def deliver(folder, dest, models, cases):
  m = manifest(folder)
  res = result_dir(dest, models, cases, m)
  name = "MZ2603-Benchmark-V1-" + "-".join(models) + "-Analysis"
  out = res / name
  with tempfile.TemporaryDirectory(dir=res) as work:
    new = Path(work) / name
    prepare(folder, dest, models, cases, new)
    if out.exists():
      old = Path(work) / "previous"
      if not (out / "SHA256SUMS").is_file():
        raise ValueError("Unrecognized output folder")
      for line in (out / "SHA256SUMS").read_text().splitlines():
        h, path = line.split("  ", 1)
        if sha(out / path) != h:
          raise ValueError("Previous package has edits")
      out.rename(old)
    new.rename(out)
    pack(out, name)
