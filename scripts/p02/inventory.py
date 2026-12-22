"""Publish raw-file checksums, quota, seed, waveform and replay provenance."""

import csv
import gzip
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

from benchmark_v1.common import checked, read, save, sha, table

from .base import BATCHES, LIBRARY, OUT, ROOT, SEED, N, cases_of, stage
from .records import branch, wave
from .snapshots import path as physical

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]


def each(p):
  with (gzip.open if p.suffix == ".gz" else open)(
    p, "rt", encoding="utf8", newline=""
  ) as f:
    yield from csv.DictReader(f)


def git(*args):
  return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def versions(out):
  p = out / "provenance"
  p.mkdir(parents=True, exist_ok=True)
  base = (ROOT / "source/base").read_text().strip()
  revision = git("rev-parse", "HEAD")
  branch_name = git("branch", "--show-current")
  code = {
    str(f.relative_to(REPO)): sha(f)
    for f in sorted(CODE.rglob("*"))
    if f.is_file() and "__pycache__" not in f.parts
  }
  (p / "implementation.patch").write_text(
    git("diff", base, "--", "scripts/p02", "docs/source/changelog.rst") + "\n"
  )
  for f in [
    ROOT / "commands.log",
    ROOT / "source/accepted.patch",
    ROOT / "source/accepted.status",
    ROOT / "env.sh",
    ROOT / "launch.sh",
    ROOT / "post1.sh",
  ]:
    if f.exists():
      shutil.copyfile(f, p / f.name)
  files = []
  for directory in [ROOT / "source", ROOT / "logs", ROOT / "checks", ROOT / "build"]:
    for f in sorted(directory.rglob("*")):
      if f.is_file() and "__pycache__" not in f.parts:
        files.append(
          dict(file=f.relative_to(ROOT), sha256=sha(f), bytes=f.stat().st_size)
        )
  table(p / "local_versions.csv.gz", files)
  for name in [
    "baseline-check",
    "baseline-type",
    "final-check",
    "final-type",
    "ty-current",
  ]:
    src = ROOT / f"checks/{name}.log"
    if src.exists():
      shutil.copyfile(src, p / src.name.replace(".log", ".txt"))
  save(
    p / "code.json",
    dict(
      revision=revision,
      branch=branch_name,
      starting_commit=base,
      files=code,
      patch=sha(p / "implementation.patch"),
      location=REPO,
      retained={
        k: os.environ[k] for k in ("P02", "PB", "Z", "BENCH", "P01", "W", "T03", "M")
      },
    ),
  )
  return revision


def timing(root):
  runs = [(f.name, read(f)) for f in (root / "runs").glob("*.json")]
  summary = []
  for group, patterns in [
    ("base", ("base-",)),
    ("replay", ("repeat-",)),
    ("fork", ("fork-", "repaired-")),
  ]:
    subset = [r for name, r in runs if name.startswith(patterns)]
    if not subset:
      continue
    seconds = sum(r["seconds"] for r in subset)
    prefix = sum(r.get("prefix_ticks", 0) for r in subset)
    physics_prefix = sum(
      r.get("prefix_ticks", 0) for r in subset if not r.get("snapshot")
    )
    steps = sum(
      r.get("ticks", r["n"] * (N + 60 if group == "base" else 1500)) for r in subset
    )
    summary.append(
      dict(
        batch=root.name,
        kind=group,
        shards=len(subset),
        records=sum(len(r["ids"]) for r in subset),
        elapsed_workers_s=seconds,
        prefix_calls=prefix,
        physics_prefix=physics_prefix,
        suffix_steps=steps,
        aggregate_per_worker_tps=(steps + prefix) / seconds,
        peak_worker_kib=max(r["rss_kib"] for r in subset),
        peak_torch_reserved=max(r["peak_cuda"] for r in subset),
      )
    )
  return summary


def quota(batch, out, case_records):
  root = stage(batch)
  a = read(root / "anchors.json")
  anchors = a["anchors"]
  cases = read(root / "manifest.json")
  summary = a["summary"]
  quota = {
    key: Counter(c[key] for c in case_records)
    for key in ("group", "suite", "kind", "pair", "difficulty", "relation", "attempt")
  }
  quota["D_G_kind"] = Counter(
    "/".join([c["suite"], c["group"], c["kind"]]) for c in case_records
  )
  for key in ("part", "event", "prior", "group", "suite"):
    quota["anchor_" + key] = Counter(x[key] for x in anchors)
  save(
    out / f"manifests/{batch}-selection.json",
    dict(
      summary=summary,
      freeze=read(root / "freeze.json"),
      selection=cases["selection"],
      plan_hash=cases["plan_hash"],
      prior=cases["prior"],
      quota=quota,
    ),
  )
  return anchors


def catalog(batches, out):
  observed = {}
  keys = {}
  for row in read(OUT / "provenance/isolation.json")["excluded"]:
    for k, label in [
      ("q0_digest", "q"),
      ("target_digest", "target"),
      ("input_sha256", "sha"),
    ]:
      keys[k, row[label]] = "excluded"
  for c in cases_of("DEV"):
    if batches != ["DEV"]:
      for k in ("q0_digest", "target_digest", "input_sha256"):
        keys[k, c[k]] = "development"
  perf = []
  archives = []
  slices = []
  wave_meta = []
  sizes = Counter()
  index = out / "manifests/raw.SHA256SUMS.gz"
  index.parent.mkdir(exist_ok=True, parents=True)
  dirs = []
  snapshots = 0
  for batch in batches:
    root = stage(batch)
    cases = cases_of(batch)
    spec = quota(batch, out, cases)
    perf.extend(timing(root))
    assert read(root / "reviewed.json")["manifest"] == sha(root / "manifest.json")
    for c in cases:
      fam = c["family_id"]
      for name in ("q0_digest", "target_digest", "input_sha256"):
        assert keys.setdefault((name, c[name]), fam) == fam
      for kind in ("input", "witness"):
        p = root / c[kind]
        observed[p] = c[kind + "_sha256"]
      for repeat in (False, True):
        src = dict(c, repeat=repeat)
        f = wave(src)
        if repeat and not f.is_file():
          continue
        info = read(f.with_suffix(".json"))
        assert info["input"] == c["input_sha256"] and f.stat().st_size == info["bytes"]
        observed[f] = info["sha256"]
        if info.get("snapshot"):
          observed[physical(src)] = info["snapshot"]
          snapshots += 1
    for a in spec:
      f = branch(a)
      info = read(f.with_suffix(".json"))
      observed[f] = info["sha256"]
      ref = dict(batch_id=batch, id=a["parent"], repeat=info.get("repeat", False))
      assert max(info["prefix"].values()) == 0 and observed[wave(ref)] == info.get(
        "history_sha256", info["mother"]
      )
      wave_meta.append(
        dict(
          id=a["id"],
          batch=batch,
          parent=a["parent"],
          k=a["k"],
          start=a["k"] + a["length"],
          stop=a["k"] + a["length"] + 200,
          history=wave(ref).relative_to(ROOT),
          repeat=ref["repeat"],
          snapshot_key=a["k"] if info.get("snapshot") else "",
          physical=physical(ref).relative_to(ROOT) if info.get("snapshot") else "",
          path=f.relative_to(ROOT),
          sha256=info["sha256"],
          history_sha=observed[wave(ref)],
          snapshot_sha=info.get("snapshot"),
          paired_prefix_max=max(info["prefix"].values()),
        )
      )
    for done in sorted(root.glob("statistics/*/*/done.json")):
      part = read(done)
      for file, h in part["digests"].items():
        observed[done.parent / file] = h
      slices.append(
        dict(
          batch=batch,
          part=done.parent.parent.name,
          shard=done.parent.name,
          first=part["ids"][0],
          last=part["ids"][-1],
          count=len(part["ids"]),
          path=done.relative_to(ROOT),
          sha256=sha(done),
        )
      )
    dirs.append(root)
    print("CATALOG", batch, len(spec))
  if batches != ["DEV"]:
    for i, h in enumerate(read(OUT / "coverage/bank.json")["blocks"]):
      observed[LIBRARY / f"block{i:02}.npz"] = h
    dirs.append(LIBRARY)
  found = 0
  with gzip.open(index, "wt", encoding="utf8") as g:
    for directory in dirs:
      for f in sorted(directory.rglob("*")):
        if not f.is_file():
          continue
        relative = f.relative_to(ROOT)
        h = observed.pop(f, None)
        if h is None:
          h = sha(f)
        found += 1
        g.write(f"{h}  {relative}\n")
        area = f.relative_to(directory).parts
        sizes[directory.name, area[0] if len(area) > 1 else "index"] += f.stat().st_size
  assert not observed
  for (batch, area), value in sizes.items():
    ticks = None
    if batch in batches:
      stats = read(stage(batch) / "reviewed.json")
      if area in ("forks", "statistics"):
        ticks = stats["forks"]["physical"] + stats["reference_ticks"]
        if area == "statistics":
          ticks += stats["native"]["physical"]
      elif area not in ("native_repeat", "physical_repeat"):
        ticks = stats["native"]["physical"]
    archives.append(
      dict(
        batch=batch,
        area=area,
        bytes=value,
        denominator=ticks,
        bytes_per_1000=value * 1000 / ticks if ticks else None,
      )
    )
  table(out / "manifests/shards.csv.gz", slices)
  table(out / "manifests/history.csv.gz", wave_meta)
  table(out / "provenance/performance.csv", perf)
  table(out / "provenance/storage.csv", archives)
  return dict(
    index_files=found,
    storage=sum(sizes.values()),
    ids=len(wave_meta),
    snapshots=snapshots,
    sha256=sha(index),
    shards=len(slices),
    external_overlap=0,
    between_families=0,
  )


def inspect(keys, out):
  batches = [read(stage(b) / "reviewed.json") for b in keys]
  full = keys == BATCHES
  inventory = catalog(keys, out)
  base = out / "manifests/base.csv.gz"
  anchors = out / "manifests/anchors.csv.gz"
  cases = {r["id"]: r for r in each(base)}
  points = {r["id"]: r for r in each(anchors)}
  assert len(cases) == sum(b["native"]["records"] for b in batches)
  assert len(points) == inventory["ids"] == sum(b["anchor_count"] for b in batches)
  for a in points.values():
    c = cases[a["parent"]]
    assert (
      a["family_id"] == c["family_id"]
      and c["batch_id"] == a["batch_id"]
      and a["mother"] == c["sha256"]
    )
  names = set()
  for x in each(out / "recovery/branches.csv.gz"):
    a = points[x["id"]]
    assert a["parent"] == x["parent"] and x["sign"] in ("plus", "minus")
    names.add((x["id"], x["sign"]))
  assert len(names) == 2 * len(points)
  if full:
    assert len(cases) == len(points) == 28800
    assert Counter(c["suite"] for c in cases.values()) == dict(
      D2=8640, D3=17280, D4=2880
    )
    assert Counter(c["group"] for c in cases.values()) == dict(
      G1=20160, G2=5760, G3=2880
    )
    assert all(c["split"] == "Train" for c in cases.values())
    assert sum(1 for _ in each(out / "pairs/C6_ticks.csv.gz")) == 240 * N
  raw_cases = {}
  overall = []
  for pool in ("native", "forks"):
    total = Counter()
    for b in batches:
      for k, v in b[pool].items():
        if k != "longest_hole":
          total[k] += v
      total["longest_hole"] = max(total["longest_hole"], b[pool]["longest_hole"])
      overall.append(
        dict(
          pool=pool,
          through=b["batch"],
          **total,
          missing=total["planned"] - total["n"],
          physical_h=total["physical"] / 720000,
          main_h=total["n"] / 720000,
          usable_h=total["valid"] / 720000,
        )
      )
    assert total["valid"] == total["full"] + total["partial"]
    raw_cases[pool] = dict(total)
  table(out / "manifests/denominators.csv", overall)
  for b in batches:
    assert (
      b["severity"] == sha(OUT / "recovery/severity.json") and b["train_updates"] == 0
    )
  if full:
    assert sum(x["planned"] for x in raw_cases.values()) == 126720000
  fixed = read(OUT / "teacher/fixed/check.json")
  assert sum(fixed["counts"].values()) == 170
  browser = read(out / "figures/browser/browser.json")
  assert (
    browser["errors"] == []
    and browser["playback"]["gl"]
    and browser["playback"]["meshes"] > 0
  )
  assert browser["playback"]["tick"] == browser["playback"]["trace"]
  audits = {}
  for b in ["DEV", *keys]:
    for part in ("base", "forks"):
      audits[b + "-" + part] = read(OUT / f"provenance/audit-{b}-{part}.json")[
        "pass_count"
      ]
  for f, h in read(OUT / "provenance/contract.json")["assets"].items():
    checked(Path(f), h)
  revision = versions(out)
  begin = datetime.fromisoformat((ROOT / "begin").read_text().strip())
  end = datetime.now().astimezone()
  info = dict(
    complete=full,
    root=ROOT,
    source=REPO,
    revision=revision,
    seed=SEED,
    inventory=inventory,
    base=len(cases),
    anchors=len(points),
    signed_windows=len(names),
    denominators=raw_cases,
    checks=audits,
    coverage_layers=5,
    teacher_reference=fixed,
    student_updates=0,
    train_updates=0,
    student_network=False,
    blind_test_opened=False,
    real_input=False,
    stage="simulation only",
    start=begin.isoformat(),
    through=end.isoformat(),
    seconds=(end - begin).total_seconds(),
    root_bytes=int(subprocess.check_output(["du", "-s", "-B1", str(ROOT)]).split()[0]),
    disk_free=shutil.disk_usage(ROOT).free,
    reference_ticks=sum(b["reference_ticks"] for b in batches),
    pulse_ticks=sum(b["perturbation_ticks"] for b in batches),
    repeat_count=sum(b.get("prefix_repeat", 0) for b in batches),
    failures=[f for b in batches for f in b["failures"]],
    batches=keys,
  )
  save(out / "verification.json", info)
  return info, batches
