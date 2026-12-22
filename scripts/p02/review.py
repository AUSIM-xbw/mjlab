"""Reconcile immutable case, anchor and temporal denominators before opening the next batch."""

import sys
from collections import Counter

from benchmark_v1.common import checked, read, rows, save, sha, table

from .base import OUT, PARTS, N, cases_of, stage
from .generate import plan
from .measures import Measures
from .records import branch, load, wave


def groups(root, part):
  return sorted((root / "statistics" / part).glob("[0-9]*"))


def records(root, part, name):
  for d in groups(root, part):
    f = d / (name + ".csv.gz")
    if f.exists():
      yield from rows(f)


def validate_slices(root, part):
  ids = []
  for d in groups(root, part):
    m = read(d / "done.json")
    ids.extend(m["ids"])
    for name, s in m["digests"].items():
      checked(d / name, s)
  assert len(set(ids)) == len(ids)
  return ids


def total(rows_, names):
  return {name: sum(int(r[name]) for r in rows_) for name in names.split()}


def baseline_meta(c):
  f = wave(c)
  x = read(f.with_suffix(".json"))
  assert x["input"] == c["input_sha256"] and x["id"] == c["id"]
  assert f.stat().st_size == x["bytes"] and x["receipt_delta"] <= 1e-10
  assert x["main"] == min(N, x["ticks"])
  assert x["ticks"] == N + 60 or x["reason"]
  return x


def aggregate(root, part, acc):
  for d in groups(root, part):
    acc.merge(load(d / "moments.npz.zst"))
  return acc.report()


def main(batch):
  root = stage(batch)
  dev = batch == "DEV"
  cases = cases_of(batch)
  a = read(root / "anchors.json")
  specs = a["anchors"]
  assert validate_slices(root, "native") == [c["id"] for c in cases]
  assert validate_slices(root, "forks") == [v["id"] for v in specs]
  assert set(validate_slices(root, "pairs")) == {
    c["family_id"] for c in cases if c["group"] != "G1"
  }
  assert len(cases) == sum(len(x[-1]) for x in plan(batch))
  counts = Counter((c["suite"], c["group"]) for c in cases)
  assert counts == Counter((s, g) for s, g, _, _, k in plan(batch) for _ in k)
  indexes = {c["id"]: c for c in cases}
  base = {c["id"]: baseline_meta(c) for c in cases}
  if not dev:
    assert len(specs) == len(cases) == 7200
    assert Counter(v["part"] for v in specs) == dict(
      zip(PARTS, [2160, 1800, 1080, 1080, 1080], strict=True)
    )
    assert len(list(records(root, "pairs", "C6"))) == 60
    assert len(list(records(root, "pairs", "matched"))) == (180 * 28 + 360) * 4
    assert len(list(records(root, "pairs", "C6_ticks"))) == 60 * N
  assert len(set((v["parent"], v["k"]) for v in specs)) == len(specs)
  replays = []
  from .snapshots import path as physical

  sessions = []
  failures = []
  noise = []
  history = {}
  for x in base.values():
    if x["reason"]:
      failures.append(
        dict(pool="native", id=x["id"], reason=x["reason"], ticks=x["ticks"])
      )
  for v in specs:
    src = indexes[v["parent"]]
    assert (
      v["family_id"] == src["family_id"] and v["batch_id"] == src["batch_id"] == batch
    )
    assert src["suite"] in ("D2", "D3") and (dev or src["split"] == "Train")
    assert v["k"] + v["length"] + 200 <= base[src["id"]]["main"]
    used = history.setdefault(src["id"], [])
    assert all(abs(v["k"] - other) >= 220 for other in used)
    used.append(v["k"])
    f = branch(v)
    q = read(f.with_suffix(".json"))
    assert (
      f.stat().st_size == q["bytes"]
      and v["mother"] == q["mother"] == base[src["id"]]["sha256"]
    )
    assert max(q["prefix"].values()) == 0
    if q.get("repeat"):
      repeat = dict(src, repeat=True)
      nf = wave(repeat)
      nm = read(nf.with_suffix(".json"))
      assert nm["input"] == src["input_sha256"] and q["history_sha256"] == nm["sha256"]
      checked(nf, nm["sha256"])
      checked(physical(repeat), q["snapshot"])
      replays.append(
        dict(
          id=v["id"],
          parent=v["parent"],
          k=v["k"],
          first=q["mother"],
          history=nf,
          sha256=nm["sha256"],
          restart=physical(repeat),
          restart_sha256=q["snapshot"],
          ticks=nm["ticks"],
          **q["delta_from_first"],
        )
      )
    else:
      assert q.get("history_sha256", v["mother"]) == v["mother"]
      assert q.get("snapshot") == base[src["id"]].get("snapshot")
    for sign, log in q["results"].items():
      assert log.get("delta", 0) <= 1e-10
      assert log["ticks"] == v["length"] + 200 or log["reason"]
      if log["reason"]:
        failures.append(
          dict(
            pool="forks",
            id=v["id"],
            sign=sign,
            reason=log["reason"],
            ticks=log["ticks"],
          )
        )
      if sign in ("zero", "repeat"):
        assert log["axis"] == 0
        noise.append(log)
      else:
        assert log["valid"] <= max(0, log["ticks"] - v["length"]) <= 200
        sessions.append(
          dict(
            log,
            n=max(0, log["ticks"] - v["length"]),
            pulse=min(log["ticks"], v["length"]),
          )
        )
  if replays:
    assert sorted(x["id"] for x in replays) == read(root / "repeat.json")["ids"]
    table(OUT / f"manifests/{batch}-same-input-replay.csv", replays)
  report = {}
  for part, stage_rows in [("native", list(base.values())), ("forks", sessions)]:
    actual = total(stage_rows, "valid axis hands")
    summary = list(records(root, part, "validity"))
    assert len(summary) == len(stage_rows)
    all_stats = total(
      summary, "n valid axes hands full partial approx raw_zeros old_ref"
    )
    assert (
      actual["valid"] == all_stats["valid"]
      and actual["axis"] == all_stats["axes"]
      and actual["hands"] == all_stats["hands"]
    )
    assert all_stats["n"] == sum(
      r["main" if part == "native" else "n"] for r in stage_rows
    )
    by_axis, scales = aggregate(root, part, Measures())
    assert (
      scales["axis_count"].sum() == all_stats["axes"]
      and scales["hand_count"] == all_stats["hands"]
    )
    all_stats.update(
      physical=sum(r["ticks"] for r in stage_rows),
      records=len(summary),
      zero=sum(r["zero_label"] == "True" for r in summary),
      longest_hole=max(int(r["hole"]) for r in summary),
      planned=len(stage_rows) * (N if part == "native" else 200),
    )
    save(root / f"{part}_scale.json", scales)
    table(root / f"{part}_axes.csv.gz", by_axis)
    report[part] = all_stats
  br = list(records(root, "forks", "branches"))
  assert len(br) == 2 * len(specs)
  phases = list(records(root, "forks", "phases"))
  assert sum(int(x["valid"]) for x in phases if "-" not in x["stage"]) == sum(
    int(x["valid"]) for x in phases if "-" in x["stage"]
  )
  timing = total(
    list(records(root, "native", "P0_P1")),
    "accepted ik_accepted observed own command_limit state_limit bypass contact",
  )
  outcomes = Counter(r["status"] for r in br)
  grades = Counter(r["grade"] for r in br)
  strata = total(
    br, "deviated_valid stable_valid escaped_valid pre_valid unknown_valid"
  )
  counts = Counter(c["kind"] for c in cases)
  reach = Counter(c["difficulty"] for c in cases)
  growth = [
    x
    for x in rows(root / "coverage.csv")
    if x["batch"] == batch and x["layer"] == "supervised"
  ]
  assert len(growth) == 17
  for part in ("base", "forks"):
    assert read(OUT / f"provenance/audit-{batch}-{part}.json")["pass_count"] > 0
  report.update(
    batch=batch,
    manifest=sha(root / "manifest.json"),
    anchors=sha(root / "anchors.json"),
    severity=sha(OUT / "recovery/severity.json"),
    coverage=sha(root / "coverage.csv"),
    cumulative_cells=sha(root / "cumulative.npz.zst"),
    schedule=sha(root / "family100.npz"),
    classes=counts,
    difficulty=reach,
    families=len({c["family_id"] for c in cases}),
    anchor_count=len(specs),
    prefix_repeat=len(replays),
    outcomes=outcomes,
    grade=grades,
    phases=strata,
    health=timing,
    perturbation_ticks=sum(s["pulse"] for s in sessions),
    reference_ticks=sum(s["ticks"] for s in noise),
    failures=failures,
    train_updates=0,
  )
  save(root / "reviewed.json", report)
  save(
    OUT / f"manifests/{batch}.json" if not dev else OUT / "provenance/development.json",
    report,
  )
  print("REVIEW", batch, report["native"], report["forks"], outcomes, len(failures))


if __name__ == "__main__":
  main(sys.argv[1])
