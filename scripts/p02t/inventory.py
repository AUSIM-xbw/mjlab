"""Count actual state files, unique simulations, calibration coverage and visits."""

from collections import Counter
from pathlib import Path

from benchmark_v1.common import checked, read, rows, save, sha, table
from p01.evaluate import MODEL
from p01b.common import QUICK

from .core import ORDER, OUT, TT, VD, endpoints, full, name

BENCH = OUT / "benchmark"
TRAIN = OUT / "train"
ONLINE = OUT / "online"


def replays():
  fixed = rows(OUT / "preflight/fixed.csv")
  cal = {c["id"] for c in fixed if c["calibration"] == "True"}
  quick = {c["id"] for c in fixed if c["quick"] == "True"}
  assert len(cal) == 8 and quick == set(QUICK)
  cohort = {c["id"]: c for c in fixed}
  sims = set()
  outcomes = Counter()
  summary = []
  cases: list[dict] = []
  failures = []
  fits = []
  for spec in endpoints():
    tag = name(*spec)
    data = BENCH / tag
    cfg = read(data / "endpoint.json")
    source = TT / "replays" / tag
    assert cfg == read(source / "endpoint.json")
    assert cfg["model"] == read(TRAIN / "states" / (tag + ".json"))["sha256"]
    entries = rows(data / "runs.csv")
    assert {r["id"] for r in entries} == (
      set(cohort) if full(*spec[1:]) else quick | cal
    )
    matrix = rows(data / "tables/matrix.csv.gz")
    counts = read(data / "scored.json")["counts"]
    assert len(matrix) == cfg["tests"] and counts["support"] == len(matrix) * 2
    scores = {m["id"]: m for m in matrix}
    reasons = Counter()
    for row in entries:
      uid = row["id"]
      assert (tag, uid) not in sims
      sims.add((tag, uid))
      assert row["teacher_calls"] == "0" and row["signature"] == cfg["signature"]
      assert row["input_sha256"] == cohort[uid]["input_sha256"]
      path = source / "waves" / MODEL / row["suite"] / (uid + ".npz")
      assert path.stat().st_size == int(row["bytes"]) and sha(path) == row["sha256"]
      outcome = row["reason"] or (
        "complete" if uid in cal else scores[uid]["execution"]
      )
      reasons[outcome] += 1
      outcomes[outcome] += 1
      result = dict(**row, execution=outcome, calibration=uid in cal, path=path)
      cases.append(result)
      if outcome != "complete":
        failures.append(result)
    local = rows(data / "calibration.csv")
    assert all(m["id"] in cal for m in local)
    fits.extend(dict(endpoint=tag, **m) for m in local)
    summary.append(
      dict(
        {k: v for k, v in cfg.items() if k != "shared"},
        scope="full" if full(*spec[1:]) else "quick",
        episodes=len(entries),
        usable_cases=sum(int(m["eligible"]) > 0 for m in matrix),
        eligible_ticks=sum(int(m["eligible"]) for m in matrix),
        source_ticks=sum(int(m["source_ticks"]) for m in matrix),
        completed_dev=sum(m["complete"] == "True" for m in matrix),
        complete_cal=sum(m["complete"] == "True" and m["id"] in cal for m in entries),
        terminal=sum(bool(r["reason"]) for r in entries),
        fit_status=dict(Counter(u["status"] for u in local)),
        outcomes=dict(reasons),
      )
    )
    print("REPLAY", tag, len(entries), cfg["tau_ms"], reasons)
  table(BENCH / "endpoints.csv", summary)
  table(BENCH / "replays.csv.gz", cases)
  table(BENCH / "exceptions.csv.gz", failures)
  table(BENCH / "calibration.csv.gz", fits)
  return dict(
    endpoints=len(summary),
    scopes=dict(Counter(m["scope"] for m in summary)),
    episodes=len(sims),
    calibration=sum(r["calibration"] for r in cases),
    development=sum(not r["calibration"] for r in cases),
    planned_ticks=sum(int(r["planned"]) for r in cases),
    executed_ticks=sum(int(r["ticks"]) for r in cases),
    teacher_calls=sum(int(r["teacher_calls"]) for r in cases),
    terminal=sum(bool(r["reason"]) for r in cases),
    outcomes=dict(outcomes),
    tau_na=[r["id"] for r in summary if r["tau_ms"] is None],
    trials_with_no_eligible=[r["id"] for r in summary if not r["usable_cases"]],
  )


def collections():
  all_rows: list[dict] = []
  for g in ORDER:
    assert read(ONLINE / g / "audit.json")["paired180"] == 720
    for r in (1, 2):
      x = read(ONLINE / f"{g}-r{r}.json")
      info = read(TT / "online" / g / f"round{r}" / "index.json")
      assert x == {k: v for k, v in info.items() if k != "cases"}
      pool = info["cases"]
      assert len(pool) == len({d["id"] for d in pool}) == 360
      assert x["total"]["shadow_queries"] == x["total"]["commits"]
      all_rows.append(
        dict(
          {k: v for k, v in x.items() if k != "total"},
          **x["total"],
          planned=sum(d["planned"] for d in pool),
          no_labels=sum(d["valid"] == 0 for d in pool),
          partial=sum(d["partial"] for d in pool),
          end_reasons=dict(Counter(d["termination"] for d in pool)),
        )
      )
  table(ONLINE / "rounds.csv", all_rows)
  return {
    k: sum(d[k] for d in all_rows)
    for k in (
      "records",
      "planned",
      "main",
      "tail",
      "ticks",
      "valid",
      "axes",
      "no_labels",
      "terminal",
      "errors",
      "resync",
      "partial",
      "shadow_queries",
      "commits",
      "wrong_receipts",
      "misses",
    )
  }


def main():
  checkpoints = [m for g in ORDER for m in rows(TRAIN / f"{g}-states.csv")]
  assert len({m["id"] for m in checkpoints}) == len(checkpoints)
  for m in checkpoints:
    assert int(m["adam"]) == int(m["step"]) and Path(m["file"]).stat().st_size == int(
      m["bytes"]
    )
  checks = [read(TRAIN / f"{g}-verified.json") for g in ORDER]
  training = dict(
    initial=sum(int(m["step"]) == 0 for m in checkpoints),
    branches=len({(m["group"], m["arm"]) for m in checkpoints if m["parent"]}),
    checkpoints=len(checkpoints),
    updates=sum(x["updates"] for x in checks),
    positions=sum(x["positions"] for x in checks),
    periodic=sum(x["fixed"] for x in checks),
    full_validation=len(list((OUT / "val").glob("P02-*/summary.csv"))),
  )
  table(TRAIN / "checkpoints.csv", checkpoints)
  assert training["updates"] == 1179648 and training["positions"] == 2415919104
  assert (
    training["initial"] == 4
    and training["branches"] == 8
    and training["checkpoints"] == 44
  )
  assert training["full_validation"] == 12
  fit = read(OUT / "preflight/formal.json")
  checked(OUT / "data/train-index.csv.gz", fit["index"])
  checked(OUT / "data/val-index.csv.gz", fit["val"])
  assert not read(VD / "formal/V99/manifest.json")["collisions"]
  live = collections()
  assert live["records"] == 2880 and live["planned"] == 11520000
  evaluation = replays()
  assert (
    evaluation["calibration"] == 320
    and evaluation["episodes"] == 2712
    and evaluation["teacher_calls"] == 0
  )
  save(
    OUT / "provenance/execution.json",
    dict(training=training, online=live, benchmark=evaluation),
  )


if __name__ == "__main__":
  main()
