"""Deterministically selected short windows. They are diagnostics, never a model selector."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from benchmark_v1.behavior import first, spans, vel
from benchmark_v1.common import HANDS, episode, load, norm, rows, table, wavepath
from p01.base import AX, HI, JOINTS, LO, ROOT, benchmark, manifest
from pilot06.base import wave

from .common import GROUPS, PB, REPORT, SOURCE, name
from .score import clean, file

OUT = REPORT / "panels"
CASES = {c["id"]: c for c in benchmark()["cases"]}


@lru_cache(maxsize=16)
def frames(tag, uid):
  return load(file(tag, uid))


def extremes():
  pool = defaultdict(list)
  kinds = [
    "DA_minus_BCplus",
    "DA_minus_BC8192",
    "BCplus_minus_BC8192",
    "L1_minus_L0",
    "N1_minus_N0",
  ]
  for row in rows(REPORT / "contrasts/changes.csv.gz"):
    if row["primary"] != "True" or row["kind"] not in kinds or not row["sync_mm"]:
      continue
    _, a, b = row["contrast"].split("__")
    if not a.endswith(("8192", "9216")):
      continue
    for metric in ["sync_mm", "sync_deg"]:
      pool[(row["scope"], row["kind"], metric)].append(
        (float(row[metric]), row["id"], row["hand"], a, b)
      )
  for (scope, kind, metric), items in pool.items():
    for label, func in [("lowest", min), ("highest", max)]:
      gain, uid, hand, a, b = func(items)
      x = frames(a, uid)
      y = frames(b, uid)
      h = HANDS.index(hand)
      ix = x["ok"] & y["ok"]
      if CASES[uid]["suite"] == "B1":
        ix[1::4] = ix[2::4] = ix[3::4] = False
      j = int(metric == "sync_deg")
      delta = x["sync"][:, h, j] - y["sync"][:, h, j]
      assert np.isclose(gain, delta[ix].mean())
      loc = np.flatnonzero(ix)
      k = int(loc[np.argmin(delta[ix]) if label == "lowest" else np.argmax(delta[ix])])
      yield dict(
        category=label + "_" + metric,
        scope=scope,
        criterion=kind,
        stat=gain,
        id=uid,
        h=h,
        k=k,
        models=[a, b],
        rule="Extremal signed case-hand mean at 8192/9216 on paired primary ticks, then most extreme same-sign source tick in this case.",
      )


def selections(tag):
  selected = []

  def add(kind, uid, h, k, rule, value):
    selected.append(
      dict(
        category=kind,
        scope="full",
        criterion="within_endpoint",
        stat=value,
        id=uid,
        h=h,
        k=int(k),
        models=[tag],
        rule=rule,
      )
    )

  for kind, uid, h, j, window in [
    ("slow_near_stop", "S02_L20", 0, 0, "cruise"),
    ("disturbed_hold", "S06_L", 1, 0, "active"),
    ("rotation_position", "S02_r15", 0, 0, "cruise_Xpos"),
    ("translation_orientation", "S02_L50", 0, 1, "cruise"),
  ]:
    c = CASES[uid]
    a, b = c["windows"][window]
    x = frames(tag, uid)
    ix = np.arange(a, b)
    ix = ix[x["ok"][ix]]
    if not len(ix):
      continue
    if kind == "slow_near_stop":
      v = norm(vel(x["fk"][:, h])[0])
      z = np.convolve(np.nan_to_num(v), np.ones(5) / 5, "same")
      k = ix[z[ix].argmin()]
      add(
        kind,
        uid,
        h,
        k,
        "Minimum five-tick mean observed tangential speed in the valid cruise (mm/s).",
        z[k],
      )
    else:
      z = x["sync"][:, h, j]
      k = ix[z[ix].argmax()]
      add(
        kind,
        uid,
        h,
        k,
        "Peak valid synchronous "
        + ("mm" if j == 0 else "deg")
        + " error in "
        + window
        + ".",
        z[k],
      )
  tab = REPORT / "benchmark" / tag / "tables"
  turns = [
    r
    for r in rows(tab / "Q6.csv.gz")
    if r["controller"] == "P01" and r["scenario"] == "S05" and r.get("extra_reversals")
  ]
  if turns:
    z = max(turns, key=lambda r: int(r["extra_reversals"]))
    add(
      "reversal",
      z["id"],
      HANDS.index(z["hand"]),
      int(z["k"]),
      "Largest observed Q6 extra reversal count among S05 events, ties by manifest order.",
      int(z["extra_reversals"]),
    )
  recovery = rows(tab / "recovery_own.csv.gz")
  for status in ["stable", "unsettled", "no_exposure"]:
    select = [
      z
      for z in recovery
      if z["controller"] == "P01" and z["status"] == status and z["suite"] == "B4"
    ]
    if select:
      r = max(select, key=lambda z: float(z.get("max_mm") or -1))
      k = int(r["start"]) + int(float(r.get("stable_ms") or 0) / 5)
      add(
        "boundary_" + status,
        r["id"],
        HANDS.index(r["hand"]),
        k,
        "B4 Q8 own static return. Largest peak mm within status, centered on first stability or start.",
        r.get("max_mm"),
      )
  for uid in ("1320000", "S08_60mm", "S08_100mm"):
    x = frames(tag, uid)
    add(
      "entry",
      uid,
      0,
      0,
      "Predeclared admission control. Stat is the eligible source count.",
      x["ok"].sum(),
    )
  return selected


def window(t, choice, index):
  uid = choice["id"]
  c = CASES[uid]
  ep = episode(SOURCE, c)
  h = choice["h"]
  k = choice["k"]
  a = max(0, k - 60)
  b = min(c["samples"], a + 121)
  both = np.all(np.stack([frames(tag, uid)["ok"] for tag in choice["models"]]), axis=0)
  for tag in choice["models"]:
    x = frames(tag, uid)
    z = x["fk"][:, h]
    ref = ep.poses[: c["samples"], h]
    v, w = map(norm, vel(z))
    rv, rw = map(norm, vel(ref))
    group, arm, step = tag.split("-")
    root = dict(
      window=index,
      model=tag,
      group=group,
      branch=arm,
      step=int(step),
      id=uid,
      hand=HANDS[h],
    )
    end = min(b, len(z) - 1)
    t["index"].append(
      dict(
        choice,
        **{k: v for k, v in root.items() if k != "id"},
        start=a,
        end=end,
        common=both[a:end].sum(),
      )
    )
    with np.load(wavepath(PB / "replays" / tag, "P01", c)) as saved:
      data = {
        key: saved[key][a:end]
        for key in (
          "receipt",
          "request",
          "admitted",
          "ready",
          "flags",
          "bypass",
          "guard",
        )
      }
    for i in range(a, end):
      j = i - a
      t["traces"].append(
        clean(
          dict(
            root,
            k=i,
            ms=5 * i,
            common=both[i],
            own=x["ok"][i],
            admitted=data["admitted"][j],
            ready=data["ready"][j],
            bypass=data["bypass"][j],
            guard=data["guard"][j],
            constrained=(data["flags"][j] != 0).sum(),
            peak_request=abs(data["request"][j]).max(),
            peak_applied=abs(data["receipt"][j, 3]).max(),
            pitch=x["pitch"][i],
            sync_mm=x["sync"][i, h, 0],
            sync_deg=x["sync"][i, h, 1],
            M2=x["aligned"][i, h, 0],
            M3=x["aligned"][i, h, 1],
            ref_mm_s=rv[i],
            ref_deg_s=rw[i],
            fk_mm_s=v[i],
            fk_deg_s=w[i],
            **{
              f"{u}_{s}": value
              for u, y in [("ref", ref), ("fk", z)]
              for s, value in zip(
                ["x", "y", "z", "qx", "qy", "qz", "qw"], y[i], strict=True
              )
            },
          )
        )
      )


def teacher_limits():
  cases = {c["id"]: c for c in manifest()}
  summary = []
  covered = 0
  for row in rows(REPORT / "preflight/labels.csv"):
    uid = row["id"]
    if not int(row["cmd"]):
      continue
    with np.load(wave(cases[uid])) as x:
      q = x["receipt"][:4000, 0]
      real = x["body_state"][1:4001, AX]
      valid = x["valid"][:4000]
    over = np.maximum(q - HI, LO - q)
    assert int((over > 1e-6).any(1).sum()) == int(row["cmd"])
    covered += int(row["cmd"])
    for j in range(16):
      for a, b in spans(over[:, j] > 1e-6):
        summary.append(
          dict(
            id=uid,
            split=row["split"],
            joint=JOINTS[j],
            start=a,
            end=b,
            count=b - a,
            valid=valid[a:b, j].sum(),
            peak_rad=over[a:b, j].max(),
            measured_over=(
              np.maximum(real[a:b, j] - HI[j], LO[j] - real[a:b, j]) > 1e-6
            ).sum(),
          )
        )
  assert covered == 5176
  table(OUT / "teacher_exceedance.csv", summary)


def online_examples():
  out = []
  tasks = {c["id"]: c for c in manifest()}
  for group in GROUPS:
    for r, uid in [(1, "D4_030"), (2, "D4_030"), (2, "D4_032")]:
      folder = PB / "online" / group / f"round{r}"
      with np.load(folder / (uid + ".npz")) as u:
        data = {
          key: u[key][:4000]
          for key in (
            "request",
            "raw",
            "ready",
            "admitted",
            "axis",
            "receipt",
            "ik_result",
            "teacher_admitted",
            "bypass",
            "outer_reason",
            "host",
            "flags",
            "body_state",
          )
        }
      if uid == "D4_030":
        good = data["axis"][:, 9:].all(1)
        if good.any():
          k = int(
            np.argmax(np.where(good, np.linalg.norm(data["raw"][:, 9:], axis=1), -1))
          )
        else:
          k = 0
        rule = "Peak valid right arm teacher request norm"
      else:
        k = first(data["ready"]) or 0
        rule = "First student-ready tick or start when unavailable"
      poses = episode(ROOT, tasks[uid]).poses[:4000, :2]
      obs = data["body_state"][:, 38:52].reshape(-1, 2, 7)
      for i in range(max(k - 60, 0), min(k + 61, 4000)):
        out.append(
          dict(
            group=group,
            round=r,
            frozen_step=8192 if r == 1 else 8704,
            id=uid,
            hand="right",
            rule=rule,
            center=k,
            k=i,
            accepted=data["admitted"][i],
            outer=data["outer_reason"][i],
            trusted=data["host"][i, 1] == 4,
            native=data["teacher_admitted"][i],
            ik=data["ik_result"][i],
            ready=data["ready"][i],
            axes=data["axis"][i].sum(),
            bypass=data["bypass"][i],
            corrections=(data["flags"][i] != 0).sum(),
            request=np.linalg.norm(data["request"][i, 9:]),
            applied=np.linalg.norm(data["receipt"][i, 3, 9:]),
            teacher=np.linalg.norm(data["raw"][i, 9:])
            if data["axis"][i, 9:].all()
            else None,
            error_mm=np.linalg.norm(obs[i, 1, :3] - poses[i, 1, :3]) * 1000,
          )
        )
  table(OUT / "online_examples.csv", out)


def early_feedback():
  out = []
  for row in rows(OUT / "C6_first.csv"):
    if not row["feedback_exact"] or int(row["feedback_exact"]) >= int(
      row["source_exact"]
    ):
      continue
    center = int(row["feedback_exact"])
    root = PB / "preview" / row["model"]
    a, b = [load(root / (row["pair"] + "_" + side + ".npz")) for side in "AB"]
    assert not int(row["pure_n"])
    for k in range(max(0, center - 8), center + 13):
      z = dict(model=row["model"], pair=row["pair"], first_feedback=center, k=k)
      for label, field, sl in (
        ("feedback", "body_state", slice(38)),
        ("nominal", "pre", slice(None)),
        ("action", "request", slice(None)),
        ("actual", "receipt", slice(None)),
        ("target", "x", slice(162)),
      ):
        delta = abs(a[field][k].ravel()[sl] - b[field][k].ravel()[sl])
        z[label + "_max_abs"] = delta.max()
        z[label + "_index"] = np.argmax(delta) if delta.any() else None
      out.append(z)
  if out:
    table(OUT / "C6_early.csv", out)


def main():
  early_feedback()
  teacher_limits()
  online_examples()
  choices = list(extremes())
  for g in GROUPS:
    for arm, n in [("BC", 8192), ("DA", 9216)]:
      choices.extend(selections(name(g, arm, n)))
  t = defaultdict(list)
  for i, choice in enumerate(choices):
    window(t, choice, i)
  table(OUT / "windows.csv", t["index"])
  table(OUT / "traces.csv.gz", t["traces"])
  print("PANELS COMPLETE", len(choices), len(t["traces"]))


if __name__ == "__main__":
  main()
