"""Independent common masks, fixed contrasts, denominators and equal-case summaries."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from review68.shared import METRICS, check, read, read_table, sealed, sha, table

from .layout import DONOR, HISTORY, LEARNING, MAIN, PRE, REF, ROLES, location
from .pipeline import ORDER

SIDES = ("left", "right", "both")
POINTS = (0, 64, 128, 256, 384, 512)
B0 = ORDER[0]
DIRECTIONS = (
  ("E3-A", "E3-0"),
  ("E3-W", "E3-0"),
  ("E3-B", "E3-0"),
  ("E3-C", "E3-A"),
  ("E3-D", "E3-W"),
  ("E3-C", "E3-B"),
  ("E3-D", "E3-B"),
  ("E3-W", "E3-A"),
  ("E3-D", "E3-C"),
)


def label(key):
  physics, name = key
  return physics + "/" + ("T02-0512" if name == REF else name)


def pre_panel(keys):
  return any(key[1] in PRE for key in keys)


def contrasts(available):
  if pre_panel(available):
    steps = {PRE[x][1] for _, x in available if x in PRE}
    if len(steps) != 1:
      raise ValueError("Mixed pre-resume clocks")
    k = steps.pop()
    labels = {name: ("P1", f"PRE-{k:04}-{name}") for name in ORDER[1:]}
    labels[B0] = ("P1", f"E0-N-{k:04}")
    if set(available) != set(labels.values()):
      raise ValueError("Incomplete common point")
    return [
      (labels[a], labels[b]) for a, b in (*((x, B0) for x in ORDER[1:]), *DIRECTIONS)
    ]
  pairs = []
  for a, b in [
    *((x, B0) for x in ORDER[1:]),
    *DIRECTIONS,
    *(
      (x, baseline)
      for x in (*ORDER, REF)
      for baseline in ("H50", "A1", REF)
      if x != baseline
    ),
    ("H50", "A1"),
  ]:
    pairs.append((("P1", a), ("P1", b)))
  for name in (*ROLES, REF):
    pairs.append((("P1", name), ("P0", name)))
  for profile, series in (("P0", (*HISTORY, REF)), ("P1", LEARNING)):
    for name in series:
      pairs.append(((profile, name), (profile, "H50")))
  return [(a, b) for a, b in dict.fromkeys(pairs) if a in available and b in available]


def all_models(run):
  keys = []
  for p, group in [("P1", (*MAIN, *LEARNING)), ("P0", (*ROLES, REF, *HISTORY))]:
    for name in group:
      if all(
        (location(run, p, name, s) / "report/verification.json").is_file()
        for s in ("validation68", "standard")
      ):
        keys.append((p, name))
  return keys


def role_for(name):
  return {"A1": "teacher", "H50": "baseline"}.get(name, "candidate")


def series(keys):
  if pre_panel(keys):
    return
  for profile, idx, names in [
    ("P0", "E0-H", ("H50", *HISTORY, REF)),
    ("P1", "E0-N", ("H50", *LEARNING, B0)),
  ]:
    for k, name in zip(POINTS, names, strict=True):
      if (profile, name) in keys:
        yield idx, k, (profile, name)
  for name in (*ROLES, REF):
    for profile in ("P0", "P1"):
      if (profile, name) in keys:
        yield "E0-P", 512 if name == REF else 0, (profile, name)


def value(x):
  if x is None or x == "":
    return None
  y = float(x)
  return y if np.isfinite(y) else None


def sub(x, y):
  return x - y if x is not None and y is not None else None


def avg(x):
  return float(np.mean(x)) if len(x) else None


def decisions(values, tol):
  x = np.asarray(values)
  result = dict(
    strict_win=int((x < 0).sum()),
    strict_loss=int((x > 0).sum()),
    strict_equal=int((x == 0).sum()),
    tolerance=tol,
  )
  if tol is not None:
    result.update(
      win=int((x < -tol).sum()),
      loss=int((x > tol).sum()),
      tie=int((abs(x) <= tol).sum()),
    )
  return result


@lru_cache(maxsize=64)
def catalog(root):
  manifest = sealed(root / "manifest.json")
  report = root / "report"
  m = sealed(root / "physical.json")
  check(root / "manifest.json", m["manifest"])
  checks = read(report / "verification.json")
  if checks["physical"] != sha(root / "physical.json"):
    raise ValueError(root)
  items = {
    (int(r["id"]), r["controller"], r["hand"]): r
    for r in read_table(report / "tracks.csv")
    if r["scope"] == "official"
  }
  return (
    manifest,
    items,
    {int(r["id"]): r["sha256"] for r in read_table(report / "derived.csv")},
  )


def track(run, key, row):
  root = location(run, *key, "validation68")
  manifest, items, files = catalog(root)
  tag = key[1]
  role = role_for(tag)
  idx = row["id"]
  entry = next(x for x in manifest["rows"] if x["id"] == idx)
  if any(
    row[k] != entry[k]
    for k in ("session", "input_sha256", "samples", "knots", "first_frame")
  ):
    raise ValueError(entry)
  if manifest["models"][role]["name"] != tag:
    raise ValueError(tag)
  hands = [items[idx, tag, h] for h in SIDES[:2]]
  lag = [value(r["delay_ms"]) for r in hands]
  n = row["samples"]
  with np.load(check(root / "report/derived" / f"{idx}.npz", files[idx])) as data:
    errors = data[role + "_err"]
    valid = data[role + "_valid"]
  finite = np.isfinite(errors).all(2)
  ok = finite & valid[:n, None]
  for j, t in enumerate(lag):
    if t is None:
      ok[:, j] = False
    else:
      if int(t) != t or not 0 <= t <= 150:
        raise ValueError(t)
      lo, hi = int(t) // 5, (int(t) + 4) // 5
      ok[:, j] &= valid[lo : lo + n] & valid[hi : hi + n]
      if hands[j]["complete"] == "True":
        np.testing.assert_allclose(
          errors[::4, j].mean(0),
          [float(hands[j][k]) for k in METRICS[:4]],
          rtol=0,
          atol=1e-8,
        )
  return dict(
    error=errors,
    mask=ok,
    official=finite,
    lag=lag,
    complete=hands[0]["complete"] == "True",
    reason=hands[0]["failure"],
  )


def block(a, b, mask):
  """Compute hand counts, dense support, knot sums and equal hand delay."""
  selected = mask[::4]
  ks = selected.sum(0)
  ds = mask.sum(0)

  def sums(x):
    e = np.where(mask[:, :, None], x["error"], 0)
    return e[::4].sum(0), e[:, :, :2].sum(0)

  ac, ad = sums(a)
  bc, bd = sums(b)
  for hand, sl in zip(SIDES, (slice(0, 1), slice(1, 2), slice(0, 2)), strict=True):
    included = [j for j in range(2)[sl] if ks[j]]
    n, d = int(ks[sl].sum()), int(ds[sl].sum())

    def scores(rec, q, w, sl=sl, n=n, d=d, included=included):
      return dict(
        zip(
          METRICS,
          (
            [*(q[sl].sum(0) / n), avg([rec["lag"][j] for j in included])]
            if n
            else [None] * 5
          ),
          strict=True,
        ),
        dense_mm=w[sl, 0].sum() / d if d else None,
        dense_deg=w[sl, 1].sum() / d if d else None,
      )

    yield hand, n, d, len(included), scores(a, ac, ad), scores(b, bc, bd)


def aggregate_tracks(rows, c):
  buckets = defaultdict(list)
  for r in rows:
    buckets[r["first"], r["second"], r["scope"], r["hand"]].append(r)
  for (a, b, scope, hand), items in buckets.items():
    keys = dict(
      first=a,
      second=b,
      scope=scope,
      hand=hand,
      segments=len(items),
      sessions=len({r["session"] for r in items}),
      included=sum(r["frames"] > 0 for r in items),
      failed=sum(not r["both_completed"] for r in items),
      frames=sum(r["frames"] for r in items),
      dense_frames=sum(r["dense_frames"] for r in items),
      possible=sum(r["possible"] for r in items),
      lag_units=sum(r["lag_units"] for r in items),
    )
    keys["coverage"] = keys["frames"] / keys["possible"]
    for k in (*METRICS, "dense_mm", "dense_deg"):
      field = (
        "lag_units"
        if k == "delay_ms"
        else "dense_frames"
        if k.startswith("dense_")
        else "frames"
      )
      valid = [r for r in items if r["delta_" + k] is not None and r[field]]
      weights = [r[field] for r in valid]

      def weighted(side, valid=valid, k=k, weights=weights):
        return (
          np.average([r[side + k] for r in valid], weights=weights) if weights else None
        )

      x, y = weighted("first_"), weighted("second_")
      tol = c["tolerance"].get(k)
      delta = [r["delta_" + k] for r in valid if r["both_completed"]]
      yield dict(
        keys,
        metric=k,
        first_value=x,
        second_value=y,
        delta=sub(x, y),
        denominator=sum(weights),
        denominator_kind=field,
        win_units=len(delta),
        **decisions(delta, tol),
      )


def validation(run, out, keys):
  v = DONOR / "validation68"
  rows = sealed(v / "manifest.json")["rows"]
  c = read(v / "report/thresholds.json")
  records = []
  curves = []
  planned = contrasts(keys)
  for row in rows:
    data = {key: track(run, key, row) for key in keys}
    identity = {k: row[k] for k in ("session", "id", "input_sha256")}
    all_p1 = keys if pre_panel(keys) else [("P1", x) for x in MAIN if ("P1", x) in data]
    masks = {}
    if all_p1:
      masks["all_P1"] = np.all(np.stack([data[j]["mask"] for j in all_p1]), axis=0)
    for profile in ("P0", "P1"):
      group = [
        key
        for key in keys
        if key[0] == profile
        and key[1]
        in (
          "H50",
          REF if profile == "P0" else B0,
          *(HISTORY if profile == "P0" else LEARNING),
        )
      ]
      if group:
        masks[profile] = np.all(np.stack([data[j]["mask"] for j in group]), axis=0)
    for a, b in planned:
      ra, rb = data[a], data[b]
      panels = dict(
        pair=ra["mask"] & rb["mask"], official=ra["official"] & rb["official"]
      )
      if a in all_p1 and b in all_p1:
        panels["all_P1"] = masks["all_P1"]
      for scope, mask in panels.items():
        for h, n, d, u, x, y in block(ra, rb, mask):
          size = row["knots"] * (2 if h == "both" else 1)
          r = dict(
            identity,
            first=label(a),
            second=label(b),
            scope=scope,
            hand=h,
            frames=n,
            dense_frames=d,
            possible=size,
            coverage=n / size,
            lag_units=u,
            both_completed=ra["complete"] and rb["complete"],
            first_failure=ra["reason"],
            second_failure=rb["reason"],
          )
          for k in x:
            r.update(
              {"first_" + k: x[k], "second_" + k: y[k], "delta_" + k: sub(x[k], y[k])}
            )
          records.append(r)
    for experiment, step, key in series(keys):
      r = data[key]
      if experiment == "E0-P":
        related = [data[p, key[1]] for p in ("P0", "P1") if (p, key[1]) in data]
        mask = np.all(np.stack([x["mask"] for x in related]), axis=0)
      else:
        mask = masks[key[0]]
      for view, ok in (("official", r["official"]), ("series_common", mask)):
        for h, n, d, u, x, _ in block(r, r, ok):
          curves.append(
            dict(
              identity,
              experiment=experiment,
              step=step,
              model=label(key),
              scope=view,
              hand=h,
              frames=n,
              dense_frames=d,
              lag_units=u,
              complete=r["complete"],
              **x,
            )
          )
    if len(records) and row["order"] % 10 == 0:
      print("Reduced", row["id"], len(records), flush=True)
  table(out / "validation_tracks.csv", records)
  table(out / "validation_pairs.csv", list(aggregate_tracks(records, c)))
  if pre_panel(keys):
    return
  table(out / "E0_validation_tracks.csv", curves)
  summary = []
  buckets = defaultdict(list)
  for r in curves:
    buckets[r["experiment"], r["step"], r["model"], r["scope"], r["hand"]].append(r)
  for (ex, k, model, scope, h), pool in buckets.items():
    item = dict(
      experiment=ex,
      step=k,
      model=model,
      scope=scope,
      hand=h,
      failed=sum(not r["complete"] for r in pool),
    )
    for metric in (*METRICS, "dense_mm", "dense_deg"):
      field = (
        "lag_units"
        if metric == "delay_ms"
        else "dense_frames"
        if metric.startswith("dense_")
        else "frames"
      )
      take = [r for r in pool if r[metric] is not None]
      item[field] = sum(r[field] for r in take)
      item[metric] = (
        np.average([r[metric] for r in take], weights=[r[field] for r in take])
        if take
        else None
      )
    summary.append(item)
  table(out / "E0_validation.csv", summary)


def case_status(r):
  if r["complete"] != "True":
    return "engineering_interruption"
  if not int(r["admitted"] or 0):
    return "not_received"
  if r["not_settled"] and float(r["not_settled"]) > 0:
    return "unsettled"
  if r["failed"] == "True":
    return "task_failure"
  return "completed"


def standard(run, out, keys):
  cfg = read(DONOR / "standard/thresholds.json")
  old = sealed(DONOR / "standard/manifest.json")
  by = {}
  outcomes = []
  for key in keys:
    root = location(run, *key, "standard")
    manifest = sealed(root / "manifest.json")
    for case, original in zip(manifest["cases"], old["cases"], strict=True):
      for field in ("id", "input_sha256", "windows", "samples", "ticks"):
        if case[field] != original[field]:
          raise ValueError(field)
    if manifest["config_sha256"] != old["config_sha256"]:
      raise ValueError("Threshold changes")
    cases = {
      r["case"]: r
      for r in read_table(root / "report/cases.csv")
      if r["controller"] == key[1]
    }
    matrix = {
      r["case"]: r
      for r in read_table(root / "report/matrix.csv")
      if r["controller"] == key[1]
    }
    if len(cases) != 25:
      raise ValueError(key)
    for idx, r in cases.items():
      row = matrix[idx]
      outcomes.append(
        dict(
          model=label(key),
          case=idx,
          status=case_status(r),
          complete=r["complete"],
          failed=r["failed"],
          accepted=row.get("accepted"),
          dropped=row.get("dropped"),
          task_outcome=row.get("task_outcome"),
          reason=row["reason"],
          sha256=row.get("raw_sha256"),
          input_sha256=row["input_sha256"],
        )
      )
    by[key] = cases
  table(out / "standard_status.csv", outcomes)
  comparisons = []
  results = []
  metrics = (
    "case_sync_mm",
    "case_sync_deg",
    "case_sync50_mm",
    "case_sync50_deg",
    "case_lag_ms",
    "case_aligned_mm",
    "case_aligned_deg",
    "j5",
    "b30",
    "yaw_span_rad",
    "pitch_span_rad",
    "sync_mm",
    "sync_deg",
    "lag_ms",
    "aligned_mm",
    "aligned_deg",
    "angular_lag_ms",
    "angular_aligned_deg",
    "gain_error",
    "fit_residual",
    "jitter_mm",
    "overshoot_mm",
    "turn_j5",
    "held_jitter_mm",
    "speed_std_mm_s",
    "held_bias_mm",
    "settled_ms",
    "not_settled",
    "lateral_rms_mm_s",
    "speed_rms_mm_s",
  )
  for a, b in contrasts(keys):
    pool = []
    for idx, x in by[a].items():
      y = by[b][idx]
      row = dict(
        first=label(a),
        second=label(b),
        case=idx,
        scenario=x["scenario"],
        window=x["window"],
        primary=x["primary"],
        status_first=case_status(x),
        status_second=case_status(y),
        lag_first=x.get("lag_status"),
        lag_second=y.get("lag_status"),
      )
      for k in metrics:
        u, v = value(x.get(k)), value(y.get(k))
        row.update({"first_" + k: u, "second_" + k: v, "delta_" + k: sub(u, v)})
      comparisons.append(row)
      pool.append(row)
    for group in ("ALL", *sorted({r["scenario"] for r in pool})):
      items = [r for r in pool if group == "ALL" or r["scenario"] == group]
      for k in metrics:
        valid = [
          r
          for r in items
          if r["delta_" + k] is not None
          and "engineering_interruption" not in (r["status_first"], r["status_second"])
        ]
        if "lag" in k or "aligned" in k:
          fields = (
            ("case_lag_ms", "case_aligned_mm", "case_aligned_deg")
            if k.startswith("case_")
            else ("angular_lag_ms", "angular_aligned_deg")
            if k.startswith("angular")
            else ("lag_ms", "aligned_mm", "aligned_deg")
          )
          valid = [
            r for r in valid if all(r["delta_" + field] is not None for field in fields)
          ]
        if not valid and group != "ALL":
          continue
        x = avg([r["first_" + k] for r in valid])
        y = avg([r["second_" + k] for r in valid])
        tol = cfg["ties"].get(
          k.removeprefix("case_").removeprefix("angular_").replace("sync50", "sync")
        )
        results.append(
          dict(
            first=label(a),
            second=label(b),
            scenario=group,
            metric=k,
            n=len(valid),
            possible=len(items),
            first_value=x,
            second_value=y,
            delta=sub(x, y),
            cases=" ".join(r["case"] for r in valid),
            **decisions([r["delta_" + k] for r in valid], tol),
          )
        )
  table(out / "standard_cases.csv", comparisons)
  table(out / "standard_pairs.csv", results)
  if pre_panel(keys):
    return
  curves = []
  for ex, k, key in series(keys):
    cohort = (
      [
        j
        for j in keys
        if (
          j[0] == key[0]
          and j[1]
          in (("H50", REF, *HISTORY) if ex == "E0-H" else ("H50", B0, *LEARNING))
        )
      ]
      if ex != "E0-P"
      else [j for j in keys if j[1] == key[1]]
    )
    row = dict(experiment=ex, step=k, model=label(key))
    for metric in metrics[:9]:
      pool = [
        idx
        for idx in by[key]
        if all(value(by[j][idx].get(metric)) is not None for j in cohort)
      ]
      row[metric] = avg([value(by[key][i][metric]) for i in pool])
      row[metric + "_n"] = len(pool)
      if metric == "case_lag_ms":
        row["identifiable_cases"] = " ".join(pool)
    curves.append(row)
  table(out / "E0_standard.csv", curves)
