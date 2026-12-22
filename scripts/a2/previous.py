"""Recompute direct teacher contrasts on the original common support without replacing P0/P1 tables."""

import os
from functools import lru_cache
from pathlib import Path

from review68.shared import read, read_table, sealed, sha, table
from t03 import pairs

Z = Path(os.environ["Z"])
NEW = ("P2", "A2")
T03 = Path(os.environ["T03"])
SITES = {k: Path(os.environ[k]) for k in ("T03", "T04", "T05", "T06")}
SITES["T04-Supplement"] = Path(os.environ["T04_SUPPLEMENT"])
lookup = pairs.location
roles = pairs.role_for


def location(root, physics, name, suite):
  if physics == "P2":
    return Z / suite / "paired"
  if physics == "P0" or root == T03:
    return lookup(T03, physics, name, suite)
  for base in [root, SITES["T04"], SITES["T05"]]:
    p = base / "replay" / name / suite
    if (p / "report/verification.json").exists():
      return p
  raise FileNotFoundError((root, name, suite))


def selected(root, kind):
  if root == pairs.DONOR:
    return [("P0", s) for s in ("A1", "H50", pairs.REF)]
  raw = read_table(root / "tables/core" / (kind + "_pairs.csv"))
  names = {r["first"] for r in raw if r["second"] == "P1/A1"}
  if root == T03:
    names.add("P1/A1")
  return [
    ("P1", pairs.REF if k == "P1/T02-0512" else k.split("/")[1]) for k in sorted(names)
  ]


@lru_cache(maxsize=68)
def teacher(idx):
  return pairs.track(Z, NEW, by_id[idx])


def run(tag, root):
  keys = selected(root, "validation")
  assert keys == selected(root, "standard") and keys
  out = Z / "references/legacy" / tag
  out.mkdir(exist_ok=True, parents=True)
  index = []
  for key in [*keys, NEW]:
    for suite in ["validation68", "standard"]:
      p = location(root, *key, suite)
      index.append(
        dict(
          model=pairs.label(key),
          suite=suite,
          path=p,
          manifest=sha(p / "manifest.json"),
          verification=sha(p / "report/verification.json"),
        )
      )
  table(out / "sources.csv", index)
  pairs.standard(root, out, [*keys, NEW])
  tracks = []
  for key in keys:
    for idx, row in by_id.items():
      a = pairs.track(root, key, row)
      b = teacher(idx)
      for scope, mask in [
        ("pair", a["mask"] & b["mask"]),
        ("official", a["official"] & b["official"]),
      ]:
        for h, n, d, u, x, y in pairs.block(a, b, mask):
          size = row["knots"] * (2 if h == "both" else 1)
          r = dict(
            session=row["session"],
            id=idx,
            input_sha256=row["input_sha256"],
            first=pairs.label(key),
            second="P2/A2",
            scope=scope,
            hand=h,
            frames=n,
            dense_frames=d,
            possible=size,
            coverage=n / size,
            lag_units=u,
            both_completed=a["complete"] and b["complete"],
            first_failure=a["reason"],
            second_failure=b["reason"],
          )
          for k in x:
            r.update(
              {
                "first_" + k: x[k],
                "second_" + k: y[k],
                "delta_" + k: pairs.sub(x[k], y[k]),
              }
            )
          tracks.append(r)
    print(tag, key, len(tracks))
  assert len(tracks) == 68 * 6 * len(keys)
  table(out / "validation_tracks.csv", tracks)
  table(out / "validation_pairs.csv", list(pairs.aggregate_tracks(tracks, thresholds)))


if __name__ == "__main__":
  by_id = {
    row["id"]: row for row in sealed(pairs.DONOR / "validation68/manifest.json")["rows"]
  }
  thresholds = read(pairs.DONOR / "validation68/report/thresholds.json")
  pairs.location = location
  pairs.role_for = lambda tag: "teacher" if tag == "A2" else roles(tag)
  pairs.pre_panel = lambda _: True
  pairs.contrasts = lambda keys: [(k, NEW) for k in keys if k != NEW]
  for label, folder in [("T02", pairs.DONOR), *SITES.items()]:
    run(label, folder)
