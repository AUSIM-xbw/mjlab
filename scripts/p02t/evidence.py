"""Compact diagnostics computed from the verified training and visit ledgers."""

import shutil
from collections import defaultdict
from itertools import combinations
from statistics import mean

from benchmark_v1.common import checked, rows, save, table
from p02.base import OUT as DATA

from .core import BC, ENDS, ORDER, OUT
from .engine import PARTS
from .report import global_deltas, tracks

TR = OUT / "train"
LIVE = OUT / "online"


def inputs():
  hashes = {s[66:]: s[:64] for s in (DATA / "SHA256SUMS").read_text().splitlines()}
  dest = OUT / "data/prior"
  dest.mkdir(exist_ok=True)
  fields = ["coverage/native-B0" + str(k) + "-actions.csv.gz" for k in range(1, 5)]
  for p in [
    *fields,
    "pairs/C6.csv.gz",
    "recovery/phase_summary.csv",
    "manifests/history.csv.gz",
    "recovery/severity.json",
  ]:
    shutil.copy2(checked(DATA / p, hashes[p]), dest)
  # The four native tables are cumulative snapshots. Only B04 spans the full pool.
  data = [r for r in rows(DATA / fields[-1]) if r["field"] == "raw"]
  keys = {}
  for kind in ("all", "compressed"):
    selected = [r for r in data if r["stratum"] == kind]
    keys[kind] = dict(
      axes=sum(int(r["n"]) for r in selected),
      label_sq=sum(int(r["n"]) * float(r["rms"]) ** 2 for r in selected),
    )
  assert keys["all"]["axes"] == 109078972 * 16
  keys["fractions"] = {k: keys["compressed"][k] / keys["all"][k] for k in keys["all"]}
  strict = rows(dest / "C6.csv.gz")
  keys["C6"] = dict(
    families=len(strict),
    visible_with_fixed_history=sum(int(r["pure_visible"]) > 0 for r in strict),
  )
  save(dest / "raw.json", keys)
  print(keys)


def gradient():
  result = []
  for file in sorted((TR / "gradients").glob("*.csv")):
    groups = defaultdict(list)
    for r in rows(file):
      groups[r["part"]].append(r)
    for part, records in groups.items():
      cosine = [float(r["cosine"]) for r in records if r["cosine"]]
      result.append(
        dict(
          endpoint=records[0]["endpoint"],
          probe=records[0]["probe"],
          part=part,
          batches=len(records),
          draws=sum(int(r["n"]) for r in records),
          **{
            k: mean(float(r[k]) for r in records)
            for k in ("L0", "geometry", "loss", "norm", "rest", "total")
          },
          cosine=mean(cosine) if cosine else None,
          cosine_n=len(cosine),
          **{
            k + "_rate": mean(r[k] == "True" for r in records)
            for k in ("clip", "part_over_one", "rest_over_one")
          },
        )
      )
  table(TR / "gradient-summary.csv", result)


def segments():
  results = []
  for g in ORDER:
    a = rows(TR / f"{g}-blocks.csv.gz")
    for label, lo, hi in [
      ("BC", 0, BC),
      ("DA", BC, ENDS[0]),
      ("DA", ENDS[0], ENDS[1]),
      ("BCplus", BC, ENDS[0]),
      ("BCplus", ENDS[0], ENDS[1]),
    ]:
      rec = [r for r in a if r["arm"] == label and lo < int(r["step"]) <= hi]
      assert sum(int(r["step"]) - int(r["start"]) + 1 for r in rec) == hi - lo
      total = 0
      for k in PARTS:
        action = sum(
          float(r[k + "_action_share"]) * (int(r["step"]) - int(r["start"]) + 1)
          for r in rec
        ) / (hi - lo)
        geo = sum(
          float(r[k + "_geom_share"]) * (int(r["step"]) - int(r["start"]) + 1)
          for r in rec
        ) / (hi - lo)
        n = sum(int(r[k]) for r in rec)
        den = sum(
          float(r["total"]) * (int(r["step"]) - int(r["start"]) + 1) for r in rec
        ) / (hi - lo)
        results.append(
          dict(
            group=g,
            arm=label,
            first=lo + 1,
            end=hi,
            source=k,
            draws=n,
            fraction=n / (2048 * (hi - lo)),
            action=action,
            geometry=geo,
            loss_share=(action + geo) / den,
            mean_L1=den,
            clipped_fraction=sum(int(r["clipped"]) for r in rec) / (hi - lo),
          )
        )
        total += n
      assert total == 2048 * (hi - lo)
  table(TR / "contribution.csv", results)


def visits():
  pairing = []
  for r in (1, 2):
    by_group = {g: rows(LIVE / f"{g}-r{r}.csv") for g in ORDER}
    for x, y in combinations(ORDER, 2):
      a, b = by_group[x], by_group[y]
      matched = sum(
        all(i[k] == j[k] for k in ("id", "input_sha256", "q0_digest"))
        for i, j in zip(a, b, strict=True)
      )
      assert matched == 360 and a[0]["frozen"] != b[0]["frozen"]
      pairing.append(
        dict(
          round=r,
          x=x,
          y=y,
          matched=matched,
          same_trace=sum(i["sha256"] == j["sha256"] for i, j in zip(a, b, strict=True)),
          empty_both=sum(
            i["valid"] == j["valid"] == "0" for i, j in zip(a, b, strict=True)
          ),
        )
      )
  table(LIVE / "shared-starts.csv", pairing)
  out = []
  for g in ORDER:
    matched = rows(LIVE / g / "paired180.csv.gz")
    for h in ("left", "right"):
      a = {r["id"]: r for r in matched if r["hand"] == h and r["round"] == "1"}
      b = {r["id"]: r for r in matched if r["hand"] == h and r["round"] == "2"}
      assert len(a) == 180 and a.keys() == b.keys()
      for field in (
        "common_mm",
        "common_deg",
        "common_axis_rmse",
        "common_applied_rms",
        "common_late_mm",
        "common_late_deg",
      ):
        valid = [uid for uid in a if a[uid][field] and b[uid][field]]
        if valid:
          delta = [float(b[i][field]) - float(a[i][field]) for i in valid]
          out.append(
            dict(
              group=g,
              hand=h,
              metric=field,
              planned=len(a),
              joint=len(valid),
              lost=len(a) - len(valid),
              R1=mean(float(a[i][field]) for i in valid),
              R2=mean(float(b[i][field]) for i in valid),
              paired_delta=mean(delta),
              lower=sum(k < 0 for k in delta),
              higher=sum(k > 0 for k in delta),
            )
          )
  table(LIVE / "paired180-summary.csv", out)


if __name__ == "__main__":
  inputs()
  gradient()
  segments()
  visits()
  print("SEGMENTS", len(tracks()), "VALIDATION", len(global_deltas()))
