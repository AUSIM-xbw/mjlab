"""Account for every Train recording, quarantine reason and sampled control tick."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def coverage(root):
  base = root / "freeze"
  plan = read(base / "protocol.json")
  assert all(sha(file) == digest for file, digest in plan["inputs"].items())
  sources = read(base / "sources.json")
  valid = {e["source_sha256"] for group in plan["validation"].values() for e in group}
  assert not any(e["source_sha256"] in valid or e["split"] != "train" for e in sources)
  rejected = {
    r["id"]: r["input_failure"]
    for r in read(root / "prepared/selection.json")
    if "input_failure" in r
  }
  rejected.update({r["id"]: r["error"] for r in read(base / "new_errors.json")})
  rejected.update(
    {k: "pre-existing Teacher rejection" for k in plan["previously_rejected"]}
  )
  all_rows = read(base / "compact_all.json")
  kept = {e["id"]: e for e in all_rows}
  assert len(kept) == len(all_rows)
  ids = {e["id"] for e in sources}
  assert (
    len(ids) == len(sources)
    and ids == kept.keys() | rejected.keys()
    and not kept.keys() & rejected.keys()
  )
  summary = defaultdict(Counter)
  reasons = Counter()
  counts = []
  for e in sources:
    k = e["id"]
    device = e.get("device") or Path(e["source"]).name.split("_")[0]
    group = "new" if k >= 100000 else "fixed"
    r = kept.get(k)
    metrics = Counter(recordings=1, raw_ns=e["source_duration_ns"])
    if r is not None:
      assert r["source_sha256"] == e["source_sha256"]
      metrics.update(accepted=1, accepted_ns=e["source_duration_ns"])
      metrics.update(
        {
          name: r[name]
          for name in ("ticks", "eligible", "contacts", "guarded", "resets", "ik")
        }
      )
      if r["eligible"]:
        metrics.update(supervised_recordings=1)
    else:
      reasons[rejected[k]] += 1
      metrics.update(excluded=1, excluded_ns=e["source_duration_ns"])
    for key in ("all", group, device):
      summary[key].update(metrics)
    counts.append(
      dict(
        id=k,
        device=device,
        group=group,
        source_sha256=e["source_sha256"],
        reason=rejected.get(k),
        **metrics,
      )
    )
  for stats in summary.values():
    for prefix in ("raw", "accepted", "excluded"):
      stats[prefix + "_hours"] = stats[prefix + "_ns"] / 3.6e12
    stats["physics_hours"] = stats["ticks"] / 720000
    stats["supervised_hours"] = stats["eligible"] / 720000
  dump(root / "reports/train_recordings.json", counts)
  report = dict(
    coverage=dict(summary),
    exclusions=dict(reasons),
    fixed_validation=len(plan["validation"]["fixed"]),
    business_validation=len(plan["validation"]["new"]),
    held_source_overlap=0,
    test_read=plan["test_opened"],
    source_manifest=sha(base / "sources.json"),
    compact_manifest=sha(base / "compact_all.json"),
    files=sha(root / "reports/train_recordings.json"),
    legacy_target_mismatch=sum(
      e["target_drift"] for e in all_rows if "action_ticks" in e
    ),
    unmatched_reference_nodes=sum(e.get("unmatched", 0) for e in all_rows),
    different_control_periods=sum(e.get("wrong_period", 0) for e in all_rows),
  )
  for key, breaks in [
    ("v_hist", [0, 0.1, 0.5, 1, 2, 4, 6]),
    ("a_hist", [0, 1, 5, 10, 20, 40, 60]),
  ]:
    report[key] = dict(
      lower_bounds=breaks, counts=np.sum([r[key] for r in all_rows], axis=0).tolist()
    )
  dump(root / "reports/coverage.json", report)
  print(dict(summary["all"]), reasons)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  coverage(p.parse_args().root)
