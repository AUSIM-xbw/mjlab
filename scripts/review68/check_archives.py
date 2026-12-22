"""Optional forensic comparison with a frozen local archive or repeat run."""

import argparse
from pathlib import Path

import numpy as np

from .shared import ROLES, check, names, read, sealed, sha, table, wave_path


def compare(x, home, repeat, dest, *, references_only=False):
  m = sealed(x / "manifest.json")
  if repeat:
    other = sealed(home / "manifest.json")
    if m["contract"] != other["contract"]:
      raise ValueError("Different waves contract")
  items = []
  for role, name in zip(ROLES, names(m), strict=True):
    if references_only and role == "candidate":
      continue
    folder = home / (
      "mz2603_teacher_a1_union_20261215/validation68/A1/Teacher"
      if role == "teacher"
      else "mz2603_buffer68_20261214/policies/" + name
    )
    if repeat:
      folder = home / "waves" / role
    for row in m["rows"]:
      p = folder / f"{row['id']}.npz"
      prev = read(p.with_suffix(".json"))
      if (
        prev["input_sha256"] != row["input_sha256"]
        or prev["model_sha256"] != m["models"][role]["sha256"]
      ):
        raise ValueError("Unpaired archive")
      check(p, prev["sha256"])
      w = wave_path(x / "waves", role, row)
      entry = dict(
        id=row["id"],
        session=row["session"],
        controller=name,
        old=prev["sha256"],
        new=sha(w),
      )
      with np.load(p) as a, np.load(w) as b:
        for key in [
          "body_state",
          "receipt",
          "raw_acceleration",
          "contact",
          "waist_effort_nm",
        ]:
          delta = abs(a[key] - b[key]).reshape(len(b[key]), -1)
          diff = delta.max(1)
          first = np.flatnonzero(diff > 0)
          entry[key + "_max"] = float(diff.max())
          if len(first):
            i = first[0]
            entry[key + "_first_ms"] = int(i) * 5
            entry[key + "_first_abs"] = float(diff[i])
            entry[key + "_first_column"] = int(delta[i].argmax())
            if key == "body_state":
              entry["contact_at_first"] = float(b["contact"][max(0, i - 1)])
              entry["penetration_50ms_max"] = float(
                b["contact"][max(0, i - 10) : max(1, i)].max()
              )
          if key == "body_state":
            delta = np.linalg.norm(
              (a[key][:, 38:52] - b[key][:, 38:52]).reshape(-1, 2, 7)[:, :, :3], axis=2
            )
            entry["wrist_xyz_max_mm"] = float(delta.max()) * 1000
            entry["first_over_1um_ms"] = next(
              (int(i) * 5 for i in np.flatnonzero(delta.max(1) > 1e-6)), None
            )
      items.append(entry)
  table(dest, items)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("run", type=Path)
  p.add_argument("archive", type=Path)
  p.add_argument("dest", type=Path)
  p.add_argument("--repeat", action="store_true")
  p.add_argument("--references-only", action="store_true")
  args = p.parse_args()
  compare(
    args.run, args.archive, args.repeat, args.dest, references_only=args.references_only
  )
