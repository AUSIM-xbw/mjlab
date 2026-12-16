"""Index local evidence without duplicating the raw datasets or model histories."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
  return json.loads(path.read_text())


def purpose(path):
  keys = {
    "cache": "Teacher supervised Train arrays",
    "demos": "business Train closed-loop Teacher",
    "training": "training records and optimizer snapshots",
    "rollouts": "independent physical replay",
    "models": "model parameters",
    "exports": "static graph and parity checks",
    "scores": "source-time scoring",
    "release": "selected simulation package",
    "snapshots": "implementation snapshot",
    "stimuli": "frozen input inventory",
    "packs": "business Train labels",
    "audit": "verification evidence",
    "logs": "process log",
    "reference": "frozen Validation input or Phase 0 comparison",
  }
  if path.parts[:3] == ("rollouts", "capture", "train"):
    return "Train-only same-visit query and executed Student history"
  return keys.get(path.parts[0], "study protocol or report")


def freeze_inputs(study):
  phase = Path(read(study / "protocol.json")["phase0"])
  target = study / "reference"
  target.mkdir(exist_ok=True)
  shutil.copyfile(phase / "inputs.json", target / "inputs.json")
  for group, records in read(phase / "inputs.json")["cohorts"].items():
    root = target / group
    root.mkdir(exist_ok=True)
    for r in records:
      copy = root / (str(r["id"]) + ".npz")
      if not copy.exists():
        shutil.copyfile(r["input"], copy)
      if digest(copy) != r["sha256"]:
        raise ValueError(copy)
    for name in ("A0", "D"):
      destination = root / name
      if not destination.exists():
        shutil.copytree(phase / "scored" / group / name, destination)


def index(study, final):
  # A transient digest cache avoids re-reading multi-GB immutable evidence
  # while another model completes. Only index waveforms with a completion file.
  cache = study / ".index-cache"
  previous = read(cache) if cache.exists() else {}
  checked = {}
  rows: list[dict] = []
  for path in sorted(study.rglob("*")):
    if not path.is_file() or path.is_symlink():
      continue
    rel = path.relative_to(study)
    key = str(rel)
    if key in ("ARTIFACT_MANIFEST.json", ".index-cache") or path.suffix == ".partial":
      continue
    if (
      rel.parts[0] == "rollouts"
      and path.name == "waveform.npz"
      and not path.with_name("done.json").exists()
    ):
      if final:
        raise ValueError(f"Missing completion receipt for {path}")
      continue
    st = path.stat()
    signature = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    saved = previous.get(key, {})
    val = saved["digest"] if saved.get("identity") == signature else digest(path)
    if path.name == "waveform.npz" and rel.parts[0] == "rollouts":
      if read(path.with_name("done.json"))["sha256"] != val:
        raise ValueError(path)
    checked[key] = dict(identity=signature, digest=val)
    rows.append(
      dict(
        path=key,
        purpose=purpose(rel),
        bytes=st.st_size,
        sha256=val,
        group="/".join(rel.parts[1:4])
        if rel.parts[0] in ("rollouts", "scores")
        else rel.parts[1]
        if len(rel.parts) > 1
        else "study",
      )
    )
  if final:
    if not (study / "release/replay.json").is_file():
      raise ValueError("Complete public endpoint verification first")
    payload = dict(
      selected=read(study / "selection.json")["selected"],
      test=0,
      file_count=len(rows),
      bytes=sum(r["bytes"] for r in rows),
      files=rows,
    )
    (study / "ARTIFACT_MANIFEST.json").write_text(json.dumps(payload, indent=2))
    cache.unlink(missing_ok=True)
  else:
    cache.write_text(json.dumps(checked))
  print("Indexed", len(rows), sum(r["bytes"] for r in rows))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("--final", action="store_true")
  args = parser.parse_args()
  study = args.study.resolve()
  freeze_inputs(study)
  index(study, args.final)
