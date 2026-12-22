"""Package lightweight analysis only. Read every member back and check digests."""

import hashlib
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_v1.common import read, rows, save, sha

from .core import OUT, SSD, TT, VD

PROV = OUT / "provenance"
SRC = TT / "source"
PACKAGE = "MZ2603-P02-Training-A2-P2-Analysis.zip"


def git(*args):
  return subprocess.check_output(["git", *args], text=True).strip()


def copy(p, dest):
  dest.mkdir(exist_ok=True, parents=True)
  shutil.copy2(p, dest / p.name)


def provenance():
  head = git("rev-parse", "HEAD")
  base = (SRC / "base").read_text().strip()
  branch = git("branch", "--show-current")
  (PROV / "changes.patch").write_bytes(
    subprocess.check_output(["git", "diff", "--binary", base, head])
  )
  (PROV / "commits.txt").write_text(
    git("log", "--format=fuller", base + ".." + head) + "\n"
  )
  for pattern in ("*.sh", "commands.log", "exit.log"):
    for p in TT.glob(pattern):
      copy(p, PROV / "commands")
  for p in SRC.iterdir():
    if p.is_file():
      copy(p, PROV / "source")
  for p in (TT / "checks").iterdir():
    if p.suffix in (".log", ".json", ".sh"):
      copy(p, PROV / "checks")
  for p in (TT / "logs").glob("*.log"):
    if p.stem not in ("web", "delivery") and p.stat().st_size < 5000000:
      copy(p, PROV / "logs")
  for p in (VD / "review/provenance").iterdir():
    if p.suffix in (".json", ".csv"):
      copy(p, PROV / "validation")
  for p in ("limits_probe.json", "student_limits.csv"):
    copy(VD / "review/provenance" / p, OUT / "preflight")
  copy(Path(__file__).with_name("README.md"), PROV)
  copy(VD / "fixed.npy", OUT / "val")
  con = read(OUT / "preflight/contract.json")
  data = read(OUT / "preflight/train-audit.json")
  valid = read(OUT / "preflight/val-audit.json")
  rec = read(OUT / "preflight/order-audit.json")
  gates = read(OUT / "preflight/ready.json")
  first = read(OUT / "preflight/B-8192.json")
  assert sha(OUT / "preflight/formal.json") == gates["formal"]
  assert sha(SSD / "plans/quotas.npz") == read(OUT / "preflight/orders.json")["quotas"]
  assert all(
    m["restore_bitwise"] and m["independent"] and m["rng_unchanged"]
    for m in gates["resume"]
  )
  lines = [s.split() for s in (TT / "exit.log").read_text().splitlines() if s]
  errors = [
    dict(time=t, job=label, rc=int(status), seconds=int(seconds))
    for t, label, status, seconds in lines
    if int(status)
  ]
  train = [row for g in "ABCD" for row in rows(OUT / "train" / (g + "-blocks.csv.gz"))]
  start = (
    int((SRC / "started").read_text())
    if (SRC / "started").exists()
    else int(
      datetime.fromisoformat(
        (SRC / "start.log").read_text().splitlines()[0]
      ).timestamp()
    )
  )
  now = time.time()
  review = read(PROV / "execution.json")
  grids = {
    s: read(OUT / "benchmark" / (s + "-lag-recheck.json")) for s in ("quick", "full")
  }
  assert (
    sum(sum(x["statuses"].values()) for x in grids.values())
    == 32 * review["benchmark"]["endpoints"]
  )
  review.update(
    root=TT,
    cache=SSD,
    review=OUT,
    base=base,
    commit=head,
    branch=branch,
    completed_before_zip=datetime.fromtimestamp(now).astimezone().isoformat(),
    elapsed_s=int(now - start),
    inputs={
      k: os.environ[k]
      for k in (
        "TW",
        "P02",
        "PB",
        "P01",
        "Z",
        "BENCH",
        "W",
        "PYTHONPATH",
        "MZ2603_PHYSICS",
      )
    },
    expected=dict(
      bc=4,
      branches=8,
      updates=1179648,
      draws=2415919104,
      online=2880,
      main=11520000,
      endpoints=40,
      quick=28,
      full=12,
      calibration=320,
      dev=2392,
      student_replays=2712,
    ),
    data=data,
    validation=valid,
    counts=rows(OUT / "data/train-counts.csv"),
    val_counts=rows(OUT / "data/val-counts.csv"),
    exact_gates=[m["arch"] for m in gates["resume"]],
    configuration=gates["formal"],
    orders=rec,
    first_endpoint=first,
    runtime=dict(
      frames=sha(TT / "build/frames.so"),
      native=con["executor"],
      student=con["student"],
      trace=con["trace_count"],
      same=con["identical"],
    ),
    resources=dict(
      data_free=shutil.disk_usage(TT).free,
      ssd_free=shutil.disk_usage(SSD).free,
      training_ssd_min=min(int(x["disk_free"]) for x in train),
      training_peak_kib=max(int(x["peak_kib"]) for x in train),
      training_peak_gpu_bytes=max(int(x["gpu_bytes"]) for x in train),
      observed_training_and_wait_seconds=sum(
        float(x["wait_s"]) + float(x["train_s"]) for x in train
      ),
    ),
    command_failures=errors,
    calibration_recheck=grids,
    missing_metrics=dict(unified_lag_M2_M3_M4=review["benchmark"]["tau_na"]),
    comparisons=read(OUT / "contrasts/counts.json"),
    clips=len(rows(OUT / "clips/index.csv")),
    notes=(SRC / "exceptions.txt").read_text().splitlines(),
    incomplete=[],
    simulation_only=True,
    seed=42,
  )
  save(OUT / "verification.json", review)


def archive():
  files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
  manifest = {str(p.relative_to(OUT)): sha(p) for p in files}
  assert not any(
    p.suffix in (".pt", ".zip", ".so", ".bin", ".stl", ".STL", ".tar") for p in files
  )
  assert not any(p.is_symlink() for p in files)
  index = OUT / "SHA256SUMS"
  index.write_text("".join(f"{h}  {k}\n" for k, h in manifest.items()))
  dest = Path(os.environ["OUTBOX"]) / TT.name
  dest.mkdir(parents=True, exist_ok=True)
  target = dest / PACKAGE
  tmp = target.with_suffix(".zip.tmp")
  with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
    for p in [*files, index]:
      z.write(p, str(p.relative_to(OUT)))
  with ZipFile(tmp) as z:
    recorded = {s[66:]: s[:64] for s in z.read("SHA256SUMS").decode().splitlines()}
    assert manifest == recorded and len(z.namelist()) == len(recorded) + 1
    for k, h in recorded.items():
      with z.open(k) as stream:
        check = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
          check.update(chunk)
        assert check.hexdigest() == h
  digest = sha(tmp)
  if target.exists() and sha(target) != digest:
    raise FileExistsError(target)
  tmp.replace(target)
  (dest / (PACKAGE + ".sha256")).write_text(f"{digest}  {PACKAGE}\n")
  info = dict(
    file=target,
    bytes=target.stat().st_size,
    files=len(manifest),
    sha256=digest,
    verified=True,
    finished=datetime.now().astimezone().isoformat(),
  )
  save(TT / "package.json", info)
  print(info)


if __name__ == "__main__":
  if "zip-only" not in sys.argv:
    provenance()
  archive()
