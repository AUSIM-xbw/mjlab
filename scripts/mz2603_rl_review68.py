"""Reproducible physical Validation68 review. No training or Test paths."""

import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

from review68.shared import HERE, read, save, sha


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "stage", choices=["all", "replay", "analyze", "report", "verify", "preview"]
  )
  p.add_argument("run", type=Path)
  p.add_argument("--teacher", choices=["A1", "A0"], default="A1")
  root = Path(os.environ["MZ2603_H50_ROOT"])
  p.add_argument("--baseline", default=f"H50={root}/release/selected.pt")
  p.add_argument("--candidate", help="NAME=/path/to/actor.pt")
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--fresh", action="store_true")
  mode.add_argument("--reuse-references", type=Path, metavar="PREVIOUS_RUN")
  p.add_argument("--id", type=int, help="Isolate one trajectory in a new analysis")
  p.add_argument("--config", type=Path)
  p.add_argument("--out", type=Path, help="New or existing derived review directory")
  args = p.parse_args()
  run = args.run.resolve()
  out = (args.out or run / "report").resolve()
  stage = args.stage
  if stage == "preview":
    if not args.out:
      p.error("Specify --out NEW_PREVIEW_DIR")
    import_module("review68.report").build(run, run / "report", out, True)
    print((out / "index.html").as_uri())
    return
  if args.id and (stage != "analyze" or not args.out):
    p.error("Use analyze --id ID --out NEW_REPORT")
  if stage in ("all", "replay"):
    if not args.candidate:
      p.error("Specify --candidate NAME=CHECKPOINT")
    if args.reuse_references:
      args.reuse_references = args.reuse_references.resolve()
    if run.exists():
      p.error("Use a new RUN. Existing runs are immutable.")
    import_module("review68.replay").replay(run, args)
  if stage in ("all", "analyze"):
    if out.exists():
      p.error("Use --out NEW_REPORT for a separate analysis")
    out.mkdir(parents=True)
    cfg = args.config or HERE / "thresholds.json"
    save(out / "thresholds.json", read(cfg))
    save(
      out / "analysis.json",
      dict(
        config=sha(out / "thresholds.json"),
        id=args.id,
        manifest=sha(run / "manifest.json"),
        argv=sys.argv[1:],
      ),
    )
    import_module("review68.analysis").analyze(run, out, args.id)
  if stage in ("all", "report"):
    import_module("review68.report").report(run, out)
  if stage in ("all", "verify"):
    import_module("review68.verify").verify(run, out)


if __name__ == "__main__":
  main()
