"""Short, new P1 closed loops and a causal timing witness around a known Y reversal."""

import sys
from pathlib import Path

from .common import DT, MODELS, SOURCE, episode, load, read, save, table, wavepath
from .runtime import batch, configure, identify


def run(dest):
  configure()
  proof = identify()
  save(dest / "dependencies.json", proof)
  p = SOURCE / "standard"
  base = next(x for x in read(p / "manifest.json")["cases"] if x["id"] == "S05_1.25Hz")
  c = dict(base, suite="B2", ticks=500)
  ep = episode(p, c)
  data = []
  for model in MODELS:
    runtime = batch(p, dest, model, [c], "timing", True)
    save(dest / (model + "-runtime.json"), runtime)
    w = load(wavepath(dest, model, c))
    for i, t in enumerate(w["decision_ns"]):
      r = w["reference_ns"][i]
      data.append(
        dict(
          model=model,
          tick=i,
          source_ns=ep.stamp_ns[i],
          arrival_ns=ep.available_ns[i],
          decision_ns=t,
          target_y_m=ep.poses[i, 0, 1],
          measured_y_m=w["body_state"][i, 39],
          feedback_ns=t,
          execution_endpoint_ns=t + DT,
          post_fk_ns=t + DT,
          post_y_m=w["body_state"][i + 1, 39],
          preview_count=w["preview_count"][i],
          bypass=w["bypass"][i],
          outer_reason=w["outer_reason"][i],
          playback_ns=w["playback_ns"][i] if model == "A1" else None,
          native_status=w["status"][i, 0] if model == "A1" else w["host"][i, 1],
          **{f"reference_{j}_ns": s for j, s in enumerate(r)},
        )
      )
    print(model, w["reference_ns"][440], flush=True)
  table(dest / "clock.csv", data)
  save(
    dest / "verified.json",
    dict(controllers=MODELS, steps=500, reversal_tick=440, source=c["input_sha256"]),
  )


if __name__ == "__main__":
  run(Path(sys.argv[1]))
