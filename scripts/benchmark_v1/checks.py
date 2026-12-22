"""Fresh physical protocol checks, without reading any previous replay."""

import os
from pathlib import Path

import numpy as np

from .common import DT, MODELS, SOURCE, load, read, save, sha, wavepath
from .runtime import Geometry, batch, configure


def exercise(dest):
  configure()
  g = Geometry()
  t = np.r_[np.arange(110), np.arange(124, 210)] * DT
  p = np.tile(g.home, (len(t), 1, 1))
  p[:, 0, 0] += np.arange(len(t)) * 0.00029
  p[20, 0, 0] = p[19, 0, 0] + 0.0225
  p[30, 0, 0] = p[29, 0, 0] + 0.022501
  p[40, 0, 0] = p[39, 0, 0] + 0.022499
  p[50, 0, 3:] = 0
  f = dest / "stream.npz"
  f.parent.mkdir(parents=True, exist_ok=True)
  np.savez(f, stamp_ns=t, available_ns=t, poses=p, q0=g.neutral, v0=g.zero)
  cases = [
    dict(id="stream", suite="probe", input=str(f), input_sha256=sha(f), ticks=234)
  ]
  for c in read(SOURCE / "standard/manifest.json")["cases"]:
    if c["id"] in ("S08_100mm", "S08_60mm", "S05_1.25Hz"):
      cases.append(
        dict(
          c,
          input=str(SOURCE / "standard" / c["input"]),
          suite="probe",
          ticks=70 if c["id"].startswith("S08") else c["ticks"],
        )
      )
  results = []
  for model in MODELS:
    batch(dest, dest, model, cases, "gate-test", True)
    for c in cases:
      w = load(wavepath(dest, model, c))
      b = w["bypass"]
      np.testing.assert_allclose(w["receipt"][b, 0], w["pre"][b, 0], atol=1e-9)
      assert not w["receipt"][b][:, [1, 3]].any()
      if c["id"] == "stream":
        assert list(w["outer_reason"][[20, 30, 40, 50]]) == [0, 2, 0, 1]
        assert not b[0] and b[114:124].all() and not b[124:128].any()
      ix = w["period_ns"] == DT
      q, v, _, acc = w["receipt"].transpose(1, 0, 2)
      u, z = w["effective_start"].transpose(1, 0, 2)
      dv = abs(v - z - 0.005 * acc)[ix].max(initial=0)
      dq = abs(q - u - 0.0025 * (v + z))[ix].max(initial=0)
      res = dict(
        model=model,
        id=c["id"],
        steps=len(b),
        admitted=int(w["admitted"].sum()),
        bypass=int(b.sum()),
        first=bool(w["admitted"][0]),
        max_dq=dq,
        max_dv=dv,
      )
      print(res, flush=True)
      assert max(dv, dq) < 1.0e-6
      results.append(res)
  save(dest / "test.json", results)


if __name__ == "__main__":
  exercise(Path(os.environ["RUN"]) / "verification/stream")
