"""A separate schema: no synthetic file is a measured training recording."""

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS
from mjlab.tasks.mz2603_distillation.dataset import Episode

SOURCE = "synthetic_mz2603_standard_v1"


def load_synthetic(path):
  with np.load(path, allow_pickle=False) as f:
    if str(f["source"]) != SOURCE:
      raise ValueError("Unknown synthetic source")
    t, p, q, v = (f[k] for k in ("stamp_ns", "poses", "q0", "v0"))
    if not (
      len(t) > 1
      and p.shape == (len(t), 3, 7)
      and np.array_equal(t, np.arange(len(t)) * CONTROL_NS)
      and np.array_equal(t, f["available_ns"])
      and q.shape == v.shape == (19,)
      and np.isfinite(q).all()
      and np.all(v == 0)
      and np.isfinite(p).all()
      and np.allclose(np.linalg.norm(p[:, :, 3:], axis=-1), 1)
    ):
      raise ValueError("Invalid synthetic time, target or reset")
    return Episode(
      SOURCE,
      1_000_000_000,
      0,
      SOURCE,
      t,
      t.copy(),
      p,
      q,
      v,
      None,
      initial_state_source=SOURCE,
    )
