"""Independent checks of stored updates, masks, Train identifiers and weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import Layout
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.packed import compress
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import schedule, verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def check_log(file, expected_sha, steps, rate, warmup, floor):
  assert sha(file) == expected_sha
  result = []
  rates = schedule(steps, rate, warmup, floor)
  keys = (
    "loss",
    "action",
    "mae_rad_s2",
    "gradient_norm",
    "parameter_step",
    "supervised_axes",
  )
  with file.open() as stream:
    for i, line in enumerate(stream):
      entry = json.loads(line)
      assert (entry["step"], entry["index_row"], entry["lr"]) == (
        i + 1,
        i,
        float(rates[i]),
      )
      assert np.isfinite(list(entry.values())).all()
      assert entry["parameter_step"] > 0 and entry["supervised_axes"] > 0
      result.append([entry[key] for key in keys])
  assert len(result) == steps
  obs = np.array(result)
  summary = {}
  for tag, values in (("first_128", obs[:128]), ("last_128", obs[-128:])):
    summary[tag] = dict(zip(keys, values.mean(0).tolist(), strict=True))
  return dict(
    log_sha256=expected_sha,
    updates=steps,
    clip_fraction=float((obs[:, 3] > 1).mean()),
    **summary,
  )


def check_model(path, digest, updates):
  assert sha(path) == digest
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  assert ckpt["step"] == updates
  state = ckpt["model"]
  opt = ckpt["optimizer"]["state"]
  stats = ckpt["stats"]
  assert len(opt) == len(state)
  for x in list(state.values()) + list(stats.values()):
    assert torch.isfinite(x).all()
  assert all((x > 0).all() for k, x in stats.items() if "scale" in k)
  for record in opt.values():
    assert int(record["step"]) == updates
    for name in ("exp_avg", "exp_avg_sq"):
      assert torch.isfinite(record[name]).all()
  policy = [v for k, v in state.items() if k.startswith("policy.")]
  params = sum(p.numel() for p in policy)
  assert params == Layout(**ckpt["layout"]).size
  return dict(
    path=path.name,
    sha256=digest,
    policy_parameters=params,
    step=updates,
    policy_norm=float(torch.stack([x.norm() for x in policy]).norm()),
    optimizer_tensors=len(opt),
    normalizers=sorted(stats),
  )


class Audit:
  def __init__(self, root, stage):
    self.root = root
    self.stage = stage
    self.shards = {}
    self.lookup = {}
    for file in sorted((root / "freeze").glob("compact_*.json")):
      if file.stem in ("compact_pending", "compact_probe"):
        continue
      rows = read(file)
      verify(rows, root)
      self.lookup[sha(file)] = rows
      self.shards.update({e["compact_sha256"]: e for e in rows})
    self.original = {
      e["cache_sha256"]: e for e in read(root / "freeze/cache_first.json")
    }
    self.valid = {}
    self.checked_indices = {}

  def masks(self, row):
    digest = row["cache_sha256"]
    if digest in self.valid:
      return self.valid[digest]
    visit = row.get("dagger", False)
    folder = self.stage / Path(row["pack"]).parent.parent.name if visit else self.stage
    file = folder / f"{row['id']}.npy"
    if file.is_file() and "compact_sha256" in row:
      assert sha(file) == row["compact_sha256"]
      matrix = np.load(file)
    else:
      assert sha(row["file"]) == digest
      matrix = compress(np.load(row["file"]))
    assert len(matrix) == row["ticks"]
    valid = (matrix[:, 568:570] != 0).any(1) & (matrix[:, 565] == 0)
    sequence = (
      (matrix[:, 568:570] == 255).all(1)
      & (matrix[:, 564] == 0)
      & valid
      & (abs(matrix[:, 70:118]).max(1) < 12)
    )
    assert int(valid.sum()) == row["eligible"]
    self.valid[digest] = (valid, sequence)
    return valid, sequence

  def samples(self, folder, config):
    sample = config["sampling"]
    paired = folder.parent.name == "screen"
    base = folder.parent if paired else folder
    file = base / "indices.npy"
    report = base / "training_exposure.json"
    digest = sample.get("sha256", sample.get("indices"))
    assert sha(file) == digest and sha(report) == sample.get(
      "exposure", sample.get("exposure_sha256")
    )
    if digest in self.checked_indices:
      return self.checked_indices[digest]
    indices = np.load(file, mmap_mode="r")
    assert indices.shape == (
      config["optimizer"]["updates"],
      config["optimizer"]["batch_size"],
    )
    exposure = read(report)
    n = sum(e["ticks"] for e in exposure)
    hits = np.zeros(n, np.int32)
    assert indices.min() >= 0 and indices.max() < n
    for chunk in range(0, len(indices), 2048):
      np.add.at(hits, indices[chunk : chunk + 2048].reshape(-1), 1)
    expected = self.lookup[config["manifest"]] if "manifest" in config else None
    if expected is not None:
      assert len(expected) == len(exposure)
    start = 0
    groups = {}
    filters = {}
    for name, value in config.get("near_reference", {}).items():
      mask = folder / (name + "_eligible.npy")
      assert sha(mask) == value
      filters[name] = np.load(mask)
    starts = {}
    for j, e in enumerate(exposure):
      if paired:
        row = self.original[e["sha256"]]
      else:
        row = self.shards[e.get("compact_sha256", e.get("sha256"))]
        assert row["source_sha256"] == e["source_sha256"]
      assert e["id"] == row["id"] and e["start"] == start
      if expected is not None:
        assert row == expected[j]
      counts = hits[start : start + e["ticks"]]
      start += e["ticks"]
      valid, _ = self.masks(row)
      if e.get("group") in filters:
        group_name = e["group"]
        idx = starts.setdefault(group_name, e["start"])
        active = filters[group_name][e["start"] - idx : start - idx]
        # Independent per-record reconstruction, including shortened prefixes.
        matrix_path = self.stage / group_name / f"{e['id']}.npy"
        a = (
          np.load(matrix_path)
          if matrix_path.exists()
          else compress(np.load(row["file"]))
        )
        scale = np.array([0.005] * 2 + [0.025] * 14, np.float32)
        limit = np.array([0.06] * 2 + [0.18] * 14, np.float32)
        ok = (np.abs(a[:, 420:436].astype("f")) * scale < limit).all(1)
        ok &= valid & (a[:, 568:570] == 255).all(1) & (a[:, 572:574] == 255).all(1)
        np.testing.assert_array_equal(active, ok)
        valid = active
      assert not counts[~valid].any()
      assert counts.sum() == e.get("examples", e.get("total"))
      assert np.count_nonzero(counts) == e.get("distinct", e.get("unique"))
      if e.get("calibration"):
        assert not counts.any()
      if "max_count" in e:
        assert int(counts.max()) == e["max_count"]
      group = groups.setdefault(
        e.get("group", "base"), dict(available=0, distinct=0, draws=0, recordings=0)
      )
      if not e.get("calibration"):
        group["available"] += int(valid.sum())
        group["distinct"] += int(np.count_nonzero(counts))
        group["draws"] += int(counts.sum())
        group["recordings"] += 1
    if "sources" in sample:
      for g, ncol in zip(sample["sources"], sample["counts"], strict=True):
        assert groups[g]["draws"] == ncol * len(indices)
    if "eligible" in sample:
      assert sample["eligible"] == groups["base"]["available"]
      assert sample["distinct"] == groups["base"]["distinct"]
    result = dict(
      indices_sha256=digest,
      groups=groups,
      max_repeat=int(hits.max()),
      draws=int(hits.sum()),
      distinct=int(np.count_nonzero(hits)),
    )
    self.checked_indices[digest] = result
    return result

  def check(self, folder):
    config = read(folder / "config.json")
    if config.get("parent_sha256"):
      assert sha(config["parent"]) == config["parent_sha256"]
    else:
      assert (
        config["parent"] == read(self.root / "freeze/protocol.json")["parent"]["sha256"]
      )
    res = read(folder / "result.json")
    info = dict(config=sha(folder / "config.json"), model=[], logs=[], samples=[])
    assert read(folder / "checkpoints.json") == res.get("checkpoints", res)
    if "checkpoints" in res:
      assert res["config"] == info["config"]
      opt = config["optimizer"]
      info["logs"].append(
        check_log(
          folder / "training_metrics.jsonl",
          res["metrics"],
          res["updates"],
          opt["lr"],
          opt["warmup"],
          0.08,
        )
      )
      info["samples"].append(self.samples(folder, config))
      for step, desc in res["checkpoints"].items():
        info["model"].append(
          check_model(folder / desc["path"], desc["sha256"], int(step))
        )
      assert int(max(map(int, res["checkpoints"]))) == res["updates"]
    else:
      rows = read(folder / "records.json")
      verify(rows, self.root)
      valid, sequence = [
        np.concatenate(group)
        for group in zip(*(self.masks(e) for e in rows), strict=True)
      ]
      sequence[np.cumsum([e["ticks"] for e in rows])[:-1]] = False
      prefix = np.r_[0, (~sequence).cumsum()]
      k = config["anchor_batch"]
      steps = config["steps"]
      for name, desc in res.items():
        h = int(name)
        path = folder / f"h{h:02d}.npy"
        assert sha(path) == desc["indices"]
        idx = np.load(path)
        assert idx.shape == (steps, k + config["batch"]) and idx.min() >= 0
        assert valid[idx[:, :k]].all()
        starts = idx[:, k:]
        assert (prefix[starts + h] == prefix[starts]).all()
        info["samples"].append(
          dict(
            horizon=h,
            anchor_draws=k * steps,
            window_draws=int(starts.size),
            distinct_windows=len(np.unique(starts)),
            indices_sha256=desc["indices"],
          )
        )
        info["logs"].append(
          check_log(
            folder / f"h{h:02d}.jsonl",
            desc["metrics"],
            steps,
            config["lr"],
            max(1, min(40, steps // 8)),
            0.20,
          )
        )
        info["model"].append(
          check_model(folder / desc["path"], desc["sha256"], desc["total_updates"])
        )
    if "steady" in config:
      file = folder / "steady_indices.npy"
      log = config["steady"]
      assert (
        sha(file) == log["indices"]
        and sha(self.root / "freeze/steady.npz") == log["sha256"]
      )
      picks = np.load(file)
      with np.load(self.root / "freeze/steady.npz") as f:
        valid = (~f["reserved"]) & f["valid"].all(1)
        assert picks.min() >= 0 and valid[picks].all()
      assert picks.size == log["draws"] and len(np.unique(picks)) == log["distinct"]
      info["steady"] = log
    for label in ("clearance", "hands", "nearby"):
      if label not in config:
        continue
      file = folder / f"{label}_indices.npy"
      log = config[label]
      cache = self.root / "freeze" / f"{label}.npz"
      assert sha(file) == log["indices"] and sha(cache) == log["sha256"]
      desc = read(cache.with_suffix(".json"))
      inputs = self.root / "freeze/compact_all.json"
      assert desc["train_manifest"] == sha(inputs)
      rows = read(inputs)
      verify(rows, self.root)
      lookup = {e["id"]: e["ticks"] for e in rows}
      picks = np.load(file)
      assert picks.size == log["draws"] and len(np.unique(picks)) == log["distinct"]
      assert picks.shape == (res["updates"], 256)
      with np.load(cache) as f:
        assert picks.min() >= 0 and picks.max() < len(f["x"])
        assert np.allclose(np.linalg.norm(f["direction"], axis=1), 1)
        assert np.all((f["tick"] >= 0) & (f["tick"] < f["contact_tick"]))
        assert np.all(f["contact_tick"] < np.array([lookup[k] for k in f["recording"]]))
      info[label] = log
    info["updates"] = sum(q["updates"] for q in info["logs"])
    return info


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("runs", nargs="+")
  args = p.parse_args()
  audit = Audit(args.root, args.stage)
  for name in args.runs:
    directory = args.root / "training" / name
    path = args.root / "reports" / (name.replace("/", "-") + "-audit.json")
    result = audit.check(directory)
    if path.exists() and read(path) != result:
      raise RuntimeError("Audit changed")
    dump(path, result)
    print("verified", name, result["updates"], len(result["model"]))


if __name__ == "__main__":
  main()
