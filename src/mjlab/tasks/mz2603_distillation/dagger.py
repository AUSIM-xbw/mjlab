"""Alternate BC and on-policy labels without resetting either recurrent stream."""

import json
from pathlib import Path

from .sequence_dataset import TraceEpisode, episode_groups, group_chunks


def training_episodes(manifest, quality_files, latest_quality_files=()):
  """Retain all accepted historical rounds and reject validation/test targets."""
  manifest = Path(manifest)
  splits = json.loads(manifest.read_text())
  train_paths = [(manifest.parent / path).resolve() for path in splits["train"]]
  train = set(train_paths)
  seen, dagger = {}, []
  latest_reports = {Path(path).resolve() for path in latest_quality_files}
  if latest_reports.intersection(Path(path).resolve() for path in quality_files):
    raise ValueError("A DAgger manifest cannot be both historical and latest")
  for quality_file in (*quality_files, *latest_quality_files):
    report = json.loads(Path(quality_file).read_text())
    stream = (
      "dagger_latest" if Path(quality_file).resolve() in latest_reports else "dagger"
    )
    for name in report["usable_episodes"]:
      path = (Path(report["input"]) / name).resolve()
      if path in seen:
        if seen[path] != stream:
          raise ValueError("Historical and latest QC files contain the same window")
        continue
      episode = TraceEpisode(path)
      if (
        episode.meta.get("data_source") != "dagger"
        or Path(episode.meta["bc_parent"]).resolve() not in train
      ):
        raise ValueError("DAgger supervision requires a verified train-split parent")
      episode.meta["training_stream"] = stream
      seen[path] = stream
      dagger.append(episode)
  if not dagger:
    raise ValueError("The quality manifests contain no usable DAgger episodes")
  episodes = [TraceEpisode(path) for path in train_paths] + dagger
  contracts = {
    (e.meta.get("target_completion"), e.meta.get("provenance", {}).get("ik_config"))
    for e in episodes
  }
  if len(contracts) != 1:
    raise ValueError("BC and DAgger teacher IK/completion contracts differ")
  return episodes


def mixed_batches(
  episodes,
  batch_size,
  steps,
  device,
  rng,
  *,
  dagger_fraction=0.5,
  latest_fraction=None,
  dagger_batch_size=None,
  resample_windows=None,
):
  """Consume one BC epoch and give the newest collection its own update share.

  Every stream replays its own complete causal histories. Warmup-only chunks
  advance the policy state without spending an optimization update.
  """
  if not 0 < dagger_fraction < 1:
    raise ValueError("dagger_fraction must lie strictly between zero and one")
  sources = {"bc": [], "dagger": []}
  if latest_fraction is not None:
    if not 0 < latest_fraction < 1:
      raise ValueError("latest_fraction must lie strictly between zero and one")
    sources["dagger_latest"] = []
  for episode in episodes:
    source = episode.meta.get("training_stream", episode.meta.get("data_source", "bc"))
    sources[source].append(episode)
  if not all(sources.values()):
    raise ValueError("Each requested training source must have accepted episodes")

  def stream(name):
    align = name != "bc" and latest_fraction is not None
    size = (
      batch_size if name == "bc" or dagger_batch_size is None else dagger_batch_size
    )
    while True:
      windows = sources[name]
      if resample_windows is not None and name != "bc":
        windows = resample_windows(windows, rng)
      for group in episode_groups(windows, size, rng, align_takeovers=align):
        chunks = group_chunks(group, steps, device, align_takeovers=align)
        for i, batch in enumerate(chunks):
          yield name, i == 0, batch
      if name == "bc":
        return

  labels = {name: stream(name) for name in sources if name != "bc"}
  n_dagger = n_latest = 0
  for n_bc, item in enumerate(stream("bc"), start=1):
    yield item
    desired = round(n_bc * dagger_fraction / (1 - dagger_fraction))
    while n_dagger < desired:
      latest = latest_fraction is not None and n_latest < round(
        (n_dagger + 1) * latest_fraction
      )
      label_stream = labels["dagger_latest" if latest else "dagger"]
      while True:
        sample = next(label_stream)
        yield sample
        if sample[2]["learning"].any():
          n_dagger += 1
          n_latest += int(latest)
          break
