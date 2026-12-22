"""Engineering thresholds from repeat-zero noise and disposable pilot excitation."""

import shutil

import numpy as np
from benchmark_v1.behavior import diff
from benchmark_v1.common import norm, read, save, sha, table

from .anchors import TRIALS
from .base import AX, LEVELS, OUT, ROOT, stage
from .forks import extract, pulse
from .records import branch, load


def relative(s, z):
  n = min(len(s["body_state"]), len(z["body_state"]))
  x, y = [w["body_state"][:n].astype("f8") for w in (s, z)]
  u, v = diff(x[:, 38:52].reshape(-1, 7), y[:, 38:52].reshape(-1, 7))
  pos, ang = [a.reshape(n, 2, 3) for a in (u, v)]
  return dict(
    pos=pos,
    ang=ang,
    mm=norm(pos),
    deg=norm(ang),
    q=(x - y)[:, AX],
    v=(x - y)[:, 19 + AX],
    cmd=s["receipt"][: n - 1, 0] - z["receipt"][: n - 1, 0],
    raw=s["raw"][: n - 1] - z["raw"][: n - 1],
    applied=s["receipt"][: n - 1, 3] - z["receipt"][: n - 1, 3],
  )


def grade(peaks, config):
  levels = []
  for key, value in zip(("mm", "deg"), peaks, strict=True):
    levels.append(
      0
      if value <= config["noise"][key]
      else 1 + int(np.searchsorted(config[key], value, side="right"))
    )
  names = ["none", *LEVELS]
  return [names[max(levels)], *(names[i] for i in levels)]


def check(p, a, sign):
  w = extract(p, sign)
  d = a["length"]
  assert not w["axis"][:d].any() and (
    sign not in ("zero", "repeat") or not w["axis"].any()
  )
  s = {"zero": 0, "plus": 1, "minus": -1, "repeat": 0}[sign]
  x = w["raw"] + s * pulse(a)[: len(w["raw"])]
  np.testing.assert_array_equal(w["drive"], np.where(w["bypass"][:, None], 0, x))
  return w


def main():
  root = stage("DEV")
  specs = read(root / "anchors.json")["anchors"]
  rows = []
  noise: dict[str, float] = {}
  for a in specs:
    p = load(branch(a), check=True)
    z = check(p, a, "zero")
    z2 = check(p, a, "repeat")
    for key, v in relative(z, z2).items():
      noise[key] = max(noise.get(key, 0.0), float(abs(v).max()))
    assert np.array_equal(z["axis"], z2["axis"])
    d = a["length"]
    for sign in ["plus", "minus"]:
      w = check(p, a, sign)
      v = relative(w, z)
      row = {
        k: a[k] for k in ["id", "event", "part", "parent", "r", "prior", "length", "k"]
      }
      row.update(
        sign=sign,
        static_cut=bool((abs(w["drive"][:d]) > 120).any()),
        corrected=bool((w["flags"][:d] != 0).any()),
        recovery=bool((w["flags"][:d] == 2).any()),
        swallowed=bool(abs(v["applied"][:d]).max() < 1e-7),
        no_change=bool(abs(v["q"]).max() == 0),
      )
      for key in ("mm", "deg", "q", "v", "cmd", "raw", "applied"):
        series = abs(v[key]).max(1)
        start = d - int(key in ("cmd", "raw", "applied"))
        y = series[start : start + 21]
        row.update(
          {
            key + "_end": y[0],
            key + "_peak": y.max(),
            key + "_peak_ms": int(y.argmax()) * 5,
          }
        )
      rows.append(row)
  floors = dict(mm=0.0001, deg=0.0001, q=1e-6, v=1e-5, cmd=1e-7, raw=1e-5, applied=1e-5)
  tolerances = {k: max(f, noise[k] * 5) for k, f in floors.items()}
  peaks = np.array([[r["mm_peak"], r["deg_peak"]] for r in rows])
  excited = peaks[(peaks > [tolerances["mm"], tolerances["deg"]]).any(1)]
  # The pilot is balanced. Use equal physical channels after independent normalization;
  # split a lower-intensity mixture into three bins with fixed, published edges.
  factor = np.median(excited, 0)
  mix = np.array([0.6, 0.3, 0.1])
  weights = np.array([mix[LEVELS.index(r["prior"])] for r in rows])
  combined = (peaks / factor).max(1)
  ix = np.argsort(combined)
  edges = np.interp([0.6, 0.9], np.cumsum(weights[ix]) / weights.sum(), combined[ix])
  config = dict(
    noise=tolerances,
    zero_peak=dict(noise),
    mm=edges * factor[0],
    deg=edges * factor[1],
    trials=TRIALS,
    branches=len(rows),
    pilot_sha=sha(root / "anchors.json"),
    rule="higher of hand and channel grades; <= noise none; [low,high) medium; last inclusive; pulse endpoint through +100 ms",
    noise_rule="maximum of physical floor and five times repeated zero peak",
    stable_ticks=20,
    proportion=0.10,
  )
  observed = np.zeros((3, 4))
  for r in rows:
    r["grade"], r["translation"], r["rotation"] = grade(
      [r["mm_peak"], r["deg_peak"]], config
    )
    observed[LEVELS.index(r["prior"]), ["none", *LEVELS].index(r["grade"])] += 1
  ratios = observed / observed.sum(1)[:, None]
  options = (
    np.array(
      [
        [a, b, 100 - a - b]
        for a in range(35, 81)
        for b in range(10, 46)
        if 5 <= 100 - a - b <= 25
      ]
    )
    / 100
  )
  forecast = options @ ratios
  best = np.square(forecast[:, 1:] - mix).sum(1).argmin()
  config.update(
    probability=options[best],
    forecast=forecast[best],
    observed=observed,
    noise_floor=floors,
    rates={
      k: np.mean([r[k] for r in rows])
      for k in ["static_cut", "corrected", "recovery", "swallowed", "no_change"]
    },
  )
  counts = {}
  for folder in ("targets", "witness", "native", "forks", "runs", "families"):
    files = list((root / folder).glob("*"))
    size = sum(f.stat().st_size for f in files)
    denom = (
      sum((a["length"] + 200) * 4 for a in specs) if folder == "forks" else 61 * 4060
    )
    counts[folder] = dict(
      files=len(files), bytes=size, bytes_per_1000_ticks=size / denom * 1000
    )
  runs = [read(f) for f in sorted((root / "runs").glob("*.json"))]
  estimate = (
    counts["native"]["bytes"] / 61 * 28800
    + counts["forks"]["bytes"] / 60 * 28800
    + sum(counts[x]["bytes"] for x in ["targets", "witness"]) * 28800 / 61
  )
  disk = shutil.disk_usage(ROOT)
  assert estimate * 2 < disk.free
  out = OUT / "recovery"
  table(out / "pilot.csv", rows)
  save(
    OUT / "provenance/resources-dev.json",
    dict(
      storage=counts,
      estimate_before_analysis=estimate,
      free=disk.free,
      peak_kib=max(x["rss_kib"] for x in runs),
      base_tps=61 * 4060 / sum(x["seconds"] for x in runs if "timers" in x),
      fork_inclusive_tps=sum(
        x["ticks"] + x["prefix_ticks"] for x in runs if "ticks" in x
      )
      / sum(x["seconds"] for x in runs if "ticks" in x),
    ),
  )
  assert not (out / "severity.json").exists()
  save(out / "severity.json", config)
  print("SEVERITY", config)


if __name__ == "__main__":
  main()
