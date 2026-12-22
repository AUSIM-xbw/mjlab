"""Read original measured states and goals on demand from a loopback-only viewer."""

import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from benchmark_v1.common import episode, read, wavepath
from p01.base import benchmark
from p01.evaluate import MODEL
from p01b.common import A2, QUICK, SOURCE
from p02.serve import encoded, sources

from .core import TT, endpoints, full, name

CASES = {c["id"]: c for c in benchmark()["cases"]}
STATIC = {
  k: sources[k] for k in ["/spatial.js", "/robot-view.js", "/targets.js", "/robot.js"]
}
STATIC["/"] = Path(__file__).with_name("viewer.html")


def tags():
  return {
    name(*x): full(*x[1:])
    for x in endpoints()
    if (TT / "replays" / name(*x) / "endpoint.json").exists()
  }


def frames(c, key):
  ref = key in ("A2", "H50")
  file = wavepath(A2 if ref else TT / "replays" / key, key if ref else MODEL, c)
  meta = read(file.with_suffix(".json"))
  assert c["input_sha256"] == meta["input_sha256"]
  with np.load(file) as z:
    fb = z["body_state"][: c["samples"]]
    return dict(
      name=key,
      n=len(fb),
      feedback=encoded(fb),
      admitted=encoded(z["admitted"][: len(fb)]),
      reason=meta["reason"],
    )


class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
    u = urlsplit(self.path)
    args = parse_qs(u.query)
    if u.path in STATIC:
      f = STATIC[u.path]
      mime = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
      data = f.read_bytes()
    elif u.path == "/api/catalog":
      mime = "application/json"
      data = json.dumps(
        dict(
          tags=tags(),
          cases={
            k: c["suite"] == "Calibration8" or k in QUICK for k, c in CASES.items()
          },
        )
      ).encode()
    elif u.path == "/api/replay":
      options = {**tags(), "A2": True, "H50": True}
      uid = args.get("id", [""])[0]
      keys = list(dict.fromkeys(args.get("model", [])))
      if (
        uid not in CASES
        or not 1 <= len(keys) <= 3
        or any(k not in options for k in keys)
      ):
        self.send_error(404)
        return
      case = CASES[uid]
      if (
        uid not in QUICK
        and case["suite"] != "Calibration8"
        and not all(options[k] for k in keys)
      ):
        self.send_error(404)
        return
      ep = episode(SOURCE, case)
      mime = "application/json"
      data = json.dumps(
        dict(
          id=uid,
          poses=encoded(ep.poses[:, :2]),
          n=case["samples"],
          layers=[frames(case, k) for k in keys],
        )
      ).encode()
    else:
      self.send_error(404)
      return
    self.send_response(200)
    self.send_header("Content-Type", mime)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


if __name__ == "__main__":
  ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
