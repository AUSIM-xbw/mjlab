"""Local viewer and bounded native A2 query runner (loopback only)."""

import http.server
import json
import math
import os
import select
import socket
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 22603
HOST = f"127.0.0.1:{PORT}"
SLOT = threading.BoundedSemaphore(1)
PAGE = ROOT / "work/live.html"
ENV = dict(os.environ, OMP_NUM_THREADS="24", OMP_WAIT_POLICY="PASSIVE")


def validate(q):
  def num(v, low, high):
    return type(v) in (int, float) and low <= v <= high

  def vector(v, m):
    return len(v) == 3 and all(num(k, -m, m) for k in v)

  assert 1 <= len(q["hips"]) <= 42
  assert all(
    len(w) == 2 and num(w[0], -60, 60) and num(w[1], 0, 45.83662) for w in q["hips"]
  )
  assert len(q["rotations"]) == len(q["pins"]) == len(q["limits"]) == 2
  step = q["step"]
  assert type(step) is int and 10 <= step <= 140
  count = jobs = 0
  for rot, pin, lim in zip(q["rotations"], q["pins"], q["limits"], strict=True):
    assert 1 <= len(rot) <= 27 and all(vector(t, 360) for t in rot)
    assert vector(pin["r"], 360) and vector(pin["d"], 1200)
    assert len(lim) == 6 and all(type(x) is int and 10 <= x <= 1200 for x in lim)
    size = math.prod(1 + lim[i] // step + lim[i + 1] // step for i in (0, 2, 4))
    count += size
    jobs += size * len(rot) * len(q["hips"])
  assert count <= 650000 and jobs <= 18000000
  assert num(q["margin"], 0, 50) and num(q["angle"], 5, 180)
  assert isinstance(q["ell"], bool) and isinstance(q["follow"], bool)
  return count


def run(q, client):
  n = validate(q)
  with SLOT:
    if client.gone():
      return
    proc = subprocess.Popen(
      [str(ROOT / "work/reach"), os.environ["IK"]],
      env=ENV,
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
    )
    try:
      body = json.dumps(q).encode()
      while True:
        try:
          data, err = proc.communicate(body, timeout=0.12)
          break
        except subprocess.TimeoutExpired:
          body = None
          if client.gone():
            return
      if proc.returncode:
        raise RuntimeError(err[:200].decode(errors="replace"))
      k = 2 * len(q["hips"])
      if len(data) != k + n + 80 * data[k : k + n].count(1):
        raise ValueError("A2 result size")
      return data
    finally:
      if proc.poll() is None:
        proc.kill()
        proc.wait()


class HTTP(http.server.BaseHTTPRequestHandler):
  def gone(self):
    try:
      return bool(
        select.select([self.connection], [], [], 0)[0]
      ) and not self.connection.recv(1, socket.MSG_PEEK)
    except OSError:
      return True

  def result(self, code, typ, data):
    try:
      self.send_response(code)
      self.send_header("Content-Type", typ)
      self.send_header("Cache-Control", "no-store")
      self.send_header("X-Content-Type-Options", "nosniff")
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)
    except (BrokenPipeError, ConnectionResetError):
      pass

  def do_GET(self):
    if self.headers.get("Host") != HOST:
      return self.send_error(403)
    path = self.path.split("?")[0]
    if path in ("/", "/index.html", "/MZ2603-Reset-Workspace.html"):
      return self.result(200, "text/html; charset=utf-8", PAGE.read_bytes())
    if path == "/health":
      return self.result(200, "text/plain", b"MZ2603-A2-live-2")
    if path == "/favicon.ico":
      return self.result(204, "image/x-icon", b"")
    return self.send_error(404)

  def do_POST(self):
    if self.path != "/solve":
      return self.send_error(404)
    if (
      self.headers.get("Host") != HOST
      or self.headers.get("Origin") != "http://" + HOST
      or self.headers.get("Content-Type") != "application/json"
    ):
      return self.send_error(403)
    try:
      n = int(self.headers.get("Content-Length", "0"))
      if not 0 < n < 16384:
        return self.send_error(413)
      q = json.loads(self.rfile.read(n))
      data = run(q, self)
      if data is not None:
        self.result(200, "application/octet-stream", data)
    except (
      ValueError,
      TypeError,
      KeyError,
      AssertionError,
      AttributeError,
      IndexError,
    ):
      self.send_error(400)
    except (RuntimeError, OSError) as exc:
      self.log_error("%s", exc)
      self.send_error(500)

  def log_request(self, code="-", size="-"):
    if isinstance(code, int) and code >= 400:
      super().log_request(code, size)


if __name__ == "__main__":
  http.server.ThreadingHTTPServer(("127.0.0.1", PORT), HTTP).serve_forever()
