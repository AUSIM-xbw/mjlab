"""One causal 200 Hz host, shared by ONNX deployment and mjlab."""

import numpy as np
import torch

from ..runtime import StudentRunner
from .model import INPUT_DIM, OUTPUTS, Output
from .reference import STATE_DIM
from .window import TargetWindow


class TimedRunner(StudentRunner):
  """One stream per instance. Instantiate with the measured reset state.

  The application owns source stamps and availability times, the host owns all
  memories, the independent native executor owns the applied action.
  """

  def __init__(self, executor, measured_elbow, initial_feedback):
    super().__init__(None, executor, measured_elbow, initial_feedback)
    self.window = TargetWindow()
    self.plan = np.zeros(STATE_DIM, np.float32)
    self.pending: tuple | None = None

  def reset(self, feedback):
    self.__init__(self.executor, self.measured_elbow, feedback)

  def observe(self, now, feedback, events, *, feedback_stamp_ns=None):
    if self.pending is not None:
      raise RuntimeError("Pending inference has not been executed")
    events = tuple(events)
    frame, obs, dt = self.prepare(
      now, feedback, events, feedback_stamp_ns=feedback_stamp_ns
    )
    if frame.reseed:
      self.plan.fill(0)
    clock = self.window.advance(now, events, frame, frame.event is not None)
    self.pending = (now, frame, dt)
    return np.concatenate((obs[0].numpy(), clock, self.plan))

  def apply(self, output):
    if self.pending is None:
      raise RuntimeError("Missing observation")
    now, frame, dt = self.pending
    self.pending = None
    a, ik, e, _, _, _, plan, ready = output
    accepted = frame.event is not None
    if not all(np.isfinite(x).all() for x in output):
      raise FloatingPointError("Nonfinite timed policy output, do not execute")
    request = np.where(ready > 0.5, a, -self.v / 0.005)
    step = self.execute(now, frame, output, request, accepted)
    if step.mode != "tracking":
      self.plan.fill(0)
    else:
      self.plan[:] = plan
    self.history = self.history.advance(
      torch.from_numpy(ik[None]),
      torch.from_numpy(e[None]),
      torch.tensor([step.ik_admitted]),
      torch.tensor([[dt]]),
    )
    return step

  def step(self, session, now, feedback, events, *, feedback_stamp_ns=None):
    x = self.observe(now, feedback, events, feedback_stamp_ns=feedback_stamp_ns)
    outputs = session.run(list(OUTPUTS), {"observation": x[None]})
    return self.apply(Output(*(field[0] for field in outputs)))


class BatchInference:
  """Use a fixed set of independent inputs. Only the tensor graph is captured."""

  def __init__(self, policy, width, device="cuda:0"):
    self.model = policy
    self.x = torch.zeros(width, INPUT_DIM, device=device)
    self.graph = None
    if self.x.is_cuda:
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        for _ in range(3):
          self._infer()
      torch.cuda.current_stream().wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.output = self._infer()

  def _infer(self):
    return torch.cat([a.flatten(1) for a in self.model(self.x)], 1)

  def __call__(self, x):
    self.x[: len(x)].copy_(torch.from_numpy(x))
    if self.graph is None:
      value = self._infer()
    else:
      self.graph.replay()
      value = self.output
    a = value[: len(x)].cpu().numpy()
    return [
      Output(
        r[:16],
        r[16:32],
        r[32:36],
        r[36:100].reshape(4, 16),
        r[100:164].reshape(4, 16),
        r[164:228].reshape(4, 16),
        r[228:393],
        r[393:],
      )
      for r in a
    ]


class StaticInference:
  """Each lane runs the same static batch-one graph on CPU."""

  def __init__(self, folder, checkpoint):
    from .corpus import read, sha

    contract = read(folder / "contract.json")
    graph = folder / contract["onnx"]
    if not (
      contract["passed"]
      and contract["sha256"] == sha(checkpoint)
      and contract["graph_sha256"] == sha(graph)
    ):
      raise ValueError("Invalid or unverified static graph")
    self.session = cpu_session(graph)
    self.hash = contract["graph_sha256"]

  def __call__(self, x):
    return [
      Output(
        *(
          value[0]
          for value in self.session.run(list(OUTPUTS), {"observation": row[None]})
        )
      )
      for row in x
    ]


def cpu_session(graph):
  """Single-thread, fixed-shape ORT endpoint. Import is optional for training."""
  import onnxruntime as ort

  opt = ort.SessionOptions()
  opt.intra_op_num_threads = 1
  opt.inter_op_num_threads = 1
  opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  session = ort.InferenceSession(str(graph), opt, providers=["CPUExecutionProvider"])
  inputs = session.get_inputs()
  if (
    len(inputs) != 1
    or inputs[0].name != "observation"
    or inputs[0].shape != [1, INPUT_DIM]
  ):
    raise ValueError("Expected one static observation")
  if tuple(value.name for value in session.get_outputs()) != OUTPUTS:
    raise ValueError("Unexpected graph outputs")
  return session
