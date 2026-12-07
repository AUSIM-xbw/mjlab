"""One multi-rate recurrent preview policy, with explicit per-rollout state."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .commands import CONTROL_NS, PLAYBACK_NS
from .observations import (
  CONTROL_DIM,
  EVENT_DIM,
  QUERY_COUNT,
  REFERENCE_COUNT,
  TOKEN_DIM,
  N,
  Normalizer,
  causal_window_indices,
  time_feature,
)


@dataclass
class PolicyState:
  kinematic: torch.Tensor
  control: torch.Tensor
  nodes: torch.Tensor
  stamps: np.ndarray
  arrivals: np.ndarray
  occupied: np.ndarray
  last_arrival: np.ndarray

  def detach(self):
    return PolicyState(
      self.kinematic.detach(),
      self.control.detach(),
      self.nodes.detach(),
      self.stamps,
      self.arrivals,
      self.occupied,
      self.last_arrival,
    )


@dataclass
class PolicyOutput:
  acceleration: torch.Tensor
  ik_position: torch.Tensor
  elbow: torch.Tensor
  reference_position: torch.Tensor
  reference_velocity: torch.Tensor
  reference_validity: torch.Tensor


def mlp(*widths):
  layers = []
  for i, (a, b) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
    layers.append(nn.Linear(a, b))
    if i < len(widths) - 2:
      layers.append(nn.SiLU())
  return nn.Sequential(*layers)


class CrossBlock(nn.Module):
  def __init__(self, width=128, heads=4):
    super().__init__()
    self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
    self.q_norm = nn.LayerNorm(width)
    self.kv_norm = nn.LayerNorm(width)
    self.out_norm = nn.LayerNorm(width)
    self.ff = mlp(width, 256, width)

  def forward(self, q, kv, bias):
    qn = self.q_norm(q)
    kvn = self.kv_norm(kv)
    x, _ = self.attention(qn, kvn, kvn, attn_mask=bias, need_weights=False)
    q = q + x
    return q + self.ff(self.out_norm(q))


class RecurrentPreviewPolicy(nn.Module):
  """39-D event / 102-D control input, 17 time queries, 16 physical actions.

  Event metadata are integer CPU clocks. All learned state and token values
  remain tensors so gradients flow across events within each TBPTT segment.
  No TeacherTick or teacher diagnostics are accepted by forward().
  """

  def __init__(self, hidden=256, width=128, heads=4, attention_layers=2):
    super().__init__()
    self.hidden = hidden
    self.width = width
    self.heads = heads
    self.normalizer = Normalizer()
    self.initial = mlp(N, 128, hidden)
    self.event_encoder = mlp(EVENT_DIM, 128, hidden)
    self.kinematic_gru = nn.GRUCell(hidden, hidden)
    self.latent = nn.Linear(hidden, 128)
    self.ik_head = nn.Linear(hidden, N)
    self.elbow_head = nn.Linear(hidden, 4)
    self.token_encoder = mlp(TOKEN_DIM, 256, width)
    self.temporal = nn.ModuleList(
      nn.TransformerEncoderLayer(
        width,
        heads,
        dim_feedforward=256,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
      )
      for _ in range(attention_layers)
    )
    self.query_encoder = mlp(1 + hidden + 48, 256, width)
    self.relative_bias = mlp(1, 32, heads)
    self.cross = nn.ModuleList(
      CrossBlock(width, heads) for _ in range(attention_layers)
    )
    self.ref_q = nn.Linear(width, N)
    self.ref_v = nn.Linear(width, N)
    self.ref_valid = nn.Linear(width, N)
    self.fusion = mlp(QUERY_COUNT * width + REFERENCE_COUNT * 3 * N, 512, 256)
    self.control_encoder = mlp(CONTROL_DIM + 128 + 256, hidden)
    self.control_gru = nn.GRUCell(hidden, hidden)
    self.decoder = mlp(CONTROL_DIM + 128 + 256 + hidden, 512, 256, 128, N)

  def initial_state(self, initial_q):
    norm = self.normalizer
    h = self.initial((initial_q - norm.q_mean) / norm.q_scale)
    b = h.shape[0]
    return PolicyState(
      h,
      h.new_zeros((b, self.hidden)),
      h.new_zeros((b, 0, TOKEN_DIM - 2)),
      np.zeros((b, 0), dtype=np.int64),
      np.zeros((b, 0), dtype=np.int64),
      np.zeros((b, 0), dtype=bool),
      np.full(b, np.iinfo(np.int64).min, dtype=np.int64),
    )

  def forward(
    self, control, events, stamps, arrivals, event_mask, decision_ns, state, active=None
  ):
    return self._forward(
      control, events, stamps, arrivals, event_mask, decision_ns, state, active
    )

  def _forward(
    self,
    control,
    events,
    stamps,
    arrivals,
    event_mask,
    decision_ns,
    state,
    active,
    *,
    oracle=None,
  ):
    # Diagnostic overrides operate on explicit channels only. The production
    # entry point always runs the original recurrent and attention computation.
    b = control.shape[0]
    device = control.device
    if active is None:
      active = np.ones(b, dtype=bool)
    active = np.asarray(active, dtype=bool)
    event_mask = np.asarray(event_mask, dtype=bool) & active[:, None]
    h = state.kinematic
    norm = self.normalizer
    nodes, times, received, occupied = (
      state.nodes,
      state.stamps,
      state.arrivals,
      state.occupied,
    )
    last = state.last_arrival.copy()
    ik_outputs, elbow_outputs, new_nodes, new_slots = [], [], [], []
    encoded_events = norm.event(events)
    for i in range(events.shape[1]):
      exists = event_mask[:, i]
      if not exists.any():
        ik_outputs.append(h.new_zeros((b, N)))
        elbow_outputs.append(h.new_zeros((b, 4)))
        continue
      new_slots.append(i)
      seen = last != np.iinfo(np.int64).min
      gap = np.zeros(b, dtype=np.int64)
      gap[seen] = arrivals[seen, i] - last[seen]
      resync = exists & seen & (gap > 300_000_000)
      mask = torch.as_tensor(exists, device=device)[:, None]
      reset = torch.as_tensor(resync, device=device)[:, None]
      seed = self.initial(encoded_events[:, i, 20:36])
      prior = torch.where(reset, seed, h)
      candidate = self.kinematic_gru(self.event_encoder(encoded_events[:, i]), prior)
      h = torch.where(mask, candidate, h)
      ik = self.ik_head(h)
      elbow = self.elbow_head(h)
      if oracle is not None and oracle.ik is not None:
        ik = torch.where(
          oracle.ik_mask[:, i], (oracle.ik[:, i] - norm.q_mean) / norm.q_scale, ik
        )
        elbow = torch.where(oracle.elbow_mask[:, i], oracle.elbow[:, i], elbow)
      ik_outputs.append(ik * norm.q_scale + norm.q_mean)
      elbow_outputs.append(elbow)
      new_nodes.append(
        torch.cat((encoded_events[:, i, :20], self.latent(h), ik, elbow), -1)
      )
      last[exists] = arrivals[exists, i]
    if new_nodes:
      nodes = torch.cat((nodes, torch.stack(new_nodes, 1)), 1)
      times = np.concatenate((times, stamps[:, new_slots]), 1)
      received = np.concatenate((received, arrivals[:, new_slots]), 1)
      occupied = np.concatenate((occupied, event_mask[:, new_slots]), 1)
    ik_out = torch.stack(ik_outputs, 1) if ik_outputs else h.new_zeros((b, 0, N))
    elbow_out = (
      torch.stack(elbow_outputs, 1) if elbow_outputs else h.new_zeros((b, 0, 4))
    )

    # Repack only the arrived causal window in each lane. Indices and masks
    # are CPU metadata; gathering retains gradients to each stored event.
    index, valid = causal_window_indices(times, occupied, decision_ns)
    k = valid.shape[1]
    if nodes.shape[1]:
      ix = torch.as_tensor(index, device=device)
      nodes = nodes.gather(1, ix[..., None].expand(-1, -1, TOKEN_DIM - 2))
      times = np.take_along_axis(times, index, 1)
      received = np.take_along_axis(received, index, 1)
    else:
      nodes = h.new_zeros((b, k, TOKEN_DIM - 2))
      times = np.zeros((b, k), dtype=np.int64)
      received = times.copy()
    times = np.where(valid, times, np.asarray(decision_ns)[:, None] - PLAYBACK_NS)
    received = np.where(valid, received, times)
    mask = torch.as_tensor(valid, device=device)
    nodes = torch.where(mask[..., None], nodes, 0)
    # An empty lane has one finite zero token; it is not an observed target.
    attn_valid = valid.copy()
    attn_valid[~valid.any(axis=1), 0] = True
    padding = ~torch.as_tensor(attn_valid, device=device)
    dt = times - (np.asarray(decision_ns)[:, None] - PLAYBACK_NS)
    timing = torch.as_tensor(
      np.stack((time_feature(dt), time_feature(received - times)), -1),
      device=device,
      dtype=nodes.dtype,
    )
    tokens = self.token_encoder(torch.cat((nodes, timing), -1))
    for layer in self.temporal:
      tokens = layer(tokens, src_key_padding_mask=padding)

    x = norm.control(control)
    query_ns = np.arange(QUERY_COUNT, dtype=np.int64) * CONTROL_NS
    query_time = torch.as_tensor(time_feature(query_ns), device=device, dtype=x.dtype)
    context = torch.cat((state.control, x[:, :48]), -1)
    query = self.query_encoder(
      torch.cat(
        (
          query_time[None, :, None].expand(b, -1, -1),
          context[:, None, :].expand(-1, QUERY_COUNT, -1),
        ),
        -1,
      )
    )
    delta = torch.as_tensor(
      time_feature(dt[:, None, :] - query_ns[None, :, None]),
      device=device,
      dtype=x.dtype,
    )
    bias = self.relative_bias(delta[..., None]).permute(0, 3, 1, 2)
    bias = bias.masked_fill(padding[:, None, None, :], float("-inf"))
    bias = bias.reshape(b * self.heads, QUERY_COUNT, k)
    for layer in self.cross:
      query = layer(query, tokens, bias)
    ref = query[:, :REFERENCE_COUNT]
    q_ref, v_ref, validity = self.ref_q(ref), self.ref_v(ref), self.ref_valid(ref)
    probability = validity.sigmoid()
    if oracle is not None and oracle.q_ref is not None:
      q_ref = torch.where(
        oracle.ref_mask, (oracle.q_ref - norm.q_mean) / norm.q_scale, q_ref
      )
      v_ref = torch.where(oracle.ref_mask, oracle.v_ref / norm.v_scale, v_ref)
      if oracle.replace_validity:
        probability = oracle.ref_mask.to(probability.dtype)
    errors = torch.cat(
      (q_ref - x[:, None, :N], v_ref - x[:, None, N : 2 * N], probability), -1
    )
    fusion = self.fusion(torch.cat((query.flatten(1), errors.flatten(1)), -1))
    u = torch.cat((x, self.latent(h), fusion), -1)
    g_candidate = self.control_gru(self.control_encoder(u), state.control)
    g = torch.where(
      torch.as_tensor(active, device=device)[:, None], g_candidate, state.control
    )
    action = self.decoder(torch.cat((u, g), -1)) * norm.a_scale
    return PolicyOutput(
      action,
      ik_out,
      elbow_out,
      q_ref * norm.q_scale + norm.q_mean,
      v_ref * norm.v_scale,
      validity,
    ), PolicyState(h, g, nodes, times, received, valid, last)
