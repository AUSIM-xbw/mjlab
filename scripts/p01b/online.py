"""Online pool exposure, re-entry, overlap and errors on matched source ticks."""

from collections import defaultdict

import numpy as np
from benchmark_v1.behavior import diff, first, mean, norm, rms, spans
from benchmark_v1.common import checked, episode, read, table
from p01.base import DEPS, JOINTS, ROOT, A, manifest

from .common import GROUPS, PB, REPORT
from .score import constraints

DEST = REPORT / "online"


def process(g, r, c, meta, t):
  uid = c["id"]
  source = PB / "online" / g / f"round{r}"
  p = source / (uid + ".npz")
  n = meta["main"]
  key = dict(group=g, round=r, id=uid)
  with np.load(checked(p, meta["sha256"])) as a:
    w = {
      k: a[k][: n + int(k == "body_state")]
      for k in "request raw receipt body_state admitted ready flags bypass host guard pre axis outer_reason ik_result ik_admitted teacher_admitted status valid exact reason contact_mm".split()
    }
  mask = w["axis"]
  reach = mask.any(1)
  truth = w["raw"]
  executed = w["request"]
  cmd = w["receipt"][:, 3]
  error = executed - truth
  h = mask[:, DEPS].all(2)
  fk = w["body_state"][:n, 38:52].reshape(-1, 2, 7)
  poses = episode(ROOT, c).poses[:n, :2]
  valid = reach
  gap = (w["ik_result"] == 3) & valid
  constraints(t, key, w)
  cons = t["constraints"][-1]
  assert (
    meta["brake"] == cons["recovery"]
    and meta["pre_max"] == 0
    and meta["wrong_receipts"] == 0
  )
  assert valid.sum() == meta["valid"]
  t["coverage"].append(
    dict(
      key,
      main=n,
      labelled=reach.sum(),
      exact_full=(mask & w["exact"]).all(1).sum(),
      approximate=(mask & (w["reason"] == 12)).any(1).sum(),
      exact_axes=(mask & w["exact"]).sum(),
      approximate_axes=(mask & (w["reason"] == 12)).sum(),
      old_reference=gap.sum(),
      shadow_brake=(w["status"] == 3).any(1).sum(),
      teacher_not_admitted=(~w["teacher_admitted"]).sum(),
      ik_not_admitted=(~w["ik_admitted"]).sum(),
      teacher_valid=w["valid"].any(1).sum(),
      contact=(w["contact_mm"] > 0).sum(),
      ready_no_label=(w["ready"] & ~valid).sum(),
      first_valid=first(valid),
      source_index=c["index"],
    )
  )
  for stage, observable in (
    ("label_missing", ~valid),
    ("native_reject", ~w["teacher_admitted"]),
    ("not_ready", ~w["ready"]),
    ("bypass", w["bypass"]),
  ):
    for a, b in spans(observable):
      j = first(valid[b:])
      t["gaps"].append(
        dict(
          key,
          stage=stage,
          start=a,
          end=b,
          duration_ms=5 * (b - a),
          next_valid=b + j if j is not None else None,
          ms_to_label=(b - a + j) * 5 if j is not None else None,
        )
      )
  result = dict(
    ready=w["ready"],
    accepted=w["admitted"],
    label=valid,
    bypass=w["bypass"],
    axis=mask,
    error=error,
    cmd=cmd,
  )
  for j, hand in enumerate(("left", "right")):
    dis = [norm(a) for a in diff(fk[:, j], poses[:, j])]
    for ch, z in zip(("mm", "deg"), dis, strict=True):
      result[hand + "_" + ch] = z
    use = h[:, j]
    cols = DEPS[j]
    e = error[use][:, cols]
    t["hands"].append(
      dict(
        key,
        hand=hand,
        valid=use.sum(),
        mm=mean(dis[0]),
        deg=mean(dis[1]),
        valid_mm=mean(dis[0][use]),
        valid_deg=mean(dis[1][use]),
        mse=rms(e) ** 2 if len(e) else None,
        mae=mean(abs(e)),
        teacher_rms=rms(truth[use][:, cols]),
        request_rms=rms(executed[use][:, cols]),
        applied_rms=rms(cmd[use][:, cols]),
        excess=(abs(executed[use][:, cols]) > A[cols] + 1e-7).any(1).sum(),
      )
    )
  for i, joint in enumerate(JOINTS):
    use = mask[:, i]
    e = error[use, i]
    t["label_axes"].append(
      dict(
        key,
        joint=joint,
        valid=use.sum(),
        rmse=rms(e),
        mae=mean(abs(e)),
        zero_labels=(truth[use, i] == 0).sum(),
        teacher_rms=rms(truth[use, i]),
        student_rms=rms(executed[use, i]),
        actual_rms=rms(cmd[use, i]),
      )
    )
  return result


def main():
  cases = {c["id"]: c for c in manifest()}
  t = defaultdict(list)
  for g in GROUPS:
    rounds = []
    for r in (1, 2):
      folder = PB / "online" / g / f"round{r}"
      index = read(folder / "index.json")
      cases_r = {}
      for meta in index["cases"]:
        uid = meta["id"]
        c = dict(cases[uid], index=meta["index"])
        assert meta["shadow_queries"] == meta["commits"] + sum(
          e[1] == "commit" for e in meta["errors"]
        )
        cases_r[uid] = process(g, r, c, meta, t)
      # Preserve the raw index. Name native flag 2 explicitly in the analysis tables.
      table(
        DEST / f"{g}-r{r}.csv",
        [
          dict({k: v for k, v in z.items() if k != "brake"}, native_recovery=z["brake"])
          for z in index["cases"]
        ],
      )
      rounds.append(cases_r)
      for label in ("all", "without_D4_030", "only_D4_030"):

        def take(uid, label=label):
          return label == "all" or (label == "only_D4_030") == (uid == "D4_030")

        sel = [x for x in index["cases"] if take(x["id"])]
        trace = [x for k, x in cases_r.items() if take(k)]
        d = {
          k: sum(x[k] for x in sel)
          for k in (
            "main",
            "planned",
            "tail",
            "valid",
            "partial",
            "axes",
            "left",
            "right",
            "ready",
            "bypass",
            "commits",
            "shadow_queries",
            "wrong_receipts",
            "misses",
            "resync",
            "query_s",
            "commit_s",
            "admitted",
            "outer_rejected",
            "native_accepted",
            "high_request",
            "high_applied",
            "command",
            "actual",
            "corrected",
          )
        }
        metrics = {
          k: mean(np.concatenate([x[k] for x in trace]))
          for k in ("left_mm", "left_deg", "right_mm", "right_deg")
        }
        t["summary"].append(
          dict(
            group=g,
            round=r,
            scope=label,
            count=len(sel),
            complete=sum(x["termination"] == "complete" for x in sel),
            **d,
            rate=d["valid"] / d["main"],
            planned_rate=d["valid"] / d["planned"],
            query_errors=sum(len(x["errors"]) for x in sel),
            rmse=np.sqrt(sum(x["error_sum_sq"] for x in sel) / d["axes"])
            if d["axes"]
            else None,
            **metrics,
            wall_s=index["seconds"] if label == "all" else None,
            shared_batch_s=index.get("shared_batch_s", 0) if label == "all" else None,
          )
        )
    common = set(rounds[0]) & set(rounds[1])
    assert len(common) == 15 and "D4_030" in common
    for uid in sorted(common):
      x, y = [z[uid] for z in rounds]
      n = min(len(x["label"]), len(y["label"]))
      ix = x["label"][:n] & y["label"][:n]
      axes = x["axis"][:n] & y["axis"][:n]
      for i, d in enumerate((x, y), 1):
        for hand in ("left", "right"):
          cols = DEPS[int(hand == "right")]
          z = d["error"][:n, cols]
          t["paired15"].append(
            dict(
              group=g,
              id=uid,
              hand=hand,
              round=i,
              main=len(d["ready"]),
              overlap=n,
              own=d["label"].sum(),
              common=ix.sum(),
              own_rate=d["label"].mean(),
              lost=d["label"].sum() - ix.sum(),
              restarts=max(0, len(spans(d["ready"])) - 1),
              missing_gaps=len(spans(~d["label"])),
              first_ready=first(d["ready"]),
              first_label=first(d["label"]),
              mm=mean(d[hand + "_mm"][:n][ix]),
              deg=mean(d[hand + "_deg"][:n][ix]),
              observed_mm=mean(d[hand + "_mm"][:n]),
              observed_deg=mean(d[hand + "_deg"][:n]),
              rmse=rms(z[axes[:, cols]]),
              applied_rms=rms(d["cmd"][:n, cols][ix]),
            )
          )
    print("ONLINE AUDIT", g)
  for name, items in t.items():
    if items:
      table(DEST / (name + ".csv"), items)
  print("ONLINE AUDIT COMPLETE", len(t["constraints"]))


if __name__ == "__main__":
  main()
