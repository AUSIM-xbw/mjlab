"""Immutable benchmark source identities. Reject matching recordings before sampling."""

import json
import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[4] / "configs/mz2603_validation_68.json"
LOCK = json.loads(MANIFEST.read_text())
RECORDINGS = LOCK["recordings"]
HASHES = {
  r[k] for r in RECORDINGS for k in ("sha256", "segment_sha256", "input_sha256")
}
SESSIONS = {r["session"] for r in RECORDINGS}
if LOCK["split"] != "validation" or len(RECORDINGS) != 68 or len(SESSIONS) != 67:
  raise ValueError("Incomplete MZ2603 validation holdout")
TOKEN = re.compile(r"\d{12}_[0-9A-Za-z]{8}|[a-fA-F0-9]{64}")


def reject_validation(row):
  # A repack may have a new file hash. Match the session in capture names,
  # source paths and parts as well. A local numeric ID alone is not a source.
  tokens = {t.upper() if "_" in t else t.lower() for t in TOKEN.findall(str(row))}
  if tokens.intersection(SESSIONS | HASHES) or row.get("split", "train") != "train":
    raise ValueError(f"Held-out recording in training input {row.get('id')}")
