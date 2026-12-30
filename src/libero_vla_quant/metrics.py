from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def action_metrics(
    base_action: np.ndarray,
    cand_action: np.ndarray,
    *,
    eps: float = 0.05,
) -> dict[str, float | bool]:
    base = np.asarray(base_action, dtype=np.float64).reshape(-1)
    cand = np.asarray(cand_action, dtype=np.float64).reshape(-1)
    if base.shape != cand.shape or base.size == 0:
        raise ValueError(f"Action shape mismatch: {base.shape} vs {cand.shape}")
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(cand))):
        raise ValueError("Non-finite action values encountered")

    diff = np.abs(base - cand)
    l1 = float(np.mean(diff))
    l2 = float(np.sqrt(np.mean((base - cand) ** 2)))
    linf = float(np.max(diff))
    xyz_mae = float(np.mean(diff[: min(3, diff.size)]))
    rot_mae = float(np.mean(diff[3:6])) if diff.size >= 6 else 0.0

    # Strict sign flip on final gripper dimension (dim 6 for 7-DoF LIBERO)
    if diff.size >= 7:
        sb = 1 if base[6] >= 0.0 else -1
        sc = 1 if cand[6] >= 0.0 else -1
        gripper_flip = 1.0 if sb != sc else 0.0
    else:
        gripper_flip = 0.0

    denom = float(np.linalg.norm(base) * np.linalg.norm(cand))
    if denom == 0.0:
        cos_sim = 1.0 if float(np.linalg.norm(base)) == float(np.linalg.norm(cand)) else 0.0
    else:
        cos_sim = float(np.clip(np.dot(base, cand) / denom, -1.0, 1.0))

    return {
        "action_within_eps": bool(linf <= eps),
        "action_l1_error": l1,
        "action_l2_error": l2,
        "action_linf_error": linf,
        "xyz_pos_mae": xyz_mae,
        "rot_mae": rot_mae,
        "gripper_flip": gripper_flip,
        "action_cosine_sim": cos_sim,
    }


def make_generic_record(
    *,
    item_id: str,
    task: str,
    metric: str,
    value: float | bool,
    doc_hash: str,
    target_hash: str,
    filter_name: str = "none",
) -> dict:
    rec: dict = {
        "id": item_id,
        "task": task,
        "filter": filter_name,
        "metric": metric,
        "doc_hash": doc_hash,
        "target_hash": target_hash,
    }
    if isinstance(value, bool):
        rec["correct"] = value
    else:
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite score for {item_id}/{metric}: {value!r}")
        rec["score"] = fval
    return rec


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
