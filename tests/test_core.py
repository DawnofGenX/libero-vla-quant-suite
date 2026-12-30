from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from libero_vla_quant.env import _quat2axisangle, ensure_libero_config
from libero_vla_quant.metrics import action_metrics, make_generic_record, write_jsonl
from libero_vla_quant.policy import DeterministicMockPolicy
from libero_vla_quant.runner import LOWER_IS_BETTER_PRECISION, run_gate


def test_action_metrics_identity_and_drift() -> None:
    base = np.array([0.1, -0.2, 0.3, 0.0, 0.05, -0.05, 1.0])
    same = action_metrics(base, base, eps=0.01)
    assert same["action_within_eps"] is True
    assert same["action_l1_error"] == 0.0
    assert same["gripper_flip"] == 0.0
    assert pytest.approx(same["action_cosine_sim"], abs=1e-9) == 1.0

    cand = np.array([0.2, -0.2, 0.3, 0.0, 0.15, -0.05, -1.0])
    drift = action_metrics(base, cand, eps=0.05)
    assert drift["action_within_eps"] is False
    assert pytest.approx(drift["xyz_pos_mae"], abs=1e-9) == 0.1 / 3.0
    assert pytest.approx(drift["rot_mae"], abs=1e-9) == 0.1 / 3.0
    assert drift["gripper_flip"] == 1.0
    assert pytest.approx(drift["action_linf_error"], abs=1e-9) == 2.0


def test_ensure_libero_config_noninteractive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / ".libero"
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(cfg_dir))
    fake_root = tmp_path / "LIBERO"
    (fake_root / "libero" / "bddl_files").mkdir(parents=True)
    out = ensure_libero_config(fake_root)
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "bddl_files" in text
    assert "init_states" in text


def test_mock_policy_determinism_and_gate(tmp_path: Path) -> None:
    obs = {
        "image": np.zeros((128, 128, 3), dtype=np.uint8),
        "wrist_image": np.zeros((128, 128, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
    }
    p1 = DeterministicMockPolicy(arm="bf16", noise_scale=0.0, seed=0)
    p2 = DeterministicMockPolicy(arm="int8", noise_scale=0.1, seed=1)
    a1, _ = p1.predict_action(obs, "pick up the black bowl")
    a1b, _ = p1.predict_action(obs, "pick up the black bowl")
    np.testing.assert_array_equal(a1, a1b)

    base_recs, cand_recs = [], []
    for i in range(10):
        a_ref, _ = p1.predict_action(obs, f"task {i}")
        a_cand, _ = p2.predict_action(obs, f"task {i}")
        for k, v in action_metrics(a_ref, a_ref, eps=0.05).items():
            base_recs.append(make_generic_record(item_id=f"f{i}", task="ap", metric=k, value=v, doc_hash="h", target_hash="t"))
        for k, v in action_metrics(a_ref, a_cand, eps=0.05).items():
            cand_recs.append(make_generic_record(item_id=f"f{i}", task="ap", metric=k, value=v, doc_hash="h", target_hash="t"))

    bp = tmp_path / "base.jsonl"
    cp = tmp_path / "cand.jsonl"
    rp = tmp_path / "report.json"
    write_jsonl(bp, base_recs)
    write_jsonl(cp, cand_recs)
    rc = run_gate(bp, cp, rp, lower_is_better=LOWER_IS_BETTER_PRECISION, max_drop=0.02)
    assert rc in (0, 1)
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert rep["verdict"] in ("pass", "fail")
    assert "metrics" in rep or "comparisons" in rep or "verdict" in rep


def test_quat2axisangle_matches_lerobot() -> None:
    np.testing.assert_allclose(_quat2axisangle(np.array([0.0, 0.0, 0.0, 1.0])), np.zeros(3), atol=1e-6)
    s = np.sin(np.pi / 4.0)
    c = np.cos(np.pi / 4.0)
    aa = _quat2axisangle(np.array([0.0, 0.0, s, c]))
    np.testing.assert_allclose(aa, np.array([0.0, 0.0, np.pi / 2.0]), atol=1e-5)


def test_policy_reset_and_reset_queue_signature() -> None:
    obs = {
        "image": np.zeros((128, 128, 3), dtype=np.uint8),
        "wrist_image": np.zeros((128, 128, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
    }
    p = DeterministicMockPolicy(arm="bf16", noise_scale=0.0, seed=0)
    p.reset()
    a1, _ = p.predict_action(obs, "pick up the bowl", reset_queue=False)
    a2, _ = p.predict_action(obs, "pick up the bowl", reset_queue=True)
    np.testing.assert_array_equal(a1, a2)
