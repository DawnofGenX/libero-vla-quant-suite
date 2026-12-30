from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .env import LiberoSuiteEnv
from .metrics import action_metrics, make_generic_record, sha256_bytes, sha256_json, write_jsonl
from .policy import DeterministicMockPolicy, OpenVLAPolicy, SmolVLAPolicy, VLAPolicy

LOWER_IS_BETTER_CLOSED_LOOP = "episode_steps,step_latency_ms"
LOWER_IS_BETTER_PRECISION = "action_l1_error,action_l2_error,action_linf_error,xyz_pos_mae,rot_mae,gripper_flip"


def gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out.splitlines()[0]) if out else None
    except Exception:
        return None


def wait_for_cooldown(max_temp_c: float = 72.0, min_sleep_s: float = 10.0, max_wait_s: float = 120.0) -> None:
    time.sleep(min_sleep_s)
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        temp = gpu_temp_c()
        if temp is None or temp <= max_temp_c:
            return
        print(f"GPU cooldown: {temp:.0f}°C > {max_temp_c:.0f}°C, waiting 10s...", flush=True)
        time.sleep(10.0)


def run_gate(
    baseline_path: Path,
    candidate_path: Path,
    report_path: Path,
    *,
    lower_is_better: str,
    max_drop: float = 0.05,
    quant_regress_python: str | None = None,
) -> int:
    py = quant_regress_python or sys.executable
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        py,
        "-m",
        "quant_regress.cli",
        "diff",
        str(baseline_path),
        str(candidate_path),
        "--max-drop",
        str(max_drop),
        "--lower-is-better",
        lower_is_better,
        "--report",
        str(report_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode not in (0, 1):
        raise RuntimeError(f"quant-regress diff failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    return res.returncode


def run_smoke(out_dir: Path, *, max_steps: int = 12, episodes_per_task: int = 1, tasks: int = 2) -> dict:
    """Headless LIBERO-Spatial smoke test verifying env reset/step, paired hashing,
    action-precision drift metrics, and quant-regress diff gating with zero downloads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = LiberoSuiteEnv("libero_spatial", camera_resolution=128)
    try:
        base_policy = DeterministicMockPolicy(arm="bf16", noise_scale=0.0, seed=0)
        cand_policy = DeterministicMockPolicy(arm="int8_sim", noise_scale=0.08, seed=7)

        base_cl_recs: list[dict] = []
        cand_cl_recs: list[dict] = []
        base_ap_recs: list[dict] = []
        cand_ap_recs: list[dict] = []
        drift_summary: list[dict[str, float | bool]] = []

        for task_id in range(min(tasks, env.n_tasks)):
            task_name, instruction, n_init = env.get_task_info(task_id)
            for ep_idx in range(min(episodes_per_task, n_init)):
                obs, lang, init_bytes = env.reset_task(task_id, ep_idx)
                item_id = f"{task_name}__init{ep_idx}"
                doc_hash = sha256_bytes(f"{task_name}:{ep_idx}:".encode("utf-8") + init_bytes)
                target_hash = sha256_json({"task": task_name, "instruction": lang})

                b_done = False
                b_lat: list[float] = []
                saved_frames: list[tuple[int, dict[str, np.ndarray], np.ndarray]] = []
                for step in range(max_steps):
                    b_act, dt = base_policy.predict_action(obs, lang)
                    b_lat.append(dt)
                    saved_frames.append((step, obs, b_act))
                    obs, _r, done, _info = env.step(b_act)
                    if done:
                        b_done = True
                        break
                b_steps = len(b_lat)

                # Candidate closed-loop rollout on the exact same init state
                obs_c, _, _ = env.reset_task(task_id, ep_idx)
                c_done = False
                c_lat: list[float] = []
                for _step in range(max_steps):
                    c_act, dt = cand_policy.predict_action(obs_c, lang)
                    c_lat.append(dt)
                    obs_c, _r, done, _info = env.step(c_act)
                    if done:
                        c_done = True
                        break
                c_steps = len(c_lat)

                base_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="task_success", value=b_done, doc_hash=doc_hash, target_hash=target_hash))
                cand_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="task_success", value=c_done, doc_hash=doc_hash, target_hash=target_hash))
                base_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="episode_steps", value=float(b_steps), doc_hash=doc_hash, target_hash=target_hash))
                cand_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="episode_steps", value=float(c_steps), doc_hash=doc_hash, target_hash=target_hash))
                base_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="step_latency_ms", value=float(np.mean(b_lat)), doc_hash=doc_hash, target_hash=target_hash))
                cand_cl_recs.append(make_generic_record(item_id=item_id, task="libero_spatial", metric="step_latency_ms", value=float(np.mean(c_lat)), doc_hash=doc_hash, target_hash=target_hash))

                # Observation-aligned action precision on the exact same frames
                for step_idx, frame_obs, ref_act in saved_frames:
                    fid = f"{item_id}__step{step_idx:03d}"
                    fhash = sha256_bytes(frame_obs["image"].tobytes() + frame_obs["state"].tobytes())
                    thash = sha256_json({"ref_action": [round(float(x), 6) for x in ref_act]})
                    c_act, _ = cand_policy.predict_action(frame_obs, lang)
                    m = action_metrics(ref_act, c_act, eps=0.05)
                    drift_summary.append(m)
                    base_self = action_metrics(ref_act, ref_act, eps=0.05)
                    for k, v in base_self.items():
                        base_ap_recs.append(make_generic_record(item_id=fid, task="libero_spatial_action", metric=k, value=v, doc_hash=fhash, target_hash=thash))
                    for k, v in m.items():
                        cand_ap_recs.append(make_generic_record(item_id=fid, task="libero_spatial_action", metric=k, value=v, doc_hash=fhash, target_hash=thash))
    finally:
        env.close()

    base_cl = out_dir / "closed_loop_baseline.jsonl"
    cand_cl = out_dir / "closed_loop_candidate.jsonl"
    base_ap = out_dir / "action_precision_baseline.jsonl"
    cand_ap = out_dir / "action_precision_candidate.jsonl"
    write_jsonl(base_cl, base_cl_recs)
    write_jsonl(cand_cl, cand_cl_recs)
    write_jsonl(base_ap, base_ap_recs)
    write_jsonl(cand_ap, cand_ap_recs)

    cl_exit = run_gate(base_cl, cand_cl, out_dir / "gate_closed_loop.json", lower_is_better=LOWER_IS_BETTER_CLOSED_LOOP, max_drop=1.0)
    ap_exit = run_gate(base_ap, cand_ap, out_dir / "gate_action_precision.json", lower_is_better=LOWER_IS_BETTER_PRECISION, max_drop=0.02)

    summary = {
        "mode": "smoke",
        "suite": "libero_spatial",
        "tasks_tested": tasks,
        "frames_aligned": len(drift_summary),
        "closed_loop_gate_exit": cl_exit,
        "action_precision_gate_exit": ap_exit,
        "mean_action_l1": float(np.mean([d["action_l1_error"] for d in drift_summary])),
        "mean_action_linf": float(np.mean([d["action_linf_error"] for d in drift_summary])),
        "gripper_flip_rate": float(np.mean([d["gripper_flip"] for d in drift_summary])),
        "within_eps_rate": float(np.mean([1.0 if d["action_within_eps"] else 0.0 for d in drift_summary])),
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_policy(
    family: str,
    arm: str,
    model_id: str | None = None,
    device: str = "auto",
    n_action_steps: int | None = None,
) -> VLAPolicy:
    if family == "mock":
        noise = {"fp32": 0.0, "bf16": 0.0, "int8": 0.03, "int8_dynamic": 0.03, "nf4": 0.08}.get(arm, 0.0)
        return DeterministicMockPolicy(arm=arm, noise_scale=noise, seed=42)
    if family == "openvla":
        return OpenVLAPolicy(
            model_id=model_id or "openvla/openvla-7b-finetuned-libero-spatial",
            arm=arm,
        )
    if family == "smolvla":
        return SmolVLAPolicy(
            model_id=model_id or "HuggingFaceVLA/smolvla_libero",
            arm=arm,
            device=device,
            n_action_steps=n_action_steps,
        )
    raise ValueError(f"Unknown policy family: {family}")


def eval_closed_loop(
    *,
    suite_name: str,
    family: str,
    arm: str,
    out_dir: Path,
    model_id: str | None = None,
    device: str = "auto",
    episodes_per_task: int = 3,
    max_steps: int = 220,
    record_frames_dir: Path | None = None,
    frame_stride: int = 10,
    max_recorded_frames: int = 240,
    camera_resolution: int = 256,
    max_tasks: int | None = None,
    n_action_steps: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if record_frames_dir is not None:
        record_frames_dir.mkdir(parents=True, exist_ok=True)

    rotate_180 = family in ("openvla", "smolvla")
    # Load policy before constructing the MuJoCo/robosuite env so torch/lerobot/triton
    # initialize before libOSMesa/numba load LLVM symbols (avoids libLLVM SIGSEGV).
    policy = load_policy(family, arm, model_id=model_id, device=device, n_action_steps=n_action_steps)
    env = LiberoSuiteEnv(suite_name, camera_resolution=camera_resolution, rotate_180=rotate_180)

    records: list[dict] = []
    frame_index: list[dict] = []
    latencies: list[float] = []
    successes = 0
    total_eps = 0

    try:
        n_tasks_to_run = min(env.n_tasks, max_tasks) if max_tasks is not None else env.n_tasks
        for task_id in range(n_tasks_to_run):
            task_name, instruction, n_init = env.get_task_info(task_id)
            for ep_idx in range(min(episodes_per_task, n_init)):
                obs, lang, init_bytes = env.reset_task(task_id, ep_idx)
                policy.reset()
                item_id = f"{task_name}__init{ep_idx}"
                doc_hash = sha256_bytes(f"{task_name}:{ep_idx}:".encode("utf-8") + init_bytes)
                target_hash = sha256_json({"task": task_name, "instruction": lang})

                ep_lat: list[float] = []
                done = False
                for step in range(max_steps):
                    import torch as _torch

                    _torch.manual_seed(task_id * 10000 + ep_idx * 1000 + step)
                    act, dt = policy.predict_action(obs, lang, reset_queue=False)
                    ep_lat.append(dt)
                    latencies.append(dt)

                    if (
                        record_frames_dir is not None
                        and step % frame_stride == 0
                        and len(frame_index) < max_recorded_frames
                    ):
                        fid = f"{item_id}__step{step:03d}"
                        npz_path = record_frames_dir / f"{fid}.npz"
                        np.savez_compressed(
                            npz_path,
                            image=obs["image"],
                            wrist_image=obs["wrist_image"],
                            state=obs["state"],
                            ref_action=act.astype(np.float32),
                        )
                        fhash = sha256_bytes(obs["image"].tobytes() + obs["state"].tobytes())
                        frame_index.append(
                            {
                                "id": fid,
                                "task": task_name,
                                "instruction": lang,
                                "file": npz_path.name,
                                "doc_hash": fhash,
                                "noise_seed": task_id * 10000 + ep_idx * 1000 + step,
                                "ref_action": [float(x) for x in act],
                            }
                        )

                    obs, _r, is_done, info = env.step(act)
                    if bool(info.get("is_success", False)):
                        done = True
                        break
                    if is_done:
                        done = False
                        break

                total_eps += 1
                if done:
                    successes += 1
                steps = len(ep_lat)
                mean_lat = float(np.mean(ep_lat)) if ep_lat else 0.0
                records.append(make_generic_record(item_id=item_id, task=suite_name, metric="task_success", value=done, doc_hash=doc_hash, target_hash=target_hash))
                records.append(make_generic_record(item_id=item_id, task=suite_name, metric="episode_steps", value=float(steps), doc_hash=doc_hash, target_hash=target_hash))
                records.append(make_generic_record(item_id=item_id, task=suite_name, metric="step_latency_ms", value=mean_lat, doc_hash=doc_hash, target_hash=target_hash))
                print(f"[{arm}] {item_id}: success={done} steps={steps} mean_lat={mean_lat:.1f}ms", flush=True)
    finally:
        env.close()

    write_jsonl(out_dir / "closed_loop.jsonl", records)
    if record_frames_dir is not None:
        (record_frames_dir / "index.json").write_text(json.dumps(frame_index, indent=2), encoding="utf-8")

    summary = {
        "suite": suite_name,
        "policy": policy.name,
        "family": family,
        "arm": arm,
        "n_action_steps": getattr(policy, "n_action_steps", None),
        "episodes": total_eps,
        "successes": successes,
        "success_rate": successes / max(1, total_eps),
        "step_latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "step_latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "step_latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "peak_vram_mb": policy.memory_mb(),
        "recorded_frames": len(frame_index),
        "gpu_temp_after_c": gpu_temp_c(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def eval_action_precision(
    *,
    frames_dir: Path,
    family: str,
    arm: str,
    out_dir: Path,
    model_id: str | None = None,
    device: str = "auto",
    eps: float = 0.05,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((frames_dir / "index.json").read_text(encoding="utf-8"))
    policy = load_policy(family, arm, model_id=model_id, device=device)

    base_recs: list[dict] = []
    cand_recs: list[dict] = []
    metrics_list: list[dict[str, float | bool]] = []
    latencies: list[float] = []

    for idx_i, entry in enumerate(index):
        data = np.load(frames_dir / entry["file"])
        obs = {
            "image": data["image"],
            "wrist_image": data["wrist_image"],
            "state": data["state"],
        }
        ref_act = np.asarray(entry["ref_action"], dtype=np.float64)
        import torch as _torch

        _torch.manual_seed(int(entry.get("noise_seed", idx_i)))
        cand_act, dt = policy.predict_action(obs, entry["instruction"])
        latencies.append(dt)

        thash = sha256_json({"ref_action": [round(float(x), 6) for x in ref_act]})
        m = action_metrics(ref_act, cand_act, eps=eps)
        metrics_list.append(m)
        b_self = action_metrics(ref_act, ref_act, eps=eps)
        for k, v in b_self.items():
            base_recs.append(make_generic_record(item_id=entry["id"], task="action_precision", metric=k, value=v, doc_hash=entry["doc_hash"], target_hash=thash))
        for k, v in m.items():
            cand_recs.append(make_generic_record(item_id=entry["id"], task="action_precision", metric=k, value=v, doc_hash=entry["doc_hash"], target_hash=thash))

    write_jsonl(out_dir / "baseline.jsonl", base_recs)
    write_jsonl(out_dir / "candidate.jsonl", cand_recs)

    summary = {
        "policy": policy.name,
        "family": family,
        "arm": arm,
        "n_frames": len(index),
        "eps": eps,
        "action_within_eps_rate": float(np.mean([1.0 if x["action_within_eps"] else 0.0 for x in metrics_list])),
        "action_l1_mean": float(np.mean([x["action_l1_error"] for x in metrics_list])),
        "action_l2_mean": float(np.mean([x["action_l2_error"] for x in metrics_list])),
        "action_linf_mean": float(np.mean([x["action_linf_error"] for x in metrics_list])),
        "action_linf_p95": float(np.percentile([x["action_linf_error"] for x in metrics_list], 95)),
        "xyz_pos_mae_mean": float(np.mean([x["xyz_pos_mae"] for x in metrics_list])),
        "rot_mae_mean": float(np.mean([x["rot_mae"] for x in metrics_list])),
        "gripper_flip_rate": float(np.mean([x["gripper_flip"] for x in metrics_list])),
        "action_cosine_sim_mean": float(np.mean([x["action_cosine_sim"] for x in metrics_list])),
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "peak_vram_mb": policy.memory_mb(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
