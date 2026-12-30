from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import (
    LOWER_IS_BETTER_CLOSED_LOOP,
    LOWER_IS_BETTER_PRECISION,
    eval_action_precision,
    eval_closed_loop,
    run_gate,
    run_smoke,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="libero-vla-quant")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke", help="Run headless LIBERO-Spatial smoke test + quant-regress gate")
    p_smoke.add_argument("--out", type=Path, required=True)
    p_smoke.add_argument("--tasks", type=int, default=2)
    p_smoke.add_argument("--episodes-per-task", type=int, default=1)
    p_smoke.add_argument("--max-steps", type=int, default=10)

    p_cl = sub.add_parser("eval-closed-loop", help="Run paired closed-loop LIBERO rollouts")
    p_cl.add_argument("--suite", default="libero_spatial")
    p_cl.add_argument("--family", choices=["mock", "openvla", "smolvla"], default="openvla")
    p_cl.add_argument("--arm", choices=["fp32", "bf16", "fp16", "int8_dynamic", "int8", "nf4"], required=True)
    p_cl.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_cl.add_argument("--model-id", default=None)
    p_cl.add_argument("--episodes-per-task", type=int, default=3)
    p_cl.add_argument("--max-steps", type=int, default=220)
    p_cl.add_argument("--record-frames", type=Path, default=None)
    p_cl.add_argument("--frame-stride", type=int, default=10)
    p_cl.add_argument("--max-recorded-frames", type=int, default=240)
    p_cl.add_argument("--camera-resolution", type=int, default=256)
    p_cl.add_argument("--max-tasks", type=int, default=None)
    p_cl.add_argument("--n-action-steps", type=int, default=None)
    p_cl.add_argument("--out", type=Path, required=True)

    p_ap = sub.add_parser("eval-action-precision", help="Evaluate observation-aligned 7-DoF action precision")
    p_ap.add_argument("--frames", type=Path, required=True)
    p_ap.add_argument("--family", choices=["mock", "openvla", "smolvla"], default="openvla")
    p_ap.add_argument("--arm", choices=["fp32", "bf16", "fp16", "int8_dynamic", "int8", "nf4"], required=True)
    p_ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_ap.add_argument("--model-id", default=None)
    p_ap.add_argument("--eps", type=float, default=0.05)
    p_ap.add_argument("--out", type=Path, required=True)

    p_gate = sub.add_parser("gate", help="Gate baseline vs candidate JSONL via quant-regress diff")
    p_gate.add_argument("--baseline", type=Path, required=True)
    p_gate.add_argument("--candidate", type=Path, required=True)
    p_gate.add_argument("--mode", choices=["closed-loop", "precision"], required=True)
    p_gate.add_argument("--max-drop", type=float, default=0.05)
    p_gate.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "smoke":
        res = run_smoke(args.out, max_steps=args.max_steps, episodes_per_task=args.episodes_per_task, tasks=args.tasks)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "eval-closed-loop":
        res = eval_closed_loop(
            suite_name=args.suite,
            family=args.family,
            arm=args.arm,
            out_dir=args.out,
            model_id=args.model_id,
            device=args.device,
            episodes_per_task=args.episodes_per_task,
            max_steps=args.max_steps,
            record_frames_dir=args.record_frames,
            frame_stride=args.frame_stride,
            max_recorded_frames=args.max_recorded_frames,
            camera_resolution=args.camera_resolution,
            max_tasks=args.max_tasks,
            n_action_steps=args.n_action_steps,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "eval-action-precision":
        res = eval_action_precision(
            frames_dir=args.frames,
            family=args.family,
            arm=args.arm,
            out_dir=args.out,
            model_id=args.model_id,
            device=args.device,
            eps=args.eps,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "gate":
        lower = LOWER_IS_BETTER_CLOSED_LOOP if args.mode == "closed-loop" else LOWER_IS_BETTER_PRECISION
        return run_gate(args.baseline, args.candidate, args.out, lower_is_better=lower, max_drop=args.max_drop)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
