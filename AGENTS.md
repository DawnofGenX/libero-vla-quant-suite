# AGENTS.md

## Overview
`libero-vla-quant-suite` is a Dockerized LIBERO benchmark suite for measuring how VLA weight quantization (`BF16` vs `INT8` vs `NF4`) affects both closed-loop task success and observation-aligned 7-DoF action precision (`action_l1_error`, `action_l2_error`, `action_linf_error`, `xyz_pos_mae`, `rot_mae`, `gripper_flip`, `action_within_eps`), emitting strict `quant-regress` v2 Generic JSONL artifacts with SHA-256 `doc_hash`/`target_hash`.

## Architecture / Module Map
- `src/libero_vla_quant/env.py` — Headless LIBERO wrapper that auto-generates `~/.libero/config.yaml` (preventing interactive `input()` hangs), initializes `libero_spatial` (10 tasks + deterministic init states), handles `MUJOCO_GL=osmesa|egl`, image flipping (OpenVLA convention), and episode stepping.
- `src/libero_vla_quant/policy.py` — Unified VLA policy interface supporting `bf16`, `int8`, `nf4` (`bitsandbytes` / `torchao`), `ort_cpp` (delegating to `/home/pi/quant-regress-ort`), and `deterministic_mock` (CPU Docker CI smoke tests).
- `src/libero_vla_quant/metrics.py` — Paired 7-DoF action-precision metrics, SHA-256 hashing, and strict `quant-regress` v2 Generic JSONL writer.
- `src/libero_vla_quant/runner.py` — Executes `smoke`, `eval-closed-loop`, `eval-action-precision`, and `gate` (invoking `quant-regress diff`), including GPU thermal cooldown checks between precision arms.
- `src/libero_vla_quant/cli.py` — `libero-vla-quant` CLI entrypoint.
- `Dockerfile` — Ubuntu 24.04 + CUDA 12.8 runtime base with headless MuJoCo (`osmesa`), `robosuite`, `LIBERO`, `quant-regress`, and `libero-vla-quant-suite`.
- `docker-compose.yml` — `suite-cpu-smoke` (no GPU needed) and `suite-gpu` (NVIDIA GPU reservation + HF cache mount).
- `tests/` — Unit tests for metrics/hashing/JSONL/mock policy plus headless LIBERO environment integration check.

## Commands
```bash
# Build Docker image
docker build -t libero-vla-quant-suite:latest .

# Run tests inside Docker
docker run --rm libero-vla-quant-suite:latest pytest -v

# Run headless LIBERO-Spatial smoke + quant-regress gate inside Docker
docker run --rm libero-vla-quant-suite:latest libero-vla-quant smoke --out /tmp/smoke

# Host GPU evaluation (when docker nvidia-container-toolkit is not installed)
.venv/bin/libero-vla-quant eval-closed-loop --suite libero_spatial --arm bf16 --episodes-per-task 3 --record-frames frames/bf16 --out runs/bf16
.venv/bin/libero-vla-quant eval-action-precision --frames frames/bf16 --arm int8 --out runs/int8_precision
.venv/bin/libero-vla-quant gate --baseline runs/bf16 --candidate runs/int8 --out runs/gate_bf16_vs_int8.json
```

## Conventions & Pitfalls
- **LIBERO interactive config prompt:** Importing `libero.libero` without `~/.libero/config.yaml` triggers `input()`. Always call `ensure_libero_config()` first.
- **OpenVLA vs SmolVLA image convention:** OpenVLA expects 180° rotated agentview images (`img[::-1, ::-1]`) and `[-1, 1]` gripper actions.
- **Host Docker GPU note:** If `nvidia-container-toolkit` is not configured, Docker runs CPU/OSMesa smoke & pytest cleanly while real GPU rollouts run in the host `.venv` mirroring the Dockerfile dependencies.
- **Keep `quant-regress` core minimal:** This suite invokes `quant-regress` externally via its CLI/package and never adds heavy deps to `/home/pi/quant-regress`.
