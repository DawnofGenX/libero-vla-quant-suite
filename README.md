# libero-vla-quant-suite

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DawnofGenX/libero-vla-quant-suite/blob/main/notebooks/libero_vla_quant_colab.ipynb)
[![CI](https://github.com/DawnofGenX/libero-vla-quant-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/DawnofGenX/libero-vla-quant-suite/actions/workflows/ci.yml)

Dockerized **LIBERO** quantized-VLA action-precision evaluation suite with deterministic observation-aligned pairing, SHA-256 integrity hashing, and statistical CI gating via [`quant-regress`](https://github.com/DawnofGenX/quant-regress) (`v2.0.0`) + companion C++20 ONNX Runtime backend [`quant-regress-ort`](https://github.com/DawnofGenX/quant-regress-ort).

## What It Measures

1. **Closed-loop rollouts** (paired by `(task_name, init_state_idx)`): `task_success`, `episode_steps`, `step_latency_ms`.
2. **Observation-aligned 7-DoF action precision** (exact same dual-camera 256×256 RGB frames, proprioception, and flow-matching `noise_seed` across every precision arm):
   - `action_within_eps` (binary `L-inf <= eps`)
   - `action_l1_error`, `action_l2_error`, `action_linf_error`
   - `xyz_pos_mae` (dims `0:3`), `rot_mae` (dims `3:6`)
   - `gripper_flip` (discrete sign change on dim `6`)
   - `action_cosine_sim`

## Verified Headline Results (`HuggingFaceVLA/smolvla_libero`, 10 `libero_spatial` Tasks, `n=50` Paired Frames)

Full breakdown and 95% paired bootstrap CIs: [`docs/report.md`](docs/report.md).

| Arm | `action_within_eps` (ε=0.05) | `action_l1` | `action_linf` (p95) | `xyz_pos_mae` | `gripper_flip` | `cosine_sim` | Gate (`--max-drop 0.02`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`fp32`** *(ref)* | 100.0% | 0.00000 | 0.00000 (0.00000) | 0.00000 | 0.0% | 1.00000 | ref |
| **`bf16`** *(autocast)* | 98.0% | 0.00402 | 0.01668 (0.04050) | 0.00606 | **2.0%** (1/50) | 0.99847 | FAIL (exit 1) |
| **`int8_dynamic`** *(235 layers)* | **6.0%** | **0.10100** | **0.36303 (1.55854)** | **0.15612** | **8.0%** (4/50) | **0.85712** | FAIL (exit 1) |

## Quickstart (Docker — Verified Headless OSMesa)

```bash
# Build CPU/OSMesa image
docker build -t libero-vla-quant-suite:latest .

# Run unit tests inside Docker (3/3 passing)
docker run --rm libero-vla-quant-suite:latest pytest -v

# Run headless LIBERO-Spatial smoke + quant-regress diff gate
docker run --rm libero-vla-quant-suite:latest libero-vla-quant smoke --out /tmp/smoke
```

## Enabling GPU Inside Docker (`--gpus all`)

The `suite-gpu` target in [`docker-compose.yml`](docker-compose.yml) supports GPU-accelerated `OpenVLAPolicy` (`openvla-7b-finetuned-libero-spatial`) and `SmolVLAPolicy` (`bf16` / `int8` / `nf4` via `bitsandbytes`). On Ubuntu/WSL2 hosts without `nvidia-container-toolkit`:

```bash
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker compose up --build suite-gpu
```

## Note on Hardware Used in This Run

Docker CPU/OSMesa verification (`pytest` + headless `libero_spatial` smoke + 50-frame capture across all 10 tasks) ran inside `libero-vla-quant-suite:latest`. Because a Windows host process held 21.7–24.0 / 24.5 GiB of the RTX 5090 Laptop VRAM during evaluation, `HuggingFaceVLA/smolvla_libero` ran on the 24-core host CPU.
