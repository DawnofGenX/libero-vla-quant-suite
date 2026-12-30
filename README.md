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

## Verified Headline Results (`HuggingFaceVLA/smolvla_libero`, All 10 `libero_spatial` Tasks)

Full breakdown, exact McNemar *p*-values, and 95% paired bootstrap CIs: [`docs/report.md`](docs/report.md).

### Closed-Loop Rollouts — Colab Tesla T4 (`15 GB`, `n=20` Paired Episodes, `n_action_steps=5`, `max_steps=200`)

| Arm | `task_success` | Mean `episode_steps` | Latency mean (p50 / p95) | Peak VRAM | Gate vs `fp16` (`quant-regress v2.1.0`) |
|---|---:|---:|---:|---:|---|
| **`fp16`** *(ref)* | **85.0%** (17/20) | **121.00** | **167.9 (6.1 / 814.5) ms** | 2,153 MB | ref |
| **`int8`** (`bnb`) | **80.0%** (16/20) | 123.05 | 225.5 (6.1 / 1,119.5) ms | 2,153 MB | FAIL (1) — 20/0 slower |
| **`nf4`** (`bnb`) | **55.0%** (11/20) | **147.70** | **256.9 (6.3 / 1,254.5) ms** | 2,153 MB | FAIL (1) — 7/1 flips, `p=0.070`, 20/0 slower |

> **Key finding:** Closed-loop feedback recovered most of `int8`'s open-loop action drift (`48%` within-ε → `80%` task success, `-5 pts`), whereas `nf4` (`2%` within-ε) collapsed **`85% → 55%` (`-30 pts`, 95% CI `[5, 55]`)** while running **`1.53×` slower** with **zero VRAM reduction** (`2,153 MB` peak across all three arms).

### Open-Loop Action Precision — RTX 5090 Laptop GPU (`sm_120`, 24 GB, `n=50` Paired Frames)

| Arm | `action_within_eps` (ε=0.05) | `action_l1` | `action_linf` (p95) | `xyz_pos_mae` | `gripper_flip` | `cosine_sim` | Latency mean (p50) | Gate (`--max-drop 0.02`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`bf16`** *(ref)* | 100.0% | 0.00000 | 0.00000 (0.00000) | 0.00000 | 0.0% | 1.00000 | **224.9 (210.6) ms** | ref |
| **`int8`** (`bnb`, 232 layers) | **48.0%** | 0.03214 | 0.13870 (0.16804) | 0.04181 | **4.0%** (2/50) | 0.93986 | 338.0 (313.9) ms | FAIL (exit 1) |
| **`nf4`** (`bnb`, 232 layers) | **2.0%** | **0.08168** | **0.28581 (0.56801)** | **0.15736** | **2.0%** (1/50) | 0.92661 | 304.8 (301.3) ms | FAIL (exit 1) |

### Host 24-Core CPU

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

Docker CPU/OSMesa verification (`pytest` + headless `libero_spatial` smoke + 50-frame capture across all 10 tasks) ran inside `libero-vla-quant-suite:latest`. The CPU `FP32`/`BF16`/`INT8_dynamic` ladder ran on the 24-core host CPU, and the GPU `BF16`/`bitsandbytes INT8`/`NF4` ladder ran on the **RTX 5090 Laptop GPU (`sm_120`, 24 GB)** once VRAM opened up.

## Precision & Reliability Eval Suite

Every 7-DoF precision metric emitted by `libero-vla-quant-suite` (`action_l1_error`, `action_l2_error`, `action_linf_error`, `xyz_pos_mae`, `rot_mae`, `gripper_flip`, `episode_steps`, `step_latency_ms`) is natively recognized in [`quant-regress`](https://github.com/DawnofGenX/quant-regress) `v2.1.0+` with zero manual polarity flags.

| Repository | Layer | Headline Result |
|---|---|---|
| **[`quant-regress`](https://github.com/DawnofGenX/quant-regress)** (`PyPI 2.1.0`) | Zero-GPU paired CI gate + BFCL v3/v4 adapter | `Qwen3-4B` Weight×KV: `15/0` one-way abstention collapse on `irrelevance` |
| **[`mcp-chaos`](https://github.com/DawnofGenX/mcp-chaos)** (`PyPI 0.1.0`) | Wire-level JSON-RPC fault-injection proxy + Inspect AI plugin | `Qwen3-4B` Colab T4: `95% → 65%` pass (`p=0.03125`), unauthorized `$5,000` transfer |
| **[`quant-regress-ort`](https://github.com/DawnofGenX/quant-regress-ort)** (C++20) | ONNX Runtime `v1.32.0` CPU/CUDA precision backend | `2.67×` CPU QDQ INT8 ResNet-18 speedup vs. CUDA `Memcpy` fallback |
| **[`libero-vla-quant-suite`](https://github.com/DawnofGenX/libero-vla-quant-suite)** (Docker/OSMesa) | Observation-aligned + closed-loop LIBERO quantized-VLA suite | Closed-loop T4: `85% → 80% → 55%`; Open-loop RTX 5090: `100% → 48% → 2%` |
