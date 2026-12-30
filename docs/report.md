# LIBERO-Spatial Quantized-VLA Action-Precision Report

Measured using [`libero-vla-quant-suite`](../README.md) with observation-aligned pairing and strict SHA-256 hash integrity gated by [`quant-regress`](https://github.com/DawnofGenX/quant-regress) (`v2.0.0`, exit `0`/`1`/`2`).

## Experimental Setup

- **Policy:** `HuggingFaceVLA/smolvla_libero` (`604.93 M` parameters, flow-matching VLA fine-tuned on LIBERO).
- **Benchmark:** All **10 tasks** of `libero_spatial` (1 official initial state × 5 steps = **50 real paired 256×256 dual-camera observations + 8-D proprioception** captured in headless MuJoCo `3.2.7` / `robosuite 1.4.1` via Docker OSMesa).
- **Deterministic pairing:** Identical per-frame flow-matching `noise_seed` across all arms so diffs measure **pure quantization drift**, not stochastic sampling noise.
- **Tolerance:** `eps = 0.05` (max single-axis `L-inf` tolerance for `action_within_eps`).
- **Attention-projection exclusion:** LeRobot `0.4.3`'s `forward_attn_layer` reads `q_proj.weight.dtype` directly, so `q_proj`/`k_proj`/`v_proj`/`o_proj` are excluded from weight quantization across both CPU `int8_dynamic` (`235` quantized Linear layers) and CUDA `bitsandbytes` `int8`/`nf4` (`232` quantized Linear layers with `in/out >= 128`).

---

## 1. RTX 5090 Laptop GPU (`sm_120`, 24 GB) — `BF16` vs `bitsandbytes INT8` vs `NF4`

Measured with 2 warmup iterations excluded from timing stats (`torch 2.8.0+cu128`, `bitsandbytes 0.51.0`).

| Arm | Quant Layers | `within_eps` (ε=0.05) | `action_l1` | `action_l2` | `action_linf` (p95) | `xyz_pos_mae` | `rot_mae` | `gripper_flip` | `cosine_sim` | Latency mean (p50) | Peak VRAM | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`bf16`** *(ref)* | 0 | 100.0% | 0.00000 | 0.00000 | 0.00000 (0.00000) | 0.00000 | 0.00000 | 0.0% | 1.00000 | **224.9 (210.6) ms** | 2,153 MB | ref |
| **`int8`** (`Linear8bitLt`) | 232 | **48.0%** | 0.03214 | 0.05796 | 0.13870 (0.16804) | 0.04181 | 0.00490 | **4.0%** (2/50) | 0.93986 | 338.0 (313.9) ms | 2,161 MB | FAIL (1) |
| **`nf4`** (`Linear4bit`) | 232 | **2.0%** | **0.08168** | **0.12975** | **0.28581 (0.56801)** | **0.15736** | 0.01389 | **2.0%** (1/50) | 0.92661 | 304.8 (301.3) ms | 2,161 MB | FAIL (1) |

### Paired Statistical Gate (`quant-regress diff --max-drop 0.02`, RTX 5090 GPU)

#### `bf16` vs `int8` (exit `1` — FAIL, zero hash/schema errors)

| Metric | Baseline | Candidate | Degradation | 95% Paired Bootstrap CI | Verdict |
|---|---:|---:|---:|---:|---|
| `action_within_eps` (`pts`) | 100.0% | **48.0%** | **+52.00** | **[38.00, 66.00]** | **FAIL** |
| `action_cosine_sim` (`raw`) | 1.0000 | 0.9399 | +0.0601 | [0.0019, 0.1525] | FAIL |
| `action_l1_error` (`raw`) | 0.0000 | 0.0321 | +0.0321 | [0.0173, 0.0535] | FAIL |
| `action_l2_error` (`raw`) | 0.0000 | 0.0580 | +0.0580 | [0.0265, 0.1032] | FAIL |
| `action_linf_error` (`raw`) | 0.0000 | 0.1387 | +0.1387 | [0.0562, 0.2576] | FAIL |
| `xyz_pos_mae` (`raw`) | 0.0000 | 0.0418 | +0.0418 | [0.0337, 0.0523] | FAIL |
| `rot_mae` (`raw`) | 0.0000 | 0.0049 | +0.0049 | [0.0041, 0.0059] | PASS |
| `gripper_flip` (`raw`) | 0.0000 | **0.0400** | +0.0400 | [0.0000, 0.1000] | FAIL |

#### `bf16` vs `nf4` (exit `1` — FAIL, zero hash/schema errors)

| Metric | Baseline | Candidate | Degradation | 95% Paired Bootstrap CI | Verdict |
|---|---:|---:|---:|---:|---|
| `action_within_eps` (`pts`) | 100.0% | **2.0%** | **+98.00** | **[94.00, 100.00]** | **FAIL** |
| `action_cosine_sim` (`raw`) | 1.0000 | 0.9266 | +0.0734 | [0.0305, 0.1467] | FAIL |
| `action_l1_error` (`raw`) | 0.0000 | **0.0817** | +0.0817 | [0.0657, 0.1019] | FAIL |
| `action_l2_error` (`raw`) | 0.0000 | **0.1297** | +0.1297 | [0.1028, 0.1648] | FAIL |
| `action_linf_error` (`raw`) | 0.0000 | **0.2858** | +0.2858 | [0.2213, 0.3743] | FAIL |
| `xyz_pos_mae` (`raw`) | 0.0000 | **0.1574** | +0.1574 | [0.1326, 0.1841] | FAIL |
| `rot_mae` (`raw`) | 0.0000 | 0.0139 | +0.0139 | [0.0119, 0.0162] | PASS |
| `gripper_flip` (`raw`) | 0.0000 | 0.0200 | +0.0200 | [0.0000, 0.0600] | PASS |

---

## 2. Host 24-Core CPU — `FP32` vs `BF16` vs `INT8_dynamic`

*(Initial CPU baseline captured while Windows host temporarily occupied 21.7–24.0 / 24.5 GiB GPU VRAM.)*

| Arm | Quant Layers | `within_eps` (ε=0.05) | `action_l1` | `action_l2` | `action_linf` (p95) | `xyz_pos_mae` | `rot_mae` | `gripper_flip` | `cosine_sim` | Latency mean (p50) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`fp32`** *(ref)* | 0 | 100.0% | 0.00000 | 0.00000 | 0.00000 (0.00000) | 0.00000 | 0.00000 | 0.0% | 1.00000 | 1,858.4 (1,659.0) ms | ref |
| **`bf16`** *(autocast)* | 0 | 98.0% | 0.00402 | 0.00706 | 0.01668 (0.04050) | 0.00606 | 0.00065 | **2.0%** (1/50) | 0.99847 | 2,284.1 (2,096.9) ms | FAIL (1) |
| **`int8_dynamic`** | 235 | **6.0%** | **0.10100** | **0.15943** | **0.36303 (1.55854)** | **0.15612** | **0.02410** | **8.0%** (4/50) | **0.85712** | 2,047.9 (1,658.1) ms | FAIL (1) |

## Key Takeaways

1. **On a 605M VLA, `bitsandbytes` `INT8`/`NF4` hurts both speed *and* precision:** On RTX 5090, `int8` (`338.0 ms`) and `nf4` (`304.8 ms`) were **1.50× and 1.36× slower** than native `bf16` (`224.9 ms`) — with `bitsandbytes` warning that `gemm_4bit` falls back on inner dim `K=480` (not divisible by blocksize 64) — while collapsing `action_within_eps` to **`48%`** (`int8`) and **`2%`** (`nf4`). Peak activation-dominated VRAM stayed virtually flat (`2,153 → 2,161 MB`).
2. **Quantization corrupts translation (`xyz`) far more than rotation:** On GPU `nf4` and CPU `int8_dynamic`, `xyz_pos_mae` reached **`0.1574` / `0.1561`** (`~6–11×` larger than `rot_mae` at `0.0139` / `0.0241`).
3. **Every reduced-precision arm introduces discrete gripper polarity flips:** `bf16` vs `fp32` flipped the gripper on **2%** (1/50) of frames; GPU `int8` flipped **4%** (2/50); GPU `nf4` flipped **2%** (1/50); CPU `int8_dynamic` flipped **8%** (4/50).
4. **Zero-GPU CI gating works identically across CPU & GPU artifacts:** All four `quant-regress diff` runs verified strict SHA-256 `doc_hash`/`target_hash` integrity and exited `1` (never `2`).

Raw JSONL artifacts & gate reports: `runs/smolvla_libero_spatial_gpu_rtx5090/` and `runs/smolvla_libero_spatial/`.
