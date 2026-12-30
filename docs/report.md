# LIBERO-Spatial Quantized-VLA Action-Precision Report

Measured using [`libero-vla-quant-suite`](../README.md) with observation-aligned pairing, closed-loop MuJoCo episodes, and strict SHA-256 hash integrity gated by [`quant-regress`](https://github.com/DawnofGenX/quant-regress) (`v2.1.0`, exit `0`/`1`/`2`).

## 0. Closed-Loop `libero_spatial` Rollouts (Colab Tesla T4, `n=20` Paired Episodes)

Executed **all 10 `libero_spatial` tasks × 2 official initial states** (`n=20` paired episodes per arm, `max_steps=200`, `n_action_steps=5`, `MUJOCO_GL=egl`, `torch 2.14.1+cu130`, `bitsandbytes`, Colab `Tesla T4 15360 MiB`) after aligning `_quat2axisangle`, 180° camera flips, chunked `policy.reset()` execution, and strict `check_success()` reporting (`e3cae71` / `91c675f`).

*(Note: The `HuggingFaceVLA/smolvla_libero` checkpoint ships `chunk_size=50, n_action_steps=1`. A 2-task `fp16` sanity check with `n_action_steps=5` achieved `2/2` success in `70`/`115` steps and cut mean step latency from `~774 ms` (`n_action_steps=1` `fp32`) to `~168 ms`.)*

| Arm | `task_success` (`n=20`) | Mean `episode_steps` | Step Latency mean (p50 / p95) | Peak VRAM | Gate vs `fp16` |
|---|---:|---:|---:|---:|---|
| **`fp16`** *(ref)* | **85.0%** (17/20) | **121.00** | **167.9 (6.1 / 814.5) ms** | 2,153 MB | ref |
| **`int8`** (`Linear8bitLt`) | **80.0%** (16/20) | 123.05 | 225.5 (6.1 / 1,119.5) ms | 2,153 MB | FAIL (1) |
| **`nf4`** (`Linear4bit`) | **55.0%** (11/20) | **147.70** | **256.9 (6.3 / 1,254.5) ms** | 2,153 MB | FAIL (1) |

### Paired Statistical Gate (`quant-regress v2.1.0 diff --max-drop 0.05`, zero manual polarity flags)

| Comparison | Metric | Baseline | Candidate | Degradation | 95% Paired Bootstrap CI | Flips (reg/rec) | Exact McNemar *p* |
|---|---|---:|---:|---:|---:|---:|---:|
| **`fp16` vs `int8`** | `task_success` (`pts`) | 85.00% | 80.00% | +5.00 pts | [0.00, 15.00] pts *(incl. 0)* | 1 / 0 | 1.00000 |
| **`fp16` vs `int8`** | `episode_steps` (raw) | 121.00 | 123.05 | +2.05 | [-3.65, 11.15] *(incl. 0)* | 6 / 7 | — |
| **`fp16` vs `int8`** | `step_latency_ms` (raw) | 168.20 | 226.24 | **+58.03 ms** | **[55.08, 61.36] ms** | **20 / 0** | — |
| **`fp16` vs `nf4`** | `task_success` (`pts`) | 85.00% | **55.00%** | **+30.00 pts** | **[5.00, 55.00] pts** | **7 / 1** | 0.07031 |
| **`fp16` vs `nf4`** | `episode_steps` (raw) | 121.00 | **147.70** | **+26.70** | **[5.15, 49.70]** | 11 / 7 | — |
| **`fp16` vs `nf4`** | `step_latency_ms` (raw) | 168.20 | **257.52** | **+89.32 ms** | **[86.73, 92.11] ms** | **20 / 0** | — |

*(Both gate runs verified SHA-256 hash integrity and exited `1`, never `2`. Note that at `n=20`, exact McNemar for `7/1` flips is `p=0.07031`, while the 95% paired bootstrap CI `[5.00, 55.00]` excludes zero; `n=20` is also sensitive to single-flip noise at `--max-drop 0.05`.)*

### Open-Loop vs. Closed-Loop Headline Contrast

- **`int8`:** Open-loop `action_within_eps` (`ε=0.05`) dropped `100.0% → 48.0%` (`-52.0 pts`), yet **closed-loop feedback recovery preserved `task_success` at `80.0%` (`16/20` vs `17/20`, `-5.0 pts`, 1/0 flip)** — losing only `wooden_cabinet__init0` while running **`20/20` episodes slower** (`+34%` mean step latency) with zero VRAM reduction.
- **`nf4`:** Open-loop `action_within_eps` collapsed to `2.0%`, and **closed-loop feedback could not recover it** — `task_success` dropped **`85.0% → 55.0%` (`-30.0 pts`, `7/1` flips)**, mean episode horizon stretched by **`+26.7` steps** (CI `[5.15, 49.70]`), and latency worsened **`+53%`** (`20/20` episodes slower) with identical `2,153 MB` activation-dominated peak VRAM.

Raw closed-loop JSONL artifacts & gate reports: [`docs/benchmarks/smolvla-closed-loop-t4/`](benchmarks/smolvla-closed-loop-t4/).

---

## Experimental Setup (Open-Loop Observation-Aligned Precision)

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
