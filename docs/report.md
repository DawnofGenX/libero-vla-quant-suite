# LIBERO-Spatial Quantized-VLA Action-Precision Report

Measured using [`libero-vla-quant-suite`](../README.md) with observation-aligned pairing and strict SHA-256 hash integrity gated by [`quant-regress`](https://github.com/DawnofGenX/quant-regress) (`v2.0.0`, exit `0`/`1`/`2`).

## Experimental Setup

- **Policy:** `HuggingFaceVLA/smolvla_libero` (`604.93 M` parameters, flow-matching VLA fine-tuned on LIBERO).
- **Benchmark:** All **10 tasks** of `libero_spatial` (1 official initial state × 5 steps = **50 real paired 256×256 dual-camera observations + 8-D proprioception** captured in headless MuJoCo `3.2.7` / `robosuite 1.4.1` via Docker OSMesa).
- **Deterministic pairing:** Identical per-frame flow-matching `noise_seed` across all arms so diffs measure **pure quantization drift**, not stochastic sampling noise.
- **Tolerance:** `eps = 0.05` (max single-axis `L-inf` tolerance for `action_within_eps`).
- **Hardware disclosure:** Docker image (`libero-vla-quant-suite:latest`) was verified end-to-end on CPU/OSMesa (`pytest` 3/3 + headless `libero-vla-quant smoke`). Because a Windows host process occupied **21.7–24.0 / 24.5 GiB** of the RTX 5090 Laptop VRAM during this session, `HuggingFaceVLA/smolvla_libero` ran on the 24-core / 22 GiB RAM host CPU. GPU `OpenVLAPolicy` / `SmolVLAPolicy` CUDA & `bitsandbytes` (`int8`/`nf4`) arms and `docker-compose.yml`'s `suite-gpu` service are ready once VRAM and `nvidia-container-toolkit` are available.
- **Quantization note for `int8_dynamic`:** Direct `torch.ao.nn.quantized.dynamic.Linear.from_float(..., qconfig=default_dynamic_qconfig)` quantized **235 Linear layers** (vision, MLP, and projection layers). Attention `q_proj`/`k_proj`/`v_proj`/`o_proj` were excluded because LeRobot `0.4.3`'s `forward_attn_layer` reads `.weight.dtype` directly, whereas PyTorch `DynamicLinear` exposes `.weight()` as a method.

## 3-Arm Action-Precision Ladder (`n = 50` Paired Frames, 10 `libero_spatial` Tasks)

| Arm | `action_within_eps` (ε=0.05) | `action_l1` | `action_l2` | `action_linf` (p95) | `xyz_pos_mae` | `rot_mae` | `gripper_flip` | `cosine_sim` | Latency mean (p50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fp32`** *(ref)* | 100.0% | 0.00000 | 0.00000 | 0.00000 (0.00000) | 0.00000 | 0.00000 | 0.0% | 1.00000 | 1,858.4 ms (1,659.0 ms) |
| **`bf16`** *(autocast)* | **98.0%** | 0.00402 | 0.00706 | 0.01668 (0.04050) | 0.00606 | 0.00065 | **2.0%** (1/50) | 0.99847 | 2,284.1 ms (2,096.9 ms) |
| **`int8_dynamic`** *(235 layers)* | **6.0%** | **0.10100** | **0.15943** | **0.36303 (1.55854)** | **0.15612** | **0.02410** | **8.0%** (4/50) | **0.85712** | 2,047.9 ms (1,658.1 ms) |

## Paired Statistical Gate Results (`quant-regress diff --max-drop 0.02`)

### `fp32` vs `bf16` (exit `1` — FAIL, zero hash/schema errors)

| Metric | Baseline | Candidate | Degradation | 95% Paired Bootstrap CI | Verdict |
|---|---:|---:|---:|---:|---|
| `action_within_eps` (`pts`) | 100.0% | 98.0% | +2.00 | [0.00, 6.00] | FAIL |
| `action_cosine_sim` (`pts`) | 1.0000 | 0.9985 | +0.1527 | [0.0063, 0.4413] | FAIL |
| `action_l1_error` (`raw`) | 0.0000 | 0.0040 | +0.0040 | [0.0028, 0.0059] | PASS |
| `action_l2_error` (`raw`) | 0.0000 | 0.0071 | +0.0071 | [0.0043, 0.0116] | PASS |
| `action_linf_error` (`raw`) | 0.0000 | 0.0167 | +0.0167 | [0.0094, 0.0287] | PASS |
| `xyz_pos_mae` (`raw`) | 0.0000 | 0.0061 | +0.0061 | [0.0049, 0.0073] | PASS |
| `rot_mae` (`raw`) | 0.0000 | 0.0007 | +0.0007 | [0.0005, 0.0008] | PASS |
| `gripper_flip` (`raw`) | 0.0000 | 0.0200 | +0.0200 | [0.0000, 0.0600] | PASS |

### `fp32` vs `int8_dynamic` (exit `1` — FAIL, zero hash/schema errors)

| Metric | Baseline | Candidate | Degradation | 95% Paired Bootstrap CI | Verdict |
|---|---:|---:|---:|---:|---|
| `action_within_eps` (`pts`) | 100.0% | **6.0%** | **+94.00** | **[86.00, 100.00]** | **FAIL** |
| `action_cosine_sim` (`raw`) | 1.0000 | **0.8571** | **+0.1429** | **[0.0555, 0.2539]** | **FAIL** |
| `action_l1_error` (`raw`) | 0.0000 | **0.1010** | **+0.1010** | **[0.0778, 0.1297]** | **FAIL** |
| `action_l2_error` (`raw`) | 0.0000 | **0.1594** | **+0.1594** | **[0.1165, 0.2124]** | **FAIL** |
| `action_linf_error` (`raw`) | 0.0000 | **0.3630** | **+0.3630** | **[0.2543, 0.4980]** | **FAIL** |
| `xyz_pos_mae` (`raw`) | 0.0000 | **0.1561** | **+0.1561** | **[0.1330, 0.1809]** | **FAIL** |
| `rot_mae` (`raw`) | 0.0000 | **0.0241** | **+0.0241** | **[0.0212, 0.0273]** | **FAIL** |
| `gripper_flip` (`raw`) | 0.0000 | **0.0800** | **+0.0800** | **[0.0200, 0.1600]** | **FAIL** |

## Key Takeaways

1. **Dynamic INT8 breaks continuous flow-matching VLA control:** Across all 10 `libero_spatial` tasks, `action_within_eps` (ε=0.05) collapsed from `100%` to **`6%`** (`95% CI: 86–100 pts` drop), `action_linf` p95 surged to **`1.5585`**, `xyz_pos_mae` reached **`0.1561`** (`~6×` worse than `rot_mae` at `0.0241`), and **gripper open/close polarity flipped on 8% (4/50) of frames** (`95% CI: 2–16%`).
2. **Even BF16 introduces discrete gripper flips:** While `bf16` maintained `action_l1 = 0.00402` and `98%` within-ε accuracy, it still flipped the gripper sign on **2% (1/50)** of real frames — demonstrating why action-precision CI gating must track `gripper_flip` separately from L1/L2 averages.
3. **Zero-GPU CI gating works cleanly:** Every `quant-regress diff` invocation verified strict SHA-256 `doc_hash`/`target_hash` integrity and emitted exit `1` on degradation (never `2`).

Raw summaries and gate reports: `runs/smolvla_libero_spatial/suite_summary.json`, `gate_fp32_vs_bf16.json`, `gate_fp32_vs_int8_dynamic.json`.
