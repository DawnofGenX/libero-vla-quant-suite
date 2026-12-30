from __future__ import annotations

import hashlib
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class VLAPolicy(ABC):
    name: str = "base"
    arm: str = "base"

    def reset(self) -> None:
        """Reset internal action chunk queues at the start of a new episode."""

    @abstractmethod
    def predict_action(
        self,
        obs: dict[str, np.ndarray],
        instruction: str,
        *,
        reset_queue: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Return (7-DoF float64 action, inference latency in ms)."""

    def memory_mb(self) -> float:
        return 0.0


class DeterministicMockPolicy(VLAPolicy):
    """Deterministic seeded policy for CPU-only Docker CI verification."""

    def __init__(self, arm: str = "bf16", noise_scale: float = 0.0, seed: int = 0) -> None:
        self.arm = arm
        self.name = f"deterministic_mock:{arm}"
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)

    def predict_action(
        self,
        obs: dict[str, np.ndarray],
        instruction: str,
        *,
        reset_queue: bool = True,
    ) -> tuple[np.ndarray, float]:
        del reset_queue
        t0 = time.perf_counter()
        digest = hashlib.sha256(instruction.encode("utf-8") + obs["image"][::32, ::32].tobytes()).digest()
        base = np.frombuffer(digest[:28], dtype=np.uint32).astype(np.float64) / float(2**32 - 1)
        act = base * 2.0 - 1.0
        act[:6] *= 0.25
        act[6] = 1.0 if act[6] >= 0.0 else -1.0
        if self.noise_scale > 0.0:
            act = act + self.rng.normal(0.0, self.noise_scale, size=7)
            act[6] = float(np.clip(act[6], -1.0, 1.0))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return act, dt_ms


class OpenVLAPolicy(VLAPolicy):
    """OpenVLA-7B LIBERO-finetuned policy supporting bf16, int8 (bnb), and nf4 (bnb)."""

    def __init__(
        self,
        model_id: str = "openvla/openvla-7b-finetuned-libero-spatial",
        arm: str = "bf16",
        unnorm_key: str = "libero_spatial",
    ) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

        self.model_id = model_id
        self.arm = arm
        self.unnorm_key = unnorm_key
        self.name = f"{model_id}:{arm}"
        self._torch = torch

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if arm == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
            kwargs["device_map"] = "auto"
        elif arm == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            kwargs["device_map"] = "auto"
        elif arm == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
        else:
            raise ValueError(f"Unsupported OpenVLA arm: {arm}")

        self.model = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def predict_action(
        self,
        obs: dict[str, np.ndarray],
        instruction: str,
        *,
        reset_queue: bool = True,
    ) -> tuple[np.ndarray, float]:
        del reset_queue
        from PIL import Image

        torch = self._torch
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        image = Image.fromarray(obs["image"])
        inputs = self.processor(prompt, image).to(self.device)
        if self.arm in ("bf16", "nf4"):
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = self.model.predict_action(
                **inputs,
                unnorm_key=self.unnorm_key,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        act = np.asarray(action, dtype=np.float64).reshape(7)
        # Convert gripper [0, 1] -> [-1, 1] and invert sign per OpenVLA LIBERO convention
        act[6] = 2.0 * act[6] - 1.0
        act[6] = -np.sign(act[6]) if act[6] != 0.0 else -1.0
        return act, dt_ms

    def memory_mb(self) -> float:
        if self._torch.cuda.is_available():
            return float(self._torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        return 0.0


class SmolVLAPolicy(VLAPolicy):
    """HuggingFaceVLA/smolvla_libero policy supporting fp32, bf16, fp16, int8_dynamic, int8, and nf4."""

    def __init__(
        self,
        model_id: str = "HuggingFaceVLA/smolvla_libero",
        arm: str = "fp32",
        device: str = "auto",
        n_action_steps: int | None = None,
    ) -> None:
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as LeRobotSmolVLA  # type: ignore

        self.model_id = model_id
        self.arm = arm
        self._torch = torch
        if device == "auto":
            use_cuda = False
            if torch.cuda.is_available():
                try:
                    free_b, _total_b = torch.cuda.mem_get_info()
                    use_cuda = free_b >= int(1.8 * 1024**3)
                except Exception:
                    use_cuda = False
            self.device = torch.device("cuda" if use_cuda else "cpu")
        else:
            self.device = torch.device(device)
        self.name = f"{model_id}:{arm}:{self.device.type}"

        policy = LeRobotSmolVLA.from_pretrained(model_id)
        if n_action_steps is not None:
            policy.config.n_action_steps = int(n_action_steps)
            if hasattr(policy, "reset"):
                policy.reset()
        self.n_action_steps = int(getattr(policy.config, "n_action_steps", 1))
        policy.eval()

        # Optional preprocessor/postprocessor from Hub checkpoint (normalizer/tokenizer/unnormalizer)
        self._preprocessor = None
        self._postprocessor = None
        try:
            from lerobot.policies.factory import make_pre_post_processors  # type: ignore

            self._preprocessor, self._postprocessor = make_pre_post_processors(
                policy_cfg=policy.config,
                pretrained_path=model_id,
                preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            )
        except Exception:
            self._preprocessor = None
            self._postprocessor = None

        if arm == "fp32":
            policy = policy.to(device=self.device, dtype=torch.float32)
            self._input_dtype = torch.float32
        elif arm == "bf16":
            target_dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            policy = policy.to(device=self.device, dtype=target_dt)
            self._input_dtype = torch.bfloat16
        elif arm == "fp16":
            target_dt = torch.float16 if self.device.type == "cuda" else torch.float32
            policy = policy.to(device=self.device, dtype=target_dt)
            self._input_dtype = torch.float16
        elif arm == "int8_dynamic":
            policy = policy.to(device="cpu", dtype=torch.float32)
            self.device = torch.device("cpu")
            self.name = f"{model_id}:{arm}:cpu"
            # Dynamically quantize vision, MLP, and projection Linear layers.
            # Attention q/k/v/o_proj are skipped because LeRobot's forward_attn_layer
            # accesses `.weight.dtype` directly, whereas PyTorch DynamicLinear exposes
            # `.weight()` as a method.
            skip_names = {"q_proj", "k_proj", "v_proj", "o_proj"}
            from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear

            def _quant_recursive(mod: Any) -> int:
                count = 0
                for cname, child in list(mod.named_children()):
                    if isinstance(child, torch.nn.Linear) and cname not in skip_names:
                        child.qconfig = torch.ao.quantization.default_dynamic_qconfig
                        qmod = DynamicLinear.from_float(child)
                        setattr(mod, cname, qmod)
                        count += 1
                    elif cname not in skip_names:
                        count += _quant_recursive(child)
                return count

            n_q = _quant_recursive(policy)
            if n_q == 0:
                raise RuntimeError("No Linear layers were quantized in SmolVLA int8_dynamic")
            self.n_quantized_layers = n_q
            self._input_dtype = torch.float32
        elif arm in ("int8", "nf4"):
            import bitsandbytes as bnb  # type: ignore

            # Keep weights on CPU while swapping nn.Linear -> bnb layers so the
            # subsequent .to(self.device) triggers GPU quantization cleanly.
            compute_dtype = (
                torch.bfloat16
                if (arm == "nf4" and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            # Cast non-quantized weights to half precision BEFORE swapping bnb layers
            # so VRAM stays minimal and Params4bit/Int8Params are never re-cast afterward.
            policy = policy.to(device="cpu", dtype=compute_dtype)
            n_q = self._quantize_linear_layers(policy, arm, bnb, torch, compute_dtype=compute_dtype)
            if n_q == 0:
                raise RuntimeError(f"No Linear layers were quantized in SmolVLA {arm}")
            policy = policy.to(device=self.device)
            self.n_quantized_layers = n_q
            self._input_dtype = compute_dtype
        else:
            raise ValueError(f"Unsupported SmolVLA arm: {arm}")
        policy.eval()
        self.policy = policy

    @staticmethod
    def _quantize_linear_layers(
        module: Any,
        arm: str,
        bnb: Any,
        torch: Any,
        *,
        compute_dtype: Any | None = None,
    ) -> int:
        # Skip attention projections because LeRobot's forward_attn_layer reads
        # `q_proj.weight.dtype` directly, which would cast hidden_states to int8/uint8.
        skip_names = {"q_proj", "k_proj", "v_proj", "o_proj"}
        c_dtype = compute_dtype if compute_dtype is not None else torch.float16
        replaced = 0
        for name, child in list(module.named_children()):
            if name in skip_names:
                continue
            if isinstance(child, torch.nn.Linear) and child.in_features >= 128 and child.out_features >= 128:
                if arm == "int8":
                    q = bnb.nn.Linear8bitLt(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        has_fp16_weights=False,
                    )
                    q.load_state_dict(child.state_dict())
                else:
                    q = bnb.nn.Linear4bit(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        quant_type="nf4",
                        compute_dtype=c_dtype,
                    )
                    q.load_state_dict(child.state_dict())
                setattr(module, name, q)
                replaced += 1
            else:
                replaced += SmolVLAPolicy._quantize_linear_layers(
                    child, arm, bnb, torch, compute_dtype=c_dtype
                )
        return replaced

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def predict_action(
        self,
        obs: dict[str, np.ndarray],
        instruction: str,
        *,
        reset_queue: bool = True,
    ) -> tuple[np.ndarray, float]:
        torch = self._torch
        img = torch.from_numpy(obs["image"]).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        img2 = torch.from_numpy(obs["wrist_image"]).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        state = torch.from_numpy(obs["state"]).to(dtype=torch.float32)
        if self._preprocessor is not None:
            raw = {
                "observation.images.image": img.unsqueeze(0),
                "observation.images.image2": img2.unsqueeze(0),
                "observation.state": state.unsqueeze(0),
                "task": instruction,
            }
            batch = self._preprocessor(raw)
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor):
                    if v.is_floating_point():
                        cast_dt = (
                            self._input_dtype
                            if (self.device.type == "cuda" and self.arm in ("bf16", "fp16", "int8", "nf4"))
                            else (torch.float32 if self.arm in ("bf16", "fp16", "int8", "nf4") else self._input_dtype)
                        )
                        batch[k] = v.to(device=self.device, dtype=cast_dt)
                    else:
                        batch[k] = v.to(device=self.device)
        else:
            batch = {
                "observation.images.image": img.unsqueeze(0).to(self.device, dtype=self._input_dtype),
                "observation.images.image2": img2.unsqueeze(0).to(self.device, dtype=self._input_dtype),
                "observation.state": state.unsqueeze(0).to(self.device, dtype=self._input_dtype),
                "task": [instruction],
            }
        # Reset queue only when requested (open-loop alignment); closed-loop rollouts
        # call policy.reset() once per episode and execute full action chunks.
        if reset_queue and hasattr(self.policy, "reset"):
            self.policy.reset()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            if self.arm in ("bf16", "fp16", "int8", "nf4"):
                with torch.autocast(device_type=self.device.type, dtype=self._input_dtype):
                    action = self.policy.select_action(batch)
            else:
                action = self.policy.select_action(batch)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if self._postprocessor is not None:
            try:
                action = self._postprocessor(action)
            except Exception:
                pass
        act = action.detach().float().cpu().numpy().reshape(-1)[:7].astype(np.float64)
        return act, dt_ms

    def memory_mb(self) -> float:
        if self._torch.cuda.is_available():
            return float(self._torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        return 0.0


def run_ort_cpp_backend(args: list[str], ort_bin: Path = Path("/home/pi/quant-regress-ort/build/quant-regress-ort")) -> None:
    if not ort_bin.exists():
        raise FileNotFoundError(f"ONNX Runtime C++ binary not found at {ort_bin}")
    subprocess.run([str(ort_bin), *args], check=True)
