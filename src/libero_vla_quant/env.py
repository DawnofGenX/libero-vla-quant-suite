from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert (x, y, z, w) quaternion to 3-D axis-angle vector matching LeRobot's LiberoProcessorStep."""
    q = np.asarray(quat, dtype=np.float32).reshape(4)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if den > 1e-10:
        angle = 2.0 * float(np.arccos(w))
        return ((q[:3] / den) * angle).astype(np.float32)
    return np.zeros(3, dtype=np.float32)


def ensure_libero_config(libero_root: Path | None = None) -> Path:
    """Create ~/.libero/config.yaml non-interactively so LIBERO never calls input()."""
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    config_file = config_dir / "config.yaml"
    if config_file.exists():
        try:
            existing = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
            init_p = existing.get("init_states", "")
            if init_p and Path(init_p).exists():
                return config_file
        except Exception:
            pass

    if libero_root is None:
        env_root = os.environ.get("LIBERO_ROOT")
        if env_root:
            libero_root = Path(env_root)
        else:
            try:
                import libero  # type: ignore

                libero_root = Path(libero.__file__).resolve().parent / "libero"
            except Exception:
                libero_root = Path("/opt/LIBERO/libero/libero")

    # Handle either repo root or package root
    if (libero_root / "libero" / "bddl_files").exists():
        inner = libero_root / "libero"
    elif (libero_root / "bddl_files").exists():
        inner = libero_root
    else:
        inner = libero_root

    cfg = {
        "benchmark_root": str(inner),
        "bddl_files": str(inner / "bddl_files"),
        "init_states": str(inner / "init_files" if (inner / "init_files").exists() else inner / "init_states"),
        "datasets": str(Path.home() / ".libero" / "datasets"),
        "assets": str(inner / "assets"),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config_file


class LiberoSuiteEnv:
    """Thin headless wrapper around a LIBERO task suite."""

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        *,
        camera_resolution: int = 256,
        rotate_180: bool = False,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        ensure_libero_config()

        for candidate in (
            os.environ.get("LIBERO_ROOT"),
            "/opt/LIBERO",
            str(Path(__file__).resolve().parents[2] / "third_party" / "LIBERO"),
        ):
            if candidate and Path(candidate).is_dir() and candidate not in sys.path:
                sys.path.insert(0, candidate)

        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore

        self.suite_name = suite_name
        self.camera_resolution = camera_resolution
        self.rotate_180 = rotate_180
        self._benchmark = benchmark
        self._get_libero_path = get_libero_path
        self._env_cls = OffScreenRenderEnv

        suite_dict = benchmark.get_benchmark_dict()
        if suite_name not in suite_dict:
            raise ValueError(f"Unknown LIBERO suite: {suite_name}")
        self.task_suite = suite_dict[suite_name]()
        self.n_tasks = int(self.task_suite.n_tasks)
        self._env: Any = None
        self._current_task_id: int | None = None

    def get_task_info(self, task_id: int) -> tuple[str, str, int]:
        task = self.task_suite.get_task(task_id)
        init_states = self._load_init_states(task_id)
        return str(task.name), str(task.language), len(init_states)

    def _load_init_states(self, task_id: int) -> Any:
        import torch

        orig_load = torch.load

        def _compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load  # type: ignore[assignment]
        try:
            return self.task_suite.get_task_init_states(task_id)
        finally:
            torch.load = orig_load  # type: ignore[assignment]

    def reset_task(self, task_id: int, init_state_idx: int = 0) -> tuple[dict[str, np.ndarray], str, bytes]:
        task = self.task_suite.get_task(task_id)
        bddl_file = os.path.join(
            self._get_libero_path("bddl_files"),
            task.problem_folder,
            task.bddl_file,
        )
        init_states = self._load_init_states(task_id)
        init_state = np.asarray(init_states[init_state_idx % len(init_states)])

        if self._current_task_id != task_id or self._env is None:
            self.close()
            self._env = self._env_cls(
                bddl_file_name=bddl_file,
                camera_heights=self.camera_resolution,
                camera_widths=self.camera_resolution,
            )
            self._env.seed(0)
            self._current_task_id = task_id

        self._env.reset()
        obs = self._env.set_init_state(init_state)
        # Settle physics for 10 zero-action steps (standard LIBERO eval protocol)
        dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(10):
            obs, _, _, _ = self._env.step(dummy_action.tolist())
        return self._format_obs(obs), str(task.language), init_state.tobytes()

    def _format_obs(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        img = np.asarray(obs["agentview_image"], dtype=np.uint8)
        wrist = np.asarray(obs.get("robot0_eye_in_hand_image", img), dtype=np.uint8)
        if self.rotate_180:
            img = img[::-1, ::-1].copy()
            wrist = wrist[::-1, ::-1].copy()
        eef_pos = np.asarray(obs.get("robot0_eef_pos", np.zeros(3)), dtype=np.float32)
        eef_quat = np.asarray(obs.get("robot0_eef_quat", np.array([0, 0, 0, 1])), dtype=np.float32)
        gripper = np.asarray(obs.get("robot0_gripper_qpos", np.zeros(2)), dtype=np.float32)
        # Standard 8-D proprio state matching LeRobot's LiberoProcessorStep:
        # [eef_pos(3), axis_angle(3), gripper_qpos(2)]
        eef_axisangle = _quat2axisangle(eef_quat)
        state = np.concatenate([eef_pos[:3], eef_axisangle, gripper[:2]]).astype(np.float32)
        return {"image": img, "wrist_image": wrist, "state": state}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(7)
        obs, reward, done, info = self._env.step(act.tolist())
        is_success = bool(self._env.check_success())
        info_dict = dict(info)
        info_dict["is_success"] = is_success
        return self._format_obs(obs), float(reward), bool(done or is_success), info_dict

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
            self._current_task_id = None
