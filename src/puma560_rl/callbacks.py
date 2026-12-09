"""Training callbacks and shared evaluation utilities for PUMA-560 RL."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization


def run_evaluation_episodes(
    model: Any,
    eval_env: Any,
    n_episodes: int = 100,
    eval_seed_start: int = 10000,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate a trained model (and optional VecNormalize wrapper) on independent episodes.

    Returns per-episode dictionaries containing steps, return, final_distance_m,
    initial_distance_m, path_length_m, path_efficiency, mean_action_cost,
    mean_smoothness_cost, and success.
    """
    rows: list[dict[str, Any]] = []
    is_vec = hasattr(eval_env, "envs")
    raw_env = eval_env.envs[0].unwrapped if is_vec else eval_env.unwrapped

    for idx in range(n_episodes):
        ep_seed = eval_seed_start + idx
        if is_vec:
            eval_env.seed(ep_seed)
            obs = eval_env.reset()
        else:
            obs, _ = eval_env.reset(seed=ep_seed)

        initial_dist = float(raw_env.initial_distance)
        total_reward = 0.0
        steps = 0
        final_distance = initial_dist
        path_length = 0.0
        success = False
        action_costs: list[float] = []
        smoothness_costs: list[float] = []

        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            if is_vec:
                obs, rewards, dones, infos = eval_env.step(action)
                info = infos[0]
                # Retrieve unnormalized reward if wrapped by VecNormalize
                if isinstance(eval_env, VecNormalize):
                    reward = float(eval_env.get_original_reward()[0])
                else:
                    reward = float(rewards[0])
                done = bool(dones[0])
            else:
                obs, reward, terminated, truncated, info = eval_env.step(action)
                reward = float(reward)
                done = bool(terminated or truncated)

            total_reward += reward
            final_distance = float(info["distance"])
            path_length = float(info.get("path_length", 0.0))
            success = bool(info["success"])
            action_costs.append(float(info.get("action_cost", 0.0)))
            smoothness_costs.append(float(info.get("smoothness_cost", 0.0)))
            steps += 1
            if done:
                break

        straight_line = max(initial_dist, 1e-6)
        path_efficiency = straight_line / max(path_length, straight_line)
        rows.append(
            {
                "episode": idx + 1,
                "seed": ep_seed,
                "steps": steps,
                "return": total_reward,
                "initial_distance_m": initial_dist,
                "final_distance_m": final_distance,
                "path_length_m": path_length,
                "path_efficiency": float(np.clip(path_efficiency, 0.0, 1.0)),
                "mean_action_cost": float(np.mean(action_costs)) if action_costs else 0.0,
                "mean_smoothness_cost": float(np.mean(smoothness_costs)) if smoothness_costs else 0.0,
                "success": success,
            }
        )
    return rows


class CurriculumAndEvalCallback(BaseCallback):
    """Updates curriculum difficulty, saves checkpoints, and logs periodic evaluations."""

    def __init__(
        self,
        eval_env: Any,
        total_timesteps: int,
        history_csv: Path,
        best_dir: Path,
        checkpoint_dir: Path,
        eval_freq: int = 10_000,
        checkpoint_freq: int = 40_000,
        n_eval_episodes: int = 20,
        eval_seed_start: int = 5000,
        curriculum_enabled: bool = True,
        start_level: float = 0.2,
        end_level: float = 1.0,
        ramp_fraction: float = 0.4,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.total_timesteps = max(1, int(total_timesteps))
        self.history_csv = Path(history_csv)
        self.best_dir = Path(best_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.eval_freq = int(eval_freq)
        self.checkpoint_freq = int(checkpoint_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_seed_start = int(eval_seed_start)
        self.curriculum_enabled = bool(curriculum_enabled)
        self.start_level = float(start_level)
        self.end_level = float(end_level)
        self.ramp_fraction = max(1e-6, float(ramp_fraction))

        self._last_eval_step = 0
        self._last_ckpt_step = 0
        self._last_curriculum_level = -1.0
        self._best_score = (-1.0, -float("inf"))  # (success_rate, -mean_final_distance)
        self._history_rows: list[dict[str, Any]] = []

    def _current_curriculum_level(self) -> float:
        if not self.curriculum_enabled:
            return self.end_level
        progress = min(1.0, self.num_timesteps / (self.total_timesteps * self.ramp_fraction))
        return self.start_level + progress * (self.end_level - self.start_level)

    def _update_train_curriculum(self, level: float) -> None:
        if abs(level - self._last_curriculum_level) < 0.01 and level < self.end_level:
            return
        if level == self._last_curriculum_level:
            return
        self._last_curriculum_level = level
        if self.training_env is not None and hasattr(self.training_env, "env_method"):
            self.training_env.env_method("set_curriculum_level", level)

    def _save_bundle(self, target_dir: Path, name: str) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(target_dir / name))
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(str(target_dir / f"{name}_vecnormalize.pkl"))

    def _run_eval(self, level: float) -> None:
        if self.training_env is not None and self.eval_env is not None:
            sync_envs_normalization(self.training_env, self.eval_env)

        rows = run_evaluation_episodes(
            self.model,
            self.eval_env,
            n_episodes=self.n_eval_episodes,
            eval_seed_start=self.eval_seed_start,
            deterministic=True,
        )
        returns = [r["return"] for r in rows]
        successes = [float(r["success"]) for r in rows]
        dists = [r["final_distance_m"] for r in rows]
        steps = [r["steps"] for r in rows]

        mean_ret = float(np.mean(returns))
        std_ret = float(np.std(returns))
        succ_rate = float(np.mean(successes))
        mean_dist = float(np.mean(dists))
        mean_steps = float(np.mean(steps))

        self._history_rows.append(
            {
                "timesteps": int(self.num_timesteps),
                "curriculum_level": round(level, 4),
                "mean_return": round(mean_ret, 4),
                "std_return": round(std_ret, 4),
                "success_rate": round(succ_rate, 4),
                "mean_final_distance_m": round(mean_dist, 5),
                "mean_ep_len": round(mean_steps, 2),
            }
        )
        self.history_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.history_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self._history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(self._history_rows)

        score = (succ_rate, -mean_dist)
        if score > self._best_score:
            self._best_score = score
            self._save_bundle(self.best_dir, "best_model")

        if self.verbose >= 1:
            print(
                f"[Eval @ {self.num_timesteps:>7d} steps | lvl={level:.2f}] "
                f"success={succ_rate:.1%} | dist={mean_dist:.4f}m | "
                f"return={mean_ret:.2f} +/- {std_ret:.2f} | len={mean_steps:.1f}"
            )

    def _on_training_start(self) -> None:
        level = self._current_curriculum_level()
        self._update_train_curriculum(level)

    def _on_step(self) -> bool:
        level = self._current_curriculum_level()
        self._update_train_curriculum(level)

        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_eval(level)

        if self.num_timesteps - self._last_ckpt_step >= self.checkpoint_freq:
            self._last_ckpt_step = self.num_timesteps
            self._save_bundle(self.checkpoint_dir, f"ckpt_{self.num_timesteps}")

        return True

    def _on_training_end(self) -> None:
        level = self._current_curriculum_level()
        if self.num_timesteps > self._last_eval_step:
            self._run_eval(level)
