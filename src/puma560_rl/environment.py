"""Gymnasium task: move the robot end effector to a sampled 3-D target."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .kinematics import PUMA560Kinematics


class RobotArmReachEnv(gym.Env):
    """Continuous joint-space control with shaped reaching reward and curriculum.

    Actions are normalized joint increments in ``[-1, 1]``. Observations contain
    normalized joint angles, current end-effector position, target position,
    target-minus-end-effector error vector, Euclidean distance, and previous action.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_episode_steps: int = 180,
        action_scale: float = 0.08,
        success_threshold: float = 0.035,
        curriculum_level: float = 1.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.robot = PUMA560Kinematics()
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.success_threshold = float(success_threshold)
        self.curriculum_level = float(np.clip(curriculum_level, 0.0, 1.0))
        self.render_mode = render_mode

        self.low = self.robot.joint_limits[:, 0]
        self.high = self.robot.joint_limits[:, 1]
        self.joint_mid = 0.5 * (self.low + self.high)
        self.joint_half_range = 0.5 * (self.high - self.low)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)

        # Observation: q_norm(6), ee(3), target(3), delta(3), distance(1), prev_action(6) = 22
        obs_low = np.concatenate(
            [
                np.full(6, -1.0),
                np.full(3, -1.2),
                np.full(3, -1.2),
                np.full(3, -2.4),
                np.array([0.0]),
                np.full(6, -1.0),
            ]
        ).astype(np.float32)
        obs_high = np.concatenate(
            [
                np.full(6, 1.0),
                np.full(3, 1.2),
                np.full(3, 1.2),
                np.full(3, 2.4),
                np.array([3.0]),
                np.full(6, 1.0),
            ]
        ).astype(np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        self.q = np.zeros(6, dtype=float)
        self.target = np.zeros(3, dtype=float)
        self.previous_action = np.zeros(6, dtype=float)
        self.step_count = 0
        self.previous_distance = 0.0
        self.initial_distance = 0.0
        self.path_length = 0.0
        self._prev_ee = np.zeros(3, dtype=float)

    def set_curriculum_level(self, level: float) -> None:
        """Set curriculum difficulty in [0.0, 1.0] (1.0 = full evaluation range)."""
        self.curriculum_level = float(np.clip(level, 0.0, 1.0))

    def _end_effector(self) -> np.ndarray:
        return self.robot.forward_kinematics(self.q)[:3, 3]

    def _normalized_joints(self) -> np.ndarray:
        return (self.q - self.joint_mid) / self.joint_half_range

    def _observation(self, ee: np.ndarray | None = None) -> np.ndarray:
        if ee is None:
            ee = self._end_effector()
        delta = self.target - ee
        distance = np.array([np.linalg.norm(delta)], dtype=float)
        return np.concatenate(
            [
                self._normalized_joints(),
                ee,
                self.target,
                delta,
                distance,
                self.previous_action,
            ]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.step_count = 0
        self.q = self.np_random.uniform(self.low * 0.35, self.high * 0.35)

        # Sample a reachable target configuration; scale difficulty by curriculum_level.
        full_target_q = self.np_random.uniform(self.low * 0.55, self.high * 0.55)
        if self.curriculum_level < 1.0:
            # Blend from a local perturbation around q to the full target distribution.
            min_scale = 0.15
            blend = min_scale + (1.0 - min_scale) * self.curriculum_level
            target_q = np.clip(
                self.q + blend * (full_target_q - self.q),
                self.low * 0.55,
                self.high * 0.55,
            )
        else:
            target_q = full_target_q

        self.target = self.robot.forward_kinematics(target_q)[:3, 3]
        self.previous_action = np.zeros(6, dtype=float)
        ee = self._end_effector()
        self._prev_ee = ee.copy()
        self.initial_distance = float(np.linalg.norm(ee - self.target))
        self.previous_distance = self.initial_distance
        self.path_length = 0.0
        return self._observation(ee), {
            "distance": self.previous_distance,
            "initial_distance": self.initial_distance,
        }

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=float).reshape(6)
        action = np.clip(action, -1.0, 1.0)

        q_unclipped = self.q + action * self.action_scale
        self.q = np.clip(q_unclipped, self.low, self.high)
        limit_violation = float(np.mean(np.abs(q_unclipped - self.q)))
        self.step_count += 1

        ee = self._end_effector()
        self.path_length += float(np.linalg.norm(ee - self._prev_ee))
        self._prev_ee = ee.copy()

        distance = float(np.linalg.norm(ee - self.target))
        progress = self.previous_distance - distance
        action_cost = float(np.mean(np.square(action)))
        smoothness_cost = float(np.mean(np.square(action - self.previous_action)))

        # Dense distance shaping + time penalty prevents hovering; smoothness & limit terms keep motion clean.
        reward = (
            20.0 * progress
            - 1.5 * distance
            - 0.05
            - 0.02 * action_cost
            - 0.05 * smoothness_cost
            - 2.0 * limit_violation
        )
        success = distance < self.success_threshold
        if success:
            reward += 15.0

        self.previous_distance = distance
        self.previous_action = action.copy()

        terminated = bool(success)
        truncated = bool(self.step_count >= self.max_episode_steps)
        info = {
            "distance": distance,
            "initial_distance": self.initial_distance,
            "path_length": self.path_length,
            "success": success,
            "action_cost": action_cost,
            "smoothness_cost": smoothness_cost,
            "limit_violation": limit_violation,
        }
        return self._observation(ee), float(reward), terminated, truncated, info
