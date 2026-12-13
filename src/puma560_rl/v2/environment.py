"""Version 2 Gymnasium environment: 6-DOF pose control with torque-based actuator dynamics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .collision import CollisionChecker
from .config import load_v2_config
from .dynamics import ActuatorDynamics, JointDynamicsParams
from .kinematics import PUMA560KinematicsV2
from .reward import RewardWeights, compute_v2_reward


class RobotArmV2Env(gym.Env):
    """6-DOF PUMA-560-style manipulator with torque control, gravity, payload, and pose reaching."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: Path | str | None = None,
        curriculum_level: float = 1.0,
        enable_obstacles: bool | None = None,
        payload_mass_kg: float | None = None,
        enable_gravity: bool | None = None,
        dynamics_mode: str | None = None,
        action_scale: float | None = None,
        control_mode: str | None = None,
        target_mode: str = "standard",
        start_mode: str = "standard",
        inertia_scale: float = 1.0,
        friction_scale: float = 1.0,
        obstacle_obs_mode: str = "scalar",
        randomize_physics: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        cfg = load_v2_config(config_path) if config is None else config
        kin_cfg = cfg["kinematics"]
        dyn_cfg = dict(cfg["dynamics"])
        env_cfg = cfg["environment"]
        rew_cfg = cfg["reward"]

        if payload_mass_kg is not None:
            dyn_cfg["payload_mass_kg"] = float(payload_mass_kg)
        if enable_gravity is not None:
            dyn_cfg["enable_gravity"] = bool(enable_gravity)
        if dynamics_mode is not None:
            dyn_cfg["dynamics_mode"] = str(dynamics_mode)
        self.base_inertia = np.asarray(dyn_cfg["inertia_kg_m2"], dtype=float).reshape(6)
        self.base_viscous = np.asarray(dyn_cfg["viscous_damping_nms_rad"], dtype=float).reshape(6)
        self.base_coulomb = np.asarray(dyn_cfg["coulomb_friction_nm"], dtype=float).reshape(6)
        self.base_payload = float(dyn_cfg.get("payload_mass_kg", 0.0))
        self.randomize_physics = bool(randomize_physics)
        self.obstacle_obs_mode = str(obstacle_obs_mode)
        if self.obstacle_obs_mode not in ("scalar", "spatial"):
            raise ValueError(f"obstacle_obs_mode must be 'scalar' or 'spatial', got {self.obstacle_obs_mode!r}")
        self.inertia_scale = float(inertia_scale)
        self.friction_scale = float(friction_scale)
        if not np.isfinite(self.inertia_scale) or self.inertia_scale <= 0.0:
            raise ValueError(f"inertia_scale must be finite and > 0, got {inertia_scale}")
        if not np.isfinite(self.friction_scale) or self.friction_scale < 0.0:
            raise ValueError(f"friction_scale must be finite and >= 0, got {friction_scale}")
        if self.inertia_scale != 1.0:
            dyn_cfg["inertia_kg_m2"] = (np.asarray(dyn_cfg["inertia_kg_m2"], dtype=float) * self.inertia_scale).tolist()
        if self.friction_scale != 1.0:
            dyn_cfg["viscous_damping_nms_rad"] = (
                np.asarray(dyn_cfg["viscous_damping_nms_rad"], dtype=float) * self.friction_scale
            ).tolist()
            dyn_cfg["coulomb_friction_nm"] = (
                np.asarray(dyn_cfg["coulomb_friction_nm"], dtype=float) * self.friction_scale
            ).tolist()

        self.robot = PUMA560KinematicsV2(
            a=np.asarray(kin_cfg["a"], dtype=float),
            alpha=np.deg2rad(np.asarray(kin_cfg["alpha_deg"], dtype=float)),
            d=np.asarray(kin_cfg["d"], dtype=float),
            joint_limits=np.deg2rad(np.asarray(kin_cfg["joint_limits_deg"], dtype=float)),
        )
        self.dyn_params = JointDynamicsParams.from_config(dyn_cfg, self.robot.joint_limits)
        self.dynamics = ActuatorDynamics(self.dyn_params, kinematics=self.robot)
        self.reward_weights = RewardWeights.from_config(rew_cfg)

        self.max_episode_steps = int(env_cfg["max_episode_steps"])
        self.pos_threshold = float(env_cfg["pos_threshold_m"])
        self.rot_threshold = float(env_cfg["rot_threshold_rad"])
        self.action_scale = float(env_cfg.get("action_scale", 1.0) if action_scale is None else action_scale)
        if not (0.0 < self.action_scale <= 1.0):
            raise ValueError(f"action_scale must be in (0, 1], got {self.action_scale}")
        self.control_mode = str(env_cfg.get("control_mode", "pd_torque") if control_mode is None else control_mode)
        if self.control_mode not in ("direct_torque", "pd_torque"):
            raise ValueError(f"control_mode must be 'direct_torque' or 'pd_torque', got {self.control_mode!r}")
        self.servo_kd = np.asarray(env_cfg.get("servo_kd_nms_rad", np.zeros(6, dtype=float)), dtype=float).reshape(6)
        self.pd_kp = np.asarray(env_cfg.get("pd_kp_nm_rad", [45.0, 55.0, 38.0, 10.0, 8.0, 6.0]), dtype=float).reshape(6)
        self.pd_kd = np.asarray(env_cfg.get("pd_kd_nms_rad", [8.0, 9.0, 6.0, 1.4, 1.1, 0.8]), dtype=float).reshape(6)
        self.pd_delta_q_max = float(env_cfg.get("pd_delta_q_max_rad", 0.12))
        self.pd_max_offset = float(env_cfg.get("pd_max_offset_rad", 0.45))
        self.pd_gravity_comp = bool(env_cfg.get("pd_gravity_comp", True))
        self.pd_markovian = bool(env_cfg.get("pd_markovian", True))
        if np.any(self.servo_kd < 0.0) or np.any(self.pd_kp <= 0.0) or np.any(self.pd_kd < 0.0):
            raise ValueError("Invalid servo/PD gain configuration")
        self.curriculum_min_scale = float(env_cfg.get("curriculum_min_scale", 0.08))
        self.init_joint_fraction = float(env_cfg.get("init_joint_fraction", 0.35))
        self.target_joint_fraction = float(env_cfg.get("target_joint_fraction", 0.55))
        self.obstacle_spawn_margin = float(env_cfg.get("obstacle_spawn_margin_m", 0.025))
        self.target_mode = str(target_mode)
        if self.target_mode not in ("standard", "ood_workspace", "ood_orientation"):
            raise ValueError(
                f"target_mode must be 'standard', 'ood_workspace', or 'ood_orientation', got {self.target_mode!r}"
            )
        self.start_mode = str(start_mode)
        if self.start_mode not in ("standard", "ood_start"):
            raise ValueError(f"start_mode must be 'standard' or 'ood_start', got {self.start_mode!r}")

        self.enable_obstacles = (
            bool(env_cfg.get("enable_obstacles", False)) if enable_obstacles is None else bool(enable_obstacles)
        )
        self.terminate_on_collision = bool(env_cfg.get("terminate_on_collision", True))
        self.collision_checker = (
            CollisionChecker.from_config(env_cfg) if self.enable_obstacles else CollisionChecker([])
        )
        self.curriculum_level = float(np.clip(curriculum_level, 0.0, 1.0))
        self.render_mode = render_mode

        self.low = self.robot.joint_limits[:, 0]
        self.high = self.robot.joint_limits[:, 1]
        self.joint_mid = 0.5 * (self.low + self.high)
        self.joint_half_range = 0.5 * (self.high - self.low)

        # Normalized motor torque commands in [-1, 1]^6
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)

        # 47-D (scalar) or 50-D (spatial: +3-D unit vector toward nearest obstacle)
        obs_low_parts = [
            np.full(18, -1.0),
            np.full(3, -1.2),
            np.full(4, -1.0),
            np.full(3, -1.2),
            np.full(4, -1.0),
            np.full(3, -2.4),
            np.full(3, -np.pi - 0.1),
            np.array([0.0, 0.0]),
            np.full(6, -1.0),
            np.array([-0.5]),
        ]
        obs_high_parts = [
            np.full(18, 1.0),
            np.full(3, 1.2),
            np.full(4, 1.0),
            np.full(3, 1.2),
            np.full(4, 1.0),
            np.full(3, 2.4),
            np.full(3, np.pi + 0.1),
            np.array([3.0, np.pi + 0.1]),
            np.full(6, 1.0),
            np.array([2.0]),
        ]
        if self.obstacle_obs_mode == "spatial":
            obs_low_parts.append(np.full(3, -1.0))
            obs_high_parts.append(np.full(3, 1.0))
        obs_low = np.concatenate(obs_low_parts).astype(np.float32)
        obs_high = np.concatenate(obs_high_parts).astype(np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        self.q = np.zeros(6, dtype=float)
        self.q_ref = np.zeros(6, dtype=float)
        self.q_ref = self.q.copy()
        self.qd = np.zeros(6, dtype=float)
        self.qdd = np.zeros(6, dtype=float)
        self.tau_applied = np.zeros(6, dtype=float)
        self.target_q = np.zeros(6, dtype=float)
        self.target_pos = np.zeros(3, dtype=float)
        self.target_rot = np.eye(3, dtype=float)
        self.target_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.previous_action = np.zeros(6, dtype=float)
        self.step_count = 0
        self.previous_pos_err = 0.0
        self.previous_rot_err = 0.0
        self.initial_distance = 0.0
        self.initial_rot_dist = 0.0
        self.path_length = 0.0
        self._prev_ee = np.zeros(3, dtype=float)

    def set_curriculum_level(self, level: float) -> None:
        """Set curriculum difficulty in [0.0, 1.0] (1.0 = full evaluation range)."""
        self.curriculum_level = float(np.clip(level, 0.0, 1.0))

    def set_payload_mass(self, payload_mass_kg: float) -> None:
        """Update end-effector payload mass (kg)."""
        self.dynamics.set_payload_mass(payload_mass_kg)

    def _normalized_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_norm = (self.q - self.joint_mid) / self.joint_half_range
        qd_norm = np.clip(self.qd / self.dyn_params.max_velocity, -1.0, 1.0)
        qdd_norm = np.clip(self.qdd / self.dyn_params.max_acceleration, -1.0, 1.0)
        return q_norm, qd_norm, qdd_norm

    def _observation(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        min_clearance: float,
        obs_dir: np.ndarray | None = None,
    ) -> np.ndarray:
        q_norm, qd_norm, qdd_norm = self._normalized_state()
        ee_quat = self.robot.rotation_matrix_to_quaternion(rot)
        pos_err_vec = self.target_pos - pos
        rot_err_vec = self.robot.orientation_error_vector(rot, self.target_rot)
        pos_err = float(np.linalg.norm(pos_err_vec))
        rot_err = self.robot.orientation_error(rot, self.target_rot)
        clr = float(np.clip(min_clearance if np.isfinite(min_clearance) else 2.0, -0.5, 2.0))
        parts = [
            q_norm,
            qd_norm,
            qdd_norm,
            pos,
            ee_quat,
            self.target_pos,
            self.target_quat,
            pos_err_vec,
            rot_err_vec,
            np.array([pos_err, rot_err], dtype=float),
            self.previous_action,
            np.array([clr], dtype=float),
        ]
        if self.obstacle_obs_mode == "spatial":
            vec = np.zeros(3, dtype=float) if obs_dir is None else np.clip(obs_dir, -1.0, 1.0)
            parts.append(vec)
        return np.concatenate(parts).astype(np.float32)

    def _sample_raw_initial_q(self, start_mode: str) -> np.ndarray:
        frac = self.init_joint_fraction
        if start_mode == "standard":
            return self.np_random.uniform(self.low * frac, self.high * frac)

        # start_mode == "ood_start": sample starting joint configurations strictly outside [-frac, frac]^6
        outer_frac = 0.65
        max_lim = np.maximum(np.abs(self.low), np.abs(self.high))
        for _ in range(100):
            cand = self.np_random.uniform(self.low * outer_frac, self.high * outer_frac)
            rel = np.abs(cand) / max_lim
            if np.any(rel > frac + 0.05):
                return cand
        signs = self.np_random.choice([-1.0, 1.0], size=6)
        return np.clip(signs * self.high * 0.52, self.low * outer_frac, self.high * outer_frac)

    def _sample_initial_q(self, start_mode: str = "standard") -> np.ndarray:
        if not self.enable_obstacles:
            return self._sample_raw_initial_q(start_mode)

        best_q = np.zeros(6, dtype=float)
        best_clr = -float("inf")
        for _ in range(50):
            cand = self._sample_raw_initial_q(start_mode)
            pts = self.robot.joint_positions(cand)
            colliding, clr, _ = self.collision_checker.check(pts)
            if not colliding and clr >= self.obstacle_spawn_margin:
                return cand
            if clr > best_clr:
                best_clr = clr
                best_q = cand
        return best_q

    def _sample_raw_target_q(self, mode: str) -> np.ndarray:
        frac = self.target_joint_fraction
        if mode == "standard":
            return self.np_random.uniform(self.low * frac, self.high * frac)

        if mode == "ood_workspace":
            # Sample strictly outside the training hypercube [-frac, frac]^6
            # within the extended reachable shell [-0.80, 0.80]^6.
            outer_frac = 0.80
            for _ in range(100):
                cand = self.np_random.uniform(self.low * outer_frac, self.high * outer_frac)
                # Ensure at least one positioning joint (J1-J3) AND one wrist joint (J4-J6)
                # lie outside the training distribution.
                pos_rel = np.abs(cand[:3]) / np.maximum(np.abs(self.low[:3]), np.abs(self.high[:3]))
                rot_rel = np.abs(cand[3:]) / np.maximum(np.abs(self.low[3:]), np.abs(self.high[3:]))
                if np.any(pos_rel > frac + 0.03) and np.any(rot_rel > frac + 0.03):
                    return cand
            # Deterministic fallback in outer shell
            signs = self.np_random.choice([-1.0, 1.0], size=6)
            return np.clip(signs * self.high * 0.70, self.low * outer_frac, self.high * outer_frac)

        # mode == "ood_orientation": standard positioning joints, unseen extreme wrist orientations
        cand = self.np_random.uniform(self.low * frac, self.high * frac)
        outer_wrist = 0.85
        for _ in range(50):
            wrist = self.np_random.uniform(self.low[3:] * outer_wrist, self.high[3:] * outer_wrist)
            wrist_rel = np.abs(wrist) / np.maximum(np.abs(self.low[3:]), np.abs(self.high[3:]))
            if np.any(wrist_rel > frac + 0.05):
                cand[3:] = wrist
                return cand
        cand[3:] = np.clip(
            self.np_random.choice([-1.0, 1.0], size=3) * self.high[3:] * 0.72,
            self.low[3:] * outer_wrist,
            self.high[3:] * outer_wrist,
        )
        return cand

    def _sample_collision_free_target(self, mode: str) -> np.ndarray:
        frac = self.target_joint_fraction
        best_q = np.zeros(6, dtype=float)
        best_clr = -float("inf")
        attempts = 60 if self.enable_obstacles else 1

        for _ in range(attempts):
            full_target_q = self._sample_raw_target_q(mode)
            if mode == "standard" and self.curriculum_level < 1.0:
                min_scale = self.curriculum_min_scale
                blend = min_scale + (1.0 - min_scale) * self.curriculum_level
                target_q = np.clip(
                    self.q + blend * (full_target_q - self.q),
                    self.low * frac,
                    self.high * frac,
                )
            else:
                target_q = full_target_q

            if not self.enable_obstacles:
                return target_q

            pts = self.robot.joint_positions(target_q)
            colliding, clr, _ = self.collision_checker.check(pts)
            if not colliding and clr >= self.obstacle_spawn_margin:
                return target_q
            if clr > best_clr:
                best_clr = clr
                best_q = target_q
        return best_q

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        self.step_count = 0

        if self.randomize_physics:
            p_mass = float(self.np_random.uniform(0.0, max(1.0, 2.0 * self.base_payload)))
            i_scale = float(self.np_random.uniform(0.8, 1.25))
            f_scale = float(self.np_random.uniform(0.7, 1.4))
            self.dyn_params.payload_mass = p_mass
            self.dyn_params.inertia = self.base_inertia * i_scale
            self.dyn_params.viscous_damping = self.base_viscous * f_scale
            self.dyn_params.coulomb_friction = self.base_coulomb * f_scale

        s_mode = str(opts.get("start_mode", self.start_mode))
        if "initial_q" in opts:
            self.q = np.clip(np.asarray(opts["initial_q"], dtype=float).reshape(6), self.low, self.high)
        else:
            self.q = self._sample_initial_q(s_mode)

        self.q_ref = self.q.copy()
        self.qd = np.zeros(6, dtype=float)
        self.qdd = np.zeros(6, dtype=float)
        self.tau_applied = np.zeros(6, dtype=float)
        self.previous_action = np.zeros(6, dtype=float)

        mode = str(opts.get("target_mode", self.target_mode))
        if "target_pos" in opts and "target_rot" in opts:
            self.target_q = np.full(6, np.nan, dtype=float)
            self.target_pos = np.asarray(opts["target_pos"], dtype=float).reshape(3).copy()
            self.target_rot = np.asarray(opts["target_rot"], dtype=float).reshape(3, 3).copy()
        elif "target_q" in opts:
            self.target_q = np.clip(np.asarray(opts["target_q"], dtype=float).reshape(6), self.low, self.high)
            self.target_pos, self.target_rot = self.robot.forward_kinematics_pose(self.target_q)
        else:
            self.target_q = self._sample_collision_free_target(mode)
            self.target_pos, self.target_rot = self.robot.forward_kinematics_pose(self.target_q)

        self.target_quat = self.robot.rotation_matrix_to_quaternion(self.target_rot)

        pts, _, rot = self.robot.forward_kinematics_frames(self.q)
        pos = pts[6]
        colliding, min_clearance, _ = self.collision_checker.check(pts)
        obs_dir = (
            self.collision_checker.nearest_obstacle_vector(pts)[0] if self.obstacle_obs_mode == "spatial" else None
        )

        self._prev_ee = pos.copy()
        self.initial_distance = float(np.linalg.norm(pos - self.target_pos))
        self.initial_rot_dist = self.robot.orientation_error(rot, self.target_rot)
        self.previous_pos_err = self.initial_distance
        self.previous_rot_err = self.initial_rot_dist
        self.path_length = 0.0

        return self._observation(pos, rot, min_clearance, obs_dir=obs_dir), {
            "distance": self.initial_distance,
            "pos_error_m": self.initial_distance,
            "rot_distance": self.initial_rot_dist,
            "rot_error_rad": self.initial_rot_dist,
            "initial_distance": self.initial_distance,
            "min_clearance_m": min_clearance,
            "colliding": colliding,
            "payload_mass_kg": self.dyn_params.payload_mass,
            "target_mode": mode,
        }

    def step(self, action: np.ndarray):
        raw_action = np.asarray(action, dtype=float).reshape(6)
        action_sanitized = bool(not np.all(np.isfinite(raw_action)) or np.any(np.abs(raw_action) > 1.0))
        action = np.clip(np.nan_to_num(raw_action, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)

        pre_state_valid = self.dynamics.is_state_finite(self.q, self.qd, self.qdd)
        if not pre_state_valid:
            self.q = np.clip(np.nan_to_num(self.q, nan=0.0, posinf=self.high, neginf=self.low), self.low, self.high)
            self.q_ref = self.q.copy()
            self.qd = np.zeros(6, dtype=float)
            self.qdd = np.zeros(6, dtype=float)
            self.tau_applied = np.zeros(6, dtype=float)
            limit_violation = 0.0
            state_valid = False
        else:
            if self.control_mode == "pd_torque":
                if self.pd_markovian:
                    self.q_ref = np.clip(
                        self.q + action * self.action_scale * self.pd_max_offset,
                        self.low,
                        self.high,
                    )
                else:
                    self.q_ref = np.clip(
                        self.q_ref + action * self.action_scale * self.pd_delta_q_max,
                        np.maximum(self.low, self.q - self.pd_max_offset),
                        np.minimum(self.high, self.q + self.pd_max_offset),
                    )
                g_comp = (
                    self.dynamics.compute_gravity_torque(self.q, payload_mass=self.base_payload)
                    if (self.pd_gravity_comp and self.dyn_params.enable_gravity)
                    else np.zeros(6, dtype=float)
                )
                tau_cmd = self.pd_kp * (self.q_ref - self.q) - self.pd_kd * self.qd + g_comp
            else:
                tau_cmd = action * self.action_scale * self.dyn_params.max_torque - self.servo_kd * self.qd
            self.q, self.qd, self.qdd, self.tau_applied, limit_violation = self.dynamics.step(
                self.q, self.qd, tau_cmd, prev_tau=self.tau_applied
            )
            state_valid = bool(
                self.dynamics.last_state_valid
                and self.dynamics.is_state_finite(self.q, self.qd, self.qdd)
                and np.all(np.isfinite(self.tau_applied))
            )
        self.step_count += 1

        pts, _, rot = self.robot.forward_kinematics_frames(self.q)
        pos = pts[6]
        colliding, min_clearance, ee_colliding = self.collision_checker.check(pts)
        obs_dir = (
            self.collision_checker.nearest_obstacle_vector(pts)[0] if self.obstacle_obs_mode == "spatial" else None
        )

        self.path_length += float(np.linalg.norm(pos - self._prev_ee))
        self._prev_ee = pos.copy()

        pos_err = float(np.linalg.norm(pos - self.target_pos))
        rot_err = self.robot.orientation_error(rot, self.target_rot)

        emergency_stop = bool(not state_valid or not np.isfinite(pos_err) or not np.isfinite(rot_err))
        pos_success = bool(not emergency_stop and pos_err < self.pos_threshold)
        rot_success = bool(not emergency_stop and rot_err < self.rot_threshold)
        success = bool(pos_success and rot_success and not colliding and not emergency_stop)

        _, qd_norm, qdd_norm = self._normalized_state()
        tau_norm = self.tau_applied / self.dyn_params.max_torque

        reward, components = compute_v2_reward(
            weights=self.reward_weights,
            pos_err=pos_err if np.isfinite(pos_err) else 3.0,
            prev_pos_err=self.previous_pos_err,
            rot_err=rot_err if np.isfinite(rot_err) else float(np.pi),
            prev_rot_err=self.previous_rot_err,
            qd_norm=qd_norm,
            qdd_norm=qdd_norm,
            tau_norm=tau_norm,
            action=action,
            prev_action=self.previous_action,
            limit_violation=limit_violation,
            colliding=colliding,
            success=success,
            min_clearance=min_clearance,
        )
        if emergency_stop or not np.isfinite(reward):
            emergency_stop = True
            success = False
            reward = float(-self.reward_weights.w_collision)

        self.previous_pos_err = pos_err if np.isfinite(pos_err) else self.previous_pos_err
        self.previous_rot_err = rot_err if np.isfinite(rot_err) else self.previous_rot_err
        self.previous_action = action.copy()

        obs = self._observation(pos, rot, min_clearance, obs_dir=obs_dir)
        if not np.all(np.isfinite(obs)):
            emergency_stop = True
            success = False
            obs = np.clip(
                np.nan_to_num(obs, nan=0.0, posinf=self.observation_space.high, neginf=self.observation_space.low),
                self.observation_space.low,
                self.observation_space.high,
            ).astype(np.float32)

        terminated = bool(success or emergency_stop or (colliding and self.terminate_on_collision))
        truncated = bool(self.step_count >= self.max_episode_steps)

        info = {
            "distance": pos_err,
            "pos_error_m": pos_err,
            "rot_distance": rot_err,
            "rot_error_rad": rot_err,
            "initial_distance": self.initial_distance,
            "path_length": self.path_length,
            "pos_success": pos_success,
            "rot_success": rot_success,
            "success": success,
            "colliding": colliding,
            "ee_colliding": ee_colliding,
            "emergency_stop": emergency_stop,
            "state_valid": state_valid and not emergency_stop,
            "action_sanitized": action_sanitized,
            "min_clearance_m": min_clearance,
            "mean_abs_vel": float(np.mean(np.abs(self.qd))),
            "mean_abs_acc": float(np.mean(np.abs(self.qdd))),
            "mean_abs_torque": float(np.mean(np.abs(self.tau_applied))),
            "mean_abs_gravity_torque": float(np.mean(np.abs(self.dynamics.last_gravity_torque))),
            "mean_abs_torque_rate": float(np.mean(np.abs(self.dynamics.last_torque_rate))),
            "payload_mass_kg": float(self.dyn_params.payload_mass),
            "effective_inertia_mean": float(np.mean(self.dynamics.last_effective_inertia)),
            "action_cost": components["torque_cost"],
            "smoothness_cost": components["smooth_cost"],
            "clearance_cost": components["clearance_cost"],
            "limit_violation": limit_violation,
        }
        return obs, reward, terminated, truncated, info
