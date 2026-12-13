"""Configurable reward shaping for Version 2 6-DOF torque-controlled reaching."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RewardWeights:
    """Weights for the Version 2 pose-reaching, obstacle clearance, and dynamics reward.

    Uses potential-based progress shaping (both linear far-field and exponential
    near-field precision potentials) combined with non-positive error and effort costs
    so that reaching the 6-DOF target early is always strictly preferable to hovering.
    """

    w_pos_progress: float = 18.0
    w_rot_progress: float = 5.0
    w_pos_err: float = 1.0
    w_rot_err: float = 0.35
    w_pos_precision: float = 8.0
    w_rot_precision: float = 6.0
    w_pose_precision: float = 10.0
    pos_precision_scale: float = 0.12
    rot_precision_scale: float = 0.40
    w_step: float = 0.03
    w_vel: float = 0.01
    w_acc: float = 0.005
    w_torque: float = 0.01
    w_smooth: float = 0.02
    w_limit: float = 2.0
    w_clearance: float = 1.2
    clearance_margin_m: float = 0.10
    w_collision: float = 120.0
    w_success: float = 30.0
    reward_scale: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict) -> "RewardWeights":
        return cls(**{k: float(v) for k, v in cfg.items() if hasattr(cls, k)})


def compute_v2_reward(
    weights: RewardWeights,
    pos_err: float,
    prev_pos_err: float,
    rot_err: float,
    prev_rot_err: float,
    qd_norm: np.ndarray,
    qdd_norm: np.ndarray,
    tau_norm: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    limit_violation: float,
    colliding: bool,
    success: bool,
    min_clearance: float = float("inf"),
) -> tuple[float, dict[str, float]]:
    """Compute scalar reward and diagnostic component breakdown."""
    pos_progress = prev_pos_err - pos_err
    rot_progress = prev_rot_err - rot_err

    pos_scale = max(weights.pos_precision_scale, 1e-6)
    rot_scale = max(weights.rot_precision_scale, 1e-6)
    pos_k = float(np.exp(-pos_err / pos_scale))
    prev_pos_k = float(np.exp(-prev_pos_err / pos_scale))
    rot_k = float(np.exp(-rot_err / rot_scale))
    prev_rot_k = float(np.exp(-prev_rot_err / rot_scale))

    pos_prec_progress = pos_k - prev_pos_k
    rot_prec_progress = rot_k - prev_rot_k
    pose_prec_progress = (pos_k * rot_k) - (prev_pos_k * prev_rot_k)

    vel_cost = float(np.mean(np.square(qd_norm)))
    acc_cost = float(np.mean(np.square(qdd_norm)))
    torque_cost = float(np.mean(np.square(tau_norm)))
    smooth_cost = float(np.mean(np.square(action - prev_action)))

    clearance_cost = 0.0
    if np.isfinite(min_clearance) and weights.clearance_margin_m > 0.0:
        if min_clearance < weights.clearance_margin_m:
            ratio = (weights.clearance_margin_m - max(min_clearance, 0.0)) / weights.clearance_margin_m
            clearance_cost = float(ratio * ratio)

    total = (
        weights.w_pos_progress * pos_progress
        + weights.w_rot_progress * rot_progress
        + weights.w_pos_precision * pos_prec_progress
        + weights.w_rot_precision * rot_prec_progress
        + weights.w_pose_precision * pose_prec_progress
        - weights.w_pos_err * pos_err
        - weights.w_rot_err * rot_err
        - weights.w_step
        - weights.w_vel * vel_cost
        - weights.w_acc * acc_cost
        - weights.w_torque * torque_cost
        - weights.w_smooth * smooth_cost
        - weights.w_limit * limit_violation
        - weights.w_clearance * clearance_cost
    )
    if colliding:
        total -= weights.w_collision
    if success:
        total += weights.w_success

    total *= weights.reward_scale

    components = {
        "pos_progress": float(weights.w_pos_progress * pos_progress),
        "rot_progress": float(weights.w_rot_progress * rot_progress),
        "pos_prec_progress": float(weights.w_pos_precision * pos_prec_progress),
        "rot_prec_progress": float(weights.w_rot_precision * rot_prec_progress),
        "pose_prec_progress": float(weights.w_pose_precision * pose_prec_progress),
        "pos_penalty": float(-weights.w_pos_err * pos_err),
        "rot_penalty": float(-weights.w_rot_err * rot_err),
        "vel_cost": float(vel_cost),
        "acc_cost": float(acc_cost),
        "torque_cost": float(torque_cost),
        "smooth_cost": float(smooth_cost),
        "clearance_cost": float(clearance_cost),
    }
    return float(total), components
