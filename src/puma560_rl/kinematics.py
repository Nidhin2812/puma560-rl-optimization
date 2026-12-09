"""Forward and inverse kinematics for an educational PUMA 560-style arm.

The DH values below are a commonly used simplified PUMA-560 geometry. This
model is intended for simulation/learning, not hardware calibration or
safety-critical robot control. Angles are radians and distances are metres.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


class PUMA560Kinematics:
    """Six-revolute-joint manipulator using standard DH transformations."""

    DOF = 6
    # Standard DH parameters: (a_i, alpha_i, d_i, theta_offset_i).
    A = np.array([0.0, 0.4318, 0.0203, 0.0, 0.0, 0.0], dtype=float)
    ALPHA = np.array([np.pi / 2, 0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, 0.0])
    D = np.array([0.0, 0.0, 0.15005, 0.4318, 0.0, 0.0], dtype=float)
    JOINT_LIMITS = np.deg2rad(
        np.array([[-160, 160], [-110, 125], [-135, 135], [-266, 266], [-100, 100], [-266, 266]], dtype=float)
    )

    def __init__(self) -> None:
        # Avoid mutable class-level arrays being changed by callers.
        self.joint_limits = self.JOINT_LIMITS.copy()

    @staticmethod
    def _dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """Return the 4x4 base-to-tool homogeneous transform."""
        q = np.asarray(joint_angles, dtype=float).reshape(self.DOF)
        transform = np.eye(4)
        for i in range(self.DOF):
            transform = transform @ self._dh_transform(
                self.A[i], self.ALPHA[i], self.D[i], q[i]
            )
        return transform

    def joint_positions(self, joint_angles: np.ndarray) -> np.ndarray:
        """Return base and six joint/tool positions for 3-D plotting."""
        q = np.asarray(joint_angles, dtype=float).reshape(self.DOF)
        transform = np.eye(4)
        points = [transform[:3, 3].copy()]
        for i in range(self.DOF):
            transform = transform @ self._dh_transform(
                self.A[i], self.ALPHA[i], self.D[i], q[i]
            )
            points.append(transform[:3, 3].copy())
        return np.asarray(points)

    def inverse_kinematics(
        self,
        target_position: np.ndarray,
        initial_guess: np.ndarray | None = None,
        max_nfev: int = 250,
    ) -> tuple[np.ndarray, float, bool]:
        """Numerically solve position-only IK using bounded least squares.

        Returns (joint_angles, position_error_metres, solver_success). Orientation
        is not constrained; multiple valid joint configurations may exist.
        """
        target = np.asarray(target_position, dtype=float).reshape(3)
        lower, upper = self.joint_limits[:, 0], self.joint_limits[:, 1]
        seed = np.zeros(self.DOF) if initial_guess is None else np.asarray(initial_guess, dtype=float)
        seed = np.clip(seed.reshape(self.DOF), lower + 1e-6, upper - 1e-6)

        def residual(q: np.ndarray) -> np.ndarray:
            return self.forward_kinematics(q)[:3, 3] - target

        result = least_squares(
            residual, seed, bounds=(lower, upper), max_nfev=max_nfev,
            xtol=1e-8, ftol=1e-8, gtol=1e-8,
        )
        error = float(np.linalg.norm(residual(result.x)))
        return result.x, error, bool(result.success and error < 1e-3)
