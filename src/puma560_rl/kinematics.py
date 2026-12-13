"""Forward and inverse kinematics for an educational PUMA 560-style arm.

The DH values below are a commonly used simplified PUMA-560 geometry. This
model is intended for simulation/learning, not hardware calibration or
safety-critical robot control. Angles are radians and distances are metres.

Note on spherical wrist geometry:
In this simplified DH table, a4=a5=a6=0 and d5=d6=0, so joints 4, 5, and 6
form a spherical wrist centered at the end-effector origin. Consequently, joints
1-3 govern end-effector XYZ position while joints 4-6 (together with joints 1-3)
govern the 3-D end-effector orientation R in SO(3).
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
            transform = transform @ self._dh_transform(self.A[i], self.ALPHA[i], self.D[i], q[i])
        return transform

    def forward_kinematics_pose(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (position (3,), rotation_matrix (3, 3)) of the end effector."""
        transform = self.forward_kinematics(joint_angles)
        return transform[:3, 3].copy(), transform[:3, :3].copy()

    def joint_positions(self, joint_angles: np.ndarray) -> np.ndarray:
        """Return base and six joint/tool positions for 3-D plotting."""
        q = np.asarray(joint_angles, dtype=float).reshape(self.DOF)
        transform = np.eye(4)
        points = [transform[:3, 3].copy()]
        for i in range(self.DOF):
            transform = transform @ self._dh_transform(self.A[i], self.ALPHA[i], self.D[i], q[i])
            points.append(transform[:3, 3].copy())
        return np.asarray(points)

    def tool_axes(self, joint_angles: np.ndarray, axis_length: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
        """Return (origin (3,), endpoints (3, 3)) for X, Y, Z tool coordinate axes."""
        pos, rot = self.forward_kinematics_pose(joint_angles)
        # Each row i of endpoints is pos + axis_length * rot[:, i]
        endpoints = pos[None, :] + axis_length * rot.T
        return pos, endpoints

    @staticmethod
    def rotation_matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
        """Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z] with w >= 0."""
        R = np.asarray(rot, dtype=float).reshape(3, 3)
        trace = np.trace(R)
        if trace > 0.0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        quat = np.array([w, x, y, z], dtype=float)
        quat /= np.linalg.norm(quat)
        if quat[0] < 0.0:
            quat = -quat
        return quat

    @staticmethod
    def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
        """Convert a unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
        q = np.asarray(quat, dtype=float).reshape(4)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=float,
        )

    @staticmethod
    def orientation_error(rot_current: np.ndarray, rot_target: np.ndarray) -> float:
        """Geodesic angle (radians in [0, pi]) between two SO(3) rotation matrices."""
        R_rel = np.asarray(rot_current, dtype=float).T @ np.asarray(rot_target, dtype=float)
        cos_angle = np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0)
        return float(np.arccos(cos_angle))

    @staticmethod
    def orientation_error_vector(rot_current: np.ndarray, rot_target: np.ndarray) -> np.ndarray:
        """Axis-angle rotation error vector (radians, 3-D) from rot_current to rot_target."""
        R_err = np.asarray(rot_target, dtype=float) @ np.asarray(rot_current, dtype=float).T
        angle = float(np.arccos(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0)))
        if angle < 1e-7:
            return np.zeros(3, dtype=float)
        skew = np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=float,
        )
        norm = float(np.linalg.norm(skew))
        if norm < 1e-9:
            # Near pi: extract axis from diagonal of R_err
            diag = np.maximum(0.5 * (np.diag(R_err) + 1.0), 0.0)
            axis = np.sqrt(diag)
            if np.linalg.norm(axis) < 1e-9:
                return np.array([angle, 0.0, 0.0], dtype=float)
            axis /= np.linalg.norm(axis)
            return angle * axis
        return (angle / norm) * skew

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
            residual,
            seed,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
        )
        error = float(np.linalg.norm(residual(result.x)))
        return result.x, error, bool(result.success and error < 1e-3)

    def inverse_kinematics_pose(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        initial_guess: np.ndarray | None = None,
        max_nfev: int = 400,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Numerically solve full 6-DOF pose IK (position + orientation)."""
        target_pos = np.asarray(target_position, dtype=float).reshape(3)
        target_rot = np.asarray(target_rotation, dtype=float).reshape(3, 3)
        lower, upper = self.joint_limits[:, 0], self.joint_limits[:, 1]
        seed = np.zeros(self.DOF) if initial_guess is None else np.asarray(initial_guess, dtype=float)
        seed = np.clip(seed.reshape(self.DOF), lower + 1e-6, upper - 1e-6)

        def residual(q: np.ndarray) -> np.ndarray:
            pos, rot = self.forward_kinematics_pose(q)
            pos_err = pos - target_pos
            rot_err = self.orientation_error_vector(rot, target_rot)
            return np.concatenate([pos_err, 0.25 * rot_err])

        result = least_squares(
            residual,
            seed,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
        )
        pos, rot = self.forward_kinematics_pose(result.x)
        pos_err = float(np.linalg.norm(pos - target_pos))
        rot_err = self.orientation_error(rot, target_rot)
        return result.x, pos_err, rot_err, bool(result.success and pos_err < 1e-3 and rot_err < 1e-2)
