"""Version 2 full 6-DOF PUMA-560-style kinematics with wrist tool flange (d6 = 0.08 m).

Modeling assumptions:
- Uses standard Denavit-Hartenberg (DH) convention:
  T_i = Rot_z(theta_i) @ Trans_z(d_i) @ Trans_x(a_i) @ Rot_x(alpha_i).
- Simplified educational PUMA-560-style geometry (not manufacturer-calibrated).
- Unlike V1 (where d6 = 0.0), V2 sets d6 = 0.08 m so that wrist rotations
  (joints 4, 5, 6) physically displace the tool tip and visibly orient the
  end-effector frame in 3-D space.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


class PUMA560KinematicsV2:
    """Six-revolute-joint manipulator with full 6-DOF position and SO(3) orientation."""

    DOF = 6
    A = np.array([0.0, 0.4318, 0.0203, 0.0, 0.0, 0.0], dtype=float)
    ALPHA = np.deg2rad(np.array([90.0, 0.0, -90.0, 90.0, -90.0, 0.0], dtype=float))
    D = np.array([0.0, 0.0, 0.15005, 0.4318, 0.0, 0.08], dtype=float)
    JOINT_LIMITS = np.deg2rad(
        np.array([[-160, 160], [-110, 125], [-135, 135], [-266, 266], [-100, 100], [-266, 266]], dtype=float)
    )

    def __init__(
        self,
        a: np.ndarray | None = None,
        alpha: np.ndarray | None = None,
        d: np.ndarray | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> None:
        self.a = self.A.copy() if a is None else np.asarray(a, dtype=float).reshape(self.DOF)
        self.alpha = self.ALPHA.copy() if alpha is None else np.asarray(alpha, dtype=float).reshape(self.DOF)
        self.d = self.D.copy() if d is None else np.asarray(d, dtype=float).reshape(self.DOF)
        self.joint_limits = (
            self.JOINT_LIMITS.copy()
            if joint_limits is None
            else np.asarray(joint_limits, dtype=float).reshape(self.DOF, 2)
        )
        self._ca = np.cos(self.alpha)
        self._sa = np.sin(self.alpha)

    @staticmethod
    def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
        """Compute individual 4x4 standard DH homogeneous transformation matrix."""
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

    def forward_kinematics_frames(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (origins (7, 3), z_axes (6, 3), ee_rotation (3, 3)) in one fast pass."""
        q = np.asarray(joint_angles, dtype=float).reshape(self.DOF)
        ct_arr = np.cos(q)
        st_arr = np.sin(q)
        ca_arr = self._ca
        sa_arr = self._sa
        a_arr = self.a
        d_arr = self.d

        origins = np.empty((7, 3), dtype=float)
        z_axes = np.empty((6, 3), dtype=float)
        # Running rotation matrix columns r0, r1, r2 and position p (initialized to identity / origin)
        r00, r01, r02 = 1.0, 0.0, 0.0
        r10, r11, r12 = 0.0, 1.0, 0.0
        r20, r21, r22 = 0.0, 0.0, 1.0
        px, py, pz = 0.0, 0.0, 0.0

        origins[0, 0] = 0.0
        origins[0, 1] = 0.0
        origins[0, 2] = 0.0

        for i in range(6):
            z_axes[i, 0] = r02
            z_axes[i, 1] = r12
            z_axes[i, 2] = r22

            ct = float(ct_arr[i])
            st = float(st_arr[i])
            ca = float(ca_arr[i])
            sa = float(sa_arr[i])
            ai = float(a_arr[i])
            di = float(d_arr[i])

            # Translation update: p_new = p + R @ [a*ct, a*st, d]^T
            lx = ai * ct
            ly = ai * st
            px = px + r00 * lx + r01 * ly + r02 * di
            py = py + r10 * lx + r11 * ly + r12 * di
            pz = pz + r20 * lx + r21 * ly + r22 * di

            origins[i + 1, 0] = px
            origins[i + 1, 1] = py
            origins[i + 1, 2] = pz

            # Rotation update: R_new = R @ [[ct, -st*ca, st*sa], [st, ct*ca, -ct*sa], [0, sa, ca]]
            m01 = -st * ca
            m02 = st * sa
            m11 = ct * ca
            m12 = -ct * sa

            nr00 = r00 * ct + r01 * st
            nr01 = r00 * m01 + r01 * m11 + r02 * sa
            nr02 = r00 * m02 + r01 * m12 + r02 * ca

            nr10 = r10 * ct + r11 * st
            nr11 = r10 * m01 + r11 * m11 + r12 * sa
            nr12 = r10 * m02 + r11 * m12 + r12 * ca

            nr20 = r20 * ct + r21 * st
            nr21 = r20 * m01 + r21 * m11 + r22 * sa
            nr22 = r20 * m02 + r21 * m12 + r22 * ca

            r00, r01, r02 = nr00, nr01, nr02
            r10, r11, r12 = nr10, nr11, nr12
            r20, r21, r22 = nr20, nr21, nr22

        ee_rot = np.array(
            [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]],
            dtype=float,
        )
        return origins, z_axes, ee_rot

    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """Return 4x4 base-to-tool homogeneous transformation matrix."""
        origins, _, ee_rot = self.forward_kinematics_frames(joint_angles)
        T = np.eye(4, dtype=float)
        T[:3, :3] = ee_rot
        T[:3, 3] = origins[6]
        return T

    def forward_kinematics_pose(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (position (3,), rotation_matrix (3, 3)) of the end effector."""
        origins, _, ee_rot = self.forward_kinematics_frames(joint_angles)
        return origins[6].copy(), ee_rot

    def joint_frames(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (origins (7, 3), z_axes (6, 3)) for base and all 6 joint/tool frames.

        In standard DH convention, joint i (0-indexed) rotates about z_axes[i]
        passing through origins[i]. origins[6] is the end-effector tool position.
        """
        origins, z_axes, _ = self.forward_kinematics_frames(joint_angles)
        return origins, z_axes

    def joint_positions(self, joint_angles: np.ndarray) -> np.ndarray:
        """Return (7, 3) array of base and all 6 joint/tool frame origins in metres."""
        origins, _, _ = self.forward_kinematics_frames(joint_angles)
        return origins

    @staticmethod
    def rotation_matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to canonical unit quaternion [w, x, y, z] (w >= 0)."""
        R = np.asarray(rot, dtype=float).reshape(3, 3)
        trace = float(np.trace(R))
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
        """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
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
            diag = np.maximum(0.5 * (np.diag(R_err) + 1.0), 0.0)
            axis = np.sqrt(diag)
            if np.linalg.norm(axis) < 1e-9:
                return np.array([angle, 0.0, 0.0], dtype=float)
            axis /= np.linalg.norm(axis)
            return angle * axis
        return (angle / norm) * skew

    def inverse_kinematics_pose(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray | None = None,
        initial_guess: np.ndarray | None = None,
        max_nfev: int = 400,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Solve bounded least-squares IK for 6-DOF pose (or position-only if target_rotation is None).

        Returns (q, pos_error_m, rot_error_rad, success). Safely handles unreachable targets
        and non-convergence by returning success=False without raising.
        """
        target_pos = np.asarray(target_position, dtype=float).reshape(3)
        if not np.all(np.isfinite(target_pos)):
            return np.zeros(self.DOF), float("inf"), float("inf"), False

        lower, upper = self.joint_limits[:, 0], self.joint_limits[:, 1]
        seed = np.zeros(self.DOF) if initial_guess is None else np.asarray(initial_guess, dtype=float)
        seed = np.clip(seed.reshape(self.DOF), lower + 1e-6, upper - 1e-6)

        if target_rotation is None:

            def residual(q: np.ndarray) -> np.ndarray:
                pos, _ = self.forward_kinematics_pose(q)
                return pos - target_pos

            result = least_squares(residual, seed, bounds=(lower, upper), max_nfev=max_nfev, xtol=1e-8, ftol=1e-8)
            pos, _ = self.forward_kinematics_pose(result.x)
            pos_err = float(np.linalg.norm(pos - target_pos))
            return result.x, pos_err, 0.0, bool(result.success and pos_err < pos_tol)

        target_rot = np.asarray(target_rotation, dtype=float).reshape(3, 3)

        def residual_pose(q: np.ndarray) -> np.ndarray:
            pos, rot = self.forward_kinematics_pose(q)
            return np.concatenate([pos - target_pos, 0.25 * self.orientation_error_vector(rot, target_rot)])

        result = least_squares(residual_pose, seed, bounds=(lower, upper), max_nfev=max_nfev, xtol=1e-8, ftol=1e-8)
        pos, rot = self.forward_kinematics_pose(result.x)
        pos_err = float(np.linalg.norm(pos - target_pos))
        rot_err = self.orientation_error(rot, target_rot)
        return result.x, pos_err, rot_err, bool(result.success and pos_err < pos_tol and rot_err < rot_tol)
