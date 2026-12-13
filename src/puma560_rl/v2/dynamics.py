"""Actuator and rigid-body rotational dynamics for Version 2.

Supports two selectable dynamics formulations via ``dynamics_mode``:
1. ``"coupled"`` (default): Configuration-dependent coupled manipulator dynamics
       M(q) * q_ddot + C(q, q_dot) * q_dot + G(q, m_p) + F(q_dot) = tau
   where:
   - M(q) is the symmetric positive-definite 6x6 mass/inertia matrix constructed via
     the Lagrangian kinetic-energy sum over lumped link masses, rotor inertias,
     and the end-effector payload (with parallel-axis and rotational inertia):
         M(q) = diag(I_rotor) + sum_k m_k J_{v,k}(q)^T J_{v,k}(q)
                + m_p J_{v,ee}(q)^T J_{v,ee}(q) + I_p J_{omega,ee}(q)^T J_{omega,ee}(q)
   - C(q, q_dot) * q_dot is the Coriolis/centrifugal torque vector computed from
     the Christoffel symbols of the first kind of M(q), ensuring skew-symmetry of
     M_dot(q) - 2*C(q, q_dot).
   - G(q, m_p) = grad_q U(q) is the exact static gravity torque for the same lumped
     link masses and payload.
   - F(q_dot) = b * q_dot + tau_c * tanh(q_dot / v_eps) is viscous + smooth Coulomb friction.
2. ``"independent"``: Simplified diagonal effective-inertia approximation without
   off-diagonal inertia coupling or Coriolis/centrifugal terms.

All modes enforce actuator torque saturation, torque-rate (slew) limits,
velocity/acceleration limits, mechanical joint stops, and NaN/Inf safety checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import PUMA560KinematicsV2


@dataclass
class JointDynamicsParams:
    """Physical and numerical integration parameters for 6-DOF joint dynamics."""

    control_dt: float
    substeps: int
    inertia: np.ndarray
    max_torque: np.ndarray
    viscous_damping: np.ndarray
    coulomb_friction: np.ndarray
    friction_vel_eps: float
    max_velocity: np.ndarray
    max_acceleration: np.ndarray
    joint_limits: np.ndarray
    max_torque_rate: np.ndarray = field(default_factory=lambda: np.full(6, np.inf, dtype=float))
    link_masses: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=float))
    gravity_mps2: float = 9.81
    enable_gravity: bool = True
    payload_mass: float = 0.0
    payload_radius: float = 0.04
    dynamics_mode: str = "coupled"

    def __post_init__(self) -> None:
        self.inertia = np.asarray(self.inertia, dtype=float).reshape(6)
        self.max_torque = np.asarray(self.max_torque, dtype=float).reshape(6)
        self.viscous_damping = np.asarray(self.viscous_damping, dtype=float).reshape(6)
        self.coulomb_friction = np.asarray(self.coulomb_friction, dtype=float).reshape(6)
        self.max_velocity = np.asarray(self.max_velocity, dtype=float).reshape(6)
        self.max_acceleration = np.asarray(self.max_acceleration, dtype=float).reshape(6)
        self.joint_limits = np.asarray(self.joint_limits, dtype=float).reshape(6, 2)
        self.max_torque_rate = np.asarray(self.max_torque_rate, dtype=float).reshape(6)
        self.link_masses = np.asarray(self.link_masses, dtype=float).reshape(6)
        self.gravity_mps2 = float(self.gravity_mps2)
        self.enable_gravity = bool(self.enable_gravity)
        self.payload_mass = float(self.payload_mass)
        self.payload_radius = float(self.payload_radius)
        self.dynamics_mode = str(self.dynamics_mode)
        if self.dynamics_mode not in ("coupled", "independent"):
            raise ValueError(f"dynamics_mode must be 'coupled' or 'independent', got {self.dynamics_mode!r}")
        if self.payload_mass < 0.0:
            raise ValueError(f"payload_mass must be non-negative, got {self.payload_mass}")
        if self.payload_radius < 0.0:
            raise ValueError(f"payload_radius must be non-negative, got {self.payload_radius}")
        if np.any(self.max_torque_rate <= 0.0):
            raise ValueError("max_torque_rate entries must be strictly positive")
        if np.any(self.link_masses < 0.0):
            raise ValueError("link_masses entries must be non-negative")

    @classmethod
    def from_config(cls, dyn_cfg: dict, joint_limits: np.ndarray) -> "JointDynamicsParams":
        max_torque = np.asarray(dyn_cfg["max_torque_nm"], dtype=float).reshape(6)
        default_rate = 10.0 * max_torque
        return cls(
            control_dt=float(dyn_cfg["control_dt"]),
            substeps=int(dyn_cfg["substeps"]),
            inertia=np.asarray(dyn_cfg["inertia_kg_m2"], dtype=float).reshape(6),
            max_torque=max_torque,
            viscous_damping=np.asarray(dyn_cfg["viscous_damping_nms_rad"], dtype=float).reshape(6),
            coulomb_friction=np.asarray(dyn_cfg["coulomb_friction_nm"], dtype=float).reshape(6),
            friction_vel_eps=float(dyn_cfg["friction_vel_eps_rad_s"]),
            max_velocity=np.asarray(dyn_cfg["max_velocity_rad_s"], dtype=float).reshape(6),
            max_acceleration=np.asarray(dyn_cfg["max_acceleration_rad_s2"], dtype=float).reshape(6),
            joint_limits=np.asarray(joint_limits, dtype=float).reshape(6, 2),
            max_torque_rate=np.asarray(dyn_cfg.get("max_torque_rate_nm_s", default_rate), dtype=float).reshape(6),
            link_masses=np.asarray(dyn_cfg.get("link_masses_kg", np.zeros(6, dtype=float)), dtype=float).reshape(6),
            gravity_mps2=float(dyn_cfg.get("gravity_m_s2", 9.81)),
            enable_gravity=bool(dyn_cfg.get("enable_gravity", True)),
            payload_mass=float(dyn_cfg.get("payload_mass_kg", 0.0)),
            payload_radius=float(dyn_cfg.get("payload_radius_m", 0.04)),
            dynamics_mode=str(dyn_cfg.get("dynamics_mode", "coupled")),
        )


class ActuatorDynamics:
    """Simulates torque-driven 6-DOF joint motion with coupled/independent dynamics."""

    def __init__(
        self,
        params: JointDynamicsParams,
        kinematics: PUMA560KinematicsV2 | None = None,
    ) -> None:
        self.params = params
        self.kinematics = (
            kinematics if kinematics is not None else PUMA560KinematicsV2(joint_limits=params.joint_limits)
        )
        self.sim_dt = self.params.control_dt / max(1, self.params.substeps)
        self.last_gravity_torque = np.zeros(6, dtype=float)
        self.last_coriolis_torque = np.zeros(6, dtype=float)
        self.last_mass_matrix = np.diag(self.params.inertia).copy()
        self.last_effective_inertia = self.params.inertia.copy()
        self.last_torque_rate = np.zeros(6, dtype=float)
        self.last_state_valid = True

    def set_payload_mass(self, payload_mass_kg: float) -> None:
        """Update end-effector payload mass (kg) at runtime."""
        mass = float(payload_mass_kg)
        if not np.isfinite(mass) or mass < 0.0:
            raise ValueError(f"payload_mass_kg must be finite and non-negative, got {mass}")
        self.params.payload_mass = mass

    def saturate_torque(self, tau_cmd: np.ndarray) -> np.ndarray:
        """Sanitize non-finite values and clip motor torques to [-max_torque, max_torque]."""
        tau = np.asarray(tau_cmd, dtype=float).reshape(6)
        tau = np.nan_to_num(tau, nan=0.0, posinf=self.params.max_torque, neginf=-self.params.max_torque)
        return np.clip(tau, -self.params.max_torque, self.params.max_torque)

    def apply_torque_rate_limit(
        self,
        tau_cmd: np.ndarray,
        prev_tau: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Apply torque saturation and actuator slew-rate limit over interval dt (s)."""
        tau_sat = self.saturate_torque(tau_cmd)
        prev = self.saturate_torque(prev_tau)
        max_delta = self.params.max_torque_rate * max(0.0, float(dt))
        tau_limited = np.clip(tau_sat, prev - max_delta, prev + max_delta)
        return np.clip(tau_limited, -self.params.max_torque, self.params.max_torque)

    @staticmethod
    def is_state_finite(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray | None = None) -> bool:
        """Return True iff joint state arrays contain only finite numerical values."""
        ok = bool(np.all(np.isfinite(q)) and np.all(np.isfinite(qd)))
        if qdd is not None:
            ok = ok and bool(np.all(np.isfinite(qdd)))
        return ok

    def compute_friction_torque(self, qd: np.ndarray) -> np.ndarray:
        """Smooth Coulomb friction opposing velocity without zero-velocity chattering."""
        return self.params.coulomb_friction * np.tanh(qd / self.params.friction_vel_eps)

    def potential_energy(self, q: np.ndarray, payload_mass: float | None = None) -> float:
        """Gravitational potential energy U(q) (J) of lumped link masses and payload."""
        if not self.params.enable_gravity or self.params.gravity_mps2 == 0.0:
            return 0.0
        origins, _ = self.kinematics.joint_frames(q)
        coms = 0.5 * (origins[:-1] + origins[1:])  # (6, 3)
        m_p = self.params.payload_mass if payload_mass is None else float(payload_mass)
        u_links = float(np.dot(self.params.link_masses, coms[:, 2])) * self.params.gravity_mps2
        u_payload = m_p * self.params.gravity_mps2 * float(origins[6, 2])
        return u_links + u_payload

    def _mass_matrix_from_frames(
        self,
        origins: np.ndarray,
        z_axes: np.ndarray,
        payload_mass: float | None = None,
    ) -> np.ndarray:
        """Compute symmetric positive-definite 6x6 joint-space mass matrix M(q) (kg*m^2)."""
        m_p = self.params.payload_mass if payload_mass is None else float(payload_mass)
        M = np.diag(self.params.inertia).astype(float)

        zx = z_axes[:, 0]
        zy = z_axes[:, 1]
        zz = z_axes[:, 2]

        # Link lumped-mass linear Jacobians J_{v,k} at segment midpoints
        link_masses = self.params.link_masses
        for k in range(6):
            m_k = float(link_masses[k])
            if m_k <= 0.0:
                continue
            cx = 0.5 * (origins[k, 0] + origins[k + 1, 0])
            cy = 0.5 * (origins[k, 1] + origins[k + 1, 1])
            cz = 0.5 * (origins[k, 2] + origins[k + 1, 2])
            n = k + 1
            rx = cx - origins[:n, 0]
            ry = cy - origins[:n, 1]
            rz = cz - origins[:n, 2]
            jx = zy[:n] * rz - zz[:n] * ry
            jy = zz[:n] * rx - zx[:n] * rz
            jz = zx[:n] * ry - zy[:n] * rx
            J_k = np.vstack((jx, jy, jz))  # (3, n)
            M[:n, :n] += m_k * (J_k.T @ J_k)

        # End-effector payload translational + spherical rotational inertia
        if m_p > 0.0:
            rx = origins[6, 0] - origins[:6, 0]
            ry = origins[6, 1] - origins[:6, 1]
            rz = origins[6, 2] - origins[:6, 2]
            J_ee = np.vstack((zy * rz - zz * ry, zz * rx - zx * rz, zx * ry - zy * rx))  # (3, 6)
            M += m_p * (J_ee.T @ J_ee)
            sphere_i = 0.4 * m_p * (self.params.payload_radius**2)
            if sphere_i > 0.0:
                M += sphere_i * (z_axes @ z_axes.T)

        return 0.5 * (M + M.T)

    def compute_mass_matrix(
        self,
        q: np.ndarray,
        payload_mass: float | None = None,
    ) -> np.ndarray:
        """Compute symmetric positive-definite 6x6 mass matrix M(q) (kg*m^2)."""
        origins, z_axes, _ = self.kinematics.forward_kinematics_frames(q)
        return self._mass_matrix_from_frames(origins, z_axes, payload_mass=payload_mass)

    def compute_coriolis_matrix(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        payload_mass: float | None = None,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """Compute 6x6 Coriolis/centrifugal matrix C(q, qd) via Christoffel symbols of M(q)."""
        q_arr = np.asarray(q, dtype=float).reshape(6)
        qd_arr = np.asarray(qd, dtype=float).reshape(6)
        if np.all(np.abs(qd_arr) < 1e-12):
            return np.zeros((6, 6), dtype=float)

        # Partial derivatives dM/dq_k via central finite differences (6x6x6)
        dM = np.empty((6, 6, 6), dtype=float)
        inv_2eps = 0.5 / eps
        for k in range(6):
            q_plus = q_arr.copy()
            q_minus = q_arr.copy()
            q_plus[k] += eps
            q_minus[k] -= eps
            M_plus = self.compute_mass_matrix(q_plus, payload_mass=payload_mass)
            M_minus = self.compute_mass_matrix(q_minus, payload_mass=payload_mass)
            dM[k] = (M_plus - M_minus) * inv_2eps

        # C_{ij} = 0.5 * sum_k (dM_{ij}/dq_k + dM_{ik}/dq_j - dM_{jk}/dq_i) * qd_k
        # Vectorized: term1[i,j] = sum_k dM[k,i,j]*qd[k], etc.
        term1 = np.tensordot(qd_arr, dM, axes=(0, 0))  # (6, 6) -> [i, j]
        # dM[k, i, j] = dM_{ij}/dq_k; we need sum_k dM[j, i, k]*qd[k] and sum_k dM[i, j, k]*qd[k]
        dM_qd = np.tensordot(dM, qd_arr, axes=(2, 0))  # (6, 6) -> [k_deriv, i_row] = sum_j dM_{i,j}/dq_k * qd_j
        C = 0.5 * (term1 + dM_qd.T - dM_qd)
        return C

    def compute_coriolis_torque(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        payload_mass: float | None = None,
    ) -> np.ndarray:
        """Compute Coriolis and centrifugal torque vector C(q, q_dot) * q_dot (N*m)."""
        qd_arr = np.asarray(qd, dtype=float).reshape(6)
        if np.all(np.abs(qd_arr) < 1e-12):
            return np.zeros(6, dtype=float)
        C = self.compute_coriolis_matrix(q, qd_arr, payload_mass=payload_mass)
        return C @ qd_arr

    def kinetic_energy(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        payload_mass: float | None = None,
    ) -> float:
        """Compute rotational + translational kinetic energy 0.5 * qd^T M(q) qd (J)."""
        qd_arr = np.asarray(qd, dtype=float).reshape(6)
        M = self.compute_mass_matrix(q, payload_mass=payload_mass)
        return 0.5 * float(qd_arr @ M @ qd_arr)

    def _gravity_and_inertia_from_frames(
        self,
        origins: np.ndarray,
        z_axes: np.ndarray,
        payload_mass: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute (gravity_torque, diagonal_effective_inertia) from precomputed joint frames."""
        m_p = self.params.payload_mass if payload_mass is None else float(payload_mass)
        rx = origins[6, 0] - origins[:6, 0]
        ry = origins[6, 1] - origins[:6, 1]
        rz = origins[6, 2] - origins[:6, 2]
        zx = z_axes[:, 0]
        zy = z_axes[:, 1]
        zz = z_axes[:, 2]
        jx = zy * rz - zz * ry
        jy = zz * rx - zx * rz
        jz = zx * ry - zy * rx

        if m_p > 0.0:
            r_perp_sq = jx * jx + jy * jy + jz * jz
            sphere_i = 0.4 * m_p * (self.params.payload_radius**2)
            i_eff = self.params.inertia + m_p * r_perp_sq + sphere_i
        else:
            i_eff = self.params.inertia.copy()

        tau_g = np.zeros(6, dtype=float)
        if self.params.enable_gravity and self.params.gravity_mps2 != 0.0:
            g_z = self.params.gravity_mps2
            link_masses = self.params.link_masses
            for k in range(6):
                m_k = float(link_masses[k])
                if m_k <= 0.0:
                    continue
                cx = 0.5 * (origins[k, 0] + origins[k + 1, 0])
                cy = 0.5 * (origins[k, 1] + origins[k + 1, 1])
                jv_z = zx[: k + 1] * (cy - origins[: k + 1, 1]) - zy[: k + 1] * (cx - origins[: k + 1, 0])
                tau_g[: k + 1] += (m_k * g_z) * jv_z
            if m_p > 0.0:
                tau_g += (m_p * g_z) * jz

        return tau_g, i_eff

    def compute_gravity_torque(
        self,
        q: np.ndarray,
        payload_mass: float | None = None,
    ) -> np.ndarray:
        """Compute static gravity load torque G(q) (N*m) for links and payload."""
        if not self.params.enable_gravity or self.params.gravity_mps2 == 0.0:
            return np.zeros(6, dtype=float)
        origins, z_axes = self.kinematics.joint_frames(q)
        tau_g, _ = self._gravity_and_inertia_from_frames(origins, z_axes, payload_mass=payload_mass)
        return tau_g

    def compute_effective_inertia(
        self,
        q: np.ndarray,
        payload_mass: float | None = None,
    ) -> np.ndarray:
        """Compute diagonal effective joint inertia (kg*m^2)."""
        if self.params.dynamics_mode == "coupled":
            return np.diag(self.compute_mass_matrix(q, payload_mass=payload_mass)).copy()
        m_p = self.params.payload_mass if payload_mass is None else float(payload_mass)
        if m_p <= 0.0:
            return self.params.inertia.copy()
        origins, z_axes = self.kinematics.joint_frames(q)
        _, i_eff = self._gravity_and_inertia_from_frames(origins, z_axes, payload_mass=m_p)
        return i_eff

    def compute_acceleration(
        self,
        qd: np.ndarray,
        tau_applied: np.ndarray,
        q: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute angular acceleration from M(q) qdd + C(q,qd) qd + G(q) + F(qd) = tau.

        If ``q`` is None, falls back to gravity-free base inertia (legacy signature compatibility).
        """
        qd_arr = np.asarray(qd, dtype=float).reshape(6)
        tau_arr = np.asarray(tau_applied, dtype=float).reshape(6)
        damping = self.params.viscous_damping * qd_arr
        friction = self.compute_friction_torque(qd_arr)
        if q is None:
            tau_net = tau_arr - damping - friction
            qdd = tau_net / self.params.inertia
            return np.clip(qdd, -self.params.max_acceleration, self.params.max_acceleration)

        origins, z_axes, _ = self.kinematics.forward_kinematics_frames(q)
        tau_g, i_eff = self._gravity_and_inertia_from_frames(origins, z_axes)
        if self.params.dynamics_mode == "coupled":
            M = self._mass_matrix_from_frames(origins, z_axes)
            tau_c = self.compute_coriolis_torque(q, qd_arr)
            rhs = tau_arr - tau_c - tau_g - damping - friction
            qdd = np.linalg.solve(M, rhs)
        else:
            tau_net = tau_arr - tau_g - damping - friction
            qdd = tau_net / i_eff
        return np.clip(qdd, -self.params.max_acceleration, self.params.max_acceleration)

    def step(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        tau_cmd: np.ndarray,
        prev_tau: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Advance joint state over one control_dt via semi-implicit Euler sub-stepping."""
        q_curr = np.asarray(q, dtype=float).reshape(6).copy()
        qd_curr = np.asarray(qd, dtype=float).reshape(6).copy()
        lower = self.params.joint_limits[:, 0]
        upper = self.params.joint_limits[:, 1]

        if not self.is_state_finite(q_curr, qd_curr):
            self.last_state_valid = False
            q_safe = np.clip(np.nan_to_num(q_curr, nan=0.0, posinf=upper, neginf=lower), lower, upper)
            zeros = np.zeros(6, dtype=float)
            self.last_gravity_torque = zeros.copy()
            self.last_coriolis_torque = zeros.copy()
            self.last_mass_matrix = np.diag(self.params.inertia).copy()
            self.last_effective_inertia = self.params.inertia.copy()
            self.last_torque_rate = zeros.copy()
            return q_safe, zeros.copy(), zeros.copy(), zeros.copy(), 0.0

        tau_target = self.saturate_torque(tau_cmd)
        use_rate_limit = prev_tau is not None
        tau_start = self.saturate_torque(prev_tau) if use_rate_limit else tau_target.copy()
        tau_curr = tau_start.copy()

        total_limit_violation = 0.0
        qdd_curr = np.zeros(6, dtype=float)
        tau_g_curr = np.zeros(6, dtype=float)
        tau_c_curr = np.zeros(6, dtype=float)
        M_curr = np.diag(self.params.inertia).copy()
        i_eff_curr = self.params.inertia.copy()
        self.last_state_valid = True
        is_coupled = self.params.dynamics_mode == "coupled"

        for _ in range(self.params.substeps):
            if use_rate_limit:
                tau_curr = self.apply_torque_rate_limit(tau_target, tau_curr, self.sim_dt)
            origins, z_axes, _ = self.kinematics.forward_kinematics_frames(q_curr)
            tau_g_curr, i_eff_curr = self._gravity_and_inertia_from_frames(origins, z_axes)
            damping = self.params.viscous_damping * qd_curr
            friction = self.compute_friction_torque(qd_curr)

            if is_coupled:
                M_curr = self._mass_matrix_from_frames(origins, z_axes)
                tau_c_curr = self.compute_coriolis_torque(q_curr, qd_curr)
                rhs = tau_curr - tau_c_curr - tau_g_curr - damping - friction
                qdd_curr = np.clip(
                    np.linalg.solve(M_curr, rhs),
                    -self.params.max_acceleration,
                    self.params.max_acceleration,
                )
                i_eff_curr = np.diag(M_curr).copy()
            else:
                tau_net = tau_curr - tau_g_curr - damping - friction
                qdd_curr = np.clip(
                    tau_net / i_eff_curr,
                    -self.params.max_acceleration,
                    self.params.max_acceleration,
                )

            qd_curr = np.clip(
                qd_curr + qdd_curr * self.sim_dt,
                -self.params.max_velocity,
                self.params.max_velocity,
            )
            q_unclipped = q_curr + qd_curr * self.sim_dt
            q_curr = np.clip(q_unclipped, lower, upper)
            if not self.is_state_finite(q_curr, qd_curr, qdd_curr):
                self.last_state_valid = False
                q_curr = np.clip(np.nan_to_num(q_curr, nan=0.0, posinf=upper, neginf=lower), lower, upper)
                qd_curr = np.zeros(6, dtype=float)
                qdd_curr = np.zeros(6, dtype=float)
                tau_curr = np.zeros(6, dtype=float)
                break
            hit_limit = np.abs(q_unclipped - q_curr) > 1e-10
            if np.any(hit_limit):
                total_limit_violation += float(np.mean(np.abs(q_unclipped - q_curr)))
                qd_curr[hit_limit] = 0.0

        self.last_gravity_torque = tau_g_curr.copy()
        self.last_coriolis_torque = tau_c_curr.copy()
        self.last_mass_matrix = M_curr.copy()
        self.last_effective_inertia = i_eff_curr.copy()
        self.last_torque_rate = (
            (tau_curr - tau_start) / self.params.control_dt if use_rate_limit else np.zeros(6, dtype=float)
        )

        return q_curr, qd_curr, qdd_curr, tau_curr, total_limit_violation
