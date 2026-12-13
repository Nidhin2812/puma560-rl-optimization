"""Demonstrate Version 2 6-DOF pose kinematics and coupled rigid-body actuator dynamics.

Showcases:
- 6-DOF pose kinematics & bounded pose IK
- Coupled symmetric positive-definite mass matrix M(q) and Coriolis torque C(q, qd)*qd
- Lumped-mass gravity-induced joint torque G(q, m_p)
- End-effector payload inertia/gravity scaling
- Actuator torque saturation and torque-rate (slew) limiting
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puma560_rl.v2 import ActuatorDynamics, JointDynamicsParams, PUMA560KinematicsV2, load_v2_config


def main() -> None:
    cfg = load_v2_config()
    robot = PUMA560KinematicsV2()

    q_target = np.deg2rad([20.0, -35.0, 40.0, 25.0, 35.0, -20.0])
    pos, rot = robot.forward_kinematics_pose(q_target)
    _q_ik, pos_err, rot_err, ok = robot.inverse_kinematics_pose(pos, rot, initial_guess=q_target + 0.05)
    print("=== V2 6-DOF Pose Kinematics Demo ===")
    print("Target pos (m):", np.round(pos, 4))
    print(f"Pose IK: pos_err={pos_err:.6f} m | rot_err={rot_err:.6f} rad | success={ok}")

    # Verify wrist joint 5 rotation changes orientation
    q_wrist = q_target.copy()
    q_wrist[4] += np.deg2rad(30.0)
    _, rot_wrist = robot.forward_kinematics_pose(q_wrist)
    print(f"Wrist J5 +30 deg orientation shift: {np.rad2deg(robot.orientation_error(rot, rot_wrist)):.2f} deg")

    # Coupled mass matrix M(q), Coriolis C(q, qd)*qd, and gravity/payload scaling
    params = JointDynamicsParams.from_config(cfg["dynamics"], robot.joint_limits)
    dyn = ActuatorDynamics(params, kinematics=robot)
    q_horiz = np.zeros(6)
    M0 = dyn.compute_mass_matrix(q_horiz)
    eigs = np.linalg.eigvalsh(M0)
    print("\n=== V2 Coupled Rigid-Body Dynamics (q = 0 rad, payload = 0.5 kg) ===")
    print(f"M(q) eigenvalues (SPD > 0): {np.round(eigs, 4)}")
    print(f"Off-diagonal coupling M[1,2] = {M0[1, 2]:.4f} kg*m^2")
    tau_c = dyn.compute_coriolis_torque(q_target, np.array([0.8, -0.5, 0.6, 0.2, -0.3, 0.4]))
    print(f"Coriolis/centrifugal C(q,qd)*qd: {np.round(tau_c, 4)} Nm")

    print("\n=== V2 Gravity & Payload Effects (q = 0 rad) ===")
    for payload in (0.0, 0.5, 1.0):
        tau_g = dyn.compute_gravity_torque(q_horiz, payload_mass=payload)
        i_eff = dyn.compute_effective_inertia(q_horiz, payload_mass=payload)
        print(f"payload={payload:.1f} kg | G(q)={np.round(tau_g, 3)} Nm | diag(M)={np.round(i_eff, 3)} kg*m^2")

    # Demonstrate actuator dynamics with coupled M(q), C(q,qd), G(q), payload & torque-rate limits
    q = np.zeros(6)
    qd = np.zeros(6)
    prev_tau = np.zeros(6)
    print("\n=== V2 Coupled Actuator Dynamics Demo (dt=0.04s, 4 substeps, rate-limited) ===")
    for step in range(6):
        tau_cmd = np.array([25.0, 20.0, 12.0, 2.0, 1.5, 1.0]) if step < 3 else np.zeros(6)
        q, qd, qdd, prev_tau, _ = dyn.step(q, qd, tau_cmd, prev_tau=prev_tau)
        print(
            f"step={step + 1} | tau_applied[1]={prev_tau[1]:5.2f} Nm | "
            f"G[1]={dyn.last_gravity_torque[1]:5.2f} Nm | "
            f"q[1]={np.rad2deg(q[1]):6.2f} deg | qd[1]={qd[1]:6.3f} rad/s | qdd[1]={qdd[1]:6.2f} rad/s^2"
        )


if __name__ == "__main__":
    main()
