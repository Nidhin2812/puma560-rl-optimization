"""Generate Version 2 coupled-dynamics, gravity, and payload analysis plot."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from puma560_rl.v2 import ActuatorDynamics, JointDynamicsParams, PUMA560KinematicsV2, load_v2_config


def main() -> None:
    cfg = load_v2_config(ROOT / "configs" / "v2_config.json")
    robot = PUMA560KinematicsV2()
    params = JointDynamicsParams.from_config(cfg["dynamics"], robot.joint_limits)
    dyn = ActuatorDynamics(params, kinematics=robot)

    angles_deg = np.linspace(-90.0, 90.0, 181)
    payloads = [0.0, 0.5, 1.0, 1.5]
    colors = ["tab:green", "tab:blue", "tab:orange", "tab:red"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # 1. Shoulder gravity load vs shoulder angle & payload
    for m_p, col in zip(payloads, colors, strict=True):
        tau_j2 = []
        for deg in angles_deg:
            q = np.array([0.0, np.deg2rad(deg), 0.0, 0.0, 0.0, 0.0])
            tau_j2.append(dyn.compute_gravity_torque(q, payload_mass=m_p)[1])
        axes[0].plot(angles_deg, tau_j2, color=col, lw=2.0, label=f"Payload = {m_p:.1f} kg")
    axes[0].set_title("Shoulder Gravity Torque G₂(q) vs Angle")
    axes[0].set_xlabel("Shoulder Joint q₂ (deg)")
    axes[0].set_ylabel("Gravity Torque G₂ (N·m)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # 2. Diagonal effective inertia diag(M(q=0)) vs payload
    joints = np.arange(1, 7)
    width = 0.2
    for idx, (m_p, col) in enumerate(zip(payloads, colors, strict=True)):
        i_eff = dyn.compute_effective_inertia(np.zeros(6), payload_mass=m_p)
        axes[1].bar(joints + (idx - 1.5) * width, i_eff, width=width, color=col, alpha=0.85, label=f"{m_p:.1f} kg")
    axes[1].set_title("Effective Joint Inertia diag(M(0)) vs Payload")
    axes[1].set_xlabel("Joint Index")
    axes[1].set_ylabel("Effective Inertia (kg·m²)")
    axes[1].set_xticks(joints)
    axes[1].set_xticklabels([f"J{j}" for j in joints])
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    # 3. Coupled mass matrix M(q) heatmap at q = [0, 30, -30, 0, 45, 0] deg, payload = 0.5 kg
    q_sample = np.deg2rad([0.0, 30.0, -30.0, 0.0, 45.0, 0.0])
    M = dyn.compute_mass_matrix(q_sample, payload_mass=0.5)
    im = axes[2].imshow(np.abs(M), cmap="viridis")
    axes[2].set_title("Coupled Mass Matrix |M(q)| (0.5 kg Payload)")
    axes[2].set_xticks(range(6))
    axes[2].set_yticks(range(6))
    axes[2].set_xticklabels([f"J{j}" for j in joints])
    axes[2].set_yticklabels([f"J{j}" for j in joints])
    for r in range(6):
        for c in range(6):
            axes[2].text(
                c,
                r,
                f"{M[r, c]:.2f}",
                ha="center",
                va="center",
                color="white" if M[r, c] < 0.8 else "black",
                fontsize=7.5,
            )
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="|Mᵢⱼ| (kg·m²)")

    fig.suptitle("Version 2 Coupled Rigid-Body Dynamics, Gravity & Payload Analysis", fontsize=12)
    fig.tight_layout()
    out_path = ROOT / "results" / "v2" / "v2_payload_gravity_analysis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
