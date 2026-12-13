"""Generate portfolio banner and animated 3-D reaching GIF from actual V2 simulation data."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from puma560_rl.v2 import RobotArmV2Env, load_v2_config

torch.set_num_threads(1)


def draw_frame_axes(
    ax, origin: np.ndarray, rot: np.ndarray, length: float = 0.085, ls: str = "-", alpha: float = 1.0
) -> None:
    """Draw 3-D RGB coordinate axes (X=red, Y=green, Z=blue) at origin."""
    for i, color in enumerate(("red", "green", "blue")):
        end = origin + length * rot[:, i]
        ax.plot(
            [origin[0], end[0]],
            [origin[1], end[1]],
            [origin[2], end[2]],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            alpha=alpha,
        )


def collect_rollout(seed: int = 10006, model_path: Path | None = None) -> dict:
    """Run one deterministic V2 PPO rollout and record full kinematic + dynamic trajectory."""
    cfg = load_v2_config(ROOT / "configs" / "v2_config.json")
    env = RobotArmV2Env(config=cfg, curriculum_level=1.0, enable_obstacles=False)
    obs, _ = env.reset(seed=seed)

    # Load best PPO model (with VecNormalize if present)
    mpath = model_path or (ROOT / "models" / "v2" / "v2_ppo_seed123_best" / "best_model")
    zip_path = mpath if str(mpath).endswith(".zip") else Path(f"{mpath}.zip")
    if not zip_path.exists():
        raise SystemExit(
            f"Error: Trained model checkpoint not found at '{zip_path}'.\n"
            "Model checkpoints are excluded from Git. Existing media in results/figures/ can be viewed directly,\n"
            "or regenerate the checkpoint first via: python scripts/v2_train.py --algo PPO --seed 123"
        )
    model = PPO.load(str(mpath))
    vn_path = Path(f"{mpath}_vecnormalize.pkl")
    vecnorm = None
    if vn_path.exists():
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        dummy = DummyVecEnv([lambda: RobotArmV2Env(config=cfg, curriculum_level=1.0, enable_obstacles=False)])
        vecnorm = VecNormalize.load(str(vn_path), dummy)
        vecnorm.training = False
        vecnorm.norm_reward = False

    pts0 = env.robot.joint_positions(env.q)
    _, rot0 = env.robot.forward_kinematics_pose(env.q)
    joints_seq = [pts0.copy()]
    ee_traj = [pts0[-1].copy()]
    ee_rots = [rot0.copy()]
    pos_errs = [env.initial_distance]
    rot_errs = [env.initial_rot_dist]
    torques = [env.tau_applied.copy()]
    grav_torques = [env.dynamics.compute_gravity_torque(env.q)]

    done = False
    while not done:
        obs_in = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
        action, _ = model.predict(obs_in, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        pts = env.robot.joint_positions(env.q)
        _, rot = env.robot.forward_kinematics_pose(env.q)
        joints_seq.append(pts.copy())
        ee_traj.append(pts[-1].copy())
        ee_rots.append(rot.copy())
        pos_errs.append(float(info["pos_error_m"]))
        rot_errs.append(float(info["rot_error_rad"]))
        torques.append(env.tau_applied.copy())
        grav_torques.append(env.dynamics.last_gravity_torque.copy())
        done = bool(term or trunc)

    data = {
        "joints": np.asarray(joints_seq),
        "ee": np.asarray(ee_traj),
        "rots": np.asarray(ee_rots),
        "target_pos": env.target_pos.copy(),
        "target_rot": env.target_rot.copy(),
        "pos_errs": np.asarray(pos_errs),
        "rot_errs": np.asarray(rot_errs),
        "torques": np.asarray(torques),
        "grav_torques": np.asarray(grav_torques),
        "dt": float(cfg["dynamics"]["control_dt"]),
        "payload_kg": float(cfg["dynamics"]["payload_mass_kg"]),
    }
    env.close()
    if vecnorm is not None:
        vecnorm.close()
    return data


def generate_banner(data: dict, out_path: Path) -> None:
    """Create a clean technical banner combining 3-D arm pose + dynamics response."""
    fig = plt.figure(figsize=(13.5, 4.6), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    # Left: 3-D manipulator trajectory
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.set_facecolor("#0f172a")
    ee = data["ee"]
    j_end = data["joints"][-1]
    ax1.plot(ee[:, 0], ee[:, 1], ee[:, 2], color="#38bdf8", lw=2.2, label="EE Trajectory")
    ax1.scatter(*ee[0], color="#22c55e", s=45, label="Start")
    ax1.scatter(0.0, 0.0, 0.0, color="#f8fafc", marker="^", s=70, label="Base")
    ax1.plot(j_end[:, 0], j_end[:, 1], j_end[:, 2], "o-", color="#e2e8f0", lw=2.6, ms=4.5, label="PUMA-560 Arm")
    ax1.scatter(*data["target_pos"], marker="*", color="#facc15", edgecolor="black", s=160, label="Target Pose")
    draw_frame_axes(ax1, ee[-1], data["rots"][-1], length=0.085, ls="-", alpha=0.95)
    draw_frame_axes(ax1, data["target_pos"], data["target_rot"], length=0.10, ls="--", alpha=0.7)
    ax1.set_title("6-DOF Pose & Trajectory (Gravity + 0.5 kg Payload)", color="#f8fafc", fontsize=10.5, pad=6)
    ax1.set_xlabel("X (m)", color="#cbd5e1", fontsize=8)
    ax1.set_ylabel("Y (m)", color="#cbd5e1", fontsize=8)
    ax1.set_zlabel("Z (m)", color="#cbd5e1", fontsize=8)
    ax1.tick_params(colors="#94a3b8", labelsize=7)
    for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
        pane.set_facecolor("#1e293b")
        pane.set_edgecolor("#334155")
    ax1.legend(loc="upper left", fontsize=7, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    # Right: Error convergence & shoulder torque vs gravity
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor("#1e293b")
    t = np.arange(len(data["pos_errs"])) * data["dt"]
    ax2.plot(t, data["pos_errs"], color="#38bdf8", lw=2.0, label="Position Error (m)")
    ax2_r = ax2.twinx()
    ax2_r.plot(t, np.rad2deg(data["rot_errs"]), color="#c084fc", lw=1.8, ls="--", label="Orientation Error (deg)")
    ax2.set_title("PUMA-560 RL Optimization V2 — Closed-Loop Rollout", color="#f8fafc", fontsize=10.5)
    ax2.set_ylabel("Pos Err (m)", color="#38bdf8", fontsize=8.5)
    ax2_r.set_ylabel("Rot Err (deg)", color="#c084fc", fontsize=8.5)
    ax2.tick_params(colors="#cbd5e1", labelsize=8)
    ax2_r.tick_params(colors="#c084fc", labelsize=8)
    ax2.grid(True, color="#334155", alpha=0.6)

    ax3 = fig.add_subplot(2, 2, 4, sharex=ax2)
    ax3.set_facecolor("#1e293b")
    ax3.plot(t, data["torques"][:, 1], color="#fb923c", lw=1.8, label="Motor Torque J2 (Nm)")
    ax3.plot(t, data["grav_torques"][:, 1], color="#facc15", lw=1.5, ls=":", label="Gravity Load J2 (Nm)")
    ax3.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8.5)
    ax3.set_ylabel("Torque (N·m)", color="#cbd5e1", fontsize=8.5)
    ax3.tick_params(colors="#cbd5e1", labelsize=8)
    ax3.grid(True, color="#334155", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_gif(data: dict, out_path: Path) -> None:
    """Render an animated 3-D reaching GIF from actual simulation frames."""
    joints = data["joints"]
    ee = data["ee"]
    rots = data["rots"]
    n_steps = len(joints)
    stride = max(1, n_steps // 36)
    indices = list(range(0, n_steps, stride))
    if indices[-1] != n_steps - 1:
        indices.append(n_steps - 1)

    all_pts = np.vstack([joints.reshape(-1, 3), data["target_pos"][None, :]])
    mins = all_pts.min(axis=0) - 0.10
    maxs = all_pts.max(axis=0) + 0.10

    frames: list[Image.Image] = []
    for k in indices:
        fig = plt.figure(figsize=(6.4, 5.2), dpi=110)
        ax = fig.add_subplot(111, projection="3d")
        j_k = joints[k]
        ax.plot(ee[: k + 1, 0], ee[: k + 1, 1], ee[: k + 1, 2], color="tab:blue", lw=2.0, label="EE path")
        ax.scatter(0.0, 0.0, 0.0, color="black", marker="^", s=70, label="Base")
        ax.plot(j_k[:, 0], j_k[:, 1], j_k[:, 2], "o-", color="black", lw=2.4, ms=4.5, label="PUMA-560 Arm")
        ax.scatter(*data["target_pos"], marker="*", color="gold", edgecolor="black", s=160, label="Target")
        draw_frame_axes(ax, ee[k], rots[k], length=0.08, ls="-", alpha=0.95)
        draw_frame_axes(ax, data["target_pos"], data["target_rot"], length=0.095, ls="--", alpha=0.65)
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(min(0.0, mins[2]), maxs[2])
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(
            f"PUMA-560 V2 Reaching (t={k * data['dt']:.2f}s) | "
            f"Pos={data['pos_errs'][k]:.3f}m | Rot={np.rad2deg(data['rot_errs'][k]):.1f}deg",
            fontsize=9.5,
        )
        ax.legend(loc="upper left", fontsize=7.5)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    # Hold final frame briefly
    frames.extend([frames[-1]] * 6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
    )


def main() -> None:
    data = collect_rollout(seed=10006)
    fig_dir = ROOT / "results" / "figures"
    banner_path = fig_dir / "project_banner.png"
    gif_path = fig_dir / "v2_reaching_demo.gif"
    generate_banner(data, banner_path)
    generate_gif(data, gif_path)
    print(
        f"Saved {banner_path} and {gif_path} (final pos_err={data['pos_errs'][-1]:.4f}m, rot_err={np.rad2deg(data['rot_errs'][-1]):.1f}deg)"
    )


if __name__ == "__main__":
    main()
