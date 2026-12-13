"""Visualize a Version 2 6-DOF torque-controlled episode."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
from puma560_rl.v2 import RobotArmV2Env, load_v2_config  # noqa: E402


def draw_frame_axes(
    ax,
    origin: np.ndarray,
    rot: np.ndarray,
    length: float = 0.09,
    ls: str = "-",
    alpha: float = 1.0,
    prefix: str = "",
) -> None:
    """Draw 3-D RGB coordinate axes (X=red, Y=green, Z=blue) at origin."""
    for i, (color, name) in enumerate(zip(["red", "green", "blue"], ["X", "Y", "Z"], strict=True)):
        end = origin + length * rot[:, i]
        ax.plot(
            [origin[0], end[0]],
            [origin[1], end[1]],
            [origin[2], end[2]],
            color=color,
            linestyle=ls,
            linewidth=2.2,
            alpha=alpha,
            label=f"{prefix}{name}" if prefix else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=10004)
    parser.add_argument("--obstacles", action="store_true")
    parser.add_argument("--payload", type=float, default=None)
    parser.add_argument("--tag-prefix", type=str, default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v2_config.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "v2")
    args = parser.parse_args()

    cfg = load_v2_config(args.config)
    dyn_cfg = cfg["dynamics"]
    env_cfg = cfg["environment"]
    enable_obs = True if args.obstacles else False

    prefix = args.tag_prefix or ("v2_obs" if enable_obs else "v2")
    model_path = args.model or ROOT / "models" / "v2" / f"puma560_{prefix}_{args.algo.lower()}"
    zip_path = model_path if str(model_path).endswith(".zip") else Path(f"{model_path}.zip")
    if not zip_path.exists():
        obs_flag = " --obstacles" if enable_obs else ""
        raise SystemExit(
            f"Error: Trained model checkpoint not found at '{zip_path}'.\n"
            f"Model checkpoints are excluded from Git. Train or regenerate it first:\n"
            f"  python scripts/v2_train.py --algo {args.algo}{obs_flag} --seed 7"
        )
    vecnorm_path = args.vecnorm
    if vecnorm_path is None:
        candidate = Path(f"{model_path}_vecnormalize.pkl")
        if candidate.exists():
            vecnorm_path = candidate

    model_class = PPO if args.algo == "PPO" else SAC
    model = model_class.load(str(model_path))

    raw_env = RobotArmV2Env(
        config=cfg,
        curriculum_level=1.0,
        enable_obstacles=enable_obs,
        payload_mass_kg=args.payload,
    )
    vecnorm = None
    if vecnorm_path is not None and vecnorm_path.exists():
        dummy = DummyVecEnv(
            [
                lambda: RobotArmV2Env(
                    config=cfg,
                    curriculum_level=1.0,
                    enable_obstacles=enable_obs,
                    payload_mass_kg=args.payload,
                )
            ]
        )
        vecnorm = VecNormalize.load(str(vecnorm_path), dummy)
        vecnorm.training = False
        vecnorm.norm_reward = False

    obs_raw, _ = raw_env.reset(seed=args.seed)

    pos0, _ = raw_env.robot.forward_kinematics_pose(raw_env.q)
    trajectory = [pos0.copy()]
    q_hist = [raw_env.q.copy()]
    qd_hist = [raw_env.qd.copy()]
    qdd_hist = [raw_env.qdd.copy()]
    tau_hist = [raw_env.tau_applied.copy()]
    pos_err_hist = [raw_env.initial_distance]
    rot_err_hist = [raw_env.initial_rot_dist]

    done = False
    while not done:
        obs_in = vecnorm.normalize_obs(obs_raw) if vecnorm is not None else obs_raw
        action, _ = model.predict(obs_in, deterministic=True)
        obs_raw, _, terminated, truncated, info = raw_env.step(action)
        pos, _ = raw_env.robot.forward_kinematics_pose(raw_env.q)
        trajectory.append(pos.copy())
        q_hist.append(raw_env.q.copy())
        qd_hist.append(raw_env.qd.copy())
        qdd_hist.append(raw_env.qdd.copy())
        tau_hist.append(raw_env.tau_applied.copy())
        pos_err_hist.append(float(info["pos_error_m"]))
        rot_err_hist.append(float(info["rot_error_rad"]))
        done = bool(terminated or truncated)

    points = np.asarray(trajectory)
    q_deg = np.rad2deg(np.asarray(q_hist))
    qd_arr = np.asarray(qd_hist)
    qdd_arr = np.asarray(qdd_hist)
    tau_arr = np.asarray(tau_hist)
    time_s = np.arange(len(q_deg)) * float(dyn_cfg["control_dt"])
    joints_3d = raw_env.robot.joint_positions(raw_env.q)
    final_pos, final_rot = raw_env.robot.forward_kinematics_pose(raw_env.q)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.algo.lower()

    # 1. 3-D Full 6-DOF Arm + Base + Joints + End-Effector + Target & EE Coordinate Axes (+ Obstacles)
    fig = plt.figure(figsize=(8.8, 6.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(points[:, 0], points[:, 1], points[:, 2], color="tab:blue", lw=2.0, label="End-effector trajectory")
    ax.scatter(*points[0], color="green", s=55, label="Start")
    ax.scatter(0.0, 0.0, 0.0, color="black", s=90, marker="^", label="Robot Base")
    ax.plot(joints_3d[:, 0], joints_3d[:, 1], joints_3d[:, 2], "o-", color="black", lw=2.4, ms=5, label="6-DOF Arm")
    ax.scatter(*raw_env.target_pos, marker="*", color="gold", edgecolor="black", s=190, label="Target Position")
    if enable_obs:
        u = np.linspace(0, 2 * np.pi, 18)
        v = np.linspace(0, np.pi, 12)
        for obs_obj in raw_env.collision_checker.obstacles:
            ox = obs_obj.center[0] + obs_obj.radius * np.outer(np.cos(u), np.sin(v))
            oy = obs_obj.center[1] + obs_obj.radius * np.outer(np.sin(u), np.sin(v))
            oz = obs_obj.center[2] + obs_obj.radius * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_surface(ox, oy, oz, color="crimson", alpha=0.32, linewidth=0)
    draw_frame_axes(ax, final_pos, final_rot, length=0.09, ls="-", alpha=0.95, prefix="EE ")
    draw_frame_axes(ax, raw_env.target_pos, raw_env.target_rot, length=0.11, ls="--", alpha=0.75, prefix="Target ")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    mode_lbl = "Obstacles" if enable_obs else "Obstacle-Free"
    ax.set_title(
        f"PUMA-560 V2 ({args.algo}, {mode_lbl}): Pos Err={pos_err_hist[-1]:.4f} m | "
        f"Rot Err={np.rad2deg(rot_err_hist[-1]):.1f} deg"
    )
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(True)
    fig.tight_layout()
    p1 = args.out_dir / f"{prefix}_trajectory_{tag}.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Joint Angles, Velocities, Accelerations, and Motor Torques Over Time
    fig2, axes = plt.subplots(4, 1, figsize=(10, 10.5), sharex=True)
    for j in range(6):
        axes[0].plot(time_s, q_deg[:, j], label=f"J{j + 1}")
        axes[1].plot(time_s, qd_arr[:, j], label=f"J{j + 1}")
        axes[2].plot(time_s, qdd_arr[:, j], label=f"J{j + 1}")
        axes[3].plot(time_s, tau_arr[:, j], label=f"J{j + 1}")

    axes[0].set_ylabel("Angle (deg)")
    axes[0].set_title(f"PUMA-560 V2 ({args.algo}, {mode_lbl}): Joint Angles, Velocities, Accelerations & Torques")
    axes[0].legend(ncol=6, loc="upper right", fontsize=8)
    axes[1].set_ylabel("Vel (rad/s)")
    axes[2].set_ylabel("Accel (rad/s²)")
    axes[3].set_ylabel("Torque (N·m)")
    axes[3].set_xlabel("Time (s)")
    for a in axes:
        a.grid(True, alpha=0.3)

    fig2.tight_layout()
    p2 = args.out_dir / f"{prefix}_dynamics_{tag}.png"
    fig2.savefig(p2, dpi=180)
    plt.close(fig2)

    # 3. Position & Orientation Error Over Time
    fig3, (ex1, ex2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ex1.plot(time_s, pos_err_hist, color="tab:blue", lw=2.0, label="Position error (m)")
    ex1.axhline(
        env_cfg["pos_threshold_m"], color="tab:green", ls="--", label=f"Pos threshold ({env_cfg['pos_threshold_m']} m)"
    )
    ex1.set_ylabel("Position Error (m)")
    ex1.set_title(f"PUMA-560 V2 ({args.algo}, {mode_lbl}): End-Effector Position & Orientation Errors")
    ex1.legend()
    ex1.grid(True, alpha=0.3)

    ex2.plot(time_s, np.rad2deg(rot_err_hist), color="tab:purple", lw=2.0, label="Orientation error (deg)")
    ex2.axhline(
        np.rad2deg(env_cfg["rot_threshold_rad"]),
        color="tab:green",
        ls="--",
        label=f"Rot threshold ({np.rad2deg(env_cfg['rot_threshold_rad']):.1f} deg)",
    )
    ex2.set_xlabel("Time (s)")
    ex2.set_ylabel("Orientation Error (deg)")
    ex2.legend()
    ex2.grid(True, alpha=0.3)

    fig3.tight_layout()
    p3 = args.out_dir / f"{prefix}_errors_{tag}.png"
    fig3.savefig(p3, dpi=180)
    plt.close(fig3)

    print(f"Saved {p1}, {p2}, {p3}")
    raw_env.close()
    if vecnorm is not None:
        vecnorm.close()


if __name__ == "__main__":
    main()
