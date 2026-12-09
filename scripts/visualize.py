"""Visualize a trained episode: 3-D end-effector trajectory and joint angles over time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
from puma560_rl import RobotArmReachEnv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hyperparams.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "trajectory.png")
    parser.add_argument("--joints-output", type=Path, default=ROOT / "results" / "joint_trajectories.png")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    env_cfg = cfg["environment"]

    model_path = args.model or ROOT / "models" / f"puma560_{args.algo.lower()}"
    vecnorm_path = args.vecnorm
    if vecnorm_path is None:
        candidate = Path(f"{model_path}_vecnormalize.pkl")
        if candidate.exists():
            vecnorm_path = candidate

    model_class = PPO if args.algo == "PPO" else SAC
    model = model_class.load(str(model_path))

    def _init():
        return RobotArmReachEnv(
            max_episode_steps=env_cfg["max_episode_steps"],
            action_scale=env_cfg["action_scale"],
            success_threshold=env_cfg["success_threshold"],
            curriculum_level=1.0,
        )

    venv = DummyVecEnv([_init])
    if vecnorm_path is not None and vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), venv)
        venv.training = False
        venv.norm_reward = False

    raw_env = venv.envs[0].unwrapped
    venv.seed(args.seed)
    obs = venv.reset()

    trajectory = [raw_env._end_effector().copy()]
    joint_history = [raw_env.q.copy()]
    action_history = []
    distances = [raw_env.initial_distance]

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        trajectory.append(raw_env._end_effector().copy())
        joint_history.append(raw_env.q.copy())
        action_history.append(action[0].copy())
        distances.append(float(infos[0]["distance"]))
        done = bool(dones[0])

    points = np.asarray(trajectory)
    joint_arr = np.rad2deg(np.asarray(joint_history))
    target = raw_env.target.copy()
    joints_3d = raw_env.robot.joint_positions(raw_env.q)

    # 1. 3-D End-Effector Trajectory Plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(points[:, 0], points[:, 1], points[:, 2], lw=2.2, label="End-effector path")
    ax.scatter(*points[0], color="green", s=60, label="Start")
    ax.plot(joints_3d[:, 0], joints_3d[:, 1], joints_3d[:, 2], "o-", lw=2.0, label="Final arm configuration")
    ax.scatter(*target, marker="*", color="red", s=160, label="Target")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"PUMA-560 ({args.algo}): 3-D End-Effector Trajectory (Final Dist: {distances[-1]:.4f} m)")
    ax.legend()
    ax.grid(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    # 2. Joint Trajectories Over Time Plot
    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    steps = np.arange(len(joint_arr))
    for j in range(6):
        ax1.plot(steps, joint_arr[:, j], label=f"Joint {j + 1}")
    ax1.set_ylabel("Joint Angle (deg)")
    ax1.set_title(f"PUMA-560 ({args.algo}): Joint Angles & Target Distance Over Time")
    ax1.legend(ncol=3, loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(steps, distances, color="tab:red", lw=2.0, label="End-effector distance")
    ax2.axhline(env_cfg["success_threshold"], color="tab:green", ls="--", label="Success threshold (0.035 m)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Distance to Target (m)")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    args.joints_output.parent.mkdir(parents=True, exist_ok=True)
    fig2.tight_layout()
    fig2.savefig(args.joints_output, dpi=180)
    plt.close(fig2)

    print(f"Saved 3-D plot to {args.output}")
    print(f"Saved joint trajectories plot to {args.joints_output}")
    venv.close()


if __name__ == "__main__":
    main()
