"""Evaluate trained Version 2 PPO/SAC models on independent or OOD episodes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
import torch  # noqa: E402
from puma560_rl.v2 import RobotArmV2Env, load_v2_config  # noqa: E402

torch.set_num_threads(1)


def load_v2_eval_env(
    cfg: dict,
    vecnorm_path: Path | None,
    enable_obstacles: bool | None = None,
    payload_mass_kg: float | None = None,
    dynamics_mode: str | None = None,
    action_scale: float | None = None,
    control_mode: str | None = None,
    obstacle_obs_mode: str = "scalar",
    target_mode: str = "standard",
) -> DummyVecEnv | VecNormalize:
    def _init():
        return RobotArmV2Env(
            config=cfg,
            curriculum_level=1.0,
            enable_obstacles=enable_obstacles,
            payload_mass_kg=payload_mass_kg,
            dynamics_mode=dynamics_mode,
            action_scale=action_scale,
            control_mode=control_mode,
            obstacle_obs_mode=obstacle_obs_mode,
            target_mode=target_mode,
        )

    venv = DummyVecEnv([_init])
    if vecnorm_path is not None and vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), venv)
        venv.training = False
        venv.norm_reward = False
    return venv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--model", type=Path, default=None, help="Model path without .zip")
    parser.add_argument("--vecnorm", type=Path, default=None, help="Optional VecNormalize .pkl path")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--obstacles", action="store_true")
    parser.add_argument("--payload", type=float, default=None, help="Override end-effector payload mass (kg)")
    parser.add_argument("--action-scale", type=float, default=None, help="Override torque action scale in (0, 1]")
    parser.add_argument(
        "--control-mode",
        choices=["direct_torque", "pd_torque"],
        default=None,
        help="Override torque control interface",
    )
    parser.add_argument(
        "--dynamics-mode",
        choices=["coupled", "independent"],
        default=None,
        help="Override rigid-body dynamics mode",
    )
    parser.add_argument(
        "--obstacle-obs-mode",
        choices=["scalar", "spatial"],
        default="scalar",
        help="Obstacle observation encoding (scalar=47D, spatial=50D)",
    )
    parser.add_argument(
        "--target-mode",
        choices=["standard", "ood_workspace", "ood_orientation"],
        default="standard",
        help="Target pose sampling regime",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v2_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "v2" / "v2_evaluation.csv")
    args = parser.parse_args()

    cfg = load_v2_config(args.config)
    enable_obs = True if args.obstacles else False

    prefix = "v2_obs" if enable_obs else "v2"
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
    eval_env = load_v2_eval_env(
        cfg,
        vecnorm_path,
        enable_obstacles=enable_obs,
        payload_mass_kg=args.payload,
        dynamics_mode=args.dynamics_mode,
        action_scale=args.action_scale,
        control_mode=args.control_mode,
        obstacle_obs_mode=args.obstacle_obs_mode,
        target_mode=args.target_mode,
    )
    raw_env = eval_env.envs[0].unwrapped

    t_start = time.perf_counter()
    rows = []
    for idx in range(args.episodes):
        ep_seed = args.seed + idx
        eval_env.seed(ep_seed)
        obs = eval_env.reset()

        init_pos_err = float(raw_env.initial_distance)
        init_rot_err = float(raw_env.initial_rot_dist)
        total_reward = 0.0
        steps = 0
        pos_err, rot_err = init_pos_err, init_rot_err
        pos_succ, rot_succ, succ, collided = False, False, False, False
        min_ep_clearance = float("inf")
        path_len = 0.0
        vels, accs, torques, grav_torques, torque_rates, torque_costs, smooth_costs, lim_viols = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = eval_env.step(action)
            info = infos[0]
            reward = (
                float(eval_env.get_original_reward()[0]) if isinstance(eval_env, VecNormalize) else float(rewards[0])
            )

            total_reward += reward
            pos_err = float(info["pos_error_m"])
            rot_err = float(info["rot_error_rad"])
            pos_succ = bool(info["pos_success"])
            rot_succ = bool(info["rot_success"])
            succ = bool(info["success"])
            collided = collided or bool(info["colliding"])
            clr = float(info.get("min_clearance_m", float("inf")))
            if np.isfinite(clr):
                min_ep_clearance = min(min_ep_clearance, clr)
            path_len = float(info["path_length"])
            vels.append(float(info["mean_abs_vel"]))
            accs.append(float(info["mean_abs_acc"]))
            torques.append(float(info["mean_abs_torque"]))
            grav_torques.append(float(info.get("mean_abs_gravity_torque", 0.0)))
            torque_rates.append(float(info.get("mean_abs_torque_rate", 0.0)))
            torque_costs.append(float(info["action_cost"]))
            smooth_costs.append(float(info["smoothness_cost"]))
            lim_viols.append(float(info["limit_violation"]))
            steps += 1
            if bool(dones[0]):
                break

        straight = max(init_pos_err, 1e-6)
        path_eff = float(np.clip(straight / max(path_len, straight), 0.0, 1.0))
        rows.append(
            {
                "episode": idx + 1,
                "seed": ep_seed,
                "target_mode": args.target_mode,
                "obstacles_enabled": enable_obs,
                "payload_mass_kg": float(raw_env.dyn_params.payload_mass),
                "steps": steps,
                "return": total_reward,
                "initial_distance_m": init_pos_err,
                "initial_rot_error_rad": init_rot_err,
                "final_pos_error_m": pos_err,
                "final_rot_error_rad": rot_err,
                "pos_success": pos_succ,
                "rot_success": rot_succ,
                "success": succ,
                "collided": collided,
                "min_clearance_m": min_ep_clearance if np.isfinite(min_ep_clearance) else -1.0,
                "path_length_m": path_len,
                "path_efficiency": path_eff,
                "mean_joint_vel_rad_s": float(np.mean(vels)),
                "mean_joint_acc_rad_s2": float(np.mean(accs)),
                "mean_torque_nm": float(np.mean(torques)),
                "mean_gravity_torque_nm": float(np.mean(grav_torques)),
                "mean_torque_rate_nm_s": float(np.mean(torque_rates)),
                "torque_effort_cost": float(np.mean(torque_costs)),
                "smoothness_cost": float(np.mean(smooth_costs)),
                "limit_violation_rad": float(np.sum(lim_viols)),
            }
        )

    exec_time_s = time.perf_counter() - t_start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    col_count = sum(r["collided"] for r in rows)
    col_rate = col_count / len(rows)
    succ_count = sum(r["success"] for r in rows)
    pose_reached_count = sum(r["pos_success"] and r["rot_success"] for r in rows)
    print(
        f"Algorithm: V2 {args.algo} | Mode: {args.target_mode} | Obstacles: {enable_obs} | "
        f"Payload: {raw_env.dyn_params.payload_mass:.2f} kg | Model: {model_path} | Time: {exec_time_s:.2f}s"
    )
    print(f"Episodes: {len(rows)}")
    print(f"Position success rate:    {np.mean([r['pos_success'] for r in rows]):.1%}")
    print(f"Orientation success rate: {np.mean([r['rot_success'] for r in rows]):.1%}")
    print(f"Target-reaching (pose):   {pose_reached_count / len(rows):.1%} ({pose_reached_count}/{len(rows)})")
    print(f"Combined success rate:    {succ_count / len(rows):.1%} ({succ_count}/{len(rows)})")
    print(f"Collision rate:           {col_rate:.1%} ({col_count}/{len(rows)}) | Collision-free: {1.0 - col_rate:.1%}")
    print(f"Mean final pos error:     {np.mean([r['final_pos_error_m'] for r in rows]):.4f} m")
    print(
        f"Mean final rot error:     {np.mean([r['final_rot_error_rad'] for r in rows]):.4f} rad "
        f"({np.rad2deg(np.mean([r['final_rot_error_rad'] for r in rows])):.2f} deg)"
    )
    print(
        f"Mean episode length:      {np.mean([r['steps'] for r in rows]):.1f} steps | "
        f"Mean path length: {np.mean([r['path_length_m'] for r in rows]):.3f} m"
    )
    print(
        f"Mean vel/acc/trq/grav:    {np.mean([r['mean_joint_vel_rad_s'] for r in rows]):.3f} rad/s | "
        f"{np.mean([r['mean_joint_acc_rad_s2'] for r in rows]):.3f} rad/s^2 | "
        f"{np.mean([r['mean_torque_nm'] for r in rows]):.3f} Nm | "
        f"grav={np.mean([r['mean_gravity_torque_nm'] for r in rows]):.3f} Nm"
    )
    print(
        f"Torque rate / effort / sm:{np.mean([r['mean_torque_rate_nm_s'] for r in rows]):.2f} Nm/s | "
        f"{np.mean([r['torque_effort_cost'] for r in rows]):.4f} | "
        f"{np.mean([r['smoothness_cost'] for r in rows]):.4f}"
    )
    print(f"Mean limit violation:     {np.mean([r['limit_violation_rad'] for r in rows]):.5f} rad")
    print(f"Metrics saved to {args.output}")
    eval_env.close()


if __name__ == "__main__":
    main()
