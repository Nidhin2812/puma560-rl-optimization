"""Out-of-distribution generalisation and robustness benchmark for Version 2 PPO/SAC models.

Evaluates a trained policy across seven independent conditions:
1. in_distribution:       nominal targets, starts, payload (0.5 kg) & dynamics (reference)
2. ood_workspace:         unseen target positions & orientations strictly outside [-0.55, 0.55]^6
3. ood_orientation:       standard positions with unseen extreme wrist orientations
4. ood_start:             unseen starting joint configurations strictly outside [-0.35, 0.35]^6
5. payload_0.0kg:         unloaded end-effector (0.0 kg)
6. payload_1.0kg:         2x heavy end-effector payload (1.0 kg)
7. high_friction_inertia: perturbed dynamics (1.3x base inertia, 1.5x viscous & Coulomb friction)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from puma560_rl.v2 import RobotArmV2Env, load_v2_config

torch.set_num_threads(1)


def eval_suite(
    model,
    cfg: dict,
    vecnorm_path: Path | None,
    suite_name: str,
    target_mode: str,
    start_mode: str,
    payload_mass_kg: float,
    inertia_scale: float,
    friction_scale: float,
    enable_obstacles: bool,
    n_episodes: int,
    seed_start: int,
) -> tuple[dict, list[dict]]:
    def _init():
        return RobotArmV2Env(
            config=cfg,
            curriculum_level=1.0,
            enable_obstacles=enable_obstacles,
            payload_mass_kg=payload_mass_kg,
            target_mode=target_mode,
            start_mode=start_mode,
            inertia_scale=inertia_scale,
            friction_scale=friction_scale,
        )

    eval_env = DummyVecEnv([_init])
    if vecnorm_path is not None and vecnorm_path.exists():
        eval_env = VecNormalize.load(str(vecnorm_path), eval_env)
        eval_env.training = False
        eval_env.norm_reward = False

    raw_env = eval_env.envs[0].unwrapped
    rows: list[dict] = []

    for idx in range(n_episodes):
        ep_seed = seed_start + idx
        eval_env.seed(ep_seed)
        obs = eval_env.reset()

        init_pos_err = float(raw_env.initial_distance)
        init_rot_err = float(raw_env.initial_rot_dist)
        total_reward = 0.0
        steps = 0
        pos_err, rot_err = init_pos_err, init_rot_err
        pos_succ, rot_succ, succ, collided = False, False, False, False
        torques, smooths = [], []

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
            torques.append(float(info["mean_abs_torque"]))
            smooths.append(float(info["smoothness_cost"]))
            steps += 1
            if bool(dones[0]):
                break

        rows.append(
            {
                "suite": suite_name,
                "episode": idx + 1,
                "seed": ep_seed,
                "target_mode": target_mode,
                "start_mode": start_mode,
                "payload_mass_kg": payload_mass_kg,
                "inertia_scale": inertia_scale,
                "friction_scale": friction_scale,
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
                "mean_torque_nm": float(np.mean(torques)),
                "smoothness_cost": float(np.mean(smooths)),
            }
        )

    eval_env.close()

    summary = {
        "suite": suite_name,
        "target_mode": target_mode,
        "start_mode": start_mode,
        "payload_mass_kg": payload_mass_kg,
        "inertia_scale": inertia_scale,
        "friction_scale": friction_scale,
        "episodes": len(rows),
        "pos_success_rate": round(float(np.mean([r["pos_success"] for r in rows])), 4),
        "rot_success_rate": round(float(np.mean([r["rot_success"] for r in rows])), 4),
        "combined_success_rate": round(float(np.mean([r["success"] for r in rows])), 4),
        "collision_rate": round(float(np.mean([r["collided"] for r in rows])), 4),
        "mean_initial_pos_err_m": round(float(np.mean([r["initial_distance_m"] for r in rows])), 5),
        "mean_initial_rot_err_rad": round(float(np.mean([r["initial_rot_error_rad"] for r in rows])), 5),
        "mean_final_pos_err_m": round(float(np.mean([r["final_pos_error_m"] for r in rows])), 5),
        "mean_final_rot_err_rad": round(float(np.mean([r["final_rot_error_rad"] for r in rows])), 5),
        "mean_final_rot_err_deg": round(float(np.rad2deg(np.mean([r["final_rot_error_rad"] for r in rows]))), 2),
        "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        "mean_return": round(float(np.mean([r["return"] for r in rows])), 3),
        "mean_torque_nm": round(float(np.mean([r["mean_torque_nm"] for r in rows])), 4),
        "mean_smoothness_cost": round(float(np.mean([r["smoothness_cost"] for r in rows])), 5),
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], required=True)
    parser.add_argument("--model", type=Path, required=True, help="Model path without .zip")
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--obstacles", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v2_config.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_v2_config(args.config)
    nominal_payload = float(cfg["dynamics"].get("payload_mass_kg", 0.5))
    zip_path = args.model if str(args.model).endswith(".zip") else Path(f"{args.model}.zip")
    if not zip_path.exists():
        obs_flag = " --obstacles" if args.obstacles else ""
        raise SystemExit(
            f"Error: Trained model checkpoint not found at '{zip_path}'.\n"
            f"Model checkpoints are excluded from Git. Train or regenerate it first:\n"
            f"  python scripts/v2_train.py --algo {args.algo}{obs_flag} --seed 7"
        )
    vecnorm_path = args.vecnorm
    if vecnorm_path is None:
        candidate = Path(f"{args.model}_vecnormalize.pkl")
        if candidate.exists():
            vecnorm_path = candidate

    model_class = PPO if args.algo == "PPO" else SAC
    model = model_class.load(str(args.model))

    suites = [
        ("in_distribution", "standard", "standard", nominal_payload, 1.0, 1.0, 10000),
        ("ood_workspace", "ood_workspace", "standard", nominal_payload, 1.0, 1.0, 20000),
        ("ood_orientation", "ood_orientation", "standard", nominal_payload, 1.0, 1.0, 30000),
        ("ood_start", "standard", "ood_start", nominal_payload, 1.0, 1.0, 40000),
        ("payload_0.0kg", "standard", "standard", 0.0, 1.0, 1.0, 10000),
        ("payload_1.0kg", "standard", "standard", 1.0, 1.0, 1.0, 10000),
        ("high_friction_inertia", "standard", "standard", nominal_payload, 1.3, 1.5, 10000),
    ]

    t0 = time.perf_counter()
    summaries = []
    out_csv = args.output or (ROOT / "results" / "v2" / f"v2_generalisation_{args.algo.lower()}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== V2 Generalisation & Robustness Benchmark ({args.algo}, model={args.model}) ===", flush=True)
    for name, t_mode, s_mode, payload, i_scale, f_scale, seed0 in suites:
        s, _ = eval_suite(
            model=model,
            cfg=cfg,
            vecnorm_path=vecnorm_path,
            suite_name=name,
            target_mode=t_mode,
            start_mode=s_mode,
            payload_mass_kg=payload,
            inertia_scale=i_scale,
            friction_scale=f_scale,
            enable_obstacles=bool(args.obstacles),
            n_episodes=args.episodes,
            seed_start=seed0,
        )
        summaries.append(s)
        print(
            f"{name:<22s} | comb={s['combined_success_rate']:5.1%} "
            f"(pos={s['pos_success_rate']:5.1%}, rot={s['rot_success_rate']:5.1%}) | "
            f"pos_err={s['mean_final_pos_err_m']:.4f}m | rot_err={s['mean_final_rot_err_rad']:.4f}rad "
            f"({s['mean_final_rot_err_deg']:5.1f}deg) | steps={s['mean_steps']:5.1f}",
            flush=True,
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved generalisation summary to {out_csv} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
