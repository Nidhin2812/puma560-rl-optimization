"""Evaluate a trained PPO/SAC model on independent episodes and save metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
from puma560_rl import RobotArmReachEnv, run_evaluation_episodes  # noqa: E402


def load_eval_env(env_cfg: dict, vecnorm_path: Path | None) -> DummyVecEnv | VecNormalize:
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
    return venv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--model", type=Path, default=None, help="Model path without .zip")
    parser.add_argument("--vecnorm", type=Path, default=None, help="Optional VecNormalize .pkl path")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hyperparams.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation.csv")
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
    eval_env = load_eval_env(env_cfg, vecnorm_path)

    rows = run_evaluation_episodes(
        model,
        eval_env,
        n_episodes=args.episodes,
        eval_seed_start=args.seed,
        deterministic=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    dists = [r["final_distance_m"] for r in rows]
    rets = [r["return"] for r in rows]
    steps = [r["steps"] for r in rows]
    effs = [r["path_efficiency"] for r in rows]
    smooth = [r["mean_smoothness_cost"] for r in rows]

    print(f"Algorithm: {args.algo} | Model: {model_path}")
    print(f"Episodes: {len(rows)}")
    print(f"Success rate: {np.mean([r['success'] for r in rows]):.1%} ({sum(r['success'] for r in rows)}/{len(rows)})")
    print(
        f"Mean final distance: {np.mean(dists):.4f} m (best: {np.min(dists):.4f} m, median: {np.median(dists):.4f} m)"
    )
    print(f"Mean episode return: {np.mean(rets):.2f} +/- {np.std(rets):.2f}")
    print(f"Mean episode length: {np.mean(steps):.1f} steps")
    print(f"Mean path efficiency: {np.mean(effs):.3f} | Mean smoothness cost: {np.mean(smooth):.4f}")
    print(f"Metrics saved to {args.output}")
    eval_env.close()


if __name__ == "__main__":
    main()
