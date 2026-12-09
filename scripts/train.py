"""Train PPO or SAC on the PUMA-style reaching task with curriculum and periodic eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402
from puma560_rl import CurriculumAndEvalCallback, RobotArmReachEnv  # noqa: E402


def make_env(env_cfg: dict, curriculum_level: float = 1.0, seed: int = 0) -> Callable:
    def _init():
        env = RobotArmReachEnv(
            max_episode_steps=env_cfg["max_episode_steps"],
            action_scale=env_cfg["action_scale"],
            success_threshold=env_cfg["success_threshold"],
            curriculum_level=curriculum_level,
        )
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def linear_schedule(initial_value: float, min_ratio: float = 0.1) -> Callable[[float], float]:
    """Linearly decay learning rate from initial_value to initial_value * min_ratio."""

    def _schedule(progress_remaining: float) -> float:
        return initial_value * (min_ratio + (1.0 - min_ratio) * progress_remaining)

    return _schedule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--checkpoint-freq", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hyperparams.json")
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    env_cfg = cfg["environment"]
    cur_cfg = cfg["curriculum"]
    algo_cfg = cfg[args.algo]
    total_timesteps = args.timesteps if args.timesteps is not None else int(algo_cfg["default_timesteps"])
    n_envs = int(algo_cfg.get("n_envs", 1))

    # Sanity-check raw environment API
    raw_env = RobotArmReachEnv(**env_cfg)
    check_env(raw_env, warn=True)
    raw_env.close()

    curriculum_enabled = bool(cur_cfg["enabled"]) and not args.no_curriculum
    init_level = float(cur_cfg["start_level"]) if curriculum_enabled else 1.0

    env_fns = [make_env(env_cfg, curriculum_level=init_level, seed=args.seed + i) for i in range(n_envs)]
    train_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
    eval_env = DummyVecEnv([make_env(env_cfg, curriculum_level=1.0, seed=args.seed + 999)])

    use_vec_norm = bool(algo_cfg.get("norm_obs", True) or algo_cfg.get("norm_reward", False))
    if use_vec_norm:
        train_env = VecNormalize(
            train_env,
            norm_obs=bool(algo_cfg.get("norm_obs", True)),
            norm_reward=bool(algo_cfg.get("norm_reward", False)),
            clip_obs=10.0,
            gamma=float(algo_cfg["gamma"]),
        )
        eval_env = VecNormalize(
            eval_env,
            norm_obs=bool(algo_cfg.get("norm_obs", True)),
            norm_reward=False,
            training=False,
            clip_obs=10.0,
            gamma=float(algo_cfg["gamma"]),
        )

    base_lr = float(algo_cfg["learning_rate"])
    lr = linear_schedule(base_lr) if algo_cfg.get("lr_schedule") == "linear" else base_lr

    if args.algo == "PPO":
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=0,
            seed=args.seed,
            learning_rate=lr,
            n_steps=int(algo_cfg["n_steps"]),
            batch_size=int(algo_cfg["batch_size"]),
            n_epochs=int(algo_cfg["n_epochs"]),
            gamma=float(algo_cfg["gamma"]),
            gae_lambda=float(algo_cfg["gae_lambda"]),
            clip_range=float(algo_cfg["clip_range"]),
            ent_coef=float(algo_cfg["ent_coef"]),
            vf_coef=float(algo_cfg["vf_coef"]),
            max_grad_norm=float(algo_cfg["max_grad_norm"]),
            policy_kwargs={"net_arch": algo_cfg["net_arch"]},
            tensorboard_log=str(ROOT / "logs"),
        )
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            verbose=0,
            seed=args.seed,
            learning_rate=lr,
            buffer_size=int(algo_cfg["buffer_size"]),
            batch_size=int(algo_cfg["batch_size"]),
            learning_starts=int(algo_cfg["learning_starts"]),
            tau=float(algo_cfg["tau"]),
            gamma=float(algo_cfg["gamma"]),
            train_freq=int(algo_cfg["train_freq"]),
            gradient_steps=int(algo_cfg["gradient_steps"]),
            ent_coef=algo_cfg["ent_coef"],
            policy_kwargs={"net_arch": algo_cfg["net_arch"]},
            tensorboard_log=str(ROOT / "logs"),
        )

    tag = f"{args.algo.lower()}_seed{args.seed}"
    history_csv = ROOT / "results" / f"history_{tag}.csv"
    best_dir = args.output / f"{tag}_best"
    ckpt_dir = args.output / "checkpoints" / tag

    callback = CurriculumAndEvalCallback(
        eval_env=eval_env,
        total_timesteps=total_timesteps,
        history_csv=history_csv,
        best_dir=best_dir,
        checkpoint_dir=ckpt_dir,
        eval_freq=args.eval_freq,
        checkpoint_freq=args.checkpoint_freq,
        n_eval_episodes=args.eval_episodes,
        curriculum_enabled=curriculum_enabled,
        start_level=float(cur_cfg["start_level"]),
        end_level=float(cur_cfg["end_level"]),
        ramp_fraction=float(cur_cfg["ramp_fraction"]),
        verbose=1,
    )

    print(
        f"Training {args.algo} (seed={args.seed}, n_envs={n_envs}, "
        f"timesteps={total_timesteps}, curriculum={curriculum_enabled})"
    )
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)

    args.output.mkdir(parents=True, exist_ok=True)
    final_path = args.output / f"puma560_{tag}"
    model.save(str(final_path))
    if isinstance(train_env, VecNormalize):
        train_env.save(str(args.output / f"puma560_{tag}_vecnormalize.pkl"))

    default_alias = args.output / f"puma560_{args.algo.lower()}"
    model.save(str(default_alias))
    if isinstance(train_env, VecNormalize):
        train_env.save(str(args.output / f"puma560_{args.algo.lower()}_vecnormalize.pkl"))

    print(f"Saved final model to {final_path}.zip")
    print(f"Saved best model to {best_dir / 'best_model.zip'}")
    print(f"Saved training history to {history_csv}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
