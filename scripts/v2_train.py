"""Train PPO or SAC on Version 2 6-DOF torque-controlled PUMA-560 environment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402
import torch  # noqa: E402
from puma560_rl.callbacks import CurriculumAndEvalCallback  # noqa: E402
from puma560_rl.v2 import RobotArmV2Env, load_v2_config  # noqa: E402


def make_v2_env(
    cfg: dict,
    curriculum_level: float = 1.0,
    enable_obstacles: bool | None = None,
    payload_mass_kg: float | None = None,
    dynamics_mode: str | None = None,
    action_scale: float | None = None,
    control_mode: str | None = None,
    obstacle_obs_mode: str = "scalar",
    randomize_physics: bool = False,
    seed: int = 0,
) -> Callable:
    def _init():
        env = RobotArmV2Env(
            config=cfg,
            curriculum_level=curriculum_level,
            enable_obstacles=enable_obstacles,
            payload_mass_kg=payload_mass_kg,
            dynamics_mode=dynamics_mode,
            action_scale=action_scale,
            control_mode=control_mode,
            obstacle_obs_mode=obstacle_obs_mode,
            randomize_physics=randomize_physics,
        )
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def linear_schedule(initial_value: float, min_ratio: float = 0.1) -> Callable[[float], float]:
    def _schedule(progress_remaining: float) -> float:
        return initial_value * (min_ratio + (1.0 - min_ratio) * progress_remaining)

    return _schedule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--checkpoint-freq", type=int, default=150_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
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
        "--randomize-physics", action="store_true", help="Enable domain randomisation of payload, inertia, and friction"
    )
    parser.add_argument("--subproc", action="store_true", help="Use SubprocVecEnv instead of DummyVecEnv")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from saved model path (without .zip)")
    parser.add_argument(
        "--curriculum-total", type=int, default=None, help="Total timesteps reference for curriculum ramp"
    )
    parser.add_argument(
        "--torch-threads", type=int, default=1, help="PyTorch CPU intra-op threads (1 avoids small-MLP contention)"
    )
    parser.add_argument("--tag", type=str, default=None, help="Optional custom run tag")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v2_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "v2")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "v2")
    args = parser.parse_args()

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    cfg = load_v2_config(args.config)
    cur_cfg = cfg["curriculum"]
    algo_cfg = cfg[args.algo]
    total_timesteps = args.timesteps if args.timesteps is not None else int(algo_cfg["default_timesteps"])
    curriculum_total = (
        args.curriculum_total if args.curriculum_total is not None else int(algo_cfg["default_timesteps"])
    )
    n_envs = int(algo_cfg.get("n_envs", 1))
    enable_obs = True if args.obstacles else bool(cfg["environment"].get("enable_obstacles", False))

    raw_env = RobotArmV2Env(
        config=cfg,
        enable_obstacles=enable_obs,
        payload_mass_kg=args.payload,
        dynamics_mode=args.dynamics_mode,
        action_scale=args.action_scale,
        control_mode=args.control_mode,
        obstacle_obs_mode=args.obstacle_obs_mode,
        randomize_physics=args.randomize_physics,
    )
    check_env(raw_env, warn=True)
    raw_env.close()

    curriculum_enabled = bool(cur_cfg["enabled"]) and not args.no_curriculum
    init_level = float(cur_cfg["start_level"]) if curriculum_enabled else 1.0

    env_fns = [
        make_v2_env(
            cfg,
            curriculum_level=init_level,
            enable_obstacles=enable_obs,
            payload_mass_kg=args.payload,
            dynamics_mode=args.dynamics_mode,
            action_scale=args.action_scale,
            control_mode=args.control_mode,
            obstacle_obs_mode=args.obstacle_obs_mode,
            randomize_physics=args.randomize_physics,
            seed=args.seed + i,
        )
        for i in range(n_envs)
    ]
    train_env = SubprocVecEnv(env_fns) if (args.subproc and n_envs > 1) else DummyVecEnv(env_fns)
    eval_env = DummyVecEnv(
        [
            make_v2_env(
                cfg,
                curriculum_level=1.0,
                enable_obstacles=enable_obs,
                payload_mass_kg=args.payload,
                dynamics_mode=args.dynamics_mode,
                action_scale=args.action_scale,
                control_mode=args.control_mode,
                obstacle_obs_mode=args.obstacle_obs_mode,
                randomize_physics=False,
                seed=args.seed + 999,
            )
        ]
    )

    use_vec_norm = bool(algo_cfg.get("norm_obs", True) or algo_cfg.get("norm_reward", False))
    if use_vec_norm:
        resume_vn = Path(f"{args.resume}_vecnormalize.pkl") if args.resume is not None else None
        if resume_vn is not None and resume_vn.exists():
            train_env = VecNormalize.load(str(resume_vn), train_env)
            train_env.training = True
            train_env.norm_reward = bool(algo_cfg.get("norm_reward", False))
            eval_env = VecNormalize.load(str(resume_vn), eval_env)
            eval_env.training = False
            eval_env.norm_reward = False
        else:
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

    if args.resume is not None:
        model_cls = PPO if args.algo == "PPO" else SAC
        model = model_cls.load(
            str(args.resume),
            env=train_env,
            tensorboard_log=str(ROOT / "logs" / "v2"),
        )
        rb_path = Path(f"{args.resume}_replay_buffer.pkl")
        if args.algo == "SAC" and rb_path.exists():
            model.load_replay_buffer(str(rb_path))
    elif args.algo == "PPO":
        policy_kwargs: dict = {"net_arch": algo_cfg["net_arch"]}
        if "log_std_init" in algo_cfg:
            policy_kwargs["log_std_init"] = float(algo_cfg["log_std_init"])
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
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(ROOT / "logs" / "v2"),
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
            tensorboard_log=str(ROOT / "logs" / "v2"),
        )

    prefix = "v2_obs" if enable_obs else "v2"
    tag = args.tag or f"{prefix}_{args.algo.lower()}_seed{args.seed}"
    history_csv = args.results_dir / f"history_{tag}.csv"
    best_dir = args.output / f"{tag}_best"
    ckpt_dir = args.output / "checkpoints" / tag

    callback = CurriculumAndEvalCallback(
        eval_env=eval_env,
        total_timesteps=curriculum_total,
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
        append_history=args.resume is not None,
        verbose=1,
    )

    payload_used = args.payload if args.payload is not None else cfg["dynamics"].get("payload_mass_kg", 0.0)
    print(
        f"Training V2 {args.algo} (tag={tag}, seed={args.seed}, n_envs={n_envs}, "
        f"timesteps={total_timesteps}, resume={args.resume is not None}, "
        f"obstacles={enable_obs}, payload={payload_used}kg, curriculum={curriculum_enabled})",
        flush=True,
    )
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=args.resume is None,
        progress_bar=False,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    final_path = args.output / f"puma560_{tag}"
    model.save(str(final_path))
    if args.algo == "SAC":
        model.save_replay_buffer(str(args.output / f"puma560_{tag}_replay_buffer.pkl"))
    final_vn = args.output / f"puma560_{tag}_vecnormalize.pkl"
    if isinstance(train_env, VecNormalize):
        train_env.save(str(final_vn))
    elif final_vn.exists():
        final_vn.unlink()

    if args.tag is None:
        default_alias = args.output / f"puma560_{prefix}_{args.algo.lower()}"
        model.save(str(default_alias))
        alias_vn = args.output / f"puma560_{prefix}_{args.algo.lower()}_vecnormalize.pkl"
        if isinstance(train_env, VecNormalize):
            train_env.save(str(alias_vn))
        elif alias_vn.exists():
            alias_vn.unlink()

    print(f"Saved final V2 model to {final_path}.zip")
    print(f"Saved best V2 model to {best_dir / 'best_model.zip'}")
    print(f"Saved V2 training history to {history_csv}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
