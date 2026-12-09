# AI-Based Robot Arm Motion Optimization using Reinforcement Learning

A reproducible project for learning joint-space control of a six-degree-of-freedom PUMA-560-style robotic manipulator. It combines Denavit–Hartenberg (DH) kinematics, a custom Gymnasium environment with curriculum learning, and continuous-control reinforcement learning with **PPO** and **SAC** (Stable-Baselines3).

> **Model scope:** The included DH table is a simplified PUMA-560-style geometry for simulation and coursework. It is not a manufacturer-certified model, a calibrated digital twin, or a hardware controller. Do not connect policies from this repository to physical equipment without independent validation, limits, collision checking, and an appropriate safety system.

## Repository structure

```text
puma560-rl-optimization/
├── configs/
│   └── hyperparams.json       # Environment, curriculum, PPO, and SAC hyperparameters
├── src/puma560_rl/
│   ├── __init__.py
│   ├── kinematics.py          # DH model, FK, numerical position IK
│   ├── environment.py         # Gymnasium reaching env with normalized obs, reward shaping & curriculum
│   └── callbacks.py           # Curriculum ramping, periodic eval, checkpointing, shared eval loop
├── scripts/
│   ├── train.py               # PPO/SAC training with VecNormalize & CurriculumAndEvalCallback
│   ├── evaluate.py            # 100-episode independent deterministic evaluation
│   ├── visualize.py           # 3-D arm/end-effector trajectory & joint angle plots
│   ├── plot_results.py        # Multi-seed training curves, distributions & PPO vs SAC plots
│   └── ik_demo.py             # Inverse-kinematics example
├── tests/
│   ├── test_kinematics.py
│   └── test_environment.py
├── results/                   # Evaluation CSVs, training histories, and 7 performance plots
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Setup (Windows PowerShell)

Python 3.10 or newer is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[rl,dev]"
```

If PowerShell blocks activation or `.venv\Scripts\pytest.exe` is blocked by Application Control, invoke Python directly:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Key Improvements Over Baseline

1. **Observation Space (`22` dims):** Added normalized joint angles `q_norm` in `[-1, 1]`, explicit target-error vector `delta = target - ee`, and Euclidean `distance`, alongside `ee`, `target`, and `previous_action`.
2. **Non-Hackable Reward Shaping:**
   \[
   r_t = 20(d_{t-1}-d_t) - 1.5\,d_t - 0.05 - 0.02\,\mathrm{mean}(a_t^2) - 0.05\,\mathrm{mean}((a_t-a_{t-1})^2) - 2.0\,\mathrm{mean}(|q_{\text{unclipped}} - q_t|) + 15\,I_{\text{success}}
   \]
   The `-1.5 * d_t - 0.05` terms prevent lingering/hovering near the target, while the joint-limit violation term penalizes pushing into joint stops. Success threshold remains **0.035 m** with a **180-step** episode limit.
3. **Curriculum Learning:** During training, target difficulty ramps linearly from `0.25` to `1.0` over the first 35% of timesteps. All periodic and final evaluations run at `curriculum_level = 1.0`.
4. **Observation & Reward Normalization:** `VecNormalize` is applied during training and synced/frozen (`training=False`) during evaluation.

## Hyperparameters (`configs/hyperparams.json`)

| Parameter | PPO | SAC |
|---|---|---|
| Parallel envs (`n_envs`) | 4 (`SubprocVecEnv`) | 1 (`DummyVecEnv`) |
| Learning rate | `3e-4` (linear decay to `3e-5`) | `3e-4` |
| Network architecture | `pi: [128, 128], vf: [128, 128]` | `[128, 128]` |
| `gamma` | `0.99` | `0.99` |
| Rollout / Replay | `n_steps=1024`, `batch_size=128`, `n_epochs=10` | `buffer_size=100000`, `batch_size=128`, `learning_starts=2000` |
| Update / Entropy | `gae_lambda=0.95`, `ent_coef=0.0005` | `train_freq=4`, `gradient_steps=2`, `tau=0.005`, `ent_coef="auto"` |
| `VecNormalize` | `norm_obs=True, norm_reward=True` | `norm_obs=True, norm_reward=False` |
| Training timesteps | `350,000` | `60,000` |

## Experimental Results (100 Independent Episodes per Seed, Threshold = 0.035 m)

| Method / Seed | Success Rate | Mean Final Dist (m) | Best Dist (m) | Mean Return | Mean Steps | Path Efficiency | Smoothness Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (PPO 50k) | 13.3% | 0.1437 | 0.0263 | ~8.12 | ~162–180 | — | — |
| **PPO (seed 7)** | **89.0%** (89/100) | 0.0465 | 0.0093 | 9.42 ± 27.11 | 37.6 | 0.798 | 0.0483 |
| **PPO (seed 42)** | **85.0%** (85/100) | 0.0474 | 0.0138 | 8.98 ± 24.74 | 42.1 | 0.816 | 0.0525 |
| **PPO (seed 123)** | **85.0%** (85/100) | 0.0372 | 0.0158 | 10.57 ± 18.88 | 43.5 | 0.836 | 0.0452 |
| **PPO Mean (3 seeds)** | **86.3% ± 1.9%** | **0.0437** | **0.0093** | **9.66** | **41.1** | **0.817** | **0.0487** |
| **SAC (seed 7)** | **86.0%** (86/100) | 0.0358 | 0.0061 | 12.08 ± 18.55 | 38.5 | 0.770 | 0.0905 |
| **SAC (seed 42)** | **81.0%** (81/100) | 0.0351 | 0.0118 | 10.72 ± 18.05 | 47.0 | 0.782 | 0.0890 |
| **SAC (seed 123)** | **77.0%** (77/100) | 0.0391 | 0.0073 | 7.65 ± 21.15 | 54.9 | 0.774 | 0.0763 |
| **SAC Mean (3 seeds)** | **81.3% ± 3.7%** | **0.0367** | **0.0061** | **10.15** | **46.8** | **0.776** | **0.0853** |

> **Note on Periodic vs. Final Evaluation:** During training, `CurriculumAndEvalCallback` evaluates on 20 validation episodes (`seed=5000..5019`) to select checkpoints (e.g., SAC seed 7 reached `95.0%` = 19/20 on that validation split). Final results above are measured on **100 disjoint independent episodes** (`seed=10000..10099`, `curriculum_level=1.0`) under identical initial configurations and targets for both PPO and SAC.

## Limitations

- **Position-only reaching:** The simplified PUMA-560 DH model has a spherical wrist (`a4=a5=a6=0`, `d5=d6=0`), so joints 4–6 do not affect end-effector position. Orientation control is not modeled.
- **Simulation-only physics:** Link collisions, workspace obstacles, joint torques/currents, and actuator dynamics are not simulated.
- **Remaining failure cases:** Roughly 14–19% of independent test episodes (typically targets near outer workspace limits or requiring large multi-joint reversals) finish slightly outside the `0.035 m` threshold within the 180-step limit.

## Reproduce the Experiments

```powershell
# 1. Run unit tests and kinematics demo
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/ik_demo.py

# 2. Train PPO and SAC across 3 seeds
foreach ($s in 7, 42, 123) {
  .\.venv\Scripts\python.exe scripts/train.py --algo PPO --seed $s
  .\.venv\Scripts\python.exe scripts/train.py --algo SAC --seed $s
}

# 3. Evaluate each best checkpoint on 100 independent episodes
foreach ($s in 7, 42, 123) {
  .\.venv\Scripts\python.exe scripts/evaluate.py --algo PPO --model "models/ppo_seed${s}_best/best_model" --episodes 100 --seed 10000 --output "results/eval_ppo_seed${s}.csv"
  .\.venv\Scripts\python.exe scripts/evaluate.py --algo SAC --model "models/sac_seed${s}_best/best_model" --episodes 100 --seed 10000 --output "results/eval_sac_seed${s}.csv"
}

# 4. Generate all plots in results/
.\.venv\Scripts\python.exe scripts/plot_results.py
.\.venv\Scripts\python.exe scripts/visualize.py --algo PPO --model models/ppo_seed7_best/best_model --output results/trajectory_ppo.png --joints-output results/joint_trajectories_ppo.png
.\.venv\Scripts\python.exe scripts/visualize.py --algo SAC --model models/sac_seed7_best/best_model --output results/trajectory_sac.png --joints-output results/joint_trajectories_sac.png
```

## Generated Plots (`results/`)

- `results/training_reward_vs_timesteps.png`
- `results/success_rate_vs_timesteps.png`
- `results/final_distance_distribution.png`
- `results/ppo_vs_sac_comparison.png`
- `results/smoothness_and_efficiency.png`
- `results/trajectory_ppo.png` & `results/trajectory_sac.png`
- `results/joint_trajectories_ppo.png` & `results/joint_trajectories_sac.png`

## License

MIT. See [LICENSE](LICENSE).
