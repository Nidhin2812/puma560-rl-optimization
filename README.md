# AI-Based Robot Arm Motion Optimization using Reinforcement Learning (PUMA 560 V1 + V2)

<p align="center">
  <img src="results/figures/project_banner.png" alt="PUMA-560 RL Optimization V2 Technical Banner" width="100%"/>
</p>

**Six-DOF joint-space position and $SO(3)$ orientation control of a PUMA-560-style robotic manipulator in simulation using Denavit–Hartenberg kinematics, coupled rigid-body dynamics, Gymnasium, and Stable-Baselines3 (PPO & SAC).**

> **Simulation Scope:** This is strictly a simulation-based robotics project using educational PUMA-560-style parameters. No physical hardware deployment, motor-driver integration, or real-robot validation was performed.

---

## Table of Contents

1. [Project Overview](#1-project-title-and-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Main Technical Contributions](#4-main-technical-contributions)
5. [Technology Stack](#5-technology-stack)
6. [System Architecture](#6-system-architecture)
7. [PUMA 560 Robot Modelling](#7-puma-560-robot-modelling)
8. [Denavit–Hartenberg Kinematics](#8-denavit-hartenberg-kinematics)
9. [Forward and Inverse Kinematics](#9-forward-and-inverse-kinematics)
10. [Coupled Rigid-Body Dynamics](#10-coupled-rigid-body-dynamics)
11. [Mass Matrix, Coriolis and Gravity Terms](#11-mass-matrix-coriolis-and-gravity-terms)
12. [Torque-Based Control and Actuator Constraints](#12-torque-based-control-and-actuator-constraints)
13. [PPO and SAC Reinforcement Learning](#13-ppo-and-sac-reinforcement-learning)
14. [Reward Shaping and Curriculum Learning](#14-reward-shaping-and-curriculum-learning)
15. [Domain Randomisation](#15-domain-randomisation)
16. [Position and Orientation Control](#16-position-and-orientation-control)
17. [Collision and Self-Collision Detection](#17-collision-and-self-collision-detection)
18. [Obstacle Observations and Avoidance](#18-obstacle-observations-and-avoidance)
19. [Numerical Stability and Safety](#19-numerical-stability-and-safety)
20. [Training Methodology](#20-training-methodology)
21. [Evaluation Methodology](#21-evaluation-methodology)
22. [Benchmark Results](#22-benchmark-results)
23. [Visualisations and Demonstrations](#23-visualisations-and-demonstrations)
24. [Installation Instructions](#24-installation-instructions)
25. [Training Commands](#25-training-commands)
26. [Evaluation Commands](#26-evaluation-commands)
27. [Model Loading Instructions](#27-model-loading-instructions)
28. [Testing and CI](#28-testing-and-ci)
29. [Reproducibility](#29-reproducibility)
30. [Limitations and Future Work](#30-limitations-and-future-work)

---

## 1. Project Title and Overview

**PUMA 560 RL Optimization** provides a reproducible simulation and reinforcement learning framework for 6-DOF manipulator motion control. It preserves the **Version 1** first-order kinematic position-reaching benchmark (`RobotArmReachEnv`: **86.3%** PPO / **81.3%** SAC) alongside **Version 2** (`RobotArmV2Env`), a torque-driven 6-DOF pose-reaching environment featuring coupled rigid-body dynamics, gravity, configurable payload inertia, actuator slew limits, collision/self-collision checking, and out-of-distribution generalisation suites achieving **88.0%** obstacle-free and **77.7%** obstacle-enabled combined 6-DOF pose success.

## 2. Problem Statement

Simultaneous end-effector **position** (`< 0.04 m`) and **$SO(3)$ orientation** (`< 0.15 rad` / `~8.6°`) control under coupled inertia, gravity loading, torque saturation, and torque-rate limits is substantially harder than kinematic position-only reaching. Early 60k–350k V2 runs achieved only `0–1%` combined success due to uncompensated shoulder gravity sag (`~0.20 rad`), hidden non-Markovian `q_ref` state, narrow orientation-precision kernels, and off-policy normalization drift. Diagnosing and resolving these bottlenecks enabled genuine RL convergence to **88.0%** (obstacle-free) and **77.7%** (obstacle-enabled) under the unchanged strict thresholds.

## 3. Project Objectives

- Preserve the reproducible V1 kinematic position-reaching benchmark (`86.3%` PPO, `81.3%` SAC).
- Model full 6-DOF pose kinematics with wrist flange displacement (`d6 = 0.08 m`) and $SO(3)$ geodesic orientation error.
- Simulate coupled rigid-body dynamics $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + G(q,m_p) + F(\dot{q}) = \tau$ with payload mass, torque saturation, and torque-rate limits.
- Evaluate PPO and SAC under identical, strictly partitioned training/validation/test seeds in both obstacle-free and obstacle-enabled environments.

## 4. Main Technical Contributions

1. **Dual-Version Architecture:** V1 kinematic position reaching (`src/puma560_rl/`) and V2 coupled-dynamics 6-DOF pose reaching (`src/puma560_rl/v2/`).
2. **Coupled Rigid-Body Dynamics & Safety:** SPD mass matrix $M(q)$, Christoffel Coriolis terms $C(q,\dot{q})$, lumped-mass gravity $G(q,m_p)$, payload parallel-axis inertia, torque-rate limits, NaN/Inf sanitization, and emergency-stop termination.
3. **Control & RL Convergence Fixes:** Markovian gravity-compensated PD+G interface (`pd_torque`), balanced potential-based precision shaping, stationary SAC replay (`norm_obs=false`), and staged learning-rate/smoothness fine-tuning (`0–1%` -> `88.0%` obstacle-free, `77.7%` obstacle-enabled).
4. **Collision, Generalisation & Reproducibility:** Capsule-vs-sphere link/EE collision and self-collision checking, 7-suite generalisation benchmarks, 23 automated pytest tests, GitHub Actions CI, and overwrite-protected PowerShell reproduction.

## 5. Technology Stack

- **Language:** Python 3.10 / 3.11
- **Numerical & Kinematics:** NumPy, SciPy
- **RL & Environments:** Gymnasium, Stable-Baselines3 (PPO, SAC, `VecNormalize`), PyTorch
- **Visualisation:** Matplotlib, Pillow
- **Quality & CI:** pytest, Ruff, GitHub Actions

## 6. System Architecture

```text
puma560-rl-optimization/
├── .github/workflows/ci.yml            # GitHub Actions CI (Python 3.10 & 3.11, checkpoint-free)
├── configs/
│   ├── hyperparams.json                # V1 environment & PPO/SAC config
│   └── v2_config.json                  # V2 DH, coupled dynamics, collision, reward & RL config
├── src/puma560_rl/
│   ├── kinematics.py / environment.py / v1/   # Preserved V1 implementation
│   ├── callbacks.py                    # Curriculum, periodic eval & resume-aware best-model callback
│   └── v2/
│       ├── config.py                   # V2 JSON config loader
│       ├── kinematics.py               # Single-pass DH frames, quaternions, SO(3) error, pose IK
│       ├── dynamics.py                 # Coupled M(q), C(q,qd), G(q,m_p), slew limits & safety checks
│       ├── collision.py                # Capsule-vs-sphere obstacle, self-collision & spatial queries
│       ├── reward.py                   # Potential-based precision, clearance & effort reward shaping
│       └── environment.py              # RobotArmV2Env (control modes, OOD modes, domain randomisation)
├── scripts/
│   ├── ik_demo.py / train.py / evaluate.py / visualize.py / plot_results.py   # V1 pipeline
│   ├── v2_dynamics_demo.py             # Checkpoint-free kinematics, M(q), C(q,qd), G(q) & slew demo
│   ├── v2_train.py / v2_evaluate.py / v2_generalisation.py                    # V2 RL & OOD pipeline
│   ├── v2_visualize.py / v2_plot_results.py / v2_payload_gravity_plot.py      # V2 plotting
│   ├── v2_control_comparison_plot.py / v2_make_media.py                       # Control comparison & GIF
│   └── reproduce_v2_benchmarks.ps1     # Overwrite-protected Windows PowerShell reproduction script
├── tests/                              # 23 automated pytest tests (6 V1 + 17 V2)
├── results/                            # Benchmark CSVs, PNGs & GIFs (V1, V2, Cycle 1-4)
├── models/                             # Excluded from Git via .gitignore; included in Complete Research Archive
├── logs/                               # TensorBoard logs (excluded from Git; kept in Complete Research Archive)
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## 7. PUMA 560 Robot Modelling

Six-revolute-joint (`6R`) educational PUMA-560-style manipulator with joint limits `[-160°, 160°]`, `[-110°, 125°]`, `[-135°, 135°]`, `[-266°, 266°]`, `[-100°, 100°]`, `[-266°, 266°]`, base rotor inertias `[0.60, 0.50, 0.35, 0.08, 0.06, 0.04] kg·m²`, and lumped link masses `[0.0, 1.0, 0.2, 0.6, 0.15, 0.10] kg` plus configurable end-effector payload (`0.5 kg` default, radius `0.04 m`).

## 8. Denavit–Hartenberg Kinematics

Standard DH transform $T_i = \mathrm{Rot}_z(\theta_i)\,\mathrm{Trans}_z(d_i)\,\mathrm{Trans}_x(a_i)\,\mathrm{Rot}_x(\alpha_i)$:
- `a = [0.0, 0.4318, 0.0203, 0.0, 0.0, 0.0] m`
- `alpha = [90, 0, -90, 90, -90, 0] deg`
- `d = [0.0, 0.0, 0.15005, 0.4318, 0.0, 0.08] m`

## 9. Forward and Inverse Kinematics

`PUMA560KinematicsV2.forward_kinematics_frames(q)` computes all 7 frame origins $\mathbf{p}_0,\dots,\mathbf{p}_6$, all 6 joint axes $\mathbf{z}_0,\dots,\mathbf{z}_5$, and $R_{\text{ee}} \in SO(3)$ in a single pass. `inverse_kinematics_pose(...)` solves bounded least-squares 6-DOF pose IK (`scipy.optimize.least_squares`) and returns `success=False` safely on unreachable targets.

## 10. Coupled Rigid-Body Dynamics

`ActuatorDynamics` (`v2/dynamics.py`) integrates joint motion over `control_dt = 0.04 s` using `4` semi-implicit Euler substeps (`sim_dt = 0.01 s`):
$$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + G(q, m_p) + F(\dot{q}) = \tau$$
An `"independent"` diagonal inertia mode is also retained for backward-compatible comparison.

## 11. Mass Matrix, Coriolis and Gravity Terms

- **Mass matrix:** $M(q) = \mathrm{diag}(I_{\text{rotor}}) + \sum_{k=1}^{6} m_k J_{v,k}^\top J_{v,k} + m_p J_{v,\text{ee}}^\top J_{v,\text{ee}} + \frac{2}{5}m_p r_p^2 J_{\omega,\text{ee}}^\top J_{\omega,\text{ee}}$ (symmetric positive-definite, e.g., $M_{12} = 0.2228\text{ kg·m}^2$ at $q = 0$, $m_p = 0.5\text{ kg}$).
- **Coriolis/centrifugal matrix:** $C(q,\dot{q})$ computed via Christoffel symbols of $M(q)$, verified numerically for $\dot{M} - 2C$ skew-symmetry and energy conservation.
- **Gravity torque:** $G_i(q, m_p) = -\sum_{k=i}^{6} m_k (\mathbf{z}_{i-1}\times(\mathbf{c}_k - \mathbf{p}_{i-1}))\cdot\mathbf{g} - m_p(\mathbf{z}_{i-1}\times(\mathbf{p}_6 - \mathbf{p}_{i-1}))\cdot\mathbf{g}$, verified against $\nabla_q U(q)$.

## 12. Torque-Based Control and Actuator Constraints

- **Control modes (`--control-mode`):**
  1. `pd_torque` (default): Markovian PD+G joint controller where $a \in [-1, 1]^6$ sets $q_{\text{ref}} = \mathrm{clip}(q + \alpha \cdot 0.45\, a,\, q_{\text{low}}, q_{\text{high}})$ and $\tau_{\text{cmd}} = K_p(q_{\text{ref}} - q) - K_d\dot{q} + G(q, m_{\text{nom}})$ (legacy uncompensated/stateful flags `pd_gravity_comp=False`, `pd_markovian=False` remain configurable).
  2. `direct_torque`: Direct normalized motor torque $\tau_{\text{cmd}} = \alpha \tau_{\max} a$.
- **Actuator limits:** Max torque `[22.0, 26.0, 18.0, 4.5, 3.5, 2.5] N·m`, torque-rate limits `[180, 200, 150, 45, 35, 25] N·m/s`, viscous damping, smooth Coulomb friction, velocity bounds `[2.0, 2.0, 2.5, 3.5, 3.5, 4.0] rad/s`, and acceleration bounds `[20, 20, 25, 35, 35, 40] rad/s²`.

## 13. PPO and SAC Reinforcement Learning

- **Observation space:** 47-D (`q_norm`, `qd_norm`, `qdd_norm`, `ee_pos`, `ee_quat`, `target_pos`, `target_quat`, `pos_err_vec`, `rot_err_vec`, `pos_err`, `rot_err`, `prev_action`, `min_clearance`), or 50-D with `--obstacle-obs-mode spatial`.
- **PPO:** `n_envs = 4`, `n_steps = 512`, `batch_size = 256`, `[256, 256]` MLP, `VecNormalize` on obs/reward, linear LR `3e-4`.
- **SAC:** `n_envs = 1`, `buffer_size = 300000`, `batch_size = 128`, `train_freq = 4`, `gradient_steps = 2`, `[128, 128]` MLP, `ent_coef = "auto"`, and `norm_obs = false` (keeping the off-policy replay buffer stationary across curriculum stages).

## 14. Reward Shaping and Curriculum Learning

`compute_v2_reward` (`v2/reward.py`) combines linear progress (`w_pos_progress=15.0`, `w_rot_progress=5.0`), potential-based exponential precision shaping ($\Delta e^{-d/\sigma_p}$, $\Delta e^{-\theta/\sigma_r}$, $\Delta(e^{-d/\sigma_p}e^{-\theta/\sigma_r})$), error penalties, effort/smoothness damping, joint-limit penalties, clearance penalties, collision penalty (`-100.0`), and terminal success bonus (`+100.0`). Training ramps curriculum difficulty from `0.10 -> 1.00`, followed by staged LR/precision fine-tuning (`3e-4 -> 1e-4 -> 5e-5 -> 4e-5`) and obstacle-enabled transfer.

## 15. Domain Randomisation

Enabling `--randomize-physics` samples per-episode payload mass (`0.0–1.0 kg`), link/rotor inertia scale (`0.8–1.25×`), and friction/damping scale (`0.7–1.4×`). `v2_generalisation.py` evaluates 7 suites: `in_distribution`, `ood_workspace`, `ood_orientation`, `ood_start`, `payload_0.0kg`, `payload_1.0kg`, and `high_friction_inertia`.

## 16. Position and Orientation Control

Unlike V1 (`d6 = 0.0 m`, position-only `< 0.035 m`), V2 (`d6 = 0.08 m`) represents end-effector orientation as canonical unit quaternions ($w \ge 0$) and requires simultaneous `pos_err < 0.04 m` and geodesic $SO(3)$ error `rot_err < 0.15 rad` (`~8.6°`) without collision or emergency stop.

## 17. Collision and Self-Collision Detection

`CollisionChecker` (`v2/collision.py`) computes exact capsule-to-sphere distances (`link_radius = 0.03 m`) across all 6 links and the end effector against spherical obstacles (`[0.28, 0.22, 0.25]` and `[-0.25, -0.20, 0.30]`, `radius = 0.07 m`), plus capsule-to-capsule self-collision checks (`segment_to_segment_distance`).

## 18. Obstacle Observations and Avoidance

Obstacle-enabled training and evaluation are kept strictly separate (`--obstacles`). Transferring the converged obstacle-free SAC policy (`1,450k` steps) onto `--obstacles` with `clearance_margin_m = 0.05 m` and `w_clearance = 0.6` (avoiding penalties on valid targets spawned up to `0.025 m` from obstacles) reached **77.7%** collision-free 6-DOF target-reaching success (**97.7%** collision-free trajectories, **2.3%** collision rate).

## 19. Numerical Stability and Safety

Non-finite (`NaN`/`Inf`) actions are sanitized and flagged (`action_sanitized`); mechanical stops clamp joint angles and zero joint velocity on contact; any non-finite internal state or rotation matrix triggers immediate `emergency_stop` termination.

## 20. Training Methodology

- **Staged SAC Curriculum:** `0 -> 150k` (curriculum `0.10 -> 1.00`, `lr=3e-4`) -> `800k` (`lr=3e-4`) -> `1,100k` (Cycle 1 anti-overshoot fine-tuning, `lr=1e-4`) -> `1,450k` (Cycle 2 precision convergence, `lr=5e-5`, **88.0%** obstacle-free) -> `1,950k` (Cycle 3–4 `--obstacles` transfer, `lr=4e-5`, **77.7%** obstacle-enabled).
- **Checkpointing:** `CurriculumAndEvalCallback` saves `best_model.zip` on validation seeds (`5000..5019`).

## 21. Evaluation Methodology

All reported V2 final metrics use `v2_evaluate.py --episodes 100` across **3 independent evaluation seeds** (`10000`, `20000`, `30000`; **300 total episodes per model**) at `curriculum_level = 1.0`, deterministic policy rollouts, and unmodified thresholds (`pos_err < 0.04 m`, `rot_err < 0.15 rad`). Obstacle-free and obstacle-enabled metrics are reported separately, and collision-free trajectory rate is never conflated with target-reaching success.

## 22. Benchmark Results

### V1 — Position Reaching (Kinematic, Threshold = 0.035 m)

| Algorithm | Combined Success |
|---|---:|
| PPO | **86.3%** |
| SAC | **81.3%** |

### V2 — Six-DOF Position and Orientation Reaching (`< 0.04 m` & `< 0.15 rad`, Coupled Dynamics)

| Environment | Algorithm | Combined Success | Collision-Free Rate | Collision Rate | Mean Pos Err | Mean Rot Err | Evaluation |
|---|---|---:|---:|---:|---:|---:|---|
| **Obstacle-free** | **SAC** | **88.0%** (`264/300`) | 100.0% | 0.0% | 0.0461 m | 0.1697 rad | 300 episodes, 3 seeds (`87.0%`, `88.0%`, `89.0%`) |
| **Obstacle-enabled** | **SAC** | **77.7%** (`233/300`) | **97.7%** | **2.3%** | 0.0573 m | 0.1869 rad | 300 episodes, 3 seeds (`74.0%`, `76.0%`, `83.0%`) |

*Note: V2 evaluates simultaneous 6-DOF position and $SO(3)$ orientation reaching under coupled dynamics, unlike V1 position-only kinematic reaching. In obstacle-enabled evaluation, **97.7%** is the collision-free trajectory rate and **77.7%** is the collision-free combined target-reaching success rate.*

### Historical Progression & Control Comparison (100 Episodes, Seed 10000)

| Stage / Experiment | Steps | Combined Success | Mean Pos Err (m) | Mean Rot Err (rad) |
|---|---:|---:|---:|---:|
| Baseline PPO Direct Torque (`v2_2_experiments`) | 60k | 0.0% | 0.7149 | 2.2147 |
| Baseline PPO PD Torque (`v2_2_experiments`) | 60k | 0.0% | 0.3333 | 1.2753 |
| Baseline PPO PD + DR (`v2_2_experiments`) | 60k | 1.0% | 0.3378 | 1.2910 |
| Improved PPO (`pd_torque` PD+G) | 500k | 4.0% | 0.2399 | 0.9996 |
| Pre-Cycle SAC (`rl_imp3_sac_s42_800k_best`) | 800k | 29.0% | 0.0947 | 0.3358 |
| Cycle 1 Obstacle-Free SAC (`cycle1_sac_s42_1100k_best`) | 1,100k | 73.0% | 0.0545 | 0.1822 |
| **Cycle 2 Obstacle-Free SAC (`best_obstacle_free`)** | **1,450k** | **87.0%** (seed 10k) / **88.0%** (300-ep) | 0.0461 | 0.1697 |
| Cycle 3 Obstacle-Enabled SAC (`cycle3_sac_obs_s42_1650k_best`) | 1,650k | 56.0% (`5.0%` col) | 0.0636 | 0.1950 |
| **Cycle 4 Obstacle-Enabled SAC (`best_obstacle_enabled`)** | **1,950k** | **77.7%** (`2.3%` col, 300-ep) | 0.0573 | 0.1869 |

## 23. Visualisations and Demonstrations

<p align="center">
  <img src="results/figures/v2_reaching_demo.gif" alt="PUMA-560 V2 Reaching GIF" width="65%"/>
</p>

| Staged RL Learning Curves & Final Comparison | Coupled Gravity & Payload Analysis | Coupled Control Mode Comparison |
|---|---|---|
| ![V2 RL Final Comparison](results/v2/rl_improved/rl_overnight_final_comparison.png) | ![V2 Payload Gravity](results/v2/v2_payload_gravity_analysis.png) | ![V2 Control Modes](results/v2/v2_control_mode_comparison.png) |

| 3-D Pose Trajectory (PPO) | Joint Angles, Vel, Accel & Torque (PPO) | Position & Orientation Error (PPO) |
|---|---|---|
| ![V2 Trajectory PPO](results/v2/v2_trajectory_ppo.png) | ![V2 Dynamics PPO](results/v2/v2_dynamics_ppo.png) | ![V2 Errors PPO](results/v2/v2_errors_ppo.png) |

| 3-D Obstacle Trajectory (SAC) | Obstacle Dynamics (SAC) | Obstacle Errors (SAC) |
|---|---|---|
| ![V2 Obs Trajectory SAC](results/v2/v2_obs_trajectory_sac.png) | ![V2 Obs Dynamics SAC](results/v2/v2_obs_dynamics_sac.png) | ![V2 Obs Errors SAC](results/v2/v2_obs_errors_sac.png) |

## 24. Installation Instructions

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[rl,dev]"
```

## 25. Training Commands

```powershell
# Version 1 (preserved)
.\.venv\Scripts\python.exe scripts/train.py --algo PPO --seed 7

# Version 2 obstacle-free SAC (Cycle 1-2 configuration)
.\.venv\Scripts\python.exe scripts/v2_train.py --algo SAC --seed 42 --timesteps 150000 --eval-freq 25000 --torch-threads 1
.\.venv\Scripts\python.exe scripts/v2_train.py --algo SAC --resume models/v2/rl_improved/puma560_rl_imp3_sac_s42_150k --timesteps 650000 --no-curriculum --seed 42 --torch-threads 1

# Version 2 obstacle-enabled fine-tuning (Cycle 3-4)
.\.venv\Scripts\python.exe scripts/v2_train.py --algo SAC --obstacles --resume models/v2/cycle2/puma560_cycle2_sac_s42_1450k --timesteps 500000 --no-curriculum --seed 42 --torch-threads 1
```

## 26. Evaluation Commands

```powershell
# Evaluate best V2 obstacle-free SAC policy (88.0% across seeds 10000, 20000, 30000)
.\.venv\Scripts\python.exe scripts/v2_evaluate.py --algo SAC --model models/v2/best_obstacle_free/best_model --episodes 100 --seed 10000

# Evaluate best V2 obstacle-enabled SAC policy (77.7% across seeds 10000, 20000, 30000)
.\.venv\Scripts\python.exe scripts/v2_evaluate.py --algo SAC --obstacles --model models/v2/best_obstacle_enabled/best_model --episodes 100 --seed 10000

# 7-suite generalisation evaluation
.\.venv\Scripts\python.exe scripts/v2_generalisation.py --algo SAC --model models/v2/best_obstacle_free/best_model --episodes 100
```

## 27. Model Loading Instructions

Large checkpoints (`models/`) and TensorBoard logs (`logs/`) are excluded from the GitHub-facing repository via `.gitignore` and distributed in the complete research archive / GitHub Releases. Once placed in `models/`, load and evaluate directly:

- **Obstacle-Free Best Model (`88.0%`):** `models/v2/best_obstacle_free/best_model.zip` (SAC, `norm_obs=false`, no `VecNormalize` required)
- **Obstacle-Enabled Best Model (`77.7%`, `97.7%` collision-free):** `models/v2/best_obstacle_enabled/best_model.zip` (SAC, `norm_obs=false`, no `VecNormalize` required)

```python
from stable_baselines3 import SAC
from puma560_rl.v2 import RobotArmV2Env

env = RobotArmV2Env(enable_obstacles=True, curriculum_level=1.0)
model = SAC.load("models/v2/best_obstacle_enabled/best_model")
obs, _ = env.reset(seed=10000)
action, _ = model.predict(obs, deterministic=True)
```

## 28. Testing and CI

```powershell
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
.\.venv\Scripts\ruff.exe check src tests scripts
.\.venv\Scripts\python.exe -m pytest -v
```

All `23` automated pytest tests pass locally (`6` V1 + `17` V2). `.github/workflows/ci.yml` runs compilation, Ruff, pytest, and `scripts/v2_dynamics_demo.py` on Python `3.10` and `3.11` without requiring trained checkpoints.

## 29. Reproducibility

```powershell
# Checkpoint-free verification (compileall, ruff, pytest, dynamics demo)
.\scripts\reproduce_v2_benchmarks.ps1 -VerifyOnly

# Overwrite-protected benchmark runner (stops safely if CSVs exist; pass -Force to regenerate)
.\scripts\reproduce_v2_benchmarks.ps1

# Checkpoint-free visualisation regeneration from committed CSVs
.\.venv\Scripts\python.exe scripts/v2_dynamics_demo.py
.\.venv\Scripts\python.exe scripts/v2_plot_results.py
.\.venv\Scripts\python.exe scripts/v2_payload_gravity_plot.py
.\.venv\Scripts\python.exe scripts/v2_control_comparison_plot.py
```

## 30. Limitations and Future Work

1. **Simulation-Only Validation:** All results use educational DH and lumped-mass parameters in simulation; no physical hardware validation was performed.
2. **Staged Training Seed Scope:** Cycle 2 (`88.0%`, 300 eval episodes) and Cycle 4 (`77.7%`, 300 eval episodes) were trained along the staged `seed 42` SAC trajectory; `seeds 7` and `123` were trained to `400k` steps prior to Cycle 1–4 fine-tuning.
3. **Residual Obstacle Collisions:** The obstacle-enabled SAC policy retains a `2.3%` collision rate (`7/300` episodes). Future work includes multi-seed `1.95M` fine-tuning, spatial obstacle encodings at full budget, and full CAD inertia tensors.

---

## Citation

If you reference this simulation framework or benchmark in academic or portfolio work:

```bibtex
@software{puma560_rl_optimization_v2,
  title  = {AI-Based Robot Arm Motion Optimization using Reinforcement Learning (PUMA 560 V1 + V2)},
  url    = {https://github.com/Nidhin2812/puma560-rl-optimization},
  year   = {2026}
}
```

**License:** MIT ([LICENSE](LICENSE))
