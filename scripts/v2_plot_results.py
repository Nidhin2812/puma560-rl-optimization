"""Generate Version 2 training, comparison, obstacle-avoidance, smoothness, and generalisation plots."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_V2 = ROOT / "results" / "v2"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_csv_rows(path: Path) -> list[dict[str, float | bool | str]]:
    with path.open("r", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            parsed: dict[str, float | bool | str] = {}
            for k, v in r.items():
                if v in ("True", "False"):
                    parsed[k] = v == "True"
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
        return rows


def collect_v2_histories(algo: str, prefix: str = "v2") -> dict[int, list[dict]]:
    histories: dict[int, list[dict]] = {}
    for p in sorted(RESULTS_V2.glob(f"history_{prefix}_{algo.lower()}_seed*.csv")):
        seed_str = p.stem.split("seed")[-1]
        if seed_str.isdigit():
            histories[int(seed_str)] = load_csv_rows(p)
    return histories


def collect_v2_evals(algo: str, prefix: str = "v2") -> dict[int, list[dict]]:
    evals: dict[int, list[dict]] = {}
    for p in sorted(RESULTS_V2.glob(f"{prefix}_eval_{algo.lower()}_seed*.csv")):
        seed_str = p.stem.split("seed")[-1]
        if seed_str.isdigit():
            evals[int(seed_str)] = load_csv_rows(p)
    return evals


def plot_v2_training(ppo_hist: dict[int, list[dict]], sac_hist: dict[int, list[dict]]) -> None:
    for metric, ylabel, title, filename, is_pct in [
        (
            "mean_return",
            "Evaluation Return",
            "V2 Obstacle-Free Training: Evaluation Return vs Timesteps",
            "v2_training_reward.png",
            False,
        ),
        (
            "success_rate",
            "Combined Success Rate (%)",
            "V2 Obstacle-Free Training: Combined Pose Success Rate vs Timesteps",
            "v2_training_success.png",
            True,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for algo, hist_map, color in [("PPO", ppo_hist, "tab:blue"), ("SAC", sac_hist, "tab:orange")]:
            if not hist_map:
                continue
            all_steps = sorted({int(r["timesteps"]) for rows in hist_map.values() for r in rows})
            common_steps = [
                s for s in all_steps if all(any(int(r["timesteps"]) == s for r in rows) for rows in hist_map.values())
            ] or all_steps
            means, stds, valid_steps = [], [], []
            for s in common_steps:
                vals = [
                    float(r[metric]) * (100.0 if is_pct else 1.0)
                    for rows in hist_map.values()
                    for r in rows
                    if int(r["timesteps"]) == s
                ]
                if vals:
                    valid_steps.append(s)
                    means.append(np.mean(vals))
                    stds.append(np.std(vals))
            x, m, sd = np.asarray(valid_steps), np.asarray(means), np.asarray(stds)
            ax.plot(x, m, marker="o", ms=4, lw=2.0, color=color, label=f"V2 {algo} (n={len(hist_map)} seeds)")
            if len(hist_map) > 1:
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18)

        if is_pct:
            ax.set_ylim(-5, 105)
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS_V2 / filename, dpi=180)
        plt.close(fig)


def plot_v2_comparison(ppo_evals: dict[int, list[dict]], sac_evals: dict[int, list[dict]]) -> None:
    def summarize(eval_map: dict[int, list[dict]]) -> dict[str, tuple[float, float]]:
        keys = [
            ("Combined Success (%)", "success", 100.0),
            ("Pos Success (%)", "pos_success", 100.0),
            ("Rot Success (%)", "rot_success", 100.0),
            ("Final Pos Err (m)", "final_pos_error_m", 1.0),
            ("Final Rot Err (rad)", "final_rot_error_rad", 1.0),
        ]
        out: dict[str, tuple[float, float]] = {}
        for label, key, scale in keys:
            seed_vals = [scale * np.mean([float(r[key]) for r in rows]) for rows in eval_map.values()]
            out[label] = (float(np.mean(seed_vals)), float(np.std(seed_vals)))
        return out

    ppo_s = summarize(ppo_evals) if ppo_evals else {}
    sac_s = summarize(sac_evals) if sac_evals else {}

    metrics = ["Combined Success (%)", "Pos Success (%)", "Rot Success (%)", "Final Pos Err (m)", "Final Rot Err (rad)"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.2))
    for ax, metric in zip(axes, metrics, strict=True):
        labels, vals, errs, colors = [], [], [], []
        if metric in ppo_s:
            labels.append("PPO")
            vals.append(ppo_s[metric][0])
            errs.append(ppo_s[metric][1])
            colors.append("tab:blue")
        if metric in sac_s:
            labels.append("SAC")
            vals.append(sac_s[metric][0])
            errs.append(sac_s[metric][1])
            colors.append("tab:orange")
        bars = ax.bar(labels, vals, yerr=errs, capsize=5, color=colors, alpha=0.85)
        ax.set_title(metric, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}" if "Err" in metric else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.suptitle("Version 2 (Gravity + Payload + Rate-Limited Torque): Obstacle-Free PPO vs SAC", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_V2 / "v2_ppo_vs_sac_comparison.png", dpi=180)
    plt.close(fig)


def plot_v2_smoothness_and_torque(ppo_evals: dict[int, list[dict]], sac_evals: dict[int, list[dict]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    sm_data, trq_data, labels = [], [], []
    for name, eval_map in [("PPO", ppo_evals), ("SAC", sac_evals)]:
        if not eval_map:
            continue
        sm_data.append([float(r["smoothness_cost"]) for rows in eval_map.values() for r in rows])
        trq_data.append([float(r["mean_torque_nm"]) for rows in eval_map.values() for r in rows])
        labels.append(name)

    if labels:
        ax1.boxplot(sm_data, tick_labels=labels, showfliers=False)
        ax1.set_title("V2 Trajectory Smoothness Cost (Lower = Smoother)")
        ax1.set_ylabel("Mean Squared Action Delta")
        ax1.grid(True, axis="y", alpha=0.3)

        ax2.boxplot(trq_data, tick_labels=labels, showfliers=False)
        ax2.set_title("V2 Mean Motor Torque Usage (With Gravity + Payload)")
        ax2.set_ylabel("Mean |Torque| (N·m)")
        ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_V2 / "v2_smoothness_and_torque.png", dpi=180)
    plt.close(fig)


def plot_v2_obstacles(ppo_obs: dict[int, list[dict]], sac_obs: dict[int, list[dict]]) -> None:
    if not ppo_obs and not sac_obs:
        return

    def summarize(eval_map: dict[int, list[dict]]) -> dict[str, tuple[float, float]]:
        keys = [
            ("Obstacle-Avoid\nSuccess (%)", "success", 100.0),
            ("Collision Rate (%)", "collided", 100.0),
            ("Pos Success (%)", "pos_success", 100.0),
            ("Final Pos Err (m)", "final_pos_error_m", 1.0),
            ("Final Rot Err (rad)", "final_rot_error_rad", 1.0),
        ]
        out: dict[str, tuple[float, float]] = {}
        for label, key, scale in keys:
            seed_vals = [scale * np.mean([float(r[key]) for r in rows]) for rows in eval_map.values()]
            out[label] = (float(np.mean(seed_vals)), float(np.std(seed_vals)))
        return out

    ppo_s = summarize(ppo_obs) if ppo_obs else {}
    sac_s = summarize(sac_obs) if sac_obs else {}

    metrics = [
        "Obstacle-Avoid\nSuccess (%)",
        "Collision Rate (%)",
        "Pos Success (%)",
        "Final Pos Err (m)",
        "Final Rot Err (rad)",
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.4))
    for ax, metric in zip(axes, metrics, strict=True):
        labels, vals, errs, colors = [], [], [], []
        if metric in ppo_s:
            labels.append("PPO (Obs)")
            vals.append(ppo_s[metric][0])
            errs.append(ppo_s[metric][1])
            colors.append("tab:blue")
        if metric in sac_s:
            labels.append("SAC (Obs)")
            vals.append(sac_s[metric][0])
            errs.append(sac_s[metric][1])
            colors.append("tab:orange")
        bars = ax.bar(labels, vals, yerr=errs, capsize=5, color=colors, alpha=0.85)
        ax.set_title(metric, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}" if "Err" in metric else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.suptitle("Version 2 Obstacle-Enabled Benchmark (Separate From Obstacle-Free Results)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_V2 / "v2_obstacles_comparison.png", dpi=180)
    plt.close(fig)


def plot_v2_generalisation() -> None:
    ppo_path = RESULTS_V2 / "v2_generalisation_ppo.csv"
    sac_path = RESULTS_V2 / "v2_generalisation_sac.csv"
    if not ppo_path.exists() and not sac_path.exists():
        return

    ppo_rows = {str(r["suite"]): r for r in load_csv_rows(ppo_path)} if ppo_path.exists() else {}
    sac_rows = {str(r["suite"]): r for r in load_csv_rows(sac_path)} if sac_path.exists() else {}
    suites = [
        ("in_distribution", "In-Dist\n(0.5 kg)"),
        ("ood_workspace", "OOD\nWorkspace"),
        ("ood_orientation", "OOD\nOrient."),
        ("ood_start", "OOD\nStart"),
        ("payload_0.0kg", "Payload\n0.0 kg"),
        ("payload_1.0kg", "Payload\n1.0 kg"),
        ("high_friction_inertia", "1.3x Inert.\n1.5x Fric."),
    ]
    suites = [(k, lbl) for k, lbl in suites if k in ppo_rows or k in sac_rows]
    if not suites:
        return

    x = np.arange(len(suites))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))

    for ax, key, title, scale in [
        (axes[0], "combined_success_rate", "Combined Pose Success (%)", 100.0),
        (axes[1], "mean_final_pos_err_m", "Mean Final Position Error (m)", 1.0),
        (axes[2], "mean_final_rot_err_rad", "Mean Final Orientation Error (rad)", 1.0),
    ]:
        if ppo_rows:
            vals = [scale * float(ppo_rows[k][key]) for k, _ in suites]
            ax.bar(x - (width / 2 if sac_rows else 0.0), vals, width, label="V2 PPO", color="tab:blue", alpha=0.85)
        if sac_rows:
            vals = [scale * float(sac_rows[k][key]) for k, _ in suites]
            ax.bar(x + (width / 2 if ppo_rows else 0.0), vals, width, label="V2 SAC", color="tab:orange", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in suites], fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Version 2 Out-of-Distribution Generalisation (Unseen Targets, Orientations & Payloads)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_V2 / "v2_generalisation_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    ppo_hist = collect_v2_histories("PPO", prefix="v2")
    sac_hist = collect_v2_histories("SAC", prefix="v2")
    ppo_evals = collect_v2_evals("PPO", prefix="v2")
    sac_evals = collect_v2_evals("SAC", prefix="v2")
    ppo_obs = collect_v2_evals("PPO", prefix="v2_obs")
    sac_obs = collect_v2_evals("SAC", prefix="v2_obs")

    if ppo_hist or sac_hist:
        plot_v2_training(ppo_hist, sac_hist)
    if ppo_evals or sac_evals:
        plot_v2_comparison(ppo_evals, sac_evals)
        plot_v2_smoothness_and_torque(ppo_evals, sac_evals)
    if ppo_obs or sac_obs:
        plot_v2_obstacles(ppo_obs, sac_obs)
    plot_v2_generalisation()
    print("Generated all V2 plots in results/v2/")


if __name__ == "__main__":
    main()
