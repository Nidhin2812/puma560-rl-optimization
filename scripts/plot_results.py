"""Generate multi-seed training curves, distributions, and PPO vs SAC comparison plots."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_csv_rows(path: Path) -> list[dict[str, float | bool | str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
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


def collect_histories(algo: str) -> dict[int, list[dict]]:
    histories: dict[int, list[dict]] = {}
    for p in sorted(RESULTS_DIR.glob(f"history_{algo.lower()}_seed*.csv")):
        seed_str = p.stem.split("seed")[-1]
        if seed_str.isdigit():
            histories[int(seed_str)] = load_csv_rows(p)
    return histories


def collect_evals(algo: str) -> dict[int, list[dict]]:
    evals: dict[int, list[dict]] = {}
    for p in sorted(RESULTS_DIR.glob(f"eval_{algo.lower()}_seed*.csv")):
        seed_str = p.stem.split("seed")[-1]
        if seed_str.isdigit():
            evals[int(seed_str)] = load_csv_rows(p)
    return evals


def plot_training_curves(ppo_hist: dict[int, list[dict]], sac_hist: dict[int, list[dict]]) -> None:
    for metric, ylabel, title, filename, is_pct in [
        (
            "mean_return",
            "Evaluation Return",
            "Training Evaluation Return vs Timesteps",
            "training_reward_vs_timesteps.png",
            False,
        ),
        (
            "success_rate",
            "Success Rate (%)",
            "Evaluation Success Rate vs Timesteps",
            "success_rate_vs_timesteps.png",
            True,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for algo, hist_map, color in [("PPO", ppo_hist, "tab:blue"), ("SAC", sac_hist, "tab:orange")]:
            if not hist_map:
                continue
            # Align on common timesteps across seeds
            all_steps = sorted({int(r["timesteps"]) for rows in hist_map.values() for r in rows})
            # Filter to steps present in all seeds for clean mean +/- std
            common_steps = [
                s for s in all_steps if all(any(int(r["timesteps"]) == s for r in rows) for rows in hist_map.values())
            ]
            if not common_steps:
                common_steps = all_steps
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
            x = np.asarray(valid_steps)
            m = np.asarray(means)
            sd = np.asarray(stds)
            ax.plot(x, m, marker="o", ms=4, lw=2.0, color=color, label=f"{algo} (n={len(hist_map)} seeds)")
            if len(hist_map) > 1:
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18)

        if is_pct:
            ax.axhline(80.0, color="tab:green", ls="--", lw=1.2, label="80% Target")
            ax.set_ylim(-5, 105)
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / filename, dpi=180)
        plt.close(fig)


def plot_distance_distribution(ppo_evals: dict[int, list[dict]], sac_evals: dict[int, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ppo_dists = [float(r["final_distance_m"]) for rows in ppo_evals.values() for r in rows]
    sac_dists = [float(r["final_distance_m"]) for rows in sac_evals.values() for r in rows]
    bins = np.linspace(0.0, max(max(ppo_dists or [0.1]), max(sac_dists or [0.1]), 0.12), 30)
    if ppo_dists:
        ax.hist(ppo_dists, bins=bins, alpha=0.55, color="tab:blue", label=f"PPO (mean={np.mean(ppo_dists):.4f} m)")
    if sac_dists:
        ax.hist(sac_dists, bins=bins, alpha=0.55, color="tab:orange", label=f"SAC (mean={np.mean(sac_dists):.4f} m)")
    ax.axvline(0.035, color="tab:green", ls="--", lw=1.8, label="Success Threshold (0.035 m)")
    ax.set_xlabel("Final End-Effector Distance to Target (m)")
    ax.set_ylabel("Episode Count")
    ax.set_title("Final End-Effector Distance Distribution (100 Independent Episodes / Seed)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "final_distance_distribution.png", dpi=180)
    plt.close(fig)


def plot_ppo_vs_sac_comparison(ppo_evals: dict[int, list[dict]], sac_evals: dict[int, list[dict]]) -> None:
    def summarize(eval_map: dict[int, list[dict]]) -> dict[str, tuple[float, float]]:
        seed_succ, seed_dist, seed_ret, seed_len = [], [], [], []
        for rows in eval_map.values():
            seed_succ.append(100.0 * np.mean([float(r["success"]) for r in rows]))
            seed_dist.append(np.mean([float(r["final_distance_m"]) for r in rows]))
            seed_ret.append(np.mean([float(r["return"]) for r in rows]))
            seed_len.append(np.mean([float(r["steps"]) for r in rows]))
        return {
            "Success Rate (%)": (float(np.mean(seed_succ)), float(np.std(seed_succ))),
            "Mean Final Dist (m)": (float(np.mean(seed_dist)), float(np.std(seed_dist))),
            "Mean Return": (float(np.mean(seed_ret)), float(np.std(seed_ret))),
            "Mean Steps": (float(np.mean(seed_len)), float(np.std(seed_len))),
        }

    ppo_s = summarize(ppo_evals) if ppo_evals else {}
    sac_s = summarize(sac_evals) if sac_evals else {}

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    metrics = ["Success Rate (%)", "Mean Final Dist (m)", "Mean Return", "Mean Steps"]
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
        ax.set_title(metric)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}" if "Dist" in metric else f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.suptitle("PPO vs SAC Multi-Seed Performance Comparison (100 Eval Episodes / Seed)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ppo_vs_sac_comparison.png", dpi=180)
    plt.close(fig)


def plot_smoothness_and_efficiency(ppo_evals: dict[int, list[dict]], sac_evals: dict[int, list[dict]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    data_eff, labels_eff, data_sm, labels_sm = [], [], [], []
    for name, eval_map in [("PPO", ppo_evals), ("SAC", sac_evals)]:
        if not eval_map:
            continue
        effs = [float(r["path_efficiency"]) for rows in eval_map.values() for r in rows]
        sms = [float(r["mean_smoothness_cost"]) for rows in eval_map.values() for r in rows]
        data_eff.append(effs)
        labels_eff.append(name)
        data_sm.append(sms)
        labels_sm.append(name)

    if data_eff:
        ax1.boxplot(data_eff, tick_labels=labels_eff, showfliers=False)
        ax1.set_title("Trajectory Path Efficiency (Higher = Straighter)")
        ax1.set_ylabel("Straight-Line / Path Length")
        ax1.set_ylim(0.0, 1.05)
        ax1.grid(True, axis="y", alpha=0.3)

    if data_sm:
        ax2.boxplot(data_sm, tick_labels=labels_sm, showfliers=False)
        ax2.set_title("Joint Movement Smoothness Cost (Lower = Smoother)")
        ax2.set_ylabel("Mean Squared Action Delta")
        ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "smoothness_and_efficiency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    ppo_hist = collect_histories("PPO")
    sac_hist = collect_histories("SAC")
    ppo_evals = collect_evals("PPO")
    sac_evals = collect_evals("SAC")

    if ppo_hist or sac_hist:
        plot_training_curves(ppo_hist, sac_hist)
    if ppo_evals or sac_evals:
        plot_distance_distribution(ppo_evals, sac_evals)
        plot_ppo_vs_sac_comparison(ppo_evals, sac_evals)
        plot_smoothness_and_efficiency(ppo_evals, sac_evals)
    print("Generated all comparison and distribution plots in results/")


if __name__ == "__main__":
    main()
