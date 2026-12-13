"""Plot control-mode, spatial-obstacle, and domain-randomisation coupled-dynamics comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "results" / "v2" / "v2_2_experiments"


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    specs = [
        ("Direct\n(Coupled)", EXP_DIR / "eval_ppo_direct_coupled.csv", "tab:red"),
        ("PD\n(Coupled)", EXP_DIR / "eval_ppo_pd_coupled.csv", "tab:blue"),
        ("PD + DR\n(Coupled)", EXP_DIR / "eval_ppo_dr_coupled.csv", "tab:green"),
        ("PD + Spatial\n(Obstacles)", EXP_DIR / "eval_ppo_obs_spatial.csv", "tab:orange"),
    ]
    loaded = [(lbl, load_rows(p), col) for lbl, p, col in specs if p.exists()]
    if not loaded:
        print("No v2_2_experiments evaluation CSVs found.")
        return

    labels = [x[0] for x in loaded]
    colors = [x[2] for x in loaded]
    pos_err = [np.mean([float(r["final_pos_error_m"]) for r in rows]) for _, rows, _ in loaded]
    rot_err = [np.mean([float(r["final_rot_error_rad"]) for r in rows]) for _, rows, _ in loaded]
    lim_viol = [np.mean([float(r["limit_violation_rad"]) for r in rows]) for _, rows, _ in loaded]
    col_rate = [100.0 * np.mean([r["collided"] == "True" for r in rows]) for _, rows, _ in loaded]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.5))
    panels = [
        ("Mean Final Pos Err (m)", pos_err, ".3f"),
        ("Mean Final Rot Err (rad)", rot_err, ".3f"),
        ("Mean Limit Violation (rad)", lim_viol, ".4f"),
        ("Collision Rate (%)", col_rate, ".1f"),
    ]
    for ax, (title, vals, fmt) in zip(axes, panels, strict=True):
        bars = ax.bar(labels, vals, color=colors, alpha=0.85)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                format(v, fmt),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle(
        "Version 2.2 Coupled Rigid-Body Dynamics: Control Mode & Robustness Comparison (PPO 60k, 100 Eval Episodes)",
        fontsize=11.5,
    )
    fig.tight_layout()
    out_path = ROOT / "results" / "v2" / "v2_control_mode_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
