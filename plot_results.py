"""
Plot and compare eval.csv training curves for dog-run experiments.
Includes KAN variants vs. the official TD-MPC2 baseline.

Usage:
    python plot_results.py
    python plot_results.py --save          # save to results_comparison.png
    python plot_results.py --smooth 5      # set smoothing window (default: 3)
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")  # headless / no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
BASE = "/workspace/deeplearning/tdmpc2"

EXPERIMENTS = [
    # (label, csv_path, seed_col)
    # seed_col=None means the file has no seed column (single-run eval.csv)
    {
        "label": "PI+KAN dim64 norm (seed 50)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/50/PI_kan_dim_64_normalized/eval.csv",
        "seed_col": None,
        "color": "#e74c3c",
        "linestyle": "-",
    },
    {
        "label": "PI+KAN dim64 norm (seed 1)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/1/PI_kan_dim_64_normalized/eval.csv",
        "seed_col": None,
        "color": "#e67e22",
        "linestyle": "--",
    },
    {
        "label": "PI+Reward+Q KAN dim64 norm (seed 1)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/1/PI_Reward_Q_kan_dim_64_normalized/eval.csv",
        "seed_col": None,
        "color": "#9b59b6",
        "linestyle": "-.",
    },
    {
        "label": "PI+Reward KAN dim128 norm (seed 1)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/1/PI_Reward_kan_dim_128_normalized/eval.csv",
        "seed_col": None,
        "color": "#1abc9c",
        "linestyle": ":",
    },
    {
        "label": "Default MLP (seed 50, buf 10k)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/50/default_buf_10000/eval.csv",
        "seed_col": None,
        "color": "#3498db",
        "linestyle": "--",
    },
    {
        "label": "PI+KAN dim64 (seed 100)",
        "path": f"{BASE}/tdmpc2/logs/dog-run/100/pi_kan_dim_64/eval.csv",
        "seed_col": None,
        "color": "#f39c12",
        "linestyle": "-.",
    },
]

# Official TD-MPC2 multi-seed baseline (results/tdmpc2/dog-run.csv)
BASELINE = {
    "label": "TD-MPC2 official baseline (multi-seed mean±std)",
    "path": f"{BASE}/results/tdmpc2/dog-run.csv",
    "color": "#2c3e50",
    "linestyle": "-",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Simple uniform moving-average smoothing."""
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def load_single_run(path: str) -> pd.DataFrame:
    """Load an eval.csv that has columns: step, episode_reward."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"episode_reward": "reward"})
    df["step"] = df["step"].astype(float)
    return df.sort_values("step").reset_index(drop=True)


def load_baseline(path: str) -> dict:
    """
    Load the official results CSV (step, reward, seed).
    Returns mean and std across seeds per step.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["step"] = df["step"].astype(float)
    grouped = df.groupby("step")["reward"]
    mean = grouped.mean().reset_index().rename(columns={"reward": "mean"})
    std = grouped.std(ddof=1).fillna(0).reset_index().rename(columns={"reward": "std"})
    merged = mean.merge(std, on="step").sort_values("step")
    return merged


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------
def plot(smooth_window: int = 3, save: bool = False, out: str = "results_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    fig.suptitle("dog-run  ·  Episode Reward vs. Training Steps", fontsize=14, fontweight="bold")

    for ax_idx, ax in enumerate(axes):
        # ------------------------------------------------------------------
        # Official baseline (mean ± std shaded)
        # ------------------------------------------------------------------
        bl = load_baseline(BASELINE["path"])
        x_bl = bl["step"].values
        y_mean = smooth(bl["mean"].values, smooth_window)
        y_std = smooth(bl["std"].values, smooth_window)

        ax.plot(
            x_bl, y_mean,
            color=BASELINE["color"],
            linestyle=BASELINE["linestyle"],
            linewidth=2.5,
            label=BASELINE["label"],
            zorder=5,
        )
        ax.fill_between(
            x_bl,
            y_mean - y_std,
            y_mean + y_std,
            color=BASELINE["color"],
            alpha=0.15,
            zorder=4,
        )

        # ------------------------------------------------------------------
        # Colleague's experiments
        # ------------------------------------------------------------------
        for exp in EXPERIMENTS:
            if not os.path.exists(exp["path"]):
                print(f"[warn] missing: {exp['path']}")
                continue
            df = load_single_run(exp["path"])
            if len(df) < 2:
                print(f"[skip] too short ({len(df)} rows): {exp['label']}")
                continue

            x = df["step"].values
            y = smooth(df["reward"].values, smooth_window)

            ax.plot(
                x, y,
                color=exp["color"],
                linestyle=exp["linestyle"],
                linewidth=1.8,
                label=exp["label"],
                zorder=6,
            )
            ax.scatter(x[-1], y[-1], color=exp["color"], s=40, zorder=7)

        # ------------------------------------------------------------------
        # Axis formatting
        # ------------------------------------------------------------------
        if ax_idx == 0:
            ax.set_xlim(0, 1.05e6)
            ax.set_title("First 1M Steps (early training)", fontsize=11)
        else:
            ax.set_title("Full range", fontsize=11)

        ax.set_xlabel("Environment Steps", fontsize=11)
        ax.set_ylabel("Episode Reward", fontsize=11)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e6:.1f}M"))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared legend below both axes
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, -0.12),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])

    if save:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved to {out}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot dog-run experiment comparison")
    parser.add_argument("--smooth", type=int, default=3, help="Smoothing window size (default: 3)")
    parser.add_argument("--save", action="store_true", help="Save figure instead of displaying")
    parser.add_argument("--out", type=str, default="results_comparison.png", help="Output filename")
    args = parser.parse_args()

    plot(smooth_window=args.smooth, save=args.save, out=args.out)
