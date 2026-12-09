"""
Step 4: Generate Report-Ready Figures & Trajectory Visualizations.

Creates:
  1. `results/figures/01_transfer_learning_recall.png` — Zero-Shot vs. Transfer-Learned Recall@K
  2. `results/figures/02_error_cdf.png`                — Localization Error CDF (Single-Frame vs. History KF)
  3. `results/figures/03_trajectory_comparison.png`    — Ground Truth vs. Single-Frame vs. Kalman Trajectory
  4. `results/figures/04_stress_tests.png`             — Robustness across Rotation, Scale, Haze, Brightness, Blur
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def plot_transfer_learning(history_path: Path, fig_dir: Path) -> None:
    if not history_path.exists():
        return
    with open(history_path, "r") as f:
        hist = json.load(f)

    zs = hist["zero_shot"]
    epochs = hist["epochs"]
    best_ep = max(epochs, key=lambda e: (e["recall@5"], e["recall@1"])) if epochs else zs

    metrics = ["recall@1", "recall@5", "recall@10"]
    labels = ["Recall@1", "Recall@5", "Recall@10"]
    zs_vals = [zs[m] * 100.0 for m in metrics]
    tl_vals = [best_ep[m] * 100.0 for m in metrics]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    b1 = ax.bar(x - w / 2, zs_vals, w, label="Zero-Shot (Pretrained)", color="#64748b")
    b2 = ax.bar(x + w / 2, tl_vals, w, label="Transfer-Learned (Fine-Tuned)", color="#2563eb")
    ax.set_ylabel("Retrieval Accuracy (%)")
    ax.set_title(f"Stage 1 Coarse Retrieval: Zero-Shot vs. Transfer Learning\n({hist.get('backbone', '')})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_transfer_learning_recall.png")
    plt.close(fig)


def plot_error_cdf_and_trajectory(results_dir: Path, fig_dir: Path, region: str = "01") -> None:
    csvs = sorted(results_dir.glob(f"eval_{region}_*.csv"))
    if not csvs:
        return

    # 1. CDF Plot
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for p in csvs:
        df = pd.read_csv(p)
        errs = np.sort(df["error_m"].to_numpy())
        cdf = np.arange(1, len(errs) + 1) / len(errs) * 100.0
        label = p.stem.replace(f"eval_{region}_", "")
        ls = "-" if "history_kf" in label else "--"
        ax.plot(errs, cdf, linestyle=ls, linewidth=2.0, label=f"{label} (med={np.median(errs):.1f}m)")
    ax.set_xlabel("Localization Error (meters)")
    ax.set_ylabel("Cumulative Percentage of Frames (%)")
    ax.set_title(f"Localization Error CDF — Region {region} (Single-Frame vs. History Kalman Filter)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_error_cdf.png")
    plt.close(fig)

    # 2. Trajectory Plot (pick lightglue if present, else sift)
    chosen = None
    for m in ("lightglue", "sift", "orb"):
        sf = results_dir / f"eval_{region}_{m}_single_frame.csv"
        kf = results_dir / f"eval_{region}_{m}_history_kf.csv"
        if sf.exists() and kf.exists():
            chosen = (m, sf, kf)
            break

    if chosen is not None:
        mname, sf_path, kf_path = chosen
        df_sf = pd.read_csv(sf_path)
        df_kf = pd.read_csv(kf_path)
        x0, y0 = df_sf["gt_x_m"].iloc[0], df_sf["gt_y_m"].iloc[0]

        fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=150)
        ax.plot(df_sf["gt_x_m"] - x0, df_sf["gt_y_m"] - y0, "k-", linewidth=2.5, label="Ground Truth Path")
        ax.plot(
            df_sf["pred_x_m"] - x0,
            df_sf["pred_y_m"] - y0,
            "r--o",
            markersize=3.5,
            alpha=0.65,
            label="Single-Frame (No Memory)",
        )
        ax.plot(
            df_kf["pred_x_m"] - x0,
            df_kf["pred_y_m"] - y0,
            color="#16a34a",
            marker="s",
            markersize=3.5,
            linewidth=2.0,
            label="History-Aware (Kalman Filter)",
        )
        ax.set_xlabel("Relative Easting (m)")
        ax.set_ylabel("Relative Northing (m)")
        ax.set_title(f"UAV Flight Trajectory — Region {region} ({mname.upper()})")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "03_trajectory_comparison.png")
        plt.close(fig)


def plot_stress_tests(stress_path: Path, fig_dir: Path) -> None:
    if not stress_path.exists():
        return
    with open(stress_path, "r") as f:
        data = json.load(f)

    matchers = list(data.keys())
    if not matchers:
        return
    axes_names = list(data[matchers[0]].keys())
    fig, axs = plt.subplots(1, len(axes_names), figsize=(3.6 * len(axes_names), 4.0), dpi=150, sharey=True)
    if len(axes_names) == 1:
        axs = [axs]

    for ax, axis_name in zip(axs, axes_names):
        for mname in matchers:
            pts = data[mname][axis_name]
            xs = [p["value"] for p in pts]
            ys = [p["success_rate"] * 100.0 for p in pts]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=mname.upper())
        ax.set_title(axis_name.replace("_", " ").title())
        ax.set_ylim(-5, 108)
        ax.grid(True, alpha=0.3)
    axs[0].set_ylabel("Fine Match Success Rate (%)")
    axs[-1].legend(fontsize=8)
    fig.suptitle("Robustness Under Diverse Flight & Imaging Conditions", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "04_stress_tests.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report figures.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--retrieval-history", type=str, default="runs/retrieval/history.json")
    parser.add_argument("--region", type=str, default="01")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hist_path = Path(args.retrieval_history)
    if not hist_path.is_absolute():
        hist_path = ROOT / hist_path

    plot_transfer_learning(hist_path, fig_dir)
    plot_error_cdf_and_trajectory(results_dir, fig_dir, region=args.region)
    plot_stress_tests(results_dir / "stress_test_results.json", fig_dir)
    print(f"[DONE] Figures saved in {fig_dir}")


if __name__ == "__main__":
    main()
