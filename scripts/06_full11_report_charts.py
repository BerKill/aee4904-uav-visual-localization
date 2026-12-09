"""
Step 6: Generate Full 11-Region Benchmark Comparison Figures.

Creates:
  1. `results/full11/figures/01_all11_median_error.png`
     Grouped bar chart comparing SIFT, ORB, LightGlue (Single-Frame), and
     LightGlue (Bayesian History KF) across all 11 UAV-VisLoc regions
     (highlighting completely unseen Regions 06 & 07).
  2. `results/full11/figures/02_bayesian_kf_p90_reduction.png`
     Log-scale P90 error comparison showing how Bayesian NN + Kalman Fusion
     crushes worst-case localization spikes across regions.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

REGION_LABELS = {
    "01": "01 Changjiang-20",
    "02": "02 Changjiang-23",
    "03": "03 Taizhou-1",
    "04": "04 Taizhou-6",
    "05": "05 Yunnan",
    "06": "06 Zhuxi* (Unseen)",
    "07": "07 Donghuayuan* (Unseen)",
    "08": "08 Huzhou-3A",
    "09": "09 Huzhou-3B",
    "10": "10 Huailai",
    "11": "11 Shandan",
}


def main() -> None:
    res_dir = ROOT / "results" / "full11"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((res_dir / "evaluation_summary.json").read_text())
    regions = [f"{i:02d}" for i in range(1, 12)]
    labels = [REGION_LABELS[r] for r in regions]
    x = np.arange(len(regions))

    sift_kf = [summary[f"{r}_sift_history_kf"]["median_err_m"] for r in regions]
    orb_kf = [summary[f"{r}_orb_history_kf"]["median_err_m"] for r in regions]
    lg_sf = [summary[f"{r}_lightglue_single_frame"]["median_err_m"] for r in regions]
    lg_kf = [summary[f"{r}_lightglue_history_kf"]["median_err_m"] for r in regions]

    # 1. Median Error across all 11 regions (log scale)
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=160)
    w = 0.2
    ax.bar(x - 1.5 * w, sift_kf, w, label="SIFT + Bayesian KF", color="#94a3b8")
    ax.bar(x - 0.5 * w, orb_kf, w, label="ORB + Bayesian KF", color="#cbd5e1")
    ax.bar(x + 0.5 * w, lg_sf, w, label="DISK+LightGlue (Single-Frame)", color="#f43f5e", alpha=0.85)
    ax.bar(x + 1.5 * w, lg_kf, w, label="DISK+LightGlue + Bayesian KF (Ours)", color="#16a34a")
    ax.set_yscale("log")
    ax.set_ylabel("Median Localization Error (meters, log scale)")
    ax.set_title("Full 11-Region UAV-VisLoc Benchmark — Heading-Free Localization (* = 100% Unseen Region)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_all11_median_error.png")
    plt.close(fig)

    # 2. P90 Error Reduction on LightGlue (Single-Frame vs Bayesian History KF)
    p90_sf = [summary[f"{r}_lightglue_single_frame"]["p90_err_m"] for r in regions]
    p90_kf = [summary[f"{r}_lightglue_history_kf"]["p90_err_m"] for r in regions]
    fig, ax = plt.subplots(figsize=(12.5, 5.0), dpi=160)
    w2 = 0.36
    ax.bar(x - w2 / 2, p90_sf, w2, label="Single-Frame (No Memory)", color="#f43f5e", alpha=0.85)
    ax.bar(x + w2 / 2, p90_kf, w2, label="Bayesian NN + Kalman Fusion (Ours)", color="#16a34a")
    ax.set_yscale("log")
    ax.set_ylabel("90th-Percentile (P90) Error (meters, log scale)")
    ax.set_title("Worst-Case Spike Reduction (P90 Error): Single-Frame vs. Bayesian NN + Kalman Fusion")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "02_bayesian_kf_p90_reduction.png")
    plt.close(fig)

    print(f"[DONE] Saved 11-region comparison charts to {fig_dir}")


if __name__ == "__main__":
    main()
