"""
Step 3: Diverse Flight & Imaging Condition Stress Tests.

Evaluates how each matcher (SIFT, ORB, LightGlue) performs when onboard UAV
imagery is degraded by:
  - Extra arbitrary rotation (0, 45, 90, 180 deg)
  - Scale / altitude change (0.75x, 1.0x, 1.3x)
  - Atmospheric haze / fog (0.0, 0.25, 0.50)
  - Illumination / brightness shift (0.6x, 1.0x, 1.4x)
  - Motion blur (kernel 0, 5, 9)

Saves results to `results/stress_test_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.augmentations import apply_condition
from src.feature_matchers import create_matcher
from src.geo_utils import haversine_m
from src.map_tiler import load_region, load_uav_rgb, split_sequence_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Run imaging/flight condition stress tests.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--region", type=str, default="01")
    parser.add_argument("--matchers", nargs="+", default=["sift", "orb", "lightglue"])
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/stress_test_results.json")
    args = parser.parse_args()

    with open(ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(args.dataset_root or cfg["data"]["dataset_root"])
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root

    rmap, samples = load_region(
        dataset_root,
        args.region,
        tile_size_px=cfg["data"]["tile_size_px"],
        tile_stride_px=cfg["data"]["tile_stride_px"],
        sat_max_side_px=cfg["data"].get("sat_max_side_px", 9000),
    )
    _, _, test_samples = split_sequence_samples(
        samples,
        val_fraction=cfg["data"]["val_fraction"],
        test_fraction=cfg["data"]["test_fraction"],
    )
    test_samples = test_samples[: args.max_samples]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preload (uav_rgb, positive_sat_rgb, sample)
    pairs = []
    for s in test_samples:
        uav_rgb = load_uav_rgb(s.image_path, max_side=cfg["data"].get("uav_max_side_px", 640))
        sat_rgb = rmap.get_tile_image(s.positive_tile_id)
        tile = rmap.tile_by_id[s.positive_tile_id]
        pairs.append((s, uav_rgb, sat_rgb, tile))

    st_cfg = cfg["stress_tests"]
    conditions = {
        "rotation_deg": [{"rotation_deg": v} for v in st_cfg["rotations_deg"]],
        "scale": [{"scale": v} for v in st_cfg["scales"]],
        "haze": [{"haze": v} for v in st_cfg["haze_levels"]],
        "brightness": [{"brightness": v} for v in st_cfg["brightness_factors"]],
        "blur_kernel": [{"blur_kernel": v} for v in st_cfg["blur_kernels"]],
    }

    results: Dict[str, dict] = {}
    for mname in args.matchers:
        matcher = create_matcher(
            mname,
            device=device,
            max_keypoints=cfg["matching"]["max_keypoints"],
            ratio_threshold=cfg["matching"]["ratio_threshold"],
            ransac_thresh_px=cfg["matching"]["ransac_reproj_thresh_px"],
            min_inliers=cfg["matching"]["min_inliers"],
            check_4_rotations=cfg["matching"]["check_4_rotations_for_lightglue"],
        )
        results[mname] = {}
        print(f"\n=== Stress Testing Matcher: {mname.upper()} ===")
        for axis, specs in conditions.items():
            results[mname][axis] = []
            for spec in specs:
                val = list(spec.values())[0]
                errs_m: List[float] = []
                success_cnt = 0
                for s, uav_rgb, sat_rgb, tile in pairs:
                    degraded = apply_condition(uav_rgb, **spec)
                    res = matcher.match(degraded, sat_rgb)
                    if res.success and res.pred_tile_col is not None:
                        success_cnt += 1
                        lat, lon = rmap.geo_ref.pixel_to_latlon(
                            tile.col0 + res.pred_tile_col, tile.row0 + res.pred_tile_row
                        )
                        errs_m.append(haversine_m(s.lat, s.lon, lat, lon))
                succ_rate = success_cnt / max(1, len(pairs))
                med_err = float(np.median(errs_m)) if errs_m else float("nan")
                results[mname][axis].append(
                    {"value": val, "success_rate": succ_rate, "median_err_m": med_err}
                )
                print(f"  {axis}={val:<5} -> success={succ_rate*100:5.1f}% | med_err={med_err:5.1f} m")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved stress test results to {out_path}")


if __name__ == "__main__":
    main()
