"""
Step 2: End-to-End Coarse-to-Fine Sequential Evaluation.

Evaluates the complete localization pipeline on the test flight trajectory:
  - Stage 1: Heading-Free Coarse Geo-Retrieval (Zero-Shot or Transfer-Learned)
  - Stage 2: Fine Feature Matching (SIFT, ORB, or Pretrained DISK+LightGlue) + RANSAC
  - Stage 3: Historical Position Memory (2D Constant-Velocity Kalman Filter)

Directly compares:
  (A) Single-Frame Localization (no memory of previous positions)
  (B) History-Aware Localization (Kalman Spatial Prior + Mahalanobis Outlier Gating)

Saves per-frame predictions to `results/eval_<matcher>_<mode>.csv` and summary
metrics to `results/summary_<matcher>.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_matchers import MatchResult, create_matcher
from src.geo_utils import haversine_m
from src.map_tiler import RegionMap, UAVSample, load_region, load_uav_rgb, split_sequence_samples
from src.retrieval_model import CrossViewRetriever, SatelliteTileIndex, build_eval_transform
from src.temporal_filter import TemporalPositionFilter


def run_sequence_localization(
    samples: List[UAVSample],
    region_map: RegionMap,
    tile_index: SatelliteTileIndex,
    retriever: CrossViewRetriever,
    eval_tf,
    matcher,
    device: torch.device,
    cfg: dict,
    use_temporal_memory: bool = True,
    save_best_match_viz: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run sequential localization over one contiguous UAV flight trajectory."""
    kf = TemporalPositionFilter(
        dt_sec=cfg["temporal_filter"]["dt_sec"],
        process_noise_accel=max(35.0, cfg["temporal_filter"]["process_noise_accel"]),
        meas_noise_m=cfg["temporal_filter"]["meas_noise_m"],
        mahalanobis_gate=cfg["temporal_filter"]["mahalanobis_gate"],
        max_missed_frames=8,
        base_prior_sigma_m=cfg["temporal_filter"]["spatial_prior_sigma_m"],
        max_jump_m=420.0,
    )

    top_k = cfg["retrieval"]["top_k"]
    multi_angle = cfg["retrieval"]["multi_angle_eval"]
    prior_weight = cfg["temporal_filter"]["spatial_prior_weight"]

    rows = []
    saved_viz = False

    for s in samples:
        t0 = time.perf_counter()
        uav_rgb = load_uav_rgb(s.image_path, max_side=cfg["data"].get("uav_max_side_px", 640))

        # Stage 3 (Predict): Get motion-predicted position from historical memory
        prior_utm, prior_sigma = kf.predict() if use_temporal_memory else (None, float("inf"))

        # Stage 1 (Coarse Retrieval): Find Top-K candidate satellite tiles via Bayesian NN x Kalman fusion
        q_emb = retriever.encode_numpy(uav_rgb, eval_tf, device, multi_angle=multi_angle)
        tf_cfg = cfg["temporal_filter"]
        candidates = tile_index.retrieve(
            q_emb,
            top_k=top_k,
            prior_utm=prior_utm if use_temporal_memory else None,
            prior_sigma_m=prior_sigma if np.isfinite(prior_sigma) else tf_cfg["spatial_prior_sigma_m"],
            prior_weight=prior_weight if use_temporal_memory else 0.0,
            bayesian_fusion=tf_cfg.get("bayesian_fusion", True) if use_temporal_memory else False,
            visual_softmax_temp=tf_cfg.get("visual_softmax_temp", 0.05),
            prior_uniform_floor=tf_cfg.get("prior_uniform_floor", 0.02),
        )

        # Stage 2 (Fine Feature Matching): Match UAV image against Top-K tiles.
        # When Historical Memory is active, rank valid RANSAC candidates by JOINT score
        # (inlier confidence + consistency with Kalman prediction), so if candidate #1 is
        # a distant false-positive spike, candidate #2/#3 near the Kalman prediction wins!
        best_res = MatchResult(success=False, num_raw_matches=0, num_inliers=0)
        best_tile_id = candidates[0][0]
        best_joint_score = -float("inf")
        raw_meas_utm: Optional[Tuple[float, float]] = None

        for tile_id, _, _ in candidates:
            tile_rgb = region_map.get_tile_image(tile_id)
            res = matcher.match(uav_rgb, tile_rgb)
            if not (res.success and res.pred_tile_col is not None):
                continue

            tile = region_map.tile_by_id[tile_id]
            cand_utm = region_map.geo_ref.pixel_to_utm(
                tile.col0 + res.pred_tile_col, tile.row0 + res.pred_tile_row
            )

            if use_temporal_memory and prior_utm is not None:
                d_mahal = kf.mahalanobis_distance(cand_utm)
                joint_score = float(np.log1p(res.num_inliers)) - 0.5 * min(d_mahal * d_mahal, 25.0)
            else:
                d_mahal = 0.0
                joint_score = float(res.num_inliers)

            if joint_score > best_joint_score:
                best_joint_score = joint_score
                best_res = res
                best_tile_id = tile_id
                raw_meas_utm = cand_utm
                # Early-stop only if match is both strong AND consistent with Kalman prior
                if res.num_inliers >= 60 and d_mahal <= 2.5:
                    break

        if best_res.success and raw_meas_utm is not None:
            # Save one clean side-by-side feature match figure for the report
            if save_best_match_viz is not None and not saved_viz and best_res.pts_uav is not None:
                _save_match_overlay(uav_rgb, region_map.get_tile_image(best_tile_id), best_res, save_best_match_viz)
                saved_viz = True

        # Stage 3 (Update): Fuse into Historical Position Memory (or use raw single-frame)
        if use_temporal_memory:
            # Higher inlier count -> tighter measurement noise; require >= 35 inliers
            # for global re-initialization after a lost-track blackout!
            conf_scale = 1.0 if best_res.num_inliers >= 30 else 2.5
            kf_out = kf.update(
                raw_meas_utm,
                meas_confidence_scale=conf_scale,
                allow_reinit=(best_res.num_inliers >= 35),
            )
            if kf_out is not None:
                pred_x_m, pred_y_m = kf_out.x_m, kf_out.y_m
                accepted = kf_out.measurement_accepted
            else:
                # Fallback to top-1 coarse tile center if never initialized yet
                t_fb = region_map.tile_by_id[candidates[0][0]]
                pred_x_m, pred_y_m = t_fb.center_x_m, t_fb.center_y_m
                accepted = False
        else:
            if raw_meas_utm is not None:
                pred_x_m, pred_y_m = raw_meas_utm
                accepted = True
            else:
                t_fb = region_map.tile_by_id[candidates[0][0]]
                pred_x_m, pred_y_m = t_fb.center_x_m, t_fb.center_y_m
                accepted = False

        pred_lat, pred_lon = region_map.geo_ref.utm_to_latlon(pred_x_m, pred_y_m)
        err_m = haversine_m(s.lat, s.lon, pred_lat, pred_lon)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        rows.append(
            {
                "sample_id": s.sample_id,
                "frame_idx": s.frame_idx,
                "gt_lat": s.lat,
                "gt_lon": s.lon,
                "gt_x_m": s.x_m,
                "gt_y_m": s.y_m,
                "pred_lat": pred_lat,
                "pred_lon": pred_lon,
                "pred_x_m": pred_x_m,
                "pred_y_m": pred_y_m,
                "error_m": err_m,
                "fine_match_ok": best_res.success,
                "num_inliers": best_res.num_inliers,
                "kf_accepted": accepted,
                "runtime_ms": elapsed_ms,
            }
        )

    df = pd.DataFrame(rows)
    errs = df["error_m"].to_numpy()
    summary = {
        "num_frames": int(len(df)),
        "median_err_m": float(np.median(errs)),
        "mean_err_m": float(np.mean(errs)),
        "p90_err_m": float(np.percentile(errs, 90)),
        "acc_under_10m": float(np.mean(errs < 10.0)),
        "acc_under_25m": float(np.mean(errs < 25.0)),
        "acc_under_50m": float(np.mean(errs < 50.0)),
        "acc_under_100m": float(np.mean(errs < 100.0)),
        "fine_match_rate": float(df["fine_match_ok"].mean()),
        "avg_runtime_ms": float(df["runtime_ms"].mean()),
    }
    return df, summary


def _save_match_overlay(uav_rgb: np.ndarray, sat_rgb: np.ndarray, res: MatchResult, out_path: Path) -> None:
    """Draw side-by-side inlier matches and the projected UAV center on the satellite tile."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    uh, uw = uav_rgb.shape[:2]
    sh, sw = sat_rgb.shape[:2]
    H = max(uh, sh)
    canvas = np.zeros((H, uw + sw, 3), dtype=np.uint8)
    canvas[:uh, :uw] = uav_rgb
    canvas[:sh, uw : uw + sw] = sat_rgb

    # Draw up to 40 inlier correspondences
    pts1, pts2 = res.pts_uav, res.pts_sat
    step = max(1, len(pts1) // 40)
    for (x1, y1), (x2, y2) in zip(pts1[::step], pts2[::step]):
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)) + uw, int(round(y2)))
        cv2.line(canvas, p1, p2, (0, 230, 118), 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, (255, 215, 0), -1)
        cv2.circle(canvas, p2, 3, (255, 215, 0), -1)

    if res.pred_tile_col is not None and res.pred_tile_row is not None:
        pc = (int(round(res.pred_tile_col)) + uw, int(round(res.pred_tile_row)))
        cv2.drawMarker(canvas, pc, (255, 50, 50), cv2.MARKER_CROSS, 22, 3)

    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Coarse-to-Fine + Historical Memory Pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--checkpoint", type=str, default="runs/retrieval/best.pt")
    parser.add_argument("--matchers", nargs="+", default=["sift", "orb", "lightglue"])
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on contiguous test frames per region (0 = all)")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    with open(ROOT / args.config, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(args.dataset_root or cfg["data"]["dataset_root"])
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    regions = args.regions or cfg["data"]["regions"]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        retriever = CrossViewRetriever(
            backbone_name=ckpt["backbone"],
            embed_dim=ckpt["embed_dim"],
            pretrained=False,
            img_size=ckpt["img_size"],
        ).to(device)
        retriever.load_state_dict(ckpt["state_dict"])
        eval_tf = build_eval_transform(ckpt["img_size"])
        print(f"[INFO] Loaded transfer-learned retriever from {ckpt_path}")
    else:
        print(f"[WARN] Checkpoint {ckpt_path} not found; using zero-shot pretrained retriever.")
        retriever = CrossViewRetriever(
            backbone_name=cfg["retrieval"]["backbone"],
            embed_dim=cfg["retrieval"]["embed_dim"],
            pretrained=True,
            img_size=cfg["data"]["uav_image_size"],
        ).to(device)
        eval_tf = build_eval_transform(cfg["data"]["uav_image_size"])

    all_summaries = {}
    for rid in regions:
        rmap, samples = load_region(
            dataset_root,
            rid,
            tile_size_px=cfg["data"]["tile_size_px"],
            tile_stride_px=cfg["data"]["tile_stride_px"],
            sat_max_side_px=cfg["data"].get("sat_max_side_px", 9000),
        )
        _, _, test_samples = split_sequence_samples(
            samples,
            val_fraction=cfg["data"]["val_fraction"],
            test_fraction=cfg["data"]["test_fraction"],
        )
        if args.max_frames and args.max_frames > 0:
            test_samples = test_samples[: args.max_frames]
        tile_index = SatelliteTileIndex.build_from_region(rmap, retriever, eval_tf, device)
        print(f"\n=== Region {rid} | Test trajectory: {len(test_samples)} frames | {len(rmap.tiles)} tiles ===")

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

            for use_mem in (False, True):
                mode = "history_kf" if use_mem else "single_frame"
                viz_path = out_dir / "figures" / f"match_overlay_{rid}_{mname}.png" if use_mem else None
                df, summary = run_sequence_localization(
                    test_samples,
                    rmap,
                    tile_index,
                    retriever,
                    eval_tf,
                    matcher,
                    device,
                    cfg,
                    use_temporal_memory=use_mem,
                    save_best_match_viz=viz_path,
                )
                df.to_csv(out_dir / f"eval_{rid}_{mname}_{mode}.csv", index=False)
                key = f"{rid}_{mname}_{mode}"
                all_summaries[key] = summary
                print(
                    f"  [{mname:9s} | {mode:12s}] "
                    f"Med={summary['median_err_m']:5.1f}m | P90={summary['p90_err_m']:5.1f}m | "
                    f"<25m={summary['acc_under_25m']*100:5.1f}% | Match={summary['fine_match_rate']*100:5.1f}% | "
                    f"{summary['avg_runtime_ms']:5.1f} ms/f"
                )

    with open(out_dir / "evaluation_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n[DONE] Saved evaluation results to {out_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()
