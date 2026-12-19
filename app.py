"""
Live Browser UAV Visual Localization Web App (FastAPI + RTX 2070 GPU).

Run:
    conda activate uav-loc
    python app.py
Then open:
    http://127.0.0.1:8000

Capabilities:
  1. Upload ANY UAV photo (JPG/PNG) -> runs Stage 1 (DINOv2-Small + Bayesian Kalman
     Prior) -> Stage 2 (DISK+LightGlue / SIFT / ORB + RANSAC) -> Stage 3 (Kalman
     Update) live on your GPU and returns exact (lat, lon) + feature match overlay.
  2. Curvy Flight Path Live Demo: generates a smooth S-curve / figure-8 flight path
     across the REAL satellite map (with unknown arbitrary UAV heading + mild
     appearance shift) so you can watch the system track curvy turns live on GPU!
  3. Real UAV-VisLoc Test Frame Demo: step through actual real drone photos from
     any of the 11 regions live on GPU.
"""

from __future__ import annotations

import base64
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import uvicorn
import yaml
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.augmentations import apply_condition
from src.feature_matchers import MatchResult, create_matcher
from src.geo_utils import haversine_m
from src.map_tiler import RegionMap, UAVSample, load_region, load_uav_rgb, split_sequence_samples
from src.retrieval_model import CrossViewRetriever, SatelliteTileIndex, build_eval_transform
from src.temporal_filter import TemporalPositionFilter


REGION_NAMES = {
    "01": "Changjiang-20 (River/Urban)",
    "02": "Changjiang-23 (Water/Rural)",
    "03": "Taizhou-1 (City/Farms/River)",
    "04": "Taizhou-6 (Towns/Fields)",
    "05": "Yunnan (Mountains/Rural)",
    "06": "Zhuxi (100% Unseen City/Valleys)",
    "07": "Donghuayuan (100% Unseen Strip)",
    "08": "Huzhou-3A (Mixed Urban/Water)",
    "09": "Huzhou-3B (Large Mixed Map)",
    "10": "Huailai (Low-Texture Farmland)",
    "11": "Shandan (Desert/Plateau)",
}


def _find_dataset_root() -> Path:
    for candidate in (
        ROOT / "data" / "UAV-VisLoc_full" / "UAV_VisLoc_dataset",
        ROOT / "data" / "UAV-VisLoc",
        ROOT / "data" / "smoke_dataset",
    ):
        if candidate.exists():
            return candidate
    # Zero-setup fallback: auto-generate lightweight synthetic smoke dataset so
    # teammates can run `python app.py` immediately after `git clone`!
    import subprocess
    smoke_dir = ROOT / "data" / "smoke_dataset"
    print("[INFO] No dataset found under data/. Auto-generating synthetic smoke dataset for instant demo...")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "00_make_smoke_data.py"), "--out", str(smoke_dir), "--frames", "60"],
        check=True,
    )
    return smoke_dir


def _encode_rgb_b64(img_rgb: np.ndarray, quality: int = 84) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _render_match_overlay(uav_rgb: np.ndarray, sat_rgb: np.ndarray, res: MatchResult) -> str:
    uh, uw = uav_rgb.shape[:2]
    sh, sw = sat_rgb.shape[:2]
    # Resize UAV to match satellite height for a clean side-by-side layout
    target_h = min(380, max(240, sh))
    u_scale = target_h / float(uh)
    s_scale = target_h / float(sh)
    u_disp = cv2.resize(uav_rgb, (int(round(uw * u_scale)), target_h), interpolation=cv2.INTER_AREA)
    s_disp = cv2.resize(sat_rgb, (int(round(sw * s_scale)), target_h), interpolation=cv2.INTER_AREA)
    duw, dsw = u_disp.shape[1], s_disp.shape[1]

    canvas = np.zeros((target_h, duw + dsw, 3), dtype=np.uint8)
    canvas[:, :duw] = u_disp
    canvas[:, duw:] = s_disp

    if res.success and res.pts_uav is not None and res.pts_sat is not None:
        pts1, pts2 = res.pts_uav, res.pts_sat
        step = max(1, len(pts1) // 45)
        for (x1, y1), (x2, y2) in zip(pts1[::step], pts2[::step]):
            p1 = (int(round(x1 * u_scale)), int(round(y1 * u_scale)))
            p2 = (int(round(x2 * s_scale)) + duw, int(round(y2 * s_scale)))
            cv2.line(canvas, p1, p2, (34, 197, 94), 1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, (250, 204, 21), -1)
            cv2.circle(canvas, p2, 3, (250, 204, 21), -1)

        if res.pred_tile_col is not None and res.pred_tile_row is not None:
            pc = (int(round(res.pred_tile_col * s_scale)) + duw, int(round(res.pred_tile_row * s_scale)))
            cv2.drawMarker(canvas, pc, (244, 63, 94), cv2.MARKER_CROSS, 24, 3)

    return _encode_rgb_b64(canvas, quality=85)


def _resample_polyline(pts: np.ndarray, step_px: float) -> np.ndarray:
    """Resample an (M, 2) polyline to uniform arc-length spacing `step_px`."""
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-3:
        return pts[:1]
    n_out = max(8, int(round(total / max(10.0, step_px))))
    target_s = np.linspace(0.0, total, n_out)
    xs = np.interp(target_s, cum, pts[:, 0])
    ys = np.interp(target_s, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)


def _catmull_rom_spline(ctrl: np.ndarray, samples_per_seg: int = 16) -> np.ndarray:
    """Smooth Catmull-Rom spline passing directly through all control points."""
    if len(ctrl) < 3:
        return ctrl
    padded = np.vstack([ctrl[0:1], ctrl, ctrl[-1:]])
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
        for t in ts:
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(ctrl[-1])
    return np.array(out, dtype=np.float64)


class CurvyFlightGenerator:
    """
    Generates smooth curvy flight trajectories (Figure-8, Spiral, Zig-Zag,
    Random Smooth Spline, or User Click-to-Draw Custom Spline) across a REAL
    satellite map with uniform ~125 m/step UAV kinematics!
    """

    def __init__(
        self,
        rmap: RegionMap,
        pattern: str = "figure8",
        seed: int = 123,
        custom_map_pts: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        self.rmap = rmap
        self.pattern = pattern
        rng = np.random.default_rng(seed)
        h, w = rmap.sat_image_rgb.shape[:2]
        step_px = max(40.0, 125.0 / max(0.1, rmap.geo_ref.gsd_m))

        mx, my = w * 0.16, h * 0.16
        cx, cy = w * 0.50, h * 0.50
        rx, ry = (w - 2 * mx) * 0.44, (h - 2 * my) * 0.44

        if pattern == "custom" and custom_map_pts and len(custom_map_pts) >= 2:
            raw = np.array(custom_map_pts, dtype=np.float64)
            dense = _catmull_rom_spline(raw, samples_per_seg=20)
            poly = _resample_polyline(dense, step_px=step_px)
        elif pattern == "spiral":
            ts = np.linspace(0.0, 4.5 * math.pi, 300)
            rad = np.linspace(0.18, 0.95, len(ts))
            raw = np.stack([cx + rx * rad * np.cos(ts), cy + ry * rad * np.sin(ts)], axis=1)
            poly = _resample_polyline(raw, step_px=step_px)
        elif pattern == "zigzag":
            ys = np.linspace(my + 80, h - my - 80, 5)
            ctrl = []
            for idx_y, yv in enumerate(ys):
                xs_row = [mx + 120, cx, w - mx - 120] if idx_y % 2 == 0 else [w - mx - 120, cx, mx + 120]
                for xv in xs_row:
                    ctrl.append([xv, yv])
            dense = _catmull_rom_spline(np.array(ctrl, dtype=np.float64), samples_per_seg=18)
            poly = _resample_polyline(dense, step_px=step_px)
        elif pattern == "random":
            # 7 random smooth interior waypoints across the satellite map
            ctrl = np.column_stack(
                [
                    rng.uniform(mx + 100, w - mx - 100, size=7),
                    rng.uniform(my + 100, h - my - 100, size=7),
                ]
            )
            dense = _catmull_rom_spline(ctrl, samples_per_seg=22)
            poly = _resample_polyline(dense, step_px=step_px)
        else:  # "figure8"
            ts = np.linspace(0.0, 2.0 * math.pi, 320, endpoint=False)
            raw = np.stack(
                [
                    cx + rx * np.sin(ts),
                    cy + ry * (np.sin(2.0 * ts) * 0.85 + 0.15 * np.cos(3.0 * ts)),
                ],
                axis=1,
            )
            poly = _resample_polyline(raw, step_px=step_px)

        self.waypoints: List[dict] = []
        for i, (col, row) in enumerate(poly):
            col = float(np.clip(col, 260, w - 260))
            row = float(np.clip(row, 260, h - 260))
            lat, lon = rmap.geo_ref.pixel_to_latlon(col, row)
            yaw_deg = float(rng.uniform(0.0, 360.0))
            scale = float(rng.uniform(0.90, 1.10))
            self.waypoints.append(
                {
                    "idx": i,
                    "col": col,
                    "row": row,
                    "lat": lat,
                    "lon": lon,
                    "yaw_deg": yaw_deg,
                    "scale": scale,
                }
            )

    def render_frame(self, idx: int) -> Tuple[np.ndarray, dict]:
        wp = self.waypoints[idx % len(self.waypoints)]
        crop_w, crop_h = 480, 360
        M = cv2.getRotationMatrix2D((wp["col"], wp["row"]), wp["yaw_deg"], wp["scale"])
        M[0, 2] += (crop_w / 2.0) - wp["col"]
        M[1, 2] += (crop_h / 2.0) - wp["row"]
        patch = cv2.warpAffine(
            self.rmap.sat_image_rgb,
            M,
            (crop_w, crop_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Subtle cross-view brightness/contrast + sensor noise so it's realistic
        rng = np.random.default_rng(1000 + wp["idx"])
        gain = float(rng.uniform(0.90, 1.10))
        bias = float(rng.uniform(-8.0, 8.0))
        noise = rng.normal(0.0, 3.0, size=patch.shape)
        uav_rgb = np.clip(patch.astype(np.float32) * gain + bias + noise, 0, 255).astype(np.uint8)
        return uav_rgb, wp


class LocalizationEngine:
    """Holds GPU models, cached region indexes, and live Kalman Filter state."""

    def __init__(self) -> None:
        with open(ROOT / "configs" / "default.yaml", "r") as f:
            self.cfg = yaml.safe_load(f)

        self.dataset_root = _find_dataset_root()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = ROOT / "results" / "live_web_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load best available transfer-learned checkpoint
        ckpt_path = ROOT / "runs" / "full11_dinov2" / "best.pt"
        if not ckpt_path.exists():
            ckpt_path = ROOT / "runs" / "region03_dinov2" / "best.pt"

        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.retriever = CrossViewRetriever(
                backbone_name=ckpt["backbone"],
                embed_dim=ckpt["embed_dim"],
                pretrained=False,
                img_size=ckpt["img_size"],
            ).to(self.device).eval()
            self.retriever.load_state_dict(ckpt["state_dict"])
            self.eval_tf = build_eval_transform(ckpt["img_size"])
            self.model_label = f"{ckpt['backbone']} ({ckpt_path.parent.name})"
        else:
            self.retriever = CrossViewRetriever(
                backbone_name=self.cfg["retrieval"]["backbone"],
                embed_dim=self.cfg["retrieval"]["embed_dim"],
                pretrained=True,
                img_size=self.cfg["data"]["uav_image_size"],
            ).to(self.device).eval()
            self.eval_tf = build_eval_transform(self.cfg["data"]["uav_image_size"])
            self.model_label = f"{self.cfg['retrieval']['backbone']} (zero-shot)"

        self.matchers: Dict[str, object] = {}
        self.regions: Dict[str, dict] = {}
        self.kf = self._make_kf()
        self.prev_kf_snap: Optional[dict] = None
        self.trail: List[dict] = []
        self.active_region: Optional[str] = None
        self.active_mode: Optional[str] = None

    def _make_kf(self) -> TemporalPositionFilter:
        tf = self.cfg["temporal_filter"]
        return TemporalPositionFilter(
            dt_sec=tf["dt_sec"],
            process_noise_accel=max(35.0, tf["process_noise_accel"]),
            meas_noise_m=tf["meas_noise_m"],
            mahalanobis_gate=tf["mahalanobis_gate"],
            max_missed_frames=8,
            base_prior_sigma_m=tf["spatial_prior_sigma_m"],
            max_jump_m=420.0,
        )

    def reset_history(self) -> None:
        self.kf = self._make_kf()
        self.prev_kf_snap = None
        self.trail = []

    def get_matcher(self, name: str):
        name = name.lower()
        if name not in self.matchers:
            self.matchers[name] = create_matcher(
                name,
                device=self.device,
                max_keypoints=self.cfg["matching"]["max_keypoints"],
                ratio_threshold=self.cfg["matching"]["ratio_threshold"],
                ransac_thresh_px=self.cfg["matching"]["ransac_reproj_thresh_px"],
                min_inliers=self.cfg["matching"]["min_inliers"],
                check_4_rotations=self.cfg["matching"]["check_4_rotations_for_lightglue"],
            )
        return self.matchers[name]

    def list_region_ids(self) -> List[str]:
        ids = []
        for p in sorted(self.dataset_root.iterdir()):
            if p.is_dir() and p.name.isdigit():
                ids.append(p.name)
        return ids

    def get_region(self, region_id: str) -> dict:
        if region_id in self.regions:
            return self.regions[region_id]

        rmap, samples = load_region(
            self.dataset_root,
            region_id,
            tile_size_px=self.cfg["data"]["tile_size_px"],
            tile_stride_px=self.cfg["data"]["tile_stride_px"],
            sat_max_side_px=self.cfg["data"].get("sat_max_side_px", 9000),
        )
        _, _, test_samples = split_sequence_samples(
            samples,
            val_fraction=self.cfg["data"]["val_fraction"],
            test_fraction=self.cfg["data"]["test_fraction"],
        )
        tile_index = SatelliteTileIndex.build_from_region(rmap, self.retriever, self.eval_tf, self.device)

        # Export web basemap JPEG
        sh, sw = rmap.sat_image_rgb.shape[:2]
        scale = min(1.0, 2200.0 / float(max(sh, sw)))
        bw, bh = int(round(sw * scale)), int(round(sh * scale))
        sat_web = cv2.resize(rmap.sat_image_rgb, (bw, bh), interpolation=cv2.INTER_AREA)
        basemap_path = self.cache_dir / f"sat_{region_id}.jpg"
        cv2.imwrite(str(basemap_path), cv2.cvtColor(sat_web, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        curvy = CurvyFlightGenerator(rmap, pattern="figure8", seed=123 + int(region_id))

        bundle = {
            "rmap": rmap,
            "test_samples": test_samples,
            "tile_index": tile_index,
            "basemap_path": basemap_path,
            "basemap_w": bw,
            "basemap_h": bh,
            "basemap_scale": scale,
            "basemap_gsd_m": float(rmap.geo_ref.gsd_m / scale),
            "curvy": curvy,
        }
        self.regions[region_id] = bundle
        return bundle

    def localize(
        self,
        uav_rgb: np.ndarray,
        region_id: str,
        matcher_name: str = "lightglue",
        use_kalman: bool = True,
        gt_lat: Optional[float] = None,
        gt_lon: Optional[float] = None,
        label: str = "Uploaded UAV Photo",
        re_eval: bool = False,
        flight_mode: str = "upload",
        haze: float = 0.0,
        brightness: float = 1.0,
        blur_kernel: int = 0,
    ) -> dict:
        t0 = time.perf_counter()
        if self.active_region != region_id or (not re_eval and self.active_mode is not None and self.active_mode != flight_mode):
            self.reset_history()
            self.active_region = region_id
        self.active_mode = flight_mode

        # If re-evaluating the current frame (e.g., user switched matcher or toggled Kalman),
        # restore pre-step Kalman state and replace the last trail point cleanly!
        if re_eval and self.trail:
            self.trail.pop()
            if self.prev_kf_snap is not None:
                self.kf.restore(self.prev_kf_snap)
        else:
            # If advancing frames while Kalman is OFF, clear stale Kalman memory so
            # turning Kalman back ON later starts fresh at the current location instead
            # of pulling the drone backward to an old position!
            if not use_kalman:
                self.kf.reset()
            self.prev_kf_snap = self.kf.snapshot()

        reg = self.get_region(region_id)
        rmap: RegionMap = reg["rmap"]
        tile_index: SatelliteTileIndex = reg["tile_index"]
        matcher = self.get_matcher(matcher_name)
        tf_cfg = self.cfg["temporal_filter"]

        # Downscale huge uploaded images cleanly
        h, w = uav_rgb.shape[:2]
        max_side = self.cfg["data"].get("uav_max_side_px", 640)
        if max(h, w) > max_side:
            s = max_side / float(max(h, w))
            uav_rgb = cv2.resize(uav_rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)

        # Apply live synthetic weather / imaging degradations if requested
        if haze > 1e-4 or abs(brightness - 1.0) > 1e-4 or blur_kernel >= 3:
            uav_rgb = apply_condition(
                uav_rgb,
                haze=float(haze),
                brightness=float(brightness),
                blur_kernel=int(blur_kernel),
            )

        # Stage 3 (Predict)
        prior_utm, prior_sigma = self.kf.predict() if use_kalman else (None, float("inf"))

        # Stage 1 (Coarse Bayesian Retrieval)
        q_emb = self.retriever.encode_numpy(
            uav_rgb, self.eval_tf, self.device, multi_angle=self.cfg["retrieval"]["multi_angle_eval"]
        )
        candidates = tile_index.retrieve(
            q_emb,
            top_k=self.cfg["retrieval"]["top_k"],
            prior_utm=prior_utm if use_kalman else None,
            prior_sigma_m=prior_sigma if np.isfinite(prior_sigma) else tf_cfg["spatial_prior_sigma_m"],
            prior_weight=tf_cfg["spatial_prior_weight"] if use_kalman else 0.0,
            bayesian_fusion=tf_cfg.get("bayesian_fusion", True),
            visual_softmax_temp=tf_cfg.get("visual_softmax_temp", 0.05),
            prior_uniform_floor=tf_cfg.get("prior_uniform_floor", 0.02),
        )

        # Stage 2 (Fine Feature Matching + Kalman-Guided Candidate Ranking)
        best_res = MatchResult(success=False, num_raw_matches=0, num_inliers=0)
        best_tile_id = candidates[0][0]
        best_joint = -float("inf")
        raw_meas_utm: Optional[Tuple[float, float]] = None

        for tile_id, _, _ in candidates:
            tile_rgb = rmap.get_tile_image(tile_id)
            res = matcher.match(uav_rgb, tile_rgb)
            if not (res.success and res.pred_tile_col is not None):
                continue
            tile = rmap.tile_by_id[tile_id]
            cand_utm = rmap.geo_ref.pixel_to_utm(tile.col0 + res.pred_tile_col, tile.row0 + res.pred_tile_row)
            if use_kalman and prior_utm is not None:
                d_mahal = self.kf.mahalanobis_distance(cand_utm)
                joint = float(np.log1p(res.num_inliers)) - 0.5 * min(d_mahal * d_mahal, 25.0)
            else:
                d_mahal = 0.0
                joint = float(res.num_inliers)
            if joint > best_joint:
                best_joint = joint
                best_res = res
                best_tile_id = tile_id
                raw_meas_utm = cand_utm
                if res.num_inliers >= 60 and d_mahal <= 2.5:
                    break

        # Stage 3 (Kalman Update) + 3-Part Localization Confidence Computation
        best_d_mahal = (
            self.kf.mahalanobis_distance(raw_meas_utm)
            if (use_kalman and prior_utm is not None and raw_meas_utm is not None)
            else 0.0
        )

        if use_kalman:
            conf_scale = 1.0 if best_res.num_inliers >= 30 else 2.5
            # Require a rock-solid visual lock (>= 35 inliers) before allowing global
            # re-initialization after a lost-track period over forest/water!
            kf_out = self.kf.update(
                raw_meas_utm,
                meas_confidence_scale=conf_scale,
                allow_reinit=(best_res.num_inliers >= 35),
            )
            if kf_out is not None:
                pred_x_m, pred_y_m = kf_out.x_m, kf_out.y_m
                kf_status = "Match + Kalman Accepted" if kf_out.measurement_accepted else "Outlier Rejected (Kalman Coast)"
                if not kf_out.used_prior:
                    motion_conf = 0.78  # Initial lock
                elif kf_out.measurement_accepted:
                    motion_conf = math.exp(-0.5 * (best_d_mahal / 3.0) ** 2)
                else:
                    motion_conf = 0.12  # Outlier rejected / coasting
            else:
                t_fb = rmap.tile_by_id[candidates[0][0]]
                pred_x_m, pred_y_m = t_fb.center_x_m, t_fb.center_y_m
                kf_status = "Coarse Tile Fallback"
                motion_conf = 0.10
        else:
            if raw_meas_utm is not None:
                pred_x_m, pred_y_m = raw_meas_utm
                kf_status = "Single-Frame Match (No Memory)"
            else:
                t_fb = rmap.tile_by_id[candidates[0][0]]
                pred_x_m, pred_y_m = t_fb.center_x_m, t_fb.center_y_m
                kf_status = "Single-Frame Coarse Fallback"
            motion_conf = 0.0  # Unverified: no temporal/Kalman motion check!

        p_top1 = float(candidates[0][1]) if candidates else 0.0
        retrieval_conf = min(1.0, p_top1 / 0.70)
        geom_conf = (1.0 - math.exp(-best_res.num_inliers / 45.0)) if best_res.success else 0.0
        confidence_pct = round(100.0 * (0.30 * retrieval_conf + 0.45 * geom_conf + 0.25 * motion_conf), 1)
        conf_level = "HIGH" if confidence_pct >= 78.0 else ("MEDIUM" if confidence_pct >= 48.0 else "LOW")

        pred_lat, pred_lon = rmap.geo_ref.utm_to_latlon(pred_x_m, pred_y_m)
        pcol, prow = rmap.geo_ref.latlon_to_pixel(pred_lat, pred_lon)
        sc = reg["basemap_scale"]
        pred_px, pred_py = round(pcol * sc, 2), round(prow * sc, 2)

        gt_px = gt_py = err_m = None
        if gt_lat is not None and gt_lon is not None:
            gcol, grow = rmap.geo_ref.latlon_to_pixel(gt_lat, gt_lon)
            gt_px, gt_py = round(gcol * sc, 2), round(grow * sc, 2)
            err_m = round(haversine_m(gt_lat, gt_lon, pred_lat, pred_lon), 2)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        match_overlay_b64 = _render_match_overlay(uav_rgb, rmap.get_tile_image(best_tile_id), best_res)

        step_rec = {
            "step": len(self.trail) + 1,
            "label": label,
            "matcher": matcher_name,
            "use_kalman": use_kalman,
            "pred_lat": pred_lat,
            "pred_lon": pred_lon,
            "pred_px": pred_px,
            "pred_py": pred_py,
            "gt_lat": gt_lat,
            "gt_lon": gt_lon,
            "gt_px": gt_px,
            "gt_py": gt_py,
            "err_m": err_m,
            "inliers": best_res.num_inliers,
            "fine_ok": best_res.success,
            "kf_status": kf_status,
            "confidence_pct": confidence_pct,
            "conf_level": conf_level,
            "conf_breakdown": {
                "retrieval": round(retrieval_conf * 100.0, 1),
                "geometry": round(geom_conf * 100.0, 1),
                "kalman_motion": round(motion_conf * 100.0, 1),
            },
            "runtime_ms": elapsed_ms,
        }
        self.trail.append(step_rec)

        return {
            "current": step_rec,
            "estimated_rot_deg": round(best_res.estimated_rot_deg, 1) if best_res.estimated_rot_deg is not None else None,
            "top_candidates": [
                {"tile_id": tid, "score": round(score, 4), "visual_sim": round(vsim, 4)}
                for tid, score, vsim in candidates[:5]
            ],
            "match_overlay_b64": match_overlay_b64,
            "uav_preview_b64": _encode_rgb_b64(uav_rgb, quality=84),
            "trail": self.trail,
        }


app = FastAPI(title="GNSS-Denied UAV Visual Localization Live App")
engine = LocalizationEngine()


@app.get("/", response_class=HTMLResponse)
def serve_home():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/api/regions")
def api_regions():
    ids = engine.list_region_ids()
    return {
        "device": str(engine.device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "model": engine.model_label,
        "regions": [{"id": rid, "name": REGION_NAMES.get(rid, f"Region {rid}")} for rid in ids],
    }


@app.get("/api/region_info/{region_id}")
def api_region_info(region_id: str):
    try:
        reg = engine.get_region(region_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    sc = reg["basemap_scale"]
    curvy_pts = [
        {"px": round(wp["col"] * sc, 2), "py": round(wp["row"] * sc, 2)}
        for wp in reg["curvy"].waypoints
    ]
    return {
        "region_id": region_id,
        "name": REGION_NAMES.get(region_id, f"Region {region_id}"),
        "map_width": reg["basemap_w"],
        "map_height": reg["basemap_h"],
        "basemap_gsd_m": reg["basemap_gsd_m"],
        "num_tiles": len(reg["rmap"].tiles),
        "num_real_test_frames": len(reg["test_samples"]),
        "num_curvy_frames": len(reg["curvy"].waypoints),
        "curvy_path_px": curvy_pts,
    }


@app.get("/api/basemap/{region_id}")
def api_basemap(region_id: str):
    reg = engine.get_region(region_id)
    return FileResponse(reg["basemap_path"], media_type="image/jpeg")


@app.post("/api/reset")
def api_reset():
    engine.reset_history()
    return {"status": "ok"}


@app.post("/api/set_trajectory")
def api_set_trajectory(payload: dict = Body(...)):
    """
    Switch the live flight path on the fly:
      - pattern: "figure8" | "spiral" | "zigzag" | "random" | "custom"
      - custom_points_px: list of [px, py] in web basemap coordinates (for "custom")
    """
    region_id = str(payload.get("region_id", "03"))
    pattern = str(payload.get("pattern", "figure8"))
    seed = int(payload.get("seed", int(time.time() * 1000) % 100000))
    reg = engine.get_region(region_id)
    sc = reg["basemap_scale"]

    custom_map_pts = None
    if pattern == "custom":
        raw_pts = payload.get("custom_points_px") or []
        if len(raw_pts) < 2:
            raise HTTPException(status_code=400, detail="Draw at least 2 points on the map.")
        custom_map_pts = [(float(p[0]) / sc, float(p[1]) / sc) for p in raw_pts]

    reg["curvy"] = CurvyFlightGenerator(
        reg["rmap"], pattern=pattern, seed=seed, custom_map_pts=custom_map_pts
    )
    engine.reset_history()
    curvy_pts = [
        {"px": round(wp["col"] * sc, 2), "py": round(wp["row"] * sc, 2)}
        for wp in reg["curvy"].waypoints
    ]
    return {
        "status": "ok",
        "pattern": pattern,
        "num_curvy_frames": len(curvy_pts),
        "curvy_path_px": curvy_pts,
    }


@app.post("/api/localize_upload")
async def api_localize_upload(
    file: UploadFile = File(...),
    region_id: str = Form("03"),
    matcher: str = Form("lightglue"),
    use_kalman: bool = Form(True),
    re_eval: bool = Form(False),
    haze: float = Form(0.0),
    brightness: float = Form(1.0),
    blur_kernel: int = Form(0),
):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    uav_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return engine.localize(
        uav_rgb,
        region_id=region_id,
        matcher_name=matcher,
        use_kalman=use_kalman,
        label=file.filename or "Uploaded UAV Photo",
        re_eval=re_eval,
        haze=haze,
        brightness=brightness,
        blur_kernel=blur_kernel,
    )


@app.post("/api/localize_demo")
def api_localize_demo(
    region_id: str = Form("03"),
    mode: str = Form("curvy"),  # "curvy" or "real"
    frame_idx: int = Form(0),
    matcher: str = Form("lightglue"),
    use_kalman: bool = Form(True),
    re_eval: bool = Form(False),
    haze: float = Form(0.0),
    brightness: float = Form(1.0),
    blur_kernel: int = Form(0),
):
    reg = engine.get_region(region_id)
    if mode == "curvy":
        uav_rgb, wp = reg["curvy"].render_frame(frame_idx)
        return engine.localize(
            uav_rgb,
            region_id=region_id,
            matcher_name=matcher,
            use_kalman=use_kalman,
            gt_lat=wp["lat"],
            gt_lon=wp["lon"],
            label=f"Curvy Flight #{wp['idx'] + 1} (yaw {wp['yaw_deg']:.0f}°)",
            re_eval=re_eval,
            flight_mode="curvy",
            haze=haze,
            brightness=brightness,
            blur_kernel=blur_kernel,
        )
    else:
        samples: List[UAVSample] = reg["test_samples"]
        s = samples[frame_idx % len(samples)]
        uav_rgb = load_uav_rgb(s.image_path, max_side=640)
        return engine.localize(
            uav_rgb,
            region_id=region_id,
            matcher_name=matcher,
            use_kalman=use_kalman,
            gt_lat=s.lat,
            gt_lon=s.lon,
            label=f"Real UAV {s.image_path.name}",
            re_eval=re_eval,
            flight_mode="real",
            haze=haze,
            brightness=brightness,
            blur_kernel=blur_kernel,
        )


if __name__ == "__main__":
    print("[INFO] Starting Live UAV Visual Localization App on http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
