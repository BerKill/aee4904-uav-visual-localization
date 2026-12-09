"""
Automated unit & integration tests for the GNSS-Denied Visual Localization pipeline.

Run with:
    pytest -v tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_matchers import ClassicalFeatureMatcher
from src.geo_utils import GeoReference, haversine_m
from src.retrieval_model import CrossViewRetriever, SatelliteTileIndex, symmetric_infonce_loss
from src.temporal_filter import TemporalPositionFilter


def test_geo_roundtrip_and_haversine():
    geo = GeoReference.from_bounds(
        lt_lat=36.1800, lt_lon=-115.1500, rb_lat=36.1710, rb_lon=-115.1388, width_px=2048, height_px=2048
    )
    lat, lon = geo.pixel_to_latlon(1024.0, 512.0)
    col, row = geo.latlon_to_pixel(lat, lon)
    assert abs(col - 1024.0) < 1e-4
    assert abs(row - 512.0) < 1e-4

    xm, ym = geo.latlon_to_utm(lat, lon)
    lat2, lon2 = geo.utm_to_latlon(xm, ym)
    assert haversine_m(lat, lon, lat2, lon2) < 0.05  # < 5 cm roundtrip error


def test_heading_free_sift_recovers_rotated_crop_center():
    rng = np.random.default_rng(7)
    sat = np.full((600, 600, 3), 100, dtype=np.uint8)
    for _ in range(180):
        cx, cy = int(rng.integers(30, 570)), int(rng.integers(30, 570))
        w, h = int(rng.integers(15, 55)), int(rng.integers(15, 55))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.rectangle(sat, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), col, -1)
        cv2.circle(sat, (cx, cy), int(rng.integers(4, 14)), (20, 20, 20), 2)

    # Crop centered at (320, 280) rotated by 137 degrees (unknown heading!)
    true_cx, true_cy = 320.0, 280.0
    crop_sz = 260
    M = cv2.getRotationMatrix2D((true_cx, true_cy), 137.0, 1.05)
    M[0, 2] += crop_sz / 2.0 - true_cx
    M[1, 2] += crop_sz / 2.0 - true_cy
    uav = cv2.warpAffine(sat, M, (crop_sz, crop_sz))

    matcher = ClassicalFeatureMatcher(method="sift", min_inliers=10)
    res = matcher.match(uav, sat)
    assert res.success, f"Expected SIFT match to succeed, got {res.num_inliers} inliers"
    err_px = np.hypot(res.pred_tile_col - true_cx, res.pred_tile_row - true_cy)
    assert err_px < 2.0, f"Center localization error too large: {err_px:.2f} px"


def test_temporal_kalman_filter_rejects_outlier_and_recovers():
    kf = TemporalPositionFilter(
        dt_sec=1.0,
        process_noise_accel=2.0,
        meas_noise_m=10.0,
        mahalanobis_gate=4.5,
        max_missed_frames=3,
    )

    # Straight flight at 20 m/s east
    for t in range(6):
        kf.predict()
        out = kf.update((1000.0 + 20.0 * t, 2000.0))
        assert out is not None and out.measurement_accepted

    # Inject a 2,500 m false-match teleportation spike -> MUST be rejected!
    prior, _ = kf.predict()
    assert prior is not None
    out_spike = kf.update((3500.0, 2000.0))
    assert out_spike is not None
    assert not out_spike.measurement_accepted
    assert abs(out_spike.x_m - (1000.0 + 20.0 * 6)) < 15.0

    # After 3 consecutive missed frames, prior must reset to None (global re-localization)
    for _ in range(3):
        kf.predict()
        kf.update(None)
    prior_after_loss, _ = kf.predict()
    assert prior_after_loss is None


def test_retrieval_model_and_infonce_loss():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrossViewRetriever(backbone_name="resnet18", embed_dim=128, pretrained=False, img_size=224).to(device)
    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    model.unfreeze_last_blocks(1)
    assert any(p.requires_grad for p in model.backbone.parameters())

    uav = torch.randn(4, 3, 224, 224, device=device)
    sat = torch.randn(4, 3, 224, 224, device=device)
    eu = model(uav)
    es = model(sat)
    assert eu.shape == (4, model.embed_dim)
    assert torch.allclose(eu.norm(dim=-1), torch.ones(4, device=device), atol=1e-4)

    loss = symmetric_infonce_loss(eu, es)
    assert torch.isfinite(loss)

    # Test Bayesian posterior fusion promotes nearby #2 tile over distant look-alike #1 tile
    idx = SatelliteTileIndex(
        tile_ids=["far_lookalike", "near_true"],
        embeddings=np.array([[1.0, 0.0], [0.92, 0.39]], dtype=np.float32),
        centers_utm=np.array([[5000.0, 0.0], [25.0, 0.0]], dtype=np.float64),
    )
    hits_bayes = idx.retrieve(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=2,
        prior_utm=(0.0, 0.0),
        prior_sigma_m=150.0,
        bayesian_fusion=True,
        visual_softmax_temp=0.05,
        prior_uniform_floor=0.02,
    )
    assert hits_bayes[0][0] == "near_true"
    assert abs(hits_bayes[0][1] + hits_bayes[1][1] - 1.0) < 1e-4  # valid probability distribution
