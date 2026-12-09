"""
Step 0: Generate a lightweight synthetic mini-region in exact UAV-VisLoc format.

Why?
  Lets you verify the ENTIRE pipeline (tiling, DINOv2 transfer learning,
  SIFT/ORB/LightGlue matching, Kalman Filter historical memory, stress tests,
  and report plots) in ~2 minutes before/while downloading the 16 GB UAV-VisLoc
  dataset. When you download UAV-VisLoc into `data/UAV-VisLoc/`, the exact same
  scripts run on real drone + satellite imagery with zero code changes!

Output layout (mirrors UAV-VisLoc):
  data/smoke_dataset/
    satellite_coordinates_range.csv
    01/
      satellite01.png      (2048 x 2048 textured synthetic satellite map)
      01.csv               (60-frame smooth flight trajectory)
      drone/
        01_0000.jpg ... 01_0059.jpg   (randomly rotated + domain-shifted UAV frames)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def generate_textured_satellite_map(size: int = 2048, seed: int = 42) -> np.ndarray:
    """Create a richly textured synthetic overhead map (roads, buildings, parks, river)."""
    rng = np.random.default_rng(seed)

    # Base terrain with multi-scale Perlin-like smoothed noise
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[:, :] = [92, 108, 84]  # muted green-brown earth
    for scale, weight in [(32, 22.0), (128, 16.0), (512, 10.0)]:
        small = rng.normal(0.0, 1.0, (scale, scale, 3)).astype(np.float32)
        up = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        base += up * weight

    img = np.clip(base, 20, 235).astype(np.uint8)

    # Draw a winding river
    pts = []
    for x in range(0, size + 64, 64):
        y = int(size * 0.35 + 140 * np.sin(x / 260.0) + 50 * np.cos(x / 110.0))
        pts.append([x, y])
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (52, 86, 118), thickness=42)
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (68, 108, 142), thickness=22)

    # Draw diverse road network (major arterials + angled highways + side streets)
    for y in range(180, size - 100, 290):
        cv2.line(img, (0, y), (size, y + int(rng.integers(-60, 60))), (148, 148, 144), 16)
        cv2.line(img, (0, y), (size, y + int(rng.integers(-60, 60))), (205, 205, 190), 2)
    for x in range(200, size - 100, 310):
        cv2.line(img, (x, 0), (x + int(rng.integers(-70, 70)), size), (142, 142, 138), 14)

    # Diagonal avenue & roundabout landmarks (distinctive features for matching)
    cv2.line(img, (100, size - 150), (size - 120, 140), (160, 155, 145), 20)
    for cx, cy, r in [(550, 520, 48), (1420, 950, 56), (980, 1520, 44)]:
        cv2.circle(img, (cx, cy), r, (155, 155, 150), 14)
        cv2.circle(img, (cx, cy), r - 12, (76, 128, 72), -1)

    # Draw varied buildings, roofs, parking lots, and farmland patches
    for _ in range(320):
        w = int(rng.integers(24, 110))
        h = int(rng.integers(20, 95))
        cx = int(rng.integers(60, size - 60))
        cy = int(rng.integers(60, size - 60))
        angle = float(rng.uniform(0, 180))
        rect = ((cx, cy), (w, h), angle)
        box = np.int32(cv2.boxPoints(rect))
        color = tuple(int(c) for c in rng.integers(60, 225, size=3))
        cv2.fillPoly(img, [box], color)
        cv2.polylines(img, [box], True, (35, 35, 35), 2)

    # Add fine high-frequency texture (trees, cars, roof vents) so SIFT/ORB/DISK fire densely
    for _ in range(900):
        cx = int(rng.integers(10, size - 10))
        cy = int(rng.integers(10, size - 10))
        rad = int(rng.integers(3, 11))
        col = tuple(int(c) for c in rng.integers(30, 190, size=3))
        cv2.circle(img, (cx, cy), rad, col, -1)

    return img


def make_smoke_dataset(out_dir: Path, num_frames: int = 80, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    region_dir = out_dir / "01"
    drone_dir = region_dir / "drone"
    drone_dir.mkdir(parents=True, exist_ok=True)

    map_size = 2048
    sat_rgb = generate_textured_satellite_map(size=map_size, seed=seed)
    sat_path = region_dir / "satellite01.png"
    cv2.imwrite(str(sat_path), cv2.cvtColor(sat_rgb, cv2.COLOR_RGB2BGR))

    # ~1.0 km x 1.0 km geographic bounding box (~0.5 m/px GSD)
    lt_lat, lt_lon = 36.1800, -115.1500
    rb_lat, rb_lon = 36.1710, -115.1388

    pd.DataFrame(
        [
            {
                "mapname": "satellite01.png",
                "LT_lat_map": lt_lat,
                "LT_lon_map": lt_lon,
                "RB_lat_map": rb_lat,
                "RB_lon_map": rb_lon,
            }
        ]
    ).to_csv(out_dir / "satellite_coordinates_range.csv", index=False)

    # Smooth curved flight trajectory across the map
    ts = np.linspace(0.0, 1.0, num_frames)
    cols = 320.0 + (map_size - 640.0) * ts
    rows = (
        map_size * 0.5
        + 420.0 * np.sin(2.0 * np.pi * ts * 1.25)
        + 120.0 * np.cos(2.0 * np.pi * ts * 2.5)
    )

    records = []
    crop_size = 320
    for i in range(num_frames):
        cx, cy = float(cols[i]), float(rows[i])
        # Simulate unknown arbitrary UAV heading (0..360 deg) and slight altitude/scale shift
        yaw_deg = float(rng.uniform(0.0, 360.0))
        scale = float(rng.uniform(0.88, 1.12))

        # Extract rotated & scaled patch centered at (cx, cy)
        M = cv2.getRotationMatrix2D((cx, cy), yaw_deg, scale)
        M[0, 2] += (crop_size / 2.0) - cx
        M[1, 2] += (crop_size / 2.0) - cy
        uav_rgb = cv2.warpAffine(
            sat_rgb, M, (crop_size, crop_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )

        # Mild cross-view appearance shift (brightness/contrast + sensor noise)
        gain = float(rng.uniform(0.88, 1.12))
        bias = float(rng.uniform(-10.0, 10.0))
        noise = rng.normal(0.0, 3.5, size=uav_rgb.shape)
        uav_rgb = np.clip(uav_rgb.astype(np.float32) * gain + bias + noise, 0, 255).astype(np.uint8)

        fname = f"01_{i:04d}.jpg"
        cv2.imwrite(str(drone_dir / fname), cv2.cvtColor(uav_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        lat = lt_lat + (cy / map_size) * (rb_lat - lt_lat)
        lon = lt_lon + (cx / map_size) * (rb_lon - lt_lon)
        records.append(
            {
                "filename": fname,
                "lat": lat,
                "lon": lon,
                "height": float(150.0 / scale),
                "Phi": yaw_deg,
            }
        )

    pd.DataFrame(records).to_csv(region_dir / "01.csv", index=False)
    print(f"[OK] Generated synthetic smoke dataset in: {out_dir}")
    print(f"     Satellite map: {sat_path} ({map_size}x{map_size})")
    print(f"     UAV sequence : {num_frames} frames in {drone_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic UAV-VisLoc-compatible smoke dataset.")
    parser.add_argument("--out", type=str, default="data/smoke_dataset", help="Output dataset root directory")
    parser.add_argument("--frames", type=int, default=80, help="Number of sequential UAV frames")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    make_smoke_dataset(Path(args.out), num_frames=args.frames, seed=args.seed)


if __name__ == "__main__":
    main()
