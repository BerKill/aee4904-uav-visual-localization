"""
Satellite Map Tiler & UAV-VisLoc Sequence Loader.

Handles:
  1. Loading a UAV-VisLoc region folder (`01/`, `02/`, ..., `11/`) or our
     built-in synthetic smoke dataset (identical folder layout).
  2. Slicing each large satellite map (`satelliteXX.tif` or `.png`) into
     overlapping geo-referenced tiles (`tile_size_px` x `tile_size_px`).
  3. Pairing each UAV frame with its ground-truth positive satellite tile
     (nearest tile center to the UAV's true position) while preserving the
     chronological frame sequence for our Historical Position Memory (Kalman Filter).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from .geo_utils import GeoReference, haversine_m


@dataclass
class TileInfo:
    tile_id: str
    region_id: str
    col0: int
    row0: int
    width: int
    height: int
    center_col: float
    center_row: float
    center_lat: float
    center_lon: float
    center_x_m: float
    center_y_m: float


@dataclass
class UAVSample:
    sample_id: str
    region_id: str
    frame_idx: int
    image_path: Path
    lat: float
    lon: float
    x_m: float
    y_m: float
    pixel_col: float
    pixel_row: float
    height_m: float
    positive_tile_id: str


class RegionMap:
    """Holds one region's reference satellite map, its GeoReference, and its tiles."""

    def __init__(
        self,
        region_id: str,
        sat_image_rgb: np.ndarray,
        geo_ref: GeoReference,
        tile_size_px: int = 512,
        tile_stride_px: int = 256,
    ) -> None:
        self.region_id = region_id
        self.sat_image_rgb = sat_image_rgb
        self.geo_ref = geo_ref
        self.tile_size_px = tile_size_px
        self.tile_stride_px = tile_stride_px
        self.tiles: List[TileInfo] = self._build_tiles()
        self.tile_by_id: Dict[str, TileInfo] = {t.tile_id: t for t in self.tiles}

    def _build_tiles(self) -> List[TileInfo]:
        h, w = self.sat_image_rgb.shape[:2]
        ts = min(self.tile_size_px, h, w)
        stride = max(1, min(self.tile_stride_px, ts))

        rows = list(range(0, max(1, h - ts + 1), stride))
        if rows[-1] + ts < h:
            rows.append(h - ts)
        cols = list(range(0, max(1, w - ts + 1), stride))
        if cols[-1] + ts < w:
            cols.append(w - ts)

        tiles: List[TileInfo] = []
        idx = 0
        for r0 in rows:
            for c0 in cols:
                cc = c0 + ts / 2.0
                cr = r0 + ts / 2.0
                lat, lon = self.geo_ref.pixel_to_latlon(cc, cr)
                xm, ym = self.geo_ref.latlon_to_utm(lat, lon)
                tiles.append(
                    TileInfo(
                        tile_id=f"{self.region_id}_t{idx:05d}",
                        region_id=self.region_id,
                        col0=int(c0),
                        row0=int(r0),
                        width=int(ts),
                        height=int(ts),
                        center_col=float(cc),
                        center_row=float(cr),
                        center_lat=lat,
                        center_lon=lon,
                        center_x_m=xm,
                        center_y_m=ym,
                    )
                )
                idx += 1
        return tiles

    def get_tile_image(self, tile_id: str) -> np.ndarray:
        t = self.tile_by_id[tile_id]
        return self.sat_image_rgb[t.row0 : t.row0 + t.height, t.col0 : t.col0 + t.width]

    def find_nearest_tile(self, x_m: float, y_m: float) -> TileInfo:
        centers = np.array([[t.center_x_m, t.center_y_m] for t in self.tiles], dtype=np.float64)
        dists = np.hypot(centers[:, 0] - x_m, centers[:, 1] - y_m)
        return self.tiles[int(np.argmin(dists))]


def load_uav_rgb(img_path: str | Path, max_side: int = 640) -> np.ndarray:
    """
    Read a UAV image as RGB and optionally downscale its longest side to `max_side`.
    Keeps 10+ MP real drone photos fast and at a comparable ground scale to 1 m/px satellite tiles.
    """
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read UAV image: {img_path}")
    h, w = bgr.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(
            bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_satellite_image(
    sat_path: Path, max_side_px: int = 9000
) -> Tuple[np.ndarray, int, int]:
    """
    Read a satellite GeoTIFF or PNG/JPG as an HxWx3 uint8 RGB array.
    For huge GeoTIFFs (e.g., 35092x24308 in UAV-VisLoc), uses rasterio's
    decimated `out_shape` read so memory stays ~150 MB and tile footprint matches
    the real UAV ground footprint (~500 m per 512 px tile at ~1 m/px).

    Returns (img_rgb, orig_width, orig_height).
    """
    if sat_path.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        from rasterio.enums import Resampling

        with rasterio.open(sat_path) as src:
            orig_w, orig_h = src.width, src.height
            scale = min(1.0, max_side_px / float(max(orig_w, orig_h))) if max_side_px else 1.0
            out_w = max(1, int(round(orig_w * scale)))
            out_h = max(1, int(round(orig_h * scale)))
            band_idxs = [1, 2, 3] if src.count >= 3 else [1]
            bands = src.read(
                band_idxs,
                out_shape=(len(band_idxs), out_h, out_w),
                resampling=Resampling.bilinear,
            )
            if bands.shape[0] == 1:
                bands = np.repeat(bands, 3, axis=0)
            img = np.transpose(bands, (1, 2, 0))
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            return img, orig_w, orig_h

    bgr = cv2.imread(str(sat_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read satellite image: {sat_path}")
    orig_h, orig_w = bgr.shape[:2]
    if max_side_px and max(orig_w, orig_h) > max_side_px:
        scale = max_side_px / float(max(orig_w, orig_h))
        bgr = cv2.resize(
            bgr, (int(round(orig_w * scale)), int(round(orig_h * scale))), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), orig_w, orig_h


def _find_satellite_file(region_dir: Path, region_id: str) -> Path:
    candidates = [
        region_dir / f"satellite{region_id}.tif",
        region_dir / f"satellite{region_id}.png",
        region_dir / "satellite.tif",
        region_dir / "satellite.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    tifs = sorted(region_dir.glob("satellite*.*"))
    if tifs:
        return tifs[0]
    raise FileNotFoundError(f"No satellite map found in {region_dir}")


def _load_bounds_from_global_csv(
    dataset_root: Path, sat_filename: str, region_id: str, width_px: int, height_px: int
) -> Optional[GeoReference]:
    csv_path = None
    for candidate in (
        dataset_root / "satellite_coordinates_range.csv",
        dataset_root / "satellite_ coordinates_range.csv",  # official UAV-VisLoc example zip has a space
    ):
        if candidate.exists():
            csv_path = candidate
            break
    if csv_path is None:
        return None
    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}
    name_col = cols.get("mapname") or cols.get("filename") or df.columns[0]
    names = df[name_col].astype(str).str.strip()
    row = df[names == sat_filename]
    if row.empty:
        row = df[names.str.contains(region_id, case=False, na=False)]
    if row.empty:
        return None
    r = row.iloc[0]

    def _pick(*keys: str) -> float:
        for k in keys:
            if k in cols:
                return float(r[cols[k]])
        raise KeyError(f"None of {keys} found in {list(df.columns)}")

    lt_lat = _pick("lt_lat_map", "lt_lat", "top_left_lat", "lat_max")
    lt_lon = _pick("lt_lon_map", "lt_lon", "top_left_lon", "lon_min")
    rb_lat = _pick("rb_lat_map", "rb_lat", "bottom_right_lat", "lat_min")
    rb_lon = _pick("rb_lon_map", "rb_lon", "bottom_right_lon", "lon_max")
    return GeoReference.from_bounds(lt_lat, lt_lon, rb_lat, rb_lon, width_px, height_px)


def load_region(
    dataset_root: str | Path,
    region_id: str,
    tile_size_px: int = 512,
    tile_stride_px: int = 256,
    sat_max_side_px: int = 9000,
) -> Tuple[RegionMap, List[UAVSample]]:
    """
    Load one UAV-VisLoc (or compatible smoke) region into a RegionMap and a
    chronologically ordered list of UAVSample records.
    """
    root = Path(dataset_root)
    region_dir = root / region_id
    if not region_dir.exists():
        raise FileNotFoundError(
            f"Region folder not found: {region_dir}\n"
            f"Download UAV-VisLoc into '{root}' or generate the smoke dataset with "
            f"`python scripts/00_make_smoke_data.py`."
        )

    sat_path = _find_satellite_file(region_dir, region_id)
    sat_rgb, _, _ = _read_satellite_image(sat_path, max_side_px=sat_max_side_px)
    h, w = sat_rgb.shape[:2]

    # Prefer global coordinates CSV (standard for UAV-VisLoc); fallback to GeoTIFF CRS
    geo_ref = _load_bounds_from_global_csv(root, sat_path.name, region_id, w, h)
    if geo_ref is None:
        raw_geo = GeoReference.from_geotiff(sat_path)
        geo_ref = GeoReference.from_bounds(
            raw_geo.bounds.lt_lat,
            raw_geo.bounds.lt_lon,
            raw_geo.bounds.rb_lat,
            raw_geo.bounds.rb_lon,
            w,
            h,
        )

    region_map = RegionMap(
        region_id=region_id,
        sat_image_rgb=sat_rgb,
        geo_ref=geo_ref,
        tile_size_px=tile_size_px,
        tile_stride_px=tile_stride_px,
    )

    csv_path = region_dir / f"{region_id}.csv"
    if not csv_path.exists():
        csvs = sorted(region_dir.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No metadata CSV found in {region_dir}")
        csv_path = csvs[0]

    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}
    fname_col = cols.get("filename") or cols.get("image") or df.columns[0]
    lat_col = cols.get("lat") or cols.get("latitude")
    lon_col = cols.get("lon") or cols.get("longitude")
    height_col = cols.get("height") or cols.get("alt") or cols.get("altitude")

    # Sort by filename to guarantee chronological flight sequence order
    df = df.sort_values(by=fname_col).reset_index(drop=True)
    drone_dir = region_dir / "drone"

    samples: List[UAVSample] = []
    for idx, row in df.iterrows():
        fname = str(row[fname_col]).strip()
        img_path = drone_dir / fname
        if not img_path.exists():
            continue
        lat = float(row[lat_col])
        lon = float(row[lon_col])
        xm, ym = geo_ref.latlon_to_utm(lat, lon)
        col, r_px = geo_ref.latlon_to_pixel(lat, lon)
        height_m = float(row[height_col]) if height_col is not None else 150.0
        pos_tile = region_map.find_nearest_tile(xm, ym)
        samples.append(
            UAVSample(
                sample_id=f"{region_id}_{idx:05d}",
                region_id=region_id,
                frame_idx=int(idx),
                image_path=img_path,
                lat=lat,
                lon=lon,
                x_m=xm,
                y_m=ym,
                pixel_col=col,
                pixel_row=r_px,
                height_m=height_m,
                positive_tile_id=pos_tile.tile_id,
            )
        )

    return region_map, samples


def split_sequence_samples(
    samples: List[UAVSample],
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
) -> Tuple[List[UAVSample], List[UAVSample], List[UAVSample]]:
    """
    Split a chronological flight sequence into contiguous (train, val, test) blocks.

    Why contiguous blocks instead of random frame shuffling?
      1. Prevents data leakage: consecutive UAV frames overlap heavily on the ground.
      2. Keeps the test set as a true unbroken flight trajectory so our Historical
         Position Memory (Kalman filter) can track frame-to-frame motion realistically!
    """
    n = len(samples)
    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round(n * val_fraction)))
    n_train = max(1, n - n_val - n_test)
    train = samples[:n_train]
    val = samples[n_train : n_train + n_val]
    test = samples[n_train + n_val :]
    return train, val, test
