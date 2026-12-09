"""
Geospatial coordinate utilities for Satellite-UAV Visual Localization.

Handles conversions between:
  1. Satellite image pixels (col, row)
  2. WGS-84 geographic coordinates (lat, lon) in degrees
  3. Local metric UTM coordinates (x_m, y_m) in meters (used by the Kalman filter
     and for computing Euclidean distances cleanly)
  4. Haversine geodesic distance in meters directly on WGS-84 (lat, lon)

Supports both full GeoTIFF affine transforms (via rasterio) and bounding-box
linear interpolation (used by UAV-VisLoc's `satellite_coordinates_range.csv`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from pyproj import Transformer


EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS-84 (lat, lon) points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def utm_epsg_from_latlon(lat: float, lon: float) -> int:
    """Return the WGS-84 UTM EPSG code for a given (lat, lon)."""
    zone = int((lon + 180.0) // 6.0) + 1
    return (32600 if lat >= 0 else 32700) + zone


@dataclass
class GeoBounds:
    """Geographic bounding box of a satellite image (north-up)."""

    lt_lat: float  # Left-top (north-west) latitude
    lt_lon: float  # Left-top (north-west) longitude
    rb_lat: float  # Right-bottom (south-east) latitude
    rb_lon: float  # Right-bottom (south-east) longitude
    width_px: int
    height_px: int


class GeoReference:
    """
    Maps between satellite map pixel coordinates (col, row), WGS-84 (lat, lon),
    and local UTM meters (x_m, y_m).

    Works in two modes:
      - `from_geotiff(path)`: reads CRS & affine transform directly via rasterio.
      - `from_bounds(bounds)`: uses (lt_lat, lt_lon, rb_lat, rb_lon) bounding box
        (standard for UAV-VisLoc's `satellite_coordinates_range.csv`).
    """

    def __init__(
        self,
        bounds: GeoBounds,
        rasterio_transform=None,
        rasterio_crs=None,
    ) -> None:
        self.bounds = bounds
        self._transform = rasterio_transform
        self._crs = rasterio_crs

        center_lat = 0.5 * (bounds.lt_lat + bounds.rb_lat)
        center_lon = 0.5 * (bounds.lt_lon + bounds.rb_lon)
        self.utm_epsg = utm_epsg_from_latlon(center_lat, center_lon)

        self._ll_to_utm = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{self.utm_epsg}", always_xy=True
        )
        self._utm_to_ll = Transformer.from_crs(
            f"EPSG:{self.utm_epsg}", "EPSG:4326", always_xy=True
        )

        self._crs_to_ll = None
        self._ll_to_crs = None
        if rasterio_crs is not None:
            self._crs_to_ll = Transformer.from_crs(
                rasterio_crs, "EPSG:4326", always_xy=True
            )
            self._ll_to_crs = Transformer.from_crs(
                "EPSG:4326", rasterio_crs, always_xy=True
            )

        # Approximate Ground Sample Distance (meters per pixel)
        map_w_m = haversine_m(center_lat, bounds.lt_lon, center_lat, bounds.rb_lon)
        map_h_m = haversine_m(bounds.lt_lat, center_lon, bounds.rb_lat, center_lon)
        self.gsd_x_m = map_w_m / max(1, bounds.width_px)
        self.gsd_y_m = map_h_m / max(1, bounds.height_px)
        self.gsd_m = 0.5 * (self.gsd_x_m + self.gsd_y_m)

    @classmethod
    def from_bounds(
        cls,
        lt_lat: float,
        lt_lon: float,
        rb_lat: float,
        rb_lon: float,
        width_px: int,
        height_px: int,
    ) -> "GeoReference":
        bounds = GeoBounds(
            lt_lat=lt_lat,
            lt_lon=lt_lon,
            rb_lat=rb_lat,
            rb_lon=rb_lon,
            width_px=width_px,
            height_px=height_px,
        )
        return cls(bounds=bounds)

    @classmethod
    def from_geotiff(cls, tif_path: str | Path) -> "GeoReference":
        import rasterio

        with rasterio.open(tif_path) as src:
            width_px, height_px = src.width, src.height
            transform = src.transform
            crs = src.crs
            if crs is None:
                raise ValueError(f"GeoTIFF {tif_path} has no CRS metadata; use from_bounds().")
            to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            x_lt, y_lt = transform * (0.0, 0.0)
            x_rb, y_rb = transform * (float(width_px), float(height_px))
            lt_lon, lt_lat = to_ll.transform(x_lt, y_lt)
            rb_lon, rb_lat = to_ll.transform(x_rb, y_rb)

        bounds = GeoBounds(
            lt_lat=lt_lat,
            lt_lon=lt_lon,
            rb_lat=rb_lat,
            rb_lon=rb_lon,
            width_px=width_px,
            height_px=height_px,
        )
        return cls(bounds=bounds, rasterio_transform=transform, rasterio_crs=crs)

    def pixel_to_latlon(self, col: float, row: float) -> Tuple[float, float]:
        """Convert satellite image pixel (col, row) -> WGS-84 (lat, lon)."""
        if self._transform is not None and self._crs_to_ll is not None:
            x_crs, y_crs = self._transform * (float(col), float(row))
            lon, lat = self._crs_to_ll.transform(x_crs, y_crs)
            return float(lat), float(lon)

        u = float(col) / max(1, self.bounds.width_px)
        v = float(row) / max(1, self.bounds.height_px)
        lon = self.bounds.lt_lon + u * (self.bounds.rb_lon - self.bounds.lt_lon)
        lat = self.bounds.lt_lat + v * (self.bounds.rb_lat - self.bounds.lt_lat)
        return float(lat), float(lon)

    def latlon_to_pixel(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert WGS-84 (lat, lon) -> satellite image pixel (col, row)."""
        if self._transform is not None and self._ll_to_crs is not None:
            x_crs, y_crs = self._ll_to_crs.transform(float(lon), float(lat))
            col, row = (~self._transform) * (x_crs, y_crs)
            return float(col), float(row)

        u = (float(lon) - self.bounds.lt_lon) / (self.bounds.rb_lon - self.bounds.lt_lon)
        v = (float(lat) - self.bounds.lt_lat) / (self.bounds.rb_lat - self.bounds.lt_lat)
        return float(u * self.bounds.width_px), float(v * self.bounds.height_px)

    def latlon_to_utm(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert WGS-84 (lat, lon) -> metric UTM (easting_m, northing_m)."""
        x_m, y_m = self._ll_to_utm.transform(float(lon), float(lat))
        return float(x_m), float(y_m)

    def utm_to_latlon(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert metric UTM (easting_m, northing_m) -> WGS-84 (lat, lon)."""
        lon, lat = self._utm_to_ll.transform(float(x_m), float(y_m))
        return float(lat), float(lon)

    def pixel_to_utm(self, col: float, row: float) -> Tuple[float, float]:
        """Convert satellite pixel (col, row) -> metric UTM (easting_m, northing_m)."""
        lat, lon = self.pixel_to_latlon(col, row)
        return self.latlon_to_utm(lat, lon)
