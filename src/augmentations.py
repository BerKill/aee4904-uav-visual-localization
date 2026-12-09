"""
Synthetic flight & imaging condition stress-test degradations.

Applies controlled perturbations to onboard UAV images so we can systematically
evaluate how each localization method degrades under:
  - Unknown heading / arbitrary rotation (0..360 deg)
  - Scale / altitude shifts (simulating flying higher or lower)
  - Atmospheric haze / fog (Koschmieder airlight blending)
  - Illumination / brightness & contrast shifts (dusk, clouds, glare)
  - Motion blur & Gaussian sensor noise (fast flight, high ISO)
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_rotation(img_rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate an image counter-clockwise around its center by `angle_deg`,
    cropping cleanly to avoid black border corners when angle is not a multiple of 90.
    """
    if abs(angle_deg % 360.0) < 1e-6:
        return img_rgb.copy()
    h, w = img_rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    return rotated


def apply_scale(img_rgb: np.ndarray, scale: float) -> np.ndarray:
    """
    Simulate altitude change by zooming in (scale > 1, lower altitude) or
    zooming out (scale < 1, higher altitude) while keeping output shape fixed.
    """
    if abs(scale - 1.0) < 1e-4:
        return img_rgb.copy()
    h, w = img_rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, 0.0, scale)
    return cv2.warpAffine(
        img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


def apply_haze(
    img_rgb: np.ndarray,
    haze_strength: float,
    airlight: tuple[int, int, int] = (220, 228, 238),
) -> np.ndarray:
    """
    Simulate atmospheric haze/fog via Koschmieder's model:
        I_hazy = (1 - alpha) * I + alpha * A
    where `haze_strength` (alpha) is in [0.0, 0.85].
    """
    alpha = float(np.clip(haze_strength, 0.0, 0.85))
    if alpha < 1e-4:
        return img_rgb.copy()
    arr = img_rgb.astype(np.float32)
    air = np.array(airlight, dtype=np.float32).reshape(1, 1, 3)
    out = (1.0 - alpha) * arr + alpha * air
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_brightness(img_rgb: np.ndarray, factor: float) -> np.ndarray:
    """Scale image luminance by `factor` (< 1.0 darker / dusk, > 1.0 brighter)."""
    if abs(factor - 1.0) < 1e-4:
        return img_rgb.copy()
    out = img_rgb.astype(np.float32) * float(factor)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_motion_blur_and_noise(
    img_rgb: np.ndarray,
    kernel_size: int = 0,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply directional motion blur (kernel_size > 1) and additive Gaussian noise."""
    out = img_rgb.copy()
    if kernel_size and kernel_size >= 3:
        k = int(kernel_size) | 1  # ensure odd
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)
    if noise_sigma > 0.0:
        gen = rng if rng is not None else np.random.default_rng(42)
        noise = gen.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def apply_condition(
    img_rgb: np.ndarray,
    rotation_deg: float = 0.0,
    scale: float = 1.0,
    haze: float = 0.0,
    brightness: float = 1.0,
    blur_kernel: int = 0,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compose multiple flight/imaging degradations in realistic order."""
    out = apply_rotation(img_rgb, rotation_deg)
    out = apply_scale(out, scale)
    out = apply_haze(out, haze)
    out = apply_brightness(out, brightness)
    out = apply_motion_blur_and_noise(out, blur_kernel, noise_sigma, rng=rng)
    return out
