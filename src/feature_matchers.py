"""
Stage 2: Fine Feature Matching + RANSAC Geometric Verification.

Compares classical image-processing feature matchers against a modern pretrained
deep feature matcher, all completely HEADING-FREE (0..360 deg rotation invariant):

  1. SIFT  (Classical, OpenCV): inherently rotation & scale invariant!
  2. ORB   (Classical, OpenCV): fast binary keypoints, oriented BRIEF descriptors.
  3. LightGlue + DISK (Pretrained Deep Learning via Kornia on GPU):
     Learned keypoints + Transformer-based feature matching. Because learned
     keypoints can be sensitive to large 90-180 deg rotations, we optionally test
     4 cardinal rotations (0, 90, 180, 270 deg) and pick the highest-inlier match!

Geometric Verification:
  Given matched 2D point pairs (pts_uav -> pts_sat), we run RANSAC to fit a
  2D similarity transform (`cv2.estimateAffinePartial2D`, which models rotation,
  uniform scale, and translation — ideal for downward-looking UAV imagery) and
  project the UAV image center into the satellite tile to obtain exact (col, row).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


@dataclass
class MatchResult:
    success: bool
    num_raw_matches: int
    num_inliers: int
    pred_tile_col: Optional[float] = None   # Predicted UAV center x inside tile
    pred_tile_row: Optional[float] = None   # Predicted UAV center y inside tile
    estimated_rot_deg: Optional[float] = None
    estimated_scale: Optional[float] = None
    pts_uav: Optional[np.ndarray] = None    # (M, 2) inlier keypoints in UAV image
    pts_sat: Optional[np.ndarray] = None    # (M, 2) inlier keypoints in Sat tile
    transform_2x3: Optional[np.ndarray] = None


def _verify_and_localize(
    pts_uav: np.ndarray,
    pts_sat: np.ndarray,
    uav_shape_hw: Tuple[int, int],
    sat_shape_hw: Tuple[int, int],
    ransac_thresh_px: float = 5.0,
    min_inliers: int = 12,
    scale_bounds: Tuple[float, float] = (0.15, 6.0),
) -> MatchResult:
    """
    Run RANSAC similarity transform estimation on matched keypoints and project
    the UAV image center onto the satellite tile.
    """
    n_raw = len(pts_uav)
    if n_raw < max(4, min_inliers):
        return MatchResult(success=False, num_raw_matches=n_raw, num_inliers=0)

    M, inliers = cv2.estimateAffinePartial2D(
        pts_uav.astype(np.float32),
        pts_sat.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh_px,
        maxIters=3000,
        confidence=0.995,
    )
    if M is None or inliers is None:
        return MatchResult(success=False, num_raw_matches=n_raw, num_inliers=0)

    mask = inliers.ravel().astype(bool)
    n_inliers = int(mask.sum())
    if n_inliers < min_inliers:
        return MatchResult(success=False, num_raw_matches=n_raw, num_inliers=n_inliers)

    # Extract scale & rotation from similarity matrix [[a, -b, tx], [b, a, ty]]
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if not (scale_bounds[0] <= scale <= scale_bounds[1]):
        return MatchResult(success=False, num_raw_matches=n_raw, num_inliers=n_inliers)

    uh, uw = uav_shape_hw
    sh, sw = sat_shape_hw
    center_uav = np.array([uw / 2.0, uh / 2.0, 1.0], dtype=np.float64)
    pred_xy = M @ center_uav
    px, py = float(pred_xy[0]), float(pred_xy[1])

    # Sanity check: predicted center must lie reasonably near/inside the tile
    margin = 0.25 * max(sh, sw)
    if not (-margin <= px <= sw + margin and -margin <= py <= sh + margin):
        return MatchResult(success=False, num_raw_matches=n_raw, num_inliers=n_inliers)

    return MatchResult(
        success=True,
        num_raw_matches=n_raw,
        num_inliers=n_inliers,
        pred_tile_col=px,
        pred_tile_row=py,
        estimated_rot_deg=rot_deg,
        estimated_scale=scale,
        pts_uav=pts_uav[mask],
        pts_sat=pts_sat[mask],
        transform_2x3=M,
    )


class ClassicalFeatureMatcher:
    """OpenCV SIFT or ORB feature matcher with Lowe's ratio test + RANSAC."""

    def __init__(
        self,
        method: str = "sift",
        max_keypoints: int = 2048,
        ratio_threshold: float = 0.75,
        ransac_thresh_px: float = 5.0,
        min_inliers: int = 12,
    ) -> None:
        self.method = method.lower()
        self.ratio_threshold = ratio_threshold
        self.ransac_thresh_px = ransac_thresh_px
        self.min_inliers = min_inliers

        if self.method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=max_keypoints)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif self.method == "orb":
            self.detector = cv2.ORB_create(nfeatures=max_keypoints)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            raise ValueError(f"Unsupported classical matcher: {method}")

    def match(self, uav_rgb: np.ndarray, sat_rgb: np.ndarray) -> MatchResult:
        uav_gray = cv2.cvtColor(uav_rgb, cv2.COLOR_RGB2GRAY)
        sat_gray = cv2.cvtColor(sat_rgb, cv2.COLOR_RGB2GRAY)

        kp1, des1 = self.detector.detectAndCompute(uav_gray, None)
        kp2, des2 = self.detector.detectAndCompute(sat_gray, None)
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return MatchResult(success=False, num_raw_matches=0, num_inliers=0)

        knn = self.matcher.knnMatch(des1, des2, k=2)
        pts1, pts2 = [], []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio_threshold * n.distance:
                pts1.append(kp1[m.queryIdx].pt)
                pts2.append(kp2[m.trainIdx].pt)

        if not pts1:
            return MatchResult(success=False, num_raw_matches=0, num_inliers=0)

        return _verify_and_localize(
            np.array(pts1, dtype=np.float32),
            np.array(pts2, dtype=np.float32),
            uav_rgb.shape[:2],
            sat_rgb.shape[:2],
            ransac_thresh_px=self.ransac_thresh_px,
            min_inliers=self.min_inliers,
        )


class LightGlueDeepMatcher:
    """
    Pretrained deep local feature matcher: DISK keypoints + LightGlue Transformer
    (from `kornia.feature`), running on GPU.

    When `check_4_rotations=True`, tests 0/90/180/270 deg rotations of the UAV
    image so matching succeeds even when UAV heading is completely unknown!
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        max_keypoints: int = 1024,
        ransac_thresh_px: float = 5.0,
        min_inliers: int = 12,
        check_4_rotations: bool = True,
        max_side_px: int = 512,
    ) -> None:
        import kornia.feature as KF

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_keypoints = max_keypoints
        self.ransac_thresh_px = ransac_thresh_px
        self.min_inliers = min_inliers
        self.check_4_rotations = check_4_rotations
        self.max_side_px = max_side_px

        self.extractor = KF.DISK.from_pretrained("depth").to(self.device).eval()
        self.matcher = KF.LightGlueMatcher("disk").to(self.device).eval()

    def _prep_tensor(self, img_rgb: np.ndarray) -> Tuple[torch.Tensor, float]:
        """Resize image so its longest side <= max_side_px and divisible by 16."""
        h, w = img_rgb.shape[:2]
        scale = min(1.0, self.max_side_px / float(max(h, w)))
        nh = max(32, (int(round(h * scale)) // 16) * 16)
        nw = max(32, (int(round(w * scale)) // 16) * 16)
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        return t.to(self.device), (w / nw, h / nh)

    @torch.no_grad()
    def _match_single(
        self, uav_rgb: np.ndarray, sat_rgb: np.ndarray
    ) -> MatchResult:
        import kornia.feature as KF

        t1, (sx1, sy1) = self._prep_tensor(uav_rgb)
        t2, (sx2, sy2) = self._prep_tensor(sat_rgb)

        f1 = self.extractor(t1, self.max_keypoints, pad_if_not_divisible=True)[0]
        f2 = self.extractor(t2, self.max_keypoints, pad_if_not_divisible=True)[0]

        if len(f1.keypoints) < 4 or len(f2.keypoints) < 4:
            return MatchResult(success=False, num_raw_matches=0, num_inliers=0)

        lafs1 = KF.laf_from_center_scale_ori(f1.keypoints[None])
        lafs2 = KF.laf_from_center_scale_ori(f2.keypoints[None])

        _, idxs = self.matcher(f1.descriptors, f2.descriptors, lafs1, lafs2)
        if len(idxs) < 4:
            return MatchResult(success=False, num_raw_matches=len(idxs), num_inliers=0)

        pts1 = f1.keypoints[idxs[:, 0]].cpu().numpy()
        pts2 = f2.keypoints[idxs[:, 1]].cpu().numpy()
        # Map back to original image pixel coordinates
        pts1[:, 0] *= sx1
        pts1[:, 1] *= sy1
        pts2[:, 0] *= sx2
        pts2[:, 1] *= sy2

        return _verify_and_localize(
            pts1,
            pts2,
            uav_rgb.shape[:2],
            sat_rgb.shape[:2],
            ransac_thresh_px=self.ransac_thresh_px,
            min_inliers=self.min_inliers,
        )

    def match(self, uav_rgb: np.ndarray, sat_rgb: np.ndarray) -> MatchResult:
        if not self.check_4_rotations:
            return self._match_single(uav_rgb, sat_rgb)

        rotations = [
            (0, uav_rgb),
            (90, cv2.rotate(uav_rgb, cv2.ROTATE_90_CLOCKWISE)),
            (180, cv2.rotate(uav_rgb, cv2.ROTATE_180)),
            (270, cv2.rotate(uav_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ]
        best = MatchResult(success=False, num_raw_matches=0, num_inliers=0)
        for angle_cw, rot_img in rotations:
            res = self._match_single(rot_img, sat_rgb)
            if res.num_inliers > best.num_inliers:
                best = res
                # Early stop if we already have a rock-solid match
                if best.success and best.num_inliers >= 60:
                    break
        return best


def create_matcher(
    name: str,
    device: Optional[torch.device] = None,
    max_keypoints: int = 2048,
    ratio_threshold: float = 0.75,
    ransac_thresh_px: float = 5.0,
    min_inliers: int = 12,
    check_4_rotations: bool = True,
):
    """Factory returning a unified matcher with `.match(uav_rgb, sat_rgb)`."""
    name = name.lower()
    if name in ("sift", "orb"):
        return ClassicalFeatureMatcher(
            method=name,
            max_keypoints=max_keypoints,
            ratio_threshold=ratio_threshold,
            ransac_thresh_px=ransac_thresh_px,
            min_inliers=min_inliers,
        )
    if name == "lightglue":
        return LightGlueDeepMatcher(
            device=device,
            max_keypoints=min(max_keypoints, 1024),
            ransac_thresh_px=ransac_thresh_px,
            min_inliers=min_inliers,
            check_4_rotations=check_4_rotations,
        )
    raise ValueError(f"Unknown matcher '{name}'. Choose from: sift, orb, lightglue.")
