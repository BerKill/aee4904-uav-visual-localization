"""
Stage 3: Historical Position Memory — 2D Constant-Velocity Kalman Filter.

Why remember previous positions?
  A real UAV flies along a continuous trajectory — it cannot teleport 2 km
  between consecutive camera frames. By keeping a probabilistic memory of the
  UAV's recent position (x, y) and velocity (vx, vy) in local UTM meters:

    1. Spatial Prior for Stage 1 (Coarse Retrieval):
       Predicts where the UAV should be at frame t:
           p_hat_t = p_{t-1} + v_{t-1} * dt
       and tells the retriever to boost satellite tiles near `p_hat_t`.
       This resolves ambiguity over repetitive streets, farmland, or desert.

    2. Mahalanobis Outlier Gating for Stage 2 (Fine Matching):
       If a blurry/hazy frame accidentally matches the wrong building far away,
       the Mahalanobis distance exceeds `mahalanobis_gate` and the bad jump is
       REJECTED instead of corrupting the estimated trajectory.

    3. Automatic Lost-Track Recovery:
       If `max_missed_frames` consecutive frames have no valid match, the filter
       resets its prior so Stage 1 automatically performs a full global search
       to re-acquire the UAV's location!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class FilterOutput:
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    pos_std_m: float
    measurement_accepted: bool
    used_prior: bool
    relocalized: bool


class TemporalPositionFilter:
    """
    2D Constant-Velocity Kalman Filter for sequential UAV visual localization.

    State vector:
        x = [pos_x_m, pos_y_m, vel_x_mps, vel_y_mps]^T
    """

    def __init__(
        self,
        dt_sec: float = 1.0,
        process_noise_accel: float = 35.0,
        meas_noise_m: float = 20.0,
        mahalanobis_gate: float = 5.5,
        max_missed_frames: int = 5,
        base_prior_sigma_m: float = 300.0,
        max_jump_m: float = 480.0,
    ) -> None:
        self.dt = float(dt_sec)
        self.q_accel = float(process_noise_accel)
        self.meas_noise_m = float(meas_noise_m)
        self.mahalanobis_gate = float(mahalanobis_gate)
        self.max_missed_frames = int(max_missed_frames)
        self.base_prior_sigma_m = float(base_prior_sigma_m)
        self.max_jump_m = float(max_jump_m)

        # Measurement matrix H: we observe [pos_x_m, pos_y_m] from visual matching
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.R = np.eye(2, dtype=np.float64) * (self.meas_noise_m ** 2)

        self.reset()

    def reset(self) -> None:
        """Clear historical memory (triggers global search on next frame)."""
        self.initialized: bool = False
        self.state: Optional[np.ndarray] = None  # (4,)
        self.P: Optional[np.ndarray] = None      # (4, 4)
        self.missed_frames: int = 0

    def snapshot(self) -> dict:
        """Return a deep copy of internal filter state (for clean live re-evaluation)."""
        return {
            "initialized": self.initialized,
            "state": None if self.state is None else self.state.copy(),
            "P": None if self.P is None else self.P.copy(),
            "missed_frames": self.missed_frames,
        }

    def restore(self, snap: dict) -> None:
        """Restore filter state from a snapshot."""
        self.initialized = bool(snap["initialized"])
        self.state = None if snap["state"] is None else snap["state"].copy()
        self.P = None if snap["P"] is None else snap["P"].copy()
        self.missed_frames = int(snap["missed_frames"])

    def _F_and_Q(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """State transition matrix F and discrete white-noise acceleration Q."""
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        q = self.q_accel ** 2
        Q = q * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        return F, Q

    def predict(self, dt: Optional[float] = None) -> Tuple[Optional[Tuple[float, float]], float]:
        """
        Advance the historical state by one time step and return:
          (predicted_utm_xy or None, spatial_prior_sigma_m)

        If uninitialized or lost (missed_frames >= max_missed_frames), returns
        (None, inf) so Stage 1 performs an unconstrained global search.
        """
        if not self.initialized or self.missed_frames >= self.max_missed_frames:
            return None, float("inf")

        step_dt = self.dt if dt is None else float(dt)
        F, Q = self._F_and_Q(step_dt)
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

        # Expand search prior gracefully with filter uncertainty
        pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
        prior_sigma = max(self.base_prior_sigma_m, 3.0 * pos_std)
        return (float(self.state[0]), float(self.state[1])), prior_sigma

    def mahalanobis_distance(self, meas_utm: Tuple[float, float]) -> float:
        """
        Compute the Mahalanobis distance of a candidate position (x_m, y_m)
        from the current Kalman predicted state, using the exact 2D innovation
        covariance S = H P H^T + R. Returns 0.0 if filter is uninitialized.
        """
        if not self.initialized or self.missed_frames >= self.max_missed_frames:
            return 0.0
        z = np.array([meas_utm[0], meas_utm[1]], dtype=np.float64)
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        S_inv = np.linalg.inv(S)
        return float(np.sqrt(max(0.0, float(y.T @ S_inv @ y))))

    def update(
        self,
        meas_utm: Optional[Tuple[float, float]],
        meas_confidence_scale: float = 1.0,
        allow_reinit: bool = True,
    ) -> Optional[FilterOutput]:
        """
        Fuse a new visual position measurement (x_m, y_m) into the filter.

        - If `meas_utm` is None (matching failed), we coast on the motion model.
        - If `meas_utm` fails the physical jump guard or Mahalanobis outlier gate,
          we reject it and coast — protecting the trajectory from false matches.
        - If the filter was lost (missed_frames >= max_missed_frames), only a
          high-confidence visual lock (`allow_reinit=True`) is allowed to re-initialize
          the tracker, preventing weak false matches over forest/water from hijacking
          the trajectory!
        """
        relocalized = False

        # Case A: Filter not yet initialized (or lost track and re-acquiring)
        if not self.initialized or self.missed_frames >= self.max_missed_frames:
            if meas_utm is None or (self.initialized and not allow_reinit):
                # If already initialized (lost track) and new match is weak, keep coasting
                # instead of jumping to a weak false match!
                if self.initialized and self.state is not None:
                    self.state[2] *= 0.80
                    self.state[3] *= 0.80
                    pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
                    return FilterOutput(
                        x_m=float(self.state[0]),
                        y_m=float(self.state[1]),
                        vx_mps=float(self.state[2]),
                        vy_mps=float(self.state[3]),
                        pos_std_m=pos_std,
                        measurement_accepted=False,
                        used_prior=True,
                        relocalized=False,
                    )
                return None
            relocalized = self.initialized  # True if recovering from lost track
            self.state = np.array([meas_utm[0], meas_utm[1], 0.0, 0.0], dtype=np.float64)
            # Initial uncertainty: moderate position std, generous velocity std (150 m/step)
            self.P = np.diag([self.meas_noise_m ** 2, self.meas_noise_m ** 2, 150.0 ** 2, 150.0 ** 2])
            self.initialized = True
            self.missed_frames = 0
            pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
            return FilterOutput(
                x_m=float(self.state[0]),
                y_m=float(self.state[1]),
                vx_mps=0.0,
                vy_mps=0.0,
                pos_std_m=pos_std,
                measurement_accepted=True,
                used_prior=False,
                relocalized=relocalized,
            )

        # Case B: No visual measurement this frame -> coast on motion prediction (slightly damped)
        if meas_utm is None:
            self.missed_frames += 1
            self.state[2] *= 0.85
            self.state[3] *= 0.85
            pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
            return FilterOutput(
                x_m=float(self.state[0]),
                y_m=float(self.state[1]),
                vx_mps=float(self.state[2]),
                vy_mps=float(self.state[3]),
                pos_std_m=pos_std,
                measurement_accepted=False,
                used_prior=True,
                relocalized=False,
            )

        # Case C: Validate measurement via BOTH hard physical jump guard AND Mahalanobis gate
        z = np.array([meas_utm[0], meas_utm[1]], dtype=np.float64)
        R_eff = self.R * max(0.25, float(meas_confidence_scale))
        y = z - self.H @ self.state                # Innovation (residual)
        euclid_jump_m = float(np.hypot(y[0], y[1]))
        S = self.H @ self.P @ self.H.T + R_eff     # Innovation covariance
        S_inv = np.linalg.inv(S)
        mahal_dist = float(np.sqrt(max(0.0, float(y.T @ S_inv @ y))))

        if euclid_jump_m > self.max_jump_m or mahal_dist > self.mahalanobis_gate:
            # Outlier detected! Reject impossible jump and coast on motion model.
            self.missed_frames += 1
            self.state[2] *= 0.85
            self.state[3] *= 0.85
            pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
            return FilterOutput(
                x_m=float(self.state[0]),
                y_m=float(self.state[1]),
                vx_mps=float(self.state[2]),
                vy_mps=float(self.state[3]),
                pos_std_m=pos_std,
                measurement_accepted=False,
                used_prior=True,
                relocalized=False,
            )

        # Standard Kalman update (Joseph form for numerical stability)
        K = self.P @ self.H.T @ S_inv
        I = np.eye(4, dtype=np.float64)
        self.state = self.state + K @ y
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ R_eff @ K.T
        self.missed_frames = 0

        pos_std = float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
        return FilterOutput(
            x_m=float(self.state[0]),
            y_m=float(self.state[1]),
            vx_mps=float(self.state[2]),
            vy_mps=float(self.state[3]),
            pos_std_m=pos_std,
            measurement_accepted=True,
            used_prior=True,
            relocalized=False,
        )
