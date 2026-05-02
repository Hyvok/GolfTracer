"""Parametric polynomial fit of the ball trajectory.

Clicks are transformed into the stabilized impact-frame coordinate system
(using the cumulative homography for each click's frame). Then ``x(t)`` is
fit as a line and ``y(t)`` as a quadratic, both **constrained** to pass
exactly through the first and last clicked frames. Interior clicks fit only
the remaining free parameter (the quadratic curvature) via least squares.

Why constrain the boundaries: an unconstrained quadratic least-squares fit
to a long, slightly non-quadratic trajectory (real flights have perspective
distortion so apparent ``y(t)`` isn't perfectly parabolic) overshoots at the
ends, making the rendered trace start above the tee and end past the ball.
Anchoring the endpoints removes that boundary error while still smoothing
the noisy interior clicks.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TrajectoryFit:
    fit_x: np.ndarray
    fit_y: np.ndarray
    t_first: int
    t_last: int

    def evaluate(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.polyval(self.fit_x, t)
        y = np.polyval(self.fit_y, t)
        return np.atleast_1d(x), np.atleast_1d(y)


def stabilize_clicks(clicks: np.ndarray, homographies: np.ndarray) -> np.ndarray:
    """Map clicks (N,3 with frame_idx,x,y) to the stabilized impact-frame coord system.

    Returns array shape (N, 3) with columns (frame_idx, x_stab, y_stab).
    """
    if clicks.size == 0:
        return clicks.copy()

    out = np.empty_like(clicks, dtype=np.float64)
    for i, (frame_idx, x, y) in enumerate(clicks):
        f = int(frame_idx)
        H = homographies[f]
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pt, H.astype(np.float64))
        out[i, 0] = f
        out[i, 1] = float(warped[0, 0, 0])
        out[i, 2] = float(warped[0, 0, 1])
    return out


def fit_trajectory(stab_clicks: np.ndarray) -> TrajectoryFit:
    """Fit a boundary-constrained linear x(t) and quadratic y(t).

    The polynomial is forced to pass through the first and last stabilized
    clicks; interior clicks fit only the curvature of y(t) via least squares.
    """
    if stab_clicks.shape[0] < 3:
        raise ValueError(
            f"need at least 3 clicks to fit y(t) quadratic; got {stab_clicks.shape[0]}"
        )
    sorted_clicks = stab_clicks[stab_clicks[:, 0].argsort()]
    t = sorted_clicks[:, 0].astype(np.float64)
    x = sorted_clicks[:, 1].astype(np.float64)
    y = sorted_clicks[:, 2].astype(np.float64)

    t0, t1 = float(t[0]), float(t[-1])
    if t1 == t0:
        raise ValueError("clicks span zero frames; cannot fit")

    # x(t): line through (t0, x[0]) and (t1, x[-1]). Interior clicks ignored —
    # for a down-the-line follow-cam the apparent horizontal drift is
    # essentially linear and forcing the endpoints removes overshoot.
    slope_x = (x[-1] - x[0]) / (t1 - t0)
    intercept_x = x[0] - slope_x * t0
    fit_x = np.array([slope_x, intercept_x], dtype=np.float64)

    # y(t) = y_linear(t) + a * (t - t0)(t - t1)
    # The basis (t - t0)(t - t1) vanishes at the endpoints, so the curve
    # passes through (t0, y[0]) and (t1, y[-1]) for any `a`. Solve for `a`
    # by least squares on the full dataset (boundary contributions are 0).
    slope_y = (y[-1] - y[0]) / (t1 - t0)
    intercept_y = y[0] - slope_y * t0
    y_linear = slope_y * t + intercept_y
    basis = (t - t0) * (t - t1)
    denom = float(basis @ basis)
    a = float(basis @ (y - y_linear)) / denom if denom > 0 else 0.0

    # Expand y(t) = a*(t-t0)(t-t1) + slope_y*t + intercept_y to coefficients
    # in standard np.polyval order (highest degree first).
    fit_y = np.array(
        [
            a,
            -a * (t0 + t1) + slope_y,
            a * t0 * t1 + intercept_y,
        ],
        dtype=np.float64,
    )

    return TrajectoryFit(
        fit_x=fit_x,
        fit_y=fit_y,
        t_first=int(t0),
        t_last=int(t1),
    )
