"""Smoothing-spline fit of the ball trajectory.

Clicks are transformed into the stabilized impact-frame coordinate system
(via the cumulative homography for each click's frame). Then ``x(t)`` and
``y(t)`` are each fit with a cubic ``UnivariateSpline``.

Why a smoothing spline (vs. a global polynomial):
- A global quadratic averages out the apex-region super-curvature that
  perspective foreshortening produces — visible as a slight trace-vs-ball
  lag in down-the-line shots.
- A global cubic has too much freedom on noise-dominated clicks and produces
  bizarre shapes (the trace overshoots into the sky).
- A spline is locally adaptive: a noisy click at frame 30 doesn't distort
  the curve at frame 80. The smoothing factor ``s`` trades off how closely
  the spline follows the clicks vs. how smooth it is — low ``s`` interpolates
  through every click (wobbly), high ``s`` collapses toward a low-order fit.

Endpoint anchoring uses very high weights on the first and last clicks
(``BOUNDARY_WEIGHT``); scipy's smoothing constraint is ``sum((w_i * r_i)^2)
<= s``, so weights of ``1e6`` force the spline through the boundary clicks
to sub-pixel precision regardless of ``s``.

Robustness: after the initial fit, per-click 2D residuals are used to
downweight clear outliers (Tukey biweight against median residual) and
the spline is refit. Two iterations is enough to mostly stabilize.
This catches the "user marked the club tip 30 px off the hosel on one
frame" case without needing the smoothing factor cranked up high enough
to cut through real fast-motion curvature.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline

BOUNDARY_WEIGHT = 1.0e6
MIN_CLICKS_FOR_FIT = 4

# Robust reweighting: number of IRLS passes after the initial fit, and the
# Tukey biweight cutoff in units of median residual. c=6 means clicks with
# residual > 6× the median get weight 0 (excluded); 1× to 6× get a smooth
# falloff; below the median, full weight.
ROBUST_ITERATIONS = 2
ROBUST_CUTOFF = 6.0
# Floor on the residual scale (px) so a near-perfect fit can't drive the
# scale to ~0 and cut every interior click as an "outlier."
ROBUST_SCALE_FLOOR = 0.5


@dataclass
class TrajectoryFit:
    spline_x: UnivariateSpline
    spline_y: UnivariateSpline
    t_first: int
    t_last: int
    smoothing: float

    def evaluate(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.spline_x(t)
        y = self.spline_y(t)
        return np.atleast_1d(x), np.atleast_1d(y)

    def velocity(self, t: float | np.ndarray) -> np.ndarray:
        dx = self.spline_x.derivative()(t)
        dy = self.spline_y.derivative()(t)
        return np.sqrt(dx**2 + dy**2)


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


def fit_trajectory(
    stab_clicks: np.ndarray,
    smoothing: float | None = None,
) -> TrajectoryFit:
    """Fit cubic smoothing splines x(t), y(t) anchored at the first and last clicks.

    ``smoothing``: scipy ``UnivariateSpline`` ``s`` parameter — the upper bound
    on the weighted sum of squared residuals. ``None`` uses scipy's default
    (``s = n_clicks``) which assumes ~1-unit click noise.
    """
    if stab_clicks.shape[0] < MIN_CLICKS_FOR_FIT:
        raise ValueError(
            f"need at least {MIN_CLICKS_FOR_FIT} clicks for the spline; "
            f"got {stab_clicks.shape[0]}"
        )
    sorted_clicks = stab_clicks[stab_clicks[:, 0].argsort()]
    t = sorted_clicks[:, 0].astype(np.float64)
    x = sorted_clicks[:, 1].astype(np.float64)
    y = sorted_clicks[:, 2].astype(np.float64)

    if t[0] == t[-1]:
        raise ValueError("clicks span zero frames; cannot fit")

    n = t.shape[0]
    base_weights = np.ones(n, dtype=np.float64)
    base_weights[0] = BOUNDARY_WEIGHT
    base_weights[-1] = BOUNDARY_WEIGHT

    s = float(n) if smoothing is None else float(smoothing)
    k = min(3, n - 1)

    weights = base_weights
    spline_x = UnivariateSpline(t, x, w=weights, s=s, k=k)
    spline_y = UnivariateSpline(t, y, w=weights, s=s, k=k)

    # Iteratively reweight by per-click 2D residual relative to the median.
    # Boundary clicks are skipped — they're anchored, contribute zero residual,
    # and would bias the scale estimate toward zero.
    for _ in range(ROBUST_ITERATIONS):
        rx = x - spline_x(t)
        ry = y - spline_y(t)
        r = np.sqrt(rx * rx + ry * ry)
        interior_r = r[1:-1] if n >= 3 else r
        scale = max(float(np.median(interior_r)), ROBUST_SCALE_FLOOR)
        c = ROBUST_CUTOFF * scale
        u = np.minimum(r / c, 1.0)
        robust = (1.0 - u * u) ** 2
        # Don't override the boundary anchors.
        robust[0] = 1.0
        robust[-1] = 1.0
        weights = base_weights * robust
        spline_x = UnivariateSpline(t, x, w=weights, s=s, k=k)
        spline_y = UnivariateSpline(t, y, w=weights, s=s, k=k)

    return TrajectoryFit(
        spline_x=spline_x,
        spline_y=spline_y,
        t_first=int(t[0]),
        t_last=int(t[-1]),
        smoothing=s,
    )
