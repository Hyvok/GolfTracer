"""Parametric polynomial fit of the ball trajectory.

Clicks are transformed into the stabilized impact-frame coordinate system
(using the cumulative homography for each click's frame). Then ``x(t)`` is
fit as a line and ``y(t)`` as a **cubic**, both constrained to pass exactly
through the first and last clicked frames. Interior clicks fit only the
remaining free parameters (one for x: ignored — line is fully determined;
two for y: cubic curvature) via least squares.

Why cubic for y: a quadratic ``y(t)`` is the natural physics model (gravity
gives a parabolic vertical trajectory), but the camera projects the 3D path
through a perspective transform — as the ball recedes from the camera in a
down-the-line view, its apparent vertical motion *decelerates faster* than a
pure parabola, especially near apex. A least-squares quadratic fit averages
this out and the trace head sits a few pixels behind the actual ball during
apex frames; with the camera tilting up to follow the ball that reads as
the trace "lagging the camera." Cubic adds enough flexibility to track the
super-quadratic curvature without the wobble of a pass-through spline.

Why constrain the boundaries: an unconstrained polynomial fit to noisy
clicks overshoots at the ends — the rendered trace starts above the tee
and extends past the last clicked ball. Anchoring at the first and last
clicks removes that boundary error.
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
    """Fit a boundary-constrained linear x(t) and cubic y(t).

    The polynomial is forced to pass through the first and last stabilized
    clicks; interior clicks fit the cubic curvature of y(t) via least squares.
    Falls back to quadratic-only y(t) when there are exactly 3 clicks (only
    one interior point — not enough to fit two coefficients).
    """
    if stab_clicks.shape[0] < 3:
        raise ValueError(
            f"need at least 3 clicks to fit y(t); got {stab_clicks.shape[0]}"
        )
    sorted_clicks = stab_clicks[stab_clicks[:, 0].argsort()]
    t = sorted_clicks[:, 0].astype(np.float64)
    x = sorted_clicks[:, 1].astype(np.float64)
    y = sorted_clicks[:, 2].astype(np.float64)

    t0, t1 = float(t[0]), float(t[-1])
    if t1 == t0:
        raise ValueError("clicks span zero frames; cannot fit")

    # x(t): line through (t0, x[0]) and (t1, x[-1]). Interior ignored.
    slope_x = (x[-1] - x[0]) / (t1 - t0)
    intercept_x = x[0] - slope_x * t0
    fit_x = np.array([slope_x, intercept_x], dtype=np.float64)

    # y(t) = y_linear(t) + a * phi_2(t) + b * phi_3(t)
    # phi_2(t) = (t - t0)(t - t1)              quadratic, zero at endpoints
    # phi_3(t) = (t - t0)(t - t1)(t - tm)      cubic,     zero at endpoints
    # Both vanish at t0 and t1 so y(t0)=y[0] and y(t1)=y[-1] regardless of a, b.
    # Solve for a, b by least squares on (t, y - y_linear).
    slope_y = (y[-1] - y[0]) / (t1 - t0)
    intercept_y = y[0] - slope_y * t0
    y_linear = slope_y * t + intercept_y
    tm = (t0 + t1) / 2
    phi_2 = (t - t0) * (t - t1)
    phi_3 = phi_2 * (t - tm)
    residual = y - y_linear

    if stab_clicks.shape[0] >= 4:
        coefs, *_ = np.linalg.lstsq(np.stack([phi_2, phi_3], axis=1), residual, rcond=None)
        a, b = float(coefs[0]), float(coefs[1])
    else:
        denom = float(phi_2 @ phi_2)
        a = float(phi_2 @ residual) / denom if denom > 0 else 0.0
        b = 0.0

    # Expand y(t) = b*phi_3(t) + a*phi_2(t) + y_linear(t) into standard
    # polynomial coefficients (highest degree first).
    # phi_3(t) = t^3 - (t0+t1+tm)*t^2 + (t0*t1 + tm*(t0+t1))*t - tm*t0*t1
    # phi_2(t) = t^2 - (t0+t1)*t + t0*t1
    fit_y = np.array(
        [
            b,
            a - b * (t0 + t1 + tm),
            -a * (t0 + t1) + b * (t0 * t1 + tm * (t0 + t1)) + slope_y,
            a * t0 * t1 - b * tm * t0 * t1 + intercept_y,
        ],
        dtype=np.float64,
    )

    return TrajectoryFit(
        fit_x=fit_x,
        fit_y=fit_y,
        t_first=int(t0),
        t_last=int(t1),
    )
