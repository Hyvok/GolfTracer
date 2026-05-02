"""Parametric polynomial fit of the ball trajectory.

Clicks are first transformed into the stabilized impact-frame coordinate system
(using the cumulative homography for each click's frame), then x(t) is fit as a
linear polynomial and y(t) as a quadratic, where t is the frame index.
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
    """Fit x(t) linear and y(t) quadratic over the stabilized clicks."""
    if stab_clicks.shape[0] < 3:
        raise ValueError(
            f"need at least 3 clicks to fit y(t) quadratic; got {stab_clicks.shape[0]}"
        )
    t = stab_clicks[:, 0].astype(np.float64)
    x = stab_clicks[:, 1].astype(np.float64)
    y = stab_clicks[:, 2].astype(np.float64)

    fit_x = np.polyfit(t, x, deg=1)
    fit_y = np.polyfit(t, y, deg=2)
    return TrajectoryFit(
        fit_x=fit_x,
        fit_y=fit_y,
        t_first=int(t.min()),
        t_last=int(t.max()),
    )
