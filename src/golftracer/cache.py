"""Sidecar .npz cache I/O.

Holds precomputed homographies, the user's clicks, the detected/chosen impact frame,
and the fitted trajectory polynomials, alongside enough metadata to re-render without
the original video at hand (though re-rendering still needs the source frames).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from golftracer import __version__


@dataclass
class Cache:
    homographies: np.ndarray
    """Cumulative similarity transforms (N_frames, 3, 3), mapping each frame's
    pixel coords -> the impact frame's pixel coords."""

    ball_clicks: np.ndarray
    """User-marked ball positions, shape (N_clicks, 3): (frame_idx, x_px, y_px)
    in the *raw* pixel coordinates of each frame (not stabilized)."""

    impact_frame: int

    club_clicks: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    """User-marked clubhead positions, shape (N_clicks, 3): (frame_idx, x_px, y_px)
    in the *raw* pixel coordinates of each frame (not stabilized)."""

    ball_fit_x: np.ndarray | None = None
    ball_fit_y: np.ndarray | None = None

    club_fit_x: np.ndarray | None = None
    club_fit_y: np.ndarray | None = None

    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            homographies=self.homographies,
            ball_clicks=self.ball_clicks,
            club_clicks=self.club_clicks,
            impact_frame=np.int64(self.impact_frame),
            ball_fit_x=np.asarray([]) if self.ball_fit_x is None else self.ball_fit_x,
            ball_fit_y=np.asarray([]) if self.ball_fit_y is None else self.ball_fit_y,
            club_fit_x=np.asarray([]) if self.club_fit_x is None else self.club_fit_x,
            club_fit_y=np.asarray([]) if self.club_fit_y is None else self.club_fit_y,
            meta_json=np.asarray(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> Cache:
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        ball_fit_x = data["ball_fit_x"]
        ball_fit_y = data["ball_fit_y"]
        club_fit_x = data["club_fit_x"]
        club_fit_y = data["club_fit_y"]
        return cls(
            homographies=data["homographies"],
            ball_clicks=data["ball_clicks"],
            club_clicks=data["club_clicks"],
            impact_frame=int(data["impact_frame"]),
            ball_fit_x=ball_fit_x if ball_fit_x.size else None,
            ball_fit_y=ball_fit_y if ball_fit_y.size else None,
            club_fit_x=club_fit_x if club_fit_x.size else None,
            club_fit_y=club_fit_y if club_fit_y.size else None,
            meta=json.loads(str(data["meta_json"])),
        )


def default_cache_path(input_video: str | Path) -> Path:
    p = Path(input_video)
    return p.with_suffix(p.suffix + ".gt.npz")


def make_meta(
    input_path: str | Path,
    fps: float,
    width: int,
    height: int,
    max_side: int,
    n_frames: int,
) -> dict:
    return {
        "input_path": str(input_path),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "max_side": int(max_side),
        "n_frames": int(n_frames),
        "version": __version__,
    }
