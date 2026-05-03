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

    clicks: np.ndarray
    """User-marked ball positions, shape (N_clicks, 3): (frame_idx, x_px, y_px)
    in the *raw* pixel coordinates of each frame (not stabilized)."""

    impact_frame: int

    club_clicks: np.ndarray | None = None
    """User-marked clubhead positions, shape (N_clicks, 3): (frame_idx, x_px, y_px)
    in the *raw* pixel coordinates of each frame (not stabilized)."""

    fit_x: np.ndarray | None = None
    fit_y: np.ndarray | None = None

    club_fit_x: np.ndarray | None = None
    club_fit_y: np.ndarray | None = None

    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            homographies=self.homographies,
            clicks=self.clicks,
            club_clicks=np.asarray([]) if self.club_clicks is None else self.club_clicks,
            impact_frame=np.int64(self.impact_frame),
            fit_x=np.asarray([]) if self.fit_x is None else self.fit_x,
            fit_y=np.asarray([]) if self.fit_y is None else self.fit_y,
            club_fit_x=np.asarray([]) if self.club_fit_x is None else self.club_fit_x,
            club_fit_y=np.asarray([]) if self.club_fit_y is None else self.club_fit_y,
            meta_json=np.asarray(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> Cache:
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        fit_x = data["fit_x"]
        fit_y = data["fit_y"]
        club_clicks = data.get("club_clicks", np.asarray([]))
        club_fit_x = data.get("club_fit_x", np.asarray([]))
        club_fit_y = data.get("club_fit_y", np.asarray([]))
        return cls(
            homographies=data["homographies"],
            clicks=data["clicks"],
            club_clicks=club_clicks if club_clicks.size else None,
            impact_frame=int(data["impact_frame"]),
            fit_x=fit_x if fit_x.size else None,
            fit_y=fit_y if fit_y.size else None,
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
