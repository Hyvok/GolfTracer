"""Render the overlay video.

For each output frame N:
1. Evaluate the fitted polynomial in stabilized impact-frame coords for every
   integer ``t`` in ``[t_first, min(N, t_last)]`` to get the trajectory points
   to draw at this frame (the trace grows as N progresses and freezes once
   we reach the last clicked frame).
2. Project each trajectory point through ``inv(cumulative_homography[N])`` to
   land in frame N's pixel space.
3. Draw the resulting polyline with antialiasing.

Both ball and club traces (when present) are drawn each frame; the club is
drawn first so the ball overlay sits on top.

Output is H.264 in MP4 at the input video's FPS and resolution. The original
audio stream is re-muxed unmodified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from tqdm import tqdm

from golftracer.fit import TrajectoryFit


@dataclass
class RenderStyle:
    start_color_bgr: tuple[int, int, int]
    end_color_bgr: tuple[int, int, int]
    start_width: int
    end_width: int


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"color must be #RRGGBB, got {hex_str!r}")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def render_overlay(
    frames: Sequence[np.ndarray],
    homographies: np.ndarray,
    ball_fit: TrajectoryFit | None,
    impact_frame: int,
    ball_style: RenderStyle,
    fps: float,
    output_path: str | Path,
    source_video_path: str | Path | None = None,
    club_fit: TrajectoryFit | None = None,
    club_style: RenderStyle | None = None,
) -> None:
    h, w = frames[0].shape[:2]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    out_container = av.open(str(output_path), mode="w")
    rate = Fraction(fps).limit_denominator(1000)
    video_stream = out_container.add_stream("libx264", rate=rate)
    video_stream.width = w
    video_stream.height = h
    video_stream.pix_fmt = "yuv420p"
    video_stream.time_base = Fraction(rate.denominator, rate.numerator)
    video_stream.options = {"crf": "18", "preset": "medium"}

    audio_in_container = None
    audio_in_stream = None
    audio_out_stream = None
    if source_video_path is not None:
        audio_in_container, audio_in_stream, audio_out_stream = _maybe_open_audio_passthrough(
            source_video_path, out_container
        )

    ball_t_first = (
        max(impact_frame, ball_fit.t_first) if ball_fit is not None else None
    )

    for i, raw in enumerate(tqdm(frames, desc="rendering", unit="frame")):
        canvas = raw.copy()

        if club_fit is not None and club_style is not None and i >= club_fit.t_first:
            _draw_trace_for_frame(
                canvas=canvas,
                fit=club_fit,
                style=club_style,
                t_first=club_fit.t_first,
                t_last=club_fit.t_last,
                cum_H=homographies[i],
                i=i,
            )

        if ball_fit is not None and ball_t_first is not None and i >= ball_t_first:
            _draw_trace_for_frame(
                canvas=canvas,
                fit=ball_fit,
                style=ball_style,
                t_first=ball_t_first,
                t_last=ball_fit.t_last,
                cum_H=homographies[i],
                i=i,
            )

        av_frame = av.VideoFrame.from_ndarray(canvas, format="bgr24")
        for packet in video_stream.encode(av_frame):
            out_container.mux(packet)

    for packet in video_stream.encode():
        out_container.mux(packet)

    if (
        audio_in_container is not None
        and audio_in_stream is not None
        and audio_out_stream is not None
    ):
        for packet in audio_in_container.demux(audio_in_stream):
            if packet.dts is None:
                continue
            packet.stream = audio_out_stream
            out_container.mux(packet)
        audio_in_container.close()

    out_container.close()


# Trajectory sampling. 16x oversampling per source frame brings each rendered
# segment down to ~1 pixel in typical pixel-space trajectories, so per-segment
# color/width changes blend visually instead of producing visible "joints" at
# every sub-frame transition.
SUB_FRAMES_PER_FRAME = 16

# OpenCV ``cv2.line`` accepts a ``shift`` parameter — endpoints are interpreted
# as integers in units of 1 / (1 << shift) pixels. shift=4 -> 1/16 px precision,
# which lets the antialiaser place segment ends sub-pixel and dramatically
# smooths joints between adjacent segments.
LINE_SHIFT = 4
LINE_SHIFT_SCALE = 1 << LINE_SHIFT


def _draw_trace_for_frame(
    canvas: np.ndarray,
    fit: TrajectoryFit,
    style: RenderStyle,
    t_first: int,
    t_last: int,
    cum_H: np.ndarray,
    i: int,
) -> None:
    t_max = min(i, t_last)
    pts_pixel, ts_eval = _trajectory_pixels_for_frame(
        fit=fit, cum_H=cum_H, t_first=t_first, t_max=t_max,
    )
    if pts_pixel.shape[0] >= 2:
        _draw_gradient_polyline(canvas, pts_pixel, ts_eval, t_first, t_last, style)
    cv2.circle(
        canvas,
        (
            round(float(pts_pixel[0, 0]) * LINE_SHIFT_SCALE),
            round(float(pts_pixel[0, 1]) * LINE_SHIFT_SCALE),
        ),
        max(1, style.start_width // 2) * LINE_SHIFT_SCALE,
        style.start_color_bgr,
        thickness=-1,
        lineType=cv2.LINE_AA,
        shift=LINE_SHIFT,
    )


def _trajectory_pixels_for_frame(
    fit: TrajectoryFit,
    cum_H: np.ndarray,
    t_first: int,
    t_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    span = max(0, t_max - t_first)
    n_pts = span * SUB_FRAMES_PER_FRAME + 1
    ts = np.linspace(t_first, t_max, num=n_pts, dtype=np.float64)
    xs, ys = fit.evaluate(ts)
    pts_stab = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 1, 2)
    inv_H = np.linalg.inv(cum_H).astype(np.float64)
    pts_pixel = cv2.perspectiveTransform(pts_stab, inv_H).reshape(-1, 2)
    return pts_pixel, ts


def _draw_gradient_polyline(
    canvas: np.ndarray,
    pts_pixel: np.ndarray,
    ts: np.ndarray,
    t_first: int,
    t_last: int,
    style: RenderStyle,
) -> None:
    """Draw the polyline as per-segment colored lines, lerping color and width
    from start to end across the trajectory's t range. Anchoring progress to
    t_last keeps every segment's color/width identical across rendered frames
    as the trace grows; only the leading edge advances through the gradient.

    Endpoints are rendered at sub-pixel precision via ``cv2.line``'s ``shift``
    argument so the antialiaser doesn't snap each segment to the integer grid
    — this is what hides the per-segment joints visually.
    """
    span_t = max(1.0, float(t_last - t_first))
    pts_shifted = (pts_pixel * LINE_SHIFT_SCALE).round().astype(np.int32)
    for j in range(pts_pixel.shape[0] - 1):
        progress = float((ts[j + 1] - t_first) / span_t)
        progress = min(max(progress, 0.0), 1.0)
        color = _lerp_bgr(style.start_color_bgr, style.end_color_bgr, progress)
        width = max(
            1,
            round(style.start_width * (1.0 - progress) + style.end_width * progress),
        )
        p0 = (int(pts_shifted[j, 0]), int(pts_shifted[j, 1]))
        p1 = (int(pts_shifted[j + 1, 0]), int(pts_shifted[j + 1, 1]))
        cv2.line(canvas, p0, p1, color, width, cv2.LINE_AA, LINE_SHIFT)


def _lerp_bgr(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    return tuple(round(c0[i] * (1.0 - t) + c1[i] * t) for i in range(3))


def _maybe_open_audio_passthrough(
    source_video_path: str | Path,
    out_container: av.container.OutputContainer,
):
    try:
        in_container = av.open(str(source_video_path))
    except av.AVError:
        return None, None, None

    audio_streams = [s for s in in_container.streams if s.type == "audio"]
    if not audio_streams:
        in_container.close()
        return None, None, None

    in_audio = audio_streams[0]
    out_audio = out_container.add_stream_from_template(in_audio)
    return in_container, in_audio, out_audio
