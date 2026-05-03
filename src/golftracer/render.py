"""Render the overlay video.

For each output frame N:
1. Evaluate the fitted polynomial in stabilized impact-frame coords for every
   integer ``t`` in ``[impact_frame, min(N, t_last_click)]`` to get the
   trajectory points to draw at this frame (the trace grows as N progresses
   and freezes once we reach the last clicked frame).
2. Project each trajectory point through ``inv(cumulative_homography[N])`` to
   land in frame N's pixel space.
3. Draw the resulting polyline with antialiasing.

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
    color_bgr: tuple[int, int, int]
    thickness: int


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"--color must be #RRGGBB, got {hex_str!r}")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def render_overlay(
    frames: Sequence[np.ndarray],
    homographies: np.ndarray,
    fit: TrajectoryFit | None,
    impact_frame: int,
    style: RenderStyle,
    fps: float,
    output_path: str | Path,
    source_video_path: str | Path | None = None,
    club_fit: TrajectoryFit | None = None,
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

    t_last = -1
    t_first = 999999
    if fit is not None:
        t_last = max(t_last, fit.t_last)
        t_first = min(t_first, max(impact_frame, fit.t_first))
    if club_fit is not None:
        t_last = max(t_last, club_fit.t_last)
        t_first = min(t_first, max(impact_frame, club_fit.t_first))

    if t_first == 999999:
        t_first = impact_frame

    club_style = RenderStyle(color_bgr=(255, 100, 100), thickness=max(1, style.thickness - 1)) # e.g., slightly thinner and blue-ish for club

    for i, raw in enumerate(tqdm(frames, desc="rendering", unit="frame")):
        canvas = raw.copy()
        if i >= t_first:
            # draw club
            if club_fit is not None and i >= max(impact_frame, club_fit.t_first):
                c_t_first = max(impact_frame, club_fit.t_first)
                c_t_max = min(i, club_fit.t_last)
                pts_pixel, ts_eval = _trajectory_pixels_for_frame(
                    fit=club_fit,
                    cum_H=homographies[i],
                    t_first=c_t_first,
                    t_max=c_t_max,
                )
                if pts_pixel.shape[0] >= 2:
                    _draw_gradient_polyline(
                        canvas, pts_pixel, ts_eval, c_t_first, club_fit.t_last, club_style
                    )
                if pts_pixel.shape[0] >= 1:
                    cv2.circle(
                        canvas,
                        (round(float(pts_pixel[0, 0])), round(float(pts_pixel[0, 1]))),
                        max(1, club_style.thickness // 2),
                        club_style.color_bgr,
                        thickness=-1,
                        lineType=cv2.LINE_AA,
                    )

            # draw ball
            if fit is not None and i >= max(impact_frame, fit.t_first):
                b_t_first = max(impact_frame, fit.t_first)
                b_t_max = min(i, fit.t_last)
                pts_pixel, ts_eval = _trajectory_pixels_for_frame(
                    fit=fit,
                    cum_H=homographies[i],
                    t_first=b_t_first,
                    t_max=b_t_max,
                )
                if pts_pixel.shape[0] >= 2:
                    _draw_gradient_polyline(
                        canvas, pts_pixel, ts_eval, b_t_first, fit.t_last, style
                    )
                if pts_pixel.shape[0] >= 1:
                    cv2.circle(
                        canvas,
                        (round(float(pts_pixel[0, 0])), round(float(pts_pixel[0, 1]))),
                        max(1, style.thickness // 2),
                        style.color_bgr,
                        thickness=-1,
                        lineType=cv2.LINE_AA,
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


SUB_FRAMES_PER_FRAME = 4

# Trace style at the *end* of the trajectory (progress=1). Start (progress=0)
# uses the user-chosen color and thickness verbatim. Gradient is anchored to
# t_last so each segment looks the same in every rendered frame as the trace
# grows — only the latest visible segment moves through the gradient.
END_WHITE_MIX = 0.55
END_THICKNESS_FRACTION = 0.5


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
    span_t = max(1.0, float(t_last - t_first))
    end_color = _mix_with_white(style.color_bgr, END_WHITE_MIX)
    end_thickness = max(1, round(style.thickness * END_THICKNESS_FRACTION))
    for j in range(pts_pixel.shape[0] - 1):
        progress = float((ts[j + 1] - t_first) / span_t)
        progress = min(max(progress, 0.0), 1.0)
        color = _lerp_bgr(style.color_bgr, end_color, progress)
        thickness = max(
            1,
            round(style.thickness * (1.0 - progress) + end_thickness * progress),
        )
        p0 = (round(float(pts_pixel[j, 0])), round(float(pts_pixel[j, 1])))
        p1 = (round(float(pts_pixel[j + 1, 0])), round(float(pts_pixel[j + 1, 1])))
        cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)


def _mix_with_white(bgr: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(c * (1.0 - t) + 255.0 * t) for c in bgr)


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
