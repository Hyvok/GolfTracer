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
    fit: TrajectoryFit,
    impact_frame: int,
    style: RenderStyle,
    fps: float,
    output_path: str | Path,
    source_video_path: str | Path | None = None,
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

    t_last = fit.t_last
    t_first = max(impact_frame, fit.t_first)

    for i, raw in enumerate(tqdm(frames, desc="rendering", unit="frame")):
        canvas = raw.copy()
        if i >= t_first:
            t_max = min(i, t_last)
            pts_pixel = _trajectory_pixels_for_frame(
                fit=fit,
                cum_H=homographies[i],
                t_first=t_first,
                t_max=t_max,
            )
            if pts_pixel.shape[0] >= 2:
                cv2.polylines(
                    canvas,
                    [pts_pixel.astype(np.int32)],
                    isClosed=False,
                    color=style.color_bgr,
                    thickness=style.thickness,
                    lineType=cv2.LINE_AA,
                )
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


def _trajectory_pixels_for_frame(
    fit: TrajectoryFit,
    cum_H: np.ndarray,
    t_first: int,
    t_max: int,
) -> np.ndarray:
    span = max(0, t_max - t_first)
    n_pts = span * SUB_FRAMES_PER_FRAME + 1
    ts = np.linspace(t_first, t_max, num=n_pts, dtype=np.float64)
    xs, ys = fit.evaluate(ts)
    pts_stab = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 1, 2)
    inv_H = np.linalg.inv(cum_H).astype(np.float64)
    pts_pixel = cv2.perspectiveTransform(pts_stab, inv_H).reshape(-1, 2)
    return pts_pixel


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
