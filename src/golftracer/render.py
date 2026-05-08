"""Render the overlay video.

Each trace (ball and optionally club) is composed from up to three draw
layers — an optional blurred glow underneath, the always-on body, and an
optional bright core on top. Per layer, color is lerped between a start
and end color along either trace position (``progress``) or per-segment
speed, and may be additionally dimmed by age.

For each output frame N:
1. Evaluate the fitted polynomial in stabilized impact-frame coords for every
   integer ``t`` in ``[t_first, min(N, t_last)]``.
2. Project each trajectory point through ``inv(cumulative_homography[N])`` to
   land in frame N's pixel space.
3. Draw the configured layers, club first (so the ball overlay sits on top).

Output is H.264 in MP4 at the input video's FPS and resolution. The original
audio stream is re-muxed unmodified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np
from tqdm import tqdm

from golftracer.fit import TrajectoryFit

ColorBy = Literal["progress", "speed"]
AgeFade = Literal["off", "fade-from-start", "fade-from-end"]
Style = Literal["round", "line"]


@dataclass
class LayerStyle:
    start_color_bgr: tuple[int, int, int]
    end_color_bgr: tuple[int, int, int]
    start_width: int
    end_width: int
    color_by: ColorBy = "progress"
    age_fade: AgeFade = "off"
    style: Style = "round"
    # Glow-only knobs; ignored on body/core layers.
    blur: int = 0
    opacity: float = 1.0
    trail_length: int = 0


@dataclass
class TraceStyle:
    body: LayerStyle
    glow: LayerStyle | None = None
    core: LayerStyle | None = None


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"color must be #RRGGBB, got {hex_str!r}")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


# Trajectory sampling. 16x oversampling per source frame brings each rendered
# segment down to ~1 pixel in typical pixel-space trajectories, so per-segment
# color/width changes blend visually instead of producing visible "joints" at
# every sub-frame transition.
SUB_FRAMES_PER_FRAME = 16

# OpenCV ``cv2.line`` accepts a ``shift`` parameter — endpoints are interpreted
# as integers in units of 1 / (1 << shift) pixels. shift=4 -> 1/16 px precision,
# which lets the antialiaser place segment ends sub-pixel and dramatically
# smooths joints between adjacent segments. Used by body/core; the glow path
# is downstream of a Gaussian blur that wipes out sub-pixel placement anyway.
LINE_SHIFT = 4
LINE_SHIFT_SCALE = 1 << LINE_SHIFT


def render_overlay(
    frames: Sequence[np.ndarray],
    homographies: np.ndarray,
    ball_fit: TrajectoryFit | None,
    ball_style: TraceStyle,
    fps: float,
    output_path: str | Path,
    source_video_path: str | Path | None = None,
    club_fit: TrajectoryFit | None = None,
    club_style: TraceStyle | None = None,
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

    ball_t_first = ball_fit.t_first if ball_fit is not None else None
    ball_max_speed = (
        _max_trace_speed(ball_fit)
        if ball_fit is not None and _trace_uses_speed(ball_style)
        else 1.0
    )
    club_max_speed = (
        _max_trace_speed(club_fit)
        if club_fit is not None and club_style is not None and _trace_uses_speed(club_style)
        else 1.0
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
                max_speed=club_max_speed,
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
                max_speed=ball_max_speed,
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


def _trace_uses_speed(style: TraceStyle) -> bool:
    layers = (style.body, style.glow, style.core)
    return any(layer is not None and layer.color_by == "speed" for layer in layers)


def _max_trace_speed(fit: TrajectoryFit) -> float:
    span = max(1, fit.t_last - fit.t_first)
    ts = np.linspace(fit.t_first, fit.t_last, num=span * SUB_FRAMES_PER_FRAME + 1)
    peak = float(np.max(fit.velocity(ts)))
    return peak if peak > 0.0 else 1.0


def _draw_trace_for_frame(
    canvas: np.ndarray,
    fit: TrajectoryFit,
    style: TraceStyle,
    t_first: int,
    t_last: int,
    cum_H: np.ndarray,
    i: int,
    max_speed: float,
) -> None:
    t_max = min(i, t_last)
    pts_pixel, ts_eval = _trajectory_pixels_for_frame(
        fit=fit,
        cum_H=cum_H,
        t_first=t_first,
        t_max=t_max,
    )
    if pts_pixel.shape[0] < 1:
        return

    if pts_pixel.shape[0] >= 2:
        # Per-segment progress and (when needed) speed are identical across
        # the layers of a single trace, so compute them once and reuse. This
        # collapses the per-segment Python+scipy overhead that previously
        # dominated the per-frame cost.
        span_t = max(1.0, float(t_last - t_first))
        progress = np.clip((ts_eval[1:] - t_first) / span_t, 0.0, 1.0)
        speeds = None
        if _trace_uses_speed(style):
            v = fit.velocity(ts_eval)
            seg_speed = (v[:-1] + v[1:]) * 0.5
            speeds = (
                np.clip(seg_speed / max_speed, 0.0, 1.0)
                if max_speed > 0.0
                else np.zeros_like(seg_speed)
            )

        if style.glow is not None:
            _draw_blurred_polyline_layer(canvas, pts_pixel, style.glow, progress, speeds)
        _draw_polyline_layer(canvas, pts_pixel, style.body, progress, speeds)
        if style.core is not None:
            _draw_polyline_layer(canvas, pts_pixel, style.core, progress, speeds)

    cv2.circle(
        canvas,
        (
            round(float(pts_pixel[0, 0]) * LINE_SHIFT_SCALE),
            round(float(pts_pixel[0, 1]) * LINE_SHIFT_SCALE),
        ),
        max(1, style.body.start_width // 2) * LINE_SHIFT_SCALE,
        style.body.start_color_bgr,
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


def _draw_polyline_layer(
    canvas: np.ndarray,
    pts_pixel: np.ndarray,
    layer: LayerStyle,
    progress: np.ndarray,
    speeds: np.ndarray | None,
) -> None:
    """Per-segment colored line drawn directly onto ``canvas`` with sub-pixel
    endpoint precision. Used for body and core layers."""
    colors_bgra = _layer_segment_colors(layer, progress, speeds)
    widths = _layer_segment_widths(layer, progress)
    
    if layer.trail_length > 0:
        TRAIL_PTS = layer.trail_length * 16 # SUB_FRAMES_PER_FRAME
        if pts_pixel.shape[0] > TRAIL_PTS:
            pts_pixel = pts_pixel[-(TRAIL_PTS + 1):]
            colors_bgra = colors_bgra[-TRAIL_PTS:]
            widths = widths[-TRAIL_PTS:]
            
        trail_fade = np.linspace(0.0, 1.0, colors_bgra.shape[0])
        colors_bgra[:, 3] *= trail_fade

    # apply global layer opacity
    colors_bgra[:, 3] *= layer.opacity
    
    # Pre-multiply color by alpha
    colors_bgra[:, :3] *= (colors_bgra[:, 3:] / 255.0)
    
    needs_alpha = layer.opacity < 1.0 or layer.trail_length > 0 or layer.age_fade != "off"
    
    if needs_alpha:
        h, w = canvas.shape[:2]
        max_width = max(layer.start_width, layer.end_width)
        pad = max_width // 2 + 2
        xs, ys = pts_pixel[:, 0], pts_pixel[:, 1]
        x0 = max(0, int(np.floor(xs.min())) - pad)
        y0 = max(0, int(np.floor(ys.min())) - pad)
        x1 = min(w, int(np.ceil(xs.max())) + pad)
        y1 = min(h, int(np.ceil(ys.max())) + pad)
        if x0 >= x1 or y0 >= y1:
            return
        draw_canvas = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        shift_x, shift_y = int(x0 * LINE_SHIFT_SCALE), int(y0 * LINE_SHIFT_SCALE)
    else:
        draw_canvas = canvas
        shift_x, shift_y = 0, 0

    if layer.style == "line" and pts_pixel.shape[0] >= 2:
        pts = pts_pixel
        n = pts.shape[0]
        
        d = np.diff(pts, axis=0)
        lengths = np.linalg.norm(d, axis=1)
        mask = lengths > 1e-6
        d[mask] = d[mask] / lengths[mask, None]
        d[~mask] = np.array([1.0, 0.0])
        
        seg_normals = np.empty_like(d)
        seg_normals[:, 0] = -d[:, 1]
        seg_normals[:, 1] = d[:, 0]
        
        normals = np.empty_like(pts)
        normals[0] = seg_normals[0]
        normals[-1] = seg_normals[-1]
        if n > 2:
            normals[1:-1] = seg_normals[:-1] + seg_normals[1:]
            n_len = np.linalg.norm(normals[1:-1], axis=1)
            n_mask = n_len > 1e-6
            normals[1:-1][n_mask] = normals[1:-1][n_mask] / n_len[n_mask, None]
            normals[1:-1][~n_mask] = seg_normals[:-1][~n_mask]
            
        w_start = widths / 2.0
        w_end = np.empty_like(w_start)
        if len(w_start) > 1:
            w_end[:-1] = w_start[1:]
        w_end[-1] = w_start[-1]
        
        p0 = pts[:-1]
        p1 = pts[1:]
        n0 = normals[:-1]
        n1 = normals[1:]
        
        c0 = p0 + n0 * w_start[:, None]
        c1 = p1 + n1 * w_end[:, None]
        c2 = p1 - n1 * w_end[:, None]
        c3 = p0 - n0 * w_start[:, None]
        
        polys = np.stack([c0, c1, c2, c3], axis=1)
        polys_shifted = (polys * LINE_SHIFT_SCALE).round().astype(np.int32)
        polys_shifted[:, :, 0] -= shift_x
        polys_shifted[:, :, 1] -= shift_y
        
        for j in range(n - 1):
            color = (int(colors_bgra[j, 0]), int(colors_bgra[j, 1]), int(colors_bgra[j, 2]))
            if needs_alpha:
                color = (*color, int(colors_bgra[j, 3]))
            
            cv2.fillConvexPoly(
                draw_canvas,
                polys_shifted[j],
                color,
                lineType=cv2.LINE_AA,
                shift=LINE_SHIFT,
            )
    else:
        pts_shifted = (pts_pixel * LINE_SHIFT_SCALE).round().astype(np.int32)
        pts_shifted[:, 0] -= shift_x
        pts_shifted[:, 1] -= shift_y
        for j in range(pts_pixel.shape[0] - 1):
            color = (int(colors_bgra[j, 0]), int(colors_bgra[j, 1]), int(colors_bgra[j, 2]))
            if needs_alpha:
                color = (*color, int(colors_bgra[j, 3]))
            cv2.line(
                draw_canvas,
                (int(pts_shifted[j, 0]), int(pts_shifted[j, 1])),
                (int(pts_shifted[j + 1, 0]), int(pts_shifted[j + 1, 1])),
                color,
                int(widths[j]),
                cv2.LINE_AA,
                LINE_SHIFT,
            )

    if needs_alpha:
        roi = canvas[y0:y1, x0:x1]
        alpha = draw_canvas[..., 3] / 255.0
        roi[:] = (roi * (1.0 - alpha[..., None]) + draw_canvas[..., :3]).astype(np.uint8)


def _draw_blurred_polyline_layer(
    canvas: np.ndarray,
    pts_pixel: np.ndarray,
    layer: LayerStyle,
    progress: np.ndarray,
    speeds: np.ndarray | None,
) -> None:
    """Glow path: render onto a transient canvas covering only the polyline's
    bounding box, Gaussian-blur it, and alpha-composite the result into the
    matching subregion of the main canvas. Sub-pixel endpoint precision is
    skipped because the blur discards it anyway.
    """
    h, w = canvas.shape[:2]
    blur_kernel = layer.blur if layer.blur > 0 else 0
    if blur_kernel and blur_kernel % 2 == 0:
        blur_kernel += 1
    max_width = max(layer.start_width, layer.end_width)
    # Pad the bbox by half the line width (so the AA stroke isn't clipped) plus
    # half the blur kernel (so a line near the bbox edge isn't biased dark by
    # OpenCV's BORDER_REFLECT_101 reflecting a too-narrow neighborhood).
    pad = max_width // 2 + blur_kernel // 2 + 2

    xs = pts_pixel[:, 0]
    ys = pts_pixel[:, 1]
    x0 = max(0, int(np.floor(xs.min())) - pad)
    y0 = max(0, int(np.floor(ys.min())) - pad)
    x1 = min(w, int(np.ceil(xs.max())) + pad)
    y1 = min(h, int(np.ceil(ys.max())) + pad)
    if x0 >= x1 or y0 >= y1:
        return

    colors_bgra = _layer_segment_colors(layer, progress, speeds)
    widths = _layer_segment_widths(layer, progress)
    
    if layer.trail_length > 0:
        TRAIL_PTS = layer.trail_length * 16 # SUB_FRAMES_PER_FRAME
        if pts_pixel.shape[0] > TRAIL_PTS:
            pts_pixel = pts_pixel[-(TRAIL_PTS + 1):]
            colors_bgra = colors_bgra[-TRAIL_PTS:]
            widths = widths[-TRAIL_PTS:]
            
        trail_fade = np.linspace(0.0, 1.0, colors_bgra.shape[0])
        colors_bgra[:, 3] *= trail_fade

    # For additive blending, we fade to black based on alpha
    colors_bgr = colors_bgra[:, :3] * (colors_bgra[:, 3:] / 255.0)
    
    glow_canvas = np.zeros((y1 - y0, x1 - x0, 3), dtype=canvas.dtype)
    pts_int = pts_pixel.round().astype(np.int32)
    for j in range(pts_pixel.shape[0] - 1):
        cv2.line(
            glow_canvas,
            (int(pts_int[j, 0]) - x0, int(pts_int[j, 1]) - y0),
            (int(pts_int[j + 1, 0]) - x0, int(pts_int[j + 1, 1]) - y0),
            (int(colors_bgr[j, 0]), int(colors_bgr[j, 1]), int(colors_bgr[j, 2])),
            int(widths[j]),
            cv2.LINE_AA,
        )
    if blur_kernel > 0:
        glow_canvas = cv2.GaussianBlur(glow_canvas, (blur_kernel, blur_kernel), 0)
    roi = canvas[y0:y1, x0:x1]
    cv2.addWeighted(roi, 1.0, glow_canvas, layer.opacity, 0, roi)


def _layer_segment_colors(
    layer: LayerStyle,
    progress: np.ndarray,
    speeds: np.ndarray | None,
) -> np.ndarray:
    """Vectorized per-segment color resolution. Returns an (N, 4) array of
    BGRA uint8-range floats; the caller indexes per-segment for cv2.line."""
    axis = speeds if (layer.color_by == "speed" and speeds is not None) else progress
    start = np.array(layer.start_color_bgr, dtype=np.float64)
    end = np.array(layer.end_color_bgr, dtype=np.float64)
    colors = start[None, :] + (end - start)[None, :] * axis[:, None]
    
    alpha = np.ones_like(progress)
    if layer.age_fade != "off":
        alpha = progress if layer.age_fade == "fade-from-start" else 1.0 - progress
        
    rgba = np.zeros((colors.shape[0], 4), dtype=np.float64)
    rgba[:, :3] = colors
    rgba[:, 3] = alpha * 255.0
    return np.clip(rgba, 0.0, 255.0)


def _layer_segment_widths(layer: LayerStyle, progress: np.ndarray) -> np.ndarray:
    widths = layer.start_width * (1.0 - progress) + layer.end_width * progress
    return np.maximum(1, np.round(widths).astype(np.int32))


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
