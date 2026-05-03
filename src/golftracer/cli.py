"""argparse entry point for the ``golftracer`` console script.

Subcommands:
- ``trace``  full pipeline: precompute geometry → annotate → fit → render
- ``render`` re-render an overlay video from an existing sidecar cache
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from golftracer.audio import detect_impact_frame
from golftracer.cache import Cache, default_cache_path, make_meta
from golftracer.fit import TrajectoryFit, fit_trajectory, stabilize_clicks
from golftracer.geometry import precompute_homographies, read_video_frames
from golftracer.preprocess import maybe_preprocess_hdr
from golftracer.render import RenderStyle, hex_to_bgr, render_overlay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="golftracer", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="trace a single golf shot from a video file")
    p_trace.add_argument("input", type=Path, help="input video file")
    p_trace.add_argument(
        "-o", "--output", type=Path, default=None, help="output overlay video path"
    )
    p_trace.add_argument(
        "-d", "--data", type=Path, default=None, help="optional trajectory CSV/JSON path"
    )
    p_trace.add_argument("--color", default="#FF3030", help="trace color, #RRGGBB (default red)")
    p_trace.add_argument(
        "--thickness", type=int, default=4, help="trace thickness in px (default 4)"
    )
    p_trace.add_argument(
        "--impact-frame", type=int, default=None, help="override audio-based impact detection"
    )
    p_trace.add_argument("--no-cache", action="store_true", help="don't read or write the sidecar")
    p_trace.add_argument(
        "--cache-path", type=Path, default=None, help="override sidecar file location"
    )
    p_trace.add_argument(
        "--max-side", type=int, default=1280, help="resize longest side for feature extraction"
    )
    p_trace.add_argument(
        "--resume", action="store_true", help="open the UI with previously-saved clicks loaded"
    )
    p_trace.add_argument(
        "--debug-audio",
        action="store_true",
        help="print details from the audio impact-detection pass",
    )
    p_trace.add_argument(
        "--smoothing",
        default="auto",
        help=(
            "spline smoothing factor (scipy UnivariateSpline `s`). 'auto' uses "
            "scipy's default (s = n_clicks). Higher = smoother / less wobble. "
            "Try N*4 to N*25 if the trace passes too closely through noisy clicks."
        ),
    )

    p_render = sub.add_parser("render", help="re-render overlay from a saved cache")
    p_render.add_argument("cache", type=Path, help="path to .gt.npz cache file")
    p_render.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="input video (defaults to cache.meta['input_path'])",
    )
    p_render.add_argument(
        "-o", "--output", type=Path, default=None, help="output overlay video path"
    )
    p_render.add_argument(
        "-d", "--data", type=Path, default=None, help="optional trajectory data path"
    )
    p_render.add_argument("--color", default="#FF3030")
    p_render.add_argument("--thickness", type=int, default=4)
    p_render.add_argument(
        "--smoothing",
        default=None,
        help="override the smoothing factor stored in the cache",
    )

    args = parser.parse_args(argv)
    if args.cmd == "trace":
        return _cmd_trace(args)
    if args.cmd == "render":
        return _cmd_render(args)
    parser.print_help()
    return 2


def _cmd_trace(args: argparse.Namespace) -> int:
    if not args.input.exists():
        print(f"error: input video not found: {args.input}", file=sys.stderr)
        return 2

    cache_path = args.cache_path or default_cache_path(args.input)
    processing_path = maybe_preprocess_hdr(args.input)
    print(f"reading frames from {processing_path} ...", file=sys.stderr)
    frames, info = read_video_frames(processing_path)
    print(
        f"  {info.n_frames} frames at {info.fps:.2f} fps, {info.width}x{info.height}",
        file=sys.stderr,
    )

    cache: Cache | None = None
    if (
        not args.no_cache
        and cache_path.exists()
        and (args.resume or _cache_geometry_matches(cache_path, info))
    ):
        try:
            cache = Cache.load(cache_path)
            print(f"loaded cache from {cache_path}", file=sys.stderr)
        except (OSError, ValueError, KeyError) as e:
            print(f"warning: failed to load cache ({e}); recomputing", file=sys.stderr)
            cache = None

    if args.impact_frame is not None:
        impact_frame = max(0, min(info.n_frames - 1, args.impact_frame))
        print(f"using user-supplied impact frame: {impact_frame}", file=sys.stderr)
    elif cache is not None:
        impact_frame = cache.impact_frame
        print(f"using cached impact frame: {impact_frame}", file=sys.stderr)
    else:
        suggested = detect_impact_frame(
            processing_path, info.fps, info.n_frames, debug=args.debug_audio
        )
        if suggested is None:
            print(
                "audio-based impact detection found no clear peak; opening at frame 0",
                file=sys.stderr,
            )
            impact_frame = 0
        else:
            print(f"audio-suggested impact frame: {suggested}", file=sys.stderr)
            impact_frame = suggested

    if cache is None:
        homographies = precompute_homographies(
            frames, impact_frame=impact_frame, max_side=args.max_side
        )
        cache = Cache(
            homographies=homographies,
            clicks=np.zeros((0, 3), dtype=np.float64),
            impact_frame=impact_frame,
            meta=make_meta(
                args.input, info.fps, info.width, info.height, args.max_side, info.n_frames
            ),
        )
        if not args.no_cache:
            cache.save(cache_path)
            print(f"wrote cache to {cache_path}", file=sys.stderr)
    else:
        cache.impact_frame = impact_frame

    from golftracer.annotator import run_annotator

    result = run_annotator(
        frames=frames,
        homographies=cache.homographies,
        impact_frame=cache.impact_frame,
        cache=cache,
        cache_path=cache_path if not args.no_cache else Path("/dev/null"),
    )
    cache = result.cache

    if not result.finished:
        print("annotation aborted; not rendering output (clicks remain in cache)", file=sys.stderr)
        return 0

    if cache.clicks.shape[0] < 4:
        print(
            f"error: need at least 4 clicks for the spline fit (got {cache.clicks.shape[0]})",
            file=sys.stderr,
        )
        return 1

    smoothing = _parse_smoothing(args.smoothing)
    stab = stabilize_clicks(cache.clicks, cache.homographies)
    fit = fit_trajectory(stab, smoothing=smoothing)
    cache.meta["smoothing"] = fit.smoothing
    if not args.no_cache:
        cache.save(cache_path)

    output_path = args.output or args.input.with_suffix(".traced" + args.input.suffix)
    style = RenderStyle(color_bgr=hex_to_bgr(args.color), thickness=args.thickness)
    render_overlay(
        frames=frames,
        homographies=cache.homographies,
        fit=fit,
        impact_frame=cache.impact_frame,
        style=style,
        fps=info.fps,
        output_path=output_path,
        source_video_path=processing_path,
    )
    print(f"wrote overlay video to {output_path}", file=sys.stderr)

    if args.data is not None:
        _write_data(args.data, cache, fit, info.fps)
        print(f"wrote trajectory data to {args.data}", file=sys.stderr)

    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    cache = Cache.load(args.cache)
    if cache.clicks.shape[0] < 4:
        print(
            "error: cache has fewer than 4 clicks; cannot fit a spline", file=sys.stderr
        )
        return 1
    smoothing = (
        _parse_smoothing(args.smoothing)
        if args.smoothing is not None
        else cache.meta.get("smoothing")
    )
    stab = stabilize_clicks(cache.clicks, cache.homographies)
    fit = fit_trajectory(stab, smoothing=smoothing)
    input_path = args.input or Path(cache.meta.get("input_path", ""))
    if not input_path or not input_path.exists():
        print(
            f"error: source video not found ({input_path}); pass it as positional arg",
            file=sys.stderr,
        )
        return 2
    processing_path = maybe_preprocess_hdr(input_path)
    frames, info = read_video_frames(processing_path)
    output_path = args.output or input_path.with_suffix(".traced" + input_path.suffix)
    style = RenderStyle(color_bgr=hex_to_bgr(args.color), thickness=args.thickness)
    render_overlay(
        frames=frames,
        homographies=cache.homographies,
        fit=fit,
        impact_frame=cache.impact_frame,
        style=style,
        fps=info.fps,
        output_path=output_path,
        source_video_path=processing_path,
    )
    print(f"wrote overlay video to {output_path}", file=sys.stderr)

    if args.data is not None:
        _write_data(args.data, cache, fit, info.fps)
        print(f"wrote trajectory data to {args.data}", file=sys.stderr)
    return 0


def _cache_geometry_matches(cache_path: Path, info) -> bool:
    try:
        cache = Cache.load(cache_path)
    except (OSError, ValueError, KeyError):
        return False
    meta = cache.meta
    return (
        int(meta.get("n_frames", -1)) == info.n_frames
        and int(meta.get("width", -1)) == info.width
        and int(meta.get("height", -1)) == info.height
    )


def _write_data(path: Path, cache: Cache, fit: TrajectoryFit, fps: float) -> None:
    rows = []
    for t in range(fit.t_first, fit.t_last + 1):
        xs, ys = fit.evaluate(float(t))
        rows.append({"frame": t, "time_s": t / fps, "x_stab": float(xs[0]), "y_stab": float(ys[0])})

    suffix = path.suffix.lower()
    if suffix == ".json":
        path.write_text(
            json.dumps(
                {
                    "impact_frame": cache.impact_frame,
                    "smoothing": fit.smoothing,
                    "trajectory": rows,
                },
                indent=2,
            )
        )
    else:
        with path.open("w") as f:
            f.write("frame,time_s,x_stab,y_stab\n")
            for r in rows:
                f.write(f"{r['frame']},{r['time_s']:.6f},{r['x_stab']:.3f},{r['y_stab']:.3f}\n")


def _parse_smoothing(value: str | None) -> float | None:
    if value is None or value == "auto":
        return None
    try:
        return float(value)
    except ValueError as e:
        raise SystemExit(f"--smoothing must be 'auto' or a number, got {value!r}") from e
