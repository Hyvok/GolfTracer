"""argparse entry point for the ``golftracer`` console script.

Subcommands:
- ``trace``  full pipeline: precompute geometry → annotate → fit → render
- ``render`` re-render an overlay video from an existing sidecar cache

Default visual parameters (start/end color, start/end width) are loaded
from a bundled config file at ``src/golftracer/default.conf``. Pass
``--config PATH`` to swap in your own. Individual CLI flags override
whichever config file is in effect.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from golftracer.audio import detect_impact_frame
from golftracer.cache import Cache, default_cache_path, make_meta
from golftracer.fit import TrajectoryFit, fit_trajectory, stabilize_clicks
from golftracer.geometry import precompute_homographies, read_video_frames
from golftracer.preprocess import maybe_preprocess_hdr
from golftracer.render import RenderStyle, hex_to_bgr, render_overlay

SUBCOMMANDS = ("trace", "render")


class ConfigArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that reads ``--flag value`` lines and full-line
    ``# comments`` from @-prefixed config files (via
    ``fromfile_prefix_chars='@'``). The leading-``#`` test is line-level so
    hex colors like ``#FF3030`` survive as token values.
    """

    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        stripped = arg_line.strip()
        if not stripped or stripped.startswith("#"):
            return []
        return shlex.split(stripped)


def main(argv: list[str] | None = None) -> int:
    argv_list = list(sys.argv[1:]) if argv is None else list(argv)
    argv_list = _preprocess_config(argv_list)

    parser = ConfigArgumentParser(prog="golftracer", description=__doc__)
    sub = parser.add_subparsers(
        dest="cmd", required=True, parser_class=ConfigArgumentParser
    )

    p_trace = sub.add_parser(
        "trace",
        help="trace a single golf shot from a video file",
        fromfile_prefix_chars="@",
    )
    p_trace.add_argument("input", type=Path, help="input video file")
    p_trace.add_argument(
        "-o", "--output", type=Path, default=None, help="output overlay video path"
    )
    p_trace.add_argument(
        "-d", "--data", type=Path, default=None, help="optional trajectory CSV/JSON path"
    )
    p_trace.add_argument(
        "--start-color",
        default="#FF3030",
        help="trace color at the impact end, #RRGGBB",
    )
    p_trace.add_argument(
        "--end-color",
        default="#FFFFFF",
        help="trace color at the apex/landing end, #RRGGBB",
    )
    p_trace.add_argument(
        "--start-width", type=int, default=4, help="trace width at the impact end, px"
    )
    p_trace.add_argument(
        "--end-width", type=int, default=2, help="trace width at the apex/landing end, px"
    )
    p_trace.add_argument(
        "--config",
        type=Path,
        default=None,
        help="path to a config file to use instead of the bundled default",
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

    p_render = sub.add_parser(
        "render",
        help="re-render overlay from a saved cache",
        fromfile_prefix_chars="@",
    )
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
    p_render.add_argument("--start-color", default="#FF3030")
    p_render.add_argument("--end-color", default="#FFFFFF")
    p_render.add_argument("--start-width", type=int, default=4)
    p_render.add_argument("--end-width", type=int, default=2)
    p_render.add_argument(
        "--config",
        type=Path,
        default=None,
        help="path to a config file to use instead of the bundled default",
    )
    p_render.add_argument(
        "--smoothing",
        default=None,
        help="override the smoothing factor stored in the cache",
    )

    args = parser.parse_args(argv_list)
    if args.cmd == "trace":
        return _cmd_trace(args)
    if args.cmd == "render":
        return _cmd_render(args)
    parser.print_help()
    return 2


def _preprocess_config(argv: list[str]) -> list[str]:
    """Inject ``@<config-path>`` after the subcommand so argparse's
    ``fromfile_prefix_chars`` mechanism picks up our config file. If the user
    passed ``--config X``, strip it and use X; otherwise use the bundled
    default. A missing/invalid bundled config produces a stderr warning and
    no @file injection (code defaults take effect); a missing/invalid user
    ``--config`` is a hard error.
    """
    subcmd_idx: int | None = None
    for i, arg in enumerate(argv):
        if arg in SUBCOMMANDS:
            subcmd_idx = i
            break
    if subcmd_idx is None:
        return argv

    user_config_path: Path | None = None
    user_config_idx: int | None = None
    i = subcmd_idx + 1
    while i < len(argv):
        if argv[i] == "--config":
            if i + 1 >= len(argv):
                # Let argparse complain about the missing value
                return argv
            user_config_path = Path(argv[i + 1])
            user_config_idx = i
            break
        i += 1

    if user_config_path is not None:
        if not user_config_path.is_file():
            print(
                f"error: --config file not found: {user_config_path}",
                file=sys.stderr,
            )
            sys.exit(2)
        if not _config_file_parses(user_config_path):
            sys.exit(2)
        new_argv = argv[: user_config_idx] + argv[user_config_idx + 2 :]
        new_argv.insert(subcmd_idx + 1, f"@{user_config_path}")
        return new_argv

    bundled = _bundled_default_conf()
    if bundled is None:
        return argv
    new_argv = list(argv)
    new_argv.insert(subcmd_idx + 1, f"@{bundled}")
    return new_argv


def _bundled_default_conf() -> Path | None:
    bundled = Path(__file__).parent / "default.conf"
    if not bundled.is_file():
        print(
            f"warning: bundled default config missing at {bundled}; using code defaults",
            file=sys.stderr,
        )
        return None
    if not _config_file_parses(bundled, lenient=True):
        return None
    return bundled


def _config_file_parses(path: Path, lenient: bool = False) -> bool:
    """Sanity-check a config file for shell-quoting issues so we can warn
    (or error) before argparse starts producing confusing messages. ``lenient``
    means failures are warnings; otherwise they print to stderr and the caller
    treats it as a hard failure.
    """
    try:
        with path.open() as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    shlex.split(stripped)
    except OSError as e:
        msg = f"could not read config {path}: {e}"
        print(("warning: " if lenient else "error: ") + msg, file=sys.stderr)
        return False
    except ValueError as e:
        msg = f"invalid syntax in config {path}: {e}"
        print(("warning: " if lenient else "error: ") + msg, file=sys.stderr)
        return False
    return True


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
    style = RenderStyle(
        start_color_bgr=hex_to_bgr(args.start_color),
        end_color_bgr=hex_to_bgr(args.end_color),
        start_width=args.start_width,
        end_width=args.end_width,
    )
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
    style = RenderStyle(
        start_color_bgr=hex_to_bgr(args.start_color),
        end_color_bgr=hex_to_bgr(args.end_color),
        start_width=args.start_width,
        end_width=args.end_width,
    )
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
