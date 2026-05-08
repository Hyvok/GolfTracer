"""argparse entry point for the ``golftracer`` console script.

Subcommands:
- ``trace``  full pipeline: precompute geometry → annotate → fit → render
- ``render`` re-render an overlay video from an existing sidecar cache

Visual parameters are loaded from a bundled config file at
``src/golftracer/default.conf``. Each trace (ball, club) is composed of
up to three draw layers (body, glow, core) — see the bundled config for
the available knobs. Pass ``--config PATH`` to swap in your own; individual
CLI flags override whichever config file is in effect.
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
from golftracer.render import LayerStyle, TraceStyle, hex_to_bgr, render_overlay

SUBCOMMANDS = ("trace", "render")

COLOR_BY_CHOICES = ("progress", "speed")
AGE_FADE_CHOICES = ("off", "fade-from-start", "fade-from-end")
TOGGLE_CHOICES = ("on", "off")
STYLE_CHOICES = ("round", "line")

# Per-layer default values. The body's defaults are visible (it's always
# drawn). Glow and core values only take effect when the corresponding
# toggle is flipped to "on" — they're set to plausible "flame look"
# starting points so the result is visible the moment a user opts in.
_BALL_BODY_DEFAULTS = {
    "start_color": "#FF3030",
    "end_color": "#FFFFFF",
    "start_width": 4,
    "end_width": 2,
    "color_by": "progress",
    "age_fade": "off",
    "style": "round",
}
_CLUB_BODY_DEFAULTS = {
    "start_color": "#6464FF",
    "end_color": "#9696FF",
    "start_width": 3,
    "end_width": 1,
    "color_by": "progress",
    "age_fade": "off",
    "style": "round",
}
_BALL_GLOW_DEFAULTS = {
    "start_color": "#C86400",
    "end_color": "#B40000",
    "start_width": 20,
    "end_width": 20,
    "color_by": "speed",
    "age_fade": "fade-from-start",
    "style": "round",
    "blur": 25,
    "opacity": 0.7,
}
_CLUB_GLOW_DEFAULTS = {
    "start_color": "#6464FF",
    "end_color": "#960000",
    "start_width": 15,
    "end_width": 15,
    "color_by": "speed",
    "age_fade": "fade-from-start",
    "style": "round",
    "blur": 25,
    "opacity": 0.7,
}
_BALL_CORE_DEFAULTS = {
    "start_color": "#FFFFB4",
    "end_color": "#FFFFFF",
    "start_width": 2,
    "end_width": 1,
    "color_by": "speed",
    "age_fade": "off",
    "style": "round",
}
_CLUB_CORE_DEFAULTS = {
    "start_color": "#FFFF00",
    "end_color": "#FFFFDC",
    "start_width": 2,
    "end_width": 1,
    "color_by": "speed",
    "age_fade": "off",
    "style": "round",
}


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

    def _read_args_from_files(self, arg_strings: list[str]) -> list[str]:
        new_arg_strings = []
        for arg_string in arg_strings:
            if arg_string.startswith(self.fromfile_prefix_chars):
                filename = arg_string[1:]
                try:
                    with open(filename, encoding="utf-8") as f:
                        for line in f:
                            new_arg_strings.extend(self.convert_arg_line_to_args(line))
                except Exception as e:
                    self.error(str(e))
            else:
                new_arg_strings.append(arg_string)
        return new_arg_strings


def _add_layer_flags(
    parser: argparse.ArgumentParser,
    prefix: str,
    defaults: dict,
    *,
    include_toggle: bool = False,
    include_glow_knobs: bool = False,
) -> None:
    if include_toggle:
        parser.add_argument(
            f"--{prefix}",
            choices=TOGGLE_CHOICES,
            default="off",
        )
    parser.add_argument(f"--{prefix}-start-color", default=defaults["start_color"])
    parser.add_argument(f"--{prefix}-end-color", default=defaults["end_color"])
    parser.add_argument(
        f"--{prefix}-color-by",
        choices=COLOR_BY_CHOICES,
        default=defaults["color_by"],
    )
    parser.add_argument(
        f"--{prefix}-age-fade",
        choices=AGE_FADE_CHOICES,
        default=defaults["age_fade"],
    )
    parser.add_argument(
        f"--{prefix}-style",
        choices=STYLE_CHOICES,
        default=defaults["style"],
    )
    parser.add_argument(
        f"--{prefix}-start-width",
        type=int,
        default=defaults["start_width"],
    )
    parser.add_argument(
        f"--{prefix}-end-width",
        type=int,
        default=defaults["end_width"],
    )
    parser.add_argument(
        f"--{prefix}-opacity",
        type=float,
        default=defaults.get("opacity", 1.0),
    )
    parser.add_argument(
        f"--{prefix}-trail-length",
        type=int,
        default=defaults.get("trail_length", 0),
    )
    if include_glow_knobs:
        parser.add_argument(
            f"--{prefix}-blur",
            type=int,
            default=defaults["blur"],
        )


def _add_visual_flags(parser: argparse.ArgumentParser) -> None:
    _add_layer_flags(parser, "ball-body", _BALL_BODY_DEFAULTS)
    _add_layer_flags(
        parser,
        "ball-glow",
        _BALL_GLOW_DEFAULTS,
        include_toggle=True,
        include_glow_knobs=True,
    )
    _add_layer_flags(
        parser,
        "ball-core",
        _BALL_CORE_DEFAULTS,
        include_toggle=True,
    )
    _add_layer_flags(parser, "club-body", _CLUB_BODY_DEFAULTS)
    _add_layer_flags(
        parser,
        "club-glow",
        _CLUB_GLOW_DEFAULTS,
        include_toggle=True,
        include_glow_knobs=True,
    )
    _add_layer_flags(
        parser,
        "club-core",
        _CLUB_CORE_DEFAULTS,
        include_toggle=True,
    )


def _build_layer(args: argparse.Namespace, prefix: str, with_glow: bool = False) -> LayerStyle:
    attr = prefix.replace("-", "_")

    def _g(field: str):
        return getattr(args, f"{attr}_{field}")

    return LayerStyle(
        start_color_bgr=hex_to_bgr(_g("start_color")),
        end_color_bgr=hex_to_bgr(_g("end_color")),
        start_width=_g("start_width"),
        end_width=_g("end_width"),
        color_by=_g("color_by"),
        age_fade=_g("age_fade"),
        style=_g("style"),
        blur=_g("blur") if with_glow else 0,
        opacity=_g("opacity"),
        trail_length=_g("trail_length"),
    )


def _build_trace_style(args: argparse.Namespace, trace: str) -> TraceStyle:
    body = _build_layer(args, f"{trace}-body")
    glow = (
        _build_layer(args, f"{trace}-glow", with_glow=True)
        if getattr(args, f"{trace}_glow") == "on"
        else None
    )
    core = _build_layer(args, f"{trace}-core") if getattr(args, f"{trace}_core") == "on" else None
    return TraceStyle(body=body, glow=glow, core=core)


def main(argv: list[str] | None = None) -> int:
    argv_list = list(sys.argv[1:]) if argv is None else list(argv)
    argv_list = _preprocess_config(argv_list)

    parser = ConfigArgumentParser(prog="golftracer", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=ConfigArgumentParser)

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
        "--ball-smoothing",
        default="auto",
        help=(
            "spline smoothing factor (scipy UnivariateSpline `s`) for the ball. "
            "'auto' uses scipy's default (s = n_clicks); higher = smoother."
        ),
    )
    p_trace.add_argument(
        "--club-smoothing",
        default="auto*25",
        help=(
            "smoothing factor for the club trace. Defaults to 'auto*25' "
            "(25 * n_clicks), since the dense clicks at the top of the "
            "backswing need more aggressive smoothing than the ball."
        ),
    )
    _add_visual_flags(p_trace)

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
    p_render.add_argument(
        "--config",
        type=Path,
        default=None,
        help="path to a config file to use instead of the bundled default",
    )
    p_render.add_argument(
        "--ball-smoothing",
        default=None,
        help="override the ball smoothing factor stored in the cache",
    )
    p_render.add_argument(
        "--club-smoothing",
        default=None,
        help="override the club smoothing factor stored in the cache",
    )
    _add_visual_flags(p_render)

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
        new_argv = argv[:user_config_idx] + argv[user_config_idx + 2 :]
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
        with path.open(encoding="utf-8") as f:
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
            ball_clicks=np.zeros((0, 3), dtype=np.float64),
            impact_frame=impact_frame,
            meta=make_meta(
                args.input, info.fps, info.width, info.height, args.max_side, info.n_frames
            ),
        )
        if not args.no_cache:
            cache.save(cache_path)
            print(f"wrote cache to {cache_path}", file=sys.stderr)
    elif cache.impact_frame != impact_frame:
        # Warm cache but the impact frame is being overridden — rebuild the
        # homographies against the new anchor while preserving the user's
        # clicks. Clicks are stored in raw pixel coords, so they remain
        # valid regardless of which frame the homography chain anchors at.
        print(
            f"impact frame changed ({cache.impact_frame} -> {impact_frame}); "
            f"recomputing homographies (clicks preserved)",
            file=sys.stderr,
        )
        cache.homographies = precompute_homographies(
            frames, impact_frame=impact_frame, max_side=args.max_side
        )
        cache.impact_frame = impact_frame
        cache.meta = make_meta(
            args.input, info.fps, info.width, info.height, args.max_side, info.n_frames
        )
        if not args.no_cache:
            cache.save(cache_path)
            print(f"wrote cache to {cache_path}", file=sys.stderr)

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

    if cache.ball_clicks.shape[0] < 4 and cache.club_clicks.shape[0] < 4:
        print(
            "error: need at least 4 clicks for either ball or club fit",
            file=sys.stderr,
        )
        return 1

    ball_fit = None
    if cache.ball_clicks.shape[0] >= 4:
        ball_smoothing = _resolve_smoothing(args.ball_smoothing, cache.ball_clicks.shape[0])
        ball_stab = stabilize_clicks(cache.ball_clicks, cache.homographies)
        ball_fit = fit_trajectory(ball_stab, smoothing=ball_smoothing)
        cache.meta["smoothing"] = ball_fit.smoothing

    club_fit = None
    if cache.club_clicks.shape[0] >= 4:
        club_smoothing = _resolve_smoothing(args.club_smoothing, cache.club_clicks.shape[0])
        club_stab = stabilize_clicks(cache.club_clicks, cache.homographies)
        club_fit = fit_trajectory(club_stab, smoothing=club_smoothing)
        cache.meta["club_smoothing"] = club_fit.smoothing

    if not args.no_cache:
        cache.save(cache_path)

    output_path = args.output or args.input.with_suffix(".traced" + args.input.suffix)
    ball_style = _build_trace_style(args, "ball")
    club_style = _build_trace_style(args, "club")
    render_overlay(
        frames=frames,
        homographies=cache.homographies,
        ball_fit=ball_fit,
        club_fit=club_fit,
        ball_style=ball_style,
        club_style=club_style,
        fps=info.fps,
        output_path=output_path,
        source_video_path=processing_path,
    )
    print(f"wrote overlay video to {output_path}", file=sys.stderr)

    if args.data is not None:
        _write_data(args.data, cache, ball_fit, club_fit, info.fps)
        print(f"wrote trajectory data to {args.data}", file=sys.stderr)

    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    cache = Cache.load(args.cache)
    if cache.ball_clicks.shape[0] < 4 and cache.club_clicks.shape[0] < 4:
        print(
            "error: cache has fewer than 4 clicks for either ball or club; cannot fit a spline",
            file=sys.stderr,
        )
        return 1

    ball_fit = None
    if cache.ball_clicks.shape[0] >= 4:
        smoothing = (
            _resolve_smoothing(args.ball_smoothing, cache.ball_clicks.shape[0])
            if args.ball_smoothing is not None
            else cache.meta.get("smoothing")
        )
        ball_stab = stabilize_clicks(cache.ball_clicks, cache.homographies)
        ball_fit = fit_trajectory(ball_stab, smoothing=smoothing)

    club_fit = None
    if cache.club_clicks.shape[0] >= 4:
        c_smoothing = (
            _resolve_smoothing(args.club_smoothing, cache.club_clicks.shape[0])
            if args.club_smoothing is not None
            else cache.meta.get("club_smoothing")
        )
        c_stab = stabilize_clicks(cache.club_clicks, cache.homographies)
        club_fit = fit_trajectory(c_stab, smoothing=c_smoothing)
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
    ball_style = _build_trace_style(args, "ball")
    club_style = _build_trace_style(args, "club")
    render_overlay(
        frames=frames,
        homographies=cache.homographies,
        ball_fit=ball_fit,
        club_fit=club_fit,
        ball_style=ball_style,
        club_style=club_style,
        fps=info.fps,
        output_path=output_path,
        source_video_path=processing_path,
    )
    print(f"wrote overlay video to {output_path}", file=sys.stderr)

    if args.data is not None:
        _write_data(args.data, cache, ball_fit, club_fit, info.fps)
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


def _write_data(
    path: Path,
    cache: Cache,
    ball_fit: TrajectoryFit | None,
    club_fit: TrajectoryFit | None,
    fps: float,
) -> None:
    rows = []
    t_first, t_last = 999999, -1
    if ball_fit is not None:
        t_first = min(t_first, ball_fit.t_first)
        t_last = max(t_last, ball_fit.t_last)
    if club_fit is not None:
        t_first = min(t_first, club_fit.t_first)
        t_last = max(t_last, club_fit.t_last)

    if t_first <= t_last:
        for t in range(t_first, t_last + 1):
            row = {"frame": t, "time_s": t / fps}
            if ball_fit is not None and ball_fit.t_first <= t <= ball_fit.t_last:
                xs, ys = ball_fit.evaluate(float(t))
                row["x_stab"] = float(xs[0])
                row["y_stab"] = float(ys[0])
            if club_fit is not None and club_fit.t_first <= t <= club_fit.t_last:
                xs, ys = club_fit.evaluate(float(t))
                row["club_x_stab"] = float(xs[0])
                row["club_y_stab"] = float(ys[0])
            rows.append(row)

    suffix = path.suffix.lower()
    if suffix == ".json":
        path.write_text(
            json.dumps(
                {
                    "impact_frame": int(ball_fit.t_first) if ball_fit else None,
                    "smoothing": ball_fit.smoothing if ball_fit else None,
                    "club_smoothing": club_fit.smoothing if club_fit else None,
                    "trajectory": rows,
                },
                indent=2,
            )
        )
    else:
        with path.open("w") as f:
            f.write("frame,time_s,x_stab,y_stab,club_x_stab,club_y_stab\n")
            for r in rows:
                x = f"{r['x_stab']:.3f}" if "x_stab" in r else ""
                y = f"{r['y_stab']:.3f}" if "y_stab" in r else ""
                cx = f"{r['club_x_stab']:.3f}" if "club_x_stab" in r else ""
                cy = f"{r['club_y_stab']:.3f}" if "club_y_stab" in r else ""
                f.write(f"{r['frame']},{r['time_s']:.6f},{x},{y},{cx},{cy}\n")


def _resolve_smoothing(value: str | None, n_clicks: int) -> float | None:
    """Translate a user-supplied smoothing string into a numeric ``s`` for
    scipy's UnivariateSpline. ``None`` and ``'auto'`` defer to scipy's default
    (``s = n_clicks``). ``'auto*N'`` returns ``N * n_clicks`` — useful as a
    bundled default for traces that need consistently more smoothing (e.g.,
    the clubhead, where dense clicks at the top of the backswing make the
    cubic spline wobble at scipy's default budget).
    """
    if value is None or value == "auto":
        return None
    if isinstance(value, str) and value.startswith("auto*"):
        try:
            return float(value[5:]) * float(n_clicks)
        except ValueError as e:
            raise SystemExit(
                f"smoothing must be 'auto', 'auto*N', or a number, got {value!r}"
            ) from e
    try:
        return float(value)
    except ValueError as e:
        raise SystemExit(f"smoothing must be 'auto', 'auto*N', or a number, got {value!r}") from e
