"""HDR -> SDR preprocessing for inputs PyAV can't tonemap correctly.

PyAV's bundled libav doesn't include ``zscale``/``libplacebo``, so it can't
do proper HDR (HLG / PQ) -> SDR transfer-function conversion in-process.
For HDR sources we shell out to a system ``ffmpeg`` once to produce an SDR
Rec.709 working copy alongside the original (``<input>.sdr.mp4``), and the
rest of the pipeline operates on that copy. The working copy is cached
on disk and reused as long as it's newer than the source.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import av

HLG_TRC = 18  # ARIB STD-B67
PQ_TRC = 16  # SMPTE ST 2084
HDR_TRCS = (HLG_TRC, PQ_TRC)


def maybe_preprocess_hdr(input_path: Path, force: bool = False) -> Path:
    """Return a path to use for downstream processing.

    If ``input_path`` is HLG or PQ HDR, transcode (or reuse a cached transcode)
    to a SDR Rec.709 working copy and return that path. Otherwise return the
    original path unchanged.
    """
    color_trc = _detect_color_trc(input_path)
    if color_trc not in HDR_TRCS:
        return input_path

    sdr_path = _sdr_path_for(input_path)
    if not force and sdr_path.exists() and sdr_path.stat().st_mtime >= input_path.stat().st_mtime:
        print(f"using cached SDR working copy: {sdr_path}", file=sys.stderr)
        return sdr_path

    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            f"input is HDR (color_trc={color_trc}) but ffmpeg is not on PATH; "
            "install ffmpeg (e.g., 'sudo apt install ffmpeg')"
        )

    label = "HLG" if color_trc == HLG_TRC else "PQ"
    print(
        f"detected {label} HDR input; transcoding to SDR Rec.709 -> {sdr_path}",
        file=sys.stderr,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        _filtergraph_for(color_trc),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(sdr_path),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(
            f"ffmpeg HDR -> SDR transcode failed (return code {result.returncode}); "
            "see output above"
        )
    return sdr_path


def _detect_color_trc(path: Path) -> int:
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        return int(stream.codec_context.color_trc)
    finally:
        container.close()


def _sdr_path_for(input_path: Path) -> Path:
    return input_path.with_suffix(".sdr.mp4")


def _filtergraph_for(color_trc: int) -> str:
    # npl is the nominal peak luminance the tonemap targets. iPhone HLG
    # nominally peaks at 1000 nits but everyday scene content sits at
    # 100-300 nits; npl=500 is a compromise between mapping diffuse white
    # to a reasonable SDR brightness without crushing real highlights.
    #
    # hable: filmic tonemap with a curve that compresses both shadows and
    # highlights, naturally desaturating midtones — counters the over-bright,
    # over-saturated look of mobius (which is linear in midtones) on iPhone
    # HLG content. Default desat=2 also rolls highlights toward white
    # smoothly, suppressing the BT.2020->BT.709 over-gamut "punchy" look.
    npl = 500
    return (
        f"zscale=t=linear:npl={npl},"
        "format=gbrpf32le,"
        "zscale=p=bt709,"
        "tonemap=tonemap=hable,"
        "zscale=t=bt709:m=bt709:r=tv,"
        "format=yuv420p"
    )
