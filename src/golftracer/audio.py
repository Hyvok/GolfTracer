"""Audio-based impact-frame suggestion.

A golf-ball impact is the sharpest *onset* in the soundtrack — not just loud,
but suddenly loud after a quiet pre-swing. We:

1. Pull the audio waveform via PyAV (averaged to mono).
2. High-pass at 1 kHz (removes wind/voice rumble; keeps the impact "click").
3. Compute a short-window envelope (5 ms moving average of |signal|).
4. Compute onset strength as ``envelope[i] - envelope[i - 50 ms]``, clipped
   at zero — this measures how much the envelope just rose.
5. Pick the position of the maximum onset within the trusted time window
   ``[0.5 s, duration - 1 s]``.
6. Require the max onset to be at least 5x the median onset, otherwise
   declare "no clear peak" and let the user mark impact manually.

Returns ``None`` if no audio track, the video is too short, or no
sufficiently-prominent onset is found.
"""

from __future__ import annotations

import sys
from pathlib import Path

import av
import numpy as np
from scipy.signal import butter, sosfilt

ONSET_LOOKBACK_S = 0.05
SMOOTH_WINDOW_S = 0.005
HIGH_PASS_HZ = 1000.0
MIN_ONSET_RATIO = 5.0
TRUST_HEAD_S = 0.5
TRUST_TAIL_S = 1.0

# Audio-vs-visual impact latency: sound travels ~340 m/s, so for a behind-tee
# camera 15-25m from the ball the audio click arrives ~45-75 ms after the
# visual impact. The onset detector also peaks slightly after the rise begins.
# A 70 ms shift back covers typical shooting distances; users with much
# closer or further setups can fall back to manual --impact-frame.
AUDIO_VIDEO_LATENCY_S = 0.07


def detect_impact_frame(
    video_path: str | Path,
    fps: float,
    n_frames: int,
    debug: bool = False,
) -> int | None:
    samples, sample_rate = _load_audio_mono(video_path)
    if samples is None or sample_rate is None:
        if debug:
            print("[audio-debug] no audio track", file=sys.stderr)
        return None

    duration_s = n_frames / fps
    if duration_s <= TRUST_HEAD_S + TRUST_TAIL_S:
        if debug:
            print(f"[audio-debug] video too short ({duration_s:.2f}s)", file=sys.stderr)
        return None

    sos = butter(4, HIGH_PASS_HZ, btype="high", fs=sample_rate, output="sos")
    filtered = sosfilt(sos, samples).astype(np.float32)

    abs_signal = np.abs(filtered)
    smooth_window = max(1, int(sample_rate * SMOOTH_WINDOW_S))
    if smooth_window > 1:
        kernel = np.ones(smooth_window, dtype=np.float32) / smooth_window
        envelope = np.convolve(abs_signal, kernel, mode="same")
    else:
        envelope = abs_signal

    onset_lookback = max(1, int(sample_rate * ONSET_LOOKBACK_S))
    if onset_lookback >= envelope.size:
        return None
    flux = envelope[onset_lookback:] - envelope[:-onset_lookback]
    flux = np.maximum(flux, 0.0)
    flux = np.concatenate([np.zeros(onset_lookback, dtype=flux.dtype), flux])

    start_sample = int(TRUST_HEAD_S * sample_rate)
    end_sample = int((duration_s - TRUST_TAIL_S) * sample_rate)
    valid_flux = flux[start_sample:end_sample]
    if valid_flux.size == 0:
        if debug:
            print("[audio-debug] empty trust window", file=sys.stderr)
        return None

    max_local_idx = int(np.argmax(valid_flux))
    max_value = float(valid_flux[max_local_idx])
    median = float(np.median(valid_flux)) + 1e-9
    ratio = max_value / median

    impact_sample = start_sample + max_local_idx
    raw_time_s = impact_sample / sample_rate
    corrected_time_s = max(0.0, raw_time_s - AUDIO_VIDEO_LATENCY_S)
    impact_frame = max(0, min(n_frames - 1, round(corrected_time_s * fps)))

    if debug:
        print(
            f"[audio-debug] candidate raw_t={raw_time_s:.3f}s "
            f"corrected_t={corrected_time_s:.3f}s "
            f"frame={impact_frame} onset={max_value:.4g} "
            f"median_onset={median:.4g} ratio={ratio:.1f}x "
            f"(latency comp {AUDIO_VIDEO_LATENCY_S * 1000:.0f}ms)",
            file=sys.stderr,
        )

    if ratio < MIN_ONSET_RATIO:
        if debug:
            print(
                f"[audio-debug] onset too weak (ratio {ratio:.1f}x < {MIN_ONSET_RATIO}x); "
                "declining detection",
                file=sys.stderr,
            )
        return None

    return impact_frame


def _load_audio_mono(video_path: str | Path) -> tuple[np.ndarray | None, int | None]:
    try:
        container = av.open(str(video_path))
    except av.AVError:
        return None, None

    audio_streams = [s for s in container.streams if s.type == "audio"]
    if not audio_streams:
        container.close()
        return None, None

    stream = audio_streams[0]
    sample_rate = stream.rate
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        chunks.append(arr.astype(np.float32))
    container.close()

    if not chunks:
        return None, None
    signal = np.concatenate(chunks)
    peak = float(np.max(np.abs(signal))) or 1.0
    signal = signal / peak
    return signal, int(sample_rate)
