"""Audio-based impact-frame suggestion.

Pulls the audio waveform via PyAV, finds the first sharp transient peak above an
adaptive threshold inside the [0.5s, duration-1s] window, and maps the sample
index to a frame index. Returns None if no suitable peak is found, the video
has no audio track, or the peak falls outside the trusted window.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from scipy.signal import find_peaks


def detect_impact_frame(
    video_path: str | Path,
    fps: float,
    n_frames: int,
) -> int | None:
    samples, sample_rate = _load_audio_mono(video_path)
    if samples is None or sample_rate is None:
        return None

    duration_s = n_frames / fps
    if duration_s <= 1.5:
        return None

    abs_signal = np.abs(samples)
    window = max(1, int(sample_rate * 0.005))
    if window > 1:
        kernel = np.ones(window, dtype=np.float32) / window
        envelope = np.convolve(abs_signal, kernel, mode="same")
    else:
        envelope = abs_signal

    median = float(np.median(envelope))
    mad = float(np.median(np.abs(envelope - median))) + 1e-9
    threshold = median + 12.0 * mad

    distance = max(1, int(sample_rate * 0.05))
    peaks, _ = find_peaks(envelope, height=threshold, distance=distance)
    if peaks.size == 0:
        return None

    start_sample = int(0.5 * sample_rate)
    end_sample = int((duration_s - 1.0) * sample_rate)
    valid = peaks[(peaks >= start_sample) & (peaks <= end_sample)]
    if valid.size == 0:
        return None

    impact_sample = int(valid[0])
    impact_time_s = impact_sample / sample_rate
    impact_frame = round(impact_time_s * fps)
    impact_frame = max(0, min(n_frames - 1, impact_frame))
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
