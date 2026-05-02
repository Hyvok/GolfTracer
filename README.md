# GolfTracer

Trace the flight path of a golf ball on down-the-line video footage.

```
uv run golftracer trace shot.mp4
```

## Requirements

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- A CUDA-capable GPU (SuperPoint + LightGlue run there for the camera-motion compensation)
- **`ffmpeg`** on `PATH` — required for HDR sources (HLG / PQ, e.g. iPhone HDR
  videos). PyAV's bundled libav can't tonemap HDR correctly, so for those
  inputs we shell out to `ffmpeg` once with `zscale + tonemap` to produce a
  SDR Rec.709 working copy alongside the original (cached as
  `<input>.sdr.mp4`). SDR sources don't need ffmpeg.

  Install on Debian/Ubuntu (incl. WSL):

  ```
  sudo apt install ffmpeg
  ```
