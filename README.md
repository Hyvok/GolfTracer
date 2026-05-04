# GolfTracer

Trace the flight path of a golf ball — and optionally the clubhead path —
on down-the-line video footage. The output is an MP4 with the swing
arcs drawn on top, stabilized to the impact frame so the trace stays
glued to the world rather than swimming with camera shake.

<p align="center">
  <video src="https://github.com/user-attachments/assets/57bd6480-e051-4420-94bd-a2a1de4435a6" width="320" autoplay loop muted playsinline></video>
</p>

```
uv run golftracer trace shot.mp4
```

The above runs the full pipeline: detect impact, precompute camera-motion
homographies, open an annotator for you to mark the ball through the
flight, fit a spline, and render `shot.traced.mp4`.

## Requirements

- **Python 3.11+**
- **[`uv`](https://docs.astral.sh/uv/)** for dependency management
- **A CUDA-capable GPU** — SuperPoint + LightGlue run there for the
  camera-motion homographies. The default Torch wheels are pinned to
  CUDA 12.8 (Blackwell-compatible).
- **`ffmpeg` on `PATH`** for HDR sources (HLG / PQ — e.g. modern iPhone
  HDR videos). PyAV's bundled libav can't tonemap HDR correctly, so for
  those inputs we shell out to `ffmpeg` once with `zscale + tonemap` to
  produce an SDR Rec.709 working copy alongside the original (cached as
  `<input>.sdr.mp4`). SDR sources don't need `ffmpeg`.

  Install on Debian / Ubuntu (incl. WSL):

  ```
  sudo apt install ffmpeg
  ```

## Install

Clone and sync:

```
git clone https://github.com/Hyvok/GolfTracer.git
cd GolfTracer
uv sync
```

`uv sync` resolves the CUDA-12.8 Torch wheels and installs LightGlue
straight from its GitHub source (per `pyproject.toml`). First sync
takes a few minutes.

Verify:

```
uv run golftracer --help
```

## Usage

### Trace a shot

```
uv run golftracer trace path/to/shot.mp4
```

The pipeline runs in five steps:

1. **Audio impact detection.** A spike in the audio waveform locates
   the impact frame. If the detector misfires, override with
   `--impact-frame N`.
2. **Camera-motion homographies.** SuperPoint extracts features per
   frame, LightGlue matches them, and a chained similarity transform
   stabilizes every frame to the impact frame. This is the slow step
   (~1 frame / 50–100 ms on a recent GPU). Results are cached to
   `<input>.gt.npz` so subsequent runs skip it.
3. **Annotation.** A PySide6 window opens at the impact frame. Click
   the ball through every frame you want to anchor the trace through.
   Press `c` to switch to clubhead-marking mode and click the club
   path through the swing if you want a club trace too. Annotation
   autosaves on every click.
4. **Spline fit.** A cubic smoothing spline is fit to each set of
   clicks, in stabilized impact-frame coordinates. Per-click 2D
   residuals drive an IRLS pass that automatically downweights
   egregious outliers (e.g. a single click 30 px off the ball).
5. **Render.** Each trace is drawn over every frame as up to three
   layers — optional blurred glow underneath, always-on body, optional
   bright core on top — projected back through `inv(homography[i])`
   to land on the moving subject. Output is `<input>.traced.mp4` with
   the original audio re-muxed unchanged.

### Annotator keys

| Key                         | Action                                       |
| --------------------------- | -------------------------------------------- |
| Left arrow / Right arrow    | step previous / next frame                   |
| Left click                  | mark target on this frame, advance one frame |
| Right click                 | undo last click (any frame)                  |
| `u`                         | undo last click (same as right click)        |
| `s`                         | toggle stabilized preview                    |
| `c`                         | switch between ball and club marking         |
| `f`                         | finish annotation, fit splines, render       |
| `q` / `Esc`                 | abort (clicks remain saved in the cache)     |

A 4× zoom-loupe near the cursor helps you click the apex ball, which is
typically only a few pixels wide. Previously committed marks reproject
onto the current frame as small dots so you can spot bad clicks at a
glance.

You need **at least 4 clicks** for a spline fit (minimum cubic
constraint). Twenty to forty well-spaced clicks across the trajectory
gives a clean trace; densely clicking the same area provides little
extra information.

### Re-render from cache

If the visual is wrong but the clicks and homographies are good, skip
the slow steps and re-render directly from the cache:

```
uv run golftracer render path/to/shot.mp4.gt.npz path/to/shot.mp4
```

The second positional argument is the source video; if the cache
remembers its own input path you can omit it.

### Fixing a misdetected impact frame

The audio detector sometimes picks the wrong frame — a clap from
spectators, mic noise, an early swing thump. The `impact_frame` is the
anchor the homographies are chained around, so getting it badly wrong
shows up as a noticeably warped or offset stabilization, especially on
frames far from the anchor.

Pass `--impact-frame N` on the trace command and audio detection is
skipped:

```
uv run golftracer trace --impact-frame 127 path/to/shot.mp4
```

If a cache already exists with a different `impact_frame`, the
homographies are recomputed against the new anchor. **Your clicks are
preserved** — they're stored in raw pixel coordinates, so re-anchoring
the homography chain doesn't invalidate them. Expect the rerun to
spend the slow geometry step again, then drop you straight back into
the annotator with everything you'd already marked.

If you'd rather not modify the saved cache (e.g., quick experiment
with a different anchor for a single render), pass `--no-cache`:

```
uv run golftracer trace --impact-frame 127 --no-cache path/to/shot.mp4
```

`--no-cache` bypasses both reading and writing the sidecar, so
homographies recompute on each run and your existing cache file is
left untouched (along with any clicks in it).

### Export trajectory data

Pass `-d trajectory.csv` (or `.json`) on either subcommand to write the
fitted (frame, time, x_stab, y_stab, club_x_stab, club_y_stab) tuples
alongside the video.

## Configuration

Default visual parameters live in
[`src/golftracer/default.conf`](src/golftracer/default.conf). Open it
to see every available flag with sensible defaults — every CLI flag
listed below can also be set there. Pass `--config PATH` to use a
different file. Individual CLI flags override whichever config is in
effect.

### Trace styling

Each trace (ball and optionally club) is composed from up to three
draw layers, drawn bottom-to-top:

- **glow** — optional blurred halo under the line. Off by default.
- **body** — always-on solid line.
- **core** — optional thin bright line on top. Off by default.

Per layer, color lerps between a `start-color` and `end-color` value
along either trace position (`color-by progress`) or per-segment speed
(`color-by speed`). The `age-fade` modifier optionally dims segments
toward black:

- `off` — no fade.
- `fade-from-start` — oldest segment is darkest, newest at full
  brightness.
- `fade-from-end` — newest segment is darkest, oldest at full
  brightness.

Glow has two extra knobs: `--*-glow-blur` (Gaussian kernel size, in px)
and `--*-glow-opacity` (composite alpha, 0–1).

Each knob exists in `--ball-*` and `--club-*` form for independent
styling. The bundled `default.conf` ships with the body active and a
commented-out flame-style block per trace you can uncomment to enable.

### Smoothing

Two flags control how aggressively the spline cuts through noisy clicks:

- `--ball-smoothing` — defaults to `auto` (scipy's default
  `s = n_clicks`).
- `--club-smoothing` — defaults to `auto*25` (= 25 × n_clicks). Higher
  than the ball because clubhead clicks at the top of the backswing
  pack densely into a small spatial region, and the cubic spline
  wobbles unless the smoothing budget is generous.

Both accept three forms:

- `auto` — scipy's default budget.
- `auto*N` — scales with click count, e.g. `auto*40` for very noisy
  marks.
- a literal number — sets `s` directly.

If the trace looks kinky, raise the smoothing for that trace. If it
looks too cut-through-the-curves, lower it.

## Cache file (`.gt.npz`)

Each input video gets a sidecar `<input>.gt.npz` that holds:

- per-frame cumulative similarity homographies (slow to recompute)
- ball clicks and clubhead clicks
- the chosen impact frame
- fit metadata (smoothing factor)

This lets you iterate on visual parameters or click corrections without
re-running geometry. Delete the file to start fresh; pass `--no-cache`
to skip it on a single run.

## Limitations

- **Camera framing.** Designed for a roughly stationary
  down-the-line setup. Severe handheld shake or aggressive panning
  degrades the homography stabilization and can make the trace's
  late-frame projection drift.
- **HDR.** Only HLG and PQ are auto-tonemapped. Other transfer
  functions fall back to PyAV's default decoder.
- **GPU.** Inference is CUDA-only; no CPU fallback for SuperPoint /
  LightGlue.

## Development

Run the test suite:

```
uv run pytest
```

Lint:

```
uv run ruff check
```

Pre-commit hooks (`uv run pre-commit install`) format-and-lint on every
commit.

## License

MIT — see `pyproject.toml`.
