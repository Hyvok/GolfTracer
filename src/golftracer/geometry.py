"""Per-frame homography precompute via SuperPoint + LightGlue.

Reads frames sequentially, extracts features on a downsized copy (longest side
``max_side``), matches each consecutive pair with LightGlue, estimates a
similarity transform via OpenCV RANSAC in the *original* pixel space, applies
sanity checks, then chains forward and backward from the impact frame to build
cumulative homographies that map each frame's pixels into the impact frame's
coordinate system.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from tqdm import tqdm

MIN_INLIERS = 30
MAX_TRANSLATION_FRACTION = 0.5
MIN_SCALE = 0.7
MAX_SCALE = 1.4


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int


def read_video_frames(video_path: str | Path) -> tuple[list[np.ndarray], VideoInfo]:
    """Decode a video to a list of upright BGR frames (full resolution) plus stream info.

    Honors the per-frame ``rotation`` attribute (from the mov displaymatrix /
    legacy ``rotate`` tag) so portrait phone videos come out portrait. The
    returned ``VideoInfo`` width/height reflect the rotated frame dimensions.
    """
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 30.0

    frames: list[np.ndarray] = []
    rotation = 0
    for i, frame in enumerate(container.decode(stream)):
        img = frame.to_ndarray(format="bgr24")
        if i == 0:
            rotation = _normalize_rotation(getattr(frame, "rotation", 0))
            if rotation:
                print(
                    f"applying displaymatrix rotation: {rotation} degrees",
                    file=sys.stderr,
                )
        if rotation:
            img = _apply_rotation(img, rotation)
        frames.append(img)
    container.close()

    if not frames:
        raise RuntimeError(f"no decodable frames in {video_path}")

    h, w = frames[0].shape[:2]
    return frames, VideoInfo(width=w, height=h, fps=fps, n_frames=len(frames))


def _normalize_rotation(rot: float | int | None) -> int:
    if not rot:
        return 0
    r = round(float(rot)) % 360
    if r >= 180:
        r -= 360
    if r in (-90, 90, 180, -180):
        return 180 if r == -180 else r
    return 0


def _apply_rotation(img: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotation == -90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    return img


def precompute_homographies(
    frames: list[np.ndarray],
    impact_frame: int,
    max_side: int = 1280,
    device: str | None = None,
) -> np.ndarray:
    """Run feature extraction + matching, return cumulative homographies (N,3,3)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    extractor, matcher = _load_models(device)

    h, w = frames[0].shape[:2]
    scale = max_side / max(h, w) if max(h, w) > max_side else 1.0
    new_w = round(w * scale)
    new_h = round(h * scale)

    pairwise: list[np.ndarray] = []
    prev_feats = None
    inv_scale = 1.0 / scale if scale != 1.0 else 1.0
    bad_pairs: list[int] = []

    for i, frame in enumerate(tqdm(frames, desc="features+matching", unit="frame")):
        small = (
            cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            if scale != 1.0
            else frame
        )
        feats = _extract(extractor, small, device)
        if prev_feats is not None:
            H = _match_and_estimate(
                matcher,
                prev_feats,
                feats,
                inv_scale,
                frame_size=(w, h),
                pair_idx=i - 1,
                bad_pairs=bad_pairs,
            )
            pairwise.append(H)
        prev_feats = feats

    if bad_pairs:
        msg = (
            f"warning: {len(bad_pairs)} frame pair(s) failed sanity checks and were "
            f"replaced with identity: {bad_pairs[:20]}" + ("..." if len(bad_pairs) > 20 else "")
        )
        print(msg, file=sys.stderr)

    return _chain_homographies(pairwise, impact_frame=impact_frame, n_frames=len(frames))


def _load_models(device: str):
    from lightglue import LightGlue, SuperPoint

    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)
    return extractor, matcher


def _extract(extractor, bgr: np.ndarray, device: str) -> dict:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        feats = extractor.extract(tensor)
    return feats


def _match_and_estimate(
    matcher,
    feats0: dict,
    feats1: dict,
    inv_scale: float,
    frame_size: tuple[int, int],
    pair_idx: int,
    bad_pairs: list[int],
) -> np.ndarray:
    from lightglue.utils import rbd

    with torch.inference_mode():
        out = matcher({"image0": feats0, "image1": feats1})
    f0, f1, m = (rbd(x) for x in (feats0, feats1, out))
    matches = m["matches"]

    if matches.shape[0] < MIN_INLIERS:
        bad_pairs.append(pair_idx)
        return np.eye(3, dtype=np.float64)

    kpts0 = f0["keypoints"][matches[..., 0]].detach().cpu().numpy() * inv_scale
    kpts1 = f1["keypoints"][matches[..., 1]].detach().cpu().numpy() * inv_scale

    M, inliers = cv2.estimateAffinePartial2D(
        kpts0,
        kpts1,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.999,
    )
    if M is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        bad_pairs.append(pair_idx)
        return np.eye(3, dtype=np.float64)

    H = np.eye(3, dtype=np.float64)
    H[:2, :] = M

    if not _is_sane(H, frame_size):
        bad_pairs.append(pair_idx)
        return np.eye(3, dtype=np.float64)

    return H


def _is_sane(H: np.ndarray, frame_size: tuple[int, int]) -> bool:
    w, h = frame_size
    tx, ty = float(H[0, 2]), float(H[1, 2])
    if abs(tx) > MAX_TRANSLATION_FRACTION * w or abs(ty) > MAX_TRANSLATION_FRACTION * h:
        return False
    a, b = float(H[0, 0]), float(H[0, 1])
    scale = float(np.hypot(a, b))
    return MIN_SCALE <= scale <= MAX_SCALE


def _chain_homographies(
    pairwise: list[np.ndarray],
    impact_frame: int,
    n_frames: int,
) -> np.ndarray:
    """Build per-frame cumulative transforms that map frame i's pixels to the impact frame.

    ``pairwise[i]`` maps frame i's coords to frame i+1's coords (the M from
    ``estimateAffinePartial2D(src=kpts_i, dst=kpts_{i+1})``). We invert when
    walking forward from the impact frame, and apply directly when walking
    backward.
    """
    out = np.zeros((n_frames, 3, 3), dtype=np.float64)
    out[impact_frame] = np.eye(3)

    for i in range(impact_frame + 1, n_frames):
        H_pair = pairwise[i - 1]
        out[i] = out[i - 1] @ np.linalg.inv(H_pair)

    for i in range(impact_frame - 1, -1, -1):
        H_pair = pairwise[i]
        out[i] = out[i + 1] @ H_pair

    return out
