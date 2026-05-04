"""PySide6 click-through annotator.

Opens the user at ``impact_frame - 1``, lets them step frames and click the
ball (or, in club mode, the clubhead). Each commit autosaves to the sidecar
cache so an accidental quit never loses work. A zoom-loupe inset renders a
4x view around the cursor (the apex ball is only a few pixels wide).
Previously committed clicks are reprojected onto the current frame as small
dots so the user can spot bad clicks.

Keys::
    LeftArrow / RightArrow   step prev / next frame
    LeftClick                mark target on this frame, advance one frame
    RightClick               undo last click (any frame)
    u                        undo last click (same as RightClick)
    s                        toggle stabilized preview
    c                        switch between ball and club marking
    i                        mark the current frame as the impact frame
    f                        finish annotation, fit, render
    q / Esc                  abort (clicks remain saved in the cache)
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget

from golftracer.cache import Cache

LOUPE_SIZE_PX = 220
LOUPE_REGION_PX = 55
LOUPE_ZOOM = 4
DOT_RADIUS = 6
BALL_MARK_COLOR = (0, 255, 255)  # BGR yellow
BALL_DOT_COLOR = (255, 0, 255)  # BGR magenta — high contrast vs grass and sky
CLUB_MARK_COLOR = (0, 200, 0)  # BGR green
CLUB_DOT_COLOR = (255, 100, 100)  # BGR light blue
HUD_COLOR = (255, 255, 255)
HUD_SHADOW = (0, 0, 0)
HUD_FONT_SCALE = 0.7
HUD_LINE_HEIGHT = 32
HUD_TEXT_THICKNESS = 2
HUD_SHADOW_THICKNESS = 4


@dataclass
class AnnotatorResult:
    finished: bool
    cache: Cache


class FrameCanvas(QWidget):
    """Widget that paints the current BGR numpy image with a zoom-loupe overlay."""

    leftClicked = Signal(int, int)
    rightClicked = Signal(int, int)
    mouseMoved = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self._pixmap: QPixmap | None = None
        self._image_w: int = 0
        self._image_h: int = 0
        self._cursor_image_xy: tuple[int, int] | None = None
        self._loupe_source: np.ndarray | None = None

    def set_image(self, bgr: np.ndarray, loupe_source: np.ndarray) -> None:
        """``bgr`` is the painted canvas (HUD + dots + marks); ``loupe_source``
        is the unmarked image used for the zoom-loupe so the loupe shows the
        actual pixels rather than overlay graphics."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._image_w, self._image_h = w, h
        self._loupe_source = loupe_source
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        from PySide6.QtCore import QSize

        if self._image_w and self._image_h:
            return QSize(self._image_w, self._image_h)
        return QSize(1280, 720)

    def _widget_to_image_xy(self, pos: QPoint) -> tuple[int, int] | None:
        if self._pixmap is None:
            return None
        ww, wh = self.width(), self.height()
        iw, ih = self._image_w, self._image_h
        scale = min(ww / iw, wh / ih)
        draw_w = iw * scale
        draw_h = ih * scale
        offset_x = (ww - draw_w) / 2
        offset_y = (wh - draw_h) / 2
        xi = (pos.x() - offset_x) / scale
        yi = (pos.y() - offset_y) / scale
        if xi < 0 or yi < 0 or xi >= iw or yi >= ih:
            return None
        return round(xi), round(yi)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        ixy = self._widget_to_image_xy(event.position().toPoint())
        if ixy is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.leftClicked.emit(*ixy)
        elif event.button() == Qt.MouseButton.RightButton:
            self.rightClicked.emit(*ixy)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        ixy = self._widget_to_image_xy(event.position().toPoint())
        if ixy is None:
            self._cursor_image_xy = None
        else:
            self._cursor_image_xy = ixy
            self.mouseMoved.emit(*ixy)
        self.update()

    def leaveEvent(self, _event) -> None:
        self._cursor_image_xy = None
        self.update()

    def paintEvent(self, _event) -> None:
        if self._pixmap is None:
            return
        painter = QPainter(self)
        ww, wh = self.width(), self.height()
        iw, ih = self._image_w, self._image_h
        scale = min(ww / iw, wh / ih)
        draw_w = iw * scale
        draw_h = ih * scale
        offset_x = (ww - draw_w) / 2
        offset_y = (wh - draw_h) / 2
        painter.drawPixmap(int(offset_x), int(offset_y), int(draw_w), int(draw_h), self._pixmap)

        if self._cursor_image_xy is not None and self._loupe_source is not None:
            self._paint_loupe(painter, self._cursor_image_xy)
        painter.end()

    def _paint_loupe(self, painter: QPainter, image_xy: tuple[int, int]) -> None:
        cx, cy = image_xy
        src = self._loupe_source
        h, w = src.shape[:2]
        half = LOUPE_REGION_PX // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, cx + half)
        y1 = min(h, cy + half)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        crop = src[y0:y1, x0:x1]
        zoomed = cv2.resize(
            crop,
            (LOUPE_SIZE_PX, LOUPE_SIZE_PX),
            interpolation=cv2.INTER_NEAREST,
        )
        cv2.line(
            zoomed,
            (LOUPE_SIZE_PX // 2, 0),
            (LOUPE_SIZE_PX // 2, LOUPE_SIZE_PX),
            (0, 255, 255),
            1,
        )
        cv2.line(
            zoomed,
            (0, LOUPE_SIZE_PX // 2),
            (LOUPE_SIZE_PX, LOUPE_SIZE_PX // 2),
            (0, 255, 255),
            1,
        )
        cv2.rectangle(
            zoomed,
            (0, 0),
            (LOUPE_SIZE_PX - 1, LOUPE_SIZE_PX - 1),
            (255, 255, 255),
            1,
        )
        rgb = cv2.cvtColor(zoomed, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data,
            LOUPE_SIZE_PX,
            LOUPE_SIZE_PX,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

        # Position the loupe just above the cursor, centered horizontally on it.
        # Flip below the cursor when there isn't room above; clamp to keep it
        # on-screen near the edges.
        ww, wh = self.width(), self.height()
        iw, ih = self._image_w, self._image_h
        scale = min(ww / iw, wh / ih)
        draw_w = iw * scale
        draw_h = ih * scale
        view_offset_x = (ww - draw_w) / 2
        view_offset_y = (wh - draw_h) / 2
        cursor_wx = cx * scale + view_offset_x
        cursor_wy = cy * scale + view_offset_y

        margin = 16
        loupe_x = round(cursor_wx - LOUPE_SIZE_PX / 2)
        loupe_y = round(cursor_wy - LOUPE_SIZE_PX - margin)
        if loupe_y < 0:
            loupe_y = round(cursor_wy + margin)
        loupe_x = max(0, min(loupe_x, ww - LOUPE_SIZE_PX))
        loupe_y = max(0, min(loupe_y, wh - LOUPE_SIZE_PX))
        painter.drawImage(loupe_x, loupe_y, qimg)


class AnnotatorWindow(QMainWindow):
    def __init__(
        self,
        frames: Sequence[np.ndarray],
        homographies: np.ndarray,
        impact_frame: int,
        cache: Cache,
        cache_path: Path,
    ) -> None:
        super().__init__()
        self.setWindowTitle("GolfTracer")
        self.frames = frames
        self.homographies = homographies
        self.impact_frame = impact_frame
        self.cache = cache
        self.cache_path = cache_path
        self.n = len(frames)
        self.current = max(0, impact_frame - 1)
        self.stabilized = False
        self.finished = False
        self.club_mode = False

        self.canvas = FrameCanvas()
        self.canvas.leftClicked.connect(self._on_left_click)
        self.canvas.rightClicked.connect(self._on_right_click)
        self.canvas.mouseMoved.connect(lambda *_: self._refresh(repaint_only=True))
        self.setCentralWidget(self.canvas)
        self._refresh()

    def _refresh(self, repaint_only: bool = False) -> None:
        if repaint_only:
            self.canvas.update()
            return
        canvas, loupe_src = self._render_canvas(self.current)
        self.canvas.set_image(canvas, loupe_src)

    def _render_canvas(self, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        raw = self.frames[frame_idx]
        base = self._warp_to_stabilized(raw, frame_idx) if self.stabilized else raw.copy()
        loupe_src = base.copy()

        canvas = base
        self._draw_previous_dots(canvas, frame_idx)
        self._draw_current_mark(canvas, frame_idx)
        self._draw_hud(canvas, frame_idx)
        return canvas, loupe_src

    def _warp_to_stabilized(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        h, w = frame.shape[:2]
        H = self.homographies[frame_idx]
        return cv2.warpAffine(frame, H[:2, :], (w, h), flags=cv2.INTER_LINEAR)

    def _project_click_to_current(
        self, click_frame: int, x: float, y: float, current_frame: int
    ) -> tuple[float, float]:
        H_click = self.homographies[click_frame]
        H_cur = self.homographies[current_frame]
        transform = H_click if self.stabilized else np.linalg.inv(H_cur) @ H_click
        pt = np.array([[[x, y]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pt, transform.astype(np.float64))
        return float(warped[0, 0, 0]), float(warped[0, 0, 1])

    def _draw_previous_dots(self, canvas: np.ndarray, frame_idx: int) -> None:
        def _draw(clicks, color):
            for click_frame, x, y in clicks:
                click_frame = int(click_frame)
                if click_frame == frame_idx:
                    continue
                cx, cy = self._project_click_to_current(click_frame, float(x), float(y), frame_idx)
                cv2.circle(
                    canvas,
                    (round(cx), round(cy)),
                    DOT_RADIUS,
                    color,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        _draw(self.cache.ball_clicks, BALL_DOT_COLOR)
        _draw(self.cache.club_clicks, CLUB_DOT_COLOR)

    def _draw_current_mark(self, canvas: np.ndarray, frame_idx: int) -> None:
        def _draw(clicks, color):
            for click_frame, x, y in clicks:
                if int(click_frame) != frame_idx:
                    continue
                if self.stabilized:
                    cx, cy = self._project_click_to_current(
                        int(click_frame), float(x), float(y), frame_idx
                    )
                else:
                    cx, cy = float(x), float(y)
                ix, iy = round(cx), round(cy)
                cv2.line(canvas, (ix - 6, iy), (ix + 6, iy), color, 1, cv2.LINE_AA)
                cv2.line(canvas, (ix, iy - 6), (ix, iy + 6), color, 1, cv2.LINE_AA)

        _draw(self.cache.ball_clicks, BALL_MARK_COLOR)
        _draw(self.cache.club_clicks, CLUB_MARK_COLOR)

    def _draw_hud(self, canvas: np.ndarray, frame_idx: int) -> None:
        n_ball_clicks = self.cache.ball_clicks.shape[0]
        n_club_clicks = self.cache.club_clicks.shape[0]
        ball_marked = " *" if any(int(c[0]) == frame_idx for c in self.cache.ball_clicks) else ""
        club_marked = " *" if any(int(c[0]) == frame_idx for c in self.cache.club_clicks) else ""
        mode_label = "CLUB" if self.club_mode else "BALL"
        mode_color = CLUB_MARK_COLOR if self.club_mode else BALL_MARK_COLOR
        # Each entry is (text, color) so the active marking mode can render
        # in its mark color as a quick at-a-glance indicator.
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"frame {frame_idx + 1}/{self.n}{ball_marked}{club_marked}", HUD_COLOR),
            (f"impact: {self.impact_frame + 1}", HUD_COLOR),
            (f"clicks: ball={n_ball_clicks} club={n_club_clicks}", HUD_COLOR),
            (f"preview: {'STABILIZED' if self.stabilized else 'raw'}", HUD_COLOR),
            (f"mode: {mode_label}", mode_color),
            (
                "L-click=mark+adv  R-click=undo last  s=preview  c=mode  i=impact  f=finish  Esc=quit",
                HUD_COLOR,
            ),
        ]
        for i, (text, color) in enumerate(lines):
            y = HUD_LINE_HEIGHT + i * HUD_LINE_HEIGHT
            cv2.putText(
                canvas,
                text,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                HUD_FONT_SCALE,
                HUD_SHADOW,
                HUD_SHADOW_THICKNESS,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                text,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                HUD_FONT_SCALE,
                color,
                HUD_TEXT_THICKNESS,
                cv2.LINE_AA,
            )

    def _on_left_click(self, x: int, y: int) -> None:
        if self.stabilized:
            inv_H = np.linalg.inv(self.homographies[self.current]).astype(np.float64)
            pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
            warped = cv2.perspectiveTransform(pt, inv_H)
            raw_x, raw_y = float(warped[0, 0, 0]), float(warped[0, 0, 1])
        else:
            raw_x, raw_y = float(x), float(y)
        self._set_click(self.current, raw_x, raw_y)
        self._autosave()
        if self.current < self.n - 1:
            self.current += 1
        self._refresh()

    def _on_right_click(self, _x: int, _y: int) -> None:
        # Right-click is "undo last click" — same effect as the `u` key.
        # The previous behavior (remove the current frame's mark) was
        # confusing because left-click auto-advances, so the cursor's frame
        # almost never has a mark to remove.
        self._undo_last()

    def _get_active_clicks(self) -> np.ndarray:
        return self.cache.club_clicks if self.club_mode else self.cache.ball_clicks

    def _set_active_clicks(self, new_clicks: np.ndarray) -> None:
        if self.club_mode:
            self.cache.club_clicks = new_clicks
        else:
            self.cache.ball_clicks = new_clicks

    def _set_click(self, frame_idx: int, x: float, y: float) -> None:
        existing = self._get_active_clicks()
        mask = existing[:, 0].astype(int) != frame_idx if existing.size else np.zeros(0, dtype=bool)
        kept = existing[mask] if existing.size else existing
        new_row = np.array([[float(frame_idx), float(x), float(y)]], dtype=np.float64)
        new_clicks = np.vstack([kept, new_row]) if kept.size else new_row
        self._set_active_clicks(new_clicks[new_clicks[:, 0].argsort()])

    def _remove_click(self, frame_idx: int) -> bool:
        existing = self._get_active_clicks()
        if not existing.size:
            return False
        mask = existing[:, 0].astype(int) != frame_idx
        if mask.all():
            return False
        self._set_active_clicks(existing[mask])
        return True

    def _undo_last(self) -> None:
        existing = self._get_active_clicks()
        if not existing.size:
            return
        last_idx = int(np.argmax(existing[:, 0]))
        target_frame = int(existing[last_idx, 0])
        self._set_active_clicks(np.delete(existing, last_idx, axis=0))
        self.current = target_frame
        self._autosave()
        self._refresh()

    def _autosave(self) -> None:
        try:
            self.cache.save(self.cache_path)
        except OSError as e:
            print(f"warning: failed to autosave cache: {e}", file=sys.stderr)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Right:
            if self.current < self.n - 1:
                self.current += 1
                self._refresh()
        elif key == Qt.Key.Key_Left:
            if self.current > 0:
                self.current -= 1
                self._refresh()
        elif key == Qt.Key.Key_S:
            self.stabilized = not self.stabilized
            self._refresh()
        elif key == Qt.Key.Key_C:
            self.club_mode = not self.club_mode
            self._refresh()
        elif key == Qt.Key.Key_I:
            self.impact_frame = self.current
            self.cache.impact_frame = self.current
            self._autosave()
            self._refresh()
        elif key == Qt.Key.Key_U:
            self._undo_last()
        elif key == Qt.Key.Key_F:
            self.finished = True
            self.close()
        elif key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.finished = False
            self.close()
        else:
            super().keyPressEvent(event)


def run_annotator(
    frames: Sequence[np.ndarray],
    homographies: np.ndarray,
    impact_frame: int,
    cache: Cache,
    cache_path: Path,
) -> AnnotatorResult:
    app = QApplication.instance() or QApplication(sys.argv)
    win = AnnotatorWindow(frames, homographies, impact_frame, cache, cache_path)
    win.resize(1280, 720)
    win.show()
    app.exec()
    return AnnotatorResult(finished=win.finished, cache=win.cache)
