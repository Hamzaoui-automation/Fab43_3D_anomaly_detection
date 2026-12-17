"""Per-solution MJPEG distribution.

Each detection solution publishes its annotated frames into its own
FrameBuffer; every HTTP viewer reads the newest frame. A slow browser drops
frames instead of back-pressuring detection, and any number of dashboard tabs
can watch the same feed.

Each frame is also encoded once as a 640 px thumbnail, so a dashboard showing
all three solutions side by side does not pull three full-resolution streams.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional, Tuple, Union

import cv2
import numpy as np

BOUNDARY = "printguardframe"
THUMB_WIDTH = 640
FONT = cv2.FONT_HERSHEY_SIMPLEX


class FrameBuffer:
    """Newest-frame-wins buffer holding a full and a thumbnail JPEG."""

    def __init__(self, jpeg_quality: int = 80, thumb_width: int = THUMB_WIDTH):
        self._cond = threading.Condition()
        self._jpeg = {"full": None, "thumb": None}
        self._seq = 0
        self._ts = 0.0
        self.jpeg_quality = int(jpeg_quality)
        self.thumb_width = int(thumb_width)

    def publish(self, frame: np.ndarray) -> None:
        ok, full = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        thumb = full
        h, w = frame.shape[:2]
        if w > self.thumb_width:
            small = cv2.resize(frame, (self.thumb_width, max(1, h * self.thumb_width // w)),
                               interpolation=cv2.INTER_AREA)
            ok_small, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok_small:
                thumb = encoded
        with self._cond:
            self._jpeg = {"full": full.tobytes(), "thumb": thumb.tobytes()}
            self._seq += 1
            self._ts = time.time()
            self._cond.notify_all()

    def latest_jpeg(self, size: str = "full") -> Optional[bytes]:
        with self._cond:
            return self._jpeg.get(size) or self._jpeg["full"]

    def wait_for_new(self, last_seq: int, timeout: float = 2.0,
                     size: str = "full") -> Tuple[Optional[bytes], int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return (self._jpeg.get(size) or self._jpeg["full"]), self._seq

    @property
    def age(self) -> float:
        return time.time() - self._ts if self._ts else float("inf")

    @property
    def seq(self) -> int:
        return self._seq


def render_placeholder(title: str, subtitle: str = "", footer: str = "",
                       accent=(230, 170, 80), size=(1280, 720)) -> np.ndarray:
    """A status card shown instead of video whenever no printer is streaming."""
    w, h = size
    img = np.full((h, w, 3), (30, 28, 26), np.uint8)
    cv2.rectangle(img, (0, 0), (w, 6), accent, -1)

    def centered(text: str, y: int, scale: float, color, thickness: int) -> None:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        cv2.putText(img, text, ((w - tw) // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)

    centered(title, h // 2 - 20, 1.3, accent, 3)
    if subtitle:
        centered(subtitle[:95], h // 2 + 32, 0.7, (205, 205, 205), 1)
    if footer:
        centered(footer[:95], h - 40, 0.55, (130, 130, 130), 1)
    return img


def _encode(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    return buf.tobytes() if ok else b""


def mjpeg_generator(source: Union[FrameBuffer, Callable[[], FrameBuffer]],
                    fps_cap: float = 15.0, size: str = "full"):
    """Yield a multipart MJPEG stream. ``source`` may be a callable so the
    active-solution feed follows the dashboard's selection mid-stream."""
    get_buffer = (lambda: source) if isinstance(source, FrameBuffer) else source
    min_dt = 1.0 / max(fps_cap, 1.0)
    placeholder = _encode(render_placeholder("PrintGuard", "Starting ..."))
    last_seq, last_buffer, last_sent = -1, None, 0.0

    while True:
        buffer = get_buffer()
        if buffer is not last_buffer:
            last_buffer, last_seq = buffer, -1
        jpeg, seq = buffer.wait_for_new(last_seq, timeout=2.0, size=size)
        if jpeg is None:
            jpeg = placeholder
            time.sleep(0.5)
        last_seq = seq

        wait = min_dt - (time.time() - last_sent)
        if wait > 0:
            time.sleep(wait)
        last_sent = time.time()

        yield (b"--" + BOUNDARY.encode() + b"\r\n"
               b"Content-Type: image/jpeg\r\n"
               b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
               + jpeg + b"\r\n")
