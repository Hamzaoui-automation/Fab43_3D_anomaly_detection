"""Frames from the Bambu Lab chamber camera.

bambulabs_api keeps the most recent complete JPEG on its camera client.
Polling get_camera_image() hands back that same frame over and over — base64
encoded and decoded on the way — so a naive loop re-runs the detectors on one
frame dozens of times a second. Beyond the wasted CPU, it lets a single frame
count as many "consecutive" observations in the persistence filters, which is
exactly the evidence those filters exist to demand.

FrameReader returns a frame only when the camera has produced a new one.
"""

from __future__ import annotations

import base64
import hashlib
import time
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np


def decode_jpeg(data) -> Optional[np.ndarray]:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(memoryview(data), dtype=np.uint8), cv2.IMREAD_COLOR)


class FrameReader:
    """Yields each camera frame once, and measures the real camera frame rate."""

    def __init__(self, handle):
        self.handle = handle
        cam = getattr(handle, "camera_client", None)
        # The camera client replaces last_frame with a new object per frame, so
        # identity is a free "is this new?" check. Fall back to hashing if the
        # library ever stops exposing it.
        self._cam = cam if cam is not None and hasattr(cam, "last_frame") else None
        self._last_obj = None
        self._last_digest = None
        self.frame_index = 0
        self.last_frame_time = 0.0
        self.last_size: Optional[Tuple[int, int]] = None
        self._intervals: deque = deque(maxlen=20)

    def _raw(self):
        if self._cam is not None:
            return self._cam.last_frame
        try:
            return base64.b64decode(self.handle.get_camera_frame_())
        except Exception:
            return None

    def available(self) -> bool:
        return self._raw() is not None

    def read_new(self) -> Optional[Tuple[np.ndarray, int]]:
        data = self._raw()
        if data is None or data is self._last_obj:
            return None
        if self._cam is None:
            digest = hashlib.blake2b(data, digest_size=16).digest()
            if digest == self._last_digest:
                return None
            self._last_digest = digest
        self._last_obj = data

        img = decode_jpeg(data)
        if img is None:
            return None

        now = time.time()
        if self.last_frame_time:
            self._intervals.append(now - self.last_frame_time)
        self.last_frame_time = now
        self.frame_index += 1
        self.last_size = (int(img.shape[1]), int(img.shape[0]))
        return img, self.frame_index

    @property
    def frame_age(self) -> float:
        return time.time() - self.last_frame_time if self.last_frame_time else float("inf")

    @property
    def fps(self) -> float:
        if not self._intervals:
            return 0.0
        mean = sum(self._intervals) / len(self._intervals)
        return 1.0 / mean if mean > 0 else 0.0
