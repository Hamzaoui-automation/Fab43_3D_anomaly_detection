"""Method 3 — SSDLite320 + MobileNetV3-Large single-shot detector.

Runs on onnxruntime. The exported graph contains SSD's own normalisation,
anchor decoding and NMS, so this wrapper only has to resize the frame to
320x320 and map the returned boxes back to original frame coordinates.

Unlike methods 1 and 2 this model has no "Good" class — an absence of
detections above threshold IS the normal state. A short persistence filter
(``CONSECUTIVE_HITS``) keeps a single noisy frame from pausing a print, and
the verdict then latches until ``reset()``.
"""

from __future__ import annotations

import json
import time
from typing import List

import cv2
import numpy as np
import onnxruntime as ort

from ..config import Config, METHODS, severity_of
from .base import BaseDetector, Box, DetectionResult

CONSECUTIVE_HITS = 3          # frames a defect must appear on before pausing


class SSDLiteDetector(BaseDetector):
    method_id = 3
    method_name = METHODS[3]["name"]

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.d = cfg.detection
        self.sess = None
        self.class_names: List[str] = []
        self.input_size = 320
        self.input_name = "image"
        self.hit_streak = 0
        self.latched = False        # set once a pause has been requested
        self.latched_label = ""
        self.latched_conf = 0.0
        self.latched_boxes = []

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        if self.sess is not None:
            return
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            self.cfg.model("ssdlite.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"],
        )
        with open(self.cfg.model("ssdlite_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.class_names = meta["class_names"]
        self.input_size = int(meta["input_size"])
        self.input_name = self.sess.get_inputs()[0].name

    def close(self) -> None:
        self.sess = None

    def reset(self) -> None:
        self.hit_streak = 0
        self.latched = False
        self.latched_label = ""
        self.latched_conf = 0.0
        self.latched_boxes = []

    # ── preprocessing ───────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray):
        """Stretch to input_size x input_size.

        This deliberately does NOT letterbox: torchvision builds SSD with
        ``GeneralizedRCNNTransform(fixed_size=(320, 320))``, which resizes
        without preserving aspect ratio. Matching that exactly is what the
        weights were trained on -- padding instead would shift the geometry
        the anchors expect and measurably changes the scores.
        """
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # boxes come back in input_size coords -> scale back to the frame
        return rgb.transpose(2, 0, 1), w / self.input_size, h / self.input_size

    # ── main entry ──────────────────────────────────────────────────────

    def infer(self, frame: np.ndarray) -> DetectionResult:
        self.load()
        t0 = time.time()

        blob, sx, sy = self._preprocess(frame)
        raw_boxes, scores, labels = self.sess.run(
            ["boxes", "scores", "labels"], {self.input_name: blob}
        )

        fh, fw = frame.shape[:2]
        boxes: List[Box] = []
        for (bx, sc, lb) in zip(raw_boxes, scores, labels):
            if sc < self.d.m3_conf:
                continue
            idx = int(lb) - 1                       # 0 is background
            if not (0 <= idx < len(self.class_names)):
                continue
            x1 = max(0, int(bx[0] * sx))
            y1 = max(0, int(bx[1] * sy))
            x2 = min(fw - 1, int(bx[2] * sx))
            y2 = min(fh - 1, int(bx[3] * sy))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append(self.make_box(x1, y1, x2, y2,
                                       self.class_names[idx], float(sc)))

        is_defect = len(boxes) > 0
        self.hit_streak = self.hit_streak + 1 if is_defect else 0

        # Strongest defect score on the frame, above threshold or not.
        valid = (labels >= 1) & (labels <= len(self.class_names))
        top_score = float(scores[valid].max()) if valid.any() else 0.0

        if is_defect:
            best = max(boxes, key=lambda b: b.confidence)
            defect, conf = best.label, best.confidence
            severity = self.worst_severity(boxes)
        else:
            # No "Good" class: confidence in "Normal" is the complement of the
            # strongest defect score, the counterpart of the classifiers' "Good"
            # probability. A flat 0 read as "model accuracy 0%" on clean frames.
            defect, conf, severity = "Normal", 1.0 - top_score, "NORMAL"

        # Latch on the FIRST confirmation and hold it until reset(). Without
        # this the streak resets on every clean frame and climbs back to the
        # threshold, re-issuing a pause every few frames on a flickering feed.
        should_pause = False
        if not self.latched and is_defect and self.hit_streak >= CONSECUTIVE_HITS:
            self.latched = True
            self.latched_label, self.latched_conf = defect, conf
            self.latched_boxes = list(boxes)
            should_pause = True

        if self.latched:
            # Keep reporting the confirmed defect on frames that momentarily
            # miss it -- including its boxes, so the dashboard never shows a
            # defect with nothing localised.
            if not is_defect:
                defect, conf = self.latched_label, self.latched_conf
                severity = severity_of(defect)
                is_defect = True
                boxes = list(self.latched_boxes)
            else:
                self.latched_boxes = list(boxes)

        return DetectionResult(
            method=3, method_name=self.method_name,
            defect=defect, confidence=conf, severity=severity,
            is_defect=is_defect, boxes=boxes,
            stage="confirmed" if self.latched
                  else ("suspect" if is_defect else "monitoring"),
            inference_ms=(time.time() - t0) * 1000.0,
            should_pause=should_pause,
            pause_reason=(f"SSDLite detected {defect} at {conf * 100:.1f}% on "
                          f"{CONSECUTIVE_HITS} consecutive frames") if should_pause else "",
            extra={
                "hit_streak": self.hit_streak,
                "confirm_target": CONSECUTIVE_HITS,
                "latched": self.latched,
                "threshold": self.d.m3_conf,
                "labels": sorted({b.label for b in boxes}),
                "raw_detections": int(len(scores)),
            },
        )

    def render(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        display = frame.copy()
        self.draw_boxes(display, result)
        lines = [f"conf>{result.extra.get('threshold', self.d.m3_conf):.2f}   "
                 f"streak {result.extra.get('hit_streak', 0)}/"
                 f"{result.extra.get('confirm_target', CONSECUTIVE_HITS)}"]
        self.draw_panel(display, result, lines)
        return display
