"""Method 2 — MobileNetV3-Large classifier + Grad-CAM localisation.

Runs fully on onnxruntime. The exported graph emits both the logits and the
last conv feature map; the Grad-CAM weights are then obtained by
back-propagating analytically through the classifier head in NumPy
(see tools/convert_mobilenet_to_onnx.py for the derivation). The result is
numerically identical to PyTorch autograd Grad-CAM (verified to ~2e-6) with no
torch dependency at runtime.

The StatusFilter carried over from version3.py suppresses the state flicker
that made the original pipeline unreliable: a new label must win
``m2_confirm_count`` consecutive frames AND ``m2_min_hold_time`` seconds before
it is accepted.
"""

from __future__ import annotations

import json
import time
from typing import List

import cv2
import numpy as np
import onnxruntime as ort

from ..config import Config, METHODS, color_of, severity_of
from .base import BaseDetector, Box, DetectionResult

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class StatusFilter:
    """Debounce raw per-frame predictions into a confirmed status."""

    def __init__(self, confirm_count: int, min_hold_time: float):
        self.confirm_count = confirm_count
        self.min_hold_time = min_hold_time
        self.confirmed_label = "Good"
        self.pending_label: str | None = None
        self.pending_count = 0
        self.last_change_time = time.time()

    def update(self, new_label: str):
        now = time.time()
        if new_label == self.confirmed_label:
            self.pending_label = None
            self.pending_count = 0
            return self.confirmed_label, False

        if new_label == self.pending_label:
            self.pending_count += 1
        else:
            self.pending_label = new_label
            self.pending_count = 1

        if (self.pending_count >= self.confirm_count
                and (now - self.last_change_time) >= self.min_hold_time):
            self.confirmed_label = new_label
            self.last_change_time = now
            self.pending_label = None
            self.pending_count = 0
            return self.confirmed_label, True

        return self.confirmed_label, False

    def reset(self):
        self.confirmed_label = "Good"
        self.pending_label = None
        self.pending_count = 0
        self.last_change_time = time.time()


class MobileNetGradCAMDetector(BaseDetector):
    method_id = 2
    method_name = METHODS[2]["name"]

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.d = cfg.detection
        self.sess = None
        self.head = None
        self.class_names: List[str] = []
        self.filter = StatusFilter(self.d.m2_confirm_count, self.d.m2_min_hold_time)
        self.last_cam: np.ndarray | None = None

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        if self.sess is not None:
            return
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            self.cfg.model("mobilenet_gradcam.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"],
        )
        npz = np.load(self.cfg.model("mobilenet_head.npz"), allow_pickle=True)
        self.head = {k: npz[k] for k in ("W1", "b1", "W2", "b2")}
        with open(self.cfg.model("mobilenet_config.json"), "r", encoding="utf-8") as f:
            self.class_names = json.load(f)["class_names"]

    def close(self) -> None:
        self.sess = None

    def reset(self) -> None:
        self.filter.reset()
        self.last_cam = None

    # ── preprocessing ───────────────────────────────────────────────────

    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        return np.expand_dims(img.transpose(2, 0, 1), 0).astype(np.float32)

    # ── analytic Grad-CAM ───────────────────────────────────────────────

    def _gradcam(self, features: np.ndarray, class_idx: int) -> np.ndarray:
        """Exact Grad-CAM through avgpool -> Linear -> Hardswish -> Linear."""
        W1, b1, W2 = self.head["W1"], self.head["b1"], self.head["W2"]
        A = features[0]                                # (960, h, w)
        p = A.mean(axis=(1, 2))
        z1 = W1 @ p + b1
        dh = W2[class_idx]
        # d/dx hardswish(x) = 0 (x<-3) | 1 (x>3) | (2x+3)/6 otherwise
        dsw = np.where(z1 < -3, 0.0, np.where(z1 > 3, 1.0, (2.0 * z1 + 3.0) / 6.0))
        dp = W1.T @ (dh * dsw)                         # proportional to Grad-CAM alphas
        cam = np.maximum((dp[:, None, None] * A).sum(axis=0), 0.0)
        cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    @staticmethod
    def _cam_to_boxes(cam: np.ndarray, frame_shape, threshold: float, min_area: int):
        mask = (cam > threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fh, fw = frame_shape[:2]
        sx, sy = fw / IMAGE_SIZE, fh / IMAGE_SIZE
        out = []
        for c in contours:
            if cv2.contourArea(c) <= min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            out.append((int(x * sx), int(y * sy),
                        int((x + w) * sx), int((y + h) * sy)))
        return out

    # ── main entry ──────────────────────────────────────────────────────

    def infer(self, frame: np.ndarray) -> DetectionResult:
        self.load()
        t0 = time.time()

        logits, features = self.sess.run(
            ["logits", "features"], {"input": self._preprocess(frame)}
        )
        z = logits[0].astype(np.float64)
        probs = np.exp(z - z.max())
        probs /= probs.sum()
        raw_idx = int(np.argmax(probs))
        raw_label = self.class_names[raw_idx]
        raw_conf = float(probs[raw_idx])

        confirmed, changed = self.filter.update(raw_label)
        conf_idx = self.class_names.index(confirmed) if confirmed in self.class_names else raw_idx

        # Grad-CAM explains the CONFIRMED class, so the overlay matches the verdict
        cam = self._gradcam(features, conf_idx)
        self.last_cam = cam

        is_defect = confirmed != "Good"
        boxes: List[Box] = []
        if is_defect:
            for (x1, y1, x2, y2) in self._cam_to_boxes(
                cam, frame.shape, self.d.m2_cam_threshold, self.d.m2_cam_min_area
            ):
                boxes.append(self.make_box(x1, y1, x2, y2, confirmed,
                                           float(probs[conf_idx])))

        return DetectionResult(
            method=2, method_name=self.method_name,
            defect=confirmed if is_defect else "Normal",
            confidence=float(probs[conf_idx]),
            severity=severity_of(confirmed) if is_defect else "NORMAL",
            is_defect=is_defect,
            boxes=boxes,
            stage="confirmed" if is_defect else "monitoring",
            inference_ms=(time.time() - t0) * 1000.0,
            should_pause=bool(changed and is_defect),
            pause_reason=(f"MobileNetV3 confirmed {confirmed} at "
                          f"{probs[conf_idx] * 100:.1f}% over "
                          f"{self.d.m2_confirm_count} frames") if changed and is_defect else "",
            extra={
                "raw_label": raw_label,
                "raw_confidence": round(raw_conf, 4),
                "pending_label": self.filter.pending_label,
                "pending_count": self.filter.pending_count,
                "confirm_target": self.d.m2_confirm_count,
                "probabilities": {n: round(float(p), 4)
                                  for n, p in zip(self.class_names, probs)},
            },
        )

    # ── rendering: Grad-CAM heat map overlay ────────────────────────────

    def render(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        display = frame.copy()

        if self.d.m2_show_heatmap and self.last_cam is not None and result.is_defect:
            cam = cv2.resize(self.last_cam, (frame.shape[1], frame.shape[0]))
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            mask = (cam > self.d.m2_cam_threshold * 0.6)[..., None].astype(np.float32)
            display = (display * (1 - 0.45 * mask) + heat * (0.45 * mask)).astype(np.uint8)

        self.draw_boxes(display, result)

        lines = [f"raw: {result.extra.get('raw_label')} "
                 f"({result.extra.get('raw_confidence', 0) * 100:.0f}%)"]
        pending = result.extra.get("pending_label")
        if pending:
            lines.append(f"pending: {pending} "
                         f"({result.extra.get('pending_count')}/"
                         f"{result.extra.get('confirm_target')})")
        self.draw_panel(display, result, lines)
        return display
