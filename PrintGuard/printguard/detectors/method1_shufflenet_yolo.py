"""Method 1 — ShuffleNet (few-shot prototypes) + YOLOv8 verification layer.

STATE MACHINE (exactly the escalation policy that was specified)

    MONITORING ──ShuffleNet says "failure"──▶ SUSPECT (timer starts)
    SUSPECT    ──ShuffleNet says "success"──▶ MONITORING (timer cleared)
    SUSPECT    ──failure held for >= 5 s ───▶ VERIFYING (YOLOv8 fires)
    VERIFYING  ──YOLO finds nothing ───────▶ MONITORING (false alarm, timer reset)
    VERIFYING  ──YOLO finds any defect ────▶ CONFIRMED  ▸ PAUSE THE PRINTER
                                              (regardless of the defect type)

CONFIRMED latches until reset() is called, so a paused printer does not
oscillate back to "normal" on the next frame.

Both networks run on onnxruntime; YOLOv8 decoding + NMS are implemented in
NumPy/OpenCV, so neither torch nor ultralytics is needed at runtime.
"""

from __future__ import annotations

import ast
import os
import pickle
import time
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ..config import Config, METHODS, color_of, severity_of
from .base import BaseDetector, Box, DetectionResult

STAGE_MONITORING = "monitoring"
STAGE_SUSPECT = "suspect"
STAGE_VERIFYING = "verifying"
STAGE_CONFIRMED = "confirmed"


class ShuffleNetYoloDetector(BaseDetector):
    method_id = 1
    method_name = METHODS[1]["name"]

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.d = cfg.detection
        self.embed_sess = None
        self.yolo_sess = None
        self.prototypes = None
        self.class_names: List[str] = []
        self.defect_idx = 0
        self.yolo_names: List[str] = []
        self.yolo_input = "images"
        self.yolo_size = 640

        # state machine
        self.stage = STAGE_MONITORING
        self.defect_since: float | None = None
        self.last_yolo_boxes: List[Box] = []
        self.last_yolo_time = 0.0
        self.confirmed_label = ""
        self.confirmed_conf = 0.0

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        if self.embed_sess is not None:
            return
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.embed_sess = ort.InferenceSession(
            self.cfg.model("shufflenet_embedder.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"],
        )
        self.yolo_sess = ort.InferenceSession(
            self.cfg.model("yolov8.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"],
        )

        # Prefer the NumPy prototypes: the original .pkl holds torch tensors,
        # so unpickling it would import torch purely to read 2x1024 floats.
        npz_path = self.cfg.model("prototypes.npz")
        if os.path.exists(npz_path):
            z = np.load(npz_path, allow_pickle=False)
            self.prototypes = z["prototypes"]
            self.class_names = [str(c) for c in z["class_names"]]
            self.defect_idx = int(z["defect_idx"])
        else:
            with open(self.cfg.model("prototypes.pkl"), "rb") as f:
                proto = pickle.load(f)
            p = proto["prototypes"]
            self.prototypes = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
            self.class_names = list(proto["class_names"])
            di = proto["defect_idx"]
            self.defect_idx = int(di.item() if hasattr(di, "item") else di)

        meta = self.yolo_sess.get_modelmeta().custom_metadata_map
        # ultralytics stores class names as a Python dict repr in ONNX metadata.
        # literal_eval, never eval: metadata is data, not code to execute.
        names = ast.literal_eval(meta.get("names", "{}"))
        self.yolo_names = [names[i] for i in sorted(names)]
        inp = self.yolo_sess.get_inputs()[0]
        self.yolo_input = inp.name
        self.yolo_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640

    def close(self) -> None:
        self.embed_sess = None
        self.yolo_sess = None

    def reset(self) -> None:
        self.stage = STAGE_MONITORING
        self.defect_since = None
        self.last_yolo_boxes = []
        self.confirmed_label = ""
        self.confirmed_conf = 0.0

    # ── ShuffleNet few-shot screening ───────────────────────────────────

    def _embed(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.expand_dims(img.transpose(2, 0, 1), 0)
        return self.embed_sess.run(["output"], {"input": img})[0][0]

    def _classify(self, emb: np.ndarray) -> Tuple[str, int, float, float]:
        dists = np.linalg.norm(self.prototypes - emb[None, :], axis=1)
        best = int(np.argmin(dists))
        conf = float(1.0 / (1.0 + dists[best]))
        margin = float(np.sort(dists)[1] - dists[best]) if len(dists) > 1 else 0.0
        return self.class_names[best], best, conf, margin

    # ── YOLOv8 verification (pure NumPy decode + NMS) ───────────────────

    def _letterbox(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        s = min(self.yolo_size / w, self.yolo_size / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.yolo_size, self.yolo_size, 3), 114, dtype=np.uint8)
        dx, dy = (self.yolo_size - nw) // 2, (self.yolo_size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.expand_dims(blob.transpose(2, 0, 1), 0)
        return blob, s, dx, dy

    def _run_yolo(self, frame: np.ndarray) -> List[Box]:
        blob, scale, dx, dy = self._letterbox(frame)
        out = self.yolo_sess.run(None, {self.yolo_input: blob})[0]   # (1, 4+C, N)
        pred = np.squeeze(out, 0).T                                  # (N, 4+C)

        scores_all = pred[:, 4:]
        cls_ids = scores_all.argmax(axis=1)
        confs = scores_all[np.arange(len(cls_ids)), cls_ids]

        keep = confs >= self.d.m1_yolo_conf
        if not np.any(keep):
            return []
        pred, cls_ids, confs = pred[keep], cls_ids[keep], confs[keep]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x = (cx - bw / 2 - dx) / scale
        y = (cy - bh / 2 - dy) / scale
        w = bw / scale
        h = bh / scale

        rects = np.stack([x, y, w, h], axis=1)
        idxs = cv2.dnn.NMSBoxes(
            rects.tolist(), confs.astype(float).tolist(),
            self.d.m1_yolo_conf, self.d.m1_yolo_iou,
        )
        if len(idxs) == 0:
            return []
        idxs = np.array(idxs).flatten()

        fh, fw = frame.shape[:2]
        boxes: List[Box] = []
        for i in idxs:
            x1 = max(0, int(x[i])); y1 = max(0, int(y[i]))
            x2 = min(fw - 1, int(x[i] + w[i])); y2 = min(fh - 1, int(y[i] + h[i]))
            if x2 <= x1 or y2 <= y1:
                continue
            label = self.yolo_names[int(cls_ids[i])]
            boxes.append(self.make_box(x1, y1, x2, y2, label, float(confs[i])))
        return boxes

    # ── main entry ──────────────────────────────────────────────────────

    def infer(self, frame: np.ndarray) -> DetectionResult:
        self.load()
        t0 = time.time()
        now = time.time()

        # Latched: printer already paused on a confirmed defect.
        if self.stage == STAGE_CONFIRMED:
            res = DetectionResult(
                method=1, method_name=self.method_name,
                defect=self.confirmed_label, confidence=self.confirmed_conf,
                severity=severity_of(self.confirmed_label), is_defect=True,
                boxes=list(self.last_yolo_boxes), stage=STAGE_CONFIRMED,
                inference_ms=(time.time() - t0) * 1000.0,
            )
            res.extra = {"latched": True, "held_seconds": 0.0,
                         "persist_target": self.d.m1_persist_seconds}
            return res

        # ── stage A: ShuffleNet screens every frame ──
        emb = self._embed(frame)
        label, idx, conf, margin = self._classify(emb)
        is_failure = (idx == self.defect_idx) and (margin >= self.d.m1_min_margin)

        if not is_failure:
            self.defect_since = None
            self.stage = STAGE_MONITORING
            self.last_yolo_boxes = []
            return DetectionResult(
                method=1, method_name=self.method_name,
                defect="Normal", confidence=conf, severity="NORMAL",
                is_defect=False, boxes=[], stage=STAGE_MONITORING,
                inference_ms=(time.time() - t0) * 1000.0,
                extra={"shufflenet": label, "shufflenet_conf": round(conf, 4),
                       "margin": round(margin, 4), "held_seconds": 0.0,
                       "persist_target": self.d.m1_persist_seconds},
            )

        # ── stage B: failure seen — start / continue the persistence timer ──
        if self.defect_since is None:
            self.defect_since = now
        held = now - self.defect_since

        if held < self.d.m1_persist_seconds:
            self.stage = STAGE_SUSPECT
            return DetectionResult(
                method=1, method_name=self.method_name,
                defect="Suspected failure", confidence=conf, severity="WARNING",
                is_defect=False, boxes=[], stage=STAGE_SUSPECT,
                inference_ms=(time.time() - t0) * 1000.0,
                extra={"shufflenet": label, "shufflenet_conf": round(conf, 4),
                       "margin": round(margin, 4),
                       "held_seconds": round(held, 2),
                       "persist_target": self.d.m1_persist_seconds},
            )

        # ── stage C: held >= 5 s — escalate to the YOLOv8 verification layer ──
        self.stage = STAGE_VERIFYING
        yolo_boxes = self._run_yolo(frame)
        self.last_yolo_time = now

        if not yolo_boxes:
            # YOLO says normal -> false alarm, hand control back to ShuffleNet
            self.defect_since = None
            self.stage = STAGE_MONITORING
            self.last_yolo_boxes = []
            return DetectionResult(
                method=1, method_name=self.method_name,
                defect="Normal", confidence=conf, severity="NORMAL",
                is_defect=False, boxes=[], stage=STAGE_MONITORING,
                inference_ms=(time.time() - t0) * 1000.0,
                extra={"shufflenet": label, "shufflenet_conf": round(conf, 4),
                       "verification": "yolo_rejected",
                       "held_seconds": round(held, 2),
                       "persist_target": self.d.m1_persist_seconds},
            )

        # YOLO confirms -> pause regardless of defect type
        best = max(yolo_boxes, key=lambda b: b.confidence)
        self.stage = STAGE_CONFIRMED
        self.last_yolo_boxes = yolo_boxes
        self.confirmed_label = best.label
        self.confirmed_conf = best.confidence

        return DetectionResult(
            method=1, method_name=self.method_name,
            defect=best.label, confidence=best.confidence,
            severity=severity_of(best.label), is_defect=True,
            boxes=yolo_boxes, stage=STAGE_CONFIRMED,
            inference_ms=(time.time() - t0) * 1000.0,
            should_pause=True,
            pause_reason=(f"ShuffleNet held 'failure' for {held:.1f}s and YOLOv8 "
                          f"confirmed {best.label} at {best.confidence * 100:.1f}%"),
            extra={"shufflenet": label, "shufflenet_conf": round(conf, 4),
                   "verification": "yolo_confirmed",
                   "held_seconds": round(held, 2),
                   "persist_target": self.d.m1_persist_seconds,
                   "yolo_labels": [b.label for b in yolo_boxes]},
        )

    # ── rendering: add the escalation progress bar ──────────────────────

    def render(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        display = frame.copy()
        self.draw_boxes(display, result)

        held = float(result.extra.get("held_seconds", 0.0))
        target = float(result.extra.get("persist_target", self.d.m1_persist_seconds))
        stage = result.stage

        lines = []
        if stage == STAGE_SUSPECT:
            lines.append(f"escalation in {max(target - held, 0):.1f}s "
                         f"({held:.1f}/{target:.0f}s)")
        elif stage == STAGE_MONITORING and result.extra.get("verification") == "yolo_rejected":
            lines.append("YOLO verification: REJECTED -> back to ShuffleNet")
        elif stage in (STAGE_VERIFYING, STAGE_CONFIRMED):
            lines.append("YOLO verification: CONFIRMED -> printer paused")

        self.draw_panel(display, result, lines)

        # progress bar for the 5 s persistence window
        if stage == STAGE_SUSPECT and target > 0:
            bw, bh = min(display.shape[1] - 44, 448), 10
            x0, y0 = 22, 10 + 24 + 30 * (3 + len(lines)) - 16
            cv2.rectangle(display, (x0, y0), (x0 + bw, y0 + bh), (90, 90, 90), 1)
            fill = int(bw * min(held / target, 1.0))
            cv2.rectangle(display, (x0, y0), (x0 + fill, y0 + bh),
                          color_of("WARNING"), -1)

        return display
