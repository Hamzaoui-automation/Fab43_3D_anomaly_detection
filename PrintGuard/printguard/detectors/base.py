"""Common contract every detection method implements.

The engine only ever talks to this interface, so the dashboard can hot-swap
methods 1/2/3 at runtime without the rest of the system knowing the difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..config import color_of, severity_of


@dataclass
class Box:
    """A localised defect, in ORIGINAL frame pixel coordinates."""
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float
    severity: str = "UNKNOWN"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x1": int(self.x1), "y1": int(self.y1),
            "x2": int(self.x2), "y2": int(self.y2),
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "severity": self.severity,
        }


@dataclass
class DetectionResult:
    """One inference outcome, shaped for the dashboard payload."""

    method: int
    method_name: str
    defect: str = "Normal"          # primary/worst defect, or "Normal"
    confidence: float = 0.0         # model accuracy for that call, 0..1
    severity: str = "NORMAL"
    is_defect: bool = False
    boxes: List[Box] = field(default_factory=list)
    inference_ms: float = 0.0
    stage: str = "idle"             # method-specific state machine label
    should_pause: bool = False      # engine acts on this
    pause_reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "method_name": self.method_name,
            "defect": self.defect,
            "confidence": round(float(self.confidence), 4),
            "accuracy_pct": round(float(self.confidence) * 100.0, 2),
            "severity": self.severity,
            "is_defect": bool(self.is_defect),
            "boxes": [b.to_dict() for b in self.boxes],
            "box_count": len(self.boxes),
            "inference_ms": round(float(self.inference_ms), 2),
            "stage": self.stage,
            "extra": self.extra,
        }

    def signature(self) -> tuple:
        """Used to detect a meaningful change worth republishing."""
        return (self.method, self.defect, self.severity,
                self.is_defect, self.stage, len(self.boxes))


class BaseDetector:
    """Interface + shared drawing helpers."""

    method_id: int = 0
    method_name: str = "base"

    def load(self) -> None:
        """Create ONNX sessions. Called once, lazily, before first infer()."""
        raise NotImplementedError

    def infer(self, frame: np.ndarray) -> DetectionResult:
        """Run the method on a BGR frame."""
        raise NotImplementedError

    def reset(self) -> None:
        """Clear any latched state (called when the operator resumes a print)."""

    def close(self) -> None:
        """Release sessions."""

    # ── shared rendering ────────────────────────────────────────────────

    def render(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """Draw boxes + an info panel. Methods may override to add more."""
        display = frame.copy()
        self.draw_boxes(display, result)
        self.draw_panel(display, result)
        return display

    @staticmethod
    def draw_boxes(display: np.ndarray, result: DetectionResult) -> None:
        for b in result.boxes:
            color = color_of(b.severity)
            cv2.rectangle(display, (b.x1, b.y1), (b.x2, b.y2), color, 2)
            text = f"{b.label} {b.confidence * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            ty = max(b.y1, th + 6)
            cv2.rectangle(display, (b.x1, ty - th - 6),
                          (b.x1 + tw + 8, ty), color, -1)
            cv2.putText(display, text, (b.x1 + 4, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    @staticmethod
    def draw_panel(display: np.ndarray, result: DetectionResult,
                   extra_lines: Optional[List[str]] = None) -> None:
        lines = [
            (f"[{result.method}] {result.method_name}", 0.58, (255, 255, 255)),
            (f"{result.defect}  ({result.confidence * 100:.1f}%)", 0.72,
             color_of(result.severity)),
            (f"{result.severity} | {result.stage} | {result.inference_ms:.0f} ms",
             0.50, (200, 200, 200)),
        ]
        for text in (extra_lines or []):
            lines.append((text, 0.48, (170, 200, 255)))

        h = 24 + 30 * len(lines)
        w = min(display.shape[1] - 20, 470)
        overlay = display.copy()
        cv2.rectangle(overlay, (10, 10), (10 + w, 10 + h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, display, 0.55, 0, display)

        y = 40
        for text, scale, color in lines:
            cv2.putText(display, text, (22, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                        2 if scale >= 0.58 else 1)
            y += 30

    # ── shared helpers ──────────────────────────────────────────────────

    @staticmethod
    def make_box(x1, y1, x2, y2, label, conf) -> Box:
        return Box(int(x1), int(y1), int(x2), int(y2),
                   label, float(conf), severity_of(label))

    @staticmethod
    def worst_severity(boxes: List[Box]) -> str:
        order = ["NORMAL", "MINOR", "WARNING", "CRITICAL"]
        worst = "NORMAL"
        for b in boxes:
            if b.severity in order and order.index(b.severity) > order.index(worst):
                worst = b.severity
        return worst
