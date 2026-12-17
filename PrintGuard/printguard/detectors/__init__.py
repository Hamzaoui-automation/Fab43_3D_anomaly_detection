"""Detection methods selectable from the dashboard."""

from .base import BaseDetector, Box, DetectionResult
from .method1_shufflenet_yolo import ShuffleNetYoloDetector
from .method2_mobilenet_gradcam import MobileNetGradCAMDetector
from .method3_ssdlite import SSDLiteDetector

DETECTORS = {
    1: ShuffleNetYoloDetector,
    2: MobileNetGradCAMDetector,
    3: SSDLiteDetector,
}

__all__ = [
    "BaseDetector", "Box", "DetectionResult", "DETECTORS",
    "ShuffleNetYoloDetector", "MobileNetGradCAMDetector", "SSDLiteDetector",
]
