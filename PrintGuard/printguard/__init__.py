"""PrintGuard — unified 3D-print defect detection edge node.

Three interchangeable detection solutions behind one dashboard-facing API:

    1  ShuffleNet + YOLOv8      few-shot screening with a YOLO verification layer
    2  MobileNetV3 + Grad-CAM   classification with gradient-based localisation
    3  MobileNetV3 + SSDLite    single-shot multi-object detection

All three run on onnxruntime.
"""

__version__ = "1.0.0"

from .config import Config, METHODS

__all__ = ["Config", "METHODS", "__version__"]
