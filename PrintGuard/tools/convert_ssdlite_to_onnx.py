"""
Convert the SSDLite320 + MobileNetV3-Large detector (ssdlite_checkpoint.pt) to ONNX.

Torchvision detection models bundle their own pre/post-processing
(resize -> normalise -> anchors -> decode -> NMS) inside the graph, so the
exported ONNX takes a raw float image and emits final boxes/scores/labels.

We export at a FIXED 320x320 input, which is what SSDLite's internal transform
resizes to anyway. Boxes therefore come out in 320x320 coordinates and the
runtime rescales them to the display frame -- deterministic and NMS-free of
dynamic-shape surprises.

OUTPUTS
    models/ssdlite.onnx      boxes (N,4) | scores (N,) | labels (N,)
    models/ssdlite_meta.json class names + input size

USAGE
    python tools/convert_ssdlite_to_onnx.py
"""

import json
import os
import sys
import warnings

# torch's ONNX exporter logs emoji; Windows consoles default to cp1252.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

warnings.filterwarnings("ignore", category=UserWarning)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models")

PT_PATH   = os.path.join(MODELS, "ssdlite.pt")
ONNX_PATH = os.path.join(MODELS, "ssdlite.onnx")
META_PATH = os.path.join(MODELS, "ssdlite_meta.json")

# Order must match training. Background (label 0) is implicit.
CLASS_NAMES = ["Spaghetti", "Stringing", "Warping", "Under-Extrusion"]
INPUT_SIZE = 320


class SSDLiteWrapper(nn.Module):
    """Adapts the list-in / list-of-dicts-out API to plain tensors for ONNX."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image):                    # image: (3, H, W) float 0..1
        out = self.model([image])[0]
        return out["boxes"], out["scores"], out["labels"]


def build_model(num_classes: int) -> nn.Module:
    model = ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=num_classes
    )
    ck = torch.load(PT_PATH, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        state = ck.get("state_dict", ck.get("model_state_dict", ck))
    else:
        state = ck.state_dict()
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    num_classes = len(CLASS_NAMES) + 1
    print(f"SSDLite320-MobileNetV3-Large  |  {len(CLASS_NAMES)} classes + background")

    base = build_model(num_classes)
    wrapper = SSDLiteWrapper(base).eval()

    dummy = torch.rand(3, INPUT_SIZE, INPUT_SIZE)

    print(f"Exporting -> {ONNX_PATH}")
    torch.onnx.export(
        wrapper,
        (dummy,),
        ONNX_PATH,
        input_names=["image"],
        output_names=["boxes", "scores", "labels"],
        opset_version=18,
        dynamic_axes={
            "boxes":  {0: "num_detections"},
            "scores": {0: "num_detections"},
            "labels": {0: "num_detections"},
        },
        do_constant_folding=True,
        dynamo=False,          # TorchScript path handles the NMS control flow
    )

    with open(META_PATH, "w") as f:
        json.dump(
            {
                "class_names": CLASS_NAMES,
                "input_size": INPUT_SIZE,
                "arch": "ssdlite320_mobilenet_v3_large",
                "note": "boxes are in INPUT_SIZE x INPUT_SIZE coordinates",
            },
            f,
            indent=2,
        )
    print(f"Metadata -> {META_PATH}")

    # ---------------------------- verification ----------------------------
    print("\nVerifying ONNX vs PyTorch ...")
    import onnxruntime as ort

    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    x = torch.rand(3, INPUT_SIZE, INPUT_SIZE)

    with torch.no_grad():
        tb, ts, tl = wrapper(x)
    ob, os_, ol = sess.run(["boxes", "scores", "labels"], {"image": x.numpy()})

    print(f"  torch: {len(tb)} raw dets   onnx: {len(ob)} raw dets")
    n = min(len(tb), len(ob))
    if n:
        db = np.abs(tb.numpy()[:n] - ob[:n]).max()
        ds = np.abs(ts.numpy()[:n] - os_[:n]).max()
        dlab = int((tl.numpy()[:n] != ol[:n]).sum())
        print(f"  max |box diff|   = {db:.3e}")
        print(f"  max |score diff| = {ds:.3e}")
        print(f"  label mismatches = {dlab}/{n}")
        ok = db < 1e-3 and ds < 1e-4 and dlab == 0
    else:
        ok = len(tb) == len(ob)

    print("\n" + ("OK - ONNX export verified." if ok
                  else "WARNING - outputs diverge, inspect above."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
