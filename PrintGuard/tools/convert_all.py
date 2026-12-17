"""Convert every non-ONNX model in one command, then verify the whole set.

    python tools/convert_all.py

Idempotent: already-converted models are skipped unless --force is passed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")

STEPS = [
    ("Few-shot prototypes -> NumPy", "convert_prototypes.py",
     ["prototypes.npz"]),
    ("MobileNetV3 + Grad-CAM", "convert_mobilenet_to_onnx.py",
     ["mobilenet_gradcam.onnx", "mobilenet_head.npz"]),
    ("MobileNetV3 + SSDLite", "convert_ssdlite_to_onnx.py",
     ["ssdlite.onnx", "ssdlite_meta.json"]),
]

ALREADY_ONNX = [
    ("ShuffleNet embedder", "shufflenet_embedder.onnx"),
    ("YOLOv8 detector",     "yolov8.onnx"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-convert even if present")
    args = ap.parse_args()

    print("=" * 66)
    print("  PrintGuard — model conversion")
    print("=" * 66)

    print("\nAlready in a runtime-ready format:")
    missing = []
    for label, fname in ALREADY_ONNX:
        path = os.path.join(MODELS, fname)
        ok = os.path.exists(path)
        size = f"{os.path.getsize(path) / 1e6:.1f} MB" if ok else "MISSING"
        print(f"  {'OK ' if ok else '!! '} {label:24s} {fname:28s} {size}")
        if not ok:
            missing.append(fname)

    print("\nConverting PyTorch checkpoints to ONNX:")
    failures = []
    for label, script, outputs in STEPS:
        have = all(os.path.exists(os.path.join(MODELS, o)) for o in outputs)
        if have and not args.force:
            print(f"  SKIP {label} — already converted (use --force to redo)")
            continue
        print(f"\n  ---- {label} ----")
        rc = subprocess.call([sys.executable, os.path.join(HERE, script)])
        if rc != 0:
            failures.append(label)
            print(f"  !! {label} conversion FAILED (exit {rc})")

    print("\n" + "=" * 66)
    if failures or missing:
        if missing:
            print(f"  Missing source models: {', '.join(missing)}")
        if failures:
            print(f"  Failed conversions: {', '.join(failures)}")
        print("=" * 66)
        return 1

    print("  All models ready. Next: python tools/selftest.py")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
