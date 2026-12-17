"""Diagnose the quality of method 1's few-shot prototypes.

Method 1 gates YOLOv8 behind a ShuffleNet nearest-prototype classifier. If that
gate never opens, YOLO never fires and the whole method goes blind -- so the
separability of the two prototypes is worth measuring, not assuming.

Reports:
  * prototype separation vs. within-class scatter (the key ratio)
  * leave-one-out accuracy over the prototype images themselves
  * the decision margin distribution, to pick `detection.m1_min_margin`

USAGE
    python tools/diagnose_prototypes.py
    python tools/diagnose_prototypes.py --images <folder with failure/ and normal/>
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

from printguard.config import Config
from printguard.detectors.method1_shufflenet_yolo import ShuffleNetYoloDetector

DEFAULT_IMAGES = r"C:\Users\ASUS\Desktop\PrintGuard_Test\Embedded_Work\prototype_images"


def embed_folder(det, folder):
    embs, names = [], []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if not p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        embs.append(det._embed(img))
        names.append(os.path.basename(p))
    return np.array(embs), names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=DEFAULT_IMAGES,
                    help="folder containing failure/ and normal/ subfolders")
    args = ap.parse_args()

    cfg = Config.load()
    det = ShuffleNetYoloDetector(cfg)
    det.load()

    print("=" * 70)
    print("  Method 1 — ShuffleNet prototype diagnostics")
    print("=" * 70)

    P = det.prototypes
    sep = float(np.linalg.norm(P[0] - P[1]))
    print(f"\nclasses           : {det.class_names}  (defect_idx={det.defect_idx})")
    print(f"embedding dim     : {P.shape[1]}")
    print(f"prototype distance: {sep:.4f}")

    fail_dir = os.path.join(args.images, "failure")
    norm_dir = os.path.join(args.images, "normal")
    if not (os.path.isdir(fail_dir) and os.path.isdir(norm_dir)):
        print(f"\nNo prototype images at {args.images} — skipping the accuracy check.")
        print("Pass --images <folder> to point at a folder with failure/ and normal/.")
        return 0

    Ef, nf = embed_folder(det, fail_dir)
    En, nn = embed_folder(det, norm_dir)
    print(f"\nprototype images  : {len(Ef)} failure, {len(En)} normal")

    # within-class scatter vs. between-class separation
    scatter_f = float(np.mean(np.linalg.norm(Ef - Ef.mean(0), axis=1))) if len(Ef) else 0
    scatter_n = float(np.mean(np.linalg.norm(En - En.mean(0), axis=1))) if len(En) else 0
    scatter = (scatter_f + scatter_n) / 2
    ratio = sep / scatter if scatter else float("inf")

    print(f"within-class scatter : failure {scatter_f:.4f}, normal {scatter_n:.4f}")
    print(f"separation / scatter : {ratio:.3f}")
    print("   (>1.0 means the classes are further apart than they are wide;")
    print("    well below 1.0 means the nearest-prototype rule is near-random)")

    # accuracy using the stored prototypes
    print("\n--- accuracy with the SHIPPED prototypes ---")
    correct = 0
    total = 0
    margins = []
    for E, truth, names in ((Ef, 0, nf), (En, 1, nn)):
        for e, name in zip(E, names):
            d = np.linalg.norm(P - e[None, :], axis=1)
            pred = int(np.argmin(d))
            margin = float(abs(d[0] - d[1]))
            margins.append(margin)
            correct += int(pred == truth)
            total += 1
    acc = correct / total * 100 if total else 0
    print(f"  {correct}/{total} correct  ({acc:.1f}%)   "
          f"— chance is {max(len(Ef), len(En)) / total * 100:.1f}%")

    # leave-one-out: rebuild the prototype without the sample being tested
    print("\n--- leave-one-out accuracy (rebuilding prototypes each time) ---")
    loo_correct = 0
    for E, truth, other in ((Ef, 0, En), (En, 1, Ef)):
        for i in range(len(E)):
            held = E[i]
            own = np.delete(E, i, axis=0).mean(0)
            proto = np.stack([own, other.mean(0)]) if truth == 0 \
                else np.stack([other.mean(0), own])
            d = np.linalg.norm(proto - held[None, :], axis=1)
            loo_correct += int(int(np.argmin(d)) == truth)
    loo_acc = loo_correct / total * 100 if total else 0
    print(f"  {loo_correct}/{total} correct  ({loo_acc:.1f}%)")

    m = np.array(margins)
    print(f"\ndecision margin   : min {m.min():.4f}  median {np.median(m):.4f}  "
          f"max {m.max():.4f}")
    print(f"                    (currently m1_min_margin = {cfg.detection.m1_min_margin})")

    print("\n" + "=" * 70)
    if loo_acc < 70 or ratio < 0.5:
        print("  VERDICT: the prototypes do NOT separate the two classes reliably.")
        print("  Method 1's gate will rarely open, so YOLOv8 will rarely be asked")
        print("  to verify anything. Rebuild the prototypes from frames captured")
        print("  on YOUR Bambu camera (same lighting, angle and bed) — see")
        print("  tools/rebuild_prototypes.py.")
    else:
        print("  VERDICT: prototypes separate the classes acceptably.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
