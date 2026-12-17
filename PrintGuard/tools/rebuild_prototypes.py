"""Rebuild method 1's few-shot prototypes from YOUR camera.

The shipped prototypes were averaged from 10 web images per class and separate
the two classes at chance level (see tools/diagnose_prototypes.py). Few-shot
prototypes are domain-sensitive: they need frames from the same camera, angle,
lighting and bed that they will be used on.

TWO WAYS TO USE THIS

  1. Capture live from the Bambu camera, labelling as you go:

         python tools/rebuild_prototypes.py --capture --ip 192.168.1.42 --serial 01S00A000000000 --access-code 12345678

     Keys in the preview window:
        f  save the current frame as a FAILURE example
        n  save the current frame as a NORMAL example
        u  undo the last save
        b  build the prototypes from what you have collected
        q  quit without building

  2. Build from folders you already have:

         python tools/rebuild_prototypes.py --images path/to/folder
         # folder must contain failure/ and normal/ subfolders

Writes models/prototypes.npz (and keeps a timestamped backup of the old one),
then reports the resulting separability so you can tell whether it improved.

Aim for at least 30 examples per class, spread across different models, colours
and print stages. More matters more than perfect labelling.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
NPZ = os.path.join(MODELS, "prototypes.npz")
CAPTURE_DIR = os.path.join(ROOT, "captures")


# ── capture ──────────────────────────────────────────────────────────────

def capture(cfg, det):
    os.makedirs(os.path.join(CAPTURE_DIR, "failure"), exist_ok=True)
    os.makedirs(os.path.join(CAPTURE_DIR, "normal"), exist_ok=True)

    from printguard.printer import PrinterSession, verify_printer

    b = cfg.bambu
    print(f"Connecting to {b.ip} (serial {b.serial}) ...")
    result = verify_printer(b.ip, b.serial, b.access_code, b)
    if not result.ok:
        print(f"Could not connect: {result.reason} - {result.detail}")
        return None
    session = PrinterSession(b.ip, b.serial, b.access_code, b, cfg.safety)
    try:
        session.start(b.session_timeout)
    except Exception as e:
        print(f"Could not start the camera session: {e}")
        return None

    class _Camera:
        def read(self):
            item = session.read_frame()
            return item[0] if item else None

        def release(self):
            session.close()

    cam = _Camera()
    last_frame = None

    saved = []
    print("\n f = failure   n = normal   u = undo   b = build   q = quit\n")

    try:
        while True:
            fresh = cam.read()          # None between camera frames
            if fresh is not None:
                last_frame = fresh
            frame = last_frame
            if frame is None:
                cv2.waitKey(50)
                continue

            nf = len(glob.glob(os.path.join(CAPTURE_DIR, "failure", "*.jpg")))
            nn = len(glob.glob(os.path.join(CAPTURE_DIR, "normal", "*.jpg")))

            view = frame.copy()
            overlay = view.copy()
            cv2.rectangle(overlay, (10, 10), (470, 96), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, view, 0.55, 0, view)
            cv2.putText(view, f"failure: {nf}    normal: {nn}", (22, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(view, "f=failure  n=normal  u=undo  b=build  q=quit",
                        (22, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
            cv2.imshow("Prototype capture", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                return None
            if key == ord('b'):
                return CAPTURE_DIR
            if key in (ord('f'), ord('n')):
                cls = "failure" if key == ord('f') else "normal"
                path = os.path.join(CAPTURE_DIR, cls, f"{cls}_{int(time.time()*1000)}.jpg")
                cv2.imwrite(path, frame)
                saved.append(path)
                print(f"  saved {cls:8s} -> {os.path.basename(path)}")
            if key == ord('u') and saved:
                last = saved.pop()
                os.remove(last)
                print(f"  undid  {os.path.basename(last)}")
    finally:
        cam.release()
        cv2.destroyAllWindows()


# ── build ────────────────────────────────────────────────────────────────

def embed_folder(det, folder):
    embs = []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if not p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        img = cv2.imread(p)
        if img is not None:
            embs.append(det._embed(img))
    return np.array(embs)


def build(det, images_dir, force: bool = False) -> int:
    fail_dir = os.path.join(images_dir, "failure")
    norm_dir = os.path.join(images_dir, "normal")
    if not (os.path.isdir(fail_dir) and os.path.isdir(norm_dir)):
        print(f"Expected failure/ and normal/ inside {images_dir}")
        return 1

    Ef = embed_folder(det, fail_dir)
    En = embed_folder(det, norm_dir)
    print(f"\nembedded {len(Ef)} failure and {len(En)} normal frames")
    if len(Ef) < 3 or len(En) < 3:
        print("Need at least 3 examples per class (30+ recommended).")
        return 1
    if len(Ef) < 20 or len(En) < 20:
        print("WARNING: fewer than 20 per class — expect weak separation.")

    proto = np.stack([Ef.mean(0), En.mean(0)]).astype(np.float32)

    sep = float(np.linalg.norm(proto[0] - proto[1]))
    scatter = (float(np.mean(np.linalg.norm(Ef - Ef.mean(0), axis=1))) +
               float(np.mean(np.linalg.norm(En - En.mean(0), axis=1)))) / 2
    ratio = sep / scatter if scatter else float("inf")

    total = len(Ef) + len(En)
    loo = 0
    for E, truth, other in ((Ef, 0, En), (En, 1, Ef)):
        for i in range(len(E)):
            own = np.delete(E, i, axis=0).mean(0)
            p = np.stack([own, other.mean(0)]) if truth == 0 \
                else np.stack([other.mean(0), own])
            d = np.linalg.norm(p - E[i][None, :], axis=1)
            loo += int(int(np.argmin(d)) == truth)
    loo_acc = loo / total * 100

    print(f"\nprototype distance   : {sep:.4f}")
    print(f"separation / scatter : {ratio:.3f}")
    print(f"leave-one-out accuracy: {loo}/{total}  ({loo_acc:.1f}%)")

    if loo_acc < 70 and not force:
        print("\nThis is still close to chance. Method 1 will stay unreliable.")
        print("Collect more (and more varied) frames, or prefer method 2 or 3.")
        try:
            answer = input("Write these prototypes anyway? [y/N] ").strip().lower()
        except EOFError:          # non-interactive: refuse rather than guess
            answer = "n"
            print("(no tty — not writing; pass --force to override)")
        if answer != "y":
            print("Not written.")
            return 1

    if os.path.exists(NPZ):
        backup = NPZ.replace(".npz", f".backup_{int(time.time())}.npz")
        shutil.copy2(NPZ, backup)
        print(f"\nbacked up old prototypes -> {os.path.basename(backup)}")

    np.savez(NPZ,
             prototypes=proto,
             class_names=np.array(["failure", "success"]),
             defect_idx=np.int64(0))
    print(f"written -> {NPZ}")
    print("\nRe-check with:  python tools/diagnose_prototypes.py")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", action="store_true",
                    help="capture labelled frames from the camera first")
    ap.add_argument("--images", help="folder containing failure/ and normal/")
    ap.add_argument("--ip", help="printer IP address (for --capture)")
    ap.add_argument("--serial", help="printer serial number (for --capture)")
    ap.add_argument("--access-code", help="printer access code (for --capture)")
    ap.add_argument("--force", action="store_true",
                    help="write the prototypes even if they separate poorly")
    args = ap.parse_args()

    cfg = Config.load()
    cfg.bambu.ip = args.ip or cfg.bambu.ip
    cfg.bambu.serial = args.serial or cfg.bambu.serial
    cfg.bambu.access_code = args.access_code or cfg.bambu.access_code
    if args.capture and not (cfg.bambu.ip and cfg.bambu.serial and cfg.bambu.access_code):
        print("--capture needs --ip, --serial and --access-code")
        return 2

    det = ShuffleNetYoloDetector(cfg)
    det.load()

    if args.capture:
        folder = capture(cfg, det)
        if folder is None:
            print("Cancelled — nothing written.")
            return 0
        return build(det, folder, args.force)

    if args.images:
        return build(det, args.images, args.force)

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
