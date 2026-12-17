"""
Realtime test — SSDLite320 + MobileNetV3-Large 3D-print defect detector
on the Bambu Lab printer camera.

This is a STANDALONE test script (method 3 in isolation) so you can verify the
SSDLite checkpoint behaves before it is wired into the unified PrintGuard system.

SOURCES
    --source bambu    (default) live Bambu Lab chamber camera
    --source webcam   local USB webcam (index via --cam-index)
    --source <path>   any video file, e.g. --source Test2.mp4

BACKEND
    default           PyTorch, straight from the .pt checkpoint
    --onnx <path>     the converted ONNX model (PrintGuard/models/ssdlite.onnx),
                      which is what the production edge node actually runs

USAGE
    python test_ssdlite_realtime.py
    python test_ssdlite_realtime.py --source webcam --conf 0.3
    python test_ssdlite_realtime.py --source Embedded_Work/Test2.mp4
    python test_ssdlite_realtime.py --ip 192.168.1.42 --timeout 60

IF THE VIDEO FEED NEVER APPEARS
    The camera port is probed before connecting, so an unreachable printer
    fails immediately with instructions instead of hanging. To locate the
    printer on your LAN:

        python PrintGuard/tools/find_printer.py

KEYS
    q / ESC  quit
    s        save the current annotated frame to ssdlite_capture_<n>.jpg
    +/-      raise / lower the confidence threshold live

REQUIREMENTS
    pip install torch torchvision opencv-python numpy bambulabs-api
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as TF

# ───────────────────────── CONFIG ─────────────────────────

MODEL_PATH = r"C:\Users\ASUS\Downloads\ssdlite_checkpoint.pt"

# Order must match training. Background (label 0) is added automatically.
CLASS_NAMES = ["Spaghetti", "Stringing", "Warping", "Under-Extrusion"]

SEVERITY = {
    "Spaghetti":       "CRITICAL",
    "Stringing":       "WARNING",
    "Warping":         "WARNING",
    "Under-Extrusion": "WARNING",
}

COLORS = {                       # BGR
    "CRITICAL": (0, 0, 255),
    "WARNING":  (0, 165, 255),
    "NORMAL":   (0, 255, 0),
    "UNKNOWN":  (200, 200, 200),
}

# Bambu Lab printer connection.
#
# These are FALLBACKS only. The IP moves with DHCP and the access code changes
# whenever LAN Mode is toggled, so hard-coding them goes stale. Effective
# values are resolved as:
#     CLI flag  >  PG_* env var  >  PrintGuard/config.json  >  these constants
# so setting it once feeds both this script and the edge node.
BAMBU_IP          = "192.168.1.107"
BAMBU_SERIAL      = "03900D5C2014546"
BAMBU_ACCESS_CODE = "28710209"


def _printer_defaults():
    """Resolve ip / serial / access code from config.json and PG_* env vars."""
    ip, serial, code = BAMBU_IP, BAMBU_SERIAL, BAMBU_ACCESS_CODE

    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "PrintGuard", "config.json")
    try:
        import json
        with open(cfg_path, "r", encoding="utf-8") as f:
            bambu = json.load(f).get("bambu", {})
        ip = str(bambu.get("ip", ip))
        serial = str(bambu.get("serial", serial))
        code = str(bambu.get("access_code", code))
    except Exception:
        pass                        # no config.json yet — the constants stand

    return (os.environ.get("PG_BAMBU_IP", ip),
            os.environ.get("PG_BAMBU_SERIAL", serial),
            os.environ.get("PG_BAMBU_ACCESS_CODE", code))

DISPLAY_SIZE = (960, 720)        # window size for the annotated view

ONNX_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "PrintGuard", "models", "ssdlite.onnx")
INPUT_SIZE = 320                 # SSD's fixed_size; see the note in infer_onnx()


# ───────────────────────── MODEL ─────────────────────────

def load_model(path: str, num_classes: int, device: torch.device):
    """Rebuild torchvision's ssdlite320_mobilenet_v3_large and load the checkpoint."""
    model = ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=num_classes
    )

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "state_dict", checkpoint.get("model_state_dict", checkpoint)
        )
    else:
        state_dict = checkpoint.state_dict()

    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


@torch.no_grad()
def infer(model, frame_bgr, device):
    """Run SSDLite on a BGR frame. Returns (boxes, labels, scores) as numpy."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = TF.to_tensor(rgb).to(device)        # SSD does its own resize+normalize
    out = model([tensor])[0]
    return (
        out["boxes"].cpu().numpy(),
        out["labels"].cpu().numpy(),
        out["scores"].cpu().numpy(),
    )


def _port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    """TCP reachability probe — distinguishes 'printer absent' from 'auth failed'."""
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _waiting_screen(waited: float, timeout: float, error: str):
    """A visible placeholder so a stalled camera is never a blank screen."""
    img = np.zeros((480, 854, 3), dtype=np.uint8)
    img[:] = (30, 28, 26)
    cv2.putText(img, "Waiting for the Bambu camera", (60, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 200, 120), 2)
    cv2.putText(img, f"{waited:.0f}s elapsed  /  giving up at {timeout:.0f}s",
                (60, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 190, 190), 1)
    if error:
        cv2.putText(img, error[:70], (60, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 140, 210), 1)
    cv2.putText(img, "press Q to quit", (60, 330),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1)

    bar_w = 734
    cv2.rectangle(img, (60, 360), (60 + bar_w, 372), (80, 80, 80), 1)
    fill = int(bar_w * min(waited / max(timeout, 1e-6), 1.0))
    cv2.rectangle(img, (60, 360), (60 + fill, 372), (90, 150, 230), -1)
    return img


def load_onnx(path: str):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def infer_onnx(sess, frame_bgr):
    """Run the exported ONNX detector on a BGR frame.

    The frame is STRETCHED to 320x320 rather than letterboxed: torchvision
    builds SSD with GeneralizedRCNNTransform(fixed_size=(320, 320)), which
    ignores aspect ratio. Padding instead would not match training and
    measurably shifts the scores.
    """
    h, w = frame_bgr.shape[:2]
    resized = cv2.resize(frame_bgr, (INPUT_SIZE, INPUT_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    boxes, scores, labels = sess.run(
        ["boxes", "scores", "labels"], {"image": rgb.transpose(2, 0, 1)}
    )
    sx, sy = w / INPUT_SIZE, h / INPUT_SIZE
    boxes = boxes.copy()
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy
    return boxes, labels, scores


# ───────────────────────── CAMERA SOURCES ─────────────────────────

class BambuCamera:
    """Bambu Lab chamber camera. Yields BGR frames.

    The camera is a raw TLS socket on port 6000 authenticated with the access
    code. bambulabs_api runs it on a background thread and raises from
    get_camera_image() until the first JPEG lands -- so a wrong IP, a wrong
    access code and LAN Mode being off all look identical from here: no frames.
    We therefore probe the port up front and keep the last error visible,
    rather than silently returning None forever.
    """

    def __init__(self, ip, access_code, serial, handshake_wait=5.0):
        import bambulabs_api as bl          # imported lazily so webcam mode needs no lib

        self.ip = ip
        self.last_error = "not connected yet"

        # Fail fast and specifically if the printer is simply not there.
        print(f"Checking {ip}:6000 (camera port) ...")
        if not _port_open(ip, 6000):
            raise RuntimeError(
                f"Cannot reach {ip}:6000 — the printer is not answering.\n"
                f"  * Is it powered on and on the same network as this PC?\n"
                f"  * Read its current IP from the printer screen:\n"
                f"      Settings -> WLAN  (DHCP changes it after a reboot)\n"
                f"  * LAN Mode must be ON: Settings -> General -> LAN Only Mode\n"
                f"  Diagnose with:  python PrintGuard/tools/find_printer.py\n"
                f"  Or bench-test without the printer:  --source webcam"
            )
        print("Camera port is open.")

        print(f"Connecting to Bambu printer at {ip} ...")
        self.printer = bl.Printer(ip, access_code, serial)
        self.printer.connect()

        print(f"Waiting up to {handshake_wait:.0f}s for the first frame ...")
        deadline = time.time() + handshake_wait
        while time.time() < deadline:
            if self.read() is not None:
                print("Bambu camera ready — frames arriving.")
                return
            time.sleep(0.25)

        print(f"WARNING: no frame yet after {handshake_wait:.0f}s — still trying.")

    def why_no_frames(self) -> str:
        """Explain a port-open-but-no-video stall. Called when the wait expires.

        The printer completes the TCP/TLS connection *before* authenticating,
        so a wrong access code looks exactly like a healthy connection that
        never sends anything. That makes it the prime suspect here, not the
        network -- port 6000 already answered.
        """
        alive = False
        try:
            alive = self.printer.camera_client_alive()
        except Exception:
            pass
        return (
            f"Connected to {self.ip}:6000 but no video frames arrived.\n"
            f"  (camera thread alive={alive}, last error: {self.last_error})\n"
            f"\n"
            f"  The port is open, so the printer IS reachable — this is almost\n"
            f"  always the ACCESS CODE. The printer accepts the connection and\n"
            f"  then stays silent when the code is wrong.\n"
            f"\n"
            f"  * Read the current code on the printer:\n"
            f"      Settings -> General -> LAN Only Mode\n"
            f"    It is 8 digits and CHANGES whenever LAN Mode is toggled off\n"
            f"    and back on, or the printer is reset.\n"
            f"  * This run used: {self.access_code}\n"
            f"  * Pass the right one:  --access-code <8 digits>\n"
            f"\n"
            f"  Verify it before rerunning:\n"
            f"      python PrintGuard/tools/find_printer.py --ip {self.ip} "
            f"--access-code <8 digits>"
        )

    def read(self):
        try:
            image = self.printer.get_camera_image()
        except Exception as e:
            # "No frame available." until the first JPEG arrives; anything else
            # is a genuine transport or auth failure worth surfacing.
            self.last_error = f"{type(e).__name__}: {e}"
            return None
        if image is None:
            self.last_error = "printer returned no image"
            return None
        self.last_error = ""
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def telemetry(self):
        """Best-effort printer stats — returns {} if the MQTT channel is not ready."""
        out = {}
        for key, fn in (
            ("nozzle_temp", self.printer.get_nozzle_temperature),
            ("bed_temp",    self.printer.get_bed_temperature),
            ("progress",    self.printer.get_percentage),
            ("state",       self.printer.get_current_state),
        ):
            try:
                out[key] = fn()
            except Exception:
                pass
        return out

    def release(self):
        try:
            self.printer.disconnect()
        except Exception:
            pass


class OpenCVCamera:
    """USB webcam or video file. Yields BGR frames."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def telemetry(self):
        return {}

    def release(self):
        self.cap.release()


# ───────────────────────── DRAWING ─────────────────────────

def annotate(frame, boxes, labels, scores, conf_thr, fps, infer_ms, telemetry,
             backend_label="SSDLite320 + MobileNetV3-Large"):
    """Draw detections + an info panel onto a copy of the frame."""
    display = frame.copy()
    kept = 0
    worst = "NORMAL"

    for box, label, score in zip(boxes, labels, scores):
        if score < conf_thr:
            continue
        kept += 1

        idx = int(label) - 1                       # shift back, 0 = background
        name = CLASS_NAMES[idx] if 0 <= idx < len(CLASS_NAMES) else f"cls{label}"
        sev = SEVERITY.get(name, "UNKNOWN")
        color = COLORS.get(sev, COLORS["UNKNOWN"])
        if sev == "CRITICAL":
            worst = "CRITICAL"
        elif sev == "WARNING" and worst != "CRITICAL":
            worst = "WARNING"

        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        text = f"{name} {score * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(display, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
        cv2.putText(display, text, (x1 + 4, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # info panel
    panel_h = 118 + (22 if telemetry else 0)
    overlay = display.copy()
    cv2.rectangle(overlay, (10, 10), (470, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, display, 0.55, 0, display)

    status_color = COLORS.get(worst, COLORS["NORMAL"])
    status_text = "NO DEFECT" if kept == 0 else f"{kept} DEFECT(S) — {worst}"

    cv2.putText(display, backend_label, (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(display, status_text, (20, 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, status_color, 2)
    cv2.putText(display, f"conf>{conf_thr:.2f}   {fps:5.1f} FPS   {infer_ms:5.1f} ms",
                (20, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    if telemetry:
        t = (f"nozzle {telemetry.get('nozzle_temp', '--')}C  "
             f"bed {telemetry.get('bed_temp', '--')}C  "
             f"progress {telemetry.get('progress', '--')}%")
        cv2.putText(display, t, (20, 116),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 180), 1)

    return display, kept, worst


# ───────────────────────── MAIN ─────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Realtime SSDLite defect detection test")
    ap.add_argument("--source", default="bambu",
                    help="'bambu' | 'webcam' | path to a video file")
    ap.add_argument("--cam-index", type=int, default=0, help="webcam index")
    ap.add_argument("--model", default=MODEL_PATH, help="path to ssdlite checkpoint")
    ap.add_argument("--onnx", nargs="?", const=ONNX_DEFAULT, default=None,
                    help="run the ONNX model instead of the .pt checkpoint")
    ap.add_argument("--conf", type=float, default=0.30, help="confidence threshold")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--infer-every", type=int, default=1,
                    help="run inference every N frames (>1 to save CPU)")
    d_ip, d_serial, d_code = _printer_defaults()
    ap.add_argument("--ip", default=d_ip)
    ap.add_argument("--serial", default=d_serial)
    ap.add_argument("--access-code", default=d_code)
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="seconds to wait for the first frame before giving up")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    if args.onnx:
        print(f"Loading SSDLite (ONNX) from {args.onnx}")
        session = load_onnx(args.onnx)
        model = None
    else:
        print(f"Loading SSDLite (PyTorch) from {args.model}")
        model = load_model(args.model, len(CLASS_NAMES) + 1, device)
        session = None
    print(f"Model loaded — {len(CLASS_NAMES)} defect classes + background")

    # camera
    try:
        if args.source == "bambu":
            cam = BambuCamera(args.ip, args.access_code, args.serial,
                              handshake_wait=min(args.timeout, 15.0))
        elif args.source == "webcam":
            cam = OpenCVCamera(args.cam_index)
        else:
            cam = OpenCVCamera(args.source)
    except RuntimeError as e:
        print()
        print(e)
        print()
        return 1

    conf_thr = args.conf
    frame_count = 0
    save_count = 0
    infer_ms = 0.0
    boxes = labels = scores = np.empty(0)
    fps_window = deque(maxlen=30)
    telemetry = {}
    last_telemetry = 0.0
    started = time.time()
    first_frame_at = None
    last_wait_log = 0.0

    print("\nRunning — press Q to quit, S to save a frame, +/- to adjust threshold\n")

    try:
        while True:
            t0 = time.time()

            frame = cam.read()
            if frame is None:
                if args.source not in ("bambu", "webcam"):
                    print("End of video.")
                    break

                # A live source with no frame used to `continue` silently, which
                # spun the CPU with no window and no message. Show a waiting
                # screen, report why, and give up after --timeout.
                if first_frame_at is None and time.time() - started > args.timeout:
                    print()
                    if hasattr(cam, "why_no_frames"):
                        print(cam.why_no_frames())
                    else:
                        print(f"No frames after {args.timeout:.0f}s "
                              f"(last error: {getattr(cam, 'last_error', 'unknown')})")
                    print("\n  Bench-test without the printer:  --source webcam")
                    break

                waited = time.time() - started
                if time.time() - last_wait_log > 3.0:
                    print(f"  waiting for frames ... {waited:.0f}s "
                          f"({getattr(cam, 'last_error', '') or 'no error reported'})")
                    last_wait_log = time.time()

                cv2.imshow("SSDLite320 - Realtime Defect Test",
                           _waiting_screen(waited, args.timeout,
                                           getattr(cam, "last_error", "")))
                if cv2.waitKey(200) & 0xFF in (ord('q'), 27):
                    break
                continue

            if first_frame_at is None:
                first_frame_at = time.time()
                print(f"First frame received after {first_frame_at - started:.1f}s "
                      f"— {frame.shape[1]}x{frame.shape[0]}")

            frame_count += 1

            if frame_count % args.infer_every == 0:
                t_inf = time.time()
                if session is not None:
                    boxes, labels, scores = infer_onnx(session, frame)
                else:
                    boxes, labels, scores = infer(model, frame, device)
                infer_ms = (time.time() - t_inf) * 1000.0

            # refresh printer stats at most once per second
            if time.time() - last_telemetry > 1.0:
                telemetry = cam.telemetry()
                last_telemetry = time.time()

            fps_window.append(time.time() - t0)
            fps = len(fps_window) / max(sum(fps_window), 1e-6)

            display, n_kept, worst = annotate(
                frame, boxes, labels, scores, conf_thr, fps, infer_ms, telemetry,
                "SSDLite320 + MobileNetV3-Large"
                + (" [ONNX]" if session is not None else " [PyTorch]"),
            )
            display = cv2.resize(display, DISPLAY_SIZE)

            if n_kept and frame_count % 10 == 0:
                names = [
                    CLASS_NAMES[int(l) - 1]
                    for l, s in zip(labels, scores)
                    if s >= conf_thr and 0 <= int(l) - 1 < len(CLASS_NAMES)
                ]
                print(f"[{frame_count:5d}] {worst:8s} {n_kept} box(es): "
                      f"{', '.join(names)}  ({infer_ms:.0f} ms)")

            cv2.imshow("SSDLite320 - Realtime Defect Test", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('s'):
                out = f"ssdlite_capture_{save_count}.jpg"
                cv2.imwrite(out, display)
                print(f"Saved {out}")
                save_count += 1
            elif key in (ord('+'), ord('=')):
                conf_thr = min(0.95, conf_thr + 0.05)
                print(f"Confidence threshold -> {conf_thr:.2f}")
            elif key in (ord('-'), ord('_')):
                conf_thr = max(0.05, conf_thr - 0.05)
                print(f"Confidence threshold -> {conf_thr:.2f}")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("Stopped.")

    return 0 if first_frame_at is not None else 1


if __name__ == "__main__":
    sys.exit(main())
