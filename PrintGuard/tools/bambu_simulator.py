"""Bambu Lab printer SIMULATOR — develop and test without the printer.

This is a protocol-level test double, not a video player. It speaks the wire
protocols a real Bambu Lab printer exposes in LAN mode, so the edge node's
genuine Bambu code path (bambulabs_api) runs against it unchanged:

    camera  TLS :6000   80-byte auth frame (user "bblp" + access code), then a
                        stream of 16-byte headers each followed by one JPEG
    MQTT    TLS :8883   MQTT 3.1.1, username "bblp", password = access code;
                        status reports on device/<serial>/report,
                        commands accepted on device/<serial>/request

Credentials are checked the way the printer checks them, so every failure the
dashboard has to handle can be reproduced on demand:

    wrong access code  -> MQTT CONNACK "not authorized"; the camera closes the socket
    wrong serial       -> authenticated, but no report ever arrives for it
    wrong IP           -> nothing is listening
    printer drops out  -> stop the simulator mid-session

Pause / resume / stop commands change the simulated job, so the edge node's
auto-pause can be exercised end to end.

The camera image is a rendered test scene with a permanent SIMULATED
watermark. It exists to exercise the pipeline and is never a real feed.

USAGE
    python tools/bambu_simulator.py
    python tools/bambu_simulator.py --serial 01S00SIM0000001 --access-code 12345678
    python tools/bambu_simulator.py --defect-after 60    # spaghetti after 60 s of printing
    python tools/bambu_simulator.py --host 0.0.0.0       # reachable from other machines

Then connect from the dashboard with IP 127.0.0.1 and the credentials it prints.
"""

from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import logging
import math
import os
import queue
import random
import re
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

log = logging.getLogger("bambu-sim")

CAMERA_PORT = 6000
MQTT_PORT = 8883
USERNAME = "bblp"
JFIF_MAGIC = b"\xff\xd8\xff\xe0"     # bambulabs_api rejects frames without it
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _stage(name: str, fallback: int) -> int:
    """Resolve a stg_cur value by name from bambulabs_api, so reports stay valid."""
    try:
        from bambulabs_api.states_info import PrintStatus
        return PrintStatus[name].value
    except Exception:
        return fallback


STAGE_PRINTING = _stage("PRINTING", 0)
STAGE_HEATBED = _stage("HEATBED_PREHEATING", 2)
STAGE_PAUSED = _stage("PAUSED_USER", 16)
STAGE_IDLE = _stage("IDLE", 255)


# ─────────────────────────────── TLS ───────────────────────────────

def ensure_certificate(directory: str) -> tuple[str, str]:
    """Self-signed certificate for the TLS listeners.

    Real printers present a self-signed certificate too, and every Bambu client
    (Bambu Studio, bambulabs_api) skips verification, so any certificate works.
    """
    cert_path = os.path.join(directory, "simulator-cert.pem")
    key_path = os.path.join(directory, "simulator-key.pem")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    os.makedirs(directory, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "bambu-printer-simulator")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM,
                                  serialization.PrivateFormat.TraditionalOpenSSL,
                                  serialization.NoEncryption()))
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def _listen(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # SO_REUSEADDR on Windows lets a second process bind the same port and
    # silently steal connections — only use it where it means "reuse TIME_WAIT".
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(16)
    sock.settimeout(0.5)
    return sock


# ─────────────────────────── printer model ───────────────────────────

class PrinterState:
    """A simulated print job whose reports use the printer's own field names."""

    AMBIENT = 25.0

    def __init__(self, serial: str, job_minutes: float, defect_after: float | None,
                 loop_jobs: bool, subtask: str = "Calibration_Cube_x4"):
        self.lock = threading.RLock()
        self.serial = serial
        self.job_seconds = max(60.0, job_minutes * 60.0)
        self.defect_after = defect_after
        self.loop_jobs = loop_jobs
        self.subtask = subtask
        self.total_layers = 180
        self.seq = 0
        self.light = "on"
        self.wifi_dbm = -48
        self.job_id = 0
        self.nozzle = 29.0
        self.bed = 27.0
        self.idle_since: float | None = None
        self._new_job()

    def _new_job(self) -> None:
        self.job_id += 1
        self.gcode_state = "PREPARE"
        self.stage = STAGE_HEATBED
        self.nozzle_target = 220.0
        self.bed_target = 65.0
        self.elapsed = 0.0
        self.progress = 0.0
        self.layer = 0
        self.fan_part = 0
        self.fan_aux = 0
        self.fan_chamber = 0
        self.fan_heatbreak = 0
        self.defect_active = False
        self.print_error = 0
        self.idle_since = None

    def tick(self, dt: float) -> None:
        with self.lock:
            def approach(cur: float, target: float, rate: float) -> float:
                step = rate * dt
                return cur + max(-step, min(step, target - cur))

            st = self.gcode_state
            if st == "PREPARE":
                self.nozzle = approach(self.nozzle, self.nozzle_target, 7.0)
                self.bed = approach(self.bed, self.bed_target, 1.8)
                self.fan_heatbreak = 15 if self.nozzle > 50 else 0
                if (abs(self.nozzle - self.nozzle_target) < 1.0
                        and abs(self.bed - self.bed_target) < 1.0):
                    self.gcode_state = "RUNNING"
                    self.stage = STAGE_PRINTING
                    self.fan_part = 12
                    self.fan_aux = 6
                    log.info("JOB   heated — printing started")
            elif st == "RUNNING":
                self.nozzle = self.nozzle_target + random.uniform(-0.6, 0.6)
                self.bed = self.bed_target + random.uniform(-0.25, 0.25)
                self.elapsed += dt
                self.progress = min(100.0, 100.0 * self.elapsed / self.job_seconds)
                self.layer = min(self.total_layers,
                                 int(self.total_layers * self.progress / 100.0))
                if (self.defect_after is not None and not self.defect_active
                        and self.elapsed >= self.defect_after):
                    self.defect_active = True
                    log.warning("JOB   spaghetti defect started in the camera scene")
                if self.progress >= 100.0:
                    self.gcode_state = "FINISH"
                    self.stage = STAGE_IDLE
                    self.nozzle_target = self.bed_target = 0.0
                    self.fan_part = self.fan_aux = 0
                    self.idle_since = time.time()
                    log.info("JOB   finished")
            elif st == "PAUSE":
                self.nozzle = approach(self.nozzle, self.nozzle_target, 2.0)
                self.bed = approach(self.bed, self.bed_target, 0.5)
            else:  # FINISH / IDLE
                self.nozzle = approach(self.nozzle, self.AMBIENT, 2.5)
                self.bed = approach(self.bed, self.AMBIENT, 0.4)
                self.fan_heatbreak = 15 if self.nozzle > 50 else 0
                if (self.loop_jobs and self.idle_since
                        and time.time() - self.idle_since > 45):
                    log.info("JOB   starting a new simulated job")
                    self._new_job()

            self.wifi_dbm = max(-70, min(-38, self.wifi_dbm + random.choice((-1, 0, 0, 1))))

    def command(self, cmd: str) -> bool:
        with self.lock:
            if cmd == "pause" and self.gcode_state in ("RUNNING", "PREPARE"):
                self.gcode_state = "PAUSE"
                self.stage = STAGE_PAUSED
                self.fan_part = 0
                return True
            if cmd == "resume" and self.gcode_state == "PAUSE":
                heated = self.elapsed > 0
                self.gcode_state = "RUNNING" if heated else "PREPARE"
                self.stage = STAGE_PRINTING if heated else STAGE_HEATBED
                self.fan_part = 12 if heated else 0
                return True
            if cmd == "stop" and self.gcode_state in ("RUNNING", "PREPARE", "PAUSE"):
                self.gcode_state = "IDLE"
                self.stage = STAGE_IDLE
                self.nozzle_target = self.bed_target = 0.0
                self.fan_part = self.fan_aux = 0
                self.progress = 0.0
                self.elapsed = 0.0
                self.layer = 0
                self.defect_active = False
                self.idle_since = time.time()
                return True
            return False

    def report(self) -> dict:
        with self.lock:
            self.seq += 1
            active = self.gcode_state in ("PREPARE", "RUNNING", "PAUSE")
            remaining = int(max(0.0, self.job_seconds - self.elapsed) / 60.0) if active else 0
            return {"print": {
                "command": "push_status",
                "msg": 0,
                "sequence_id": str(self.seq),
                "gcode_state": self.gcode_state,
                "stg_cur": self.stage,
                "mc_print_stage": "2" if self.gcode_state == "RUNNING" else "1",
                "nozzle_temper": round(self.nozzle, 2),
                "nozzle_target_temper": round(self.nozzle_target, 1),
                "bed_temper": round(self.bed, 2),
                "bed_target_temper": round(self.bed_target, 1),
                "mc_percent": int(self.progress),
                "mc_remaining_time": remaining,
                "layer_num": self.layer,
                "total_layer_num": self.total_layers,
                "spd_lvl": 2,
                "spd_mag": 100,
                "cooling_fan_speed": str(self.fan_part),
                "big_fan1_speed": str(self.fan_aux),
                "big_fan2_speed": str(self.fan_chamber),
                "heatbreak_fan_speed": str(self.fan_heatbreak),
                "gcode_file": "/data/Metadata/plate_1.gcode" if active else "",
                "subtask_name": self.subtask if active or self.gcode_state == "FINISH" else "",
                "print_type": "local",
                "print_error": self.print_error,
                "wifi_signal": f"{self.wifi_dbm}dBm",
                "nozzle_diameter": "0.4",
                "nozzle_type": "stainless_steel",
                "lights_report": [{"node": "chamber_light", "mode": self.light}],
                "sdcard": True,
            }}

    def info(self) -> dict:
        return {"info": {
            "command": "get_version",
            "sequence_id": "0",
            "module": [
                {"name": "ota", "project_name": "SIM", "sw_ver": "01.04.00.00",
                 "hw_ver": "OTA", "sn": self.serial},
                {"name": "mc", "project_name": "SIM", "sw_ver": "00.00.28.55",
                 "hw_ver": "MC07", "sn": self.serial},
            ],
        }}

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "gcode_state": self.gcode_state,
                "progress": self.progress,
                "layer": self.layer,
                "total_layers": self.total_layers,
                "defect_active": self.defect_active,
                "job_id": self.job_id,
            }


# ─────────────────────────── camera scene ───────────────────────────

class FrameHub:
    """Newest JPEG, shared by every camera connection."""

    def __init__(self):
        self.cond = threading.Condition()
        self.data: bytes | None = None
        self.seq = 0

    def publish(self, data: bytes) -> None:
        with self.cond:
            self.data = data
            self.seq += 1
            self.cond.notify_all()

    def wait(self, last_seq: int, timeout: float):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            return self.data, self.seq


def _to_jfif(frame: np.ndarray) -> bytes:
    from io import BytesIO
    from PIL import Image
    out = BytesIO()
    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(out, format="JPEG", quality=82)
    return out.getvalue()


class SceneRenderer(threading.Thread):
    """Renders a watermarked test scene whose contents follow the job state."""

    def __init__(self, state: PrinterState, hub: FrameHub, width: int, height: int,
                 fps: float, stop: threading.Event):
        super().__init__(daemon=True, name="sim-scene")
        self.state = state
        self.hub = hub
        self.w, self.h = width, height
        self.period = 1.0 / fps
        self.stop = stop
        self.rng = random.Random(43)
        self.strands: list = []
        self.job_id = -1
        self.base = self._build_base()

    def _build_base(self) -> np.ndarray:
        w, h = self.w, self.h
        grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        top = np.array([62, 58, 54], np.float32)
        bottom = np.array([22, 22, 24], np.float32)
        img = np.repeat(top * (1 - grad) + bottom * grad, w, axis=1).astype(np.uint8)

        cv2.rectangle(img, (int(w * 0.05), 0), (int(w * 0.08), h), (70, 70, 72), -1)
        cv2.rectangle(img, (int(w * 0.92), 0), (int(w * 0.95), h), (70, 70, 72), -1)

        bed = np.array([[int(w * 0.10), int(h * 0.97)], [int(w * 0.90), int(h * 0.97)],
                        [int(w * 0.74), int(h * 0.56)], [int(w * 0.26), int(h * 0.56)]], np.int32)
        cv2.fillPoly(img, [bed], (38, 44, 52))
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [bed], 1)
        noise = np.random.default_rng(7).integers(0, 18, (h, w)).astype(np.int16)
        region = mask == 1
        img[region] = np.clip(img[region].astype(np.int16) + noise[region, None] - 9,
                              0, 255).astype(np.uint8)
        cv2.polylines(img, [bed], True, (90, 96, 104), 2)
        return img

    def _strand(self, cx: int, top_y: int, obj_w: int):
        r = self.rng
        x = cx + r.randint(-obj_w, obj_w)
        y = top_y + r.randint(-40, 60)
        ang = r.uniform(0, 2 * math.pi)
        pts = []
        for _ in range(16):
            ang += r.uniform(-1.1, 1.1)
            x += int(18 * math.cos(ang))
            y += int(14 * math.sin(ang)) + r.randint(0, 6)
            pts.append([x, y])
        shade = r.randint(-25, 20)
        color = tuple(int(np.clip(v + shade, 0, 255)) for v in (170, 215, 235))
        return np.array(pts, np.int32), color, r.choice((1, 2, 2, 3))

    def render(self) -> np.ndarray:
        s = self.state.snapshot()
        if s["job_id"] != self.job_id:
            self.job_id = s["job_id"]
            self.strands.clear()

        img = self.base.copy()
        w, h = self.w, self.h
        cx, base_y = w // 2, int(h * 0.80)
        obj_w, obj_d = int(w * 0.17), int(h * 0.07)
        height = int(h * 0.36 * s["progress"] / 100.0)

        if height > 0:
            l, r = cx - obj_w // 2, cx + obj_w // 2
            right = np.array([[r, base_y], [r + obj_d, base_y - obj_d],
                              [r + obj_d, base_y - obj_d - height], [r, base_y - height]], np.int32)
            front = np.array([[l, base_y], [r, base_y], [r, base_y - height],
                              [l, base_y - height]], np.int32)
            top = np.array([[l, base_y - height], [r, base_y - height],
                            [r + obj_d, base_y - obj_d - height],
                            [l + obj_d, base_y - obj_d - height]], np.int32)
            cv2.fillPoly(img, [right], (122, 168, 190))
            cv2.fillPoly(img, [front], (150, 200, 222))
            cv2.fillPoly(img, [top], (170, 220, 238))
            for y in range(base_y - 3, base_y - height, -4):
                cv2.line(img, (l, y), (r, y), (136, 186, 208), 1)

        t = time.time()
        if s["gcode_state"] == "RUNNING":
            hx = cx + int(obj_w * 0.55 * math.sin(t * 2.6))
            hy = base_y - height - int(h * 0.10)
        elif s["gcode_state"] in ("PREPARE", "PAUSE"):
            hx, hy = cx, base_y - height - int(h * 0.16)
        else:
            hx, hy = int(w * 0.25), int(h * 0.20)
        cv2.rectangle(img, (0, hy - 34), (w, hy - 26), (88, 88, 92), -1)
        cv2.rectangle(img, (hx - 48, hy - 60), (hx + 48, hy + 18), (54, 54, 58), -1)
        cv2.rectangle(img, (hx - 48, hy - 60), (hx + 48, hy + 18), (100, 100, 104), 2)
        cv2.fillPoly(img, [np.array([[hx - 10, hy + 18], [hx + 10, hy + 18], [hx, hy + 34]],
                                    np.int32)], (60, 130, 200))
        led = (80, 200, 80) if s["gcode_state"] == "RUNNING" else (60, 60, 200)
        cv2.circle(img, (hx + 30, hy - 42), 5, led, -1)

        if s["defect_active"]:
            if len(self.strands) < 260:
                for _ in range(2):
                    self.strands.append(self._strand(cx, base_y - height, obj_w))
            for pts, color, thick in self.strands:
                cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)

        label = "SIMULATED PRINTER - not a real camera feed"
        status = (f"{time.strftime('%H:%M:%S')}  {s['gcode_state']}  "
                  f"{int(s['progress'])}%  layer {s['layer']}/{s['total_layers']}")
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        overlay = img.copy()
        cv2.rectangle(overlay, (8, h - th - 58), (tw + 32, h - 8), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        cv2.putText(img, label, (18, h - 40), FONT, 0.6, (80, 190, 255), 2)
        cv2.putText(img, status, (18, h - 16), FONT, 0.5, (220, 220, 220), 1)
        cv2.rectangle(img, (w - 120, 14), (w - 14, 44), (40, 110, 230), -1)
        cv2.putText(img, "SIM", (w - 92, 37), FONT, 0.7, (255, 255, 255), 2)
        return img

    def run(self) -> None:
        while not self.stop.is_set():
            t0 = time.time()
            try:
                frame = self.render()
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    data = buf.tobytes()
                    if not data.startswith(JFIF_MAGIC):
                        data = _to_jfif(frame)
                    self.hub.publish(data)
            except Exception:
                log.exception("scene render failed")
            self.stop.wait(max(0.0, self.period - (time.time() - t0)))


# ─────────────────────────── camera server ───────────────────────────

def _recv_exact(sock, n: int) -> bytes | None:
    data = bytearray()
    while len(data) < n:
        try:
            chunk = sock.recv(n - len(data))
        except (TimeoutError, socket.timeout, OSError, ssl.SSLError):
            return None
        if not chunk:
            return None
        data += chunk
    return bytes(data)


class CameraServer(threading.Thread):
    def __init__(self, listener: socket.socket, ctx: ssl.SSLContext, access_code: str,
                 hub: FrameHub, stop: threading.Event):
        super().__init__(daemon=True, name="sim-camera")
        self.listener, self.ctx = listener, ctx
        self.access_code, self.hub, self.stop = access_code, hub, stop

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                raw, addr = self.listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                if self.stop.is_set():
                    break
                continue
            threading.Thread(target=self._serve, args=(raw, addr), daemon=True,
                             name=f"sim-camera-{addr[1]}").start()

    def _serve(self, raw: socket.socket, addr) -> None:
        who = f"{addr[0]}:{addr[1]}"
        try:
            raw.settimeout(10)
            tls = self.ctx.wrap_socket(raw, server_side=True)
        except (ssl.SSLError, OSError) as e:
            log.info("CAM   TLS handshake failed from %s: %s", who, e)
            raw.close()
            return
        try:
            auth = _recv_exact(tls, 80)
            if auth is None:
                log.info("CAM   %s disconnected before authenticating", who)
                return
            user = auth[16:48].rstrip(b"\0").decode("ascii", "replace")
            code = auth[48:80].rstrip(b"\0").decode("ascii", "replace")
            if user != USERNAME or code != self.access_code:
                why = "wrong username" if user != USERNAME else "wrong access code"
                log.warning("CAM   REJECTED %s (%s) — closing, as the printer does", who, why)
                return
            log.info("CAM   %s authenticated — streaming", who)

            last_seq, last_sent = -1, 0.0
            while not self.stop.is_set():
                data, seq = self.hub.wait(last_seq, timeout=1.0)
                if data is None:
                    continue
                # re-send the current frame now and then so a client's 5 s read
                # timeout never fires between two frames
                if seq == last_seq and time.time() - last_sent < 2.0:
                    continue
                # The 16-byte header MUST be its own write: bambulabs_api only
                # recognises a header when a read returns exactly 16 bytes.
                tls.sendall(struct.pack("<IIII", len(data), 0, 1, 0))
                tls.sendall(data)
                last_seq, last_sent = seq, time.time()
        except (OSError, ssl.SSLError):
            log.info("CAM   %s disconnected", who)
        finally:
            try:
                tls.close()
            except Exception:
                pass


# ─────────────────────────── MQTT broker ───────────────────────────

def _encode_len(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n % 128
        n //= 128
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _take_packet(buf: bytearray):
    if len(buf) < 2:
        return None
    mult, value, idx = 1, 0, 1
    while True:
        if idx >= len(buf):
            return None
        byte = buf[idx]
        value += (byte & 0x7F) * mult
        mult *= 128
        idx += 1
        if not byte & 0x80:
            break
        if idx > 4:
            raise ValueError("malformed remaining length")
    total = idx + value
    if len(buf) < total:
        return None
    first, body = buf[0], bytes(buf[idx:total])
    del buf[:total]
    return first, body


def _read_bin(body: bytes, i: int):
    n = struct.unpack(">H", body[i:i + 2])[0]
    return body[i + 2:i + 2 + n], i + 2 + n


def _read_str(body: bytes, i: int):
    raw, i = _read_bin(body, i)
    return raw.decode("utf-8", "replace"), i


def topic_matches(filt: str, topic: str) -> bool:
    f, t = filt.split("/"), topic.split("/")
    for i, part in enumerate(f):
        if part == "#":
            return True
        if i >= len(t) or (part != "+" and part != t[i]):
            return False
    return len(f) == len(t)


class MqttSession(threading.Thread):
    """One client. Reads and writes happen on this thread only — an SSL socket
    must not be read and written concurrently from two threads."""

    def __init__(self, broker: "MqttBroker", raw: socket.socket, addr):
        super().__init__(daemon=True, name=f"sim-mqtt-{addr[1]}")
        self.broker, self.raw = broker, raw
        self.who = f"{addr[0]}:{addr[1]}"
        self.out: "queue.Queue[bytes]" = queue.Queue()
        self.filters: set[str] = set()
        self.client_id = "?"
        self.connected = False
        self.alive = True
        self.keepalive = 60
        self.tls = None

    def matches(self, topic: str) -> bool:
        return any(topic_matches(f, topic) for f in list(self.filters))

    def enqueue_publish(self, topic: str, payload: bytes) -> None:
        t = topic.encode()
        body = struct.pack(">H", len(t)) + t + payload
        self.out.put(bytes([0x30]) + _encode_len(len(body)) + body)

    def _send(self, data: bytes) -> None:
        self.tls.settimeout(5.0)
        try:
            self.tls.sendall(data)
        finally:
            self.tls.settimeout(0.2)

    def run(self) -> None:
        b = self.broker
        try:
            self.raw.settimeout(10)
            self.tls = b.ctx.wrap_socket(self.raw, server_side=True)
        except (ssl.SSLError, OSError) as e:
            log.info("MQTT  TLS handshake failed from %s: %s", self.who, e)
            self.raw.close()
            return

        self.tls.settimeout(0.2)
        buf = bytearray()
        last_rx = time.time()
        try:
            while self.alive and not b.stop.is_set():
                while True:
                    try:
                        self._send(self.out.get_nowait())
                    except queue.Empty:
                        break
                try:
                    chunk = self.tls.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    last_rx = time.time()
                except (TimeoutError, socket.timeout, ssl.SSLWantReadError):
                    pass
                while self.alive:
                    pkt = _take_packet(buf)
                    if pkt is None:
                        break
                    self._on_packet(*pkt)
                idle = time.time() - last_rx
                if self.connected and self.keepalive and idle > self.keepalive * 1.5:
                    log.info("MQTT  %s keepalive expired", self.client_id)
                    break
                if not self.connected and idle > 10:
                    break
        except (OSError, ssl.SSLError, ValueError, struct.error) as e:
            log.debug("MQTT  %s session error: %s", self.who, e)
        finally:
            b.remove(self)
            try:
                self.tls.close()
            except Exception:
                pass
            if self.connected:
                log.info("MQTT  %s disconnected", self.client_id)

    # Not `_handle`: on Python 3.13 threading.Thread keeps its OS thread
    # handle in self._handle, which silently replaces a method of that name.
    def _on_packet(self, first: int, body: bytes) -> None:
        b = self.broker
        ptype = first >> 4

        if ptype == 1:                                   # CONNECT
            i = 0
            proto, i = _read_str(body, i)
            flags = body[i + 1]
            self.keepalive = struct.unpack(">H", body[i + 2:i + 4])[0]
            i += 4
            self.client_id, i = _read_str(body, i)
            if flags & 0x04:                             # will topic + message
                _, i = _read_bin(body, i)
                _, i = _read_bin(body, i)
            username = password = None
            if flags & 0x80:
                username, i = _read_str(body, i)
            if flags & 0x40:
                raw_pw, i = _read_bin(body, i)
                password = raw_pw.decode("utf-8", "replace")
            if proto not in ("MQTT", "MQIsdp"):
                self._send(bytes([0x20, 0x02, 0x00, 0x01]))
                self.alive = False
                return
            if username != USERNAME or password != b.access_code:
                why = "wrong username" if username != USERNAME else "wrong access code"
                log.warning("MQTT  REJECTED %s (client %s): %s — CONNACK not authorized",
                            self.who, self.client_id, why)
                self._send(bytes([0x20, 0x02, 0x00, 0x05]))
                self.alive = False
                return
            self.connected = True
            b.add(self)
            self._send(bytes([0x20, 0x02, 0x00, 0x00]))
            log.info("MQTT  accepted %s (client %s)", self.who, self.client_id)
            return

        if not self.connected:
            self.alive = False
            return

        if ptype == 8:                                   # SUBSCRIBE
            pid, i, codes = body[0:2], 2, bytearray()
            while i < len(body):
                topic, i = _read_str(body, i)
                i += 1                                   # requested QoS
                self.filters.add(topic)
                codes.append(0)
                if topic_matches(topic, b.report_topic):
                    log.info("MQTT  %s subscribed to %s", self.client_id, topic)
                else:
                    log.warning("MQTT  %s subscribed to %s — this printer never publishes "
                                "there (wrong serial number?)", self.client_id, topic)
            self._send(bytes([0x90]) + _encode_len(2 + len(codes)) + pid + bytes(codes))
        elif ptype == 10:                                # UNSUBSCRIBE
            pid, i = body[0:2], 2
            while i < len(body):
                topic, i = _read_str(body, i)
                self.filters.discard(topic)
            self._send(bytes([0xB0, 0x02]) + pid)
        elif ptype == 3:                                 # PUBLISH
            qos = (first >> 1) & 0x03
            topic, i = _read_str(body, 0)
            pid = None
            if qos:
                pid, i = body[i:i + 2], i + 2
            payload = body[i:]
            if qos == 1:
                self._send(bytes([0x40, 0x02]) + pid)
            elif qos == 2:
                self._send(bytes([0x50, 0x02]) + pid)
            b.handle_publish(self, topic, payload)
        elif ptype == 6:                                 # PUBREL
            self._send(bytes([0x70, 0x02]) + body[0:2])
        elif ptype == 12:                                # PINGREQ
            self._send(bytes([0xD0, 0x00]))
        elif ptype == 14:                                # DISCONNECT
            self.alive = False


class MqttBroker(threading.Thread):
    def __init__(self, listener: socket.socket, ctx: ssl.SSLContext, access_code: str,
                 serial: str, state: PrinterState, stop: threading.Event):
        super().__init__(daemon=True, name="sim-mqtt")
        self.listener, self.ctx = listener, ctx
        self.access_code, self.state, self.stop = access_code, state, stop
        self.report_topic = f"device/{serial}/report"
        self.request_topic = f"device/{serial}/request"
        self.sessions: set[MqttSession] = set()
        self.lock = threading.Lock()

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                raw, addr = self.listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                if self.stop.is_set():
                    break
                continue
            MqttSession(self, raw, addr).start()

    def add(self, s: MqttSession) -> None:
        with self.lock:
            self.sessions.add(s)

    def remove(self, s: MqttSession) -> None:
        with self.lock:
            self.sessions.discard(s)

    def client_count(self) -> int:
        with self.lock:
            return len(self.sessions)

    def broadcast(self, topic: str, payload: bytes) -> None:
        with self.lock:
            targets = [s for s in self.sessions if s.matches(topic)]
        for s in targets:
            s.enqueue_publish(topic, payload)

    def publish_report(self) -> None:
        self.broadcast(self.report_topic, json.dumps(self.state.report()).encode())

    def handle_publish(self, session: MqttSession, topic: str, payload: bytes) -> None:
        if topic != self.request_topic:
            log.warning("MQTT  %s published to %s — ignored (not this printer)",
                        session.client_id, topic)
            return
        try:
            msg = json.loads(payload.decode("utf-8"))
        except Exception:
            return
        if not isinstance(msg, dict):
            return

        if (msg.get("pushing") or {}).get("command") == "pushall":
            self.publish_report()
        if (msg.get("info") or {}).get("command") == "get_version":
            self.broadcast(self.report_topic, json.dumps(self.state.info()).encode())

        cmd = (msg.get("print") or {}).get("command")
        if cmd in ("pause", "resume", "stop"):
            changed = self.state.command(cmd)
            log.warning("MQTT  PRINT COMMAND %-6s from %s -> %s", cmd.upper(),
                        session.client_id,
                        f"job is now {self.state.gcode_state}" if changed else "no change")
            self.publish_report()

        led = (msg.get("system") or {}).get("led_mode")
        if led in ("on", "off"):
            with self.state.lock:
                self.state.light = led
            self.publish_report()


# ─────────────────────────── simulator ───────────────────────────

class BambuPrinterSimulator:
    """Start/stop wrapper, also used in-process by tools/selftest.py."""

    def __init__(self, host: str = "127.0.0.1", serial: str = "01S00SIM0000001",
                 access_code: str = "12345678", fps: float = 2.0,
                 width: int = 1280, height: int = 720, job_minutes: float = 20.0,
                 defect_after: float | None = None, loop_jobs: bool = True,
                 report_interval: float = 1.0):
        self.host, self.serial, self.access_code = host, serial, access_code
        self.fps = max(0.5, min(15.0, fps))
        self.width, self.height = width, height
        self.report_interval = report_interval
        self.state = PrinterState(serial, job_minutes, defect_after, loop_jobs)
        self.stop_event = threading.Event()
        self.hub = FrameHub()
        self._listeners: list[socket.socket] = []
        self.broker: MqttBroker | None = None

    def start(self) -> "BambuPrinterSimulator":
        cert, key = ensure_certificate(
            os.path.join(tempfile.gettempdir(), "printguard-bambu-simulator"))
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)

        cam = _listen(self.host, CAMERA_PORT)
        try:
            mq = _listen(self.host, MQTT_PORT)
        except OSError:
            cam.close()
            raise
        self._listeners = [cam, mq]

        SceneRenderer(self.state, self.hub, self.width, self.height, self.fps,
                      self.stop_event).start()
        CameraServer(cam, ctx, self.access_code, self.hub, self.stop_event).start()
        self.broker = MqttBroker(mq, ctx, self.access_code, self.serial, self.state,
                                 self.stop_event)
        self.broker.start()
        threading.Thread(target=self._report_loop, daemon=True, name="sim-reports").start()
        return self

    def _report_loop(self) -> None:
        last = time.time()
        while not self.stop_event.wait(self.report_interval):
            now = time.time()
            self.state.tick(now - last)
            last = now
            self.broker.publish_report()

    def stop(self) -> None:
        self.stop_event.set()
        for sock in self._listeners:
            try:
                sock.close()
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Bambu Lab printer simulator (LAN mode protocols)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (0.0.0.0 for other machines)")
    ap.add_argument("--serial", default="01S00SIM0000001")
    ap.add_argument("--access-code", default="12345678")
    ap.add_argument("--fps", type=float, default=2.0, help="camera frames per second")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--job-minutes", type=float, default=20.0,
                    help="duration of each simulated print")
    ap.add_argument("--defect-after", type=float, default=None,
                    help="seconds of printing before spaghetti appears in the scene")
    ap.add_argument("--no-loop", action="store_true",
                    help="do not start a new job after one finishes or is stopped")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9]{6,32}", args.serial):
        print("--serial must be 6-32 letters and digits")
        return 2
    if not (0 < len(args.access_code) <= 32) or not args.access_code.isascii():
        print("--access-code must be 1-32 ASCII characters")
        return 2

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    sim = BambuPrinterSimulator(args.host, args.serial, args.access_code, args.fps,
                                args.width, args.height, args.job_minutes,
                                args.defect_after, not args.no_loop)
    try:
        sim.start()
    except OSError as e:
        print(f"\nCannot listen on {args.host}:{CAMERA_PORT}/{MQTT_PORT} — {e}")
        print("Another simulator, or Bambu software, may already be using these ports.")
        return 1

    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print()
    print("=" * 66)
    print("  Bambu Lab printer SIMULATOR  —  for testing without the printer")
    print("=" * 66)
    print(f"  camera  TLS {args.host}:{CAMERA_PORT}    MQTT  TLS {args.host}:{MQTT_PORT}")
    print()
    print("  Enter these in the dashboard (Connect Printer -> Bambu Lab):")
    print(f"      IP address   {shown_host}")
    print(f"      Serial       {args.serial}")
    print(f"      Access code  {args.access_code}")
    print()
    print("  Anything else is rejected exactly as a real printer rejects it.")
    if args.defect_after is not None:
        print(f"  Spaghetti appears in the scene after {args.defect_after:.0f}s of printing.")
    print("  Ctrl+C stops the simulator (the dashboard should report the loss).")
    print("=" * 66)
    print()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nSimulator stopped.")
    finally:
        sim.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
