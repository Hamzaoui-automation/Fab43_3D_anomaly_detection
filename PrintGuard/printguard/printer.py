"""Bambu Lab printer link: parameter validation, staged connection
verification, and the live session (frames, telemetry, safety commands).

A printer is attached only after every step passes, in order:

    validate  the parameters are well-formed. The serial number becomes part
              of an MQTT topic, so a stray '/', '+' or '#' is rejected here
              instead of subscribing to the wrong topic, or to everything.
    network   TCP 6000 (camera) and 8883 (MQTT) answer.
    auth      the printer's MQTT broker accepts user 'bblp' + the access code.
    serial    a status report arrives on device/<serial>/report. A wrong serial
              authenticates perfectly well and then simply receives nothing,
              which is exactly what this step catches.
    camera    the camera authenticates and delivers one complete JPEG.
    session   the long-lived bambulabs_api session streams frames and reports.

Every failure maps to a reason code with an actionable hint for the dashboard.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
import ssl
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import paho.mqtt.client as mqtt

from .camera import FrameReader

log = logging.getLogger("printguard.printer")

CAMERA_PORT = 6000
MQTT_PORT = 8883
USERNAME = "bblp"

SERIAL_RE = re.compile(r"^[A-Za-z0-9]{6,32}$")
HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))*$"
)

REASONS = {
    "invalid_input":        "Some printer parameters are invalid.",
    "unreachable":          "The printer did not answer on the network.",
    "access_code_rejected": "The printer rejected the access code.",
    "mqtt_failed":          "Could not open the printer's MQTT channel.",
    "serial_mismatch":      "Logged in, but no reports arrived for this serial number.",
    "camera_rejected":      "The camera rejected the access code.",
    "camera_not_streaming": "The camera accepted the connection but sent no image.",
    "session_failed":       "The live session could not be started.",
    "connection_lost":      "The connection to the printer was lost.",
    "cancelled":            "The connection attempt was cancelled.",
}

HINTS = {
    "invalid_input": "Correct the highlighted fields and try again.",
    "unreachable": ("Check the printer is on and on the same network as the edge device. "
                    "Its IP is shown on the printer under Settings > WLAN, and DHCP can "
                    "change it after a reboot."),
    "access_code_rejected": ("Use the code shown on the printer under Settings > General > "
                             "LAN Only Mode. It changes whenever LAN mode is switched off and on."),
    "mqtt_failed": "Make sure LAN Only Mode is enabled on the printer, then try again.",
    "serial_mismatch": ("Check the serial number on the printer (Settings > Device) or in "
                        "Bambu Studio. It must belong to the printer at this IP address."),
    "camera_rejected": "Re-check the access code on the printer screen.",
    "camera_not_streaming": ("Enable LAN-mode liveview on the printer and close Bambu Studio or "
                             "Bambu Handy camera views, which can hold the stream."),
    "session_failed": "Try again. If it keeps failing, power-cycle the printer.",
    "connection_lost": "Check that the printer is still powered on and on the network.",
}

STEP_DEFS = [
    ("validate", "Check parameters"),
    ("network",  "Reach the printer"),
    ("auth",     "Authenticate with the access code"),
    ("serial",   "Match the serial number"),
    ("camera",   "Receive a camera frame"),
    ("session",  "Start the live session"),
]

SPEED_LEVELS = {1: "Silent", 2: "Standard", 3: "Sport", 4: "Ludicrous"}


class PrinterLinkError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or REASONS.get(reason, reason))
        self.reason = reason
        self.detail = detail


# ─────────────────────────── validation ───────────────────────────

def validate_credentials(ip: Optional[str], serial: Optional[str],
                         access_code: Optional[str]) -> Dict[str, str]:
    """Field -> message for every problem; empty when all three are usable."""
    errors: Dict[str, str] = {}
    ip = (ip or "").strip()
    serial = (serial or "").strip()
    code = access_code or ""

    if not ip:
        errors["ip"] = "IP address is required."
    else:
        try:
            ipaddress.ip_address(ip)
        except ValueError:
            if "://" in ip or "/" in ip or ":" in ip:
                errors["ip"] = "Enter only the address (e.g. 192.168.1.42), without http:// or a port."
            elif not HOSTNAME_RE.match(ip):
                errors["ip"] = "Not a valid IP address or hostname."

    if not serial:
        errors["serial"] = "Serial number is required."
    elif not SERIAL_RE.match(serial):
        errors["serial"] = "A serial number is 6-32 letters and digits, with no spaces or symbols."

    if not code:
        errors["access_code"] = "Access code is required."
    elif len(code) > 32:
        errors["access_code"] = "Access code is too long (32 characters maximum)."
    elif not all(32 < ord(c) < 127 for c in code):
        errors["access_code"] = "Access code contains unsupported characters."

    return errors


# ─────────────────────────── step tracking ───────────────────────────

def pending_steps() -> List[Dict[str, Any]]:
    return [{"key": k, "label": label, "status": "pending", "detail": "", "ms": None}
            for k, label in STEP_DEFS]


class StepTracker:
    """Ordered step list, pushed to a callback on every change for live progress."""

    def __init__(self, on_update: Optional[Callable[[List[Dict[str, Any]]], None]] = None):
        self.steps = pending_steps()
        self._on_update = on_update
        self._t0: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _elapsed(self, key: str) -> Optional[int]:
        t0 = self._t0.get(key)
        return int((time.time() - t0) * 1000) if t0 else None

    def _set(self, key: str, **changes) -> None:
        with self._lock:
            for s in self.steps:
                if s["key"] == key:
                    s.update(changes)
                    break
        self._emit()

    def start(self, key: str, detail: str = "") -> None:
        self._t0[key] = time.time()
        self._set(key, status="running", detail=detail)

    def ok(self, key: str, detail: str = "") -> None:
        self._set(key, status="ok", detail=detail, ms=self._elapsed(key))

    def fail(self, key: str, detail: str = "") -> None:
        with self._lock:
            reached = False
            for s in self.steps:
                if s["key"] == key:
                    s.update(status="failed", detail=detail, ms=self._elapsed(key))
                    reached = True
                elif reached and s["status"] == "pending":
                    s["status"] = "skipped"
        self._emit()

    def failed_detail(self) -> str:
        with self._lock:
            return next((s["detail"] for s in self.steps if s["status"] == "failed"), "")

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self.steps]

    def _emit(self) -> None:
        if self._on_update is not None:
            try:
                self._on_update(self.snapshot())
            except Exception:
                log.debug("step update callback failed", exc_info=True)


@dataclass
class VerifyResult:
    ok: bool
    reason: Optional[str] = None
    detail: str = ""
    errors: Optional[Dict[str, str]] = None
    report: Dict[str, Any] = field(default_factory=dict)
    firmware: Optional[str] = None
    frame_size: Optional[Tuple[int, int]] = None
    tracker: Optional[StepTracker] = None


# ─────────────────────────── probes ───────────────────────────

def _tcp_probe(host: str, port: int, timeout: float) -> Tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, ""
    except socket.gaierror as e:
        return False, f"name lookup failed ({e})"
    except (TimeoutError, socket.timeout):
        return False, "timed out"
    except ConnectionRefusedError:
        return False, "connection refused"
    except OSError as e:
        return False, str(e)


def _insecure_tls_client() -> ssl.SSLContext:
    """Bambu printers use self-signed certificates; every client skips verification."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _merge(into: Dict[str, Any], doc: Dict[str, Any]) -> None:
    for k, v in doc.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            into[k].update(v)
        else:
            into[k] = v


def firmware_from_report(report: Optional[Dict[str, Any]]) -> Optional[str]:
    modules = ((report or {}).get("info") or {}).get("module") or []
    for m in modules:
        if isinstance(m, dict) and m.get("name") == "ota":
            return m.get("sw_ver")
    return None


def _probe_mqtt(ip: str, serial: str, access_code: str, cfg, tracker: StepTracker,
                cancel: threading.Event) -> Tuple[Optional[str], Dict[str, Any]]:
    connack = threading.Event()
    got_report = threading.Event()
    closed = threading.Event()
    box: Dict[str, Any] = {"rc": None, "report": {}}
    report_topic = f"device/{serial}/report"

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                         client_id=f"printguard-verify-{uuid.uuid4().hex[:10]}",
                         protocol=mqtt.MQTTv311)
    client.username_pw_set(USERNAME, access_code)
    client.tls_set_context(_insecure_tls_client())
    client.connect_timeout = cfg.network_timeout
    client.reconnect_delay_set(min_delay=60, max_delay=120)   # never hammer the printer

    def on_connect(c, userdata, flags, rc, properties=None):
        box["rc"] = rc
        connack.set()
        if not rc.is_failure:
            c.subscribe(report_topic)
            c.publish(f"device/{serial}/request", json.dumps({
                "pushing": {"command": "pushall"},
                "info": {"command": "get_version"},
            }))

    def on_message(c, userdata, msg):
        try:
            doc = json.loads(msg.payload.decode("utf-8", "replace"))
        except Exception:
            doc = None
        if isinstance(doc, dict):
            _merge(box["report"], doc)
        got_report.set()

    def on_disconnect(c, userdata, flags, rc, properties=None):
        closed.set()

    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect

    tracker.start("auth", f"Opening an encrypted MQTT session on port {MQTT_PORT} as '{USERNAME}'")
    try:
        client.connect(ip, MQTT_PORT, keepalive=30)
    except ssl.SSLError as e:
        tracker.fail("auth", f"TLS handshake failed: {e}")
        return "mqtt_failed", {}
    except OSError as e:
        tracker.fail("auth", f"Could not open the MQTT connection: {e}")
        return "mqtt_failed", {}

    client.loop_start()
    try:
        deadline = time.time() + cfg.auth_timeout
        while not (connack.is_set() or closed.is_set()) and time.time() < deadline:
            if cancel.is_set():
                return "cancelled", {}
            time.sleep(0.05)

        rc = box["rc"]
        if rc is not None and rc.is_failure:
            if rc.value in (4, 5, 134, 135):
                tracker.fail("auth", f"The printer answered '{rc}' — the access code is wrong")
                return "access_code_rejected", {}
            tracker.fail("auth", f"The printer refused the session: {rc}")
            return "mqtt_failed", {}
        if rc is None:
            if closed.is_set():
                tracker.fail("auth", "The printer closed the connection without accepting the "
                                     "login — usually a wrong access code")
                return "access_code_rejected", {}
            tracker.fail("auth", f"No answer from the printer's MQTT broker within "
                                 f"{cfg.auth_timeout:.0f}s")
            return "mqtt_failed", {}
        tracker.ok("auth", "Access code accepted")

        tracker.start("serial", f"Waiting for a status report on {report_topic}")
        deadline = time.time() + cfg.serial_timeout
        while not got_report.is_set() and time.time() < deadline:
            if cancel.is_set():
                return "cancelled", {}
            if closed.is_set():
                break
            time.sleep(0.05)
        if not got_report.is_set():
            why = ("the printer closed the session" if closed.is_set()
                   else f"nothing within {cfg.serial_timeout:.0f}s")
            tracker.fail("serial", f"No report for serial {serial} — {why}")
            return "serial_mismatch", {}

        # A get_version answer can arrive first; give the status report a moment.
        settle = time.time() + 2.0
        while "print" not in box["report"] and time.time() < settle and not cancel.is_set():
            time.sleep(0.05)
        state = (box["report"].get("print") or {}).get("gcode_state")
        tracker.ok("serial", "Status reports received" + (f" — printer is {state}" if state else ""))
        return None, box["report"]
    finally:
        try:
            client.disconnect()
        except Exception:
            pass
        client.loop_stop()


def _probe_camera(ip: str, access_code: str, cfg, tracker: StepTracker,
                  cancel: threading.Event) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    tracker.start("camera", f"Logging in to the camera on port {CAMERA_PORT}")
    auth = (struct.pack("<IIII", 0x40, 0x3000, 0, 0)
            + USERNAME.encode("ascii").ljust(32, b"\0")
            + access_code.encode("ascii").ljust(32, b"\0"))
    try:
        with socket.create_connection((ip, CAMERA_PORT), timeout=cfg.network_timeout) as raw:
            with _insecure_tls_client().wrap_socket(raw, server_hostname=ip) as tls:
                tls.sendall(auth)
                tls.settimeout(1.0)
                buf = bytearray()
                received = False
                deadline = time.time() + cfg.camera_timeout
                while time.time() < deadline:
                    if cancel.is_set():
                        return "cancelled", None
                    try:
                        chunk = tls.recv(65536)
                    except (TimeoutError, socket.timeout, ssl.SSLWantReadError):
                        continue
                    except (ssl.SSLEOFError, ConnectionResetError, ConnectionAbortedError):
                        chunk = b""
                    if not chunk:
                        if received:
                            tracker.fail("camera", "The camera closed the stream before a "
                                                   "complete image arrived")
                            return "camera_not_streaming", None
                        tracker.fail("camera", "The camera closed the connection right after "
                                               "login — the access code was not accepted")
                        return "camera_rejected", None
                    received = True
                    buf += chunk
                    # Parse from a buffer instead of trusting read boundaries: each
                    # frame is a 16-byte header (size in bytes 0-2) plus one JPEG.
                    while len(buf) >= 16:
                        size = int.from_bytes(buf[0:3], "little")
                        if not 0 < size < 20_000_000:
                            tracker.fail("camera", "The camera sent data in an unexpected format")
                            return "camera_not_streaming", None
                        if len(buf) < 16 + size:
                            break
                        jpeg = bytes(buf[16:16 + size])
                        del buf[:16 + size]
                        if jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9":
                            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                            if img is not None:
                                wh = (int(img.shape[1]), int(img.shape[0]))
                                tracker.ok("camera", f"{wh[0]}x{wh[1]} image received "
                                                     f"({len(jpeg) // 1024} KB)")
                                return None, wh
                tracker.fail("camera", f"Logged in, but no image arrived within "
                                       f"{cfg.camera_timeout:.0f}s")
                return "camera_not_streaming", None
    except ssl.SSLError as e:
        tracker.fail("camera", f"TLS handshake with the camera failed: {e}")
        return "camera_not_streaming", None
    except OSError as e:
        tracker.fail("camera", f"The camera port stopped answering: {e}")
        return "unreachable", None


def verify_printer(ip: str, serial: str, access_code: str, cfg,
                   on_update: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
                   cancel: Optional[threading.Event] = None) -> VerifyResult:
    """Run every connection step against the printer; stop at the first failure."""
    cancel = cancel or threading.Event()
    tracker = StepTracker(on_update)
    ip = (ip or "").strip()
    serial = (serial or "").strip()
    access_code = access_code or ""

    tracker.start("validate")
    errors = validate_credentials(ip, serial, access_code)
    if errors:
        detail = " ".join(errors.values())
        tracker.fail("validate", detail)
        return VerifyResult(False, "invalid_input", detail, errors=errors, tracker=tracker)
    tracker.ok("validate", f"{ip} · serial {serial}")

    tracker.start("network", f"Probing {ip} on ports {CAMERA_PORT} and {MQTT_PORT}")
    cam_ok, cam_err = _tcp_probe(ip, CAMERA_PORT, cfg.network_timeout)
    if cancel.is_set():
        return VerifyResult(False, "cancelled", tracker=tracker)
    mq_ok, mq_err = _tcp_probe(ip, MQTT_PORT, cfg.network_timeout)
    if not (cam_ok and mq_ok):
        parts = []
        if not cam_ok:
            parts.append(f"camera port {CAMERA_PORT} {cam_err}")
        if not mq_ok:
            parts.append(f"MQTT port {MQTT_PORT} {mq_err}")
        detail = f"No answer from {ip}: " + "; ".join(parts)
        tracker.fail("network", detail)
        return VerifyResult(False, "unreachable", detail, tracker=tracker)
    tracker.ok("network", "Camera and MQTT ports are open")

    reason, report = _probe_mqtt(ip, serial, access_code, cfg, tracker, cancel)
    if reason:
        return VerifyResult(False, reason, tracker.failed_detail(), tracker=tracker)

    reason, frame_size = _probe_camera(ip, access_code, cfg, tracker, cancel)
    if reason:
        return VerifyResult(False, reason, tracker.failed_detail(), tracker=tracker)

    return VerifyResult(True, report=report, firmware=firmware_from_report(report),
                        frame_size=frame_size, tracker=tracker)


# ─────────────────────────── telemetry ───────────────────────────

def _num(value: Any, cast=float):
    if value is None or value == "":
        return None
    try:
        return int(float(value)) if cast is int else float(value)
    except (TypeError, ValueError):
        return None


def _fan_pct(value: Any) -> Optional[int]:
    level = _num(value, int)            # the printer reports fans as "0".."15"
    if level is None:
        return None
    return int(round(max(0, min(15, level)) / 15 * 100))


def _stage_name(value: Optional[int]) -> Optional[str]:
    if value is None:
        return None
    try:
        from bambulabs_api.states_info import PrintStatus
        return PrintStatus(int(value)).name.replace("_", " ").title()
    except Exception:
        return None


def build_telemetry(dump: Optional[Dict[str, Any]], serial: str,
                    health: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Printer parameters for <base>/telemetry, from the printer's raw report."""
    p = (dump or {}).get("print") or {}
    health = health or {}
    lights = p.get("lights_report") or []
    chamber_light = next((l.get("mode") for l in lights
                          if isinstance(l, dict) and l.get("node") == "chamber_light"), None)
    speed = _num(p.get("spd_lvl"), int)
    stage = _num(p.get("stg_cur"), int)

    return {
        "timestamp": time.time(),
        "serial": serial,
        "connected": True,
        "state": p.get("gcode_state"),
        "stage": stage,
        "stage_name": _stage_name(stage),
        "nozzle_temp": _num(p.get("nozzle_temper")),
        "nozzle_target": _num(p.get("nozzle_target_temper")),
        "bed_temp": _num(p.get("bed_temper")),
        "bed_target": _num(p.get("bed_target_temper")),
        "chamber_temp": _num(p.get("chamber_temper")),
        "progress": _num(p.get("mc_percent"), int),
        "remaining_min": _num(p.get("mc_remaining_time"), int),
        "current_layer": _num(p.get("layer_num"), int),
        "total_layers": _num(p.get("total_layer_num"), int),
        "speed_level": speed,
        "speed_level_name": SPEED_LEVELS.get(speed),
        "speed_percent": _num(p.get("spd_mag"), int),
        "fan_part_cooling_pct": _fan_pct(p.get("cooling_fan_speed")),
        "fan_aux_pct": _fan_pct(p.get("big_fan1_speed")),
        "fan_chamber_pct": _fan_pct(p.get("big_fan2_speed")),
        "fan_heatbreak_pct": _fan_pct(p.get("heatbreak_fan_speed")),
        "file_name": p.get("gcode_file") or None,
        "task_name": p.get("subtask_name") or None,
        "print_type": p.get("print_type") or None,
        "print_error": _num(p.get("print_error"), int),
        "wifi_signal": p.get("wifi_signal") or None,
        "nozzle_diameter": _num(p.get("nozzle_diameter")),
        "nozzle_type": p.get("nozzle_type") or None,
        "chamber_light": chamber_light,
        "sdcard": p.get("sdcard"),
        "firmware": firmware_from_report(dump),
        "report_age_s": health.get("report_age_s"),
        "camera_fps": health.get("camera_fps"),
        "frame_age_s": health.get("frame_age_s"),
    }


# ─────────────────────────── live session ───────────────────────────

def _quiet_disconnect(handle) -> None:
    try:
        # bambulabs_api's disconnect() only stops paho's loop; close the MQTT
        # socket too, or it lingers until keepalive expiry on the printer.
        handle.mqtt_client._client.disconnect()
    except Exception:
        pass
    try:
        handle.disconnect()
    except Exception:
        pass


class PrinterSession:
    """The attached printer: frames, telemetry and safety commands."""

    def __init__(self, ip: str, serial: str, access_code: str, bambu_cfg, safety_cfg):
        self.ip, self.serial, self.access_code = ip, serial, access_code
        self.cfg = bambu_cfg
        self.safety = safety_cfg
        self.handle = None
        self.reader: Optional[FrameReader] = None
        self.started_at = 0.0
        self._last_report = 0.0
        self._mqtt_down_since: Optional[float] = None
        self.last_pause_ts = 0.0
        self.paused_by_us = False
        self._cmd_lock = threading.Lock()
        self.closed = False

    # lifecycle ---------------------------------------------------------

    def start(self, timeout: float, cancel: Optional[threading.Event] = None) -> None:
        import bambulabs_api as bl

        self.handle = bl.Printer(self.ip, self.access_code, self.serial)
        try:
            self.handle.mqtt_client.on_message_handler = self._on_report
        except Exception:
            pass
        self.handle.connect()
        self.reader = FrameReader(self.handle)

        deadline = time.time() + timeout
        have_frame = have_report = False
        while time.time() < deadline:
            if cancel is not None and cancel.is_set():
                self.close()
                raise PrinterLinkError("cancelled")
            have_frame = have_frame or self.reader.available()
            have_report = have_report or self._mqtt_ready()
            if have_frame and have_report:
                self.started_at = time.time()
                self.reader.last_frame_time = self.started_at
                return
            time.sleep(0.1)

        missing = [name for name, ok in (("camera frame", have_frame),
                                         ("status report", have_report)) if not ok]
        self.close()
        raise PrinterLinkError("session_failed",
                               f"No {' or '.join(missing)} within {timeout:.0f}s")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        handle, self.handle, self.reader = self.handle, None, None
        if handle is None:
            return
        # The camera thread can sit in a 5 s back-off sleep; never stall the engine on it.
        worker = threading.Thread(target=_quiet_disconnect, args=(handle,), daemon=True,
                                  name="printer-close")
        worker.start()
        worker.join(timeout=3.0)

    # state -------------------------------------------------------------

    def _on_report(self, *args) -> None:
        self._last_report = time.time()

    def _mqtt_ready(self) -> bool:
        handle = self.handle
        try:
            return bool(handle and handle.mqtt_client_ready())
        except Exception:
            return False

    def _mqtt_connected(self) -> bool:
        handle = self.handle
        try:
            return bool(handle and handle.mqtt_client_connected())
        except Exception:
            return False

    def read_frame(self):
        reader = self.reader
        return reader.read_new() if reader is not None else None

    def health(self) -> Dict[str, Any]:
        reader = self.reader
        age = reader.frame_age if reader is not None else float("inf")
        return {
            "camera_fps": round(reader.fps, 2) if reader is not None else 0.0,
            "frame_age_s": None if age == float("inf") else round(age, 2),
            "frame_size": list(reader.last_size) if reader is not None and reader.last_size else None,
            "mqtt_connected": self._mqtt_connected(),
            "report_age_s": round(time.time() - self._last_report, 1) if self._last_report else None,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
        }

    def check_health(self, stale_seconds: float) -> Tuple[bool, str]:
        reader = self.reader
        age = reader.frame_age if reader is not None else float("inf")
        if age > stale_seconds:
            if age == float("inf"):
                return False, "the camera is not delivering frames"
            return False, f"no camera frame for {age:.0f}s"
        now = time.time()
        if self._mqtt_connected():
            self._mqtt_down_since = None
        elif self._mqtt_down_since is None:
            self._mqtt_down_since = now
        elif now - self._mqtt_down_since > stale_seconds:
            return False, f"the MQTT channel has been down for {now - self._mqtt_down_since:.0f}s"
        return True, ""

    def telemetry(self) -> Dict[str, Any]:
        handle = self.handle
        try:
            dump = handle.mqtt_dump() if handle is not None else {}
        except Exception:
            dump = {}
        return build_telemetry(dump, self.serial, self.health())

    # safety commands ----------------------------------------------------

    def pause(self, reason: str, automatic: bool = False) -> Dict[str, Any]:
        """Pause the print.

        dry-run blocks every command. auto_pause=False and the re-issue
        cooldown only apply to AUTOMATIC pauses — an operator's button press
        is never silently swallowed.
        """
        now = time.time()
        with self._cmd_lock:
            if (automatic and self.paused_by_us
                    and now - self.last_pause_ts < self.safety.pause_cooldown):
                return {"sent": False, "reason": "cooldown", "detail": reason}
            if self.safety.dry_run:
                if automatic:
                    self.last_pause_ts, self.paused_by_us = now, True
                log.warning("[DRY-RUN] would pause printer %s — %s", self.serial, reason)
                return {"sent": False, "reason": "dry_run", "detail": reason}
            if automatic and not self.safety.auto_pause:
                self.last_pause_ts, self.paused_by_us = now, True
                log.warning("Auto-pause disabled — not pausing %s (%s)", self.serial, reason)
                return {"sent": False, "reason": "auto_pause_disabled", "detail": reason}
            try:
                ack = bool(self.handle.pause_print())
            except Exception as e:
                log.error("Pause command failed: %s", e)
                return {"sent": False, "reason": str(e), "detail": reason}
            self.last_pause_ts, self.paused_by_us = now, True
            log.warning("PRINTER PAUSED (%s) — %s", "automatic" if automatic else "operator", reason)
            return {"sent": True, "ack": ack, "detail": reason}

    def resume(self) -> Dict[str, Any]:
        with self._cmd_lock:
            self.paused_by_us = False
            if self.safety.dry_run:
                return {"sent": False, "reason": "dry_run"}
            try:
                ack = bool(self.handle.resume_print())
                log.info("Print resumed (ack=%s)", ack)
                return {"sent": True, "ack": ack}
            except Exception as e:
                log.error("Resume failed: %s", e)
                return {"sent": False, "reason": str(e)}

    def stop(self) -> Dict[str, Any]:
        with self._cmd_lock:
            if self.safety.dry_run:
                return {"sent": False, "reason": "dry_run"}
            try:
                ack = bool(self.handle.stop_print())
                log.warning("Print STOPPED")
                return {"sent": True, "ack": ack}
            except Exception as e:
                log.error("Stop failed: %s", e)
                return {"sent": False, "reason": str(e)}
