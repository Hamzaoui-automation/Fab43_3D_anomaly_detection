"""The orchestrator.

    printer link    POST /api/printer/connect -> staged verification (printer.py)
                    -> live session. Nothing is streamed or analysed until a real
                    printer has passed every check. There is no fallback video
                    source: without a printer every feed shows a status card.

    capture loop    each NEW camera frame -> all three detection solutions ->
                    one annotated feed per solution -> MQTT detection payloads.
                    Only the ACTIVE solution (the dashboard's choice) can pause
                    the printer; the other two run alongside so that every
                    solution can be watched live.

    telemetry loop  printer parameters -> MQTT <base>/telemetry
    watchdog loop   session health -> "lost" -> automatic reconnect, plus the
                    status and printer-state heartbeats
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config, METHODS
from .detectors.base import DetectionResult
from .detectors.method1_shufflenet_yolo import ShuffleNetYoloDetector
from .detectors.method2_mobilenet_gradcam import MobileNetGradCAMDetector
from .detectors.method3_ssdlite import SSDLiteDetector
from .mqtt_publisher import MqttPublisher
from .printer import (HINTS, REASONS, PrinterLinkError, PrinterSession,
                      pending_steps, validate_credentials, verify_printer)
from .stream import FrameBuffer, render_placeholder

log = logging.getLogger("printguard.engine")

DISCONNECTED = "disconnected"
CONNECTING = "connecting"
CONNECTED = "connected"
FAILED = "failed"
LOST = "lost"
RECONNECTING = "reconnecting"

CARD_ACCENT = {                        # BGR accents for the no-video status cards
    DISCONNECTED: (150, 150, 150),
    CONNECTING: (230, 170, 80),
    RECONNECTING: (60, 170, 240),
    FAILED: (70, 70, 230),
    LOST: (60, 140, 240),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.buffers: Dict[int, FrameBuffer] = {m: FrameBuffer(cfg.http.jpeg_quality)
                                                for m in METHODS}
        self.mqtt = MqttPublisher(cfg, on_command=self.handle_command)
        self.mqtt.on_connected = self._republish_retained

        self.detectors = {
            1: ShuffleNetYoloDetector(cfg),
            2: MobileNetGradCAMDetector(cfg),
            3: SSDLiteDetector(cfg),
        }
        self.method = int(cfg.detection.default_method)
        self.results: Dict[int, Optional[DetectionResult]] = {m: None for m in METHODS}

        self.session: Optional[PrinterSession] = None
        self._credentials: Optional[Tuple[str, str, str]] = None   # memory only, never published
        self._link_lock = threading.RLock()
        self.link: Dict[str, Any] = self._blank_link()
        self._connect_thread: Optional[threading.Thread] = None
        self._cancel_connect = threading.Event()
        self._next_reconnect = 0.0

        self._det_lock = threading.Lock()
        self.running = False
        self.monitoring = True
        self._threads: List[threading.Thread] = []
        self._stop = threading.Event()
        self._shut_down = False

        self.last_telemetry: Dict[str, Any] = {}
        self.last_pause: Dict[str, Any] = {}
        self.frame_count = 0
        self.error_count = 0
        self._analysis_ms = deque(maxlen=30)
        self.started_at = 0.0
        self._card_key = None
        self._card_ts = 0.0

    # ── lifecycle ───────────────────────────────────────────────────────

    def start(self) -> None:
        log.info("Starting PrintGuard engine (active solution %d)", self.method)
        self.mqtt.start()

        for mid, det in self.detectors.items():
            t0 = time.time()
            det.load()
            log.info("Loaded solution %d (%s) in %.2fs", mid, det.method_name, time.time() - t0)

        self.running = True
        self.started_at = time.time()
        self._stop.clear()
        for target, name in ((self._loop_capture, "capture"),
                             (self._loop_telemetry, "telemetry"),
                             (self._loop_watchdog, "watchdog")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        self._republish_retained()

        b = self.cfg.bambu
        if b.ip and b.serial and b.access_code:
            log.info("Auto-connecting to %s (serial %s) from configuration", b.ip, b.serial)
            self.connect_printer(b.ip, b.serial, b.access_code)
        else:
            log.info("No printer configured — waiting for the dashboard to connect one")

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        log.info("Shutting down engine ...")
        self.running = False
        self._stop.set()
        self._cancel_connect.set()
        self._detach_session("edge node shutting down")
        for t in self._threads:
            t.join(timeout=3.0)
        for det in self.detectors.values():
            det.close()
        self._update_link(**self._blank_link("The detection edge node is offline."))
        self.mqtt.publish_status(self.status(online=False))
        self.mqtt.stop()
        log.info("Engine stopped")

    # ── printer link ────────────────────────────────────────────────────

    @staticmethod
    def _blank_link(message: str = ("No printer connected. Enter the printer's IP address, "
                                    "serial number and access code in the dashboard.")):
        return {"state": DISCONNECTED, "ip": None, "serial": None, "steps": [],
                "reason": None, "message": message, "hint": None, "errors": None,
                "attempt": 0, "started_at": None, "connected_at": None,
                "firmware": None, "frame_size": None, "updated_at": time.time()}

    def printer_state(self) -> Dict[str, Any]:
        """Link state for the dashboard. Never contains the access code."""
        with self._link_lock:
            state = dict(self.link)
            state["steps"] = [dict(s) for s in self.link.get("steps") or []]
        session = self.session
        state["health"] = (session.health()
                           if session is not None and state["state"] == CONNECTED else None)
        state["timestamp"] = time.time()
        return state

    def _update_link(self, publish: bool = True, **changes) -> None:
        with self._link_lock:
            self.link.update(changes)
            self.link["updated_at"] = time.time()
        if publish:
            self.mqtt.publish_printer(self.printer_state())

    def connect_printer(self, ip: Optional[str], serial: Optional[str],
                        access_code: Optional[str], force: bool = False) -> Dict[str, Any]:
        ip = (ip or "").strip()
        serial = (serial or "").strip()
        access_code = access_code or ""
        errors = validate_credentials(ip, serial, access_code)
        if errors:
            return {"ok": False, "status": 400, "error": "invalid printer parameters",
                    "errors": errors}

        with self._link_lock:
            previous = self._connect_thread
            busy = previous is not None and previous.is_alive()
            if busy and not force:
                return {"ok": False, "status": 409,
                        "error": "a connection attempt is already in progress",
                        "printer": self.printer_state()}
            if (not force and self.link["state"] == CONNECTED
                    and self._credentials == (ip, serial, access_code)):
                return {"ok": True, "status": 200, "already_connected": True,
                        "printer": self.printer_state()}
            self._cancel_connect.set()

        if busy:
            previous.join(timeout=15)
        self._detach_session("replaced by a new connection request")
        self._credentials = None
        self._cancel_connect = threading.Event()

        self._update_link(state=CONNECTING, ip=ip, serial=serial, steps=pending_steps(),
                          reason=None, hint=None, errors=None, attempt=1,
                          message=f"Connecting to {ip} ...", started_at=time.time(),
                          connected_at=None, firmware=None, frame_size=None)
        self._start_connect_worker(ip, serial, access_code, reconnect=False)
        return {"ok": True, "status": 202, "printer": self.printer_state()}

    def disconnect_printer(self, reason: str = "disconnected by the operator") -> Dict[str, Any]:
        with self._link_lock:
            self._cancel_connect.set()
            worker = self._connect_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=15)
        serial = self.link.get("serial")
        self._detach_session(reason)
        self._credentials = None
        with self._det_lock:
            for det in self.detectors.values():
                det.reset()
            self.results = {m: None for m in METHODS}
        self._update_link(**self._blank_link(
            f"Printer {serial} {reason}." if serial else "No printer connected."))
        if serial:
            self.mqtt.publish_event("printer_disconnected", {"serial": serial, "reason": reason})
        return {"ok": True, "printer": self.printer_state()}

    def _start_connect_worker(self, ip: str, serial: str, access_code: str,
                              reconnect: bool) -> None:
        t = threading.Thread(target=self._connect_worker,
                             args=(ip, serial, access_code, self._cancel_connect, reconnect),
                             daemon=True, name="printer-connect")
        self._connect_thread = t
        t.start()

    def _connect_worker(self, ip: str, serial: str, access_code: str,
                        cancel: threading.Event, reconnect: bool) -> None:
        def on_steps(steps):
            if cancel.is_set():
                return
            running = next((s for s in steps if s["status"] == "running"), None)
            self._update_link(steps=steps, message=(f"{running['label']} ..." if running
                                                    else self.link.get("message")))

        result = verify_printer(ip, serial, access_code, self.cfg.bambu, on_steps, cancel)
        if cancel.is_set():
            return
        tracker = result.tracker
        if not result.ok:
            self._connection_failed(result.reason, result.detail,
                                    tracker.snapshot() if tracker else [],
                                    result.errors, reconnect, ip, serial)
            return

        tracker.start("session", "Starting the camera and telemetry session")
        session = PrinterSession(ip, serial, access_code, self.cfg.bambu, self.cfg.safety)
        try:
            session.start(self.cfg.bambu.session_timeout, cancel)
        except PrinterLinkError as e:
            if cancel.is_set():
                return
            tracker.fail("session", e.detail or str(e))
            self._connection_failed(e.reason, e.detail, tracker.snapshot(), None,
                                    reconnect, ip, serial)
            return
        except Exception as e:
            session.close()
            if cancel.is_set():
                return
            log.exception("Printer session failed to start")
            tracker.fail("session", str(e))
            self._connection_failed("session_failed", str(e), tracker.snapshot(), None,
                                    reconnect, ip, serial)
            return
        if cancel.is_set():
            session.close()
            return
        tracker.ok("session", "Camera and telemetry streaming")

        with self._det_lock:
            for det in self.detectors.values():
                det.reset()
            self.results = {m: None for m in METHODS}
        self.session = session
        self._credentials = (ip, serial, access_code)
        self._update_link(state=CONNECTED, steps=tracker.snapshot(), reason=None, hint=None,
                          errors=None, message=f"Connected to printer {serial} at {ip}",
                          connected_at=time.time(), firmware=result.firmware,
                          frame_size=list(result.frame_size) if result.frame_size else None)
        self.mqtt.publish_event("printer_connected", {"ip": ip, "serial": serial,
                                                      "firmware": result.firmware,
                                                      "reconnect": reconnect})
        log.info("Printer %s connected at %s%s", serial, ip, " (reconnected)" if reconnect else "")

    def _connection_failed(self, reason: Optional[str], detail: str, steps: List[Dict[str, Any]],
                           errors: Optional[Dict[str, str]], reconnect: bool,
                           ip: str, serial: str) -> None:
        summary = REASONS.get(reason or "", "The connection failed.")
        if reconnect:
            wait = self.cfg.bambu.reconnect_interval
            self._next_reconnect = time.time() + wait
            self._update_link(state=LOST, steps=steps, reason=reason, hint=HINTS.get(reason),
                              errors=errors,
                              message=(f"Reconnect attempt {self.link.get('attempt', 1)} failed: "
                                       f"{summary} Retrying in {wait:.0f}s."))
        else:
            self._update_link(state=FAILED, steps=steps, reason=reason, hint=HINTS.get(reason),
                              errors=errors, message=f"{summary} {detail}".strip())
        self.mqtt.publish_event("printer_connection_failed", {
            "ip": ip, "serial": serial, "reason": reason, "detail": detail, "reconnect": reconnect,
        })
        log.warning("Printer connection %s: %s — %s", "retry failed" if reconnect else "failed",
                    reason, detail)

    def _detach_session(self, reason: str) -> None:
        session, self.session = self.session, None
        if session is not None:
            log.info("Closing printer session (%s)", reason)
            session.close()

    # ── detection control ───────────────────────────────────────────────

    def set_method(self, method) -> Dict[str, Any]:
        try:
            method = int(method)
        except (TypeError, ValueError):
            return {"ok": False, "error": "'method' must be 1, 2 or 3", "valid": sorted(METHODS)}
        if method not in self.detectors:
            return {"ok": False, "error": f"unknown method {method}", "valid": sorted(METHODS)}

        with self._det_lock:
            if method == self.method:
                return {"ok": True, "method": method, "changed": False,
                        "method_name": METHODS[method]["name"]}
            previous = self.method
            if not self.cfg.detection.run_all_methods:
                # a solution that was not running has no current evidence to keep
                self.detectors[method].reset()
                self.results[method] = None
            self.method = method

        log.info("Active solution %d -> %d (%s)", previous, method, METHODS[method]["name"])
        self.mqtt.publish_event("method_changed", {"from": previous, "to": method,
                                                   "method_name": METHODS[method]["name"],
                                                   "serial": self.link.get("serial")})
        self.mqtt.publish_status(self.status())
        return {"ok": True, "method": method, "changed": True, "previous": previous,
                "method_name": METHODS[method]["name"]}

    def pause_print(self, reason: str = "dashboard request", automatic: bool = False) -> Dict[str, Any]:
        session = self.session
        if session is None:
            return {"sent": False, "reason": "not_connected", "detail": reason}
        result = session.pause(reason, automatic=automatic)
        if result.get("reason") == "cooldown":
            return result
        self.last_pause = {"timestamp": time.time(), "reason": reason, "automatic": automatic,
                           "serial": session.serial, **result}
        self.mqtt.publish_event("printer_paused", self.last_pause)
        return result

    def resume_print(self) -> Dict[str, Any]:
        session = self.session
        if session is None:
            return {"sent": False, "reason": "not_connected"}
        result = session.resume()
        with self._det_lock:
            for det in self.detectors.values():
                det.reset()
        self.mqtt.publish_event("printer_resumed", {"serial": session.serial, **result})
        return result

    def stop_print(self) -> Dict[str, Any]:
        session = self.session
        if session is None:
            return {"sent": False, "reason": "not_connected"}
        result = session.stop()
        self.mqtt.publish_event("printer_stopped", {"serial": session.serial, **result})
        return result

    def reset_detector(self) -> Dict[str, Any]:
        with self._det_lock:
            for det in self.detectors.values():
                det.reset()
        self.mqtt.publish_event("detector_reset", {"serial": self.link.get("serial")})
        return {"ok": True}

    def set_monitoring(self, on: bool) -> Dict[str, Any]:
        self.monitoring = bool(on)
        self.mqtt.publish_event("monitoring_changed", {"monitoring": self.monitoring})
        return {"ok": True, "monitoring": self.monitoring}

    def handle_command(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a dashboard command arriving over MQTT or HTTP."""
        action = str(payload.get("action", "")).lower()
        if action in ("set_method", "method", "select_method"):
            return self.set_method(payload.get("method", self.method))
        if action == "pause":
            return self.pause_print(payload.get("reason", "dashboard request"))
        if action == "resume":
            return self.resume_print()
        if action == "stop":
            return self.stop_print()
        if action == "reset":
            return self.reset_detector()
        if action in ("start", "start_monitoring"):
            return self.set_monitoring(True)
        if action in ("stop_monitoring", "pause_monitoring"):
            return self.set_monitoring(False)
        return {"ok": False, "error": f"unknown action {action!r}",
                "valid": ["set_method", "pause", "resume", "stop", "reset",
                          "start_monitoring", "stop_monitoring"]}

    # ── snapshots ───────────────────────────────────────────────────────

    def status(self, online: bool = True) -> Dict[str, Any]:
        session = self.session
        health = session.health() if session is not None else {}
        frame_age = health.get("frame_age_s")
        link_state = self.link.get("state")
        avg_ms = sum(self._analysis_ms) / len(self._analysis_ms) if self._analysis_ms else 0.0
        return {
            "online": online,
            "running": self.running,
            "monitoring": self.monitoring,
            "method": self.method,
            "method_name": METHODS[self.method]["name"],
            "method_key": METHODS[self.method]["key"],
            "run_all_methods": self.cfg.detection.run_all_methods,
            "printer_state": link_state,
            "printer_connected": link_state == CONNECTED,
            "serial": self.link.get("serial"),
            "ip": self.link.get("ip"),
            "camera_streaming": bool(session is not None and frame_age is not None
                                     and frame_age < 10),
            "fps": health.get("camera_fps", 0.0),
            "camera_fps": health.get("camera_fps", 0.0),
            "frame_age_s": frame_age,
            "frames": self.frame_count,
            "errors": self.error_count,
            "analysis_ms": round(avg_ms, 1),
            "auto_pause": self.cfg.safety.auto_pause and not self.cfg.safety.dry_run,
            "dry_run": self.cfg.safety.dry_run,
            "mqtt_connected": self.mqtt.connected,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0,
            "timestamp": time.time(),
        }

    def _payload_for(self, method: int, result: Optional[DetectionResult],
                     serial: Optional[str]) -> Dict[str, Any]:
        if result is None:
            payload = {"method": method, "method_name": METHODS[method]["name"],
                       "defect": None, "confidence": 0.0, "accuracy_pct": 0.0,
                       "severity": "UNKNOWN", "is_defect": False, "boxes": [], "box_count": 0,
                       "inference_ms": 0.0, "extra": {},
                       "stage": "waiting_for_printer" if self.session is None else "starting"}
        else:
            payload = result.to_dict()
        payload.update(serial=serial, active=(method == self.method), timestamp=time.time())
        return payload

    def detection_payload(self, method: Optional[int] = None) -> Dict[str, Any]:
        m = self.method if method is None else method
        return self._payload_for(m, self.results.get(m), self.link.get("serial"))

    def detections_payload(self) -> Dict[str, Any]:
        return {"active": self.method, "serial": self.link.get("serial"),
                "solutions": {str(m): self.detection_payload(m) for m in METHODS}}

    def _republish_retained(self) -> None:
        try:
            self.mqtt.publish_methods(METHODS)
            self.mqtt.publish_status(self.status())
            self.mqtt.publish_printer(self.printer_state())
        except Exception:
            log.debug("re-publishing retained state failed", exc_info=True)

    # ── loops ───────────────────────────────────────────────────────────

    def _loop_capture(self) -> None:
        while not self._stop.is_set():
            session = self.session
            if session is None:
                self._publish_status_cards()
                self._stop.wait(0.25)
                continue
            try:
                item = session.read_frame()
            except Exception as e:
                self.error_count += 1
                log.debug("Frame read failed: %s", e)
                self._stop.wait(0.2)
                continue
            if item is None:
                self._stop.wait(0.03)
                continue

            frame, _ = item
            self.frame_count += 1
            if not self.monitoring:
                for m in METHODS:
                    self.buffers[m].publish(self._label(frame.copy(), m, "MONITORING PAUSED"))
                continue
            self._analyse(frame, session)

    def _analyse(self, frame: np.ndarray, session: PrinterSession) -> None:
        t0 = time.time()
        pause_reason = None
        run_all = self.cfg.detection.run_all_methods

        with self._det_lock:
            active = self.method
            for m in METHODS:
                if not run_all and m != active:
                    self.buffers[m].publish(self._label(
                        frame.copy(), m, "Select this solution to analyse the feed"))
                    continue
                det = self.detectors[m]
                try:
                    result = det.infer(frame)
                except Exception as e:
                    self.error_count += 1
                    log.exception("Solution %d failed: %s", m, e)
                    continue
                self.results[m] = result

                payload = self._payload_for(m, result, session.serial)
                self.mqtt.publish_detection(payload, result.signature(), method=m)
                if m == active:
                    self.mqtt.publish_detection(payload, result.signature())
                    if result.should_pause:
                        pause_reason = (result.pause_reason
                                        or f"{result.defect} detected by {det.method_name}")
                try:
                    view = det.render(frame, result)
                except Exception:
                    log.debug("Render failed for solution %d", m, exc_info=True)
                    view = frame.copy()
                self.buffers[m].publish(self._label(view, m, None))

        self._analysis_ms.append((time.time() - t0) * 1000.0)
        if pause_reason:
            self.pause_print(pause_reason, automatic=True)

    def _label(self, view: np.ndarray, method: int, notice: Optional[str]) -> np.ndarray:
        """Mark which solution is active — only that one can pause the printer."""
        h, w = view.shape[:2]
        active = method == self.method
        text = notice or ("ACTIVE - controls auto-pause" if active else "OBSERVING")
        scale = max(0.5, 0.75 * w / 1920)
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
        x0, y0 = w - tw - 30, h - 22
        color = (60, 150, 60) if active and not notice else (80, 80, 80)
        cv2.rectangle(view, (x0 - 12, y0 - th - 12), (w - 16, y0 + 10), color, -1)
        cv2.putText(view, text, (x0, y0), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
        return view

    def _publish_status_cards(self) -> None:
        link = self.link
        state = link.get("state", DISCONNECTED)
        if state == CONNECTED:
            return
        if state in (CONNECTING, RECONNECTING):
            title = "Connecting to printer" if state == CONNECTING else "Reconnecting to printer"
            subtitle = link.get("message") or ""
        elif state == FAILED:
            title, subtitle = "Printer connection failed", REASONS.get(link.get("reason") or "", "")
        elif state == LOST:
            title, subtitle = "Printer connection lost", link.get("message") or ""
        else:
            title, subtitle = "No printer connected", "Connect a Bambu Lab printer from the dashboard"

        key = (state, title, subtitle, self.method)
        now = time.time()
        if key == self._card_key and now - self._card_ts < 3.0:
            return
        self._card_key, self._card_ts = key, now
        accent = CARD_ACCENT.get(state, (150, 150, 150))
        for m, meta in METHODS.items():
            self.buffers[m].publish(render_placeholder(
                title, subtitle, f"Solution {m} - {meta['name']}", accent))

    def _loop_telemetry(self) -> None:
        interval = max(0.25, float(self.cfg.mqtt.telemetry_interval))
        while not self._stop.wait(interval):
            session = self.session
            if session is None:
                continue
            try:
                data = session.telemetry()
            except Exception as e:
                log.debug("Telemetry read failed: %s", e)
                continue
            self.last_telemetry = data
            self.mqtt.publish_telemetry(data)

    def _loop_watchdog(self) -> None:
        last_beat = 0.0
        while not self._stop.wait(1.0):
            try:
                self._check_session()
                self._maybe_reconnect()
                if time.time() - last_beat >= 5.0:
                    last_beat = time.time()
                    self.mqtt.publish_status(self.status())
                    self.mqtt.publish_printer(self.printer_state())
            except Exception:
                log.exception("Watchdog iteration failed")

    def _check_session(self) -> None:
        session = self.session
        if session is None or self.link.get("state") != CONNECTED:
            return
        healthy, why = session.check_health(self.cfg.bambu.camera_stale_seconds)
        if healthy:
            return
        log.warning("Printer %s connection lost: %s", session.serial, why)
        self._detach_session(why)
        auto = self.cfg.bambu.auto_reconnect and self._credentials is not None
        self._next_reconnect = time.time() + min(5.0, self.cfg.bambu.reconnect_interval)
        self._update_link(state=LOST, reason="connection_lost", hint=HINTS["connection_lost"],
                          message=f"Connection lost: {why}."
                                  + (" Reconnecting automatically ..." if auto else ""))
        self.mqtt.publish_event("printer_connection_lost", {
            "serial": session.serial, "ip": session.ip, "reason": why, "auto_reconnect": auto,
        })

    def _maybe_reconnect(self) -> None:
        if self.link.get("state") != LOST or not self.cfg.bambu.auto_reconnect:
            return
        creds = self._credentials
        worker = self._connect_thread
        if creds is None or (worker is not None and worker.is_alive()):
            return
        if time.time() < self._next_reconnect:
            return
        ip, serial, access_code = creds
        attempt = int(self.link.get("attempt") or 0) + 1
        self._cancel_connect = threading.Event()
        self._update_link(state=RECONNECTING, steps=pending_steps(), attempt=attempt,
                          message=f"Reconnecting to {ip} (attempt {attempt}) ...")
        self._start_connect_worker(ip, serial, access_code, reconnect=True)
