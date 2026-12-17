"""PrintGuard self-test — run this before wiring the dashboard.

Needs no printer and no MQTT broker. Verifies:

  1  all three models load and infer
  2  method 1's 5 s persistence + YOLOv8 verification state machine (fake clock)
  3  method 2's anti-flicker debounce
  4  method 3's normal-frame confidence and pause latch
  5  the detection payload contract the dashboard renders
  6  the HTTP API and the per-solution feeds while no printer is attached
  7  the printer link against the protocol-level simulator: parameter
     validation, every connection failure mode, live frames into all three
     solutions, auto-pause reaching the printer, loss and automatic reconnect

USAGE
    python tools/selftest.py
    python tools/selftest.py --image path/to/frame.png
    python tools/selftest.py --skip-printer        # sections 1-6 only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

from printguard.config import Config, METHODS
from printguard.detectors.method1_shufflenet_yolo import (
    STAGE_CONFIRMED, STAGE_MONITORING, STAGE_SUSPECT, ShuffleNetYoloDetector,
)
from printguard.detectors.method2_mobilenet_gradcam import MobileNetGradCAMDetector
from printguard.detectors.method3_ssdlite import SSDLiteDetector

PASS, FAIL = "  PASS", "  FAIL"
results: list[tuple[bool, str]] = []


def check(cond: bool, label: str, detail: str = "") -> bool:
    results.append((bool(cond), label))
    print(f"{PASS if cond else FAIL}  {label}" + (f"   [{detail}]" if detail else ""))
    return bool(cond)


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


def wait_until(pred, timeout: float, every: float = 0.2) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if pred():
                return True
        except Exception:
            pass
        time.sleep(every)
    return False


# ── 1. models ────────────────────────────────────────────────────────────

def test_models(cfg, frame):
    section("1. Model loading and inference")
    for cls in (ShuffleNetYoloDetector, MobileNetGradCAMDetector, SSDLiteDetector):
        d = cls(cfg)
        try:
            t0 = time.time()
            d.load()
            load_ms = (time.time() - t0) * 1000
            d.infer(frame)
            t0 = time.time()
            r = d.infer(frame)
            ms = (time.time() - t0) * 1000
            check(0.0 <= r.confidence <= 1.0 and r.method == d.method_id,
                  f"method {d.method_id} — {d.method_name}",
                  f"load {load_ms:.0f} ms, infer {ms:.0f} ms, {r.defect} {r.confidence * 100:.1f}%")
        except Exception as e:
            check(False, f"method {d.method_id} — {cls.__name__}", str(e)[:80])
        finally:
            d.close()


# ── 2. method 1 state machine ────────────────────────────────────────────

class FakeClock:
    """Replaces the method-1 module's time source."""

    def __init__(self, module):
        self.module = module
        self.now = 1_000_000.0

    def __enter__(self):
        holder = self

        class Shim:
            @staticmethod
            def time():
                return holder.now

        self.module.time = Shim
        return self

    def advance(self, seconds: float):
        self.now += seconds

    def __exit__(self, *exc):
        import time as real_time
        self.module.time = real_time


def test_method1_state_machine(cfg, frame):
    section("2. Method 1 — 5 s persistence + YOLO verification layer")
    import printguard.detectors.method1_shufflenet_yolo as m1mod

    d = ShuffleNetYoloDetector(cfg)
    d.load()
    shufflenet_says = {"v": "success"}
    yolo_returns = {"v": []}
    d._embed = lambda f: np.zeros(1, dtype=np.float32)
    d._classify = lambda e: (
        shufflenet_says["v"],
        d.defect_idx if shufflenet_says["v"] == "failure" else 1 - d.defect_idx,
        0.9, 0.5,
    )
    d._run_yolo = lambda f: list(yolo_returns["v"])

    with FakeClock(m1mod) as clock:
        r = d.infer(frame)
        check(r.stage == STAGE_MONITORING and not r.is_defect, "clean frame -> MONITORING", r.stage)

        shufflenet_says["v"] = "failure"
        r = d.infer(frame)
        check(r.stage == STAGE_SUSPECT and not r.should_pause,
              "failure seen -> SUSPECT, no escalation yet", r.stage)

        clock.advance(4.5)
        r = d.infer(frame)
        check(r.stage == STAGE_SUSPECT and not r.should_pause,
              "held 4.5 s -> still SUSPECT (below the 5 s threshold)",
              f"held={r.extra['held_seconds']}s")

        shufflenet_says["v"] = "success"
        r = d.infer(frame)
        check(r.stage == STAGE_MONITORING, "failure clears early -> MONITORING, timer reset", r.stage)

        shufflenet_says["v"] = "failure"
        d.infer(frame)
        clock.advance(5.1)
        yolo_returns["v"] = []
        r = d.infer(frame)
        check(r.stage == STAGE_MONITORING and r.extra.get("verification") == "yolo_rejected"
              and not r.should_pause,
              "5 s reached, YOLO says normal -> REJECTED, back to ShuffleNet",
              r.extra.get("verification", "?"))
        check(d.defect_since is None, "rejected escalation resets the persistence timer")

        shufflenet_says["v"] = "failure"
        d.infer(frame)
        clock.advance(5.1)
        yolo_returns["v"] = [d.make_box(10, 10, 60, 60, "zits", 0.71)]
        r = d.infer(frame)
        check(r.stage == STAGE_CONFIRMED and r.should_pause and r.is_defect,
              "5 s reached, YOLO confirms -> CONFIRMED + pause requested",
              f"{r.defect} {r.confidence * 100:.0f}%")
        check(r.defect == "zits" and r.severity == "MINOR",
              "pause fires for ANY defect type, not just critical ones", f"{r.defect}/{r.severity}")

        shufflenet_says["v"] = "success"
        r = d.infer(frame)
        check(r.stage == STAGE_CONFIRMED and r.is_defect,
              "CONFIRMED latches — a clean frame does not clear the pause", r.stage)

        d.reset()
        r = d.infer(frame)
        check(r.stage == STAGE_MONITORING and not r.is_defect, "operator reset clears the latch", r.stage)
    d.close()


# ── 3. method 2 debounce ─────────────────────────────────────────────────

def test_method2_debounce(cfg):
    section("3. Method 2 — anti-flicker debounce")
    from printguard.detectors.method2_mobilenet_gradcam import StatusFilter

    f = StatusFilter(confirm_count=5, min_hold_time=0.0)
    changed_any = False
    for _ in range(4):
        _, ch = f.update("Spaghetti")
        changed_any |= ch
    check(not changed_any and f.confirmed_label == "Good",
          "4 of 5 frames -> still Good (flicker suppressed)", f.confirmed_label)
    _, ch = f.update("Spaghetti")
    check(ch and f.confirmed_label == "Spaghetti", "5th consecutive frame -> confirmed Spaghetti",
          f.confirmed_label)

    f2 = StatusFilter(confirm_count=3, min_hold_time=0.0)
    for lbl in ("Spaghetti", "Stringing", "Spaghetti", "Stringing"):
        f2.update(lbl)
    check(f2.confirmed_label == "Good", "alternating predictions never reach consensus",
          f2.confirmed_label)


# ── 4. method 3 latch ────────────────────────────────────────────────────

def test_method3_latch(cfg, frame):
    section("4. Method 3 — normal confidence and pause latch")
    from printguard.detectors import method3_ssdlite as m3

    d = SSDLiteDetector(cfg)
    d.load()
    score = {"v": None}          # score of the single fake detection; None = no detections
    d._preprocess = lambda f: (np.zeros((3, 320, 320), np.float32), 1.0, 1.0)

    def fake_run(names, feeds):
        if score["v"] is None:
            return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                    np.zeros((0,), np.int64))
        return (np.array([[10., 10., 60., 60.]], np.float32),
                np.array([score["v"]], np.float32), np.array([1], np.int64))

    d.sess = type("S", (), {"run": staticmethod(fake_run)})()

    r = d.infer(frame)
    check(r.defect == "Normal" and abs(r.confidence - 1.0) < 1e-6,
          "no detections -> Normal at 100%", f"{r.confidence * 100:.1f}%")
    low = round(cfg.detection.m3_conf * 0.4, 4)
    score["v"] = low
    r = d.infer(frame)
    check(r.defect == "Normal" and not r.is_defect and abs(r.confidence - (1.0 - low)) < 1e-3,
          "detection below threshold -> Normal, confidence = 1 - its score",
          f"score {low}, {r.confidence * 100:.1f}%")

    score["v"] = 0.9
    pauses = 0
    for _ in range(m3.CONSECUTIVE_HITS):
        r = d.infer(frame)
        pauses += int(r.should_pause)
    check(pauses == 1 and r.stage == "confirmed",
          f"{m3.CONSECUTIVE_HITS} consecutive hits -> exactly one pause request", f"{pauses} pause(s)")

    score["v"] = None
    extra = sum(int(d.infer(frame).should_pause) for _ in range(10))
    check(extra == 0, "clean frames after a latch do not re-fire the pause", f"{extra} extra")

    d.reset()
    score["v"] = 0.9
    again = sum(int(d.infer(frame).should_pause) for _ in range(m3.CONSECUTIVE_HITS))
    check(again == 1, "after reset the latch can fire once more", f"{again} pause(s)")
    d.close()


# ── 5. payload contract ──────────────────────────────────────────────────

def test_payload_contract(cfg, frame):
    section("5. Dashboard payload contract")
    required = {"method", "method_name", "defect", "confidence", "accuracy_pct", "severity",
                "is_defect", "boxes", "box_count", "inference_ms", "stage"}
    for cls in (ShuffleNetYoloDetector, MobileNetGradCAMDetector, SSDLiteDetector):
        d = cls(cfg)
        d.load()
        payload = d.infer(frame).to_dict()
        missing = required - set(payload)
        check(not missing, f"method {d.method_id} payload has every required field",
              f"missing {missing}" if missing else f"{payload['defect']} {payload['accuracy_pct']}%")
        d.close()


# ── 6. HTTP API without a printer ────────────────────────────────────────

def _serve(app, port: int) -> None:
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    threading.Thread(target=lambda: app.run(host="127.0.0.1", port=port, threaded=True,
                                            debug=False, use_reloader=False),
                     daemon=True).start()


def _request(base: str, method: str, path: str, body=None, headers=None, raw: bool = False):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data=data, method=method,
                  headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urlopen(req, timeout=15) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload or b"{}"))
    except HTTPError as e:
        payload = e.read()
        try:
            return e.code, (payload if raw else json.loads(payload or b"{}"))
        except ValueError:
            return e.code, {}


def test_http(cfg):
    section("6. HTTP API and feeds — no printer attached")
    from urllib.request import urlopen
    from printguard.api import create_app
    from printguard.engine import Engine

    engine = Engine(cfg)
    engine.start()
    _serve(create_app(engine), 8137)
    base = "http://127.0.0.1:8137"
    time.sleep(1.5)

    st, printer = _request(base, "GET", "/api/printer")
    check(st == 200 and printer.get("state") == "disconnected",
          "GET /api/printer starts disconnected", printer.get("state"))
    for path in ("/api/status", "/api/methods", "/api/config", "/healthz"):
        st, _ = _request(base, "GET", path)
        check(st == 200, f"GET {path}", f"HTTP {st}")

    st, det = _request(base, "GET", "/api/detections")
    sols = det.get("solutions", {})
    check(st == 200 and set(sols) == {"1", "2", "3"}
          and all(v["stage"] == "waiting_for_printer" for v in sols.values()),
          "GET /api/detections lists three solutions waiting for a printer")
    st, tel = _request(base, "GET", "/api/telemetry")
    check(tel.get("connected") is False, "telemetry is empty until a printer connects")

    time.sleep(1.0)
    for m in (1, 2, 3):
        with urlopen(f"{base}/video_feed/{m}?size=thumb", timeout=10) as r:
            ctype, chunk = r.headers.get("Content-Type", ""), r.read(40_000)
        check("multipart/x-mixed-replace" in ctype and b"--printguardframe" in chunk,
              f"GET /video_feed/{m} streams MJPEG (a status card — there is no video without a printer)",
              f"{len(chunk)} bytes")
    st, body = _request(base, "GET", "/snapshot/2.jpg", raw=True)
    check(st == 200 and body[:2] == b"\xff\xd8", "GET /snapshot/2.jpg returns a JPEG")
    st, _ = _request(base, "GET", "/video_feed/9")
    check(st == 404, "an unknown solution feed is 404", f"HTTP {st}")

    for m in (2, 3, 1):
        st, _ = _request(base, "POST", "/api/method", {"method": m})
        check(st == 200 and engine.method == m, f"POST /api/method -> {m}", METHODS[m]["name"])
    st, _ = _request(base, "POST", "/api/method", {"method": 42})
    check(st == 400, "POST /api/method rejects an unknown solution", f"HTTP {st}")

    st, body = _request(base, "POST", "/api/printer/connect",
                        {"ip": "http://printer", "serial": "BAD/#", "access_code": ""})
    check(st == 400 and set(body.get("errors", {})) == {"ip", "serial", "access_code"},
          "POST /api/printer/connect validates every field", ", ".join(sorted(body.get("errors", {}))))
    st, body = _request(base, "POST", "/api/control", {"action": "pause"})
    check(body.get("reason") == "not_connected",
          "a pause with no printer is refused, never faked", body.get("reason"))

    cfg.http.api_token = "selftest-token"
    _serve(create_app(engine), 8138)
    time.sleep(1.0)
    guarded = "http://127.0.0.1:8138"
    st, _ = _request(guarded, "POST", "/api/method", {"method": 1})
    check(st == 401, "with an API token configured, a POST without it is rejected", f"HTTP {st}")
    st, _ = _request(guarded, "POST", "/api/method", {"method": 1},
                     headers={"X-PrintGuard-Token": "selftest-token"})
    check(st == 200, "... and accepted with the token", f"HTTP {st}")
    cfg.http.api_token = ""
    return engine


# ── 7. printer link against the simulator ────────────────────────────────

def _start_simulator(cls, **kwargs):
    for _ in range(20):
        try:
            return cls(**kwargs).start()
        except OSError:
            time.sleep(0.5)
    raise OSError("the simulator ports stayed busy")


def test_printer_link(engine, cfg):
    section("7. Printer link — against the protocol-level simulator")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from bambu_simulator import BambuPrinterSimulator
    from printguard.detectors.base import DetectionResult
    from printguard.printer import validate_credentials, verify_printer

    host, serial, code = "127.0.0.2", "01S00SIM0000001", "Sim8765x"
    b = cfg.bambu
    b.network_timeout, b.auth_timeout, b.serial_timeout = 1.5, 5.0, 5.0
    b.camera_timeout, b.session_timeout = 8.0, 15.0
    b.camera_stale_seconds, b.reconnect_interval = 4.0, 2.0

    check(set(validate_credentials("", "", "")) == {"ip", "serial", "access_code"},
          "empty parameters are all rejected")
    check("serial" in validate_credentials("192.168.1.5", "01S00+#", "12345678"),
          "a serial containing MQTT wildcards is rejected")
    check("ip" in validate_credentials("http://192.168.1.5:80", serial, "12345678"),
          "a URL in place of an IP address is rejected")
    check(not validate_credentials("192.168.1.5", serial, "12345678"),
          "well-formed parameters pass validation")

    try:
        sim = _start_simulator(BambuPrinterSimulator, host=host, serial=serial,
                               access_code=code, fps=4, job_minutes=3)
    except OSError as e:
        check(False, "the simulator starts on 127.0.0.2", str(e))
        return
    time.sleep(1.0)

    try:
        t0 = time.time()
        r = verify_printer(host, serial, code, b)
        check(r.ok and all(s["status"] == "ok" for s in r.tracker.snapshot() if s["key"] != "session"),
              "correct parameters pass every check", f"{time.time() - t0:.1f}s, frame {r.frame_size}")
        t0 = time.time()
        r = verify_printer(host, serial, "WrongCode", b)
        check(r.reason == "access_code_rejected", "wrong access code -> access_code_rejected",
              f"{r.reason}, {time.time() - t0:.1f}s")
        t0 = time.time()
        r = verify_printer(host, "01S00WRONG00001", code, b)
        check(r.reason == "serial_mismatch", "wrong serial number -> serial_mismatch",
              f"{r.reason}, {time.time() - t0:.1f}s")
        t0 = time.time()
        r = verify_printer("127.0.0.3", serial, code, b)
        check(r.reason == "unreachable", "nothing at the address -> unreachable",
              f"{r.reason}, {time.time() - t0:.1f}s")

        before = {m: engine.buffers[m].seq for m in engine.buffers}
        res = engine.connect_printer(host, serial, code)
        check(res.get("status") == 202, "the engine accepts the connection request",
              f"HTTP {res.get('status')}")
        wait_until(lambda: engine.link["state"] in ("connected", "failed"), 40)
        if not check(engine.link["state"] == "connected",
                     "the printer is attached only after verification", engine.link["state"]):
            return
        time.sleep(4)
        grown = {m: engine.buffers[m].seq - before[m] for m in engine.buffers}
        check(all(v > 3 for v in grown.values()),
              "all three solution feeds receive processed camera frames", str(grown))
        check(all(engine.results[m] is not None for m in engine.results),
              "all three solutions analyse the live frames")
        tel = engine.session.telemetry()
        check(tel.get("nozzle_temp") is not None and bool(tel.get("state")),
              "telemetry carries the printer's parameters",
              f"{tel.get('state')}, nozzle {tel.get('nozzle_temp')} C")
        blob = json.dumps(engine.printer_state()) + json.dumps(engine.status()) + json.dumps(cfg.to_dict())
        check(code not in blob, "the access code never appears in link state, status or config")

        cfg.safety.dry_run, cfg.safety.auto_pause, cfg.safety.pause_cooldown = False, True, 1.0
        active = engine.method
        det = engine.detectors[active]
        original = det.infer
        fired = {"done": False}

        def forced(frame):
            if fired["done"]:
                return original(frame)
            fired["done"] = True
            return DetectionResult(method=active, method_name=det.method_name, defect="spaghetti",
                                   confidence=0.93, severity="CRITICAL", is_defect=True,
                                   stage="confirmed", should_pause=True,
                                   pause_reason="selftest: forced confirmed defect")

        det.infer = forced
        paused = wait_until(lambda: sim.state.gcode_state == "PAUSE", 10)
        det.infer = original
        check(paused, "a confirmed defect on the ACTIVE solution pauses the printer",
              sim.state.gcode_state)
        engine.resume_print()
        check(wait_until(lambda: sim.state.gcode_state != "PAUSE", 10),
              "resume reaches the printer", sim.state.gcode_state)

        observer = next(m for m in engine.detectors if m != engine.method)
        odet = engine.detectors[observer]
        observer_original = odet.infer
        odet.infer = lambda frame: DetectionResult(
            method=observer, method_name=odet.method_name, defect="spaghetti", confidence=0.93,
            severity="CRITICAL", is_defect=True, stage="confirmed", should_pause=True,
            pause_reason="selftest: observer")
        time.sleep(3)
        odet.infer = observer_original
        check(sim.state.gcode_state != "PAUSE",
              "a solution that is not active cannot pause the printer", sim.state.gcode_state)
        cfg.safety.dry_run = True

        sim.stop()
        check(wait_until(lambda: engine.link["state"] in ("lost", "reconnecting"), 20),
              "losing the printer is detected", engine.link["state"])
        sim = _start_simulator(BambuPrinterSimulator, host=host, serial=serial,
                               access_code=code, fps=4, job_minutes=3)
        check(wait_until(lambda: engine.link["state"] == "connected", 45),
              "the engine reconnects automatically when the printer returns",
              f"{engine.link['state']}, attempt {engine.link['attempt']}")

        out = engine.disconnect_printer()
        check(out["printer"]["state"] == "disconnected" and engine.session is None,
              "disconnect detaches the printer")
    finally:
        cfg.safety.dry_run = True
        try:
            sim.stop()
        except Exception:
            pass


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="test frame; a synthetic one is used otherwise")
    ap.add_argument("--skip-printer", action="store_true", help="skip section 7")
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    try:
        from bambulabs_api.logger import logger as bambu_logger
        bambu_logger.setLevel(logging.CRITICAL)
    except Exception:
        pass

    cfg = Config.load()
    cfg.mqtt.enabled = False
    cfg.safety.dry_run = True
    # never let a configured real printer be auto-connected by a test run
    cfg.bambu.ip = cfg.bambu.serial = cfg.bambu.access_code = ""

    if args.image and os.path.exists(args.image):
        frame = cv2.imread(args.image)
    else:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    print("=" * 66)
    print("  PrintGuard self-test")
    print("=" * 66)
    print(f"  models : {cfg.models_dir}")
    print(f"  frame  : {frame.shape[1]}x{frame.shape[0]}"
          + (f" from {args.image}" if args.image else " (synthetic)"))

    test_models(cfg, frame)
    test_method1_state_machine(cfg, frame)
    test_method2_debounce(cfg)
    test_method3_latch(cfg, frame)
    test_payload_contract(cfg, frame)
    engine = test_http(cfg)
    try:
        if not args.skip_printer:
            test_printer_link(engine, cfg)
    finally:
        engine.shutdown()

    passed = sum(1 for ok, _ in results if ok)
    print("\n" + "=" * 66)
    print(f"  {passed}/{len(results)} checks passed")
    failures = [label for ok, label in results if not ok]
    if failures:
        print("\n  Failures:")
        for label in failures:
            print(f"    - {label}")
    print("=" * 66)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
