"""HTTP API and MJPEG feeds for the dashboard.

PRINTER LINK
    POST /api/printer/connect      {"ip", "serial", "access_code"}   -> 202, checks run
    GET  /api/printer              link state: step-by-step progress, failure reason, health
    POST /api/printer/disconnect

VIDEO   (real camera frames only once a printer is connected; a status card before)
    GET  /video_feed               MJPEG of the ACTIVE solution
    GET  /video_feed/<1|2|3>       MJPEG of one solution          ?size=thumb -> 640 px
    GET  /snapshot.jpg             /snapshot/<1|2|3>.jpg

STATE
    GET  /api/status   /api/methods   /api/detection[?method=N]   /api/detections
    GET  /api/telemetry   /api/config   /healthz

CONTROL
    POST /api/method   {"method": 1|2|3}
    POST /api/control  {"action": "pause|resume|stop|reset|start_monitoring|stop_monitoring"}

When http.api_token is configured every POST must carry it, as the
X-PrintGuard-Token header or "Authorization: Bearer <token>".
"""

from __future__ import annotations

import hmac
import logging
from functools import wraps

from flask import Flask, Response, jsonify, request

from .config import METHODS
from .stream import BOUNDARY, mjpeg_generator

log = logging.getLogger("printguard.api")

STREAM_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Connection": "close",
}


def create_app(engine) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    try:
        from flask_cors import CORS
        CORS(app, resources={r"/*": {"origins": engine.cfg.http.cors_origins}})
    except ImportError:
        log.warning("flask-cors not installed — the dashboard must be same-origin")

    token = engine.cfg.http.api_token or ""

    def protected(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if token:
                supplied = request.headers.get("X-PrintGuard-Token", "")
                auth = request.headers.get("Authorization", "")
                if not supplied and auth.lower().startswith("bearer "):
                    supplied = auth[7:].strip()
                if not hmac.compare_digest(supplied.encode(), token.encode()):
                    return jsonify({"ok": False,
                                    "error": "missing or invalid PrintGuard API token"}), 401
            return fn(*args, **kwargs)
        return wrapper

    def size_arg() -> str:
        return "thumb" if request.args.get("size") == "thumb" else "full"

    def stream(get_buffer):
        return Response(
            mjpeg_generator(get_buffer, engine.cfg.http.stream_fps_cap, size_arg()),
            mimetype=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
            headers=STREAM_HEADERS,
        )

    def unknown_solution(method):
        return jsonify({"error": f"unknown solution {method}", "valid": sorted(METHODS)}), 404

    # ── video ───────────────────────────────────────────────────────────

    @app.route("/video_feed")
    def video_feed():
        return stream(lambda: engine.buffers[engine.method])

    @app.route("/video_feed/<int:method>")
    def video_feed_solution(method):
        if method not in engine.buffers:
            return unknown_solution(method)
        buffer = engine.buffers[method]
        return stream(lambda: buffer)

    def snapshot_of(buffer):
        jpeg = buffer.latest_jpeg(size_arg())
        if jpeg is None:
            return jsonify({"error": "no frame available yet"}), 503
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.route("/snapshot.jpg")
    def snapshot():
        return snapshot_of(engine.buffers[engine.method])

    @app.route("/snapshot/<int:method>.jpg")
    def snapshot_solution(method):
        if method not in engine.buffers:
            return unknown_solution(method)
        return snapshot_of(engine.buffers[method])

    # ── state ───────────────────────────────────────────────────────────

    @app.route("/api/status")
    def status():
        return jsonify(engine.status())

    @app.route("/api/methods")
    def methods():
        return jsonify({
            "active": engine.method,
            "run_all_methods": engine.cfg.detection.run_all_methods,
            "methods": [{**m, "active": m["id"] == engine.method} for m in METHODS.values()],
        })

    @app.route("/api/detection")
    def detection():
        method = request.args.get("method", type=int)
        if method is not None and method not in METHODS:
            return unknown_solution(method)
        return jsonify(engine.detection_payload(method))

    @app.route("/api/detections")
    def detections():
        return jsonify(engine.detections_payload())

    @app.route("/api/telemetry")
    def telemetry():
        if engine.session is None:
            return jsonify({"connected": False, "serial": engine.link.get("serial")})
        return jsonify(engine.last_telemetry or {"connected": True, "note": "no report yet"})

    @app.route("/api/config")
    def config():
        return jsonify(engine.cfg.to_dict())

    @app.route("/api/printer")
    def printer():
        return jsonify(engine.printer_state())

    # ── printer link ────────────────────────────────────────────────────

    @app.route("/api/printer/connect", methods=["POST"])
    @protected
    def printer_connect():
        body = request.get_json(silent=True) or {}
        access_code = body.get("access_code")
        if access_code is None:
            access_code = body.get("accessCode")
        result = engine.connect_printer(body.get("ip"), body.get("serial"), access_code,
                                        force=bool(body.get("force")))
        code = result.pop("status", 200)
        return jsonify(result), code

    @app.route("/api/printer/disconnect", methods=["POST"])
    @protected
    def printer_disconnect():
        return jsonify(engine.disconnect_printer())

    # ── control ─────────────────────────────────────────────────────────

    @app.route("/api/method", methods=["POST", "PUT"])
    @protected
    def set_method():
        body = request.get_json(silent=True) or {}
        raw = body.get("method", request.args.get("method"))
        if raw is None:
            return jsonify({"ok": False, "error": "body must contain 'method'"}), 400
        result = engine.set_method(raw)
        return jsonify(result), (200 if result.get("ok") else 400)

    @app.route("/api/control", methods=["POST"])
    @protected
    def control():
        body = request.get_json(silent=True) or {}
        if "action" not in body:
            return jsonify({"ok": False, "error": "body must contain 'action'"}), 400
        result = engine.handle_command(body)
        return jsonify(result), (200 if result.get("ok", True) else 400)

    @app.route("/healthz")
    def healthz():
        st = engine.status()
        return jsonify({"ok": engine.running, "printer_state": st["printer_state"],
                        "camera_streaming": st["camera_streaming"]}), \
            (200 if engine.running else 503)

    @app.route("/")
    def index():
        return jsonify({
            "service": "PrintGuard edge node",
            "printer_state": engine.link.get("state"),
            "active_solution": engine.method,
            "endpoints": {
                "POST /api/printer/connect": '{"ip", "serial", "access_code"}',
                "GET  /api/printer": "connection steps, failure reason, health",
                "POST /api/printer/disconnect": "",
                "GET  /video_feed[/<1|2|3>]": "processed MJPEG (?size=thumb)",
                "GET  /api/detections": "every solution's latest result",
                "GET  /api/telemetry": "printer parameters",
                "POST /api/method": '{"method": 1|2|3}',
                "POST /api/control": '{"action": "pause|resume|stop|reset"}',
            },
            "mqtt": {
                "base_topic": engine.cfg.mqtt.base_topic,
                "publishes": ["status", "printer", "telemetry", "detection",
                              "detection/<1|2|3>", "event", "methods"],
                "subscribes": ["command"],
            },
        })

    return app
