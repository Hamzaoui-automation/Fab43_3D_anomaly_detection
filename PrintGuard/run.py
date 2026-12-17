"""PrintGuard edge node — entry point.

    python run.py                          # wait for the dashboard to connect a printer
    python run.py --method 2 --dry-run     # Grad-CAM active; never command the printer
    python run.py --mqtt-host 192.168.1.50 --http-port 9000

Headless — connect a printer at startup (the same verification applies):
    python run.py --printer-ip 192.168.1.42 --printer-serial 01S00A000000000 \
                  --printer-access-code 12345678

No printer at hand? Start the protocol-level simulator and connect to it
exactly as to a real printer (IP 127.0.0.1):
    python tools/bambu_simulator.py
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from printguard.api import create_app
from printguard.config import Config, METHODS
from printguard.engine import Engine


def parse_args():
    p = argparse.ArgumentParser(
        description="PrintGuard — 3D-print defect detection edge node",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--method", type=int, choices=[1, 2, 3],
                   help="solution that is active (controls auto-pause) at startup")
    p.add_argument("--active-only", action="store_true",
                   help="analyse frames with the active solution only instead of all three")
    p.add_argument("--preload", action="store_true", help=argparse.SUPPRESS)  # always on now

    p.add_argument("--http-host")
    p.add_argument("--http-port", type=int)
    p.add_argument("--api-token", help="require this token on every POST (X-PrintGuard-Token)")

    p.add_argument("--mqtt-host")
    p.add_argument("--mqtt-port", type=int)
    p.add_argument("--mqtt-user")
    p.add_argument("--mqtt-pass")
    p.add_argument("--mqtt-topic", help="base topic, default 'printguard'")
    p.add_argument("--no-mqtt", action="store_true", help="disable MQTT entirely")

    p.add_argument("--printer-ip", help="connect to this printer at startup")
    p.add_argument("--printer-serial")
    p.add_argument("--printer-access-code")

    p.add_argument("--dry-run", action="store_true",
                   help="detect and report, but never send a command to the printer")
    p.add_argument("--no-auto-pause", action="store_true",
                   help="detections never pause the printer; operator commands still work")

    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def apply_args(cfg: Config, a) -> Config:
    if a.method:
        cfg.detection.default_method = a.method
    if a.active_only:
        cfg.detection.run_all_methods = False

    if a.http_host:
        cfg.http.host = a.http_host
    if a.http_port:
        cfg.http.port = a.http_port
    if a.api_token:
        cfg.http.api_token = a.api_token

    if a.no_mqtt:
        cfg.mqtt.enabled = False
    if a.mqtt_host:
        cfg.mqtt.host = a.mqtt_host
    if a.mqtt_port:
        cfg.mqtt.port = a.mqtt_port
    if a.mqtt_user:
        cfg.mqtt.username = a.mqtt_user
    if a.mqtt_pass:
        cfg.mqtt.password = a.mqtt_pass
    if a.mqtt_topic:
        cfg.mqtt.base_topic = a.mqtt_topic

    if a.printer_ip:
        cfg.bambu.ip = a.printer_ip
    if a.printer_serial:
        cfg.bambu.serial = a.printer_serial
    if a.printer_access_code:
        cfg.bambu.access_code = a.printer_access_code

    if a.dry_run:
        cfg.safety.dry_run = True
    if a.no_auto_pause:
        cfg.safety.auto_pause = False
    return cfg


def banner(cfg: Config) -> None:
    host = "localhost" if cfg.http.host in ("0.0.0.0", "") else cfg.http.host
    base = f"http://{host}:{cfg.http.port}"
    b = cfg.bambu

    print()
    print("=" * 72)
    print("  PrintGuard — 3D-print defect detection edge node")
    print("=" * 72)
    for m in METHODS.values():
        mark = ">" if m["id"] == cfg.detection.default_method else " "
        print(f"  {mark} [{m['id']}] {m['name']}")
    print("-" * 72)
    print("  analysis   : " + ("all three solutions on every new frame"
                               if cfg.detection.run_all_methods else "active solution only"))
    if b.ip and b.serial and b.access_code:
        print(f"  printer    : auto-connect to {b.ip} (serial {b.serial})")
    else:
        print("  printer    : waiting for the dashboard to connect one")
    print(f"  connect    : POST {base}/api/printer/connect")
    print(f"  feeds      : {base}/video_feed/1  /2  /3    (active solution: /video_feed)")
    if cfg.mqtt.enabled:
        print(f"  MQTT       : {cfg.mqtt.host}:{cfg.mqtt.port}  topics '{cfg.mqtt.base_topic}/#'")
    else:
        print("  MQTT       : disabled")
    if cfg.http.api_token:
        print("  API token  : required on every POST")
    if cfg.safety.dry_run:
        print("  SAFETY     : DRY-RUN — the printer will never be commanded")
    elif not cfg.safety.auto_pause:
        print("  SAFETY     : auto-pause off — operator commands only")
    else:
        print("  SAFETY     : auto-pause ARMED")
    print("=" * 72)
    print()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    if args.log_level != "DEBUG":
        # bambulabs_api logs its own reconnect loop at ERROR every few seconds.
        # The engine reports link state itself; --log-level DEBUG restores it.
        try:
            from bambulabs_api.logger import logger as bambu_logger
            bambu_logger.setLevel(logging.CRITICAL)
        except Exception:
            pass

    cfg = apply_args(Config.load(), args)
    banner(cfg)
    engine = Engine(cfg)

    def handle_signal(signum, frame):
        print("\nStopping ...")
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    try:
        signal.signal(signal.SIGTERM, handle_signal)
    except (AttributeError, ValueError):
        pass

    try:
        engine.start()
    except Exception as e:
        logging.getLogger("printguard").exception("Engine failed to start: %s", e)
        engine.shutdown()
        return 1

    app = create_app(engine)
    try:
        app.run(host=cfg.http.host, port=cfg.http.port,
                threaded=True, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
