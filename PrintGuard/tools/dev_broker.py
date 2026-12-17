"""A local MQTT broker for development, so the dashboard can be tested without
installing Mosquitto.

Listens on:
    tcp://0.0.0.0:1883      native MQTT — what run.py publishes to
    ws://0.0.0.0:9001       websockets — what a BROWSER dashboard must use

Browser JavaScript cannot open a raw MQTT socket, so a web dashboard always
needs the websocket listener. Both carry the same topics.

This is a DEVELOPMENT broker: anonymous access, no TLS, no persistence.
Use Mosquitto or EMQX in production.

USAGE
    python tools/dev_broker.py
    python tools/dev_broker.py --port 1883 --ws-port 9001
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from amqtt.broker import Broker


def build_config(port: int, ws_port: int, bind: str) -> dict:
    return {
        "listeners": {
            "default": {"type": "tcp", "bind": f"{bind}:{port}", "max_connections": 100},
            "ws": {"type": "ws", "bind": f"{bind}:{ws_port}", "max_connections": 100},
        },
        "sys_interval": 0,
        "auth": {"allow-anonymous": True, "plugins": ["auth_anonymous"]},
        "topic-check": {"enabled": False},
    }


async def run(port: int, ws_port: int, bind: str) -> None:
    broker = Broker(build_config(port, ws_port, bind))
    await broker.start()

    print("=" * 66)
    print("  PrintGuard development MQTT broker")
    print("=" * 66)
    print(f"  native MQTT : {bind}:{port}    <- run.py publishes here")
    print(f"  websockets  : {bind}:{ws_port}    <- browser dashboards connect here")
    print()
    print("  Edge node   :  python run.py --mqtt-host localhost")
    print("  Dashboard   :  mqtt.connect('ws://localhost:%d')" % ws_port)
    print("  Watch       :  python tools/mqtt_listen.py")
    print()
    print("  Development only: anonymous, no TLS. Ctrl+C to stop.")
    print("=" * 66)

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await broker.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1883, help="native MQTT port")
    ap.add_argument("--ws-port", type=int, default=9001, help="websocket port")
    ap.add_argument("--bind", default="0.0.0.0", help="bind address")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
    )

    try:
        asyncio.run(run(args.port, args.ws_port, args.bind))
    except KeyboardInterrupt:
        print("\nBroker stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
