"""Subscribe to everything PrintGuard publishes — the dashboard's-eye view.

Shows exactly what your teammate's dashboard will receive, so you can confirm
the contract before any dashboard code exists.

USAGE
    python tools/mqtt_listen.py
    python tools/mqtt_listen.py --host 192.168.1.50 --raw
    python tools/mqtt_listen.py --topics detection,telemetry

    # drive the edge node from the dashboard side:
    python tools/mqtt_listen.py --send-method 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import paho.mqtt.client as mqtt


def fmt_detection(d: dict) -> str:
    mark = "!!" if d.get("is_defect") else "  "
    boxes = d.get("box_count", 0)
    return (f"{mark} [{d.get('method')}] {d.get('defect'):<16} "
            f"{d.get('accuracy_pct', 0):6.2f}%  {d.get('severity', ''):<8} "
            f"boxes={boxes}  stage={d.get('stage', '')}  "
            f"{d.get('inference_ms', 0):5.1f}ms  {d.get('fps', 0):.1f}fps")


def fmt_telemetry(d: dict) -> str:
    if not d.get("connected"):
        return "   printer not connected"

    def v(key, unit="", nd=1):
        x = d.get(key)
        if x is None:
            return "--"
        return f"{x:.{nd}f}{unit}" if isinstance(x, (int, float)) else f"{x}{unit}"

    return (f"   nozzle {v('nozzle_temp','C')}  bed {v('bed_temp','C')}  "
            f"chamber {v('chamber_temp','C')}  |  {d.get('state','?')}  "
            f"{v('progress','%',0)}  layer {d.get('current_layer','?')}/"
            f"{d.get('total_layers','?')}  speed {v('print_speed','',0)}  "
            f"{d.get('remaining_min','?')}min left")


def fmt_status(d: dict) -> str:
    return (f"   method {d.get('method')} ({d.get('method_name')})  "
            f"{d.get('fps', 0):.1f}fps  frames={d.get('frames')}  "
            f"errors={d.get('errors')}  printer={d.get('printer_connected')}  "
            f"monitoring={d.get('monitoring')}")


def fmt_printer(d: dict) -> str:
    step = next((s for s in d.get("steps") or [] if s.get("status") in ("running", "failed")), None)
    step_text = f" | {step['label']}: {step['status']}" if step else ""
    health = d.get("health") or {}
    cam = f" | camera {health.get('camera_fps')} fps" if health else ""
    return (f"{d.get('state')} {d.get('serial') or ''} {d.get('ip') or ''}"
            f"{step_text}{cam} - {d.get('message') or ''}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--base", default="printguard", help="base topic")
    ap.add_argument("--topics", default="printer,telemetry,detection/+,status,event,methods")
    ap.add_argument("--raw", action="store_true", help="dump full JSON")
    ap.add_argument("--send-method", type=int, choices=[1, 2, 3],
                    help="publish a set_method command, then keep listening")
    ap.add_argument("--send-action", help="publish an action (pause/resume/reset/...)")
    ap.add_argument("--duration", type=float, default=0,
                    help="stop after N seconds (0 = run until Ctrl+C)")
    args = ap.parse_args()

    wanted = [t.strip() for t in args.topics.split(",") if t.strip()]
    counts: dict[str, int] = {}
    started = time.time()

    def on_connect(client, userdata, flags, rc, properties=None):
        ok = (rc == 0) if isinstance(rc, int) else (getattr(rc, "value", 1) == 0)
        if not ok:
            print(f"Connection refused: {rc}")
            return
        print(f"Connected to {args.host}:{args.port}")
        for t in wanted:
            client.subscribe(f"{args.base}/{t}")
            print(f"  subscribed  {args.base}/{t}")
        print("-" * 70)

        if args.send_method:
            payload = json.dumps({"action": "set_method", "method": args.send_method})
            client.publish(f"{args.base}/command", payload)
            print(f">> sent {payload}")
        if args.send_action:
            payload = json.dumps({"action": args.send_action})
            client.publish(f"{args.base}/command", payload)
            print(f">> sent {payload}")

    def on_message(client, userdata, msg):
        prefix = args.base + "/"
        leaf = msg.topic[len(prefix):] if msg.topic.startswith(prefix) else msg.topic
        counts[leaf] = counts.get(leaf, 0) + 1
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            print(f"[{leaf}] <unparseable> {msg.payload[:80]!r}")
            return

        stamp = time.strftime("%H:%M:%S")
        if args.raw:
            print(f"[{stamp}] {msg.topic}\n{json.dumps(data, indent=2)}")
            return

        if leaf == "detection" or leaf.startswith("detection/"):
            print(f"[{stamp}] {leaf:<11} {fmt_detection(data)}")
        elif leaf == "printer":
            print(f"[{stamp}] printer     {fmt_printer(data)}")
        elif leaf == "telemetry":
            print(f"[{stamp}] telemetry\n{fmt_telemetry(data)}")
        elif leaf == "status":
            print(f"[{stamp}] status\n{fmt_status(data)}")
        elif leaf == "event":
            print(f"[{stamp}] EVENT  {data.get('event')}  "
                  f"{ {k: v for k, v in data.items() if k not in ('event','timestamp')} }")
        elif leaf == "methods":
            print(f"[{stamp}] methods available:")
            for m in data.get("methods", []):
                print(f"     [{m['id']}] {m['name']:<26} {m['classes']}")
        else:
            print(f"[{stamp}] {leaf}: {data}")

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                             client_id=f"printguard-listener-{int(time.time())}")
    except (AttributeError, TypeError):
        client = mqtt.Client(client_id=f"printguard-listener-{int(time.time())}")

    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(args.host, args.port, keepalive=30)
    except Exception as e:
        print(f"Cannot reach the broker at {args.host}:{args.port} — {e}")
        print("Start one with:  python tools/dev_broker.py")
        return 1

    client.loop_start()
    try:
        while True:
            time.sleep(0.5)
            if args.duration and time.time() - started > args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
        print("-" * 70)
        print("messages received:", counts or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
