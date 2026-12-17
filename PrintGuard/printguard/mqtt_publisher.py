"""MQTT bridge to the dashboard.

PUBLISHES                                  (every printer payload carries its serial)
    <base>/status          retained  edge health: active solution, camera fps, errors
    <base>/printer         retained  printer link: connection steps, failure reason, health
    <base>/telemetry                 printer parameters — nozzle/bed temperatures and
                                     targets, progress, layers, fans, speed, remaining
                                     time, Wi-Fi ... (1 Hz while connected)
    <base>/detection                 the ACTIVE solution's result
    <base>/detection/<1|2|3>         every solution's result, for side-by-side views
    <base>/event                     printer_connected, printer_paused, method_changed, ...
    <base>/methods         retained  the three selectable solutions

SUBSCRIBES
    <base>/command         {"action": "set_method", "method": 2}
                           {"action": "pause" | "resume" | "stop" | "reset"}
                           Printer credentials are never accepted over MQTT: connecting
                           is HTTP-only, behind the dashboard's authentication.

Losing the broker is non-fatal. Publishing degrades to a no-op while paho
reconnects, and retained state is re-published on every reconnect.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, Optional

log = logging.getLogger("printguard.mqtt")


class MqttPublisher:
    def __init__(self, cfg, on_command: Optional[Callable[[dict], Any]] = None):
        self.cfg = cfg.mqtt
        self.on_command = on_command
        self.on_connected: Optional[Callable[[], None]] = None
        self.client = None
        self.connected = False
        self._detections: Dict[str, tuple] = {}     # key -> (signature, published_at)

    def topic(self, leaf: str) -> str:
        return f"{self.cfg.base_topic}/{leaf}"

    # lifecycle ----------------------------------------------------------

    def start(self) -> bool:
        if not self.cfg.enabled:
            log.info("MQTT disabled by configuration")
            return False
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            log.error("paho-mqtt not installed — MQTT disabled")
            return False

        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                      client_id=self.cfg.client_id, clean_session=True)
        except (AttributeError, TypeError):            # paho 1.x
            self.client = mqtt.Client(client_id=self.cfg.client_id)

        if self.cfg.username:
            self.client.username_pw_set(self.cfg.username, self.cfg.password)

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.will_set(
            self.topic("status"),
            json.dumps({"running": False, "online": False, "timestamp": time.time()}),
            qos=self.cfg.qos, retain=True,
        )

        try:
            self.client.connect_async(self.cfg.host, self.cfg.port, keepalive=30)
            self.client.loop_start()
            log.info("MQTT connecting to %s:%s (base topic '%s')",
                     self.cfg.host, self.cfg.port, self.cfg.base_topic)
            return True
        except Exception as e:
            log.error("MQTT connect failed: %s", e)
            self.client = None
            return False

    def stop(self) -> None:
        if self.client is None:
            return
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
        self.connected = False

    # paho callbacks -----------------------------------------------------

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        ok = (rc == 0) if isinstance(rc, int) else not getattr(rc, "is_failure", True)
        self.connected = bool(ok)
        if not ok:
            log.warning("MQTT connection refused: %s", rc)
            return
        log.info("MQTT connected")
        client.subscribe(self.topic("command"), qos=self.cfg.qos)
        if self.on_connected is not None:
            try:
                self.on_connected()
            except Exception:
                log.debug("re-publishing retained state failed", exc_info=True)

    def _on_disconnect(self, client, userdata, *args, **kwargs):
        if self.connected:
            log.warning("MQTT disconnected — paho will retry")
        self.connected = False

    def _on_message(self, client, userdata, msg):
        if self.on_command is None:
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            log.warning("Ignoring malformed MQTT command: %r", msg.payload[:120])
            return
        if not isinstance(payload, dict):
            return
        try:
            self.on_command(payload)
        except Exception as e:
            log.error("Command handler raised: %s", e)

    # publishing ---------------------------------------------------------

    def publish(self, leaf: str, payload: Dict[str, Any], retain: bool = False) -> bool:
        if self.client is None:
            return False
        try:
            self.client.publish(self.topic(leaf), json.dumps(payload, default=str),
                                qos=self.cfg.qos, retain=retain)
            return True
        except Exception as e:
            log.debug("MQTT publish failed (%s): %s", leaf, e)
            return False

    def publish_detection(self, payload: Dict[str, Any], signature,
                          method: Optional[int] = None) -> bool:
        """Publish on every state change; otherwise at most every detection_min_interval."""
        key = "active" if method is None else str(method)
        now = time.time()
        previous = self._detections.get(key)
        changed = previous is None or previous[0] != signature
        due = previous is None or now - previous[1] >= self.cfg.detection_min_interval
        if not (changed or due):
            return False
        self._detections[key] = (signature, now)
        body = dict(payload)
        body["changed"] = changed
        return self.publish("detection" if method is None else f"detection/{method}", body)

    def publish_telemetry(self, payload: Dict[str, Any]) -> bool:
        return self.publish("telemetry", payload)

    def publish_status(self, payload: Dict[str, Any]) -> bool:
        return self.publish("status", payload, retain=self.cfg.retain_status)

    def publish_printer(self, payload: Dict[str, Any]) -> bool:
        return self.publish("printer", payload, retain=True)

    def publish_event(self, event_type: str, payload: Dict[str, Any]) -> bool:
        body = {"event": event_type, "timestamp": time.time()}
        body.update(payload)
        log.info("EVENT %s %s", event_type, payload)
        return self.publish("event", body)

    def publish_methods(self, methods: Dict[int, dict]) -> bool:
        return self.publish("methods", {"methods": list(methods.values())}, retain=True)
