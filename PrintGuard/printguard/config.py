"""Central configuration for the PrintGuard unified detection system.

Every value can be overridden by an environment variable (prefix ``PG_``) or by
a ``config.json`` sitting next to the project root. Precedence:

    config.json  <  environment variable  <  command-line flag
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
CONFIG_JSON = os.path.join(ROOT, "config.json")


def _env(key: str, default, cast=str):
    raw = os.environ.get(f"PG_{key.upper()}")
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class BambuConfig:
    """The printer to attach at startup — normally left empty.

    The dashboard supplies IP, serial and access code at runtime through
    POST /api/printer/connect. Filling these in makes the edge node connect on
    its own at startup (headless deployments), through the same verification.
    """
    ip: str = ""
    serial: str = ""
    access_code: str = ""

    network_timeout: float = 3.0        # each TCP probe / MQTT socket connect
    auth_timeout: float = 10.0          # waiting for the MQTT CONNACK
    serial_timeout: float = 12.0        # waiting for the first report for the serial
    camera_timeout: float = 20.0        # waiting for the first complete JPEG
    session_timeout: float = 30.0       # long-lived session up and streaming
    camera_stale_seconds: float = 30.0  # no new frame for this long = connection lost
    auto_reconnect: bool = True
    reconnect_interval: float = 15.0


@dataclass
class MqttConfig:
    """Broker the DASHBOARD listens on (not the printer's internal broker)."""
    enabled: bool = True
    host: str = "localhost"
    port: int = 1883
    username: str = ""
    password: str = ""
    client_id: str = "printguard-edge"
    base_topic: str = "printguard"
    qos: int = 0
    retain_status: bool = True
    telemetry_interval: float = 1.0     # seconds between printer-parameter pushes
    detection_min_interval: float = 0.5  # rate limit for unchanged detections


@dataclass
class HttpConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    jpeg_quality: int = 80
    stream_fps_cap: float = 15.0
    cors_origins: str = "*"
    api_token: str = ""                 # when set, every POST needs X-PrintGuard-Token


@dataclass
class DetectionConfig:
    default_method: int = 1

    # ── method 1: ShuffleNet -> (5 s persistence) -> YOLOv8 verification ──
    m1_persist_seconds: float = 5.0
    m1_yolo_conf: float = 0.25
    m1_yolo_iou: float = 0.45
    m1_min_margin: float = 0.0   # min prototype-distance margin to trust a call

    # ── method 2: MobileNetV3 + Grad-CAM ──
    m2_confirm_count: int = 10
    m2_min_hold_time: float = 1.5
    m2_cam_threshold: float = 0.5
    m2_cam_min_area: int = 80
    m2_show_heatmap: bool = True

    # ── method 3: SSDLite320 + MobileNetV3 ──
    m3_conf: float = 0.30

    run_all_methods: bool = True  # analyse each new frame with all three solutions;
                                  # only the active one can pause the printer


@dataclass
class SafetyConfig:
    auto_pause: bool = True          # actually send pause to the printer
    pause_cooldown: float = 60.0     # don't re-issue pause within this window
    dry_run: bool = False            # log the pause but never send it


@dataclass
class Config:
    bambu: BambuConfig = field(default_factory=BambuConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)
    http: HttpConfig = field(default_factory=HttpConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    models_dir: str = MODELS_DIR

    # ---------------------------------------------------------------

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()

        if os.path.exists(CONFIG_JSON):
            with open(CONFIG_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg._apply(data)

        # environment overrides
        cfg.bambu.ip          = _env("bambu_ip", cfg.bambu.ip)
        cfg.bambu.serial      = _env("bambu_serial", cfg.bambu.serial)
        cfg.bambu.access_code = _env("bambu_access_code", cfg.bambu.access_code)

        cfg.mqtt.enabled  = _env("mqtt_enabled", cfg.mqtt.enabled, bool)
        cfg.mqtt.host     = _env("mqtt_host", cfg.mqtt.host)
        cfg.mqtt.port     = _env("mqtt_port", cfg.mqtt.port, int)
        cfg.mqtt.username = _env("mqtt_username", cfg.mqtt.username)
        cfg.mqtt.password = _env("mqtt_password", cfg.mqtt.password)
        cfg.mqtt.base_topic = _env("mqtt_base_topic", cfg.mqtt.base_topic)

        cfg.http.host = _env("http_host", cfg.http.host)
        cfg.http.port = _env("http_port", cfg.http.port, int)

        cfg.detection.default_method = _env(
            "default_method", cfg.detection.default_method, int
        )
        cfg.safety.auto_pause = _env("auto_pause", cfg.safety.auto_pause, bool)
        cfg.safety.dry_run    = _env("dry_run", cfg.safety.dry_run, bool)
        cfg.http.api_token    = _env("api_token", cfg.http.api_token)

        return cfg

    def _apply(self, data: Dict[str, Any]) -> None:
        for section, values in data.items():
            target = getattr(self, section, None)
            if target is None:
                continue
            if isinstance(values, dict):
                for k, v in values.items():
                    if hasattr(target, k):
                        setattr(target, k, v)
            else:
                setattr(self, section, values)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mqtt"]["password"] = "***" if self.mqtt.password else ""
        d["bambu"]["access_code"] = "***" if self.bambu.access_code else ""
        d["http"]["api_token"] = "***" if self.http.api_token else ""
        return d

    # convenient model paths -------------------------------------------------

    def model(self, name: str) -> str:
        return os.path.join(self.models_dir, name)


# ── shared vocabulary ────────────────────────────────────────────────────

SEVERITY_BY_DEFECT = {
    # method 1 (YOLOv8 classes)
    "spaghetti":        "CRITICAL",
    "stringing":        "WARNING",
    "zits":             "MINOR",
    # methods 2 & 3
    "Spaghetti":        "CRITICAL",
    "Stringing":        "WARNING",
    "Warping":          "WARNING",
    "Under-Extrusion":  "WARNING",
    "Good":             "NORMAL",
    "Normal":           "NORMAL",
}

SEVERITY_COLORS = {                 # BGR, for the annotated stream
    "NORMAL":   (0, 200, 0),
    "MINOR":    (0, 255, 255),
    "WARNING":  (0, 165, 255),
    "CRITICAL": (0, 0, 255),
    "UNKNOWN":  (200, 200, 200),
}

METHODS = {
    1: {
        "id": 1,
        "key": "shufflenet_yolo",
        "name": "ShuffleNet + YOLOv8",
        "description": (
            "Few-shot ShuffleNet screens every frame. A failure that persists "
            "for 5 s escalates to YOLOv8; YOLO is the verification layer and "
            "its verdict pauses the printer."
        ),
        "classes": ["spaghetti", "stringing", "zits"],
        "localises": True,
    },
    2: {
        "id": 2,
        "key": "mobilenet_gradcam",
        "name": "MobileNetV3 + Grad-CAM",
        "description": (
            "MobileNetV3-Large classifies the frame; Grad-CAM localises the "
            "evidence as a heat map and bounding boxes."
        ),
        "classes": ["Good", "Under-Extrusion", "Stringing", "Spaghetti"],
        "localises": True,
    },
    3: {
        "id": 3,
        "key": "mobilenet_ssdlite",
        "name": "MobileNetV3 + SSDLite",
        "description": (
            "Single-shot SSDLite320 detector with a MobileNetV3-Large backbone; "
            "direct multi-object defect localisation."
        ),
        "classes": ["Spaghetti", "Stringing", "Warping", "Under-Extrusion"],
        "localises": True,
    },
}


def severity_of(label: str) -> str:
    return SEVERITY_BY_DEFECT.get(label, "UNKNOWN")


def color_of(severity: str):
    return SEVERITY_COLORS.get(severity, SEVERITY_COLORS["UNKNOWN"])
