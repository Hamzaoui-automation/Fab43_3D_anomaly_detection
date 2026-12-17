# PrintGuard — Dashboard Integration Contract

The edge node starts **without a printer**. The dashboard supplies the Bambu Lab
printer's IP address, serial number and access code; the edge node verifies them
against the printer itself and only then streams and analyses anything.

| Channel | Carries |
|---|---|
| **HTTP** | connecting the printer, selecting the active solution, commands, the processed video feeds |
| **MQTT** | everything live: printer parameters, the printer link state, every solution's detections, events |

Edge base URL below is `http://<edge>:8080`; MQTT base topic is `printguard`.
Every POST requires `X-PrintGuard-Token` when the edge runs with `--api-token`.

---

## 1. Connecting a printer

```http
POST /api/printer/connect
Content-Type: application/json

{ "ip": "192.168.1.42", "serial": "01S00A000000000", "access_code": "12345678" }
```

| Response | Meaning |
|---|---|
| `202` `{ "ok": true, "printer": { "state": "connecting", ... } }` | checks started — follow them on `GET /api/printer` or MQTT `printguard/printer` |
| `200` `{ "already_connected": true }` | this exact printer and access code are already attached |
| `400` `{ "errors": { "ip": "...", "serial": "...", "access_code": "..." } }` | malformed parameters, per field |
| `409` | another connection attempt is still running |

### The checks, in order

| Step key | Label | Passes when |
|---|---|---|
| `validate` | Check parameters | IP/hostname well-formed; serial is 6–32 letters and digits (it becomes an MQTT topic, so `/ + #` are rejected); access code ≤ 32 ASCII characters |
| `network` | Reach the printer | TCP 6000 (camera) and 8883 (MQTT) answer |
| `auth` | Authenticate with the access code | the printer's MQTT broker accepts user `bblp` + the access code |
| `serial` | Match the serial number | a status report arrives on `device/<serial>/report` |
| `camera` | Receive a camera frame | the camera authenticates and delivers one complete JPEG |
| `session` | Start the live session | the long-lived session streams frames and reports |

A wrong serial number authenticates perfectly well and then simply receives no
reports — the `serial` step exists to catch exactly that.

### Link state — `GET /api/printer`, MQTT `printguard/printer` (retained)

```json
{
  "state": "connecting",
  "ip": "192.168.1.42",
  "serial": "01S00A000000000",
  "steps": [
    { "key": "validate", "label": "Check parameters", "status": "ok", "detail": "192.168.1.42 · serial 01S00A000000000", "ms": 0 },
    { "key": "network", "label": "Reach the printer", "status": "ok", "detail": "Camera and MQTT ports are open", "ms": 28 },
    { "key": "auth", "label": "Authenticate with the access code", "status": "running", "detail": "...", "ms": null },
    { "key": "serial", "label": "Match the serial number", "status": "pending", "detail": "", "ms": null }
  ],
  "reason": null,
  "message": "Authenticate with the access code ...",
  "hint": null,
  "attempt": 1,
  "firmware": null,
  "frame_size": null,
  "health": null
}
```

`step.status`: `pending` · `running` · `ok` · `failed` · `skipped`

`state`:

| State | Meaning |
|---|---|
| `disconnected` | no printer attached |
| `connecting` | the checks are running |
| `connected` | every check passed; `health` holds `camera_fps`, `frame_age_s`, `mqtt_connected`, `report_age_s` |
| `failed` | a check failed — see `reason`, `message`, `hint`; nothing is retried |
| `lost` | the printer stopped responding after being connected |
| `reconnecting` | an automatic reconnect attempt is running (after `lost`) |

### Failure reasons

| `reason` | Typical cause |
|---|---|
| `invalid_input` | malformed IP, serial or access code |
| `unreachable` | printer off, on another network, or its DHCP address changed |
| `access_code_rejected` | wrong access code (it changes whenever LAN mode is toggled) |
| `mqtt_failed` | LAN Only Mode disabled |
| `serial_mismatch` | the serial number belongs to a different printer |
| `camera_rejected` | the camera refused the access code |
| `camera_not_streaming` | liveview off, or Bambu Studio / Handy holding the camera |
| `session_failed` | the long-lived session did not come up |
| `connection_lost` | camera frames stopped, or the MQTT channel stayed down |

The access code is **never** included in any HTTP response or MQTT payload.

`POST /api/printer/disconnect` detaches the printer.

---

## 2. Processed video feeds

```html
<img src="http://<edge>:8080/video_feed/2">
```

| Endpoint | Stream |
|---|---|
| `/video_feed` | the **active** solution (follows selection changes mid-stream) |
| `/video_feed/1` · `/2` · `/3` | one solution each |
| `?size=thumb` | the same stream at 640 px wide, for side-by-side views |
| `/snapshot.jpg` · `/snapshot/<n>.jpg` | a single frame |

`multipart/x-mixed-replace` MJPEG; an `<img>` is all the browser needs. Frames
are annotated with boxes, labels, confidence, Grad-CAM heat map (solution 2) and a
badge marking the active solution.

Frames are produced only from the printer's real camera. With no printer
attached, each feed shows a **status card** ("No printer connected",
"Connecting to printer", "Printer connection lost") — never video.

---

## 3. Selecting the active solution

All three solutions analyse every new camera frame. The **active** one is the
operator's choice and the only one that can pause the printer.

```http
POST /api/method
{ "method": 2 }
```
```json
{ "ok": true, "method": 2, "changed": true, "previous": 1, "method_name": "MobileNetV3 + Grad-CAM" }
```

`GET /api/methods` lists the catalogue; `GET /api/detections` returns every
solution's latest result in one call.

---

## 4. MQTT topics

| Topic | Retained | Rate | Payload |
|---|---|---|---|
| `printguard/status` | yes | 5 s | edge health — active solution, camera fps, errors |
| `printguard/printer` | yes | on change + 5 s | printer link state (section 1) |
| `printguard/telemetry` | no | 1 s while connected | printer parameters (section 5) |
| `printguard/detection` | no | on change, else ≤ 0.5 s | the active solution's result |
| `printguard/detection/<1\|2\|3>` | no | on change, else ≤ 0.5 s | each solution's result |
| `printguard/event` | no | on occurrence | section 7 |
| `printguard/methods` | yes | once | the three solutions |

Every printer payload carries `serial`, so a dashboard can ignore data about a
different printer. The edge's MQTT **last will** publishes
`{ "online": false }` on `printguard/status` if the edge node dies.

Browsers must use the broker's **WebSocket** listener (`ws://<broker>:9001` with
the bundled development broker); raw MQTT on 1883 is not reachable from JavaScript.

---

## 5. Telemetry — `printguard/telemetry`

```json
{
  "timestamp": 1789158418.75,
  "serial": "01S00A000000000",
  "connected": true,
  "state": "RUNNING",
  "stage": 0,
  "stage_name": "Printing",
  "nozzle_temp": 220.4,
  "nozzle_target": 220.0,
  "bed_temp": 65.1,
  "bed_target": 65.0,
  "chamber_temp": null,
  "progress": 47,
  "remaining_min": 10,
  "current_layer": 86,
  "total_layers": 180,
  "speed_level": 2,
  "speed_level_name": "Standard",
  "speed_percent": 100,
  "fan_part_cooling_pct": 80,
  "fan_aux_pct": 40,
  "fan_chamber_pct": 0,
  "fan_heatbreak_pct": 100,
  "file_name": "/data/Metadata/plate_1.gcode",
  "task_name": "Calibration_Cube_x4",
  "print_type": "local",
  "print_error": 0,
  "wifi_signal": "-47dBm",
  "nozzle_diameter": 0.4,
  "nozzle_type": "stainless_steel",
  "chamber_light": "on",
  "sdcard": true,
  "firmware": "01.04.00.00",
  "report_age_s": 0.8,
  "camera_fps": 1.98,
  "frame_age_s": 0.12
}
```

`state` is the printer's own `gcode_state`: `IDLE`, `PREPARE`, `RUNNING`,
`PAUSE`, `FINISH`, `FAILED`. Fields the printer does not report are `null`
(an A1 has no chamber sensor, for example) — never missing.

---

## 6. Detection — `printguard/detection[/<n>]`, `GET /api/detection[?method=n]`

```json
{
  "method": 2,
  "method_name": "MobileNetV3 + Grad-CAM",
  "serial": "01S00A000000000",
  "active": true,
  "defect": "Spaghetti",
  "confidence": 0.916,
  "accuracy_pct": 91.6,
  "severity": "CRITICAL",
  "is_defect": true,
  "box_count": 1,
  "boxes": [{ "x1": 312, "y1": 280, "x2": 790, "y2": 610, "label": "Spaghetti", "confidence": 0.916, "severity": "CRITICAL" }],
  "inference_ms": 11.0,
  "stage": "confirmed",
  "changed": false,
  "timestamp": 1789158418.75,
  "extra": { }
}
```

`stage`: `monitoring` · `suspect` · `verifying` (solution 1 only) · `confirmed`
· `waiting_for_printer`. For solution 1, `extra.held_seconds / extra.persist_target`
is the 5-second escalation countdown.

`accuracy_pct` is `confidence` × 100: how sure the model is of the verdict it
reports. On a `Normal` verdict solutions 1 and 2 report their classifier's
confidence in the normal class; solution 3 is a detector with no normal class
and reports 1 − the strongest defect score on the frame.

---

## 7. Events — `printguard/event`

| `event` | When |
|---|---|
| `printer_connected` | every check passed (`reconnect: true` when automatic) |
| `printer_connection_failed` | a check failed — `reason`, `detail` |
| `printer_connection_lost` | the connected printer stopped responding |
| `printer_disconnected` | detached by the operator |
| `printer_paused` | a pause was requested — `automatic`, `sent`, and when not sent a `reason` such as `dry_run` |
| `printer_resumed` · `printer_stopped` | operator commands |
| `method_changed` | `from`, `to`, `method_name` |

Repeated automatic pauses within `safety.pause_cooldown` (60 s) are suppressed:
one incident, one event.

---

## 8. Commands

```http
POST /api/control
{ "action": "pause" }
```

| `action` | Effect |
|---|---|
| `pause` · `resume` · `stop` | sent to the printer (refused with `not_connected` when none is attached) |
| `reset` | clear the solutions' latched verdicts |
| `start_monitoring` · `stop_monitoring` | analysis on/off; video keeps streaming |

The same objects published to `printguard/command` work too — except connecting,
which is HTTP-only so printer credentials never travel over MQTT.

`--dry-run` blocks **every** command to the printer. `--no-auto-pause` blocks only
automatic pauses; operator commands still go through.

---

## 9. Health

`GET /healthz` → `{ "ok": true, "printer_state": "connected", "camera_streaming": true }`
(200 while the edge process runs, regardless of whether a printer is attached).
