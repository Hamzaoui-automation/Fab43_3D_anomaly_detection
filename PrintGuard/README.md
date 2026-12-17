# PrintGuard

Real-time 3D-print defect detection for Bambu Lab printers. Three detection
solutions analyse every camera frame; the operator chooses which one controls
auto-pause, and can watch the live feed of all three.

```
                       dashboard: IP + serial + access code
                                      │
Bambu Lab printer ◀── verify ── engine ── [ solution 1 | 2 | 3 ] ──▶ one MJPEG feed per solution ──HTTP──▶ dashboard
  (LAN mode)                        │
                                    ├──▶ defect type + model accuracy ──────── MQTT ──▶ dashboard
                                    ├──▶ nozzle/bed temp, progress, fans ... ─ MQTT ──▶ dashboard
                                    └──▶ pause command (active solution only) ───────▶ printer
```

The edge node starts **with no printer**. Nothing is streamed or analysed until
the dashboard has supplied a printer and that printer has passed every
connection check. There is no fallback video source.

Integration contract: **[DASHBOARD_API.md](DASHBOARD_API.md)** ·
Running the whole system: **[../INTEGRATION.md](../INTEGRATION.md)**

---

## The three solutions

| # | Solution | Models | Classes | ~CPU latency |
|---|---|---|---|---|
| 1 | **ShuffleNet + YOLOv8** | `shufflenet_embedder.onnx` + `prototypes.npz`, `yolov8.onnx` | spaghetti, stringing, zits | 9 ms screening, +90 ms when YOLO fires |
| 2 | **MobileNetV3 + Grad-CAM** | `mobilenet_gradcam.onnx` + `mobilenet_head.npz` | Good, Under-Extrusion, Stringing, Spaghetti | ~15 ms |
| 3 | **MobileNetV3 + SSDLite** | `ssdlite.onnx` | Spaghetti, Stringing, Warping, Under-Extrusion | ~20 ms |

**All three run on onnxruntime.** Neither torch, torchvision nor ultralytics is
imported at runtime — verified by running the full pipeline with those packages
blocked from importing. They are needed only to *convert* the models once.

### All three, on every new frame

Each **new** camera frame goes through all three solutions, and each writes its
own annotated feed (`/video_feed/1`, `/2`, `/3`). Only the **active** solution —
the dashboard's choice — can pause the printer; the other two run alongside so
they can be compared live. `--active-only` analyses with the active one alone.

"New" matters: the Bambu camera client keeps its last JPEG, and polling it
returns the same frame dozens of times a second. Analysing duplicates would
waste CPU and, worse, let one frame count as many "consecutive" observations in
the persistence filters. The reader hands each frame over exactly once.

### Solution 1 — the verification layer

ShuffleNet is cheap and runs on every frame, but on its own it false-positives.
YOLOv8 is accurate but too heavy to run continuously. So YOLO is used as an
adjudicator, not a detector:

```
MONITORING ──ShuffleNet says "failure"──▶ SUSPECT (5 s timer starts)
SUSPECT    ──ShuffleNet says "success"──▶ MONITORING (timer cleared)
SUSPECT    ──failure held for 5 s ─────▶ VERIFYING (YOLOv8 fires)
VERIFYING  ──YOLO finds nothing ───────▶ MONITORING (false alarm, timer reset)
VERIFYING  ──YOLO finds any defect ────▶ CONFIRMED  ▸ PAUSE THE PRINTER
```

The pause fires for **any** defect YOLO confirms, regardless of type or severity.
`CONFIRMED` latches until the operator resumes or resets, so a paused printer
cannot flicker back to "normal" on the next frame.

### Solution 2 — Grad-CAM without PyTorch

Grad-CAM needs `d(score)/d(activations)`, and ONNX Runtime has no autograd — so
a naive ONNX export would have killed solution 2's explainability.

Instead the graph exports **two** outputs (`logits` and the last conv feature
map) plus the classifier head weights as a `.npz`. Because global average
pooling is linear, the Grad-CAM channel weights reduce to

```
alpha_k  =  mean_ij  d(score)/d(A_kij)  =  (1/HW) · d(score)/d(pooled_k)
```

and `d(score)/d(pooled)` back-propagates analytically through two `Linear`
layers and one `Hardswish` — a handful of NumPy matrix products. The `1/HW`
constant cancels when the CAM is normalised.

This is **exact** Grad-CAM, not an approximation: it agrees with PyTorch
autograd to **2e-6** (asserted by `tools/convert_mobilenet_to_onnx.py`).

---

## Connecting a printer

The dashboard sends the printer's IP address, serial number and access code to
`POST /api/printer/connect`. The printer is attached only when every check passes:

| Step | Passes when |
|---|---|
| Check parameters | well-formed IP; serial of 6–32 letters and digits (it becomes an MQTT topic, so `/ + #` are rejected) |
| Reach the printer | TCP 6000 (camera) and 8883 (MQTT) answer |
| Authenticate with the access code | the printer's MQTT broker accepts `bblp` + the code |
| Match the serial number | a status report arrives on `device/<serial>/report` — a wrong serial logs in fine and then hears nothing |
| Receive a camera frame | the camera accepts the code and delivers a complete JPEG |
| Start the live session | frames and reports stream |

Every failure has a reason code and a hint (see DASHBOARD_API.md). Once
connected, a watchdog marks the printer **lost** when camera frames stop or the
MQTT channel stays down, and reconnects automatically when it returns.

The access code is kept in memory on the edge node and never appears in any
response or MQTT payload.

Headless deployments can connect at startup through the same checks:

```bash
python run.py --printer-ip 192.168.1.42 --printer-serial 01S00A000000000 --printer-access-code 12345678
```

---

## Setup

```bash
pip install -r requirements.txt

# one-time, needs torch/torchvision/onnx/onnxscript
pip install torch torchvision onnx onnxscript
python tools/convert_all.py

python tools/selftest.py          # 64 checks, no printer or broker needed
```

## Running

```bash
python tools/dev_broker.py                      # MQTT broker: tcp 1883 + websocket 9001
python run.py --dry-run                         # edge node, waits for the dashboard
python run.py --method 2                        # Grad-CAM active at startup
python run.py --mqtt-host 192.168.1.50 --http-port 9000 --api-token s3cret
```

Config precedence: `config.json` < `PG_*` environment variables < CLI flags.

### Safety flags

| Flag | Effect |
|---|---|
| `--dry-run` | detect and report; **no** command ever reaches the printer |
| `--no-auto-pause` | detections never pause; operator pause/resume/stop still work |
| `safety.pause_cooldown` | repeated automatic pauses within N seconds (default 60) are suppressed |
| `--api-token` | every POST needs `X-PrintGuard-Token` |

Start with `--dry-run` on a real print until you trust the thresholds.

---

## Testing without the printer

`tools/bambu_simulator.py` is a protocol-level stand-in for a Bambu Lab printer.
It speaks the printer's real LAN-mode protocols — the TLS camera stream on 6000
and TLS MQTT on 8883 with `bblp` / access-code login — so the edge node runs its
genuine Bambu code path against it.

```bash
python tools/bambu_simulator.py                     # IP 127.0.0.1, serial 01S00SIM0000001, code 12345678
python tools/bambu_simulator.py --defect-after 90   # spaghetti appears after 90 s of printing
```

Credentials are checked the way the printer checks them, so each failure can be
reproduced on purpose: a wrong access code is "not authorized", a wrong serial
gets no reports, a wrong IP finds nothing, and stopping the simulator is a lost
printer. Pause / resume / stop change the simulated job.

The camera shows a rendered scene with a permanent **SIMULATED PRINTER**
watermark; it exists to exercise the pipeline and is never presented as a real feed.

Before trusting the simulator, it was checked against `bambulabs_api` itself:
frames and reports arrive with the right credentials, the camera refuses a wrong
access code while MQTT answers "not authorized", a wrong serial connects but
never receives a report, and pause/resume round-trip.

| Tool | Use |
|---|---|
| `tools/selftest.py` | detectors, HTTP API, and the printer link against an in-process simulator on `127.0.0.2` |
| `tools/mqtt_listen.py` | everything the dashboard receives over MQTT |
| `tools/find_printer.py --access-code <code>` | locate the real printer on the LAN and test each layer |

---

## Layout

```
PrintGuard/
├── run.py                     entry point
├── config.example.json        copy to config.json and edit
├── requirements.txt           runtime + dev tools (conversion deps commented out)
├── DASHBOARD_API.md           the integration contract
├── models/
│   ├── shufflenet_embedder.onnx   solution 1 — few-shot embedder
│   ├── prototypes.npz              solution 1 — class prototypes (torch-free)
│   ├── yolov8.onnx                 solution 1 — verification detector
│   ├── mobilenet_gradcam.onnx      solution 2 — logits + feature map
│   ├── mobilenet_head.npz          solution 2 — head weights for analytic Grad-CAM
│   ├── ssdlite.onnx                solution 3 — single-shot detector
│   └── *.pt, prototypes.pkl        conversion sources, unused at runtime
├── printguard/
│   ├── config.py              config, severities, solution catalogue
│   ├── engine.py              orchestrator: printer link, analysis, telemetry, watchdog
│   ├── printer.py             validation, staged verification, live session, safety commands
│   ├── camera.py              new-frame-only reader for the Bambu camera
│   ├── mqtt_publisher.py      dashboard MQTT bridge
│   ├── stream.py              per-solution MJPEG buffers and status cards
│   ├── api.py                 Flask HTTP API
│   └── detectors/
│       ├── base.py            shared contract + drawing
│       ├── method1_shufflenet_yolo.py
│       ├── method2_mobilenet_gradcam.py
│       └── method3_ssdlite.py
└── tools/
    ├── bambu_simulator.py      protocol-level printer stand-in
    ├── dev_broker.py           local MQTT broker (tcp 1883 + websocket 9001)
    ├── mqtt_listen.py          watch/drive the system as the dashboard would
    ├── find_printer.py         locate the printer on the LAN, verify each layer
    ├── selftest.py             64 checks
    ├── convert_all.py          run every conversion
    ├── convert_prototypes.py   prototypes.pkl -> .npz (drops the torch dep)
    ├── convert_mobilenet_to_onnx.py
    ├── convert_ssdlite_to_onnx.py
    ├── diagnose_prototypes.py  measure solution 1's gate quality
    └── rebuild_prototypes.py   re-capture prototypes from your own camera
```

`../test_ssdlite_realtime.py` is a standalone solution-3 bench tool with a live
OpenCV window, independent of the server.

---

## No video?

Without a connected printer every feed shows a status card naming the state —
"No printer connected", "Connecting to printer", "Printer connection failed",
"Printer connection lost". `GET /api/printer` (or MQTT `printguard/printer`)
says which check failed and why.

The most common real-printer causes, in order:

1. **A stale IP** — DHCP reassigns the printer after a reboot. Read the current
   one on the printer: Settings → WLAN, or run `python tools/find_printer.py`.
2. **The access code** — it changes whenever LAN mode is switched off and on.
3. **LAN Only Mode off**, or Bambu Studio / Handy holding the camera stream.

---

## Known issue — solution 1's ShuffleNet gate does not discriminate

Measured with `python tools/diagnose_prototypes.py`:

| Metric | Value | Meaning |
|---|---|---|
| prototype distance | 0.1447 | how far apart the two class means are |
| within-class scatter | 0.348 | how wide each class is |
| separation / scatter | **0.416** | classes overlap heavily |
| accuracy on the prototype images | 11/20 (55%) | barely above the 50% chance line |
| **leave-one-out accuracy** | **10/20 (50.0%)** | **exactly chance** |

Over 124 frames sampled across `Test2.mp4`, the ShuffleNet gate flagged
**0** as defective while YOLOv8 flagged 34 and SSDLite 46 — so on that footage
YOLOv8 was never asked to verify anything.

This is not an integration defect: the nearest-prototype rule and preprocessing
match the original `Realtime_Pipeline.py`, and the escalation state machine is
covered by its own self-test checks. The prototypes were averaged from 10 web
images per class, and few-shot prototypes do not transfer across camera,
lighting and bed.

**Fix:** rebuild them from your own printer's camera, then re-measure.

```bash
python tools/rebuild_prototypes.py --capture --ip 192.168.1.42 --serial 01S00A000000000 --access-code 12345678
python tools/diagnose_prototypes.py
```

Aim for 30+ examples per class. The tool refuses to write prototypes scoring
below 70% leave-one-out unless you pass `--force`, and backs up the old ones.
Until then, solution 2 or 3 is the safer choice for the active solution.

---

## Notes on model fidelity

Both conversions are verified against their PyTorch originals rather than
assumed correct:

| Check | Result |
|---|---|
| MobileNet logits, ONNX vs torch | 1.1e-06 |
| MobileNet feature map | 3.6e-05 |
| Grad-CAM, analytic NumPy vs autograd | 1.9e-06 |
| SSDLite boxes / scores / labels | 9.2e-05 / 8.0e-07 / 0 mismatches |
| YOLOv8 NumPy decode vs ultralytics | identical class and confidence, boxes within 1 px |

Two preprocessing details matter and are easy to get wrong:

- **SSDLite stretches, it does not letterbox.** torchvision builds SSD with
  `GeneralizedRCNNTransform(fixed_size=(320, 320))`, which ignores aspect ratio.
  Letterboxing instead inflated one test score from 0.61 to 0.94.
- **YOLOv8 does letterbox**, with grey (114) fill, matching ultralytics.
