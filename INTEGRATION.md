# PrintSight + PrintGuard — running the whole system

```
            Bambu Lab printer (LAN mode)
             camera TLS :6000   MQTT TLS :8883
                        ▲
                        │  verified with IP + serial + access code
                        │
  PrintGuard edge node :8080 ── 3 detection solutions on every camera frame
     │            │
     │ MJPEG      │ MQTT  printguard/#
     │            ▼
     │     MQTT broker :1883 (tcp) / :9001 (websocket)
     │        │                      │
     │        │ websocket            │ tcp
     ▼        ▼                      ▼
  Browser (React :3000) ◀──────▶ Dashboard backend :5000 ──▶ MongoDB
     live feeds, live             connect flow, auth,          printers, logs
     parameters                   log + telemetry persistence
```

- The **edge node starts with no printer** and streams nothing until a printer
  has passed every connection check.
- The **dashboard** collects the printer's IP address, serial number and access
  code and hands them to the edge node, which verifies them against the printer.
  The printer is saved **only if every check passes**.
- Once connected, the printer detail page shows the **live feed of every
  detection solution** and the **printer parameters**, both received live —
  video as MJPEG, parameters and detections over **MQTT** from the edge node.

---

## Quick start

```powershell
.\start-all.ps1                # with the real printer
```

```powershell
.\start-all.ps1 -Simulator     # no printer available
```

Then open **http://localhost:3000**, sign in, go to **Connect Node**, pick
**Bambu Lab printer (LAN mode)** and enter:

| Field | Real printer | Simulator |
|---|---|---|
| IP address | printer screen: Settings → WLAN | `127.0.0.1` |
| Serial number | printer screen: Settings → Device | `01S00SIM0000001` |
| Access code | printer screen: Settings → General → LAN Only Mode | `12345678` |

Without `-Armed` the edge node runs in **dry-run**: it detects, reports and logs,
but never sends a command to the printer. Start there.

---

## What the operator sees

### Connect Node → Bambu Lab

The IP / API-key fields are replaced by **IP address, serial number and access
code**. **Verify & connect** shows the edge node's checks as they run:

1. Check parameters
2. Reach the printer
3. Authenticate with the access code
4. Match the serial number
5. Receive a camera frame
6. Start the live session

If any check fails, the list stops there with the reason and where to find the
right value — and **nothing is saved**. When all six pass, the printer is saved
and its live view opens.

Measured against the simulator:

| Attempt | Result |
|---|---|
| wrong access code | fails at step 3 in ~1.5 s — "The printer answered 'Not authorized'" |
| wrong serial number | fails at step 4 after the 12 s report wait |
| nothing at the IP | fails at step 2 in ~3–5 s |
| correct details | connected in under 2 s |

The same rule is enforced server-side: `POST /api/addPrinter` refuses Bambu Lab
printers, so the verification cannot be skipped by calling the API directly.

### Printer detail (Bambu Lab)

Until the edge node reports *this* printer as connected, the page shows a
connection panel instead of any live content: which check is running or failed,
a **Connect** button that reuses the saved details, and **Change connection
details** for a new IP, serial or access code (blank access code keeps the saved one).

Once connected:

- **The active solution's feed**, large, with defect, model accuracy, severity,
  region count and stage.
- **All detection solutions — live**: one live feed per solution with its current
  verdict, and **Make active** to change which one controls auto-pause.
- **Printer parameters — live via MQTT**: nozzle and bed temperature with
  targets, progress and layers, time remaining, state and stage, fan speeds,
  speed level, nozzle, Wi-Fi, chamber light, firmware.

If the printer stops responding, the live view is replaced by
"Connection to the printer lost" and the edge node reconnects on its own when the
printer comes back.

---

## Debugging without the printer

`PrintGuard/tools/bambu_simulator.py` is a **protocol-level** stand-in for a
Bambu Lab printer, not a video player. It speaks the real LAN-mode protocols, so
the edge node runs its genuine Bambu code path against it:

- camera — TLS on 6000, the 80-byte `bblp` + access-code login, then 16-byte
  headers each followed by one JPEG
- MQTT — TLS on 8883, MQTT 3.1.1 with user `bblp` / password = access code,
  reports on `device/<serial>/report`, commands on `device/<serial>/request`

Credentials are checked the way the printer checks them, so every failure the
dashboard handles can be reproduced on purpose: a wrong access code gets
"not authorized", a wrong serial gets silence, a wrong IP finds nothing, and
stopping the simulator mid-session is a lost printer. Pause / resume / stop
commands change the simulated job, so auto-pause can be tested end to end.

Its camera image is a rendered test scene carrying a permanent
**SIMULATED PRINTER** watermark. The dashboard contains no video source of its
own; the simulator is only ever reached by connecting to `127.0.0.1` as if it were a printer.

```bash
cd PrintGuard && python tools/bambu_simulator.py --defect-after 90
```

`--defect-after` draws spaghetti into the scene after that many seconds of
printing, so the detectors have something to react to.

Other tools:

| Tool | Use |
|---|---|
| `python tools/selftest.py` | 64 checks, no printer or broker needed — includes every connection failure mode, all three feeds, active-only auto-pause, loss and reconnect |
| `python tools/mqtt_listen.py` | watch exactly what the dashboard receives over MQTT |
| `python tools/find_printer.py --access-code <code>` | locate the real printer on the LAN and test each layer |

The self-test was run against the simulator bound to `127.0.0.2`, so it never
collides with a simulator or printer on `127.0.0.1`.

---

## Manual start

```bash
cd PrintGuard && python tools/dev_broker.py
```
```bash
cd printSight/backend && npm run dev
```
```bash
cd PrintGuard && python run.py --dry-run
```
```bash
cd printSight/frontend && npm run dev
```

With no printer available, also:

```bash
cd PrintGuard && python tools/bambu_simulator.py
```

Headless (no dashboard), the edge node can connect at startup — the same checks apply:

```bash
cd PrintGuard && python run.py --printer-ip 192.168.1.42 --printer-serial 01S00A000000000 --printer-access-code 12345678
```

---

## Configuration — `printSight/backend/.env`

| Variable | Default | Purpose |
|---|---|---|
| `PRINTGUARD_URL` | `http://localhost:8080` | backend → edge node API |
| `PRINTGUARD_PUBLIC_URL` | `PRINTGUARD_URL` | where **browsers** load the video; set when the dashboard is opened from another machine |
| `PRINTGUARD_TOKEN` | empty | must match the edge node's `--api-token`, if one is set |
| `MQTT_URL` | `mqtt://localhost:1883` | broker the backend subscribes to (`off` disables persistence) |
| `MQTT_WS_URL` | empty | broker WebSocket URL for browsers; empty means `ws://<page host>:9001` |
| `MQTT_BASE_TOPIC` | `printguard` | topic prefix |

---

## Changes made to the dashboard repo

**Connect flow — verify first, save second**
- `backend/routes/bambu.js` — `POST /api/printers/bambu/connect`, progress polling,
  reconnect and disconnect for saved printers. The printer document is written
  only when the edge node reports every check passed.
- `POST /api/addPrinter` refuses Bambu Lab printers.
- `Printer` schema: `serial`, `lastConnectedAt`, and `accessCode` with
  `select: false`, so it is excluded from every query unless explicitly requested.
- `frontend/src/pages/ConnectPrinter.jsx` — the Bambu Lab fields and the live
  checklist; the OctoPrint path is unchanged.

**Live view**
- `frontend/src/components/BambuLivePanel.jsx` — the connection gate, then the live view.
- `LiveDetection.jsx` — the active feed plus one live feed per solution.
- `PrinterTelemetry.jsx` — printer parameters from MQTT.
- `ConnectionSteps.jsx`, `BambuCredentialsFields.jsx`
- `frontend/src/lib/useEdgeMqtt.js` — MQTT over WebSockets (`mqtt` package added).
- `frontend/src/lib/useBambuConnection.js` — starts a connection and follows its checks.
- `PrinterDetail.jsx` — renders the gated panel for Bambu Lab printers; the
  temperature/progress cards read live MQTT values while the printer is attached.
- The earlier `PrintGuardPanel.jsx` is removed.

**Backend**
- `backend/mqtt/subscriber.js` — persists confirmed defects, pauses, connection
  events and throttled telemetry to MongoDB (`mqtt` package added). It replaces
  the separate Python bridge process, which no longer exists.
- Every `/api/printguard/*` route now requires a signed-in operator.
- Printer commands (pause / resume / cancel) reach the edge node only when it is
  attached to that same printer.
- `scripts/seed-demo.js` creates the demo account only; printers are added
  through Connect Node.

---

## Security notes

- The access code is sent browser → backend → edge node once, over the local
  network. The dashboard stores it so it can reconnect, **in plain text in
  MongoDB**, but never returns it: no HTTP response and no MQTT payload
  contains it (both checked by the tests).
- The **development broker is anonymous**. Anyone on the network can subscribe to
  `printguard/#` and publish to `printguard/command`, which accepts pause and
  stop. For real deployments use Mosquitto or EMQX with authentication and ACLs,
  and give the edge node `--api-token` with a matching `PRINTGUARD_TOKEN`.

---

## Troubleshooting

| The checklist stops at | Check |
|---|---|
| Reach the printer | printer powered on and on the same network as the edge device; its IP may have changed (`python tools/find_printer.py`) |
| Authenticate with the access code | the current code under Settings → General → LAN Only Mode |
| Match the serial number | the serial belongs to the printer at that IP |
| Receive a camera frame | liveview enabled; close camera views in Bambu Studio / Handy |

| Symptom | Check |
|---|---|
| "The detection edge node is offline" | edge node not running, or `PRINTGUARD_URL` wrong |
| Parameters say "MQTT broker disconnected" | broker not running, or port 9001 unreachable from the browser (`MQTT_WS_URL`) |
| Feeds show a status card instead of video | the printer is not connected — the card names the state |
| Logs don't appear | backend's `MQTT_URL` cannot reach the broker |
