"""Find the Bambu Lab printer on the LAN and verify each layer of the connection.

Run this whenever the camera feed does not appear. It checks, in order:

    1. which subnet this PC is on
    2. whether the configured IP answers at all
    3. a sweep of the subnet for Bambu's camera port (6000) and MQTT port (8883)
    4. a real TLS auth handshake against the camera, to prove the access code works
    5. whether JPEG frames actually arrive

Each step reports what failed and what to do about it, so a blank window turns
into an actionable message.

USAGE
    python tools/find_printer.py                    # scan + verify
    python tools/find_printer.py --ip 192.168.1.42  # test one address
    python tools/find_printer.py --no-scan          # skip the subnet sweep
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import os
import socket
import ssl
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CAMERA_PORT = 6000
MQTT_PORT = 8883
FTP_PORT = 990


def probe(ip: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except Exception:
        return False


def local_ipv4s():
    """Every IPv4 this machine holds, with its /24 network."""
    out = []
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-NetIPAddress -AddressFamily IPv4 | "
                              "Where-Object {$_.IPAddress -ne '127.0.0.1'} | "
                              "ForEach-Object {\"$($_.IPAddress)|$($_.InterfaceAlias)\"}"],
                             capture_output=True, text=True, timeout=20)
        for line in res.stdout.splitlines():
            line = line.strip()
            if "|" in line:
                ip, iface = line.split("|", 1)
                out.append((ip.strip(), iface.strip()))
    except Exception:
        pass
    if not out:                                    # portable fallback
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            out.append((s.getsockname()[0], "default route"))
            s.close()
        except Exception:
            pass
    return out


def usable_subnets(addrs):
    """Real LAN subnets — skip link-local, Hyper-V and WSL virtual switches."""
    nets = []
    for ip, iface in addrs:
        if ip.startswith("169.254."):
            continue
        low = iface.lower()
        if "vethernet" in low or "bluetooth" in low or "loopback" in low:
            continue
        try:
            net = ipaddress.ip_network(f"{ip}/24", strict=False)
        except ValueError:
            continue
        nets.append((net, ip, iface))
    return nets


def sweep(net, port: int, workers: int = 256):
    hosts = [str(h) for h in net.hosts()]
    found = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ip, ok in zip(hosts, pool.map(lambda h: probe(h, port), hosts)):
            if ok:
                found.append(ip)
    return found


def camera_handshake(ip: str, access_code: str, timeout: float = 12.0):
    """Speak Bambu's camera protocol directly. Returns (status, detail).

    This is the same 80-byte auth frame bambulabs_api sends: a 16-byte header
    then username and access code in 32-byte NUL-padded fields.
    """
    auth = bytearray()
    auth += struct.pack("<I", 0x40)
    auth += struct.pack("<I", 0x3000)
    auth += struct.pack("<I", 0)
    auth += struct.pack("<I", 0)
    user = "bblp"
    auth += user.encode("ascii") + b"\x00" * (32 - len(user))
    code = str(access_code).encode("ascii")
    auth += code + b"\x00" * (32 - len(code))

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        with socket.create_connection((ip, CAMERA_PORT), timeout=5.0) as sock:
            with ctx.wrap_socket(sock, server_hostname=ip) as tls:
                tls.write(auth)
                tls.settimeout(timeout)
                data = bytearray()
                deadline = time.time() + timeout
                while time.time() < deadline:
                    try:
                        chunk = tls.recv(4096)
                    except ssl.SSLWantReadError:
                        time.sleep(0.2)
                        continue
                    except socket.timeout:
                        break
                    if not chunk:
                        return ("closed",
                                "printer closed the connection — the access code "
                                "is usually wrong, or LAN Mode is off")
                    data += chunk
                    if b"\xff\xd8\xff" in data:
                        return ("frames", f"received {len(data)} bytes including a JPEG header")
                    if len(data) > 200_000:
                        break
                if data:
                    return ("partial",
                            f"connected and got {len(data)} bytes but no JPEG start "
                            "marker — is the chamber camera enabled?")
                return ("silent",
                        "TLS connected but the printer sent nothing — access code "
                        "rejected, or Liveview/LAN Mode disabled")
    except ssl.SSLError as e:
        return ("tls_error", f"TLS failed: {e}")
    except socket.timeout:
        return ("timeout", "no response on port 6000")
    except OSError as e:
        return ("unreachable", f"cannot reach {ip}:{CAMERA_PORT} — {e}")


def load_configured():
    try:
        from printguard.config import Config
        cfg = Config.load()
        return cfg.bambu.ip, cfg.bambu.access_code, cfg.bambu.serial
    except Exception:
        return "", "", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", help="test only this address")
    ap.add_argument("--access-code",
                    help="access code from the printer (Settings > General > LAN Only Mode)")
    ap.add_argument("--no-scan", action="store_true", help="skip the subnet sweep")
    args = ap.parse_args()

    cfg_ip, cfg_code, cfg_serial = load_configured()
    access_code = args.access_code or cfg_code

    print("=" * 70)
    print("  Bambu printer connectivity check")
    print("=" * 70)

    # 1 ── this PC
    addrs = local_ipv4s()
    print("\n[1] This PC's network interfaces")
    for ip, iface in addrs:
        tag = ""
        if ip.startswith("169.254."):
            tag = "  (link-local — no DHCP)"
        elif "vethernet" in iface.lower():
            tag = "  (virtual switch — not your LAN)"
        print(f"      {ip:<16s} {iface}{tag}")

    nets = usable_subnets(addrs)
    if not nets:
        print("\n      No usable LAN interface found. Connect to Wi-Fi or Ethernet.")
        return 1

    # 2 ── the configured address
    targets = [t for t in ([args.ip] if args.ip else [cfg_ip]) if t]
    print(f"\n[2] Printer address: {targets[0] if targets else '(none given - scanning)'}")
    reachable = []
    for ip in targets:
        cam = probe(ip, CAMERA_PORT)
        mq = probe(ip, MQTT_PORT)
        print(f"      port {CAMERA_PORT} (camera): {'OPEN' if cam else 'closed'}")
        print(f"      port {MQTT_PORT} (mqtt)  : {'OPEN' if mq else 'closed'}")
        if cam or mq:
            reachable.append(ip)

    # 3 ── sweep
    candidates = list(reachable)
    if not candidates and not args.no_scan and not args.ip:
        for net, own_ip, iface in nets:
            print(f"\n[3] Scanning {net} for Bambu printers  (via {iface}, this PC is {own_ip})")
            print(f"      probing 254 hosts on port {CAMERA_PORT} ...")
            hits = sweep(net, CAMERA_PORT)
            if hits:
                for h in hits:
                    print(f"      FOUND camera port open at {h}")
                candidates.extend(hits)
            else:
                print("      nothing answering on port 6000")
                mq_hits = sweep(net, MQTT_PORT)
                if mq_hits:
                    for h in mq_hits:
                        print(f"      port 8883 open at {h} (printer up, camera off?)")
                    candidates.extend(mq_hits)
        candidates = list(dict.fromkeys(candidates))

    # 4 ── handshake
    if candidates:
        print("\n[4] Camera authentication test")
        for ip in candidates:
            print(f"\n      --- {ip} ---")
            if not access_code:
                print("      camera port is open - pass --access-code to verify the login")
                continue
            status, detail = camera_handshake(ip, access_code)
            print(f"      {status.upper()}: {detail}")
            if status == "frames":
                print(f"\n{'=' * 70}")
                print(f"  WORKING. Use this address:  {ip}")
                if ip != cfg_ip:
                    print(f"  (your config still says {cfg_ip} — update it)")
                    print(f"\n  python test_ssdlite_realtime.py --ip {ip}")
                print("=" * 70)
                return 0

    # 5 ── nothing worked
    print("\n" + "=" * 70)
    print("  NO PRINTER FOUND")
    print("=" * 70)
    print("""
  Work through these in order:

  1. Is the printer powered on and finished booting?

  2. Is it on the SAME network as this PC?
     This PC's LAN addresses are listed in step [1] above. A printer on a
     guest network, a 5 GHz-only SSID, or a different VLAN will not be
     reachable even though both have internet.

  3. Read the printer's real IP off its own screen:
       Settings (gear) -> WLAN -> the IP is shown there
     DHCP changes it after a reboot or a lease expiry -- a hard-coded IP
     from a previous session is the single most common cause of this.

  4. Enable LAN Mode and Liveview:
       Settings -> General -> LAN Only Mode  (and note the Access Code)
     Without LAN Mode the camera port stays closed to local clients.

  5. Confirm the Access Code matches the one on the printer screen.
     A wrong code shows as a TLS connection that is immediately closed.

  6. Client isolation / AP isolation on the router blocks device-to-device
     traffic. If ping fails but both devices have internet, this is it.

  Then re-run:
      python tools/find_printer.py --ip <address from the screen>

  Meanwhile you can test the detector without the printer:
      python test_ssdlite_realtime.py --source webcam
      python test_ssdlite_realtime.py --source <a video file>
""")
    return 1


if __name__ == "__main__":
    sys.exit(main())
