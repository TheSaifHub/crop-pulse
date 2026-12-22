"""Tiny field-device sender: posts readings to CropPulse through the same
ingestion endpoint a future ESP32/Raspberry Pi node would use.

Examples (from the project root):
  .venv\\Scripts\\python scripts\\send_reading.py --plot gh-a --temp 24.1 --rh 71.5 --soil 38.2
  .venv\\Scripts\\python scripts\\send_reading.py --plot gh-a --rh 88 --repeat 3 --interval 2
  .venv\\Scripts\\python scripts\\send_reading.py --plot gh-a --rh 70 --event-id fixed-1   # run twice: 2nd is a duplicate

Readings are stored with source = "device" and are only shown when the app runs
with -SensorSource device (they are kept separate from simulated readings).
Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone


def post(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000/api/telemetry")
    ap.add_argument("--plot", default="gh-a")
    ap.add_argument("--device", default="field-node-gh-a-01")
    ap.add_argument("--temp", type=float, help="temperature in °C (omit if not measured)")
    ap.add_argument("--rh", type=float, help="relative humidity in %%")
    ap.add_argument("--soil", type=float, help="soil moisture in %%")
    ap.add_argument("--event-id", help="unique id per reading (default: random); reuse to test duplicate protection")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()
    if args.temp is None and args.rh is None and args.soil is None:
        ap.error("give at least one of --temp, --rh, --soil")
    for i in range(args.repeat):
        payload = {
            "plot_id": args.plot,
            "device_id": args.device,
            "event_id": args.event_id or f"{args.device}-{uuid.uuid4().hex[:12]}",
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "temperature_c": args.temp,
            "humidity_pct": args.rh,
            "soil_moisture_pct": args.soil,
        }
        status, body = post(args.url, payload)
        print(f"[{i + 1}/{args.repeat}] HTTP {status}: {json.dumps(body)[:300]}")
        if status >= 400:
            return 1
        if i + 1 < args.repeat:
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
