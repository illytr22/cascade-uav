import csv
import hashlib
import time
from collections import Counter
from pathlib import Path

reference = Path("t4_reference.py")
expected = "46e9a1d4832ba66770c1a7c0729ffccb0dc8249b261ac8a1c08f5623b67a52c1"
if hashlib.sha256(reference.read_bytes()).hexdigest() != expected:
    raise SystemExit("STOP: reference script checksum differs")

from t4_reference import cam, rf, health, mark, wait_until, rows as t4_rows

with open("schedule.csv", newline="") as f:
    rows = list(csv.DictReader(f))

counts = Counter(row["event_type"] for row in rows)
if counts != {"CAM_ONLY": 53, "CAM_THEN_RF": 9, "SLEEP": 118}:
    raise SystemExit(f"STOP: unexpected T5 schedule: {counts}")

for i, (row, ref) in enumerate(zip(rows, t4_rows)):
    if (float(row["timestamp_s"]) != 10*i
            or float(row["hold_s"]) != float(ref["hold_s"])
            or (row["event_type"] == "SLEEP") != (ref["event_type"] == "SLEEP")):
        raise SystemExit(f"STOP: schedule mismatch at window {i}")

usb = Path("/sys/bus/usb/devices")
ports = {"1-1.4": ("1d5b", "0104"), "1-1.3": ("214b", "7250"),
         "1-1.3.2": ("0bda", "2838"), "1-1.3.4": ("1b3f", "2008")}

def usb_numbers():
    numbers = []
    for port, ids in ports.items():
        dev = usb / port
        actual = tuple((dev / key).read_text().strip()
                       for key in ("idVendor", "idProduct"))
        if actual != ids:
            raise RuntimeError(f"Unexpected USB device at {port}")
        numbers.append((dev / "devnum").read_text().strip())
    return numbers

initial = usb_numbers()
camera = Path("/dev/v4l/by-id/usb-webcam_webcam_AN20200825001-video-index0")
if not camera.exists() or camera.resolve() != Path("/dev/video0"):
    raise SystemExit("STOP: webcam capture path has changed")

health()
print("Setup verified. Start filming both USB meters and the Pi clock.", flush=True)
input("When the recording is running, press Enter to begin the 2-minute baseline: ")
mark("BASELINE START | sensors connected, acquisition idle")
time.sleep(120)

with open("events.csv", "x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "event_type", "scheduled_s", "wall_clock_unix",
                     "start_s", "end_s", "cam_ms", "rf_ms", "hold_s", "status"])
    t0 = time.monotonic()
    mark("START - READ WALL kWh NOW")
    late = 0
    worst = 0.0
    for i, row in enumerate(rows):
        target = float(row["timestamp_s"])
        event = row["event_type"]
        hold = float(row["hold_s"])
        wait_until(t0 + target)
        start = time.monotonic() - t0
        wall = time.time()
        cam_ms = rf_ms = None
        try:
            if usb_numbers() != initial:
                raise RuntimeError("USB numbering changed")
            if event != "SLEEP":
                a = time.monotonic()
                cam()
                cam_ms = (time.monotonic() - a) * 1000
                if event == "CAM_THEN_RF":
                    a = time.monotonic()
                    rf()
                    rf_ms = (time.monotonic() - a) * 1000
                time.sleep(0.010 + hold)
            if usb_numbers() != initial:
                raise RuntimeError("USB numbering changed")
        except Exception as exc:
            writer.writerow([i, event, target, wall, start, time.monotonic()-t0,
                             cam_ms, rf_ms, hold, str(exc)])
            f.flush()
            mark(f"INCOMPLETE at window {i}: {exc}")
            raise
        end = time.monotonic() - t0
        writer.writerow([i, event, target, wall, start, end, cam_ms, rf_ms, hold, "ok"])
        f.flush()
        late += int(end > target + 10)
        worst = max(worst, start - target)
        if (i + 1) % 30 == 0:
            mark(f"{i+1}/180 events processed")

    wait_until(t0 + 1800)
    mark(f"END - READ WALL kWh NOW | {time.monotonic()-t0:.3f} seconds")
    mark(f"FINISHED: 180 events, 62 camera captures, 9 SDR reads | "
         f"{late} windows over deadline | maximum start delay {worst:.3f} s")
health()
