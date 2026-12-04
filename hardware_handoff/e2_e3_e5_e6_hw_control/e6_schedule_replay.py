"""
Experiment E6: Schedule-Driven Cascade Wake-up Replay (Raspberry Pi 5)
======================================================================
Reads `e6_schedule_paper_180win.csv` (`timestamp_s, event_type, hold_s`) and replays
physical sensor wake-up sequences while recording exact wall-clock timestamps and
pulsing GPIO_DONE for synchronized power-meter analysis.

Supports BOTH test modes required by the hardware validation plan:
  - `--mode cold` (default): Powers USB ports OFF via `uhubctl` between wake-ups
    (measures true cold-boot power savings & USB re-enumeration overhead).
  - `--mode warm`: Keeps USB ports powered ON continuously (standby between wake-ups)
    and only opens/reads/closes the SDR & camera drivers during wake events.

Supported `event_type` values in schedule CSV:
  - RF_ONLY     : Wake SDR -> read IQ -> hold `hold_s` -> release (cold: USB off)
  - CAM_ONLY    : Wake Camera -> grab frames -> hold `hold_s` -> release (cold: USB off)
  - RF_THEN_CAM : Wake SDR -> read IQ -> wake Camera -> grab frames -> hold -> release
  - SLEEP       : Idle window (cold: ensure USB off; warm: keep standby)

Usage:
  python3 e6_schedule_replay.py --schedule e6_schedule_paper_180win.csv --mode cold --rf-hub 1-1 --rf-port 2 --cam-hub 1-1 --cam-port 3
  python3 e6_schedule_replay.py --schedule e6_schedule_paper_180win.csv --mode warm --rf-hub 1-1 --rf-port 2 --cam-hub 1-1 --cam-port 3
  python3 e6_schedule_replay.py --schedule e6_schedule_paper_180win.csv --mode warm --dry-run --max-events 5
"""

import os
import sys
import csv
import time
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from hw_common import Pi5GpioPin, uhubctl_set_power, wait_for_rtlsdr_usb, wait_for_video_device


def wake_rf(args):
    t0 = time.perf_counter()
    if args.mode == "cold":
        uhubctl_set_power(args.rf_hub, args.rf_port, "on", use_sudo=not args.no_sudo, dry_run=args.dry_run)
    if args.dry_run:
        time.sleep(0.03 if args.mode == "cold" else 0.01)
    else:
        if args.mode == "cold":
            wait_for_rtlsdr_usb(timeout_s=5.0, poll_ms=5.0)
        from rtlsdr import RtlSdr
        sdr = RtlSdr()
        try:
            sdr.sample_rate = 2.4e6
            sdr.center_freq = args.freq_mhz * 1e6
            sdr.gain = "auto"
            _ = sdr.read_samples(65536)
        finally:
            sdr.close()
    return (time.perf_counter() - t0) * 1000.0


def wake_cam(args):
    t0 = time.perf_counter()
    if args.mode == "cold":
        uhubctl_set_power(args.cam_hub, args.cam_port, "on", use_sudo=not args.no_sudo, dry_run=args.dry_run)
    if args.dry_run:
        time.sleep(0.05 if args.mode == "cold" else 0.015)
    else:
        if args.mode == "cold":
            wait_for_video_device(args.cam_device, timeout_s=5.0, poll_ms=5.0)
        import cv2
        cap = cv2.VideoCapture(args.cam_device, cv2.CAP_V4L2)
        try:
            for _ in range(4):
                cap.read()
        finally:
            cap.release()
    return (time.perf_counter() - t0) * 1000.0


def main():
    parser = argparse.ArgumentParser(description="E6 Schedule-Driven Hardware Wake-up Replay (Cold & Warm Modes)")
    parser.add_argument("--schedule", type=str, default=os.path.join(SCRIPT_DIR, "e6_schedule_paper_180win.csv"),
                        help="Input E6 schedule CSV (default: e6_schedule_paper_180win.csv)")
    parser.add_argument("--mode", type=str, choices=["cold", "warm"], default="cold",
                        help="'cold' power-cycles USB ports via uhubctl; 'warm' keeps USB ports powered on (standby)")
    parser.add_argument("--rf-hub", type=str, default="1-1")
    parser.add_argument("--rf-port", type=str, default="2")
    parser.add_argument("--cam-hub", type=str, default="1-1")
    parser.add_argument("--cam-port", type=str, default="3")
    parser.add_argument("--cam-device", type=str, default="/dev/video0")
    parser.add_argument("--freq-mhz", type=float, default=1500.0)
    parser.add_argument("--gpio-done", type=int, default=17)
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="Scale timestamps/hold_s (1.0 = real-time; e.g. 0.01 for fast dry-run)")
    parser.add_argument("--max-events", type=int, default=0, help="Limit number of events (0 = all)")
    parser.add_argument("--no-sudo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-csv", type=str, default="")
    args = parser.parse_args()

    if not args.out_csv:
        args.out_csv = f"e6_replay_log_{args.mode}.csv"

    with open(args.schedule, "r", encoding="utf-8") as f:
        events = list(csv.DictReader(f))
    if args.max_events > 0:
        events = events[:args.max_events]

    gpio_done = Pi5GpioPin(args.gpio_done, dry_run=args.dry_run)
    logs = []

    # Initial USB power state
    init_action = "off" if args.mode == "cold" else "on"
    uhubctl_set_power(args.rf_hub, args.rf_port, init_action, use_sudo=not args.no_sudo, dry_run=args.dry_run)
    uhubctl_set_power(args.cam_hub, args.cam_port, init_action, use_sudo=not args.no_sudo, dry_run=args.dry_run)
    if args.mode == "warm" and not args.dry_run:
        wait_for_rtlsdr_usb(timeout_s=5.0, poll_ms=5.0)
        wait_for_video_device(args.cam_device, timeout_s=5.0, poll_ms=5.0)

    t_epoch = time.perf_counter()
    try:
        for idx, ev in enumerate(events):
            target_s = float(ev["timestamp_s"]) * args.time_scale
            etype = ev["event_type"].strip().upper()
            hold_s = float(ev.get("hold_s", 9.0)) * args.time_scale

            wait_s = target_s - (time.perf_counter() - t_epoch)
            if wait_s > 0:
                time.sleep(wait_s)

            t_actual_start = time.perf_counter() - t_epoch
            rf_ms, cam_ms = 0.0, 0.0

            if etype == "RF_ONLY":
                rf_ms = wake_rf(args)
                gpio_done.pulse(10.0)
                if hold_s > 0:
                    time.sleep(hold_s)
                if args.mode == "cold":
                    uhubctl_set_power(args.rf_hub, args.rf_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
            elif etype == "CAM_ONLY":
                cam_ms = wake_cam(args)
                gpio_done.pulse(10.0)
                if hold_s > 0:
                    time.sleep(hold_s)
                if args.mode == "cold":
                    uhubctl_set_power(args.cam_hub, args.cam_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
            elif etype == "RF_THEN_CAM":
                rf_ms = wake_rf(args)
                cam_ms = wake_cam(args)
                gpio_done.pulse(10.0)
                if hold_s > 0:
                    time.sleep(hold_s)
                if args.mode == "cold":
                    uhubctl_set_power(args.rf_hub, args.rf_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
                    uhubctl_set_power(args.cam_hub, args.cam_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
            elif etype == "SLEEP":
                if args.mode == "cold":
                    uhubctl_set_power(args.rf_hub, args.rf_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
                    uhubctl_set_power(args.cam_hub, args.cam_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
            else:
                raise ValueError(f"Unknown event_type: {etype}")

            t_end = time.perf_counter() - t_epoch
            row = {
                "event_idx": idx,
                "mode": args.mode,
                "scheduled_s": round(target_s, 4),
                "actual_start_s": round(t_actual_start, 4),
                "actual_end_s": round(t_end, 4),
                "event_type": etype,
                "rf_wake_ms": round(rf_ms, 2),
                "cam_wake_ms": round(cam_ms, 2),
            }
            logs.append(row)
            print(f"[E6-{args.mode.upper()} #{idx:03d} @ {t_actual_start:7.2f}s] {etype:<12} | rf={rf_ms:6.1f} ms | cam={cam_ms:6.1f} ms")
    finally:
        if args.mode == "cold":
            uhubctl_set_power(args.rf_hub, args.rf_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
            uhubctl_set_power(args.cam_hub, args.cam_port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
        gpio_done.close()

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0].keys()))
        w.writeheader()
        w.writerows(logs)
    print(f"✅ Saved E6 ({args.mode}) replay log to {args.out_csv}")


if __name__ == "__main__":
    main()
