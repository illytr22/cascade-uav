"""
Experiment E3: USB Camera Cold/Warm Wake-up Latency & Usable Frame Detection (Raspberry Pi 5)
=============================================================================================
Measures BOTH:
  1. First raw frame arrival (pulls GPIO_FIRST_FRAME HIGH if configured)
  2. First USABLE frame (auto-exposure / AGC settled: mean brightness >= min_luma and
     frame-to-frame luma delta <= settle_delta after min_warmup_frames) -> pulls GPIO_DONE HIGH!

Usage:
  python3 e3_camera_wakeup.py --hub 1-1 --port 3 --device /dev/video0 --cold-boot --trials 20 --gpio-done 27
  python3 e3_camera_wakeup.py --dry-run --trials 3
"""

import os
import sys
import time
import csv
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from hw_common import Pi5GpioPin, uhubctl_set_power, wait_for_video_device


def run_single_trial(args, gpio_done: Pi5GpioPin, gpio_first: Pi5GpioPin, trial_idx: int):
    gpio_done.low()
    if gpio_first is not None:
        gpio_first.low()

    if args.cold_boot:
        uhubctl_set_power(args.hub, args.port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
        time.sleep(args.off_settle_s)

    t_start = time.perf_counter()
    if args.cold_boot:
        uhubctl_set_power(args.hub, args.port, "on", use_sudo=not args.no_sudo, dry_run=args.dry_run)
        if not args.dry_run:
            wait_for_video_device(args.device, timeout_s=5.0, poll_ms=5.0)
    t_usb_ready = time.perf_counter()

    frames_until_usable = 0
    usable_found = False
    if args.dry_run:
        time.sleep(0.03)
        t_open = time.perf_counter()
        time.sleep(0.04)
        if gpio_first is not None:
            gpio_first.high()
        t_first_frame = time.perf_counter()
        time.sleep(0.08)
        frames_until_usable = 4
        usable_found = True
        gpio_done.high()
        t_usable_frame = time.perf_counter()
        time.sleep(0.01)
        gpio_done.low()
        if gpio_first is not None:
            gpio_first.low()
    else:
        import cv2
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {args.device}")
        t_open = time.perf_counter()

        t_first_frame = None
        t_usable_frame = None
        prev_luma = None
        try:
            for f_idx in range(1, args.max_frames + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                now = time.perf_counter()
                if t_first_frame is None:
                    t_first_frame = now
                    if gpio_first is not None:
                        gpio_first.high()

                luma = float(np.mean(frame))
                delta = abs(luma - prev_luma) if prev_luma is not None else 999.0
                prev_luma = luma

                # Usable frame criterion: non-black + AE settled after min_warmup_frames
                if f_idx >= args.min_warmup_frames and luma >= args.min_luma and delta <= args.settle_delta:
                    t_usable_frame = now
                    frames_until_usable = f_idx
                    usable_found = True
                    gpio_done.high()
                    break

            # On timeout (no usable frame found): do NOT pull GPIO_DONE HIGH; record NaN failure!
            if usable_found:
                time.sleep(0.01)  # 10 ms pulse
                gpio_done.low()
            if gpio_first is not None:
                gpio_first.low()
        finally:
            cap.release()

    return {
        "trial": trial_idx,
        "mode": "cold_boot" if args.cold_boot else "warm_open",
        "device": args.device,
        "usable_found": usable_found,
        "t_usb_enum_ms": round((t_usb_ready - t_start) * 1000.0, 2),
        "t_cam_open_ms": round((t_open - t_usb_ready) * 1000.0, 2),
        "t_first_frame_total_ms": round((t_first_frame - t_start) * 1000.0, 2) if t_first_frame is not None else float("nan"),
        "t_usable_frame_total_ms": round((t_usable_frame - t_start) * 1000.0, 2) if usable_found else float("nan"),
        "frames_until_usable": frames_until_usable if usable_found else -1,
    }


def main():
    parser = argparse.ArgumentParser(description="E3 USB Camera Wake-up Latency Benchmark")
    parser.add_argument("--hub", type=str, default="1-1", help="uhubctl hub location")
    parser.add_argument("--port", type=str, default="3", help="uhubctl USB port number")
    parser.add_argument("--device", type=str, default="/dev/video0", help="V4L2 video device path")
    parser.add_argument("--cold-boot", action="store_true", help="Power-cycle USB port via uhubctl before each trial")
    parser.add_argument("--off-settle-s", type=float, default=1.0, help="Seconds powered off before wake")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--min-warmup-frames", type=int, default=3, help="Min frames before checking AE stability")
    parser.add_argument("--min-luma", type=float, default=15.0, help="Min mean pixel intensity (0-255) for non-black frame")
    parser.add_argument("--settle-delta", type=float, default=3.0, help="Max frame-to-frame luma change for AE settled")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--gpio-first", type=int, default=22, help="BCM GPIO pin for first raw frame (-1 to disable)")
    parser.add_argument("--gpio-done", type=int, default=27, help="BCM GPIO pin for GPIO_DONE (first usable frame)")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--no-sudo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-csv", type=str, default="e3_camera_wakeup_log.csv")
    args = parser.parse_args()

    gpio_done = Pi5GpioPin(args.gpio_done, dry_run=args.dry_run)
    gpio_first = Pi5GpioPin(args.gpio_first, dry_run=args.dry_run) if args.gpio_first >= 0 else None
    rows = []
    try:
        for i in range(args.trials):
            r = run_single_trial(args, gpio_done, gpio_first, i)
            rows.append(r)
            status = f"{r['t_usable_frame_total_ms']:6.1f} ms (frames={r['frames_until_usable']})" if r["usable_found"] else "TIMEOUT (NaN)"
            print(f"[E3 Trial {i:02d}] usb={r['t_usb_enum_ms']:6.1f} ms | first_frame={r['t_first_frame_total_ms']:6.1f} ms | "
                  f"usable_frame={status}")
    finally:
        gpio_done.close()
        if gpio_first is not None:
            gpio_first.close()

    n_ok = sum(1 for r in rows if r["usable_found"])
    n_fail = len(rows) - n_ok
    valid_ms = [r["t_usable_frame_total_ms"] for r in rows if r["usable_found"]]
    mean_s = f"{np.mean(valid_ms):.1f} ms" if valid_ms else "N/A"
    print(f"📊 E3 Summary: {n_ok}/{len(rows)} succeeded, {n_fail} timed out (NaN) | valid usable mean = {mean_s}")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"✅ Saved E3 log to {args.out_csv}")


if __name__ == "__main__":
    main()
