"""
Experiment E2: RTL-SDR Cold/Warm Wake-up Latency & GPIO_DONE Trigger (Raspberry Pi 5)
=====================================================================================
Measures exact per-stage wake-up time:
  1. USB power-on via `uhubctl` (if --cold-boot) + kernel USB enumeration wait
  2. `pyrtlsdr.RtlSdr()` open
  3. PLL frequency tuning & sample rate configuration
  4. First IQ sample buffer read -> immediately pull GPIO_DONE HIGH for oscilloscope/power-meter capture

IMPORTANT HARDWARE NOTE:
  RTL-SDR Blog V4 (R828D tuner) supports ~24 MHz to ~1,766 MHz.
  It CANNOT natively tune to 2,441.5 MHz (2.4 GHz ISM) without a downconverter!
  Default --freq-mhz is set to 1500.0 MHz (valid in-band PLL lock for USB/SDR wake-up
  and power characterization). Passing > 1766 MHz will trigger a warning/error on RTL-SDR V4.

Usage:
  python3 e2_rtlsdr_wakeup.py --hub 1-1 --port 2 --cold-boot --trials 20 --gpio-done 17
  python3 e2_rtlsdr_wakeup.py --dry-run --trials 3
"""

import os
import sys
import time
import csv
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from hw_common import Pi5GpioPin, uhubctl_set_power, wait_for_rtlsdr_usb


def run_single_trial(args, gpio_done: Pi5GpioPin, trial_idx: int):
    gpio_done.low()
    if args.cold_boot:
        uhubctl_set_power(args.hub, args.port, "off", use_sudo=not args.no_sudo, dry_run=args.dry_run)
        time.sleep(args.off_settle_s)

    t_start = time.perf_counter()
    if args.cold_boot:
        uhubctl_set_power(args.hub, args.port, "on", use_sudo=not args.no_sudo, dry_run=args.dry_run)
        if not args.dry_run:
            wait_for_rtlsdr_usb(timeout_s=5.0, poll_ms=5.0)
    t_usb_ready = time.perf_counter()

    if args.dry_run:
        time.sleep(0.02)
        t_open = time.perf_counter()
        time.sleep(0.01)
        t_tuned = time.perf_counter()
        time.sleep(0.01)
        gpio_done.high()
        t_first_buf = time.perf_counter()
        time.sleep(0.01)
        gpio_done.low()
    else:
        from rtlsdr import RtlSdr
        sdr = RtlSdr()
        t_open = time.perf_counter()
        try:
            sdr.sample_rate = args.sample_rate_hz
            sdr.center_freq = args.freq_mhz * 1e6
            sdr.gain = "auto" if args.gain == "auto" else float(args.gain)
            t_tuned = time.perf_counter()

            _ = sdr.read_samples(args.num_samples)
            gpio_done.high()
            t_first_buf = time.perf_counter()
            time.sleep(0.01)  # 10 ms HIGH pulse for oscilloscope / logic analyzer
            gpio_done.low()
        finally:
            sdr.close()

    return {
        "trial": trial_idx,
        "mode": "cold_boot" if args.cold_boot else "warm_open",
        "freq_mhz": args.freq_mhz,
        "sample_rate_hz": args.sample_rate_hz,
        "num_samples": args.num_samples,
        "t_usb_enum_ms": round((t_usb_ready - t_start) * 1000.0, 2),
        "t_sdr_open_ms": round((t_open - t_usb_ready) * 1000.0, 2),
        "t_pll_tune_ms": round((t_tuned - t_open) * 1000.0, 2),
        "t_first_buf_ms": round((t_first_buf - t_tuned) * 1000.0, 2),
        "t_total_done_ms": round((t_first_buf - t_start) * 1000.0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="E2 RTL-SDR Wake-up Latency Benchmark")
    parser.add_argument("--hub", type=str, default="1-1", help="uhubctl hub location (check `sudo uhubctl`)")
    parser.add_argument("--port", type=str, default="2", help="uhubctl USB port number")
    parser.add_argument("--cold-boot", action="store_true", help="Power-cycle USB port via uhubctl before each trial")
    parser.add_argument("--off-settle-s", type=float, default=1.0, help="Seconds to stay powered off before wake")
    parser.add_argument("--freq-mhz", type=float, default=1500.0,
                        help="Center frequency in MHz (RTL-SDR V4 max ~1766 MHz; 2441.5 MHz requires downconverter)")
    parser.add_argument("--sample-rate-hz", type=float, default=2.4e6, help="RTL-SDR sample rate in Hz")
    parser.add_argument("--gain", type=str, default="auto", help="Gain in dB or 'auto'")
    parser.add_argument("--num-samples", type=int, default=65536, help="First IQ buffer size (samples)")
    parser.add_argument("--gpio-done", type=int, default=17, help="Pi 5 BCM GPIO pin for GPIO_DONE")
    parser.add_argument("--trials", type=int, default=20, help="Number of repeated wake-up trials")
    parser.add_argument("--no-sudo", action="store_true", help="Run uhubctl without sudo")
    parser.add_argument("--dry-run", action="store_true", help="Simulate hardware calls without RTL-SDR/GPIO")
    parser.add_argument("--out-csv", type=str, default="e2_rtlsdr_wakeup_log.csv")
    args = parser.parse_args()

    if args.freq_mhz > 1766.0:
        print(f"⚠️  WARNING: --freq-mhz={args.freq_mhz} exceeds RTL-SDR V4 (R828D) ceiling (~1766 MHz)! "
              f"Use <= 1700 MHz unless using a 2.4 GHz-capable SDR or downconverter.")

    gpio_done = Pi5GpioPin(args.gpio_done, dry_run=args.dry_run)
    rows = []
    try:
        for i in range(args.trials):
            r = run_single_trial(args, gpio_done, i)
            rows.append(r)
            print(f"[E2 Trial {i:02d}] usb={r['t_usb_enum_ms']:6.1f} ms | open={r['t_sdr_open_ms']:5.1f} ms | "
                  f"tune={r['t_pll_tune_ms']:5.1f} ms | buf={r['t_first_buf_ms']:5.1f} ms | TOTAL={r['t_total_done_ms']:6.1f} ms")
    finally:
        gpio_done.close()

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"✅ Saved E2 log to {args.out_csv}")


if __name__ == "__main__":
    main()
