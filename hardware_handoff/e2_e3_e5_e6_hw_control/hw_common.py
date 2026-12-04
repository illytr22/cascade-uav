"""
Common Raspberry Pi 5 Hardware Utilities for Experiments E2, E3, E5, E6
=======================================================================
- GPIO output using Pi 5 compatible `gpiozero` (lgpio backend) or `gpiod`
  (NOTE: Legacy `RPi.GPIO` does NOT work on Raspberry Pi 5 RP1 chip!)
- USB port power switching via `uhubctl` (requires PPPS-capable hub / Pi 5 USB ports)
- Clean `--dry-run` mode so scripts can be syntax- and logic-tested on any Linux host
"""

import os
import glob
import time
import subprocess


class Pi5GpioPin:
    """Pi 5 compatible GPIO output pin (prefers gpiozero/lgpio, falls back to gpiod or dry-run)."""

    def __init__(self, bcm_pin: int, dry_run: bool = False, chip: str = "/dev/gpiochip4"):
        self.bcm_pin = bcm_pin
        self.dry_run = dry_run
        self._backend = "dry_run"
        self._dev = None
        self._req = None

        if dry_run:
            return

        # 1. Try gpiozero (recommended on Raspberry Pi OS Bookworm / Pi 5 with python3-lgpio)
        try:
            from gpiozero import DigitalOutputDevice
            self._dev = DigitalOutputDevice(bcm_pin, initial_value=False)
            self._backend = "gpiozero"
            return
        except Exception:
            pass

        # 2. Try libgpiod (v2 API)
        try:
            import gpiod
            from gpiod.line import Direction, Value
            self._gpiod = gpiod
            self._val_hi = Value.ACTIVE
            self._val_lo = Value.INACTIVE
            self._req = gpiod.request_lines(
                chip,
                consumer="cascade-uav-hw",
                config={bcm_pin: gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.INACTIVE)},
            )
            self._backend = "gpiod_v2"
            return
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize Pi 5 GPIO BCM {bcm_pin}. "
                f"Install `python3-gpiozero python3-lgpio` (or `python3-libgpiod`), "
                f"or pass `--dry-run`. Underlying error: {e}"
            )

    def high(self):
        if self._backend == "gpiozero":
            self._dev.on()
        elif self._backend == "gpiod_v2":
            self._req.set_value(self.bcm_pin, self._val_hi)

    def low(self):
        if self._backend == "gpiozero":
            self._dev.off()
        elif self._backend == "gpiod_v2":
            self._req.set_value(self.bcm_pin, self._val_lo)

    def pulse(self, width_ms: float = 5.0):
        self.high()
        time.sleep(width_ms / 1000.0)
        self.low()

    def close(self):
        if self._backend == "gpiozero" and self._dev is not None:
            self._dev.off()
            self._dev.close()
        elif self._backend == "gpiod_v2" and self._req is not None:
            self._req.set_value(self.bcm_pin, self._val_lo)
            self._req.release()


def uhubctl_set_power(hub: str, port: str, action: str, use_sudo: bool = True, dry_run: bool = False):
    """
    Control USB port power via `uhubctl`.
      action: "on", "off", or "cycle"
      hub   : e.g. "1-1" or "3" (discover with `sudo uhubctl`)
      port  : e.g. "1" or "2"
    """
    assert action in ("on", "off", "cycle"), f"Invalid uhubctl action: {action}"
    cmd = (["sudo"] if use_sudo else []) + ["uhubctl", "-l", str(hub), "-p", str(port), "-a", action]
    if dry_run:
        print(f"[DRY-RUN] {' '.join(cmd)}")
        return 0.0
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return (time.perf_counter() - t0) * 1000.0


def wait_for_video_device(device_path: str = "/dev/video0", timeout_s: float = 5.0, poll_ms: float = 5.0) -> float:
    """Poll until V4L2 video device node appears after USB power-on; returns wait time in ms."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if os.path.exists(device_path):
            return (time.perf_counter() - t0) * 1000.0
        time.sleep(poll_ms / 1000.0)
    raise TimeoutError(f"Camera device {device_path} did not appear within {timeout_s}s after USB power-on.")


def wait_for_rtlsdr_usb(timeout_s: float = 5.0, poll_ms: float = 5.0) -> float:
    """Poll sysfs for Realtek RTL2838/RTL2832 USB VID 0bda after USB power-on; returns wait time in ms."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        for vid_file in glob.glob("/sys/bus/usb/devices/*/idVendor"):
            try:
                with open(vid_file, "r", encoding="utf-8") as f:
                    if f.read().strip().lower() == "0bda":
                        pid_file = os.path.join(os.path.dirname(vid_file), "idProduct")
                        if os.path.exists(pid_file):
                            with open(pid_file, "r", encoding="utf-8") as fp:
                                if fp.read().strip().lower() in ("2838", "2832"):
                                    return (time.perf_counter() - t0) * 1000.0
            except OSError:
                continue
        time.sleep(poll_ms / 1000.0)
    raise TimeoutError(f"RTL-SDR USB device (0bda:2838/2832) did not enumerate within {timeout_s}s.")
