"""
Experiment E5: USB Port Power Control & Discovery Helper (`uhubctl`)
====================================================================
Usage on Raspberry Pi 5:
  python3 e5_usb_power_control.py --list
  python3 e5_usb_power_control.py --hub 1-1 --port 2 --action off
  python3 e5_usb_power_control.py --hub 1-1 --port 2 --action on
  python3 e5_usb_power_control.py --hub 1-1 --port 2 --action cycle
"""

import os
import sys
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from hw_common import uhubctl_set_power


def main():
    parser = argparse.ArgumentParser(description="E5 USB Port Power Control via uhubctl")
    parser.add_argument("--list", action="store_true", help="List PPPS-capable USB hubs and ports")
    parser.add_argument("--hub", type=str, default="1-1")
    parser.add_argument("--port", type=str, default="2")
    parser.add_argument("--action", type=str, choices=["on", "off", "cycle"], default="on")
    parser.add_argument("--no-sudo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        cmd = ([] if args.no_sudo else ["sudo"]) + ["uhubctl"]
        if args.dry_run:
            print(f"[DRY-RUN] {' '.join(cmd)}")
        else:
            subprocess.run(cmd, check=False)
        return

    dt_ms = uhubctl_set_power(args.hub, args.port, args.action, use_sudo=not args.no_sudo, dry_run=args.dry_run)
    print(f"✅ uhubctl hub={args.hub} port={args.port} action={args.action} done ({dt_ms:.1f} ms)")


if __name__ == "__main__":
    main()
