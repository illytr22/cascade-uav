"""
Prepare and verify the official TRIDENT multi-modal drone dataset for Cascade-UAV.

TRIDENT is NOT redistributed in this repository. Download the official ~10 GB dataset
from the TRIDENT authors' Google Drive / GitHub repository:
  https://github.com/trimodaldataset/multi-modal-drone-data

Usage:
  # Option A: Extract downloaded Google Drive .zip files into ./Dataset
  python cascade/prepare_trident_dataset.py --zip-dir /path/to/downloaded_zips --out-dir ./Dataset

  # Option B: Symlink an already-extracted TRIDENT dataset directory and verify alignment
  python cascade/prepare_trident_dataset.py --existing-dir /path/to/TRIDENT/dataset --out-dir ./Dataset
"""

import os
import sys
import glob
import zipfile
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from cascade.p1_improve_deployable_gate import get_ordered_all_samples


def verify_dataset(dataset_dir):
    expected_modalities = ["Audio", "RF_Spectrograms", "Video"]
    for mod in expected_modalities:
        p = os.path.join(dataset_dir, mod)
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Missing modality directory: {p}")

    n_wav = len(glob.glob(os.path.join(dataset_dir, "Audio", "**", "*.wav"), recursive=True))
    n_rf = len(glob.glob(os.path.join(dataset_dir, "RF_Spectrograms", "**", "*.jpg"), recursive=True))
    n_vid = len(glob.glob(os.path.join(dataset_dir, "Video", "**", "*.jpg"), recursive=True))
    samples = get_ordered_all_samples(dataset_dir)
    sessions = sorted(set(s["group"] for s in samples))
    n_drone = sum(int(s["label"] == 1) for s in samples)
    n_bg = sum(int(s["label"] == 0) for s in samples)

    print("=== TRIDENT Dataset Verification ===")
    print(f"  Directory       : {os.path.abspath(dataset_dir)}")
    print(f"  Audio (.wav)    : {n_wav} (expected 277)")
    print(f"  RF (.jpg)       : {n_rf} (expected 11,321)")
    print(f"  Video (.jpg)    : {n_vid} (expected 83,100)")
    print(f"  Aligned clips   : {len(samples)} ({n_drone} Drone / {n_bg} Background across {len(sessions)} sessions)")
    assert len(samples) == 277, f"Expected 277 aligned clips, found {len(samples)}!"
    assert len(sessions) == 31, f"Expected 31 sessions, found {len(sessions)}!"
    print("✅ Dataset structure and 277-clip tri-modal alignment verified!")


def main():
    parser = argparse.ArgumentParser(description="Prepare and verify TRIDENT dataset for Cascade-UAV")
    parser.add_argument("--zip-dir", type=str, default=None, help="Directory containing downloaded TRIDENT .zip archives")
    parser.add_argument("--existing-dir", type=str, default=None, help="Existing extracted TRIDENT directory containing Audio/, RF_Spectrograms/, Video/")
    parser.add_argument("--out-dir", type=str, default=os.path.join(parent_dir, "Dataset"), help="Target dataset directory (default: ./Dataset)")
    args = parser.parse_args()

    if args.zip_dir:
        zips = sorted(glob.glob(os.path.join(args.zip_dir, "*.zip")))
        if not zips:
            raise FileNotFoundError(f"No .zip files found in {args.zip_dir}")
        os.makedirs(args.out_dir, exist_ok=True)
        for z in zips:
            print(f"Extracting {os.path.basename(z)} -> {args.out_dir} ...")
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(args.out_dir)
    elif args.existing_dir:
        src = os.path.abspath(args.existing_dir)
        dst = os.path.abspath(args.out_dir)
        if os.path.lexists(dst):
            if os.path.islink(dst):
                os.unlink(dst)
            else:
                print(f"Target {dst} already exists; verifying in place.")
        if not os.path.exists(dst):
            os.symlink(src, dst)
            print(f"Created symlink: {dst} -> {src}")

    verify_dataset(args.out_dir)


if __name__ == "__main__":
    main()
