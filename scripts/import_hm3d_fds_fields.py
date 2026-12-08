#!/usr/bin/env python3
"""Export a completed HM3D FDS run as a separate, replayable FireWorld timeline."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.fire_world.fds_fields import DEFAULT_HRR_CAP, DEFAULT_K_EXT, import_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="geometry case.json next to solid.npy and input deck")
    parser.add_argument("--run-dir", type=Path, required=True, help="completed output of the project's official FDS runner")
    parser.add_argument("--out-root", type=Path, required=True, help="separate timeline root; existing plans are protected")
    parser.add_argument("--smoke-k-ext", type=float, default=DEFAULT_K_EXT, help="render scale [1/m]; match the voxel sensor setting")
    parser.add_argument("--hrrpuv-display-cap", type=float, default=DEFAULT_HRR_CAP, help="render scale [kW/m3], physical fields stay uncapped")
    args = parser.parse_args()
    print(import_case(args.manifest, args.run_dir, args.out_root, args.smoke_k_ext, args.hrrpuv_display_cap))


if __name__ == "__main__":
    main()
