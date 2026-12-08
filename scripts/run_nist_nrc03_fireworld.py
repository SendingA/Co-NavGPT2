"""Independent Test 03 FireWorld prediction. Reads only the frozen case input, not the optical targets."""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nist_nrc03_fireworld_case import build_case
from scripts.nist_nrc03_beam import BeamProbe

DECK = ROOT / "data/raw/nist_nrc_test03_transmission/NIST_NRC_03.fds"
OUT = ROOT / "outputs/validation/nist_nrc_test03_fireworld"
DECK_SHA = "b4b9a7f6f4dc1ca18e93bf04e698e6075ad2ca66aab6794069ba46e4083e509d"
DT, VOXEL, SAVE_DT = 0.5, 0.15, 10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialize(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                      default=lambda x: x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)) + "\n"


def main():
    if sha(DECK) != DECK_SHA:
        raise ValueError("Unexpected Test 03 deck; aborting.")
    case = build_case(DECK, voxel_m=VOXEL)
    world = case.world
    probe = BeamProbe(world, *case.beam_world_m)
    OUT.mkdir(exist_ok=True, parents=True)
    sources = ["scripts/run_nist_nrc03_fireworld.py", "scripts/nist_nrc03_fireworld_case.py",
               "scripts/nist_nrc03_beam.py", "utils/fire_world/propagation.py",
               "utils/fire_world/voxel_world.py", "utils/fire_world/templates.py",
               "utils/fire_sensors/voxel_render.py", "utils/fire_sensors/config.py"]
    manifest = {
        "input_deck": str(DECK.relative_to(ROOT)), "input_deck_sha256": DECK_SHA,
        "geometry_and_source": case.manifest, "probe": probe.manifest,
        "dt_s": DT, "voxel_m": VOXEL, "output_interval_s": SAVE_DT,
        "grid_shape_xyz_y_up": world.shape, "duration_s": case.duration_s,
        "field_precision": "native float32 dynamical state; cast snapshots via float16 as in run_propagation before sampling",
        "trapezoid_diagnostic": "same predicted field and physical endpoints; geometric trapezoidal weights in place of native endpoint weights",
        "independence": "predictor consumes static deck geometry and prescribed source schedule only; no measured or FDS output time series or fitted parameters",
        "code_sha256": {p: sha(ROOT / p) for p in sources},
    }
    (OUT / "fireworld_setup.json").write_text(serialize(manifest))
    writing = OUT / "fireworld_beam.partial.csv"
    final = OUT / "fireworld_beam.csv"
    print(f"Running {world.shape} at {VOXEL} m and {DT} s steps; registered probe {case.beam_world_m}", flush=True)
    if case.duration_s != 1800 or SAVE_DT / DT != int(SAVE_DT / DT):
        raise ValueError("Unexpected benchmark timing.")
    tic = time.monotonic()
    with writing.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "fireworld_pct_per_m", "fireworld_trapezoid_pct_per_m",
                         "room_max_smoke_unitless", "room_max_temp_c"])
        for i in range(1 + int(case.duration_s / DT)):
            t = i * DT
            if i:
                case.step(DT, t)
            if i % int(SAVE_DT / DT):
                continue
            # Match the native timeline storage path without saving large 4-D field arrays.
            smoke = np.asarray(world.smoke, dtype=np.float16)
            flame = np.asarray(world.flame, dtype=np.float16)
            temp = np.clip(world.temp, -50., 1500.).astype(np.float16)
            native, trapezoid = probe.transmissions(smoke, flame, temp, t)
            mx_s, mx_t = float(np.max(smoke)), float(np.max(temp))
            if not (np.all(np.isfinite([native, trapezoid, mx_s, mx_t]))
                    and 0 <= native <= 100.001 and 0 <= trapezoid <= 100.001):
                raise ValueError(f"Invalid observable or field at {t}s")
            writer.writerow([t, float(native), float(trapezoid), mx_s, mx_t])
            stream.flush()
            if t % 300 == 0:
                print(f"t={t:.0f}/{case.duration_s:.0f}s; elapsed {time.monotonic()-tic:.1f}s", flush=True)
    writing.replace(final)
    print(f"Completed full independent prediction: {final}", flush=True)


if __name__ == "__main__":
    main()
