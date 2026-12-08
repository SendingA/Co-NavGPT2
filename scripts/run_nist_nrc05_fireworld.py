"""Blind Test 05 prediction: frozen Test 03 model, known Test 05 boundary inputs only.

Run from the repo root with the firenav Python environment. Does not access
either held-out target data series. The seal is written on successful completion.
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_nist_nrc03_fireworld as frozen

DECK = ROOT / "data/raw/nist_nrc_test05_transmission/NIST_NRC_05.fds"
SHA = "506659e71336e2f718e9cfad5ed065614a6ae4e4896e3c10d38a7da574f7e181"
OUT = ROOT / "outputs/validation/nist_nrc_test05_fireworld"
FREEZE = frozen.OUT / "fireworld_setup.json"
FREEZE_SHA = "6e26067807dda1003c056a3ebe65df8673be9606a5cca5d102b6a688ac9ca6b2"


def setup():
    if frozen.sha(DECK) != SHA or frozen.sha(FREEZE) != FREEZE_SHA:
        raise ValueError("Changed deck or Test 03 configuration; refusing to predict.")
    freeze = json.loads(FREEZE.read_text())
    for rel, expected in {**freeze["probe"]["local_code_sha256"], **freeze["code_sha256"]}.items():
        if frozen.sha(ROOT / rel) != expected:
            raise ValueError(f"Model or optics changed since Test 03: {rel}")
    # These two pinned decks share the whole geometry, fire command, source,
    # fire pan, optical beam and duration. Reuse the Test 03 constructor
    # unchanged, applying *only* the three physically differing case inputs.
    case = frozen.build_case(frozen.DECK, voxel_m=frozen.VOXEL)
    world = case.world
    if np.any(world.temp != 30.) or np.any(world.smoke) or np.any(world.flame):
        raise ValueError("Unexpected initial state of frozen Test 03 adapter")
    world.temp.fill(28.)
    world.ambient_c = case.sim.ambient = 28.
    case.sim.rules["ambient_temp_c"] = 28.
    # Rasterize prescribed supply/exhaust locations at the two corresponding
    # room walls. The deck's 7.04 is the far face of the nominal 7.05m room.
    # The native solver cannot impose specified pressure or volume flows:
    # unmask wall voxels, but do not introduce an artificial smoke sink.
    xs, ys = [world.origin[i] + (np.arange(world.shape[i]) + .5) * world.voxel for i in (0, 1)]
    vents = []
    for name, xb, side in [
        ("supply", [10.88, 11.58, 0., 0., 2.05, 2.40], 0),
        ("exhaust", [10.88, 11.58, 7.04, 7.04, 2.05, 2.76], -1),
    ]:
        mask = ((xs >= xb[0]) & (xs < xb[1]))[:, None] & ((ys >= xb[4]) & (ys < xb[5]))[None, :]
        if not mask.any() or not world.walls[:, :, side][mask].all():
            raise ValueError(f"Unresolved vent in wall: {name}")
        world.walls[:, :, side][mask] = False
        vents.append({"name": name, "xb_fds_m": xb, "opened_wall_cells": int(mask.sum())})

    probe = frozen.BeamProbe(world, *case.beam_world_m)
    cfg = case.manifest
    cfg.update(input_deck_sha256=SHA, ambient_deg_c=28., native_propagation_rules=case.sim.rules)
    cfg["limitations"] = [s.replace("Test 03", "Test 05") for s in cfg["limitations"]]
    cfg["mechanical_vents_geometry_only"] = vents
    cfg["limitations"].append("Mechanical supply/exhaust positions are present as openings in two walls; "
                              "native solver cannot implement their momentum, volume-flow rates, exhaust "
                              "ramp or net mass exchange. No source/sink or optical offset was added.")
    if probe.manifest != freeze["probe"]:
        raise ValueError("Registered beam or optics changed")
    original_rules = freeze["geometry_and_source"]["native_propagation_rules"]
    if set(original_rules) != set(case.sim.rules) or any(
            original_rules[k] != case.sim.rules[k] for k in original_rules if k != "ambient_temp_c"):
        raise ValueError("Unexpected change to published model parameters")
    if cfg["source"] != freeze["geometry_and_source"]["source"]:
        raise ValueError("Unexpected source change")
    setup = {
        "case": "NIST/NRC Test 05 held-out native prediction",
        "input_deck": str(DECK.relative_to(ROOT)), "input_deck_sha256": SHA,
        "basis_deck": str(frozen.DECK.relative_to(ROOT)), "basis_deck_sha256": frozen.DECK_SHA,
        "frozen_configuration": str(FREEZE.relative_to(ROOT)), "frozen_configuration_sha256": FREEZE_SHA,
        "geometry_and_source": cfg, "probe": probe.manifest,
        "dt_s": frozen.DT, "voxel_m": frozen.VOXEL, "output_interval_s": frozen.SAVE_DT,
        "grid_shape_xyz_y_up": world.shape, "duration_s": case.duration_s,
        "field_precision": freeze["field_precision"], "trapezoid_diagnostic": freeze["trapezoid_diagnostic"],
        "independence": "Prediction reads two static decks plus the frozen Test 03 model manifest. "
                        "It does not read the Test 05 experiment or FDS predictions; no fitted coefficients.",
        "code_sha256": {**freeze["code_sha256"], "scripts/run_nist_nrc05_fireworld.py": frozen.sha(Path(__file__))},
    }
    return case, probe, setup


def main():
    case, probe, manifest = setup()
    OUT.mkdir(exist_ok=True, parents=True)
    setupfile, final, seal = [OUT / name for name in
                              ("fireworld_setup.json", "fireworld_beam.csv", "prediction_seal.json")]
    if any(x.exists() for x in (setupfile, final, seal)):
        raise FileExistsError("Existing Test 05 prediction files; refusing to replace them.")
    setupfile.write_text(frozen.serialize(manifest))
    partial = OUT / "fireworld_beam.partial.csv"
    dt, save_dt = frozen.DT, frozen.SAVE_DT
    if case.duration_s != 1800. or save_dt != 10 or dt != .5:
        raise ValueError("Changed time grid")
    tic = monotonic()
    world = case.world
    with partial.open("x", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "fireworld_pct_per_m", "fireworld_trapezoid_pct_per_m",
                     "room_max_smoke_unitless", "room_max_temp_c"])
        for step in range(1 + int(case.duration_s / dt)):
            t = step * dt
            if step:
                case.step(dt, t)
            if step % int(save_dt / dt):
                continue
            smoke, flame = world.smoke.astype(np.float16), world.flame.astype(np.float16)
            temp = np.clip(world.temp, -50., 1500.).astype(np.float16)
            native, alt = probe.transmissions(smoke, flame, temp, t)
            mx_s, mx_t = float(smoke.max()), float(temp.max())
            if not (np.all(np.isfinite([native, alt, mx_s, mx_t])) and 0 <= native <= 100.001
                    and 0 <= alt <= 100.001):
                raise ValueError(f"Invalid field or probe reading at {t}s")
            wr.writerow([t, float(native), float(alt), mx_s, mx_t])
            if t % 300 == 0:
                f.flush()
                print(f"t={t:.0f}/{case.duration_s:.0f}s, elapsed={monotonic()-tic:.1f}s", flush=True)
    partial.rename(final)
    result = {"completed_utc": datetime.now(timezone.utc).isoformat(), "predicted_rows": 181,
              "beam_sha256": frozen.sha(final), "setup_sha256": frozen.sha(setupfile),
              "note": "Frozen before access to the held-out reference outcomes; primary column fireworld_pct_per_m."}
    seal.write_text(frozen.serialize(result))
    print(frozen.serialize(result), flush=True)


if __name__ == "__main__":
    main()
