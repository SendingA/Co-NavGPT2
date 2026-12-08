"""Independent native-temperature prediction; then run score_multiphysics_heat.py.

Observe the previous, unmodified native NRC runners' saved float16 snapshots
at deck thermocouple positions. Never open EXP or FDS predictions here.
"""
import csv
import json
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import compartment_smoke_cases as cc
from scripts.nist_nrc03_fireworld_case import y_up
from utils.fire_sensors.voxel_render import sample_voxels_trilinear_multi

CASES = ("03", "14", "02")
RAW = ROOT / "data/raw/nrc_multicase_v1"
OUT = ROOT / "outputs/validation/fireworld_three_physics_v1/heat"
PROTOCOL = {
    "cases": CASES, "selection": "centre/open, displaced/open, centre/closed; previous stock native room adapters",
    "windows": "full configured duration (03,14:1800 s; 02:900 s), secondary first 300 s",
    "sample_interval_s": 10, "event": "first of two consecutive 10 s grid samples >=20 C rise",
    "baseline": "each signal at t=0 (interpolation only between adjacent valid samples)",
    "scope": "all 7 thermocouple trees x all 10 heights, matched ID and deck XYZ, native trilinear local temperature proxy vs experimental bead; FDS explicitly THERMOCOUPLE",
    "metrics": "per-probe time-series MAE and signed bias, signed and absolute peak-rise error, threshold hit/miss/false alarm/neither and signed/absolute timing error over paired events; equal probe weight within case, then equal case weight",
    "no_tuning": "No parameter changes. FireWorld v3 smoke-layer observer is not a heat model."
}
def layout(case):
    path = RAW / f"NIST_NRC_{case}.fds"
    if cc.old.sha(path) != cc.DIGEST[case]:
        raise ValueError("Unexpected deck")
    probes = {}
    for line in path.read_text().splitlines():
        m = re.search(r"ID='Tr ([1-7])-(\d+)'", line)
        if not m: continue
        if "QUANTITY='THERMOCOUPLE'" not in line or "RELATIVE" in line:
            raise ValueError(line)
        key = tuple(map(int, m.groups()))
        if key in probes: raise ValueError("duplicate TC")
        probes[key] = cc.nums(line, "XYZ", 3)
    if set(probes) != {(i,j) for i in range(1,8) for j in range(1,11)}:
        raise ValueError("Incomplete deck tree")
    return dict(sorted(probes.items()))

def predict(case):
    cfg, probes = cc.get_case(case), layout(case)
    seal = OUT / f"prediction_{case}.json"
    pred = OUT / f"prediction_{case}.csv"
    if seal.exists():
        meta = json.loads(seal.read_text())
        if (meta["prediction_sha256"] != cc.old.sha(pred)
                or meta["predictor_sha256"] != cc.old.sha(Path(__file__))):
            raise ValueError("Prediction lock mismatch")
        return case
    points = y_up(list(probes.values())).astype(np.float32)
    tags = [f"Tree {i}-{j}" for i,j in probes]
    with tempfile.TemporaryDirectory() as tmp, pred.with_suffix(".partial.csv").open("w", newline="") as out:
        writer = csv.writer(out); writer.writerow(["time_s", *tags]); count = 0
        class RecordingBeam(cc.old.BeamProbe):
            def __init__(self, w, *args):
                super().__init__(w, *args); self.thermal_world = w
                wall = sample_voxels_trilinear_multi([w.walls], points, w.origin, w.voxel)[0]
                if np.any(wall != 0): raise ValueError("TC stencil contains a solid")
            def transmissions(self, smoke, flame, temp, time_s):
                nonlocal count
                w = self.thermal_world
                sampled = sample_voxels_trilinear_multi([temp], points, w.origin, w.voxel)[0]
                if not np.isfinite(sampled).all(): raise ValueError("Invalid native temperature")
                writer.writerow([time_s,*sampled.tolist()]); count += 1
                if time_s % 300 == 0:
                    out.flush(); print(f"NRC {case}: {time_s:.0f}/{cfg.duration_s:.0f} s", flush=True)
                return super().transmissions(smoke, flame, temp, time_s)
        with patch.object(cc.old,"BeamProbe",RecordingBeam):
            if case == "03":
                with patch.object(cc.old,"OUT",Path(tmp)): cc.old.main()
                original = cc.old.OUT / "fireworld_beam.csv"
            else:
                with patch.object(cc,"OUT",Path(tmp)): cc.legacy_run(case)
                original = cc.OUT / f"test{case}.csv"
        # Previously archived native beam is a checksum on the independent rerun.
        replay = Path(tmp)/original.name
        if cc.old.sha(replay) != cc.old.sha(original) or count != 1+cfg.duration_s/10:
            raise ValueError("Legacy beam parity/clock check failed")
    pred.with_suffix(".partial.csv").replace(pred)
    manifest = dict(case=case, duration_s=cfg.duration_s, probe_xyz_fds_m=list(probes.values()),
                    probes=tags, deck_sha256=cc.DIGEST[case], ambient_c=cfg.ambient_c,
                    nozzle_xyz_fds_m=y_up(cfg.source_xyz_m).tolist(), native_legacy_beam_sha256=cc.old.sha(original),
                    native_legacy_beam_bitwise_identical=True, native_grid_m=cc.old.VOXEL, native_dt_s=cc.old.DT,
                    original_core_hashes=json.loads(cc.FROZEN.read_text())["code_sha256"],
                    runner_sha256=cc.old.sha(Path(cc.__file__)), predictor_sha256=cc.old.sha(Path(__file__)),
                    prediction_sha256=cc.old.sha(pred))
    seal.write_text(json.dumps(manifest,indent=2)+"\n")
    return case

if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"protocol.json").write_text(json.dumps(PROTOCOL,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for case in pool.map(predict,CASES): print("Sealed native prediction:",case,flush=True)
