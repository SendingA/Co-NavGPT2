"""Compute all FAA smoke paths without reading reference outcomes. Never replace a seal."""
import argparse
import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.faa_resin_cases import CASES, CHANNELS, get_case, xb
from scripts.fit_cargo_layer import faa_free_volume_m3
from utils.fire_world.calibrated_smoke import CompartmentSmoke
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.fuel_optics import power_schedule_from_mass_loss, with_fuel_optics

OUT = ROOT / "outputs/validation/faa_cargo_layer_v2"
PRIOR = ROOT / "outputs/validation/faa_fuel_ablation_v1"
CFG = ROOT / "configs/fire_world"
SEAL = OUT / "predictions_seal.json"
EXTRA = ("LT_High", "LT_Med", "LT_Low")
MODELS = ("v1_material", "v2", "v2_fds_inputs")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def dump(x):
    return json.dumps(x, indent=2, allow_nan=False) + "\n"


def save(p, s, verify=False):
    raw = s.encode()
    if p.is_file() and raw == p.read_bytes():
        return
    if verify:
        raise RuntimeError(f"Replay differs: {p}")
    with p.open("xb") as f:
        f.write(raw)


def paths(c):
    lines = c.deck_path.read_text().splitlines()
    beams = {}
    for ch in (*CHANNELS, *EXTRA):
        ls = [l for l in lines if l.startswith("&DEVC") and ("ID='"+ch+"'") in l and "QUANTITY='TRANSMISSION'" in l]
        if len(ls) != 1:
            raise ValueError(f"Expected one per-metre device for {ch}")
        beams[ch] = xb(ls[0])[[0,2,1],:].T.tolist()
    if any(c.beams[k] != beams[k] for k in CHANNELS):
        raise ValueError("Ceiling path geometry differs from v1")
    return beams


def verify_hashes(lock):
    for name, expected in lock["files"].items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT) or sha(p) != expected:
            raise ValueError(f"File differs from seal: {name}")


def stage(verify):
    legacy = PRIOR / "predictions_seal.json"
    if sha(legacy) != "5551c7c9c95f88a685c1c938fa781b0f731e97d6e0a8a44d824d2ca70afab90c":
        raise ValueError("Wrong v1 reference snapshot")
    verify_hashes(load(legacy))
    cfg = CFG / "cargo_layer_faa_v2.json"
    v2 = load(cfg)
    deck_spec = copy.deepcopy(v2)
    deck_spec["material"].update(heat_of_combustion_mj_per_kg=21., soot_yield_kg_per_kg=.125,
                                 mass_extinction_m2_per_kg=8700.)
    fuel = load(CFG / "fuel_faa_standard_resin_v1.json")
    v1 = with_fuel_optics(load(CFG / "fixed_smoke_v1.json"), fuel)
    for k in ("heat_of_combustion_mj_per_kg", "soot_yield_kg_per_kg"):
        if fuel["fuel"][k] != v2["material"][k]:
            raise ValueError("Primary v1 and v2 have inconsistent physical source")
    if v2["material"]["mass_extinction_m2_per_kg"] != 7400.:
        raise ValueError("Unexpected resin optical property")
    fixed = [cfg, CFG / "fixed_smoke_v1.json", CFG / "fuel_faa_standard_resin_v1.json", OUT / "protocol.json",
             Path(__file__).resolve(), ROOT/"scripts/score_cargo_layer.py", ROOT/"scripts/fit_cargo_layer.py",
             ROOT/"scripts/faa_resin_cases.py", ROOT/"utils/fire_world/cargo_layer_smoke.py",
             ROOT/"utils/fire_world/calibrated_smoke.py", ROOT/"utils/fire_world/fuel_optics.py",
             ROOT/"scripts/export_fixed_room_timeline.py", legacy, PRIOR/"results.json"]
    for i in CASES:
        c = get_case(i)
        free = faa_free_volume_m3(c)
        beams = paths(c)
        primary = replace(c.inputs, source_schedule=power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s, fuel))
        fields = (CompartmentSmoke(primary, v1, c.duration_s),
                  CargoLayerSmoke(primary, v2, c.duration_s, free_volume_m3=free),
                  CargoLayerSmoke(c.inputs, deck_spec, c.duration_s, free_volume_m3=free))
        curves = {ch: np.stack([f.beam_percent(*ends, c.times_s, n=10) for f in fields]) for ch, ends in beams.items()}
        if not all(np.isfinite(a).all() and np.all((a>=0)&(a<=100)) for a in curves.values()):
            raise ValueError("Transmission outside [0,100]")
        with (PRIOR/f"test{i}_predictions.csv").open() as fp:
            for r in csv.DictReader(fp):
                if abs(curves[r["channel"]][0,int(r["time_s"])] - float(r["material"])) > 1e-9:
                    raise ValueError("v1 ceiling trace differs from the historical prediction")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(("time_s","channel",*MODELS))
        for j, t in enumerate(c.times_s):
            for ch, series in curves.items():
                w.writerow((int(t), ch, *(format(v,".12f") for v in series[:,j])))
        p = OUT / f"test{i}_predictions.csv"
        save(p, buf.getvalue(), verify)
        room_path = OUT / f"test{i}_room.json"
        room = {"mechanical_ventilation":"off","bounds_xyz_m":primary.bounds_xyz_m,"source_xyz_m":primary.source_xyz_m,
                "free_volume_m3":float(free),"door_area_m2":primary.door_area_m2,
                "mass_loss_schedule_kg_per_s":c.mass_loss_schedule_kg_s}
        save(room_path, dump(room), verify)
        fixed += [p, room_path, c.deck_path]
    return fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("predict","seal","verify"))
    action = ap.parse_args().action
    if action == "verify":
        verify_hashes(load(SEAL))
        stage(True)
        print("All checksums and forward predictions verified.")
    else:
        if SEAL.exists():
            raise SystemExit("Already sealed; use verify or score.")
        files = stage(False)
        if action == "seal":
            save(SEAL,dump({"sealed_utc":datetime.now(timezone.utc).isoformat(),
                            "files":{str(p.relative_to(ROOT)):sha(p) for p in files}}))
            print("Sealed",len(files),"files; SHA-256",sha(SEAL))


if __name__ == "__main__":
    main()
