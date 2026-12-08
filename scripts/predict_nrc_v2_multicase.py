"""Forecast NRC optical traces with frozen FAA transport. No outcome inputs."""
import argparse
import copy
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.nist_nrc03_beam import BeamProbe
from scripts.nrc_multicase_inputs import get_case
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke

OUT = ROOT / "outputs/validation/fireworld_multicase_v1/transfer"
PROFILE = ROOT / "configs/fire_world/cargo_layer_faa_v2.json"
LOCK = OUT / "predictions_seal.json"
CASES = ("01","02","03","07","08","09","13","14","15","17","18")
NEW = ("01","07","08","13","18")


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def emit(path, data, verify):
    b = data.encode()
    if path.exists() and path.read_bytes()==b:
        return
    if verify:
        raise ValueError(f"Non-identical replay: {path}")
    with path.open("xb") as f:
        f.write(b)


def dump(x):
    return json.dumps(x, indent=2, allow_nan=False) + "\n"


def native_beam(field, ends, times, bounds):
    # Aligned local crop with all trilinear neighbours. A one-cell guard beyond
    # the ray also avoids any clamping at a crop/room boundary.
    v = .15
    origin = np.full(3,-v)
    ends = np.array(ends)
    lo = np.floor((ends.min(axis=0)-origin)/v-.5).astype(int)-1
    hi = np.floor((ends.max(axis=0)-origin)/v-.5).astype(int)+2
    shape = tuple(hi-lo+1)
    local = origin+v*lo
    centres = np.stack(np.meshgrid(*[local[i]+(np.arange(n)+.5)*v for i,n in enumerate(shape)],
                                   indexing="ij"),axis=-1)
    air = np.all((centres>=bounds[:3]) & (centres<=bounds[3:]),axis=-1)
    probe = BeamProbe(SimpleNamespace(origin=local,shape=shape,voxel=v),*ends)
    no_flame = np.zeros(shape,np.float16)
    return np.array([probe.transmission_pct_per_m(np.where(air,field.smoke(centres,t),0.).astype(np.float16),
                                                    no_flame,None,t) for t in times])


def stage(check):
    if h(PROFILE) != "840349989caae7c6212eb934b8df096c395429e75025b32a88b329936228835e":
        raise ValueError("Wrong FAA fit")
    if h(ROOT/"utils/fire_world/cargo_layer_smoke.py") != "03423b0b34c7d5fb8923b7c1266816d19af5edaa8d5943a3931853e998c5050e":
        raise ValueError("Frozen v2 field changed")
    base=json.loads(PROFILE.read_text())
    fixed=[PROFILE, ROOT/"utils/fire_world/cargo_layer_smoke.py",
           ROOT/"utils/fire_world/calibrated_smoke.py", ROOT/"scripts/nrc_multicase_inputs.py",
           Path(__file__).resolve(), ROOT/"scripts/nist_nrc03_beam.py", ROOT/"utils/fire_sensors/config.py",
           ROOT/"utils/fire_sensors/voxel_render.py", ROOT/"scripts/score_nrc_v2_multicase.py", OUT/"protocol.json"]
    manifest={"v2_training":"FAA B707 Test 1 ceiling only; no NRC optical calibration of this model",
              "source_note":"Commanded physical fuel flow, not observed optical or achieved HRR","cases":{}}
    for i in CASES:
        c=get_case(i)
        profile=copy.deepcopy(base)
        profile["material"]=c.material
        inp=c.inputs
        bounds=np.array(inp.bounds_xyz_m)
        free=float(np.prod(bounds[3:]-bounds[:3]))  # simplified room envelope; no volumetric instruments
        if not np.isclose(free,c.free_volume_m3):
            raise ValueError("Static input contains additional gas-volume geometry")
        field=CargoLayerSmoke(inp,profile,c.duration_s,free_volume_m3=free)
        t=np.arange(0,c.duration_s+.01,10.)
        ends=np.asarray(c.beam_world_m)
        if ends.shape != (2,3) or not np.all((ends>=bounds[:3])&(ends<=bounds[3:])):
            raise ValueError(f"Invalid optical path: {i}")
        continuous=field.beam_percent(*ends,t,n=10)
        native=native_beam(field,ends,t,bounds)
        if (not np.isfinite([continuous,native]).all() or np.min([continuous,native])<0
                or np.max([continuous,native])>100.00001 or not np.allclose([continuous[0],native[0]],100)):
            raise ValueError("Nonphysical no-smoke initial value or optical series")
        dest=OUT/f"test{i}_predictions.csv"
        buf=io.StringIO();w=csv.writer(buf,lineterminator="\n")
        w.writerow(("time_s","fireworld_v2","fireworld_v2_native15"))
        w.writerows((int(ti),f"{v:.12f}",f"{r:.12f}") for ti,v,r in zip(t,continuous,native))
        emit(dest,buf.getvalue(),check)
        manifest["cases"][i]={
            "group":"prospect_heptane" if i in NEW else "fuel_surrogate" if i=="17" else "replay_heptane",
            "description":c.description, "fuel_basis":c.fuel_basis, "material":c.material,
            "duration_s":float(c.duration_s), "beam_y_up_m":ends.tolist(), "room_bounds_y_up_m":bounds.tolist(),
            "volume_m3":free,"door_area_m2":inp.door_area_m2,"source_y_up_m":list(inp.source_xyz_m),
            "fds_pressure_leak_m2_at_50_pa_not_solved":c.fds_reference_leak_m2_at_50_pa,
            "peak_commanded_litres_per_minute":c.flow_max_lpm,
            "power_schedule_MW":list(inp.source_schedule),"peak_commanded_MW":max(p for _,p in inp.source_schedule),
            "deck_url":c.deck_url, "deck_sha256":h(c.deck_path),"experiment_url":c.experiment_url,"fds_url":c.fds_url}
        fixed.extend((dest,c.deck_path))
    mf=OUT/"case_manifest.json";emit(mf,dump(manifest),check);fixed.append(mf)
    return fixed


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("predict","seal","verify"))
    mode=ap.parse_args().mode
    if mode=="verify":
        lock=json.loads(LOCK.read_text())
        for k,expected in lock["files"].items():
            p=(ROOT/k).resolve()
            if not p.is_relative_to(ROOT) or h(p)!=expected:
                raise ValueError(f"Seal mismatch: {k}")
        stage(True);print("All predictions, files, and parameters verified")
    else:
        if LOCK.exists():
            raise SystemExit("Already sealed; use verify")
        if (ROOT/"data/raw/nrc_multicase_v1/references").exists():
            raise SystemExit("Reference cache already exists; do not create a retrospective fresh seal")
        paths=stage(False)
        if mode=="seal":
            emit(LOCK,dump({"cases":CASES,"utc":datetime.now(timezone.utc).isoformat(),
                            "files":{str(p.relative_to(ROOT)):h(p) for p in paths}}),False)
            print("Sealed",len(paths),"files:",h(LOCK))
