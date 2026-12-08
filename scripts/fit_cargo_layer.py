"""Fit only Test 1's three exposed ceiling beams, never its vertical measurements.

Replay: python scripts/fit_cargo_layer.py [--out /new/profile.json].
With no --out, compare against the committed calibration; never overwrite it.
"""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from scripts.faa_resin_cases import CHANNELS, get_case, xb
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke

DEFAULT = ROOT/"configs/fire_world/cargo_layer_faa_v2.json"
OLD = ROOT/"configs/fire_world/fixed_smoke_v1.json"
FUEL = ROOT/"configs/fire_world/fuel_faa_standard_resin_v1.json"


def faa_free_volume_m3(case):
    """Subtract the non-overlapping full-length side slabs; tiny fuel pan is ignored."""
    all_obs = [line for line in case.deck_path.read_text().splitlines() if line.startswith("&OBST")]
    walls = [xb(line) for line in all_obs if "'FIRE'" not in line]
    if len(walls) != 122 or len(all_obs) != 123:
        raise ValueError("Unexpected hold obstacle layout")
    bounds = np.asarray(case.inputs.bounds_xyz_m)
    for i,wall in enumerate(walls):
        if (not np.allclose(wall[1],bounds[[2,5]]) or np.any(np.ptp(wall,axis=1) <= 0)
                or np.any(wall[:,0]<bounds[[0,2,1]]-1e-7) or np.any(wall[:,1]>bounds[[3,5,4]]+1e-7)):
            raise ValueError("Unexpected shape or alignment in cargo volume")
        if any(np.all(np.minimum(wall[:,1],w[:,1])-np.maximum(wall[:,0],w[:,0])>1e-7)
               for w in walls[:i]):
            raise ValueError("Overlapping solid volumes")
    return float(np.prod(bounds[3:]-bounds[:3])-sum(np.prod(np.ptp(w,axis=1)) for w in walls))


def read_training(case):
    if case.case_id != "1":
        raise ValueError("Only previously observed FAA B707 Test 1 is allowed for fitting")
    path = case.deck_path.with_name("TestCase1_FAA_EXPDATA.csv")
    with path.open(encoding="utf-8-sig",newline="") as fp:
        rows = csv.reader(fp)
        header = [x.strip() for x in next(rows)]
        cols = [header.index(k) for k in ("Time",*CHANNELS)]
        units = next(rows)
        if [units[i].strip() for i in cols] != ["s", *(["%/m"]*3)]:
            raise ValueError("Unexpected time/optical units")
        data = np.array([[float(r[i]) for i in cols] for r in rows if r and 0 <= float(r[cols[0]]) <= 180])
    if not np.array_equal(data[:,0],np.arange(181)) or not np.isfinite(data).all():
        raise ValueError("Expected 181 one-second physical ceiling readings")
    return data[:,0], data[:,1:].T, sha256(path.read_bytes()).hexdigest()


def crossing(t, y):
    # Left edge of <=90%/m maintained for 5 seconds (six consecutive 1-Hz samples).
    hit = np.flatnonzero(np.convolve((y<=90).astype(int),np.ones(6,dtype=int),"valid")==6)
    if not len(hit):
        raise ValueError("No sustained threshold: cannot fit propagation speed")
    return t[hit[0]]


def fit():
    c=get_case(1)
    t, obs, raw_hash = read_training(c)
    v = faa_free_volume_m3(c)
    base, resin = json.loads(OLD.read_text()), json.loads(FUEL.read_text())["fuel"]
    h = resin["heat_of_combustion_mj_per_kg"]
    common=replace(c.inputs, source_schedule=tuple((s,m*h) for s,m in c.mass_loss_schedule_kg_s))
    onsets=np.array([crossing(t,y) for y in obs])
    src=np.array(common.source_xyz_m)
    radial=np.array([np.linalg.norm(np.linspace(*c.beams[k],10)[:,[0,2]]-src[[0,2]],axis=1).mean()
                     for k in CHANNELS])
    # Use differences: one speed, no per-sensor/time-zero adjustments. Radius is
    # averaged along the finite beam; not a claim of a measured gas velocity.
    slowness=np.dot(radial-radial.mean(),onsets-onsets.mean())/np.sum((radial-radial.mean())**2)
    if not np.isfinite(slowness) or slowness<=0:
        raise ValueError("Threshold ordering does not identify a positive slowness")
    speed=1./slowness
    profile={
      "model":"cargo_layer_smoke_v2",
      "scope":"Optional short-duration single compartment with a low flaming mixed-plastic fire, passive openings only; trained on three ceiling beams of a single FAA B707 test. No validated lower layer, source plume, heat, other fuels or geometries. Use explicit free gas volume and exclude solid cells at export.",
      "material":{"name":resin["name"], "heat_of_combustion_mj_per_kg":h, "soot_yield_kg_per_kg":resin["soot_yield_kg_per_kg"],
                  "mass_extinction_m2_per_kg":7400., "yield_heat_source":resin["parameter_source"],
                  "mass_extinction_source":"Blake & Suo-Anttila (2008), section 6.3; https://doi.org/10.1016/j.firesaf.2008.01.003"},
      "fixed":{"plume_rise_m_per_s":1., "renderer_extinction_per_m":base["fixed"]["renderer_extinction_per_m"],
               "background_decay_per_s":base["fixed"]["background_decay_per_s"],
               "passive_door_exchange_m_per_s":base["parameters"]["passive_door_exchange_m_per_s"]},
      "parameters":{"ceiling_speed_m_per_s":float(speed)},
      "calibration":{"case":"FAA B707 Test 1 (baseline, physical experiment only)", "measurements":list(CHANNELS),
                     "units":"% transmission per metre", "window_s":[0,180], "raw_sha256":raw_hash,
                     "deck_sha256":c.deck_sha256, "free_volume_m3_excluding_hull":v,
                     "stage1":"Regress centered observed times at sustained 90%/m on centered beam-mean horizontal source distance to get effective ceiling slowness. No intercept applied to model.",
                     "crossing_s":onsets.tolist(),"mean_horizontal_radius_m":radial.tolist(),
                     "stage2":"Equal-weight per-second transmission least squares at all three beams, two common parameters, no gain or per-beam offsets",
                     "bounds_upper_fraction":[.08,.50],"bounds_exchange_s":[2.,120.],
                     "initial_fraction_and_exchange_s":[.15,25.],"model_step_s":.5,"n_ray":10},
      "limitations":"Exact mean optical-burden exchange is two-zone, not a transient CFD solver. Plume rise rate is an assumed 1 m/s; constant horizontal speed independent of instantaneous HRR; no wall attachment model. Top-layer thickness = fraction * free volume / plan area; no in-plume vertical optical correction. Native renderer clips normalized smoke and uses full endpoint weights."
    }
    def predict(x):
        profile["parameters"].update(upper_volume_fraction=float(x[0]),exchange_time_s=float(x[1]))
        field=CargoLayerSmoke(common,profile,180.,free_volume_m3=v)
        return np.array([field.beam_percent(*c.beams[ch],t,n=10) for ch in CHANNELS])
    opt=least_squares(lambda x:(predict(x)-obs).ravel(),[.15,25.],bounds=([.08,2.],[.50,120.]),
                      xtol=1e-11,ftol=1e-11,gtol=1e-11)
    if not opt.success:
        raise RuntimeError(opt.message)
    pred=predict(np.round(opt.x,7))
    profile["calibration"]["training_mae_pp_by_beam"]=np.round(np.abs(pred-obs).mean(axis=1),7).tolist()
    profile["calibration"]["training_predicted_crossing_s"]=[float(crossing(t,y)) for y in pred]
    return profile


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="Write a NEW calibration profile; existing differing files refused")
    dest=parser.parse_args().out
    profile=fit()
    if dest is None:
        dest=DEFAULT
        if not dest.is_file():
            raise SystemExit("No stored calibration; pass --out to write a NEW file")
    text=json.dumps(profile,indent=2,allow_nan=False)+"\n"
    if dest.exists():
        if dest.read_text()!=text:
            raise SystemExit("Replayed calibration differs (nothing overwritten)")
    else:
        with dest.open("x") as f: f.write(text)
    print("Test 1 ceiling-only replay",profile["parameters"],profile["calibration"]["training_mae_pp_by_beam"])
