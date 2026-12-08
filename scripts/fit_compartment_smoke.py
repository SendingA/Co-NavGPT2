"""Deterministic calibration against Test 03 ONLY. No HVAC or held-out data access."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.fire_world.calibrated_smoke import CompartmentSmoke, RoomSmokeInputs

BASE = ROOT / "outputs/validation/nist_nrc_test03_transmission"
REF = ROOT / "outputs/validation/nist_nrc_test03_fireworld/aligned_three_way.csv"
PROFILE = ROOT / "configs/fire_world/fixed_smoke_v1.json"
OUT = ROOT / "outputs/validation/fixed_smoke_v1"
PARAMS = ("optical_emission_m2_per_s_per_mw", "passive_door_exchange_m_per_s", "transport_m_per_s")
BOUNDS = ((0.05, 12.), (.02, 2.5), (.04, 1.20))
STARTS = [(1., .6, .3), (.5, .2, .8), (3., 1.4, .45)]
FIXED = {"background_decay_per_s": 0.0008, "renderer_extinction_per_m": 4.,
         "vertical_floor_weight": .2, "vertical_power": 3.}
ROOM = RoomSmokeInputs((0.,0.,0.,21.7,3.82,7.05), (10.8,.6,3.6),
                        ((0.,0.),(180.,1.),(1380.,1.),(1560.,0.)), 4., 30.)
BEAM = ((20.90, 3.62, .20), (21.50, 3.62, .74))


def profile(v):
    return {"model": "fixed_compartment_smoke_v1", "parameters": dict(zip(PARAMS,v)), "fixed": FIXED}


def ph(r):
    # Scale=2 percentage points for transmission, 2 scaled units for timing.
    return 2 * (np.hypot(2, np.asarray(r)) - 2)


def fit():
    if sha256(REF.read_bytes()).hexdigest() != "9af425a567c4574652395ced78f77c1c4f07c66b8dc52a7b6125237b63b2c252":
        raise RuntimeError("Unexpected Test03 input; calibration is frozen to the archived pilot.")
    with REF.open() as f:
        data = list(csv.DictReader(f))
    times, target, original = [np.array([float(r[key]) for r in data]) for key in
        ("time_s","measured_pct_per_m","fireworld_pct_per_m")]
    exp = json.loads((BASE / "summary.json").read_text())
    threshold = exp["onset_threshold_pct_per_m"]
    obs_onset = exp["measured_onset_s"]
    on_grid = np.arange(0., 301., .5)
    early = times <= 300.
    def objective(v):
        model = CompartmentSmoke(ROOM, profile(v), 1800., .5)
        pred = model.beam_percent(*BEAM, times)
        # Raw observation onset is interval-censored on the 10-s measurement
        # grid; penalize distance outside that interval, not an exact 40 s fit.
        dense = model.beam_percent(*BEAM, on_grid)
        crossing = np.flatnonzero(dense < threshold)
        if len(crossing) and crossing[0] > 0:
            i = crossing[0]
            occ = np.interp(-threshold, -dense[i-1:i+1], on_grid[i-1:i+1])
        else:
            occ = float(on_grid[-1] + 10.) if not len(crossing) else 0.
        gap = max(0., obs_onset - 10 - occ, occ - obs_onset)
        e = pred-target
        return .45 * ph(e[early]).mean() + .45 * ph(e[~early]).mean() + .1 * ph(gap / 2.)
    trials = [minimize(objective, v0, method="Powell", bounds=BOUNDS,
                       options={"xtol": 2e-6, "ftol": 2e-8, "maxiter": 80}) for v0 in STARTS]
    ok = [r for r in trials if r.success and np.isfinite(r.fun)]
    if not ok:
        raise RuntimeError("No converged optimizer result")
    best = min(ok, key=lambda r:r.fun)
    cfg = profile(best.x.tolist())
    cfg.update({
        "training_cases": ["NIST/NRC Test 03"],
        "scope": "single unobstructed fixed-ventilation room, prescribed single source schedule, smoke only; not a validated HVAC, heat, camera, or multi-room model",
        "training_geometry": "one open-door heptane compartment; one near-ceiling light path",
        "equation": "dKbar/dt = E*P/V - [background_decay + Udoor*Adoor*cbrt(P/1MW)/V]*Kbar; Kbar room-mean precursor in 1/m, P source in Test03-equivalent MW, E optical source m2/(s MW)",
        "reconstruction": "delayed by Euclidean source-to-point distance/speed; fixed unit-vertical-mean stratification. Not a transient 3-D mass-conserving CFD solution.",
        "identifiability": "Background decay is the native FireWorld constant, not fitted; vertical shape and renderer coefficient are fixed assumptions. One training beam cannot identify spatial stratification or material-dependent soot yield.",
    })
    model = CompartmentSmoke(ROOM, cfg, 1800., .5)
    pred = model.beam_percent(*BEAM, times)
    def metrics(y):
        diff = y-target
        below = y < threshold
        i = np.flatnonzero(below[:-1] & below[1:])
        return {"whole_mae_pp": float(abs(diff).mean()),"early_0_300_mae_pp":float(abs(diff[early]).mean()),
                "early_bias_pp":float(diff[early].mean()),"late_1200_1800_bias_pp":float(diff[times>=1200].mean()),
                "onset_s":float(times[i[0]]) if len(i) else None}
    audit = {
        "split":"Training Test03 only. The other tests and transfer geometry were never read by this estimator.",
        "training_csv_sha256": sha256(REF.read_bytes()).hexdigest(),
        "input_columns": ["time_s","measured_pct_per_m"],"comparison_only_column":"fireworld_pct_per_m",
        "profile": cfg, "geometry": vars(ROOM), "beam": BEAM, "training_samples":len(times),
        "objective": ".45 mean pseudo-Huber in 0-300s + .45 mean pseudo-Huber in 310-1800s + .10 pseudo-Huber(distance in seconds of continuous initial threshold crossing outside (30,40], divided by 2); pseudo-Huber scale 2. No time or amplitude shift or test-specific intercept.",
        "method": "three fixed-initialization bounded Powell fits; best converged objective; 0.5s midpoint piecewise-exact burden integration",
        "threshold_pct_per_m": threshold, "measurement_arrival_s":obs_onset, "bounds":dict(zip(PARAMS,BOUNDS)),
        "starts":STARTS, "converged_objective": float(best.fun),
        "optimizer_trials":[{"success":bool(r.success),"objective":float(r.fun),"nfev":r.nfev} for r in trials],
        "observation_projection":"Continuous-field smoke-only sensor with 10 inclusive endpoints and native optical weighting. Voxel export has additional fp16/cell interpolation.",
        "uncalibrated_training":metrics(original),"calibrated_training": metrics(pred),
    }
    OUT.mkdir(exist_ok=True, parents=True)
    PROFILE.parent.mkdir(exist_ok=True, parents=True)
    PROFILE.write_text(json.dumps(cfg, indent=2, allow_nan=False)+"\n")
    audit["profile_sha256"] = sha256(PROFILE.read_bytes()).hexdigest()
    (OUT/"training_metrics.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    with (OUT/"training_test03.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["time_s","measured_pct_per_m","original_pct_per_m","corrected_pct_per_m"])
        w.writerows(zip(times,target,original,pred))
    print(json.dumps({k:audit[k] for k in ("profile_sha256","calibrated_training","uncalibrated_training")},indent=2))


if __name__=="__main__":
    fit()
