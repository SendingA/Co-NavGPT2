"""Fit NRC03 measured temperatures only, seal, then score other NRC trials.

python scripts/evaluate_compartment_heat.py fit
python scripts/evaluate_compartment_heat.py native-additional
python scripts/evaluate_compartment_heat.py predict
python scripts/evaluate_compartment_heat.py score
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts import score_multiphysics_heat as old
from scripts import validate_multiphysics_heat as baseline
from scripts import nrc_multicase_inputs as decks
from scripts.nist_nrc03_fireworld_case import y_up
from utils.fire_world import compartment_heat as physics

OUT=ROOT/"outputs/validation/fireworld_physics_v4/heat"
PROFILE=ROOT/"configs/fire_world/compartment_heat_nrc03_v4.json"
TRAIN="03"; CASES=("03","02","14","09","15"); MODELS=("FireWorld_native","FireWorld_v4","FDS")
sha=old.cc.old.sha
SOURCE=Path(physics.__file__)
def write_json(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

def inputs(c):
    cfg=decks.get_case(c); xyz=baseline.layout(c); pts=y_up(list(xyz.values()))
    grid=np.arange(0,cfg.duration_s+1,10.)
    return cfg,xyz,pts,grid

def physical(c,xyz,grid):
    """SP1013-1 Tables D-1, E-1. No exclusion based on agreement with any model."""
    p=decks.STATIC/"references"/f"NIST_NRC_Test_{c}_file_1.csv"
    old.checked_path(p); t,e=old.get_data(p,list(xyz),"EXP")
    at=np.searchsorted(t,grid)
    if not np.array_equal(t[at],grid): raise ValueError("Physical grid mismatch")
    reasons=[]
    for k,((i,j),coords) in enumerate(xyz.items()):
        if old.missing_channel(e[:,k]): reason="999_then_zeros"
        elif ((c in ("14","09","15") and (i,j)==(5,9)) or (c=="15" and i==4)):
            reason="Table_E1_intermittent"
        elif not np.allclose(coords,(*old.PHYSICAL_XY[i-1],round(.35*j,2))): reason="Table_D1_deck_coordinate_mismatch"
        else: reason="included"
        reasons.append(reason)
    return e[at]-e[at[0]],np.array(reasons)

def make_profile(p):
    return {"model":physics.MODEL,"parameters":dict(zip(physics.DEFAULTS,map(float,p))),
            "radiant_fraction":.44,"source_radius_m":math.sqrt(2/math.pi)}

def fit():
    from scipy.optimize import least_squares
    cfg,xyz,pts,t=inputs(TRAIN); e,reasons=physical(TRAIN,xyz,t); good=reasons=="included"
    source_hash=sha(SOURCE); obs=decks.STATIC/"references/NIST_NRC_Test_03_file_1.csv"
    if PROFILE.exists() or (OUT/"fit_lock.json").exists():
        lock=json.loads((OUT/"fit_lock.json").read_text())
        if (lock["profile_sha256"]!=sha(PROFILE) or lock["physics_sha256"]!=source_hash
            or lock["measured_training_sha256"]!=sha(obs)): raise ValueError("Prior lock mismatch; preserve it")
        print("verified existing fit lock",lock["profile_sha256"]);return
    def resid(logp):
        mdl=physics.CompartmentHeat(cfg.inputs,make_profile(np.exp(logp)),cfg.duration_s,door_height_m=2.)
        y=mdl.temperature_series(pts[good],t)
        return (y-y[0]-e[:,good]).ravel()
    # Positive constants scaled by logs; soft-L1 per probe-time pair at 25°C.
    lo,hi=np.log(np.array(list(physics.BOUNDS.values())).T)
    x0=np.log(list(physics.DEFAULTS.values()))
    res=least_squares(resid,x0,bounds=(lo,hi),loss="soft_l1",f_scale=25.,max_nfev=120,ftol=1e-6)
    if not res.success: raise ValueError(res.message)
    prof=make_profile(np.exp(res.x))
    prof.update(fit_case="NIST/NRC 03 only",scope="Heptane 2 m2 spray-pan equivalent source radius; radiant fraction from static heptane deck. Rectangular compartment, one prescribed-source no-fan fire; model temperature is not a thermocouple or ignition rule.",
                training_criterion="soft-L1 errors, scale 25 C, same weight over matched 10 s samples and probes; normalized per probe at fuel-command t=0. No FDS series used for fitting.")
    write_json(PROFILE,prof); write_json(OUT/"fit_lock.json",dict(training_cases=[TRAIN],heldout=["02","14","09","15"],
        profile_sha256=sha(PROFILE),physics_sha256=source_hash,measured_training_sha256=sha(obs),
        training_deck_sha256=decks.DIGEST[TRAIN],bounds=physics.BOUNDS,init=physics.DEFAULTS,
        n_probes=int(good.sum()),n_time=len(t),nfev=int(res.nfev),active_bounds=res.active_mask.tolist(),
        fixed_constants="Air cp=1005 J/kg/K, ideal ambient-density, h_back=4 W/m2/K, lower/upper radiant split 40/60, interface logistic width=0.095H, lateral plume expansion=0.13; see component. Opening exchange coefficient 0.24. Not the CFAST equations in full.",
        physical_source="deck nozzle volume-flow/ramp converted to chemical MW via prespecified mass density + LHV; deck radiant fraction=.44, source radius=sqrt(deck pan area/pi). Not observed HRR or a FDS prediction.",
        reference="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1026r2009.pdf",
        training_report=old.REPORT,interval="10 s full configured run; known 02/14 cases are calibration-excluded, 09 and 15 are new thermal evaluations; all same facility geometry and nominal fuel. Not external-site validation."))
    print("Frozen",prof,flush=True)

def native_additional():
    baseline.OUT=OUT/"native_additional";baseline.OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool: print(list(pool.map(baseline.predict,["09","15"])))

def predict():
    lock=json.loads((OUT/"fit_lock.json").read_text())
    if sha(PROFILE)!=lock["profile_sha256"] or sha(SOURCE)!=lock["physics_sha256"]: raise ValueError("Fit lock mismatch")
    profile=json.loads(PROFILE.read_text()); seal={}
    for c in CASES:
        cfg,xyz,pts,grid=inputs(c)
        mdl=physics.CompartmentHeat(cfg.inputs,profile,cfg.duration_s,door_height_m=2. if cfg.inputs.door_area_m2 else 0.)
        arr=mdl.temperature_series(pts,grid)
        if not np.isfinite(arr).all() or abs(mdl.budget_j["residual"])>1e-9*max(1.,mdl.budget_j["prescribed"]):
            raise ValueError("Failed energy or observer audit")
        p=OUT/f"temperature_v4_{c}.csv"; keys=[f"Tree {i}-{j}" for i,j in xyz]
        with p.open("w",newline="") as f:
            w=csv.writer(f); w.writerow(["time_s",*keys]); w.writerows(np.column_stack([grid,arr]))
        seal[c]={"output_sha256":sha(p),"deck_sha256":decks.DIGEST[c],"energy_budget_j":mdl.budget_j}
    write_json(OUT/"prediction_lock.json",dict(profile_sha256=sha(PROFILE),physics_sha256=sha(SOURCE),cases=seal))

def score():
    lock=json.loads((OUT/"prediction_lock.json").read_text())
    if lock["profile_sha256"]!=sha(PROFILE) or lock["physics_sha256"]!=sha(SOURCE): raise ValueError("Stale lock")
    rows=[]; strata=[]; checks=[]; ledger={}; results=[]; measures={"n_probes","hit","miss","false_alarm","neither","common_hits"}
    numbers=["mae_c","bias_c","absolute_peak_error_c","measured_peak_rise_c","predicted_peak_rise_c","absolute_timing_error_s","timing_bias_s"]
    for c in CASES:
        cfg,xyz,pts,t=inputs(c); keys=list(xyz); e,reasons=physical(c,xyz,t); esrc=decks.STATIC/"references"/f"NIST_NRC_Test_{c}_file_1.csv"
        base=(baseline.OUT if c in baseline.CASES else OUT/"native_additional")/f"prediction_{c}.csv"
        seal=json.loads(base.with_suffix(".json").read_text())
        if seal["prediction_sha256"]!=sha(base) or not seal["native_legacy_beam_bitwise_identical"]: raise ValueError("Native lock mismatch")
        pred=OUT/f"temperature_v4_{c}.csv"
        if sha(pred)!=lock["cases"][c]["output_sha256"]: raise ValueError("V4 prediction mismatch")
        fds=decks.STATIC/"references"/f"NIST_NRC_{c}_devc.csv";old.checked_path(fds)
        tb,b=old.get_data(base,keys,"FireWorld"); tv,v=old.get_data(pred,keys,"FireWorld"); tf,f=old.get_data(fds,keys,"FDS")
        if not (np.array_equal(tb,t) and np.array_equal(tv,t) and min(tf)<=t[0] and max(tf)>=t[-1] and np.abs(np.diff(tf)-10).max()<.2):
            raise ValueError("Common clock")
        f=np.column_stack([np.interp(t,tf,f[:,j]) for j in range(len(keys))]); arrs=[b-b[0],v-v[0],f-f[0]]
        ledger[c]=dict(native_sha256=sha(base),measured=old.checked_path(esrc),fds=old.checked_path(fds))
        for j,((i,k),reason) in enumerate(zip(keys,reasons)):
            checks.append(dict(case=c,tree=i,level=k,status=reason))
            if reason!="included":continue
            paired=[old.score(t,e[:,j],a[:,j]) for a in arrs]; common=all(s["event_class"]=="hit" for s in paired)
            for m,s in zip(MODELS,paired): rows.append(dict(case=c,model=m,tree=i,level=k,common_hit=common,**s))
        for i in range(1,8):
            ja,jb=keys.index((i,1)),keys.index((i,10))
            if reasons[ja]!="included" or reasons[jb]!="included":continue
            ge=(e[:,jb]-e[:,ja])/3.15
            for m,a in zip(MODELS,arrs):
                gp=(a[:,jb]-a[:,ja])/3.15
                strata.append(dict(case=c,tree=i,model=m,mae_c_per_m=np.abs(gp-ge).mean(),
                                   mean_observed_top_bottom_c=ge.mean()*3.15,mean_predicted_top_bottom_c=gp.mean()*3.15))
        for m in MODELS:
            sub=[r for r in rows if r["case"]==c and r["model"]==m]; grad=[r for r in strata if r["case"]==c and r["model"]==m]
            agg={k:old.mean(r[k] for r in sub) for k in numbers}
            agg.update({s:sum(r["event_class"]==s for r in sub) for s in ("hit","miss","false_alarm","neither")})
            common=[r for r in sub if r["common_hit"]]
            results.append(dict(case=c,model=m,n_probes=len(sub),**agg,common_hits=len(common),
                 common_hit_timing_mae_s=old.mean(r["absolute_timing_error_s"] for r in common),
                 gradient_mae_c_per_m=old.mean(r["mae_c_per_m"] for r in grad),
                 observed_top_bottom_c=old.mean(r["mean_observed_top_bottom_c"] for r in grad),
                 predicted_top_bottom_c=old.mean(r["mean_predicted_top_bottom_c"] for r in grad)))
    for label,cases in [("heldout",CASES[1:]),("new_heat_cases",("09","15")),("previous_3",("03","14","02"))]:
        for m in MODELS:
            sub=[r for r in results if r["case"] in cases and r["model"]==m]
            results.append(dict(case=label,model=m,**{k:(sum(r[k] for r in sub) if k in measures else old.mean(r[k] for r in sub))
                               for k in sub[0] if k not in ("case","model")}))
    write_csv(OUT/"case_scores.csv",results);write_csv(OUT/"per_probe_scores.csv",rows)
    write_csv(OUT/"vertical_gradient.csv",strata);write_csv(OUT/"coverage.csv",checks)
    write_json(OUT/"scoring_manifest.json",dict(archives=ledger,script_sha256=sha(Path(__file__)),
      scope="Strict nominal XYZ and NIST missingness + SP1013-1 Table E-1 quality masks. All ΔT at each sensor relative to t=0 (fuel command), full configured window; FDS interpolated in-domain. Three models share each available probe. Time of first of two successive >=20 C rises; no imputation for misses. Common-hit timing over intersection of hits of all three models. Aggregate except counts: each case equal weight. V4 and native report local field, FDS simulates thermocouple, real bead temporal/radiant effects not modeled by FireWorld.",
      note="Primary holdout combines four no-fan NRC trials from one compartment family; not external-site or new-fuel heat validation. Empirical layer/lining closures, not FDS CFD, not a real-world safety tool. Native comparison reference as archived uses its original nondimensional thermal command; V4 additionally requires a physical power input. Do not attribute gains to only one change."))
    for r in results:
        if r["case"] in (*CASES,"heldout"): print(r["case"],r["model"],round(r["mae_c"],2),r["hit"],r["miss"],round(r["gradient_mae_c_per_m"],2))

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("action",choices=["fit","native-additional","predict","score"])
    a=cli.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    {"fit":fit,"predict":predict,"score":score,"native-additional":native_additional}[a.action]()
