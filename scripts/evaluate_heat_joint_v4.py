"""Single predeclared retrospective two-case fit; no FDS targets, no tuning rounds.

Run freeze, predict, score. Original model, single-case fit and trials are read-only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import evaluate_compartment_heat as base
from scripts import evaluate_heat_transfer_v4 as extra
from scripts.score_multiphysics_heat import get_data, missing_channel, score, checked_path, PHYSICAL_XY, mean
from scripts.nist_nrc03_fireworld_case import y_up
from scipy.optimize import least_squares

OUT=base.OUT.parent/"heat_joint"; PROFILE=ROOT/"configs/fire_world/compartment_heat_joint_v4.json"
FIT=("03","02"); OPEN=("14","09","15"); CLOSED=("01","07","08","13"); TRANSFER=OPEN+CLOSED
GROUPS={"all_seven":TRANSFER,"open_three":OPEN,"closed_four":CLOSED,
    "not_repeats_of_fit":("14","15","01","07","13"),"distinct_nonrepeat_conditions":("14","15","01","13")}
MODELS=("NRC03_only","joint_03_02","FDS")
GUARD={"primary":"new profile has lower equal-case MAE over all_seven than the frozen NRC03_only profile",
       "subgroups":"neither open_three nor closed_four equal-case MAE increases by more than 5.0 C",
       "non_repeat":"NRC09 repeats fit 03; NRC08 repeats fit 02; NRC07 repeats transfer 01. Sensitivities are descriptive, not extra tests to select a profile.",
       "retro":"All case outcomes previously inspected. One joint candidate only, synthetic/new scenario claims not implied. FDS never a fit target. Single common profile, no selection by case.",
       "fits":FIT,"parameters":"unchanged four physical closures with original bounds, initial values, radiative fraction, source radius and model implementation; equal-case 25 C soft-L1"}
def inputs(c):
    if c in extra.CASES:
        cfg,xyz,t=extra.scene(c);return cfg,xyz,y_up(list(xyz.values())),t
    return base.inputs(c)
def file_for(c):return base.decks.STATIC/"references"/f"NIST_NRC_Test_{c}_file_1.csv"
def obs(c,xyz,t):
    src=file_for(c);checked_path(src);te,e=get_data(src,list(xyz),"EXP");at=np.searchsorted(te,t)
    if not np.array_equal(te[at],t):raise ValueError("Cannot align EXP")
    cov=base.OUT/"coverage.csv" if c in base.CASES else extra.SOUT/"coverage.csv"
    with cov.open(newline="") as s:
        seen={(int(r["tree"]),int(r["level"])):r["status"] for r in csv.DictReader(s) if r["case"]==c}
    if set(seen)!=set(xyz):raise ValueError("QC mismatch")
    good=np.array([seen[k]=="included" for k in xyz]);return e[at]-e[at[0]],good

def freeze():
    outlock=OUT/"fit_lock.json"
    if outlock.exists() or PROFILE.exists():
        z=json.loads(outlock.read_text())
        if (z["profile_sha256"]!=base.sha(PROFILE) or z["physics_sha256"]!=base.sha(base.SOURCE)
                or z["protocol_sha256"]!=base.sha(OUT/"protocol.json")):raise ValueError("Conflicting lock")
        print("Existing joint lock verified");return
    base.write_json(OUT/"protocol.json",GUARD)
    single=extra.validate_fit(); data=[]
    for c in FIT:
        cfg,xyz,pts,t=inputs(c);e,good=obs(c,xyz,t);data.append((cfg,pts[good],t,e[:,good]))
    def objective(logp):
        resid=[]
        for cfg,points,t,e in data:
            m=base.physics.CompartmentHeat(cfg.inputs,base.make_profile(np.exp(logp)),cfg.duration_s,
                                          door_height_m=2. if cfg.inputs.door_area_m2 else 0.)
            y=m.temperature_series(points,t);d=(y-y[0]-e).ravel()
            # With linear outer loss, squared transformed residual is exactly
            # 2*C²*(sqrt(1+(r/C)²)-1); scaling after robustification makes each
            # trial contribute its mean robust loss despite unequal time lengths.
            resid.append(d*np.sqrt(2./(1.+np.sqrt(1.+(d/25.)**2)))*np.sqrt(1000./len(d)))
        return np.concatenate(resid)
    lo,hi=np.log(np.array(list(base.physics.BOUNDS.values())).T)
    res=least_squares(objective,np.log(list(base.physics.DEFAULTS.values())),bounds=(lo,hi),max_nfev=120,ftol=1e-6)
    if not res.success:raise ValueError(res.message)
    profile=base.make_profile(np.exp(res.x));profile.update(fit_cases=list(FIT),scope="Retrospective shared NRC heptane single-room laboratory profile, no FDS targets, no per-case parameters. Not a safety predictor.")
    base.write_json(PROFILE,profile);base.write_json(outlock,dict(profile_sha256=base.sha(PROFILE),physics_sha256=single["physics_sha256"],
        original_profile_sha256=single["profile_sha256"],protocol_sha256=base.sha(OUT/"protocol.json"),nfev=int(res.nfev),
        active_bounds=res.active_mask.tolist(),training_exp_sha256={c:base.sha(file_for(c)) for c in FIT},
        weights="0.5 per trial, normalized robust squared residuals per all valid probe-time pairs",
        bounds=base.physics.BOUNDS,initial=base.physics.DEFAULTS))
    print("FROZEN",profile)
def predict():
    lock=json.loads((OUT/"fit_lock.json").read_text());profile=json.loads(PROFILE.read_text());seal={}
    if lock["profile_sha256"]!=base.sha(PROFILE) or lock["physics_sha256"]!=base.sha(base.SOURCE):raise ValueError("Lock mismatch")
    for c in FIT+TRANSFER:
        cfg,xyz,pts,t=inputs(c);model=base.physics.CompartmentHeat(cfg.inputs,profile,cfg.duration_s,door_height_m=2. if cfg.inputs.door_area_m2 else 0.)
        vals=model.temperature_series(pts,t);p=OUT/f"prediction_{c}.csv"
        with p.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["time_s",*[f"Tree {i}-{j}" for i,j in xyz]]);w.writerows(np.column_stack([t,vals]))
        if abs(model.budget_j["residual"])>1e-9*model.budget_j["prescribed"]:raise ValueError("Budget mismatch")
        seal[c]=dict(output_sha256=base.sha(p),deck_sha256=cfg.deck_sha256,energy_budget_j=model.budget_j)
    base.write_json(OUT/"prediction_lock.json",dict(profile_sha256=base.sha(PROFILE),cases=seal))
def score_all():
    lock=json.loads((OUT/"prediction_lock.json").read_text());fl=json.loads((OUT/"fit_lock.json").read_text())
    if lock["profile_sha256"]!=base.sha(PROFILE) or fl["physics_sha256"]!=base.sha(base.SOURCE) or fl["original_profile_sha256"]!=base.sha(base.PROFILE): raise ValueError("Changed physics/profile")
    rows=[];summary=[];grad=[];provenance={};counts={"n_probes","hit","miss","false_alarm","neither","common_hits"}
    for c in FIT+TRANSFER:
        cfg,xyz,pts,t=inputs(c);keys=list(xyz);e,good=obs(c,xyz,t)
        if c in base.CASES:
            orig=base.OUT/f"temperature_v4_{c}.csv";origlock=base.OUT/"prediction_lock.json"
        else:orig=extra.SOUT/f"prediction_{c}.csv";origlock=extra.SOUT/"prediction_lock.json"
        op=json.loads(origlock.read_text());cand=OUT/f"prediction_{c}.csv"
        if (op["profile_sha256"]!=fl["original_profile_sha256"] or base.sha(orig)!=op["cases"][c]["output_sha256"]
            or base.sha(cand)!=lock["cases"][c]["output_sha256"]):raise ValueError("Prediction lock mismatch")
        fds=file_for(c).with_name(f"NIST_NRC_{c}_devc.csv");provenance[c]=dict(exp=checked_path(file_for(c)),fds=checked_path(fds))
        ts,s=get_data(orig,keys,"FireWorld");tc,v=get_data(cand,keys,"FireWorld");tf,f=get_data(fds,keys,"FDS")
        if not (np.array_equal(ts,t) and np.array_equal(tc,t) and min(tf)<=min(t) and max(tf)>=max(t) and max(np.diff(tf))<10.3):raise ValueError("Common clock mismatch")
        f=np.column_stack([np.interp(t,tf,f[:,j]) for j in range(len(keys))]);arrs=(s-s[0],v-v[0],f-f[0])
        for j,(i,k) in enumerate(keys):
            if not good[j]:continue
            vals=[score(t,e[:,j],a[:,j]) for a in arrs];common=all(y["event_class"]=="hit" for y in vals)
            for model,y in zip(MODELS,vals):rows.append(dict(case=c,tree=i,level=k,model=model,common_hit=common,**y))
        for i in range(1,8):
            j1,j2=keys.index((i,1)),keys.index((i,10))
            if not good[j1] or not good[j2]:continue
            ge=(e[:,j2]-e[:,j1])/3.15
            for model,a in zip(MODELS,arrs):
                grad.append(dict(case=c,tree=i,model=model,mae_c_per_m=np.abs((a[:,j2]-a[:,j1])/3.15-ge).mean()))
        for m in MODELS:
            cur=[r for r in rows if r["case"]==c and r["model"]==m];g=[r for r in grad if r["case"]==c and r["model"]==m]
            hits=[r["absolute_timing_error_s"] for r in cur if r["common_hit"]]
            summary.append(dict(case=c,model=m,n_probes=len(cur),**{k:mean(r[k] for r in cur) for k in ("mae_c","bias_c","measured_peak_rise_c","predicted_peak_rise_c","absolute_peak_error_c","absolute_timing_error_s")},
                **{k:sum(r["event_class"]==k for r in cur) for k in ("hit","miss","false_alarm","neither")},common_hits=len(hits),
                common_hit_timing_mae_s=mean(hits),gradient_mae_c_per_m=mean(r["mae_c_per_m"] for r in g)))
    ds={}
    for label,cases in GROUPS.items():
        scores={}
        for m in MODELS:
            sub=[r for r in summary if r["model"]==m and r["case"] in cases]
            macro=dict(case=label,model=m,**{k:sum(r[k] for r in sub) if k in counts else mean(r[k] for r in sub) for k in sub[0] if k not in ("case","model")})
            summary.append(macro);scores[m]=macro["mae_c"]
        ds[label]=scores["joint_03_02"]-scores["NRC03_only"]
    accept=bool(ds["all_seven"]<0 and max(ds["open_three"],ds["closed_four"])<=5.)
    base.write_csv(OUT/"case_scores.csv",summary);base.write_csv(OUT/"per_probe_scores.csv",rows)
    base.write_json(OUT/"decision.json",dict(predeclared_guard_passed=accept,delta_joint_minus_single_mae_c=ds,
        selection="Recommend the joint profile for these compared conditions" if accept else "Do not replace reference calibration across environments; retain open-trained profile for previously matched open-room use. No further optimization or post-hoc switching.",
        design="Retrospective, all outcomes previously exposed, no new blind evidence, same facility; 09 and 08 are repeats of fit conditions, 07 repeats 01. Always report door-stratified MAE and individual case regressions.",
        sources=provenance,assessment_script_sha256=base.sha(Path(__file__))))
    for r in summary:print(r["case"],r["model"],round(r["mae_c"],2),round(r["bias_c"],2))
    print("GUARD",accept,ds)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("freeze","predict","score"))
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);{"freeze":freeze,"predict":predict,"score":score_all}[a.action]()
