"""Untuned supplemental, new-to-heat, closed-room NRC transfer using the NRC03 lock.

Run with 'predict' followed by 'score'. Never writes primary fit/score files.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import evaluate_compartment_heat as core
from scripts.score_multiphysics_heat import missing_channel, get_data, checked_path, score, PHYSICAL_XY, mean
from scripts.nist_nrc03_fireworld_case import y_up

SOUT=core.OUT.parent/"heat_transfer"
CASES=("01","07","08","13")
MODELS=("FireWorld_v4","FDS")
BAD={("01",4,3),("13",5,9)}

def scene(c):
    cfg=core.decks.get_case(c);blob=cfg.deck_path.read_text();rows={}
    if cfg.inputs.door_area_m2!=0 or cfg.fuel_basis!="physical_heptane" or "RADIATIVE_FRACTION=0.44" not in blob:
        raise ValueError("Unexpected fuel or ventilation")
    for line in blob.splitlines():
        m=re.search(r"ID='Tr ([1-7])-(\d+)'",line)
        if m:
            if "QUANTITY='THERMOCOUPLE'" not in line or "RELATIVE" in line: raise ValueError(line)
            key=tuple(map(int,m.groups()))
            if key in rows: raise ValueError("Duplicate DEVC")
            rows[key]=core.decks.nums(line,"XYZ",3)
    rows=dict(sorted(rows.items()));expected={(i,j) for i in range(1,8) for j in range(1,11)}
    if set(rows)!=expected: raise ValueError("Wrong layout")
    return cfg,rows,np.arange(0,cfg.duration_s+1,10.)

def validate_fit():
    fit=json.loads((core.OUT/"fit_lock.json").read_text())
    if fit["profile_sha256"]!=core.sha(core.PROFILE) or fit["physics_sha256"]!=core.sha(core.SOURCE):
        raise ValueError("Model differs from NRC03-only frozen fit")
    return fit

def predict():
    fit=validate_fit(); profile=json.loads(core.PROFILE.read_text());seal={}
    for c in CASES:
        cfg,probes,t=scene(c)
        m=core.physics.CompartmentHeat(cfg.inputs,profile,cfg.duration_s,door_height_m=0)
        v=m.temperature_series(y_up(list(probes.values())),t)
        p=SOUT/f"prediction_{c}.csv"
        with p.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["time_s",*[f"Tree {i}-{j}" for i,j in probes]]);w.writerows(np.column_stack([t,v]))
        if abs(m.budget_j["residual"])>m.budget_j["prescribed"]*1.e-9: raise ValueError("Energy budget failed")
        seal[c]=dict(deck_sha256=cfg.deck_sha256,output_sha256=core.sha(p),energy_budget_j=m.budget_j,
                     deck_url=cfg.deck_url,peak_command_mw=max(q for _,q in cfg.source_schedule),duration_s=cfg.duration_s,
                     fds_reference_leak_m2_at_50pa=cfg.fds_reference_leak_m2_at_50_pa)
    core.write_json(SOUT/"prediction_lock.json",dict(physics_sha256=fit["physics_sha256"],profile_sha256=fit["profile_sha256"],
        cases=seal,selection="All remaining no-fan, closed-door, commercial heptane cases from 11 pinned NRC decks that have not previously been used in thermal fitting or scoring. 07 repeats 01; 08 repeats previously scored 02. Same physical room; distinct trial trajectories, NOT independent sites. NRC18 open and NRC17 different fuel excluded."))

def run_score():
    fit=validate_fit();lock=json.loads((SOUT/"prediction_lock.json").read_text())
    if lock["profile_sha256"]!=fit["profile_sha256"] or lock["physics_sha256"]!=fit["physics_sha256"]:raise ValueError("Lock mismatch")
    rows=[];summary=[];coverage=[];checks={};grad=[]
    for c in CASES:
        cfg,layout,t=scene(c);keys=list(layout);p=SOUT/f"prediction_{c}.csv"
        if core.sha(p)!=lock["cases"][c]["output_sha256"]: raise ValueError("Broken per-case seal")
        exp=core.decks.STATIC/"references"/f"NIST_NRC_Test_{c}_file_1.csv";fds=exp.with_name(f"NIST_NRC_{c}_devc.csv")
        checks[c]=dict(exp=checked_path(exp),fds=checked_path(fds))
        te,e=get_data(exp,keys,"EXP");tf,f=get_data(fds,keys,"FDS");tp,v=get_data(p,keys,"FireWorld")
        at=np.searchsorted(te,t)
        if not(np.array_equal(t,te[at]) and np.array_equal(t,tp) and max(tf)>=max(t) and min(tf)<=min(t) and np.max(np.diff(tf))<10.3):
            raise ValueError("Time domain mismatch")
        f=np.column_stack([np.interp(t,tf,f[:,j]) for j in range(len(keys))])
        e0=e[at]-e[at[0]];arrs=(v-v[0],f-f[0]);valid=set()
        for k,(i,j) in enumerate(keys):
            if missing_channel(e[:,k]): reason="missing_999_then_zeros"
            elif (i,j)==(4,9): reason="Table_E1_inoperative" # NRC08 constant 3330, not standard sentinel
            elif (c,i,j) in BAD: reason="Table_E1_intermittent"
            elif not np.allclose(layout[(i,j)],(*PHYSICAL_XY[i-1],round(.35*j,2))): reason="coordinate_mismatch"
            else:reason="included"
            coverage.append(dict(case=c,tree=i,level=j,status=reason))
            if reason!="included": continue
            if e[:,k].min() < -50 or e[:,k].max()>1500 or np.ptp(e[:,k])==0: raise ValueError("Unexpected unusable temperature channel")
            valid.add((i,j)); sc=[score(t,e0[:,k],a[:,k]) for a in arrs];common=all(s["event_class"]=="hit" for s in sc)
            for m,s in zip(MODELS,sc):rows.append(dict(case=c,model=m,tree=i,level=j,common_hit=common,**s))
        for i in range(1,8):
            if (i,1) not in valid or (i,10) not in valid:continue
            j1,j2=keys.index((i,1)),keys.index((i,10));ge=(e0[:,j2]-e0[:,j1])/3.15
            for m,a in zip(MODELS,arrs):
                gp=(a[:,j2]-a[:,j1])/3.15
                grad.append(dict(case=c,tree=i,model=m,mae_c_per_m=np.abs(gp-ge).mean()))
        for m in MODELS:
            sub=[r for r in rows if r["case"]==c and r["model"]==m];gg=[r for r in grad if r["case"]==c and r["model"]==m]
            hits=[r["absolute_timing_error_s"] for r in sub if r["common_hit"]]
            summary.append(dict(case=c,model=m,n_probes=len(sub),**{k:mean(r[k] for r in sub) for k in
                ("mae_c","bias_c","absolute_peak_error_c","measured_peak_rise_c","predicted_peak_rise_c","absolute_timing_error_s")},
                **{k:sum(r["event_class"]==k for r in sub) for k in ("hit","miss","false_alarm","neither")},
                common_hits=len(hits),common_hit_timing_mae_s=mean(hits),gradient_mae_c_per_m=mean(x["mae_c_per_m"] for x in gg)))
    counts={"n_probes","hit","miss","false_alarm","neither","common_hits"}
    for m in MODELS:
        sub=[r for r in summary if r["model"]==m]
        summary.append(dict(case="four_case_macro",model=m,**{k:sum(r[k] for r in sub) if k in counts else mean(r[k] for r in sub)
            for k in sub[0] if k not in ("model","case")}))
    for name,data in [("case_scores.csv",summary),("per_probe_scores.csv",rows),("coverage.csv",coverage),("vertical_gradient.csv",grad)]:
        core.write_csv(SOUT/name,data)
    core.write_json(SOUT/"scoring_manifest.json",dict(archives=checks,script_sha256=core.sha(Path(__file__)),reference=core.old.REPORT,
        notes="Full duration, strict nominal XYZ, official missing sentinel and Table E-1 intermittent failure excluded in full. All labels and measurements are as in NRC03 primary protocol. No matched historical native heat adapters exist for these 4 cases, hence no native score. Average within probe then within case then equal case weights, counts summed (not independent replicates). FireWorld uses prescribed chemical MW, not measured HRR or oxygen-limited combustion; no leak-flow pressure law or bead/radiation sensor. FDS model includes a nominal leakage connection."))
    for r in summary:print(r["case"],r["model"],r["n_probes"],round(r["mae_c"],2),round(r["bias_c"],2),r["hit"],r["miss"])

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("action",choices=("predict","score"));a=cli.parse_args()
    SOUT.mkdir(parents=True,exist_ok=True);{"predict":predict,"score":run_score}[a.action]()
