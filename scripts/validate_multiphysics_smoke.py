"""Three-physics evaluation: fixed, paired optical comparison of v3 / FDS / physical data.

Run with no arguments; --self-test executes deterministic missingness and censoring
tests. Predictions and physical observations come from the independently audited,
SHA-256-locked multidomain studies. No fit, time alignment, or baseline renormalization.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import score_plume_exchange as sealed

OUT=ROOT/"outputs/validation/fireworld_three_physics_v1/smoke"
TARGETS={"FireWorld v3":"candidate","Archived FDS":"fds"}
PRIMARY={"01","02","07","08","09","13","14","15","18"}
LOCK_SHA="959487d7053913dabe4d75064608da58b595e6a645d55a14f1fc190fade481c8"


def ratio(num,den):
    return float(num/den) if den else None


def opacity_times(t,o,p,period):
    """Left-observation hold on [ti,ti+1); no crossing reconstruction over gaps."""
    t,o,p=map(lambda a:np.asarray(a,dtype=float),(t,o,p))
    d=np.diff(t)
    obsok=np.isfinite(o[:-1])&np.isfinite(o[1:])
    predok=np.isfinite(p[:-1])&np.isfinite(p[1:])
    good=np.isclose(d,period,rtol=0,atol=1e-6)&obsok&predok
    gt,model=(x[:-1]<=90 for x in (o,p))
    def sec(mask): return float(d[good&mask].sum())
    total=float(d[good].sum()); dark=sec(gt);clear=sec(~gt)
    miss=sec(gt&~model); false=sec(~gt&model)
    return {"interval_count":int(good.sum()),"common_exposure_s":total,"measured_obscured_s":dark,
            "measured_clear_s":clear,"false_clear_s":miss,"false_obscured_s":false,
            "false_clear_rate":ratio(miss,dark),"false_obscured_rate":ratio(false,clear)}


def mean(items):
    v=[x for x in items if x is not None];return float(np.mean(v)) if v else None


def aggregate(rows):
    per_case=defaultdict(list)
    for r in rows: per_case[r["case"]].append(r)
    def case_mean(k):return mean(mean(r[k] for r in rr) for rr in per_case.values())
    entry={"n_fires":len(per_case),"n_beams":len(rows),"n_common_readings":sum(r["n"] for r in rows)}
    for k in ("mae_pp","bias_pp","timing_abs_error_s","timing_signed_error_s","false_clear_rate","false_obscured_rate"):
        entry["case_mean_"+k]=case_mean(k)
    for k in ("common_exposure_s","measured_obscured_s","measured_clear_s","false_clear_s","false_obscured_s"):
        entry["sum_beam_"+k]=sum(r[k] for r in rows)
    entry["pooled_false_clear_rate"]=ratio(entry["sum_beam_false_clear_s"],entry["sum_beam_measured_obscured_s"])
    entry["pooled_false_obscured_rate"]=ratio(entry["sum_beam_false_obscured_s"],entry["sum_beam_measured_clear_s"])
    event_errors=[r["timing_signed_error_s"] for r in rows if r["timing_signed_error_s"] is not None]
    entry["paired_beam_signed_error_median_s"]=float(np.median(event_errors)) if event_errors else None
    entry["paired_beam_signed_error_minmax_s"]=[float(min(event_errors)),float(max(event_errors))] if event_errors else None
    entry["events"]={k:sum(r["onset_class"]==k for r in rows) for k in ("hit","miss","false_crossing","neither","unknown")}
    return entry


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prim=[r for r in rows if r["campaign"]=="NRC" and r["case"] in PRIMARY and r["window"]=="full"]
    dates=sorted(PRIMARY)
    fig,axes=plt.subplots(1,3,figsize=(11,4.45),layout="constrained")
    for i,(name,sty) in enumerate(zip(TARGETS,("#cc5618","#675b9e"))):
        data={r["case"]:r for r in prim if r["model"]==name}
        yy=np.arange(len(dates))-.15+.3*i
        for ax,key,scale,title in zip(axes,("mae_pp","timing_signed_error_s","false_clear_rate"),
                (1.,1.,100.),("Transmission MAE (pp)","First sustained crossing\nmodel minus observation (s)",
                               "False clear time / measured\nobscured time (%)")):
            ax.scatter([data[c][key]*scale for c in dates],yy,label=name,color=sty,marker=("o","x")[i])
            ax.set_title(title,fontsize=10);ax.set_yticks(range(len(dates)),dates);ax.set_ylim(len(dates)-.55,-.5)
            ax.grid(axis="x",alpha=.18)
    axes[0].set_ylabel("NIST/NRC test");axes[1].axvline(0,c="0.5",lw=.8,ls=":")
    fig.suptitle("Nine previously observed heptane tests | one near-ceiling beam per fire")
    axes[0].legend(fontsize=8,frameon=False);fig.savefig(OUT/"optical_results.pdf");plt.close(fig)


def run():
    if sha256(sealed.LOCK.read_bytes()).hexdigest()!=LOCK_SHA:raise ValueError("Wrong v3 release")
    sealed.verify()
    data,_=sealed.align()
    rows=[];aligned=[]
    for (camp,case,ch),trace in sorted(data.items()):
        t,z=sealed.to_curves(trace)
        oldkey="NIST/NRC full-scale optical observation" if camp=="NRC" else "FAA B707 optical observation"
        period=10 if camp=="NRC" else 1
        o,f=z["measured"],z["fds"]
        allgood=np.isfinite(o)&np.isfinite(f)&np.isfinite(z["candidate"])
        for j,x in enumerate(t):
            aligned.append(dict(campaign=camp,case=case,channel=ch,time_s=float(x),common=int(allgood[j]),
                measured_pct_m=float(o[j]) if np.isfinite(o[j]) else None,
                fireworld_v3_pct_m=float(z["candidate"][j]) if np.isfinite(z["candidate"][j]) else None,
                archived_fds_pct_m=float(f[j]) if np.isfinite(f[j]) else None))
        for cut,lim in ([("full",t[-1]),("early",300)] if camp=="NRC" else [("full",t[-1])]):
            keep=t<=lim
            for name,code in TARGETS.items():
                po=np.where(allgood,o,np.nan)[keep];py=np.where(allgood,z[code],np.nan)[keep]
                r=sealed.metrics(t[keep],po,py,np.where(allgood,f,np.nan)[keep],period)
                a,b=r["observed_onset_s"],r["predicted_onset_s"]
                rows.append({"campaign":camp,"case":case,"channel":ch,"window":cut,"window_end_s":float(lim),
                    "measurement":oldkey,"model":name,**r,"timing_signed_error_s":None if a is None or b is None else b-a,
                    **opacity_times(t[keep],po,py,period)})
    groups={}
    def collect(key,camp,cases,beams):
        grp={}
        for w in (("full","early") if camp=="NRC" else ("full",)):
            grp[w]={m:aggregate([r for r in rows if r["campaign"]==camp and r["case"] in cases
                  and r["channel"] in beams and r["window"]==w and r["model"]==m]) for m in TARGETS}
        groups[key]=grp
    collect("NRC_primary_nine_heptane", "NRC",PRIMARY,{"Trans"})
    collect("NRC_design_03","NRC",{"03"},{"Trans"})
    collect("NRC_17_nominal_toluene_sensitivity","NRC",{"17"},{"Trans"})
    for name,beams in (("ceiling",sealed.TOP),("lower_heights",sealed.HEIGHT),("all_six",sealed.TOP+sealed.HEIGHT)):
        collect("FAA_replay_"+name,"FAA",{"02","03"},beams)
        collect("FAA_development_fire_"+name,"FAA",{"01"},beams)
    OUT.mkdir(exist_ok=True,parents=True)
    for filename,entries in (("beam_metrics.csv",rows),("aligned.csv",aligned)):
        with (OUT/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=entries[0]);w.writeheader();w.writerows(entries)
    report={"source_v3_seal_sha256":LOCK_SHA,"comparison":"Ground truth = physical light transmission (%/m), not FDS. Native FireWorld coarse renderer is not the evaluated field here; v3 continuous source-driven optical prediction. FAA is an external FAA experimental campaign, not NIST/NRC physical measurements.",
        "threshold":"Onset <=90%/m sustained for >=10 s (two consecutive 10-s records) in NRC or >=5 s of 1-s samples in FAA. A miss/false crossing has no timing error. Positive timing error = model late. Quantization limited by sampling period.",
        "false_clear":"For adjacent common valid measured/predicted samples on the original clock, hold both left endpoint states over [t_i,t_i+1). False-clear duration is sum of intervals with measurement <=90 and model >90; conditional rate uses only measured-obscured intervals as denominator. False-obscured uses model <=90 / observation >90 and measured-clear duration. No persistence filter for instantaneous classification; do not infer human tenability, visibility, or actual collision risk. Never bridge data gaps or add duration after the last sample.",
        "aggregation":"Primary MAE, bias and timing error: average per beam, then equally per fire. Distinguish case-mean false-clear rate from beam-time pooled rate. A zero denominator is undefined, not a 0% error. Pooled beam-seconds are not independent trials; no pooled relative risk or cross-campaign significance test.",
        "split":"The nine NRC heptane fires exclude design case 03 and nominal-toluene sensitivity 17. All outcomes were exposed in earlier studies. Repeat pairs 01/07, 02/08 not independent geometries. FAA1 ceiling informed v2; full FAA1 separated as development fire. NRC study measures a single near-ceiling path, not whole-room spatial field.",
        "groups":groups}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(rows)
    print(json.dumps(groups["NRC_primary_nine_heptane"]["full"],indent=2))


def self_test():
    t=np.array([0.,10.,20.,40.,50.,60.])
    o=np.array([90.,89.,91.,80.,np.nan,100.])
    y=np.array([91.,90.,80.,70.,80.,80.])
    z=opacity_times(t,o,y,10)
    assert (z["common_exposure_s"],z["measured_obscured_s"],z["false_clear_s"],z["false_clear_rate"])==(20.,20.,10.,.5)
    assert z["false_obscured_rate"] is None
    assert opacity_times([0,10],[99,99],[89,99],10)["false_obscured_rate"]==1
    assert sealed.crossing(np.array([0,10,30]),np.array([92,88,80]),10) is None
    print("Optical occupancy threshold/gap/denominator checks passed.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--self-test",action="store_true")
    if ap.parse_args().self_test:self_test()
    else:run()
