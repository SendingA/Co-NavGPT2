"""Score sealed plume-exchange predictions without fitting (also: --self-test)."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"outputs/validation/plume_exchange_v3"
PREV=ROOT/"outputs/validation/fireworld_multicase_v1"
REF={"FAA":PREV/"faa/aligned.csv","NRC":PREV/"transfer/aligned.csv"}
CAND=DEST/"candidate.csv"
LOCK=DEST/"seal.json"
TOP=("LT_Fwd","LT_Mid","LT_Aft")
HEIGHT=("LT_High","LT_Med","LT_Low")
NEW=("01","07","08","13","18")
OLD=("02","09","14","15")
NRC=tuple(sorted((*NEW,*OLD,"03","17")))
MODELS=("v2","candidate","fds","v2_native15","candidate_native15")


def verify():
    manifest=json.loads(LOCK.read_text())["files"]
    needed=(Path(__file__).resolve(),CAND,DEST/"protocol.json",*REF.values())
    if not isinstance(manifest,dict) or any(str(p.relative_to(ROOT)) not in manifest for p in needed):
        raise ValueError("Seal must include scorer, protocol, predictions, and two old reference alignments")
    for rel,h in manifest.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(f"Seal mismatch: {rel}")


def records(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def finite(r,k):
    return float(r[k]) if r[k] else np.nan


def key(camp,r):
    return (camp,str(int(r["case"])).zfill(2),r["channel"] if camp=="FAA" else "Trans",float(r["time_s"]))


def align():
    by={}
    for r in records(CAND):
        k=key(r["campaign"], r)
        if r["campaign"] not in REF or r["channel"]!=k[2] or k in by: raise ValueError(f"Unexpected or duplicate key {k}")
        models=MODELS[:2] if k[0]=="FAA" else (*MODELS[:2],*MODELS[3:])
        pp={m:finite(r,m) for m in models}
        if any(not np.isfinite(y) or not 0<=y<=100.00001 for y in pp.values()): raise ValueError(f"Nonphysical candidate {k}")
        by[k]=pp
    out=defaultdict(list); consumed=set();maxdiff={"v2":0.,"v2_native15":0.}
    for camp,path in REF.items():
        for r in records(path):
            k=key(camp,r)
            if k in consumed or k not in by: raise ValueError(f"Invalid alignment {k}")
            consumed.add(k);y=by[k]
            if camp=="FAA":
                actual={"v2":finite(r,"v2")};observed=finite(r,"measured")
            else:
                actual={"v2":finite(r,"fireworld_v2"),"v2_native15":finite(r,"fireworld_v2_native15")}
                observed=finite(r,"experiment")
            for model,refval in actual.items():
                d=abs(y[model]-refval);maxdiff[model]=max(maxdiff[model],d)
                if not np.isfinite(d) or d>1e-6: raise ValueError(f"Old predictions not reproduced: {k} {model}: {d}")
            f=finite(r,"fds");ok=r["common"]=="1" and np.isfinite([observed,f]).all()
            # Keep even non-common samples as NaN, so threshold runs cannot bridge missing samples.
            out[k[:3]].append((k[3],{"measured":observed if ok else np.nan,"fds":f if ok else np.nan,**y}))
    if consumed!=set(by): raise ValueError("Prediction timestamps not accounted for")
    expected={("FAA",i,ch) for i in ("01","02","03") for ch in TOP+HEIGHT}|{("NRC",i,"Trans") for i in NRC}
    if set(out)!=expected: raise ValueError("Incomplete or unexpected case/beam inventory")
    return out,maxdiff


def crossing(t,x,period):
    start=last=None;minimum=5. if period==1 else 10.
    for sec,val in zip(t,x):
        if not np.isfinite(val) or val>90:
            start=last=None;continue
        if last is None or not np.isclose(sec-last,period,atol=.01,rtol=0):start=sec
        if sec-start>=minimum-1e-8:return float(start)
        last=sec
    return None


def metrics(t,o,y,f,period):
    ok=np.isfinite(o+y+f)
    if not np.any(ok):return {"n":0,"mae_pp":None,"bias_pp":None,"mae_vs_fds_pp":None,
        "observed_onset_s":None,"predicted_onset_s":None,"onset_class":"unknown","timing_abs_error_s":None}
    a,b=(crossing(t,np.where(ok,z,np.nan),period) for z in (o,y))
    kind="hit" if a is not None and b is not None else "miss" if a is not None else "false_crossing" if b is not None else "neither"
    err=y[ok]-o[ok]
    return {"n":int(ok.sum()),"mae_pp":float(np.abs(err).mean()),"bias_pp":float(err.mean()),
            "mae_vs_fds_pp":float(np.abs(y[ok]-f[ok]).mean()),"observed_onset_s":a,"predicted_onset_s":b,
            "onset_class":kind,"timing_abs_error_s":None if kind!="hit" else abs(b-a)}


def mean(x):
    v=[z for z in x if z is not None];return float(np.mean(v)) if v else None


def summarize(rows):
    cases=sorted({r["case"] for r in rows})
    ans={"n_cases":len(cases),"n_beams":len(rows),"n_readings":sum(r["n"] for r in rows),
         "onset_counts":{k:sum(r["onset_class"]==k for r in rows) for k in ("hit","miss","false_crossing","neither","unknown")}}
    for metric in ("mae_pp","bias_pp","mae_vs_fds_pp","timing_abs_error_s"):
        vals={c:mean(r[metric] for r in rows if r["case"]==c) for c in cases}
        ans[metric]=mean(vals.values())
    return ans


def to_curves(trace):
    t=np.array([r[0] for r in trace]);series={k:np.array([r[1][k] for r in trace]) for k in trace[0][1]}
    if not np.all(np.diff(t)>0):raise ValueError("Non-monotonic optical time series")
    return t,series


def write_rows(path, rows):
    with path.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    def draw(ax,beamkeys):
        curves=[to_curves(data[k]) for k in beamkeys];t=curves[0][0]
        for name,color,sty,lw in (("measured","#24272b","-",1.9),("candidate","#d55e00","-",1.6),
                        ("v2","#0072b2","--",1.35),("fds","#71629b","-.",1.4)):
            y=np.mean([v[name] for _,v in curves],axis=0)
            ax.plot(t,y,sty,color=color,lw=lw,label={"measured":"Physical measurement","candidate":"Candidate",
                      "v2":"Frozen v2","fds":"Archived FDS"}[name])
        ax.grid(alpha=.16);ax.set_ylim(0,108)
    def formatting(fig,ax,title):
        fig.suptitle(title,fontsize=14);fig.supxlabel("Seconds since ignition")
        fig.supylabel("Light transmission (% per metre)")
        handles,labs=ax.get_legend_handles_labels()
        fig.legend(handles,labs,loc="upper center",bbox_to_anchor=(.5,.955),ncol=4,frameon=False)
        fig.tight_layout(rect=(.03,.035,.998,.90))
    with PdfPages(DEST/"comparison.pdf") as pdf:
        fig,axes=plt.subplots(3,2,figsize=(10.5,9),sharey=True)
        for j,i in enumerate(("01","02","03")):
            for k,(name,beams) in enumerate((("Ceiling",TOP),("Height sweep",HEIGHT))):
                draw(axes[j,k],[("FAA",i,ch) for ch in beams]);axes[j,k].set_title(f"Test {i}: {name} (mean of 3 paths)")
        formatting(fig,axes[0,0],"FAA cargo | optical paths averaged for display; scores are per beam")
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(4,3,figsize=(12,11),sharey=True)
        for ax,i in zip(axes.flat,NRC):
            draw(ax,[("NRC",i,"Trans")]);ax.set_title(f"NRC {i}"+(" | nominal toluene" if i=="17" else ""))
        axes.flat[-1].axis("off");formatting(fig,axes[0,0],"NIST/NRC | one near-ceiling optical path per test")
        pdf.savefig(fig);plt.close(fig)


def score():
    verify()
    data,d=align(); rows=[]
    for (camp,i,ch),trace in sorted(data.items()):
        t,z=to_curves(trace)
        for w,end in (("full",t[-1]),) if camp=="FAA" else (("early",300.),("full",t[-1])):
            ix=t<=end; models=MODELS[:3] if camp=="FAA" else MODELS
            for m in models:
                r={"campaign":camp,"case":i,"channel":ch,"window":w,"model":m}
                r.update(metrics(t[ix],z["measured"][ix],z[m][ix],z["fds"][ix],1 if camp=="FAA" else 10))
                rows.append(r)
    defs={
      "faa_train_ceiling":("FAA",("01",),TOP),"faa_test1_heights":("FAA",("01",),HEIGHT),
      "faa_replay_ceiling":("FAA",("02","03"),TOP),"faa_replay_heights":("FAA",("02","03"),HEIGHT),
      "faa_replay_all":("FAA",("02","03"),TOP+HEIGHT),"nrc_train03":("NRC",("03",),("Trans",)),
      "nrc_new_in_prior_study":("NRC",NEW,("Trans",)),"nrc_replay4":("NRC",OLD,("Trans",)),
      "nrc_no_fit_heptane9":("NRC",NEW+OLD,("Trans",)),"nrc17_surrogate":("NRC",("17",),("Trans",)),
      "nrc_repeat09":("NRC",("09",),("Trans",)),"nrc_closed_low_01_07":("NRC",("01","07"),("Trans",)),
      "nrc_closed_02_08":("NRC",("02","08"),("Trans",)),"nrc_closed_high13":("NRC",("13",),("Trans",)),
      "nrc_open_source_offsets":("NRC",("14","15","18"),("Trans",))}
    groups={}; table=[]
    for group,(camp,cases,channels) in defs.items():
        filtered=[r for r in rows if r["campaign"]==camp and r["case"] in cases and r["channel"] in channels]
        gr=groups[group]={}
        for w,m in sorted({(r["window"],r["model"]) for r in filtered}):
            result=summarize([r for r in filtered if r["window"]==w and r["model"]==m])
            gr.setdefault(w,{})[m]=result
            counts=result["onset_counts"]
            table.append({"group":group,"window":w,"model":m,**{k:v for k,v in result.items() if k!="onset_counts"},**counts})
    write_rows(DEST/"metrics.csv",rows);write_rows(DEST/"group_metrics.csv",table)
    (DEST/"summary.json").write_text(json.dumps({
        "seal_sha256":sha256(LOCK.read_bytes()).hexdigest(),"maximum_v2_replay_error_pp":d,
        "methods":"Metrics use aligned physical observations, already independently audited for missing channels. FDS is a second target, not ground truth. Positive bias means too transparent. Group mean weights each beam, then each case equally. T90 requires sustained <=90%/m for 5s (FAA) or 2 adjacent 10s samples (NRC); timing MAE conditional on paired hits. NRC 01/07/08/13/18 were new in the PRIOR study only. Native15 secondary = identical NRC field sampled on 15cm voxels. All cases are exposed retrospective tests. See protocol for actual training split.",
        "groups":groups},indent=2,allow_nan=False)+"\n")
    plot(data)
    print(f"{len(rows)} case-beam/window/model rows; baseline max differences = {d}")


def self_test():
    t=np.arange(11.);o=np.where(t>=4,90.,100.);y=np.where(t>=5,80.,100.)
    for z in (o,y):assert crossing(t,z,1) in (4.,5.)
    assert metrics(t,o,y,o,1)["timing_abs_error_s"]==1
    assert crossing(np.array([0.,10.,30.]),np.array([100.,80.,80.]),10) is None
    s=metrics(t,o,np.ones(11)*100,o,1);assert s["onset_class"]=="miss" and s["timing_abs_error_s"] is None
    s=metrics(t,100+o*.001,np.ones(11)*80,o,1);assert s["onset_class"]=="false_crossing" and s["bias_pp"]<0
    print("Synthetic alignment, missing threshold, sign and timing tests passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true")
    (self_test if p.parse_args().self_test else score)()
