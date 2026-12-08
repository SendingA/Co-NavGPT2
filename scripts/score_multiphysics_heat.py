"""Validate sealed NRC native-temperature predictions against physical and FDS thermocouples."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_multiphysics_heat import CASES, RAW, OUT, cc, layout

REPORT="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf"
# NIST SP 1013-1, Table D-1, columns 38-107 (m); all trees have z = 0.35*j.
PHYSICAL_XY=((5,3.58),(10.85,6.85),(10.85,2.2),(10.85,1.35),(10.85,.55),(11.95,3.58),(16.7,3.58))
# Appendix E Table E-1, selected tests: 4-9 inoperative (all three);
# 5-9 intermittent/odd for NRC 14, no official reliable subinterval given.
INTERMITTENT={("14",5,9)}
NUM=["mae_c","bias_c","measured_peak_rise_c","predicted_peak_rise_c","peak_bias_c","absolute_peak_error_c"]
MODELS=("FireWorld","FDS")
SETS=("coordinate_matched","id_matched")
WINDOWS=("full","first300")
def missing_channel(x):
    return x[0]==999 and np.all(x[1:]==0)

def get_data(path, keys, kind):
    with path.open(newline="") as f:
        rr=csv.reader(f)
        units=[s.strip() for s in next(rr)] if kind=="FDS" else None
        header=[s.strip() for s in next(rr)]
        time="time_s" if kind=="FireWorld" else "Time"
        selected=[header.index(time)]
        for key in keys:
            label=("Tr " if kind=="FDS" else "Tree ")+"%d-%d"%key
            if header.count(label)!=1: raise ValueError((path,label))
            selected.append(header.index(label))
        if units and (units[selected[0]]!="s" or {units[i] for i in selected[1:]}!={"C"}):
            raise ValueError("FDS units differ")
        arr=np.asarray([[float(r[i]) for i in selected] for r in rr if r])
    if not np.all(np.diff(arr[:,0])>0) or not np.isfinite(arr).all(): raise ValueError(path)
    return arr[:,0], arr[:,1:]

def event(t,x):
    if not np.isfinite(x).all() or not np.all(np.diff(t)==10): raise ValueError("gaps on event grid")
    flag=x>=20
    hits=np.flatnonzero(flag[1:]&flag[:-1])
    return float(t[hits[0]]) if len(hits) else None

def score(t, obs, pred):
    ot,pt=event(t,obs), event(t,pred)
    label=("hit" if pt is not None else "miss") if ot is not None else ("false_alarm" if pt is not None else "neither")
    bias=np.max(pred)-np.max(obs)
    return dict(n_samples=len(t),mae_c=np.mean(np.abs(pred-obs)),bias_c=np.mean(pred-obs),
                measured_peak_rise_c=np.max(obs),predicted_peak_rise_c=np.max(pred),peak_bias_c=bias,
                absolute_peak_error_c=abs(bias),measured_t20_s=ot,predicted_t20_s=pt,
                event_class=label,timing_bias_s=pt-ot if label=="hit" else None,
                absolute_timing_error_s=abs(pt-ot) if label=="hit" else None)

def checked_path(path):
    meta=json.loads(path.with_suffix(".csv.source.json").read_text())
    if cc.old.sha(path)!=meta["sha256"]: raise ValueError(path)
    return meta

def mean(values):
    vals=[v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None

def save(name,rows):
    with (OUT/name).open("w", newline="") as st:
        ww=csv.DictWriter(st,fieldnames=list(rows[0])); ww.writeheader(); ww.writerows(rows)

def graph(case,grid,records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,sharex=True,sharey=True,figsize=(9.8,7.5),layout="constrained")
    for col,i in enumerate([1,3,7]):
        for row,j in enumerate([10,3,1]):
            ax=axes[row,col]; obs,fw,fds=records[(i,j)]
            for a,l,c,ls in [(obs,"Measured thermocouple","black","-"),(fw,"FireWorld field (proxy)","#be4c23","--"),
                           (fds,"FDS thermocouple","#2366a3","-")]:
                ax.plot(grid,a,label=l,c=c,ls=ls,lw=1.5)
            ax.set_title(f"Tree {i}-{j}, {0.35*j:.2f} m"); ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=7); fig.suptitle(f"NIST/NRC {case} — time-resolved temperature rise")
    fig.supxlabel("Time from fuel-spray command (s)"); fig.supylabel("Temperature rise from t = 0 (°C)")
    fig.savefig(OUT/f"temperature_{case}.pdf"); plt.close(fig)

def main():
    all_rows=[]; checks=[]; sources={}; gradients=[]
    for case in CASES:
        pred=OUT/f"prediction_{case}.csv"
        seal=json.loads((OUT/f"prediction_{case}.json").read_text())
        if (seal["prediction_sha256"]!=cc.old.sha(pred) or not seal["native_legacy_beam_bitwise_identical"]
                or seal["predictor_sha256"]!=cc.old.sha(ROOT/"scripts/validate_multiphysics_heat.py")):
            raise ValueError("Prediction parity or hash mismatch")
        dev=RAW/"references"/f"NIST_NRC_{case}_devc.csv"
        exp=RAW/"references"/f"NIST_NRC_Test_{case}_file_1.csv"
        sources[case]={"fds":checked_path(dev),"exp":checked_path(exp),"native_sha256":cc.old.sha(pred),
                       "deck":"https://raw.githubusercontent.com/firemodels/fds/"+cc.REV+f"/Validation/NIST_NRC/FDS_Input_Files/NIST_NRC_{case}.fds"}
        coords=layout(case); keys=list(coords); grid,FW=get_data(pred,keys,"FireWorld")
        te,E=get_data(exp,keys,"EXP"); tf,F=get_data(dev,keys,"FDS")
        if (not np.array_equal(grid,np.arange(0,seal["duration_s"]+1,10)) or grid[0]<max(min(te),min(tf))
                or grid[-1]>min(max(te),max(tf)) or not np.all(np.diff(te)==10)
                or max(np.diff(tf))>10.2): raise ValueError("Clock/gap mismatch; never extrapolate")
        erows=np.searchsorted(te,grid)
        if not np.array_equal(te[erows],grid): raise ValueError("Expected exact measured clock")
        records={}; source_xy=np.array(seal["nozzle_xyz_fds_m"][:2])
        for k,(i,j) in enumerate(keys):
            xyz=coords[i,j]; phys=(*PHYSICAL_XY[i-1],round(.35*j,2))
            xyz_match=np.allclose(xyz,phys,rtol=0,atol=1e-6)
            missing=missing_channel(E[:,k]); intermittent=(case,i,j) in INTERMITTENT
            checks.append(dict(case=case,probe=f"Tree {i}-{j}",fds_x_m=xyz[0],fds_y_m=xyz[1],fds_z_m=xyz[2],
                               physical_x_m=phys[0],physical_y_m=phys[1],physical_z_m=phys[2],
                               offset_m=round(np.linalg.norm(np.subtract(xyz,phys)),5),
                               status="missing_999_then_zeros" if missing else "intermittent_table_E1" if intermittent else "coordinate_match" if xyz_match else "id_only"))
            if missing or intermittent: continue
            e,fw,fds=E[erows,k],FW[:,k],np.interp(grid,tf,F[:,k])
            if (min(e)<-50 or max(e)>1500 or np.all(e==0)): raise ValueError("Unknown measurement quality")
            e=e-e[0]; fw=fw-fw[0]; fds=fds-fds[0]; records[(i,j)]=(e,fw,fds)
            for window in WINDOWS:
                sel=grid<=(300 if window=="first300" else grid[-1])
                for model,values in zip(MODELS,[fw,fds]):
                    all_rows.append(dict(case=case,tree=i,level=j,height_m=xyz[2],horizontal_range_m=np.linalg.norm(source_xy-xyz[:2]),
                                  coordinate_match=bool(xyz_match),window=window,model=model,**score(grid[sel],e[sel],values[sel])))
        for i in range(1,8):
            if i==2: continue  # same strict-coordinate primary coverage
            ge=(records[i,10][0]-records[i,1][0])/(3.50-.35)
            for m,model in enumerate(MODELS,1):
                gp=(records[i,10][m]-records[i,1][m])/(3.50-.35)
                gradients.append(dict(case=case,tree=i,model=model,vertical_gradient_mae_c_per_m=np.abs(gp-ge).mean(),
                                       vertical_gradient_bias_c_per_m=(gp-ge).mean(),
                                       mean_measured_top_minus_bottom_c=float(np.mean(ge)*3.15),
                                       mean_predicted_top_minus_bottom_c=float(np.mean(gp)*3.15)))
        graph(case,grid,records)
    summary=[]
    for scope in SETS:
        for window in WINDOWS:
            for model in MODELS:
                cases=[]
                for case in CASES:
                    rows=[r for r in all_rows if r["case"]==case and r["model"]==model and r["window"]==window
                          and (scope=="id_matched" or r["coordinate_match"])]
                    counts={lab:sum(r["event_class"]==lab for r in rows) for lab in ("hit","miss","false_alarm","neither")}
                    a=dict(scope=scope,window=window,model=model,case=case,n_probes=len(rows),
                           **{n:mean(r[n] for r in rows) for n in NUM},**counts,
                           timing_bias_s=mean(r["timing_bias_s"] for r in rows),
                           absolute_timing_error_s=mean(r["absolute_timing_error_s"] for r in rows))
                    cases.append(a)
                ag={k:sum(x[k] for x in cases) for k in ("n_probes","hit","miss","false_alarm","neither")}
                avg={k:mean(x[k] for x in cases) for k in NUM+["timing_bias_s","absolute_timing_error_s"]}
                summary.extend([*cases,dict(scope=scope,window=window,model=model,case="case_macro",**ag,**avg)])
    save("per_probe_scores.csv",all_rows); save("case_scores.csv",summary)
    save("coverage.csv",checks); save("vertical_gradient.csv",gradients)
    (OUT/"scoring_manifest.json").write_text(json.dumps(dict(report=REPORT,sources=sources,
        thermal_observables="EXP: bare-bead Type K (reported 10 s averages); FDS: archived THERMOCOUPLE; FW: native snapshot field, no bead radiation or thermal inertia. No time shift, no tuning, no temperature rescaling; t=0 is nominal start of fuel spray, not observed ignition. Records share timestamps but physical averaging and bead response differ.",
        match="Primary: match all three XYZ against Table D-1 and exclude official unavailable channels (999 then all zero in original uncropped series) and any documented partial failure (Table E-1: 14 Tree 5-9, no trusted interval specified); secondary: include all remaining same-ID channels regardless of coordinate offset.",
        statistical_unit="Time-mean per matched probe; mean across probes within each run, then 3 equally weighted cases; case_macro n_probes/counts are summed probe-case records (not independent replicates). Timing means only in hits, first confirmed crossing at 10 s resolution; no event is right-censored by the observation window. No universal safety criterion implied by the +20 C diagnostic.",
        gradient="Supplementary, strict coordinates only; spatial temperature-rise gradient (top minus bottom) divided by 3.15 m, 6 paired trees per case, full period. Not a heat-flux measurement.",
        scorer_sha256=cc.old.sha(Path(__file__)),protocol_sha256=cc.old.sha(OUT/"protocol.json")),indent=2)+"\n")
    for r in summary:
        if r["scope"]=="coordinate_matched" and r["window"]=="full": print(r,flush=True)

if __name__=="__main__": main()
