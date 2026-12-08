"""Sealed, offline-replayable NRC v2 transfer scoring; no fitting or reference access on import."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/validation/fireworld_multicase_v1/transfer"
CACHE = ROOT/"data/raw/nrc_multicase_v1/references"
MODELS = ("fireworld_v2","fireworld_v2_native15","fds")
OPTICAL = {"experiment":"Trans. (%/m)","fds":"Trans"}
RANGES = (("early",300.),("full",None))
PIN = {"experiment":"exp","fds":"out"}
LABEL = {"experiment":"NIST/NRC physical measurement (ground truth)",
         "fireworld_v2":"FireWorld v2, continuous field","fds":"Archived NIST FDS"}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify():
    lock = json.loads((OUT/"predictions_seal.json").read_text())
    cases, files = lock["cases"], lock["files"]
    if not cases or len(cases)!=len(set(cases)) or not all(isinstance(i,str) and re.fullmatch(r"\d{2}",i) for i in cases):
        raise ValueError("Expected distinct two-digit NRC case labels")
    need = [Path(__file__).resolve(), OUT/"protocol.json", OUT/"case_manifest.json",
            *(OUT/f"test{i}_predictions.csv" for i in cases)]
    if not isinstance(files,dict) or not all(str(p.relative_to(ROOT)) in files for p in need):
        raise ValueError("Seal does not include the scorer, protocol, case manifest, and every prediction")
    for name,h in files.items():
        p = (ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or digest(p)!=h:
            raise ValueError(f"Bad seal: {name}")
    manifest = json.loads((OUT/"case_manifest.json").read_text())["cases"]
    if set(manifest)!=set(cases):
        raise ValueError("Sealed case inventory and manifest differ")
    return cases,manifest


def obtain(case, role, url):
    u = urlparse(url)
    canonical = (f"NIST_NRC_Test_{case}_file_1.csv" if role=="experiment" else f"NIST_NRC_{case}_devc.csv")
    if (u.scheme!="https" or u.netloc!="raw.githubusercontent.com" or u.query or u.fragment or
            not re.fullmatch(rf"/firemodels/{PIN[role]}/[0-9a-f]{{40}}/NIST_NRC/{re.escape(canonical)}",u.path)):
        raise ValueError(f"Expected an immutable official raw reference for {case} {role}: {url}")
    CACHE.mkdir(parents=True,exist_ok=True)
    p = CACHE/canonical
    record = p.with_suffix(".csv.source.json")
    if record.exists():
        info=json.loads(record.read_text())
        if info["url"]!=url or info["sha256"]!=digest(p):
            raise ValueError(f"Cached source identity/content changed: {p}")
        return p,info
    try:
        with urlopen(url,timeout=30) as resp:
            b=resp.read()
    except HTTPError as exc:
        if exc.code==404:
            return None,{"url":url,"status":"HTTP 404, no pinned reference"}
        raise
    if p.exists():
        if p.read_bytes()!=b:
            raise ValueError(f"Unmanifested cache differs from pinned URL: {p}")
    else:
        with p.open("xb") as f: f.write(b)
    info={"url":url,"path":str(p.relative_to(ROOT)),"sha256":sha256(b).hexdigest()}
    with record.open("x") as f: json.dump(info,f,indent=2);f.write("\n")
    return p,info


def raw_series(path,role):
    if path is None:
        return np.array([]),np.array([]),["file unavailable"]
    with path.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.reader(f))
    solver=role=="fds"
    if len(rows)<1+int(solver):
        return np.array([]),np.array([]),["empty file or no header"]
    names=[v.strip() for v in rows[int(solver)]]
    if names.count("Time")!=1: return np.array([]),np.array([]),["missing/ambiguous time column"]
    it=names.index("Time")
    name=OPTICAL[role]
    problems=[]
    iy=names.index(name) if names.count(name)==1 else None
    if iy is None: problems.append(f"missing or ambiguous exact optical column {name!r}")
    if solver:
        units=[v.strip() for v in rows[0]]
        if it>=len(units) or units[it]!="s": return np.array([]),np.array([]),["unknown FDS time units"]
        if iy is not None and (iy>=len(units) or units[iy]!="%/m"):
            problems.append("unknown FDS optical units");iy=None
    tt,yy=[],[]
    for row in rows[1+int(solver):]:
        if not any(v.strip() for v in row): continue
        tt.append(float(row[it]))
        try: y=float(row[iy]) if iy is not None and iy<len(row) else np.nan
        except ValueError: y=np.nan
        yy.append(y if np.isfinite(y) and 0<=y<110 else np.nan)
    t=np.asarray(tt)
    if not np.isfinite(t).all() or not np.all(np.diff(t)>0):
        return np.array([]),np.array([]),problems+["nonfinite/duplicate/unordered time column"]
    return t,np.array(yy),problems


def read_predictions(i,duration):
    with (OUT/f"test{i}_predictions.csv").open(newline="") as f: data=list(csv.DictReader(f))
    t=np.array([float(r["time_s"]) for r in data])
    if not np.array_equal(t,np.arange(0,duration+1e-8,10)):
        raise ValueError(f"NRC Test {i}: prediction does not cover its declared 10-s clock")
    ys={m:np.array([float(r[m]) for r in data]) for m in MODELS if m!="fds"}
    if any(not np.isfinite(v).all() or np.any((v<0)|(v>100+1e-7)) for v in ys.values()):
        raise ValueError(f"Invalid physical prediction bounds: {i}")
    return t,ys


def onset(t,y):
    a=np.isfinite(y)&(y<=90)
    pair=np.flatnonzero(a[:-1]&a[1:]&np.isclose(np.diff(t),10,atol=1e-6,rtol=0))
    return float(t[pair[0]]) if len(pair) else None


def window_metrics(t,vals,model,hi):
    within=(t>=0)&(t<=hi)
    ts=t[within]
    z={k:v[within] for k,v in vals.items()}
    valid=np.logical_and.reduce([np.isfinite(v) for v in z.values()])
    n=int(valid.sum()); expected=int(hi//10+1); flags=[]
    aa=ts[valid]
    first,last=(float(aa[0]),float(aa[-1])) if n else (None,None)
    if n<2: flags.append("insufficient")
    if n<.8*expected: flags.append("sparse_lt80pct")
    if not n or first>0+1e-6: flags.append("missing_start")
    if not n or last<hi-1e-6: flags.append("missing_end")
    adjacent=valid[:-1]&valid[1:]&np.isclose(np.diff(ts),10,atol=1.e-6,rtol=0)
    a=onset(ts,np.where(valid,z["experiment"],np.nan))
    b=onset(ts,np.where(valid,z[model],np.nan))
    oc=("unknown" if not adjacent.any() else
        ("hit" if b is not None else "miss") if a is not None else
        ("false_crossing" if b is not None else "neither"))
    if n<2: mae=bias=distance=None
    else:
        d=z[model][valid]-z["experiment"][valid]
        mae,bias,distance=map(float,(abs(d).mean(),d.mean(),abs(z[model][valid]-z["fds"][valid]).mean()))
    return {"n":n,"expected":expected,"coverage":n/expected,"first_s":first,"last_s":last,
            "n_exp_invalid_at_recorded_times":int((~np.isfinite(z["experiment"])).sum()),
            "n_exp_above_100_kept":int((z["experiment"]>100).sum()),
            "n_fds_invalid_at_recorded_times":int((~np.isfinite(z["fds"])).sum()),
            "n_unrecorded_timestamps":expected-len(ts),"adequate":not flags,
            "status":";".join(flags) if flags else "ok","mae_pp":mae,"bias_pp":bias,
            "mae_vs_fds_pp":distance,"observed_onset_s":a,"predicted_onset_s":b,
            "onset_class":oc,"onset_abs_error_s":None if oc!="hit" else abs(a-b)}


def mean(items):
    return float(np.mean(items)) if items else None


def pool(rows):
    return {"n_cases":len(rows),"n_scorable":sum(r["mae_pp"] is not None for r in rows),
            "n_adequate":sum(r["adequate"] for r in rows),
            "case_ids":[r["case"] for r in rows],
            "mae_pp":mean([r["mae_pp"] for r in rows if r["mae_pp"] is not None]),
            "bias_pp":mean([r["bias_pp"] for r in rows if r["bias_pp"] is not None]),
            "observed_hit_onset_mae_s":mean([r["onset_abs_error_s"] for r in rows if r["onset_abs_error_s"] is not None]),
            "onset_counts":{k:sum(r["onset_class"]==k for r in rows) for k in ("hit","miss","false_crossing","neither","unknown")}}


def write_csv(path,data,keys):
    with path.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=keys);w.writeheader();w.writerows(data)


def graphic(pdf,i,c,t,z,rows):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    breaks=np.flatnonzero(np.diff(t)>10.000001)+1
    x=np.insert(t,breaks,np.nan)
    for m,color,style in (("experiment","#202124","-"),("fireworld_v2","#c04b00","--"),("fds","#2267a4","-.")):
        ax.plot(x,np.insert(z[m],breaks,np.nan),label=LABEL[m],color=color,ls=style,lw=1.6,
                marker="." if m=="experiment" else None,ms=3)
    r=next(r for r in rows if r["model"]=="fireworld_v2" and r["window"]=="full")
    ax.set(xlim=(0,c["duration_s"]),ylim=(0,110),xlabel="Time since ignition (s)",
           ylabel="Light transmission (% per metre)",title=f"NIST/NRC Test {i}   |   {c['group']}   |   {r['n']}/{r['expected']} common times")
    ax.text(.01,.02,r["status"].replace("_"," "),transform=ax.transAxes,color="#555",fontsize=9)
    ax.grid(alpha=.16);ax.legend(loc="best",frameon=False)
    pdf.savefig(fig);plt.close(fig)


def run():
    cases,manifest=verify()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    all_metrics,aligned,sources,traces=[],[],{},{}
    for i in cases:
        c=manifest[i];end=float(c["duration_s"])
        tp,yp=read_predictions(i,end)
        raw,sources[i],flags={},{},{}
        for role in ("experiment","fds"):
            path,sources[i][role]=obtain(i,role,c["experiment_url" if role=="experiment" else "fds_url"])
            tt,ss,flags[role]=raw_series(path,role);raw[role]=(tt,ss)
        te,ey=raw["experiment"];tf,fy=raw["fds"]
        inside=(te>=0)&(te<=end)
        on_clock=np.isclose(te/10,np.round(te/10),rtol=0,atol=1e-7)
        t=te[inside&on_clock];idx=np.rint(t/10).astype(int)
        z={"experiment":ey[inside&on_clock],**{m:y[idx] for m,y in yp.items()},
           "fds":np.interp(t,tf,fy,left=np.nan,right=np.nan) if len(tf) else np.full(len(t),np.nan)}
        traces[i]=(t,z)
        common=np.logical_and.reduce([np.isfinite(v) for v in z.values()])
        for j,time in enumerate(t):
            aligned.append({"case":i,"time_s":float(time),"common":int(common[j]),
                    **{k:(float(v[j]) if np.isfinite(v[j]) else None) for k,v in z.items()}})
        for w,limit in RANGES:
            for m in MODELS:
                row={"case":i,"group":c["group"],"model":m,"window":w,
                     **window_metrics(t,z,m,end if limit is None else min(end,limit))}
                if flags["experiment"] or flags["fds"]:
                    row["status"]+=";"+";".join(role+":"+s for role in flags for s in flags[role])
                all_metrics.append(row)
        sources[i]["issues"]=flags
        sources[i]["n_measured_timestamps_not_on_10s_clock"]=int((inside&~on_clock).sum())
    with PdfPages(OUT/"all_cases.pdf") as pdf:
        for i in cases: graphic(pdf,i,manifest[i],*traces[i],[r for r in all_metrics if r["case"]==i])
    write_csv(OUT/"case_summary.csv",all_metrics,tuple(all_metrics[0]))
    write_csv(OUT/"aligned.csv",aligned,("case","time_s","common","experiment",*MODELS))
    summary={"cases":list(cases),"seal_sha256":digest(OUT/"predictions_seal.json"),"sources":sources,
             "method":"Ground truth=physical optical readings, not FDS. Exact matching experimental timestamps on 0:10:duration. FDS linearly interpolated only inside its physical clock, no extrapolation/no interpolation across NaN brackets. Values outside [0,110) or nonnumeric/missing are invalid; small noise >100 kept. Differences use rows finite in all traces, no shift/fitting. At least 2 common values needed for descriptive MAE; adequate = >=80% expected readings and both requested window endpoints present. T90 = first of 2 actual consecutive 10 s samples <=90%/m; classification is conditional on available record, not proof of never crossing when incomplete. Groups weight cases equally. Positive bias=predicted too transparent. FireWorld native15 is the same v2 field sampled on the 15-cm grid, not an independently trained model.",
             "cases_info":manifest,"rows":all_metrics,"groups":{}}
    for g in dict.fromkeys(manifest[i]["group"] for i in cases):
        summary["groups"][g]={}
        for w,_ in RANGES:
            summary["groups"][g][w]={}
            for m in MODELS:
                rr=[r for r in all_metrics if r["group"]==g and r["model"]==m and r["window"]==w]
                summary["groups"][g][w][m]={"all":pool(rr),"adequate_only":pool([r for r in rr if r["adequate"]])}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"Scored {len(cases)} cases, {len(aligned)} measured timestamps and {len(all_metrics)} case-window-model rows.")


def self_test():
    t=np.arange(0.,40.,10); y=np.array([100.,90.,88.,100.])
    z={"experiment":y,"fds":y,"fireworld_v2":y+1,"fireworld_v2_native15":y}
    r=window_metrics(t,z,"fireworld_v2",30)
    assert onset(t,y)==10 and r["mae_pp"]==1 and r["adequate"] and r["onset_class"]=="miss"
    assert onset(np.array([10.,30.]),np.array([89.,88.])) is None
    z["experiment"][:]=np.nan
    r=window_metrics(t,z,"fireworld_v2",300)
    assert r["mae_pp"] is None and r["onset_class"]=="unknown" and not r["adequate"]
    t=np.array([0.,300.]);z={k:np.array([100.,60.]) for k in z}
    r=window_metrics(t,z,"fds",300)
    assert not r["adequate"] and r["n_unrecorded_timestamps"]==29 and r["onset_class"]=="unknown"
    e=np.array([]); assert window_metrics(e,{k:e for k in z},"fds",1800)["n"]==0
    print("NRC scorer synthetic coverage, gaps, thresholds, and missingness checks passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--self-test",action="store_true")
    self_test() if parser.parse_args().self_test else run()
