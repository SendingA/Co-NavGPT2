"""Post-seal independent standard-library audit of physical smoke data and NRC transfer scores."""
from bisect import bisect_left
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/validation/fireworld_multicase_v1/transfer"
MODELS=("fireworld_v2","fireworld_v2_native15","fds")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def optics(path, is_fds):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        rows=csv.reader(fp)
        units=[h.strip() for h in next(rows)] if is_fds else []
        names=[h.strip() for h in next(rows)]
        needed=["Time","Trans"] if is_fds else ["Time","Smoke Conc.","Trans. (%/m)"]
        assert all(names.count(k)==1 for k in needed)
        ids=[names.index(k) for k in needed]
        if is_fds:
            assert [units[j] for j in ids]==["s","%/m"]
        result={}
        for row in rows:
            if not row: continue
            fields=[]
            for j in ids:
                try: fields.append(float(row[j]))
                except (ValueError,IndexError): fields.append(float("nan"))
            tt=fields[0]
            if not math.isfinite(tt) or tt in result: raise ValueError("Missing/duplicate clock")
            result[tt]=tuple(fields[1:])
        if list(result)!=sorted(result): raise ValueError("Clock is not increasing")
        return result


def interp(x,grid,data):
    pos=bisect_left(grid,x)
    if pos<len(grid) and grid[pos]==x: return data[x][0]
    if not 0<pos<len(grid): return math.nan
    a,b=grid[pos-1:pos+1]; va,vb=data[a][0],data[b][0]
    if not (valid(va) and valid(vb)): return math.nan
    return va+(vb-va)*(x-a)/(b-a)


def valid(x):
    return math.isfinite(x) and 0<=x<110


def onset(t,v):
    return next((a for a,b,x,y in zip(t,t[1:],v,v[1:]) if b-a==10 and x<=90 and y<=90),None)


def main():
    seal=load(OUT/"predictions_seal.json")
    for rel,h in seal["files"].items():
        p=(ROOT/rel).resolve()
        assert p.is_relative_to(ROOT) and sha(p)==h
    primary=load(OUT/"summary.json")
    assert primary["seal_sha256"]==sha(OUT/"predictions_seal.json")
    metrics={(r["case"],r["window"],r["model"]):r for r in csv.DictReader((OUT/"case_summary.csv").open())}
    groups={}
    cases={}
    n_checks=0
    for case in seal["cases"]:
        files={}
        for k,commit in (("experiment","704e0d91f15088ae41c6a30a662a7524bf5ff4e8"),
                         ("fds","882194950ce79028ece37ca425642227698654f5")):
            ref=primary["sources"][case][k]; p=(ROOT/ref["path"]).resolve()
            assert p.is_relative_to(ROOT) and sha(p)==ref["sha256"] and f"/{commit}/" in ref["url"]
            assert load(Path(str(p)+".source.json"))["sha256"]==ref["sha256"]
            files[k]=p
        obs=optics(files["experiment"],False); solver=optics(files["fds"],True); fs=sorted(solver)
        with (OUT/f"test{case}_predictions.csv").open() as f:
            pred={float(r["time_s"]):(float(r["fireworld_v2"]),float(r["fireworld_v2_native15"])) for r in csv.DictReader(f)}
        cons=[v[0] for v in obs.values()]; y=[v[1] for v in obs.values()]
        def missing(v):
            return (len(v)>1 and v[0]==999 and all(x==0 for x in v[1:]))
        reasons=[]
        if missing(cons) or missing(y): reasons.append("NIST missing-column sentinel pattern")
        if not any(math.isfinite(c) for c in cons): reasons.append("no finite parent smoke signal")
        if not all(any(valid(x) for x in v) for v in (y,[r[0] for r in solver.values()])):
            reasons.append("no valid optical observations/predictions")
        if len(set(c for c in cons if math.isfinite(c)))<=1 or len(set(x for x in y if valid(x)))<=1:
            reasons.append("constant channels; do not interpret as measured smoke trajectory")
        pre=[v[1] for t,v in obs.items() if t<0 and valid(v[1])]
        if not pre or abs(mean(pre)-100)>5: reasons.append("preignition optical baseline requires manual review")
        residual=[abs(100*math.exp(-.0087*c)-e) for c,e in obs.values() if valid(e) and math.isfinite(c) and c>=-100]
        # The public derived column is rounded to 0.01 %/m; this is an internal
        # format check, not two independent measurements of smoke.
        if not residual or max(residual)>.00501: reasons.append("derived transmission does not match optical density within printed precision")
        issues={"include_optical_trajectory":not reasons,"reasons":reasons,"n_raw_observations":len(obs),
                "raw_clock_start_end_s":[min(obs),max(obs)],"n_preignition":len(pre),
                "preignition_mean_pct_per_m":mean(pre) if pre else None,
                "max_percentage_point_rounding_error":max(residual) if residual else None,
                "unique_parent_concentrations":len(set(cons)), "used_common":{},
                "independently_recomputed":{}}
        cases[case]=issues
        if reasons: continue
        for window,duration in (("early",300),("full",max(pred))):
            ts=[]; ys={"obs":[],**{m:[] for m in MODELS}}
            for t,(a,b) in pred.items():
                if not 0<=t<=duration or t not in obs: continue
                o=obs[t][1]; f=interp(t,fs,solver); values=(o,a,b,f)
                if not all(valid(v) for v in values): continue
                ts.append(t)
                for k,v in zip(ys,values): ys[k].append(v)
            issues["used_common"][window]=len(ts)
            issues["independently_recomputed"][window]={}
            for m in MODELS:
                previous=metrics[case,window,m]; group=previous["group"]
                assert len(ts)==int(previous["n"])
                delta=[p-o for p,o in zip(ys[m],ys["obs"])]
                of,om=onset(ts,ys["obs"]),onset(ts,ys[m])
                out={"mae_pp":mean(abs(x) for x in delta),"bias_pp":mean(delta),
                     "mae_vs_fds_pp":mean(abs(a-b) for a,b in zip(ys[m],ys["fds"])),
                     "observed_onset_s":of,"predicted_onset_s":om}
                for k,v in out.items():
                    earlier=previous[k]
                    assert (not earlier) if v is None else abs(float(earlier)-v)<1e-8, (case,window,m,k,earlier,v)
                issues["independently_recomputed"][window][m]=out
                groups.setdefault((group,window,m),[]).append(out["mae_pp"])
                n_checks+=1
    report={
        "scope":"Post-seal optical QA and independent stdlib interpolation/MAE/bias/onset recalculation; no model changes or tuning. Conducted on every registered case.",
        "reference":"https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf",
        "archive_channel_history":"https://github.com/firemodels/exp/commit/fd70c63d10250a4dc81a1835ab36dbba496b8239",
        "data_notes":"SP 1013-1 Appendix D: a wholly unmeasured channel may be first row 999 then zeros. Smoke Conc. is mg/m^3, derived from 632.8-nm light extinction; curated Trans. (%/m) = 100*exp[-8700*(mg/m^3)*1e-6], not whole-path transmittance. Archive reports 10-s averages; individual sample-level onset is not subsecond ground truth. 17 used a shorter physical path than heptane cases and is a separate fuel surrogate; guard against interpreting full archived run as full experiment duration.",
        "seal_sha256":sha(OUT/"predictions_seal.json"),"primary_rows_checked":n_checks,
        "cases":cases,"quality_approved_macros":[{"group":g,"window":w,"model":m,"n":len(v),"mae_pp":mean(v)} for (g,w,m),v in groups.items()]}
    (OUT/"measurement_qa.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Raw optical QA", {i:c["include_optical_trajectory"] for i,c in cases.items()},
          "independently reproduced rows",n_checks)


if __name__=="__main__":
    main()
