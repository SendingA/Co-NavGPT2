"""Post-unblinding, no-refit NRC-v1 home-domain comparator on the v2 scoring grid."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.nrc_multicase_inputs import CASES, FRESH, REPLAY, get_case
from scripts.report_nrc_multicase import OLD, forward, digest
from scripts.score_nrc_v2_multicase import OUT as TRANSFER, window_metrics, pool, verify

OUT=TRANSFER.parent/"nrc"


def run():
    verify()
    prof=ROOT/"configs/fire_world/fixed_smoke_v1.json"
    prior=json.loads((OLD/"sealed_predictions.json").read_text())["sha256"]
    for name,h in prior.items():
        if digest(ROOT/name)!=h:
            raise ValueError(f"NRC-v1 historical reference changed: {name}")
    if str(prof.relative_to(ROOT)) not in prior:
        raise ValueError("Missing pinned NRC-v1 profile")
    profile=json.loads(prof.read_text()); rows=[]; parity={}
    with (TRANSFER/"aligned.csv").open(newline="") as fp: data=list(csv.DictReader(fp))
    cases=[i for i in CASES if i!="17"]
    for i in cases:
        c=get_case(i)
        # Original frozen v1 used equivalent 1 MW for the nominal Test03
        # 2.354 L/min spray command, not the physical MW supplied to v2.
        pmax=max(p for _,p in c.source_schedule)
        command=tuple((t,(p/pmax)*c.flow_max_lpm/2.354) for t,p in c.source_schedule)
        compat=replace(c,inputs=replace(c.inputs,source_schedule=command),source_schedule=command)
        t=np.arange(0.,c.duration_s+1e-6,10.); fw=forward(compat,profile,t)
        if i in REPLAY:
            with (OLD/"predictions"/f"test{i}.csv").open(newline="") as fp:
                known=list(csv.DictReader(fp))
            if not np.array_equal(t,[float(r["time_s"]) for r in known]):
                raise ValueError(f"Historical clock mismatch: {i}")
            parity[i]=float(np.abs(fw-[float(r["corrected_pct_per_m"]) for r in known]).max())
            if parity[i]>1e-5:
                raise ValueError(f"v1 replay mismatch: {i}")
        rr=[r for r in data if r["case"]==i]
        obs_t=np.array([float(r["time_s"]) for r in rr])
        if not np.isin(obs_t,t).all(): raise ValueError(f"Unknown timestamps: {i}")
        valid=np.array([r["common"]=="1" for r in rr])
        values={"v1_native15":np.where(valid,np.interp(obs_t,t,fw),np.nan)}
        for k in ("experiment","fds","fireworld_v2_native15"):
            values[k]=np.array([float(r[k]) if r[k]!="" and ok else np.nan for ok,r in zip(valid,rr)])
        for w,end in (("early",300.),("full",c.duration_s)):
            for m in ("v1_native15","fireworld_v2_native15","fds"):
                stats=window_metrics(obs_t,values,m,end)
                delta=None if stats["onset_class"]!="hit" else stats["predicted_onset_s"]-stats["observed_onset_s"]
                rows.append(dict(case=i,role="v1_training" if i=="03" else "historical_replay" if i in REPLAY else "new_to_v1_retrospective",
                                 window=w,model=m,**stats,signed_onset_error_s=delta))
    with (OUT/"heptane_v1_all.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    def sub(ids,window,model):
        return pool([r for r in rows if r["case"] in ids and r["window"]==window and r["model"]==model])
    summary={"scope":"Retrospective post-unblinding supplementary application of previously frozen NRC Test03-calibrated model to the ten no-fan heptane cases. Native 15 cm fp16 field and trilinear probe. No fitting or selection. V1 uses old equivalent MW nozzle-flow basis; v2 uses physical MW. FDS and v2 are the same traces as main report. No unknown/late-onset time is treated as zero.",
             "profile_sha256":digest(prof),"v1_seal_sha256":digest(OLD/"sealed_predictions.json"),
             "v2_seal_sha256":digest(TRANSFER/"predictions_seal.json"), "aligned_sha256":digest(TRANSFER/"aligned.csv"),
             "v1_historical_max_abs_trace_discrepancy_pp":parity,"groups":{}}
    for g,ids in (("new_five_heptane",tuple(i for i in FRESH if i!="17")),
                  ("all_nontraining_heptane",tuple(i for i in cases if i!="03"))):
        summary["groups"][g]={window:{m:sub(ids,window,m) for m in ("v1_native15","fireworld_v2_native15","fds")}
                              for window in ("early","full")}
    (OUT/"heptane_v1_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary["groups"]["new_five_heptane"],indent=2))


if __name__=="__main__": run()
