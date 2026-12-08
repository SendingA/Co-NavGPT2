"""Generate or verify fixed plume-turnover forecasts, without loading measurement values."""
import argparse
import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import predict_cargo_layer as faa
from scripts import predict_nrc_v2_multicase as nrc
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.fuel_optics import power_schedule_from_mass_loss
from utils.fire_world.plume_exchange import effective_profile

OUT=ROOT/"outputs/validation/plume_exchange_v3"
LOCK=OUT/"seal.json"
RULE=ROOT/"configs/fire_world/plume_turnover_v1.json"
PREV=ROOT/"outputs/validation/fireworld_multicase_v1"
SCORES=(PREV/"faa/aligned.csv",PREV/"transfer/aligned.csv")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def forward(verify):
    base=faa.load(nrc.PROFILE)
    rule=faa.load(RULE)
    if digest(faa.SEAL)!="14d7e2b804aaed1301070a86ff330367158a12a0ebe2a567266181f98e5f70d4" or digest(nrc.LOCK)!="a79687fa46f945f4c45f31014943ac5d3d9044d95259429fdc17e0537422fd84":
        raise ValueError("Unexpected v2 baseline")
    for old in (faa.SEAL,nrc.LOCK):
        faa.verify_hashes(faa.load(old))
    staged=io.StringIO()
    w=csv.writer(staged,lineterminator="\n")
    w.writerow(("campaign","case","channel","time_s","v2","candidate","v2_native15","candidate_native15"))
    records={}
    for campaign,ids in (("FAA",faa.CASES),("NRC",nrc.CASES)):
        for i in ids:
            profile=copy.deepcopy(base)
            if campaign=="FAA":
                c=faa.get_case(i)
                spec=faa.load(faa.CFG/"fuel_faa_standard_resin_v1.json")
                inp=replace(c.inputs,source_schedule=power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s,spec))
                free,beams,times=faa.faa_free_volume_m3(c),faa.paths(c),c.times_s
            else:
                c=nrc.get_case(i)
                profile["material"]=c.material
                inp=c.inputs
                free,beams,times=c.free_volume_m3,{"Trans":c.beam_world_m},np.arange(0,c.duration_s+.01,10.)
            alt=effective_profile(inp,profile,rule)
            fields=[CargoLayerSmoke(inp,p,c.duration_s,free_volume_m3=free) for p in (profile,alt)]
            if not np.array_equal(fields[0].mean_extinction,fields[1].mean_extinction):
                raise ValueError("Total precursor changed; this correction must only redistribute soot")
            records[campaign+"-"+i.zfill(2)]=alt["plume_exchange"]
            for ch,ends in beams.items():
                ys=[f.beam_percent(*ends,times) for f in fields]
                ns=[nrc.native_beam(f,ends,times,np.array(inp.bounds_xyz_m)) for f in fields] if campaign=="NRC" else []
                if any(not np.isfinite(y).all() or np.min(y)<0 or np.max(y)>100.000001 for y in ys+ns):
                    raise ValueError("Invalid optical data")
                if campaign=="FAA" and not np.array_equal(*ys):
                    raise ValueError("FAA anchored geometry should not change")
                for j,t in enumerate(times):
                    vals=[format(y[j],".12f") for y in ys+ns]
                    w.writerow((campaign,i.zfill(2),ch,int(t),*vals,*([] if ns else ["",""])))
    nrc.emit(OUT/"candidate.csv",staged.getvalue(),verify)
    nrc.emit(OUT/"applied_rules.json",nrc.dump(records),verify)


def sealed_paths():
    # Also lock every transitive code/deck dependency (verified by forward)
    # and the unchanged aligned evaluation references; only byte hashes here.
    prev_files=set().union(*(faa.load(p)["files"] for p in (faa.SEAL,nrc.LOCK)))
    return sorted(set(ROOT/k for k in prev_files) | {
        RULE,OUT/"protocol.json",OUT/"candidate.csv",OUT/"applied_rules.json",faa.SEAL,nrc.LOCK,
        ROOT/"scripts/score_plume_exchange.py",Path(__file__).resolve(),ROOT/"utils/fire_world/plume_exchange.py",
        *SCORES})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["predict","seal","verify"])
    mode=ap.parse_args().action
    if mode=="verify":
        faa.verify_hashes(faa.load(LOCK));forward(True);print("Frozen files and regenerated traces agree.")
    else:
        if LOCK.exists():
            raise SystemExit("Already sealed. Use verify to replay.")
        forward(False)
        if mode=="seal":
            files={str(p.relative_to(ROOT)):digest(p) for p in sealed_paths()}
            nrc.emit(LOCK,nrc.dump({"utc":datetime.now(timezone.utc).isoformat(),"files":files}),False)
            print("Sealed",len(files),"files:",digest(LOCK))
