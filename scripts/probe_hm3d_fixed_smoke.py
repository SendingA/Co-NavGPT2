"""Smoke-only deployment check in two real scanned HM3D room envelopes, not a real-fire validation."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.fire_world.calibrated_smoke import CompartmentSmoke, RoomSmokeInputs

PLANS=("4ok3usBNeis_bedroom_textile_medium_c01b51d04e75","VBzV5z6i1WS_bedroom_textile_medium_bdd379c25c86")


def main():
    profile=json.loads((ROOT/"configs/fire_world/fixed_smoke_v1.json").read_text())
    dest=ROOT/"outputs/validation/fixed_smoke_v1/deployment/hm3d";dest.mkdir(exist_ok=True,parents=True)
    meta=[]
    for plan_id in PLANS:
        scene=plan_id.split("_",1)[0]; src=ROOT/"scenes"/scene
        plan=json.loads((src/"plans"/(plan_id+".json")).read_text())
        inv=json.loads((src/"inventory.json").read_text())
        ign=plan["ignitions"][0];rid=ign["region_id"]
        items=[p for p in inv["instances"] if p["region_id"]==rid]; pos=ign["position"]
        def only(cat):
            values=[x for x in items if x["category"]==cat]
            if len(values)!=1: raise ValueError("Ambiguous semantic region "+cat)
            return values[0]
        f,c=only("floor"),only("ceiling")
        door=next(x for x in items if x["category"] in {"door","door frame"})
        lo=np.maximum(f["aabb_min"],c["aabb_min"]);hi=np.minimum(f["aabb_max"],c["aabb_max"])
        lo[1]=f["aabb_max"][1];hi[1]=c["aabb_min"][1]
        dd=np.subtract(door["aabb_max"],door["aabb_min"])
        spec={"bounds_xyz_m":[*lo,*hi],"source_xyz_m":pos,"source_schedule":[[0.,0.],[60.,.1],[150.,.1],[180.,0.]],
              "door_area_m2":float(max(dd[0],dd[2])*dd[1]),"ambient_c":25.}
        (dest/(scene+"_room.json")).write_text(json.dumps(dict(mechanical_ventilation="off",**spec),indent=2)+"\n")
        model=CompartmentSmoke(RoomSmokeInputs(**spec),profile,240.)
        # Single geometric test beam entirely inside envelope 0.20m below semantic ceiling.
        a=(lo[0]+.25,hi[1]-.2,(hi[2]+lo[2])/2);b=(hi[0]-.25,a[1],a[2])
        t=np.arange(0,241,10); y=model.beam_percent(a,b,t)
        if not np.isfinite(y).all() or y[0]!=100. or not (y.min()<100): raise ValueError("Invalid probe")
        with (dest/(scene+"_probe.csv")).open("w",newline="") as out:
            writer=csv.writer(out);writer.writerow(("time_s","predicted_transmission_pct_per_m"));writer.writerows(zip(t,y))
        meta.append({"scene_id":scene,"plan_id":plan_id,"region_id":rid,"floor_id":f["instance_id"],
                     "ceiling_id":c["instance_id"],"door_or_frame_id":door["instance_id"],
                     "source_object_id":ign["object_id"],"source_object_category":ign["category"],
                     "probe_y_up_m":[list(a),list(b)],"box_extents_m":(hi-lo).tolist(),"n_samples":len(y),
                     "smoke_computation":"Reconstructed axis-aligned room using horizontal overlap of semantic floor/ceiling AABBs; probe is synthetic. Door AABB used as nominal opening; scenario assumes that door open and no operating fan, not that a real measurement observed those conditions.",
                     "status":"geometry/inference smoke test, no fire or smoke measurements; standard 0.1 MW synthetic single source at first native plan ignition, not a replay of all native sources"})
    (dest/"deployment_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps([{k:r[k] for k in ('scene_id','region_id','box_extents_m','n_samples')} for r in meta],indent=2))


if __name__=="__main__":main()
