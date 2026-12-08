"""Bake & load an actual 120 s excerpt of the native NIST/NRC 03 simulation and v4.

This is a runtime wiring test, not a new experiment. No synthetic targets are
inserted into the spray-fire experiment. Output is a new independent directory.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.nrc_multicase_inputs import get_case
from scripts.run_nist_nrc03_fireworld import build_case, DECK, DECK_SHA, sha, DT, VOXEL
from scripts.export_physics_v4_timeline import export, HEAT
from utils.fire_world.runtime import FireWorld
from utils.fire_sensors.voxel_render import sample_voxels_trilinear_multi


def bake(out):
    if sha(DECK)!=DECK_SHA:raise ValueError("NRC03 deck mismatch")
    case=build_case(DECK,voxel_m=VOXEL); w=case.world; cfg=get_case("03")
    inp=asdict(cfg.inputs); origin=np.asarray(w.origin); shape=w.shape
    b=np.array(inp["bounds_xyz_m"]); axes=[origin[j]+(np.arange(n)+.5)*VOXEL for j,n in enumerate(shape)]
    inside=np.ones(shape,dtype=bool)
    for j,a in enumerate(axes):
        sh=[1]*3;sh[j]=len(a);inside &= ((a>=b[j])&(a<=b[j+3])).reshape(sh)
    air=inside&~w.walls
    native=out/"native/NRC03/excerpt";native.mkdir(parents=True)
    meta=dict(shape=shape,origin=origin.tolist(),voxel_m=VOXEL,ambient_c=inp["ambient_c"],source="NIST/NRC03 original native adapter; 120s excerpt")
    times=[]; fields={k:[] for k in ("smoke","flame","temp")}
    for i in range(1+int(120/DT)):
        t=i*DT
        if i:case.step(DT,t)
        if i%int(10/DT):continue
        times.append(t)
        for k in fields:fields[k].append(np.asarray(getattr(w,k),dtype=np.float16).copy())
    np.savez_compressed(native/"timeline.npz",**{k:np.stack(x) for k,x in fields.items()},
        times=np.asarray(times,np.float32),meta_json=np.array(json.dumps(meta)))
    np.save(out/"air.npy",air,allow_pickle=False)
    room=out/"room.json";room.write_text(json.dumps(dict(inp,mechanical_ventilation="off",
        free_volume_m3=cfg.free_volume_m3,door_span_y_m=[0,2]),indent=2)+"\n")
    dest=out/"v4/NRC03/excerpt"; res=export(native/"timeline.npz",room,ROOT/"configs/fire_world/material_nrc_heptane_v1.json",out/"air.npy",dest)
    orig=FireWorld.load("NRC03","excerpt",out/"native"); updated=FireWorld.load("NRC03","excerpt",out/"v4")
    assert np.array_equal(orig.flame,updated.flame) and np.array_equal(orig.times,updated.times)
    assert all(np.array_equal(getattr(orig,k)[:,~air],getattr(updated,k)[:,~air]) for k in ("temp","smoke"))
    assert all(np.any(getattr(orig,k)[:,air]!=getattr(updated,k)[:,air]) for k in ("temp","smoke"))
    # Compare deployable float16/trilinear timeline to a locked, continuous-field prediction.
    import csv
    locked=ROOT/"outputs/validation/fireworld_physics_v4/heat_joint"
    if sha(HEAT)!=json.loads((locked/"fit_lock.json").read_text())["profile_sha256"]:
        raise ValueError("The runtime must use the scored joint profile")
    with (locked/"prediction_03.csv").open() as f:
        expected=list(csv.DictReader(f))
    t=times[-1];idx=updated.frame_index(t);key="Tree 1-10";pt=np.array([[5,3.5,3.58]],np.float32)
    native_grid=float(sample_voxels_trilinear_multi([updated.temp[idx]],pt,origin,VOXEL)[0].item())
    ideal=float(next(r[key] for r in expected if float(r["time_s"])==t))
    if abs(native_grid-ideal)>1.:raise ValueError(f"Deployed thermal field differs at receiver: {native_grid} vs {ideal}")
    result=dict(scope="NRC03 design case; wiring/parity only; not an independent validation",frames=len(times),
        grid_shape=list(shape),eligible_gas_cells=res["changed_gas_cells"],native_flame_and_outside_fields_exact=True,
        probe_id=key,time_s=t,exported_probe_c=native_grid,continuous_probe_c=ideal,
        abs_sampling_difference_c=abs(native_grid-ideal),heat_profile=HEAT.name,smoke_profile=res["smoke_model"])
    (out/"integration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main(out):
    if out.exists():raise FileExistsError(f"Supply a new output directory: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".nrc03-demo-") as tmp:
        stage=Path(tmp)/"complete"
        bake(stage)
        out.mkdir()
        for item in stage.iterdir():item.rename(out/item.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out.resolve())
