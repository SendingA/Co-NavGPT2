"""Geometry/forcing only for pinned no-fan NRC cases; never load outcome CSVs.

python scripts/compartment_smoke_cases.py 02 09 14 15    # parallel legacy predictions
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_nist_nrc03_fireworld as old
from scripts.nist_nrc03_fireworld_case import y_up
from utils.fire_world.propagation import FirePropagation

REV = "c444053894debec107e7078c6c90c70ffaaf030c"
FROZEN = ROOT / "outputs/validation/nist_nrc_test03_fireworld/fireworld_setup.json"
RAW = ROOT / "data/raw/nist_nrc_compartment_smoke_decks"
OUT = ROOT / "outputs/validation/fixed_smoke_v1/legacy"
HOLDOUT = ("02", "09", "14", "15")
DIGEST = {
    "03": old.DECK_SHA,
    "02": "39945047c600559401bfb2f5c3ab3e9b60940f394efa6ee7e42253e88fb5b220",
    "09": "1b2c031275aad1168738167b0229d2613e9917171cfabde154229d19cf37e12b",
    "14": "8d9cc8d49f8fe6d4fd549c5ef4b51b1eeeb6a217d43a901a2a6f163acc9a4049",
    "15": "e445575d99a468128bf289f9c01758abaa8c77d56d539a27aee694a76ecb06ba",
}
DESC = {"02":"Centre source; closed door; abrupt early cutoff (boundary extrapolation)",
        "03":"Centre source; open door; calibration run",
        "09":"Centre source; open door; nominal replicate of 03",
        "14":"Displaced source on far side; open door",
        "15":"Displaced source on near side; open door"}


def nums(line, key, n):
    val = re.search(r"\b" + key + r"\s*=\s*(" + r"\s*,\s*".join(
        [r"[+\-\d.]+(?:[Ee][+\-]?\d+)?"] * n) + r")", line)
    if not val:
        raise ValueError(f"Missing {key} in {line}")
    return tuple(map(float,val.group(1).split(",")))


@dataclass
class Case:
    case_id: str
    description: str
    bounds_xyz_m: tuple
    source_xyz_m: tuple
    pan_fds_m: tuple
    beam_world_m: np.ndarray
    source_schedule: tuple
    flow_max_lpm: float
    door_area_m2: float
    ambient_c: float
    duration_s: float

    @property
    def inputs(self):
        from utils.fire_world.calibrated_smoke import RoomSmokeInputs
        return RoomSmokeInputs(bounds_xyz_m=self.bounds_xyz_m,source_xyz_m=self.source_xyz_m,
                               source_schedule=self.source_schedule,door_area_m2=self.door_area_m2,
                               ambient_c=self.ambient_c)


def get_case(case_id):
    label = str(case_id).zfill(2)
    if label not in DIGEST:
        raise ValueError("Only selected unventilated heptane cases are supported")
    p = old.DECK if label == "03" else RAW / f"NIST_NRC_{label}.fds"
    if old.sha(p) != DIGEST[label]:
        raise ValueError(f"Unpinned deck: {p}")
    lines = p.read_text().splitlines()
    def find(*words):
        vals=[l for l in lines if all(v in l for v in words)]
        if len(vals)!=1:
            raise ValueError(f"Expected exactly one declaration containing {words}")
        return vals[0]
    if any("VOLUME_FLOW=" in l for l in lines):
        raise ValueError("Fan-on case excluded")
    mesh=nums(find("&MESH"),"XB",6)
    mu=find("&MULT")
    hi=(mesh[1]+nums(mu,"DX",1)[0]*nums(mu,"I_UPPER",1)[0],mesh[5],
        mesh[3]+nums(mu,"DY",1)[0]*nums(mu,"J_UPPER",1)[0])
    if mesh[::2]!=(0.,0.,0.) or not np.allclose(hi,[21.70,3.82,7.05]):
        raise ValueError("Unrecognised geometry")
    beam=nums(find("&DEVC", "ID='Trans'"),"XB",6)
    endpoints=y_up(np.array(beam).reshape(3,2).T)
    source=tuple(y_up(nums(find("PROP_ID='nozzle'","&DEVC"),"XYZ",3)))
    pan=nums(find("Fire Pan","&OBST"),"XB",6)
    flow=nums(find("&PROP","ID='nozzle'","heptane droplets"),"FLOW_RATE",1)[0]
    # Same fuel and nozzle family: relative commanded volume flow, not
    # achieved HRR or smoke yield. 03 nominal plateau = 1 MW by definition.
    schedule=tuple((nums(l,"T",1)[0],nums(l,"F",1)[0]*flow/2.354)
                   for l in lines if "&RAMP ID='FIRE_RAMP'" in l)
    if len(schedule)!=4 or schedule[0]!=(0.,0.) or schedule[-1][1]!=0.:
        raise ValueError("Unrecognised source command")
    ds=[nums(l,"XB",6) for l in lines if "&VENT" in l and "SURF_ID='OPEN'" in l]
    if ds and ds!=[(0.,0.,2.52,4.52,0.,2.)]:
        raise ValueError("Unrecognised opening")
    area=sum((d[3]-d[2])*(d[5]-d[4]) for d in ds)
    return Case(label,DESC[label],(0.,0.,0.,*hi),source,pan,endpoints,schedule,flow,area,
                nums(find("&MISC"),"TMPA",1)[0],nums(find("&TIME "),"T_END",1)[0])


def legacy_run(case_id):
    cfg=get_case(case_id)
    OUT.mkdir(exist_ok=True,parents=True)
    final=OUT/f"test{case_id}.csv"
    seal=OUT/f"test{case_id}.json"
    if final.exists() or seal.exists():
        raise FileExistsError(f"Preserve existing native run: {final}")
    origin=old.build_case(old.DECK,voxel_m=old.VOXEL)
    archive=json.loads(FROZEN.read_text())
    # Check only original runtime/observer/adapter (not alternate new modules).
    for rel,digest in {**archive['code_sha256'],**archive['probe']['local_code_sha256']}.items():
        if old.sha(ROOT/rel)!=digest:
            raise ValueError(f"Legacy implementation changed: {rel}")
    w=origin.world
    w.temp.fill(cfg.ambient_c)
    w.ambient_c=cfg.ambient_c
    if not cfg.door_area_m2:
        w.walls[0,:,:]=True
    xs,ys,zs=[w.origin[i]+(np.arange(n)+.5)*w.voxel for i,n in enumerate(w.shape)]
    # Remove old interior pan and replace it at its deck location. No
    # instrumentation bodies are modelled, as in the archived Test03 adapter.
    base_y=(ys>0.)&(ys<.1)
    w.walls[1:-1,base_y,1:-1]=False
    x0,x1,z0,z1,_,_=cfg.pan_fds_m
    ix=[int(np.argmin(abs(xs-a))) for a in (x0,x1)]
    iz=[int(np.argmin(abs(zs-a))) for a in (z0,z1)]
    for k in ix: w.walls[k,base_y,iz[0]:iz[1]+1]=True
    for k in iz: w.walls[ix[0]:ix[1]+1,base_y,k]=True
    rules=origin.sim.rules.copy()
    rules["ambient_temp_c"]=cfg.ambient_c
    sim=FirePropagation(w,rules,seed=0,duration_s=cfg.duration_s)
    sc=origin.manifest["source"]
    p=np.asarray(cfg.source_xyz_m)
    sl,profile=w.kindle_ignition(p,sc["radius_m"],sc["temp_deg_c"],smoke_yield=sc["relative_smoke_yield"])
    for field in (w.fuel,w.flame,w.smoke): field[sl]=0.
    w.temp[sl]=cfg.ambient_c
    weighted=np.zeros_like(profile)
    ramp=np.asarray(cfg.source_schedule)
    sim.add_source(sl,weighted,sc["temp_deg_c"],ramp[-1,0],0.,
                   smoke_yield=sc["relative_smoke_yield"],position=p,source_radius_m=sc["radius_m"])
    probe=old.BeamProbe(w,*cfg.beam_world_m)
    part=final.with_suffix(".partial.csv")
    print(f"Test{case_id}: {cfg.description}; duration={cfg.duration_s}s",flush=True)
    with part.open("x",newline="") as stream:
        ww=csv.writer(stream)
        ww.writerow(["time_s","fireworld_pct_per_m","fireworld_trapezoid_pct_per_m"])
        for i in range(int(cfg.duration_s/old.DT)+1):
            t=i*old.DT
            if i:
                f=np.interp(t-old.DT/2,ramp[:,0],ramp[:,1])
                np.multiply(profile,f,out=weighted)
                sim.step(old.DT,t_now=t)
            if i%int(old.SAVE_DT/old.DT)==0:
                a,b=probe.transmissions(w.smoke.astype(np.float16),w.flame.astype(np.float16),
                                        np.clip(w.temp,-50.,1500.).astype(np.float16),t)
                if not np.isfinite(a+b) or not 0<=a<=100.001:
                    raise ValueError(f"Invalid transmission at {t}")
                ww.writerow([t,a,b])
                if t%300==0:
                    stream.flush()
    part.rename(final)
    info={**cfg.__dict__, "input_deck_sha256": DIGEST[case_id],
          "case_source": f"https://raw.githubusercontent.com/firemodels/fds/{REV}/Validation/NIST_NRC/FDS_Input_Files/NIST_NRC_{case_id}.fds",
          "beam_sha256":old.sha(final), "script_sha256":old.sha(Path(__file__)),
          "legacy_engine":"Test03 unmodified native FirePropagation and fast optics; stock source falloff driven by nominal fuel-flow/2.354 ratio, actual ramp and per-case location. Command is not realised HRR.",
          "test03_frozen_inputs":old.sha(FROZEN)}
    seal.write_text(old.serialize(info))
    return case_id,old.sha(final)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case_ids",nargs="+",choices=HOLDOUT)
    args=cli.parse_args()
    if len(set(args.case_ids))!=len(args.case_ids):
        raise ValueError("Duplicate case")
    with ProcessPoolExecutor(max_workers=min(4,len(args.case_ids))) as ex:
        for result in ex.map(legacy_run,args.case_ids):
            print(result,flush=True)
