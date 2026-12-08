"""Pinned, input-only case selection for the material-source ablation.

All three B707 runs in the conventional validation suite at revision FDS_REV.
Tests 2 (corner) and 3 (attached) are holdouts; Test 1 is diagnostic only.
No DC-10 deck was archived at this revision. The separate newer B747 GEOM
group is not this three-case resin benchmark. Never fetch experimental or
solver outcomes here: URLs are supplied to the separate post-seal scorer.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sys
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.fire_world.calibrated_smoke import RoomSmokeInputs

BASE = "https://raw.githubusercontent.com/firemodels/"
FDS_REV = "c444053894debec107e7078c6c90c70ffaaf030c"
EXP_REV = "704e0d91f15088ae41c6a30a662a7524bf5ff4e8"
OUT_REV = "882194950ce79028ece37ca425642227698654f5"
STATIC = ROOT/"data/raw/faa_resin_ablation"
DIGEST = {"1":"938ce0879246542ce8576a6625cee83c566bb5e08c9d74c9b6c7f6af2a35c36b",
          "2":"fa9f298806849931f06b5de23b44e3f1a5d8ed4fe00963fad2b1e6a83cb5c256",
          "3":"f43603012f560865b0b6f031f553a9b77817eaef3c6d7a9480fd8f43876218dd"}
HOLDOUT = ("2", "3")
CASES = ("1", *HOLDOUT)
CHANNELS = ("LT_Fwd", "LT_Mid", "LT_Aft")
PLOT_CONFIG = BASE + f"fds/{FDS_REV}/Utilities/Python/FDS_validation_dataplot_inputs.csv"


@dataclass
class Case:
    case_id: str
    description: str
    inputs: RoomSmokeInputs    # immutable historical deck power, in MW using deck's 21 MJ/kg
    mass_loss_schedule_kg_s: tuple   # authoritative mass forcing for shared-power ablation
    heat_mj_kg: float
    beams: dict
    times_s: np.ndarray
    duration_s: float
    deck_path: Path
    deck_url: str
    deck_sha256: str
    experiment_url: str
    fds_url: str


def xb(line):
    m = re.search(r"\bXB\s*=\s*((?:[\d+.\-]+\s*,\s*){5}[\d+.\-]+)", line)
    if not m:
        raise ValueError("No 6-coordinate bounding box: "+line)
    return np.array(tuple(map(float,m[1].split(",")))).reshape(3,2)


def get_case(case_id):
    i = str(int(case_id))
    if i not in CASES:
        raise ValueError(f"Unsupported FAA case: {case_id}")
    filename=f"FAA_B707_Test_{i}.fds"
    path=STATIC/filename
    url=BASE+f"fds/{FDS_REV}/Validation/FAA_Cargo_Compartments/FDS_Input_Files/{filename}"
    if not path.is_file():
        with urlopen(url, timeout=20) as f: data=f.read()
        if sha256(data).hexdigest()!=DIGEST[i]:
            raise ValueError("Invalid fetched input deck")
        STATIC.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f: f.write(data)
    data=path.read_bytes()
    if sha256(data).hexdigest()!=DIGEST[i]:
        raise ValueError("Unexpected case input deck at "+str(path))
    deck=data.decode()
    lines=deck.splitlines()
    grids=np.array([xb(l) for l in lines if l.startswith("&MESH")])
    fds_to_world=[0,2,1]
    bounds=tuple(np.r_[grids[:,:,0].min(axis=0)[fds_to_world], grids[:,:,1].max(axis=0)[fds_to_world]])
    burners=[xb(l) for l in lines if l.startswith("&OBST") and "SURF_IDS='FIRE','BOX','BOX'" in l]
    if len(burners)!=1 or not np.allclose(bounds,(-1.59,0,0,1.59,1.37,6.73)):
        raise ValueError("Expected one active pan and the common B707 compartment")
    pan=burners[0]
    source=(pan[0].mean(),pan[2,1],pan[1].mean())
    duration=float(re.search(r"&TIME\s+T_END=\s*([\d.]+)",deck)[1])
    hc=float(re.search(r"HEAT_OF_COMBUSTION\s*=\s*([\d.]+)",deck)[1])/1000. # MJ/kg
    rate=float(re.search(r"&SURF ID='FIRE',\s*MLRPUA=([\d.]+)",deck)[1])
    area=round(float(np.prod(pan[:2,1]-pan[:2,0])),8)
    ramp=[(float(t),float(y)) for t,y in re.findall(r"(?m)^&RAMP ID='leakmlr', T=\s*([\d.]+), F=\s*([\d.]+)",deck)]
    if len(ramp)<25 or ramp[0]!=(0.,0.) or ramp[-1][0]<duration or abs(area-.01)>1e-7:
        raise ValueError("Unexpected prescribed source")
    mass_schedule=tuple((t,y*area*rate) for t,y in ramp)
    power_schedule=tuple((t,y*hc) for t,y in mass_schedule)
    openings=[xb(l) for l in lines if l.startswith("&VENT") and "'OPEN'" in l]
    passive_area=sum(np.prod(np.ptp(b,axis=1)[np.ptp(b,axis=1)>0]) for b in openings)
    if len(openings)!=2 or not np.isclose(passive_area,.112) or any(
        s in deck for s in ("VOLUME_FLOW=", "MASS_FLOW=", "&HVAC")):
        raise ValueError("Expected passive openings only")
    room=RoomSmokeInputs(bounds,source,power_schedule,passive_area)
    beams={}
    for k in CHANNELS:
        hits=[l for l in lines if l.startswith("&DEVC") and f"ID='{k}'" in l and "QUANTITY='TRANSMISSION'" in l]
        if len(hits)!=1:
            raise ValueError(f"Expected one optical line: {k}")
        beams[k]=xb(hits[0])[fds_to_world,:].T.tolist()
    return Case(i, {"1":"baseline fire (diagnostic)","2":"corner fire","3":"attached fire"}[i],
                room,mass_schedule,hc,beams,np.arange(0.,duration+1.,1.),duration,path,url,DIGEST[i],
                BASE+f"exp/{EXP_REV}/FAA_Cargo_Compartments/TestCase{i}_FAA_EXPDATA.csv",
                BASE+f"out/{OUT_REV}/FAA_Cargo_Compartments/FAA_B707_Test_{i}_devc.csv")


if __name__=="__main__":
    for case_id in CASES:
        c=get_case(case_id)
        print(c.case_id,c.description,"Y-up source",c.inputs.source_xyz_m,
              "maximum prescribed kg/s",max(v for _,v in c.mass_loss_schedule_kg_s),
              "archived reference peak MW",max(v for _,v in c.inputs.source_schedule),
              "beams",tuple(c.beams),"points",len(c.times_s))
