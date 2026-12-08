"""Pinned NRC compartment **inputs only** for zero-refit cross-site smoke testing.

Uses the archived FDS nozzle command, *not* observed optical or HRR histories.
NIST SP 1013-1: Tables 2-1, 3-2, 3-3, 5-1 and §3.1 (liquid density).
Test17: table and deck say toluene, §5.5 also calls it a mixture. Keep this
nominal-toluene surrogate separate, and do not infer exact mixture composition.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sys
from urllib.request import urlopen

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from utils.fire_world.calibrated_smoke import RoomSmokeInputs

STATIC=ROOT/"data/raw/nrc_multicase_v1"
FDS_REV="c444053894debec107e7078c6c90c70ffaaf030c"
EXP_REV="704e0d91f15088ae41c6a30a662a7524bf5ff4e8"
OUT_REV="882194950ce79028ece37ca425642227698654f5"
FM="https://raw.githubusercontent.com/firemodels/"
REPORT="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf"
PLOT_MAPPING=FM+f"fds/{FDS_REV}/Utilities/Python/FDS_validation_dataplot_inputs.csv"
FRESH=("01","07","08","13","17","18")
REPLAY=("02","03","09","14","15")
CASES=tuple(sorted(FRESH+REPLAY))
DIGEST={
    "01":"2c669fc7fc6e42225c46a28d9fd68e9c5b29abe533b714e7cefb79c374e75678",
    "02":"39945047c600559401bfb2f5c3ab3e9b60940f394efa6ee7e42253e88fb5b220",
    "03":"b4b9a7f6f4dc1ca18e93bf04e698e6075ad2ca66aab6794069ba46e4083e509d",
    "07":"00c508af882c5f3799ef317e96a41516d828cc4af0c60a8742dd65ace06d15b8",
    "08":"72f1eeed574d358483bf58fdcc1e30c114431252a4d168cae006e54e78236836",
    "09":"1b2c031275aad1168738167b0229d2613e9917171cfabde154229d19cf37e12b",
    "13":"aac571a140cfaaa188045ed097e96f5879570a078a214230edfcb00c12104c01",
    "14":"8d9cc8d49f8fe6d4fd549c5ef4b51b1eeeb6a217d43a901a2a6f163acc9a4049",
    "15":"e445575d99a468128bf289f9c01758abaa8c77d56d539a27aee694a76ecb06ba",
    "17":"4de4112cc0c39360adb4962fd93d9f82d15bd1b85d711919fe8ddd9445764c3b",
    "18":"3f08490789d434244ee00e962de8ad983a65d78c58142b75f56adfb6d8f8dbdf"}
# Independent corrected physical fuel-flow estimates from Table 3-2 (kW).
# These are context only; they are not substituted for the pinned FDS command.
REFERENCE_KW=dict(zip(CASES,(390,1130,1140,380,1130,1120,2220,1130,1130,1110,1130)))


@dataclass
class Case:
    case_id: str
    description: str
    inputs: RoomSmokeInputs
    beam_world_m: np.ndarray
    duration_s: float
    free_volume_m3: float
    material: dict
    fuel_basis: str
    source_schedule: tuple
    flow_max_lpm: float
    mass_loss_schedule_kg_s: tuple
    fds_reference_leak_m2_at_50_pa: float
    experiment_corrected_fuel_flow_peak_kw: float
    deck_path: Path
    deck_url: str
    deck_sha256: str
    experiment_url: str
    fds_url: str


def nums(text,key,n=1):
    parts=r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+\-]?\d+)?'
    m=re.search(r'\b'+re.escape(key)+r'\s*=\s*('+r'\s*,\s*'.join([parts]*n)+r')',text)
    if not m:
        raise ValueError(f"Expected {key} in {text[:150]}")
    return tuple(float(v) for v in m[1].split(','))


def get_case(case_id):
    i=str(int(case_id)).zfill(2)
    if i not in DIGEST:
        raise ValueError(f"Unregistered NRC case: {i}")
    url=FM+f"fds/{FDS_REV}/Validation/NIST_NRC/FDS_Input_Files/NIST_NRC_{i}.fds"
    p=STATIC/f"NIST_NRC_{i}.fds"
    if not p.is_file():
        with urlopen(url,timeout=30) as resp:
            blob=resp.read()
        if sha256(blob).hexdigest()!=DIGEST[i]:
            raise ValueError(f"Unrecognised upstream deck: {i}")
        STATIC.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as out:
            out.write(blob)
    blob=p.read_bytes()
    if sha256(blob).hexdigest()!=DIGEST[i]:
        raise ValueError(f"Deck hash mismatch: {i}")
    s=blob.decode()
    lines=s.splitlines()
    def one(*tokens):
        got=[line for line in lines if all(k in line for k in tokens)]
        if len(got)!=1:
            raise ValueError(f"Expected one line for {tokens}; got {len(got)}")
        return got[0]
    if re.search(r"\b(VOLUME_FLOW|MASS_FLOW)\s*=|^\s*&HVAC\b",s,re.M):
        raise ValueError(f"Unexpected mechanical ventilation: {i}")
    mesh=nums(one("&MESH"),"XB",6); mult=one("&MULT")
    bounds=(0.,0.,0.,mesh[1]+nums(mult,"DX")[0]*nums(mult,"I_UPPER")[0],
            mesh[5],mesh[3]+nums(mult,"DY")[0]*nums(mult,"J_UPPER")[0])
    if mesh[::2]!=(0.,0.,0.) or not np.allclose(bounds[3:],(21.70,3.82,7.05)):
        raise ValueError(f"Unexpected mesh: {i}")
    # Five zero-thickness sheets define the deck's pan; instrumentation volume
    # and voxel-snapped solid volume are not modelled in this geometric estimate.
    for line in lines:
        if line.startswith("&OBST") and np.prod(np.ptp(np.array(nums(line,"XB",6)).reshape(3,2),axis=1))>1e-9:
            raise ValueError(f"Unmodelled finite-volume obstruction in {i}")
    volume=float(np.prod(bounds[3:]))
    def y_up(vec): return np.asarray(vec)[...,[0,2,1]]
    source=tuple(y_up(nums(one("&DEVC","PROP_ID='nozzle'"),"XYZ",3)))
    beam=y_up(np.asarray(nums(one("&DEVC","ID='Trans'","QUANTITY='TRANSMISSION'"),"XB",6)).reshape(3,2).T)
    nozzle=one("&PROP","ID='nozzle'","FLOW_RATE=")
    rec=one("&REAC")
    aromatic=i=="17"
    if ("toluene droplets" if aromatic else "heptane droplets") not in nozzle or (
            "FUEL='TOLUENE'" if aromatic else "FUEL='N-HEPTANE'") not in rec:
        raise ValueError(f"Unexpected fuel: {i}")
    rho=0.8712 if aromatic else 0.6885 # kg/L
    gross_h=40.3 if aromatic else 45.0
    eff=.76 if aromatic else 1.
    h=gross_h*eff
    material={"name":"toluene (archive nominal surrogate)" if aromatic else "commercial heptane isomers",
              "heat_of_combustion_mj_per_kg":h,"soot_yield_kg_per_kg":.195 if aromatic else .0149,
              "mass_extinction_m2_per_kg":8700., "density_kg_per_litre":rho,
              "tabulated_hc_mj_per_kg":gross_h, "combustion_efficiency":eff,
              "provenance":"NIST SP 1013-1 section 3.1, tables 3-3 & 5-1. Effective H = tabulated Hc × free-burn efficiency. Case17 physical fuel description inconsistent in source; use nominal toluene sensitivity only." if aromatic else "NIST SP 1013-1 section 3.1, tables 3-3 & 5-1; same measurement extinction basis and independent free-burn material inputs.",
              "source":REPORT}
    flow=nums(nozzle,"FLOW_RATE")[0]
    duration=nums(one("&TIME ","T_END"),"T_END")[0]
    ramp=[(nums(l,"T")[0],nums(l,"F")[0]) for l in lines if l.startswith("&RAMP") and "ID='FIRE_RAMP'" in l]
    if len(ramp)!=4 or list(f for t,f in ramp)!=[0.,1.,1.,0.] or not all(a[0]<b[0] for a,b in zip(ramp,ramp[1:])) or ramp[-1][0]>duration:
        raise ValueError(f"Bad ramp: {i}")
    mass=tuple((t,flow*rho*f/60.) for t,f in ramp)
    power=tuple((t,m*h) for t,m in mass)
    openings=[nums(l,"XB",6) for l in lines if l.startswith("&VENT") and "SURF_ID='OPEN'" in l]
    if openings and openings!=[(0.,0.,2.52,4.52,0.,2.)]:
        raise ValueError(f"Unexpected opening: {i}")
    leak=re.search(r"LEAK_AREA\(0\)\s*=\s*([.\d]+)",s)
    if bool(openings)==bool(leak):
        raise ValueError(f"Unexpected doorway vs leakage: {i}")
    leakarea=float(leak[1]) if leak else 0.
    if leak and not re.search(r"LEAK_REFERENCE_PRESSURE\(0\)\s*=\s*50\.",s):
        raise ValueError(f"Unexpected FDS reference pressure: {i}")
    area=4. if openings else 0.
    inputs=RoomSmokeInputs(bounds,source,power,area,nums(one("&MISC","TMPA"),"TMPA")[0])
    where={"14":"near north wall","15":"near south wall","18":"off-axis south/east"}.get(i,"central")
    rep={"07":"; repeat of 01","08":"; repeat of 02","09":"; repeat of 03"}.get(i,"")
    return Case(i,f"{material['name']}; {where} spray; {'open' if area else 'closed'} door; fan off{rep}",
                inputs,beam,duration,volume,material,"FDS_toluene_surrogate" if aromatic else "physical_heptane",
                power,flow,mass,leakarea,REFERENCE_KW[i],p,url,DIGEST[i],
                FM+f"exp/{EXP_REV}/NIST_NRC/NIST_NRC_Test_{i}_file_1.csv",
                FM+f"out/{OUT_REV}/NIST_NRC/NIST_NRC_{i}_devc.csv")


if __name__=="__main__":
    import json
    for c in map(get_case,CASES):
        print(json.dumps({"test":c.case_id,"fuel_basis":c.fuel_basis,"deck_sha256":c.deck_sha256,"deck_url":c.deck_url,
                          "peak_mw":max(p for t,p in c.source_schedule),"volume_m3":c.free_volume_m3,
                          "leak_m2_at_50_pa":c.fds_reference_leak_m2_at_50_pa,"description":c.description}))
