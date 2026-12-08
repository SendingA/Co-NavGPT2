"""Out-of-domain test of the NRC-fitted no-fan smoke profile. Use predict, then score.

The forward step never opens measured data or FDS output. The measured ceiling
channels below are the ones specified by firemodels' FAA Test 1 validation plot.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_world.calibrated_smoke import CompartmentSmoke, RoomSmokeInputs

DATA = ROOT / "data/raw/faa_b707_holdout"
DEST = ROOT / "outputs/validation/fixed_smoke_v1/deployment/faa_b707"
PROFILE = ROOT / "configs/fire_world/fixed_smoke_v1.json"
DECK = DATA / "FAA_B707_Test_1.fds"
PRED = DEST / "blind.csv"
SEAL = DEST / "seal.json"
KEYS = ("LT_Fwd", "LT_Mid", "LT_Aft")
SHA = "938ce0879246542ce8576a6625cee83c566bb5e08c9d74c9b6c7f6af2a35c36b"
ROOT_FM = "https://raw.githubusercontent.com/firemodels/"
EXPERIMENT_URL = ROOT_FM+"exp/704e0d91f15088ae41c6a30a662a7524bf5ff4e8/FAA_Cargo_Compartments/TestCase1_FAA_EXPDATA.csv"
FDS_URL = ROOT_FM+"out/882194950ce79028ece37ca425642227698654f5/FAA_Cargo_Compartments/FAA_B707_Test_1_devc.csv"
FDS_DECK_URL = ROOT_FM+"fds/c444053894debec107e7078c6c90c70ffaaf030c/Validation/FAA_Cargo_Compartments/FDS_Input_Files/FAA_B707_Test_1.fds"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict():
    if SEAL.exists() or PRED.exists() or digest(DECK) != SHA:
        raise ValueError("A prediction already exists or static deck mismatch")
    content = DECK.read_text()
    # Static nominal fuel mass-loss per area x active top area x heat of
    # combustion: kg/(m2 s) * m2 * kJ/kg / 1000 = MW. No smoke-yield refit.
    scale = .016 * .1 * .1 * 21000. / 1000.
    times_f = [(float(t), float(f)*scale) for t, f in re.findall(
        r"(?m)^&RAMP ID='leakmlr', T=\s*([0-9.]+), F=\s*([0-9.]+)", content)]
    if len(times_f) < 25 or times_f[0] != (0., 0.):
        raise ValueError("Unexpected source ramp")
    bbox = (-1.59, 0., 0., 1.59, 1.37, 6.73)  # Y up
    src = (.08, .02, 3.73)
    leaks = 2*1.4*.04
    room = RoomSmokeInputs(bbox, src, tuple(times_f), leaks)
    field = CompartmentSmoke(room, json.loads(PROFILE.read_text()), 180.)
    t = np.arange(181, dtype=float)
    beams = {k: [[-1.58,1.30,long], [1.58,1.30,long]] for k,long
             in zip(KEYS, (1.73,2.95,5.31))}
    vals = [field.beam_percent(*beams[k], t, n=10) for k in KEYS]
    DEST.mkdir(exist_ok=True, parents=True)
    with PRED.open("x", newline="") as fp:
        c = csv.writer(fp); c.writerow(("time_s", *KEYS)); c.writerows(zip(t, *vals))
    rec = {"date_utc":datetime.now(timezone.utc).isoformat(), "pred_sha256":digest(PRED),
           "profile_sha256":digest(PROFILE), "deck_sha256":SHA,"deck":FDS_DECK_URL,
           "model_sha256":digest(ROOT/"utils/fire_world/calibrated_smoke.py"),
           "test":"FAA Boeing 707 compartment Test 1, three near-ceiling beams",
           "bounds_y_up_m":bbox,"source_y_up_m":src,"passive_leak_area_m2":leaks,
           "source_peak_MW":max(row[1] for row in times_f),"source_unit":"MW",
           "times_s":[0,180,1],"duration_s":180,"beam_geometry_y_up_m":beams,
           "comparison":"Each measured time in 0-180 s at which both references and the model are defined; no shift, per-beam or material calibration. Same % per metre channels explicitly named by official FDS validation plot.",
           "limitations":["Both lower corners of the aircraft hold are curved; bounding box overestimates actual air volume. Upper beams are in the rectangular top.",
             "Two thin passive openings treated as fixed total open area. No mechanically driven vent.",
             "Mixed-polymer resin uses heptane-trained optical emission per MW without a polymer-specific yield correction. Different scale and fuel; this is extrapolation, not domestic fire validation.",
             "Signals at three positions in one experiment are three channels, not three independent fires.",
             "No original/native FireWorld score claimed for this aircraft geometry; archived FDS is the external physical-solver comparator."]}
    SEAL.write_text(json.dumps(rec,indent=2)+"\n")
    print("sealed FAA",rec["pred_sha256"],"profile",rec["profile_sha256"])


def score():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from urllib.request import urlopen
    lock=json.loads(SEAL.read_text())
    if lock["pred_sha256"] != digest(PRED) or lock["profile_sha256"] != digest(PROFILE):
        raise ValueError("Prediction lock mismatch")
    files = []
    for url in (EXPERIMENT_URL,FDS_URL):
        path=DATA/url.rsplit("/",1)[1]
        if not path.exists():
            with urlopen(url,timeout=30) as resp:
                blob=resp.read()
            with path.open("xb") as fp:
                fp.write(blob)
        files.append(path)
    def read(p, header, first, tname):
        with p.open(encoding="utf-8-sig",newline="") as fp: rows=list(csv.reader(fp))
        names=[v.strip() for v in rows[header]]
        cols=[names.index(k) for k in (tname,*KEYS)]
        if p == files[1] and any(rows[0][i].strip()!="%/m" for i in cols[1:]):
            raise ValueError("Wrong archived FDS units")
        def val(v):
            try: return float(v)
            except ValueError: return float("nan")
        arr=np.array([[val(r[i]) for i in cols] for r in rows[first:] if r],float)
        if not np.isfinite(arr[:,0]).all() or np.any(np.diff(arr[:,0])<=0):
            raise ValueError("Duplicate/invalid/reversed clock")
        return arr.T
    ref, fds, pred=read(files[0],0,2,"Time"),read(files[1],1,2,"Time"),read(PRED,0,1,"time_s")
    mask=(ref[0]>=max(fds[0,0],pred[0,0]))&(ref[0]<=min(fds[0,-1],pred[0,-1]))
    t=ref[0][mask]
    fig, axs=plt.subplots(1,3,figsize=(11,3.4),sharex=True,sharey=True,layout="constrained")
    results={"case":lock["test"],"validation_type":"independent geometry AND fuel extrapolation",
             "native_prediction_sha256":digest(PRED),"sources":{u:digest(p) for u,p in zip((EXPERIMENT_URL,FDS_URL),files)},"channels":{}}
    with (DEST/"aligned.csv").open("w",newline="") as fp:
        writer=csv.writer(fp);writer.writerow(("channel","time_s","measured_pct_per_m","fds_pct_per_m","corrected_pct_per_m"))
        for i,k in enumerate(KEYS,1):
            obs=ref[i][mask]
            est=np.interp(t,pred[0],pred[i])
            f=np.interp(t,fds[0],fds[i])
            ok=np.isfinite(obs+est+f)&(obs>=0)&(obs<110)
            if ok.sum()<5: raise ValueError(f"Insufficient valid samples on {k}")
            obs,est,f,te=obs[ok],est[ok],f[ok],t[ok]
            writer.writerows(zip([k]*len(te),te,obs,f,est))
            results["channels"][k]={"n":len(te),"common_window_s":[float(te[0]),float(te[-1])],
                "fireworld_calibrated_mae_pp":float(np.abs(est-obs).mean()),"fireworld_bias_pp":float((est-obs).mean()),
                "fds_mae_pp":float(np.abs(f-obs).mean()),"clear_air_mae_pp":float(np.abs(100-obs).mean()),
                "measured_min_pct_per_m":float(obs.min()),"observed_max_attenuation_pp":float(100-obs.min()),
                "last":dict(measured=float(obs[-1]),corrected=float(est[-1]),fds=float(f[-1]))}
            for y,label,sty in [(obs,"Experiment","-"),(f,"Archived FDS","--"),(est,"FireWorld v1","-.")]:
                axs[i-1].plot(te,y,sty,label=label)
            axs[i-1].set(title=k,xlabel="Time (s)");axs[i-1].grid(alpha=.15)
    axs[0].set_ylabel("Transmission (% per metre)");axs[-1].legend(frameon=False)
    fig.suptitle("FAA Boeing 707 cargo compartment | out-of-domain transfer")
    fig.savefig(DEST/"comparison.png",dpi=165);fig.savefig(DEST/"comparison.pdf");plt.close(fig)
    (DEST/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results["channels"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("mode",choices=("predict","score"))
    predict() if p.parse_args().mode=="predict" else score()
