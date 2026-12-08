"""Three-stage fixed-boundary smoke study: predict, seal all cases, then score.

Run from the repository root with the firenav environment. Only 'score' can
open experimental holdout outputs. Existing predictions cannot be resealed
with new parameters in the same result directory.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/validation/fixed_smoke_v1"
PROFILE = ROOT / "configs/fire_world/fixed_smoke_v1.json"
RAW = ROOT / "data/raw/fixed_smoke_v1_reference"
CASES = ("03", "09", "14", "15", "02")
SEAL = OUT / "sealed_predictions.json"
EXP_COMMIT = "704e0d91f15088ae41c6a30a662a7524bf5ff4e8"
FDS_COMMIT = "882194950ce79028ece37ca425642227698654f5"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def dump(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def corrected(c):
    return OUT / "predictions" / f"test{c}.csv"


def original(c):
    if c == "03":
        return OUT.parent / "nist_nrc_test03_fireworld/fireworld_beam.csv"
    return OUT / "legacy" / f"test{c}.csv"


def predict():
    from scripts.compartment_smoke_cases import get_case
    from utils.fire_world.calibrated_smoke import CompartmentSmoke
    from scripts.nist_nrc03_beam import BeamProbe
    if SEAL.exists():
        raise FileExistsError("Already sealed; will not change predictions.")
    profile = load(PROFILE)
    for c in CASES:
        case = get_case(c)
        model = CompartmentSmoke(case.inputs, profile, duration_s=case.duration_s, dt_s=0.5)
        ends = np.asarray(case.beam_world_m)
        # Exact aligned native cell centers in a patch around the optical line;
        # all interpolating cells were confirmed to lie inside the compartment.
        v = .15
        origin = np.full(3, -v)
        lower = np.floor((ends.min(axis=0)-origin)/v-.5).astype(int)
        upper = np.floor((ends.max(axis=0)-origin)/v-.5).astype(int)+1
        shape = tuple(upper-lower+1)
        local = origin+v*lower
        centers = np.stack(np.meshgrid(*[local[i]+(np.arange(shape[i])+.5)*v
                                         for i in range(3)], indexing="ij"), axis=-1).reshape(-1,3)
        probe = BeamProbe(SimpleNamespace(origin=local, shape=shape, voxel=v), *ends)
        no_flame = np.zeros(shape, dtype=np.float16)  # ceiling beam, remote from all source envelopes
        path = corrected(c)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["time_s", "corrected_pct_per_m"])
            for t in np.arange(0, case.duration_s+1.e-6, 10.):
                smoke = np.asarray(model.smoke(centers, float(t)), dtype=np.float16).reshape(shape)
                if not np.isfinite(smoke).all() or smoke.min()<0 or smoke.max()>1:
                    raise ValueError(f"Invalid native smoke field at {c}/{t}")
                trans = probe.transmission_pct_per_m(smoke,no_flame,None,float(t))
                wr.writerow([float(t),float(trans)])
        print("predicted", c, digest(path))


def csv_data(p, col, units=False):
    from scripts.score_nist_nrc05_holdout import load_columns
    return load_columns(p, ["Time",col] if units or col=="Trans. (%/m)" else ["time_s",col],
                        ["s","%/m"] if units else None)


def seal():
    if SEAL.exists():
        raise FileExistsError("Existing seal; refusing to replace it.")
    paths = [PROFILE, OUT/"protocol.json", ROOT/"utils/fire_world/calibrated_smoke.py",
             ROOT/"scripts/nist_nrc03_beam.py", ROOT/"scripts/compartment_smoke_cases.py",
             ROOT/"scripts/fit_compartment_smoke.py", Path(__file__).resolve()]
    for c in CASES:
        p,b = corrected(c), original(c)
        t,yy = csv_data(p,"corrected_pct_per_m")
        tt,y0 = csv_data(b,"fireworld_pct_per_m")
        if not (np.array_equal(t,tt) and np.array_equal(t,np.arange(0,901 if c=="02" else 1801,10))
                and np.all(np.isfinite([yy,y0])) and min(yy.min(),y0.min())>=0
                and max(yy.max(),y0.max())<=100.000001):
            raise ValueError(f"Invalid comparison series: {c}")
        paths.extend([p,b])
    dump(SEAL, {"utc":datetime.now(timezone.utc).isoformat(),
                "sha256":{str(p.relative_to(ROOT)):digest(p) for p in paths},
                "training_only":["03"], "holdouts":list(CASES[1:]), "no_mechanical_ventilation":True})


def reference(c,kind):
    name = f"NIST_NRC_Test_{c}_file_1.csv" if kind=="experiment" else f"NIST_NRC_{c}_devc.csv"
    repo = f"exp/{EXP_COMMIT}" if kind=="experiment" else f"out/{FDS_COMMIT}"
    url = f"https://raw.githubusercontent.com/firemodels/{repo}/NIST_NRC/{name}"
    p = ROOT/"data/raw/nist_nrc_test03_transmission"/name if c=="03" else RAW/name
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=30) as response:
            blob=response.read()
        p.write_bytes(blob)
    return p,{"url":url,"sha256":digest(p)}


def summarize(t,obs,y,threshold,fixed):
    from scripts.compare_nist_nrc03_transmission import onset
    valid = np.isfinite(y)
    if not valid.any():
        return None
    t, obs, y = t[valid], obs[valid], y[valid]
    err=y-obs
    early=t<=300
    def event(th):
        measured=onset(t,obs,th) if th is not None else None
        predicted=onset(t,y,th) if th is not None else None
        return [measured,predicted,None if None in (measured,predicted) else predicted-measured]
    return {"onset_observed_predicted_error_s":event(threshold),
            "fixed03_onset_observed_predicted_error_s":event(fixed),
            "early_mae_pp":float(np.abs(err[early]).mean()),"early_bias_pp":float(err[early].mean()),
            "full_mae_pp":float(np.abs(err).mean()),"full_bias_pp":float(err.mean()),
            "n_early":int(sum(early)),"n":len(t)}


def score():
    from scripts.score_nist_nrc05_holdout import valid
    from scripts.compare_nist_nrc03_transmission import onset
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, h in load(SEAL)["sha256"].items():
        if digest(ROOT/name)!=h:
            raise ValueError("Seal mismatch: "+name)
    fixed=load(OUT.parent/"nist_nrc_test03_transmission/summary.json")["onset_threshold_pct_per_m"]
    stats={"training":["03"], "holdouts":list(CASES[1:]), "cases":{}, "sources":{}}
    matches={}
    fig,axs=plt.subplots(2,2,figsize=(11,6.8),layout="constrained",sharey=True)
    desc={"09":"repeat, open door","14":"source position A","15":"source position B","02":"closed door, early shutoff"}
    styles=[("NIST","#163b4e","-"),("Original","#ab6637","--"),("Corrected","#227f73","-"),("FDS","#727487",":")]
    for c in CASES:
        p,prov=reference(c,"experiment")
        a,aprov=reference(c,"fds")
        stats["sources"][c]={"experiment":prov,"fds":aprov}
        et,ey=csv_data(p,"Trans. (%/m)")
        ft,fy=csv_data(a,"Trans",True)
        tt,corr=csv_data(corrected(c),"corrected_pct_per_m")
        tb,old=csv_data(original(c),"fireworld_pct_per_m")
        bg=ey[(et<0)&valid(ey)]
        th=float(bg.mean()-3*bg.std(ddof=1)) if len(bg)>1 and np.ptp(bg)>0 else None
        mask=(et>=0)&valid(ey)&np.isin(et,tt)&np.isin(et,tb)
        t=et[mask]; obs=ey[mask]
        corr=corr[np.searchsorted(tt,t)]; old=old[np.searchsorted(tb,t)]
        fds=np.interp(t,ft,np.where(valid(fy),fy,np.nan),left=np.nan,right=np.nan)
        if not len(t) or not (t<=300).any():
            raise ValueError(f"Missing early measures in {c}")
        matches[c]=dict(zip(t,obs))
        models=dict(zip(("original","corrected","fds"),(old,corr,fds)))
        stats["cases"][c]={"cutoff_pct_per_m":th,"preignition_n":len(bg),
                           "missing_common_t_s":np.setdiff1d(tt,t).tolist(),
                           "observed_onset_s":onset(t,obs,th) if th is not None else None,
                           **{k:summarize(t,obs,y,th,fixed) for k,y in models.items()}}
        with (OUT/f"test{c}_aligned.csv").open("w",newline="") as f:
            wr=csv.writer(f);wr.writerow(["time_s","measured_pct_per_m","legacy_pct_per_m","corrected_pct_per_m","fds_pct_per_m"])
            wr.writerows(zip(t,obs,old,corr,fds))
        if c!="03":
            ax=axs.flat[CASES[1:].index(c)]
            # Preserve real gaps instead of drawing a line across them.
            g=np.flatnonzero(np.diff(t)>10.001)+1
            for (label,color,ls),y in zip(styles,(obs,old,corr,fds)):
                ax.plot(np.insert(t,g,np.nan),np.insert(y,g,np.nan),ls,color=color,lw=1.75,label=label)
            ax.axvspan(0,300,color="#aaaaaa",alpha=.13,zorder=-1)
            ax.set(title=f"Test {c}  |  {desc[c]}",xlim=(0,t[-1]),ylim=(0,max(105,obs.max()+2)))
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.17)
    common=sorted(matches["03"].keys()&matches["09"].keys())
    delta=np.array([matches["09"][t]-matches["03"][t] for t in common])
    early=np.array(common)<=300
    stats["measured_repeat_03_vs_09"]={"scope":"Observed difference of one replicate pair, not an uncertainty bound",
        "early_mae_pp":float(np.abs(delta[early]).mean()),"full_mae_pp":float(np.abs(delta).mean()),
        "n":len(common),"observed_onset09_minus03_s":(None if any(stats["cases"][c]["observed_onset_s"] is None for c in ("03","09"))
            else stats["cases"]["09"]["observed_onset_s"]-stats["cases"]["03"]["observed_onset_s"])}
    for model in ("original","corrected","fds"):
        arr=[stats["cases"][c][model] for c in CASES[1:]]
        arr=[r for r in arr if r is not None]
        events=[r["onset_observed_predicted_error_s"][-1] for r in arr if r["onset_observed_predicted_error_s"][-1] is not None]
        stats.setdefault("holdout_unweighted_case_mean",{})[model]={
            "early_mae_pp":float(np.mean([r["early_mae_pp"] for r in arr])),
            "full_mae_pp":float(np.mean([r["full_mae_pp"] for r in arr])),
            "absolute_onset_error_s_when_both_observed":float(np.mean(np.abs(events))) if events else None,
            "onset_pair_count":len(events)}
    fig.supxlabel("Time after ignition (s)");fig.supylabel("Light transmission (% per metre)")
    fig.suptitle("FireWorld smoke calibration  |  Four held-out no-fan experiments")
    axs.flat[0].legend(frameon=False,fontsize=9)
    fig.savefig(OUT/"holdout_comparison.png",dpi=180);fig.savefig(OUT/"holdout_comparison.pdf");plt.close(fig)
    dump(OUT/"evaluation.json",stats)
    with (OUT/"metrics.csv").open("w",newline="") as f:
        wr=csv.writer(f);wr.writerow(["case","split","model","early_mae_pp","full_mae_pp","observed_onset_s","predicted_onset_s","onset_error_s"])
        for c,d in stats["cases"].items():
            for m in ("original","corrected","fds"):
                r=d[m]
                if r: wr.writerow([c,"fit" if c=="03" else "held_out",m,r["early_mae_pp"],r["full_mae_pp"],*r["onset_observed_predicted_error_s"]])
    print(json.dumps({k:v for k,v in stats.items() if k in ("holdout_unweighted_case_mean","measured_repeat_03_vs_09")},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["predict","seal","score"])
    globals()[parser.parse_args().stage]()
