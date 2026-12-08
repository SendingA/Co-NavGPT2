"""Offline NRC ground-truth comparison. Recompute FireWorld on the original voxel grid.

Run: python scripts/report_nrc_multicase.py
Does not recalibrate, rerun FDS, fetch a data file, or modify an earlier study.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compartment_smoke_cases import DIGEST, REV, get_case
from scripts.nist_nrc03_beam import BeamProbe
from utils.fire_world.calibrated_smoke import CompartmentSmoke

OLD = ROOT / "outputs/validation/fixed_smoke_v1"
OUT = ROOT / "outputs/validation/fireworld_multicase_v1/nrc"
SEAL = OLD / "sealed_predictions.json"
EVAL = OLD / "evaluation.json"
CASES = ("03", "09", "14", "15", "02")
LABELS = ("Training · open door", "Repeat · open door", "Displaced source A",
          "Displaced source B", "Closed door · early shutoff")
MODELS = ("fireworld_v1", "archived_fds")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, h):
    if digest(path) != h:
        raise ValueError(f"Hash mismatch: {path}")


def table(path, cols, units=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        uu = next(reader) if units else None
        names = [s.strip() for s in next(reader)]
        idx = [names.index(c) for c in cols]
        if units and [uu[j].strip() for j in idx] != units:
            raise ValueError(f"Incorrect instrument unit: {path}")
        def number(s):
            return np.nan if s.strip().upper() in {"", "NA", "N/A", "NULL", "-", "NAN"} else float(s)
        t, y = np.array([[number(row[j]) for j in idx] for row in reader if row], float).T
    if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError(f"Invalid times: {path}")
    return t, y


def valid(x):
    return np.isfinite(x) & (x >= 0) & (x < 110)


def onset(t, x, threshold):
    if threshold is None:
        return None
    below = x < threshold
    hits = np.flatnonzero(below[1:] & below[:-1] & np.isclose(np.diff(t), 10.))
    return float(t[hits[0]]) if len(hits) else None


def forward(case, profile, t):
    v = .15
    origin = np.full(3, -v)
    ends = np.asarray(case.beam_world_m)
    lower = np.floor((ends.min(axis=0)-origin)/v-.5).astype(int)
    upper = np.floor((ends.max(axis=0)-origin)/v-.5).astype(int)+1
    shape = tuple(upper-lower+1)
    local = origin+v*lower
    centers = np.stack(np.meshgrid(*[local[i]+(np.arange(shape[i])+.5)*v
                                     for i in range(3)], indexing="ij"), axis=-1).reshape(-1,3)
    field = CompartmentSmoke(case.inputs, profile, case.duration_s, dt_s=.5)
    probe = BeamProbe(SimpleNamespace(origin=local, shape=shape, voxel=v), *ends)
    flame = np.zeros(shape, dtype=np.float16)
    return np.array([probe.transmission_pct_per_m(field.smoke(centers, sec).astype(np.float16).reshape(shape),
                                                  flame, None, sec) for sec in t])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0]); wr.writeheader(); wr.writerows(rows)


def main():
    check(SEAL, "b2405eeb3e0530453102310b0884f0c7f0d328cfd65df4121c675da0f075c857")
    check(EVAL, "8cf1e28aee81429b24fcd060034d5a662b6e826cfc40f4d8e0aac00701c09622")
    lock = json.loads(SEAL.read_text()); old = json.loads(EVAL.read_text())
    for rel, h in lock["sha256"].items():
        check(ROOT/rel, h)
    profile = json.loads((ROOT/"configs/fire_world/fixed_smoke_v1.json").read_text())
    rows, aligned, series = [], [], {}
    report = {
        "dataset":"NIST/NRC heptane; one fixed near-ceiling physical optical path per case; no fan",
        "role":"ground truth = measured Trans. (%/m); solver: archived device Trans (%/m); "
               "FireWorld = fixed_smoke_v1 on native 0.15 m fp16 voxel field (not FAA cargo v2)",
        "split":{"fit":["03"],"prior_holdout":list(CASES[1:]),"excluded":{"05":"fan on; excluded in original protocol"}},
        "scoring":"Match exact post-ignition 10 s observation/prediction times; interpolate FDS within its own "
                  "time support only. Discard missing, negative and >=110 %/m, retain small over-100 measurement "
                  "noise. Compare models against observations on the same common times. A pp is one percentage point "
                  "of per-metre transmission. Signed bias = prediction minus observed.",
        "onset_rule":"Case-specific mean minus 3 sample standard deviations of pre-ignition measured transmission; "
                     "first of two consecutive 10-s samples strictly below threshold. Not the FAA 90% criterion.",
        "provenance":{"legacy_prediction_seal_sha256":digest(SEAL),"legacy_inputs_inventory_sha256":digest(EVAL)},
        "cases":{}}
    for i in CASES:
        case = get_case(i)
        prior = old["sources"][i]
        data = ROOT/"data/raw"/("nist_nrc_test03_transmission" if i=="03" else "fixed_smoke_v1_reference")
        p, f = (data/prior[k]["url"].rsplit("/",1)[-1] for k in ("experiment","fds"))
        check(p, prior["experiment"]["sha256"]); check(f, prior["fds"]["sha256"])
        et, ey = table(p, ["Time","Trans. (%/m)"])
        ft, fy = table(f, ["Time","Trans"], ["s","%/m"])
        tt, frozen = table(OLD/f"predictions/test{i}.csv", ["time_s","corrected_pct_per_m"])
        if not np.array_equal(tt,np.arange(0.,case.duration_s+1.,10)):
            raise ValueError("Sealed prediction time base differs")
        yy = forward(case, profile, tt)
        replay = float(np.max(np.abs(yy-frozen)))
        if replay > 1e-9:
            raise ValueError(f"NRC Test {i}: fresh native optical replay differs by {replay} pp")
        pre = ey[(et<0)&valid(ey)]
        threshold = float(pre.mean()-3*pre.std(ddof=1)) if len(pre)>1 and np.ptp(pre)>0 else None
        match = valid(ey)&np.isin(et,tt)
        t = et[match]; obs = ey[match]; fw = yy[np.searchsorted(tt,t)]
        fds = np.interp(t,ft,np.where(valid(fy),fy,np.nan),left=np.nan,right=np.nan)
        common = valid(fw) & valid(fds)
        t, obs, fw, fds = (x[common] for x in (t,obs,fw,fds))
        if not np.array_equal(tt,t):
            raise ValueError(f"NRC Test {i}: fewer than expected common timestamps; recheck within-window coverage")
        early = t<=300
        ao = onset(t,obs,threshold)
        split = "training" if i=="03" else "prior_holdout"
        report["cases"][i] = dict(role=split,description=case.description,inputs_and_sources={
            **prior, "input_deck_sha256":DIGEST[i],
            "input_deck_url":f"https://raw.githubusercontent.com/firemodels/fds/{REV}/Validation/NIST_NRC/FDS_Input_Files/NIST_NRC_{i}.fds",
            "beam_y_up_m":case.beam_world_m.tolist(),"door_area_m2":case.door_area_m2,
            "source_y_up_m":list(case.source_xyz_m),"source_schedule_equivalent_mw":case.source_schedule,
            "note":"Source power in Test03-equivalent MW, not a locally solved HRR."},
            common_time_s=[float(t[0]),float(t[-1])], n=len(t), n_pre_ignition=len(pre),threshold=threshold,
            measured_min_max_pct_per_m=[float(obs.min()),float(obs.max())], measured_onset_s=ao,
            above_100_retained=int(sum(obs>100)),max_abs_replay_minus_frozen_pp=replay,models={})
        for m,y in zip(MODELS,(fw,fds)):
            err=y-obs; a=onset(t,y,threshold); delta=None if a is None or ao is None else a-ao
            row = dict(case=i,role=split,model=m,n_full=len(t),n_early=int(early.sum()),until_s=float(t[-1]),
                       mae_full_pp=float(np.abs(err).mean()),bias_full_pp=float(err.mean()),
                       mae_early_pp=float(np.abs(err[early]).mean()),bias_early_pp=float(err[early].mean()),
                       observed_onset_s=ao,predicted_onset_s=a,onset_error_s=delta,threshold_pct_per_m=threshold,
                       last_observed_pct_per_m=float(obs[-1]),last_prediction_pct_per_m=float(y[-1]))
            previous=old["cases"][i]["corrected" if m=="fireworld_v1" else "fds"]
            if (not np.allclose([row["mae_full_pp"],row["mae_early_pp"],row["bias_full_pp"],row["bias_early_pp"]],
                                [previous[k] for k in ("full_mae_pp","early_mae_pp","full_bias_pp","early_bias_pp")],
                                atol=1e-9,rtol=0) or previous["onset_observed_predicted_error_s"]!=[ao,a,delta]):
                raise ValueError(f"Historical metrics disagree on NRC Test {i}, {m}")
            rows.append(row); report["cases"][i]["models"][m]=row
        aligned.extend(dict(case=i,role=split,time_s=float(sec),ground_truth=float(e),
                            fireworld_v1=float(v),archived_fds=float(z)) for sec,e,v,z in zip(t,obs,fw,fds))
        series[i]=t,obs,fw,fds
    report["holdout_macro"]={}
    for m in MODELS:
        sub=[r for r in rows if r["model"]==m and r["role"]=="prior_holdout"]
        errs=[r["onset_error_s"] for r in sub if r["onset_error_s"] is not None]
        report["holdout_macro"][m]={k:float(np.mean([r[k] for r in sub])) for k in
                                    ("mae_early_pp","mae_full_pp","bias_full_pp","bias_early_pp")}
        report["holdout_macro"][m].update(onset_mae_s=float(np.mean(np.abs(errs))) if errs else None,
                                          onset_pairs=len(errs),n_cases=len(sub))
    OUT.mkdir(exist_ok=True,parents=True)
    write_csv(OUT/"aligned.csv",aligned);write_csv(OUT/"metrics.csv",rows)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(13,6.6),sharey=True,layout="constrained")
    for ax,i,label in zip(axs.flat,CASES,LABELS):
        t,obs,fw,fds=series[i]
        for y,(name,color,ls) in zip((obs,fw,fds),[("Experiment","#222222","-"),
                ("FireWorld v1 · heptane","#c54c12","-"),("Archived FDS","#4169aa","--")]):
            ax.plot(t,y,label=name,color=color,linestyle=ls,lw=1.6)
        ax.axvspan(0,300,color="#777777",alpha=.07,zorder=-1)
        ax.set(title=f"Test {i}  |  {label}",xlim=(0,t[-1]),ylim=(-1,105))
        ax.spines[["right","top"]].set_visible(False);ax.grid(axis="y",alpha=.18)
    aux=axs.flat[-1];aux.axis("off")
    h,l=axs.flat[0].get_legend_handles_labels()
    aux.legend(h,l,loc="upper left",frameon=False)
    aux.text(.04,.45,"Shaded: first 300 s\nOne chamber; test 03 fitted.\n09/14/15/02 previously held out.\nTest 02 record ends at 900 s.",
             transform=aux.transAxes,va="top",linespacing=1.5)
    fig.supxlabel("Time after ignition (s)");fig.supylabel("Transmission (% per metre)")
    fig.suptitle("NIST/NRC no-fan heptane experiments: ground truth vs. two predictions")
    fig.savefig(OUT/"cases.png",dpi=160);fig.savefig(OUT/"cases.pdf");plt.close(fig)
    print(json.dumps(report["holdout_macro"],indent=2))


if __name__=="__main__":
    main()
