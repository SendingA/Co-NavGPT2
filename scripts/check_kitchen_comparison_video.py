"""Audit the final movie independently: decoded camera, physical clock, model support."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"outputs/validation/fire_comparison_videos_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_roi(path, box):
    # Downsample the complete camera ROI on both encodings; one row per original
    # source frame. This is a content-preservation test, *not* a pixel-level
    # registration assertion for the (deliberately separate) FireWorld schematic.
    x,y,w,h=box
    filt=f"crop={w}:{h}:{x}:{y},scale=128:72:flags=area,format=rgb24"
    a=subprocess.check_output(["ffmpeg","-v","error","-xerror","-threads","2","-i",str(path),
                               "-map","0:v:0","-vf",filt,"-vsync","0","-f","rawvideo","-"])
    return np.frombuffer(a,np.uint8).reshape(-1,72,128,3)


def score_tc(work):
    """Score at actual physical seconds, not disproportionately repeated movie frames."""
    with (work/"measured_upper_tc.csv").open() as f:
        rows=list(csv.DictReader(f))
    obs_t=np.array([float(r["time_s"]) for r in rows])
    if not np.all(np.diff(obs_t)>0):
        raise ValueError("nonmonotonic measured thermocouple clock")
    obs=np.array([float(r["measured_c"] or "nan") for r in rows])
    ok=np.array([int(r["quality_valid"])==1 for r in rows]) & np.isfinite(obs)
    with np.load(work/"fireworld_section.npz",allow_pickle=False) as z:
        t=z["times_s"].astype(float)
        model=z["upper_tc_mean_c"].astype(float)
    trace=work/"model_upper_temperature.csv"
    if trace.exists():
        with trace.open() as f:
            exact=list(csv.DictReader(f))
        times=np.array([float(r["time_s"]) for r in exact])
        values=np.array([float(r["model_four_upper_tc_mean_c"]) for r in exact])
        if not np.all(np.diff(times)==1) or times[0]!=t[0] or times[-1]!=t[-1]:
            raise ValueError("model 1 s TC trace has inconsistent coverage")
        np.testing.assert_allclose(np.interp(t,times,values),model,rtol=1e-6,atol=1e-4)
        t,model=times,values
    secs=np.arange(np.ceil(max(t[0],obs_t[0])), np.floor(min(t[-1],obs_t[-1]))+1.)
    idx=np.minimum(np.searchsorted(obs_t,secs),len(obs_t)-1)
    prior=np.maximum(idx-1,0)
    good=ok[idx] & ((obs_t[idx]==secs) | (ok[prior] & (obs_t[idx]-obs_t[prior]<=2.5*np.median(np.diff(obs_t)))))
    secs=secs[good & (secs<63.32*60)]
    if not len(secs):
        raise ValueError("no physical time overlap")
    interp=np.interp(secs,obs_t[ok],obs[ok])
    sim=np.interp(secs,t,model)
    out={}
    for label,select in (("all_paired_seconds",np.ones(len(secs),bool)),
                         ("before_reported_flashover",secs<26.87*60),
                         ("flashover_to_first_panel_collapse",secs>=26.87*60)):
        if select.any():
            a,b=interp[select],sim[select]
            selected_t=secs[select]
            out[label]=dict(n=int(select.sum()),first_s=float(selected_t[0]),last_s=float(selected_t[-1]),
                mae_c=float(np.mean(np.abs(b-a))),bias_model_minus_observed_c=float(np.mean(b-a)),
                measured_peak_c=float(a.max()),model_peak_c=float(b.max()),
                measured_peak_time_s=float(selected_t[np.argmax(a)]),model_peak_time_s=float(selected_t[np.argmax(b)]))
    return dict(observer="Mean of top two sensors on both trees (4 TC readings), compared to model gas sampled at their nominal locations. TC bead response is not independently simulated.",
                method="One sample per supported physical second; linear interpolation, flagged gaps excluded. HRR is prescribed; not a score of the HRR prediction. Time alignment and sensor uncertainties apply.",windows=out)


def audit(root):
    src=root/"nist_footage"
    raw=src/"nist_fcd_kitchen_2018_real_timelapse.mp4"
    new=src/"nist_fcd_kitchen_2018_real_vs_fireworld.mp4"
    work=root/"kitchen_fireworld"
    meta=json.loads(new.with_suffix(".json").read_text())
    record=json.loads((src/"footage_source.json").read_text())
    clock=json.loads((work/"clock_source.json").read_text())
    if digest(new)!=meta["video_sha256"] or digest(raw)!=record["output_sha256"]:
        raise ValueError("video provenance mismatch")
    if clock["named_local_sha256"]!=record["output_sha256"] or clock["source_sha256"]!=record["source_sha256"]:
        raise ValueError("clock belongs to another recording")
    with (work/"clock.csv").open() as f:
        frame_times=np.array([float(r["experiment_s"]) for r in csv.DictReader(f)])
    with np.load(work/"fireworld_section.npz",allow_pickle=False) as z:
        t=z["times_s"].astype(float)
        if (not np.all(np.diff(t)>0) or t[0]!=0 or t[-1]>63.32*60+1e-4 or
                not np.isfinite(z["temperature_c"]).all() or not np.isfinite(z["relative_smoke"]).all()):
            raise ValueError("invalid FireWorld output or model presented past first structural change cutoff")
        hrr_file=work/"kitchen_official_calorimeter.csv"
        if digest(hrr_file)!="806a454f12ac8e8792c02d46a7a6c9507820f3ca1385beb4551c91c0773f05b0":
            raise ValueError("wrong NIST calorimetry source")
        with hrr_file.open(encoding="utf-8-sig") as f:
            rec=list(csv.DictReader(f))
        q=np.array([float(r["Heat Release Rate (kW)"]) for r in rec])
        qt=np.array([float(r["Time (s)"]) for r in rec])
        np.testing.assert_allclose(np.maximum(z["hrr_kw"],0),np.maximum(np.interp(t,qt,q),0),
                                   atol=1e-3,rtol=1e-6)
    valid=(frame_times>=t[0]) & (frame_times<=t[-1]) & (frame_times<63.32*60)
    if int(valid.sum())!=meta["n_paired_frames"]:
        raise ValueError("video frame validity disagrees with solver time support")
    reference=decode_roi(raw,(0,88,1280,720))
    test=decode_roi(new,(40,228,992,558))
    if len(reference)!=len(test) or len(test)!=len(frame_times) or len(test)!=504:
        raise ValueError("unexpected frame count")
    mae=np.abs(test.astype(np.int16)-reference.astype(np.int16)).mean(axis=(1,2,3))
    if mae.max()>4.:
        raise ValueError(f"camera region mismatch; worst frame MAE {mae.max():.3f} / 255")
    result=dict(test="Decoded camera-panel MAE per corresponding frame; mean RGB difference in 8-bit levels after both ROIs are downsampled to 128x72. Not a comparison between physics and camera pixels.",
                original_sha256=digest(raw),paired_sha256=digest(new),frames=len(test),
                distinct_printed_experiment_times=int(len(np.unique(frame_times))),paired_frames=int(valid.sum()),
                first_last_paired_camera_time_s=frame_times[valid][[0,-1]].tolist(),
                camera_mae_mean_8bit=float(mae.mean()),camera_mae_max_frame_8bit=float(mae.max()))
    if (work/"measured_upper_tc.csv").is_file():
        result["temperature_crosscheck"]=score_tc(work)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    s=json.dumps(audit(args.root),indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(s)
    print(s,end="")
