"""Compare an independent, NIST-calibrated FireWorld transfer with the frozen HM3D run.

This is a comparison against a numerical reference, not a measurement of a real fire.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_hm3d_fire_backends import align, beam_transmittance, write_csv


FIELDS = ("temperature_c", "extinction_per_m")
MODELS = ("fds", "fireworld", "fireworld_nist")
TAGS = dict(fds="nist_fds", fireworld="fireworld", fireworld_nist="fireworld_nist")
ERRORS = ("gas_temperature_mae_c", "gas_extinction_mae_per_m", "probe_temperatures_mae_c",
          "probe_extinctions_mae_per_m", "plume_temperature_mae_c", "beam_transmission_mae_pp",
          "plume_temperature_peak_abs_difference_c", "beam_transmission_min_abs_difference_pp")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def bias_mae(prediction, reference):
    err = np.asarray(prediction, dtype=float) - reference
    return float(err.mean()), float(np.abs(err).mean())


def read_model(folder, model, manifest, case, solid):
    path = folder/(model+"_physical.npz")
    meta = json.loads((folder/"timeline_meta.json").read_text())
    grid = case["grid"]
    identity = meta.get("fds", {}) if model == "fds" else meta
    if (identity.get("case_sha256") != digest(manifest) or
            identity.get("solid_sha256") != case["solid_sha256"] or
            meta.get("backend") != TAGS[model] or meta["scene_id"] != case["scene_id"]
            or meta["plan_id"] != case["plan_id"] or tuple(meta["shape"]) != solid.shape
            or not np.allclose(meta["origin"],grid["origin_world_m"],rtol=0,atol=1e-7)
            or abs(float(meta["voxel_m"])-grid["voxel_m"]) > 1e-7):
        raise ValueError(f"Unmatched {model} scene/physical inputs: {folder}")
    with np.load(path,allow_pickle=False) as a:
        times = a["times"]
        if (not np.array_equal(a["solid"],solid) or times.ndim != 1 or len(times)<2 or
                not np.isfinite(times).all() or not np.all(np.diff(times)>0)
                or not np.isclose(times[0],0.,atol=1e-6)
                or not np.isclose(times[-1],case["duration_s"],rtol=0,atol=1e-5)):
            raise ValueError(f"Unmatched {model} mask or timestamps")
        raw = {field:a[field] for field in FIELDS}
        if any(v.shape != (len(times),*solid.shape) or not np.isfinite(v[:,~solid]).all()
               for v in raw.values()):
            raise ValueError(f"Invalid {model} volume")
    return times, raw


def score_aligned(case, solid, clock, volumes):
    scene = case["scene_id"]
    pitch = case["grid"]["voxel_m"]
    ids = [p["id"] for p in case["probes"]]
    if len(ids) != len(set(ids)) or "plume" not in ids:
        raise ValueError("expected unique named probes, including plume")
    vals = {}
    for b in MODELS:
        for probe in case["probes"]:
            idx = np.array(probe["index_xyz"])
            if np.any(idx<0) or np.any(idx>=solid.shape) or solid[tuple(idx)]:
                raise ValueError("probe not in shared gas cells")
            for f in FIELDS:
                vals[b,probe["id"],f] = volumes[b][f][(slice(None),*idx)]
        vals[b,"beam","transmission_pct"] = 100*beam_transmittance(
            volumes[b]["extinction_per_m"],case["beam"],solid,pitch)
    summaries, probes, series = [], [], []
    for i,t in enumerate(clock):
        row=dict(scene=scene,time_s=float(t))
        for (b,pr,f),values in vals.items():
            row[f"{b}_{pr}_{f}"]=float(values[i])
        series.append(row)
    beam_len = np.linalg.norm(np.subtract(case["beam"]["end_index_xyz"],
                                          case["beam"]["start_index_xyz"]))*pitch
    for b in MODELS:
        row=dict(scene=scene,model=b,frames=len(clock),gas_cells=int((~solid).sum()),
                 beam_length_m=float(beam_len))
        for f,label,unit in zip(FIELDS,("temperature","extinction"),("c","per_m")):
            bias, mae = bias_mae(volumes[b][f][:,~solid],volumes["fds"][f][:,~solid])
            row[f"gas_{label}_mae_{unit}"]=mae
            row[f"gas_{label}_bias_{unit}"]=bias
            all_mae=[]
            for pr in ids:
                v,ref=vals[b,pr,f],vals["fds",pr,f]
                bias,mae=bias_mae(v,ref)
                all_mae.append(mae)
                probes.append(dict(scene=scene,model=b,probe=pr,field=f,mae=mae,
                                   bias=bias,peak=float(v.max()),reference_peak=float(ref.max()),
                                   peak_time_s=float(clock[np.argmax(v)])))
                if pr=="plume" and f=="temperature_c":
                    row["plume_temperature_peak_c"]=float(v.max())
                    row["plume_temperature_mae_c"]=mae
                    row["plume_temperature_peak_abs_difference_c"]=abs(float(v.max())-float(ref.max()))
            row[f"probe_{label}s_mae_{unit}"]=float(np.mean(all_mae))
        tr, reftr = (vals[m,"beam","transmission_pct"] for m in (b,"fds"))
        row["beam_transmission_min_pct"]=float(tr.min())
        row["beam_transmission_bias_pp"],row["beam_transmission_mae_pp"]=bias_mae(tr,reftr)
        row["beam_transmission_min_abs_difference_pp"]=abs(float(tr.min())-float(reftr.min()))
        summaries.append(row)
    return summaries,probes,series


def check_archive(archived, summaries):
    """Refuse to report new deltas unless the frozen two-way score is reproduced."""
    fds,old=summaries[:2]
    checks = {"gas_cells":old["gas_cells"], "frames":old["frames"], "beam_length_m":old["beam_length_m"],
              "gas_mae_temperature_c":old["gas_temperature_mae_c"],
              "gas_bias_fw_minus_fds_temperature_c":old["gas_temperature_bias_c"],
              "gas_mae_extinction_per_m":old["gas_extinction_mae_per_m"],
              "gas_bias_fw_minus_fds_extinction_per_m":old["gas_extinction_bias_per_m"],
              "beam_transmission_mae_pp":old["beam_transmission_mae_pp"]}
    for b,r in (("fds",fds),("fireworld",old)):
        checks[b+"_peak_plume_c"]=r["plume_temperature_peak_c"]
        checks[b+"_min_beam_transmission_pct"]=r["beam_transmission_min_pct"]
    for key,value in checks.items():
        if not np.isclose(float(archived[key]),value,rtol=1e-6,atol=5e-6):
            raise ValueError(f"Frozen {old['scene']} {key} not reproduced: {value} vs {archived[key]}")
    return len(checks)


def refined_check(reference_base, case, raw, provenance):
    path=reference_base/"resolution_check"/case["case_id"]/"fine"/"case_devc.csv"
    if not path.is_file():
        return []
    with path.open() as stream:
        units = next(csv.reader(stream))
        reader=csv.DictReader(stream)
        headers=reader.fieldnames
        rows=list(reader)
    ftime=np.array([float(r["Time"]) for r in rows])
    fine_meta=json.loads((path.parent/"run_manifest.json").read_text())
    if (fine_meta["status"]!="completed" or
            digest(path.parent/"case.fds")!=fine_meta["deck_sha256"] or
            not np.all(np.diff(ftime)>0)):
        raise ValueError("Invalid fine-device archive")
    provenance["fine_device_sha256"]=digest(path)
    results=[]
    for pr in case["probes"]:
        idx=tuple(pr["index_xyz"])
        for f,symbol,unit in zip(FIELDS,("T","K"),("C","1/m")):
            name=pr["id"]+"_"+symbol
            if units[headers.index(name)]!=unit:
                raise ValueError(f"Unexpected device unit: {name}")
            reference=np.array([float(r[name]) for r in rows])
            for model in MODELS:
                t,vol=raw[model]
                pred=align(t,vol[f][(slice(None),*idx)],ftime)
                bias,mae=bias_mae(pred,reference)
                results.append(dict(scene=case["scene_id"],model=model,probe=pr["id"],field=f,
                                    n_fine_times=len(ftime),mae_vs_fine=mae,bias_vs_fine=bias,
                                    peak_on_fine_clock=float(pred.max()),fine_fds_peak=float(reference.max()),
                                    absolute_peak_difference=abs(float(pred.max())-float(reference.max()))))
    return results


def plot(scenes,out):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype":42,"font.size":8})
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(scenes),3,figsize=(8.4,2.25*len(scenes)+.25),
                          squeeze=False,sharex=True,sharey="col")
    style=[("fds","FDS (0.25 m)","#262626","-"),
           ("fireworld","FireWorld native","#0072B2","--"),
           ("fireworld_nist","FireWorld NIST transfer","#D55E00","-.")]
    for i,(scene,rows) in enumerate(scenes.items()):
        t=[r["time_s"] for r in rows]
        for j,(column,title,ylabel) in enumerate([
                ("plume_temperature_c","Plume probe","Temperature (°C)"),
                ("distal_temperature_c","Distal probe","Temperature (°C)"),
                ("beam_transmission_pct","Optical beam","Transmittance (%)")]):
            ax=axes[i,j]
            for b,label,color,linestyle in style:
                ax.plot(t,[r[b+"_"+column] for r in rows],linestyle,color=color,label=label,lw=1.7)
            if i==0: ax.set_title(title)
            ax.set_ylabel((scene+"\n" if j==0 else "")+ylabel)
            if j==2: ax.set_ylim(-2,102)
            if i==len(scenes)-1: ax.set_xlabel("Time (s)")
            ax.grid(alpha=.16)
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",frameon=False,ncol=3)
    fig.tight_layout(rect=[0,0,1,.94])
    fig.savefig(out/"three_way_curves.pdf",bbox_inches="tight")
    plt.close(fig)


def run(base,transfer):
    out=transfer/"comparison"
    legacy_path=base/"comparison"/"scene_metrics.csv"
    with legacy_path.open() as stream:
        archived={r["scene"]:r for r in csv.DictReader(stream)}
    sums,details,delta,fine,curves=[],[],[],[],{}
    audit=dict(archive_metrics_sha256=digest(legacy_path),cases={},
               method="FDS-clock comparisons, 0.25 m matched grid; native and transfer volumes linearly interpolated in time before scoring. Equal gas-cell and sample weighting per case, probe MAE equally weights three devices. Bias=model minus FDS; signed change=new absolute error minus native absolute error (negative=closer).",
               interpretation="FDS is a numerical reference, not measured HM3D ground truth. Fine-device comparison uses first-room 0.125 m FDS point devices at nominally unchanged XYZ (a coarse cell centre falls at fine-cell interfaces). All prediction curves are interpolated onto the fine device clock. Not a convergence study or flame-spread validation.")
    for manifest in sorted((base/"cases").glob("*/case.json")):
        c=json.loads(manifest.read_text())
        s,p=c["scene_id"],c["plan_id"]
        if s in curves:
            raise ValueError("duplicate HM3D scene")
        solid_path=manifest.with_name("solid.npy")
        solid=np.load(solid_path,allow_pickle=False)
        if digest(solid_path)!=c["solid_sha256"] or solid.dtype!=np.bool_ or solid.all():
            raise ValueError("invalid case obstruction mask")
        prov={"manifest_sha256":digest(manifest),"inputs":{}}
        raw={}
        for b in MODELS:
            folder=(transfer if b=="fireworld_nist" else base)/"timelines"/b/s/p
            raw[b]=read_model(folder,b,manifest,c,solid)
            prov["inputs"][b]={"archive_sha256":digest(folder/(b+"_physical.npz")),
                               "sidecar_sha256":digest(folder/"timeline_meta.json")}
        with np.load(transfer/"timelines"/"fireworld_nist"/s/p/"fireworld_nist_physical.npz",
                     allow_pickle=False) as bundle:
            connected=bundle["source_connected_air"]
        if (connected.dtype!=np.bool_ or connected.shape!=solid.shape or not connected.any()
                or np.any(connected & solid)):
            raise ValueError("invalid source-connected transfer volume")
        clock=raw["fds"][0]
        volumes={b:({k:align(t,v,clock) for k,v in fields.items()} if b!="fds" else fields)
                 for b,(t,fields) in raw.items()}
        summary,pr,rows=score_aligned(c,solid,clock,volumes)
        for r in summary:
            b=r["model"]
            r["source_connected_gas_cells"]=int(connected.sum())
            for f,unit in zip(FIELDS,("temperature_mae_c","extinction_mae_per_m")):
                _,mae=bias_mae(volumes[b][f][:,connected],volumes["fds"][f][:,connected])
                r["connected_gas_"+unit]=mae
        prov["legacy_summary_values_reproduced"]=check_archive(archived[s],summary)
        audit["cases"][s]=prov
        sums.extend(summary)
        details.extend(pr)
        curves[s]=rows
        old,new=summary[1:]
        for key in ERRORS:
            a,b=old[key],new[key]
            delta.append(dict(scene=s,metric=key,native_error=a,transfer_error=b,
                              change_new_minus_native=b-a))
        fine.extend(refined_check(base,c,raw,prov))
    if not sums or set(archived)!=set(curves):
        raise ValueError("missing or extra cases compared with frozen baseline")
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"scene_metrics.csv",sums)
    write_csv(out/"error_changes.csv",delta)
    write_csv(out/"probe_metrics.csv",details)
    write_csv(out/"aligned_timeseries.csv",[r for rows in curves.values() for r in rows])
    if fine:
        write_csv(out/"fine_device_check.csv",fine)
    (out/"comparison_provenance.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    plot(curves,out)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-base",type=Path,default=Path("outputs/validation/hm3d_fds_backend_v2"))
    parser.add_argument("--transfer-base",type=Path,default=Path("outputs/validation/hm3d_fireworld_nist_v1"))
    a=parser.parse_args()
    print(run(a.reference_base,a.transfer_base))
