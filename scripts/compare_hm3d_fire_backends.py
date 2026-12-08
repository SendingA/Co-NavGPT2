"""Pair native FireWorld and official FDS gas fields in each HM3D crop."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def beam_transmittance(k, beam, solid, pitch):
    """Fraction transmitted between voxel centres, trapezoidal in optical depth."""
    a, b = (np.asarray(beam[key], int) for key in ("start_index_xyz", "end_index_xyz"))
    d = b-a
    if np.count_nonzero(d) != 1:
        raise ValueError("expected an axis-aligned beam between distinct gas cells")
    cells = a + np.arange(abs(d).max()+1)[:,None]*np.sign(d)
    if (cells < 0).any() or (cells >= solid.shape).any() or solid[tuple(cells.T)].any():
        raise ValueError("beam outside the crop or obstructed")
    vals = k[(slice(None), *cells.T)]
    return np.exp(-pitch*(vals[:,0]/2+vals[:,1:-1].sum(axis=1)+vals[:,-1]/2))


def align(src_t, values, target):
    """Linear interpolation along time only, to actual FDS slice timestamps."""
    if (len(src_t) < 2 or not np.all(np.diff(src_t)>0) or not np.all(np.diff(target)>0)
            or target[0] < src_t[0]-1e-5 or target[-1] > src_t[-1]+1e-5):
        raise ValueError("time coverage mismatch")
    target = np.clip(target, src_t[0], src_t[-1])
    j = np.clip(np.searchsorted(src_t, target, side="right"),1,len(src_t)-1)
    u = ((target-src_t[j-1])/(src_t[j]-src_t[j-1])).reshape((-1,)+(1,)*(values.ndim-1))
    return (1-u)*values[j-1]+u*values[j]


def compare(base, manifest):
    c = json.loads(manifest.read_text())
    s, p = c["scene_id"], c["plan_id"]
    folders = {b:base/"timelines"/b/s/p for b in ("fds","fireworld")}
    meta = {b:json.loads((f/"timeline_meta.json").read_text()) for b,f in folders.items()}
    expected_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if any(m["case_sha256"] != expected_hash or m["solid_sha256"] != c["solid_sha256"]
           for m in (meta["fds"]["fds"], meta["fireworld"])):
        raise ValueError("timelines have different case inputs")
    solid = np.load(manifest.with_name("solid.npy"), allow_pickle=False)
    measured = {}
    for b, folder in folders.items():
        m = meta[b]
        if (m["scene_id"] != s or m["plan_id"] != p or m["backend"] !=
                {"fds":"nist_fds","fireworld":"fireworld"}[b] or
                not np.allclose(m["origin"],c["grid"]["origin_world_m"]) or
                m["voxel_m"] != c["grid"]["voxel_m"] or tuple(m["shape"]) != solid.shape):
            raise ValueError("timeline identity/grid mismatch")
        with np.load(folder/(b+"_physical.npz"), allow_pickle=False) as z:
            if not np.array_equal(z["solid"],solid):
                raise ValueError("mismatched solid mask")
            times = z["times"]
            if b == "fds":
                clock = times
            for key in ("temperature_c","extinction_per_m"):
                v = z[key]
                if v.shape != (len(times),*solid.shape) or not np.isfinite(v[:,~solid]).all():
                    raise ValueError("invalid observed field")
                measured[b,key] = v if b == "fds" else align(times,v,clock)
    results = dict(scene=s, gas_cells=int((~solid).sum()), frames=len(clock),
                   beam_length_m=float(np.linalg.norm(np.subtract(c["beam"]["end_index_xyz"],
                       c["beam"]["start_index_xyz"]))*c["grid"]["voxel_m"]))
    series = [dict(scene=s,time_s=float(t)) for t in clock]
    for b in folders:
        k = measured[b,"extinction_per_m"]
        tr = beam_transmittance(k,c["beam"],solid,c["grid"]["voxel_m"])
        results[b+"_min_beam_transmission_pct"] = float(100*tr.min())
        for row,tval in zip(series,tr):
            row[b+"_beam_transmission_pct"] = float(100*tval)
        for pr in c["probes"]:
            idx = tuple(pr["index_xyz"])
            if solid[idx]:
                raise ValueError("probe in obstruction")
            for field in ("temperature_c","extinction_per_m"):
                y = measured[b,field][(slice(None),*idx)]
                for row,val in zip(series,y):
                    row[b+"_"+pr["id"]+"_"+field] = float(val)
                if field == "temperature_c" and pr["id"] == "plume":
                    results[b+"_peak_plume_c"] = float(y.max())
    for field in ("temperature_c","extinction_per_m"):
        delta = measured["fireworld",field][:,~solid] - measured["fds",field][:,~solid]
        results["gas_mae_"+field] = float(np.mean(abs(delta)))
        results["gas_bias_fw_minus_fds_"+field] = float(delta.mean())
    results["beam_transmission_mae_pp"] = float(np.mean([
        abs(r["fireworld_beam_transmission_pct"]-r["fds_beam_transmission_pct"]) for r in series]))
    return results,series


def write_csv(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(base):
    summaries, series = [], []
    for manifest in sorted((base/"cases").glob("*/case.json")):
        summary, rows = compare(base,manifest)
        summaries.append(summary)
        series.extend(rows)
    if not summaries:
        raise ValueError("no prepared case in "+str(base))
    out=base/"comparison"
    out.mkdir(exist_ok=True)
    write_csv(out/"scene_metrics.csv",summaries)
    write_csv(out/"probe_and_beam_timeseries.csv",series)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(summaries),2,figsize=(7.3,2.45*len(summaries)),
                             squeeze=False,layout="constrained")
    for summary,ax in zip(summaries,axes):
        rows = [r for r in series if r["scene"]==summary["scene"]]
        for b,label,style in (("fds","NIST FDS","-"),("fireworld","FireWorld","--")):
            t=[r["time_s"] for r in rows]
            ax[0].plot(t,[r[b+"_plume_temperature_c"] for r in rows],style,label=label)
            ax[1].plot(t,[r[b+"_beam_transmission_pct"] for r in rows],style,label=label)
        ax[0].set(title=summary["scene"]+" · plume probe",ylabel="Gas temperature (°C)")
        ax[1].set(title=f'{summary["beam_length_m"]:g} m optical path',ylabel="Transmittance (%)",
                  ylim=(-2,102))
        for a in ax:
            a.set_xlabel("Time (s)")
            a.grid(alpha=.2)
        ax[0].legend(frameon=False)
    fig.savefig(out/"hm3d_backend_comparison.pdf")
    plt.close(fig)
    print((out/"scene_metrics.csv").read_text())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    run(parser.parse_args().base)
