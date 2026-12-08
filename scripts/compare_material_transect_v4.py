"""Conditional, fixed-coordinate material-response comparison; not independent physical validation.

The archive only preserves scalar devices on one wall centreline. Compare the new FireWorld
material module driven by archived WALL temperature (not native air temperature) against a
separate FDS quantity: the onset of sustained MMA surface mass flux at those same devices.
No FDS reference values enter FrontConfig; no spatial areas or visible flames are inferred.
"""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_world.material_front import (
    FrontConfig, MaterialFront, connected_transect_arrivals, transect_segment_metrics)
from validate_multiphysics_spread import arrival, save_csv, table

ART = ROOT / "outputs/validation"
INPUT = ART / "fireworld_three_physics_v1/spread"
OUT = ART / "fireworld_physics_v4/spread"
MODEL = "wall_conditioned_fireworld"
LABEL = "fds_mma_proxy"


def front_length(t, times, x):
    visible = np.isfinite(times) & (times <= t)
    if np.any(visible):
        return float(x[visible][-1]-x[0]), True
    return 0., False


def run(inp, out):
    out.mkdir(parents=True, exist_ok=True)
    def pinned(name):
        f = inp/"sources"/name
        d = json.loads((inp/"provenance.json").read_text())[name]
        if hashlib.sha256(f.read_bytes()).hexdigest() != d["sha256"]:
            raise ValueError(f"changed source {name}")
        return f.read_text(), d
    dev_text, dev_meta = pinned("PMMA_60_kW_2_cm_devc.csv")
    deck, deck_meta = pinned("PMMA_60_kW_2_cm.fds")
    version, ver_meta = pinned("PMMA_60_kW_2_cm_git.txt")
    for tag, quantity in (("Temp","WALL TEMPERATURE"),("MLR","MASS FLUX")):
        lines = [l for l in deck.splitlines() if f"&DEVC ID='{tag}'" in l]
        assert len(lines) == 1 and f"QUANTITY='{quantity}'" in lines[0]
        assert "0.0,0.0,0.15,0.15,0.01,2.43, POINTS=50" in lines[0]
    dev, units = table(dev_text)
    t = dev["Time"]
    heights = np.linspace(.01, 2.43, 50)  # nominal FDS device centres; not the 2 cm LES spacing
    dx = heights[1]-heights[0]
    cfg = FrontConfig()  # frozen generic values; not chosen by looking at plotted agreement
    material = np.ones(50, bool)
    model = MaterialFront(material, dx, config=cfg)
    ablation = MaterialFront(material, dx, config=replace(cfg,contact_drive=0.))
    ids = [f"Temp-{i}" for i in range(1,51)]
    flux_ids = [f"MLR-{i}" for i in range(1,51)]
    assert units["Time"] == "s" and all(units[k]=="C" for k in ids)
    assert all(units[k]=="kg/s/m2" for k in flux_ids)
    wall = np.column_stack([dev[k] for k in ids])
    flux = np.column_stack([dev[k] for k in flux_ids])
    assert np.isfinite(wall).all() and np.isfinite(flux).all()
    for i, at in enumerate(t):
        model.update(at,wall[i])
        ablation.update(at,wall[i])
    raw = {MODEL:model.first_arrival_s.copy(),"wall_conditioned_no_contact":ablation.first_arrival_s.copy()}
    for cut in (.0005,.001,.002):
        ref = np.array([arrival(t,col,cut,5) for col in flux.T],dtype=float)
        tag = LABEL if cut == .001 else f"fds_mma_{cut:.4f}"
        raw[tag] = ref
    connected = {k:connected_transect_arrivals(a, material) for k,a in raw.items()}
    def val(x):
        return float(x) if np.isfinite(x) else None
    def line_stat(a, first, last):
        return transect_segment_metrics(a, material, dx,start=(first,),stop=(last,),
                                        observed_until_s=t[-1])
    points = []
    for i,h in enumerate(heights):
        row = dict(device=i+1, nominal_z_m=h)
        for k in raw:
            row[k+"_local_onset_s"] = val(raw[k][i])
            row[k+"_connected_onset_s"] = val(connected[k][i])
        points.append(row)
    save_csv(out/"point_arrivals.csv", points)
    segments = []
    for name,first,last in (("full",0,49),("lower_half",0,25),("upper_half",25,49)):
        for key,a in raw.items():
            for measure,arr in (("raw_ordered_local",a),("continuous_cumulative_coverage",connected[key])):
                row = dict(segment=name, from_device=first+1,to_device=last+1,
                           from_z_m=heights[first],to_z_m=heights[last],
                           quantity=measure,series=key)
                row.update(line_stat(arr,first,last))
                segments.append(row)
    save_csv(out/"segment_speeds.csv",segments)
    trace = []
    for at in t:
        row = dict(time_s=at)
        for key,a in connected.items():
            length, base = front_length(at,a,heights)
            row[key+"_connected_extent_m"] = length
            row[key+"_base_reached"] = base
        trace.append(row)
    save_csv(out/"connected_extent_timeseries.csv",trace)
    eps = raw[MODEL]-raw[LABEL]
    valid = np.isfinite(eps)
    def extent_score(k, start_t, end_t):
        if not np.isfinite(start_t) or not np.isfinite(end_t) or end_t<=start_t:
            return None, None
        inside=np.concatenate((connected[k],connected[LABEL]))
        edges=np.unique(np.r_[start_t,inside[(inside>start_t)&(inside<end_t)],end_t])
        # State is piecewise constant between the union of its independently recorded events.
        err=np.array([front_length(tm,connected[k],heights)[0]-front_length(tm,connected[LABEL],heights)[0]
                      for tm in edges[:-1]])
        return tuple(float(np.dot(np.diff(edges),es)/(end_t-start_t)) for es in (abs(err),err))
    def windows(k):
        start=min(connected[k][0],connected[LABEL][0]); end=max(connected[k][-1],connected[LABEL][-1])
        a,b=extent_score(k,t[0],t[-1]); c,d=extent_score(k,start,end)
        return dict(full_window_extent_mae_m=a,full_window_extent_bias_m=b,
                    propagation_window_start_s=val(start),propagation_window_end_s=val(end),
                    propagation_window_extent_mae_m=c,propagation_window_extent_bias_m=d)
    ref_full = line_stat(connected[LABEL],0,49)
    pred_full = line_stat(connected[MODEL],0,49)
    info = dict(comparison_level="given-FDS-wall-temperature conditional replay, not native FireWorld air or measured GT",
        reproduction=dict(command="python scripts/compare_material_transect_v4.py",
            source_preparation="python scripts/validate_multiphysics_spread.py",
            code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__).resolve(), ROOT/"utils/fire_world/material_front.py",
                          ROOT/"scripts/validate_multiphysics_spread.py")}),
        fds_revision=version.strip(), fds_provenance=[dev_meta,deck_meta,ver_meta],
        inputs=dict(temperature="FDS wall surface temperature at the same coordinate for the preceding interval, "
                    "not the gas-side input used in native FireWorld", material_mask="one contiguous 50-site centreline",
                    temperature_leakage="Wall temperature already contains FDS fire/solid feedback. Not independent.",
                    model_config=asdict(cfg), preexisting_reference="1 g/m2/s of MMA for 5 s; also 0.5 and 2 sensitivity",
                    sensor_pitch_m=dx, n_spatial_sites=len(heights), t_start_s=float(t[0]),t_end_s=float(t[-1]),
                    no_fitted_parameters=True, externally_forced_material_sites=0),
        definitions="Local activation and MMA-onset are two operational material-state proxies, not visible flames or "
                    "measured secondary ignition. Connected extent is distance from first monitored centre to the "
                    "furthest centre for which ALL intervening sites have ever activated. Unreached origin yields "
                    "0 m and base_reached=false. Area and width unidentifiable from this line. Segment speed is "
                    "length divided by difference of connected crossing times at two fixed endpoints, not instantaneous.",
        coverage=dict(n_fds=int(np.isfinite(raw[LABEL]).sum()), n_predicted=int(np.isfinite(raw[MODEL]).sum()),
                      n_common=int(valid.sum()), n_only_fds=int((np.isfinite(raw[LABEL]) & ~np.isfinite(raw[MODEL])).sum()),
                      n_only_model=int((~np.isfinite(raw[LABEL]) & np.isfinite(raw[MODEL])).sum())),
        scores=dict(paired_local_arrival_mae_s=float(np.mean(abs(eps[valid]))) if valid.any() else None,
                   paired_local_arrival_bias_s=float(np.mean(eps[valid])) if valid.any() else None,
                   extent_windows=windows(MODEL),
                   full_secant_connected_fds_m_s=ref_full["speed_m_s"],
                   full_secant_connected_model_m_s=pred_full["speed_m_s"]),
        sensitivity_no_contact=dict(extent_windows=windows("wall_conditioned_no_contact"),
            note="Identical wall temperature, threshold, memory and lifetime; only neighbour contact removed."),
        limitations="One run, 50 correlated points, no independent spatial replicate, no full-width data or "
                    "paired NIST pointwise flame times; do not treat sites as 50 independent experiments or compute CIs. "
                    "No claim about real ignition accuracy. Threshold sensitivity tables do not establish calibration.")
    (out/"conditional_summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(json.dumps(info["scores"],indent=2))
    return info


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=INPUT); p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args(); run(args.source,args.output)
