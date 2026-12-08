"""Retrospective deployment diagnostic: rasterize the frozen cargo smoke on native grids.

No coefficients, time shifts, or predictions are fitted to the observations.
Only cells reached by the camera sampler's trilinear stencil need to be filled.
The complete (dense) native fields and their actual grid origin are passed to
BeamProbe; dense evaluation at 0.15 m and t=90 s is checked for both fires.
"""
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.faa_resin_cases import CHANNELS, get_case, xb
from scripts.predict_cargo_layer import OUT, CFG, SEAL, dump, load, save, sha, verify_hashes
from scripts.fit_cargo_layer import faa_free_volume_m3
from scripts.nist_nrc03_beam import BeamProbe
from scripts.score_cargo_layer import onset
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.fuel_optics import power_schedule_from_mass_loss


def gas(case, pts):
    bb=np.asarray(case.inputs.bounds_xyz_m)
    inside=np.all((pts>=bb[:3]) & (pts<=bb[3:]),axis=1)
    for line in case.deck_path.read_text().splitlines():
        if line.startswith("&OBST"):
            box=xb(line)[[0,2,1],:]
            inside &= ~np.all((pts>=box[:,0]) & (pts<=box[:,1]),axis=1)
    return inside


def series(case,field,v):
    bb=np.asarray(case.inputs.bounds_xyz_m);origin=bb[:3]
    shape=np.ceil((bb[3:]-origin)/v).astype(int)
    world=SimpleNamespace(origin=origin,voxel=v,shape=tuple(shape))
    probes=[BeamProbe(world,*case.beams[k]) for k in CHANNELS]
    # Identical float32 grid coordinates and clipped boundary indices as the
    # production sampler. Only the gathered cells need finite-volume evaluation.
    points=np.concatenate([probe._points for probe in probes])
    low=np.floor((points-origin.astype(np.float32))*np.float32(1/v)-np.float32(.5)).astype(int)
    ids=np.unique(np.concatenate([np.clip(low+off,0,shape-1)
                                  for off in product((0,1),repeat=3)]),axis=0)
    ix=tuple(ids.T); pts=origin+(ids+.5)*v
    air=gas(case,pts)
    smoke=np.zeros(tuple(shape),np.float16); flame=np.zeros_like(smoke)
    traces=[]
    for t in case.times_s:
        smoke[ix]=np.where(air,field.smoke(pts,t),0.).astype(np.float16)
        row=[p.transmission_pct_per_m(smoke,flame,None,t) for p in probes]
        if v==.15 and t==90:
            axes=[origin[j]+(np.arange(n)+.5)*v for j,n in enumerate(shape)]
            allpts=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
            dense=np.where(gas(case,allpts),field.smoke(allpts,t),0.).astype(np.float16).reshape(shape)
            assert row==[p.transmission_pct_per_m(dense,flame,None,t) for p in probes]
        traces.append(row)
    return np.array(traces).T


def run():
    verify_hashes(load(SEAL))
    config=load(CFG/"cargo_layer_faa_v2.json");fuel=load(CFG/"fuel_faa_standard_resin_v1.json")
    grids=(.025,.05,.15); cases=("2","3"); pred={}
    for i in cases:
        c=get_case(i)
        source=power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s,fuel)
        field=CargoLayerSmoke(replace(c.inputs,source_schedule=source),config,180.,free_volume_m3=faa_free_volume_m3(c))
        for v in grids: pred[i,v]=series(c,field,v)
    # Only now read the (previously exposed) measurements and locked continuous traces.
    report={"seal_sha256":sha(SEAL),"scope":"Retrospective smoke-only cell-centre float16 + native trilinear BeamProbe; no simulation of robot actions, deep sensors, VLM or HM3D trajectory.",
            "setup":"Y-up grid corner fixed at physical bbox lower corner; shape ceil(extent/voxel). Cell-centre gas mask excludes exterior and archived hull/pan obstacles. Flame zero on remote ceiling paths. 10 samples, native endpoint weights. At the coarsest grid dense and sparse full-stencil beams identical at 90 s in both fires.",
            "caveat":"Discontinuous ~0.093 m upper layer; grid phase and mask near ceiling and beam endpoints matter. Finer cell sizes need not improve monotonically at one phase; do not infer performance in arbitrary room grids.",
            "continuous_observer":"Same source, transport and material; paired differences reported in percentage points of per-metre transmission.",
            "implementation_sha256":{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__).resolve(),ROOT/"scripts/nist_nrc03_beam.py",ROOT/"utils/fire_sensors/voxel_render.py",ROOT/"utils/fire_sensors/config.py")},
            "cases":{},"macro_equal_case_and_beam":{}}
    with (OUT/"aligned.csv").open() as f:
        refs=list(csv.DictReader(f))
    for i in cases:
        report["cases"][i]={}
        for v in grids:
            d={}
            for j,ch in enumerate(CHANNELS):
                rr=[r for r in refs if r["case"]==i and r["channel"]==ch]
                t=np.array([float(r["time_s"]) for r in rr]); assert np.array_equal(t,np.arange(181.))
                obs=np.array([float(r["observed"]) for r in rr]); cont=np.array([float(r["v2"]) for r in rr])
                raster=pred[i,v][j]; a,b,z=(onset(t,y) for y in (obs,raster,cont))
                d[ch]={"raster_mae_vs_obs_pp":float(np.abs(raster-obs).mean()),
                       "continuous_mae_vs_obs_pp":float(np.abs(cont-obs).mean()),
                       "raster_mae_vs_continuous_pp":float(np.abs(raster-cont).mean()),
                       "raster_bias_vs_continuous_pp":float(np.mean(raster-cont)),
                       "raster_max_abs_vs_continuous_pp":float(np.max(np.abs(raster-cont))),
                       "observed_threshold_s":a,"raster_threshold_s":b,"continuous_threshold_s":z,
                       "raster_absolute_timing_error_s":abs(b-a) if b is not None and a is not None else None}
            report["cases"][i][str(v)]=d
    for v in grids:
        rows=[row for i in cases for row in report["cases"][i][str(v)].values()]
        keys=("continuous_mae_vs_obs_pp","raster_mae_vs_obs_pp","raster_mae_vs_continuous_pp",
              "raster_bias_vs_continuous_pp","raster_absolute_timing_error_s")
        report["macro_equal_case_and_beam"][str(v)]={k:float(np.mean([r[k] for r in rows if r[k] is not None])) for k in keys}
        report["macro_equal_case_and_beam"][str(v)]["raster_detected_beams"]=sum(r["raster_threshold_s"] is not None for r in rows)
    save(OUT/"voxel_probe.json",dump(report))
    print(dump(report["macro_equal_case_and_beam"]))


if __name__=="__main__":
    run()
