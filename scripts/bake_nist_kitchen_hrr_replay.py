"""Condition the frozen FireWorld heat/smoke models on NIST's OSB_Kitchen HRR.

This is a schematic fixed-room field, not an independent fire-growth simulation
or a calibrated reproduction of a camera image. No gas thermocouple, video
frame, optical observation or FDS prediction is an input to this computation.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.compartment_heat import CompartmentHeat
from utils.fire_world.nist_release import verify_frozen_release
from utils.fire_world.plume_exchange import effective_profile

DEFAULT=ROOT/"outputs/validation/fire_comparison_videos_v1/kitchen_fireworld"
RECORD="https://www.nist.gov/el/fcd/kitchen-room-fire/kitchen-room-fire"
DATA="https://nist-el-nfrlhrr.s3.amazonaws.com/HRR/ASSET_FILES/CFS_Phase2/data/1531847148_Kitchen%20Room%20Fire.csv"
DATA_HASH="806a454f12ac8e8792c02d46a7a6c9507820f3ca1385beb4551c91c0773f05b0"
REPORT="https://doi.org/10.6028/NIST.TN.2038"
CFG=ROOT/"configs/fire_world"
W,H,D=3.56,2.81,2.83  # TN 2038, section 2.3.2, axes right/up/in from opening
WIDTH_DOOR,HEIGHT_DOOR=1.62,1.98
SOURCE=(.42,.94,2.12)  # approximate pan projection digitized from TN 2038 figs 48-49
AMBIENT=20.0             # assumed, not fitted to thermocouples
STOP=3799                # last integer second before first reported OSB collapse at 63.32 min
TCS=np.array([[W/2+dx,H-.0254-dy,D/2] for dx in (-.5842,.5842) for dy in (0.,.6096)])


def read_forcing(content):
    if hashlib.sha256(content).hexdigest()!=DATA_HASH:
        raise ValueError("Not the pinned NIST kitchen calorimeter CSV")
    rows=csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    a=np.array([(float(r["Time (s)"]),float(r["Heat Release Rate (kW)"])) for r in rows])
    if (not np.isfinite(a).all() or not np.all(np.diff(a[:,0])==1) or
            a[0,0]>0 or a[-1,0]<STOP or abs(a[:,1].max()-7585)>2):
        raise ValueError("Inconsistent case, units or timebase")
    return a


def create_models(times,raw_kw,stop):
    data=np.asarray(times,float)
    raw_kw=np.asarray(raw_kw,float)
    if (raw_kw.shape!=data.shape or not np.isfinite(raw_kw).all() or data.ndim!=1
            or not np.isfinite(data).all() or not np.all(np.diff(data)>0) or
            data[0]!=0 or data[-1]!=stop):
        raise ValueError("Model forcing must span exactly [0,stop], with finite increasing time")
    schedule=np.column_stack((data,np.maximum(raw_kw,0.)*.001)) # kW -> physical MW
    room=RoomSmokeInputs((0.,0.,0.,W,H,D),SOURCE,schedule,WIDTH_DOOR*HEIGHT_DOOR,AMBIENT)
    heat_cfg=json.loads((CFG/"compartment_heat_joint_v4.json").read_text())
    opt_cfg=json.loads((CFG/"cargo_layer_faa_v2.json").read_text())
    rule=json.loads((CFG/"plume_turnover_v1.json").read_text())
    # The reported HOCf input is 30 MJ/kg. No soot mass yield was measured.
    # For this *normalized* linear response the material optical coefficient is
    # an arbitrary unit basis; never export this basis as raw m^-1 or opacity.
    opt_cfg["material"]=dict(name="unit response, not kitchen aerosol properties",
                             heat_of_combustion_mj_per_kg=30.,soot_yield_kg_per_kg=1.,
                             mass_extinction_m2_per_kg=1.)
    profile=effective_profile(room,opt_cfg,rule)
    return (CompartmentHeat(room,heat_cfg,stop,dt_s=1.,door_height_m=HEIGHT_DOOR),
            CargoLayerSmoke(room,profile,stop,dt_s=.5,free_volume_m3=W*D*H),
            heat_cfg,profile)


def smoke_basis(smoke,xyz,t):
    # Same reconstructed optical precursor as CargoLayerSmoke._sample BEFORE
    # clipping for rendering (otherwise normalization would not cancel yield).
    lagged=t-smoke.delay_s(xyz)
    return np.where(xyz[...,1]>=smoke.interface_height_m,
                    np.interp(lagged,smoke.t,smoke.upper_extinction,left=0.),
                    np.interp(lagged,smoke.t,smoke.lower_extinction,left=0.))


def sample(heat,smoke,output_times,nx=72,ny=56):
    x=(np.arange(nx)+.5)*W/nx; y=(np.arange(ny)+.5)*H/ny
    xx,yy=np.meshgrid(x,y,indexing="xy")
    xyz=np.stack((xx,yy,np.full_like(xx,SOURCE[2])),axis=-1)
    ts=np.asarray(output_times,float)
    temp=np.stack([heat.temperature(xyz,float(t)) for t in ts]).astype("f4")
    basis=np.stack([smoke_basis(smoke,xyz,float(t)) for t in ts])
    peak=float(np.max(basis))
    rel=(basis/peak if peak>0 else basis).astype("f4")
    tc=heat.temperature_series(TCS,ts).mean(axis=1).astype("f4")
    if (not np.isfinite(temp).all() or not np.isfinite(rel).all() or
            np.min(rel)<-1e-7 or np.max(rel)>1.000001 or not np.isfinite(tc).all()):
        raise ValueError("Nonphysical sample")
    return dict(times_s=ts.astype("f4"),x_m=x.astype("f4"),y_m=y.astype("f4"),
                temperature_c=temp,relative_smoke=np.maximum(rel,0),upper_tc_mean_c=tc,
                source_xyz_m=np.array(SOURCE),tc_xyz_m=TCS)


def bake(dest,local_csv=None):
    release=verify_frozen_release()
    csvpath=dest/"kitchen_official_calorimeter.csv"
    physics=dest/"fireworld_section.npz"
    provenance=dest/"physics_provenance.json"
    if physics.exists() or provenance.exists():
        raise FileExistsError("Refusing to replace existing model products: "+str(dest))
    if local_csv is not None: raw=Path(local_csv).read_bytes()
    elif csvpath.exists(): raw=csvpath.read_bytes()
    else:
        with urllib.request.urlopen(DATA,timeout=40) as response: raw=response.read()
    full=read_forcing(raw)
    a=full[(full[:,0]>=0)&(full[:,0]<=STOP)]
    heat,smoke,hp,sp=create_models(a[:,0],a[:,1],STOP)
    # 5 s field sampling and exact final supported second; never interpolate across the cutoff.
    times=np.unique(np.r_[np.arange(0,STOP,5),STOP])
    fields=sample(heat,smoke,times)
    fields.update(hrr_kw=np.interp(times,a[:,0],a[:,1]).astype("f4"),
                  forcing_kw=np.maximum(0.,np.interp(times,a[:,0],a[:,1])).astype("f4"))
    # A small temperature trace at 1 s for a separately scored, untuned measurement.
    trace=heat.temperature_series(TCS,a[:,0]).mean(axis=1)
    dest.mkdir(parents=True,exist_ok=True)
    if csvpath.exists() and csvpath.read_bytes()!=raw:
        raise ValueError("Cached calorimeter table differs from requested source")
    if not csvpath.exists(): csvpath.write_bytes(raw)
    with (dest/"model_upper_temperature.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["time_s","model_four_upper_tc_mean_c"])
        writer.writerows((int(s),f"{t:.6f}") for s,t in zip(a[:,0],trace))
    np.savez_compressed(physics,**fields)
    metadata=dict(case="NIST NFRL OSB_Kitchen / Kitchen Room Fire, 2018-07-17, FCD 1531847148",
           experiment_record=RECORD,calorimeter_url=DATA,calorimeter_sha256=DATA_HASH,
           geometry_source=REPORT, geometry_sections="TN 2038 §2.3.2 (as-built); §2.5.3, Figures 48-49 (sensors).",
           release=release, model_scope="Independent frozen response equations conditioned on the same measured total HRR; not a fire-growth or camera prediction. The enclosure is fixed, rectangular and treats the observed total calorimeter HRR as if released by one fixed effective indoor source.",
           modeled_geometry=dict(x_width_m=W,y_height_m=H,z_depth_m=D,open_door_width_m=WIDTH_DOOR,
                    open_door_height_m=HEIGHT_DOOR,door_location="center front, z=0",
                    source_xyz_m=SOURCE,source_location="nominal initial cooking position read approximately from scale of Figures 48-49, retained as an effective source throughout; distributed burning is not solved",
                    free_volume_m3=W*H*D,free_volume_assumption="gross shell, furniture displacement omitted",
                    effective_source_radius_m=hp["source_radius_m"],radiant_fraction=hp["radiant_fraction"],
                    thermal_source_note="radius and fraction inherited NRC reference defaults, not kitchen measurements; no per-event fitting",
                    ambient_c=AMBIENT,ambient_basis="nominal room ambient, fixed without reading gas thermocouples"),
           optical_scope="Peak-normalized precursor to v3 smoke. Unit optical-source basis: actual mixed-fuel soot yield unknown and not measured. The assumed single, constant emission multiplier cancels from the normalized map; no absolute extinction, no visible flame, opacity or RGB prediction. Time-varying material yields may change the true spatial/temporal response.",
           smoke_norm="Divide by a SINGLE maximum over the complete set of exported section locations and times; not per-frame. Unitless [0,1].",
           hrr_source="FCD calorimeter CSV sampled at 1 s; linearly interpolated nonnegative values in MW, no manual shifts, no ignition/growth estimate. Negative baseline readings clipped only for heat input; raw samples retained. Total includes external flaming; time lag to exhaust hood not corrected.",
           raw_peak_kw=float(full[:,1].max()),raw_peak_time_s=int(full[np.argmax(full[:,1]),0]),
           input_negative_1s_samples_clipped=int((a[:,1]<0).sum()),
           coverage_s=[0,STOP],field_stride_s=5,
           stop_reason="Last whole second before FCD event 8, first reported OSB wall collapse (63.32 min). No predicted map after collapse or during suppression. Measured times after this remain valid as footage observations only.",
           events_min=dict(record_t0=0.,pan_flaming=17.52,flashover=26.87,wall_internal_burning=43.33,
                           exterior_wall_burning=53.18,first_collapse=63.32,water_suppression=80.63,end=83.08),
           arithmetic=dict(fuel_input_hoc_mj_kg=30.,smoke_interface_y_m=smoke.interface_height_m,
                           effective_v3_exchange=sp["plume_exchange"],energy_balance_j=heat.budget_j),
           tc_observer=dict(position_xyz_m=TCS.tolist(),reported_definition="TN 2038 §2.5.3: average top 2 on both N/S thermocouple arrays; Figure 48 tree spacing 46 inches; Figure 49 first level 1 inch below ceiling, second 24 inches below first.",
                            output="Mean predicted gas temperature sampled at nominal sensor locations; no bead dynamics, radiative corrections or fit to measurements. Clock: seconds since FCD time-zero."),
           section_xyz="Horizontal axis X across room; Y height; z fixed at source depth. Not a registered camera viewpoint.",
           unmodeled=["mechanical hood flow around the compartment is not an imposed indoor fan","fuel spread/pyrolysis and visibility of flames",
                      "moving source, wall failure, evolving venting, oxygen limitation and extinguishing water",
                      "true fraction of heat released outdoors, notably after flashover; field can severely overpredict gas temperature",
                      "decor and viewpoint, wall-material-specific thermal properties, aerosol composition"],
           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           fields_sha256=hashlib.sha256(physics.read_bytes()).hexdigest(),
           sample_stats=dict(min_temp_c=float(fields["temperature_c"].min()),max_temp_c=float(fields["temperature_c"].max()),
                             model_mean_upper_peak_c=float(trace.max()),model_mean_upper_peak_s=int(a[np.argmax(trace),0])))
    provenance.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    return physics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT)
    p.add_argument("--calorimeter",type=Path,help="Optional copy of the pinned official CSV (offline bake)")
    args=p.parse_args()
    print(bake(args.out,args.calorimeter))
