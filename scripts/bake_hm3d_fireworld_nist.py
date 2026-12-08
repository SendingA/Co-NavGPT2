"""Opt-in out-of-domain transfer of the frozen joint NRC heat + FAA/NRC v3 smoke.

One prescribed, inert, no-HVAC propane fixture in an HM3D crop. This is a new
transfer rule, not the validated rectangular heptane exporter nor CFD. Inputs:
registered case/solid mask, native flame/clock, and frozen profiles. No FDS
output fields, devices, realized HRR, or measured responses are read.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import generate_binary_structure, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.compartment_heat import CompartmentHeat
from utils.fire_world.nist_release import verify_frozen_release
from utils.fire_world.plume_exchange import effective_profile

VERSION = "hm3d_nist_transfer_v1"
K_EXT = 4.
SOOT_MEC = 8700.  # FDS 6.11.2 Source/read.f90, READ_SPEC, CASE('SOOT').
BASE = "configs/fire_world/"
HEAT = BASE+"compartment_heat_joint_v4.json"
SMOKE = BASE+"cargo_layer_faa_v2.json"
RULE = BASE+"plume_turnover_v1.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024**2), b""):
            h.update(buf)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def geometry(solid, indices, origin, pitch):
    """Actual six-connected gas, axis-aligned envelope, static passive openings."""
    pairs = np.asarray(indices)
    if (solid.ndim != 3 or solid.dtype != bool or pairs.ndim != 2 or pairs.shape[1] != 3
            or len(pairs) == 0 or pairs.dtype.kind not in "iu" or np.any(pairs < 0)
            or np.any(pairs >= solid.shape) or not math.isfinite(pitch) or pitch <= 0):
        raise ValueError("Invalid solid mask, fixture indices, or pitch")
    labels, _ = label(~solid, generate_binary_structure(3,1))
    tags = np.unique(labels[tuple(pairs.T)])
    if len(tags) != 1 or tags[0] == 0:
        raise ValueError("Burner must adjoin a single air component")
    air = labels == tags[0]
    idx = np.argwhere(air)
    bounds = np.r_[origin+pitch*idx.min(axis=0),origin+pitch*(idx.max(axis=0)+1)]
    sides = {}
    height_weight = area = 0.
    for ax in range(3):
        for sign, pos in (("min",0),("max",-1)):
            face = np.take(air,pos,axis=ax)
            sides["XYZ"[ax]+sign] = float(face.sum())*pitch**2
            if ax == 1:
                continue  # no horizontal vent or stack solver in the fixed room model
            # Split disconnected vertical apertures on each crop face. Preserve
            # sum(A_i * sqrt(H_i)) for the heat model's doorway flow coefficient.
            patches, count = label(face,generate_binary_structure(2,1))
            y_axis = 0 if ax == 0 else 1
            for tag in range(1,count+1):
                ij = np.argwhere(patches==tag)
                a = len(ij)*pitch**2
                h = (np.ptp(ij[:,y_axis])+1)*pitch
                height_weight += a*math.sqrt(h)
                area += a
    info = dict(bounds_world_xyz_m=bounds.tolist(), free_volume_m3=len(idx)*pitch**3,
                heat_bounding_volume_m3=float(np.prod(bounds[3:]-bounds[:3])),
                connected_air_cells=len(idx), disconnected_air_cells=int((~solid & ~air).sum()),
                open_face_areas_m2=sides, passive_vertical_area_m2=area,
                equivalent_opening_height_m=(height_weight/area)**2 if area else 0.,
                rule="Axis-aligned envelope of source-connected gas; actual connected volume for "
                     "smoke, full box volume and synthetic lining area for heat. Sum of connected "
                     "open vertical face areas approximated as a single floor-level doorway; "
                     "height preserves sum(A*sqrt(H)). Horizontal crop openings and sill "
                     "elevations unresolved. No directional transport, occlusion by interior "
                     "objects, mechanical ventilation, or multi-room pressure solver.")
    # Floats can round a full-height doorway one ULP above the room.
    info["equivalent_opening_height_m"] = min(info["equivalent_opening_height_m"],bounds[4]-bounds[1])
    return air, info


def raw_extinction(model, pts, t):
    """Raw m^-1 at in-domain gas cells using the *same* v3 delay and reservoirs.

    CargoLayerSmoke.smoke returns a renderer-clipped K/k. Use its solved
    physical profiles directly so the diagnostic archive does not mistake a
    normalization cap for an optical measurement. Checked against public smoke().
    """
    delayed = t - model.delay_s(pts)
    return np.where(pts[:,1] >= model.interface_height_m,
                    np.interp(delayed,model.t,model.upper_extinction,left=0.),
                    np.interp(delayed,model.t,model.lower_extinction,left=0.))


def _name(value):
    if not isinstance(value,str) or value in {"",".",".."} or Path(value).name != value:
        raise ValueError("Invalid case identifier")
    return value


def bake(manifest, native_root, out_root):
    release = verify_frozen_release()
    c = load(manifest); g = c["grid"]; source = c["source"]
    scene, plan = _name(c["scene_id"]), _name(c["plan_id"])
    native = native_root/scene/plan
    dest = out_root/scene/plan
    if dest.exists():
        raise FileExistsError(dest)
    if (source.get("fuel") != "PROPANE" or c.get("schema_version")!=1 or
            c["boundaries"]["crop_faces"] != "All six external faces OPEN except where scan solids cover them; no HVAC."):
        raise ValueError("Transfer v1 only accepts the opt-in, six-open-face, passive propane HM3D case")
    mask = manifest.parent/_name(c["solid_file"])
    checksum = digest(manifest)
    if digest(mask) != c["solid_sha256"]:
        raise ValueError("Changed solid mask")
    solid = np.load(mask,allow_pickle=False)
    nm = load(native/"timeline_meta.json")
    origin = np.asarray(g["origin_world_m"],float); pitch = float(g["voxel_m"])
    amb = float(c["ambient_c"])
    if (solid.shape != tuple(g["shape_xyz"]) or nm["backend"]!="fireworld" or nm["scene_id"]!=scene
            or nm["plan_id"]!=plan or nm["case_sha256"]!=checksum or nm["solid_sha256"]!=c["solid_sha256"]
            or nm["voxel_m"]!=pitch or not np.array_equal(nm["origin"],origin)
            or nm["ambient_c"]!=amb or tuple(nm["shape"])!=solid.shape):
        raise ValueError("Native timeline not registered to this case")
    with np.load(native/"timeline.npz",allow_pickle=False) as z:
        times = z["times"]; flame = z["flame"]
    if (times.ndim!=1 or len(times)<2 or times[0]!=0 or not np.isfinite(times).all()
            or not np.all(np.diff(times)>0) or not np.isclose(times[-1],c["duration_s"])
            or flame.shape!=(len(times),*solid.shape) or not np.isfinite(flame).all()
            or np.any(flame[:,solid]!=0)):
        raise ValueError("Expected a registered native flame and source clock")
    air, geom = geometry(solid,source["gas_indices_xyz"],origin,pitch)
    xyz = origin + (np.argwhere(air)+.5)*pitch
    ramp = np.array(source["schedule_kw"],float)
    ramp[:,1] *= .001  # kW -> MW, no dependence on realized FDS HRR.
    inp = RoomSmokeInputs(tuple(geom["bounds_world_xyz_m"]),tuple(source["position_world_m"]),
                          tuple(map(tuple,ramp)),geom["passive_vertical_area_m2"],amb)
    hp = load(ROOT/HEAT); old_heat_inputs={k:hp[k] for k in ("source_radius_m","radiant_fraction")}
    hp.update(source_radius_m=math.sqrt(source["area_m2"]/math.pi),radiant_fraction=source["radiative_fraction"])
    sp = load(ROOT/SMOKE)
    sp["material"] = {"name":"HM3D prescribed propane fixture","mass_extinction_m2_per_kg":SOOT_MEC,
                      "soot_yield_kg_per_kg":source["soot_yield"],
                      "heat_of_combustion_mj_per_kg":source["heat_of_combustion_kj_kg"]*.001}
    profile = effective_profile(inp,sp,load(ROOT/RULE))
    stop=float(times[-1])
    heat=CompartmentHeat(inp,hp,stop,door_height_m=geom["equivalent_opening_height_m"])
    smoke=CargoLayerSmoke(inp,profile,stop,free_volume_m3=geom["free_volume_m3"])
    if smoke.ext!=K_EXT:
        raise ValueError("Unexpected smoke scale")
    temperature=np.full(flame.shape,amb,np.float32)
    extinction=np.zeros(flame.shape,np.float32)
    for i,t in enumerate(times):
        temperature[i,air]=heat.temperature(xyz,float(t))
        extinction[i,air]=raw_extinction(smoke,xyz,float(t))
    if not np.isfinite(temperature).all() or not np.isfinite(extinction).all() or np.min(extinction)<-1e-7:
        raise ValueError("Invalid predicted field")
    np.maximum(extinction,0.,out=extinction)
    normalized=np.clip(extinction/K_EXT,0.,1.).astype(np.float16)
    if np.any(np.abs(temperature)>np.finfo(np.float16).max):
        raise ValueError("Temperature exceeds navigation storage range")
    meta=dict(backend="fireworld_nist",version=VERSION,scene_id=scene,plan_id=plan,shape=list(solid.shape),
              origin=origin.tolist(),voxel_m=pitch,ambient_c=amb,smoke_k_ext_per_m=K_EXT,
              case_sha256=checksum,solid_sha256=c["solid_sha256"],native_timeline_sha256=digest(native/"timeline.npz"),
              native_meta_sha256=digest(native/"timeline_meta.json"),transfer_script_sha256=digest(Path(__file__)),
              release=release,geometry=geom,fit_cases=hp["fit_cases"],heat_closures=hp["parameters"],
              native_flame="unchanged native flame array; no additional source or secondary ignition",
              original_heat_source=old_heat_inputs,transferred_heat_source={k:hp[k] for k in old_heat_inputs},
              material=sp["material"],mass_extinction_source="FDS-6.11.2/Source/read.f90 READ_SPEC CASE('SOOT'), "
              "8700 m2/kg default for soot, not a measurement of this scene",
              nominal_schedule_mw=ramp.tolist(),energy_budget_j=heat.budget_j,
              effective_v3_exchange=profile["plume_exchange"],smoke_interface_y_m=smoke.interface_height_m,
              raw_k_upper_clipped_voxel_frames=int((extinction>K_EXT).sum()),
              domain="Out-of-calibration HM3D reduced-order transfer. Not an in-domain NIST heptane study. "
                     "No use of FDS field, DEVC or realized HRR. No coefficients fitted to either HM3D case. "
                     "Disconnected gas and solids sampled as ambient and clear. No material-front labels for inert scan.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".transfer-") as tmp:
        stage=Path(tmp)/"plan";stage.mkdir()
        np.savez_compressed(stage/"fireworld_nist_physical.npz",temperature_c=temperature,
                            extinction_per_m=extinction,solid=solid,source_connected_air=air,times=times)
        np.savez_compressed(stage/"timeline.npz",temp=temperature.astype(np.float16),smoke=normalized,
                            flame=flame,times=times)
        (stage/"timeline_meta.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--native-root",type=Path,required=True)
    parser.add_argument("--out-root",type=Path,required=True)
    a=parser.parse_args()
    print(bake(a.manifest,a.native_root,a.out_root))
