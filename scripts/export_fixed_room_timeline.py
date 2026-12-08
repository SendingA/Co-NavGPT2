"""Opt in to fixed_smoke_v1 for one explicitly defined no-fan compartment.

python scripts/export_fixed_room_timeline.py --native <plan-dir>/timeline.npz \
    --room room.json --out <NEW-root>/<scene>/<plan> [--air-mask aligned_bool.npy]

room.json: {"mechanical_ventilation":"off", "bounds_xyz_m":[xmin,ymin,zmin,xmax,ymax,zmax],
"source_xyz_m":[x,y,z],"source_schedule":[[time_s,power_in_equivalent_MW],...],
"door_area_m2":A,"ambient_c":T}. All coordinates Habitat/world Y-up metres.
Use the optional aligned air mask to exclude solids/not-in-room cells. Without
it the declared box must represent an unobstructed single compartment. This
applies a smoke-field overlay, not a re-simulation of the native flame/heat
or a physically coupled multi-compartment gas solver. Outside the compartment
all channels remain exactly unchanged. Keep separate roots for native and v1.

Optionally pass --fuel-profile material.json to change optical generation
using independently supplied soot yield [kg/kg] and heat [MJ/kg]. The default
--fuel-mode energy_normalized uses (Y/H)_fuel/(Y/H)_heptane; yield_only is a
single-property diagnostic. No material option leaves the old result unchanged.
With --fuel-profile, use either the same physical HRR source_schedule in MW in
both arms, or mass_loss_schedule_kg_per_s in place of source_schedule (converted
to MW with the declared target heat of combustion). No room-specific fitting.

Alternatively select --profile configs/fire_world/cargo_layer_faa_v2.json.
This smoke-only stratified model needs the room's free_volume_m3 (actual gas
volume) and either mass_loss_schedule_kg_per_s or source_schedule in physical
MW. Its measured material inputs are part of the profile, so do not pass
--fuel-profile. Use an aligned --air-mask on nonrectangular native geometry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.fire_world.calibrated_smoke import RoomSmokeInputs, CompartmentSmoke
from utils.fire_world.fuel_optics import MODES, power_schedule_from_mass_loss, with_fuel_optics


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def shape_header(buf):
    ver=np.lib.format.read_magic(buf)
    if ver not in ((1,0),(2,0)):
        raise ValueError(f"Unsupported .npy member version {ver}")
    fn=np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0
    return fn(buf)


def export(native, roomfile, profile, dest, air_mask=None, *, fuel_profile=None, fuel_mode="energy_normalized"):
    native,roomfile,profile,dest=map(lambda p:Path(p).resolve(),(native,roomfile,profile,dest))
    if native.name!="timeline.npz" or dest.exists() or native.parent in dest.parents:
        raise ValueError("Expected native timeline.npz and a NEW separate output plan directory")
    spec=json.loads(roomfile.read_text()); config=json.loads(profile.read_text())
    if spec.pop("mechanical_ventilation",None)!="off":
        raise ValueError("Explicit mechanical_ventilation:'off' is required")
    fuel_info = None
    is_layer = config.get("model") == "cargo_layer_smoke_v2"
    if is_layer:
        if fuel_profile is not None or fuel_mode != "energy_normalized":
            raise ValueError("The cargo layer profile already contains its material; do not apply a second fuel scaling")
        if "free_volume_m3" not in spec:
            raise ValueError("Cargo layer smoke requires an explicit geometric free_volume_m3")
        free_volume = spec.pop("free_volume_m3")
        mat = config["material"]
        input_kind = "prescribed_HRR_MW"
        if "mass_loss_schedule_kg_per_s" in spec:
            if "source_schedule" in spec:
                raise ValueError("Supply mass loss or HRR, not both.")
            input_kind = "prescribed_mass_loss_kg_per_s"
            pair = {"schema":"fuel_optics_v1", "reference":dict(mat, name="profile fuel"), "fuel":dict(mat, name="profile fuel")}
            spec["source_schedule"] = power_schedule_from_mass_loss(spec.pop("mass_loss_schedule_kg_per_s"), pair)
        if "source_schedule" not in spec:
            raise ValueError("A source power or mass loss schedule is required")
        fuel_info = {"input_kind":input_kind, "material":mat, "free_volume_m3":free_volume}
    elif fuel_profile is not None:
        fuel_profile = Path(fuel_profile)
        material = json.loads(fuel_profile.read_text())
        config = with_fuel_optics(config, material, fuel_mode)
        input_kind = "prescribed_HRR_MW"
        if "mass_loss_schedule_kg_per_s" in spec:
            if "source_schedule" in spec:
                raise ValueError("Supply mass loss or HRR, not both.")
            input_kind = "prescribed_mass_loss_kg_per_s"
            spec["source_schedule"] = power_schedule_from_mass_loss(spec.pop("mass_loss_schedule_kg_per_s"), material)
        fuel_info = dict(config["fuel_optics"], material_sha256=sha(fuel_profile), input_kind=input_kind)
    elif fuel_mode != "energy_normalized" or "mass_loss_schedule_kg_per_s" in spec:
        raise ValueError("Explicit material profile required for this fuel mode or mass-loss input")
    inputs=RoomSmokeInputs(**spec)
    with zipfile.ZipFile(native) as zin:
        members=zin.namelist()
        if len(set(members))!=len(members) or not {"smoke.npy","times.npy","temp.npy","flame.npy"}.issubset(members):
            raise ValueError("Missing or ambiguous timeline members")
        side=native.parent/"timeline_meta.json"
        if side.is_file():
            meta=json.loads(side.read_text())
        else:
            with zin.open("meta_json.npy") as f: meta=json.loads(str(np.load(f,allow_pickle=False).item()))
        with zin.open("times.npy") as f: times=np.load(f,allow_pickle=False)
        if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or times[0]<0:
            raise ValueError("Times must be finite, positive/zero and strictly increasing")
        with zin.open("smoke.npy") as f: shape,fortran,dtype=shape_header(f)
        if len(shape)!=4 or fortran or shape[0]!=len(times) or dtype.kind!="f":
            raise ValueError("Expected C-contiguous floating [time,x,y,z] smoke")
        for name in ("flame.npy","temp.npy"):
            with zin.open(name) as f: field_shape,_,_=shape_header(f)
            if field_shape!=shape: raise ValueError(f"Mismatching {name} shape")
        origin=np.asarray(meta["origin"],float); v=float(meta["voxel_m"])
        if tuple(meta["shape"])!=shape[1:] or origin.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(v) or v<=0:
            raise ValueError("Invalid/mismatching native grid metadata")
        limits=np.asarray(inputs.bounds_xyz_m,float)
        if is_layer:
            from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
            model=CargoLayerSmoke(inputs,config,max(.5,float(times[-1])),free_volume_m3=free_volume)
            if air_mask is None and not np.isclose(free_volume,np.prod(limits[3:]-limits[:3]),rtol=1e-6,atol=1e-9):
                raise ValueError("Nonrectangular gas volume needs an aligned --air-mask for voxel export")
        else:
            model=CompartmentSmoke(inputs,config,max(.5,float(times[-1])))
        if np.any(limits[:3] < origin-1e-6) or np.any(limits[3:] > origin+v*np.array(shape[1:])+1e-6):
            raise ValueError("Compartment extends outside the native scene")
        axes=[origin[i]+(np.arange(shape[i+1])+.5)*v for i in range(3)]
        ii=[np.flatnonzero((a>=limits[i])&(a<=limits[i+3])) for i,a in enumerate(axes)]
        idx=np.array(np.meshgrid(*ii,indexing="ij")).reshape(3,-1)
        if air_mask is not None:
            mask=np.load(air_mask,allow_pickle=False,mmap_mode="r")
            if mask.dtype!=np.bool_ or mask.shape!=shape[1:]:
                raise ValueError("Air mask must be bool with the exact native XYZ shape")
            idx=idx[:,mask[tuple(idx)]]
        if not idx.shape[1]: raise ValueError("No eligible compartment cell centres")
        pts=np.column_stack([axes[a][axis] for a,axis in enumerate(idx)])
        info={"model":config["model"],"original_archive":str(native),"profile_sha256":sha(profile),
              "room_definition":spec,"room_spec_sha256":sha(roomfile),"mechanical_ventilation":"off",
              "modified_cells_per_frame":idx.shape[1],"unchanged_fields":["flame","temp","times"],
              "scope":"Smoke field only in declared single compartment; outside values left unchanged; no fan, multi-room flow, or re-simulation of heat.",
              "air_mask_sha256":sha(Path(air_mask)) if air_mask is not None else None}
        if fuel_info is not None:
            info["fuel_optics"] = fuel_info
        meta=dict(meta, smoke_overlay=info)
        meta_txt=json.dumps(meta,indent=2,allow_nan=False)
        dest.parent.mkdir(exist_ok=True,parents=True)
        # Write to an unpublished staging directory; never replace an existing timeline.
        with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".staging-fixed-smoke-") as tmp:
            stage=Path(tmp)/"completed"; stage.mkdir()
            with zipfile.ZipFile(stage/"timeline.npz","w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as zout:
                for name in members:
                    if name in ("smoke.npy","meta.npy","meta_json.npy"): continue
                    with zin.open(name) as src, zout.open(name,"w",force_zip64=True) as dst:
                        shutil.copyfileobj(src,dst,1024*1024)
                with zin.open("smoke.npy") as fi, zout.open("smoke.npy","w",force_zip64=True) as fo:
                    shape_header(fi)
                    np.lib.format.write_array_header_2_0(fo,{"descr":np.lib.format.dtype_to_descr(dtype),
                                                          "shape":shape,"fortran_order":False})
                    nbytes=int(np.prod(shape[1:]))*dtype.itemsize
                    for t in times:
                        block=fi.read(nbytes)
                        if len(block)!=nbytes: raise ValueError("Truncated input smoke frame")
                        arr=np.frombuffer(block,dtype=dtype).reshape(shape[1:]).copy()
                        arr[tuple(idx)]=model.smoke(pts,float(t))
                        fo.write(arr.tobytes(order="C"))
                    if fi.read(1): raise ValueError("Trailing smoke bytes")
                with zout.open("meta_json.npy","w",force_zip64=True) as fo:
                    np.lib.format.write_array(fo,np.array(meta_txt),allow_pickle=False)
            (stage/"timeline_meta.json").write_text(meta_txt+"\n")
            # Acquire name only after all files complete; no partially written archive is visible.
            dest.mkdir(exist_ok=False)
            # Sidecar first; timeline.npz is the commit marker read by the loader.
            (stage/"timeline_meta.json").rename(dest/"timeline_meta.json")
            (stage/"timeline.npz").rename(dest/"timeline.npz")
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("native","room","out"): p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--profile",type=Path,default=ROOT/"configs/fire_world/fixed_smoke_v1.json")
    p.add_argument("--air-mask",type=Path)
    p.add_argument("--fuel-profile",type=Path,help="Optional fuel_optics_v1 reference/target material JSON")
    p.add_argument("--fuel-mode",choices=MODES,default="energy_normalized")
    a=p.parse_args()
    print(json.dumps(export(a.native,a.room,a.profile,a.out,a.air_mask,
                            fuel_profile=a.fuel_profile,fuel_mode=a.fuel_mode),indent=2))
